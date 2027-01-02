//! Gyro-M: mapped TQ2_T experts and direct Q8_0 lookup in the external PLE.
use memmap2::Mmap;
use serde_json::Value;
use std::{
    ffi::c_void,
    fs::{self, File},
    os::unix::fs::FileExt,
    path::Path,
};
unsafe extern "C" {
    fn gyro_create(src: *const u8, len: usize, lut: *const u8, signs: *const u8) -> *mut c_void;
    fn gyro_bind(
        obj: *mut c_void,
        i: usize,
        ptr: *const u8,
        len: usize,
        offset: *const u32,
        weights: *const *const u8,
    ) -> i32;
    fn gyro_drop(obj: *mut c_void);
    fn gyro_eval(
        obj: *mut c_void,
        layer: usize,
        ptr: *const u8,
        len: usize,
        offset: *const u32,
        x: *const f32,
        ids: *const u32,
        n: usize,
        out: *mut f32,
    ) -> i32;
}
pub(crate) struct Gyro {
    bound: std::cell::Cell<u64>,
    hot: std::cell::RefCell<Vec<(usize, [u8; 170])>>,
    pub(crate) resident: bool,
    obj: *mut c_void,
    weights: Mmap,
    layers: Vec<(usize, usize, [u32; 3])>,
    signs: Vec<f32>,
    ple: File,
    offset: u64,
}
impl Drop for Gyro {
    fn drop(&mut self) {
        unsafe { gyro_drop(self.obj) }
    }
}
fn io(e: std::io::Error) -> String {
    format!("Gyro-M: {e}")
}
fn rotate(x: &mut [f32], signs: &[f32]) {
    for (v, s) in x.iter_mut().zip(signs) {
        *v *= s;
    }
    for block in x.chunks_exact_mut(128) {
        for shift in 0..7 {
            let h = 1 << shift;
            for pair in block.chunks_exact_mut(2 * h) {
                for j in 0..h {
                    let (a, b) = (pair[j], pair[j + h]);
                    pair[j] = a + b;
                    pair[j + h] = a - b;
                }
            }
        }
        for v in block {
            *v *= 0.088388346;
        }
    }
}
impl Gyro {
    pub(crate) fn open(dir: &Path, c: &Value) -> Result<Option<Self>, String> {
        let t = &c["text_config"];
        if t["model_type"] != "qwen38_flash_next_text" {
            return Ok(None);
        }
        if t["num_experts"] != 512
            || t["num_experts_per_tok"] != 10
            || t["hidden_size"] != 2560
            || t["num_hidden_layers"] != 48
        {
            return Err("unsupported Gyro-M configuration".into());
        }
        let f = File::open(dir.join("experts.gguf")).map_err(io)?;
        // As for the safetensors shards, files must stay immutable during inference.
        let weights = unsafe { Mmap::map(&f) }.map_err(io)?;
        let cfg = &c["gyro"];
        let planes: Vec<[usize; 3]> =
            serde_json::from_value(cfg["layers"].clone()).map_err(|e| e.to_string())?;
        if planes.len() != 48 {
            return Err("expected 48 sets of TQ2_T experts".into());
        }
        let mut layers = vec![];
        for offsets in planes {
            let start = *offsets.iter().min().unwrap() & !16383;
            let end = offsets
                .iter()
                .max()
                .unwrap()
                .checked_add(512 * 2560 * 640 / 128 * 34)
                .ok_or("invalid expert offset")?;
            if end > weights.len()
                || end - start > u32::MAX as usize
                || offsets.iter().any(|a| a % 2 != 0)
            {
                return Err("invalid TQ2_T range".into());
            }
            layers.push((
                start,
                (end - start).next_multiple_of(16384),
                offsets.map(|a| (a - start) as u32),
            ));
        }
        let ple = File::open(dir.join("ple.gguf")).map_err(io)?;
        let offset = cfg["ple_offset"].as_u64().ok_or("invalid PLE offset")?;
        if ple.metadata().map_err(io)?.len().saturating_sub(offset) < 320001536u64 * 170 {
            return Err("short Q8_0 PLE".into());
        }
        let lut = fs::read(dir.join("codebook.bin")).map_err(io)?;
        let s = fs::read(dir.join("signs.bin")).map_err(io)?;
        if lut.len() != 8192 || s.len() != 12800 {
            return Err("invalid trellis tables".into());
        }
        let signs = s[2560..]
            .chunks_exact(4)
            .map(|v| f32::from_le_bytes(v.try_into().unwrap()))
            .collect();
        let src = include_bytes!("../native/gyro.metal");
        let obj = unsafe { gyro_create(src.as_ptr(), src.len(), lut.as_ptr(), s.as_ptr()) };
        if obj.is_null() {
            return Err("Gyro Metal initialization failed".into());
        }
        Ok(Some(Self {
            obj,
            bound: std::cell::Cell::new(0),
            hot: std::cell::RefCell::new(vec![(usize::MAX, [0; 170]); 32768]),
            resident: std::env::var_os("IR_GYRO_LEGACY").is_none(),
            weights,
            layers,
            signs,
            ple,
            offset,
        }))
    }
    pub(crate) fn bind(
        &self,
        c: &crate::checkpoint::Checkpoint,
        i: usize,
        names: &[String; 3],
    ) -> Result<*mut c_void, String> {
        let &(start, len, offset) = self.layers.get(i).ok_or("invalid Gyro layer")?;
        if self.bound.get() & (1u64 << i) == 0 {
            let mut ptrs = [std::ptr::null(); 3];
            for (j, name) in names.iter().enumerate() {
                let m = c.inspect_matrix(name)?;
                if (m.rows, m.width) != if j == 2 { (2560, 640) } else { (640, 2560) }
                    || m.dtype != safetensors::Dtype::BF16
                    || m.data.len() != 2560 * 640 * 2
                {
                    return Err(format!("invalid shared expert {name}"));
                }
                ptrs[j] = m.data.as_ptr();
            }
            // Shared weights are copied once, the mapped expert planes live through Drop.
            if unsafe {
                gyro_bind(
                    self.obj,
                    i,
                    self.weights[start..].as_ptr(),
                    len,
                    offset.as_ptr(),
                    ptrs.as_ptr(),
                )
            } == 0
            {
                return Err("Gyro resident allocation failed".into());
            }
            self.bound.set(self.bound.get() | (1u64 << i));
        }
        Ok(self.obj)
    }
    // Bounded cache of raw Q8_0 rows. Sort cold reads by SSD offset, but
    // preserve the original token/head order when assembling the embeddings.
    pub(crate) fn prefetch(&self, rows: &[(usize, usize)]) {
        use std::os::fd::AsRawFd;
        if rows.len() < 64 {
            return;
        }
        let hot = self.hot.borrow();
        let mut offsets: Vec<_> = rows
            .iter()
            .filter(|&&(shard, r)| shard == 0 && r < 320001536 && hot[r % hot.len()].0 != r)
            .map(|&(_, r)| (self.offset + r as u64 * 170) as i64)
            .collect();
        offsets.sort_unstable();
        offsets.dedup();
        if !offsets.is_empty() {
            let fds = vec![self.ple.as_raw_fd(); offsets.len()];
            let lens = vec![170i32; offsets.len()];
            unsafe {
                crate::checkpoint::emlx_rdadvise_batch(
                    fds.as_ptr(),
                    offsets.as_ptr(),
                    lens.as_ptr(),
                    offsets.len(),
                )
            }
        }
    }
    pub(crate) fn row(&self, row: usize, dst: &mut Vec<f32>) -> Result<usize, String> {
        if row >= 320001536 {
            return Err("PLE row out of bounds".into());
        }
        let mut hot = self.hot.borrow_mut();
        let index = row % hot.len();
        let (id, buf) = &mut hot[index];
        if *id != row {
            *id = usize::MAX;
            self.ple
                .read_exact_at(buf, self.offset + row as u64 * 170)
                .map_err(io)?;
            *id = row;
        }
        for b in buf.chunks_exact(34) {
            let d = half::f16::from_le_bytes([b[0], b[1]]).to_f32();
            dst.extend(b[2..].iter().map(|&q| q as i8 as f32 * d));
        }
        Ok(160)
    }
    pub(crate) fn apply(
        &self,
        layer: usize,
        inputs: &[&[f32]],
        tops: &[Vec<(usize, f32)>],
        output: &mut [Vec<f32>],
    ) -> Result<(), String> {
        let n = inputs.len();
        if !(1..=8).contains(&n)
            || tops.len() != n
            || output.len() != n
            || inputs.iter().any(|v| v.len() != 2560)
            || output.iter().any(|v| v.len() != 2560)
            || tops
                .iter()
                .any(|r| r.len() != 10 || r.iter().any(|p| p.0 >= 512))
        {
            return Err("invalid Gyro-M dispatch".into());
        }
        let &(start, len, offset) = self.layers.get(layer).ok_or("invalid Gyro layer")?;
        let mut x: Vec<f32> = inputs.iter().flat_map(|v| v.iter().copied()).collect();
        for row in x.chunks_exact_mut(2560) {
            rotate(row, &self.signs)
        }
        let ids: Vec<_> = tops.iter().flatten().map(|p| p.0 as u32).collect();
        let mut y = vec![0f32; n * 10 * 2560];
        // All dispatches complete before returning. Drop releases no-copy buffers before the mapping.
        if unsafe {
            gyro_eval(
                self.obj,
                layer,
                self.weights[start..].as_ptr(),
                len,
                offset.as_ptr(),
                x.as_ptr(),
                ids.as_ptr(),
                n,
                y.as_mut_ptr(),
            )
        } == 0
        {
            return Err("Gyro Metal dispatch failed".into());
        }
        for (i, chunk) in y.chunks_exact(2560).enumerate() {
            for (v, a) in output[i / 10].iter_mut().zip(chunk) {
                *v += a * tops[i / 10][i % 10].1;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn signed_rotation_is_orthogonal_per_block() {
        let mut x: Vec<_> = (0..256).map(|i| i as f32 - 113.).collect();
        let original = x.clone();
        let mut signs = [1.; 256];
        for j in (0..256).step_by(3) {
            signs[j] = -1.;
        }
        rotate(&mut x, &signs);
        rotate(&mut x, &[1.; 256]);
        for i in 0..256 {
            assert!((x[i] * signs[i] - original[i]).abs() < 0.0001);
        }
    }
    #[test]
    fn invalid_gyro_shape_fails_before_mapping() {
        let cfg = serde_json::json!({"text_config":{"model_type":"qwen38_flash_next_text","num_experts":256}});
        assert!(matches!(Gyro::open(Path::new("."),&cfg),Err(s) if s.contains("unsupported")));
    }
    #[test]
    #[ignore = "set IR_GYRO_DIR to an imported local Gyro-M checkpoint"]
    fn metal_matches_scalar() {
        let root = std::env::var_os("IR_GYRO_DIR").unwrap();
        let dir = Path::new(&root);
        let cfg: Value =
            serde_json::from_slice(&fs::read(dir.join("config.json")).unwrap()).unwrap();
        let g = Gyro::open(dir, &cfg).unwrap().unwrap();
        let lut = fs::read(dir.join("codebook.bin")).unwrap();
        let signs: Vec<_> = fs::read(dir.join("signs.bin")).unwrap()[..2560]
            .chunks_exact(4)
            .map(|v| f32::from_le_bytes(v.try_into().unwrap()))
            .collect();
        let f = |v: &[u8]| half::f16::from_le_bytes([v[0], v[1]]).to_f32();
        let layer = 47;
        let dot = |matrix: usize, id: usize, row: usize, x: &[f32]| {
            let off = cfg["gyro"]["layers"][layer][matrix].as_u64().unwrap() as usize
                + id * 435200
                + row * x.len() / 128 * 34;
            let mut sum = 0f64;
            for (i, &v) in x.iter().enumerate() {
                let block = &g.weights[off + i / 128 * 34..];
                let t = i % 128 / 4;
                let state =
                    (((block[2 + (t + 31) % 32] as u32) << 8) | block[t + 2] as u32) & 32767;
                let hash = state.wrapping_mul(0x9e3779b1);
                let idx = if i % 4 < 2 {
                    hash >> 21
                } else {
                    (hash >> 10) & 2047
                };
                sum += (v * f(block) * f(&lut[idx as usize * 4 + i % 2 * 2..])) as f64;
            }
            sum as f32
        };
        let x: Vec<_> = (0..2560)
            .map(|j| ((j * 119 % 541) as f32 - 270.) / 270.)
            .collect();
        let mut out = vec![vec![0.; 2560]; 2];
        let routes: Vec<Vec<_>> = [0, 502]
            .into_iter()
            .map(|base| (0..10).map(|j| (base + j, 0.1)).collect())
            .collect();
        g.apply(layer, &[&x, &x], &routes, &mut out).unwrap();
        let mut bad = routes.clone();
        bad[0][0].0 = 512;
        assert!(g.apply(layer, &[&x, &x], &bad, &mut out).is_err());
        let mut x = x;
        rotate(&mut x, &g.signs);
        for (i, route) in routes.iter().enumerate() {
            let mut expected = [0.; 4];
            for &(id, p) in route {
                let mut mid: Vec<f32> = (0..640)
                    .map(|r| {
                        let a = dot(0, id, r, &x);
                        a / (1. + (-a).exp()) * dot(1, id, r, &x)
                    })
                    .collect();
                rotate(&mut mid, &signs);
                for (j, r) in [0, 51, 1991, 2559].into_iter().enumerate() {
                    expected[j] += p * dot(2, id, r, &mid);
                }
            }
            for (j, r) in [0, 51, 1991, 2559].into_iter().enumerate() {
                let y = out[i][r];
                assert!(
                    (y - expected[j]).abs() < 0.0001 * (1. + expected[j].abs()),
                    "{y} vs {}",
                    expected[j]
                );
            }
        }
    }
}
