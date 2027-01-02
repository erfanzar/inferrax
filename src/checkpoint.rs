//! Read-only SafeTensors access. Keep the packed shards file-backed and slice only
//! the requested projection, expert or embedding row.
use crate::experts::{ExpertCache, ExpertStats, Payload};
use crate::linear::{Affine, Input, Linear, Packed, Projection};
use crate::prism::Prism;
use crate::quant::{ActQuantMode, QuantFormat, QuantMatrix};
use half::{bf16, f16};
use memmap2::{Mmap, MmapOptions};
use safetensors::{Dtype, SafeTensors};
use serde_json::Value;
use std::borrow::Cow;
use std::cell::{Cell, OnceCell, RefCell};
use std::collections::{BTreeSet, HashMap};
use std::fs::File;
use std::ops::Range;
use std::os::unix::io::AsRawFd;
use std::path::{Component, Path, PathBuf};

unsafe extern "C" {
    pub(crate) fn emlx_rdadvise_batch(fds: *const i32, offs: *const i64, lens: *const i32, count: usize);
}
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT_SHARED_ID: AtomicU64 = AtomicU64::new(1);

struct Entry {
    shard: usize,
    range: Range<usize>,
    dtype: Dtype,
    shape: Vec<usize>,
    rax_quant: Option<crate::rax::RaxQuantMeta>,
    affine: OnceCell<Box<AffineLayout>>,
    native_quant: OnceCell<Box<NativeQuantLayout>>,
    fractional_q4: OnceCell<Box<FractionalQ4Layout>>,
    packed: OnceCell<Packed>,
    quant_meta: OnceCell<(QuantFormat, f32)>,
    decoded: OnceCell<Box<[f32]>>,
}

struct FractionalQ4Layout {
    cols: usize,
    group: usize,
    dtype: Dtype,
    scales: (usize, Range<usize>),
    offsets: (usize, Range<usize>),
}

struct NativeQuantLayout {
    format: QuantFormat,
    cols: usize,
    scales: (usize, Range<usize>),
    tensor_scale: f32,
    expert_scales: Vec<f32>,
}

// Store only the validated locations, never a borrow into the checkpoint or
// a selected plane. Scales and biases can each reside in a different shard.
struct AffineLayout {
    bits: usize,
    group: usize,
    dtype: Dtype,
    scales: (usize, Range<usize>),
    biases: (usize, Range<usize>),
    /// F16 scale/bias params converted to BF16 once at layout build
    /// (8-bit MLX exports store them as F16; GPU affine kernels decode BF16).
    conv_scales: Option<Box<[u8]>>,
    conv_biases: Option<Box<[u8]>>,
}

/// KV cache storage precision for GQA / attention layers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvCacheMode {
    Fp32,
    Fp16,
    Int8,
}

impl KvCacheMode {
    pub fn name(self) -> &'static str {
        match self {
            Self::Fp32 => "fp32",
            Self::Fp16 => "fp16",
            Self::Int8 => "int8",
        }
    }

    pub fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "fp16" | "f16" | "half" => Ok(Self::Fp16),
            "fp32" | "f32" | "float" => Ok(Self::Fp32),
            "int8" | "i8" | "q8" => Ok(Self::Int8),
            _ => Err(format!("invalid --kv-cache value: {s} (expected fp16, fp32, or int8)")),
        }
    }
}

/// The files in a checkpoint directory must remain unchanged while it is open.
pub struct Checkpoint {
    pub(crate) gyro: Option<crate::gyro::Gyro>,
    dir: PathBuf,
    pub(crate) config: Value,
    eos: Vec<u32>,
    // Zero-copy Metal wrappers around mmap'd shard ranges; declared BEFORE `shards`
    // so Rust's top-to-bottom drop order releases every MTLBuffer before munmap.
    mmap_metal: RefCell<HashMap<(usize, usize, usize), Packed>>,
    shards: Vec<Shard>,
    sources: Vec<File>,
    shard_paths: Vec<Option<PathBuf>>,
    prefetched_pages: RefCell<Vec<Vec<u64>>>,
    experts: Option<RefCell<ExpertCache>>,
    shared_budget: usize,
    shared_used: Cell<usize>,
    shared_id: u64,
    shared_generation: u64,
    kv_cache: KvCacheMode,
    target_quant: Option<QuantFormat>,
    quant_lm_head: bool,
    act_quant: ActQuantMode,
    sampling_defaults: crate::SamplingParams,
    entries: Vec<Entry>,
    entry_index: HashMap<String, usize>,
    entry_names: Vec<String>,
    aux_buffers: RefCell<HashMap<String, Rc<Packed>>>,
    qwen4_template: RefCell<Option<Rc<crate::qwen4::Qwen4Template>>>,
    mtp_path: Option<PathBuf>,
    dspark_format: QuantFormat,
    dspark_model: RefCell<Option<Rc<crate::dspark::DsparkModel>>>,
    lora: Option<crate::lora::LoraAdapter>,
    lora_gpu: RefCell<Option<Rc<crate::ops::OpsBuffer>>>,
    resident_mtp_cache: RefCell<HashMap<String, Rc<dyn std::any::Any>>>,
    prism: Option<Prism>,
    gpu: OnceCell<Linear>,
    is_rax: bool,
    is_standalone_file: bool,
    rax_default_quant: Option<String>,
    rax_assets: HashMap<String, Vec<u8>>,
}

fn json(path: &Path) -> Result<Value, String> {
    let file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    if file.metadata().map_err(|e| e.to_string())?.len() > 64 << 20 {
        return Err(format!("oversized metadata: {}", path.display()));
    }
    serde_json::from_reader(std::io::BufReader::new(file))
        .map_err(|e| format!("{}: {e}", path.display()))
}

fn floats(dtype: Dtype, bytes: &[u8]) -> Result<Vec<f32>, String> {
    if bytes.len() > 64 << 20 {
        return Err("oversized auxiliary tensor; use a projection or row lookup".into());
    }
    let result: Vec<f32> = match dtype {
        Dtype::F32 => bytes.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect(),
        Dtype::BF16 => bytes.chunks_exact(2).map(|b| bf16::from_le_bytes([b[0], b[1]]).to_f32()).collect(),
        Dtype::F16 => bytes.chunks_exact(2).map(|b| f16::from_le_bytes([b[0], b[1]]).to_f32()).collect(),
        _ => return Err(format!("expected float tensor, found {dtype:?}")),
    };
    if !crate::linear::all_finite(&result) {
        return Err("non-finite checkpoint values".into());
    }
    Ok(result)
}

#[derive(Clone, Copy)]
pub(crate) struct NativeQuant<'a> {
    pub format: QuantFormat,
    pub scales: &'a [u8],
    pub tensor_scale: f32,
}

#[derive(Clone, Copy)]
pub(crate) struct FractionalQ4<'a> {
    pub group: usize,
    pub dtype: Dtype,
    pub scales: &'a [u8],
    pub offsets: &'a [u8],
}

#[derive(Clone, Copy)]
pub(crate) struct Matrix<'a> {
    pub rows: usize,
    pub packed: Option<&'a Packed>,
    pub quant: Option<(QuantFormat, f32)>,
    pub native_quant: Option<NativeQuant<'a>>,
    pub fractional_q4: Option<FractionalQ4<'a>>,
    pub width: usize,
    pub dtype: Dtype,
    pub data: &'a [u8],
    pub affine: Option<Affine<'a>>,
}

/// A selected expert (or dense block) and just the rows that use its weights.
pub(crate) struct SwiGlu<'a> {
    pub names: [String; 3],
    pub expert: Option<usize>,
    pub inputs: Vec<&'a [f32]>,
}

struct Prepared<'a> {
    matrix: Matrix<'a>,
    cached: Option<Rc<Payload>>,
    transient: Option<Packed>,
}

impl Prepared<'_> {
    fn view(&self) -> Matrix<'_> {
        let mut m = self.matrix;
        if let Some(pk) = &self.transient {
            m.packed = Some(pk);
            if let Some(q) = pk.quant {
                m.quant = Some(q);
            }
            return m;
        }
        if let Some(bytes) = &self.cached {
            m.packed = bytes.packed();
            // Direct Metal buffers may have lane-transposed nibbles. A split
            // projection must stage the original checkpoint layout instead.
            if m.packed.is_some() { return m; }
            let (weights, params) = bytes.split_at(m.data.len());
            m.data = weights;
            if let Some(q) = &mut m.affine {
                (q.scales, q.biases) = params.split_at(q.scales.len());
            }
        }
        m
    }
}

/// Convert F16 affine scale/bias parameters to BF16 so CPU fast paths and GPU
/// affine kernels decode a single BF16 convention without silent corruption.
fn f16_params_to_bf16(bytes: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(bytes.len());
    for c in bytes.chunks_exact(2) {
        let v = f16::from_le_bytes([c[0], c[1]]).to_f32();
        out.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
    }
    out
}

/// Checkpoint byte storage: file-backed mmaps for shard files plus owned buffers
/// synthesized by `apply_flat_layout_compat` for split-projection fusions.
enum Shard {
    Mapped(Mmap),
    Owned(Vec<u8>),
}

impl Shard {
    fn bytes(&self) -> &[u8] {
        match self {
            Shard::Mapped(m) => &m[..],
            Shard::Owned(v) => v.as_slice(),
        }
    }

    fn len(&self) -> usize {
        self.bytes().len()
    }
}

/// Layout compatibility for Mistral Large 5 checkpoints exported with flat
/// tensor names: aliases flat names to native loader keys and materializes
/// fused projections (`wqkv_gate`, `qkv_proj`, `conv1d.weight`, `w_decay_beta.weight`)
/// in the exact row order expected by the Metal kernels. No-op on native layouts.
fn apply_flat_layout_compat(
    entries: &mut Vec<Entry>,
    entry_index: &mut HashMap<String, usize>,
    entry_names: &mut Vec<String>,
    shards: &mut Vec<Shard>,
) -> Result<(), String> {
    const L0_MARKER: &str = "language_model.model.layers.0.attn_read_logit";
    const L0_NATIVE: &str = "language_model.model.layers.0.attention_wide_residual.read_logit";
    if entry_index.contains_key(L0_NATIVE) || !entry_index.contains_key(L0_MARKER) {
        return Ok(());
    }
    const P: &str = "language_model.model.layers.";
    let mut layers: Vec<usize> = entry_names
        .iter()
        .filter_map(|n| n.strip_prefix(P))
        .filter_map(|r| r.split_once('.'))
        .filter_map(|(n, _)| n.parse::<usize>().ok())
        .collect();
    layers.sort_unstable();
    layers.dedup();

    let mut aliases: Vec<(String, String)> = Vec::new();
    for &i in &layers {
        let b = format!("{P}{i}");
        let a = format!("{b}.self_attn");
        let m = format!("{b}.mlp");
        for (suffix, flat) in [
            ("attention_wide_residual.read_logit", "attn_read_logit"),
            ("attention_wide_residual.write_logit", "attn_write_logit"),
            ("attention_wide_residual.retention_logit", "attn_ret_logit"),
            ("ffn_wide_residual.read_logit", "ffn_read_logit"),
            ("ffn_wide_residual.write_logit", "ffn_write_logit"),
            ("ffn_wide_residual.retention_logit", "ffn_ret_logit"),
        ] {
            aliases.push((format!("{b}.{suffix}"), format!("{b}.{flat}")));
        }
        aliases.extend([
            (format!("{b}.input_layernorm.weight"), format!("{b}.input_layernorm_weight")),
            (format!("{b}.post_attention_layernorm.weight"), format!("{b}.post_attention_layernorm_weight")),
            (format!("{a}.o_norm.weight"), format!("{a}.o_norm_weight")),
            (format!("{a}.o_proj.weight"), format!("{a}.wo.weight")),
            (format!("{a}.o_proj.scales"), format!("{a}.wo.scales")),
            (format!("{a}.o_proj.biases"), format!("{a}.wo.biases")),
            (format!("{m}.shortcut_wide_residual.read_logit"), format!("{m}.shortcut_read_logit")),
            (format!("{m}.shortcut_norm.weight"), format!("{m}.shortcut_norm_weight")),
            (format!("{m}.routed_expert_norm.weight"), format!("{m}.routed_norm_weight")),
            (format!("{m}.gate.weight"), format!("{m}.gate_weight")),
            (format!("{m}.routed_expert_up_proj.weight"), format!("{m}.up_proj.weight")),
            (format!("{m}.routed_expert_up_proj.scales"), format!("{m}.up_proj.scales")),
            (format!("{m}.routed_expert_up_proj.biases"), format!("{m}.up_proj.biases")),
            (format!("{m}.routed_expert_down_proj.weight"), format!("{m}.down_proj.weight")),
            (format!("{m}.routed_expert_down_proj.scales"), format!("{m}.down_proj.scales")),
            (format!("{m}.routed_expert_down_proj.biases"), format!("{m}.down_proj.biases")),
            (format!("{m}.switch_mlp.w1.weight"), format!("{m}.experts_w1.weight")),
            (format!("{m}.switch_mlp.w1.scales"), format!("{m}.experts_w1.scales")),
            (format!("{m}.switch_mlp.w1.biases"), format!("{m}.experts_w1.biases")),
            (format!("{m}.switch_mlp.w2.weight"), format!("{m}.experts_w2.weight")),
            (format!("{m}.switch_mlp.w2.scales"), format!("{m}.experts_w2.scales")),
            (format!("{m}.switch_mlp.w2.biases"), format!("{m}.experts_w2.biases")),
            (format!("{m}.shared_experts.w1.weight"), format!("{m}.shared_w1.weight")),
            (format!("{m}.shared_experts.w1.scales"), format!("{m}.shared_w1.scales")),
            (format!("{m}.shared_experts.w1.biases"), format!("{m}.shared_w1.biases")),
            (format!("{m}.shared_experts.w2.weight"), format!("{m}.shared_w2.weight")),
            (format!("{m}.shared_experts.w2.scales"), format!("{m}.shared_w2.scales")),
            (format!("{m}.shared_experts.w2.biases"), format!("{m}.shared_w2.biases")),
            (format!("{a}.indexer.q_input_norm.weight"), format!("{a}.idx_q_norm_w")),
            (format!("{a}.indexer.q_input_norm.bias"), format!("{a}.idx_q_norm_b")),
            (format!("{a}.indexer.k_norm.weight"), format!("{a}.idx_k_norm_w")),
            (format!("{a}.indexer.k_norm.bias"), format!("{a}.idx_k_norm_b")),
            (format!("{a}.indexer.wq_b.weight"), format!("{a}.idx_wq_b.weight")),
            (format!("{a}.indexer.wq_b.scales"), format!("{a}.idx_wq_b.scales")),
            (format!("{a}.indexer.wq_b.biases"), format!("{a}.idx_wq_b.biases")),
            (format!("{a}.indexer.wk.weight"), format!("{a}.idx_wk.weight")),
            (format!("{a}.indexer.wk.scales"), format!("{a}.idx_wk.scales")),
            (format!("{a}.indexer.wk.biases"), format!("{a}.idx_wk.biases")),
            (format!("{a}.indexer.weights_proj.weight"), format!("{a}.idx_weights_proj.weight")),
        ]);
    }
    aliases.extend([
        ("language_model.model.norm.weight".to_string(), "language_model.norm_weight".to_string()),
        (
            "language_model.model.wide_residual_readout.read_logit".to_string(),
            "language_model.wide_readout_logit".to_string(),
        ),
    ]);
    for (native, flat) in aliases {
        if let Some(&id) = entry_index.get(&flat) {
            entry_index.entry(native).or_insert(id);
        }
    }

    let mut fusions: Vec<(String, Vec<String>, bool)> = Vec::new();
    for &i in &layers {
        let b = format!("{P}{i}");
        let a = format!("{b}.self_attn");
        let linear = entry_index.contains_key(&format!("{a}.q_conv1d_weight"));
        if linear {
            for s in ["weight", "scales", "biases"] {
                fusions.push((format!("{a}.wqkv_gate.{s}"), vec![
                    format!("{a}.wq.{s}"),
                    format!("{a}.wk.{s}"),
                    format!("{a}.wv.{s}"),
                    format!("{a}.wo_gate.{s}"),
                ], false));
            }
            fusions.push((format!("{a}.conv1d.weight"), vec![
                format!("{a}.q_conv1d_weight"),
                format!("{a}.k_conv1d_weight"),
                format!("{a}.v_conv1d_weight"),
            ], true));
            fusions.push((format!("{a}.w_decay_beta.weight"), vec![
                format!("{a}.w_decay.weight"),
                format!("{a}.w_beta.weight"),
            ], false));
        } else {
            for s in ["weight", "scales", "biases"] {
                fusions.push((format!("{a}.qkv_proj.{s}"), vec![
                    format!("{a}.wq.{s}"),
                    format!("{a}.wk.{s}"),
                    format!("{a}.wv.{s}"),
                ], false));
            }
        }
    }
    for (native, parts, conv3d) in fusions {
        if entry_index.contains_key(&native) {
            continue;
        }
        let Some(ids): Option<Vec<usize>> = parts.iter().map(|p| entry_index.get(p).copied()).collect() else {
            continue;
        };
        let first = &entries[ids[0]];
        let dtype = first.dtype;
        let mut rows = 0usize;
        let mut bytes = Vec::new();
        let tail: Vec<usize> = first.shape[1..].to_vec();
        for &id in &ids {
            let e = &entries[id];
            if e.dtype != dtype || e.shape[1..] != tail[..] {
                return Err(format!("flat-layout fusion {native}: part dtype/shape mismatch"));
            }
            rows += e.shape[0];
            bytes.extend_from_slice(&shards[e.shard].bytes()[e.range.clone()]);
        }
        let mut shape = vec![rows];
        shape.extend(tail);
        if conv3d {
            shape.push(1);
        }
        let shard = shards.len();
        let range = 0..bytes.len();
        shards.push(Shard::Owned(bytes));
        let id = entries.len();
        entries.push(Entry {
            shard,
            range,
            dtype,
            shape,
            rax_quant: None,
            packed: OnceCell::new(),
            quant_meta: OnceCell::new(),
            native_quant: OnceCell::new(),
            fractional_q4: OnceCell::new(),
            affine: OnceCell::new(),
            decoded: OnceCell::new(),
        });
        entry_names.push(native.clone());
        entry_index.insert(native, id);
    }
    Ok(())
}

impl Checkpoint {
    /// Map a trusted local checkpoint. Does not execute checkpoint code.
    ///
    /// # Safety
    /// The caller must ensure that no process modifies or truncates the mapped
    /// SafeTensors files during this call or until the checkpoint is dropped.
    /// A private file mapping does not give a snapshot of the underlying files.
    pub unsafe fn open(dir: &Path) -> Result<Self, String> {
        if crate::rax::is_rax_path(dir) {
            return unsafe { Self::open_rax(dir) };
        }
        let config = json(&dir.join("config.json"))?;
        let index = dir.join("model.safetensors.index.json");
        let mut files = BTreeSet::new();
        let mut mapping = HashMap::new();
        if index.try_exists().map_err(|e| e.to_string())? {
            let index = json(&index)?;
            let map = index["weight_map"].as_object().filter(|m| !m.is_empty())
                .ok_or("missing or empty SafeTensors weight_map")?;
            for (tensor, file) in map {
                let file = file.as_str().ok_or("invalid shard name")?;
                let mut components = Path::new(file).components();
                if !matches!(components.next(), Some(Component::Normal(_)))
                    || components.next().is_some() || !file.ends_with(".safetensors")
                {
                    return Err(format!("invalid shard name: {file}"));
                }
                mapping.insert(tensor.clone(), file.to_owned());
                files.insert(file.to_owned());
            }
        } else {
            files.insert("model.safetensors".to_owned());
        }
        let mut entries = Vec::new();
        let mut entry_index = HashMap::new();
        let mut entry_names = Vec::new();
        let mut shards = Vec::new();
        let mut sources = Vec::new();
        let mut shard_paths = Vec::new();
        for file in files {
            let path = dir.join(&file);
            // Follow symlinks (e.g. Hugging Face hub `snapshots/<rev> -> ../../blobs/<hash>`)
            // and check `fstat` on the open descriptor to ensure the target is a regular file.
            let source = File::open(&path).map_err(|e| format!("{file}: {e}"))?;
            let meta = source.metadata().map_err(|e| format!("{file}: {e}"))?;
            if !meta.is_file() || meta.len() < 8 {
                return Err(format!("not a regular SafeTensors file: {file}"));
            }
            // SAFETY: immutable model shards, mapped shared read-only so clean
            // file-cache pages can be invalidated after GPU packing. The map
            // is retained for every range, and no raw view escapes Checkpoint.
            let mmap = unsafe { MmapOptions::new().map(&source) }
                .map_err(|e| format!("mapping {file}: {e}"))?;
            let tensors = SafeTensors::deserialize(&mmap).map_err(|e| format!("{file}: {e}"))?;
            for (name, tensor) in tensors.tensors() {
                if !mapping.is_empty() && mapping.get(&name) != Some(&file) {
                    return Err(format!("unexpected tensor {name} in {file}"));
                }
                let data = tensor.data();
                let start = data.as_ptr() as usize - mmap.as_ptr() as usize;
                let entry = Entry {
                    shard: shards.len(), range: start..start + data.len(),
                    dtype: tensor.dtype(), shape: tensor.shape().to_vec(), rax_quant: None,
                    packed: OnceCell::new(),
                    quant_meta: OnceCell::new(), native_quant: OnceCell::new(),
                    fractional_q4: OnceCell::new(),
                    affine: OnceCell::new(), decoded: OnceCell::new(),
                };
                let idx = entries.len();
                if entry_index.insert(name.clone(), idx).is_some() {
                    return Err(format!("duplicate tensor {name}"));
                }
                entry_names.push(name);
                entries.push(entry);
            }
            shards.push(Shard::Mapped(mmap));
            sources.push(source);
            shard_paths.push(Some(path));
        }
        if entries.is_empty() || (!mapping.is_empty() && mapping.len() != entries.len()) {
            return Err("missing tensor(s) in SafeTensors checkpoint".into());
        }
        // Optional DeepSeek-V4.1 JANGHT DSpark MTP sidecar (`dspark/dspark.safetensors`).
        if !entry_index.contains_key("mtp.0.main_proj.weight")
            && !entry_index.contains_key("language_model.mtp.0.main_proj.weight")
        {
            let dspark_dir = config
                .get("runtime")
                .and_then(|r| r.get("dspark_dir"))
                .and_then(Value::as_str)
                .unwrap_or("dspark");
            let mut comps = Path::new(dspark_dir).components();
            if matches!(comps.next(), Some(Component::Normal(_))) && comps.next().is_none() {
                let dspark_path = dir.join(dspark_dir).join("dspark.safetensors");
                if dspark_path.is_file() {
                    let source = File::open(&dspark_path)
                        .map_err(|e| format!("{}/dspark.safetensors: {e}", dspark_dir))?;
                    let meta = source
                        .metadata()
                        .map_err(|e| format!("{}/dspark.safetensors: {e}", dspark_dir))?;
                    if meta.is_file() && meta.len() >= 8 {
                        // SAFETY: immutable sidecar shard mapped privately read-only for Checkpoint lifetime.
                        let mmap = unsafe { MmapOptions::new().map(&source) }
                            .map_err(|e| format!("mapping {}/dspark.safetensors: {e}", dspark_dir))?;
                        let tensors = SafeTensors::deserialize(&mmap)
                            .map_err(|e| format!("{}/dspark.safetensors: {e}", dspark_dir))?;
                        let shard_idx = shards.len();
                        for (name, tensor) in tensors.tensors() {
                            let data = tensor.data();
                            let start = data.as_ptr() as usize - mmap.as_ptr() as usize;
                            let entry = Entry {
                                shard: shard_idx,
                                range: start..start + data.len(),
                                dtype: tensor.dtype(),
                                shape: tensor.shape().to_vec(),
                                rax_quant: None,
                                packed: OnceCell::new(),
                                quant_meta: OnceCell::new(),
                                native_quant: OnceCell::new(),
                                fractional_q4: OnceCell::new(),
                                affine: OnceCell::new(),
                                decoded: OnceCell::new(),
                            };
                            let idx = entries.len();
                            if entry_index.insert(name.clone(), idx).is_some() {
                                return Err(format!("duplicate tensor {name} in {dspark_dir}/dspark.safetensors"));
                            }
                            entry_names.push(name);
                            entries.push(entry);
                        }
                        shards.push(Shard::Mapped(mmap));
                        sources.push(source);
                        shard_paths.push(Some(dspark_path));
                    }
                }
            }
        }
        let prism = (config["model_type"] == "prism_hadamard_qwen35")
            .then(|| Prism::load(dir)).transpose()?;
        let generation = dir.join("generation_config.json");
        let gen_cfg = if generation.try_exists().map_err(|e| e.to_string())? {
            json(&generation)?
        } else { Value::Null };
        let eos = [&gen_cfg, &config, &config["text_config"]].into_iter()
            .find_map(|v| v.get("eos_token_id").filter(|item| !item.is_null()));
        let eos = match eos {
            Some(Value::Array(ids)) => ids.as_slice(),
            Some(id) => std::slice::from_ref(id),
            None => &[],
        }.iter().map(|v| v.as_u64().and_then(|n| u32::try_from(n).ok()).ok_or("invalid eos_token_id"))
            .collect::<Result<Vec<_>, _>>()?;
        apply_flat_layout_compat(
            &mut entries,
            &mut entry_index,
            &mut entry_names,
            &mut shards,
        )?;
        let sampling_defaults = crate::SamplingParams::from_generation_config(
            if gen_cfg.is_null() { &config["generation_config"] } else { &gen_cfg });
        let auto_mtp = config
            .get("mtp_config")
            .is_some_and(Value::is_object)
            .then(|| crate::dspark::resolve_mtp_file(dir))
            .flatten();
        Ok(Self { gyro: crate::gyro::Gyro::open(dir, &config)?, dir: dir.to_path_buf(), config, eos, entries, entry_index, entry_names, aux_buffers: RefCell::new(HashMap::new()),
            qwen4_template: RefCell::new(None),
            mtp_path: auto_mtp,
            dspark_format: QuantFormat::MxFp8,
            dspark_model: RefCell::new(None),
            lora: None,
            lora_gpu: RefCell::new(None),
            resident_mtp_cache: RefCell::new(HashMap::new()),
            mmap_metal: RefCell::new(HashMap::new()),
            shards, sources, shard_paths, prefetched_pages: RefCell::new(Vec::new()), experts: None, prism, gpu: OnceCell::new(),
            shared_budget: 0, shared_used: Cell::new(0),
            shared_id: NEXT_SHARED_ID.fetch_add(1, Ordering::Relaxed), shared_generation: 0,
            kv_cache: KvCacheMode::Fp32, target_quant: None, quant_lm_head: false, act_quant: ActQuantMode::Auto,
            sampling_defaults, is_rax: false, is_standalone_file: false, rax_default_quant: None, rax_assets: HashMap::new() })
    }

    unsafe fn open_rax(path: &Path) -> Result<Self, String> {
        // SAFETY: caller upholds immutability contract on mapped .rax shards.
        let reader = unsafe { crate::rax::RaxReader::open(path) }?;
        let parts = reader.into_checkpoint_parts()?;
        let config = parts.config;
        let gen_cfg = parts.generation_config;
        let dir = parts.dir;
        let eos = [&gen_cfg, &config, &config["text_config"]]
            .into_iter()
            .find_map(|v| v.get("eos_token_id").filter(|item| !item.is_null()));
        let eos = match eos {
            Some(Value::Array(ids)) => ids.as_slice(),
            Some(id) => std::slice::from_ref(id),
            None => &[],
        }
        .iter()
        .map(|v| {
            v.as_u64()
                .and_then(|n| u32::try_from(n).ok())
                .ok_or("invalid eos_token_id")
        })
        .collect::<Result<Vec<_>, _>>()?;
        let mut entries = Vec::with_capacity(parts.entries.len());
        let mut entry_index = HashMap::with_capacity(parts.entries.len());
        let mut entry_names = Vec::with_capacity(parts.entries.len());
        for e in parts.entries {
            let idx = entries.len();
            if entry_index.insert(e.name.clone(), idx).is_some() {
                return Err(format!("duplicate tensor {}", e.name));
            }
            entry_names.push(e.name);
            entries.push(Entry {
                shard: e.shard,
                range: e.range,
                dtype: e.dtype,
                shape: e.shape,
                rax_quant: e.rax_quant,
                affine: OnceCell::new(),
                native_quant: OnceCell::new(),
                fractional_q4: OnceCell::new(),
                packed: OnceCell::new(),
                quant_meta: OnceCell::new(),
                decoded: OnceCell::new(),
            });
        }
        if entries.is_empty() {
            return Err("empty .rax checkpoint".into());
        }
        let prism = if config["model_type"] == "prism_hadamard_qwen35" {
            if let Some(hbytes) = parts.assets.get("hadamard.json") {
                Some(Prism::load_from_bytes(&config, hbytes)?)
            } else if !parts.is_standalone_file {
                Some(Prism::load(&dir)?)
            } else {
                return Err("Prism .rax checkpoint missing embedded hadamard.json asset".into());
            }
        } else {
            None
        };
        let sampling_defaults = crate::SamplingParams::from_generation_config(
            if gen_cfg.is_null() { &config["generation_config"] } else { &gen_cfg });
        let auto_mtp = (!parts.is_standalone_file
            && config.get("mtp_config").is_some_and(Value::is_object))
            .then(|| crate::dspark::resolve_mtp_file(&dir))
            .flatten();
        Ok(Self {
            dir,
            gyro: None,
            config,
            eos,
            entries,
            entry_index,
            entry_names,
            aux_buffers: RefCell::new(HashMap::new()),
            qwen4_template: RefCell::new(None),
            mtp_path: auto_mtp,
            dspark_format: QuantFormat::MxFp8,
            dspark_model: RefCell::new(None),
            lora: None,
            lora_gpu: RefCell::new(None),
            resident_mtp_cache: RefCell::new(HashMap::new()),
            mmap_metal: RefCell::new(HashMap::new()),
            shards: parts.shards.into_iter().map(Shard::Mapped).collect(),
            shard_paths: vec![None; parts.sources.len()],
            sources: parts.sources,
            prefetched_pages: RefCell::new(Vec::new()),
            experts: None,
            prism,
            gpu: OnceCell::new(),
            shared_budget: 0,
            shared_used: Cell::new(0),
            shared_id: NEXT_SHARED_ID.fetch_add(1, Ordering::Relaxed),
            shared_generation: 0,
            kv_cache: KvCacheMode::Fp32,
            target_quant: None,
            quant_lm_head: false,
            act_quant: ActQuantMode::Auto,
            sampling_defaults,
            is_rax: true,
            is_standalone_file: parts.is_standalone_file,
            rax_default_quant: parts.default_quant,
            rax_assets: parts.assets,
        })
    }

    pub fn is_rax(&self) -> bool {
        self.is_rax
    }

    /// Attach a validated PEFT LoRA adapter directory (`adapter_config.json` +
    /// `adapter_model.safetensors`) to this checkpoint for unmerged BF16 execution.
    ///
    /// # Safety
    /// The adapter SafeTensors files in `dir` must remain unchanged while this checkpoint is alive.
    pub unsafe fn load_lora(&mut self, dir: &Path) -> Result<(), String> {
        // SAFETY: caller guarantees adapter shards remain immutable while checkpoint is alive.
        let adapter = unsafe { crate::lora::LoraAdapter::open(dir)? };
        self.lora = Some(adapter);
        *self.lora_gpu.borrow_mut() = None;
        *self.qwen4_template.borrow_mut() = None;
        Ok(())
    }

    /// Return the attached PEFT LoRA adapter, if any.
    pub fn lora(&self) -> Option<&crate::lora::LoraAdapter> {
        self.lora.as_ref()
    }

    pub(crate) fn has_cached_lora_gpu(&self) -> bool {
        self.lora_gpu.borrow().is_some()
    }

    pub(crate) fn cached_lora_gpu<F>(&self, build: F) -> Result<Rc<crate::ops::OpsBuffer>, String>
    where
        F: FnOnce() -> Result<crate::ops::OpsBuffer, String>,
    {
        if let Some(buf) = self.lora_gpu.borrow().as_ref() {
            return Ok(Rc::clone(buf));
        }
        let buf = Rc::new(build()?);
        *self.lora_gpu.borrow_mut() = Some(Rc::clone(&buf));
        Ok(buf)
    }

    /// 256-bit identity for the persistent SSD prefix cache: checkpoint manifest
    /// (canonical config + shard names/sizes + content samples / RAX header),
    /// runtime precision modes (`kv_cache`, `target_quant`, `act_quant`, lm-head
    /// quant, DSpark format, MTP file content), decoder geometry (`context_limit`),
    /// caller flags (e.g. builtin MTP) and the Metal path. Purely content-based
    /// (directory renames preserve hits) while different weights never collide.
    pub fn kv_fingerprint(&self, context_limit: usize, flags: &str) -> crate::kv_store::Fingerprint {
        use std::io::{Read, Seek, SeekFrom};
        const SAMPLE_WIN: usize = 4096;
        let sample_offsets = |len: u64, data_start: Option<u64>| -> Vec<(u64, usize)> {
            if len == 0 {
                return Vec::new();
            }
            let w = SAMPLE_WIN as u64;
            if len <= 6 * w {
                return vec![(0, len as usize)];
            }
            let last = len - w;
            let mut offs = vec![0u64, len / 4, len / 2, (len / 4) * 3, last];
            if let Some(ds) = data_start {
                if ds < len {
                    offs.push(ds.min(last));
                }
            }
            offs.sort_unstable();
            offs.dedup();
            offs.into_iter().map(|o| (o, SAMPLE_WIN)).collect()
        };

        let mut m: Vec<u8> = Vec::new();
        let mut field = |tag: &str, bytes: &[u8]| {
            m.extend_from_slice(&(tag.len() as u64).to_le_bytes());
            m.extend_from_slice(tag.as_bytes());
            m.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
            m.extend_from_slice(bytes);
        };
        field("fp", b"IRXKV-FP-2");
        field("state_rev", &crate::kv_store::KV_STATE_REVISION.to_le_bytes());
        field("crate", env!("CARGO_PKG_VERSION").as_bytes());
        // Sorted keys keep the fingerprint independent of the config file's key order.
        let mut config = self.config.clone();
        config.sort_all_objects();
        field("config", &serde_json::to_vec(&config).unwrap_or_default());
        field("model_type", self.text()["model_type"].as_str().unwrap_or("").as_bytes());
        field("rax", &[self.is_rax as u8, self.is_standalone_file as u8]);
        for (i, src) in self.sources.iter().enumerate() {
            let name = self.shard_paths.get(i).and_then(|p| p.as_ref())
                .and_then(|p| p.file_name()).map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
            let len = src.metadata().map_or(0, |md| md.len());
            field("shard", name.as_bytes());
            field("shard_len", &len.to_le_bytes());
            if let Some(shard) = self.shards.get(i) {
                let mmap = shard.bytes();
                if self.is_rax {
                    // Fixed 128-byte RAX header embeds header_sha256 and payload_sha256.
                    field("rax_hdr", &mmap[..mmap.len().min(128)]);
                } else {
                    // Deterministic content samples across the mmap'd SafeTensors shard
                    // (including the tensor payload start right after the JSON header).
                    let data_start = (mmap.len() >= 8).then(|| {
                        let hlen = u64::from_le_bytes(mmap[..8].try_into().unwrap());
                        hlen.checked_add(8).filter(|&end| end < mmap.len() as u64)
                    }).flatten();
                    for (off, take) in sample_offsets(mmap.len() as u64, data_start) {
                        let s = off as usize;
                        field("shard_sample", &mmap[s..s + take]);
                    }
                }
            }
        }
        field("n_entries", &(self.entries.len() as u64).to_le_bytes());
        let mut sorted: Vec<(&str, &Entry)> = self
            .entry_names
            .iter()
            .zip(&self.entries)
            .map(|(n, e)| (n.as_str(), e))
            .collect();
        sorted.sort_unstable_by_key(|(n, _)| *n);
        for (name, e) in sorted {
            field("t", name.as_bytes());
            field("td", format!("{:?}:{:?}:{}:{}..{}", e.dtype, e.shape, e.shard, e.range.start, e.range.end).as_bytes());
        }
        if let Some(q) = &self.rax_default_quant {
            field("rax_quant", q.as_bytes());
        }
        field("kv_cache", format!("{:?}", self.kv_cache).as_bytes());
        field("target_quant", format!("{:?}", self.target_quant).as_bytes());
        field("act_quant", format!("{:?}", self.act_quant).as_bytes());
        field("quant_lm_head", &[self.quant_lm_head as u8]);
        field("dspark_format", format!("{:?}", self.dspark_format).as_bytes());
        if let Some(p) = &self.mtp_path {
            let name = p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
            field("mtp", name.as_bytes());
            if let Ok(mut f) = File::open(p) {
                if let Ok(md) = f.metadata() {
                    let len = md.len();
                    field("mtp_len", &len.to_le_bytes());
                    let data_start = if len >= 8 {
                        let mut hdr = [0u8; 8];
                        f.read_exact(&mut hdr).ok().and_then(|()| {
                            let hlen = u64::from_le_bytes(hdr);
                            (hlen > 0 && hlen < (64 << 20))
                                .then(|| hlen.checked_add(8).filter(|&end| end < len))
                                .flatten()
                        })
                    } else {
                        None
                    };
                    let mut buf = Vec::new();
                    for (off, take) in sample_offsets(len, data_start) {
                        if f.seek(SeekFrom::Start(off)).is_ok() {
                            buf.resize(take, 0);
                            if f.read_exact(&mut buf).is_ok() {
                                field("mtp_sample", &buf);
                            }
                        }
                    }
                }
            }
        } else {
            field("mtp", b"");
        }
        field("context_limit", &(context_limit as u64).to_le_bytes());
        field("flags", flags.as_bytes());
        if let Some(hbytes) = self.prism.as_ref().and_then(|_| self.asset_bytes("hadamard.json")) {
            field("hadamard", &hbytes);
        }
        if self.config.get("vision_config").is_some_and(Value::is_object) {
            if let Some(pbytes) = self.asset_bytes("preprocessor_config.json") {
                field("vision_preprocessor", &pbytes);
            }
            let vmax = std::env::var("EMLX_VISION_MAX_PIXELS").unwrap_or_default();
            field("vision_max_pixels", vmax.trim().as_bytes());
        }
        // Hash external Engram sidecar files (e.g. DeepSeek-V4.1 JANGHT1.4 FP8 tables +
        // `engram_aux.safetensors`) via bounded header + content samples (never mmap 189 GiB!).
        if !self.is_standalone_file {
            let engram_dir = self
                .config
                .get("runtime")
                .and_then(|r| r.get("engram_dir"))
                .and_then(Value::as_str)
                .unwrap_or("engram");
            let mut comps = Path::new(engram_dir).components();
            let valid_dir = matches!(comps.next(), Some(Component::Normal(_))) && comps.next().is_none();
            let mut has_engram_aux = false;
            if valid_dir {
                let edir = self.dir.join(engram_dir);
                if edir.is_dir() {
                    if let Ok(rd) = std::fs::read_dir(&edir) {
                        let mut paths: Vec<PathBuf> = rd
                            .filter_map(|res| res.ok().map(|e| e.path()))
                            .filter(|p| {
                                p.is_file()
                                    && p.extension().and_then(|s| s.to_str()) == Some("safetensors")
                            })
                            .collect();
                        paths.sort();
                        for ep in paths {
                            let ename = ep
                                .file_name()
                                .map(|n| n.to_string_lossy().into_owned())
                                .unwrap_or_default();
                            if ename == "engram_aux.safetensors" {
                                has_engram_aux = true;
                            }
                            field("engram_file", ename.as_bytes());
                            if let Ok(mut f) = File::open(&ep) {
                                if let Ok(md) = f.metadata() {
                                    let len = md.len();
                                    field("engram_len", &len.to_le_bytes());
                                    let data_start = if len >= 8 {
                                        let mut hdr = [0u8; 8];
                                        f.read_exact(&mut hdr).ok().and_then(|()| {
                                            let hlen = u64::from_le_bytes(hdr);
                                            if hlen > 0 && hlen <= (64 << 20) && hlen.checked_add(8).is_some_and(|e| e <= len) {
                                                let mut hbuf = vec![0u8; hlen as usize];
                                                if f.read_exact(&mut hbuf).is_ok() {
                                                    field("engram_hdr", &hbuf);
                                                }
                                                hlen.checked_add(8).filter(|&end| end < len)
                                            } else {
                                                None
                                            }
                                        })
                                    } else {
                                        None
                                    };
                                    let mut buf = Vec::new();
                                    for (off, take) in sample_offsets(len, data_start) {
                                        if f.seek(SeekFrom::Start(off)).is_ok() {
                                            buf.resize(take, 0);
                                            if f.read_exact(&mut buf).is_ok() {
                                                field("engram_sample", &buf);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            // When Engram is configured without `engram_aux.safetensors`, `EngramRuntime` derives
            // its compressed `token_map` from `tokenizer.json`, so bind its content too.
            let has_engram_cfg = self
                .text()
                .get("engram_layer_ids")
                .or_else(|| self.config.get("engram_layer_ids"))
                .and_then(Value::as_array)
                .is_some_and(|a| !a.is_empty());
            if has_engram_cfg && !has_engram_aux {
                let tok_path = self.dir.join("tokenizer.json");
                if let Ok(mut f) = File::open(&tok_path) {
                    if let Ok(md) = f.metadata() {
                        let len = md.len();
                        field("engram_tok_len", &len.to_le_bytes());
                        let mut buf = Vec::new();
                        for (off, take) in sample_offsets(len, None) {
                            if f.seek(SeekFrom::Start(off)).is_ok() {
                                buf.resize(take, 0);
                                if f.read_exact(&mut buf).is_ok() {
                                    field("engram_tok_sample", &buf);
                                }
                            }
                        }
                    }
                }
            }
        }
        let metal = std::env::var("EMLX_METAL_VERSION").unwrap_or_default();
        field("metal", metal.trim().as_bytes());
        field("q35_cpu", &[std::env::var_os("EMLX_Q35_CPU").is_some() as u8]);
        if let Some(lora) = &self.lora {
            field("lora", format!("{}:{}:{}", lora.default_rank(), lora.dense_count(), lora.moe_count()).as_bytes());
        }
        crate::kv_store::Fingerprint::from_material(&m)
    }

    /// Configure GQA / attention KV cache precision (`Fp32`, `Fp16`, or `Int8`).
    pub fn set_kv_cache(&mut self, mode: KvCacheMode) {
        if self.kv_cache != mode {
            *self.qwen4_template.borrow_mut() = None;
            self.kv_cache = mode;
        }
    }

    pub fn kv_cache(&self) -> KvCacheMode { self.kv_cache }

    /// Store GQA KV caches in FP16 (`half`) instead of FP32, halving KV memory
    /// and long-context attention bandwidth while keeping softmax and accumulation in FP32.
    pub fn set_kv_fp16(&mut self, enabled: bool) {
        self.set_kv_cache(if enabled { KvCacheMode::Fp16 } else { KvCacheMode::Fp32 });
    }

    pub fn kv_fp16(&self) -> bool { self.kv_cache != KvCacheMode::Fp32 }

    /// Quantize eligible target-model shared/dense projections at load time into `fmt`
    /// (e.g. `QuantFormat::NvFp4`, `MxFp4`, `Int8Row`, `Int4Row`). `None` uses on-disk format.
    pub fn set_target_quant(&mut self, fmt: Option<QuantFormat>) {
        if self.target_quant != fmt {
            for entry in &mut self.entries {
                entry.packed.take();
                entry.quant_meta.take();
            }
            *self.qwen4_template.borrow_mut() = None;
            *self.dspark_model.borrow_mut() = None;
        self.resident_mtp_cache.borrow_mut().clear();
            self.shared_used.set(0);
            self.shared_generation = self.shared_generation.wrapping_add(1);
            self.target_quant = fmt;
        }
    }

    pub fn target_quant(&self) -> Option<QuantFormat> { self.target_quant }

    /// Allow 4-bit `--quant` target requantization to also requantize `lm_head`.
    /// Disabled by default so `lm_head` stays at native precision under 4-bit formats
    /// (preserving output logit fidelity at minimal memory cost).
    pub fn set_quant_lm_head(&mut self, enabled: bool) {
        if self.quant_lm_head != enabled {
            for entry in &mut self.entries {
                entry.packed.take();
                entry.quant_meta.take();
            }
            *self.qwen4_template.borrow_mut() = None;
            *self.dspark_model.borrow_mut() = None;
        self.resident_mtp_cache.borrow_mut().clear();
            self.shared_used.set(0);
            self.shared_generation = self.shared_generation.wrapping_add(1);
            self.quant_lm_head = enabled;
        }
    }

    /// Set dynamic activation quantization mode (`Off`, `Auto`, `Int8`, `Fp8`, `MxFp4`).
    pub fn set_act_quant(&mut self, mode: ActQuantMode) {
        let changed = self.act_quant != mode;
        if changed && self.target_quant.is_none()
            && (self.act_quant == ActQuantMode::Int8 || mode == ActQuantMode::Int8)
        {
            for entry in &mut self.entries {
                entry.packed.take();
                entry.quant_meta.take();
            }
            *self.qwen4_template.borrow_mut() = None;
            self.shared_used.set(0);
            self.shared_generation = self.shared_generation.wrapping_add(1);
        }
        self.act_quant = mode;
        if let Some(gpu) = self.gpu.get() {
            gpu.set_act_quant(mode);
        }
    }

    pub fn act_quant(&self) -> ActQuantMode { self.act_quant }

    /// Reset the immutable projection and auxiliary cache. Tensors are admitted in
    /// first-use order, separately from routed experts. Zero disables it.
    pub fn set_shared_cache_bytes(&mut self, bytes: usize) {
        for entry in &mut self.entries {
            entry.packed.take();
            entry.quant_meta.take();
            entry.decoded.take();
        }
        self.aux_buffers.borrow_mut().clear();
        *self.qwen4_template.borrow_mut() = None;
        *self.dspark_model.borrow_mut() = None;
        self.resident_mtp_cache.borrow_mut().clear();
        self.shared_budget = bytes;
        self.shared_used.set(0);
        self.shared_generation = self.shared_generation.wrapping_add(1);
    }

    /// Read a small metadata asset (e.g. `preprocessor_config.json`, `hadamard.json`) from
    /// embedded `.rax` assets first, or from `self.dir` for directory checkpoints.
    pub(crate) fn asset_bytes(&self, name: &str) -> Option<Cow<'_, [u8]>> {
        if let Some(bytes) = self.rax_assets.get(name) {
            return Some(Cow::Borrowed(bytes.as_slice()));
        }
        if !self.is_standalone_file {
            let p = self.dir.join(name);
            if p.is_file() {
                if let Ok(bytes) = std::fs::read(&p) {
                    return Some(Cow::Owned(bytes));
                }
            }
        }
        None
    }

    pub(crate) fn shared_identity(&self) -> (u64, u64) {
        (self.shared_id, self.shared_generation)
    }

    pub(crate) fn qwen4_template(&self) -> Option<Rc<crate::qwen4::Qwen4Template>> {
        self.qwen4_template.borrow().clone()
    }

    pub(crate) fn set_qwen4_template(&self, tpl: Rc<crate::qwen4::Qwen4Template>) {
        *self.qwen4_template.borrow_mut() = Some(tpl);
    }

    /// Retained Metal buffers (including alignment) and decoded auxiliary bytes.
    pub fn shared_cache_bytes(&self) -> usize { self.shared_used.get() }

    /// Snapshot of current and lifetime peak physical memory, RSS, and Metal allocation.
    pub fn memory_stats(&self) -> crate::MemoryStats {
        self.gpu()
            .ok()
            .map_or_else(crate::MemoryStats::current_process, |g| g.memory_stats())
    }

    pub(crate) fn supports_resident_projections(&self) -> bool {
        self.shared_budget != 0 && self.prism.is_none()
    }

    pub(crate) fn expert_cache(&self) -> Option<std::cell::Ref<'_, ExpertCache>> {
        self.experts.as_ref().map(RefCell::borrow).filter(|cache| cache.stable())
    }

    pub(crate) fn slab_expert_cache(&self) -> Option<std::cell::Ref<'_, ExpertCache>> {
        self.experts
            .as_ref()
            .map(RefCell::borrow)
            .filter(|cache| cache.slab_enabled() && cache.budget() >= (64 << 20))
    }

    pub fn preflight_expert_slab(&self) -> Result<(), String> {
        let gpu = self.gpu()?;
        let Some(cache) = &self.experts else {
            return Err("expert cache is disabled (pass --expert-cache-mib >= 64)".into());
        };
        cache.borrow_mut().preflight_slab(gpu)
    }

    /// Return the expert cache budget whenever slab-backed residency is active,
    /// independent of decode's eviction-churn backoff (`stable()`), because
    /// layer-major batched prefill explicitly schedules experts in cache-bounded
    /// groups via `ensure_experts_resident`.
    pub(crate) fn prefill_expert_budget(&self) -> Option<usize> {
        self.experts
            .as_ref()
            .map(RefCell::borrow)
            .filter(|cache| cache.slab_enabled() && cache.budget() >= (64 << 20))
            .map(|cache| cache.budget())
    }

    pub(crate) fn clear_prefill_eviction_backoff(&self) {
        if let Some(cache) = &self.experts {
            cache.borrow_mut().clear_eviction_backoff();
        }
    }

    pub(crate) fn touch_experts_routes(&self, routes: &[crate::linear::attention::Route<'_>]) -> Result<(), String> {
        let gpu = self.gpu()?;
        let selected_buf = gpu.routed_selected_buf();
        let mut cache = self.experts.as_ref().ok_or("missing expert cache")?.borrow_mut();
        let cid = cache.id();
        for route in routes {
            let Some((names, table)) = &route.cache else { continue };
            let ids = &selected_buf[table.selected_start..table.selected_end];
            if ids.is_empty() { continue; }
            if let Some((scid, sgen, slot_map)) = &table.slot_map {
                let cur_gen = [
                    cache.key_generation(&names[0]),
                    cache.key_generation(&names[1]),
                    cache.key_generation(&names[2]),
                ];
                if *scid == cid && *sgen == cur_gen {
                    cache.touch_selected_slots(slot_map, ids)?;
                    continue;
                }
            }
            cache.touch_selected(names, ids)?;
        }
        Ok(())
    }

    /// Open fresh independent shard descriptors (so `F_NOCACHE=1` on streamed expert I/O
    /// never alters the mmap'd `self.sources` open file descriptions).
    pub(crate) fn open_expert_reader_files(&self) -> Result<Vec<File>, String> {
        let mut files = Vec::with_capacity(self.sources.len());
        for (i, src) in self.sources.iter().enumerate() {
            if let Some(Some(path)) = self.shard_paths.get(i) {
                match File::open(path) {
                    Ok(f) => {
                        files.push(f);
                        continue;
                    }
                    Err(_) => {}
                }
            }
            files.push(
                src.try_clone()
                    .map_err(|e| format!("duplicating shard for expert reader: {e}"))?,
            );
        }
        Ok(files)
    }

    /// Limit packed expert bytes, including scheduled reads. Zero restores mmap-only
    /// access. Open fresh file descriptions when available so `F_NOCACHE=1` stays isolated
    /// from mmap'd shard handles.
    pub fn set_expert_cache_bytes(&mut self, bytes: usize) -> Result<(), String> {
        *self.qwen4_template.borrow_mut() = None;
        self.experts = if bytes == 0 {
            None
        } else {
            let files = self.open_expert_reader_files()?;
            Some(RefCell::new(ExpertCache::new(files, bytes)?))
        };
        Ok(())
    }

    pub fn expert_stats(&self) -> Option<ExpertStats> {
        self.experts.as_ref().map(|cache| cache.borrow().stats())
    }

    /// Cumulative command-buffer waits for projections on this checkpoint.
    pub fn metal_waits(&self) -> u64 {
        self.gpu.get().map_or(0, Linear::waits)
    }

    /// Metal grids that projected multiple sequences against one weight tile.
    pub fn batched_dispatches(&self) -> u64 {
        self.gpu.get().map_or(0, Linear::batched_dispatches)
    }

    pub(crate) fn gpu(&self) -> Result<&Linear, String> {
        if self.gpu.get().is_none() {
            let gpu = Linear::new()?;
            gpu.set_act_quant(self.act_quant);
            self.gpu.set(gpu).map_err(|_| "Metal already initialized")?;
        }
        self.gpu.get().ok_or_else(|| "missing Metal device".into())
    }

    pub fn is_eos(&self, token: u32) -> bool {
        self.eos.contains(&token)
    }

    /// Sampling settings the model publishes in `generation_config.json`.
    pub fn sampling_defaults(&self) -> crate::SamplingParams { self.sampling_defaults }

    pub fn eos_ids(&self) -> &[u32] {
        &self.eos
    }

    pub fn text(&self) -> &Value {
        self.config.get("text_config").filter(|v| v.is_object()).unwrap_or(&self.config)
    }

    pub(crate) fn config_model_type(&self) -> Option<&str> {
        self.config.get("model_type").and_then(Value::as_str)
    }

    pub fn summary(&self) -> String {
        let cfg = self.text();
        let mut s = format!("model_type={} text={} layers={} width={} shards={} tensors={} bits={} group={}",
            self.config["model_type"].as_str().unwrap_or("unknown"),
            cfg["model_type"].as_str().unwrap_or("unknown"), cfg["num_hidden_layers"],
            cfg["hidden_size"], self.shards.len(), self.entries.len(),
            self.config["quantization"]["bits"], self.config["quantization"]["group_size"]);
        if self.is_rax {
            s.push_str(" format=rax");
            if let Some(q) = &self.rax_default_quant {
                s.push_str(&format!(" quant={q}"));
            }
        }
        s
    }

    pub fn tensors(&self) -> impl Iterator<Item = (&str, Dtype, &[usize])> {
        self.entry_names.iter().zip(&self.entries).map(|(k, t)| (k.as_str(), t.dtype, t.shape.as_slice()))
    }

    pub fn has(&self, name: &str) -> bool {
        self.entry_index.contains_key(name)
    }

    pub(crate) fn has_matrix(&self, base: &str) -> bool {
        self.has(&format!("{base}.weight")) || self.has(&format!("{base}.weight_packed"))
    }

    pub(crate) fn prism(&self) -> Option<&Prism> {
        self.prism.as_ref()
    }

    pub(crate) fn shared_budget(&self) -> usize {
        self.shared_budget
    }

    /// Drop clean file-backed pages of the mapped model shards without unmapping
    /// them. Weights already packed into Metal shared buffers and ranges wrapped
    /// in zero-copy Metal buffers (`mmap_metal`) are preserved; any remaining
    /// mmap-backed tensor faults back from disk on next use.
    pub fn release_file_cache(&self) {
        #[cfg(unix)]
        unsafe extern "C" {
            fn msync(addr: *mut std::ffi::c_void, len: usize, flags: i32) -> i32;
            fn sysconf(name: i32) -> isize;
        }
        #[cfg(target_os = "macos")]
        const SC_PAGESIZE: i32 = 29;
        #[cfg(all(unix, not(target_os = "macos")))]
        const SC_PAGESIZE: i32 = 30;
        #[cfg(unix)]
        let page_size = unsafe {
            let ps = sysconf(SC_PAGESIZE);
            if ps > 0 { ps as usize } else { 16384 }
        };
        let pinned = self.mmap_metal.borrow();
        for (shard_idx, shard) in self.shards.iter().enumerate() {
            let Shard::Mapped(mmap) = shard else {
                continue;
            };
            let len = mmap.len();
            if len == 0 {
                continue;
            }
            #[cfg(unix)]
            {
                let mut keep: Vec<(usize, usize)> = pinned
                    .keys()
                    .filter(|&&(s, _, _)| s == shard_idx)
                    .map(|&(_, start, end)| {
                        let a = start & !(page_size - 1);
                        let b = end.saturating_add(page_size - 1) & !(page_size - 1);
                        (a.min(len), b.min(len))
                    })
                    .filter(|&(a, b)| a < b)
                    .collect();
                keep.sort_unstable();
                let mut merged: Vec<(usize, usize)> = Vec::with_capacity(keep.len());
                for (a, b) in keep {
                    if let Some(last) = merged.last_mut() {
                        if a <= last.1 {
                            last.1 = last.1.max(b);
                            continue;
                        }
                    }
                    merged.push((a, b));
                }
                let base = mmap.as_ptr() as usize;
                let invalidate = |from: usize, to: usize| {
                    let from_aligned = from.saturating_add(page_size - 1) & !(page_size - 1);
                    let to_aligned = to & !(page_size - 1);
                    if to_aligned > from_aligned {
                        unsafe {
                            #[cfg(target_os = "macos")]
                            msync(
                                (base + from_aligned) as *mut std::ffi::c_void,
                                to_aligned - from_aligned,
                                0x0002,
                            );
                            #[cfg(all(unix, not(target_os = "macos")))]
                            msync(
                                (base + from_aligned) as *mut std::ffi::c_void,
                                to_aligned - from_aligned,
                                2,
                            );
                        }
                    }
                };
                let mut cur = 0usize;
                for (a, b) in merged {
                    if a > cur {
                        invalidate(cur, a);
                    }
                    cur = cur.max(b);
                }
                if cur < len {
                    invalidate(cur, len);
                }
            }
        }
    }

    pub(crate) fn entry_id(&self, name: &str) -> Option<usize> {
        self.entry_index.get(name).copied()
    }

    pub(crate) fn matrix_entry_id(&self, base: &str) -> Option<usize> {
        self.entry_id(&format!("{base}.weight"))
            .or_else(|| self.entry_id(&format!("{base}.weight_packed")))
    }

    fn entry(&self, name: &str) -> Result<&Entry, String> {
        self.entry_index.get(name).map(|&id| &self.entries[id])
            .ok_or_else(|| format!("missing tensor {name}"))
    }

    fn data(&self, t: &Entry) -> &[u8] {
        &self.shards[t.shard].bytes()[t.range.clone()]
    }

    pub fn shape(&self, name: &str) -> Result<&[usize], String> {
        Ok(&self.entry(name)?.shape)
    }

    pub(crate) fn raw_tensor(&self, name: &str) -> Result<(Dtype, &[usize], &[u8]), String> {
        let t = self.entry(name)?;
        Ok((t.dtype, &t.shape, self.data(t)))
    }

    pub(crate) fn checkpoint_dir(&self) -> &Path {
        &self.dir
    }

    /// Return the underlying shard `File`, byte offset, byte length, dtype, and shape
    /// WITHOUT touching the shard's mmap (used for zero-RAM `pread` Engram lookups).
    pub(crate) fn tensor_file_range(
        &self,
        name: &str,
    ) -> Result<(&File, usize, usize, Dtype, &[usize]), String> {
        let t = self.entry(name)?;
        let file = self
            .sources
            .get(t.shard)
            .ok_or_else(|| format!("{name}: missing backing shard file {}", t.shard))?;
        Ok((file, t.range.start, t.range.len(), t.dtype, &t.shape))
    }

    pub(crate) fn inspect_matrix(&self, base: &str) -> Result<Matrix<'_>, String> {
        self.matrix(base, None).map(|(_, m)| m)
    }

    pub(crate) fn existing_rax_quant_matrix(&self, name: &str) -> Result<Option<QuantMatrix>, String> {
        let t = self.entry(name)?;
        let Some(rq) = t.rax_quant else {
            return Ok(None);
        };
        QuantMatrix::from_packed_bytes(rq.format, rq.rows, rq.cols, self.data(t), rq.tensor_scale)
            .map(Some)
    }

    pub(crate) fn values(&self, name: &str) -> Result<Vec<f32>, String> {
        let t = self.entry(name)?;
        floats(t.dtype, self.data(t)).map_err(|e| format!("{name}: {e}"))
    }

    fn cached_values_entry<'a>(&'a self, entry: &'a Entry, name: &str) -> Result<Cow<'a, [f32]>, String> {
        if let Some(weights) = entry.decoded.get() { return Ok(Cow::Borrowed(weights)); }
        let weights = floats(entry.dtype, self.data(entry)).map_err(|e| format!("{name}: {e}"))?;
        let bytes = std::mem::size_of_val(weights.as_slice());
        let used = self.shared_used.get();
        if bytes > self.shared_budget.saturating_sub(used) || bytes == 0 { return Ok(Cow::Owned(weights)); }
        let stored = entry.decoded.get_or_init(|| weights.into_boxed_slice());
        self.shared_used.set(used + bytes);
        Ok(Cow::Borrowed(stored))
    }

    /// Decode small, repeatedly used norms and convolution filters once. A budget
    /// miss preserves the ordinary owned-vector path without retaining it.
    pub(crate) fn cached_values(&self, name: &str) -> Result<Cow<'_, [f32]>, String> {
        self.cached_values_entry(self.entry(name)?, name)
    }

    pub(crate) fn cached_values_by_id(&self, id: usize, name: &str) -> Result<Cow<'_, [f32]>, String> {
        self.cached_values_entry(&self.entries[id], name)
    }

    fn cached_f32_buffer_entry<'a>(&'a self, entry: &'a Entry, name: &str) -> Result<Option<&'a Packed>, String> {
        if let Some(packed) = entry.packed.get() { return Ok(Some(packed)); }
        if self.shared_budget == 0 { return Ok(None); }
        let values = self.cached_values_entry(entry, name)?;
        let bytes = std::mem::size_of_val(values.as_ref());
        let used = self.shared_used.get();
        let remaining = self.shared_budget.saturating_sub(used);
        if bytes == 0 || bytes > remaining { return Ok(None); }
        // SAFETY: `values` is a valid contiguous &[f32] slice of `bytes` bytes.
        let raw = unsafe { std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), bytes) };
        if let Some(buffer) = self.gpu()?.pack(values.len(), raw, None, remaining) {
            let alloc = buffer.bytes;
            entry.packed.set(buffer).map_err(|_| "duplicate cached f32 buffer")?;
            self.shared_used.set(used + alloc);
        }
        Ok(entry.packed.get())
    }

    /// Cache a decoded 1D F32 weight vector in a persistent Metal buffer to avoid
    /// copying it into staging on every token. Returns `None` if over budget.
    pub(crate) fn cached_f32_buffer(&self, name: &str) -> Result<Option<&Packed>, String> {
        self.cached_f32_buffer_entry(self.entry(name)?, name)
    }

    pub(crate) fn cached_f32_buffer_by_id(&self, id: usize, name: &str) -> Result<Option<&Packed>, String> {
        self.cached_f32_buffer_entry(&self.entries[id], name)
    }

    /// Cache a composite immutable F32 auxiliary buffer (such as a layer's packed
    /// resident attention weights) across fresh requests when within shared budget.
    pub(crate) fn cached_aux_f32_buffer(&self, key: &str, values: &[f32]) -> Result<Option<Rc<Packed>>, String> {
        if self.shared_budget == 0 || values.is_empty() { return Ok(None); }
        if let Some(buf) = self.aux_buffers.borrow().get(key) {
            return Ok(Some(buf.clone()));
        }
        let bytes = std::mem::size_of_val(values);
        let used = self.shared_used.get();
        let remaining = self.shared_budget.saturating_sub(used);
        if bytes > remaining { return Ok(None); }
        // SAFETY: `values` is a valid contiguous &[f32] slice of `bytes` bytes.
        let raw = unsafe { std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), bytes) };
        let Some(buffer) = self.gpu()?.pack(values.len(), raw, None, remaining) else { return Ok(None) };
        let alloc = buffer.bytes;
        let rc = Rc::new(buffer);
        self.aux_buffers.borrow_mut().insert(key.to_owned(), rc.clone());
        self.shared_used.set(used + alloc);
        Ok(Some(rc))
    }

    fn mmap_metal_range(&self, shard: usize, range: &Range<usize>) -> Result<Option<(*mut std::ffi::c_void, usize)>, String> {
        let key = (shard, range.start, range.end);
        if let Some(buf) = self.mmap_metal.borrow().get(&key) {
            return Ok(Some((buf.handle.as_ptr(), buf.offset)));
        }
        let slice = &self.shards[shard].bytes()[range.clone()];
        // SAFETY: `self.mmap_metal` exclusively owns `Packed` and is declared
        // strictly before `self.shards`, so every MTLBuffer is dropped before
        // `self.shards` unmaps. Returned raw pointers are only used while `&self`
        // is borrowed.
        let Some(buf) = (unsafe { self.gpu()?.wrap_readonly(slice) }) else {
            return Ok(None);
        };
        let ret = (buf.handle.as_ptr(), buf.offset);
        self.mmap_metal.borrow_mut().insert(key, buf);
        Ok(Some(ret))
    }

    /// Zero-copy Metal buffer handles `(w, s, b)` + `(rows, cols)` for a
    /// 2D 8-bit group-64 BF16-parameter affine tensor (e.g. `embed_tokens`),
    /// copying 0 bytes into RAM. Pointers remain valid while `&self` is borrowed.
    pub(crate) fn q8_affine_mmap_ptrs(
        &self,
        base: &str,
    ) -> Result<Option<([(*mut std::ffi::c_void, usize); 3], usize, usize)>, String> {
        let Some(&id) = self.entry_index.get(&format!("{base}.weight")) else {
            return Ok(None);
        };
        if !self.entry_index.contains_key(&format!("{base}.scales"))
            || !self.entry_index.contains_key(&format!("{base}.biases"))
        {
            return Ok(None);
        }
        let entry = &self.entries[id];
        if entry.shape.len() != 2 || entry.dtype != Dtype::U32 {
            return Ok(None);
        }
        let aff = self.affine_layout(base, entry, entry.shape[1])?;
        if aff.bits != 8 || aff.group != 64 || aff.dtype != Dtype::BF16 || aff.conv_scales.is_some() {
            return Ok(None);
        }
        let rows = entry.shape[0];
        let cols = entry.shape[1] * 4;
        if cols == 0 || !cols.is_multiple_of(64) {
            return Ok(None);
        }
        let Some(wb) = self.mmap_metal_range(entry.shard, &entry.range)? else { return Ok(None) };
        let Some(sb) = self.mmap_metal_range(aff.scales.0, &aff.scales.1)? else { return Ok(None) };
        let Some(bb) = self.mmap_metal_range(aff.biases.0, &aff.biases.1)? else { return Ok(None) };
        Ok(Some(([wb, sb, bb], rows, cols)))
    }

    pub(crate) fn integers(&self, name: &str) -> Result<Vec<i64>, String> {
        let t = self.entry(name)?;
        let data = self.data(t);
        if data.len() > 1 << 20 {
            return Err(format!("oversized integer table {name}"));
        }
        match t.dtype {
            Dtype::I64 => Ok(data.chunks_exact(8).map(|b| i64::from_le_bytes(b.try_into().unwrap())).collect()),
            Dtype::I32 => Ok(data.chunks_exact(4).map(|b| i32::from_le_bytes(b.try_into().unwrap()) as i64).collect()),
            Dtype::U32 => Ok(data.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap()) as i64).collect()),
            _ => Err(format!("unsupported integer table {name}: {:?}", t.dtype)),
        }
    }

    fn matrix_entry<'a>(&'a self, t: &'a Entry, base: &str, expert: Option<usize>) -> Result<Matrix<'a>, String> {
        let (count, index, rows, cols) = match (t.shape.as_slice(), expert) {
            (&[r, c], None) => (1, 0, r, c),
            (&[n, r, c], Some(i)) if i < n => (n, i, r, c),
            _ => return Err(format!("{base}: invalid shape {:?} for expert {expert:?}", t.shape)),
        };
        if rows == 0 || cols == 0 || cols > 1_048_576 {
            return Err(format!("invalid matrix size for {base}: {:?}", t.shape));
        }
        let part = |shard: usize, range: &Range<usize>| {
            let bytes = &self.shards[shard].bytes()[range.clone()];
            let size = bytes.len() / count;
            &bytes[index * size..(index + 1) * size]
        };
        let mut matrix = Matrix {
            rows,
            width: cols,
            dtype: t.dtype,
            data: part(t.shard, &t.range),
            affine: None,
            packed: None,
            quant: None,
            native_quant: None,
            fractional_q4: None,
        };
        if let Some(rq) = t.rax_quant {
            matrix.rows = rq.rows;
            matrix.width = rq.cols;
            matrix.quant = Some((rq.format, rq.tensor_scale));
            return Ok(matrix);
        }
        if matches!(t.dtype, Dtype::F16 | Dtype::BF16 | Dtype::F32) {
            return Ok(matrix);
        }
        if t.dtype == Dtype::U8 {
            // Meta fractional_q4 packed INT4 (`weight_packed` U8 + `weight_scale` + `weight_offset`).
            if let Some(fq) = self.try_fractional_q4_layout(base, t, cols)? {
                matrix.width = fq.cols;
                matrix.fractional_q4 = Some(FractionalQ4 {
                    group: fq.group,
                    dtype: fq.dtype,
                    scales: part(fq.scales.0, &fq.scales.1),
                    offsets: part(fq.offsets.0, &fq.offsets.1),
                });
                return Ok(matrix);
            }
        }
        if matches!(t.dtype, Dtype::U32 | Dtype::U8) {
            // Check for native on-disk NVFP4 (MLX or NVIDIA ModelOpt) / MXFP4 / MXFP8 checkpoints.
            if let Some(nq) = self.try_native_quant_layout(base, t, cols)? {
                matrix.width = nq.cols;
                let scale = expert
                    .and_then(|ei| nq.expert_scales.get(ei).copied())
                    .unwrap_or(nq.tensor_scale);
                matrix.native_quant = Some(NativeQuant {
                    format: nq.format,
                    scales: part(nq.scales.0, &nq.scales.1),
                    tensor_scale: scale,
                });
                return Ok(matrix);
            }
        }
        if t.dtype != Dtype::U32 {
            return Err(format!("unsupported weight dtype {:?} for {base}", t.dtype));
        }
        let layout = match t.affine.get() {
            Some(layout) => layout,
            None => {
                let layout = self.affine_layout(base, t, cols)?;
                t.affine.get_or_init(|| Box::new(layout))
            }
        };
        matrix.width = cols * 32 / layout.bits;
        fn trim<'a>(conv: Option<&'a [u8]>, bytes: &'a [u8], count: usize, index: usize) -> &'a [u8] {
            let src = conv.unwrap_or(bytes);
            let size = src.len() / count;
            &src[index * size..(index + 1) * size]
        }
        matrix.affine = Some(Affine {
            bits: layout.bits,
            group: layout.group,
            dtype: layout.dtype,
            scales: trim(
                layout.conv_scales.as_deref(),
                &self.shards[layout.scales.0].bytes()[layout.scales.1.clone()],
                count,
                index,
            ),
            biases: trim(
                layout.conv_biases.as_deref(),
                &self.shards[layout.biases.0].bytes()[layout.biases.1.clone()],
                count,
                index,
            ),
        });
        Ok(matrix)
    }

    fn quant_spec(&self, base: &str) -> (&Value, &Value) {
        fn lookup<'a>(table: &'a Value, base: &str) -> Option<&'a Value> {
            table
                .get(base)
                .or_else(|| base.strip_prefix("language_model.").and_then(|k| table.get(k)))
                .or_else(|| {
                    if !base.starts_with("language_model.") {
                        table.get(&format!("language_model.{base}"))
                    } else {
                        None
                    }
                })
        }
        let defaults = self
            .config
            .get("quantization")
            .unwrap_or(&self.config["quantization_config"]);
        let spec = lookup(defaults, base)
            .or_else(|| self.config.get("quantization_config").and_then(|t| lookup(t, base)))
            .or_else(|| {
                self.config
                    .get("omlx_deepseek_v41")
                    .and_then(|o| o.get("quantized_modules"))
                    .and_then(|t| lookup(t, base))
            })
            .or_else(|| {
                self.config
                    .get("omlx_deepseek_v41")
                    .and_then(|o| o.get("engram_tables"))
                    .and_then(|t| lookup(t, base))
            })
            .unwrap_or(defaults);
        (defaults, spec)
    }

    fn try_fractional_q4_layout<'a>(
        &'a self,
        base: &str,
        t: &'a Entry,
        raw_cols: usize,
    ) -> Result<Option<&'a FractionalQ4Layout>, String> {
        if let Some(existing) = t.fractional_q4.get() {
            return Ok(Some(existing));
        }
        if t.dtype != Dtype::U8 {
            return Ok(None);
        }
        let sname = format!("{base}.weight_scale");
        let oname = format!("{base}.weight_offset");
        let (Some(&sid), Some(&oid)) = (self.entry_index.get(&sname), self.entry_index.get(&oname)) else {
            return Ok(None);
        };
        let scales = &self.entries[sid];
        let offsets = &self.entries[oid];
        let cols = raw_cols.checked_mul(2).ok_or_else(|| format!("{base}: fractional_q4 cols overflow"))?;
        if scales.shape != offsets.shape
            || scales.shape.len() != t.shape.len()
            || scales.shape[..scales.shape.len() - 1] != t.shape[..t.shape.len() - 1]
            || scales.dtype != offsets.dtype
            || !matches!(scales.dtype, Dtype::F16 | Dtype::BF16 | Dtype::F32)
        {
            return Err(format!(
                "invalid fractional_q4 scales/offsets for {base}: {:?} ({:?}) vs {:?} ({:?})",
                scales.shape, scales.dtype, offsets.shape, offsets.dtype
            ));
        }
        let n_groups = *scales.shape.last().unwrap_or(&0);
        if n_groups == 0 || !cols.is_multiple_of(n_groups) {
            return Err(format!(
                "invalid fractional_q4 group count {n_groups} for {base} with cols={cols}"
            ));
        }
        let group = cols / n_groups;
        if group == 0 || !group.is_multiple_of(2) {
            return Err(format!("invalid fractional_q4 group size {group} for {base}"));
        }
        let layout = FractionalQ4Layout {
            cols,
            group,
            dtype: scales.dtype,
            scales: (scales.shard, scales.range.clone()),
            offsets: (offsets.shard, offsets.range.clone()),
        };
        Ok(Some(t.fractional_q4.get_or_init(|| Box::new(layout))))
    }

    fn try_native_quant_layout<'a>(
        &'a self,
        base: &str,
        t: &'a Entry,
        raw_cols: usize,
    ) -> Result<Option<&'a NativeQuantLayout>, String> {
        if let Some(existing) = t.native_quant.get() {
            return Ok(Some(existing));
        }
        let (defaults, spec) = self.quant_spec(base);
        let mode_opt = spec.get("mode").or_else(|| defaults.get("mode")).and_then(Value::as_str);
        let is_modelopt_nvfp4 = mode_opt.is_none()
            && t.dtype == Dtype::U8
            && self.entry_index.contains_key(&format!("{base}.weight_scale"))
            && self.entry_index.contains_key(&format!("{base}.weight_scale_2"));
        let (mode, fmt) = if let Some(m) = mode_opt {
            let f = match m {
                "nvfp4" => QuantFormat::NvFp4,
                "mxfp4" => QuantFormat::MxFp4,
                "mxfp8" => QuantFormat::MxFp8,
                _ => return Ok(None),
            };
            (m, f)
        } else if is_modelopt_nvfp4 {
            ("nvfp4", QuantFormat::NvFp4)
        } else {
            return Ok(None);
        };
        let bytes_per_elem_num = match t.dtype {
            Dtype::U32 => 4usize,
            Dtype::U8 => 1usize,
            _ => return Ok(None),
        };
        let cols = match fmt {
            QuantFormat::NvFp4 | QuantFormat::MxFp4 => raw_cols * bytes_per_elem_num * 2,
            QuantFormat::MxFp8 => raw_cols * bytes_per_elem_num,
            _ => return Ok(None),
        };
        let scales = if is_modelopt_nvfp4 {
            self.entry(&format!("{base}.weight_scale"))?
        } else {
            self.entry(&format!("{base}.scales"))
                .or_else(|_| self.entry(&format!("{base}.weight_scale")))?
        };
        let group = if fmt == QuantFormat::NvFp4 { 16 } else { 32 };
        if cols == 0 || !cols.is_multiple_of(group) {
            return Err(format!(
                "invalid {mode} column width for {base}: cols={cols} is not a positive multiple of {group}"
            ));
        }
        let mut expected = t.shape.clone();
        *expected.last_mut().unwrap() = cols / group;
        let scale_dtype_ok = scales.dtype == Dtype::U8
            || (fmt == QuantFormat::NvFp4 && scales.dtype == Dtype::F8_E4M3);
        if scales.shape != expected || !scale_dtype_ok {
            return Err(format!(
                "invalid {mode} scales for {base}: expected {expected:?} U8/F8_E4M3, found {:?} {:?}",
                scales.shape, scales.dtype
            ));
        }
        let mut tensor_scale = 1.0f32;
        let mut expert_scales = Vec::new();
        if fmt == QuantFormat::NvFp4 {
            for (suffix, invert) in [
                ("weight_scale_2", false),
                ("tensor_scale", false),
                ("weight_global_scale", true),
                ("global_scale", true),
            ] {
                let sname = format!("{base}.{suffix}");
                if let Some(&sid) = self.entry_index.get(&sname) {
                    let se = &self.entries[sid];
                    let v = floats(se.dtype, self.data(se))?;
                    if !v.is_empty() && v.iter().all(|&x| x > 0.0 && x.is_finite()) {
                        let mapped: Vec<f32> = v.iter().map(|&x| if invert { 1.0 / x } else { x }).collect();
                        tensor_scale = mapped[0];
                        if t.shape.len() == 3 && mapped.len() == t.shape[0] {
                            expert_scales = mapped;
                        }
                        break;
                    }
                }
            }
        }
        let layout = NativeQuantLayout {
            format: fmt,
            cols,
            scales: (scales.shard, scales.range.clone()),
            tensor_scale,
            expert_scales,
        };
        Ok(Some(t.native_quant.get_or_init(|| Box::new(layout))))
    }

    fn matrix(&self, base: &str, expert: Option<usize>) -> Result<(&Entry, Matrix<'_>), String> {
        let t = self
            .entry(&format!("{base}.weight"))
            .or_else(|_| self.entry(&format!("{base}.weight_packed")))?;
        Ok((t, self.matrix_entry(t, base, expert)?))
    }

    fn affine_layout(&self, base: &str, t: &Entry, cols: usize) -> Result<AffineLayout, String> {
        let (defaults, spec) = self.quant_spec(base);
        let bits = spec.get("bits").or_else(|| defaults.get("bits")).and_then(Value::as_u64).unwrap_or(0) as usize;
        let group = spec.get("group_size").or_else(|| defaults.get("group_size")).and_then(Value::as_u64).unwrap_or(0) as usize;
        let mode = spec.get("mode").or_else(|| defaults.get("mode"));
        if !matches!(bits, 2 | 3 | 4 | 5 | 6 | 8) || !matches!(group, 32 | 64 | 128)
            || mode.is_some_and(|m| m != "affine")
            || !(cols * 32).is_multiple_of(bits * group)
        {
            return Err(format!("unsupported quantization or packed width for {base}: bits={bits}, group={group}, mode={}", mode.unwrap_or(&Value::Null)));
        }
        let scales = self.entry(&format!("{base}.scales"))?;
        let biases = self.entry(&format!("{base}.biases"))?;
        let mut expected = t.shape.clone();
        *expected.last_mut().unwrap() = cols * 32 / bits / group;
        if scales.shape != expected || biases.shape != expected || scales.dtype != biases.dtype
            || !matches!(scales.dtype, Dtype::F16 | Dtype::BF16 | Dtype::F32)
        {
            return Err(format!("invalid scales/biases for {base}: expected {expected:?}, found {:?} and {:?}", scales.shape, biases.shape));
        }
        let mut layout = AffineLayout {
            bits,
            group,
            dtype: scales.dtype,
            scales: (scales.shard, scales.range.clone()),
            biases: (biases.shard, biases.range.clone()),
            conv_scales: None,
            conv_biases: None,
        };
        let native_f16_ops = scales.shape.len() == 2
            && group == 64
            && matches!(bits, 4 | 5 | 6)
            && self
                .text()
                .get("model_type")
                .and_then(Value::as_str)
                .is_some_and(|t| matches!(t, "muse_glimmer" | "muse_glimmer_text" | "inkling2_loop" | "inkling2_loop_text"));
        if layout.dtype == Dtype::F16 && !native_f16_ops {
            let sc = f16_params_to_bf16(&self.shards[layout.scales.0].bytes()[layout.scales.1.clone()]);
            let bi = f16_params_to_bf16(&self.shards[layout.biases.0].bytes()[layout.biases.1.clone()]);
            if !sc.is_empty() && sc.len() == layout.scales.1.len() && bi.len() == layout.biases.1.len() {
                layout.conv_scales = Some(sc.into_boxed_slice());
                layout.conv_biases = Some(bi.into_boxed_slice());
                layout.dtype = Dtype::BF16;
            }
        }
        Ok(layout)
    }

    fn row_matrix_into(&self, m: Matrix<'_>, base: &str, row: usize, dst: &mut Vec<f32>) -> Result<usize, String> {
        if row >= m.rows {
            return Err(format!("row {row} outside {base} ({} rows)", m.rows));
        }
        let start = dst.len();
        if let Some((fmt, tensor_scale)) = m.quant {
            QuantMatrix::dequantize_row_from_packed(
                fmt,
                m.rows,
                m.width,
                m.data,
                tensor_scale,
                row,
                dst,
            )?;
            let slice = &mut dst[start..];
            if let Some(prism) = &self.prism {
                prism.embedding(&format!("{base}.weight"), slice)?;
            }
            if !slice.iter().all(|v| v.is_finite()) {
                return Err(format!("non-finite embedding row {row} in {base}"));
            }
            return Ok(slice.len());
        }
        let bytes = row_bytes(m.data, m.rows, row);
        if let Some(fq) = m.fractional_q4 {
            let scales = floats(fq.dtype, row_bytes(fq.scales, m.rows, row))?;
            let offsets = floats(fq.dtype, row_bytes(fq.offsets, m.rows, row))?;
            dst.resize(start + m.width, 0.0);
            let out = &mut dst[start..];
            for (g, gout) in out.chunks_exact_mut(fq.group).enumerate() {
                let s = scales[g];
                let b = offsets[g] * s;
                let chunk = &bytes[g * (fq.group / 2)..(g + 1) * (fq.group / 2)];
                for (pair, &pk) in gout.chunks_exact_mut(2).zip(chunk) {
                    pair[0] = (pk & 15) as f32 * s + b;
                    pair[1] = (pk >> 4) as f32 * s + b;
                }
            }
        } else if let Some(nq) = m.native_quant {
            let s_bytes = row_bytes(nq.scales, m.rows, row);
            dst.resize(start + m.width, 0.0);
            let out = &mut dst[start..];
            match nq.format {
                QuantFormat::NvFp4 => {
                    let groups = m.width / 16;
                    for g in 0..groups {
                        let s = crate::quant::fp8_e4m3_to_f32(s_bytes[g]) * nq.tensor_scale;
                        let chunk = &bytes[g * 8..(g + 1) * 8];
                        let gout = &mut out[g * 16..(g + 1) * 16];
                        for (pair, &pk) in gout.chunks_exact_mut(2).zip(chunk) {
                            pair[0] = crate::quant::fp4_e2m1_to_f32(pk & 0x0f) * s;
                            pair[1] = crate::quant::fp4_e2m1_to_f32(pk >> 4) * s;
                        }
                    }
                }
                QuantFormat::MxFp4 => {
                    let groups = m.width / 32;
                    for g in 0..groups {
                        let s = crate::quant::ue8m0_to_f32(s_bytes[g]);
                        let chunk = &bytes[g * 16..(g + 1) * 16];
                        let gout = &mut out[g * 32..(g + 1) * 32];
                        for (pair, &pk) in gout.chunks_exact_mut(2).zip(chunk) {
                            pair[0] = crate::quant::fp4_e2m1_to_f32(pk & 0x0f) * s;
                            pair[1] = crate::quant::fp4_e2m1_to_f32(pk >> 4) * s;
                        }
                    }
                }
                QuantFormat::MxFp8 => {
                    let groups = m.width / 32;
                    for g in 0..groups {
                        let s = crate::quant::ue8m0_to_f32(s_bytes[g]);
                        let chunk = &bytes[g * 32..(g + 1) * 32];
                        let gout = &mut out[g * 32..(g + 1) * 32];
                        for (o, &b) in gout.iter_mut().zip(chunk) {
                            *o = crate::quant::fp8_e4m3_to_f32(b) * s;
                        }
                    }
                }
                other => {
                    return Err(format!("unsupported native quant row format {:?} for {base}", other));
                }
            }
        } else if let Some(q) = m.affine {
            if q.bits == 4 && q.group == 64 && q.dtype == Dtype::BF16 && m.width.is_multiple_of(64) {
                let s_bytes = row_bytes(q.scales, m.rows, row);
                let b_bytes = row_bytes(q.biases, m.rows, row);
                dst.resize(start + m.width, 0.0);
                let out = &mut dst[start..];
                for g in 0..(m.width / 64) {
                    let s = f32::from_bits(u32::from(u16::from_le_bytes([s_bytes[2 * g], s_bytes[2 * g + 1]])) << 16);
                    let b = f32::from_bits(u32::from(u16::from_le_bytes([b_bytes[2 * g], b_bytes[2 * g + 1]])) << 16);
                    if !s.is_finite() || !b.is_finite() || !(15.0 * s + b).is_finite() {
                        return Err("non-finite checkpoint values".into());
                    }
                    let chunk = &bytes[g * 32..(g + 1) * 32];
                    let gout = &mut out[g * 64..(g + 1) * 64];
                    for (pair, &byte) in gout.chunks_exact_mut(2).zip(chunk) {
                        pair[0] = (byte & 15) as f32 * s + b;
                        pair[1] = (byte >> 4) as f32 * s + b;
                    }
                }
                if let Some(prism) = &self.prism {
                    prism.embedding(&format!("{base}.weight"), out)?;
                    if !out.iter().all(|v| v.is_finite()) {
                        return Err(format!("non-finite embedding row {row} in {base}"));
                    }
                }
                return Ok(out.len());
            } else if q.bits == 8 && q.group == 64 && q.dtype == Dtype::BF16 && m.width.is_multiple_of(64) {
                let s_bytes = row_bytes(q.scales, m.rows, row);
                let b_bytes = row_bytes(q.biases, m.rows, row);
                dst.resize(start + m.width, 0.0);
                let out = &mut dst[start..];
                for g in 0..(m.width / 64) {
                    let s = f32::from_bits(u32::from(u16::from_le_bytes([s_bytes[2 * g], s_bytes[2 * g + 1]])) << 16);
                    let b = f32::from_bits(u32::from(u16::from_le_bytes([b_bytes[2 * g], b_bytes[2 * g + 1]])) << 16);
                    if !s.is_finite() || !b.is_finite() || !(255.0 * s + b).is_finite() {
                        return Err("non-finite checkpoint values".into());
                    }
                    let chunk = &bytes[g * 64..(g + 1) * 64];
                    let gout = &mut out[g * 64..(g + 1) * 64];
                    for (dst_v, &byte) in gout.iter_mut().zip(chunk) {
                        *dst_v = byte as f32 * s + b;
                    }
                }
                if let Some(prism) = &self.prism {
                    prism.embedding(&format!("{base}.weight"), out)?;
                    if !out.iter().all(|v| v.is_finite()) {
                        return Err(format!("non-finite embedding row {row} in {base}"));
                    }
                }
                return Ok(out.len());
            } else {
                let scales = floats(q.dtype, row_bytes(q.scales, m.rows, row))?;
                let biases = floats(q.dtype, row_bytes(q.biases, m.rows, row))?;
                dst.reserve(m.width);
                for i in 0..m.width {
                    let bit = i * q.bits;
                    let pos = bit / 8;
                    let pair = u16::from_le_bytes([bytes[pos], bytes.get(pos + 1).copied().unwrap_or(0)]);
                    let code = (pair >> (bit % 8)) & ((1 << q.bits) - 1);
                    dst.push(code as f32 * scales[i / q.group] + biases[i / q.group]);
                }
            }
        } else {
            let v = floats(m.dtype, bytes)?;
            dst.extend_from_slice(&v);
        }
        let slice = &mut dst[start..];
        if let Some(prism) = &self.prism {
            prism.embedding(&format!("{base}.weight"), slice)?;
        }
        if !slice.iter().all(|v| v.is_finite()) {
            return Err(format!("non-finite embedding row {row} in {base}"));
        }
        Ok(slice.len())
    }

    fn row_matrix(&self, m: Matrix<'_>, base: &str, row: usize) -> Result<Vec<f32>, String> {
        let mut x = Vec::with_capacity(m.width);
        self.row_matrix_into(m, base, row, &mut x)?;
        Ok(x)
    }

    /// Lookup an embedding without touching other rows of its weight table.
    pub fn row(&self, base: &str, row: usize) -> Result<Vec<f32>, String> {
        let (_, m) = self.matrix(base, None)?;
        self.row_matrix(m, base, row)
    }

    pub(crate) fn row_by_id(&self, id: usize, base: &str, row: usize) -> Result<Vec<f32>, String> {
        let m = self.matrix_entry(&self.entries[id], base, None)?;
        self.row_matrix(m, base, row)
    }

    pub(crate) fn row_into(&self, base: &str, row: usize, dst: &mut Vec<f32>) -> Result<usize, String> {
        if base.ends_with(".ple_embedding.ngram_embedding.0") {
            if let Some(g) = &self.gyro { return g.row(row, dst); }
        }
        let (_, m) = self.matrix(base, None)?;
        self.row_matrix_into(m, base, row, dst)
    }

    pub(crate) fn row_into_by_id(&self, id: usize, base: &str, row: usize, dst: &mut Vec<f32>) -> Result<usize, String> {
        let m = self.matrix_entry(&self.entries[id], base, None)?;
        self.row_matrix_into(m, base, row, dst)
    }

    /// Issue batched macOS `F_RDADVISE` async NVMe readahead for a list of
    /// `(entry_id, base, row)` lookups across mmap'd safetensors shards (weights
    /// plus affine scales/biases), skipping any 16 KiB VM page already prefetched
    /// during this session (zero redundant syscalls on warm/repeated lookups).
    pub(crate) fn prefetch_rows_by_id(&self, items: &[(usize, &str, usize)]) {
        if items.is_empty() {
            return;
        }
        let mut seen = self.prefetched_pages.borrow_mut();
        if seen.len() < self.shards.len() {
            seen.resize_with(self.shards.len(), Vec::new);
            for (i, m) in self.shards.iter().enumerate() {
                let n_pages = m.len().div_ceil(16_384);
                seen[i] = vec![0u64; n_pages.div_ceil(64)];
            }
        }
        let mut fds = Vec::new();
        let mut offs = Vec::new();
        let mut lens = Vec::new();
        let mut push_slice = |shard: usize, base_off: usize, total_bytes: usize, rows: usize, row: usize| {
            if rows == 0 || row >= rows || total_bytes == 0 || shard >= self.sources.len() {
                return;
            }
            let stride = total_bytes / rows;
            if stride == 0 {
                return;
            }
            let off = base_off + row * stride;
            let pg0 = off >> 14;
            let pg1 = (off + stride - 1) >> 14;
            let bits = &mut seen[shard];
            let mut any_new = false;
            for pg in pg0..=pg1 {
                let wi = pg >> 6;
                let mask = 1u64 << (pg & 63);
                if wi < bits.len() && (bits[wi] & mask) == 0 {
                    bits[wi] |= mask;
                    any_new = true;
                }
            }
            if any_new {
                fds.push(self.sources[shard].as_raw_fd());
                offs.push(off as i64);
                lens.push(stride.min(i32::MAX as usize) as i32);
            }
        };
        for &(id, base, row) in items {
            let Some(entry) = self.entries.get(id) else { continue };
            let rows = entry.shape.first().copied().unwrap_or(0);
            if rows == 0 || row >= rows {
                continue;
            }
            if entry.dtype == Dtype::U32 && entry.affine.get().is_none() {
                let _ = self.matrix_entry(entry, base, None);
            }
            push_slice(entry.shard, entry.range.start, entry.range.len(), rows, row);
            if let Some(af) = entry.affine.get() {
                push_slice(af.scales.0, af.scales.1.start, af.scales.1.len(), rows, row);
                push_slice(af.biases.0, af.biases.1.start, af.biases.1.len(), rows, row);
            }
        }
        drop(seen);
        if !fds.is_empty() {
            // SAFETY: valid slices of identical length `fds.len()`.
            unsafe {
                emlx_rdadvise_batch(fds.as_ptr(), offs.as_ptr(), lens.as_ptr(), fds.len());
            }
        }
    }

    pub fn linear(&self, base: &str, x: &[f32]) -> Result<Vec<f32>, String> {
        self.project_many(&[(base, None, x)]).map(|mut v| v.remove(0))
    }

    fn pack_matrix_to_gpu(
        &self,
        matrix: Matrix<'_>,
        base: &str,
        budget: usize,
    ) -> Result<Option<(Packed, Option<(QuantFormat, f32)>)>, String> {
        // 1) Native on-disk NVFP4 / MXFP4 / MXFP8 weights (zero re-quantization!)
        if let Some(nq) = matrix.native_quant {
            let qm = QuantMatrix::from_raw_planes(
                nq.format,
                matrix.rows,
                matrix.width,
                matrix.data,
                nq.scales,
                nq.tensor_scale,
            )?;
            if qm.as_bytes().len() <= budget {
                if let Some(buffer) =
                    self.gpu()?.upload_quant_packed(qm.as_bytes(), nq.format, qm.tensor_scale())
                {
                    return Ok(Some((buffer, Some((nq.format, qm.tensor_scale())))));
                }
            }
            return Ok(None);
        }
        // 1b) Meta fractional_q4 (`weight_packed` U8 + `weight_scale` + `weight_offset`, e.g. gs=256):
        //     supports `--quant` override OR zero-loss expansion to fast 4-bit g64 BF16 affine layout.
        if let Some(fq) = matrix.fractional_q4 {
            let is_lm_head = base.ends_with(".lm_head") || base == "lm_head";
            let eff_fmt = self.target_quant.filter(|&fmt| {
                let is_4bit = matches!(
                    fmt,
                    QuantFormat::Int4Affine
                        | QuantFormat::MxInt4
                        | QuantFormat::MxFp4
                        | QuantFormat::NvFp4
                        | QuantFormat::Int4Row
                );
                !(is_lm_head && is_4bit && !self.quant_lm_head)
                    && matrix.rows >= 64
                    && matrix.width >= 256
                    && matrix.width.is_multiple_of(fmt.cols_alignment())
            });
            if let Some(fmt) = eff_fmt {
                let mut deq = Vec::with_capacity(matrix.rows * matrix.width);
                for r in 0..matrix.rows {
                    self.row_matrix_into(matrix, base, r, &mut deq)?;
                }
                let qm = QuantMatrix::from_f32(fmt, matrix.rows, matrix.width, &deq)?;
                if qm.as_bytes().len() <= budget {
                    if let Some(buffer) =
                        self.gpu()?.upload_quant_packed(qm.as_bytes(), fmt, qm.tensor_scale())
                    {
                        return Ok(Some((buffer, Some((fmt, qm.tensor_scale())))));
                    }
                }
                return Ok(None);
            }
            let out_group = if fq.group >= 64 && fq.group.is_multiple_of(64) {
                64
            } else {
                fq.group
            };
            let rep = fq.group / out_group;
            let n_g_src = matrix.width / fq.group;
            let n_g_out = matrix.width / out_group;
            let param_bytes = matrix.rows * n_g_out * 2;
            if matrix.data.len() + 2 * param_bytes <= budget {
                let mut sc_bf16 = Vec::with_capacity(param_bytes);
                let mut bi_bf16 = Vec::with_capacity(param_bytes);
                for r in 0..matrix.rows {
                    let sc_f = floats(fq.dtype, row_bytes(fq.scales, matrix.rows, r))?;
                    let of_f = floats(fq.dtype, row_bytes(fq.offsets, matrix.rows, r))?;
                    for g in 0..n_g_src {
                        let s = sc_f[g];
                        let b = of_f[g] * s;
                        let sb = bf16::from_f32(s).to_le_bytes();
                        let bb = bf16::from_f32(b).to_le_bytes();
                        for _ in 0..rep {
                            sc_bf16.extend_from_slice(&sb);
                            bi_bf16.extend_from_slice(&bb);
                        }
                    }
                }
                let aff = Affine {
                    bits: 4,
                    group: out_group,
                    dtype: Dtype::BF16,
                    scales: &sc_bf16,
                    biases: &bi_bf16,
                };
                if let Some(mut buffer) = self.gpu()?.pack(matrix.width, matrix.data, Some(aff), budget) {
                    buffer.fractional_q4_group = out_group as u32;
                    return Ok(Some((buffer, None)));
                }
            }
            return Ok(None);
        }
        // 2) Runtime target quantization (`--quant <fmt>` or `--act-quant int8` on 8-bit shared weights).
        let eff_fmt = match self.target_quant {
            Some(fmt) => Some(fmt),
            None if self.act_quant == ActQuantMode::Int8
                && matrix.affine.is_some_and(|a| a.bits == 8) =>
            {
                Some(QuantFormat::Int8Row)
            }
            None => None,
        };
        let is_tiny_router_or_gate = base.starts_with("mtp.")
            || base.contains(".mtp.")
            || base.ends_with(".eagle_linear")
            || base.ends_with(".gate")
            || base.ends_with(".shared_expert_gate")
            || base.contains(".w_decay_beta")
            || base.ends_with(".in_proj_a")
            || base.ends_with(".in_proj_b")
            || base.contains(".indexer.")
            || base.contains(".compressor.")
            || base.ends_with(".hc_attn_fn")
            || base.ends_with(".hc_ffn_fn")
            || base.contains(".markov_head.")
            || base.contains(".confidence_head.")
            || base.ends_with(".attn.wo_a")
            || base.ends_with(".wk")
            || base.ends_with(".weights_proj")
            || base.contains(".ple.")
            || base.contains("hyper_connection")
            || base.contains("mix_weight")
            || base.contains(".block_inject_weight");
        // Gyro-M uses 320-column HC up projections. Keep the small injector
        // and router in BF16, but use the tiled projection for the large mixers.
        let gyro_mix = self.gyro.as_ref().is_some_and(|g| g.resident)
            && (base.ends_with(".input_mix_weight_up") || base.ends_with(".input_mix_weight_down"));
        let is_tiny_router_or_gate = is_tiny_router_or_gate && !gyro_mix;
        let eff_fmt = if gyro_mix && !matches!(eff_fmt, Some(QuantFormat::Int8Row)) {
            None
        } else { eff_fmt };
        let is_qwen4_resident_shared = base.contains(".shared_expert.");
        let is_lm_head = base.ends_with(".lm_head")
            || base == "lm_head"
            || base == "language_model.head"
            || base == "head";
        let eligible = eff_fmt.is_some_and(|fmt| {
            let is_4bit = matches!(
                fmt,
                QuantFormat::Int4Affine
                    | QuantFormat::MxInt4
                    | QuantFormat::MxFp4
                    | QuantFormat::NvFp4
                    | QuantFormat::Int4Row
            );
            !is_tiny_router_or_gate
                && !is_qwen4_resident_shared
                && !(is_lm_head && is_4bit && !self.quant_lm_head)
                && !base.contains(".switch_mlp.")
                && matrix.rows >= 64
                && matrix.width >= 256
                && matrix.width.is_multiple_of(fmt.cols_alignment())
        });
        if let (Some(fmt), true) = (eff_fmt, eligible) {
            let qm = QuantMatrix::from_checkpoint_matrix(
                fmt,
                matrix.rows,
                matrix.width,
                matrix.dtype,
                matrix.data,
                matrix.affine,
            )?;
            if qm.as_bytes().len() <= budget {
                if let Some(buffer) = self.gpu()?.upload_quant_packed(qm.as_bytes(), fmt, qm.tensor_scale()) {
                    return Ok(Some((buffer, Some((fmt, qm.tensor_scale())))));
                }
            }
            return Ok(None);
        }
        // Keep router weights at source precision but permit batched projections.
        let gyro_router = self.gyro.as_ref().is_some_and(|g| g.resident)
            && base.ends_with(".mlp.gate") && matrix.rows == 512 && matrix.width == 2560
            && std::env::var_os("IR_GYRO_ROUTER").is_some();
        // 3) Fast native dense FP16/BF16 path -> `QuantFormat::{Fp16,Bf16}`.
        if matrix.affine.is_none()
            && (!is_tiny_router_or_gate || gyro_router)
            && !is_qwen4_resident_shared
            && !base.contains(".switch_mlp.")
            && matrix.rows >= 64
            && matrix.width >= 256
            && matrix.width.is_multiple_of(16)
            && matches!(matrix.dtype, Dtype::F16 | Dtype::BF16)
            && matrix.data.len() <= budget
        {
            let fmt = if matrix.dtype == Dtype::F16 { QuantFormat::Fp16 } else { QuantFormat::Bf16 };
            if let Some(buffer) = self.gpu()?.upload_quant_packed(matrix.data, fmt, 1.0) {
                return Ok(Some((buffer, Some((fmt, 1.0)))));
            }
        }
        // 4) Default native affine / dense packing.
        if matrix.data.len() <= budget {
            if let Some(buffer) = self.gpu()?.pack(matrix.width, matrix.data, matrix.affine, budget) {
                return Ok(Some((buffer, None)));
            }
        }
        Ok(None)
    }

    fn projection_matrix_entry<'a>(&'a self, entry: &'a Entry, mut matrix: Matrix<'a>, base: &str, expert: Option<usize>)
        -> Result<Matrix<'a>, String>
    {
        // 0) Pre-packed `.rax` QuantMatrix payload: direct zero-requant Metal buffer upload.
        if let Some(rq) = entry.rax_quant {
            if entry.packed.get().is_none() {
                let is_lm_head = base.ends_with(".lm_head") || base == "lm_head";
                let override_allowed = self.target_quant.filter(|&tq| {
                    let is_4bit = matches!(
                        tq,
                        QuantFormat::Int4Affine
                            | QuantFormat::MxInt4
                            | QuantFormat::MxFp4
                            | QuantFormat::NvFp4
                            | QuantFormat::Int4Row
                    );
                    tq != rq.format
                        && !(is_lm_head && is_4bit && !self.quant_lm_head)
                        && rq.cols.is_multiple_of(tq.cols_alignment())
                });
                let (fmt, tensor_scale, owned_bytes);
                let upload_slice: &[u8] = if let Some(override_fmt) = override_allowed {
                    let qm = QuantMatrix::from_packed_bytes(
                        rq.format,
                        rq.rows,
                        rq.cols,
                        matrix.data,
                        rq.tensor_scale,
                    )?;
                    let deq = qm.dequantize_f32();
                    let req = QuantMatrix::from_f32(override_fmt, rq.rows, rq.cols, &deq)?;
                    fmt = override_fmt;
                    tensor_scale = req.tensor_scale();
                    owned_bytes = req.into_bytes();
                    &owned_bytes
                } else {
                    fmt = rq.format;
                    tensor_scale = rq.tensor_scale;
                    matrix.data
                };
                if let Some(buffer) = self.gpu()?.upload_quant_packed(upload_slice, fmt, tensor_scale) {
                    let bytes = buffer.bytes;
                    entry.packed.set(buffer).map_err(|_| "duplicate .rax projection")?;
                    let _ = entry.quant_meta.set((fmt, tensor_scale));
                    self.shared_used.set(self.shared_used.get().saturating_add(bytes));
                } else {
                    return Err(format!(
                        "{base}: failed to upload pre-packed {} tensor ({} bytes) to Metal",
                        fmt.name(),
                        upload_slice.len()
                    ));
                }
            }
            matrix.packed = entry.packed.get();
            matrix.quant = entry.quant_meta.get().copied().or(matrix.quant);
            return Ok(matrix);
        }
        if self.shared_budget == 0 || expert.is_some() || base.contains(".experts.") {
            return Ok(matrix);
        }
        let used = self.shared_used.get();
        let remaining = self.shared_budget.saturating_sub(used);
        if entry.packed.get().is_none() {
            if let Some((buffer, qmeta)) = self.pack_matrix_to_gpu(matrix, base, remaining)? {
                let bytes = buffer.bytes;
                entry.packed.set(buffer).map_err(|_| "duplicate shared projection")?;
                if let Some(qm) = qmeta {
                    let _ = entry.quant_meta.set(qm);
                }
                self.shared_used.set(used + bytes);
            }
        }
        matrix.packed = entry.packed.get();
        matrix.quant = entry.quant_meta.get().copied();
        Ok(matrix)
    }

    /// Pack a single projection into a transient owned Metal buffer (for bounded-residency
    /// layer streaming when `shared_budget` cannot fit all layers simultaneously).
    pub(crate) fn pack_transient_projection(
        &self,
        base: &str,
    ) -> Result<(Packed, crate::linear::NativeProjection), String> {
        let (entry, mut matrix) = self.matrix(base, None)?;
        if let Some(rq) = entry.rax_quant {
            let packed = self
                .gpu()?
                .upload_quant_packed(matrix.data, rq.format, rq.tensor_scale)
                .ok_or_else(|| format!("{base}: failed to upload transient .rax Metal projection"))?;
            matrix.packed = Some(&packed);
            matrix.quant = Some((rq.format, rq.tensor_scale));
            let native = crate::linear::NativeProjection::matrix(&matrix)?;
            return Ok((packed, native));
        }
        let (packed, qmeta) = self
            .pack_matrix_to_gpu(matrix, base, usize::MAX)?
            .ok_or_else(|| format!("{base}: failed to pack transient Metal projection"))?;
        matrix.packed = Some(&packed);
        matrix.quant = qmeta;
        let native = crate::linear::NativeProjection::matrix(&matrix)?;
        Ok((packed, native))
    }

    // Only whole shared projections are candidates. Embedding row reads,
    // attention shape probes and expert slices never populate this cache.
    pub(crate) fn projection_matrix(&self, base: &str, expert: Option<usize>) -> Result<Matrix<'_>, String> {
        let (entry, matrix) = self.matrix(base, expert)?;
        self.projection_matrix_entry(entry, matrix, base, expert)
    }

    /// Resolve a raw 2D weight tensor whose safetensors key does not end in `.weight`
    /// (e.g. `mlp.gate_weight`, `controllers.*.down_weight`) and pack/cache it on GPU.
    pub(crate) fn raw_projection_matrix(&self, full_name: &str) -> Result<Matrix<'_>, String> {
        let entry = self.entry(full_name)?;
        let matrix = self.matrix_entry(entry, full_name, None)?;
        self.projection_matrix_entry(entry, matrix, full_name, None)
    }

    /// Pack and return a GPU-ready `NativeProjection` for `<base>.weight`.
    pub(crate) fn native_projection(&self, base: &str) -> Result<crate::linear::NativeProjection, String> {
        let m = self.projection_matrix(base, None)?;
        crate::linear::NativeProjection::matrix(&m)
    }

    /// Pack and return a GPU-ready `NativeProjection` for a raw 2D tensor key.
    pub(crate) fn raw_native_projection(&self, full_name: &str) -> Result<crate::linear::NativeProjection, String> {
        let m = self.raw_projection_matrix(full_name)?;
        crate::linear::NativeProjection::matrix(&m)
    }

    pub(crate) fn projection_matrix_by_id(&self, id: usize, base: &str) -> Result<Matrix<'_>, String> {
        let entry = &self.entries[id];
        let matrix = self.matrix_entry(entry, base, None)?;
        self.projection_matrix_entry(entry, matrix, base, None)
    }

    fn prepare_matrix(&self, base: &str, expert: Option<usize>) -> Result<Prepared<'_>, String> {
        let mut matrix = self.projection_matrix(base, expert)?;
        let cached = match (&self.experts, expert) {
            (Some(cache), Some(i)) => cache.borrow_mut().get(base, i)?,
            _ => None,
        };
        let transient = if cached.is_none()
            && matrix.packed.is_none()
            && (matrix.fractional_q4.is_some() || matrix.native_quant.is_some())
        {
            let (pk, qmeta) = self
                .pack_matrix_to_gpu(matrix, base, usize::MAX)?
                .ok_or_else(|| format!("{base}: failed to pack transient Metal projection"))?;
            if let Some(qm) = qmeta {
                matrix.quant = Some(qm);
            }
            Some(pk)
        } else {
            None
        };
        Ok(Prepared { matrix, cached, transient })
    }

    /// Resolve each selected plane once, even when several rows share it.
    /// Rotated checkpoints need the ordinary per-projection input transform.
    pub(crate) fn try_swiglu(&self, groups: &[SwiGlu<'_>]) -> Result<Option<Vec<Vec<f32>>>, String> {
        if self.prism.is_some() { return Ok(None); }
        let mut blocks = Vec::with_capacity(groups.len());
        for g in groups {
            let [gate, up, down] = &g.names;
            blocks.push([self.prepare_matrix(gate, g.expert)?, self.prepare_matrix(up, g.expert)?,
                self.prepare_matrix(down, g.expert)?]);
        }
        let views: Vec<_> = blocks.iter().zip(groups).map(|(block, group)| {
            (block.each_ref().map(Prepared::view), group.inputs.as_slice())
        }).collect();
        let Some(output) = self.gpu()?.swiglu(&views)? else { return Ok(None) };
        let mut rows = output.iter();
        for g in groups {
            if !rows.by_ref().take(g.inputs.len()).flatten().all(|v| v.is_finite()) {
                let plane = g.expert.map(|id| format!(" expert {id}")).unwrap_or_default();
                return Err(format!("{}{plane}: non-finite SwiGLU output", g.names[2]));
            }
        }
        Ok(Some(output))
    }

    /// Resident attention consumes the projections directly, without a host rotation.
    pub(crate) fn attention_matrix(&self, name: &str) -> Result<Matrix<'_>, String> {
        if self.prism.is_some() { return Err("Prism requires transformed projections".into()); }
        self.matrix(name, None).map(|(_, m)| m)
    }

    fn projection_input<'a>(&self, base: &str, x: &'a [f32], width: usize) -> Result<Cow<'a, [f32]>, String> {
        if x.len() != width {
            return Err(format!("{base}: expected width {width}, got {}", x.len()));
        }
        let mut input = Cow::Borrowed(x);
        if let Some(prism) = &self.prism {
            let name = format!("{base}.weight");
            if prism.applies(&name) {
                prism.input(&name, input.to_mut())?;
            }
        }
        Ok(input)
    }

    pub(crate) fn greedy_head(&self, base: &str, vocab: usize, inputs: &[&[f32]]) -> Result<Vec<u32>, String> {
        if inputs.is_empty() { return Ok(Vec::new()); }
        let weight = self.prepare_matrix(base, None)?;
        let m = weight.view();
        if m.rows != vocab || m.rows == 0 || inputs.len() > 4_194_304 / m.rows {
            return Err(format!("{base}: invalid vocabulary projection size"));
        }
        let prepared = inputs.iter().map(|x| self.projection_input(base, x, m.width))
            .collect::<Result<Vec<_>, _>>()?;
        let inputs: Vec<_> = prepared.iter().map(|v| v.as_ref()).collect();
        self.gpu()?.greedy(&m, &inputs)
            .map_err(|e| format!("{base}: {e}"))
    }

    /// A non-fused Qwen4 head (e.g. long prefill, cold replay). An unpacked
    /// matrix or insufficient staging can always use the full-logits path.
    pub(crate) fn sample_head<T: AsRef<[f32]>>(&self, base: &str, vocab: usize, inputs: &[T], k: Option<usize>)
        -> Result<Vec<crate::sampling::HeadRow>, String>
    {
        if let Some(k) = k.filter(|_| !inputs.is_empty() && vocab > 0 && inputs.len() <= 4_194_304 / vocab) {
            let weight = self.prepare_matrix(base, None)?;
            let m = weight.view();
            if m.rows == vocab && m.packed.is_some() {
                let prepared = inputs.iter().map(|x| self.projection_input(base, x.as_ref(), m.width))
                    .collect::<Result<Vec<_>, _>>()?;
                let xs: Vec<_> = prepared.iter().map(|x| x.as_ref()).collect();
                if let Some(rows) = self.gpu()?.top_k(&m, &xs, k)? { return Ok(rows); }
            }
        }
        Ok(self.head_logits(base, vocab, inputs)?.into_iter().map(crate::sampling::HeadRow::Logits).collect())
    }

    /// Vocabulary logits of final hidden rows, sharing head dispatches.
    pub(crate) fn head_logits<T: AsRef<[f32]>>(&self, base: &str, vocab: usize, inputs: &[T]) -> Result<Vec<Vec<f32>>, String> {
        let mut rows = Vec::with_capacity(inputs.len());
        for tile in inputs.chunks(8) {
            let jobs: Vec<_> = tile.iter().map(|x| (base, None, x.as_ref())).collect();
            rows.extend(self.project_many(&jobs)?);
        }
        if rows.len() != inputs.len() || rows.iter().any(|row| row.len() != vocab) {
            return Err(format!("{base}: invalid vocabulary projection size"));
        }
        Ok(rows)
    }

    pub fn expert(&self, base: &str, expert: usize, x: &[f32]) -> Result<Vec<f32>, String> {
        self.prefetch_expert(base, expert)?;
        self.project_many(&[(base, Some(expert), x)]).map(|mut v| v.remove(0))
    }

    /// Schedule the exact weight/scale/bias ranges of a selected stacked expert.
    pub(crate) fn prefetch_expert(&self, base: &str, index: usize) -> Result<(), String> {
        let Some(cache) = &self.experts else { return Ok(()) };
        // A scheduled key already passed the same immutable shape and range checks.
        if cache.borrow().contains(base, index) { return Ok(()); }
        let (_, m) = self.matrix(base, Some(index))?;
        let mut ranges = Vec::with_capacity(3);
        let mut add = |suffix: &str, len: usize| -> Result<(), String> {
            let entry = self.entry(&format!("{base}.{suffix}"))?;
            // matrix validated the expert index and matching leading dimensions.
            let start = entry.range.start + index * len;
            ranges.push((entry.shard, start..start + len));
            Ok(())
        };
        add("weight", m.data.len())?;
        if let Some(q) = m.affine {
            add("scales", q.scales.len())?;
            add("biases", q.biases.len())?;
        } else if let Some(nq) = m.native_quant {
            add("scales", nq.scales.len())?;
        }
        let lanes = m.affine.is_some_and(|q| q.lane_packed(m.width));
        let conv_f16 = self.entry(&format!("{base}.scales")).is_ok_and(|e| e.dtype == Dtype::F16);
        cache.borrow_mut().schedule(base, index, ranges, Some((self.gpu()?, lanes)), conv_f16)
    }

    /// Pin an active layer's expert key prefix against eviction while overlapping
    /// GPU compute on resident hits with background SSD prefetch of misses.
    pub(crate) fn set_expert_pin(&self, prefix: Option<&str>) {
        if let Some(cache) = &self.experts {
            cache.borrow_mut().set_pinned_prefix(prefix);
        }
    }

    /// Non-blocking check whether all 3 planes (gate/up/down) of a stacked expert
    /// are already resident and ready in `ExpertCache`.
    pub(crate) fn expert_triple_ready(&self, names: &[String; 3], id: usize) -> bool {
        let Some(cache) = &self.experts else { return true };
        let ro = cache.borrow();
        names.iter().all(|name| ro.is_ready(name, id))
    }

    /// Non-blocking check whether all 3 planes of a stacked expert are ready with
    /// exact expected slabbed Metal byte lengths.
    pub(crate) fn expert_triple_ready_addrs(
        &self,
        names: &[String; 3],
        id: usize,
        expected_bytes: [u32; 3],
    ) -> bool {
        let Some(cache) = &self.experts else { return false };
        let ro = cache.borrow();
        if !ro.slab_enabled() || id >= crate::experts::MAX_RESIDENT_EXPERTS {
            return false;
        }
        for (j, name) in names.iter().enumerate() {
            let ok = ro
                .ready_addrs(name)
                .is_some_and(|arr| arr[id].0 != 0 && arr[id].1 == expected_bytes[j]);
            if !ok {
                return false;
            }
        }
        true
    }

    /// Non-blocking prefetch of missing planes for a 3-plane MoE layer into the
    /// background reader pool, overlapping NVMe reads with GPU execution of hits.
    pub(crate) fn prefetch_experts_3(
        &self,
        switch_names: &[String; 3],
        unique_ids: &[u32],
        expected_bytes: [u32; 3],
    ) -> Result<(), String> {
        let Some(cache) = &self.experts else { return Ok(()) };
        let missing: Vec<(usize, usize)> = {
            let ro = cache.borrow();
            if !ro.slab_enabled() {
                return Ok(());
            }
            let per_exp = (expected_bytes[0] as usize)
                .saturating_add(expected_bytes[1] as usize)
                .saturating_add(expected_bytes[2] as usize);
            if unique_ids.len().saturating_mul(per_exp) > ro.budget() / 3 {
                return Ok(());
            }
            let mut out = Vec::new();
            for &id_u32 in unique_ids {
                let id = id_u32 as usize;
                for (j, name) in switch_names.iter().enumerate() {
                    if !ro.contains(name, id) {
                        out.push((j, id));
                    }
                }
            }
            out
        };
        for &(j, id) in missing.iter().take(768) {
            self.prefetch_expert(&switch_names[j], id)?;
        }
        Ok(())
    }

    /// Check if ALL `n_experts` of a 3-projection (`gate`/`up`/`down`) MoE layer are already
    /// resident in slabbed Metal memory. Enables 1-command-buffer / 1-wait decode across all layers.
    pub(crate) fn try_all_experts_resident_vec(
        &self,
        switch_names: &[String; 3],
        n_experts: usize,
        expected_bytes: [u32; 3],
    ) -> Option<(Vec<[u64; 3]>, Vec<*mut std::ffi::c_void>)> {
        let cache = self.experts.as_ref()?;
        let rw = cache.borrow();
        if !rw.slab_enabled() || n_experts > crate::experts::MAX_RESIDENT_EXPERTS {
            return None;
        }
        let tg = rw.ready_addrs(&switch_names[0])?;
        let tu = rw.ready_addrs(&switch_names[1])?;
        let td = rw.ready_addrs(&switch_names[2])?;
        let mut addrs = Vec::with_capacity(n_experts);
        for id in 0..n_experts {
            let (g, gl) = tg[id];
            let (u, ul) = tu[id];
            let (d, dl) = td[id];
            if g == 0 || u == 0 || d == 0
                || gl != expected_bytes[0] || ul != expected_bytes[1] || dl != expected_bytes[2]
            {
                return None;
            }
            addrs.push([g, u, d]);
        }
        Some((addrs, rw.slab_handles().to_vec()))
    }

    /// Bulk-ensure `unique_ids` experts of a 3-projection MoE layer (up to 512 experts,
    /// supporting NVFP4, MXFP8, and affine 4-bit) are resident in slab-backed Metal memory.
    pub(crate) fn ensure_experts_resident_vec(
        &self,
        switch_names: &[String; 3],
        n_experts: usize,
        unique_ids: &[u32],
        hot_ids: &[u32],
        expected_bytes: [u32; 3],
    ) -> Result<(Vec<[u64; 3]>, Vec<*mut std::ffi::c_void>), String> {
        // A layer can fit the cache but exceed its probationary segment. Keep
        // its earlier planes eligible for reuse while loading the remaining ones.
        let prefix = switch_names[0].rfind('.').map(|i| &switch_names[0][..=i]);
        self.set_expert_pin(prefix);
        let result = self.ensure_experts_resident_vec_ex(
            switch_names,
            n_experts,
            unique_ids,
            hot_ids,
            expected_bytes,
            true,
            || {},
        );
        self.set_expert_pin(None);
        result
    }

    pub(crate) fn ensure_experts_resident_vec_ex<F: FnMut()>(
        &self,
        switch_names: &[String; 3],
        n_experts: usize,
        unique_ids: &[u32],
        hot_ids: &[u32],
        expected_bytes: [u32; 3],
        touch_hits: bool,
        mut on_early_progress: F,
    ) -> Result<(Vec<[u64; 3]>, Vec<*mut std::ffi::c_void>), String> {
        let Some(cache) = &self.experts else {
            return Err("routed MoE requires an active expert cache".into());
        };
        if !cache.borrow().slab_enabled() {
            return Err("expert cache slabs unavailable".into());
        }
        if n_experts > crate::experts::MAX_RESIDENT_EXPERTS {
            return Err(format!("expert count {n_experts} exceeds {}", crate::experts::MAX_RESIDENT_EXPERTS));
        }
        for &id_u32 in unique_ids {
            if (id_u32 as usize) >= n_experts {
                return Err(format!("expert {id_u32} out of bounds ({n_experts})"));
            }
        }
        let decode_mode = unique_ids.len() < 64;
        let mut fired_early = false;
        for attempt in 0..2 {
            let mut missing: Vec<(usize, usize)> = Vec::new();
            {
                let mut rw = cache.borrow_mut();
                for &id_u32 in unique_ids {
                    let id = id_u32 as usize;
                    for (j, name) in switch_names.iter().enumerate() {
                        let ready = rw
                            .ready_addrs(name)
                            .is_some_and(|arr| arr[id].0 != 0 && arr[id].1 == expected_bytes[j]);
                        if ready {
                            if attempt == 0 && touch_hits {
                                if decode_mode {
                                    let _ = rw.get(name, id)?;
                                } else {
                                    let _ = rw.get_scan(name, id)?;
                                }
                            }
                        } else {
                            missing.push((j, id));
                        }
                    }
                }
            }
            if missing.is_empty() {
                break;
            }
            const PIPE: usize = 128;
            let mut scheduled = 0usize;
            for resolve_idx in 0..missing.len() {
                while scheduled < missing.len() && scheduled < resolve_idx + PIPE {
                    let (j, id) = missing[scheduled];
                    self.prefetch_expert(&switch_names[j], id)?;
                    scheduled += 1;
                }
                let (j, id) = missing[resolve_idx];
                let _ = cache.borrow_mut().get(&switch_names[j], id)?;
                // Once all missing planes of this layer are queued and the first 2 planes have
                // resolved (~1 ms, after async overlap_hits finishes gate_{L+1}), fire early
                // L+1 speculative prefetch so idle tail-wave reader threads saturate QD=16!
                if !fired_early && attempt == 0 && scheduled == missing.len() && resolve_idx >= 1 {
                    fired_early = true;
                    on_early_progress();
                }
            }
        }
        if !hot_ids.is_empty() {
            let mut rw = cache.borrow_mut();
            for &id_u32 in hot_ids {
                let id = id_u32 as usize;
                for name in switch_names {
                    rw.promote_hot(name, id);
                }
            }
        }
        let rw = cache.borrow();
        let tg = rw.ready_addrs(&switch_names[0]).ok_or("missing gate ready_addrs")?;
        let tu = rw.ready_addrs(&switch_names[1]).ok_or("missing up ready_addrs")?;
        let td = rw.ready_addrs(&switch_names[2]).ok_or("missing down ready_addrs")?;
        let mut addrs = vec![[0u64; 3]; n_experts];
        for &id_u32 in unique_ids {
            let id = id_u32 as usize;
            let (g, gl) = tg[id];
            let (u, ul) = tu[id];
            let (d, dl) = td[id];
            if g == 0 || u == 0 || d == 0
                || gl != expected_bytes[0] || ul != expected_bytes[1] || dl != expected_bytes[2]
            {
                return Err(format!("expert {id} incomplete after bulk load"));
            }
            addrs[id] = [g, u, d];
        }
        let slabs = rw.slab_handles().to_vec();
        Ok((addrs, slabs))
    }

    pub(crate) fn expert_cache_budget(&self) -> usize {
        self.experts.as_ref().map_or(0, |c| c.borrow().budget())
    }

    pub(crate) fn record_expert_prefill_freq(&self, names: &[String; 3], expert: usize, hits: u16) {
        if let Some(cache) = &self.experts {
            let mut rw = cache.borrow_mut();
            for name in names {
                rw.record_prefill_freq(name, expert, hits);
            }
        }
    }

    pub(crate) fn record_expert_bytes_read(&self, bytes: usize) {
        if let Some(cache) = &self.experts {
            cache.borrow().record_bytes_read(bytes);
        }
    }

    pub(crate) fn insert_preloaded_expert_3_padded(
        &self,
        names: &[String; 3],
        expert: usize,
        planes: [&[u8]; 3],
        slab_bytes: [usize; 3],
        freq_hits: u16,
        promote: bool,
    ) -> Result<bool, String> {
        let Some(cache) = &self.experts else {
            return Ok(false);
        };
        let gpu = self.gpu()?;
        let mut rw = cache.borrow_mut();
        rw.preflight_slab(gpu)?;
        let mut ok = true;
        for j in 0..3 {
            ok &= rw.insert_preloaded_padded(&names[j], expert, planes[j], slab_bytes[j], gpu, freq_hits, promote)?;
        }
        Ok(ok)
    }

    /// Open fresh independent shard reader descriptors for single-pass contiguous
    /// micro-batched prefill (`F_NOCACHE=1` opt-in via `EMLX_EXPERT_NOCACHE=1`).
    pub(crate) fn open_prefill_reader_files(&self) -> Result<Vec<std::fs::File>, String> {
        let files = self.open_expert_reader_files()?;
        #[cfg(target_os = "macos")]
        if std::env::var("EMLX_EXPERT_NOCACHE").ok().as_deref() == Some("1") {
            use std::os::unix::io::AsRawFd;
            unsafe extern "C" {
                fn fcntl(fd: i32, cmd: i32, ...) -> i32;
            }
            const F_RDAHEAD: i32 = 45;
            const F_NOCACHE: i32 = 48;
            for f in &files {
                let fd = f.as_raw_fd();
                unsafe {
                    let _ = fcntl(fd, F_RDAHEAD, 0);
                    let _ = fcntl(fd, F_NOCACHE, 1);
                }
            }
        }
        Ok(files)
    }

    /// Raw file layout for one stacked 3D affine expert tensor (`[n_exp, rows, ...]`)
    /// so single-pass layer-by-layer prefill can stream contiguous micro-batches directly
    /// from NVMe into a double-buffered Metal arena without touching SLRU cache!
    pub(crate) fn expert_affine_file_layout(
        &self,
        base: &str,
    ) -> Result<((usize, u64, usize), (usize, u64, usize), (usize, u64, usize), usize), String> {
        let w = self.entry(&format!("{base}.weight"))?;
        if w.shape.len() != 3 || w.shape[0] == 0 {
            return Err(format!("{base}: expected 3D stacked affine expert tensor"));
        }
        let n = w.shape[0];
        let s = self.entry(&format!("{base}.scales"))?;
        let b = self.entry(&format!("{base}.biases"))?;
        if !w.range.len().is_multiple_of(n)
            || !s.range.len().is_multiple_of(n)
            || !b.range.len().is_multiple_of(n)
        {
            return Err(format!("{base}: expert tensor byte length not divisible by {n}"));
        }
        Ok((
            (w.shard, w.range.start as u64, w.range.len() / n),
            (s.shard, s.range.start as u64, s.range.len() / n),
            (b.shard, b.range.start as u64, b.range.len() / n),
            n,
        ))
    }

    /// Touch all currently-resident `unique_ids` (promoting them to protected MRU tail so they
    /// cannot be evicted while an overlapped GPU CB reads them!) and immediately enqueue async
    /// SSD `pread` jobs for every missing `(w1, w3, w2)` plane without blocking.
    /// Returns `(n_hit_experts, n_miss_planes)`!
    pub(crate) fn start_prefetch_experts_3(
        &self,
        switch_names: &[String; 3],
        unique_ids: &[u32],
        expected_bytes: [u32; 3],
        is_mxfp4: bool,
    ) -> Result<(usize, usize), String> {
        let Some(cache) = &self.experts else {
            return Ok((0, 0));
        };
        let mut missing: Vec<(usize, usize)> = Vec::new();
        let mut hit_experts = 0usize;
        let decode_mode = unique_ids.len() < 64;
        {
            let mut rw = cache.borrow_mut();
            if !rw.slab_enabled() {
                return Ok((0, 0));
            }
            for &id_u32 in unique_ids {
                let id = id_u32 as usize;
                let mut all_hit = true;
                for (j, name) in switch_names.iter().enumerate() {
                    let ready = rw
                        .ready_addrs(name)
                        .is_some_and(|arr| arr[id].0 != 0 && arr[id].1 == expected_bytes[j]);
                    if ready {
                        if decode_mode {
                            let _ = rw.get(name, id)?;
                        } else {
                            let _ = rw.get_scan(name, id)?;
                        }
                    } else {
                        all_hit = false;
                        missing.push((j, id));
                    }
                }
                if all_hit {
                    hit_experts += 1;
                }
            }
        }
        let n_miss = missing.len();
        const MAX_PREFETCH: usize = 64;
        for &(j, id) in missing.iter().take(MAX_PREFETCH) {
            if is_mxfp4 {
                self.prefetch_mxfp4_expert(&switch_names[j], id)?;
            } else {
                self.prefetch_expert(&switch_names[j], id)?;
            }
        }
        Ok((hit_experts, n_miss))
    }

    /// Bulk-ensure all `unique_ids` experts of `switch_names` (gate/up/down) are resident
    /// in slab-backed Metal buffers, pipelining disk reads up to 6 planes ahead while
    /// preserving bounded LRU residency and accurate hit/miss/byte counters.
    pub(crate) fn ensure_experts_resident(
        &self,
        switch_names: &[String; 3],
        unique_ids: &[u32],
        hot_ids: &[u32],
        expected_bytes: [u32; 3],
    ) -> Result<([[u64; 3]; 256], Vec<*mut std::ffi::c_void>), String> {
        let Some(cache) = &self.experts else {
            return Err("batched prefill MoE requires an active expert cache".into());
        };
        if !cache.borrow().slab_enabled() {
            return Err("expert cache slabs unavailable".into());
        }
        for &id_u32 in unique_ids {
            if (id_u32 as usize) >= 256 {
                return Err(format!("expert {id_u32} out of bounds (256)"));
            }
        }
        // Pass 1: promote already-resident planes of this layer to the protected LRU tail
        // BEFORE scheduling missing planes so evictions from probationary head never evict
        // experts needed by this exact layer/group.
        for attempt in 0..2 {
            let mut missing: Vec<(usize, usize)> = Vec::new();
            {
                let mut rw = cache.borrow_mut();
                for &id_u32 in unique_ids {
                    let id = id_u32 as usize;
                    for (j, name) in switch_names.iter().enumerate() {
                        let ready = rw
                            .ready_addrs(name)
                            .is_some_and(|arr| arr[id].0 != 0 && arr[id].1 == expected_bytes[j]);
                        if ready {
                            if attempt == 0 {
                                let _ = rw.get_scan(name, id)?;
                            }
                        } else {
                            missing.push((j, id));
                        }
                    }
                }
            }
            if missing.is_empty() {
                break;
            }
            // Pipeline up to 24 disk reads ahead across the 4-thread reader pool
            // without blocking the sync_channel(32) queue, then resolve cleanly.
            const PIPE: usize = 128;
            let mut scheduled = 0usize;
            for resolve_idx in 0..missing.len() {
                while scheduled < missing.len() && scheduled < resolve_idx + PIPE {
                    let (j, id) = missing[scheduled];
                    self.prefetch_expert(&switch_names[j], id)?;
                    scheduled += 1;
                }
                let (j, id) = missing[resolve_idx];
                let _ = cache.borrow_mut().get(&switch_names[j], id)?;
            }
        }
        // Promote this layer's hottest experts into the protected SLRU segment so
        // bounded-cache prefills retain hot experts across all layers instead of
        // letting late-layer cold tail experts evict early-layer hot experts.
        if !hot_ids.is_empty() {
            let mut rw = cache.borrow_mut();
            for &id_u32 in hot_ids {
                let id = id_u32 as usize;
                for name in switch_names {
                    rw.promote_hot(name, id);
                }
            }
        }
        let rw = cache.borrow();
        let tg = rw.ready_addrs(&switch_names[0]).ok_or("missing gate ready_addrs")?;
        let tu = rw.ready_addrs(&switch_names[1]).ok_or("missing up ready_addrs")?;
        let td = rw.ready_addrs(&switch_names[2]).ok_or("missing down ready_addrs")?;
        let mut addrs = [[0u64; 3]; 256];
        for &id_u32 in unique_ids {
            let id = id_u32 as usize;
            let (g, gl) = tg[id];
            let (u, ul) = tu[id];
            let (d, dl) = td[id];
            if g == 0 || u == 0 || d == 0
                || gl != expected_bytes[0] || ul != expected_bytes[1] || dl != expected_bytes[2]
            {
                return Err(format!("expert {id} incomplete after bulk load"));
            }
            addrs[id] = [g, u, d];
        }
        let slabs = rw.slab_handles().to_vec();
        Ok((addrs, slabs))
    }

    /// Touch LRU entries for a completed 3-plane (w1/w3/w2) MoE layer.
    pub(crate) fn touch_experts_3(&self, names: &[String; 3], ids: &[u32]) -> Result<(), String> {
        let mut cache = self.experts.as_ref().ok_or("missing expert cache")?.borrow_mut();
        cache.touch_selected(names, ids)
    }

    /// Touch LRU entries for a completed 2-plane (w1/w2) MoE layer.
    pub(crate) fn touch_experts_2(&self, names: &[String; 2], ids: &[u32]) -> Result<(), String> {
        let mut cache = self.experts.as_ref().ok_or("missing expert cache")?.borrow_mut();
        cache.touch_selected_2(names, ids)
    }

    /// Bulk-ensure `unique_ids` experts of a 2-plane MoE layer (e.g. Mistral 5 w1/w2)
    /// are resident in slabbed Metal storage, pipelining up to 24 concurrent disk reads.
    /// Returns `Ok(true)` if all requested experts fit and are ready in slabbed GPU memory,
    /// or `Ok(false)` if the bounded cache budget is too small to hold them simultaneously.
    /// Non-blocking prefetch of ONLY the exact selected missing experts for a 2-plane MoE
    /// layer into the background reader pool, overlapping storage reads with GPU attention/FFN.
    pub(crate) fn prefetch_experts_2(
        &self,
        switch_names: &[String; 2],
        unique_ids: &[u32],
        expected_bytes: u32,
    ) -> Result<(), String> {
        let Some(cache) = &self.experts else { return Ok(()) };
        let missing: Vec<(usize, usize)> = {
            let ro = cache.borrow();
            if !ro.slab_enabled() {
                return Ok(());
            }
            let need = unique_ids.len().saturating_mul(2).saturating_mul(expected_bytes as usize);
            if need > ro.budget() / 4 {
                return Ok(());
            }
            let mut out = Vec::new();
            for &id_u32 in unique_ids {
                let id = id_u32 as usize;
                for (j, name) in switch_names.iter().enumerate() {
                    if !ro.contains(name, id) {
                        out.push((j, id));
                    }
                }
            }
            out
        };
        // Bound non-blocking queue depth to channel capacity (1024 for >=256 MiB cache).
        for &(j, id) in missing.iter().take(1024) {
            self.prefetch_expert(&switch_names[j], id)?;
        }
        Ok(())
    }

    pub(crate) fn ensure_experts_resident_2(
        &self,
        switch_names: &[String; 2],
        unique_ids: &[u32],
        expected_bytes: u32,
    ) -> Result<bool, String> {
        self.ensure_experts_resident_2_mode(switch_names, unique_ids, expected_bytes, false)
    }

    pub(crate) fn ensure_experts_resident_2_scan(
        &self,
        switch_names: &[String; 2],
        unique_ids: &[u32],
        expected_bytes: u32,
    ) -> Result<bool, String> {
        self.ensure_experts_resident_2_mode(switch_names, unique_ids, expected_bytes, true)
    }

    fn ensure_experts_resident_2_mode(
        &self,
        switch_names: &[String; 2],
        unique_ids: &[u32],
        expected_bytes: u32,
        scan_mode: bool,
    ) -> Result<bool, String> {
        let Some(cache) = &self.experts else {
            return Ok(false);
        };
        {
            let ro = cache.borrow();
            if !ro.slab_enabled() {
                return Ok(false);
            }
            let need = unique_ids.len().saturating_mul(2).saturating_mul(expected_bytes as usize);
            if need > ro.budget() {
                return Ok(false);
            }
        }
        for &id_u32 in unique_ids {
            if (id_u32 as usize) >= crate::experts::MAX_RESIDENT_EXPERTS {
                return Err(format!(
                    "expert {id_u32} out of bounds ({})",
                    crate::experts::MAX_RESIDENT_EXPERTS
                ));
            }
        }
        for attempt in 0..2 {
            let mut missing: Vec<(usize, usize)> = Vec::new();
            {
                let mut rw = cache.borrow_mut();
                for &id_u32 in unique_ids {
                    let id = id_u32 as usize;
                    for (j, name) in switch_names.iter().enumerate() {
                        let ready = rw
                            .ready_addrs(name)
                            .is_some_and(|arr| arr[id].0 != 0 && arr[id].1 == expected_bytes);
                        if ready {
                            if attempt == 0 {
                                let _ = if scan_mode { rw.get_scan(name, id)? } else { rw.get(name, id)? };
                            }
                        } else {
                            rw.evict_unslabbed(name, id)?;
                            missing.push((j, id));
                        }
                    }
                }
            }
            if missing.is_empty() {
                break;
            }
            const PIPE: usize = 128;
            let mut scheduled = 0usize;
            for resolve_idx in 0..missing.len() {
                while scheduled < missing.len() && scheduled < resolve_idx + PIPE {
                    let (j, id) = missing[scheduled];
                    self.prefetch_expert(&switch_names[j], id)?;
                    scheduled += 1;
                }
                let (j, id) = missing[resolve_idx];
                let mut rw = cache.borrow_mut();
                let _ = if scan_mode { rw.get_scan(&switch_names[j], id)? } else { rw.get(&switch_names[j], id)? };
            }
        }
        let rw = cache.borrow();
        let (Some(t0), Some(t1)) = (rw.ready_addrs(&switch_names[0]), rw.ready_addrs(&switch_names[1])) else {
            return Ok(false);
        };
        for &id_u32 in unique_ids {
            let id = id_u32 as usize;
            let (a0, l0) = t0[id];
            let (a1, l1) = t1[id];
            if a0 == 0 || a1 == 0 || l0 != expected_bytes || l1 != expected_bytes {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// Returns `(plane_base, num_experts, is_mxfp4)` for all stacked MoE expert planes
    /// if and only if the ENTIRE set fits comfortably within the slabbed expert cache
    /// budget (<= 95% of budget, >= 256 MiB cache). Used for non-blocking idle background
    /// pre-warming so boot time stays instant while subsequent prefills/decodes see 0 misses.
    pub(crate) fn prewarmable_expert_planes(&self) -> Vec<(String, usize, bool)> {
        if std::env::var_os("EMLX_NO_PREWARM").is_some() {
            return Vec::new();
        }
        let Some(cache) = &self.experts else { return Vec::new() };
        let budget = {
            let ro = cache.borrow();
            if !ro.slab_enabled() || ro.budget() < (256 << 20) {
                return Vec::new();
            }
            ro.budget()
        };
        let mut planes: Vec<(String, usize, bool)> = Vec::new();
        let mut total_bytes: usize = 0;
        for (idx, name) in self.entry_names.iter().enumerate() {
            let Some(base) = name.strip_suffix(".weight") else { continue };
            if !base.contains(".switch_mlp.") {
                continue;
            }
            let entry = &self.entries[idx];
            if entry.shape.len() != 3 || entry.shape[0] == 0 || entry.shape[0] > crate::experts::MAX_RESIDENT_EXPERTS {
                continue;
            }
            let n_exp = entry.shape[0];
            if let Ok(Some(pb)) = self.mxfp4_plane_bytes(base) {
                total_bytes = total_bytes.saturating_add((pb as usize).saturating_mul(n_exp));
                planes.push((base.to_owned(), n_exp, true));
            } else if let Ok(pb) = self.expert_plane_bytes(base) {
                total_bytes = total_bytes.saturating_add((pb as usize).saturating_mul(n_exp));
                planes.push((base.to_owned(), n_exp, false));
            }
        }
        if planes.is_empty() || total_bytes == 0 || total_bytes > budget.saturating_sub(budget / 20) {
            return Vec::new();
        }
        planes.sort_by(|a, b| a.0.cmp(&b.0));
        planes
    }

    /// Incrementally pre-warm up to `max_loads` missing expert planes using the
    /// parallel reader pool. Returns `true` while more planes remain to be checked.
    pub(crate) fn prewarm_expert_step(
        &self,
        planes: &[(String, usize, bool)],
        cursor: &mut (usize, usize),
        max_loads: usize,
    ) -> bool {
        let Some(cache) = &self.experts else { return false };
        let mut batch: Vec<(usize, usize)> = Vec::with_capacity(max_loads);
        {
            let ro = cache.borrow();
            while cursor.0 < planes.len() && batch.len() < max_loads {
                let (ref base, n_exp, _) = planes[cursor.0];
                let e = cursor.1;
                if e >= n_exp {
                    cursor.0 += 1;
                    cursor.1 = 0;
                    continue;
                }
                cursor.1 += 1;
                if !ro.contains(base, e) {
                    batch.push((cursor.0, e));
                }
            }
        }
        if batch.is_empty() {
            return cursor.0 < planes.len();
        }
        let mut scheduled: Vec<(usize, usize)> = Vec::with_capacity(batch.len());
        for &(pi, e) in &batch {
            let (ref base, _, is_mxfp4) = planes[pi];
            let ok = if is_mxfp4 {
                self.prefetch_mxfp4_expert(base, e).is_ok()
            } else {
                self.prefetch_expert(base, e).is_ok()
            };
            if ok {
                scheduled.push((pi, e));
            }
        }
        {
            let mut rw = cache.borrow_mut();
            for &(pi, e) in &scheduled {
                let _ = rw.get_scan(&planes[pi].0, e);
            }
        }
        cursor.0 < planes.len()
    }

    /// Synchronously pre-warm all stacked MoE expert planes when the entire set
    /// fits within the configured slabbed expert cache budget (no-op otherwise).
    pub fn prewarm_experts(&self) -> usize {
        let planes = self.prewarmable_expert_planes();
        if planes.is_empty() {
            return 0;
        }
        let mut cursor = (0usize, 0usize);
        while self.prewarm_expert_step(&planes, &mut cursor, 128) {}
        planes.len()
    }

    pub(crate) fn expert_plane_bytes(&self, base: &str) -> Result<u32, String> {
        let (_, m) = self.matrix(base, Some(0))?;
        let mut total = m.data.len();
        if let Some(q) = m.affine {
            total += q.scales.len() + q.biases.len();
        } else if let Some(nq) = m.native_quant {
            total += nq.scales.len();
        }
        u32::try_from(total).map_err(|_| format!("{base}: expert plane exceeds u32"))
    }

    /// Return `(QuantFormat, per_expert_scales)` for native NVFP4 / MXFP8 / MXFP4 stacked experts.
    pub(crate) fn expert_native_quant_spec(&self, base: &str) -> Result<Option<(QuantFormat, Vec<f32>)>, String> {
        let (t, m) = self.matrix(base, Some(0))?;
        let Some(nq) = m.native_quant else { return Ok(None) };
        let n = t.shape[0];
        let scales = if let Some(layout) = t.native_quant.get() {
            if layout.expert_scales.len() == n {
                layout.expert_scales.clone()
            } else {
                vec![layout.tensor_scale; n]
            }
        } else {
            vec![nq.tensor_scale; n]
        };
        Ok(Some((nq.format, scales)))
    }

    pub(crate) fn expert_affine_spec(&self, base: &str) -> Result<Option<(usize, usize, Dtype)>, String> {
        let (_, m) = self.matrix(base, Some(0))?;
        Ok(m.affine.map(|q| (q.bits, q.group, q.dtype)))
    }

    /// Return byte size of one expert plane of an MXFP4 (`bits=4, group=32, U8` scales)
    /// stacked `[experts, rows, cols/8]` weight + `[experts, rows, cols/32]` scales tensor.
    pub(crate) fn mxfp4_plane_bytes(&self, base: &str) -> Result<Option<u32>, String> {
        let (defaults, spec) = self.quant_spec(base);
        let mode = spec.get("mode").or_else(|| defaults.get("mode")).and_then(Value::as_str);
        let bits = spec.get("bits").or_else(|| defaults.get("bits")).and_then(Value::as_u64);
        let group = spec.get("group_size").or_else(|| defaults.get("group_size")).and_then(Value::as_u64);
        if mode != Some("mxfp4") || bits != Some(4) || group.unwrap_or(32) != 32 {
            return Ok(None);
        }
        let w = self.entry(&format!("{base}.weight"))?;
        let s = self.entry(&format!("{base}.scales"))?;
        if w.dtype != Dtype::U32 || s.dtype != Dtype::U8 || w.shape.len() != 3 || s.shape.len() != 3 {
            return Ok(None);
        }
        let n = w.shape[0];
        if n == 0 || s.shape[0] != n || s.shape[1] != w.shape[1] || w.shape[2] != s.shape[2] * 4 {
            return Ok(None);
        }
        let w_per = w.range.len() / n;
        let s_per = s.range.len() / n;
        if w_per % 256 != 0 || s_per % 256 != 0 {
            return Ok(None);
        }
        Ok(u32::try_from(w_per + s_per).ok())
    }

    pub(crate) fn prefetch_mxfp4_expert(&self, base: &str, index: usize) -> Result<(), String> {
        let Some(cache) = &self.experts else { return Ok(()) };
        if cache.borrow().contains(base, index) { return Ok(()); }
        let w = self.entry(&format!("{base}.weight"))?;
        let s = self.entry(&format!("{base}.scales"))?;
        if w.shape.len() != 3 || s.shape.len() != 3 || w.shape[0] == 0 || s.shape[0] != w.shape[0] {
            return Err(format!("{base}: invalid stacked MXFP4 expert shape {:?} / {:?}", w.shape, s.shape));
        }
        let n = w.shape[0];
        if index >= n {
            return Err(format!("{base}: expert {index} out of bounds ({n})"));
        }
        if !w.range.len().is_multiple_of(n) || !s.range.len().is_multiple_of(n) {
            return Err(format!("{base}: MXFP4 expert tensor byte length not divisible by {n}"));
        }
        let w_per = w.range.len() / n;
        let s_per = s.range.len() / n;
        let ranges = vec![
            (w.shard, w.range.start + index * w_per..w.range.start + (index + 1) * w_per),
            (s.shard, s.range.start + index * s_per..s.range.start + (index + 1) * s_per),
        ];
        let conv_f16 = self.entry(&format!("{base}.scales")).is_ok_and(|e| e.dtype == Dtype::F16);
        cache.borrow_mut().schedule(base, index, ranges, Some((self.gpu()?, false)), conv_f16)
    }

    pub(crate) fn prefetch_mxfp4_experts_2(
        &self,
        switch_names: &[String; 2],
        unique_ids: &[u32],
        expected_bytes: u32,
    ) -> Result<(), String> {
        let Some(cache) = &self.experts else {
            return Ok(());
        };
        let missing: Vec<(usize, usize)> = {
            let rw = cache.borrow();
            if !rw.slab_enabled() {
                return Ok(());
            }
            let mut m = Vec::new();
            for &id_u32 in unique_ids {
                let id = id_u32 as usize;
                for (j, name) in switch_names.iter().enumerate() {
                    let ready = rw
                        .ready_addrs(name)
                        .is_some_and(|arr| arr[id].0 != 0 && arr[id].1 == expected_bytes);
                    if !ready {
                        m.push((j, id));
                    }
                }
            }
            m
        };
        for (j, id) in missing {
            self.prefetch_mxfp4_expert(&switch_names[j], id)?;
        }
        Ok(())
    }

    pub(crate) fn ensure_mxfp4_experts_resident_2(
        &self,
        switch_names: &[String; 2],
        unique_ids: &[u32],
        expected_bytes: u32,
    ) -> Result<bool, String> {
        self.ensure_mxfp4_experts_resident_2_mode(switch_names, unique_ids, expected_bytes, false)
    }

    pub(crate) fn ensure_mxfp4_experts_resident_2_scan(
        &self,
        switch_names: &[String; 2],
        unique_ids: &[u32],
        expected_bytes: u32,
    ) -> Result<bool, String> {
        self.ensure_mxfp4_experts_resident_2_mode(switch_names, unique_ids, expected_bytes, true)
    }

    fn ensure_mxfp4_experts_resident_2_mode(
        &self,
        switch_names: &[String; 2],
        unique_ids: &[u32],
        expected_bytes: u32,
        scan_mode: bool,
    ) -> Result<bool, String> {
        let Some(cache) = &self.experts else { return Ok(false) };
        for &id_u32 in unique_ids {
            if (id_u32 as usize) >= crate::experts::MAX_RESIDENT_EXPERTS {
                return Err(format!(
                    "expert {id_u32} out of bounds ({})",
                    crate::experts::MAX_RESIDENT_EXPERTS
                ));
            }
        }
        {
            let ro = cache.borrow();
            if !ro.slab_enabled() { return Ok(false); }
            let need = unique_ids.len().saturating_mul(2).saturating_mul(expected_bytes as usize);
            if need > ro.budget() { return Ok(false); }
        }
        for attempt in 0..2 {
            let mut missing: Vec<(usize, usize)> = Vec::new();
            {
                let mut rw = cache.borrow_mut();
                for &id_u32 in unique_ids {
                    let id = id_u32 as usize;
                    for (j, name) in switch_names.iter().enumerate() {
                        let ready = rw
                            .ready_addrs(name)
                            .is_some_and(|arr| arr[id].0 != 0 && arr[id].1 == expected_bytes);
                        if ready {
                            if attempt == 0 {
                                let _ = if scan_mode { rw.get_scan(name, id)? } else { rw.get(name, id)? };
                            }
                        } else {
                            missing.push((j, id));
                        }
                    }
                }
            }
            if missing.is_empty() { break; }
            const PIPE: usize = 128;
            let mut scheduled = 0usize;
            for resolve_idx in 0..missing.len() {
                while scheduled < missing.len() && scheduled < resolve_idx + PIPE {
                    let (j, id) = missing[scheduled];
                    self.prefetch_mxfp4_expert(&switch_names[j], id)?;
                    scheduled += 1;
                }
                let (j, id) = missing[resolve_idx];
                let mut rw = cache.borrow_mut();
                let _ = if scan_mode { rw.get_scan(&switch_names[j], id)? } else { rw.get(&switch_names[j], id)? };
            }
        }
        let rw = cache.borrow();
        let (Some(t0), Some(t1)) = (rw.ready_addrs(&switch_names[0]), rw.ready_addrs(&switch_names[1])) else {
            return Ok(false);
        };
        for &id_u32 in unique_ids {
            let id = id_u32 as usize;
            let (a0, l0) = t0[id];
            let (a1, l1) = t1[id];
            if a0 == 0 || a1 == 0 || l0 != expected_bytes || l1 != expected_bytes {
                return Ok(false);
            }
        }
        Ok(true)
    }

    pub(crate) fn ensure_mxfp4_experts_resident_3(
        &self,
        switch_names: &[String; 3],
        unique_ids: &[u32],
        expected_bytes: [u32; 3],
    ) -> Result<bool, String> {
        let Some(cache) = &self.experts else { return Ok(false) };
        for &id_u32 in unique_ids {
            if (id_u32 as usize) >= crate::experts::MAX_RESIDENT_EXPERTS {
                return Err(format!(
                    "expert {id_u32} out of bounds ({})",
                    crate::experts::MAX_RESIDENT_EXPERTS
                ));
            }
        }
        {
            let ro = cache.borrow();
            if !ro.slab_enabled() { return Ok(false); }
            let per_exp: usize = expected_bytes.iter().map(|&b| b as usize).sum();
            let need = unique_ids.len().saturating_mul(per_exp);
            if need > ro.budget() { return Ok(false); }
        }
        for attempt in 0..2 {
            let mut missing: Vec<(usize, usize)> = Vec::new();
            {
                let mut rw = cache.borrow_mut();
                for &id_u32 in unique_ids {
                    let id = id_u32 as usize;
                    for (j, name) in switch_names.iter().enumerate() {
                        let ready = rw
                            .ready_addrs(name)
                            .is_some_and(|arr| arr[id].0 != 0 && arr[id].1 == expected_bytes[j]);
                        if ready {
                            if attempt == 0 {
                                let _ = rw.get(name, id)?;
                            }
                        } else {
                            rw.evict_unslabbed(name, id)?;
                            missing.push((j, id));
                        }
                    }
                }
            }
            if missing.is_empty() { break; }
            const PIPE: usize = 128;
            let mut scheduled = 0usize;
            for resolve_idx in 0..missing.len() {
                while scheduled < missing.len() && scheduled < resolve_idx + PIPE {
                    let (j, id) = missing[scheduled];
                    self.prefetch_mxfp4_expert(&switch_names[j], id)?;
                    scheduled += 1;
                }
                let (j, id) = missing[resolve_idx];
                let _ = cache.borrow_mut().get(&switch_names[j], id)?;
            }
        }
        let rw = cache.borrow();
        let (Some(t0), Some(t1), Some(t2)) = (
            rw.ready_addrs(&switch_names[0]),
            rw.ready_addrs(&switch_names[1]),
            rw.ready_addrs(&switch_names[2]),
        ) else {
            return Ok(false);
        };
        for &id_u32 in unique_ids {
            let id = id_u32 as usize;
            let (a0, l0) = t0[id];
            let (a1, l1) = t1[id];
            let (a2, l2) = t2[id];
            if a0 == 0 || a1 == 0 || a2 == 0
                || l0 != expected_bytes[0] || l1 != expected_bytes[1] || l2 != expected_bytes[2]
            {
                return Ok(false);
            }
        }
        Ok(true)
    }

    pub fn is_janght_deepseek_v41(&self) -> bool {
        let t = self.text();
        let mt = t.get("model_type").and_then(Value::as_str).unwrap_or("");
        let top_mt = self.config.get("model_type").and_then(Value::as_str).unwrap_or("");
        let is_v41 = matches!(mt, "deepseek_v41" | "deepseek_v41_text")
            || matches!(top_mt, "deepseek_v41" | "deepseek_v41_text");
        if !is_v41 {
            return false;
        }
        self.has("layers.0.ffn.experts.gate_proj.jt_packed")
            || self.has("language_model.layers.0.ffn.experts.gate_proj.jt_packed")
            || self.has("layers.0.ffn.experts.gate_proj.tq2_packed")
            || self.has("language_model.layers.0.ffn.experts.gate_proj.tq2_packed")
    }

    pub(crate) fn jang_plane_layout(
        &self,
        base: &str,
        expected_cols: usize,
    ) -> Result<Option<JangPlaneLayout>, String> {
        let align256 = |n: usize| (n + 255) & !255;
        let jt_name = format!("{base}.jt_packed");
        if self.has(&jt_name) {
            let pk = self.entry(&jt_name)?;
            let sc = self.entry(&format!("{base}.jt_scale"))?;
            let su_e = self.entry(&format!("{base}.jt_su"))?;
            let oc_e = self.entry(&format!("{base}.jt_ocol"))?;
            let wo_e = self.entry(&format!("{base}.jt_wout"))?;
            if pk.dtype != Dtype::U32 || pk.shape.len() != 3 || pk.shape[0] == 0 || pk.shape[1] == 0 || pk.shape[2] == 0 {
                return Err(format!("{jt_name}: expected non-empty 3D U32 tensor, got {:?} {:?}", pk.dtype, pk.shape));
            }
            if expected_cols == 0 {
                return Err(format!("{jt_name}: expected_cols must be positive"));
            }
            let n_experts = pk.shape[0];
            let rows = pk.shape[1];
            let w_words = pk.shape[2];
            if su_e.shape != [expected_cols] {
                return Err(format!("{base}.jt_su: expected shape [{expected_cols}], got {:?}", su_e.shape));
            }
            if sc.shape != [n_experts, rows] || sc.dtype != Dtype::F32 {
                return Err(format!("{base}.jt_scale: expected F32 [{n_experts}, {rows}], got {:?} {:?}", sc.dtype, sc.shape));
            }
            if oc_e.shape.len() != 2 || oc_e.shape[0] != n_experts || oc_e.dtype != Dtype::I32 {
                return Err(format!("{base}.jt_ocol: expected I32 [{n_experts}, n_out], got {:?} {:?}", oc_e.dtype, oc_e.shape));
            }
            let n_out_disk = oc_e.shape[1];
            if wo_e.shape != [n_experts, rows, n_out_disk] || wo_e.dtype != Dtype::F16 {
                return Err(format!("{base}.jt_wout: expected F16 [{n_experts}, {rows}, {n_out_disk}], got {:?} {:?}", wo_e.dtype, wo_e.shape));
            }
            let (_, spec) = self.quant_spec(base);
            let kbits_x4 = if let Some(k) = spec.get("kbits").and_then(Value::as_f64) {
                let x4 = (k * 4.0).round() as u32;
                let expect_w = jangt_words_per_row(expected_cols, x4)
                    .ok_or_else(|| format!("{base}: unsupported JANGT kbits={k}"))?;
                if expect_w != w_words {
                    return Err(format!("{base}: jt_packed w_words={w_words} != expected {expect_w} for kbits={k} cols={expected_cols}"));
                }
                x4
            } else {
                infer_jangt_kbits_x4(expected_cols, w_words).ok_or_else(|| {
                    format!("{base}: could not infer JANGT kbits from cols={expected_cols}, w_words={w_words}")
                })?
            };
            let su = floats(su_e.dtype, self.data(su_e))?;
            let oc_raw = self.data(oc_e);
            let mut ocol_all = Vec::with_capacity(n_experts * n_out_disk);
            for ch in oc_raw.chunks_exact(4) {
                let col = i32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
                if col >= 0 && (col as usize) >= expected_cols {
                    return Err(format!(
                        "{base}.jt_ocol: outlier column {col} out of bounds for cols={expected_cols}"
                    ));
                }
                ocol_all.push(col);
            }
            let any_valid = ocol_all.iter().any(|&c| c >= 0);
            let n_out_eff = if any_valid { n_out_disk } else { 0 };
            if n_out_eff > 8 {
                return Err(format!(
                    "{base}.jt_ocol: n_out_eff={n_out_eff} exceeds Metal kernel maximum 8"
                ));
            }
            let first_row = &ocol_all[..n_out_disk];
            let all_equal = (1..n_experts).all(|e| &ocol_all[e * n_out_disk..(e + 1) * n_out_disk] == first_row);
            let shared_ocol = if !any_valid {
                Some(Vec::new())
            } else if all_equal {
                Some(first_row.to_vec())
            } else {
                None
            };
            let cs_name = format!("{base}.jt_cs");
            let cs_loc = if self.has(&cs_name) {
                let cs_e = self.entry(&cs_name)?;
                if cs_e.shape != [n_experts, expected_cols] || cs_e.dtype != Dtype::F32 {
                    return Err(format!("{cs_name}: expected F32 [{n_experts}, {expected_cols}], got {:?} {:?}", cs_e.dtype, cs_e.shape));
                }
                Some((cs_e.shard, cs_e.range.start as u64, expected_cols * 4))
            } else {
                None
            };
            let pk_per = rows * w_words * 4;
            let sc_per = rows * 4;
            let wo_per = rows * n_out_disk * 2;
            let oc_per = n_out_disk * 4;
            let off_scale = align256(pk_per);
            let off_wout = align256(off_scale + sc_per);
            let wout_alloc = if n_out_eff > 0 { wo_per } else { 0 };
            let off_ocol = align256(off_wout + wout_alloc);
            let ocol_alloc = if n_out_eff > 0 { oc_per } else { 0 };
            let off_cs = align256(off_ocol + ocol_alloc);
            let cs_alloc = cs_loc.map_or(0, |c| c.2);
            let used_bytes = align256(off_cs + cs_alloc);
            let slab_bytes = bucket_jang_slab_bytes(used_bytes);
            return Ok(Some(JangPlaneLayout::Jangt(JangtPlaneLayout {
                n_experts,
                rows,
                cols: expected_cols,
                w_words,
                kbits_x4,
                n_out_disk,
                n_out_eff,
                packed: (pk.shard, pk.range.start as u64, pk_per),
                scale: (sc.shard, sc.range.start as u64, sc_per),
                wout: (wo_e.shard, wo_e.range.start as u64, wo_per),
                ocol: (oc_e.shard, oc_e.range.start as u64, oc_per),
                cs: cs_loc,
                off_scale: off_scale as u32,
                off_wout: off_wout as u32,
                off_ocol: off_ocol as u32,
                off_cs: off_cs as u32,
                used_bytes: used_bytes as u32,
                slab_bytes,
                su,
                shared_ocol,
            })));
        }
        let tq_name = format!("{base}.tq2_packed");
        if self.has(&tq_name) {
            let pk = self.entry(&tq_name)?;
            let sc = self.entry(&format!("{base}.tq2_scales"))?;
            if pk.dtype != Dtype::U32 || pk.shape.len() != 3 || pk.shape[0] == 0 || pk.shape[1] == 0 || pk.shape[2] == 0 {
                return Err(format!("{tq_name}: expected non-empty 3D U32 tensor, got {:?} {:?}", pk.dtype, pk.shape));
            }
            if expected_cols == 0 {
                return Err(format!("{tq_name}: expected_cols must be positive"));
            }
            let n_experts = pk.shape[0];
            let rows = pk.shape[1];
            let w_words = pk.shape[2];
            if sc.shape != [n_experts, rows] || sc.dtype != Dtype::F16 {
                return Err(format!("{base}.tq2_scales: expected F16 [{n_experts}, {rows}], got {:?} {:?}", sc.dtype, sc.shape));
            }
            if !(w_words * 32).is_multiple_of(expected_cols) {
                return Err(format!("{tq_name}: w_words={w_words} incompatible with cols={expected_cols}"));
            }
            let bits = ((w_words * 32) / expected_cols) as u32;
            if !matches!(bits, 2 | 3 | 4) {
                return Err(format!("{tq_name}: unsupported JANGH bit width {bits}"));
            }
            let rot = self
                .config
                .get("jangtq")
                .and_then(|j| j.get("rotation"))
                .and_then(Value::as_str)
                .unwrap_or("hadamard32");
            let has_h32 = rot != "none";
            let pk_per = rows * w_words * 4;
            let sc_per = rows * 2;
            let off_scales = align256(pk_per);
            let used_bytes = align256(off_scales + sc_per);
            let slab_bytes = bucket_jang_slab_bytes(used_bytes);
            return Ok(Some(JangPlaneLayout::Jangh(JanghPlaneLayout {
                n_experts,
                rows,
                cols: expected_cols,
                bits,
                w_words,
                has_h32,
                packed: (pk.shard, pk.range.start as u64, pk_per),
                scales: (sc.shard, sc.range.start as u64, sc_per),
                off_scales: off_scales as u32,
                used_bytes: used_bytes as u32,
                slab_bytes,
            })));
        }
        Ok(None)
    }

    pub(crate) fn pack_jang_expert_bytes(
        &self,
        layout: &JangPlaneLayout,
        index: usize,
        dst: &mut [u8],
    ) -> Result<(), String> {
        dst.fill(0);
        for (shard, range, dst_off) in layout.placed_ranges(index)? {
            let src = &self.shards[shard].bytes()[range];
            dst[dst_off..dst_off + src.len()].copy_from_slice(src);
        }
        Ok(())
    }

    pub(crate) fn prefetch_jang_expert(
        &self,
        base: &str,
        layout: &JangPlaneLayout,
        index: usize,
    ) -> Result<(), String> {
        let Some(cache) = &self.experts else {
            return Ok(());
        };
        if cache.borrow().contains(base, index) {
            return Ok(());
        }
        let ranges = layout.placed_ranges(index)?;
        let slab_bytes = layout.slab_bytes() as usize;
        cache
            .borrow_mut()
            .schedule_placed(base, index, ranges, slab_bytes, self.gpu()?)
    }

    pub(crate) fn start_prefetch_jang_experts_3(
        &self,
        switch_names: &[String; 3],
        layouts: &[JangPlaneLayout; 3],
        unique_ids: &[u32],
    ) -> Result<(usize, usize), String> {
        let Some(cache) = &self.experts else {
            return Ok((0, 0));
        };
        let expected_bytes = [
            layouts[0].slab_bytes(),
            layouts[1].slab_bytes(),
            layouts[2].slab_bytes(),
        ];
        let mut missing: Vec<(usize, usize)> = Vec::new();
        let mut hit_experts = 0usize;
        let decode_mode = unique_ids.len() < 64;
        {
            let mut rw = cache.borrow_mut();
            if !rw.slab_enabled() {
                return Ok((0, 0));
            }
            for &id_u32 in unique_ids {
                let id = id_u32 as usize;
                let mut all_hit = true;
                for (j, name) in switch_names.iter().enumerate() {
                    let ready = rw
                        .ready_addrs(name)
                        .is_some_and(|arr| arr[id].0 != 0 && arr[id].1 == expected_bytes[j]);
                    if ready {
                        if decode_mode {
                            let _ = rw.get(name, id)?;
                        } else {
                            let _ = rw.get_scan(name, id)?;
                        }
                    } else {
                        all_hit = false;
                        missing.push((j, id));
                    }
                }
                if all_hit {
                    hit_experts += 1;
                }
            }
        }
        let n_miss = missing.len();
        const MAX_PREFETCH: usize = 128;
        for &(j, id) in missing.iter().take(MAX_PREFETCH) {
            self.prefetch_jang_expert(&switch_names[j], &layouts[j], id)?;
        }
        Ok((hit_experts, n_miss))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn ensure_jang_experts_resident_3_with_cb<F: FnMut()>(
        &self,
        switch_names: &[String; 3],
        layouts: &[JangPlaneLayout; 3],
        n_experts: usize,
        unique_ids: &[u32],
        hot_ids: &[u32],
        touch_hits: bool,
        mut on_early_progress: F,
    ) -> Result<(), String> {
        let Some(cache) = &self.experts else {
            return Err("JANG MoE requires an active expert cache".into());
        };
        if !cache.borrow().slab_enabled() {
            return Err("expert cache slabs unavailable".into());
        }
        let expected_bytes = [
            layouts[0].slab_bytes(),
            layouts[1].slab_bytes(),
            layouts[2].slab_bytes(),
        ];
        for &id_u32 in unique_ids {
            if (id_u32 as usize) >= n_experts {
                return Err(format!("expert {id_u32} out of bounds ({n_experts})"));
            }
        }
        let mut fired_early = false;
        let decode_mode = unique_ids.len() < 64;
        for attempt in 0..2 {
            let mut missing: Vec<(usize, usize)> = Vec::new();
            {
                let mut rw = cache.borrow_mut();
                for &id_u32 in unique_ids {
                    let id = id_u32 as usize;
                    for (j, name) in switch_names.iter().enumerate() {
                        let ready = rw
                            .ready_addrs(name)
                            .is_some_and(|arr| arr[id].0 != 0 && arr[id].1 == expected_bytes[j]);
                        if ready {
                            if attempt == 0 && touch_hits {
                                if decode_mode {
                                    let _ = rw.get(name, id)?;
                                } else {
                                    let _ = rw.get_scan(name, id)?;
                                }
                            }
                        } else {
                            rw.evict_unslabbed(name, id)?;
                            missing.push((j, id));
                        }
                    }
                }
            }
            if missing.is_empty() {
                break;
            }
            const PIPE: usize = 128;
            let mut scheduled = 0usize;
            for resolve_idx in 0..missing.len() {
                while scheduled < missing.len() && scheduled < resolve_idx + PIPE {
                    let (j, id) = missing[scheduled];
                    self.prefetch_jang_expert(&switch_names[j], &layouts[j], id)?;
                    scheduled += 1;
                }
                let (j, id) = missing[resolve_idx];
                let _ = cache.borrow_mut().get(&switch_names[j], id)?;
                if !fired_early && attempt == 0 && scheduled == missing.len() && resolve_idx >= 1 {
                    fired_early = true;
                    on_early_progress();
                }
            }
        }
        if !hot_ids.is_empty() {
            let mut rw = cache.borrow_mut();
            for &id_u32 in hot_ids {
                let id = id_u32 as usize;
                for name in switch_names {
                    rw.promote_hot(name, id);
                }
            }
        }
        let rw = cache.borrow();
        let tg = rw.ready_addrs(&switch_names[0]).ok_or("missing JANG gate ready_addrs")?;
        let tu = rw.ready_addrs(&switch_names[1]).ok_or("missing JANG up ready_addrs")?;
        let td = rw.ready_addrs(&switch_names[2]).ok_or("missing JANG down ready_addrs")?;
        for &id_u32 in unique_ids {
            let id = id_u32 as usize;
            let (g, gl) = tg[id];
            let (u, ul) = tu[id];
            let (d, dl) = td[id];
            if g == 0 || u == 0 || d == 0
                || gl != expected_bytes[0] || ul != expected_bytes[1] || dl != expected_bytes[2]
            {
                return Err(format!("JANG expert {id} incomplete after bulk load"));
            }
        }
        Ok(())
    }

    /// Exact CPU reference matvec `y = x @ W_hat[index]^T` for JANGT / JANGH experts.
    pub(crate) fn jang_expert_matvec_cpu(
        &self,
        layout: &JangPlaneLayout,
        index: usize,
        x: &[f32],
    ) -> Result<Vec<f32>, String> {
        match layout {
            JangPlaneLayout::Jangt(jt) => {
                if x.len() != jt.cols {
                    return Err(format!("JANGT matvec input len {} != cols {}", x.len(), jt.cols));
                }
                let (mult, pat4, mu, isd) = jangt_rate_constants(jt.kbits_x4)?;
                let mut s_eff = jt.su.clone();
                if let Some((cs_sh, cs_off, cs_len)) = jt.cs {
                    let start = cs_off as usize + index * cs_len;
                    let raw = &self.shards[cs_sh].bytes()[start..start + cs_len];
                    for (se, ch) in s_eff.iter_mut().zip(raw.chunks_exact(4)) {
                        *se *= f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
                    }
                }
                let mut valid_oc: Vec<(usize, usize)> = Vec::new();
                if jt.n_out_eff > 0 {
                    let (oc_sh, oc_off, oc_len) = jt.ocol;
                    let start = oc_off as usize + index * oc_len;
                    let raw = &self.shards[oc_sh].bytes()[start..start + oc_len];
                    for (j, ch) in raw.chunks_exact(4).enumerate() {
                        let c = i32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
                        if c >= 0 {
                            let cu = c as usize;
                            s_eff[cu] = 0.0;
                            valid_oc.push((j, cu));
                        }
                    }
                }
                let mut xr: Vec<f32> = x.iter().zip(&s_eff).map(|(&a, &b)| a * b).collect();
                wht_blockwise_in_place(&mut xr, 128);
                let mut se = 0.0f32;
                let mut so = 0.0f32;
                for pair in xr.chunks_exact(2) {
                    se += pair[0];
                    so += pair[1];
                }
                let (pk_sh, pk_off, pk_len) = jt.packed;
                let pk_raw = &self.shards[pk_sh].bytes()[pk_off as usize + index * pk_len..pk_off as usize + (index + 1) * pk_len];
                let (sc_sh, sc_off, sc_len) = jt.scale;
                let sc_raw = &self.shards[sc_sh].bytes()[sc_off as usize + index * sc_len..sc_off as usize + (index + 1) * sc_len];
                let (wo_sh, wo_off, wo_len) = jt.wout;
                let wo_raw = if !valid_oc.is_empty() {
                    &self.shards[wo_sh].bytes()[wo_off as usize + index * wo_len..wo_off as usize + (index + 1) * wo_len]
                } else {
                    &[]
                };
                let t_steps = jt.cols / 2;
                let mut offs = Vec::with_capacity(t_steps);
                let mut acc_bit = 0usize;
                for t in 0..t_steps {
                    if t > 0 {
                        acc_bit += pat4[t & 3] as usize;
                    }
                    offs.push(acc_bit);
                }
                let mut out = vec![0.0f32; jt.rows];
                let row_bytes = jt.w_words * 4;
                for r in 0..jt.rows {
                    let rw = &pk_raw[r * row_bytes..(r + 1) * row_bytes];
                    let mut a0 = 0.0f32;
                    let mut a1 = 0.0f32;
                    for (t, &bit) in offs.iter().enumerate() {
                        let wi = bit >> 5;
                        let sh = bit & 31;
                        let w0 = u32::from_le_bytes([rw[4 * wi], rw[4 * wi + 1], rw[4 * wi + 2], rw[4 * wi + 3]]);
                        let raw_bits = if sh == 0 {
                            w0
                        } else {
                            let w1 = u32::from_le_bytes([
                                rw[4 * (wi + 1)],
                                rw[4 * (wi + 1) + 1],
                                rw[4 * (wi + 1) + 2],
                                rw[4 * (wi + 1) + 3],
                            ]);
                            (w0 >> sh) | (w1 << (32 - sh))
                        };
                        let s = raw_bits & 0xFFFu32;
                        let p = (s.wrapping_mul(mult) & 0x8FFF_8FFFu32) | 0x3000_3000u32;
                        let v0 = f16::from_bits((p & 0xFFFF) as u16).to_f32();
                        let v1 = f16::from_bits((p >> 16) as u16).to_f32();
                        a0 += xr[2 * t] * v0;
                        a1 += xr[2 * t + 1] * v1;
                    }
                    let sc_r = f32::from_le_bytes([sc_raw[4 * r], sc_raw[4 * r + 1], sc_raw[4 * r + 2], sc_raw[4 * r + 3]]);
                    let mut y = ((a0 - mu[0] * se) * isd[0] + (a1 - mu[1] * so) * isd[1]) * sc_r;
                    for &(j, c) in &valid_oc {
                        let idx_b = (r * jt.n_out_disk + j) * 2;
                        let wv = f16::from_le_bytes([wo_raw[idx_b], wo_raw[idx_b + 1]]).to_f32();
                        y += x[c] * wv;
                    }
                    out[r] = y;
                }
                Ok(out)
            }
            JangPlaneLayout::Jangh(jh) => {
                if x.len() != jh.cols {
                    return Err(format!("JANGH matvec input len {} != cols {}", x.len(), jh.cols));
                }
                let mut xr = x.to_vec();
                if jh.has_h32 {
                    wht_blockwise_in_place(&mut xr, 32);
                }
                let (alpha, beta) = match jh.bits {
                    2 => (0.8929999999999999f64, 0.05065f64),
                    3 => (0.47124999999999995f64, 0.011599999999999997f64),
                    4 => (0.2405f64, 0.002100000000000002f64),
                    b => return Err(format!("unsupported JANGH bits={b}")),
                };
                let n_lv = 1usize << jh.bits;
                let half_lv = (n_lv - 1) as f64 / 2.0;
                let cb: Vec<f32> = (0..n_lv)
                    .map(|q| {
                        let u = q as f64 - half_lv;
                        (u * (alpha + beta * u * u)) as f32
                    })
                    .collect();
                let (pk_sh, pk_off, pk_len) = jh.packed;
                let pk_raw = &self.shards[pk_sh].bytes()[pk_off as usize + index * pk_len..pk_off as usize + (index + 1) * pk_len];
                let (sc_sh, sc_off, sc_len) = jh.scales;
                let sc_raw = &self.shards[sc_sh].bytes()[sc_off as usize + index * sc_len..sc_off as usize + (index + 1) * sc_len];
                let mask = (1u32 << jh.bits) - 1;
                let row_bytes = jh.w_words * 4;
                let mut out = vec![0.0f32; jh.rows];
                for r in 0..jh.rows {
                    let rw = &pk_raw[r * row_bytes..(r + 1) * row_bytes];
                    let mut acc = 0.0f32;
                    for c in 0..jh.cols {
                        let bit = c * (jh.bits as usize);
                        let wi = bit >> 5;
                        let sh = bit & 31;
                        let w0 = u32::from_le_bytes([rw[4 * wi], rw[4 * wi + 1], rw[4 * wi + 2], rw[4 * wi + 3]]);
                        let mut v = w0 >> sh;
                        if sh + (jh.bits as usize) > 32 {
                            let w1 = u32::from_le_bytes([
                                rw[4 * (wi + 1)],
                                rw[4 * (wi + 1) + 1],
                                rw[4 * (wi + 1) + 2],
                                rw[4 * (wi + 1) + 3],
                            ]);
                            v |= w1 << (32 - sh);
                        }
                        acc += xr[c] * cb[(v & mask) as usize];
                    }
                    let sc = f16::from_le_bytes([sc_raw[2 * r], sc_raw[2 * r + 1]]).to_f32();
                    out[r] = acc * sc;
                }
                Ok(out)
            }
        }
    }

    pub fn has_deepseek_v41_mtp(&self) -> bool {
        let t = self.text();
        let mt = t.get("model_type").and_then(Value::as_str).unwrap_or("");
        let top_mt = self.config.get("model_type").and_then(Value::as_str).unwrap_or("");
        let is_v41 = matches!(mt, "deepseek_v41" | "deepseek_v41_text")
            || matches!(top_mt, "deepseek_v41" | "deepseek_v41_text");
        if !is_v41 {
            return false;
        }
        let n_mtp = t.get("num_nextn_predict_layers").and_then(Value::as_u64).unwrap_or(0) as usize;
        let block = t.get("dspark_block_size").and_then(Value::as_u64).unwrap_or(0) as usize;
        if n_mtp == 0 || block == 0 {
            return false;
        }
        let last = n_mtp - 1;
        let pfx = if self.has("language_model.mtp.0.main_proj.weight") {
            "language_model.mtp"
        } else if self.has("mtp.0.main_proj.weight") {
            "mtp"
        } else {
            return false;
        };
        self.has(&format!("{pfx}.{last}.markov_head.embed.weight"))
            && self.has(&format!("{pfx}.{last}.markov_head.head.weight"))
            && self.has(&format!("{pfx}.{last}.norm.weight"))
    }

    pub fn has_mistral5_mtp(&self) -> bool {
        self.text()["model_type"] == "mistral_large5"
            && self.has("language_model.mtp.eagle_linear.weight")
            && self.has("language_model.mtp.layers.0.self_attn.qkv_proj.weight")
    }

    pub(crate) fn qwen4_mtp_prefix(&self) -> Option<&'static str> {
        if self.text()["model_type"] != "qwen4_moe_text" {
            return None;
        }
        for prefix in ["language_model.mtp", "model.mtp", "mtp"] {
            if self.has(&format!("{prefix}.pre_fc_norm_embedding.weight"))
                && self.has(&format!("{prefix}.pre_fc_norm_hidden.weight"))
                && self.has(&format!("{prefix}.fc_embedding.weight"))
                && self.has(&format!("{prefix}.fc_hidden.weight"))
                && self.has(&format!("{prefix}.hyper_connection_mixer.hc_norm.weight"))
                && self.has(&format!("{prefix}.hyper_connection_mixer.input_mix_weight_down.weight"))
                && self.has(&format!("{prefix}.hyper_connection_mixer.input_mix_weight_up.weight"))
                && (self.has(&format!("{prefix}.layers.0.self_attn.q_proj.weight"))
                    || self.has(&format!("{prefix}.layers.0.linear_attn.in_proj_qkv.weight")))
            {
                return Some(prefix);
            }
        }
        None
    }

    pub fn has_qwen4_mtp(&self) -> bool {
        self.qwen4_mtp_prefix().is_some()
    }

    /// True if this checkpoint is an Inkling-2 model carrying `mtp_config` in `config.json`.
    pub fn is_inkling2_mtp_target(&self) -> bool {
        self.text()
            .get("model_type")
            .and_then(Value::as_str)
            .is_some_and(|t| t.starts_with("inkling2"))
            && self.config.get("mtp_config").is_some_and(Value::is_object)
    }

    /// True if this checkpoint is a dense Muse Glimmer target (batched verify/decode up to M=16).
    pub fn is_muse_glimmer(&self) -> bool {
        self.text()
            .get("model_type")
            .and_then(Value::as_str)
            .is_some_and(|t| matches!(t, "muse_glimmer" | "muse_glimmer_text"))
    }

    /// Attach a standalone `mtp.safetensors` file (or directory containing it) for Inkling-2 DSpark/MTP.
    pub fn set_mtp_path(&mut self, path: &Path, fmt: QuantFormat) -> Result<(), String> {
        if !self.is_inkling2_mtp_target() {
            return Err("checkpoint does not declare Inkling-2 mtp_config".into());
        }
        let resolved = crate::dspark::resolve_mtp_file(path)
            .ok_or_else(|| format!("mtp.safetensors not found at {}", path.display()))?;
        self.mtp_path = Some(resolved);
        self.dspark_format = fmt;
        *self.dspark_model.borrow_mut() = None;
        self.resident_mtp_cache.borrow_mut().clear();
        Ok(())
    }

    pub fn has_inkling2_mtp(&self) -> bool {
        self.is_inkling2_mtp_target() && self.mtp_path.is_some()
    }

    pub fn dspark_format(&self) -> QuantFormat {
        self.dspark_format
    }

    /// Recommended default MTP draft depth (`4` for Inkling-2 MoE DSpark where 5-token verify
    /// maximizes tok/s across active experts, `3` for Mistral5/Qwen4; override with `--lookahead`).
    pub fn default_mtp_lookahead(&self) -> usize {
        if self.has_deepseek_v41_mtp() {
            let bs = self
                .text()
                .get("dspark_block_size")
                .and_then(Value::as_u64)
                .unwrap_or(5) as usize;
            // With trained DSparkConfidenceHead dynamic horizon clipping, drafting up to the
            // full 5-token block automatically stops before low-confidence tail tokens (cutting
            // wasted draft SSD reads by 65%-79% while yielding ~3.3-3.5 accepted tokens/pass!).
            bs.clamp(1, 5)
        } else if self.has_inkling2_mtp() {
            let bs = self
                .config
                .get("mtp_config")
                .and_then(|m| m.get("block_size"))
                .and_then(Value::as_u64)
                .unwrap_or(8) as usize;
            bs.saturating_sub(1).clamp(1, 4)
        } else if self.has_mistral5_mtp() || self.has_qwen4_mtp() {
            3
        } else {
            0
        }
    }

    pub(crate) fn get_or_init_resident_mtp<T: 'static, F>(&self, key: &str, init: F) -> Result<Rc<T>, String>
    where
        F: FnOnce() -> Result<T, String>,
    {
        if let Some(existing) = self.resident_mtp_cache.borrow().get(key) {
            if let Ok(typed) = Rc::clone(existing).downcast::<T>() {
                return Ok(typed);
            }
        }
        let val = Rc::new(init()?);
        let any_rc: Rc<dyn std::any::Any> = val.clone();
        self.resident_mtp_cache.borrow_mut().insert(key.to_owned(), any_rc);
        Ok(val)
    }

    pub(crate) fn dspark_model(&self) -> Result<Rc<crate::dspark::DsparkModel>, String> {
        if let Some(existing) = self.dspark_model.borrow().as_ref() {
            return Ok(Rc::clone(existing));
        }
        let path = self
            .mtp_path
            .as_ref()
            .ok_or_else(|| "inkling2 MTP weights not attached (pass --draft <mtp.safetensors>)".to_owned())?;
        // SAFETY: caller upholds checkpoint & mtp.safetensors immutability contract.
        let model = Rc::new(unsafe { crate::dspark::DsparkModel::open(path, self, self.dspark_format)? });
        *self.dspark_model.borrow_mut() = Some(Rc::clone(&model));
        Ok(model)
    }

    pub fn has_builtin_mtp(&self) -> bool {
        self.has_deepseek_v41_mtp() || self.has_mistral5_mtp() || self.has_qwen4_mtp() || self.has_inkling2_mtp()
    }

    /// True when the active Metal GPU supports native Apple10 (M5+) hardware NAX.
    pub fn has_native_nax(&self) -> bool {
        self.gpu().ok().is_some_and(crate::ops::OpsTape::has_native_nax)
    }

    /// Total effective layer visits (equals `num_hidden_layers` for non-looped models,
    /// or `num_hidden_layers + (num_loops - 1) * (loop_end - loop_start)` for `inkling2_loop`).
    pub fn num_layer_visits(&self) -> usize {
        let text = self.text();
        let n_layers = text
            .get("num_hidden_layers")
            .and_then(Value::as_u64)
            .unwrap_or(0) as usize;
        let is_ink_loop = self
            .config
            .get("model_type")
            .and_then(Value::as_str)
            .is_some_and(|t| t.starts_with("inkling2"))
            || text
                .get("model_type")
                .and_then(Value::as_str)
                .is_some_and(|t| t.starts_with("inkling2"));
        if is_ink_loop {
            if let Some(lp) = text.get("loop_config").or_else(|| self.config.get("loop_config")) {
                let start = lp
                    .get("core_start")
                    .or_else(|| lp.get("loop_start_layer"))
                    .and_then(Value::as_u64)
                    .unwrap_or(0) as usize;
                let end = lp
                    .get("core_end")
                    .or_else(|| lp.get("loop_end_layer"))
                    .and_then(Value::as_u64)
                    .unwrap_or(0) as usize;
                let loops = lp
                    .get("num_passes")
                    .or_else(|| lp.get("num_loops"))
                    .and_then(Value::as_u64)
                    .unwrap_or(1) as usize;
                if end > start && end <= n_layers && loops > 1 {
                    return n_layers + (loops - 1) * (end - start);
                }
            }
        }
        n_layers
    }

    /// Unpadded vocabulary size (`unpadded_vocab_size` when declared, else `vocab_size`).
    pub fn unpadded_vocab_size(&self) -> usize {
        let text = self.text();
        let vocab = text.get("vocab_size").and_then(Value::as_u64).unwrap_or(0) as usize;
        text.get("unpadded_vocab_size")
            .and_then(Value::as_u64)
            .map_or(vocab, |v| (v as usize).min(vocab))
    }

    /// Optional input embedding RMSNorm weight + eps (used by Inkling-2 checkpoints).
    pub fn embed_norm_weights(&self) -> Result<Option<(Vec<f32>, f32)>, String> {
        let name = if self.has("language_model.model.embed_norm.weight") {
            "language_model.model.embed_norm.weight"
        } else if self.has("model.embed_norm.weight") {
            "model.embed_norm.weight"
        } else {
            return Ok(None);
        };
        let eps = self
            .text()
            .get("rms_norm_eps")
            .and_then(Value::as_f64)
            .unwrap_or(1e-6) as f32;
        Ok(Some((self.values(name)?, eps)))
    }

    /// Returns true if `path` is a DFlash2 draft checkpoint (`config.json` with
    /// `dflash_config` + `model.safetensors`, or a `.rax` checkpoint declaring `dflash_config`),
    /// distinguishing it from standalone `mtp.safetensors`.
    pub fn is_dflash2_dir(path: &Path) -> bool {
        if crate::rax::is_rax_path(path) {
            if let Ok(reader) = unsafe { crate::rax::RaxReader::open(path) } {
                let cfg = reader.config();
                return cfg.get("dflash_config").is_some_and(Value::is_object)
                    || cfg.get("model_type").and_then(Value::as_str) == Some("muse_glimmer_assistant");
            }
            return false;
        }
        if !path.is_dir()
            || (!path.join("model.safetensors").is_file()
                && !path.join("model.safetensors.index.json").is_file())
        {
            return false;
        }
        let cfg_path = path.join("config.json");
        let Ok(file) = File::open(&cfg_path) else {
            return false;
        };
        let Ok(val) = serde_json::from_reader::<_, Value>(std::io::BufReader::new(file)) else {
            return false;
        };
        val.get("dflash_config").is_some_and(Value::is_object)
            || val.get("model_type").and_then(Value::as_str) == Some("muse_glimmer_assistant")
    }

    pub(crate) fn linears<const N: usize>(
        &self, names: [String; N], x: &[f32],
    ) -> Result<[Vec<f32>; N], String> {
        let jobs = names.each_ref().map(|name| (name.as_str(), None, x));
        self.project_many(&jobs)?.try_into().map_err(|_| "invalid projection count".into())
    }

    /// Every job may have its own layout, input and Prism rotation. Keep the
    /// backing allocations alive until the synchronous Metal group completes.
    pub(crate) fn project_many(
        &self, jobs: &[(&str, Option<usize>, &[f32])],
    ) -> Result<Vec<Vec<f32>>, String> {
        self.project(jobs, None)
    }

    /// Feed the last `count` projections through independent scaled SiLU →
    /// up pairs in the same submission. Keep the original job ordering.
    pub(crate) fn project(
        &self, jobs: &[(&str, Option<usize>, &[f32])], silu_tail: Option<(&str, f32, usize)>,
    ) -> Result<Vec<Vec<f32>>, String> {
        let mut prepared = Vec::with_capacity(jobs.len());
        let mut total_rows = 0;
        for &(base, expert, x) in jobs {
            let weight = self.prepare_matrix(base, expert)?;
            let m = &weight.matrix;
            if m.rows > 4_194_304 || total_rows + m.rows > 16_777_216 {
                return Err(format!("{base}: oversized projection output"));
            }
            total_rows += m.rows;
            let input = self.projection_input(base, x, m.width)?;
            prepared.push((input, weight));
        }
        let count = silu_tail.map_or(0, |t| t.2);
        let first = jobs.len().checked_sub(count).ok_or("invalid SiLU group length")?;
        let tail = if let Some((base, scale, _)) = silu_tail {
            if self.prism.as_ref().is_some_and(|p| p.applies(&format!("{base}.weight"))) {
                return Err(format!("{base}: fused SiLU cannot bypass a Prism rotation"));
            }
            let weight = self.prepare_matrix(base, None)?;
            if weight.matrix.rows > 4_194_304 || total_rows + count * weight.matrix.rows > 16_777_216 {
                return Err(format!("{base}: oversized projection output"));
            }
            Some((weight, scale))
        } else { None };
        let mut projections = Vec::with_capacity(jobs.len() + count);
        for (i, (x, weight)) in prepared.iter().enumerate() {
            let m = weight.view();
            projections.push(Projection { x: Input::Host(x), packed: m.packed, rows: m.rows,
                dtype: m.dtype, data: m.data, affine: m.affine });
            if let Some((ref tw, scale)) = tail {
                if i >= first {
                    let tm = tw.view();
                    projections.push(Projection {
                        x: Input::ScaledSilu { width: tm.width, scale }, packed: tm.packed, rows: tm.rows,
                        dtype: tm.dtype, data: tm.data, affine: tm.affine,
                    });
                }
            }
        }
        let mut outputs = self.gpu()?.apply_many(&projections).map_err(|e| {
            let names: Vec<_> = jobs.iter().map(|j| j.0).chain(silu_tail.map(|t| t.0)).collect();
            format!("{names:?}: {e}")
        })?;
        if count > 0 {
            let mut index = 0;
            outputs.retain(|_| {
                let keep = index < first || (index - first) % 2 == 1;
                index += 1;
                keep
            });
        }
        Ok(outputs)
    }
}

#[derive(Clone, Debug)]
pub(crate) struct JangtPlaneLayout {
    pub n_experts: usize,
    pub rows: usize,
    pub cols: usize,
    pub w_words: usize,
    pub kbits_x4: u32,
    pub n_out_disk: usize,
    pub n_out_eff: usize,
    pub packed: (usize, u64, usize),
    pub scale: (usize, u64, usize),
    pub wout: (usize, u64, usize),
    pub ocol: (usize, u64, usize),
    pub cs: Option<(usize, u64, usize)>,
    pub off_scale: u32,
    pub off_wout: u32,
    pub off_ocol: u32,
    pub off_cs: u32,
    pub used_bytes: u32,
    pub slab_bytes: u32,
    pub su: Vec<f32>,
    pub shared_ocol: Option<Vec<i32>>,
}

#[derive(Clone, Debug)]
pub(crate) struct JanghPlaneLayout {
    pub n_experts: usize,
    pub rows: usize,
    pub cols: usize,
    pub bits: u32,
    pub w_words: usize,
    pub has_h32: bool,
    pub packed: (usize, u64, usize),
    pub scales: (usize, u64, usize),
    pub off_scales: u32,
    pub used_bytes: u32,
    pub slab_bytes: u32,
}

#[derive(Clone, Debug)]
pub(crate) enum JangPlaneLayout {
    Jangt(JangtPlaneLayout),
    Jangh(JanghPlaneLayout),
}

impl JangPlaneLayout {
    pub(crate) fn n_experts(&self) -> usize {
        match self {
            Self::Jangt(j) => j.n_experts,
            Self::Jangh(j) => j.n_experts,
        }
    }

    pub(crate) fn used_bytes(&self) -> u32 {
        match self {
            Self::Jangt(j) => j.used_bytes,
            Self::Jangh(j) => j.used_bytes,
        }
    }

    pub(crate) fn slab_bytes(&self) -> u32 {
        match self {
            Self::Jangt(j) => j.slab_bytes,
            Self::Jangh(j) => j.slab_bytes,
        }
    }

    pub(crate) fn placed_ranges(&self, index: usize) -> Result<Vec<(usize, Range<usize>, usize)>, String> {
        let n = self.n_experts();
        if index >= n {
            return Err(format!("JANG expert {index} out of bounds ({n})"));
        }
        let mut out = Vec::with_capacity(5);
        match self {
            Self::Jangt(jt) => {
                let push_loc = |v: &mut Vec<(usize, Range<usize>, usize)>, loc: (usize, u64, usize), dst_off: u32| {
                    let st = (loc.1 as usize) + index * loc.2;
                    v.push((loc.0, st..st + loc.2, dst_off as usize));
                };
                push_loc(&mut out, jt.packed, 0);
                push_loc(&mut out, jt.scale, jt.off_scale);
                if jt.n_out_eff > 0 {
                    push_loc(&mut out, jt.wout, jt.off_wout);
                    push_loc(&mut out, jt.ocol, jt.off_ocol);
                }
                if let Some(cs) = jt.cs {
                    push_loc(&mut out, cs, jt.off_cs);
                }
            }
            Self::Jangh(jh) => {
                let p_st = (jh.packed.1 as usize) + index * jh.packed.2;
                out.push((jh.packed.0, p_st..p_st + jh.packed.2, 0));
                let s_st = (jh.scales.1 as usize) + index * jh.scales.2;
                out.push((jh.scales.0, s_st..s_st + jh.scales.2, jh.off_scales as usize));
            }
        }
        Ok(out)
    }
}

#[inline]
pub(crate) fn bucket_jang_slab_bytes(used_bytes: usize) -> u32 {
    let aligned = (used_bytes + 255) & !255;
    let bucketed = if aligned >= (1 << 20) {
        // 800 KiB unit (exact multiple of 256!) collapses all 14 JANGHT1.4 expert sizes
        // into EXACTLY 4 slab size classes with 97.7%-98.9% 128 MiB slab utilization!
        const UNIT: usize = 800 * 1024;
        aligned.div_ceil(UNIT) * UNIT
    } else {
        aligned
    };
    u32::try_from(bucketed).expect("JANG slab bytes overflow u32")
}

pub(crate) fn jangt_rate_pattern_and_mult(kbits_x4: u32) -> Option<(u32, [u32; 4])> {
    match kbits_x4 {
        4 => Some((590_428_815, [2, 2, 2, 2])),
        5 => Some((2_627_773_477, [4, 2, 2, 2])),
        6 => Some((2_124_823_417, [4, 2, 4, 2])),
        7 => Some((3_780_855_697, [4, 4, 4, 2])),
        8 => Some((636_231_159, [4, 4, 4, 4])),
        9 => Some((1_786_522_739, [6, 4, 4, 4])),
        10 => Some((636_231_159, [6, 4, 6, 4])),
        11 => Some((2_360_047_039, [6, 6, 6, 4])),
        12 => Some((668_265_263, [6, 6, 6, 6])),
        14 => Some((2_738_685_841, [8, 6, 8, 6])),
        16 => Some((2_356_284_575, [8, 8, 8, 8])),
        _ => None,
    }
}

pub(crate) fn jangt_words_per_row(kin: usize, kbits_x4: u32) -> Option<usize> {
    if kin == 0 || !kin.is_multiple_of(2) {
        return None;
    }
    let (_, pat) = jangt_rate_pattern_and_mult(kbits_x4)?;
    let t = kin / 2;
    let mut last_off = 0usize;
    for step in 1..t {
        last_off += pat[step & 3] as usize;
    }
    Some((last_off + 12).div_ceil(32) + 1)
}

pub(crate) fn infer_jangt_kbits_x4(kin: usize, w_words: usize) -> Option<u32> {
    for x4 in [4u32, 5, 6, 7, 8, 9, 10, 11, 12, 14, 16] {
        if jangt_words_per_row(kin, x4) == Some(w_words) {
            return Some(x4);
        }
    }
    None
}

pub(crate) fn jangt_rate_constants(kbits_x4: u32) -> Result<(u32, [u32; 4], [f32; 2], [f32; 2]), String> {
    let (mult, pat) = jangt_rate_pattern_and_mult(kbits_x4)
        .ok_or_else(|| format!("unsupported JANGT rate kbits_x4={kbits_x4}"))?;
    let mut raw0 = [0.0f32; 4096];
    let mut raw1 = [0.0f32; 4096];
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    for s in 0u32..4096u32 {
        let p = (s.wrapping_mul(mult) & 0x8FFF_8FFFu32) | 0x3000_3000u32;
        let v0 = f16::from_bits((p & 0xFFFF) as u16).to_f32();
        let v1 = f16::from_bits((p >> 16) as u16).to_f32();
        raw0[s as usize] = v0;
        raw1[s as usize] = v1;
        s0 += v0;
        s1 += v1;
    }
    let mu0 = s0 / 4096.0f32;
    let mu1 = s1 / 4096.0f32;
    let mut v0_sum = 0.0f32;
    let mut v1_sum = 0.0f32;
    for i in 0..4096 {
        let d0 = raw0[i] - mu0;
        let d1 = raw1[i] - mu1;
        v0_sum += d0 * d0;
        v1_sum += d1 * d1;
    }
    let isd0 = 1.0f32 / (v0_sum / 4096.0f32).sqrt();
    let isd1 = 1.0f32 / (v1_sum / 4096.0f32).sqrt();
    Ok((mult, pat, [mu0, mu1], [isd0, isd1]))
}

pub(crate) fn wht_blockwise_in_place(v: &mut [f32], block: usize) {
    debug_assert!(block.is_power_of_two() && v.len().is_multiple_of(block));
    let scale = 1.0f32 / (block as f32).sqrt();
    for chunk in v.chunks_exact_mut(block) {
        let mut h = 1usize;
        while h < block {
            for base in (0..block).step_by(h * 2) {
                for j in 0..h {
                    let a = chunk[base + j];
                    let b = chunk[base + j + h];
                    chunk[base + j] = a + b;
                    chunk[base + j + h] = a - b;
                }
            }
            h <<= 1;
        }
        for x in chunk.iter_mut() {
            *x *= scale;
        }
    }
}

fn row_bytes(bytes: &[u8], rows: usize, row: usize) -> &[u8] {
    let stride = bytes.len() / rows;
    &bytes[row * stride..(row + 1) * stride]
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn make_temp_ckpt(config: Value, header: Value, payload: &[u8]) -> (PathBuf, Checkpoint) {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "emlx-ckpt-unit-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir(&dir).unwrap();
        std::fs::write(dir.join("config.json"), config.to_string()).unwrap();
        let mut h = header.to_string();
        while !h.len().is_multiple_of(8) {
            h.push(' ');
        }
        let mut st = h.len().to_le_bytes().to_vec();
        st.extend_from_slice(h.as_bytes());
        st.extend_from_slice(payload);
        std::fs::write(dir.join("model.safetensors"), st).unwrap();
        // SAFETY: temporary shard is immutable for the lifetime of Checkpoint.
        let mut ckpt = unsafe { Checkpoint::open(&dir) }.unwrap();
        ckpt.set_expert_cache_bytes(64 << 20).unwrap();
        (dir, ckpt)
    }

    #[test]
    fn bulk_load_keeps_current_experts_when_probation_is_full() {
        // Each of the nine planes has 2 MiB of weights and 256 KiB of scales
        // and biases. All fit in 64 MiB, but not the 16 MiB probation segment.
        let names = ["gate_proj", "up_proj", "down_proj"]
            .map(|p| format!("layers.1.mlp.switch_mlp.{p}"));
        let mut header = json!({});
        let mut offset = 0usize;
        for name in &names {
            for (suffix, dtype, cols, width) in [
                ("weight", "U32", 512, 4),
                ("scales", "F16", 64, 2),
                ("biases", "F16", 64, 2),
            ] {
                let end = offset + 3 * 1024 * cols * width;
                header[format!("{name}.{suffix}")] = json!({
                    "dtype": dtype, "shape": [3, 1024, cols], "data_offsets": [offset, end]
                });
                offset = end;
            }
        }
        let config = json!({"quantization": {"bits": 4, "group_size": 64}});
        let (dir, ckpt) = make_temp_ckpt(config, header, &vec![0; offset]);
        {
            let mut cache = ckpt.experts.as_ref().unwrap().borrow_mut();
            for id in 0..3 {
                cache.schedule("older", id, vec![(0, 0..16 << 20)], None, false).unwrap();
                // A second use moves the plane to the protected segment.
                cache.get("older", id).unwrap().unwrap();
                cache.get("older", id).unwrap().unwrap();
            }
        }
        let bytes = ckpt.expert_plane_bytes(&names[0]).unwrap();
        let result = ckpt.ensure_experts_resident_vec(&names, 3, &[0, 1, 2], &[], [bytes; 3]);
        std::fs::remove_dir_all(dir).unwrap();
        let (addrs, _) = result.unwrap();
        assert!(addrs.iter().flatten().all(|&addr| addr != 0));
        assert!(ckpt.expert_stats().unwrap().resident_bytes <= 64 << 20);
    }

    #[test]
    fn rejects_malformed_mxfp4_expert_and_out_of_range_expert_ids() {
        let cfg = json!({
            "model_type": "qwen4_moe",
            "text_config": {"model_type": "qwen4_moe_text", "num_hidden_layers": 1, "hidden_size": 64, "vocab_size": 4},
            "quantization": {"bits": 4, "group_size": 32, "mode": "mxfp4"}
        });
        // Malformed 2D weight/scales (not 3D stacked experts!) + out-of-range expert IDs.
        let payload = vec![0u8; 136];
        let header = json!({
            "bad.weight": {"dtype": "U32", "shape": [4, 8], "data_offsets": [0, 128]},
            "bad.scales": {"dtype": "U8", "shape": [4, 2], "data_offsets": [128, 136]}
        });
        let (dir, ckpt) = make_temp_ckpt(cfg, header, &payload);
        assert!(ckpt.prefetch_mxfp4_expert("bad", 0).is_err());

        let names3 = ["a".to_owned(), "b".to_owned(), "c".to_owned()];
        let names2 = ["a".to_owned(), "b".to_owned()];
        assert!(ckpt.ensure_experts_resident(&names3, &[256], &[], [256; 3]).is_err());
        assert!(ckpt.ensure_experts_resident_vec(&names3, 16, &[16], &[], [256; 3]).is_err());
        assert!(ckpt.ensure_experts_resident_2(&names2, &[crate::experts::MAX_RESIDENT_EXPERTS as u32], 256).is_err());
        assert!(ckpt.ensure_mxfp4_experts_resident_2(&names2, &[crate::experts::MAX_RESIDENT_EXPERTS as u32], 256).is_err());
        drop(ckpt);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn jangt_constants_words_and_slab_bucketing_match_spec() {
        // Exact bit-for-bit hex match with `jang_tools.jangt.fractional.code_table` (`JANGHT14_SPEC.md` §1.2).
        let expected: [(u32, u32, u32, u32, u32, u32, usize, usize); 5] = [
            (4,  0x23313a8f, 0x3a2c8c00, 0x3a085a00, 0x3f9177ed, 0x3f910cbe, 162, 74),
            (6,  0x7ea63b79, 0xb90b4000, 0x39f2bc00, 0x3f9177e4, 0x3f9089d8, 242, 110),
            (8,  0x25ec1df7, 0xbb03e600, 0xbc3beac0, 0x3f917802, 0x3f9198ae, 322, 146),
            (10, 0x25ec1df7, 0xbb03e600, 0xbc3beac0, 0x3f917802, 0x3f9198ae, 402, 182),
            (12, 0x27d4eb2f, 0xb8240000, 0x3a999600, 0x3f9177e4, 0x3f91553a, 482, 218),
        ];
        for (kx4, mult, mu0_h, mu1_h, isd0_h, isd1_h, w5120, w2304) in expected {
            let (got_mult, _) = jangt_rate_pattern_and_mult(kx4).unwrap();
            assert_eq!(got_mult, mult, "MULT mismatch for kx4={kx4}");
            assert_eq!(jangt_words_per_row(5120, kx4).unwrap(), w5120);
            assert_eq!(jangt_words_per_row(2304, kx4).unwrap(), w2304);
            assert_eq!(infer_jangt_kbits_x4(5120, w5120), Some(kx4));
            assert_eq!(infer_jangt_kbits_x4(2304, w2304), Some(kx4));
            let (_, _, [mu0, mu1], [isd0, isd1]) = jangt_rate_constants(kx4).unwrap();
            assert_eq!(mu0.to_bits(), mu0_h, "mu0 mismatch for kx4={kx4}");
            assert_eq!(mu1.to_bits(), mu1_h, "mu1 mismatch for kx4={kx4}");
            // Allow at most 1 ULP on `1 / sqrt(var)` vs numpy float32 std.
            assert!((isd0.to_bits() as i64 - isd0_h as i64).abs() <= 1, "isd0 mismatch for kx4={kx4}: got {:#x} want {:#x}", isd0.to_bits(), isd0_h);
            assert!((isd1.to_bits() as i64 - isd1_h as i64).abs() <= 1, "isd1 mismatch for kx4={kx4}: got {:#x} want {:#x}", isd1.to_bits(), isd1_h);
        }

        // Verify 800 KiB bucketing collapses ALL 14 JANGHT1.4 real plane sizes into EXACTLY 4 buckets!
        let mut buckets = std::collections::BTreeSet::new();
        // gu: N=2304, kin=5120, W in {162, 242}, n_out_eff in {0, 1, 2}
        for &(w, n_out) in &[(162usize, 0usize), (162, 1), (162, 2), (242, 0)] {
            let mut raw = 2304 * w * 4;
            raw = (raw + 255) & !255;
            raw += 2304 * 4;
            if n_out > 0 {
                raw = (raw + 255) & !255;
                raw += n_out * 4;
                raw = (raw + 255) & !255;
                raw += 2304 * n_out * 2;
            }
            raw = (raw + 255) & !255;
            let b = bucket_jang_slab_bytes(raw) as usize;
            assert_eq!(b % 256, 0);
            assert!(b >= raw);
            buckets.insert(b);
        }
        // dn: N=5120, kin=2304, W in {74, 110, 146, 182}, n_out_eff in {0, 5, 6, 8}, + jt_cs [2304*4]
        for &(w, n_out) in &[(74usize, 0usize), (74, 6), (74, 8), (110, 0), (110, 8), (146, 5), (146, 8), (182, 8)] {
            let mut raw = 5120 * w * 4;
            raw = (raw + 255) & !255;
            raw += 5120 * 4;
            if n_out > 0 {
                raw = (raw + 255) & !255;
                raw += n_out * 4;
                raw = (raw + 255) & !255;
                raw += 5120 * n_out * 2;
            }
            raw = (raw + 255) & !255;
            raw += 2304 * 4;
            raw = (raw + 255) & !255;
            let b = bucket_jang_slab_bytes(raw) as usize;
            assert_eq!(b % 256, 0);
            assert!(b >= raw);
            buckets.insert(b);
        }
        assert_eq!(
            buckets.into_iter().collect::<Vec<_>>(),
            vec![1_638_400, 2_457_600, 3_276_800, 4_096_000],
            "all 14 JANGHT1.4 plane sizes must collapse into exactly 4 800 KiB-aligned slab classes"
        );
    }

    #[test]
    fn jang_matvec_matches_reference_golden_vectors() {
        // Golden outputs verified against dense trellis/Hadamard reference dequantization.
        fn lcg_u32(mut x: u64, n: usize) -> Vec<u32> {
            (0..n)
                .map(|_| {
                    x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    (x >> 32) as u32
                })
                .collect()
        }

        let kin = 256usize;
        let rows = 4usize;
        let x: Vec<f32> = (0..kin).map(|k| (0.17 * k as f64 + 0.3).sin() as f32).collect();
        let su: Vec<f32> = (0..kin).map(|k| if ((k * 7 + 3) & 2) == 0 { 1.0 } else { -1.0 }).collect();
        let cs: Vec<f32> = (0..kin).map(|k| 0.8 + 0.002 * k as f32).collect();
        let sc: [f32; 4] = [0.25, 0.5, 0.75, 1.25];
        let oc: [i32; 3] = [13, 199, -1];
        let wo: [[f32; 3]; 4] = [
            [0.5, -0.25, 0.0],
            [-0.75, 0.125, 0.0],
            [1.0, 0.5, 0.0],
            [-0.5, 1.25, 0.0],
        ];

        let jangt_cases: [(u32, u64, [f32; 4]); 5] = [
            (4,  100 + 12345, [2.4658399, -1.6504658, 10.8452578, 3.7643733]),
            (6,  150 + 12345, [5.1755762, -1.1462851, -13.6786737, 5.0353322]),
            (8,  200 + 12345, [1.5134323, -2.4092221, 8.4514141, 7.3666258]),
            (10, 250 + 12345, [5.4079881, 8.3722992, 15.8086023, 8.0976915]),
            (12, 300 + 12345, [-1.2395951, -3.3688188, -10.2056913, -24.5823689]),
        ];
        for (kx4, seed, want) in jangt_cases {
            let w_words = jangt_words_per_row(kin, kx4).unwrap();
            let mut pk = lcg_u32(seed, rows * w_words);
            for r in 0..rows {
                pk[r * w_words + w_words - 1] = 0;
            }
            let mut payload = Vec::new();
            let mut hdr = serde_json::Map::new();
            let mut push = |name: &str, dtype: &str, shape: Value, bytes: &[u8]| {
                let s = payload.len();
                payload.extend_from_slice(bytes);
                let e = payload.len();
                hdr.insert(name.into(), json!({"dtype": dtype, "shape": shape, "data_offsets": [s, e]}));
            };
            push("e.jt_packed", "U32", json!([1, rows, w_words]), &pk.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<_>>());
            push("e.jt_scale", "F32", json!([1, rows]), &sc.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
            push("e.jt_su", "F32", json!([kin]), &su.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
            push("e.jt_ocol", "I32", json!([1, 3]), &oc.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
            push("e.jt_wout", "F16", json!([1, rows, 3]), &wo.iter().flatten().flat_map(|&v| f16::from_f32(v).to_le_bytes()).collect::<Vec<_>>());
            push("e.jt_cs", "F32", json!([1, kin]), &cs.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
            let cfg = json!({
                "model_type": "deepseek_v41",
                "quantization": {"e": {"format": "jangt", "kbits": (kx4 as f64) * 0.25}}
            });
            let (dir, ckpt) = make_temp_ckpt(cfg, Value::Object(hdr), &payload);
            let layout = ckpt.jang_plane_layout("e", kin).unwrap().unwrap();
            let got = ckpt.jang_expert_matvec_cpu(&layout, 0, &x).unwrap();
            for r in 0..rows {
                let diff = (got[r] - want[r]).abs();
                assert!(diff < 5e-5, "JANGT kx4={kx4} row={r}: got={} want={} diff={diff}", got[r], want[r]);
            }
            drop(ckpt);
            std::fs::remove_dir_all(&dir).unwrap();
        }

        let jangh_cases: [(usize, u64, [f32; 4]); 2] = [
            (2, 2 * 999 + 777, [-4.7122946, -0.4153123, 15.9425335, 0.5668659]),
            (3, 3 * 999 + 777, [3.9957242, -1.4454858, -6.1748548, 4.8083658]),
        ];
        for (bits, seed, want) in jangh_cases {
            let w_words = (kin * bits) / 32;
            let pk = lcg_u32(seed, rows * w_words);
            let mut payload = Vec::new();
            let mut hdr = serde_json::Map::new();
            let mut push = |name: &str, dtype: &str, shape: Value, bytes: &[u8]| {
                let s = payload.len();
                payload.extend_from_slice(bytes);
                let e = payload.len();
                hdr.insert(name.into(), json!({"dtype": dtype, "shape": shape, "data_offsets": [s, e]}));
            };
            push("e.tq2_packed", "U32", json!([1, rows, w_words]), &pk.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<_>>());
            push("e.tq2_scales", "F16", json!([1, rows]), &sc.iter().flat_map(|&v| f16::from_f32(v).to_le_bytes()).collect::<Vec<_>>());
            let cfg = json!({
                "model_type": "deepseek_v41",
                "quantization": {"e": {"format": "jangh", "bits": bits}},
                "jangtq": {"rotation": "hadamard32"}
            });
            let (dir, ckpt) = make_temp_ckpt(cfg, Value::Object(hdr), &payload);
            let layout = ckpt.jang_plane_layout("e", kin).unwrap().unwrap();
            let got = ckpt.jang_expert_matvec_cpu(&layout, 0, &x).unwrap();
            for r in 0..rows {
                let diff = (got[r] - want[r]).abs();
                assert!(diff < 5e-5, "JANGH bits={bits} row={r}: got={} want={} diff={diff}", got[r], want[r]);
            }
            drop(ckpt);
            std::fs::remove_dir_all(&dir).unwrap();
        }
    }

    #[test]
    fn jang_plane_layout_rejects_malformed_outliers_and_empty_shapes() {
        let kin = 256usize;
        let rows = 4usize;
        let kx4 = 8u32;
        let w_words = jangt_words_per_row(kin, kx4).unwrap();
        let mk = |oc: &[i32]| -> (std::path::PathBuf, Checkpoint) {
            let n_out = oc.len();
            let mut payload = Vec::new();
            let mut hdr = serde_json::Map::new();
            let mut push = |name: &str, dtype: &str, shape: Value, bytes: &[u8]| {
                let s = payload.len();
                payload.extend_from_slice(bytes);
                let e = payload.len();
                hdr.insert(name.into(), json!({"dtype": dtype, "shape": shape, "data_offsets": [s, e]}));
            };
            push("e.jt_packed", "U32", json!([1, rows, w_words]), &vec![0u8; rows * w_words * 4]);
            push("e.jt_scale", "F32", json!([1, rows]), &vec![0u8; rows * 4]);
            push("e.jt_su", "F32", json!([kin]), &vec![0u8; kin * 4]);
            push(
                "e.jt_ocol",
                "I32",
                json!([1, n_out]),
                &oc.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>(),
            );
            push("e.jt_wout", "F16", json!([1, rows, n_out]), &vec![0u8; rows * n_out * 2]);
            let cfg = json!({
                "model_type": "deepseek_v41",
                "quantization": {"e": {"format": "jangt", "kbits": 2.0}}
            });
            make_temp_ckpt(cfg, Value::Object(hdr), &payload)
        };

        // 1) n_out_eff = 9 (> Metal tg_oc[8] max) must be rejected cleanly at load time.
        let (d1, c1) = mk(&[0, 1, 2, 3, 4, 5, 6, 7, 8]);
        let err1 = c1.jang_plane_layout("e", kin).unwrap_err();
        assert!(err1.contains("n_out_eff=9"), "unexpected error: {err1}");
        drop(c1);
        std::fs::remove_dir_all(&d1).unwrap();

        // 2) ocol == cols and ocol > cols must be rejected cleanly before GPU OOB / CPU panic.
        for bad_col in [kin as i32, (kin as i32) + 17] {
            let (d2, c2) = mk(&[3, bad_col, -1]);
            let err2 = c2.jang_plane_layout("e", kin).unwrap_err();
            assert!(err2.contains("out of bounds"), "unexpected error for col={bad_col}: {err2}");
            drop(c2);
            std::fs::remove_dir_all(&d2).unwrap();
        }

        // 3) n_out_disk = 9 with ALL negative entries yields n_out_eff = 0 and is allowed.
        let (d3, c3) = mk(&[-1; 9]);
        let lay3 = c3.jang_plane_layout("e", kin).unwrap().unwrap();
        match lay3 {
            JangPlaneLayout::Jangt(jt) => assert_eq!(jt.n_out_eff, 0),
            _ => panic!("expected JANGT layout"),
        }
        drop(c3);
        std::fs::remove_dir_all(&d3).unwrap();
    }

    #[test]
    fn kv_fingerprint_covers_engram_sidecars_tokenizer_and_runtime_modes() {
        let mut payload = vec![0u8; 64];
        for (i, b) in payload.iter_mut().enumerate() {
            *b = (i as u8).wrapping_mul(17);
        }
        let hdr = json!({
            "model.embed_tokens.weight": {"dtype": "F32", "shape": [4, 4], "data_offsets": [0, 64]}
        });
        let cfg = json!({
            "model_type": "deepseek_v41",
            "vocab_size": 4,
            "engram_layer_ids": [1],
            "runtime": {"engram_dir": "engram"}
        });
        let (dir, mut ckpt) = make_temp_ckpt(cfg.clone(), hdr.clone(), &payload);
        let fp_base = ckpt.kv_fingerprint(4096, "mtp=false");
        assert_eq!(fp_base, ckpt.kv_fingerprint(4096, "mtp=false"), "fingerprint must be deterministic");
        assert_ne!(fp_base, ckpt.kv_fingerprint(8192, "mtp=false"), "context_limit must affect fingerprint");
        assert_ne!(fp_base, ckpt.kv_fingerprint(4096, "mtp=true"), "flags must affect fingerprint");
        ckpt.set_kv_cache(KvCacheMode::Int8);
        assert_ne!(fp_base, ckpt.kv_fingerprint(4096, "mtp=false"), "kv_cache must affect fingerprint");
        ckpt.set_kv_cache(KvCacheMode::Fp32);
        ckpt.set_target_quant(Some(QuantFormat::MxFp8));
        assert_ne!(fp_base, ckpt.kv_fingerprint(4096, "mtp=false"), "target_quant must affect fingerprint");
        ckpt.set_target_quant(None);
        ckpt.set_quant_lm_head(true);
        assert_ne!(fp_base, ckpt.kv_fingerprint(4096, "mtp=false"), "quant_lm_head must affect fingerprint");
        ckpt.set_quant_lm_head(false);
        ckpt.set_act_quant(ActQuantMode::Int8);
        assert_ne!(fp_base, ckpt.kv_fingerprint(4096, "mtp=false"), "act_quant must affect fingerprint");
        ckpt.set_act_quant(ActQuantMode::Auto);

        // Tokenizer fallback (when engram_aux.safetensors is absent) must affect fingerprint.
        std::fs::write(dir.join("tokenizer.json"), b"{\"version\":\"1.0\",\"a\":1}").unwrap();
        let fp_tok1 = ckpt.kv_fingerprint(4096, "mtp=false");
        assert_ne!(fp_tok1, fp_base, "Engram tokenizer.json must affect fingerprint");
        std::fs::write(dir.join("tokenizer.json"), b"{\"version\":\"1.0\",\"a\":2}").unwrap();
        let fp_tok2 = ckpt.kv_fingerprint(4096, "mtp=false");
        assert_ne!(fp_tok2, fp_tok1, "modifying Engram tokenizer.json must change fingerprint");

        // Adding and mutating external `engram/*.safetensors` sidecars must change fingerprint.
        let edir = dir.join("engram");
        std::fs::create_dir_all(&edir).unwrap();
        let mk_st = |val: u8| -> Vec<u8> {
            let h = b"{\"t\":{\"dtype\":\"U8\",\"shape\":[8],\"data_offsets\":[0,8]}}";
            let mut out = (h.len() as u64).to_le_bytes().to_vec();
            out.extend_from_slice(h);
            out.extend_from_slice(&[val; 8]);
            out
        };
        std::fs::write(edir.join("engram_0.safetensors"), mk_st(1)).unwrap();
        let fp_eng1 = ckpt.kv_fingerprint(4096, "mtp=false");
        assert_ne!(fp_eng1, fp_tok2, "adding engram shard must change fingerprint");
        std::fs::write(edir.join("engram_0.safetensors"), mk_st(2)).unwrap();
        let fp_eng2 = ckpt.kv_fingerprint(4096, "mtp=false");
        assert_ne!(fp_eng2, fp_eng1, "mutating engram shard content must change fingerprint");
        std::fs::write(edir.join("engram_aux.safetensors"), mk_st(3)).unwrap();
        let fp_aux = ckpt.kv_fingerprint(4096, "mtp=false");
        assert_ne!(fp_aux, fp_eng2, "adding engram_aux.safetensors must change fingerprint");

        // Identical files in a differently-named directory must produce the exact same fingerprint!
        let (dir2, ckpt2) = make_temp_ckpt(cfg.clone(), hdr.clone(), &payload);
        let edir2 = dir2.join("engram");
        std::fs::create_dir_all(&edir2).unwrap();
        std::fs::write(edir2.join("engram_0.safetensors"), mk_st(2)).unwrap();
        std::fs::write(edir2.join("engram_aux.safetensors"), mk_st(3)).unwrap();
        assert_eq!(ckpt2.kv_fingerprint(4096, "mtp=false"), fp_aux, "fingerprint must be path-independent");

        // Vision preprocessor_config.json changes must affect multimodal checkpoint fingerprints.
        let vcfg = json!({
            "model_type": "qwen4",
            "vocab_size": 4,
            "vision_config": {"depth": 1}
        });
        let (vdir, vckpt) = make_temp_ckpt(vcfg, hdr, &payload);
        let fp_v0 = vckpt.kv_fingerprint(4096, "");
        std::fs::write(vdir.join("preprocessor_config.json"), b"{\"image_mean\":[0.5,0.5,0.5]}").unwrap();
        let fp_v1 = vckpt.kv_fingerprint(4096, "");
        assert_ne!(fp_v1, fp_v0, "preprocessor_config.json must affect multimodal fingerprint");

        drop((ckpt, ckpt2, vckpt));
        std::fs::remove_dir_all(&dir).unwrap();
        std::fs::remove_dir_all(&dir2).unwrap();
        std::fs::remove_dir_all(&vdir).unwrap();
    }

    #[test]
    fn f16_affine_scales_and_biases_match_cpu_oracle() {
        // 8-bit group-64 affine checkpoint with F16 scales/biases (2D projection + 3D stacked expert).
        let rows = 8usize;
        let cols = 64usize;
        let n_exp = 2usize;
        let mut data = Vec::new();
        let mut hdr = serde_json::Map::new();
        let mut add = |name: &str, dtype: &str, shape: &[usize], bytes: &[u8]| {
            let s = data.len();
            data.extend_from_slice(bytes);
            hdr.insert(name.into(), json!({"dtype": dtype, "shape": shape, "data_offsets": [s, data.len()]}));
        };
        let codes2d: Vec<u8> = (0..rows * cols).map(|i| ((i * 37 + 11) % 256) as u8).collect();
        let scales2d_f32: Vec<f32> = (0..rows).map(|r| 0.015 * (r as f32 + 1.0)).collect();
        let biases2d_f32: Vec<f32> = (0..rows).map(|r| -0.75 + 0.2 * r as f32).collect();
        let to_f16 = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|&x| f16::from_f32(x).to_le_bytes()).collect() };
        add("proj.weight", "U32", &[rows, cols / 4], &codes2d);
        add("proj.scales", "F16", &[rows, 1], &to_f16(&scales2d_f32));
        add("proj.biases", "F16", &[rows, 1], &to_f16(&biases2d_f32));

        let codes3d: Vec<u8> = (0..n_exp * rows * cols).map(|i| ((i * 53 + 7) % 256) as u8).collect();
        let scales3d_f32: Vec<f32> = (0..n_exp * rows).map(|i| 0.012 * ((i % 7) as f32 + 1.0)).collect();
        let biases3d_f32: Vec<f32> = (0..n_exp * rows).map(|i| -0.5 + 0.1 * (i % 9) as f32).collect();
        add("sw.weight", "U32", &[n_exp, rows, cols / 4], &codes3d);
        add("sw.scales", "F16", &[n_exp, rows, 1], &to_f16(&scales3d_f32));
        add("sw.biases", "F16", &[n_exp, rows, 1], &to_f16(&biases3d_f32));

        let cfg = json!({"quantization": {"bits": 8, "group_size": 64, "mode": "affine"}});
        let (dir, mut ckpt) = make_temp_ckpt(cfg, serde_json::Value::Object(hdr), &data);
        ckpt.set_shared_cache_bytes(16 << 20);
        ckpt.set_expert_cache_bytes(16 << 20).unwrap();

        let x: Vec<f32> = (0..cols).map(|i| ((i as f32) - 31.5) * 0.03).collect();
        let got2d = ckpt.project_many(&[("proj", None, x.as_slice())]).unwrap().remove(0);
        for r in 0..rows {
            let sc = bf16::from_f32(f16::from_f32(scales2d_f32[r]).to_f32()).to_f32();
            let bi = bf16::from_f32(f16::from_f32(biases2d_f32[r]).to_f32()).to_f32();
            let want: f32 = (0..cols).map(|c| (codes2d[r * cols + c] as f32 * sc + bi) * x[c]).sum();
            assert!((got2d[r] - want).abs() < 1e-3, "2D F16-param row {r}: got={} want={want}", got2d[r]);
        }
        // F16-param 2D tensor must NOT be zero-copy aliased as raw BF16 via q8_affine_mmap_ptrs.
        assert!(ckpt.q8_affine_mmap_ptrs("proj").unwrap().is_none());

        for ei in 0..n_exp {
            let got3d = ckpt.expert("sw", ei, &x).unwrap();
            for r in 0..rows {
                let sc = bf16::from_f32(f16::from_f32(scales3d_f32[ei * rows + r]).to_f32()).to_f32();
                let bi = bf16::from_f32(f16::from_f32(biases3d_f32[ei * rows + r]).to_f32()).to_f32();
                let base = (ei * rows + r) * cols;
                let want: f32 = (0..cols).map(|c| (codes3d[base + c] as f32 * sc + bi) * x[c]).sum();
                assert!((got3d[r] - want).abs() < 1e-3, "3D F16-param e={ei} r={r}: got={} want={want}", got3d[r]);
            }
        }
        drop(ckpt);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn flat_mistral5_layout_compat_aliases_and_fuses_split_projections() {
        let mut data = Vec::new();
        let mut hdr = serde_json::Map::new();
        let mut add_f32 = |name: &str, shape: &[usize], vals: &[f32]| {
            let s = data.len();
            for &v in vals {
                data.extend_from_slice(&v.to_le_bytes());
            }
            hdr.insert(name.into(), json!({"dtype": "F32", "shape": shape, "data_offsets": [s, data.len()]}));
        };
        let b = "language_model.model.layers.0";
        let a = format!("{b}.self_attn");
        add_f32(&format!("{b}.attn_read_logit"), &[3], &[1.0, 2.0, 3.0]);
        add_f32(&format!("{a}.q_conv1d_weight"), &[2, 4], &[1.0; 8]);
        add_f32(&format!("{a}.k_conv1d_weight"), &[2, 4], &[2.0; 8]);
        add_f32(&format!("{a}.v_conv1d_weight"), &[2, 4], &[3.0; 8]);
        add_f32(&format!("{a}.w_decay.weight"), &[2, 4], &[4.0; 8]);
        add_f32(&format!("{a}.w_beta.weight"), &[2, 4], &[5.0; 8]);
        add_f32("language_model.norm_weight", &[4], &[6.0; 4]);

        let (dir, ckpt) = make_temp_ckpt(json!({}), serde_json::Value::Object(hdr), &data);
        assert_eq!(ckpt.values(&format!("{b}.attention_wide_residual.read_logit")).unwrap(), vec![1.0, 2.0, 3.0]);
        assert_eq!(ckpt.values("language_model.model.norm.weight").unwrap(), vec![6.0; 4]);
        assert_eq!(ckpt.shape(&format!("{a}.conv1d.weight")).unwrap(), &[6, 4, 1]);
        let conv = ckpt.values(&format!("{a}.conv1d.weight")).unwrap();
        assert_eq!(&conv[..8], &[1.0; 8]);
        assert_eq!(&conv[8..16], &[2.0; 8]);
        assert_eq!(&conv[16..24], &[3.0; 8]);
        assert_eq!(ckpt.shape(&format!("{a}.w_decay_beta.weight")).unwrap(), &[4, 4]);
        let db = ckpt.values(&format!("{a}.w_decay_beta.weight")).unwrap();
        assert_eq!(&db[..8], &[4.0; 8]);
        assert_eq!(&db[8..16], &[5.0; 8]);
        // Owned fused shards must not crash release_file_cache().
        ckpt.release_file_cache();
        drop(ckpt);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
