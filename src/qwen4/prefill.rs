//! Layer-major GPU-resident Metal 4.1 NAX prefill engine for Qwen4.
//!
//! Processes prompts in outer slabs of up to 4,096 tokens, running all layers
//! sequentially over each slab so every MoE expert is loaded from storage at
//! most once per 4,096 tokens (eliminating LRU thrashing and 10,000+ wait
//! cascades) while executing projections, GQA FlashAttention, and grouped MoE
//! on hardware Metal 4.1 NAX tensor cores.

use super::{Layer, Qwen4, build_final_spec};
use crate::checkpoint::Checkpoint;
use crate::linear::NativeProjection;
use crate::linear::attention::{CachedRouteBindings, FinalSpec, build_cached_bindings};
use crate::linear::prefill::{
    PREFILL_MAX_SLOTS, PREFILL_OUTER_MAX, PrefillFinalDesc, PrefillMoeDesc, PrefillMoeTile,
    PrefillMoeWave, PrefillPleDesc, PrefillPreMoeDesc,
};
use crate::vision::PromptMultimodal;
use std::ptr;
use std::rc::Rc;

const DEFAULT_PREFILL_MIN: usize = 64;
const DFLASH_CAPTURE_WINDOW: usize = 256;

fn prefill_min_tokens() -> usize {
    static MIN_TOK: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MIN_TOK.get_or_init(|| {
        std::env::var("EMLX_PREFILL_MIN")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(DEFAULT_PREFILL_MIN)
    })
}

fn ensure_layer_binding(c: &Checkpoint, layer: &mut Layer) -> Option<Rc<CachedRouteBindings>> {
    let (sid, sgen) = c.shared_identity();
    if let Some((cid, cgen, b)) = layer.meta.cached_binding.borrow().as_ref() {
        if *cid == sid && *cgen == sgen {
            return Some(b.clone());
        }
    }
    let m = &layer.meta;
    let mut mixers = Vec::with_capacity(8);
    for (name, &id) in m.route_names.iter().zip(&m.route_ids) {
        let mat = match id {
            Some(id) => c.projection_matrix_by_id(id, name).ok()?,
            None => c.projection_matrix(name, None).ok()?,
        };
        if mat.packed.is_none() {
            return None;
        }
        mixers.push(mat);
    }
    let mixers: [crate::checkpoint::Matrix<'_>; 8] = mixers.try_into().ok()?;
    let norm0 = match m.norm_ids[0] {
        Some(id) => c.cached_values_by_id(id, &m.norm_names[0]).ok()?,
        None => c.cached_values(&m.norm_names[0]).ok()?,
    };
    let norm1 = match m.norm_ids[1] {
        Some(id) => c.cached_values_by_id(id, &m.norm_names[1]).ok()?,
        None => c.cached_values(&m.norm_names[1]).ok()?,
    };
    let nb0 = match m.norm_ids[0] {
        Some(id) => c.cached_f32_buffer_by_id(id, &m.norm_names[0]).ok()??,
        None => c.cached_f32_buffer(&m.norm_names[0]).ok()??,
    };
    let nb1 = match m.norm_ids[1] {
        Some(id) => c.cached_f32_buffer_by_id(id, &m.norm_names[1]).ok()??,
        None => c.cached_f32_buffer(&m.norm_names[1]).ok()??,
    };
    let attn_mats = layer.block.resident_matrices(c)?;
    let selector = if c.gyro.is_some() { Some((10, true)) } else { layer.block.mlp.selector(mixers[6].width, mixers[6].rows) };
    let state = layer.block.resident_state()?;
    let cached = build_cached_bindings(
        state,
        &attn_mats,
        &mixers,
        &[norm0, norm1],
        [Some(nb0), Some(nb1)],
        selector,
    )
    .ok()??;
    let rc = Rc::new(cached);
    *layer.meta.cached_binding.borrow_mut() = Some((sid, sgen, rc.clone()));
    Some(rc)
}

pub(crate) struct PrefillOut {
    pub hidden: Vec<f32>,
    pub captured: Vec<Vec<f32>>,
}

impl Qwen4 {
    /// Attempt fast layer-major Metal 4.1 NAX batched prefill for a single long prompt chunk.
    /// Returns `Ok(None)` cleanly if the prompt is short or any model/cache prerequisite
    /// isn't satisfied, letting callers fall back to the existing `routed_span` path.
    pub(crate) fn try_prefill(
        &mut self,
        c: &Checkpoint,
        tokens: &[u32],
        start: usize,
        capture_layers: Option<&[usize]>,
        capture_history: usize,
        _emit: bool,
        mm: Option<&PromptMultimodal>,
    ) -> Result<Option<PrefillOut>, String> {
        let gyro = c.gyro.is_some();
        if gyro && (!c.gyro.as_ref().unwrap().resident || std::env::var_os("IR_GYRO_SLAB").is_none()) { return Ok(None); }
        let prof = std::env::var_os("EMLX_PREFILL_PROF").is_some();
        let skip = |why: &str| {
            if prof {
                eprintln!("PREFILL_SKIP n={} start={} why={why}", tokens.len(), start);
            }
            Ok(None)
        };
        let min_tok = prefill_min_tokens();
        if min_tok == 0 || tokens.len() < min_tok || self.width != (if gyro { 2560 } else { 2048 }) || !c.supports_resident_projections() {
            return skip("min_tok_or_width");
        }
        let gpu = match c.gpu() {
            Ok(g) if g.prefill_supported() => g,
            _ => return skip("gpu_unsupported"),
        };
        let Some(cache_budget) = (if gyro { Some(0) } else { c.prefill_expert_budget() }) else {
            return skip("expert_cache");
        };
        let num_layers = self.layers.len();
        if num_layers == 0 {
            return skip("no_layers");
        }
        // Validate every layer has resident state, stacked 4-bit g64 MoE, resident
        // shared projections, and GPU-ready PLE (if present) before mutating any state.
        let mut layer_bindings = Vec::with_capacity(num_layers);
        for (li, layer) in self.layers.iter_mut().enumerate() {
            let Some(st) = layer.block.resident_state() else {
                return skip(&format!("layer{li}_no_state"));
            };
            if !st.is_clean_for_prefill(gpu, start, tokens.len()) {
                return skip(&format!("layer{li}_not_clean(pos={},want={},span={})", st.shape_val().pos, start, tokens.len()));
            }
            let shape = st.shape_val();
            if shape.conv == 0 && (shape.dk == 0 || shape.dk > 256 || !shape.dk.is_multiple_of(64)) {
                return skip(&format!("layer{li}_bad_dk"));
            }
            if !gyro && layer.block.mlp.prefill_meta(c, self.width).is_none() {
                return skip(&format!("layer{li}_no_prefill_meta"));
            }
            if let Some(ple) = &layer.ple {
                if !ple.gpu_ready(c) {
                    return skip(&format!("layer{li}_ple_not_ready"));
                }
            }
            let Some(b) = ensure_layer_binding(c, layer) else {
                return skip(&format!("layer{li}_no_binding"));
            };
            layer_bindings.push(b);
        }

        // Validate final hyperconnection mixer is resident.
        let final_base = self.final_base;
        let final_spec = match build_final_spec(
            c,
            final_base,
            self.final_ids,
            self.lm_head_id,
            Some(&self.cached_final),
            None,
            true,
            false,
        )? {
            Some(spec) => spec,
            None => return skip("no_final_spec"),
        };
        let (final_norm_buf, final_down, final_up) = match &final_spec {
            FinalSpec::Cached { bindings: b, .. } => (b.norm_buf, b.down, b.up),
            FinalSpec::Dynamic { down, up, norm_buf, .. } => {
                let Some(nb) = norm_buf else { return skip("no_final_norm_buf"); };
                if down.packed.is_none() || up.packed.is_none() {
                    return skip("final_not_packed");
                }
                (
                    nb.handle.as_ptr(),
                    NativeProjection::matrix(down)?,
                    NativeProjection::matrix(up)?,
                )
            }
        };

        // Pre-resolve shared expert NativeProjections per layer.
        let mut gyro_objs = Vec::new();
        let mut shared_projs: Vec<[NativeProjection; 3]> = Vec::with_capacity(num_layers);
        for (li, layer) in self.layers.iter().enumerate() {
            if gyro {
                let (_, table) = layer.block.mlp.gyro_experts(c)?.ok_or("missing resident Gyro")?;
                let (obj, idx) = table.gyro.ok_or("missing resident Gyro mapping")?;
                if idx != li { return Err("Gyro layer order mismatch".into()); }
                gyro_objs.push(obj);
                shared_projs.push([NativeProjection::zeroed(); 3]);
                continue;
            }
            let (_, shared_names, _, _, _, _, _) = layer
                .block
                .mlp
                .prefill_meta(c, self.width)
                .ok_or("missing prefill MoE metadata")?;
            let mut arr = [NativeProjection::zeroed(); 3];
            for j in 0..3 {
                let m = c.projection_matrix(&shared_names[j], None)?;
                if m.packed.is_none() {
                    return skip(&format!("layer{li}_shared{j}_not_packed"));
                }
                arr[j] = NativeProjection::matrix(&m)?;
            }
            shared_projs.push(arr);
        }

        let width = self.width;
        let eps = self.eps;
        let cap_ids = capture_layers.unwrap_or(&[]);
        let cap_k = cap_ids.len();
        let cap_limit = if capture_history == usize::MAX {
            DFLASH_CAPTURE_WINDOW
        } else {
            capture_history
        };
        let cap_window = if cap_k > 0 {
            tokens.len().min(cap_limit)
        } else {
            0
        };
        let cap_global_start = tokens.len() - cap_window;
        let final_cap_slot = cap_ids.iter().position(|&id| id + 1 == num_layers);
        let mut captured = if cap_k > 0 {
            vec![vec![0.0f32; cap_k * width]; cap_window]
        } else {
            Vec::new()
        };

        let mut final_hidden = Vec::new();
        let mut top_ids = Vec::new();
        let mut top_wts = Vec::new();
        let mut cap_scratch = Vec::new();
        let mut exp_counts = [0u32; 256];
        let mut exp_offsets = [0u32; 257];
        let mut exp_cursor = [0u32; 256];
        let mut flat_tok: Vec<u32> = Vec::new();
        let mut flat_rank: Vec<u8> = Vec::new();
        let mut flat_wt: Vec<f32> = Vec::new();
        let mut wave_tiles: Vec<PrefillMoeTile> = Vec::new();
        let mut wave_tok: Vec<u32> = Vec::new();
        let mut wave_wt: Vec<f32> = Vec::new();
        let mut wave_ranges: Vec<(usize, usize, usize, usize)> = Vec::new();
        let mut waves_ffi: Vec<PrefillMoeWave> = Vec::new();
        let mut unique_experts: Vec<u32> = Vec::with_capacity(256);
        let mut hit_experts: Vec<u32> = Vec::with_capacity(256);
        let mut miss_experts: Vec<u32> = Vec::with_capacity(256);
        let mut group_ranges: Vec<(usize, usize)> = Vec::with_capacity(16);
        let mut ordered_experts: Vec<u32> = Vec::with_capacity(256);
        let mut hot_ids: Vec<u32> = Vec::with_capacity(256);
        let mut counts_tmp: Vec<usize> = Vec::with_capacity(256);
        let mut group_tok_slots: Vec<u32> = Vec::new();

        let poison_all = |layers: &mut [Layer]| {
            for l in layers {
                if let Some(st) = l.block.resident_state() {
                    st.poison();
                }
            }
        };

        let mut slab_off = 0usize;
        let prof = std::env::var_os("EMLX_PREFILL_PROF").is_some();
        let (mut t_emb, mut t_pre_delta, mut t_pre_gqa, mut t_cpu, mut t_exp, mut t_moe, mut t_fin) = (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
        // Under bounded expert caches that cannot hold the full MoE table (< ~18.5 GiB
        // for 40L Qwen4-35B), widen outer slab to 16K so 9K–16K prompts stream each
        // layer's experts from SSD once instead of twice (~2x less SSD I/O).
        let est_full_experts = num_layers.saturating_mul(256).saturating_mul(3 * 589_824);
        let default_outer = if cache_budget < est_full_experts {
            16384
        } else {
            PREFILL_OUTER_MAX
        };
        let outer_max = std::env::var("EMLX_PREFILL_OUTER_MAX")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .filter(|&v| v >= 256)
            .unwrap_or(default_outer);
        let outer_max = if gyro { outer_max.min(2048) } else { outer_max };
        while slab_off < tokens.len() {
            let p = (tokens.len() - slab_off).min(outer_max);
            let slab_tokens = &tokens[slab_off..slab_off + p];
            let is_last_slab = slab_off + p == tokens.len();

            // 1. Decode 1-stream embeddings directly into shared Metal emb_1s buffer (zero 805 MiB res_host,
            //    zero 4x CPU replication, zero memcpy -> GPU broadcasts 1->4 into private res_all in 0.8ms!).
            let t0 = prof.then(std::time::Instant::now);
            let emb_dst = match gpu.prefill_begin_1s_map(p, width) {
                Ok(s) => s,
                Err(e) => {
                    poison_all(&mut self.layers);
                    return Err(e);
                }
            };
            let mut tmp_emb = std::mem::take(&mut self.embed_buf);
            let slab_start = start + slab_off;
            for (j, &tok) in slab_tokens.iter().enumerate() {
                if let Err(e) = self.embed_into_1s_at(c, tok, slab_start + j, mm, &mut tmp_emb) {
                    self.embed_buf = tmp_emb;
                    poison_all(&mut self.layers);
                    return Err(e);
                }
                emb_dst[j * width..(j + 1) * width].copy_from_slice(&tmp_emb);
            }
            self.embed_buf = tmp_emb;
            let slab_mrope: Option<(Vec<u32>, [u64; 2])> = mm.and_then(|m| {
                self.chunk_needs_mrope_with_qsa(m, slab_start, p)
                    .then(|| (m.chunk_mrope_flat(slab_start, p), m.axis_bits))
            });
            if let Some(t) = t0 { t_emb += t.elapsed().as_secs_f64() * 1000.0; }

            // 2. Layer-major loop across all 40 layers over this P-token outer slab!
            for i in 0..num_layers {
                if crate::interrupted() {
                    poison_all(&mut self.layers);
                    return Err("interrupted".into());
                }
                let binding = &layer_bindings[i];
                let (switch_names_owned, hidden, experts, top_k, normalize, moe_flags) = if gyro { (Default::default(),640,512,10,true,0) } else {
                    let (sw, _, h, e, k, n, fl) = self.layers[i]
                        .block
                        .mlp
                        .prefill_meta(c, width)
                        .ok_or("missing MoE metadata")?;
                    (sw.clone(), h, e, k, n, fl)
                };

                // Optional PLE embeddings for all P tokens.
                let ple_embeds_buf: Vec<f32>;
                let mut ple_next_ng = None;
                let mut ple_desc_storage: Option<PrefillPleDesc> = None;
                if let Some(ple) = &mut self.layers[i].ple {
                    let (embs, next_ng) = ple.peek_embeddings(c, slab_tokens)?;
                    let pb = ple.cached_gpu_binding(c).ok_or("missing PLE GPU binding")?;
                    ple.gpu_state.bind_pool_pub(gpu);
                    ple_embeds_buf = embs;
                    ple_next_ng = Some(next_ng);
                    ple_desc_storage = Some(PrefillPleDesc {
                        ring_state: ple.gpu_state.ring_ptr_mut(),
                        base_pos: ple.gpu_pos,
                        embed_dim: ple.meta.embed_dim as u32,
                        kernel: ple.meta.kernel as u32,
                        dilation: ple.meta.dilation as u32,
                        ring_cap: ple.meta.ring_cap as u32,
                        eps,
                        key_proj: pb.key_proj,
                        value_proj: pb.value_proj,
                        embeds: ple_embeds_buf.as_ptr(),
                        norm_key_buf: pb.norm_key_buf,
                        norm_query_buf: pb.norm_query_buf,
                        norm_conv_buf: pb.norm_conv_buf,
                        conv_w_buf: pb.conv_w_buf,
                    });
                } else {
                    ple_embeds_buf = Vec::new();
                }
                let _ = &ple_embeds_buf;

                // Determine if layer i captures DFlash2 context (target layer L captures L+1's attn input).
                let cap_slot = (i > 0)
                    .then(|| cap_ids.iter().position(|&id| id + 1 == i))
                    .flatten();
                let (cap_local_start, cap_local_len) = if cap_slot.is_some() && cap_window > 0 {
                    let seg_s = slab_off.max(cap_global_start);
                    let seg_e = (slab_off + p).min(tokens.len());
                    if seg_e > seg_s {
                        ((seg_s - slab_off) as u32, (seg_e - seg_s) as u32)
                    } else {
                        (0, 0)
                    }
                } else {
                    (0, 0)
                };
                if cap_local_len > 0 {
                    cap_scratch.resize(cap_local_len as usize * width, 0.0);
                }

                top_ids.resize(p * top_k, 0);
                top_wts.resize(p * top_k, 0.0);

                // Ensure attention weights buffer is resident on GPU if possible.
                self.layers[i].block.ensure_resident_weights(c)?;

                {
                    let state = self.layers[i]
                        .block
                        .resident_state()
                        .ok_or("missing resident state")?;
                    state.bind_pool_pub(gpu);
                    let mut shape = state.shape_val();
                    shape.offset = 1.0;
                    let w_ptr = state.weights_slice().as_ptr();
                    let w_len = state.weights_slice().len();
                    let w_buf = state.weights_buf_ptr();
                    let qsa = state.qsa_val();
                    let (qsa_raw_state, qsa_block_state) = state.qsa_ptrs_mut();
                    let qsa_blk_mrope: Vec<u32> = if shape.conv == 0 && qsa.block_topk > 0 && slab_mrope.is_some() {
                        let r = qsa.compress_ratio as usize;
                        let b0 = slab_start / r;
                        let b1 = (slab_start + p) / r;
                        let m = mm.unwrap();
                        let mut v = Vec::with_capacity(b1.saturating_sub(b0) * 3);
                        for b in b0..b1 {
                            v.extend_from_slice(&m.mrope_at(b * r));
                        }
                        v
                    } else {
                        Vec::new()
                    };
                    let (mp_ptr, qbm_ptr, mp_lo, mp_hi) = if shape.conv == 0 {
                        if let Some((mp_vec, bits)) = slab_mrope.as_ref() {
                            (
                                mp_vec.as_ptr(),
                                if qsa_blk_mrope.is_empty() { ptr::null() } else { qsa_blk_mrope.as_ptr() },
                                bits[0],
                                bits[1],
                            )
                        } else {
                            (ptr::null(), ptr::null(), 0, 0)
                        }
                    } else {
                        (ptr::null(), ptr::null(), 0, 0)
                    };
                    let pre_desc = PrefillPreMoeDesc {
                        attn_state: state.memory_ptr_mut(),
                        qk_slot: state.qk_slot_ptr_mut(),
                        shape,
                        attn_weights: w_ptr,
                        attn_weights_buf: w_buf,
                        attn_weight_count: w_len,
                        attn_jobs: binding.attention,
                        hc_attn: [binding.mixers[1], binding.mixers[2], binding.mixers[0]],
                        hc_mlp: [binding.mixers[4], binding.mixers[5], binding.mixers[3]],
                        router_jobs: [binding.mixers[6], binding.mixers[7]],
                        hc_norm_buf: binding.norm_bufs,
                        eps,
                        experts: experts as u32,
                        top_k: top_k as u32,
                        normalize: u32::from(normalize),
                        ple: ple_desc_storage
                            .as_ref()
                            .map_or(ptr::null(), |d| d as *const PrefillPleDesc),
                        qsa,
                        qsa_raw_state,
                        qsa_block_state,
                        mrope_pos: mp_ptr,
                        qsa_blk_mrope_pos: qbm_ptr,
                        mrope_axis_lo: mp_lo,
                        mrope_axis_hi: mp_hi,
                        shared_jobs: shared_projs[i],
                        shared_hidden: if gyro {0} else {hidden as u32},
                        gyro: gyro_objs.get(i).copied().unwrap_or(ptr::null_mut()),
                        gyro_layer: i,
                        kv_reserve_toks: (start + tokens.len() + 256).min(self.limit) as u32,
                    };
                    let cap_slice = (cap_local_len > 0).then_some(&mut cap_scratch[..cap_local_len as usize * width]);
                    let tp0 = prof.then(std::time::Instant::now);
                    if let Err(e) = gpu.prefill_layer_pre_moe(
                        &pre_desc,
                        &mut top_ids,
                        &mut top_wts,
                        cap_slice,
                        cap_local_start,
                        cap_local_len,
                    ) {
                        poison_all(&mut self.layers);
                        return Err(e);
                    }
                    if let Some(t) = tp0 {
                        let ms = t.elapsed().as_secs_f64() * 1000.0;
                        if shape.conv != 0 { t_pre_delta += ms; } else { t_pre_gqa += ms; }
                    }
                    state.advance_pos(p);
                }

                if let (Some(ple), Some(ng)) = (&mut self.layers[i].ple, ple_next_ng) {
                    ple.ngrams = ng;
                    ple.gpu_pos += p as u32;
                }

                if let (Some(slot), true) = (cap_slot, cap_local_len > 0) {
                    let dst_base = (slab_off + cap_local_start as usize) - cap_global_start;
                    for t in 0..cap_local_len as usize {
                        let src = &cap_scratch[t * width..(t + 1) * width];
                        captured[dst_base + t][slot * width..(slot + 1) * width].copy_from_slice(src);
                    }
                }

                if gyro { continue; }
                // 3. Zero-allocation counting sort of P * top_k assignments by expert_id (0..255)!
                let tc0 = prof.then(std::time::Instant::now);
                let total_assign = p * top_k;
                exp_counts[..experts].fill(0);
                for &eid_u32 in &top_ids[..total_assign] {
                    let eid = eid_u32 as usize;
                    if eid >= experts {
                        poison_all(&mut self.layers);
                        return Err(format!("invalid routed expert id {eid}"));
                    }
                    exp_counts[eid] += 1;
                }
                let mut acc = 0u32;
                unique_experts.clear();
                for e in 0..experts {
                    exp_offsets[e] = acc;
                    exp_cursor[e] = acc;
                    let cnt = exp_counts[e];
                    if cnt > 0 {
                        unique_experts.push(e as u32);
                        acc += cnt;
                    }
                }
                exp_offsets[experts] = acc;

                let expected_gu = if (moe_flags & 1) != 0 {
                    (width * hidden / 8 * 5) as u32
                } else {
                    (width * hidden / 16 * 9) as u32
                };
                let expected_dn = if (moe_flags & 4) != 0 {
                    (width * hidden / 16 * 11) as u32
                } else {
                    expected_gu
                };
                let expected_bytes = [expected_gu, expected_gu, expected_dn];
                let bytes_per_expert = 2usize * expected_gu as usize + expected_dn as usize;
                let max_exp_per_group = ((cache_budget / 4) / bytes_per_expert).clamp(1, experts);

                // Partition into already-resident hits and missing experts so we can
                // overlap GPU NAX compute on hits/chunk_g with background NVMe reads of chunk_{g+1}.
                hit_experts.clear();
                miss_experts.clear();
                for &eid_u32 in &unique_experts {
                    if c.expert_triple_ready_addrs(&switch_names_owned, eid_u32 as usize, expected_bytes) {
                        hit_experts.push(eid_u32);
                    } else {
                        miss_experts.push(eid_u32);
                    }
                }
                ordered_experts.clear();
                group_ranges.clear();
                // Rank-indexed deterministic reduction (`moe_ranked`: P * k * width * 2B <= 256 MiB
                // for P <= 8192) guarantees bit-exact FP accumulation order 0..top_k regardless of
                // dynamic hit/miss group splits or multi-wave cuts. For P > 8192 (bounded-cache
                // 16K outer slabs), keep fixed deterministic 64-expert ID chunks instead of dynamic
                // hit/miss reordering so NVMe prefetch overlap still runs with fixed summation order.
                let can_ranked = p.saturating_mul(top_k) <= 65536;
                let use_overlap = can_ranked
                    && !miss_experts.is_empty()
                    && p >= 256
                    && (hit_experts.len() >= 8 || miss_experts.len() >= 96);
                if use_overlap {
                    for chunk in hit_experts.chunks(max_exp_per_group) {
                        let s = ordered_experts.len();
                        ordered_experts.extend_from_slice(chunk);
                        group_ranges.push((s, ordered_experts.len()));
                    }
                    let miss_chunk = 64usize.min(max_exp_per_group).max(1);
                    for chunk in miss_experts.chunks(miss_chunk) {
                        let s = ordered_experts.len();
                        ordered_experts.extend_from_slice(chunk);
                        group_ranges.push((s, ordered_experts.len()));
                    }
                } else {
                    let fixed_chunk = if !can_ranked {
                        64usize.min(max_exp_per_group).max(1)
                    } else {
                        max_exp_per_group
                    };
                    for chunk in unique_experts.chunks(fixed_chunk) {
                        let s = ordered_experts.len();
                        ordered_experts.extend_from_slice(chunk);
                        group_ranges.push((s, ordered_experts.len()));
                    }
                }
                let num_groups = group_ranges.len().max(1);
                let single_group = num_groups == 1;
                let use_ranked = can_ranked && (num_groups > 1 || total_assign > PREFILL_MAX_SLOTS);

                flat_tok.resize(total_assign, 0);
                flat_wt.resize(total_assign, 0.0);
                group_tok_slots.resize(total_assign, 0);
                if single_group {
                    for tok in 0..p {
                        let base = tok * top_k;
                        for rank in 0..top_k {
                            let idx = base + rank;
                            let eid = top_ids[idx] as usize;
                            let pos = exp_cursor[eid] as usize;
                            exp_cursor[eid] = (pos + 1) as u32;
                            flat_tok[pos] = tok as u32;
                            flat_wt[pos] = top_wts[idx];
                            group_tok_slots[idx] = pos as u32;
                        }
                    }
                } else {
                    flat_rank.resize(total_assign, 0);
                    for tok in 0..p {
                        let base = tok * top_k;
                        for rank in 0..top_k {
                            let idx = base + rank;
                            let eid = top_ids[idx] as usize;
                            let pos = exp_cursor[eid] as usize;
                            exp_cursor[eid] = (pos + 1) as u32;
                            flat_tok[pos] = tok as u32;
                            flat_rank[pos] = rank as u8;
                            flat_wt[pos] = top_wts[idx];
                        }
                    }
                }

                // Classify hot experts in this layer (top half by token count when prefill is
                // non-trivial) so bounded SLRU caches retain hot experts across all layers.
                let hot_threshold = if p >= 64 && unique_experts.len() > 16 {
                    counts_tmp.clear();
                    counts_tmp.extend(unique_experts.iter().map(|&e| exp_counts[e as usize] as usize));
                    counts_tmp.sort_unstable();
                    counts_tmp[counts_tmp.len() / 2].max(2)
                } else {
                    usize::MAX
                };
                if let Some(t) = tc0 { t_cpu += t.elapsed().as_secs_f64() * 1000.0; }

                struct PrefillPinGuard<'a>(&'a Checkpoint);
                impl Drop for PrefillPinGuard<'_> {
                    fn drop(&mut self) {
                        self.0.set_expert_pin(None);
                    }
                }
                let _pin_guard = if num_groups > 1 {
                    let pin_prefix = switch_names_owned[0]
                        .strip_suffix(".gate_proj")
                        .unwrap_or(&switch_names_owned[0]);
                    c.set_expert_pin(Some(pin_prefix));
                    Some(PrefillPinGuard(c))
                } else {
                    None
                };

                // If group 0 consists of already-resident hits, kick off group 1 SSD reads immediately!
                if use_overlap && !hit_experts.is_empty() && group_ranges.len() >= 2 {
                    let (s0, e0) = group_ranges[0];
                    let (s1, e1) = group_ranges[1];
                    if ((e0 - s0) + (e1 - s1)).saturating_mul(bytes_per_expert) <= cache_budget / 3 {
                        let _ = c.prefetch_experts_3(
                            &switch_names_owned,
                            &ordered_experts[s1..e1],
                            expected_bytes,
                        );
                    }
                }

                for (g_idx, &(gs, ge)) in group_ranges.iter().enumerate() {
                    let group_exps = &ordered_experts[gs..ge];
                    hot_ids.clear();
                    hot_ids.extend(
                        group_exps
                            .iter()
                            .copied()
                            .filter(|&e| exp_counts[e as usize] as usize >= hot_threshold),
                    );
                    let te0 = prof.then(std::time::Instant::now);
                    let (addrs, slabs) = match c.ensure_experts_resident(
                        &switch_names_owned,
                        group_exps,
                        &hot_ids,
                        expected_bytes,
                    ) {
                        Ok(v) => v,
                        Err(e) => {
                            poison_all(&mut self.layers);
                            return Err(e);
                        }
                    };
                    if let Some(t) = te0 { t_exp += t.elapsed().as_secs_f64() * 1000.0; }
                    // Overlap background NVMe reads of group g+1 with GPU NAX execution of group g!
                    if g_idx + 1 < group_ranges.len() {
                        let (ns, ne) = group_ranges[g_idx + 1];
                        let next_exps = &ordered_experts[ns..ne];
                        if (group_exps.len() + next_exps.len()).saturating_mul(bytes_per_expert)
                            <= cache_budget / 3
                        {
                            let _ = c.prefetch_experts_3(
                                &switch_names_owned,
                                next_exps,
                                expected_bytes,
                            );
                        }
                    }
                    let flat_addrs: &[u64] = unsafe {
                        std::slice::from_raw_parts(addrs.as_ptr().cast::<u64>(), 256 * 3)
                    };

                    // Partition this cache group's assignments into GPU slot waves (<= PREFILL_MAX_SLOTS)
                    // sharing ONE flat group_tok_slots table with ZERO per-wave heap allocations!
                    let tc1 = prof.then(std::time::Instant::now);
                    wave_tiles.clear();
                    wave_ranges.clear();
                    let (src_tok_ptr, src_wt_ptr) = if single_group {
                        let mut cur_tile_start = 0usize;
                        let mut cur_slot_start = 0usize;
                        let mut cur_slots = 0usize;
                        for &eid_u32 in group_exps {
                            let s0 = exp_offsets[eid_u32 as usize] as usize;
                            let s1 = exp_offsets[eid_u32 as usize + 1] as usize;
                            let mut off_e = s0;
                            while off_e < s1 {
                                let len = (s1 - off_e).min(64);
                                if cur_slots + len > PREFILL_MAX_SLOTS {
                                    wave_ranges.push((
                                        cur_tile_start,
                                        wave_tiles.len() - cur_tile_start,
                                        cur_slot_start,
                                        cur_slots,
                                    ));
                                    cur_tile_start = wave_tiles.len();
                                    cur_slot_start = off_e;
                                    cur_slots = 0;
                                }
                                wave_tiles.push(PrefillMoeTile {
                                    expert_id: eid_u32,
                                    slot_start: cur_slots as u32,
                                    len: len as u32,
                                    pad: 0,
                                });
                                cur_slots += len;
                                off_e += len;
                            }
                        }
                        if cur_slots > 0 {
                            wave_ranges.push((
                                cur_tile_start,
                                wave_tiles.len() - cur_tile_start,
                                cur_slot_start,
                                cur_slots,
                            ));
                        }
                        (flat_tok.as_ptr(), flat_wt.as_ptr())
                    } else {
                        group_tok_slots.fill(u32::MAX);
                        wave_tok.clear();
                        wave_wt.clear();
                        let mut cur_tile_start = 0usize;
                        let mut cur_slot_start = 0usize;
                        let mut cur_slots = 0usize;
                        for &eid_u32 in group_exps {
                            let s0 = exp_offsets[eid_u32 as usize] as usize;
                            let s1 = exp_offsets[eid_u32 as usize + 1] as usize;
                            let mut off_e = s0;
                            while off_e < s1 {
                                let len = (s1 - off_e).min(64);
                                if cur_slots + len > PREFILL_MAX_SLOTS {
                                    wave_ranges.push((
                                        cur_tile_start,
                                        wave_tiles.len() - cur_tile_start,
                                        cur_slot_start,
                                        cur_slots,
                                    ));
                                    cur_tile_start = wave_tiles.len();
                                    cur_slot_start = wave_tok.len();
                                    cur_slots = 0;
                                }
                                let slot_start = cur_slots as u32;
                                for k_i in off_e..off_e + len {
                                    let tok = flat_tok[k_i];
                                    let rank = flat_rank[k_i] as usize;
                                    let wt = flat_wt[k_i];
                                    let global_sl = wave_tok.len() as u32;
                                    wave_tok.push(tok);
                                    wave_wt.push(wt);
                                    group_tok_slots[tok as usize * top_k + rank] = global_sl;
                                }
                                wave_tiles.push(PrefillMoeTile {
                                    expert_id: eid_u32,
                                    slot_start,
                                    len: len as u32,
                                    pad: 0,
                                });
                                cur_slots += len;
                                off_e += len;
                            }
                        }
                        if cur_slots > 0 {
                            wave_ranges.push((
                                cur_tile_start,
                                wave_tiles.len() - cur_tile_start,
                                cur_slot_start,
                                cur_slots,
                            ));
                        }
                        (wave_tok.as_ptr(), wave_wt.as_ptr())
                    };

                    waves_ffi.clear();
                    for &(t_off, t_len, s_off, s_len) in &wave_ranges {
                        waves_ffi.push(PrefillMoeWave {
                            tiles: unsafe { wave_tiles.as_ptr().add(t_off) },
                            num_tiles: t_len as u32,
                            total_slots: s_len as u32,
                            sorted_tok: unsafe { src_tok_ptr.add(s_off) },
                            sorted_wt: unsafe { src_wt_ptr.add(s_off) },
                            tok_slots: group_tok_slots.as_ptr(),
                            expert_addrs: flat_addrs.as_ptr(),
                            slabs: slabs.as_ptr(),
                            slab_count: slabs.len(),
                        });
                    }
                    if let Some(t) = tc1 { t_cpu += t.elapsed().as_secs_f64() * 1000.0; }

                    let flags = (if g_idx == 0 { 1u32 } else { 0u32 })
                        | (if g_idx + 1 == num_groups { 2u32 } else { 0u32 })
                        | (if (moe_flags & 1) != 0 { 4u32 } else { 0u32 })
                        | (if (moe_flags & 4) != 0 { 8u32 } else { 0u32 })
                        | (if use_ranked { 16u32 } else { 0u32 });
                    let moe_desc = PrefillMoeDesc {
                        width: width as u32,
                        hidden: hidden as u32,
                        top_k: top_k as u32,
                        flags,
                        shared_jobs: shared_projs[i],
                        waves: waves_ffi.as_ptr(),
                        num_waves: waves_ffi.len(),
                    };
                    let tm0 = prof.then(std::time::Instant::now);
                    if let Err(e) = gpu.prefill_layer_moe(&moe_desc) {
                        poison_all(&mut self.layers);
                        return Err(e);
                    }
                    if let Some(t) = tm0 { t_moe += t.elapsed().as_secs_f64() * 1000.0; }
                }
            }

            // 4. Final hyperconnection mixer for final capture window and/or last emitted token.
            let need_final_cap = final_cap_slot.is_some() && cap_window > 0;
            let (fin_start, fin_count) = if need_final_cap {
                let seg_s = slab_off.max(cap_global_start);
                let seg_e = (slab_off + p).min(tokens.len());
                if seg_e > seg_s {
                    ((seg_s - slab_off) as u32, (seg_e - seg_s) as u32)
                } else if is_last_slab {
                    ((p - 1) as u32, 1u32)
                } else {
                    (0, 0)
                }
            } else if is_last_slab {
                ((p - 1) as u32, 1u32)
            } else {
                (0, 0)
            };

            if fin_count > 0 {
                let mut out_buf = vec![0.0f32; fin_count as usize * width];
                let fin_desc = PrefillFinalDesc {
                    norm_buf: final_norm_buf,
                    hc_down: final_down,
                    hc_up: final_up,
                    eps,
                    start_tok: fin_start,
                    count: fin_count,
                };
                let tf0 = prof.then(std::time::Instant::now);
                if let Err(e) = gpu.prefill_finish(&fin_desc, &mut out_buf) {
                    poison_all(&mut self.layers);
                    return Err(e);
                }
                if let Some(t) = tf0 { t_fin += t.elapsed().as_secs_f64() * 1000.0; }
                if let Some(slot) = final_cap_slot {
                    let seg_s = slab_off + fin_start as usize;
                    if seg_s >= cap_global_start {
                        let dst_base = seg_s - cap_global_start;
                        for t in 0..fin_count as usize {
                            let src = &out_buf[t * width..(t + 1) * width];
                            captured[dst_base + t][slot * width..(slot + 1) * width]
                                .copy_from_slice(src);
                        }
                    }
                }
                if is_last_slab {
                    let last_off = (fin_count as usize - 1) * width;
                    final_hidden = out_buf[last_off..last_off + width].to_vec();
                }
            }

            if self.mtp_active() {
                let ch = 4 * width;
                let mut res_chunk = Vec::new();
                let mut pos_in_slab = 0usize;
                while pos_in_slab < p {
                    let take = (p - pos_in_slab).min(256);
                    res_chunk.resize(take * ch, 0.0);
                    if let Err(e) = gpu.prefill_read_res(pos_in_slab as u32, take as u32, &mut res_chunk) {
                        poison_all(&mut self.layers);
                        return Err(e);
                    }
                    if let Some(m) = &mut self.mtp {
                        m.observe_slab_flat(
                            &slab_tokens[pos_in_slab..pos_in_slab + take],
                            &res_chunk,
                            slab_start + pos_in_slab,
                            mm,
                        );
                    }
                    pos_in_slab += take;
                }
            }

            slab_off += p;
        }
        if let Some(m) = mm {
            if !m.is_empty() {
                let end = start + tokens.len();
                let next_p = m.mrope_at(end)[0] as i64;
                self.set_rope_delta((next_p - end as i64) as i32);
            }
        }
        if prof {
            let tot = t_emb + t_pre_delta + t_pre_gqa + t_cpu + t_exp + t_moe + t_fin;
            eprintln!(
                "PREFILL_PROF n={} start={} total={:.1}ms (emb={:.1} delta30={:.1} gqa10={:.1} cpu_sort={:.1} experts_io={:.1} moe_gpu={:.1} finish={:.1})",
                tokens.len(), start, tot, t_emb, t_pre_delta, t_pre_gqa, t_cpu, t_exp, t_moe, t_fin
            );
        }

        c.clear_prefill_eviction_backoff();
        Ok(Some(PrefillOut {
            hidden: final_hidden,
            captured,
        }))
    }
}
