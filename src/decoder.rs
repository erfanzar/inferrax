use crate::{
    Checkpoint,
    deepseek::{DeepSeek, DeepSeekPromptSnap},
    inkling2::{Inkling2, Inkling2PromptSnap},
    mistral5::{Mistral5, Mistral5PromptSnap},
    muse_glimmer::{MuseGlimmer, MuseGlimmerPromptSnap},
    qwen4::{Head, Qwen4, Qwen4PromptSnap},
    qwen35::{Qwen35, Qwen35PromptSnap},
    sampling::{HeadRow, TokenSelector},
    vision::PromptMultimodal,
};
use std::sync::Arc;

// Only the single-sequence routed fallback is eligible. In particular, never
// reinterpret a 16-row speculative verification batch as two prefill tiles.
fn q8_prefill_budget(c: &Checkpoint, n: usize) -> Option<usize> {
    if n < 64 || !c.supports_resident_projections() || c.expert_cache().is_none()
        || c.config["quantization"]["bits"].as_u64() != Some(8)
        || c.config["quantization"]["group_size"].as_u64() != Some(64)
        || c.text()["hidden_size"].as_u64() != Some(2048)
        || c.text()["indexer_compress_ratio"].as_u64() != Some(4)
        || std::env::var("INFERRAX_Q8_WIDE_PREFILL").as_deref() != Ok("1")
    {
        return None;
    }
    usize::try_from(c.text()["indexer_budget"].as_u64()?).ok()
}

// Each image forces narrow submissions. Keep the ordinary batch planner
// unless at least two text tokens per image token can amortize them.
// Count only the part of each image in this uncached chunk.
fn q8_text_heavy(mm: &PromptMultimodal, start: usize, end: usize) -> bool {
    mm.spans.iter().try_fold((end - start) / 3, |remaining, image| {
        let overlap = image.end().min(end).saturating_sub(image.start.max(start));
        remaining.checked_sub(overlap)
    }).is_some()
}

// Pair complete eight-row text tiles. After a prefix hit the starting
// position need not be aligned. Preserve the original short tile wherever
// pairing would cross a dense-kernel or sparse-attention boundary.
fn q8_prefill_tile(pos: usize, left: usize, budget: usize, mm: Option<&PromptMultimodal>) -> usize {
    let short = Qwen4::BATCH_TOKENS.min(left);
    let wide = Qwen4::BATCH_ROWS;
    if left < wide { return short; }
    let end = pos + wide;
    if [512, 2048, budget].iter().any(|&edge| pos < edge && edge < end)
        || mm.is_some_and(|prompt| prompt.spans.iter().any(|s| pos < s.end() && s.start < end))
    {
        return short;
    }
    wide
}

pub(crate) enum PromptSnapshot {
    DeepSeek(DeepSeekPromptSnap),
    Inkling2(Inkling2PromptSnap),
    Mistral5(Mistral5PromptSnap),
    MuseGlimmer(MuseGlimmerPromptSnap),
    Qwen4(Qwen4PromptSnap),
    Qwen35(Qwen35PromptSnap),
}

/// Architecture tags stored in persistent `IRXKV001` snapshot headers.
pub(crate) mod state_kind {
    pub(crate) const DEEPSEEK: u32 = 1;
    pub(crate) const MUSE_GLIMMER: u32 = 3;
    pub(crate) const INKLING2: u32 = 4;
    pub(crate) const QWEN4: u32 = 5;
    pub(crate) const QWEN35: u32 = 6;
    pub(crate) const MISTRAL5: u32 = 7;
}

/// Complete, self-contained decoder state at `pos` for the persistent SSD
/// prefix cache: model CPU metadata plus CPU-visible copies of every GPU state
/// buffer (KV, scales, recurrent/conv, rings, compressor/indexer, MTP/DSpark),
/// i.e. the same buffer set `clone_live` transfers. Unlike [`PromptSnapshot`]
/// (a rewind delta over a live decoder) it can rebuild a fresh decoder.
pub(crate) struct StateExport {
    pub(crate) kind: u32,
    pub(crate) pos: usize,
    pub(crate) meta: Vec<u8>,
    pub(crate) bufs: crate::linear::SharedBuffers,
}

impl PromptSnapshot {
    pub(crate) fn pos(&self) -> usize {
        match self {
            Self::DeepSeek(s) => s.pos,
            Self::Inkling2(s) => s.pos,
            Self::Mistral5(s) => s.pos,
            Self::MuseGlimmer(s) => s.pos,
            Self::Qwen4(s) => s.pos,
            Self::Qwen35(s) => s.pos,
        }
    }
}

/// Deterministic greedy selection, with the lowest token ID winning ties.
pub fn greedy_token(logits: &[f32]) -> Result<u32, String> {
    if logits.is_empty() || logits.len() > u32::MAX as usize {
        return Err("invalid vocabulary size".into());
    }
    // Independent maxima let the compiler vectorize the scan. Any invalid
    // logit becomes +infinity so it always survives the reduction.
    const LANES: usize = 16;
    let score = |v: f32| if v.is_finite() { v } else { f32::INFINITY };
    let chunks = logits.chunks_exact(LANES);
    let tail = chunks.remainder();
    let mut peaks = [f32::MIN; LANES];
    for chunk in chunks.clone() {
        for i in 0..LANES {
            peaks[i] = peaks[i].max(score(chunk[i]));
        }
    }
    let best = peaks.into_iter().chain(tail.iter().copied().map(score)).fold(f32::MIN, f32::max);
    if !best.is_finite() { return Err("non-finite logit".into()); }

    // Search in token order, comparing a whole chunk at once before resolving ties.
    let first = chunks.clone().position(|chunk| {
        chunk.iter().fold(false, |found, &v| found | (v == best))
    }).unwrap_or(chunks.len());
    let start = first * LANES;
    let offset = logits[start..].iter().position(|&v| v == best).expect("finite maximum exists");
    Ok((start + offset) as u32)
}

/// Follow the target's choices from the root of a draft tree. Returns the accepted
/// node indices (root included) and the emitted tokens, one per accepted node.
fn walk_tree(
    tokens: &[u32],
    parents: &[i8],
    mut target: impl FnMut(usize) -> Result<u32, String>,
) -> Result<(Vec<u32>, Vec<u32>), String> {
    let mut path = vec![0u32];
    let mut emitted = Vec::with_capacity(tokens.len());
    let mut cur = 0usize;
    loop {
        let pred = target(cur)?;
        emitted.push(pred);
        let Some(child) = (cur + 1..tokens.len()).find(|&j| parents[j] as usize == cur && tokens[j] == pred) else {
            return Ok((path, emitted));
        };
        path.push(child as u32);
        cur = child;
    }
}

enum State {
    DeepSeek(DeepSeek),
    Inkling2(Inkling2),
    MuseGlimmer(MuseGlimmer),
    Qwen35(Qwen35),
    Qwen4(Qwen4),
    Mistral5(Mistral5),
}

/// A single text sequence. The checkpoint may be reused with a new decoder
/// to start an independent conversation or to recover after a GPU failure.
pub struct Decoder<'a> {
    checkpoint: &'a Checkpoint,
    state: State,
    vocab: usize,
    position: Option<usize>,
    limit: usize,
    multimodal: Option<Arc<PromptMultimodal>>,
}

impl Checkpoint {
    pub fn decoder(&self) -> Result<Decoder<'_>, String> {
        self.decoder_with_max_model_len(None)
    }

    /// Create a decoder with an optional explicit context length cap (`max_model_len`),
    /// bounded above by the checkpoint's `max_position_embeddings`.
    pub fn decoder_with_max_model_len(&self, max_model_len: Option<usize>) -> Result<Decoder<'_>, String> {
        let cfg = self.text();
        let kind = cfg["model_type"].as_str().ok_or("missing text model_type")?;
        let model_max = match cfg.get("max_position_embeddings") {
            Some(value) => value.as_u64().filter(|&n| n > 0)
                .ok_or("invalid max_position_embeddings")? as usize,
            None => usize::MAX,
        };
        if let Some(req) = max_model_len {
            if req == 0 || req > model_max {
                return Err(format!("max_model_len {req} must be between 1 and {model_max}"));
            }
        }
        let vocab = cfg["vocab_size"].as_u64().filter(|n| (1..=4_194_304).contains(n))
            .ok_or("invalid vocab_size")? as usize;
        if self.lora().is_some()
            && !matches!(kind, "inkling2" | "inkling2_text" | "inkling2_loop" | "inkling2_loop_text")
        {
            return Err(format!(
                "runtime LoRA is currently supported for OpsTape models (inkling2*); unsupported model_type: {kind}"
            ));
        }
        let mut state = match kind {
            "qwen3_5_text" | "qwen3_5_moe_text" | "qwen3_5" | "qwen3_5_moe" | "qwen3_next" => {
                State::Qwen35(Qwen35::new(self)?)
            }
            "qwen4_moe_text" => State::Qwen4(Qwen4::new(self)?),
            "mistral_large5" => State::Mistral5(Mistral5::new(self)?),
            "inkling2" | "inkling2_text" | "inkling2_loop" | "inkling2_loop_text" => {
                State::Inkling2(Inkling2::new(self)?)
            }
            "muse_glimmer" | "muse_glimmer_text" => State::MuseGlimmer(MuseGlimmer::new(self)?),
            "deepseek_v41"
            | "deepseek_v41_text"
            | "deepseek_v3"
            | "deepseek_v3_text"
            | "deepseek_v32"
            | "deepseek_v4"
            | "deepseek_v2" => State::DeepSeek(DeepSeek::new(self, max_model_len)?),
            _ => return Err(format!("unsupported text model_type: {kind}")),
        };
        let vocab = match &state {
            State::DeepSeek(s) => s.vocab_size(),
            State::Inkling2(s) => s.vocab_size(),
            State::MuseGlimmer(s) => s.vocab_size(),
            _ => vocab,
        };
        let limit = match &mut state {
            State::DeepSeek(s) => model_max.min(s.context_limit()),
            State::Inkling2(s) => {
                if let Some(req) = max_model_len {
                    s.set_context_limit(req);
                    s.context_limit()
                } else {
                    model_max.min(s.context_limit())
                }
            }
            State::MuseGlimmer(s) => {
                if let Some(req) = max_model_len {
                    s.set_context_limit(req);
                    s.context_limit()
                } else {
                    model_max.min(s.context_limit())
                }
            }
            State::Qwen35(_) => max_model_len.unwrap_or(model_max),
            State::Qwen4(s) => {
                if let Some(req) = max_model_len {
                    s.set_context_limit(req);
                    req
                } else {
                    model_max.min(s.context_limit())
                }
            }
            State::Mistral5(s) => {
                let cap = model_max.min(s.context_limit());
                if let Some(req) = max_model_len {
                    if req > cap {
                        return Err(format!("max_model_len {req} exceeds Mistral5 context limit {cap}"));
                    }
                    req
                } else {
                    cap
                }
            }
        };
        Ok(Decoder { checkpoint: self, state, vocab, position: Some(0), limit, multimodal: None })
    }
}

impl Decoder<'_> {
    pub fn vocab_size(&self) -> usize { self.vocab }

    /// Attach optional multimodal image features and 3D MRoPE positions for the upcoming prompt.
    pub fn set_multimodal(&mut self, mm: Option<Arc<PromptMultimodal>>) {
        self.multimodal = mm.filter(|m| !m.is_empty());
    }

    /// Effective input positions, including any tighter attention implementation limit.
    pub fn context_limit(&self) -> usize { self.limit }

    /// Number of processed tokens if this decoder's state is valid (`None` after a failure).
    pub fn position(&self) -> Option<usize> { self.position }

    /// Snapshot only the fixed-size recurrent/convolution states at the current position
    /// so PrefixCache can rewind to a prompt boundary if the next turn mutates or strips
    /// the assistant's previous generated output (e.g. reasoning or tool-call JSON).
    pub(crate) fn snapshot_prompt(&mut self) -> Option<PromptSnapshot> {
        let pos = self.position?;
        if pos == 0 {
            return None;
        }
        match &mut self.state {
            State::DeepSeek(s) => s.snapshot_prompt(self.checkpoint, pos).map(PromptSnapshot::DeepSeek),
            State::Inkling2(s) => s.snapshot_prompt(self.checkpoint, pos).map(PromptSnapshot::Inkling2),
            State::Mistral5(s) => s.snapshot_prompt(self.checkpoint, pos).map(PromptSnapshot::Mistral5),
            State::MuseGlimmer(s) => s.snapshot_prompt(self.checkpoint, pos).map(PromptSnapshot::MuseGlimmer),
            State::Qwen4(s) => s.snapshot_prompt(self.checkpoint, pos).map(PromptSnapshot::Qwen4),
            State::Qwen35(s) => s.snapshot_prompt(self.checkpoint, pos).map(PromptSnapshot::Qwen35),
        }
    }

    /// Capture the complete decoder state at the current position for SSD
    /// persistence (`None` if the engine is CPU-only, mid-speculation or unsupported).
    pub(crate) fn export_state(&mut self) -> Option<StateExport> {
        let pos = self.position?;
        if pos == 0 {
            return None;
        }
        let c = self.checkpoint;
        let (kind, (meta, bufs)) = match &mut self.state {
            State::DeepSeek(s) => (state_kind::DEEPSEEK, s.export_state(c, pos)?),
            State::Inkling2(s) => (state_kind::INKLING2, s.export_state(c, pos)?),
            State::Mistral5(s) => (state_kind::MISTRAL5, s.export_state(c, pos)?),
            State::MuseGlimmer(s) => (state_kind::MUSE_GLIMMER, s.export_state(c, pos)?),
            State::Qwen4(s) => (state_kind::QWEN4, s.export_state(c, pos)?),
            State::Qwen35(s) => (state_kind::QWEN35, s.export_state(c, pos)?),
        };
        Some(StateExport { kind, pos, meta, bufs })
    }

    /// Rebuild this decoder's state at `pos` from a persisted export. Must be
    /// called on a fresh decoder. On failure the decoder is marked invalid and
    /// must be discarded (its buffers may be partially overwritten).
    pub(crate) fn import_state(&mut self, kind: u32, pos: usize, meta: &[u8], bufs: &crate::linear::SharedBuffers) -> bool {
        if pos == 0 || pos > self.limit || self.position != Some(0) {
            return false;
        }
        let c = self.checkpoint;
        self.position = None;
        let ok = match (&mut self.state, kind) {
            (State::DeepSeek(s), state_kind::DEEPSEEK) => s.import_state(c, pos, meta, bufs),
            (State::Inkling2(s), state_kind::INKLING2) => s.import_state(c, pos, meta, bufs),
            (State::Mistral5(s), state_kind::MISTRAL5) => s.import_state(c, pos, meta, bufs),
            (State::MuseGlimmer(s), state_kind::MUSE_GLIMMER) => s.import_state(c, pos, meta, bufs),
            (State::Qwen4(s), state_kind::QWEN4) => s.import_state(c, pos, meta, bufs),
            (State::Qwen35(s), state_kind::QWEN35) => s.import_state(c, pos, meta, bufs),
            _ => false,
        };
        if ok {
            self.position = Some(pos);
        }
        ok
    }

    /// Synchronously persist this decoder's complete state for the processed
    /// `tokens` (which must equal its position) into `store`.
    pub fn persist_prefix(
        &mut self,
        store: &crate::kv_store::KvStore,
        tokens: &[u32],
        image_keys: &[crate::vision::ImageSpanKey],
    ) -> Result<(), String> {
        if self.position != Some(tokens.len()) {
            return Err("tokens must match the decoder position".into());
        }
        if image_keys
            .iter()
            .any(|k| k.start.checked_add(k.n_tokens).is_none_or(|end| end > tokens.len()))
        {
            return Err("image span extends outside persisted tokens".into());
        }
        let exp = self.export_state().ok_or("state export unsupported for this decoder")?;
        let before = store.stats().writes;
        if !store.submit(tokens.to_vec(), image_keys.to_vec(), exp.kind, exp.meta, Box::new(exp.bufs), false) {
            return Err("prefix-cache writer queue full".into());
        }
        store.flush();
        if store.stats().writes == before {
            return Err("prefix-cache write failed".into());
        }
        Ok(())
    }

    /// Restore the longest persisted strict prefix of `prompt` into this fresh
    /// decoder. Returns the number of restored positions; the caller then
    /// prefills `prompt[n..]`. On any failure the decoder must be discarded.
    pub fn restore_prefix(
        &mut self,
        store: &crate::kv_store::KvStore,
        prompt: &[u32],
        image_keys: &[crate::vision::ImageSpanKey],
    ) -> Result<usize, String> {
        let hit = store.lookup_bounded(prompt, image_keys, self.limit.min(prompt.len().saturating_sub(1)))
            .ok_or("no persisted prefix")?;
        self.restore_hit(store, &hit)
    }

    fn state_kind(&self) -> u32 {
        match &self.state {
            State::DeepSeek(_) => state_kind::DEEPSEEK,
            State::Inkling2(_) => state_kind::INKLING2,
            State::Mistral5(_) => state_kind::MISTRAL5,
            State::MuseGlimmer(_) => state_kind::MUSE_GLIMMER,
            State::Qwen4(_) => state_kind::QWEN4,
            State::Qwen35(_) => state_kind::QWEN35,
        }
    }

    pub(crate) fn restore_hit(&mut self, store: &crate::kv_store::KvStore, hit: &crate::kv_store::DiskHit) -> Result<usize, String> {
        if self.position != Some(0) {
            return Err("restore_prefix requires a fresh decoder".into());
        }
        let expected_kind = self.state_kind();
        let cap = store.cap_bytes();
        let limit = self.limit;
        let checkpoint = self.checkpoint;
        let (header, bufs) = store.load_kind(hit, expected_kind, limit, |h| {
            if h.kind != expected_kind
                || h.tokens.is_empty()
                || h.tokens.len() > limit
                || h.header_len.checked_add(h.payload_len).is_none_or(|n| n > cap)
            {
                return None;
            }
            let lens: Option<Vec<usize>> = h.buffer_lens.iter().map(|&l| usize::try_from(l).ok()).collect();
            let lens = lens?;
            if lens.is_empty() {
                return Some(crate::linear::SharedBuffers::empty());
            }
            let total = lens.iter().try_fold(0u64, |acc, &l| acc.checked_add(l as u64))?;
            if total > cap {
                return None;
            }
            checkpoint.gpu().ok()?.alloc_shared(&lens)
        })?;
        if !self.import_state(header.kind, header.tokens.len(), &header.meta, &bufs) {
            self.position = None;
            store.discard(hit);
            return Err("persisted prefix state is incompatible with this decoder".into());
        }
        store.record_restore(header.tokens.len());
        Ok(header.tokens.len())
    }

    /// Rewind this decoder to a previously captured prompt-boundary snapshot.
    pub(crate) fn restore_prompt_snapshot(&mut self, snap: &PromptSnapshot) -> bool {
        let ok = match (&mut self.state, snap) {
            (State::DeepSeek(s), PromptSnapshot::DeepSeek(ds)) => s.restore_prompt_snapshot(self.checkpoint, ds),
            (State::Inkling2(s), PromptSnapshot::Inkling2(is)) => s.restore_prompt_snapshot(self.checkpoint, is),
            (State::Mistral5(s), PromptSnapshot::Mistral5(ms)) => s.restore_prompt_snapshot(self.checkpoint, ms),
            (State::MuseGlimmer(s), PromptSnapshot::MuseGlimmer(ms)) => s.restore_prompt_snapshot(self.checkpoint, ms),
            (State::Qwen4(s), PromptSnapshot::Qwen4(qs)) => s.restore_prompt_snapshot(self.checkpoint, qs),
            (State::Qwen35(s), PromptSnapshot::Qwen35(qs)) => s.restore_prompt_snapshot(self.checkpoint, qs),
            _ => false,
        };
        if ok {
            self.position = Some(snap.pos());
        }
        ok
    }

    /// Deep-clone this live decoder's GPU state buffers into an independent decoder
    /// at the exact current position (single Metal blit). Returns `None` if unsupported.
    pub(crate) fn clone_live(&mut self) -> Option<Self> {
        let pos = self.position?;
        if pos == 0 {
            return None;
        }
        let cloned_state = match &mut self.state {
            State::DeepSeek(s) => State::DeepSeek(s.clone_live(self.checkpoint)?),
            State::Inkling2(s) => State::Inkling2(s.clone_live(self.checkpoint, pos)?),
            State::MuseGlimmer(s) => State::MuseGlimmer(s.clone_live(self.checkpoint, pos)?),
            State::Qwen4(s) => State::Qwen4(s.clone_live(self.checkpoint, pos)?),
            State::Mistral5(_) | State::Qwen35(_) => return None,
        };
        Some(Self {
            checkpoint: self.checkpoint,
            state: cloned_state,
            vocab: self.vocab,
            position: Some(pos),
            limit: self.limit,
            multimodal: None,
        })
    }

    /// Advance the recurrent, convolution and KV caches by one token. The result
    /// contains a finite logit for each vocabulary entry, before sampling.
    pub fn step(&mut self, token: u32) -> Result<Vec<f32>, String> {
        self.prefill(std::slice::from_ref(&token))
    }

    /// Append a nonempty prompt, projecting only its last state to vocabulary logits.
    pub fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<f32>, String> {
        if matches!(self.state, State::DeepSeek(_)) {
            let end = self.begin_chunk(tokens)?;
            let start = end - tokens.len();
            let State::DeepSeek(s) = &mut self.state else { unreachable!() };
            let (logits, _) = s.forward_tokens(self.checkpoint, tokens, start, true, false)?;
            return self.finish_projection(end, logits);
        }
        if matches!(self.state, State::Inkling2(_)) {
            let end = self.begin_chunk(tokens)?;
            let start = end - tokens.len();
            let State::Inkling2(s) = &mut self.state else { unreachable!() };
            let (logits, _) = s.forward_tokens(self.checkpoint, tokens, start, true)?;
            return self.finish_projection(end, logits);
        }
        if matches!(self.state, State::MuseGlimmer(_)) {
            let end = self.begin_chunk(tokens)?;
            let start = end - tokens.len();
            let State::MuseGlimmer(s) = &mut self.state else { unreachable!() };
            let (logits, _) = s.forward_tokens(self.checkpoint, tokens, start, true)?;
            return self.finish_projection(end, logits);
        }
        let (end, hidden) = self.forward_chunk(tokens)?;
        let logits = self.checkpoint.linear(self.head(), &hidden)?;
        self.finish_projection(end, logits)
    }

    /// Append a nonempty chunk and choose its next greedy token without
    /// materializing packed vocabulary logits on the host. Ties use the lowest ID.
    pub fn greedy(&mut self, tokens: &[u32]) -> Result<u32, String> {
        let (end, hidden, _, pre_tok) = self.forward_chunk_capturing(tokens, None, true)?;
        let token = match pre_tok {
            Some(tok) => tok,
            None => self.checkpoint.greedy_head(self.head(), self.vocab, &[&hidden])?
                .pop().ok_or("missing greedy head output")?,
        };
        self.finish_advance(end);
        Ok(token)
    }

    /// Process one pending input and up to fifteen proposed successors. Return
    /// the matching greedy prefix and one target correction or bonus token.
    /// The last returned token is not yet in the decoder. As with `greedy`,
    /// the caller handles EOS. Nonempty drafts require resident Qwen4 attention.
    /// If scratch memory is unavailable, process just the known input.
    pub fn verify_greedy(&mut self, input: u32, drafts: &[u32]) -> Result<Vec<u32>, String> {
        if drafts.is_empty() { return self.greedy(&[input]).map(|id| vec![id]); }
        if drafts.len() >= Qwen4::BATCH_ROWS { return Err("too many draft tokens".into()); }
        let tokens: Vec<_> = std::iter::once(input).chain(drafts.iter().copied()).collect();
        Self::verify_chunks(&mut [(self, &tokens)]).pop().ok_or("missing verification result")?.map(|(ids, _, _)| ids)
    }

    /// Process a topological speculative tree (`tokens[0]` = pending anchor,
    /// `parents[0] = -1`, `0 <= parents[i] < i` for `i >= 1`), returning the
    /// accepted greedy path plus one target correction or bonus token.
    pub fn verify_tree_greedy(&mut self, tokens: &[u32], parents: &[i8]) -> Result<Vec<u32>, String> {
        if tokens.len() == 1 {
            return self.greedy(tokens).map(|id| vec![id]);
        }
        self.verify_tree_capturing(tokens, parents, None, None).map(|(ids, _, _, _)| ids)
    }

    /// Process one known input and choose its successor.
    fn step_one(
        &mut self,
        token: u32,
        capture_layers: Option<&[usize]>,
        selector: Option<&mut TokenSelector>,
    ) -> Result<(u32, Vec<Vec<f32>>), String> {
        let mut selector = selector.filter(|s| s.needs_logits());
        let c = self.checkpoint;
        let (end, hidden, captured, pre_tok) = if selector.is_some() && matches!(self.state, State::Qwen4(_)) {
            Self::qwen4_chunks_capturing(c, &mut [(self, &[token])], capture_layers, &[false], usize::MAX,
                &mut [selector.as_deref_mut()]).pop().ok_or("missing Qwen4 row")??
        } else {
            self.forward_chunk_capturing(&[token], capture_layers, selector.is_none())?
        };
        let id = match (selector, pre_tok) {
            (_, Some(id)) => id,
            (Some(selector), None) => {
                let row = c.sample_head(self.head(), self.vocab, &[&hidden], selector.gpu_k())?
                    .pop().ok_or("missing head output")?;
                row.pick(Some(selector))?
            }
            (None, None) => c.greedy_head(self.head(), self.vocab, &[&hidden])?
                .pop().ok_or("missing greedy head output")?,
        };
        self.finish_advance(end);
        Ok((id, captured))
    }

    /// Whether ordinary chunks return the final hidden row, so rows can share one
    /// vocabulary projection. The other engines run their head internally.
    pub(crate) fn returns_hidden(&self) -> bool {
        !matches!(self.state, State::DeepSeek(_) | State::Inkling2(_) | State::MuseGlimmer(_))
    }

    /// Process a chunk and return its last vocabulary logits, for engines that run
    /// their head internally. The caller finishes with `finish_advance`.
    pub(crate) fn logits_capturing(
        &mut self,
        tokens: &[u32],
        capture_layers: Option<&[usize]>,
    ) -> Result<(usize, Vec<f32>, Vec<Vec<f32>>), String> {
        let end = self.begin_chunk(tokens)?;
        let start = end - tokens.len();
        let c = self.checkpoint;
        let (logits, captured) = match &mut self.state {
            State::DeepSeek(s) => (s.forward_tokens(c, tokens, start, true, false)?.0, Vec::new()),
            State::Inkling2(s) => {
                let (logits, _, captured) = s.forward_tokens_capturing(c, tokens, start, true, true, capture_layers)?;
                (logits, captured)
            }
            State::MuseGlimmer(s) => {
                let (logits, _, captured) = s.forward_tokens_capturing(c, tokens, start, true, false, capture_layers)?;
                (logits, captured)
            }
            _ => return Err("this engine returns hidden rows instead of logits".into()),
        };
        if logits.len() != self.vocab {
            return Err(format!("invalid logits at position {}", end - 1));
        }
        Ok((end, logits, captured))
    }

    pub(crate) fn verify_tree_capturing(
        &mut self,
        tokens: &[u32],
        parents: &[i8],
        capture_layers: Option<&[usize]>,
        selector: Option<&mut TokenSelector>,
    ) -> Result<(Vec<u32>, usize, usize, Vec<Vec<f32>>), String> {
        if tokens.len() != parents.len() || !(2..=Qwen4::BATCH_ROWS).contains(&tokens.len()) {
            return Err("invalid speculative tree window".into());
        }
        let c = self.checkpoint;
        let sampled = selector.as_ref().is_some_and(|s| s.needs_logits());
        if matches!(self.state, State::Inkling2(_)) {
            let end = self.begin_chunk(tokens)?;
            let start = end - tokens.len();
            let submitted = tokens.len() - 1;
            let State::Inkling2(s) = &mut self.state else { unreachable!() };
            let (ids, replayed, captured) =
                s.verify_tree_capturing(c, tokens, parents, start, capture_layers, selector)?;
            self.finish_advance(start + ids.len());
            return Ok((ids, submitted, replayed, captured));
        }
        if matches!(self.state, State::MuseGlimmer(_)) {
            let end = self.begin_chunk(tokens)?;
            let start = end - tokens.len();
            let submitted = tokens.len() - 1;
            let State::MuseGlimmer(s) = &mut self.state else { unreachable!() };
            let (ids, replayed, captured) =
                s.verify_tree_capturing(c, tokens, parents, start, capture_layers, selector)?;
            self.finish_advance(start + ids.len());
            return Ok((ids, submitted, replayed, captured));
        }
        let vocab = self.vocab;
        let head = self.head().to_owned();
        let end = self.check_chunk(tokens)?;
        let start = end - tokens.len();
        let tree = crate::linear::attention::TreeMeta::from_parents(parents)?;
        let snapshot = {
            let State::Qwen4(s) = &mut self.state else { return Err("tree verification requires Qwen4".into()) };
            let snap = s.save(c, start, tokens.len())?;
            if snap.is_some() { self.position = None; }
            snap
        };
        let Some(snapshot) = snapshot else {
            let (id, cap) = self.step_one(tokens[0], capture_layers, selector)?;
            return Ok((vec![id], 0, 0, cap));
        };
        if !snapshot.recorded {
            self.restore(start, snapshot);
            let (id, cap) = self.step_one(tokens[0], capture_layers, selector)?;
            return Ok((vec![id], 0, 0, cap));
        }
        let submitted = tokens.len() - 1;
        let out_res = {
            let State::Qwen4(s) = &mut self.state else { unreachable!() };
            let k = if sampled { selector.as_deref().and_then(TokenSelector::gpu_k) } else { Some(0) };
            s.forward_tree_capturing(c, tokens, &tree, start, capture_layers, Head::for_rows(&head, false, [k]))
        };
        let mut captured = Vec::new();
        // A bad suffix can trigger a retry of the known input. Commit the RNG
        // only if the speculative walk succeeds, never twice for that input.
        let mut trial = selector.as_deref().filter(|_| sampled).cloned();
        let walked = match out_res {
            Ok(Some(out)) => {
                captured = out.captured;
                let rows = match (out.head, trial.as_ref()) {
                    (Some(rows), _) => Ok(rows),
                    (None, Some(s)) => c.sample_head(&head, vocab, &out.hidden, s.gpu_k()),
                    (None, None) => {
                        let refs: Vec<&[f32]> = out.hidden.iter().map(Vec::as_slice).collect();
                        refs.chunks((4_194_304 / vocab).min(Qwen4::BATCH_ROWS))
                            .map(|tile| c.greedy_head(&head, vocab, tile))
                            .collect::<Result<Vec<_>, _>>()
                            .map(|tiles| tiles.into_iter().flatten().map(HeadRow::Greedy).collect())
                    }
                };
                rows.and_then(|rows| {
                    if rows.len() != tokens.len() { return Err("incomplete tree verification".into()); }
                    walk_tree(tokens, parents, |i| rows[i].pick(trial.as_mut()))
                })
            }
            Ok(None) => Err("tree verification unsupported on current state".into()),
            Err(e) => Err(e),
        };
        let (path, emitted) = match walked {
            Ok(walked) => walked,
            Err(_) => {
                self.restore(start, snapshot);
                let (id, cap) = self.step_one(tokens[0], capture_layers, selector)?;
                return Ok((vec![id], submitted, 1, cap));
            }
        };
        if let (Some(dst), Some(src)) = (selector, trial) { *dst = src; }
        let accepted_inputs: Vec<u32> = path.iter().map(|&i| tokens[i as usize]).collect();
        let path_captured = if capture_layers.is_some() && captured.len() == tokens.len() {
            path.iter().map(|&idx| std::mem::take(&mut captured[idx as usize])).collect()
        } else {
            Vec::new()
        };
        let State::Qwen4(state) = &mut self.state else { unreachable!() };
        state.accept_tree(c, snapshot, &accepted_inputs, &path)?;
        self.finish_advance(start + path.len());
        Ok((emitted, submitted, 0, path_captured))
    }

    pub(crate) fn can_verify(&mut self) -> bool {
        match &mut self.state {
            State::DeepSeek(s) => s.can_verify(),
            State::Inkling2(s) => s.can_verify(),
            State::MuseGlimmer(s) => s.can_verify(),
            State::Qwen4(s) => s.can_verify(),
            State::Mistral5(s) => s.can_verify(),
            _ => false,
        }
    }

    pub(crate) fn supports_tree_verify(&self) -> bool {
        matches!(self.state, State::Qwen4(_) | State::Inkling2(_) | State::MuseGlimmer(_))
    }

    pub fn has_builtin_mtp(&self) -> bool {
        match &self.state {
            State::DeepSeek(s) => s.has_mtp(),
            State::Inkling2(s) => s.has_mtp(),
            State::Mistral5(s) => s.has_mtp(),
            State::Qwen4(s) => s.has_mtp(),
            _ => false,
        }
    }

    pub fn enable_mtp(&mut self) -> Result<(), String> {
        match &mut self.state {
            State::DeepSeek(s) => { s.enable_mtp(); Ok(()) }
            State::Inkling2(s) => s.enable_mtp(self.checkpoint),
            State::Mistral5(s) => { s.enable_mtp(); Ok(()) }
            State::Qwen4(s) => { s.enable_mtp(); Ok(()) }
            _ => Ok(()),
        }
    }

    pub fn propose_mtp(&mut self, anchor_token: u32, max_drafts: usize) -> Result<Vec<u32>, String> {
        let head = self.head().to_owned();
        let vocab = self.vocab;
        match &mut self.state {
            State::DeepSeek(s) => s.propose_mtp(self.checkpoint, anchor_token, max_drafts),
            State::Inkling2(s) => s.propose_mtp(self.checkpoint, anchor_token, max_drafts),
            State::Mistral5(s) => s.propose_mtp(self.checkpoint, anchor_token, max_drafts),
            State::Qwen4(s) => s.propose_mtp(self.checkpoint, &head, vocab, anchor_token, max_drafts),
            _ => Ok(Vec::new()),
        }
    }

    pub(crate) fn propose_mtp_batch(
        rows: &mut [(&mut Self, u32, usize)],
    ) -> Vec<Result<Vec<u32>, String>> {
        let Some((first, _, _)) = rows.first() else { return Vec::new() };
        let c = first.checkpoint;
        if rows.len() == 1
            || !rows.iter().all(|(d, _, _)| std::ptr::eq(d.checkpoint, c) && matches!(d.state, State::Mistral5(_)))
        {
            return rows.iter_mut().map(|(d, a, cap)| d.propose_mtp(*a, *cap)).collect();
        }
        let mut m5_rows: Vec<(&mut crate::mistral5::Mistral5, u32, usize)> = rows
            .iter_mut()
            .map(|(d, a, cap)| {
                let State::Mistral5(s) = &mut d.state else { unreachable!() };
                (s, *a, *cap)
            })
            .collect();
        crate::mistral5::Mistral5::propose_mtp_batch(c, &mut m5_rows)
    }

    // All chunks in one call are verification windows from the same model.
    // Snapshot only mutable histories; weights and the expert cache stay shared.
    // Report submitted drafts and inputs actually replayed, not just rejected tokens.
    pub(crate) fn verify_chunks(rows: &mut [(&mut Self, &[u32])]) -> Vec<Result<(Vec<u32>, usize, usize), String>> {
        let mut greedy: Vec<Option<TokenSelector>> = rows.iter().map(|_| None).collect();
        Self::verify_chunks_capturing(rows, None, &mut greedy)
            .into_iter()
            .map(|r| r.map(|(ids, sub, rep, _)| (ids, sub, rep)))
            .collect()
    }

    pub(crate) fn verify_chunks_capturing(
        rows: &mut [(&mut Self, &[u32])],
        capture_layers: Option<&[usize]>,
        selectors: &mut [Option<TokenSelector>],
    ) -> Vec<Result<(Vec<u32>, usize, usize, Vec<Vec<f32>>), String>> {
        let Some((first, _)) = rows.first() else { return Vec::new() };
        let c = first.checkpoint;
        let sampled: Vec<bool> = selectors.iter().map(|s| s.as_ref().is_some_and(TokenSelector::needs_logits)).collect();
        if sampled.len() != rows.len() {
            return vec![Err("verification needs one selector per window".into()); rows.len()];
        }
        if matches!(first.state, State::DeepSeek(_)) {
            return rows.iter_mut().zip(selectors.iter_mut()).map(|((decoder, tokens), selector)| {
                if !std::ptr::eq(decoder.checkpoint, c) {
                    return Err("mixed verification checkpoints".into());
                }
                let end = decoder.begin_chunk(tokens)?;
                let start = end - tokens.len();
                let submitted = tokens.len() - 1;
                let State::DeepSeek(s) = &mut decoder.state else {
                    return Err("mixed verification model types".into());
                };
                let (ids, replayed) = s.verify(c, tokens, start, selector.as_mut())?;
                decoder.finish_advance(start + ids.len());
                Ok((ids, submitted, replayed, Vec::new()))
            }).collect();
        }
        if matches!(first.state, State::Inkling2(_)) {
            let all_ink = rows.len() >= 2
                && rows.iter().all(|(d, _)| {
                    std::ptr::eq(d.checkpoint, c) && matches!(d.state, State::Inkling2(_))
                });
            if all_ink {
                let mut out: Vec<Result<(Vec<u32>, usize, usize, Vec<Vec<f32>>), String>> =
                    Vec::with_capacity(rows.len());
                let mut offset = 0usize;
                while offset < rows.len() {
                    let mut end_idx = offset;
                    let mut sum = 0usize;
                    while end_idx < rows.len() {
                        let tlen = rows[end_idx].1.len();
                        if end_idx > offset && sum + tlen > crate::inkling2::MAX_BATCH_TOKENS {
                            break;
                        }
                        sum += tlen;
                        end_idx += 1;
                    }
                    let slice = &mut rows[offset..end_idx];
                    let slice_selectors = &mut selectors[offset..end_idx];
                    if slice.len() >= 2 && sum <= crate::inkling2::MAX_BATCH_TOKENS {
                        let mut starts = Vec::with_capacity(slice.len());
                        let mut submitted = Vec::with_capacity(slice.len());
                        for (decoder, tokens) in slice.iter_mut() {
                            match decoder.begin_chunk(tokens) {
                                Ok(end) => {
                                    starts.push(Ok(end - tokens.len()));
                                    submitted.push(tokens.len() - 1);
                                }
                                Err(e) => {
                                    starts.push(Err(e));
                                    submitted.push(0);
                                }
                            }
                        }
                        if starts.iter().all(Result::is_ok) {
                            let mut batch_rows: Vec<(&mut crate::inkling2::Inkling2, &[u32], usize)> =
                                Vec::with_capacity(slice.len());
                            for ((decoder, tokens), st) in slice.iter_mut().zip(&starts) {
                                let State::Inkling2(ink) = &mut decoder.state else { unreachable!() };
                                batch_rows.push((ink, *tokens, *st.as_ref().unwrap()));
                            }
                            match crate::inkling2::Inkling2::forward_batch_capturing(
                                c,
                                &mut batch_rows,
                                capture_layers,
                                true,
                                true,
                                slice_selectors,
                            ) {
                                Ok(Some((all_ids, mut all_caps))) => {
                                    for (i, (decoder, tokens)) in slice.iter_mut().enumerate() {
                                        let start = *starts[i].as_ref().unwrap();
                                        let target_ids = &all_ids[i];
                                        let accepted = target_ids
                                            .iter()
                                            .zip(&tokens[1..])
                                            .take_while(|(a, b)| a == b)
                                            .count();
                                        let keep = accepted + 1;
                                        let mut cap = std::mem::take(&mut all_caps[i]);
                                        if capture_layers.is_some() {
                                            cap.truncate(keep);
                                        }
                                        if keep < tokens.len() {
                                            let State::Inkling2(ink) = &mut decoder.state else { unreachable!() };
                                            ink.set_linear_conv_rollback(start, keep);
                                        }
                                        decoder.finish_advance(start + keep);
                                        out.push(Ok((target_ids[..keep].to_vec(), submitted[i], 0, cap)));
                                    }
                                    offset = end_idx;
                                    continue;
                                }
                                Ok(None) => {}
                                Err(e) => {
                                    for _ in 0..slice.len() {
                                        out.push(Err(e.clone()));
                                    }
                                    offset = end_idx;
                                    continue;
                                }
                            }
                        }
                        for (((decoder, tokens), st), selector) in slice.iter_mut().zip(starts).zip(slice_selectors.iter_mut()) {
                            let res = st.and_then(|start| {
                                let submitted = tokens.len() - 1;
                                let State::Inkling2(s) = &mut decoder.state else { unreachable!() };
                                let (ids, replayed, captured) =
                                    s.verify_capturing(c, tokens, start, capture_layers, selector.as_mut())?;
                                decoder.finish_advance(start + ids.len());
                                Ok((ids, submitted, replayed, captured))
                            });
                            out.push(res);
                        }
                    } else {
                        for ((decoder, tokens), selector) in slice.iter_mut().zip(slice_selectors.iter_mut()) {
                            let res = decoder.begin_chunk(tokens).and_then(|end| {
                                let start = end - tokens.len();
                                let submitted = tokens.len() - 1;
                                let State::Inkling2(s) = &mut decoder.state else { unreachable!() };
                                let (ids, replayed, captured) =
                                    s.verify_capturing(c, tokens, start, capture_layers, selector.as_mut())?;
                                decoder.finish_advance(start + ids.len());
                                Ok((ids, submitted, replayed, captured))
                            });
                            out.push(res);
                        }
                    }
                    offset = end_idx;
                }
                return out;
            }
            return rows.iter_mut().zip(selectors.iter_mut()).map(|((decoder, tokens), selector)| {
                if !std::ptr::eq(decoder.checkpoint, c) {
                    return Err("mixed verification checkpoints".into());
                }
                let end = decoder.begin_chunk(tokens)?;
                let start = end - tokens.len();
                let submitted = tokens.len() - 1;
                let State::Inkling2(s) = &mut decoder.state else {
                    return Err("mixed verification model types".into());
                };
                let (ids, replayed, captured) =
                    s.verify_capturing(c, tokens, start, capture_layers, selector.as_mut())?;
                decoder.finish_advance(start + ids.len());
                Ok((ids, submitted, replayed, captured))
            }).collect();
        }
        if matches!(first.state, State::MuseGlimmer(_)) {
            let all_mg = rows.len() >= 2
                && rows.iter().all(|(d, _)| {
                    std::ptr::eq(d.checkpoint, c) && matches!(d.state, State::MuseGlimmer(_))
                });
            if all_mg {
                let mut out: Vec<Result<(Vec<u32>, usize, usize, Vec<Vec<f32>>), String>> =
                    Vec::with_capacity(rows.len());
                let mut offset = 0usize;
                while offset < rows.len() {
                    let mut end_idx = offset;
                    let mut sum = 0usize;
                    while end_idx < rows.len() {
                        let tlen = rows[end_idx].1.len();
                        if end_idx > offset && sum + tlen > crate::muse_glimmer::MAX_BATCH_TOKENS {
                            break;
                        }
                        sum += tlen;
                        end_idx += 1;
                    }
                    let slice = &mut rows[offset..end_idx];
                    let slice_selectors = &mut selectors[offset..end_idx];
                    if slice.len() >= 2 && sum <= crate::muse_glimmer::MAX_BATCH_TOKENS {
                        let mut starts = Vec::with_capacity(slice.len());
                        let mut submitted = Vec::with_capacity(slice.len());
                        for (decoder, tokens) in slice.iter_mut() {
                            match decoder.begin_chunk(tokens) {
                                Ok(end) => {
                                    starts.push(Ok(end - tokens.len()));
                                    submitted.push(tokens.len() - 1);
                                }
                                Err(e) => {
                                    starts.push(Err(e));
                                    submitted.push(0);
                                }
                            }
                        }
                        if starts.iter().all(Result::is_ok) {
                            let mut batch_rows: Vec<(&mut MuseGlimmer, &[u32], usize)> =
                                Vec::with_capacity(slice.len());
                            for ((decoder, tokens), st) in slice.iter_mut().zip(&starts) {
                                let State::MuseGlimmer(mg) = &mut decoder.state else { unreachable!() };
                                batch_rows.push((mg, *tokens, *st.as_ref().unwrap()));
                            }
                            match MuseGlimmer::forward_batch_capturing(c, &mut batch_rows, capture_layers, true, slice_selectors) {
                                Ok((all_ids, mut all_caps)) => {
                                    for (i, (decoder, tokens)) in slice.iter_mut().enumerate() {
                                        let start = *starts[i].as_ref().unwrap();
                                        let target_ids = &all_ids[i];
                                        let accepted = target_ids
                                            .iter()
                                            .zip(&tokens[1..])
                                            .take_while(|(a, b)| a == b)
                                            .count();
                                        let keep = accepted + 1;
                                        let mut cap = std::mem::take(&mut all_caps[i]);
                                        if capture_layers.is_some() {
                                            cap.truncate(keep);
                                        }
                                        decoder.finish_advance(start + keep);
                                        out.push(Ok((target_ids[..keep].to_vec(), submitted[i], 0, cap)));
                                    }
                                    offset = end_idx;
                                    continue;
                                }
                                Err(e) => {
                                    for _ in 0..slice.len() {
                                        out.push(Err(e.clone()));
                                    }
                                    offset = end_idx;
                                    continue;
                                }
                            }
                        }
                        for (((decoder, tokens), st), selector) in slice.iter_mut().zip(starts).zip(slice_selectors.iter_mut()) {
                            let res = st.and_then(|start| {
                                let submitted = tokens.len() - 1;
                                let State::MuseGlimmer(s) = &mut decoder.state else { unreachable!() };
                                let (ids, replayed, captured) =
                                    s.verify_capturing(c, tokens, start, capture_layers, selector.as_mut())?;
                                decoder.finish_advance(start + ids.len());
                                Ok((ids, submitted, replayed, captured))
                            });
                            out.push(res);
                        }
                    } else {
                        for ((decoder, tokens), selector) in slice.iter_mut().zip(slice_selectors.iter_mut()) {
                            let res = decoder.begin_chunk(tokens).and_then(|end| {
                                let start = end - tokens.len();
                                let submitted = tokens.len() - 1;
                                let State::MuseGlimmer(s) = &mut decoder.state else { unreachable!() };
                                let (ids, replayed, captured) =
                                    s.verify_capturing(c, tokens, start, capture_layers, selector.as_mut())?;
                                decoder.finish_advance(start + ids.len());
                                Ok((ids, submitted, replayed, captured))
                            });
                            out.push(res);
                        }
                    }
                    offset = end_idx;
                }
                return out;
            }
            return rows.iter_mut().zip(selectors.iter_mut()).map(|((decoder, tokens), selector)| {
                if !std::ptr::eq(decoder.checkpoint, c) {
                    return Err("mixed verification checkpoints".into());
                }
                let end = decoder.begin_chunk(tokens)?;
                let start = end - tokens.len();
                let submitted = tokens.len() - 1;
                let State::MuseGlimmer(s) = &mut decoder.state else {
                    return Err("mixed verification model types".into());
                };
                let (ids, replayed, captured) =
                    s.verify_capturing(c, tokens, start, capture_layers, selector.as_mut())?;
                decoder.finish_advance(start + ids.len());
                Ok((ids, submitted, replayed, captured))
            }).collect();
        }
        if matches!(first.state, State::Mistral5(_)) {
            let vocab = first.vocab;
            if rows.len() == 1
                || !rows.iter().all(|(d, _)| std::ptr::eq(d.checkpoint, c) && matches!(d.state, State::Mistral5(_)))
            {
                return rows.iter_mut().zip(selectors.iter_mut()).map(|((decoder, tokens), selector)| {
                    if !std::ptr::eq(decoder.checkpoint, c) {
                        return Err("mixed verification checkpoints".into());
                    }
                    let end = decoder.begin_chunk(tokens)?;
                    let start = end - tokens.len();
                    let submitted = tokens.len() - 1;
                    let State::Mistral5(s) = &mut decoder.state else {
                        return Err("mixed verification model types".into());
                    };
                    let (ids, replayed) = s.verify_mtp(c, tokens, start, vocab, selector.as_mut())?;
                    decoder.finish_advance(start + ids.len());
                    Ok((ids, submitted, replayed, Vec::new()))
                }).collect();
            }
            let mut meta: Vec<Result<(usize, usize), String>> = rows
                .iter_mut()
                .map(|(decoder, tokens)| {
                    let end = decoder.begin_chunk(tokens)?;
                    Ok((end - tokens.len(), tokens.len() - 1))
                })
                .collect();
            let mut active: Vec<(&mut crate::mistral5::Mistral5, &[u32], usize, Option<&mut TokenSelector>)> =
                Vec::with_capacity(rows.len());
            let mut active_meta: Vec<(usize, usize, usize)> = Vec::with_capacity(rows.len());
            for (idx, (((decoder, tokens), m), selector)) in
                rows.iter_mut().zip(&meta).zip(selectors.iter_mut()).enumerate()
            {
                if let Ok((start, submitted)) = *m {
                    let State::Mistral5(s) = &mut decoder.state else { unreachable!() };
                    active.push((s, *tokens, start, selector.as_mut()));
                    active_meta.push((idx, start, submitted));
                }
            }
            let batch_out = crate::mistral5::Mistral5::verify_mtp_batch(c, &mut active, vocab);
            drop(active);
            let mut results: Vec<Result<(Vec<u32>, usize, usize, Vec<Vec<f32>>), String>> = meta
                .drain(..)
                .map(|m| match m {
                    Ok(_) => Err("missing Mistral 5 batched verification output".into()),
                    Err(e) => Err(e),
                })
                .collect();
            for ((idx, start, submitted), res) in active_meta.into_iter().zip(batch_out) {
                let (decoder, _) = &mut rows[idx];
                match res {
                    Ok((ids, replayed)) => {
                        decoder.finish_advance(start + ids.len());
                        results[idx] = Ok((ids, submitted, replayed, Vec::new()));
                    }
                    Err(e) => results[idx] = Err(e),
                }
            }
            return results;
        }
        let vocab = first.vocab;
        let head = first.head().to_owned();
        if rows.len() > 8 || rows.iter().any(|(_, x)| x.len() > Qwen4::BATCH_ROWS)
            || rows.iter().map(|(_, x)| x.len()).sum::<usize>() > Qwen4::BATCH_ROWS {
            return vec![Err("verification tile exceeds capacity".into()); rows.len()];
        }
        let saved: Vec<Result<_, String>> = rows.iter_mut().map(|(decoder, tokens)| {
            if !std::ptr::eq(decoder.checkpoint, c) { return Err("mixed verification checkpoints".into()); }
            let end = decoder.check_chunk(tokens)?;
            let State::Qwen4(s) = &mut decoder.state else { return Err("verification requires Qwen4".into()) };
            let snapshot = s.save(c, end - tokens.len(), tokens.len())?;
            if snapshot.is_some() { decoder.position = None; }
            Ok((end, snapshot))
        }).collect();
        let mut active: Vec<_> = rows.iter_mut().zip(&saved).filter_map(|((d, x), saved)| {
            let (end, Some(_)) = saved.as_ref().ok()? else { return None };
            let State::Qwen4(s) = &mut d.state else { unreachable!() };
            Some((s, *x, end - x.len(), d.multimodal.as_deref()))
        }).collect();
        let reductions: Vec<_> = saved.iter().zip(&sampled).zip(selectors.iter())
            .filter(|((saved, _), _)| matches!(saved, Ok((_, Some(_)))))
            .map(|((_, &sampled), s)| if sampled { s.as_ref().and_then(TokenSelector::gpu_k) } else { Some(0) }).collect();
        let plan = Head::for_rows(&head, false, reductions.iter().copied());
        let hidden = Qwen4::forward_batch_capturing(c, &mut active, capture_layers, plan, false);
        let inputs: Vec<_> = hidden.iter().zip(&reductions).filter_map(|(r, &k)| {
            let out = r.as_ref().ok()?;
            (k == Some(0) && out.head.is_none()).then_some(&out.hidden)
        }).flatten().map(Vec::as_slice).collect();
        let mut projected = Vec::new();
        for tile in inputs.chunks((4_194_304 / vocab).min(Qwen4::BATCH_ROWS)) {
            match c.greedy_head(&head, vocab, tile) {
                Ok(ids) => projected.extend(ids.into_iter().map(Ok)),
                Err(_) => projected.extend(tile.iter().map(|x| c.greedy_head(&head, vocab, &[*x]).map(|ids| ids[0]))),
            }
        }
        let mut projected = projected.as_slice();
        let mut hidden = hidden.into_iter();
        rows.iter_mut().zip(saved).zip(selectors).zip(sampled).map(|((((decoder, tokens), saved), selector), sampled)| {
            let (end, snapshot) = saved?;
            let Some(snapshot) = snapshot else {
                // Reservation failed before any history was changed. Do not
                // count proposals skipped here as rejections or replay work.
                let (id, cap) = decoder.step_one(tokens[0], capture_layers, selector.as_mut())?;
                return Ok((vec![id], 0, 0, cap));
            };
            let submitted = tokens.len() - 1;
            let result = hidden.next().expect("one mixer result per active window");
            let mut captured = Vec::new();
            let mut pre_mixer = Vec::new();
            let ids = result.and_then(|out| {
                captured = out.captured;
                pre_mixer = out.pre_mixer;
                if let Some(s) = selector.as_mut().filter(|_| sampled) {
                    let k = s.gpu_k();
                    let rows = match out.head.filter(|_| k.is_some()) {
                        Some(rows) => rows,
                        None => c.sample_head(&head, vocab, &out.hidden, k)?,
                    };
                    if rows.len() != tokens.len() { return Err("incomplete sampled verification".into()); }
                    let mut trial = s.clone();
                    let ids = trial.pick_window(&rows, tokens)?;
                    *s = trial;
                    return Ok(ids);
                }
                if let Some(rows) = out.head {
                    return rows.iter().map(|row| row.pick(None)).collect();
                }
                // Consume the entire window even if an early logit row failed.
                let (window, rest) = projected.split_at(out.hidden.len());
                projected = rest;
                window.iter().cloned().collect::<Result<Vec<_>, _>>()
            });
            let start = end - tokens.len();
            let mut ids = match ids {
                // A sampled window already stops at its first mismatch.
                Ok(ids) if ids.len() == tokens.len() || (sampled && !ids.is_empty()) => ids,
                _ => {
                    // A bad speculative suffix must not fail a valid pending
                    // input. Restore before retrying only that known input.
                    decoder.restore(start, snapshot);
                    let (id, cap) = decoder.step_one(tokens[0], capture_layers, selector.as_mut())?;
                    return Ok((vec![id], submitted, 1, cap));
                }
            };
            let accepted = ids.iter().zip(&tokens[1..]).take_while(|(a, b)| a == b).count();
            ids.truncate(accepted + 1);
            let keep = ids.len();
            if capture_layers.is_some() {
                captured.truncate(keep);
            }
            if keep < tokens.len() && !snapshot.recorded {
                decoder.restore(start, snapshot);
                decoder.advance(&tokens[..keep])?;
                return Ok((ids, submitted, keep, captured));
            }
            let mm = decoder.multimodal.as_deref();
            let State::Qwen4(state) = &mut decoder.state else { unreachable!() };
            state.accept(c, snapshot, &tokens[..keep])?;
            state.observe_mtp(tokens, &pre_mixer, keep, start, mm);
            decoder.finish_advance(start + keep);
            Ok((ids, submitted, 0, captured))
        }).collect()
    }

    fn restore(&mut self, pos: usize, snapshot: crate::qwen4::Snapshot) {
        let State::Qwen4(state) = &mut self.state else { unreachable!() };
        state.restore(snapshot);
        self.position = Some(pos);
    }

    pub(crate) fn head(&self) -> &str {
        match &self.state {
            State::DeepSeek(s) => s.head_base(),
            State::Inkling2(_) => "language_model.lm_head",
            State::MuseGlimmer(s) => s.head_base(),
            State::Qwen35(s) => s.head.as_str(),
            State::Qwen4(s) => s.head,
            State::Mistral5(_) => "language_model.lm_head",
        }
    }

    // The trunk leaves the decoder invalid until its own head row validates.
    fn finish_projection(&mut self, end: usize, logits: Vec<f32>) -> Result<Vec<f32>, String> {
        if logits.len() != self.vocab || !crate::linear::all_finite(&logits) {
            return Err(format!("invalid logits at position {}", end - 1));
        }
        self.position = Some(end);
        Ok(logits)
    }

    /// Append an intermediate prompt chunk without computing vocabulary logits.
    pub fn advance(&mut self, tokens: &[u32]) -> Result<(), String> {
        if matches!(self.state, State::DeepSeek(_)) {
            let end = self.begin_chunk(tokens)?;
            let start = end - tokens.len();
            let State::DeepSeek(s) = &mut self.state else { unreachable!() };
            let _ = s.forward_tokens(self.checkpoint, tokens, start, false, false)?;
            self.finish_advance(end);
            return Ok(());
        }
        if matches!(self.state, State::Inkling2(_)) {
            let end = self.begin_chunk(tokens)?;
            let start = end - tokens.len();
            let State::Inkling2(s) = &mut self.state else { unreachable!() };
            s.advance_tokens(self.checkpoint, tokens, start)?;
            self.finish_advance(end);
            return Ok(());
        }
        if matches!(self.state, State::MuseGlimmer(_)) {
            let end = self.begin_chunk(tokens)?;
            let start = end - tokens.len();
            let State::MuseGlimmer(s) = &mut self.state else { unreachable!() };
            s.advance_tokens(self.checkpoint, tokens, start)?;
            self.finish_advance(end);
            return Ok(());
        }
        let (end, _) = self.forward_chunk(tokens)?;
        self.finish_advance(end);
        Ok(())
    }

    fn check_chunk(&self, tokens: &[u32]) -> Result<usize, String> {
        let pos = self.position.ok_or("decoder cache invalid after failed step; start a new decoder")?;
        if tokens.is_empty() {
            return Err("empty prompt".into());
        }
        if let Some(token) = tokens.iter().find(|&&id| id as usize >= self.vocab) {
            return Err(format!("token {token} outside vocabulary of size {}", self.vocab));
        }
        let end = pos.checked_add(tokens.len()).ok_or("context length overflow")?;
        match &self.state {
            State::DeepSeek(_) | State::Inkling2(_) | State::MuseGlimmer(_) | State::Qwen35(_) => (),
            State::Qwen4(s) => s.check_position(end - 1)?,
            State::Mistral5(s) => s.check_position(end - 1)?,
        }
        if end > self.limit {
            return Err(format!("context limit of {} reached", self.limit));
        }
        Ok(end)
    }

    fn begin_chunk(&mut self, tokens: &[u32]) -> Result<usize, String> {
        let end = self.check_chunk(tokens)?;
        // A projection error can leave different layers at different positions.
        // Only a completely successful call makes this decoder reusable.
        self.position = None;
        Ok(end)
    }

    fn forward_chunk(&mut self, tokens: &[u32]) -> Result<(usize, Vec<f32>), String> {
        let (end, hidden, _, _) = self.forward_chunk_capturing(tokens, None, false)?;
        Ok((end, hidden))
    }

    fn forward_chunk_capturing(&mut self, tokens: &[u32], capture_layers: Option<&[usize]>, emit_greedy: bool)
        -> Result<(usize, Vec<f32>, Vec<Vec<f32>>, Option<u32>), String>
    {
        if matches!(self.state, State::Qwen4(_)) {
            return Self::qwen4_chunks_capturing(
                self.checkpoint,
                &mut [(self, tokens)],
                capture_layers,
                &[emit_greedy],
                usize::MAX,
                &mut [],
            )
                .pop().ok_or("missing Qwen4 row")?;
        }
        if matches!(self.state, State::DeepSeek(_)) {
            let end = self.begin_chunk(tokens)?;
            let start = end - tokens.len();
            let State::DeepSeek(s) = &mut self.state else { unreachable!() };
            let (_, pre_tok) = s.forward_tokens(self.checkpoint, tokens, start, false, emit_greedy)?;
            return Ok((end, Vec::new(), Vec::new(), pre_tok));
        }
        if matches!(self.state, State::Inkling2(_)) {
            let end = self.begin_chunk(tokens)?;
            let start = end - tokens.len();
            let State::Inkling2(s) = &mut self.state else { unreachable!() };
            let (_, pre_tok, captured) = s.forward_tokens_capturing(
                self.checkpoint,
                tokens,
                start,
                false,
                emit_greedy,
                capture_layers,
            )?;
            return Ok((end, Vec::new(), captured, pre_tok));
        }
        if matches!(self.state, State::MuseGlimmer(_)) {
            let end = self.begin_chunk(tokens)?;
            let start = end - tokens.len();
            let State::MuseGlimmer(s) = &mut self.state else { unreachable!() };
            let (_, pre_tok, captured) = s.forward_tokens_capturing(
                self.checkpoint,
                tokens,
                start,
                false,
                emit_greedy,
                capture_layers,
            )?;
            return Ok((end, Vec::new(), captured, pre_tok));
        }
        if capture_layers.is_some() {
            return Err("DFlash2 target capture requires Qwen4, Inkling2, or MuseGlimmer".into());
        }
        let end = self.begin_chunk(tokens)?;
        let start = end - tokens.len();
        if let State::Mistral5(s) = &mut self.state {
            let (hidden, pre_tok) = s.forward_chunk(self.checkpoint, tokens, start, emit_greedy)?;
            return Ok((end, hidden, Vec::new(), pre_tok));
        }
        if let State::Qwen35(s) = &mut self.state {
            let (hidden, pre_tok) = s.forward_chunk(self.checkpoint, tokens, start, emit_greedy, self.multimodal.as_deref())?;
            return Ok((end, hidden, Vec::new(), pre_tok));
        }
        unreachable!()
    }

    /// Only decoders from the same checkpoint can share layer projections.
    pub(crate) fn forward_chunks_capturing(
        rows: &mut [(&mut Self, &[u32])],
        capture_layers: Option<&[usize]>,
        emits: &[bool],
        capture_history: usize,
        selectors: &mut [Option<&mut TokenSelector>],
    ) -> Vec<Result<(usize, Vec<f32>, Vec<Vec<f32>>, Option<u32>), String>>
    {
        let Some((first, _)) = rows.first() else { return Vec::new() };
        let checkpoint = first.checkpoint;
        if rows.len() > 1
            && capture_layers.is_none()
            && rows.iter().all(|(decoder, _)| {
                std::ptr::eq(decoder.checkpoint, checkpoint) && matches!(decoder.state, State::Mistral5(_))
            })
        {
            return Self::mistral5_chunks(checkpoint, rows, emits);
        }
        if rows.len() >= 2
            && rows.iter().all(|(d, _)| {
                std::ptr::eq(d.checkpoint, checkpoint) && matches!(d.state, State::Inkling2(_))
            })
        {
            let mut out = Vec::with_capacity(rows.len());
            let mut offset = 0usize;
            while offset < rows.len() {
                let mut end_idx = offset;
                let mut sum = 0usize;
                while end_idx < rows.len() {
                    let tlen = rows[end_idx].1.len();
                    if end_idx > offset && sum + tlen > crate::inkling2::MAX_BATCH_TOKENS {
                        break;
                    }
                    sum += tlen;
                    end_idx += 1;
                }
                let slice = &mut rows[offset..end_idx];
                let slice_emits = &emits[offset..end_idx];
                if slice.len() >= 2 && sum <= crate::inkling2::MAX_BATCH_TOKENS {
                    let mut ends = Vec::with_capacity(slice.len());
                    for (decoder, tokens) in slice.iter_mut() {
                        ends.push(decoder.begin_chunk(tokens));
                    }
                    if ends.iter().all(Result::is_ok) {
                        let any_emit = slice_emits.iter().any(|&e| e);
                        let mut batch_rows: Vec<(&mut crate::inkling2::Inkling2, &[u32], usize)> =
                            Vec::with_capacity(slice.len());
                        for ((decoder, tokens), end_r) in slice.iter_mut().zip(&ends) {
                            let end = *end_r.as_ref().unwrap();
                            let State::Inkling2(ink) = &mut decoder.state else { unreachable!() };
                            batch_rows.push((ink, *tokens, end - tokens.len()));
                        }
                        match crate::inkling2::Inkling2::forward_batch_capturing(
                            checkpoint,
                            &mut batch_rows,
                            capture_layers,
                            any_emit,
                            false,
                            &mut [],
                        ) {
                            Ok(Some((all_ids, mut all_caps))) => {
                                for (i, end_r) in ends.into_iter().enumerate() {
                                    let end = end_r.unwrap();
                                    let pre_tok = if slice_emits[i] {
                                        all_ids[i].last().copied()
                                    } else {
                                        None
                                    };
                                    out.push(Ok((end, Vec::new(), std::mem::take(&mut all_caps[i]), pre_tok)));
                                }
                                offset = end_idx;
                                continue;
                            }
                            Ok(None) => {}
                            Err(e) => {
                                for _ in 0..slice.len() {
                                    out.push(Err(e.clone()));
                                }
                                offset = end_idx;
                                continue;
                            }
                        }
                    }
                    for (((decoder, tokens), end_r), &emit) in slice.iter_mut().zip(ends).zip(slice_emits) {
                        let res = end_r.and_then(|end| {
                            let start = end - tokens.len();
                            let State::Inkling2(s) = &mut decoder.state else { unreachable!() };
                            let (_, pre_tok, captured) = s.forward_tokens_capturing(
                                checkpoint,
                                tokens,
                                start,
                                false,
                                emit,
                                capture_layers,
                            )?;
                            Ok((end, Vec::new(), captured, pre_tok))
                        });
                        out.push(res);
                    }
                } else {
                    for ((decoder, tokens), &emit) in slice.iter_mut().zip(slice_emits) {
                        out.push(decoder.forward_chunk_capturing(tokens, capture_layers, emit));
                    }
                }
                offset = end_idx;
            }
            return out;
        }
        if rows.len() >= 2
            && rows.iter().all(|(d, _)| {
                std::ptr::eq(d.checkpoint, checkpoint) && matches!(d.state, State::MuseGlimmer(_))
            })
        {
            let mut out = Vec::with_capacity(rows.len());
            let mut offset = 0usize;
            while offset < rows.len() {
                let mut end_idx = offset;
                let mut sum = 0usize;
                while end_idx < rows.len() {
                    let tlen = rows[end_idx].1.len();
                    if end_idx > offset && sum + tlen > crate::muse_glimmer::MAX_BATCH_TOKENS {
                        break;
                    }
                    sum += tlen;
                    end_idx += 1;
                }
                let slice = &mut rows[offset..end_idx];
                let slice_emits = &emits[offset..end_idx];
                if slice.len() >= 2 && sum <= crate::muse_glimmer::MAX_BATCH_TOKENS {
                    let mut ends = Vec::with_capacity(slice.len());
                    for (decoder, tokens) in slice.iter_mut() {
                        ends.push(decoder.begin_chunk(tokens));
                    }
                    if ends.iter().all(Result::is_ok) {
                        let any_emit = slice_emits.iter().any(|&e| e);
                        let mut batch_rows: Vec<(&mut MuseGlimmer, &[u32], usize)> =
                            Vec::with_capacity(slice.len());
                        for ((decoder, tokens), end_r) in slice.iter_mut().zip(&ends) {
                            let end = *end_r.as_ref().unwrap();
                            let State::MuseGlimmer(mg) = &mut decoder.state else { unreachable!() };
                            batch_rows.push((mg, *tokens, end - tokens.len()));
                        }
                        match MuseGlimmer::forward_batch_capturing(
                            checkpoint,
                            &mut batch_rows,
                            capture_layers,
                            any_emit,
                            &mut [],
                        ) {
                            Ok((all_ids, mut all_caps)) => {
                                for (i, end_r) in ends.into_iter().enumerate() {
                                    let end = end_r.unwrap();
                                    let pre_tok = if slice_emits[i] {
                                        all_ids[i].last().copied()
                                    } else {
                                        None
                                    };
                                    out.push(Ok((end, Vec::new(), std::mem::take(&mut all_caps[i]), pre_tok)));
                                }
                                offset = end_idx;
                                continue;
                            }
                            Err(e) => {
                                for _ in 0..slice.len() {
                                    out.push(Err(e.clone()));
                                }
                                offset = end_idx;
                                continue;
                            }
                        }
                    }
                    for (((decoder, tokens), end_r), &emit) in slice.iter_mut().zip(ends).zip(slice_emits) {
                        let res = end_r.and_then(|end| {
                            let start = end - tokens.len();
                            let State::MuseGlimmer(s) = &mut decoder.state else { unreachable!() };
                            let (_, pre_tok, captured) = s.forward_tokens_capturing(
                                checkpoint,
                                tokens,
                                start,
                                false,
                                emit,
                                capture_layers,
                            )?;
                            Ok((end, Vec::new(), captured, pre_tok))
                        });
                        out.push(res);
                    }
                } else {
                    for ((decoder, tokens), &emit) in slice.iter_mut().zip(slice_emits) {
                        out.push(decoder.forward_chunk_capturing(tokens, capture_layers, emit));
                    }
                }
                offset = end_idx;
            }
            return out;
        }
        if rows.len() >= 2
            && capture_layers.is_none()
            && rows.iter().all(|(decoder, _)| {
                std::ptr::eq(decoder.checkpoint, checkpoint) && matches!(decoder.state, State::Qwen35(_))
            })
        {
            return Self::qwen35_chunks(checkpoint, rows, emits);
        }
        if !rows.iter().all(|(decoder, _)| {
            std::ptr::eq(decoder.checkpoint, checkpoint) && matches!(decoder.state, State::Qwen4(_))
        }) {
            return rows.iter_mut().zip(emits).map(|((decoder, tokens), &emit)| {
                decoder.forward_chunk_capturing(tokens, capture_layers, emit)
            }).collect();
        }
        Self::qwen4_chunks_capturing(checkpoint, rows, capture_layers, emits, capture_history, selectors)
    }

    fn mistral5_chunks(
        checkpoint: &Checkpoint,
        rows: &mut [(&mut Self, &[u32])],
        emits: &[bool],
    ) -> Vec<Result<(usize, Vec<f32>, Vec<Vec<f32>>, Option<u32>), String>> {
        let meta: Vec<Result<(usize, usize), String>> = rows
            .iter_mut()
            .map(|(decoder, tokens)| {
                let end = decoder.begin_chunk(tokens)?;
                Ok((end - tokens.len(), end))
            })
            .collect();
        let mut active: Vec<(&mut crate::mistral5::Mistral5, &[u32], usize, bool)> =
            Vec::with_capacity(rows.len());
        let mut active_meta: Vec<(usize, usize)> = Vec::with_capacity(rows.len());
        for (idx, (((decoder, tokens), m), &emit)) in rows.iter_mut().zip(&meta).zip(emits).enumerate() {
            if let Ok((start, end)) = *m {
                let State::Mistral5(s) = &mut decoder.state else { unreachable!() };
                active.push((s, *tokens, start, emit));
                active_meta.push((idx, end));
            }
        }
        let batch_out = crate::mistral5::Mistral5::forward_chunks_batch(checkpoint, &mut active);
        drop(active);
        let mut results: Vec<Result<(usize, Vec<f32>, Vec<Vec<f32>>, Option<u32>), String>> = meta
            .into_iter()
            .map(|m| match m {
                Ok(_) => Err("missing Mistral 5 batched chunk output".into()),
                Err(e) => Err(e),
            })
            .collect();
        for ((idx, end), res) in active_meta.into_iter().zip(batch_out) {
            results[idx] = res.map(|(hidden, tok)| (end, hidden, Vec::new(), tok));
        }
        results
    }

    fn qwen35_chunks(
        checkpoint: &Checkpoint,
        rows: &mut [(&mut Self, &[u32])],
        emits: &[bool],
    ) -> Vec<Result<(usize, Vec<f32>, Vec<Vec<f32>>, Option<u32>), String>> {
        let meta: Vec<Result<(usize, usize), String>> = rows
            .iter_mut()
            .map(|(decoder, tokens)| {
                let end = decoder.begin_chunk(tokens)?;
                Ok((end - tokens.len(), end))
            })
            .collect();
        let mut active: Vec<(&mut crate::qwen35::Qwen35, &[u32], usize, bool, Option<&crate::vision::PromptMultimodal>)> =
            Vec::with_capacity(rows.len());
        let mut active_meta: Vec<(usize, usize)> = Vec::with_capacity(rows.len());
        for (idx, (((decoder, tokens), m), &emit)) in rows.iter_mut().zip(&meta).zip(emits).enumerate() {
            if let Ok((start, end)) = *m {
                let mm = decoder.multimodal.as_deref();
                let State::Qwen35(s) = &mut decoder.state else { unreachable!() };
                active.push((s, *tokens, start, emit, mm));
                active_meta.push((idx, end));
            }
        }
        let batch_out = crate::qwen35::Qwen35::forward_chunks_batch(checkpoint, &mut active);
        drop(active);
        let mut results: Vec<Result<(usize, Vec<f32>, Vec<Vec<f32>>, Option<u32>), String>> = meta
            .into_iter()
            .map(|m| match m {
                Ok(_) => Err("missing Qwen3.5 batched chunk output".into()),
                Err(e) => Err(e),
            })
            .collect();
        for ((idx, end), res) in active_meta.into_iter().zip(batch_out) {
            results[idx] = res.map(|(hidden, tok)| (end, hidden, Vec::new(), tok));
        }
        results
    }

    fn qwen4_chunks_capturing(
        checkpoint: &Checkpoint,
        rows: &mut [(&mut Self, &[u32])],
        capture_layers: Option<&[usize]>,
        emits: &[bool],
        capture_history: usize,
        selectors: &mut [Option<&mut TokenSelector>],
    ) -> Vec<Result<(usize, Vec<f32>, Vec<Vec<f32>>, Option<u32>), String>>
    {
        // Fast layer-major Metal 4.1 NAX prefill path for single long prompts (>= 64 tokens).
        if rows.len() == 1 {
            let (decoder, tokens) = &mut rows[0];
            let emit = emits[0];
            let begin = decoder.begin_chunk(tokens);
            let end = match begin {
                Ok(e) => e,
                Err(e) => return vec![Err(e)],
            };
            let start = end - tokens.len();
            let State::Qwen4(state) = &mut decoder.state else { unreachable!() };
            let mm = decoder.multimodal.as_deref();
            match state.try_prefill(checkpoint, tokens, start, capture_layers, capture_history, emit, mm) {
                Ok(Some(out)) => {
                    // Pad skipped_capture prefix with empty sentinels? No: Scheduler checks
                    // captured.len() vs advanced and calls skip_context(advanced - captured.len()).
                    let token = selectors.first_mut().and_then(Option::as_deref_mut)
                        .filter(|s| s.gpu_k().is_some()).map(|s| {
                            let row = checkpoint.sample_head(decoder.head(), decoder.vocab, &[&out.hidden], s.gpu_k())?
                                .pop().ok_or("missing prefill head output")?;
                            row.pick(Some(s))
                        }).transpose();
                    return vec![token.map(|id| (end, out.hidden, out.captured, id))];
                }
                Ok(None) => {
                    // Restore position before falling through to the standard routed_span path.
                    decoder.position = Some(start);
                }
                Err(e) => return vec![Err(e)],
            }
        }
        let head = rows[0].0.head().to_owned();
        let vocab = rows[0].0.vocab;
        let mut results: Vec<_> = rows.iter_mut().map(|(decoder, tokens)| {
            decoder.begin_chunk(tokens).map(|end| (end, Vec::new(), Vec::new(), None))
        }).collect();
        // Pack consecutive spans, never padding a short row or materializing
        // residuals for an entire prompt. Keep caller-owned token slices intact.
        let q8_budget = match (&*rows, results.as_slice()) {
            ([(decoder, tokens)], [Ok((end, ..))]) => q8_prefill_budget(checkpoint, tokens.len()).filter(|_| {
                decoder.multimodal.as_deref().is_none_or(|mm| q8_text_heavy(mm, *end - tokens.len(), *end))
            }),
            _ => None,
        };
        let mut pending: Vec<_> = rows.iter().map(|(_, tokens)| *tokens).collect();
        loop {
            let mut remaining = Qwen4::BATCH_ROWS;
            let mut active = Vec::new();
            let mut active_tokens: Vec<&[u32]> = Vec::new();
            let mut destinations = Vec::new();
            let row_cap = if rows.len() == 1 { Qwen4::BATCH_ROWS } else { Qwen4::BATCH_TOKENS };
            for (i, ((((decoder, _), tokens), result), &emit)) in rows.iter_mut().zip(&mut pending).zip(&mut results).zip(emits).enumerate() {
                let Ok((end, _, _, _)) = &*result else { continue };
                if tokens.is_empty() { continue; }
                let State::Qwen4(state) = &mut decoder.state else { unreachable!() };
                let pos = *end - tokens.len();
                let take = match q8_budget {
                    Some(budget) => q8_prefill_tile(pos, tokens.len(), budget, decoder.multimodal.as_deref()),
                    None => remaining.min(row_cap).min(tokens.len()),
                };
                let (span, rest) = tokens.split_at(take);
                let k = if !rest.is_empty() { None } else if emit { Some(0) } else {
                    selectors.get(i).and_then(Option::as_deref).and_then(TokenSelector::gpu_k)
                };
                active.push((state, span, pos, decoder.multimodal.as_deref()));
                active_tokens.push(span);
                destinations.push((i, k, result));
                *tokens = rest;
                remaining -= span.len();
                if remaining == 0 || active.len() == 8 { break; }
            }
            if active.is_empty() { break; }
            let plan = Head::for_rows(&head, true, destinations.iter().map(|&(_, k, _)| k));
            // Only a single prompt has a common cutoff for every active row.
            // The scheduler advances missing rows with Session::skip_context.
            let taps = if pending.len() == 1 {
                crate::dflash2::capture_suffix(capture_layers, pending[0].len(), capture_history)
            } else {
                capture_layers
            };
            let paired = q8_budget.is_some() && active[0].1.len() == Qwen4::BATCH_ROWS;
            let outputs = Qwen4::forward_batch_capturing(checkpoint, &mut active, taps, plan, paired);
            for (((state, _, span_start, mm), span), ((i, k, result), output)) in active.into_iter().zip(active_tokens).zip(destinations.into_iter().zip(outputs)) {
                match output {
                    Ok(mut out) => if let Ok((_, slot, cap_slot, tok_slot)) = result {
                        state.observe_mtp(span, &out.pre_mixer, span.len(), span_start, mm);
                        if let Some(k) = k {
                            let row = match out.head.and_then(|mut r| r.pop()) {
                                Some(row) => Ok(Some(row)),
                                None if k > 0 => checkpoint.sample_head(&head, vocab, &out.hidden[out.hidden.len().saturating_sub(1)..], Some(k))
                                    .map(|mut rows| rows.pop()),
                                None => Ok(None),
                            };
                            match row.and_then(|r| r.map(|r| r.pick(selectors.get_mut(i).and_then(Option::as_deref_mut))).transpose()) {
                                Ok(tok) => *tok_slot = tok,
                                Err(e) => { *result = Err(e); continue; }
                            }
                        }
                        if let Some(h) = out.hidden.pop() {
                            *slot = h;
                        } else if tok_slot.is_none() {
                            *result = Err("nonempty Qwen4 chunk".into());
                            continue;
                        }
                        cap_slot.extend(out.captured);
                    },
                    Err(error) => *result = Err(error),
                }
            }
        }
        results
    }

    pub(crate) fn finish_advance(&mut self, end: usize) {
        self.position = Some(end);
        if let Some(mm) = &self.multimodal {
            if end >= mm.mrope_positions.len() {
                self.multimodal = None;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{q8_prefill_tile, q8_text_heavy};
    use crate::vision::{ImageSpan, PromptMultimodal};

    #[test]
    fn q8_pairs_only_complete_tiles_in_one_attention_regime() {
        for budget in [1024, 2048, 4096] {
            for edge in [512, 2048, budget] {
                for start in edge - 32..=edge + 8 {
                    for len in [1, 7, 8, 9, 15, 16, 17, 63, 64, 129] {
                        let mut pos = start;
                        while pos < start + len {
                            let left = start + len - pos;
                            let take = q8_prefill_tile(pos, left, budget, None);
                            let crosses = pos < edge && pos + 16 > edge;
                            assert_eq!(take, if crosses || left < 16 { left.min(8) } else { 16 });
                            pos += take;
                        }
                        assert_eq!(pos, start + len);
                    }
                }
            }
        }
    }

    fn two_images() -> PromptMultimodal {
        let mut mm = PromptMultimodal::default();
        for start in [29, 83] {
            mm.spans.push(ImageSpan {
                start, grid_thw: [1, 8, 12], n_tokens: 24, out_hidden: 1,
                hash: 0, embeds: vec![0.; 24].into(),
            });
        }
        mm
    }

    #[test]
    fn q8_counts_only_the_uncached_part_of_each_image() {
        let mm = two_images();
        for start in 0..=112 {
            for n in [64, 71, 72, 73, 100, 143, 144, 145] {
                let images = (start..start + n)
                    .filter(|p| (29..53).contains(p) || (83..107).contains(p)).count();
                assert_eq!(q8_text_heavy(&mm, start, start + n), n - images >= 2 * images);
            }
        }
    }

    #[test]
    fn q8_wide_text_resumes_after_images_and_shifted_prefix_hits() {
        let mm = two_images();
        for pos in 0..128 {
            let overlaps = (pos..pos + 16).any(|p| (29..53).contains(&p) || (83..107).contains(&p));
            assert_eq!(q8_prefill_tile(pos, 64, 2048, Some(&mm)), if overlaps { 8 } else { 16 });
        }
    }
}
