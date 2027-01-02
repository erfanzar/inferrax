//! Synchronous execution of the upstream eSurge continuous scheduler.
//!
//! The core owns admission, token budgets, prompt chunking and committed token
//! histories. Model KV/recurrent state lives in one private `Decoder` per running
//! request, not in the core's page tables. One logical page covers a whole context
//! and one is reserved for every running slot: there is no memory-pressure
//! preemption, prefix sharing or cross-request speculation. Qwen4 rows
//! share layer projections; emitting rows also share vocabulary dispatches.
//! New requests can enter between any two ticks.

mod lookahead;

use crate::{Checkpoint, DFlash2, Decoder, GenerationControls, dflash2, kv_store::{KvStore, KvStoreConfig, KvStoreStats}, qwen4::Qwen4, sampling::TokenSelector, vision::{ImageSpanKey, PromptMultimodal}};
use sha2::{Digest, Sha256};
use std::collections::{HashMap, VecDeque};
use std::rc::Rc;
use std::sync::Arc;
use surgecore::{
    engine::{
        EngineConfig, EngineCore,
        plan::Plan,
        request::{FLAG_NO_PREFIX_HIT, FinishReason, Handle, NewRequest, Sampling},
        sched::{Policy, commit::Output},
    },
    kv::group::{Group, Kind},
};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Event {
    pub id: String,
    /// A sampled token, including EOS. Cancellation and errors have no token.
    pub token: Option<u32>,
    pub finished: bool,
    pub error: Option<String>,
}

struct Sequence<'a> {
    id: String,
    decoder: Option<Decoder<'a>>,
    dflash: Option<dflash2::Session>,
    pending_tree: Option<dflash2::DraftTree>,
    prefix_offset: usize,
    prompt_len: usize,
    computed: usize,
    prompt_tokens: Vec<u32>,
    fed_tokens: Vec<u32>,
    image_keys: Vec<ImageSpanKey>,
    multimodal: Option<Arc<PromptMultimodal>>,
    snapshots: Vec<Arc<crate::decoder::PromptSnapshot>>,
    pending_checkpoints: Vec<usize>,
    /// Semantic template checkpoints (e.g. end of system+tools) eligible for SSD persistence.
    disk_checkpoints: Vec<usize>,
    /// Last prompt position queued to the SSD prefix cache.
    disk_last: usize,
    resume_drafting: usize,
    mtp_acc_ewma: f32,
    /// `None` for plain greedy selection.
    selector: Option<TokenSelector>,
}

struct DeferredSubmit {
    id: String,
    tokens: Vec<u32>,
    max_new: usize,
    checkpoints: Vec<usize>,
    multimodal: Option<Arc<PromptMultimodal>>,
    controls: GenerationControls,
    wait_lcp: usize,
}

const MAX_DFLASH_CHECKPOINTS: usize = 8;

/// Saved DFlash2 context at a prefix checkpoint so RAM rewinds and in-process SSD
/// restores preserve the exact trailing draft context instead of calling `skip_context`.
enum DFlashCheckpoint {
    /// Cold prefill checkpoint where the GPU KV ring buffer is empty (`!has_ingested_kv()`).
    PendingOnly {
        fed: usize,
        valid_from: usize,
        pending: Vec<f32>,
    },
    /// Warm checkpoint where rows were already ingested into the GPU KV ring buffer.
    Full(Rc<dflash2::Session>),
}

fn dflash_prefix_key(
    prefix: &[u32],
    tail: &[u32],
    image_keys: &[ImageSpanKey],
    pos: usize,
) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update((pos as u64).to_le_bytes());
    let take_prefix = pos.min(prefix.len());
    for &t in &prefix[..take_prefix] {
        hasher.update(t.to_le_bytes());
    }
    let rem = pos.saturating_sub(take_prefix);
    for &t in &tail[..rem.min(tail.len())] {
        hasher.update(t.to_le_bytes());
    }
    hasher.update(b"|img|");
    for k in image_keys {
        if k.start + k.n_tokens <= pos {
            hasher.update((k.start as u64).to_le_bytes());
            hasher.update((k.n_tokens as u64).to_le_bytes());
            hasher.update(k.hash.to_le_bytes());
        }
    }
    hasher.finalize().into()
}

struct PrefixEntry<'a> {
    tokens: Vec<u32>,
    image_keys: Vec<ImageSpanKey>,
    decoder: Decoder<'a>,
    dflash: Option<dflash2::Session>,
    snapshots: Vec<Arc<crate::decoder::PromptSnapshot>>,
}

fn multimodal_lcp(
    tokens_a: &[u32],
    keys_a: &[ImageSpanKey],
    tokens_b: &[u32],
    keys_b: &[ImageSpanKey],
) -> usize {
    let mut lcp = tokens_a.iter().zip(tokens_b).take_while(|(a, b)| a == b).count();
    if keys_a.is_empty() && keys_b.is_empty() {
        return lcp;
    }
    let mut ia = keys_a.iter().filter(|k| k.start < lcp);
    let mut ib = keys_b.iter().filter(|k| k.start < lcp);
    loop {
        match (ia.next(), ib.next()) {
            (Some(a), Some(b)) => {
                if a != b {
                    lcp = lcp.min(a.start.min(b.start));
                    break;
                }
                if a.start + a.n_tokens > lcp {
                    lcp = a.start;
                    break;
                }
            }
            (Some(a), None) => {
                lcp = lcp.min(a.start);
                break;
            }
            (None, Some(b)) => {
                lcp = lcp.min(b.start);
                break;
            }
            (None, None) => break,
        }
    }
    lcp
}

/// Outcome of a prefix-cache lookup when submitting a request.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct CacheLookup {
    /// Prompt tokens served directly from a warm GPU prefix state (`0` on miss).
    pub cached_tokens: usize,
    /// On a miss with non-empty cache, the longest common prefix shared with any cached entry.
    pub miss_lcp: usize,
    /// On a miss with non-empty cache, the length of the cached entry achieving `miss_lcp`.
    pub miss_cached_len: usize,
    /// Of `cached_tokens`, how many were lazily restored from the persistent SSD prefix cache.
    pub disk_tokens: usize,
}

/// Statistics for optional warm-decoder prefix reuse across requests.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct PrefixCacheStats {
    pub capacity: usize,
    pub entries: usize,
    pub hits: usize,
    pub misses: usize,
    pub cached_tokens_read: usize,
    /// Persistent SSD tier (`None` when the disk cache is disabled).
    pub disk: Option<KvStoreStats>,
}

/// Defaults for persisting prompt states to the SSD prefix cache.
pub const DEFAULT_DISK_MIN_TOKENS: usize = 64;
/// Long prompts are also checkpointed to SSD every this many prefill tokens.
pub const DEFAULT_DISK_INTERVAL: usize = 4096;
/// An SSD prefix must beat the best RAM prefix by this many tokens to be preferred.
pub const DEFAULT_DISK_MIN_GAIN: usize = 256;

/// Work done by optional target-verified generation, summed across requests.
#[derive(Debug, Default, Clone, Copy)]
pub struct DraftStats {
    pub verified: usize,
    pub accepted: usize,
    /// Full model inputs repeated after a failure or a log-budget miss.
    /// A Delta-only state repair does not rerun the model.
    pub replayed: usize,
}

/// Configuration for constructing a [`Scheduler`] with explicit concurrency,
/// token budget, context length cap, speculation, and prefix cache capacity.
#[derive(Clone, Debug)]
pub struct SchedulerOptions {
    pub max_sequences: usize,
    pub token_budget: usize,
    pub lookahead: usize,
    pub max_model_len: Option<usize>,
    pub prefix_cache_entries: usize,
}

pub struct Scheduler<'a> {
    checkpoint: &'a Checkpoint,
    core: EngineCore,
    sequences: HashMap<Handle, Sequence<'a>>,
    ids: HashMap<String, Handle>,
    deferred: VecDeque<DeferredSubmit>,
    deferred_results: Vec<(String, Result<CacheLookup, String>)>,
    pending: Vec<Event>,
    stop_ids: Vec<i32>,
    vocab: u32,
    max_sequences: usize,
    max_model_len_override: Option<usize>,
    context_limit: usize,
    supports_clone_live: bool,
    digits: Option<[i32; 10]>,
    dflash: Option<&'a DFlash2>,
    builtin_mtp: bool,
    draft_stats: DraftStats,
    prefix_cache_cap: usize,
    prefix_cache: VecDeque<PrefixEntry<'a>>,
    dflash_checkpoints: VecDeque<([u8; 32], usize, DFlashCheckpoint)>,
    prefix_hits: usize,
    prefix_misses: usize,
    prefix_tokens_read: usize,
    kv_store: Option<Arc<KvStore>>,
    disk_min_tokens: usize,
    disk_interval: usize,
    disk_min_gain: usize,
    disk_last_export: u64,
    // All decoders use this checkpoint, hence the same vocabulary head.
    head: String,
    // A core/integration failure may leave a scheduled plan partially applied.
    // Never retry it against model state that has already advanced.
    failure: Option<String>,
}

impl<'a> Scheduler<'a> {
    /// `max_sequences` bounds running decoders, not the waiting queue. `token_budget`
    /// bounds scheduled input positions per tick (prompt, decode and drafts).
    /// Replaying a rejected prefix restores state and is additional work,
    /// reported separately in `draft_stats().replayed`.
    /// Selection is greedy, with the first vocabulary entry winning a tie, unless a
    /// request is submitted with its own [`GenerationControls`].
    ///
    /// The context limit bounds *processed* tokens, as for `Decoder`: its final
    /// logits may emit one additional token which is not fed back into the model.
    pub fn new(checkpoint: &'a Checkpoint, max_sequences: usize, token_budget: usize) -> Result<Self, String> {
        Self::with_lookahead(checkpoint, max_sequences, token_budget, 0)
    }

    /// Opt in to proposing up to fifteen continuations from each request's own
    /// history. All proposals consume scheduler budget and are verified by the
    /// full model. A tick may deliver multiple tokens per request in order.
    pub fn with_lookahead(checkpoint: &'a Checkpoint, max_sequences: usize, token_budget: usize,
                          lookahead: usize) -> Result<Self, String> {
        Self::build(checkpoint, None, max_sequences, token_budget, lookahead, None, 0)
    }

    /// Run target-verified speculative decoding powered by a trained DFlash2
    /// draft model. Each request owns an independent draft KV cache; the target
    /// model remains authoritative for every emitted token.
    pub fn with_dflash2(checkpoint: &'a Checkpoint, draft: &'a DFlash2, max_sequences: usize,
                        token_budget: usize, max_drafts: usize) -> Result<Self, String> {
        if max_drafts == 0 || max_drafts >= Qwen4::BATCH_ROWS {
            return Err(format!("DFlash2 max_drafts must be between 1 and {}", Qwen4::BATCH_ROWS - 1));
        }
        Self::build(checkpoint, Some(draft), max_sequences, token_budget, max_drafts, None, 0)
    }

    /// Build a scheduler with explicit concurrency, token budget, optional
    /// `max_model_len` override, optional DFlash2 draft model, and prefix cache capacity.
    pub fn with_options(checkpoint: &'a Checkpoint, dflash: Option<&'a DFlash2>, opts: SchedulerOptions) -> Result<Self, String> {
        if dflash.is_some() && (opts.lookahead == 0 || opts.lookahead >= Qwen4::BATCH_ROWS) {
            return Err(format!("DFlash2 max_drafts must be between 1 and {}", Qwen4::BATCH_ROWS - 1));
        }
        Self::build(
            checkpoint,
            dflash,
            opts.max_sequences,
            opts.token_budget,
            opts.lookahead,
            opts.max_model_len,
            opts.prefix_cache_entries,
        )
    }

    fn build(checkpoint: &'a Checkpoint, dflash: Option<&'a DFlash2>, max_sequences: usize,
             token_budget: usize, lookahead: usize, max_model_len: Option<usize>,
             prefix_cache_cap: usize) -> Result<Self, String> {
        if max_sequences == 0 || max_sequences >= i32::MAX as usize {
            return Err("max_sequences must be between 1 and i32::MAX - 1".into());
        }
        if token_budget == 0 || token_budget > i32::MAX as usize {
            return Err("token_budget must be between 1 and i32::MAX".into());
        }
        // Validate architecture/configuration now; allocate individual state only
        // when the core admits a request, never for the whole waiting queue.
        let mut decoder = checkpoint.decoder_with_max_model_len(max_model_len)?;
        if lookahead >= Qwen4::BATCH_ROWS || (lookahead != 0 && !decoder.can_verify()) {
            return Err("lookahead requires resident Qwen4, Mistral5, Inkling2, or MuseGlimmer attention and at most fifteen drafts".into());
        }
        let builtin_mtp = dflash.is_none() && lookahead > 0 && decoder.has_builtin_mtp();
        let model_type = checkpoint
            .text()
            .get("model_type")
            .and_then(|v| v.as_str())
            .unwrap_or("");
        let supports_clone_live = matches!(
            model_type,
            "inkling2" | "inkling2_text" | "inkling2_loop" | "inkling2_loop_text" | "muse_glimmer" | "muse_glimmer_text"
        ) || (model_type == "qwen4_moe_text" && decoder.can_verify());
        let vocab = decoder.vocab_size() as u32;
        let head = decoder.head().to_owned();
        let limit = (decoder.context_limit() as u64).min((i32::MAX - 1) as u64);
        let context_limit = limit as usize;
        drop(decoder);
        // Upstream plans store token positions in i32. A larger declared model
        // context remains usable up to that representable limit. `model_len` is
        // `context_limit + 1` because the final processed position may emit one
        // additional token without feeding it back into the model.
        let model_len = limit as i64 + 1;
        let core = EngineCore::new(&EngineConfig {
            max_rows: max_sequences,
            max_model_len: model_len,
            // Page zero is upstream's null sentinel. A single Full page per
            // decoder reserves its entire logical context before it can run.
            num_pages: max_sequences + 1,
            dp_size: 1,
            groups: vec![Group { kind: Kind::Full, page_size: model_len, type_index: 0 }],
            token_budget: token_budget as i64,
            long_prefill_threshold: 0,
            chunked_prefill: true,
            token_safety_margin: None,
            policy: Policy::Fcfs,
            prefix_caching: false,
            snapshot_slots: 0,
            async_scheduling: false,
            req_buckets: vec![max_sequences as i64],
            num_spec_tokens: lookahead.min(token_budget - 1) as i64,
            use_eagle: false,
            include_finished_set: false,
            dp_admission_hold: 0,
            decode_snapshots: false,
            snapshot_routing: false,
        }).map_err(|e| e.to_string())?;
        let stop_ids = checkpoint.eos_ids().iter().copied()
            .filter(|&token| token < vocab).map(|token| token as i32).collect();
        Ok(Self {
            checkpoint, core, sequences: HashMap::new(), ids: HashMap::new(),
            deferred: VecDeque::new(),
            deferred_results: Vec::new(),
            pending: Vec::new(), stop_ids, vocab, max_sequences,
            max_model_len_override: max_model_len, context_limit, supports_clone_live,
            digits: None, dflash, builtin_mtp, head,
            failure: None, draft_stats: DraftStats::default(),
            prefix_cache_cap, prefix_cache: VecDeque::new(),
            dflash_checkpoints: VecDeque::new(),
            prefix_hits: 0, prefix_misses: 0, prefix_tokens_read: 0,
            kv_store: None, disk_min_tokens: DEFAULT_DISK_MIN_TOKENS, disk_interval: DEFAULT_DISK_INTERVAL,
            disk_min_gain: DEFAULT_DISK_MIN_GAIN, disk_last_export: 0,
        })
    }

    /// Register additional EOS/stop token IDs (e.g. template control tokens such as
    /// `<|im_start|>`, `<|im_end|>`, or `<|content_model_end_sampling|>`) so generation
    /// and speculative drafting halt immediately on them.
    pub fn add_stop_ids(&mut self, ids: &[u32]) {
        for &token in ids {
            if token < self.vocab {
                let id = token as i32;
                if !self.stop_ids.contains(&id) {
                    self.stop_ids.push(id);
                }
            }
        }
    }

    /// Whether `id` is currently waiting in the cold-burst coalescing queue.
    pub fn is_deferred(&self, id: &str) -> bool {
        self.deferred.iter().any(|d| d.id == id)
    }

    /// Drain admission outcomes for previously deferred coalesced requests.
    pub fn take_deferred_results(&mut self) -> Vec<(String, Result<CacheLookup, String>)> {
        std::mem::take(&mut self.deferred_results)
    }

    pub fn draft_stats(&self) -> DraftStats { self.draft_stats }

    /// Effective maximum input positions allowed per sequence.
    pub fn max_model_len(&self) -> usize { self.context_limit }

    /// Maximum concurrently active sequences (concurrency).
    pub fn max_sequences(&self) -> usize { self.max_sequences }

    /// Enable bounded LRU reuse of finished GPU decoder states when a subsequent
    /// request's prompt extends a previously processed token sequence. Disabled
    /// (`0`) by default so isolated callers keep fresh decoders per request.
    pub fn set_prefix_cache_capacity(&mut self, max_entries: usize) {
        self.prefix_cache_cap = max_entries;
        while self.prefix_cache.len() > self.prefix_cache_cap {
            self.evict_ram_front();
        }
    }

    /// Drop all cached warm prefix decoders immediately (the SSD tier is kept).
    pub fn clear_prefix_cache(&mut self) {
        self.prefix_cache.clear();
        self.dflash_checkpoints.clear();
    }

    fn save_dflash_checkpoint(&mut self, key: [u8; 32], pos: usize, cp: DFlashCheckpoint) {
        if let Some(i) = self
            .dflash_checkpoints
            .iter()
            .position(|(k, p, _)| *k == key && *p == pos)
        {
            self.dflash_checkpoints.remove(i);
        }
        while self.dflash_checkpoints.len() >= MAX_DFLASH_CHECKPOINTS {
            self.dflash_checkpoints.pop_front();
        }
        self.dflash_checkpoints.push_back((key, pos, cp));
    }

    fn snapshot_dflash_session(df: &DFlash2, sess: &dflash2::Session) -> Option<DFlashCheckpoint> {
        if !sess.has_ingested_kv() {
            let (fed, valid_from, pending) = sess.snapshot_pending();
            Some(DFlashCheckpoint::PendingOnly { fed, valid_from, pending })
        } else {
            df.clone_session(sess).ok().map(|s| DFlashCheckpoint::Full(Rc::new(s)))
        }
    }

    fn snapshot_dflash_advanced(
        df: &DFlash2,
        base: Option<&dflash2::Session>,
        expected_pos: usize,
        delta: usize,
        captured: &[Vec<f32>],
    ) -> Option<DFlashCheckpoint> {
        let mut sess = match base {
            Some(src) if src.has_ingested_kv() => df.clone_session(src).ok()?,
            Some(src) => {
                let mut fresh = df.session().ok()?;
                let (fed, valid_from, pending) = src.snapshot_pending();
                fresh.restore_pending(fed, valid_from, pending);
                fresh
            }
            None => df.session().ok()?,
        };
        if captured.len() < delta {
            sess.skip_context(delta - captured.len());
        }
        if !captured.is_empty() {
            sess.push_context(captured).ok()?;
        }
        if sess.fed_and_pending() != expected_pos {
            return None;
        }
        Self::snapshot_dflash_session(df, &sess)
    }

    fn restore_dflash_at(
        &mut self,
        prefix_tokens: &[u32],
        image_keys: &[ImageSpanKey],
        full_prompt: &[u32],
    ) -> Option<dflash2::Session> {
        let df = self.dflash?;
        let pos = prefix_tokens.len();
        let key = dflash_prefix_key(prefix_tokens, &[], image_keys, pos);
        let hit_idx = self
            .dflash_checkpoints
            .iter()
            .position(|(k, p, _)| *k == key && *p == pos);
        let restored = if let Some(idx) = hit_idx {
            let entry = self.dflash_checkpoints.remove(idx)?;
            let sess = match &entry.2 {
                DFlashCheckpoint::PendingOnly { fed, valid_from, pending } => {
                    df.session().ok().map(|mut s| {
                        s.restore_pending(*fed, *valid_from, pending.clone());
                        s
                    })
                }
                DFlashCheckpoint::Full(src) => df.clone_session(src).ok(),
            };
            self.dflash_checkpoints.push_back(entry);
            sess.filter(|s| s.fed_and_pending() == pos)
        } else {
            None
        };
        let mut s = restored.or_else(|| {
            df.session().ok().map(|mut fresh| {
                fresh.skip_context(pos);
                fresh
            })
        })?;
        s.reset_seen_max_regular();
        s.observe_prompt(full_prompt);
        s.push_history(prefix_tokens);
        Some(s)
    }

    /// Delete every persisted SSD prefix state of this model. Returns `(files, bytes)`.
    pub fn clear_disk_cache(&mut self) -> (usize, u64) {
        self.disk_last_export = 0;
        self.kv_store.as_ref().map_or((0, 0), |s| s.clear())
    }

    /// Runtime flags that change exported decoder state (part of the SSD fingerprint).
    pub fn disk_fingerprint_flags(&self) -> String {
        format!("mtp={}", self.builtin_mtp)
    }

    /// Open (or create) the persistent SSD prefix cache for this checkpoint and
    /// runtime configuration and attach it. Returns the shared store handle.
    pub fn open_disk_cache(&mut self, mut cfg: KvStoreConfig) -> Result<Arc<KvStore>, String> {
        let fp = self.checkpoint.kv_fingerprint(self.context_limit, &self.disk_fingerprint_flags());
        if cfg.label.is_empty() {
            let mt = self.checkpoint.text()["model_type"].as_str().unwrap_or("model").to_owned();
            cfg.label = format!("{mt} kv={:?} ctx={}", self.checkpoint.kv_cache(), self.context_limit);
        }
        let store = Arc::new(KvStore::open(cfg, fp)?);
        self.kv_store = Some(Arc::clone(&store));
        Ok(store)
    }

    /// Attach (or detach) an already-open persistent SSD prefix cache.
    pub fn set_kv_store(&mut self, store: Option<Arc<KvStore>>) {
        self.kv_store = store;
    }

    pub fn kv_store(&self) -> Option<&Arc<KvStore>> { self.kv_store.as_ref() }

    /// Minimum prompt positions before a state is persisted to SSD (default 64).
    pub fn set_disk_min_tokens(&mut self, n: usize) { self.disk_min_tokens = n.max(1); }

    /// Long-prompt SSD checkpoint interval in prefill tokens (default 4096).
    pub fn set_disk_interval(&mut self, n: usize) { self.disk_interval = n.max(1); }

    /// Tokens an SSD prefix must beat the best RAM prefix by to be preferred (default 256).
    pub fn set_disk_min_gain(&mut self, n: usize) { self.disk_min_gain = n; }

    /// Block until every queued SSD snapshot has been written.
    pub fn flush_disk_cache(&self) {
        if let Some(s) = &self.kv_store {
            s.flush();
        }
    }

    pub fn prefix_cache_stats(&self) -> PrefixCacheStats {
        PrefixCacheStats {
            capacity: self.prefix_cache_cap,
            entries: self.prefix_cache.len(),
            hits: self.prefix_hits,
            misses: self.prefix_misses,
            cached_tokens_read: self.prefix_tokens_read,
            disk: self.kv_store.as_ref().map(|s| s.stats()),
        }
    }

    /// Persist `decoder`'s complete state for `tokens` to the SSD tier (async,
    /// never blocks on I/O). Returns `true` if the snapshot was queued.
    fn persist_to_disk(&mut self, decoder: &mut Decoder<'a>, tokens: &[u32], image_keys: &[ImageSpanKey], ephemeral: bool) -> bool {
        let Some(store) = self.kv_store.clone() else { return false };
        if tokens.len() < self.disk_min_tokens || decoder.position() != Some(tokens.len()) {
            return false;
        }
        let keys: Vec<ImageSpanKey> = image_keys.iter().copied().filter(|k| k.start + k.n_tokens <= tokens.len()).collect();
        if image_keys.iter().any(|k| k.start < tokens.len() && k.start + k.n_tokens > tokens.len()) {
            return false; // never persist a state that splits an image span
        }
        if store.contains(tokens, &keys) {
            return true;
        }
        // Skip the GPU copy entirely when the writer backlog could not take it.
        if !store.has_room(self.disk_last_export) {
            store.submit_skipped();
            return false;
        }
        let Some(exp) = decoder.export_state() else { return false };
        debug_assert_eq!(exp.pos, tokens.len());
        let export_bytes = exp.bufs.total_bytes() + exp.meta.len() as u64;
        let accepted = store.submit(tokens.to_vec(), keys, exp.kind, exp.meta, Box::new(exp.bufs), ephemeral);
        if accepted {
            self.disk_last_export = export_bytes;
        }
        accepted
    }

    /// Mid-chunk checkpoint positions worth persisting to SSD: semantic template
    /// boundaries, plus periodic progress points on very long prompts.
    fn disk_points(&self, seq: &Sequence<'a>, cps: &[usize]) -> Vec<usize> {
        if self.kv_store.is_none() {
            return Vec::new();
        }
        let mut last = seq.disk_last;
        let mut out = Vec::new();
        for &cp in cps {
            if cp < self.disk_min_tokens || cp >= seq.prompt_len {
                continue;
            }
            let periodic = seq.prompt_len >= 2 * self.disk_interval
                && cp - last.min(cp) >= self.disk_interval
                && seq.prompt_len - cp >= 1024;
            if seq.disk_checkpoints.contains(&cp) || periodic {
                out.push(cp);
                last = cp;
            }
        }
        out
    }

    /// Queue an already-captured export (non-blocking).
    fn submit_export(&mut self, tokens: &[u32], image_keys: &[ImageSpanKey], exp: crate::decoder::StateExport, ephemeral: bool) -> bool {
        let Some(store) = self.kv_store.clone() else { return false };
        let keys: Vec<ImageSpanKey> = image_keys.iter().copied().filter(|k| k.start + k.n_tokens <= tokens.len()).collect();
        if exp.pos != tokens.len() || image_keys.iter().any(|k| k.start < tokens.len() && k.start + k.n_tokens > tokens.len()) {
            return false;
        }
        if store.contains(tokens, &keys) {
            return true;
        }
        let export_bytes = exp.bufs.total_bytes() + exp.meta.len() as u64;
        let accepted = store.submit(tokens.to_vec(), keys, exp.kind, exp.meta, Box::new(exp.bufs), ephemeral);
        if accepted {
            self.disk_last_export = export_bytes;
        }
        accepted
    }

    /// Remove the least-recently-used RAM entry, spilling its state to SSD first.
    fn evict_ram_front(&mut self) {
        if let Some(mut e) = self.prefix_cache.pop_front() {
            if self.kv_store.is_some() && e.decoder.position() == Some(e.tokens.len()) {
                let tokens = std::mem::take(&mut e.tokens);
                let keys = std::mem::take(&mut e.image_keys);
                self.persist_to_disk(&mut e.decoder, &tokens, &keys, true);
            }
        }
    }

    /// Let prompt lookup continue variable-width counters when the tokenizer
    /// splits decimal digits. Retains only the ten IDs, never the tokenizer.
    /// Other vocabularies keep the ordinary token-based proposal rules.
    pub fn set_draft_tokenizer(&mut self, tokenizer: &tokenizers::Tokenizer) {
        self.digits = lookahead::digit_ids(tokenizer, self.vocab);
    }

    /// Queue a nonempty prompt and positive output limit. Rejected requests do not
    /// change the queue. An ID can be reused after its terminal event is delivered.
    pub fn submit(&mut self, id: &str, tokens: Vec<u32>, max_new: usize) -> Result<(), String> {
        self.submit_with_cache(id, tokens, max_new).map(|_| ())
    }

    /// Queue a request, reusing a cached warm GPU decoder if prefix caching is
    /// enabled and a cached entry matches a strict prefix of `tokens`. Returns
    /// the number of prompt tokens served from the warm GPU prefix cache (`0` on miss).
    pub fn submit_with_cache(&mut self, id: &str, tokens: Vec<u32>, max_new: usize) -> Result<usize, String> {
        self.submit_with_checkpoints(id, tokens, max_new, &[]).map(|r| r.cached_tokens)
    }

    /// Queue a request with semantic prefix checkpoint positions (e.g. end of system+tools
    /// and recent message boundaries) so future turns that mutate/strip images, reminders,
    /// reasoning, or tool calls rewind to the deepest matching snapshot instead of missing.
    pub fn submit_with_checkpoints(
        &mut self,
        id: &str,
        tokens: Vec<u32>,
        max_new: usize,
        checkpoints: &[usize],
    ) -> Result<CacheLookup, String> {
        self.submit_multimodal(id, tokens, max_new, checkpoints, None)
    }

    /// Queue a request with optional multimodal image embeddings and 3D MRoPE metadata.
    /// Prefix cache lookups compare both token IDs and image content hashes/spans so
    /// multi-turn image conversations hit cache cleanly while edited/swapped images roll back.
    pub fn submit_multimodal(
        &mut self,
        id: &str,
        tokens: Vec<u32>,
        max_new: usize,
        checkpoints: &[usize],
        multimodal: Option<Arc<PromptMultimodal>>,
    ) -> Result<CacheLookup, String> {
        self.submit_with_controls(id, tokens, max_new, checkpoints, multimodal, GenerationControls::default())
    }

    /// `submit_multimodal` with per-request sampling and tool-name restriction.
    pub fn submit_with_controls(
        &mut self,
        id: &str,
        tokens: Vec<u32>,
        max_new: usize,
        checkpoints: &[usize],
        multimodal: Option<Arc<PromptMultimodal>>,
        controls: GenerationControls,
    ) -> Result<CacheLookup, String> {
        controls.sampling.validate()?;
        let multimodal = multimodal.filter(|m| !m.is_empty());
        let new_image_keys: Vec<ImageSpanKey> = multimodal.as_ref().map_or_else(Vec::new, |m| m.keys());
        self.healthy()?;
        if self.ids.contains_key(id)
            || self.pending.iter().any(|e| e.id == id)
            || self.deferred.iter().any(|d| d.id == id)
        {
            return Err(format!("duplicate request id: {id}"));
        }
        if tokens.is_empty() {
            return Err("a prompt must hold at least one token".into());
        }
        if tokens.len() > self.context_limit {
            return Err(format!(
                "prompt of {} tokens exceeds max_model_len={}",
                tokens.len(),
                self.context_limit
            ));
        }
        if max_new == 0 {
            return Err("max_tokens must be positive".into());
        }
        if let Some(token) = tokens.iter().find(|&&token| token >= self.vocab) {
            return Err(format!("token {token} outside vocabulary of size {}", self.vocab));
        }
        let _ = i64::try_from(max_new).map_err(|_| "max_new exceeds i64::MAX")?;

        // Coalesce concurrent cold long-prefix prefills: if another request is already
        // prefilling a shared prefix >= 512 tokens that is longer than anything cached,
        // wait until that leader passes the shared boundary and clones its live GPU state
        // into `prefix_cache` instead of re-prefilling the same prefix concurrently.
        const COALESCE_MIN_LCP: usize = 512;
        if self.prefix_cache_cap > 0
            && self.max_sequences > 1
            && self.supports_clone_live
            && tokens.len() > COALESCE_MIN_LCP
        {
            let best_cached = self.best_cached_match_len(&tokens, &new_image_keys);
            let mut best_leader: Option<(Handle, usize)> = None;
            for (&h, seq) in &self.sequences {
                if seq.computed >= seq.prompt_len || seq.prompt_tokens.is_empty() {
                    continue;
                }
                let lcp = multimodal_lcp(&tokens, &new_image_keys, &seq.prompt_tokens, &seq.image_keys);
                let mut share = lcp.min(tokens.len().saturating_sub(1));
                if let Some(span) = seq
                    .image_keys
                    .iter()
                    .find(|k| share > k.start && share < k.start + k.n_tokens)
                {
                    share = span.start;
                }
                if share.saturating_sub(best_cached) >= COALESCE_MIN_LCP && share > seq.computed {
                    if best_leader.is_none_or(|(_, bl)| share > bl) {
                        best_leader = Some((h, share));
                    }
                }
            }
            if let Some((leader_h, share)) = best_leader {
                if let Some(leader) = self.sequences.get_mut(&leader_h) {
                    if share < leader.prompt_len && !leader.pending_checkpoints.contains(&share) {
                        leader.pending_checkpoints.push(share);
                        leader.pending_checkpoints.sort_unstable();
                    }
                }
                self.deferred.push_back(DeferredSubmit {
                    id: id.to_owned(),
                    tokens,
                    max_new,
                    checkpoints: checkpoints.to_vec(),
                    multimodal,
                    controls,
                    wait_lcp: share,
                });
                return Ok(CacheLookup::default());
            }
        }

        self.admit_now(id, tokens, max_new, checkpoints, multimodal, &controls)
    }

    fn best_cached_match_len(&self, tokens: &[u32], image_keys: &[ImageSpanKey]) -> usize {
        let mut best = 0usize;
        for e in &self.prefix_cache {
            if e.decoder.position() != Some(e.tokens.len()) || e.tokens.is_empty() {
                continue;
            }
            let lcp = multimodal_lcp(tokens, image_keys, &e.tokens, &e.image_keys);
            if lcp == e.tokens.len() && e.tokens.len() < tokens.len() {
                best = best.max(e.tokens.len());
            } else if let Some(sp) = e.snapshots.iter().map(|s| s.pos()).filter(|&sp| sp > 0 && sp <= lcp && sp < tokens.len() && sp <= e.tokens.len()).max() {
                best = best.max(sp);
            }
        }
        if self.prefix_cache_cap > 0 && self.max_sequences > 1 && self.supports_clone_live {
            for seq in self.sequences.values() {
                if seq.decoder.is_none() || seq.fed_tokens.len() != seq.computed || seq.fed_tokens.is_empty() {
                    continue;
                }
                let lcp = multimodal_lcp(tokens, image_keys, &seq.fed_tokens, &seq.image_keys);
                if lcp == seq.fed_tokens.len() && seq.fed_tokens.len() < tokens.len() {
                    best = best.max(seq.fed_tokens.len());
                } else if let Some(sp) = seq
                    .snapshots
                    .iter()
                    .map(|s| s.pos())
                    .filter(|&sp| sp > 0 && sp <= lcp && sp < tokens.len() && sp <= seq.fed_tokens.len())
                    .max()
                {
                    best = best.max(sp);
                }
            }
        }
        if let Some(store) = &self.kv_store {
            let limit = self.context_limit.min(tokens.len().saturating_sub(1));
            let disk_best = store.best_indexed_prefix_len(tokens, image_keys, limit);
            if best == 0 || disk_best >= best.saturating_add(self.disk_min_gain.max(1)) {
                best = best.max(disk_best);
            }
        }
        best
    }

    fn admit_now(
        &mut self,
        id: &str,
        tokens: Vec<u32>,
        max_new: usize,
        checkpoints: &[usize],
        multimodal: Option<Arc<PromptMultimodal>>,
        controls: &GenerationControls,
    ) -> Result<CacheLookup, String> {
        let new_image_keys: Vec<ImageSpanKey> = multimodal.as_ref().map_or_else(Vec::new, |m| m.keys());
        let max_tokens = i64::try_from(max_new).map_err(|_| "max_new exceeds i64::MAX")?;
        // (entry, was_rewind, was_cloned)
        let mut matched: Option<(PrefixEntry<'a>, bool, bool)> = None;
        let mut best_miss_lcp = 0usize;
        let mut best_miss_len = 0usize;
        let mut best_miss_entry_idx: Option<usize> = None;
        let mut disk_tokens = 0usize;

        if self.prefix_cache_cap > 0 && !tokens.is_empty() && max_new > 0 && tokens.len() <= self.context_limit {
            // (entry_idx, match_len, Option<snap_idx>)
            let mut best: Option<(usize, usize, Option<usize>)> = None;
            for (idx, e) in self.prefix_cache.iter().enumerate() {
                if e.decoder.position() != Some(e.tokens.len()) || e.tokens.is_empty() {
                    continue;
                }
                let lcp = multimodal_lcp(&tokens, &new_image_keys, &e.tokens, &e.image_keys);
                if lcp > best_miss_lcp || (lcp == best_miss_lcp && e.tokens.len() > best_miss_len) {
                    best_miss_lcp = lcp;
                    best_miss_len = e.tokens.len();
                    best_miss_entry_idx = Some(idx);
                }
                // 1) Exact match against full cached sequence (prompt + generated output).
                if lcp == e.tokens.len()
                    && e.tokens.len() < tokens.len()
                    && (self.dflash.is_none()
                        || e.dflash.is_none()
                        || e.dflash.as_ref().is_some_and(|s| s.fed_and_pending() == e.tokens.len()))
                {
                    if best.is_none_or(|(_, bl, _)| e.tokens.len() > bl) {
                        best = Some((idx, e.tokens.len(), None));
                    }
                    continue;
                }
                // 2) Deepest checkpoint snapshot rollback: handles stripped reasoning,
                //    reformatted tool calls, mutated/stripped multimodal attachments, or
                //    shared system+tools prefixes across turns/branches.
                let deepest = e.snapshots.iter().enumerate()
                    .filter(|(_, s)| {
                        let sp = s.pos();
                        sp > 0 && sp <= lcp && sp < tokens.len() && sp <= e.tokens.len()
                    })
                    .max_by_key(|(_, s)| s.pos());
                if let Some((sidx, snap)) = deepest {
                    let sp = snap.pos();
                    if best.is_none_or(|(_, bl, _)| sp > bl) {
                        best = Some((idx, sp, Some(sidx)));
                    }
                }
            }
            let ram_len = best.map_or(0, |(_, l, _)| l);
            // Also check active sequences whose live GPU state or prompt snapshots already
            // cover a deeper shared prefix (e.g. a cold leader that finished a single-chunk
            // prefill and entered decode before queued peers drained from EngineQueue).
            let mut best_active: Option<(Handle, usize, Option<usize>)> = None;
            if self.max_sequences > 1 && self.supports_clone_live {
                for (&h, seq) in &self.sequences {
                    if seq.decoder.is_none()
                        || seq.fed_tokens.len() != seq.computed
                        || seq.fed_tokens.is_empty()
                    {
                        continue;
                    }
                    let lcp = multimodal_lcp(&tokens, &new_image_keys, &seq.fed_tokens, &seq.image_keys);
                    if lcp == seq.fed_tokens.len() && seq.fed_tokens.len() < tokens.len() {
                        if seq.fed_tokens.len() > ram_len
                            && best_active.is_none_or(|(_, bl, _)| seq.fed_tokens.len() > bl)
                        {
                            best_active = Some((h, seq.fed_tokens.len(), None));
                        }
                        continue;
                    }
                    if let Some((sidx, snap)) = seq
                        .snapshots
                        .iter()
                        .enumerate()
                        .filter(|(_, s)| {
                            let sp = s.pos();
                            sp > 0 && sp <= lcp && sp < tokens.len() && sp <= seq.fed_tokens.len()
                        })
                        .max_by_key(|(_, s)| s.pos())
                    {
                        let sp = snap.pos();
                        if sp > ram_len && best_active.is_none_or(|(_, bl, _)| sp > bl) {
                            best_active = Some((h, sp, Some(sidx)));
                        }
                    }
                }
            }
            let best_mem_len = ram_len.max(best_active.map_or(0, |(_, l, _)| l));
            if let Some(entry) = self.try_disk_restore(id, &tokens, &new_image_keys, best_mem_len) {
                disk_tokens = entry.tokens.len();
                matched = Some((entry, true, true));
                best = None;
                best_active = None;
            }
            if let Some((ah, _, active_snap)) = best_active {
                let active_extracted = self.sequences.get_mut(&ah).and_then(|seq| {
                    let mut cloned_dec = seq.decoder.as_mut().and_then(|d| d.clone_live())?;
                    if let Some(sidx) = active_snap {
                        let snap_pos = seq.snapshots[sidx].pos();
                        if !cloned_dec.restore_prompt_snapshot(&seq.snapshots[sidx]) {
                            return None;
                        }
                        let toks = seq.fed_tokens[..snap_pos].to_vec();
                        let mut imgs = seq.image_keys.clone();
                        imgs.retain(|k| k.start + k.n_tokens <= snap_pos);
                        let mut snaps: Vec<Arc<crate::decoder::PromptSnapshot>> = seq
                            .snapshots
                            .iter()
                            .filter(|s| s.pos() <= snap_pos)
                            .cloned()
                            .collect();
                        if !snaps.iter().any(|s| s.pos() == snap_pos) {
                            if let Some(s) = cloned_dec.snapshot_prompt() {
                                push_snapshot(&mut snaps, Arc::new(s));
                            }
                        }
                        trim_entry_snapshots(&mut snaps, 6);
                        Some((toks, imgs, cloned_dec, None, snaps, true))
                    } else {
                        let toks = seq.fed_tokens.clone();
                        let imgs: Vec<ImageSpanKey> = seq
                            .image_keys
                            .iter()
                            .copied()
                            .filter(|k| k.start + k.n_tokens <= toks.len())
                            .collect();
                        let cloned_df = self.dflash.and_then(|df| {
                            let mut s = seq.dflash.as_ref().and_then(|src| df.clone_session(src).ok())?;
                            s.observe_prompt(&tokens);
                            s.push_history(&toks);
                            Some(s)
                        });
                        let mut snaps: Vec<Arc<crate::decoder::PromptSnapshot>> = seq
                            .snapshots
                            .iter()
                            .filter(|s| s.pos() <= toks.len())
                            .cloned()
                            .collect();
                        if !snaps.iter().any(|s| s.pos() == toks.len()) {
                            if let Some(s) = cloned_dec.snapshot_prompt() {
                                push_snapshot(&mut snaps, Arc::new(s));
                            }
                        }
                        trim_entry_snapshots(&mut snaps, 6);
                        Some((toks, imgs, cloned_dec, cloned_df, snaps, false))
                    }
                });
                if let Some((toks, imgs, cloned_dec, existing_df, snaps, was_rewind)) = active_extracted {
                    let dflash = existing_df.or_else(|| self.restore_dflash_at(&toks, &imgs, &tokens));
                    matched = Some((
                        PrefixEntry { tokens: toks, image_keys: imgs, decoder: cloned_dec, dflash, snapshots: snaps },
                        was_rewind,
                        true,
                    ));
                    best = None;
                }
            }
            if let Some((idx, _, rewind_snap)) = best {
                // Under concurrent serving (`max_sequences > 1`), clone the warm GPU prefix
                // state when other sequences are active/deferred (or when rewinding would
                // discard a large >1K branch while cache capacity still has room). When the
                // scheduler is otherwise idle and the hit is an exact match or small reply
                // rewind, take direct ownership to avoid a full KV-cache GPU blit on every
                // sequential turn. Any peer arriving later still clones live from `self.sequences`.
                let small_rewind = rewind_snap.map_or(true, |sidx| {
                    self.prefix_cache[idx]
                        .tokens
                        .len()
                        .saturating_sub(self.prefix_cache[idx].snapshots[sidx].pos())
                        <= 1024
                });
                let need_clone = self.max_sequences > 1
                    && (!self.sequences.is_empty()
                        || !self.deferred.is_empty()
                        || (!small_rewind && self.prefix_cache.len() < self.prefix_cache_cap));
                if need_clone {
                    if let Some(mut cloned_dec) = self.prefix_cache[idx].decoder.clone_live() {
                        let clone_extracted = {
                            let entry = &self.prefix_cache[idx];
                            if let Some(sidx) = rewind_snap {
                                let snap_pos = entry.snapshots[sidx].pos();
                                if cloned_dec.restore_prompt_snapshot(&entry.snapshots[sidx]) {
                                    let toks = entry.tokens[..snap_pos].to_vec();
                                    let mut imgs = entry.image_keys.clone();
                                    imgs.retain(|k| k.start + k.n_tokens <= snap_pos);
                                    let mut snaps: Vec<Arc<crate::decoder::PromptSnapshot>> = entry
                                        .snapshots
                                        .iter()
                                        .filter(|s| s.pos() <= snap_pos)
                                        .cloned()
                                        .collect();
                                    if !snaps.iter().any(|s| s.pos() == snap_pos) {
                                        if let Some(s) = cloned_dec.snapshot_prompt() {
                                            push_snapshot(&mut snaps, Arc::new(s));
                                        }
                                    }
                                    trim_entry_snapshots(&mut snaps, 6);
                                    Some((toks, imgs, None, snaps, true))
                                } else {
                                    None
                                }
                            } else {
                                let toks = entry.tokens.clone();
                                let imgs = entry.image_keys.clone();
                                let cloned_df = self.dflash.and_then(|df| {
                                    let mut s = entry.dflash.as_ref().and_then(|src| df.clone_session(src).ok())?;
                                    s.observe_prompt(&tokens);
                                    s.push_history(&toks);
                                    Some(s)
                                });
                                let mut snaps: Vec<Arc<crate::decoder::PromptSnapshot>> = entry
                                    .snapshots
                                    .iter()
                                    .filter(|s| s.pos() <= toks.len())
                                    .cloned()
                                    .collect();
                                if !snaps.iter().any(|s| s.pos() == toks.len()) {
                                    if let Some(s) = cloned_dec.snapshot_prompt() {
                                        push_snapshot(&mut snaps, Arc::new(s));
                                    }
                                }
                                trim_entry_snapshots(&mut snaps, 6);
                                Some((toks, imgs, cloned_df, snaps, false))
                            }
                        };
                        if let Some((toks, imgs, existing_df, snaps, was_rewind)) = clone_extracted {
                            let dflash = existing_df.or_else(|| self.restore_dflash_at(&toks, &imgs, &tokens));
                            if let Some(kept) = self.prefix_cache.remove(idx) {
                                self.prefix_cache.push_back(kept);
                            }
                            matched = Some((
                                PrefixEntry { tokens: toks, image_keys: imgs, decoder: cloned_dec, dflash, snapshots: snaps },
                                was_rewind,
                                true,
                            ));
                        }
                    }
                }
                if matched.is_none() {
                    if let Some(mut entry) = self.prefix_cache.remove(idx) {
                        if let Some(sidx) = rewind_snap {
                            let snap_pos = entry.snapshots[sidx].pos();
                            let ok = entry.decoder.restore_prompt_snapshot(&entry.snapshots[sidx]);
                            if ok {
                                entry.tokens.truncate(snap_pos);
                                entry.image_keys.retain(|k| k.start + k.n_tokens <= snap_pos);
                                entry.snapshots.retain(|s| s.pos() <= snap_pos);
                                entry.dflash = self.restore_dflash_at(&entry.tokens, &entry.image_keys, &tokens);
                                matched = Some((entry, true, false));
                            } else {
                                self.prefix_cache.push_back(entry);
                            }
                        } else {
                            if entry.dflash.is_none() {
                                entry.dflash = self.restore_dflash_at(&entry.tokens, &entry.image_keys, &tokens);
                            }
                            matched = Some((entry, false, false));
                        }
                    }
                }
            }
        }
        if matched.is_none() && self.prefix_cache_cap == 0 && max_new > 0 && tokens.len() <= self.context_limit {
            if let Some(entry) = self.try_disk_restore(id, &tokens, &new_image_keys, 0) {
                disk_tokens = entry.tokens.len();
                matched = Some((entry, true, true));
            }
        }
        let cached_len = matched.as_ref().map_or(0, |(e, _, _)| e.tokens.len());
        if std::env::var_os("EMLX_CACHE_DEBUG").is_some() {
            if cached_len == 0 && best_miss_len > 0 {
                if let Some(idx) = best_miss_entry_idx {
                    let e = &self.prefix_cache[idx];
                    let snaps: Vec<usize> = e.snapshots.iter().map(|s| s.pos()).collect();
                    let lo = best_miss_lcp.saturating_sub(4);
                    let hi_e = (best_miss_lcp + 8).min(e.tokens.len());
                    let hi_t = (best_miss_lcp + 8).min(tokens.len());
                    eprintln!(
                        "EMLX_CACHE_DEBUG miss id={id} lcp={best_miss_lcp}/{best_miss_len} new_len={} snaps={snaps:?} cached[{lo}..{hi_e}]={:?} new[{lo}..{hi_t}]={:?}",
                        tokens.len(),
                        &e.tokens[lo..hi_e],
                        &tokens[lo..hi_t]
                    );
                }
            } else if let Some((e, true, _)) = &matched {
                eprintln!(
                    "EMLX_CACHE_DEBUG rollback id={id} restored={} lcp={best_miss_lcp}/{best_miss_len} new_len={} kept_snaps={:?}",
                    e.tokens.len(),
                    tokens.len(),
                    e.snapshots.iter().map(|s| s.pos()).collect::<Vec<_>>()
                );
            }
        }
        let suffix_u32 = &tokens[cached_len..];
        let prompt: Vec<i32> = suffix_u32.iter().map(|&t| t as i32).collect();
        let effective_max = if cached_len > 0 {
            let allowed = self.context_limit.saturating_sub(tokens.len()).saturating_add(1);
            max_tokens.min(allowed as i64)
        } else {
            max_tokens
        };
        let handles = match self.core.add(&[NewRequest {
            prompt: &prompt, max_tokens: effective_max, min_tokens: 0, eos: None,
            ignore_eos: false, priority: 0, arrival: 0.0,
            flags: FLAG_NO_PREFIX_HIT, stop_ids: &self.stop_ids, spans: &[],
            dp_rank: None, hash_extra: 0,
            sampling: Sampling { temperature: 0.0, ..Sampling::default() },
        }]) {
            Ok(h) => h,
            Err(e) => {
                if let Some((entry, _, false)) = matched {
                    self.prefix_cache.push_back(entry);
                }
                return Err(e.to_string());
            }
        };
        let handle = handles[0];
        let (decoder, mut dflash, fed_tokens, snapshots) = match matched {
            Some((entry, _, _)) => {
                self.prefix_hits += 1;
                self.prefix_tokens_read += entry.tokens.len();
                (Some(entry.decoder), entry.dflash, entry.tokens, entry.snapshots)
            }
            None => {
                if self.prefix_cache_cap > 0 || self.kv_store.is_some() {
                    self.prefix_misses += 1;
                }
                (None, None, Vec::new(), Vec::new())
            }
        };
        if let Some(session) = &mut dflash {
            session.observe_prompt(&tokens);
            session.push_history(suffix_u32);
        }
        let disk_enabled = self.kv_store.is_some();
        let mut pending_checkpoints = if self.prefix_cache_cap > 0 || disk_enabled {
            select_prefill_checkpoints(checkpoints, cached_len, tokens.len(), &new_image_keys)
        } else {
            Vec::new()
        };
        // SSD persistence points: the first semantic boundary (system+tools, shared by
        // every session of a harness), the boundary right before the final message
        // (e.g. end of system prompt after tools, or end of prior turn before a short user
        // turn), and the final semantic boundary when it sits well before `prompt_len`.
        let mut disk_checkpoints: Vec<usize> = if disk_enabled {
            let sem: Vec<usize> = pending_checkpoints
                .iter()
                .copied()
                .filter(|cp| checkpoints.contains(cp) && *cp >= self.disk_min_tokens)
                .collect();
            let mut v = Vec::with_capacity(3);
            if let Some(&first) = sem.first() {
                v.push(first);
            }
            if sem.len() >= 2 {
                v.push(sem[sem.len() - 2]);
            }
            if let Some(&last) = sem.last() {
                if v.is_empty() || tokens.len().saturating_sub(last) >= self.disk_min_tokens {
                    v.push(last);
                }
            }
            v.sort_unstable();
            v.dedup();
            v
        } else {
            Vec::new()
        };
        // A client that changes the end of its system+tools block (one more tool, say) misses
        // the save at that boundary, so also keep one inside the block.
        let inner = checkpoints.iter().min().and_then(|&first| inner_checkpoint(first, self.disk_interval));
        if let Some(cp) = inner.filter(|&cp| {
            disk_enabled
                && cp > cached_len
                && cp < tokens.len()
                && cp >= self.disk_min_tokens
                && !new_image_keys.iter().any(|k| cp > k.start && cp < k.start + k.n_tokens)
        }) {
            for list in [&mut pending_checkpoints, &mut disk_checkpoints] {
                if let Err(at) = list.binary_search(&cp) {
                    list.insert(at, cp);
                }
            }
        }
        let prompt_len = tokens.len();
        self.ids.insert(id.to_owned(), handle);
        self.sequences.insert(handle, Sequence {
            id: id.to_owned(),
            decoder,
            dflash,
            pending_tree: None,
            prefix_offset: cached_len,
            prompt_len,
            computed: cached_len,
            prompt_tokens: if cached_len < prompt_len { tokens } else { Vec::new() },
            fed_tokens,
            image_keys: new_image_keys,
            multimodal,
            snapshots,
            pending_checkpoints,
            disk_checkpoints,
            disk_last: cached_len,
            resume_drafting: 0,
            mtp_acc_ewma: 2.0,
            selector: TokenSelector::new(controls),
        });
        Ok(CacheLookup {
            cached_tokens: cached_len,
            miss_lcp: if cached_len == 0 { best_miss_lcp } else { 0 },
            miss_cached_len: if cached_len == 0 { best_miss_len } else { 0 },
            disk_tokens,
        })
    }

    /// Lazily restore the longest SSD prefix of `tokens` into a fresh decoder when it
    /// beats the best RAM prefix (`ram_len`). Any failure (corrupt/evicted file,
    /// incompatible state) falls back transparently to the RAM tier or prefill.
    fn try_disk_restore(&mut self, id: &str, tokens: &[u32], keys: &[ImageSpanKey], ram_len: usize) -> Option<PrefixEntry<'a>> {
        let store = self.kv_store.clone()?;
        let limit = self.context_limit.min(tokens.len().saturating_sub(1));
        // A corrupt or concurrently evicted file is dropped from the index, so a
        // retry falls through to the next-longest valid prefix. Stop immediately
        // if a non-corrupt transient error leaves the same hit at the head.
        let mut last_hit_id: Option<u64> = None;
        for _ in 0..3 {
            let Some(hit) = store.lookup_bounded(tokens, keys, limit) else { break };
            if last_hit_id == Some(hit.id) {
                break;
            }
            if ram_len > 0 && hit.len() < ram_len.saturating_add(self.disk_min_gain.max(1)) {
                return None;
            }
            let started = std::time::Instant::now();
            let restored = (|| {
                let mut decoder = self.checkpoint.decoder_with_max_model_len(self.max_model_len_override)?;
                if self.builtin_mtp {
                    decoder.enable_mtp()?;
                }
                let n = decoder.restore_hit(&store, &hit)?;
                Ok::<_, String>((decoder, n))
            })();
            let (decoder, n) = match restored {
                Ok(v) => v,
                Err(e) => {
                    last_hit_id = Some(hit.id);
                    eprintln!("warning: SSD prefix-cache restore of {} tokens failed for {id}: {e}; falling back", hit.len());
                    continue;
                }
            };
            if std::env::var_os("EMLX_CACHE_DEBUG").is_some() {
                eprintln!("EMLX_CACHE_DEBUG disk-hit id={id} restored={n}/{} ram_best={ram_len} bytes={} ms={:.1}",
                    tokens.len(), hit.bytes, started.elapsed().as_secs_f64() * 1e3);
            }
            let toks = hit.tokens.to_vec();
            let dflash = self.restore_dflash_at(&toks, &hit.image_keys, tokens);
            return Some(PrefixEntry { tokens: toks, image_keys: hit.image_keys.clone(), decoder, dflash, snapshots: Vec::new() });
        }
        if ram_len == 0 {
            store.record_miss();
        }
        None
    }

    fn maybe_cache_sequence(&mut self, mut seq: Sequence<'a>) {
        if seq.computed == 0 || seq.fed_tokens.len() != seq.computed {
            return;
        }
        let Some(mut decoder) = seq.decoder.take() else { return };
        if decoder.position() != Some(seq.computed) {
            return;
        }
        // Never cache (in RAM or SSD) a partial mid-prefill state that splits an image span:
        // dropping the straddling `ImageSpanKey` would label half-an-image KV as text-only!
        if seq.image_keys.iter().any(|k| k.start < seq.computed && k.start + k.n_tokens > seq.computed) {
            return;
        }
        // Keep the whole multi-turn prefix warm on SSD (turn end / cancel).
        if self.kv_store.is_some() {
            self.persist_to_disk(&mut decoder, &seq.fed_tokens, &seq.image_keys, true);
        }
        if self.prefix_cache_cap == 0 {
            return;
        }
        if self.dflash.is_some()
            && !seq.dflash.as_ref().is_some_and(|s| s.fed_and_pending() == seq.computed)
        {
            return;
        }
        if let Some(s) = &mut seq.dflash {
            s.truncate_history(seq.computed);
        }
        trim_entry_snapshots(&mut seq.snapshots, 6);
        let retained_keys: Vec<ImageSpanKey> = seq.image_keys.into_iter()
            .filter(|k| k.start + k.n_tokens <= seq.computed)
            .collect();
        if let Some(pos) = self.prefix_cache.iter().position(|e| e.tokens == seq.fed_tokens && e.image_keys == retained_keys) {
            self.prefix_cache.remove(pos);
        }
        while self.prefix_cache.len() >= self.prefix_cache_cap {
            self.evict_ram_front();
        }
        self.prefix_cache.push_back(PrefixEntry {
            tokens: seq.fed_tokens,
            image_keys: retained_keys,
            decoder,
            dflash: seq.dflash,
            snapshots: seq.snapshots,
        });
        trim_cache_snapshots(&mut self.prefix_cache);
    }

    /// Cancel either a waiting or running request immediately. Preserves any valid
    /// already-computed GPU prefix state in the bounded prefix cache so stop-sequence
    /// completions and aborts still hit cache on follow-up turns.
    fn push_cloned_prefix(
        &mut self,
        tokens: Vec<u32>,
        image_keys: Vec<ImageSpanKey>,
        decoder: Decoder<'a>,
        mut snapshots: Vec<Arc<crate::decoder::PromptSnapshot>>,
    ) {
        if self.prefix_cache_cap == 0
            || tokens.is_empty()
            || decoder.position() != Some(tokens.len())
            || image_keys.iter().any(|k| k.start < tokens.len() && k.start + k.n_tokens > tokens.len())
        {
            return;
        }
        let retained_keys: Vec<ImageSpanKey> = image_keys
            .into_iter()
            .filter(|k| k.start + k.n_tokens <= tokens.len())
            .collect();
        snapshots.retain(|s| s.pos() <= tokens.len());
        trim_entry_snapshots(&mut snapshots, 6);
        if let Some(pos) = self.prefix_cache.iter().position(|e| e.tokens == tokens && e.image_keys == retained_keys) {
            self.prefix_cache.remove(pos);
        }
        while self.prefix_cache.len() >= self.prefix_cache_cap {
            self.evict_ram_front();
        }
        self.prefix_cache.push_back(PrefixEntry {
            tokens,
            image_keys: retained_keys,
            decoder,
            dflash: None,
            snapshots,
        });
        trim_cache_snapshots(&mut self.prefix_cache);
    }

    fn drain_ready_deferred(&mut self) {
        if self.deferred.is_empty() {
            return;
        }
        let count = self.deferred.len();
        for _ in 0..count {
            let Some(def) = self.deferred.pop_front() else { break };
            let def_keys: Vec<ImageSpanKey> = def.multimodal.as_ref().map_or_else(Vec::new, |m| m.keys());
            let cached_now = self.best_cached_match_len(&def.tokens, &def_keys);
            let leader_handle = if cached_now < def.wait_lcp {
                self.sequences.iter().find_map(|(&h, seq)| {
                    (seq.computed < seq.prompt_len
                        && seq.computed < def.wait_lcp
                        && !seq.prompt_tokens.is_empty()
                        && multimodal_lcp(&def.tokens, &def_keys, &seq.prompt_tokens, &seq.image_keys) >= def.wait_lcp)
                        .then_some(h)
                })
            } else {
                None
            };
            if let Some(lh) = leader_handle {
                if let Some(leader) = self.sequences.get_mut(&lh) {
                    let splits_image = leader
                        .image_keys
                        .iter()
                        .any(|k| def.wait_lcp > k.start && def.wait_lcp < k.start + k.n_tokens);
                    if def.wait_lcp < leader.prompt_len
                        && !splits_image
                        && !leader.pending_checkpoints.contains(&def.wait_lcp)
                    {
                        leader.pending_checkpoints.push(def.wait_lcp);
                        leader.pending_checkpoints.sort_unstable();
                    }
                }
                self.deferred.push_back(def);
                continue;
            }
            let id = def.id.clone();
            match self.admit_now(&def.id, def.tokens, def.max_new, &def.checkpoints, def.multimodal, &def.controls) {
                Ok(lookup) => {
                    self.deferred_results.push((id, Ok(lookup)));
                }
                Err(err) => {
                    self.deferred_results.push((id.clone(), Err(err.clone())));
                    self.pending.push(Event { id, token: None, finished: true, error: Some(err) });
                }
            }
        }
    }

    pub fn cancel(&mut self, id: &str) -> Result<(), String> {
        self.healthy()?;
        if let Some(pos) = self.deferred.iter().position(|d| d.id == id) {
            self.deferred.remove(pos);
            self.deferred_results.push((id.to_owned(), Err("cancelled".into())));
            self.pending.push(Event { id: id.to_owned(), token: None, finished: true, error: Some("cancelled".into()) });
            return Ok(());
        }
        let handle = *self.ids.get(id).ok_or_else(|| format!("unknown request id: {id}"))?;
        self.core.finish(&[handle], FinishReason::Abort).map_err(|e| e.to_string())?;
        if let Some(seq) = self.sequences.remove(&handle) {
            self.maybe_cache_sequence(seq);
        }
        self.ids.remove(id);
        self.pending.push(Event { id: id.to_owned(), token: None, finished: true, error: Some("cancelled".into()) });
        self.drain_ready_deferred();
        Ok(())
    }

    /// Pending cancellation events and deferred coalesced submits count as work.
    pub fn is_empty(&self) -> bool {
        self.sequences.is_empty() && self.pending.is_empty() && self.deferred.is_empty()
    }

    /// When exactly one sequence is active and still prefilling, return its request ID
    /// so the server can abort a long GPU prefill immediately upon client disconnect.
    pub fn single_prefilling_id(&self) -> Option<String> {
        if self.sequences.len() != 1 {
            return None;
        }
        let seq = self.sequences.values().next()?;
        (seq.computed < seq.prompt_len).then(|| seq.id.clone())
    }

    /// Execute one upstream plan and commit its outputs. Partial prompt chunks
    /// emit nothing. A model failure terminates only its request; an internal
    /// core/integration error returns Err and permanently poisons this scheduler.
    pub fn tick(&mut self) -> Result<Vec<Event>, String> {
        self.healthy()?;
        let result = self.tick_inner();
        if let Err(error) = &result {
            self.failure = Some(error.clone());
            for def in self.deferred.drain(..) {
                self.deferred_results.push((def.id, Err(error.clone())));
            }
        }
        result
    }

    fn healthy(&self) -> Result<(), String> {
        match &self.failure {
            Some(error) => Err(format!("scheduler invalid after internal failure: {error}")),
            None => Ok(()),
        }
    }

    fn tick_inner(&mut self) -> Result<Vec<Event>, String> {
        if self.sequences.is_empty() && !self.deferred.is_empty() {
            self.drain_ready_deferred();
        }
        let plan = self.core.schedule().map_err(|e| e.to_string())?;
        if !plan.preempted.is_empty() || !plan.snapshot_restores.is_empty() {
            return Err("unexpected preemption or prefix restore without matching decoder state".into());
        }
        let mut events = std::mem::take(&mut self.pending);
        let mut sampled = Vec::new();
        let mut offsets = vec![0];
        let mut accepted = Vec::new();
        let mut drafts = Vec::new();
        let mut draft_offsets = vec![0];
        // Bound both row count and total logits (16 MiB of f32 output). A
        // partial prompt never contributes a row, nor is trunk state retried.
        let group_size = (4_194_304 / self.vocab as usize).clamp(1, 8);
        let prefix_cache_enabled = self.prefix_cache_cap > 0 || self.kv_store.is_some();
        let needs_checkpoint_split = |sequences: &HashMap<Handle, Sequence<'a>>, plan: &Plan, idx: usize| -> bool {
            if !prefix_cache_enabled || !plan.drafts(idx).is_empty() {
                return false;
            }
            let Some(seq) = sequences.get(&plan.handles[idx]) else {
                return false;
            };
            let c0 = seq.computed;
            let c1 = c0.saturating_add(plan.scheduled[idx].max(0) as usize);
            seq.pending_checkpoints.iter().any(|&cp| cp > c0 && cp < c1)
        };
        let is_long_prefill = |plan: &Plan, idx: usize| -> bool {
            plan.drafts(idx).is_empty() && (plan.scheduled[idx] >= 64 || plan.emits[idx] == 0)
        };
        let mut first = 0;
        while first < plan.len() {
            // Keep verification windows intact. Unlike a prompt chunk, every
            // position projects a logit row and the whole window must fit.
            // Also isolate any prefill chunk crossing a semantic/coalescing
            // checkpoint so `ordinary_with_checkpoints` always captures it, and
            // isolate long prefill chunks (`>= 64` tokens or non-emitting) from
            // 1-token decode rows so single-row layer-major `try_prefill` fires
            // at full prefill speed instead of falling back to batched decode.
            let verify = !plan.drafts(first).is_empty();
            let first_isolated =
                needs_checkpoint_split(&self.sequences, &plan, first) || is_long_prefill(&plan, first);
            let mut last = first + 1;
            let mut positions = plan.scheduled[first] as usize;
            if !first_isolated {
                while last < plan.len()
                    && last - first < group_size
                    && plan.drafts(last).is_empty() != verify
                    && !needs_checkpoint_split(&self.sequences, &plan, last)
                    && !is_long_prefill(&plan, last)
                {
                    positions += plan.scheduled[last] as usize;
                    if verify && positions > Qwen4::BATCH_ROWS { break; }
                    last += 1;
                }
            }
            // Temporarily own the admitted decoders in plan order so no two
            // rows can borrow the same mutable recurrent state.
            let mut chunks = Vec::with_capacity(last - first);
            for i in first..last {
                let handle = plan.handles[i];
                // These are integration invariants, not per-request model errors.
                let sequence = self.sequences.get(&handle).ok_or("core scheduled an unknown sequence")?;
                let expected_core_computed = sequence.computed.checked_sub(sequence.prefix_offset)
                    .ok_or("decoder position behind prefix offset")?;
                if usize::try_from(plan.computed[i]).ok() != Some(expected_core_computed) {
                    return Err(format!("decoder position disagrees with core for {}", sequence.id));
                }
                if verify && (plan.emits[i] == 0 || plan.scheduled[i] as usize != 1 + plan.drafts(i).len()) {
                    return Err("invalid verification window from scheduler".into());
                }
                chunks.push(self.take_chunk(&plan, i));
            }
            let emits = chunks.iter().zip(&plan.emits[first..last])
                .filter_map(|(chunk, &emit)| chunk.is_ok().then_some(emit != 0)).collect::<Vec<_>>();
            // Selection state travels with the decoders, one entry per usable chunk.
            let mut selectors: Vec<Option<TokenSelector>> = Vec::with_capacity(emits.len());
            for (chunk, handle) in chunks.iter().zip(&plan.handles[first..last]) {
                if chunk.is_ok() {
                    selectors.push(self.sequences.get_mut(handle).and_then(|s| s.selector.take()));
                }
            }
            let mut active: Vec<_> = chunks.iter_mut().filter_map(|chunk| {
                chunk.as_mut().ok().map(|(decoder, tokens)| (decoder, tokens.as_slice()))
            }).collect();
            let capture_layers = self.dflash.map(DFlash2::target_layer_ids);
            let time_target = (self.dflash.is_some() || self.builtin_mtp)
                && (verify || (active.len() == 1 && active[0].1.len() == 1));
            let (misses_before, evictions_before) = if time_target {
                self.checkpoint.expert_stats().map_or((0, 0), |s| (s.misses, s.evictions))
            } else {
                (0, 0)
            };
            let target_start = time_target.then(std::time::Instant::now);
            let mut mid_snaps: Vec<crate::decoder::PromptSnapshot> = Vec::new();
            let mut mid_exports: Vec<(usize, crate::decoder::StateExport)> = Vec::new();
            let mut mid_clones: Vec<(usize, Decoder<'a>)> = Vec::new();
            let mut mid_dflash_caps: Vec<(usize, Vec<Vec<f32>>)> = Vec::new();
            let mut used_tree = false;
            let mut outputs = if verify {
                let tree_opt = if active.len() == 1 && last - first == 1 {
                    self.sequences.get_mut(&plan.handles[first]).and_then(|s| s.pending_tree.take())
                } else {
                    for idx in first..last {
                        if let Some(s) = self.sequences.get_mut(&plan.handles[idx]) {
                            s.pending_tree = None;
                        }
                    }
                    None
                };
                if let Some(tree) = tree_opt {
                    let (dec0, toks0) = &mut active[0];
                    let n = toks0.len();
                    if n >= 2 && n <= tree.tokens.len() && *toks0 == &tree.tokens[..n] {
                        used_tree = true;
                        vec![dec0.verify_tree_capturing(toks0, &tree.parents[..n], capture_layers, selectors[0].as_mut())]
                    } else {
                        Decoder::verify_chunks_capturing(&mut active, capture_layers, &mut selectors)
                    }
                } else {
                    Decoder::verify_chunks_capturing(&mut active, capture_layers, &mut selectors)
                }
            } else {
                for idx in first..last {
                    if let Some(s) = self.sequences.get_mut(&plan.handles[idx]) {
                        s.pending_tree = None;
                    }
                }
                let single_cps: Vec<usize> = if prefix_cache_enabled && last - first == 1 && active.len() == 1 {
                    let h0 = plan.handles[first];
                    self.sequences.get(&h0).map_or_else(Vec::new, |seq| {
                        let c0 = seq.computed;
                        let c1 = c0 + active[0].1.len();
                        seq.pending_checkpoints
                            .iter()
                            .copied()
                            .filter(|&cp| cp > c0 && cp < c1)
                            .collect()
                    })
                } else {
                    Vec::new()
                };
                if !single_cps.is_empty() {
                    let clone_cps: Vec<usize> = single_cps
                        .iter()
                        .copied()
                        .filter(|&cp| self.deferred.iter().any(|d| d.wait_lcp == cp))
                        .collect();
                    let disk_cps: Vec<usize> = self.sequences.get(&plan.handles[first])
                        .map_or_else(Vec::new, |seq| self.disk_points(seq, &single_cps));
                    let seq_ref = &self.sequences[&plan.handles[first]];
                    let (dec, toks) = &mut active[0];
                    let res = self.ordinary_with_checkpoints(
                        dec,
                        toks,
                        seq_ref.computed,
                        &seq_ref.fed_tokens,
                        &seq_ref.image_keys,
                        emits[0],
                        &mut selectors,
                        capture_layers,
                        &single_cps,
                        &clone_cps,
                        &disk_cps,
                        &mut mid_snaps,
                        &mut mid_exports,
                        &mut mid_clones,
                        &mut mid_dflash_caps,
                    );
                    vec![res.map(|(ids, cap)| (ids, 0, 0, cap))]
                } else {
                    self.ordinary(&mut active, emits, &mut selectors, capture_layers)
                        .into_iter().map(|r| r.map(|(ids, cap)| (ids, 0, 0, cap))).collect()
                }
            }.into_iter();
            let (misses_delta, evictions_delta) = if time_target {
                self.checkpoint
                    .expert_stats()
                    .map_or((0, 0), |s| (
                        s.misses.saturating_sub(misses_before),
                        s.evictions.saturating_sub(evictions_before),
                    ))
            } else {
                (0, 0)
            };
            let target_ms = target_start.and_then(|t| {
                (misses_delta == 0).then(|| t.elapsed().as_secs_f32() * 1000.0)
            });
            let group_len = last - first;
            let batch_mtp = self.builtin_mtp && self.dflash.is_none() && group_len > 1;
            let mut row_drafts: Vec<Vec<i32>> = if batch_mtp { vec![Vec::new(); group_len] } else { Vec::new() };
            let mut mtp_pending: Vec<(usize, u64, u32, usize)> = Vec::new();
            let mut selectors = selectors.into_iter();
            for (slot, (i, chunk)) in (first..last).zip(chunks).enumerate() {
                let handle = plan.handles[i];
                let (result, selector) = match chunk {
                    Ok((decoder, chunk_tokens)) => (
                        outputs.next().ok_or("missing decoder row")?.map(|row| (decoder, chunk_tokens, row)),
                        selectors.next().flatten(),
                    ),
                    Err(e) => (Err(e), None),
                };
                let mut matches = -1;
                match result {
                    Ok((mut decoder, chunk_tokens, (ids, count, replayed, captured))) => {
                        let sequence = self.sequences.get_mut(&handle).ok_or("scheduled decoder disappeared")?;
                        let advanced = if verify { ids.len() } else { plan.scheduled[i] as usize };
                        if let Some(mut selector) = selector {
                            selector.observe(&ids);
                            sequence.selector = Some(selector);
                        }
                        let mut pending_dflash_snaps: Vec<([u8; 32], usize, DFlashCheckpoint)> = Vec::new();
                        if !verify && !mid_dflash_caps.is_empty() && i == first {
                            if let Some(df) = self.dflash {
                                let start_pos = sequence.computed;
                                if sequence.fed_tokens.len() == start_pos {
                                    for (cp, cap_tail) in mid_dflash_caps.drain(..) {
                                        if cp > start_pos && cp <= start_pos + advanced {
                                            let delta = cp - start_pos;
                                            if let Some(dcp) = Self::snapshot_dflash_advanced(
                                                df,
                                                sequence.dflash.as_ref(),
                                                cp,
                                                delta,
                                                &cap_tail,
                                            ) {
                                                let key = dflash_prefix_key(
                                                    &sequence.fed_tokens,
                                                    &chunk_tokens[..delta],
                                                    &sequence.image_keys,
                                                    cp,
                                                );
                                                pending_dflash_snaps.push((key, cp, dcp));
                                            }
                                        }
                                    }
                                } else {
                                    mid_dflash_caps.clear();
                                }
                            } else {
                                mid_dflash_caps.clear();
                            }
                        }
                        let mut disable_dflash = false;
                        if let Some(session) = &mut sequence.dflash {
                            session.observe_tokens(&ids);
                            session.push_history(&ids);
                            if captured.len() < advanced {
                                session.skip_context(advanced - captured.len());
                            }
                            if !captured.is_empty() {
                                if let Err(err) = session.push_context(&captured) {
                                    eprintln!("warning: disabling DFlash2 for sequence {} after context error: {err}", sequence.id);
                                    disable_dflash = true;
                                }
                            }
                        }
                        if disable_dflash {
                            sequence.dflash = None;
                        }
                        if verify {
                            let hits = ids.len().checked_sub(1).filter(|&n| n <= count).ok_or("invalid accepted count")?;
                            matches = hits as i32;
                            self.draft_stats.verified += count;
                            self.draft_stats.accepted += hits;
                            self.draft_stats.replayed += replayed;
                            if let Some(session) = &mut sequence.dflash {
                                if used_tree {
                                    session.observe_tree_verification(count, hits);
                                } else {
                                    session.observe_verification(count, hits);
                                }
                                if replayed == 0 {
                                    session.observe_verify_round(count, hits);
                                }
                                if std::env::var_os("EMLX_DFLASH_DEBUG").is_some() {
                                    eprintln!(
                                        "[df-dbg] pos={} tree={} ver={} acc={} target_ms={:.2} draft_ms={:.2} sharp={:.2} misses={}",
                                        sequence.computed, used_tree, count, hits,
                                        target_ms.unwrap_or(-1.0), session.debug_draft_ms(), session.debug_sharp(), misses_delta
                                    );
                                }
                            }
                            if self.builtin_mtp && count > 0 {
                                sequence.mtp_acc_ewma = 0.7 * sequence.mtp_acc_ewma + 0.3 * (hits as f32);
                            }
                            if count == 0 {
                                // This request couldn't reserve a second Delta state.
                                sequence.resume_drafting = usize::MAX;
                            } else if hits < count && self.dflash.is_none() && !self.builtin_mtp {
                                sequence.resume_drafting = sequence.computed + ids.len() + count;
                            } else if mtp_eviction_backoff(
                                self.builtin_mtp,
                                self.checkpoint.has_deepseek_v41_mtp(),
                                evictions_delta,
                            ) {
                                // Only back off MTP when the bounded expert cache is actively
                                // evicting (thrashing SSD), never during initial cold warm-up.
                                // DeepSeek-V4.1 is exempt because its trained DSparkConfidenceHead
                                // (`tau=0.72`) already dynamically clips low-confidence draft tails
                                // even when streaming experts from SSD.
                                sequence.resume_drafting = sequence.computed + ids.len() + 4;
                            }
                        } else if let Some(session) = &mut sequence.dflash {
                            if plan.scheduled[i] == 1 {
                                session.observe_verify_round(0, 0);
                            }
                        }
                        sequence.computed += advanced;
                        if sequence.computed >= sequence.prompt_len {
                            sequence.prompt_tokens.clear();
                        }
                        let mut publish_clones: Vec<(Vec<u32>, Vec<ImageSpanKey>, Decoder<'a>, Vec<Arc<crate::decoder::PromptSnapshot>>)> = Vec::new();
                        // SSD persistence work collected while `sequence` is borrowed.
                        let mut disk_mid: Vec<(Vec<u32>, Vec<ImageSpanKey>, crate::decoder::StateExport, bool)> = Vec::new();
                        let mut disk_end: Option<(Vec<u32>, Vec<ImageSpanKey>, bool)> = None;
                        if self.prefix_cache_cap > 0 || self.kv_store.is_some() {
                            let ram_snaps = self.prefix_cache_cap > 0;
                            if verify {
                                sequence.fed_tokens.push(chunk_tokens[0]);
                                sequence.fed_tokens.extend_from_slice(&ids[..advanced - 1]);
                            } else {
                                sequence.fed_tokens.extend_from_slice(&chunk_tokens[..advanced]);
                            }
                            if !verify {
                                if !mid_exports.is_empty() && i == first {
                                    for (cp, exp) in mid_exports.drain(..) {
                                        if sequence.fed_tokens.len() >= cp && exp.pos == cp {
                                            let eph = !sequence.disk_checkpoints.contains(&cp);
                                            disk_mid.push((sequence.fed_tokens[..cp].to_vec(), sequence.image_keys.clone(), exp, eph));
                                        }
                                    }
                                }
                                if !mid_snaps.is_empty() && i == first {
                                    for s in mid_snaps.drain(..) {
                                        // A position persisted to SSD needs no RAM rewind copy.
                                        if ram_snaps && !disk_mid.iter().any(|d| d.2.pos == s.pos()) {
                                            push_snapshot(&mut sequence.snapshots, Arc::new(s));
                                        }
                                    }
                                }
                                if !mid_clones.is_empty() && i == first {
                                    for (cp, cloned_dec) in mid_clones.drain(..) {
                                        if sequence.fed_tokens.len() >= cp {
                                            let snaps = sequence
                                                .snapshots
                                                .iter()
                                                .filter(|s| s.pos() <= cp)
                                                .cloned()
                                                .collect();
                                            publish_clones.push((
                                                sequence.fed_tokens[..cp].to_vec(),
                                                sequence.image_keys.clone(),
                                                cloned_dec,
                                                snaps,
                                            ));
                                        }
                                    }
                                }
                                // Capture snapshot at every multi-chunk prefill boundary and at prompt_len!
                                let c = sequence.computed;
                                if self.kv_store.is_some()
                                    && c.saturating_sub(sequence.prefix_offset) >= self.disk_min_tokens
                                    && c <= sequence.prompt_len
                                    && c >= self.disk_min_tokens
                                    && sequence.fed_tokens.len() == c
                                {
                                    let semantic = sequence.disk_checkpoints.contains(&c);
                                    let periodic = sequence.prompt_len >= 2 * self.disk_interval
                                        && c.saturating_sub(sequence.disk_last) >= self.disk_interval
                                        && sequence.prompt_len.saturating_sub(c) >= 1024;
                                    if c == sequence.prompt_len || semantic || periodic {
                                        // Prompt ends stay (next turns that strip reasoning rewind
                                        // here); periodic progress points are superseded.
                                        let keep = semantic || c == sequence.prompt_len;
                                        disk_end = Some((sequence.fed_tokens.clone(), sequence.image_keys.clone(), !keep));
                                    }
                                }
                                let mut took_end_snap = disk_end.is_some();
                                if ram_snaps
                                    && disk_end.is_none()
                                    && sequence.computed > sequence.prefix_offset
                                    && sequence.computed <= sequence.prompt_len
                                    && !sequence.snapshots.iter().any(|s| s.pos() == sequence.computed)
                                {
                                    if let Some(s) = decoder.snapshot_prompt() {
                                        push_snapshot(&mut sequence.snapshots, Arc::new(s));
                                        took_end_snap = true;
                                    }
                                }
                                if took_end_snap && sequence.fed_tokens.len() == sequence.computed {
                                    if let (Some(df), Some(sess)) = (self.dflash, sequence.dflash.as_ref()) {
                                        if sess.fed_and_pending() == sequence.computed {
                                            if let Some(dcp) = Self::snapshot_dflash_session(df, sess) {
                                                let key = dflash_prefix_key(
                                                    &sequence.fed_tokens,
                                                    &[],
                                                    &sequence.image_keys,
                                                    sequence.computed,
                                                );
                                                pending_dflash_snaps.push((key, sequence.computed, dcp));
                                            }
                                        }
                                    }
                                }
                                // If any deferred peer waits at this exact chunk boundary (`computed`),
                                // clone the live prefix state directly into `prefix_cache` now!
                                if self.deferred.iter().any(|d| d.wait_lcp == sequence.computed)
                                    && sequence.fed_tokens.len() == sequence.computed
                                {
                                    if let Some(cloned_dec) = decoder.clone_live() {
                                        let snaps = sequence
                                            .snapshots
                                            .iter()
                                            .filter(|s| s.pos() <= sequence.computed)
                                            .cloned()
                                            .collect();
                                        publish_clones.push((
                                            sequence.fed_tokens.clone(),
                                            sequence.image_keys.clone(),
                                            cloned_dec,
                                            snaps,
                                        ));
                                    }
                                }
                                sequence.pending_checkpoints.retain(|&cp| cp > sequence.computed);
                                trim_entry_snapshots(&mut sequence.snapshots, 6);
                            }
                        }
                        if !disk_mid.is_empty() || disk_end.is_some() {
                            for (toks, keys, exp, eph) in disk_mid {
                                if self.submit_export(&toks, &keys, exp, eph) {
                                    if let Some(seq) = self.sequences.get_mut(&handle) {
                                        seq.disk_last = seq.disk_last.max(toks.len());
                                    }
                                }
                            }
                            if let Some((toks, keys, eph)) = disk_end {
                                let ok = self.persist_to_disk(&mut decoder, &toks, &keys, eph);
                                let ram_snaps = self.prefix_cache_cap > 0;
                                let seq = self.sequences.get_mut(&handle).ok_or("scheduled decoder disappeared")?;
                                if ok {
                                    seq.disk_last = seq.disk_last.max(toks.len());
                                } else if ram_snaps && !seq.snapshots.iter().any(|s| s.pos() == toks.len()) {
                                    if let Some(s) = decoder.snapshot_prompt() {
                                        push_snapshot(&mut seq.snapshots, Arc::new(s));
                                        trim_entry_snapshots(&mut seq.snapshots, 6);
                                    }
                                }
                            }
                        }
                        let sequence = self.sequences.get_mut(&handle).ok_or("scheduled decoder disappeared")?;
                        let start = sampled.len();
                        sampled.extend(ids.iter().map(|&id| id as i32));
                        sequence.pending_tree = None;
                        if !ids.is_empty() && plan.num_draft_tokens_next > 0 && sequence.computed >= sequence.resume_drafting {
                            let req = self.core.request(handle).ok_or("scheduled request disappeared")?;
                            let remaining = (req.max_tokens - req.num_output()).max(0) as usize;
                            let cap = (plan.num_draft_tokens_next as usize)
                                .min(remaining.saturating_sub(ids.len() + 1))
                                .min(decoder.context_limit().saturating_sub(sequence.computed + 1));
                            // Tool names need a restricted choice per token.
                            let can_draft = sequence.selector.as_ref().is_none_or(|s| !s.in_tool_name());
                            if cap > 0 && can_draft && !sampled[start..].iter().any(|id| self.stop_ids.contains(id)) {
                                let seq_count = self.sequences.len();
                                let sequence = self.sequences.get_mut(&handle).ok_or("scheduled decoder disappeared")?;
                                let tool_open = sequence.selector.as_ref().and_then(TokenSelector::tool_open);
                                let draft_stops = draft_stops(&self.stop_ids, tool_open);
                                if let (Some(df), Some(session)) = (self.dflash, &mut sequence.dflash) {
                                    let anchor = *ids.last().expect("nonempty ids");
                                    let use_tree = seq_count == 1
                                        && cap >= 2
                                        && decoder.supports_tree_verify()
                                        && self.checkpoint.has_native_nax();
                                    if use_tree {
                                        match df.propose_tree(
                                            session, self.checkpoint, &self.head, anchor, cap, &self.stop_ids,
                                        ) {
                                            Ok(tree) => {
                                                // Nodes are topological, so any prefix is a valid tree.
                                                let keep = tree.tokens.iter().skip(1)
                                                    .position(|&id| Some(id) == tool_open)
                                                    .map_or(tree.tokens.len(), |i| i + 1);
                                                if keep >= 2 {
                                                    drafts.extend(tree.tokens[1..keep].iter().map(|&id| id as i32));
                                                    sequence.pending_tree = Some(tree);
                                                }
                                            }
                                            Err(err) => {
                                                eprintln!("warning: skipping DFlash2 tree draft for {}: {err}", sequence.id);
                                            }
                                        }
                                    } else {
                                        // Ultra-sparse MoE (e.g. 256-expert Qwen4) hits bandwidth-saturated
                                        // unique expert explosion at cc>=4 if each sequence also speculates,
                                        // whereas plain batched cc>=4 decode sustains ~2x higher aggregate tok/s.
                                        let is_sparse_moe = !self.checkpoint.is_muse_glimmer()
                                            && !self.checkpoint.is_inkling2_mtp_target();
                                        let eff_cap = if is_sparse_moe && seq_count >= 4 {
                                            0
                                        } else if seq_count >= 2 {
                                            cap.min((16 / seq_count).saturating_sub(1).max(1))
                                        } else {
                                            cap
                                        };
                                        if eff_cap > 0 {
                                            match df.propose(session, self.checkpoint, &self.head, anchor, eff_cap) {
                                                Ok(toks) => {
                                                    drafts.extend(
                                                        toks.into_iter()
                                                            .map(|id| id as i32)
                                                            .take_while(|id| !draft_stops.contains(id)),
                                                    );
                                                }
                                                Err(err) => {
                                                    eprintln!("warning: skipping DFlash2 linear draft for {}: {err}", sequence.id);
                                                }
                                            }
                                        }
                                    }
                                } else if self.builtin_mtp && batch_mtp {
                                    let anchor = *ids.last().expect("nonempty ids");
                                    let eff_cap = if self.checkpoint.has_inkling2_mtp() {
                                        if sequence.mtp_acc_ewma < 0.70 {
                                            cap.min(2)
                                        } else if sequence.mtp_acc_ewma < 1.35 {
                                            cap.min(3)
                                        } else {
                                            cap
                                        }
                                    } else if sequence.mtp_acc_ewma < 0.40 {
                                        cap.min(1)
                                    } else if sequence.mtp_acc_ewma < 1.55 {
                                        cap.min(2)
                                    } else {
                                        cap
                                    };
                                    if eff_cap > 0 {
                                        mtp_pending.push((slot, handle, anchor, eff_cap));
                                    }
                                } else {
                                    let proposed: Vec<i32> = if self.builtin_mtp {
                                        let anchor = *ids.last().expect("nonempty ids");
                                        // Inkling-2 DSpark scales verify width dynamically with EWMA acceptance
                                        // so low-acceptance prose avoids extra unique MoE expert reads while
                                        // high-acceptance code rides the full configured lookahead.
                                        let eff_cap = mtp_effective_cap(
                                            cap,
                                            sequence.mtp_acc_ewma,
                                            self.checkpoint.has_deepseek_v41_mtp(),
                                            self.checkpoint.has_inkling2_mtp(),
                                        );
                                        match decoder.propose_mtp(anchor, eff_cap) {
                                            Ok(toks) => toks.into_iter().map(|id| id as i32).collect(),
                                            Err(err) => {
                                                eprintln!("warning: skipping MTP draft for {}: {err}", sequence.id);
                                                Vec::new()
                                            }
                                        }
                                    } else if sequence.prefix_offset > 0 && !sequence.fed_tokens.is_empty() {
                                        let full: Vec<i32> = sequence.fed_tokens.iter().map(|&t| t as i32).collect();
                                        lookahead::propose(&full, &sampled[start..], cap, self.vocab, self.digits.as_ref())
                                    } else {
                                        lookahead::propose(&req.tokens, &sampled[start..], cap, self.vocab, self.digits.as_ref())
                                    };
                                    drafts.extend(proposed.into_iter().take_while(|id| !draft_stops.contains(id)));
                                }
                            }
                        }
                        let sequence = self.sequences.get_mut(&handle).ok_or("scheduled decoder disappeared")?;
                        sequence.decoder = Some(decoder);
                        for (key, pos, dcp) in pending_dflash_snaps {
                            self.save_dflash_checkpoint(key, pos, dcp);
                        }
                        for (ptoks, pkeys, pdec, psnaps) in publish_clones {
                            self.push_cloned_prefix(ptoks, pkeys, pdec, psnaps);
                        }
                    }
                    Err(error) => {
                        // Finish before commit, which skips removed plan handles.
                        self.core.finish(&[handle], FinishReason::Abort).map_err(|e| e.to_string())?;
                        let sequence = self.sequences.remove(&handle).ok_or("failed sequence disappeared")?;
                        self.ids.remove(&sequence.id);
                        events.push(Event { id: sequence.id, token: None, finished: true, error: Some(error) });
                    }
                }
                offsets.push(i32::try_from(sampled.len()).map_err(|_| "sample offsets exceed i32::MAX")?);
                accepted.push(matches);
                if !batch_mtp {
                    draft_offsets.push(i32::try_from(drafts.len()).map_err(|_| "draft offsets exceed i32::MAX")?);
                }
            }
            if batch_mtp {
                if !mtp_pending.is_empty() {
                    let mut taken: Vec<(usize, u64, Decoder, u32, usize)> = Vec::with_capacity(mtp_pending.len());
                    for (slot, handle, anchor, eff_cap) in mtp_pending {
                        let dec = self.sequences.get_mut(&handle)
                            .and_then(|seq| seq.decoder.take())
                            .ok_or("scheduled decoder disappeared before batched MTP")?;
                        taken.push((slot, handle, dec, anchor, eff_cap));
                    }
                    let batch_res = {
                        let mut batch_refs: Vec<(&mut Decoder, u32, usize)> = taken
                            .iter_mut()
                            .map(|(_, _, dec, anchor, cap)| (dec, *anchor, *cap))
                            .collect();
                        Decoder::propose_mtp_batch(&mut batch_refs)
                    };
                    for ((slot, handle, dec, _, _), res) in taken.into_iter().zip(batch_res) {
                        let (seq_id, tool_open) = if let Some(seq) = self.sequences.get_mut(&handle) {
                            seq.decoder = Some(dec);
                            (seq.id.clone(), seq.selector.as_ref().and_then(TokenSelector::tool_open))
                        } else {
                            (String::new(), None)
                        };
                        let draft_stops = draft_stops(&self.stop_ids, tool_open);
                        match res {
                            Ok(toks) => {
                                row_drafts[slot] = toks.into_iter()
                                    .map(|id| id as i32)
                                    .take_while(|id| !draft_stops.contains(id))
                                    .collect();
                            }
                            Err(err) => {
                                eprintln!("warning: skipping MTP draft for {seq_id}: {err}");
                            }
                        }
                    }
                }
                for row in row_drafts {
                    drafts.extend(row);
                    draft_offsets.push(i32::try_from(drafts.len()).map_err(|_| "draft offsets exceed i32::MAX")?);
                }
            }
            first = last;
        }
        // Empty ranges explicitly clear proposals left from a prior tick.
        let mut output = Output::sampled(&sampled, &offsets);
        if plan.num_draft_tokens_next != 0 || !plan.draft_tokens.is_empty() {
            output.accepted = Some(&accepted);
            output.drafts = Some((&drafts, &draft_offsets));
        }
        let committed = self.core.commit(&plan, &output)
            .map_err(|e| e.to_string())?;
        for (i, &handle) in committed.handles.iter().enumerate() {
            let (seq_id, finished) = {
                let sequence = self.sequences.get(&handle).ok_or("core committed an unknown sequence")?;
                let tokens = committed.tokens_of(i);
                let finished = committed.finish[i] != 0;
                for (j, &token) in tokens.iter().enumerate() {
                    let token = u32::try_from(token).map_err(|_| "core committed a negative token")?;
                    events.push(Event { id: sequence.id.clone(), token: Some(token),
                        finished: finished && j + 1 == tokens.len(), error: None });
                }
                if finished && tokens.is_empty() {
                    events.push(Event { id: sequence.id.clone(), token: None, finished: true, error: None });
                }
                (sequence.id.clone(), finished)
            };
            if finished {
                self.ids.remove(&seq_id);
                if let Some(seq) = self.sequences.remove(&handle) {
                    self.maybe_cache_sequence(seq);
                }
            }
        }
        self.drain_ready_deferred();
        if plan.is_empty() && !self.sequences.is_empty() {
            return Err("core made no progress with live requests".into());
        }
        Ok(events)
    }

    fn ordinary(&self, active: &mut [(&mut Decoder<'a>, &[u32])], emits: Vec<bool>,
                selectors: &mut [Option<TokenSelector>], capture_layers: Option<&[usize]>)
        -> Vec<Result<(Vec<u32>, Vec<Vec<f32>>), String>>
    {
        let history = self.dflash.map_or(usize::MAX, DFlash2::capture_history);
        // Qwen4 can replace a sampled row with a fused top-k draw; other
        // families and unrestricted/tool-name choices still need logits.
        let picks: Vec<bool> = emits.iter().zip(selectors.iter())
            .map(|(&emit, s)| emit && s.as_ref().is_some_and(TokenSelector::needs_logits)).collect();
        let greedy: Vec<bool> = emits.iter().zip(&picks).map(|(&emit, &pick)| emit && !pick).collect();
        let mut logits: Vec<Option<Result<Vec<f32>, String>>> = picks.iter().map(|_| None).collect();
        let prepared = if picks.contains(&true) && active.iter().any(|(decoder, _)| !decoder.returns_hidden()) {
            active.iter_mut().enumerate().map(|(i, row)| {
                if picks[i] {
                    let (end, values, captured) = row.0.logits_capturing(row.1, capture_layers)?;
                    logits[i] = Some(Ok(values));
                    return Ok((end, Vec::new(), captured, None));
                }
                Decoder::forward_chunks_capturing(std::slice::from_mut(row), capture_layers, &greedy[i..=i], history, &mut [])
                    .pop().ok_or("missing decoder row")?
            }).collect()
        } else {
            let mut sampled: Vec<_> = if picks.contains(&true) {
                selectors.iter_mut().zip(&picks).map(|(s, &pick)| s.as_mut().filter(|_| pick)).collect()
            } else { Vec::new() };
            Decoder::forward_chunks_capturing(active, capture_layers, &greedy, history, &mut sampled)
        };
        let (wanted, hidden): (Vec<usize>, Vec<&[f32]>) = prepared.iter().enumerate()
            .filter(|(i, _)| picks[*i] && logits[*i].is_none())
            .filter_map(|(i, row)| row.as_ref().ok().filter(|r| r.3.is_none()).map(|r| (i, r.1.as_slice()))).unzip();
        let project_logits = |xs: &[&[f32]]| self.checkpoint.head_logits(&self.head, self.vocab as usize, xs);
        match project_logits(&hidden) {
            Ok(rows) => for (&i, row) in wanted.iter().zip(rows) { logits[i] = Some(Ok(row)); },
            // Retry only the stateless head to isolate bad rows.
            Err(_) => for (&i, x) in wanted.iter().zip(&hidden) {
                logits[i] = Some(project_logits(&[*x])
                    .and_then(|mut rows| rows.pop().ok_or("missing head output".into())));
            },
        }
        let inputs: Vec<_> = prepared.iter().zip(&greedy).filter_map(|(row, &emit)| {
            let (_, hidden, _, pre_tok) = row.as_ref().ok()?;
            (emit && pre_tok.is_none()).then_some(hidden.as_slice())
        }).collect();
        let project = |xs: &[&[f32]]| self.checkpoint.greedy_head(&self.head, self.vocab as usize, xs);
        let rows: Vec<_> = if inputs.is_empty() {
            Vec::new()
        } else {
            match project(&inputs) {
                Ok(tokens) => tokens.into_iter().map(Ok).collect(),
                Err(error) if inputs.len() == 1 => vec![Err(error)],
                // Retry only the stateless head to isolate bad rows.
                Err(_) => inputs.iter().map(|x| project(&[*x])
                    .and_then(|mut ids| ids.pop().ok_or("missing greedy head output".into()))).collect(),
            }
        };
        let mut rows = rows.into_iter();
        prepared.into_iter().zip(active).zip(emits).zip(selectors).zip(logits)
            .map(|((((row, (decoder, _)), emit), selector), logits)| {
            let (end, _, captured, pre_tok) = row?;
            let tokens = if !emit {
                Vec::new()
            } else if let (Some(selector), Some(logits)) = (selector, logits) {
                vec![selector.pick(&logits?)?]
            } else if let Some(tok) = pre_tok {
                vec![tok]
            } else {
                vec![rows.next().ok_or("missing projected row")??]
            };
            decoder.finish_advance(end);
            Ok((tokens, captured))
        }).collect()
    }

    #[allow(clippy::too_many_arguments)]
    fn ordinary_with_checkpoints(
        &self,
        decoder: &mut Decoder<'a>,
        tokens: &[u32],
        start_pos: usize,
        fed_prefix: &[u32],
        image_keys: &[ImageSpanKey],
        emit: bool,
        selectors: &mut [Option<TokenSelector>],
        capture_layers: Option<&[usize]>,
        checkpoints: &[usize],
        clone_at: &[usize],
        disk_at: &[usize],
        snaps_out: &mut Vec<crate::decoder::PromptSnapshot>,
        exports_out: &mut Vec<(usize, crate::decoder::StateExport)>,
        clones_out: &mut Vec<(usize, Decoder<'a>)>,
        dflash_caps_out: &mut Vec<(usize, Vec<Vec<f32>>)>,
    ) -> Result<(Vec<u32>, Vec<Vec<f32>>), String> {
        let mut captured_all = Vec::new();
        let mut rel = 0usize;
        for &cp in checkpoints {
            let next_rel = cp - start_pos;
            let sub = &tokens[rel..next_rel];
            let splits_image = image_keys.iter().any(|k| k.start < cp && k.start + k.n_tokens > cp);
            let want_snap = !splits_image
                && (disk_at.contains(&cp) || self.prefix_cache_cap > 0 || clone_at.contains(&cp));
            // Capture trailing DFlash2 features at saved checkpoints too so RAM/SSD
            // rewinds restore the exact same draft context window as a cold prefill.
            let taps = if want_snap && capture_layers.is_some() {
                capture_layers
            } else if self.checkpoint.config["model_type"] == "qwen4_moe" {
                let history = self.dflash.map_or(usize::MAX, DFlash2::capture_history);
                crate::dflash2::capture_suffix(capture_layers, tokens.len() - next_rel, history)
            } else {
                capture_layers
            };
            let mut res = self.ordinary(&mut [(decoder, sub)], vec![false], &mut [None], taps);
            let (_, cap) = res.pop().ok_or("missing checkpoint sub-chunk output")??;
            // Maintain strict contiguity at the tail: if this sub-chunk skipped
            // earlier positions (fast long-context prefill), drop older captures
            // rather than concatenating across a gap.
            if cap.len() < sub.len() {
                captured_all.clear();
            }
            captured_all.extend(cap);
            if want_snap && capture_layers.is_some() && !captured_all.is_empty() {
                let keep = self.dflash.map_or(0, DFlash2::capture_history);
                let start_cap = captured_all.len().saturating_sub(keep);
                dflash_caps_out.push((cp, captured_all[start_cap..].to_vec()));
            }
            let mut exported = false;
            if disk_at.contains(&cp) && !splits_image {
                if let Some(store) = &self.kv_store {
                    let already = if fed_prefix.len() == start_pos {
                        let mut full = Vec::with_capacity(cp);
                        full.extend_from_slice(fed_prefix);
                        full.extend_from_slice(&tokens[..next_rel]);
                        let keys: Vec<ImageSpanKey> = image_keys
                            .iter()
                            .copied()
                            .filter(|k| k.start + k.n_tokens <= cp)
                            .collect();
                        store.contains(&full, &keys)
                    } else {
                        false
                    };
                    if already {
                        exported = true;
                    } else if store.has_room(self.disk_last_export) {
                        if let Some(exp) = decoder.export_state() {
                            exports_out.push((cp, exp));
                            exported = true;
                        }
                    } else {
                        store.submit_skipped();
                    }
                }
            }
            if self.prefix_cache_cap > 0 && !exported && !splits_image {
                if let Some(snap) = decoder.snapshot_prompt() {
                    snaps_out.push(snap);
                }
            }
            if clone_at.contains(&cp) && !splits_image {
                if let Some(cloned) = decoder.clone_live() {
                    clones_out.push((cp, cloned));
                }
            }
            rel = next_rel;
        }
        let tail = &tokens[rel..];
        let mut res = self.ordinary(&mut [(decoder, tail)], vec![emit], selectors, capture_layers);
        let (ids, cap) = res.pop().ok_or("missing checkpoint tail output")??;
        if cap.len() < tail.len() {
            captured_all.clear();
        }
        captured_all.extend(cap);
        Ok((ids, captured_all))
    }

    fn take_chunk(&mut self, plan: &Plan, i: usize) -> Result<(Decoder<'a>, Vec<u32>), String> {
        let handle = plan.handles[i];
        let start = usize::try_from(plan.computed[i]).map_err(|_| "negative computed position")?;
        let count = usize::try_from(plan.scheduled[i]).map_err(|_| "negative scheduled count")?;
        let drafts = plan.drafts(i);
        let known = count.checked_sub(drafts.len()).ok_or("drafts exceed scheduled tokens")?;
        let end = start.checked_add(known).ok_or("scheduled position overflow")?;
        let request = self.core.request(handle).ok_or("scheduled request disappeared")?;
        let tokens = request.tokens.get(start..end).ok_or("scheduled tokens outside request history")?
            .iter().chain(drafts).map(|&token| u32::try_from(token).map_err(|_| "negative input token"))
            .collect::<Result<Vec<_>, _>>()?;
        let sequence = self.sequences.get_mut(&handle).ok_or("scheduled decoder disappeared")?;
        let mut decoder = match sequence.decoder.take() {
            Some(decoder) => decoder,
            None => {
                let mut d = self.checkpoint.decoder_with_max_model_len(self.max_model_len_override)?;
                if self.builtin_mtp {
                    d.enable_mtp()?;
                }
                d
            }
        };
        if sequence.computed < sequence.prompt_len {
            if let Some(mm) = &sequence.multimodal {
                decoder.set_multimodal(Some(Arc::clone(mm)));
            }
        }
        if let Some(df) = self.dflash {
            if sequence.dflash.is_none() {
                let mut session = df.session()?;
                session.observe_i32(&request.tokens);
                session.push_history_i32(&request.tokens);
                sequence.dflash = Some(session);
            }
        }
        Ok((decoder, tokens))
    }
}

/// Tokens a linear draft must not contain. The token after a tool-call marker needs
/// a restricted choice, so the marker can only be emitted, never verified through.
fn draft_stops(stop_ids: &[i32], tool_open: Option<u32>) -> Vec<i32> {
    stop_ids.iter().copied().chain(tool_open.map(|id| id as i32)).collect()
}

fn push_snapshot(snaps: &mut Vec<Arc<crate::decoder::PromptSnapshot>>, snap: Arc<crate::decoder::PromptSnapshot>) {
    let pos = snap.pos();
    if let Some(existing) = snaps.iter_mut().find(|s| s.pos() == pos) {
        *existing = snap;
        return;
    }
    snaps.push(snap);
    snaps.sort_by_key(|s| s.pos());
}

fn trim_cache_snapshots(cache: &mut VecDeque<PrefixEntry<'_>>) {
    // Bound total rolling snapshots across the prefix cache (<= 12 total -> ~380 MiB max
    // on Mistral 5 GDP) while guaranteeing every cached entry keeps its earliest + latest
    // anchor snapshots (up to 2 per entry) instead of wiping older concurrent entries.
    let n = cache.len();
    if n == 0 {
        return;
    }
    let mut caps = vec![0usize; n];
    let mut rem = 12usize;
    // Pass 1: reserve up to 2 anchor snapshots per entry (newest first).
    for i in (0..n).rev() {
        let want = cache[i].snapshots.len().min(2).min(rem);
        caps[i] = want;
        rem -= want;
    }
    // Pass 2: distribute remaining snapshot budget (up to 6/entry) to newest entries.
    for i in (0..n).rev() {
        if rem == 0 {
            break;
        }
        let extra = cache[i].snapshots.len().min(6).saturating_sub(caps[i]).min(rem);
        caps[i] += extra;
        rem -= extra;
    }
    for (e, cap) in cache.iter_mut().zip(caps) {
        trim_entry_snapshots(&mut e.snapshots, cap);
    }
}

fn trim_entry_snapshots(snaps: &mut Vec<Arc<crate::decoder::PromptSnapshot>>, max_keep: usize) {
    if max_keep == 0 {
        snaps.clear();
        return;
    }
    if snaps.len() <= max_keep {
        return;
    }
    if max_keep == 1 {
        let last = snaps.pop().unwrap();
        snaps.clear();
        snaps.push(last);
        return;
    }
    // Always preserve the earliest snapshot (system + tools boundary) and the most recent
    // (max_keep - 1) snapshots closest to the live conversation tail.
    let first = snaps.remove(0);
    let keep_tail = max_keep - 1;
    let drop_n = snaps.len().saturating_sub(keep_tail);
    snaps.drain(..drop_n);
    snaps.insert(0, first);
}

/// The last multiple of `interval` at least half an interval before `first`. Prompts that
/// share the start of the block share the position, and so the saved file.
fn inner_checkpoint(first: usize, interval: usize) -> Option<usize> {
    let cp = first.checked_sub(interval.div_ceil(2))? / interval * interval;
    (cp > 0).then_some(cp)
}

fn select_prefill_checkpoints(
    raw: &[usize],
    cached_len: usize,
    prompt_len: usize,
    image_keys: &[ImageSpanKey],
) -> Vec<usize> {
    if prompt_len <= cached_len + 2 {
        return Vec::new();
    }
    // On a warm follow-up turn with a tiny new user suffix (<= 64 tokens after a cached
    // prefix >= 256 tokens), avoid splitting the suffix across ticks to take a redundant
    // mid-TTFT GPU KV snapshot just a handful of tokens after `cached_len`.
    if cached_len >= 256 && prompt_len.saturating_sub(cached_len) <= 64 {
        return Vec::new();
    }
    let inside_image = |pos: usize| {
        image_keys
            .iter()
            .any(|k| pos > k.start && pos < k.start + k.n_tokens)
    };
    let min_gap = if prompt_len - cached_len >= 1024 { 256 } else { 1 };
    let semantic: Vec<usize> = {
        let mut v: Vec<usize> = raw
            .iter()
            .copied()
            .filter(|&cp| cp > cached_len && cp < prompt_len && !inside_image(cp))
            .collect();
        v.sort_unstable();
        v.dedup();
        v
    };
    let first_semantic = semantic.first().copied();
    // Always preserve BOTH the boundary right before the final message (e.g. end of the
    // system prompt when tools precede it, or end of prior turn before a short final user
    // message) AND the final semantic boundary when it has >= 4 tail tokens.
    let pre_last_semantic = (semantic.len() >= 2).then(|| semantic[semantic.len() - 2]);
    let last_semantic = semantic
        .last()
        .copied()
        .filter(|&cp| prompt_len.saturating_sub(cp) >= 4);

    let mut cands = semantic;
    // Add periodic 4096-token checkpoints for huge unsegmented spans (starting AFTER
    // `first_semantic` when present so the system+tools boundary stays `snapshots[0]` and
    // is never evicted across turns; if there are no semantic boundaries, cover the whole prompt).
    let periodic_start = first_semantic.unwrap_or(cached_len);
    if prompt_len.saturating_sub(periodic_start) >= 8192 {
        let mut p = ((periodic_start / 4096) + 1) * 4096;
        while p + 1024 < prompt_len {
            if !inside_image(p) && !cands.iter().any(|&c| c.abs_diff(p) < 1024) {
                cands.push(p);
            }
            p += 4096;
        }
    }
    cands.sort_unstable();
    cands.dedup();
    if cands.is_empty() {
        return cands;
    }
    // Enforce minimum sub-chunk spacing while always keeping first, pre-last and last anchors.
    let mut spaced = Vec::with_capacity(cands.len());
    for cp in cands {
        let is_anchor = Some(cp) == first_semantic
            || Some(cp) == pre_last_semantic
            || Some(cp) == last_semantic;
        if !is_anchor && prompt_len - cached_len >= 1024 {
            if cp.saturating_sub(cached_len) < min_gap || prompt_len.saturating_sub(cp) < min_gap {
                continue;
            }
        }
        if spaced.last().is_none_or(|&prev: &usize| is_anchor || cp.saturating_sub(prev) >= min_gap) {
            spaced.push(cp);
        }
    }
    // Keep at most 5 intermediate checkpoints (plus prompt_len = 6 total):
    // always preserve `first_semantic` (system+tools), a middle point, and the last 3 boundaries.
    if spaced.len() > 5 {
        let first = first_semantic.unwrap_or(spaced[0]);
        let mid = spaced[spaced.len() / 2];
        let tail = &spaced[spaced.len() - 3..];
        let mut out = vec![first];
        if mid > first && mid < tail[0] {
            out.push(mid);
        }
        for &t in tail {
            if t > *out.last().unwrap() {
                out.push(t);
            }
        }
        out
    } else {
        spaced
    }
}

#[inline]
fn mtp_eviction_backoff(
    builtin_mtp: bool,
    is_deepseek_v41_mtp: bool,
    evictions_delta: usize,
) -> bool {
    builtin_mtp && !is_deepseek_v41_mtp && evictions_delta >= 8
}

#[inline]
fn mtp_effective_cap(
    cap: usize,
    mtp_acc_ewma: f32,
    is_deepseek_v41_mtp: bool,
    is_inkling2_mtp: bool,
) -> usize {
    if is_deepseek_v41_mtp {
        // DeepSeek-V4.1's trained DSparkConfidenceHead (`tau=0.72`)
        // dynamically controls the draft horizon; pass full `cap`
        // so EWMA never prematurely clamps DSpark.
        cap
    } else if is_inkling2_mtp {
        if mtp_acc_ewma < 0.70 {
            cap.min(2)
        } else if mtp_acc_ewma < 1.35 {
            cap.min(3)
        } else {
            cap
        }
    } else if mtp_acc_ewma < 0.40 {
        cap.min(1)
    } else if mtp_acc_ewma < 1.55 {
        cap.min(2)
    } else {
        cap
    }
}

#[cfg(test)]
mod tests {
    use super::{inner_checkpoint, mtp_effective_cap, mtp_eviction_backoff};

    #[test]
    fn matching_placeholder_ids_do_not_allow_partial_or_changed_image_reuse() {
        use super::{ImageSpanKey, multimodal_lcp};
        let ids = [1, 2, 3, 4, 4, 4, 5, 4, 4, 6];
        let first = ImageSpanKey { start: 3, n_tokens: 3, hash: 11 };
        let second = ImageSpanKey { start: 7, n_tokens: 2, hash: 12 };
        let changed = ImageSpanKey { hash: 13, ..second };
        let both = [first, second];
        assert_eq!(multimodal_lcp(&ids, &both, &ids, &[first, changed]), second.start);
        assert_eq!(multimodal_lcp(&ids, &both, &ids, &[]), first.start);
        assert_eq!(multimodal_lcp(&ids, &both, &ids[..5], &both), first.start);
        assert_eq!(multimodal_lcp(&ids, &both, &ids, &both), ids.len());
    }

    #[test]
    fn inner_checkpoint_stays_on_the_grid_and_clear_of_the_boundary() {
        assert_eq!(inner_checkpoint(28_820, 4096), Some(24_576));
        // Slightly different tool lists share one position.
        assert_eq!(inner_checkpoint(29_143, 4096), Some(24_576));
        assert_eq!(inner_checkpoint(6_144, 4096), Some(4_096));
        assert_eq!(inner_checkpoint(6_143, 4096), None);
        assert_eq!(inner_checkpoint(0, 4096), None);
    }

    #[test]
    fn deepseek_v41_mtp_exempt_from_eviction_backoff_and_ewma_clamp() {
        // DeepSeek-V4.1 streams experts on 64 GiB Macs (100-400 evictions per verify pass):
        // must NEVER trigger 4-token eviction backoff.
        for ev in [0usize, 7, 8, 50, 400] {
            assert!(
                !mtp_eviction_backoff(true, true, ev),
                "DeepSeek-V4.1 must never back off MTP on evictions_delta={ev}"
            );
        }
        // Non-DeepSeek-V4.1 builtin MTP still backs off when evictions_delta >= 8.
        assert!(!mtp_eviction_backoff(true, false, 7));
        assert!(mtp_eviction_backoff(true, false, 8));
        assert!(mtp_eviction_backoff(true, false, 128));
        assert!(!mtp_eviction_backoff(false, false, 128));

        // DeepSeek-V4.1 always passes full `cap` regardless of EWMA so DSparkConfidenceHead controls horizon.
        for ewma in [0.0f32, 0.1, 0.39, 0.7, 1.2, 2.0, 4.0] {
            assert_eq!(mtp_effective_cap(5, ewma, true, false), 5);
            assert_eq!(mtp_effective_cap(4, ewma, true, false), 4);
        }
        // Inkling-2 and generic MTP keep their EWMA clamping tiers.
        assert_eq!(mtp_effective_cap(5, 0.2, false, true), 2);
        assert_eq!(mtp_effective_cap(5, 1.0, false, true), 3);
        assert_eq!(mtp_effective_cap(5, 1.8, false, true), 5);
        assert_eq!(mtp_effective_cap(5, 0.2, false, false), 1);
        assert_eq!(mtp_effective_cap(5, 1.0, false, false), 2);
        assert_eq!(mtp_effective_cap(5, 2.0, false, false), 5);
    }
}
