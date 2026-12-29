//! Selected-expert read-ahead. Keys identify immutable projections for this cache's lifetime.
//! Payload reservations include queued, loading and completed entries. Caller-held `Rc`s,
//! allocator overhead and metadata are outside that budget. No routing or prediction occurs.

use crate::linear::{ExpertBuffer, FreeSlabSlices, Linear, Packed, Slab};
use half::{bf16, f16};
use std::collections::HashMap;
use std::ffi::c_void;
use std::rc::Rc;
use std::fs::File;
use std::ops::Range;
use std::os::unix::fs::FileExt;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::thread::{self, JoinHandle};

static NEXT_CACHE_ID: AtomicU64 = AtomicU64::new(1);

#[derive(Debug, Copy, Clone, Default)]
pub struct ExpertStats {
    /// Successful gets after an entry's first delivery (not duplicate prefetches).
    pub hits: usize,
    /// Absent-key prefetches, including budget/empty bypasses; gets do not double count.
    pub misses: usize,
    /// Bytes in successfully completed range reads, including subsequently evicted data.
    pub bytes_read: usize,
    pub evictions: usize,
    /// Completed payloads owned by the cache, including unread worker results.
    pub resident_bytes: usize,
}

#[derive(Default)]
struct Shared {
    stopping: AtomicBool,
    bytes_read: AtomicUsize,
    resident: AtomicUsize,
}

#[derive(Debug)]
pub(crate) enum Payload {
    Host(Vec<u8>),
    Metal(ExpertBuffer),
}

impl Payload {
    pub(crate) fn packed(&self) -> Option<&Packed> {
        match self { Self::Host(_) => None, Self::Metal(buffer) => Some(buffer.packed()) }
    }
}

impl std::ops::Deref for Payload {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        match self { Self::Host(v) => v, Self::Metal(buffer) => buffer.bytes() }
    }
}

type Loaded = Result<Payload, String>;

struct Job {
    ranges: Vec<(usize, Range<usize>, usize)>,
    bytes: usize,
    storage: Option<ExpertBuffer>,
    lane_bytes: usize,
    /// Convert F16 scale/bias spans to BF16 in place after reading (2->2 bytes).
    conv_f16: bool,
    result: mpsc::Sender<Loaded>,
}

enum State {
    Pending(mpsc::Receiver<Loaded>),
    Ready(Rc<Payload>),
    Failed(String),
}

const LRU_NONE: u32 = u32::MAX;
const LFU_DECAY_INTERVAL: u64 = 65_536;
const LFU_SAMPLE_WINDOW: usize = 16;

#[cfg(target_os = "macos")]
fn configure_expert_reader_fd(f: &File, nocache: bool) {
    use std::os::unix::io::AsRawFd;
    unsafe extern "C" {
        fn fcntl(fd: i32, cmd: i32, ...) -> i32;
    }
    const F_RDAHEAD: i32 = 45;
    const F_NOCACHE: i32 = 48;
    let fd = f.as_raw_fd();
    // Always disable sequential read-ahead on random-access decode FDs so adjacent unused
    // experts don't waste NVMe bandwidth. Leave `F_NOCACHE=0` by default (opt-in via
    // `EMLX_EXPERT_NOCACHE=1`): on macOS APFS, unaligned SafeTensors `scales`/`biases`
    // preads run ~15-20% faster without `F_NOCACHE` AND clean reclaimable UBC pages act
    // as a free zero-swap L2 victim cache in spare RAM!
    unsafe {
        let _ = fcntl(fd, F_RDAHEAD, 0);
        if nocache {
            let _ = fcntl(fd, F_NOCACHE, 1);
        }
    }
}

#[cfg(not(target_os = "macos"))]
fn configure_expert_reader_fd(_f: &File, _nocache: bool) {}

/// Compact hot intrusive LRU metadata kept separate from cold `Entry` payloads
/// so per-token `touch` bursts stay L1/L2-resident without changing eviction order.
#[derive(Clone, Copy)]
struct LruNode {
    bytes: usize,
    prev: u32,
    next: u32,
    segment: u8,
    delivered: bool,
    freq: u16,
}

struct Entry {
    key: String,
    expert: usize,
    bytes: usize,
    slab_id: Option<usize>,
    freq_id: u16,
    state: State,
}

#[derive(Clone, Copy)]
struct Queue {
    head: u32,
    tail: u32,
    bytes: usize,
}

impl Default for Queue {
    fn default() -> Self {
        Self { head: LRU_NONE, tail: LRU_NONE, bytes: 0 }
    }
}

pub(crate) const MAX_RESIDENT_EXPERTS: usize = 512;

/// Byte-weighted segmented LRU: first-use entries are probationary; true reuse
/// protects entries from one-pass scans. Intrusive slot lists avoid hot-path scans.
pub(crate) struct ExpertCache {
    id: u64,
    key_generations: HashMap<String, u64>,
    index: HashMap<String, HashMap<usize, usize>>,
    ready_addrs: HashMap<String, Box<[(u64, u32); MAX_RESIDENT_EXPERTS]>>,
    ready_slots: HashMap<String, Box<[u32; MAX_RESIDENT_EXPERTS]>>,
    entries: Vec<Option<Entry>>,
    lru: Vec<LruNode>,
    free: Vec<usize>,
    queues: [Queue; 2],
    budget: usize,
    reserved: usize,
    file_count: usize,
    sender: Option<mpsc::SyncSender<Job>>,
    workers: Vec<JoinHandle<()>>,
    shared: Arc<Shared>,
    counters: ExpertStats,
    resume_at_hit: usize,
    slab_bytes: usize,
    slabs: Vec<Arc<Slab>>,
    slab_handles: Vec<*mut c_void>,
    slab_cursors: Vec<usize>,
    slab_live: Vec<usize>,
    slab_elem_bytes: Vec<usize>,
    free_slices: std::collections::BTreeMap<usize, Vec<(usize, usize)>>,
    free_return: FreeSlabSlices,
    has_unslabbed: bool,
    pinned_prefix: Option<String>,
    use_lfu: bool,
    freq_ids: HashMap<String, u16>,
    freq_tables: Vec<Box<[u16; MAX_RESIDENT_EXPERTS]>>,
    freq_weights: Vec<u16>,
    freq_ops: u64,
    class_bytes: HashMap<usize, usize>,
}

impl ExpertCache {
    pub(crate) fn new(files: Vec<File>, budget: usize) -> Result<Self, String> {
        let nocache_env = std::env::var("EMLX_EXPERT_NOCACHE").ok();
        let enable_nocache = budget >= (64 << 20)
            && nocache_env.as_deref() == Some("1");
        if budget >= (64 << 20) {
            for f in &files {
                configure_expert_reader_fd(f, enable_nocache);
            }
        }
        let file_count = files.len();
        let chan_cap = if budget >= (256 << 20) { 2048 } else { 256 };
        let (sender, receiver) = mpsc::sync_channel::<Job>(chan_cap);
        let shared = Arc::new(Shared::default());
        let files = Arc::new(files);
        let receiver = Arc::new(Mutex::new(receiver));
        let n_workers = if budget >= (256 << 20) && file_count > 0 {
            thread::available_parallelism().map(|n| n.get()).unwrap_or(12).clamp(4, 16)
        } else if budget > 0 && file_count > 0 {
            4
        } else {
            1
        };
        let mut workers = Vec::with_capacity(n_workers);
        for wi in 0..n_workers {
            let worker_shared = shared.clone();
            let worker_files = files.clone();
            let worker_rx = receiver.clone();
            let handle = thread::Builder::new()
                .name(format!("expert-reader-{wi}"))
                .spawn(move || loop {
                    let mut job = {
                        let Ok(rx) = worker_rx.lock() else { break };
                        match rx.recv() {
                            Ok(job) => job,
                            Err(_) => break,
                        }
                    };
                    let result = read_job(&worker_files, &mut job, &worker_shared);
                    let resident = if result.is_ok() { job.bytes } else { 0 };
                    worker_shared.resident.fetch_add(resident, Ordering::Relaxed);
                    if job.result.send(result).is_err() {
                        worker_shared.resident.fetch_sub(resident, Ordering::Relaxed);
                    }
                })
                .map_err(|error| format!("spawn expert reader: {error}"))?;
            workers.push(handle);
        }
        let slab_bytes = if budget >= 16 << 30 { 256 << 20 }
            else if budget >= 256 << 20 { 128 << 20 }
            else if budget >= 64 << 20 { 64 << 20 }
            else { 0 };
        let use_lfu = budget >= (256 << 20);
        Ok(Self {
            id: NEXT_CACHE_ID.fetch_add(1, Ordering::Relaxed),
            key_generations: HashMap::new(),
            index: HashMap::new(), ready_addrs: HashMap::new(), ready_slots: HashMap::new(),
            entries: Vec::new(), lru: Vec::new(), free: Vec::new(),
            queues: [Queue::default(), Queue::default()], budget, reserved: 0,
            file_count, sender: Some(sender), workers, shared,
            counters: ExpertStats::default(), resume_at_hit: 0,
            slab_bytes, slabs: Vec::new(), slab_handles: Vec::new(),
            slab_cursors: Vec::new(), slab_live: Vec::new(), slab_elem_bytes: Vec::new(),
            free_slices: std::collections::BTreeMap::new(), free_return: Arc::new(Mutex::new(Vec::new())),
            has_unslabbed: false,
            pinned_prefix: None,
            use_lfu,
            freq_ids: HashMap::new(),
            freq_tables: Vec::new(),
            freq_weights: Vec::new(),
            freq_ops: 0,
            class_bytes: HashMap::new(),
        })
    }

    #[inline]
    fn protected_target(&self) -> usize {
        if self.budget >= (30 << 30) {
            // Keep >= 7.5 GiB (~485 experts) or 25% of budget in probationary on 30+ GiB caches
            // while preserving full 75% protected core on 24 GiB caches (no 2 GiB hot-core loss!).
            let prob_floor = (self.budget / 4).max(7_500_000_000usize.min(self.budget / 3));
            self.budget.saturating_sub(prob_floor)
        } else {
            self.budget - self.budget / 4
        }
    }

    #[inline]
    fn key_freq_weight(key: &str) -> u16 {
        // DSpark/MTP routed experts are shared across all draft tokens and small (~2–6.7 GiB total);
        // weighting their accesses keeps hot MTP experts RAM-resident with zero SSD drafting stalls.
        if key.contains(".mtp.") || key.starts_with("mtp.") { 4 } else { 1 }
    }

    #[inline]
    fn get_or_alloc_freq_id(&mut self, key: &str) -> u16 {
        if let Some(&id) = self.freq_ids.get(key) {
            return id;
        }
        let id = self.freq_tables.len();
        if id >= u16::MAX as usize {
            return u16::MAX;
        }
        let id_u16 = id as u16;
        self.freq_ids.insert(key.to_owned(), id_u16);
        self.freq_tables.push(Box::new([0u16; MAX_RESIDENT_EXPERTS]));
        self.freq_weights.push(Self::key_freq_weight(key));
        id_u16
    }

    fn decay_frequencies(&mut self) {
        for table in &mut self.freq_tables {
            for v in table.iter_mut() {
                *v >>= 1;
            }
        }
        for node in &mut self.lru {
            node.freq >>= 1;
        }
    }

    fn bump_freq_key(&mut self, key: &str, expert: usize, delta: u16) -> (u16, u16) {
        if !self.use_lfu || expert >= MAX_RESIDENT_EXPERTS {
            return (u16::MAX, 0);
        }
        self.freq_ops = self.freq_ops.wrapping_add(1);
        if self.freq_ops.is_multiple_of(LFU_DECAY_INTERVAL) {
            self.decay_frequencies();
        }
        let fid = self.get_or_alloc_freq_id(key);
        if fid == u16::MAX {
            return (u16::MAX, delta);
        }
        let table = &mut self.freq_tables[fid as usize];
        let next = table[expert].saturating_add(delta);
        table[expert] = next;
        (fid, next)
    }

    #[inline]
    fn bump_freq_slot(&mut self, slot: usize) {
        if !self.use_lfu {
            return;
        }
        self.freq_ops = self.freq_ops.wrapping_add(1);
        if self.freq_ops.is_multiple_of(LFU_DECAY_INTERVAL) {
            self.decay_frequencies();
        }
        if let Some(entry) = self.entries[slot].as_ref() {
            let expert = entry.expert;
            let fid = entry.freq_id as usize;
            if expert < MAX_RESIDENT_EXPERTS && fid < self.freq_tables.len() {
                let w = self.freq_weights[fid];
                let table = &mut self.freq_tables[fid];
                let next = table[expert].saturating_add(w);
                table[expert] = next;
                self.lru[slot].freq = next;
            }
        }
    }

    /// Record prefill routing frequency for an expert plane so TinyLFU immediately
    /// knows true Zipf hotness from token 0 without waiting for decode warm-up.
    pub(crate) fn record_prefill_freq(&mut self, key: &str, expert: usize, hits: u16) {
        if !self.use_lfu || expert >= MAX_RESIDENT_EXPERTS || hits == 0 {
            return;
        }
        let (_, next) = self.bump_freq_key(key, expert, hits);
        if let Some(slot) = self.lookup(key, expert) {
            self.lru[slot].freq = next;
        }
    }

    pub(crate) fn record_bytes_read(&self, bytes: usize) {
        self.shared.bytes_read.fetch_add(bytes, Ordering::Relaxed);
    }

    /// Zero-IO direct insertion of a staged expert plane into a `slab_bytes`-bucketed Metal slab slice
    /// (allows padded multi-class JANGT/JANGH planes to share fixed-bucket slabs cleanly).
    pub(crate) fn insert_preloaded_padded(
        &mut self,
        key: &str,
        expert: usize,
        data: &[u8],
        slab_bytes: usize,
        gpu: &Linear,
        freq_hits: u16,
        promote: bool,
    ) -> Result<bool, String> {
        let bytes = slab_bytes;
        if expert >= MAX_RESIDENT_EXPERTS || data.is_empty() || bytes < data.len() || bytes > self.budget {
            return Ok(false);
        }
        if let Some(slot) = self.lookup(key, expert) {
            if freq_hits > 0 {
                let (_, next) = self.bump_freq_key(key, expert, freq_hits);
                self.lru[slot].freq = next;
            }
            if promote {
                self.promote_hot(key, expert);
            }
            return Ok(true);
        }
        if self.slab_bytes == 0 || !bytes.is_multiple_of(256) || bytes > self.slab_bytes {
            return Ok(false);
        }
        let prefer_bytes = self.preferred_evict_bytes(key, bytes);
        while self.reserved > self.budget.saturating_sub(bytes) {
            let Some(victim) = self.pick_eviction_victim_for(prefer_bytes) else { return Ok(false) };
            let result = self.resolve(victim);
            let _old = self.remove(victim);
            self.counters.evictions += 1;
            result?;
        }
        let (mut storage, os_failed) = self.alloc_slab_slice(gpu, bytes);
        if storage.is_none() && !self.slabs.is_empty() {
            if os_failed {
                let slab_cap = self.slabs.len().saturating_mul(self.slab_bytes);
                self.clamp_budget(slab_cap);
            }
            if !os_failed
                && self.class_bytes.get(&bytes).copied().unwrap_or(0)
                    >= self.class_soft_cap(key, bytes)
            {
                if let Some(victim) = self.pick_eviction_victim_for(Some(bytes)) {
                    let res = self.resolve(victim);
                    let old = self.remove(victim);
                    self.counters.evictions += 1;
                    res?;
                    if let Some(Payload::Metal(buf)) = old.filter(|p| p.len() == bytes) {
                        storage = Some(buf);
                    }
                }
            }
            if storage.is_none() {
                storage = self.reclaim_slab_for(key, bytes)?;
            }
            if bytes > self.budget {
                return Ok(false);
            }
            while self.reserved > self.budget.saturating_sub(bytes) {
                let Some(victim) = self.pick_eviction_victim_for(prefer_bytes) else {
                    return Ok(false);
                };
                let result = self.resolve(victim);
                let _old = self.remove(victim);
                self.counters.evictions += 1;
                result?;
            }
        }
        let Some(mut buf) = storage else {
            return Ok(false);
        };
        let dst = buf.bytes_mut();
        dst[..data.len()].copy_from_slice(data);
        if bytes > data.len() {
            dst[data.len()..].fill(0);
        }
        let slab_id = buf.slab_id();
        let payload = Payload::Metal(buf);
        let gpu_addr = payload.packed().map_or(0, |p| p.gpu_addr);
        let p_bytes = payload.packed().map_or(0, |p| p.bytes as u32);
        let slot = self.free.pop().unwrap_or_else(|| {
            self.entries.push(None);
            self.lru.push(LruNode { bytes: 0, prev: LRU_NONE, next: LRU_NONE, segment: 0, delivered: false, freq: 0 });
            self.entries.len() - 1
        });
        let (freq_id, init_freq) = self.bump_freq_key(key, expert, freq_hits.max(Self::key_freq_weight(key)));
        let put_protected = promote
            && self.queues[1].bytes.saturating_add(bytes) <= self.protected_target();
        self.entries[slot] = Some(Entry {
            key: key.to_owned(),
            expert,
            bytes,
            slab_id,
            freq_id,
            state: State::Ready(Rc::new(payload)),
        });
        self.lru[slot] = LruNode {
            bytes,
            prev: LRU_NONE,
            next: LRU_NONE,
            segment: u8::from(put_protected),
            delivered: true,
            freq: init_freq,
        };
        self.index.entry(key.to_owned()).or_default().insert(expert, slot);
        self.ready_slots
            .entry(key.to_owned())
            .or_insert_with(|| Box::new([u32::MAX; MAX_RESIDENT_EXPERTS]))[expert] = slot as u32;
        if gpu_addr != 0 {
            self.ready_addrs
                .entry(key.to_owned())
                .or_insert_with(|| Box::new([(0, 0); MAX_RESIDENT_EXPERTS]))[expert] = (gpu_addr, p_bytes);
        }
        let kg = self.key_generations.entry(key.to_owned()).or_insert(0);
        *kg = kg.wrapping_add(1);
        self.reserved += bytes;
        *self.class_bytes.entry(bytes).or_insert(0) += bytes;
        self.shared.resident.fetch_add(bytes, Ordering::Relaxed);
        self.append(slot);
        Ok(true)
    }

    pub(crate) fn set_pinned_prefix(&mut self, prefix: Option<&str>) {
        self.pinned_prefix = prefix.map(str::to_owned);
    }

    #[inline]
    fn slab_slack_count(&self) -> usize {
        let active_classes = self.class_bytes.values().filter(|&&b| b > 0).count();
        if active_classes >= 3 {
            6
        } else if self.use_lfu {
            4
        } else {
            3
        }
    }

    #[inline]
    fn max_slab_pool_bytes(&self) -> usize {
        self.budget.saturating_add(self.slab_slack_count() * self.slab_bytes)
    }

    /// Soft per-size-class ceiling so MTP experts grow into dedicated slabs up to ~1/9
    /// of budget and mixed-bit backbone classes (e.g. 4-bucket JANGHT1.4) grow freely
    /// until the slab pool fills and then recycle 1-for-1 without 128 MiB slab nukes.
    #[inline]
    fn class_soft_cap(&self, key: &str, bytes: usize) -> usize {
        if key.contains(".mtp.") || key.starts_with("mtp.") {
            (self.budget / 9).clamp(512 << 20, 4 << 30).max(self.slab_bytes)
        } else {
            let _ = bytes;
            let active_classes = self.class_bytes.values().filter(|&&b| b > 0).count();
            if active_classes >= 3 {
                // Multi-class JANGHT backbone: let smaller classes acquire >= 2 slabs
                // before enforcing 1-for-1 same-class recycling under a full pool.
                (2 * self.slab_bytes).min(self.budget / 4).max(self.slab_bytes)
            } else {
                self.slab_bytes
            }
        }
    }

    /// Choose a preferred eviction size class so backbone planes and MTP/mixed-bit classes
    /// recycle their own slab slices 1-for-1 instead of triggering 128 MiB slab nukes,
    /// while letting globally coldest SLRU/LFU entries evict whenever class `bytes` already
    /// has a free slice or slab bump room!
    #[inline]
    fn preferred_evict_bytes(&self, key: &str, bytes: usize) -> Option<usize> {
        if self.slab_bytes == 0 || bytes < (1 << 20) {
            return None;
        }
        let cur_class = self.class_bytes.get(&bytes).copied().unwrap_or(0);
        if key.contains(".mtp.") || key.starts_with("mtp.") {
            if cur_class >= self.class_soft_cap(key, bytes) {
                return Some(bytes);
            }
            return None;
        }
        let active_classes = self.class_bytes.values().filter(|&&b| b > 0).count();
        if active_classes >= 3 {
            // If we already have a free slice of this class or can allocate a new slab
            // without hitting the pool ceiling, let global SLRU/LFU pick the coldest victim
            // so the 4 JANGHT classes self-balance naturally to their true Zipf shares!
            let has_free = self.free_slices.get(&bytes).is_some_and(|v| !v.is_empty());
            let pool_has_room = self.slabs.len().saturating_mul(self.slab_bytes) < self.max_slab_pool_bytes();
            if has_free || pool_has_room {
                return None;
            }
            let has_bump = self.slabs.iter().enumerate().any(|(sid, s)| {
                (self.slab_elem_bytes[sid] == 0 || self.slab_elem_bytes[sid] == bytes)
                    && self.slab_cursors[sid].checked_add(bytes).is_some_and(|end| end <= s.bytes)
            });
            if has_bump {
                return None;
            }
            if cur_class >= self.class_soft_cap(key, bytes) {
                return Some(bytes);
            }
            None
        } else if cur_class >= self.slab_bytes {
            Some(bytes)
        } else {
            None
        }
    }

    fn pick_eviction_victim_for(&self, prefer_bytes: Option<usize>) -> Option<usize> {
        let pin = self.pinned_prefix.as_deref();
        if let Some(want_b) = prefer_bytes {
            if self.use_lfu {
                for seg in 0..2 {
                    let mut cur = self.queues[seg].head;
                    let mut best: Option<(usize, u16)> = None;
                    let mut scanned = 0usize;
                    let mut steps = 0usize;
                    while cur != LRU_NONE && scanned < LFU_SAMPLE_WINDOW && steps < 256 {
                        let slot = cur as usize;
                        cur = self.lru[slot].next;
                        steps += 1;
                        if self.lru[slot].bytes != want_b {
                            continue;
                        }
                        if let Some(p) = pin {
                            if self.entries[slot].as_ref().is_some_and(|e| e.key.starts_with(p)) {
                                continue;
                            }
                        }
                        let f = self.lru[slot].freq;
                        scanned += 1;
                        if best.is_none_or(|(_, bf)| f < bf) {
                            best = Some((slot, f));
                            if f <= 1 {
                                break;
                            }
                        }
                    }
                    if let Some((slot, _)) = best {
                        return Some(slot);
                    }
                }
            }
            for seg in 0..2 {
                let mut cur = self.queues[seg].head;
                while cur != LRU_NONE {
                    let slot = cur as usize;
                    cur = self.lru[slot].next;
                    if self.lru[slot].bytes != want_b {
                        continue;
                    }
                    if let Some(p) = pin {
                        if self.entries[slot].as_ref().is_some_and(|e| e.key.starts_with(p)) {
                            continue;
                        }
                    }
                    return Some(slot);
                }
            }
        }
        if self.use_lfu {
            for seg in 0..2 {
                let mut cur = self.queues[seg].head;
                let mut best: Option<(usize, u16)> = None;
                let mut scanned = 0usize;
                while cur != LRU_NONE && scanned < LFU_SAMPLE_WINDOW {
                    let slot = cur as usize;
                    cur = self.lru[slot].next;
                    if let Some(p) = pin {
                        if self.entries[slot].as_ref().is_some_and(|e| e.key.starts_with(p)) {
                            continue;
                        }
                    }
                    let f = self.lru[slot].freq;
                    scanned += 1;
                    if best.is_none_or(|(_, bf)| f < bf) {
                        best = Some((slot, f));
                        if f <= 1 {
                            break;
                        }
                    }
                }
                if let Some((slot, _)) = best {
                    return Some(slot);
                }
            }
        }
        if let Some(p) = pin {
            for seg in 0..2 {
                let mut cur = self.queues[seg].head;
                while cur != LRU_NONE {
                    let slot = cur as usize;
                    cur = self.lru[slot].next;
                    if let Some(entry) = self.entries[slot].as_ref() {
                        if !entry.key.starts_with(p) {
                            return Some(slot);
                        }
                    }
                }
            }
        }
        let head = if self.queues[0].head != LRU_NONE {
            self.queues[0].head
        } else {
            self.queues[1].head
        };
        (head != LRU_NONE).then_some(head as usize)
    }

    fn pick_demote_victim(&self) -> usize {
        let head = self.queues[1].head as usize;
        if !self.use_lfu {
            return head;
        }
        let tail = self.queues[1].tail;
        let mut cur = self.queues[1].head;
        let mut best = (head, self.lru[head].freq);
        let mut scanned = 0usize;
        while cur != LRU_NONE && cur != tail && scanned < LFU_SAMPLE_WINDOW {
            let slot = cur as usize;
            cur = self.lru[slot].next;
            let f = self.lru[slot].freq;
            scanned += 1;
            if f < best.1 {
                best = (slot, f);
                if f <= 1 {
                    break;
                }
            }
        }
        best.0
    }

    /// The bytes, up to `enough`, that can be read before a plane of the pinned layer has to go.
    pub(crate) fn room_beside_pin(&self, enough: usize) -> usize {
        let pin = self.pinned_prefix.as_deref();
        let mut room = self.budget.saturating_sub(self.reserved);
        for queue in &self.queues {
            let mut cur = queue.head;
            while cur != LRU_NONE && room < enough {
                let slot = cur as usize;
                cur = self.lru[slot].next;
                if self.entries[slot].as_ref().is_some_and(|entry| pin.is_none_or(|pin| !entry.key.starts_with(pin))) {
                    room = room.saturating_add(self.lru[slot].bytes);
                }
            }
        }
        room.min(enough)
    }

    fn drain_returned(&mut self) {
        if let Ok(mut returned) = self.free_return.lock() {
            for (slab_id, off, len) in returned.drain(..) {
                self.free_slices.entry(len).or_default().push((slab_id, off));
                if let Some(live) = self.slab_live.get_mut(slab_id) {
                    *live = live.saturating_sub(1);
                }
            }
        }
    }

    fn reset_empty_slab(&mut self, sid: usize) {
        for slices in self.free_slices.values_mut() {
            slices.retain(|&(s, _)| s != sid);
        }
        self.slab_cursors[sid] = 0;
        self.slab_elem_bytes[sid] = 0;
    }

    fn alloc_slab_slice(&mut self, gpu: &Linear, bytes: usize) -> (Option<ExpertBuffer>, bool) {
        if self.slab_bytes == 0 || bytes > self.slab_bytes || !bytes.is_multiple_of(256) {
            return (None, false);
        }
        self.drain_returned();
        if let Some((slab_id, offset)) = self.free_slices.get_mut(&bytes).and_then(Vec::pop) {
            self.slab_live[slab_id] += 1;
            return (
                Some(ExpertBuffer::from_slab(
                    self.slabs[slab_id].clone(), slab_id, offset, bytes, self.free_return.clone(),
                )),
                false,
            );
        }
        // Prefer size-class matching slabs so backbone 3-bit planes (5.16 MiB) and
        // DSpark MTP MXFP4 planes (6.27 MiB) never fragment each other or trigger
        // full 128 MiB backbone slab reclamation on an MTP miss!
        for sid in (0..self.slabs.len()).rev() {
            let class_ok = self.slab_elem_bytes[sid] == 0 || self.slab_elem_bytes[sid] == bytes;
            if class_ok && self.slab_cursors[sid].checked_add(bytes).is_some_and(|end| end <= self.slabs[sid].bytes) {
                let offset = self.slab_cursors[sid];
                self.slab_cursors[sid] += bytes;
                self.slab_live[sid] += 1;
                if self.slab_elem_bytes[sid] == 0 {
                    self.slab_elem_bytes[sid] = bytes;
                }
                return (
                    Some(ExpertBuffer::from_slab(
                        self.slabs[sid].clone(), sid, offset, bytes, self.free_return.clone(),
                    )),
                    false,
                );
            }
        }
        for sid in 0..self.slabs.len() {
            if self.slab_live[sid] == 0 && bytes <= self.slabs[sid].bytes {
                self.reset_empty_slab(sid);
                self.slab_cursors[sid] = bytes;
                self.slab_live[sid] = 1;
                self.slab_elem_bytes[sid] = bytes;
                return (
                    Some(ExpertBuffer::from_slab(
                        self.slabs[sid].clone(), sid, 0, bytes, self.free_return.clone(),
                    )),
                    false,
                );
            }
        }
        // Before splitting a larger slice from another size class, allocate a dedicated slab
        // for this size class if within the slab pool ceiling (avoids cross-class fragmentation!).
        let per_slab = (self.slab_bytes / bytes).max(1);
        let usable_per_slab = per_slab.saturating_mul(bytes).max(1);
        let max_slabs = self.budget.div_ceil(usable_per_slab).saturating_add(self.slab_slack_count());
        if self.slabs.len() < max_slabs {
            let Some(slab) = gpu.alloc_slab(self.slab_bytes) else {
                return (None, true);
            };
            let slab_id = self.slabs.len();
            self.slab_handles.push(slab.handle_ptr());
            self.slabs.push(slab.clone());
            self.slab_cursors.push(bytes);
            self.slab_live.push(1);
            self.slab_elem_bytes.push(bytes);
            return (
                Some(ExpertBuffer::from_slab(slab, slab_id, 0, bytes, self.free_return.clone())),
                false,
            );
        }
        // Fallback when pool is full: bump-allocate from any slab with tail room, or split a
        // free slice ONLY if it does not belong to another active expert size class (splitting
        // a 6.27 MiB MTP slice into 5.16 MiB + 1.11 MiB dust permanently fragments MTP slabs!).
        for sid in (0..self.slabs.len()).rev() {
            let class_ok = self.slab_elem_bytes[sid] == 0 || self.slab_elem_bytes[sid] == bytes;
            if class_ok && self.slab_cursors[sid].checked_add(bytes).is_some_and(|end| end <= self.slabs[sid].bytes) {
                let offset = self.slab_cursors[sid];
                self.slab_cursors[sid] += bytes;
                self.slab_live[sid] += 1;
                return (
                    Some(ExpertBuffer::from_slab(
                        self.slabs[sid].clone(), sid, offset, bytes, self.free_return.clone(),
                    )),
                    false,
                );
            }
        }
        let split_key = self.free_slices
            .range((bytes + 1)..)
            .find_map(|(&len, list)| {
                let is_active_class = len >= (1 << 20) && self.slab_elem_bytes.contains(&len);
                (!list.is_empty() && !is_active_class).then_some(len)
            });
        if let Some(len) = split_key {
            if let Some((slab_id, offset)) = self.free_slices.get_mut(&len).and_then(Vec::pop) {
                let rem = len - bytes;
                if rem >= 256 {
                    self.free_slices.entry(rem).or_default().push((slab_id, offset + bytes));
                }
                self.slab_live[slab_id] += 1;
                return (
                    Some(ExpertBuffer::from_slab(
                        self.slabs[slab_id].clone(), slab_id, offset, bytes, self.free_return.clone(),
                    )),
                    false,
                );
            }
        }
        (None, false)
    }

    /// Reclaim the coldest full slab (minimizing protected entries and total LFU score)
    /// so mixed plane sizes (e.g. 3-bit routed experts alongside MXFP4 MTP experts) can
    /// carve slab slices under a full cache budget without nuking hot Zipf-protected slabs.
    fn reclaim_slab_for(&mut self, avoid_key: &str, bytes: usize) -> Result<Option<ExpertBuffer>, String> {
        let avoid_prefix = avoid_key.rsplit_once('.').map_or(avoid_key, |(p, _)| p);
        let same_layer = |key: &str| {
            key == avoid_key
                || key.strip_prefix(avoid_prefix).is_some_and(|rest| rest.starts_with('.'))
        };
        let pinned = self.pinned_prefix.clone();
        let mut tried = Vec::new();
        for pass in 0..4 {
            loop {
                // Score every eligible slab in one linear pass over entries so we always
                // reclaim the genuinely coldest slab rather than the first slab that happens
                // to contain a single probationary LRU-head entry alongside 20 hot experts!
                let n_slabs = self.slabs.len();
                let mut ineligible = vec![false; n_slabs];
                let mut prot_cnt = vec![0u32; n_slabs];
                let mut freq_sum = vec![0u64; n_slabs];
                let mut live_cnt = vec![0u32; n_slabs];
                for sid in 0..n_slabs {
                    if bytes > self.slabs[sid].bytes || tried.contains(&sid) {
                        ineligible[sid] = true;
                    }
                }
                for (slot, ent) in self.entries.iter().enumerate() {
                    let Some(entry) = ent.as_ref() else { continue };
                    let Some(sid) = entry.slab_id else { continue };
                    if sid >= n_slabs || ineligible[sid] {
                        continue;
                    }
                    if pass < 3 {
                        if let Some(pin) = pinned.as_deref() {
                            if entry.key.starts_with(pin) {
                                ineligible[sid] = true;
                                continue;
                            }
                        }
                    }
                    if pass == 0 && same_layer(&entry.key) {
                        ineligible[sid] = true;
                        continue;
                    }
                    if pass == 1 && entry.key == avoid_key {
                        ineligible[sid] = true;
                        continue;
                    }
                    live_cnt[sid] += 1;
                    if self.lru[slot].segment == 1 {
                        prot_cnt[sid] += 1;
                    }
                    freq_sum[sid] = freq_sum[sid].saturating_add(self.lru[slot].freq as u64);
                }
                let mut candidate: Option<(usize, u32, u64, u32)> = None;
                for sid in 0..n_slabs {
                    if ineligible[sid] || live_cnt[sid] == 0 {
                        continue;
                    }
                    let score = (prot_cnt[sid], freq_sum[sid], live_cnt[sid]);
                    if candidate.is_none_or(|(_, bp, bf, bl)| score < (bp, bf, bl)) {
                        candidate = Some((sid, score.0, score.1, score.2));
                        if score.0 == 0 && score.1 <= score.2 as u64 {
                            break;
                        }
                    }
                }
                let Some((victim_sid, _, _, _)) = candidate else { break };
                tried.push(victim_sid);
                let slots: Vec<usize> = self.entries.iter().enumerate()
                    .filter_map(|(s, e)| e.as_ref().is_some_and(|e| e.slab_id == Some(victim_sid)).then_some(s))
                    .collect();
                for s in slots {
                    let res = self.resolve(s);
                    let _old = self.remove(s);
                    self.counters.evictions += 1;
                    res?;
                }
                self.drain_returned();
                if self.slab_live[victim_sid] == 0 {
                    self.reset_empty_slab(victim_sid);
                    self.slab_cursors[victim_sid] = bytes;
                    self.slab_live[victim_sid] = 1;
                    self.slab_elem_bytes[victim_sid] = bytes;
                    return Ok(Some(ExpertBuffer::from_slab(
                        self.slabs[victim_sid].clone(), victim_sid, 0, bytes, self.free_return.clone(),
                    )));
                }
            }
        }
        Ok(None)
    }

    fn clamp_budget(&mut self, cap: usize) {
        if self.budget <= cap {
            return;
        }
        self.budget = cap;
        // Rebalance protected SLRU segment down to 3/4 of the clamped budget so
        // probationary headroom stays proportional for scan-mode prefill groups.
        let target = self.budget - self.budget / 4;
        while self.queues[1].bytes > target && self.queues[1].head != self.queues[1].tail {
            let demoted = self.pick_demote_victim();
            self.unlink(demoted);
            self.lru[demoted].segment = 0;
            self.append(demoted);
        }
    }

    pub(crate) fn preflight_slab(&mut self, gpu: &Linear) -> Result<(), String> {
        if self.slab_bytes == 0 {
            return Err("expert cache budget is below the 64 MiB minimum required for slabbed GPU execution".into());
        }
        if self.has_unslabbed {
            return Err("expert cache fell back to unslabbed storage".into());
        }
        if !self.slabs.is_empty() {
            return Ok(());
        }
        if let Some(slab) = gpu.alloc_slab(self.slab_bytes) {
            self.slab_handles.push(slab.handle_ptr());
            self.slabs.push(slab);
            self.slab_cursors.push(0);
            self.slab_live.push(0);
            self.slab_elem_bytes.push(0);
            return Ok(());
        }
        if self.slab_bytes > (64 << 20) {
            if let Some(slab) = gpu.alloc_slab(64 << 20) {
                self.slab_bytes = 64 << 20;
                self.slab_handles.push(slab.handle_ptr());
                self.slabs.push(slab);
                self.slab_cursors.push(0);
                self.slab_live.push(0);
                self.slab_elem_bytes.push(0);
                return Ok(());
            }
        }
        Err(format!(
            "failed to allocate initial {} MiB Metal expert cache slab — lower --expert-cache-mib or close other GPU-heavy apps",
            self.slab_bytes >> 20
        ))
    }

    pub(crate) fn uses_slabs(&self) -> bool {
        self.slab_bytes != 0 && !self.has_unslabbed && !self.slab_handles.is_empty()
    }

    pub(crate) fn slab_enabled(&self) -> bool {
        self.slab_bytes != 0 && !self.has_unslabbed
    }

    pub(crate) fn budget(&self) -> usize {
        self.budget
    }

    /// Discard a cached host-memory fallback entry (slab_id == None) so slab-requiring
    /// callers (e.g. Mistral 5 MTP MXFP4 experts) re-attempt Metal slab allocation on retry.
    pub(crate) fn evict_unslabbed(&mut self, key: &str, expert: usize) -> Result<(), String> {
        let Some(slot) = self.lookup(key, expert) else { return Ok(()) };
        if self.entries[slot].as_ref().is_some_and(|e| e.slab_id.is_none()) {
            let res = self.resolve(slot);
            let _old = self.remove(slot);
            res?;
        }
        Ok(())
    }

    pub(crate) fn slab_handles(&self) -> &[*mut c_void] {
        if self.uses_slabs() { &self.slab_handles } else { &[] }
    }

    pub(crate) fn id(&self) -> u64 { self.id }
    pub(crate) fn key_generation(&self, key: &str) -> u64 {
        self.key_generations.get(key).copied().unwrap_or(0)
    }

    /// Promote an already-resident expert plane into the protected SLRU segment
    /// (respecting the protected budget cap) without inflating hit counters.
    pub(crate) fn promote_hot(&mut self, key: &str, expert: usize) {
        let Some(slot) = self.lookup(key, expert) else { return };
        if !matches!(self.entries[slot].as_ref().map(|e| &e.state), Some(State::Ready(_))) {
            return;
        }
        if self.lru[slot].segment == 1 {
            return;
        }
        self.unlink(slot);
        self.lru[slot].delivered = true;
        self.lru[slot].segment = 1;
        self.append(slot);
        let target = self.protected_target();
        while self.queues[1].bytes > target && self.queues[1].head != self.queues[1].tail {
            let demoted = self.pick_demote_victim();
            self.unlink(demoted);
            self.lru[demoted].segment = 0;
            self.append(demoted);
        }
    }

    pub(crate) fn ready_addrs(&self, key: &str) -> Option<&[(u64, u32); MAX_RESIDENT_EXPERTS]> {
        self.ready_addrs.get(key).map(|b| &**b)
    }

    pub(crate) fn ready_slots(&self, key: &str) -> Option<&[u32; MAX_RESIDENT_EXPERTS]> {
        self.ready_slots.get(key).map(|b| &**b)
    }

    /// Schedule only this selected expert. May wait for queue space or a pending
    /// eviction; its reservation is never released while its worker still allocates.
    /// Existing keys are immutable: repeated prefetches retain their original ranges.
    pub(crate) fn schedule(
        &mut self, key: &str, expert: usize, ranges: Vec<(usize, Range<usize>)>, gpu: Option<(&Linear, bool)>,
        conv_f16: bool,
    ) -> Result<(), String> {
        if self.lookup(key, expert).is_some() {
            return Ok(());
        }
        let mut bytes = 0usize;
        for (file, range) in &ranges {
            if *file >= self.file_count {
                return Err(format!("expert range references missing file {file}"));
            }
            let len = range.end.checked_sub(range.start)
                .ok_or_else(|| "reversed expert range".to_string())?;
            u64::try_from(range.start).map_err(|_| "expert offset exceeds u64".to_string())?;
            bytes = bytes.checked_add(len).ok_or_else(|| "expert byte count overflow".to_string())?;
        }
        self.counters.misses += 1;
        // Empty entries would allow unbounded metadata with no byte charge.
        if bytes == 0 || bytes > self.budget {
            return Ok(());
        }
        // Direct binding is possible only when the concatenated ranges need
        // no internal padding. Supports both 3-range affine (w, s, b) and
        // 2-range MXFP4 (w, s) planes. Tiny or irregular planes keep host staging.
        let direct = match ranges.as_slice() {
            [(_, w), (_, s), (_, b)] if bytes >= 16384 && s.len() == b.len()
                && w.len().is_multiple_of(256) && s.len().is_multiple_of(256) =>
                gpu.map(|(gpu, lanes)| (gpu, w.len(), s.len(), lanes, true)),
            [(_, w), (_, s)] if bytes >= 16384
                && w.len().is_multiple_of(256) && s.len().is_multiple_of(256) =>
                gpu.map(|(gpu, _)| (gpu, w.len(), s.len(), false, false)),
            _ => None,
        };
        let mut storage = None;
        let prefer_bytes = self.preferred_evict_bytes(key, bytes);
        while self.reserved > self.budget - bytes {
            let Some(victim) = self.pick_eviction_victim_for(prefer_bytes) else { break };
            let result = self.resolve(victim);
            let old = self.remove(victim);
            if direct.is_some() && storage.is_none() {
                if let Some(Payload::Metal(buffer)) = old.filter(|payload| payload.len() == bytes) {
                    storage = Some(buffer);
                }
            }
            self.counters.evictions += 1;
            // Don't build indirect tables while the cache is churning. Allow
            // them again after a run of reuse, not after a wall-clock delay.
            self.resume_at_hit = self.counters.hits.saturating_add(128);
            result?;
        }
        let mut os_alloc_failed = false;
        let mut storage = match storage {
            Some(buf) => Some(buf),
            None => match direct {
                Some((gpu, _, _, _, _)) => {
                    let (buf, failed) = self.alloc_slab_slice(gpu, bytes);
                    os_alloc_failed = failed;
                    buf
                }
                None => None,
            },
        };
        // If pool is full and we still have no slice for `bytes`, first try 1-for-1 same-class
        // eviction (e.g. recycle an MTP 6.27 MiB slice when MTP already owns slabs) BEFORE
        // resorting to full 128 MiB slab reclamation!
        if storage.is_none()
            && direct.is_some()
            && self.slab_bytes > 0
            && bytes <= self.slab_bytes
            && bytes.is_multiple_of(256)
            && !self.slabs.is_empty()
        {
            if os_alloc_failed {
                let slab_cap = self.slabs.len().saturating_mul(self.slab_bytes);
                self.clamp_budget(slab_cap);
            }
            if !os_alloc_failed
                && self.class_bytes.get(&bytes).copied().unwrap_or(0)
                    >= self.class_soft_cap(key, bytes)
            {
                if let Some(victim) = self.pick_eviction_victim_for(Some(bytes)) {
                    let res = self.resolve(victim);
                    let old = self.remove(victim);
                    self.counters.evictions += 1;
                    res?;
                    if let Some(Payload::Metal(buf)) = old.filter(|p| p.len() == bytes) {
                        storage = Some(buf);
                    }
                }
            }
            if storage.is_none() {
                storage = self.reclaim_slab_for(key, bytes)?;
            }
            while self.reserved > self.budget.saturating_sub(bytes) {
                let Some(victim) = self.pick_eviction_victim_for(prefer_bytes) else { break };
                let result = self.resolve(victim);
                let _old = self.remove(victim);
                self.counters.evictions += 1;
                result?;
            }
        }
        let storage = storage.or_else(|| direct.and_then(|(gpu, w, p, _, has_bias)| {
            if !has_bias { return None; }
            let buf = gpu.expert_storage(w, p)?;
            if !buf.is_slabbed() { self.has_unslabbed = true; }
            Some(buf)
        }));
        // Never cache a host-memory fallback for MXFP4 GPU-only planes (has_bias == false)
        // when slabbed GPU execution is active; leaving it absent lets callers reclaim and retry.
        if storage.is_none() && self.slab_bytes > 0 && direct.is_some_and(|(_, _, _, _, has_bias)| !has_bias) {
            return Ok(());
        }
        let slab_id = storage.as_ref().and_then(ExpertBuffer::slab_id);
        let lane_bytes = direct.map_or(0, |(_, w, _, lanes, _)| if lanes { w } else { 0 });
        let (result, receiver) = mpsc::channel();
        let slot = self.free.pop().unwrap_or_else(|| {
            self.entries.push(None);
            self.lru.push(LruNode { bytes: 0, prev: LRU_NONE, next: LRU_NONE, segment: 0, delivered: false, freq: 0 });
            self.entries.len() - 1
        });
        let (freq_id, init_freq) = self.bump_freq_key(key, expert, Self::key_freq_weight(key));
        self.entries[slot] = Some(Entry {
            key: key.to_owned(), expert, bytes, slab_id, freq_id, state: State::Pending(receiver),
        });
        self.lru[slot] = LruNode { bytes, prev: LRU_NONE, next: LRU_NONE, segment: 0, delivered: false, freq: init_freq };
        self.index.entry(key.to_owned()).or_default().insert(expert, slot);
        self.reserved += bytes;
        *self.class_bytes.entry(bytes).or_insert(0) += bytes;
        self.append(slot);
        let mut cursor = 0usize;
        let placed: Vec<(usize, Range<usize>, usize)> = ranges
            .into_iter()
            .map(|(file, range)| {
                let len = range.end - range.start;
                let off = cursor;
                cursor += len;
                (file, range, off)
            })
            .collect();
        if self.sender.as_ref().unwrap().send(Job { ranges: placed, bytes, storage, lane_bytes, conv_f16, result }).is_err() {
            self.remove(slot);
            return Err("expert reader stopped before scheduling".into());
        }
        Ok(())
    }

    /// Schedule a multi-range expert plane with explicit destination offsets inside a
    /// `bytes`-sized (256-byte aligned, bucketed) Metal slab slice (used by JANGT/JANGH).
    pub(crate) fn schedule_placed(
        &mut self,
        key: &str,
        expert: usize,
        ranges: Vec<(usize, Range<usize>, usize)>,
        bytes: usize,
        gpu: &Linear,
    ) -> Result<(), String> {
        if self.lookup(key, expert).is_some() {
            return Ok(());
        }
        for &(file, ref range, dst_off) in &ranges {
            if file >= self.file_count {
                return Err(format!("expert range references missing file {file}"));
            }
            let len = range.end.checked_sub(range.start)
                .ok_or_else(|| "reversed expert range".to_string())?;
            u64::try_from(range.start).map_err(|_| "expert offset exceeds u64".to_string())?;
            let end = dst_off.checked_add(len).ok_or_else(|| "placed dst_off overflow".to_string())?;
            if end > bytes {
                return Err(format!("placed expert range [{dst_off}..{end}) exceeds slab bytes {bytes}"));
            }
        }
        self.counters.misses += 1;
        if bytes < 16384 || !bytes.is_multiple_of(256) || bytes > self.budget || self.slab_bytes == 0 || bytes > self.slab_bytes {
            return Ok(());
        }
        let mut storage = None;
        let prefer_bytes = self.preferred_evict_bytes(key, bytes);
        while self.reserved > self.budget - bytes {
            let Some(victim) = self.pick_eviction_victim_for(prefer_bytes) else { break };
            let result = self.resolve(victim);
            let old = self.remove(victim);
            if storage.is_none() {
                if let Some(Payload::Metal(buffer)) = old.filter(|payload| payload.len() == bytes) {
                    storage = Some(buffer);
                }
            }
            self.counters.evictions += 1;
            self.resume_at_hit = self.counters.hits.saturating_add(128);
            result?;
        }
        let mut os_alloc_failed = false;
        let mut storage = match storage {
            Some(buf) => Some(buf),
            None => {
                let (buf, failed) = self.alloc_slab_slice(gpu, bytes);
                os_alloc_failed = failed;
                buf
            }
        };
        if storage.is_none() && !self.slabs.is_empty() {
            if os_alloc_failed {
                let slab_cap = self.slabs.len().saturating_mul(self.slab_bytes);
                self.clamp_budget(slab_cap);
            }
            if !os_alloc_failed
                && self.class_bytes.get(&bytes).copied().unwrap_or(0)
                    >= self.class_soft_cap(key, bytes)
            {
                if let Some(victim) = self.pick_eviction_victim_for(Some(bytes)) {
                    let res = self.resolve(victim);
                    let old = self.remove(victim);
                    self.counters.evictions += 1;
                    res?;
                    if let Some(Payload::Metal(buf)) = old.filter(|p| p.len() == bytes) {
                        storage = Some(buf);
                    }
                }
            }
            if storage.is_none() {
                storage = self.reclaim_slab_for(key, bytes)?;
            }
            while self.reserved > self.budget.saturating_sub(bytes) {
                let Some(victim) = self.pick_eviction_victim_for(prefer_bytes) else { break };
                let result = self.resolve(victim);
                let _old = self.remove(victim);
                self.counters.evictions += 1;
                result?;
            }
        }
        let Some(storage) = storage else {
            return Ok(());
        };
        let slab_id = storage.slab_id();
        let (result, receiver) = mpsc::channel();
        let slot = self.free.pop().unwrap_or_else(|| {
            self.entries.push(None);
            self.lru.push(LruNode { bytes: 0, prev: LRU_NONE, next: LRU_NONE, segment: 0, delivered: false, freq: 0 });
            self.entries.len() - 1
        });
        let (freq_id, init_freq) = self.bump_freq_key(key, expert, Self::key_freq_weight(key));
        self.entries[slot] = Some(Entry {
            key: key.to_owned(), expert, bytes, slab_id, freq_id, state: State::Pending(receiver),
        });
        self.lru[slot] = LruNode { bytes, prev: LRU_NONE, next: LRU_NONE, segment: 0, delivered: false, freq: init_freq };
        self.index.entry(key.to_owned()).or_default().insert(expert, slot);
        self.reserved += bytes;
        *self.class_bytes.entry(bytes).or_insert(0) += bytes;
        self.append(slot);
        if self.sender.as_ref().unwrap().send(Job { ranges, bytes, storage: Some(storage), lane_bytes: 0, conv_f16: false, result }).is_err() {
            self.remove(slot);
            return Err("expert reader stopped before scheduling".into());
        }
        Ok(())
    }

    pub(crate) fn get(&mut self, key: &str, expert: usize) -> Result<Option<Rc<Payload>>, String> {
        let Some(slot) = self.lookup(key, expert) else { return Ok(None) };
        if let Err(error) = self.resolve(slot) {
            self.remove(slot);
            return Err(error);
        }
        self.touch(slot);
        let State::Ready(data) = &self.entries[slot].as_ref().unwrap().state else { unreachable!() };
        Ok(Some(data.clone()))
    }

    /// Scan-resistant resolve/get for large prefill passes:
    /// - Fills the protected SLRU segment (`queues[1]`) up to `target = 3/4 * budget`
    ///   without overshooting, pinning the first `~75%` of layers so repeated large
    ///   prefills hit them at 100% instead of thrashing the whole cache in FIFO order.
    /// - Once `queues[1]` is full, cold scan entries stay in the `25%` probationary
    ///   ring (`queues[0]`) without demoting protected layers.
    pub(crate) fn get_scan(&mut self, key: &str, expert: usize) -> Result<Option<Rc<Payload>>, String> {
        let Some(slot) = self.lookup(key, expert) else { return Ok(None) };
        if let Err(error) = self.resolve(slot) {
            self.remove(slot);
            return Err(error);
        }
        self.touch_scan(slot);
        let State::Ready(data) = &self.entries[slot].as_ref().unwrap().state else { unreachable!() };
        Ok(Some(data.clone()))
    }

    /// Fast path when the caller holds a generation-matched `[gate, up, down]` slot table,
    /// avoiding repeated per-layer `HashMap<String, _>` lookups and stack copies while
    /// preserving exact LRU order.
    pub(crate) fn touch_selected_slots(&mut self, slot_map: &[[u32; 3]; 256], ids: &[u32]) -> Result<(), String> {
        let mut seen = [0u64; 4];
        let mut slots = [[0u32; 3]; 16];
        let mut count = 0usize;
        let mut overflow = false;
        for &id in ids {
            let id = id as usize;
            if id >= 256 { return Err("invalid resident expert ID".into()); }
            let word = &mut seen[id >> 6];
            let bit = 1u64 << (id & 63);
            if (*word & bit) != 0 { continue; }
            *word |= bit;
            let triple = slot_map[id];
            if triple[0] == u32::MAX || triple[1] == u32::MAX || triple[2] == u32::MAX {
                return Err("missing resident expert plane".into());
            }
            if count < slots.len() {
                slots[count] = triple;
                count += 1;
            } else {
                overflow = true;
            }
        }
        if !overflow {
            for &[s0, s1, s2] in &slots[..count] {
                self.touch(s0 as usize);
                self.touch(s1 as usize);
                self.touch(s2 as usize);
            }
            return Ok(());
        }
        seen = [0u64; 4];
        for &id in ids {
            let id = id as usize;
            let word = &mut seen[id >> 6];
            let bit = 1u64 << (id & 63);
            if (*word & bit) != 0 { continue; }
            *word |= bit;
            let [s0, s1, s2] = slot_map[id];
            self.touch(s0 as usize);
            self.touch(s1 as usize);
            self.touch(s2 as usize);
        }
        Ok(())
    }

    // A completed resident submission used only published triples. Resolve
    // the three layer names once and validate the batch before touching LRU
    // order. No read, wait or payload clone is needed for these hits.
    pub(crate) fn touch_selected(&mut self, names: &[String; 3], ids: &[u32]) -> Result<(), String> {
        let fast = names.each_ref().map(|name| self.ready_slots.get(name).map(|b| &**b));
        let mut seen = [0u64; 8];
        let mut slots = Vec::with_capacity(ids.len().min(64));
        if let [Some(p0), Some(p1), Some(p2)] = fast {
            for &id in ids {
                let id = id as usize;
                if id >= MAX_RESIDENT_EXPERTS { return Err("invalid resident expert ID".into()); }
                let word = &mut seen[id >> 6];
                let bit = 1u64 << (id & 63);
                if (*word & bit) != 0 { continue; }
                *word |= bit;
                let (s0, s1, s2) = (p0[id], p1[id], p2[id]);
                if s0 == u32::MAX || s1 == u32::MAX || s2 == u32::MAX {
                    return Err("missing resident expert plane".into());
                }
                slots.push([s0 as usize, s1 as usize, s2 as usize]);
            }
        } else {
            let planes = names.each_ref().map(|name| self.index.get(name));
            for &id in ids {
                let id = id as usize;
                if id >= MAX_RESIDENT_EXPERTS { return Err("invalid resident expert ID".into()); }
                let word = &mut seen[id >> 6];
                let bit = 1u64 << (id & 63);
                if (*word & bit) != 0 { continue; }
                *word |= bit;
                let mut triple = [0usize; 3];
                for (dest, plane) in triple.iter_mut().zip(planes) {
                    *dest = *plane.and_then(|index| index.get(&id)).ok_or("missing resident expert plane")?;
                    if !matches!(self.entries[*dest].as_ref().unwrap().state, State::Ready(_)) {
                        return Err("unpublished resident expert plane".into());
                    }
                }
                slots.push(triple);
            }
        }
        for [s0, s1, s2] in slots {
            self.touch(s0);
            self.touch(s1);
            self.touch(s2);
        }
        Ok(())
    }

    /// Touch LRU entries for a completed 2-plane (e.g. w1/w2) resident MoE layer
    /// supporting up to `MAX_RESIDENT_EXPERTS` (512) experts.
    pub(crate) fn touch_selected_2(&mut self, names: &[String; 2], ids: &[u32]) -> Result<(), String> {
        let fast = names.each_ref().map(|name| self.ready_slots.get(name).map(|b| &**b));
        let mut seen = [0u64; 8];
        let mut slots = Vec::with_capacity(ids.len().min(64));
        if let [Some(p0), Some(p1)] = fast {
            for &id in ids {
                let id = id as usize;
                if id >= MAX_RESIDENT_EXPERTS { return Err("invalid resident expert ID".into()); }
                let word = &mut seen[id >> 6];
                let bit = 1u64 << (id & 63);
                if (*word & bit) != 0 { continue; }
                *word |= bit;
                let (s0, s1) = (p0[id], p1[id]);
                if s0 == u32::MAX || s1 == u32::MAX {
                    return Err("missing resident expert plane".into());
                }
                slots.push([s0 as usize, s1 as usize]);
            }
        } else {
            let planes = names.each_ref().map(|name| self.index.get(name));
            for &id in ids {
                let id = id as usize;
                if id >= MAX_RESIDENT_EXPERTS { return Err("invalid resident expert ID".into()); }
                let word = &mut seen[id >> 6];
                let bit = 1u64 << (id & 63);
                if (*word & bit) != 0 { continue; }
                *word |= bit;
                let mut pair = [0usize; 2];
                for (dest, plane) in pair.iter_mut().zip(planes) {
                    *dest = *plane.and_then(|index| index.get(&id)).ok_or("missing resident expert plane")?;
                    if !matches!(self.entries[*dest].as_ref().unwrap().state, State::Ready(_)) {
                        return Err("unpublished resident expert plane".into());
                    }
                }
                slots.push(pair);
            }
        }
        for [s0, s1] in slots {
            self.touch(s0);
            self.touch(s1);
        }
        Ok(())
    }

    #[inline]
    fn touch(&mut self, slot: usize) {
        let node = self.lru[slot];
        if node.delivered {
            self.bump_freq_slot(slot);
        }
        if node.delivered && node.segment == 1 {
            self.counters.hits += 1;
            let slot_u32 = slot as u32;
            let tail = self.queues[1].tail;
            if tail == slot_u32 { return; }
            let (prev, next) = (node.prev, node.next);
            if prev != LRU_NONE { self.lru[prev as usize].next = next; }
            else { self.queues[1].head = next; }
            if next != LRU_NONE { self.lru[next as usize].prev = prev; }
            self.lru[tail as usize].next = slot_u32;
            self.lru[slot].prev = tail;
            self.lru[slot].next = LRU_NONE;
            self.queues[1].tail = slot_u32;
            return;
        }
        self.unlink(slot);
        let entry = &mut self.lru[slot];
        if entry.delivered {
            self.counters.hits += 1;
            entry.segment = 1;
        }
        entry.delivered = true;
        self.append(slot);
        // Leave probation headroom without penalizing a single large reused projection.
        let target = self.protected_target();
        while self.queues[1].bytes > target && self.queues[1].head != self.queues[1].tail {
            let demoted = self.pick_demote_victim();
            self.unlink(demoted);
            self.lru[demoted].segment = 0;
            self.append(demoted);
        }
    }

    #[inline]
    fn touch_scan(&mut self, slot: usize) {
        let node = self.lru[slot];
        if node.delivered {
            self.counters.hits += 1;
            self.bump_freq_slot(slot);
        }
        if node.segment == 1 {
            self.lru[slot].delivered = true;
            let slot_u32 = slot as u32;
            let tail = self.queues[1].tail;
            if tail == slot_u32 { return; }
            let (prev, next) = (node.prev, node.next);
            if prev != LRU_NONE { self.lru[prev as usize].next = next; }
            else { self.queues[1].head = next; }
            if next != LRU_NONE { self.lru[next as usize].prev = prev; }
            self.lru[tail as usize].next = slot_u32;
            self.lru[slot].prev = tail;
            self.lru[slot].next = LRU_NONE;
            self.queues[1].tail = slot_u32;
            return;
        }
        let target = self.protected_target();
        self.unlink(slot);
        self.lru[slot].delivered = true;
        if self.queues[1].bytes.saturating_add(node.bytes) <= target {
            self.lru[slot].segment = 1;
        }
        self.append(slot);
    }

    pub(crate) fn stats(&self) -> ExpertStats {
        ExpertStats {
            bytes_read: self.shared.bytes_read.load(Ordering::Relaxed),
            resident_bytes: self.shared.resident.load(Ordering::Relaxed),
            ..self.counters
        }
    }

    pub(crate) fn stable(&self) -> bool {
        self.uses_slabs() || self.counters.hits >= self.resume_at_hit
    }

    /// Clear transient prefill eviction backoff once batched prefill finishes so
    /// immediate post-prefill decode can use indirect GPU routing without waiting
    /// for 128 fallback hits.
    pub(crate) fn clear_eviction_backoff(&mut self) {
        self.resume_at_hit = self.counters.hits;
    }

    pub(crate) fn contains(&self, key: &str, expert: usize) -> bool {
        self.lookup(key, expert).is_some()
    }

    pub(crate) fn is_ready(&self, key: &str, expert: usize) -> bool {
        let Some(slot) = self.lookup(key, expert) else { return false };
        matches!(self.entries[slot].as_ref().map(|e| &e.state), Some(State::Ready(_)))
    }

    // Enumerate only published Metal allocations. No scheduling, LRU touches
    // or waits for unfinished jobs. The borrow locks out eviction until the
    // synchronous command completes and the selected IDs are known.
    pub(crate) fn ready(&self, key: &str) -> impl Iterator<Item = (usize, &Packed)> {
        self.index.get(key).into_iter().flatten().filter_map(|(&id, &slot)| {
            let State::Ready(data) = &self.entries[slot].as_ref()?.state else { return None };
            Some((id, data.packed()?))
        })
    }

    fn lookup(&self, key: &str, expert: usize) -> Option<usize> {
        self.index.get(key)?.get(&expert).copied()
    }

    fn resolve(&mut self, slot: usize) -> Result<(), String> {
        let entry = self.entries[slot].as_mut().unwrap();
        if let State::Pending(receiver) = &entry.state {
            let result = receiver.recv().unwrap_or_else(|_| Err("expert reader disconnected".into()));
            entry.state = match result {
                Ok(data) => {
                    if entry.expert < MAX_RESIDENT_EXPERTS {
                        self.ready_slots
                            .entry(entry.key.clone())
                            .or_insert_with(|| Box::new([u32::MAX; MAX_RESIDENT_EXPERTS]))[entry.expert] = slot as u32;
                        if let Some(p) = data.packed() {
                            if p.gpu_addr != 0 {
                                self.ready_addrs
                                    .entry(entry.key.clone())
                                    .or_insert_with(|| Box::new([(0, 0); MAX_RESIDENT_EXPERTS]))[entry.expert] =
                                    (p.gpu_addr, p.bytes as u32);
                            }
                        }
                    }
                    let kg = self.key_generations.entry(entry.key.clone()).or_insert(0);
                    *kg = kg.wrapping_add(1);
                    State::Ready(Rc::new(data))
                }
                Err(error) => State::Failed(error),
            };
        }
        match &entry.state {
            State::Failed(error) => Err(format!("expert {}[{}]: {error}", entry.key, entry.expert)),
            _ => Ok(()),
        }
    }

    #[inline]
    fn unlink(&mut self, slot: usize) {
        let node = self.lru[slot];
        let (prev, next, segment, bytes) = (node.prev, node.next, node.segment as usize, node.bytes);
        let queue = &mut self.queues[segment];
        if prev != LRU_NONE { self.lru[prev as usize].next = next; }
        else { queue.head = next; }
        if next != LRU_NONE { self.lru[next as usize].prev = prev; }
        else { queue.tail = prev; }
        queue.bytes -= bytes;
    }

    #[inline]
    fn append(&mut self, slot: usize) {
        let slot_u32 = slot as u32;
        let segment = self.lru[slot].segment as usize;
        let bytes = self.lru[slot].bytes;
        let queue = &mut self.queues[segment];
        let tail = queue.tail;
        self.lru[slot].prev = tail;
        self.lru[slot].next = LRU_NONE;
        queue.bytes += bytes;
        if tail != LRU_NONE { self.lru[tail as usize].next = slot_u32; }
        else { queue.head = slot_u32; }
        queue.tail = slot_u32;
    }

    // Pending entries must be resolved first, except when sending the job failed.
    fn remove(&mut self, slot: usize) -> Option<Payload> {
        self.unlink(slot);
        let entry = self.entries[slot].take().unwrap();
        self.reserved -= entry.bytes;
        if let Some(cb) = self.class_bytes.get_mut(&entry.bytes) {
            *cb = cb.saturating_sub(entry.bytes);
        }
        if matches!(entry.state, State::Ready(_)) {
            self.shared.resident.fetch_sub(entry.bytes, Ordering::Relaxed);
        }
        if entry.expert < MAX_RESIDENT_EXPERTS {
            if let Some(table) = self.ready_addrs.get_mut(&entry.key) {
                table[entry.expert] = (0, 0);
            }
            if let Some(table) = self.ready_slots.get_mut(&entry.key) {
                table[entry.expert] = u32::MAX;
            }
        }
        let kg = self.key_generations.entry(entry.key.clone()).or_insert(0);
        *kg = kg.wrapping_add(1);
        let experts = self.index.get_mut(&entry.key).unwrap();
        experts.remove(&entry.expert);
        if experts.is_empty() {
            self.index.remove(&entry.key);
            self.ready_addrs.remove(&entry.key);
            self.ready_slots.remove(&entry.key);
        }
        self.free.push(slot);
        // Never overwrite storage still in use by a prepared projection.
        if let State::Ready(data) = entry.state { Rc::into_inner(data) } else { None }
    }
}

fn read_job(files: &[File], job: &mut Job, shared: &Shared) -> Loaded {
    if shared.stopping.load(Ordering::Relaxed) {
        return Err("expert reader shutting down".into());
    }
    let mut payload = if let Some(buffer) = job.storage.take() {
        Payload::Metal(buffer)
    } else {
        let mut data = Vec::new();
        data.try_reserve_exact(job.bytes).map_err(|error| format!("allocate expert payload: {error}"))?;
        data.resize(job.bytes, 0);
        Payload::Host(data)
    };
    let data = match &mut payload {
        Payload::Host(v) => v.as_mut_slice(),
        Payload::Metal(buffer) => buffer.bytes_mut(),
    };
    for &(file, ref range, dst_off) in &job.ranges {
        if shared.stopping.load(Ordering::Relaxed) {
            return Err("expert reader shutting down".into());
        }
        let len = range.end - range.start;
        files[file].read_exact_at(&mut data[dst_off..dst_off + len], range.start as u64)
            .map_err(|error| format!("read file {file} at {} ({len} bytes): {error}", range.start))?;
        shared.bytes_read.fetch_add(len, Ordering::Relaxed);
    }
    if job.conv_f16 && job.ranges.len() == 3 {
        // ranges = [(file, weights, w_off), (file, scales, s_off), (file, biases, b_off)].
        // Convert F16 scale/bias spans to BF16 in place so GPU affine kernels decode BF16.
        for &(_, ref range, dst_off) in &job.ranges[1..] {
            let len = range.end - range.start;
            let end = dst_off + len;
            if end <= data.len() {
                for i in (dst_off..end).step_by(2) {
                    let v = f16::from_le_bytes([data[i], data[i + 1]]).to_f32();
                    let b = bf16::from_f32(v).to_le_bytes();
                    data[i] = b[0];
                    data[i + 1] = b[1];
                }
            }
        }
    }
    if job.lane_bytes != 0 {
        if let Payload::Metal(buffer) = &mut payload { buffer.pack_lanes(job.lane_bytes); }
    }
    Ok(payload)
}

impl Drop for ExpertCache {
    fn drop(&mut self) {
        self.shared.stopping.store(true, Ordering::Relaxed);
        self.sender.take();
        for worker in self.workers.drain(..) {
            // Pending demand observes disconnect on worker panic. Drop must not
            // panic during unwinding; joining still guarantees no detached worker.
            let _ = worker.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs::{File, OpenOptions};
    use std::io::Write;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static NEXT_FILE: AtomicUsize = AtomicUsize::new(0);

    fn input(bytes: &[u8]) -> File {
        let path = std::env::temp_dir().join(format!(
            "emlx-expert-test-{}-{}",
            std::process::id(),
            NEXT_FILE.fetch_add(1, Ordering::Relaxed)
        ));
        let mut file = OpenOptions::new()
            .read(true).write(true).create_new(true).open(&path).unwrap();
        // Unix descriptors remain usable after unlink; never leave test data behind.
        std::fs::remove_file(path).unwrap();
        file.write_all(bytes).unwrap();
        file
    }

    impl ExpertCache {
        fn prefetch(&mut self, key: &str, expert: usize, ranges: Vec<(usize, Range<usize>)>) -> Result<(), String> {
            self.schedule(key, expert, ranges, None, false)
        }
    }

    fn fetch(cache: &mut ExpertCache, expert: usize) -> Rc<Payload> {
        cache.prefetch("p", expert, vec![(0, expert..expert + 1)]).unwrap();
        cache.get("p", expert).unwrap().unwrap()
    }

    #[test]
    fn concatenates_selected_ranges_and_counts_only_true_reuse() {
        let mut cache = ExpertCache::new(vec![input(b"weights"), input(b"SCALEbias")], 64).unwrap();
        cache.prefetch("layer", 7, vec![(0, 1..4), (1, 0..5), (1, 5..9)]).unwrap();
        cache.prefetch("layer", 7, vec![(0, 1..4), (1, 0..5), (1, 5..9)]).unwrap();
        let first = cache.get("layer", 7).unwrap().unwrap();
        assert_eq!(&**first, b"eigSCALEbias");
        assert_eq!(cache.stats().hits, 0);
        assert_eq!(cache.stats().misses, 1);
        let second = cache.get("layer", 7).unwrap().unwrap();
        assert!(Rc::ptr_eq(&first, &second));
        assert_eq!(cache.stats().hits, 1);
        assert_eq!(cache.stats().bytes_read, 12);
        assert_eq!(cache.stats().resident_bytes, 12);
        assert!(cache.get("layer", 8).unwrap().is_none());
        assert!(cache.get("other", 7).unwrap().is_none());
    }

    #[test]
    fn resident_hits_match_ordered_gets_through_demotion_and_eviction() {
        let names = ["gate", "up", "down"].map(str::to_owned);
        let make = || {
            let mut cache = ExpertCache::new(vec![input(b"abcdefghijklmnop")], 12).unwrap();
            for id in 0..4 {
                for name in &names {
                    cache.prefetch(name, id, vec![(0, id..id + 1)]).unwrap();
                    cache.get(name, id).unwrap().unwrap();
                }
            }
            cache
        };
        let (mut reference, mut resident) = (make(), make());
        for id in [2, 0, 3, 1] {
            for name in &names { reference.get(name, id).unwrap().unwrap(); }
        }
        resident.touch_selected(&names, &[2, 0, 2, 3, 1, 0]).unwrap();
        assert_eq!(resident.stats().hits, reference.stats().hits);
        assert_eq!(resident.stats().bytes_read, 12);
        for id in 4..16 {
            fetch(&mut resident, id);
            fetch(&mut reference, id);
            assert_eq!(resident.index, reference.index);
            assert_eq!(resident.stats().evictions, reference.stats().evictions);
        }
        assert!(resident.touch_selected(&names, &[256]).is_err());
        assert!(resident.touch_selected(&names, &[200]).is_err());
    }

    #[test]
    fn resident_routing_backs_off_until_cache_hits_recover_after_eviction() {
        let mut cache = ExpertCache::new(vec![input(b"abcd")], 2).unwrap();
        fetch(&mut cache, 0);
        fetch(&mut cache, 1);
        assert!(cache.stable());
        fetch(&mut cache, 2);
        assert!(!cache.stable());
        for _ in 0..256 { fetch(&mut cache, 2); }
        assert!(cache.stable());
    }

    #[test]
    fn evicts_lru_and_preserves_returned_references() {
        let mut cache = ExpertCache::new(vec![input(b"abcd")], 2).unwrap();
        let first = fetch(&mut cache, 0);
        fetch(&mut cache, 1);
        fetch(&mut cache, 2);
        assert!(cache.get("p", 0).unwrap().is_none());
        assert_eq!(&**first, b"a");
        assert_eq!(cache.stats().evictions, 1);
        assert_eq!(cache.stats().resident_bytes, 2);
    }

    #[test]
    fn selected_affine_planes_keep_sequential_uint4_without_touching_parameters() {
        let gpu = Linear::new().unwrap();
        let weights = 16384;
        let bytes: Vec<u8> = (0..weights + 2048).map(|i| (i * 43 + i / 7) as u8).collect();
        let mut cache = ExpertCache::new(vec![input(&bytes)], bytes.len()).unwrap();
        let ranges = vec![(0, 0..weights), (0, weights..weights + 1024), (0, weights + 1024..bytes.len())];
        cache.schedule("p", 0, ranges, Some((&gpu, true)), false).unwrap();
        let plane = cache.get("p", 0).unwrap().unwrap();
        assert!(plane.packed().is_some());
        // Native sequential uint4 layout preserves SafeTensors nibble order verbatim for
        // zero-repack expert loads and direct Metal 4.1 hardware uint4b NAX compatibility.
        assert_eq!(&plane[..weights], &bytes[..weights]);
        assert_eq!(&plane[weights..], &bytes[weights..]);
        assert_eq!(cache.stats().bytes_read, bytes.len());
    }

    #[test]
    fn recycles_metal_only_when_no_projection_holds_the_evicted_plane() {
        let gpu = Linear::new().unwrap();
        let plane = 18432;
        let file = input(&[vec![1; plane], vec![2; plane], vec![3; plane]].concat());
        let mut cache = ExpertCache::new(vec![file], plane).unwrap();
        let mut load = |i| {
            let start = i * plane;
            let cuts = [start, start + 16384, start + 17408, start + plane];
            let ranges = cuts.windows(2).map(|pair| (0, pair[0]..pair[1])).collect();
            cache.schedule("p", i, ranges, Some((&gpu, false)), false).unwrap();
            cache.get("p", i).unwrap().unwrap()
        };
        let held = load(0);
        let second = load(1);
        assert!(held.packed().is_some() && second.packed().is_some());
        let ptr = second.as_ptr();
        assert_ne!(ptr, held.as_ptr());
        assert!(second.iter().all(|&b| b == 2));
        drop(second);
        let third = load(2);
        assert_eq!(ptr, third.as_ptr());
        assert!(third.iter().all(|&b| b == 3));
        assert!(held.iter().all(|&b| b == 1));
        assert_eq!(cache.stats().resident_bytes, plane);
    }

    #[test]
    fn slab_pool_tracks_ready_addrs_and_recycles_evicted_slices() {
        let gpu = Linear::new().unwrap();
        let plane = 18432;
        let file = input(&[vec![1; plane], vec![2; plane], vec![3; plane]].concat());
        // Force slab mode by setting budget = 64 MiB (uses 64 MiB slabs).
        let mut cache = ExpertCache::new(vec![file], 64 << 20).unwrap();
        assert_eq!(cache.slab_bytes, 64 << 20);
        for i in 0..3 {
            let start = i * plane;
            let cuts = [start, start + 16384, start + 17408, start + plane];
            let ranges = cuts.windows(2).map(|pair| (0, pair[0]..pair[1])).collect();
            cache.schedule("p", i, ranges, Some((&gpu, false)), false).unwrap();
            let got = cache.get("p", i).unwrap().unwrap();
            assert!(got.packed().is_some());
            assert_eq!(got.packed().unwrap().offset, i * plane);
            assert!(got.iter().all(|&b| b == (i + 1) as u8));
        }
        assert!(cache.uses_slabs());
        assert_eq!(cache.slab_handles().len(), 1);
        let addrs = cache.ready_addrs("p").unwrap();
        assert_ne!(addrs[0].0, 0);
        assert_eq!(addrs[0].1 as usize, plane);
        assert_eq!(addrs[1].0, addrs[0].0 + plane as u64);
        assert_eq!(addrs[2].0, addrs[0].0 + 2 * plane as u64);
        assert_eq!(addrs[3].0, 0);
    }

    #[test]
    fn reuse_protection_resists_one_pass_scans() {
        let mut cache = ExpertCache::new(vec![input(b"abcdefgh")], 3).unwrap();
        fetch(&mut cache, 0);
        fetch(&mut cache, 0);
        for expert in 1..8 {
            fetch(&mut cache, expert);
        }
        assert_eq!(&**cache.get("p", 0).unwrap().unwrap(), b"a");
        assert_eq!(cache.stats().resident_bytes, 3);
    }

    #[test]
    fn oversize_and_zero_budget_bypass_without_eviction_or_io() {
        let mut cache = ExpertCache::new(vec![input(b"abcd")], 1).unwrap();
        fetch(&mut cache, 0);
        cache.prefetch("big", 0, vec![(0, 0..4)]).unwrap();
        assert!(cache.get("big", 0).unwrap().is_none());
        assert_eq!(cache.stats().bytes_read, 1);
        assert_eq!(cache.stats().evictions, 0);
        assert!(cache.get("p", 0).unwrap().is_some());
        let mut disabled = ExpertCache::new(vec![input(b"a")], 0).unwrap();
        disabled.prefetch("p", 0, vec![(0, 0..1)]).unwrap();
        assert!(disabled.get("p", 0).unwrap().is_none());
        assert_eq!(disabled.stats().bytes_read, 0);
    }

    #[test]
    fn io_errors_propagate_and_release_reservation() {
        let mut cache = ExpertCache::new(vec![input(b"ab")], 4).unwrap();
        cache.prefetch("bad", 0, vec![(0, 1..5)]).unwrap();
        assert!(cache.get("bad", 0).unwrap_err().contains("read"));
        assert_eq!(cache.stats().resident_bytes, 0);
        assert!(cache.get("bad", 0).unwrap().is_none());
        assert_eq!(&**fetch(&mut cache, 0), b"a");
    }

    #[test]
    fn rejects_invalid_ranges_before_scheduling() {
        let mut cache = ExpertCache::new(vec![input(b"ab")], 4).unwrap();
        assert!(cache.prefetch("bad", 0, vec![(1, 0..1)]).is_err());
        let reversed = std::ops::Range { start: 2, end: 1 };
        assert!(cache.prefetch("bad", 0, vec![(0, reversed)]).is_err());
        assert!(cache.prefetch("bad", 0, vec![(0, 0..usize::MAX), (0, 0..1)]).is_err());
        cache.prefetch("empty", 0, vec![]).unwrap();
        assert!(cache.get("empty", 0).unwrap().is_none());
        assert_eq!(cache.stats().bytes_read, 0);
    }

    #[test]
    fn pending_loads_obey_budget_and_queue_backpressure() {
        let mut cache = ExpertCache::new(vec![input(&[42; 64])], 16).unwrap();
        for expert in 0..64 {
            cache.prefetch("p", expert, vec![(0, expert..expert + 1)]).unwrap();
            assert!(cache.reserved <= 16);
            assert!(cache.stats().resident_bytes <= 16);
        }
        for expert in 48..64 {
            assert_eq!(&**cache.get("p", expert).unwrap().unwrap(), &[42]);
        }
        assert_eq!(cache.stats().evictions, 48);
        assert_eq!(cache.stats().resident_bytes, 16);
    }

    #[test]
    fn shutdown_joins_worker_with_queued_requests() {
        let mut cache = ExpertCache::new(vec![input(&[7; 64])], 64).unwrap();
        for expert in 0..16 {
            cache.prefetch("p", expert, vec![(0, expert..expert + 1)]).unwrap();
        }
        let shared = Arc::downgrade(&cache.shared);
        drop(cache);
        assert!(shared.upgrade().is_none(), "worker must be joined, not detached");
        drop(ExpertCache::new(vec![], 0).unwrap());
    }

    #[test]
    fn pending_eviction_reports_io_failure_instead_of_silently_discarding_it() {
        let mut cache = ExpertCache::new(vec![input(b"a")], 1).unwrap();
        cache.prefetch("bad", 0, vec![(0, 10..11)]).unwrap();
        assert!(cache.prefetch("p", 0, vec![(0, 0..1)]).unwrap_err().contains("read"));
        assert_eq!(cache.reserved, 0);
        assert!(cache.get("p", 0).unwrap().is_none());
        assert_eq!(&**fetch(&mut cache, 0), b"a");
    }

    #[test]
    fn disconnected_queue_releases_new_reservation() {
        let mut cache = ExpertCache::new(vec![input(b"a")], 1).unwrap();
        cache.sender.take();
        for worker in cache.workers.drain(..) {
            worker.join().unwrap();
        }
        let (sender, receiver) = mpsc::sync_channel(1);
        drop(receiver);
        cache.sender = Some(sender);
        assert!(cache.prefetch("p", 0, vec![(0, 0..1)]).unwrap_err().contains("stopped"));
        assert_eq!(cache.reserved, 0);
        assert_eq!(cache.stats().resident_bytes, 0);
        assert!(cache.get("p", 0).unwrap().is_none());
    }

    #[test]
    fn cancellation_is_reported_to_pending_demand() {
        let mut cache = ExpertCache::new(vec![input(b"a")], 1).unwrap();
        cache.shared.stopping.store(true, Ordering::Relaxed);
        cache.prefetch("p", 0, vec![(0, 0..1)]).unwrap();
        assert!(cache.get("p", 0).unwrap_err().contains("shutting down"));
        assert_eq!(cache.reserved, 0);
        assert_eq!(cache.stats().bytes_read, 0);
    }

    #[test]
    fn mixed_sizes_preserve_links_and_accounting_under_reuse_and_eviction() {
        let mut cache = ExpertCache::new(vec![input(&[9; 32])], 32).unwrap();
        let mut rng = 19u64;
        for _ in 0..2000 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            let expert = (rng >> 32) as usize % 16;
            let bytes = expert + 1;
            cache.prefetch("p", expert, vec![(0, 0..bytes)]).unwrap();
            assert_eq!(cache.get("p", expert).unwrap().unwrap().len(), bytes);
            if rng & 1 == 0 { cache.get("p", expert).unwrap(); }
            let mut seen = std::collections::HashSet::new();
            let mut total = 0;
            for segment in 0..2 {
                let queue = &cache.queues[segment];
                let mut next = queue.head;
                let mut prev = LRU_NONE;
                let mut size = 0;
                while next != LRU_NONE {
                    let slot = next as usize;
                    assert!(seen.insert(slot));
                    let entry = cache.entries[slot].as_ref().unwrap();
                    let node = cache.lru[slot];
                    assert_eq!(node.prev, prev);
                    assert_eq!(node.segment as usize, segment);
                    assert_eq!(node.bytes, entry.bytes);
                    assert_eq!(cache.lookup(&entry.key, entry.expert), Some(slot));
                    size += entry.bytes;
                    prev = next;
                    next = node.next;
                }
                assert_eq!(prev, queue.tail);
                assert_eq!(size, queue.bytes);
                total += size;
            }
            assert_eq!(total, cache.reserved);
            assert!(total <= cache.budget);
            assert_eq!(cache.stats().resident_bytes, total);
            assert_eq!(seen.len(), cache.entries.iter().flatten().count());
            assert_eq!(seen.len() + cache.free.len(), cache.entries.len());
            assert_eq!(seen.len(), cache.index.values().map(HashMap::len).sum::<usize>());
        }
    }

    #[test]
    fn mixed_plane_size_slab_reclamation_avoids_unslabbed_fallback() {
        // Fill a 64 MiB slabbed cache with plane size A (2 MiB + 1 MiB) so all slabs
        // are partitioned into size A, then load plane size B (3 MiB + 512 KiB, like
        // MXFP4 MTP experts alongside 3-bit routed experts). Slab reclamation must
        // recycle a full slab cleanly without setting `has_unslabbed` or failing.
        let gpu = Linear::new().unwrap();
        let file = input(&vec![7u8; 4 << 20]);
        let mut cache = ExpertCache::new(vec![file], 64 << 20).unwrap();
        cache.preflight_slab(&gpu).unwrap();
        assert!(cache.slab_enabled());
        // Plane A: 3-range affine (2 MiB + 512 KiB + 512 KiB = 3 MiB each) -> 80 entries > 64 MiB + 2 slabs
        let w_a = 0..(2 << 20);
        let s_a = (2 << 20)..((2 << 20) + (512 << 10));
        let b_a = ((2 << 20) + (512 << 10))..(3 << 20);
        for e in 0..80 {
            cache
                .schedule(
                    "routed",
                    e,
                    vec![(0, w_a.clone()), (0, s_a.clone()), (0, b_a.clone())],
                    Some((&gpu, false)),
                    false,
                )
                .unwrap();
            assert!(cache.get("routed", e).unwrap().unwrap().packed().is_some());
        }
        assert!(cache.slab_enabled());
        // Plane B: 2-range MXFP4 (1536 KiB + 256 KiB = 1792 KiB != 3 MiB)
        let w_b = 0..(1536 << 10);
        let s_b = (1536 << 10)..(1792 << 10);
        for e in 0..10 {
            cache
                .schedule(
                    "mtp",
                    e,
                    vec![(0, w_b.clone()), (0, s_b.clone())],
                    Some((&gpu, false)),
                    false,
                )
                .unwrap();
            let p = cache.get("mtp", e).unwrap().unwrap();
            assert!(p.packed().is_some(), "MTP expert {e} fell back off Metal slab");
        }
        assert!(cache.slab_enabled(), "mixed plane sizes must never poison slab_enabled()");
    }

    #[test]
    fn slab_reclamation_protects_same_layer_planes_and_rebalances_clamped_budget() {
        let gpu = Linear::new().unwrap();
        let file = input(&vec![5u8; 4 << 20]);
        // 192 MiB budget => 64 MiB slabs; fill 3 slabs with layer 0 planes and promote to protected.
        let mut cache = ExpertCache::new(vec![file], 192 << 20).unwrap();
        cache.preflight_slab(&gpu).unwrap();
        let w_a = 0..(2 << 20);
        let s_a = (2 << 20)..((2 << 20) + (512 << 10));
        let b_a = ((2 << 20) + (512 << 10))..(3 << 20);
        for e in 0..60 {
            cache
                .schedule(
                    "layers.0.switch_mlp.w1",
                    e,
                    vec![(0, w_a.clone()), (0, s_a.clone()), (0, b_a.clone())],
                    Some((&gpu, false)),
                    false,
                )
                .unwrap();
            let _ = cache.get("layers.0.switch_mlp.w1", e).unwrap().unwrap();
            let _ = cache.get("layers.0.switch_mlp.w1", e).unwrap().unwrap();
        }
        assert!(cache.queues[1].bytes > (96 << 20));
        // Simulate OS wired-memory clamp down to 128 MiB: protected queue must rebalance <= 96 MiB
        // so probationary retains 32 MiB (1/4 budget) headroom for a same-layer w1+w2 group.
        cache.clamp_budget(128 << 20);
        assert_eq!(cache.budget(), 128 << 20);
        assert!(
            cache.queues[1].bytes <= (96 << 20) + (3 << 20),
            "protected segment must rebalance after budget clamp: got {}",
            cache.queues[1].bytes
        );
        // Load layer 27 w1 (4 * 3 MiB = 12 MiB) then layer 27 w2 (4 * 1.75 MiB = 7 MiB):
        // total 19 MiB <= 32 MiB probationary headroom, and slab reclamation for w2 must
        // prefer evicting a layer-0-only slab over any slab holding layer 27 w1.
        let w_b = 0..(1536 << 10);
        let s_b = (1536 << 10)..(1792 << 10);
        for e in 0..4 {
            cache
                .schedule(
                    "layers.27.switch_mlp.w1",
                    e,
                    vec![(0, w_a.clone()), (0, s_a.clone()), (0, b_a.clone())],
                    Some((&gpu, false)),
                    false,
                )
                .unwrap();
            let _ = cache.get("layers.27.switch_mlp.w1", e).unwrap().unwrap();
        }
        for e in 0..4 {
            cache
                .schedule(
                    "layers.27.switch_mlp.w2",
                    e,
                    vec![(0, w_b.clone()), (0, s_b.clone())],
                    Some((&gpu, false)),
                    false,
                )
                .unwrap();
            let p = cache.get("layers.27.switch_mlp.w2", e).unwrap().unwrap();
            assert!(p.packed().is_some());
        }
        for e in 0..4 {
            assert!(
                cache.contains("layers.27.switch_mlp.w1", e),
                "reclaiming slab for layer 27 w2 must not evict layer 27 w1[{e}]"
            );
        }
        assert!(cache.slab_enabled());
    }

    #[test]
    fn reclaim_slab_for_respects_pinned_prefix() {
        let gpu = Linear::new().unwrap();
        let file = input(&vec![5u8; 40 << 20]);
        // Budget = 128 MiB -> slab_bytes = 64 MiB.
        // Place pinned layer 0 (40 MiB) in slab 0 (oldest LRU!) and unpinned layer 1 (40 MiB) in slab 1.
        let mut cache = ExpertCache::new(vec![file], 128 << 20).unwrap();
        cache.preflight_slab(&gpu).unwrap();
        let r40 = vec![(0, 0..(32 << 20)), (0, (32 << 20)..(36 << 20)), (0, (36 << 20)..(40 << 20))];
        cache.schedule("layers.0.switch_mlp.w1", 0, r40.clone(), Some((&gpu, false)), false).unwrap();
        let _ = cache.get("layers.0.switch_mlp.w1", 0).unwrap().unwrap();
        cache.schedule("layers.1.switch_mlp.w1", 0, r40, Some((&gpu, false)), false).unwrap();
        let _ = cache.get("layers.1.switch_mlp.w1", 0).unwrap().unwrap();
        assert_eq!(cache.slabs.len(), 2);

        cache.set_pinned_prefix(Some("layers.0.switch_mlp"));
        // Even though slab 0 is the oldest LRU slab, it holds pinned layer 0 and MUST NOT be reclaimed!
        let reclaimed = cache.reclaim_slab_for("layers.9.switch_mlp.w2", 32 << 20).unwrap();
        assert!(reclaimed.is_some());
        assert!(
            cache.contains("layers.0.switch_mlp.w1", 0),
            "reclaim_slab_for evicted pinned layers.0.switch_mlp.w1[0]"
        );
        assert!(
            !cache.contains("layers.1.switch_mlp.w1", 0),
            "reclaim_slab_for should have reclaimed unpinned slab 1"
        );
        cache.set_pinned_prefix(None);
    }

    #[test]
    fn touch_selected_supports_up_to_max_resident_experts() {
        let names = ["gate", "up", "down"].map(str::to_owned);
        let mut cache = ExpertCache::new(vec![input(b"abcd")], 64).unwrap();
        for name in &names {
            cache.prefetch(name, 300, vec![(0, 0..1)]).unwrap();
            cache.get(name, 300).unwrap().unwrap();
        }
        cache.touch_selected(&names, &[300, 300]).unwrap();
        assert!(cache.touch_selected(&names, &[MAX_RESIDENT_EXPERTS as u32]).is_err());
    }

    #[test]
    fn free_slice_splitting_and_mxfp4_never_caches_host_fallback() {
        let gpu = Linear::new().unwrap();
        let file = input(&vec![3u8; 4 << 20]);
        let mut cache = ExpertCache::new(vec![file], 64 << 20).unwrap();
        cache.preflight_slab(&gpu).unwrap();
        assert!(cache.slab_enabled());
        // Fill 3 MiB affine planes, then evict them via a second size to leave >= 3 MiB free slices.
        let w_a = 0..(2 << 20);
        let s_a = (2 << 20)..((2 << 20) + (512 << 10));
        let b_a = ((2 << 20) + (512 << 10))..(3 << 20);
        for e in 0..24 {
            cache
                .schedule(
                    "routed.w1",
                    e,
                    vec![(0, w_a.clone()), (0, s_a.clone()), (0, b_a.clone())],
                    Some((&gpu, false)),
                    false,
                )
                .unwrap();
            assert!(cache.get("routed.w1", e).unwrap().unwrap().packed().is_some());
        }
        // Now schedule smaller 1.75 MiB MXFP4 planes (2 ranges: no bias -> !has_bias).
        // Free-slice splitting reuses freed 3 MiB slices without poisoning slab_enabled().
        let w_m = 0..(1536 << 10);
        let s_m = (1536 << 10)..(1792 << 10);
        for e in 0..20 {
            cache
                .schedule(
                    "routed.mxfp4",
                    e,
                    vec![(0, w_m.clone()), (0, s_m.clone())],
                    Some((&gpu, false)),
                    false,
                )
                .unwrap();
            let p = cache.get("routed.mxfp4", e).unwrap().unwrap();
            assert!(p.packed().is_some(), "MXFP4 expert {e} must stay on Metal slab");
            let slot = cache.lookup("routed.mxfp4", e).unwrap();
            assert!(
                cache.entries[slot].as_ref().unwrap().slab_id.is_some(),
                "MXFP4 expert {e} must never cache unslabbed host memory"
            );
        }
        cache.evict_unslabbed("routed.mxfp4", 19).unwrap();
        assert!(cache.contains("routed.mxfp4", 19), "evict_unslabbed must keep slab-backed entries");
        assert!(cache.slab_enabled());
    }

    #[test]
    fn pinned_prefix_protects_active_layer_during_prefetch() {
        let mut cache = ExpertCache::new(vec![input(&[7u8; 64])], 16).unwrap();
        // Fill 16 bytes with 2 old-layer entries (8B) and 2 active-layer entries (8B).
        for e in 0..2 {
            cache.prefetch("layers.0.switch_mlp.gate_proj", e, vec![(0, 0..4)]).unwrap();
            assert!(!cache.is_ready("layers.0.switch_mlp.gate_proj", e));
            let _ = cache.get("layers.0.switch_mlp.gate_proj", e).unwrap().unwrap();
            assert!(cache.is_ready("layers.0.switch_mlp.gate_proj", e));
            // Promote layer 0 entries into protected segment queues[1] so layer 1 sits in queues[0].
            let _ = cache.get("layers.0.switch_mlp.gate_proj", e).unwrap().unwrap();
        }
        for e in 0..2 {
            cache.prefetch("layers.1.switch_mlp.gate_proj", e, vec![(0, 0..4)]).unwrap();
            let _ = cache.get("layers.1.switch_mlp.gate_proj", e).unwrap().unwrap();
        }
        // Pin layer 1 while prefetching 2 more layer 1 misses: must evict layer 0, NEVER layer 1!
        cache.set_pinned_prefix(Some("layers.1.switch_mlp"));
        cache.prefetch("layers.1.switch_mlp.gate_proj", 2, vec![(0, 0..4)]).unwrap();
        cache.prefetch("layers.1.switch_mlp.gate_proj", 3, vec![(0, 0..4)]).unwrap();
        assert!(cache.is_ready("layers.1.switch_mlp.gate_proj", 0));
        assert!(cache.is_ready("layers.1.switch_mlp.gate_proj", 1));
        assert!(!cache.contains("layers.0.switch_mlp.gate_proj", 0));
        assert!(!cache.contains("layers.0.switch_mlp.gate_proj", 1));
        cache.set_pinned_prefix(None);
    }

    #[test]
    fn slab_tier_and_max_slabs_account_for_per_slab_rounding_slack() {
        let big = ExpertCache::new(vec![], 16 << 30).unwrap();
        assert_eq!(big.slab_bytes, 256 << 20);
        let med = ExpertCache::new(vec![], 256 << 20).unwrap();
        assert_eq!(med.slab_bytes, 128 << 20);

        // With 64 MiB slabs and 40 MiB planes, only 1 plane fits per slab (usable_per_slab = 40 MiB).
        // Under a 64 MiB budget, max_slabs = ceil(64 / 40) + 3 = 5 (vs 4 if ignoring rounding slack).
        let gpu = Linear::new().unwrap();
        let plane = 40 << 20;
        let mut cache = ExpertCache::new(vec![], 64 << 20).unwrap();
        assert_eq!(cache.slab_bytes, 64 << 20);
        let mut held = Vec::new();
        for _ in 0..5 {
            let (buf, oom) = cache.alloc_slab_slice(&gpu, plane);
            assert!(!oom);
            held.push(buf.expect("expected slab allocation within usable_per_slab budget"));
        }
        assert_eq!(cache.slabs.len(), 5);
        let (buf, oom) = cache.alloc_slab_slice(&gpu, plane);
        assert!(!oom);
        assert!(buf.is_none(), "allocation past max_slabs must stop");
        drop(held);
    }

    #[test]
    fn janght_4class_placed_slab_pool_zero_thrash() {
        let gpu = Linear::new().unwrap();
        let mut backing = vec![0u8; 4 << 20];
        for (i, b) in backing.iter_mut().enumerate() {
            *b = ((i.wrapping_mul(31) ^ (i >> 8)) & 0xff) as u8;
        }
        let file = input(&backing);
        let mut cache = ExpertCache::new(vec![file], 64 << 20).unwrap();
        cache.preflight_slab(&gpu).unwrap();
        assert!(cache.slab_enabled());
        assert_eq!(ExpertCache::key_freq_weight("mtp.0.ffn.experts.gate_proj"), 4);

        // Exercise all 4 JANGHT1.4 bucket sizes via `schedule_placed` with non-contiguous dst_off!
        let buckets = [1_638_400usize, 2_457_600, 3_276_800, 4_096_000];
        for (ci, &slab_bytes) in buckets.iter().enumerate() {
            let key = format!("layers.{ci}.ffn.experts.down_proj");
            let off1 = (slab_bytes - 8192) & !255;
            let off2 = (slab_bytes - 4096) & !255;
            for e in 0..4 {
                cache
                    .schedule_placed(
                        &key,
                        e,
                        vec![
                            (0, 0..16384, 0),
                            (0, 32768..(32768 + 2048), off1),
                            (0, 65536..(65536 + 1024), off2),
                        ],
                        slab_bytes,
                        &gpu,
                    )
                    .unwrap();
                let plane = cache.get(&key, e).unwrap().unwrap();
                assert!(plane.packed().is_some(), "class {ci} expert {e} must live on slab");
                let slot = cache.lookup(&key, e).unwrap();
                assert!(cache.entries[slot].as_ref().unwrap().slab_id.is_some());
            }
        }
        // Also verify `insert_preloaded_padded` places into exact bucketed slab size without host fallback.
        let staged = vec![0x5Au8; 1_500_000];
        let inserted = cache
            .insert_preloaded_padded("layers.0.ffn.experts.gate_proj", 9, &staged, 1_638_400, &gpu, 3, true)
            .unwrap();
        assert!(inserted);
        let p = cache.get("layers.0.ffn.experts.gate_proj", 9).unwrap().unwrap();
        assert!(p.packed().is_some());
        assert!(cache.slab_enabled());
        // Verify `insert_preloaded_padded` obeys `reserved <= budget` under heavy pressure.
        for e in 10..64 {
            let ok = cache
                .insert_preloaded_padded("layers.0.ffn.experts.gate_proj", e, &staged, 1_638_400, &gpu, 2, false)
                .unwrap();
            assert!(ok, "padded insert {e} should succeed");
            assert!(cache.reserved <= cache.budget, "reserved {} exceeded budget {}", cache.reserved, cache.budget);
        }
        assert!(cache.slab_enabled());
    }

    #[test]
    fn only_planes_outside_the_pinned_layer_make_room() {
        let mut cache = ExpertCache::new(vec![input(&[7u8; 64])], 20).unwrap();
        for (layer, id) in [(0, 0), (1, 0), (1, 1)] {
            cache.prefetch(&format!("layers.{layer}.gate"), id, vec![(0, 0..4)]).unwrap();
            cache.get(&format!("layers.{layer}.gate"), id).unwrap().unwrap();
        }
        // 8 bytes are free, and each of the three planes takes 4.
        for (pin, room) in [(None, 20), (Some("layers.0."), 16), (Some("layers.1."), 12)] {
            cache.set_pinned_prefix(pin);
            assert_eq!((cache.room_beside_pin(100), cache.room_beside_pin(6)), (room, 6), "{pin:?}");
        }
    }
}
