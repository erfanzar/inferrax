//! Persistent SSD prefix-cache store (`IRXKV001`): format, integrity, crash
//! safety, permissions, LRU disk cap and concurrency. Host payloads only (no GPU).

use inferrax::kv_store::{self, Fingerprint, KvStore, KvStoreConfig};
use inferrax::vision::ImageSpanKey;
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

struct TempDir(PathBuf);
impl TempDir {
    fn new(tag: &str) -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let p = std::env::temp_dir().join(format!(
            "inferrax-kvstore-{tag}-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&p);
        Self(p)
    }
}
impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn fp(tag: &str) -> Fingerprint {
    Fingerprint::from_material(tag.as_bytes())
}

fn open(dir: &Path, cap: u64, f: Fingerprint) -> KvStore {
    KvStore::open(KvStoreConfig::new(dir.to_path_buf(), cap), f).unwrap()
}

fn payload(seed: u8, lens: &[usize]) -> Vec<Vec<u8>> {
    lens.iter()
        .enumerate()
        .map(|(i, &n)| (0..n).map(|j| (j as u8).wrapping_mul(31).wrapping_add(seed).wrapping_add(i as u8)).collect())
        .collect()
}

fn save(store: &KvStore, tokens: &[u32], keys: &[ImageSpanKey], p: Vec<Vec<u8>>, ephemeral: bool) {
    assert!(store.submit(tokens.to_vec(), keys.to_vec(), 9, b"meta".to_vec(), Box::new(p), ephemeral));
    store.flush();
}

fn load(store: &KvStore, prompt: &[u32], keys: &[ImageSpanKey]) -> Option<(usize, Vec<Vec<u8>>, Vec<u8>)> {
    let hit = store.lookup(prompt, keys)?;
    let (h, bufs) = store
        .load(&hit, |h| Some(h.buffer_lens.iter().map(|&l| vec![0u8; l as usize]).collect::<Vec<Vec<u8>>>()))
        .ok()?;
    Some((h.tokens.len(), bufs, h.meta))
}

fn kv_files(dir: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    for sub in fs::read_dir(dir).into_iter().flatten().flatten() {
        if sub.path().is_dir() {
            for f in fs::read_dir(sub.path()).into_iter().flatten().flatten() {
                if f.path().extension().and_then(|e| e.to_str()) == Some(kv_store::EXTENSION) {
                    out.push(f.path());
                }
            }
        }
    }
    out.sort();
    out
}

#[test]
fn kv_store_round_trip_survives_restart_with_header_only_index() {
    let d = TempDir::new("roundtrip");
    let toks: Vec<u32> = (0..1000).collect();
    let p = payload(7, &[4096, 1, 77_777]);
    {
        let s = open(&d.0, 1 << 30, fp("a"));
        save(&s, &toks[..600], &[], p.clone(), false);
        assert_eq!(s.stats().entries, 1);
        assert!(s.stats().bytes_written > 81_000);
    }
    // Fresh process-equivalent: new store instance on the same directory.
    let s = open(&d.0, 1 << 30, fp("a"));
    assert_eq!(s.stats().entries, 1);
    assert_eq!(s.stats().bytes_read, 0, "startup must not read payloads");
    let (n, bufs, meta) = load(&s, &toks, &[]).expect("hit after restart");
    assert_eq!(n, 600);
    assert_eq!(bufs, p);
    assert_eq!(meta, b"meta");
    // Never a full-length hit: at least one token must remain to prefill.
    assert!(s.lookup(&toks[..600], &[]).is_none());
    // Divergent prompt misses.
    let mut other = toks.clone();
    other[10] = 99_999;
    assert!(s.lookup(&other, &[]).is_none());
    let h = kv_store::read_header(&kv_files(&d.0)[0]).unwrap();
    assert_eq!(h.tokens.len(), 600);
    assert_eq!(h.buffer_lens, vec![4096, 1, 77_777]);
}

#[test]
fn kv_store_longest_prefix_branching_and_image_isolation() {
    let d = TempDir::new("prefix");
    let s = open(&d.0, 1 << 30, fp("a"));
    let sys: Vec<u32> = (0..100).collect();
    let mut turn1 = sys.clone();
    turn1.extend(200..260);
    let mut turn2 = turn1.clone();
    turn2.extend(300..340);
    save(&s, &sys, &[], payload(1, &[64]), false);
    save(&s, &turn1, &[], payload(2, &[64]), false);
    save(&s, &turn2, &[], payload(3, &[64]), false);
    let mut turn3 = turn2.clone();
    turn3.extend(400..410);
    assert_eq!(load(&s, &turn3, &[]).unwrap().0, turn2.len());
    let mut branch = sys.clone();
    branch.extend(900..950);
    let (n, bufs, _) = load(&s, &branch, &[]).unwrap();
    assert_eq!(n, sys.len());
    assert_eq!(bufs, payload(1, &[64]));

    // VLM: the image hash must match exactly; a different image never hits.
    let img = ImageSpanKey { start: 10, n_tokens: 20, hash: 0xabc };
    let mut vlm: Vec<u32> = (5000..5100).collect();
    save(&s, &vlm[..80], &[img], payload(4, &[32]), false);
    vlm.push(1);
    assert_eq!(load(&s, &vlm, &[img]).unwrap().0, 80);
    let swapped = ImageSpanKey { hash: 0xdef, ..img };
    assert!(s.lookup(&vlm, &[swapped]).is_none());
    assert!(s.lookup(&vlm, &[]).is_none(), "text-only prompt must not reuse image state");
}

#[test]
fn kv_store_fingerprint_mismatch_never_hits() {
    let d = TempDir::new("fp");
    let toks: Vec<u32> = (0..64).collect();
    {
        let s = open(&d.0, 1 << 30, fp("fp16"));
        save(&s, &toks[..32], &[], payload(1, &[16]), false);
    }
    let other = open(&d.0, 1 << 30, fp("int8"));
    assert_eq!(other.stats().entries, 0);
    assert!(other.lookup(&toks, &[]).is_none());
    // The other model's snapshot is untouched (shared root, separate subdirectory).
    assert_eq!(kv_files(&d.0).len(), 1);
    let same = open(&d.0, 1 << 30, fp("fp16"));
    assert!(same.lookup(&toks, &[]).is_some());
}

#[test]
fn kv_store_corrupt_and_truncated_files_fall_back_cleanly() {
    let d = TempDir::new("corrupt");
    let toks: Vec<u32> = (0..256).collect();
    let s = open(&d.0, 1 << 30, fp("a"));
    save(&s, &toks[..100], &[], payload(1, &[10_000]), false);
    save(&s, &toks[..150], &[], payload(2, &[10_000]), false);
    save(&s, &toks[..200], &[], payload(3, &[10_000]), false);
    let files = kv_files(&d.0);
    assert_eq!(files.len(), 3);
    // Flip one payload byte of the 200-token file.
    let f200 = files.iter().find(|p| kv_store::read_header(p).unwrap().tokens.len() == 200).unwrap().clone();
    let mut bytes = fs::read(&f200).unwrap();
    let n = bytes.len();
    bytes[n - 5] ^= 0x40;
    fs::write(&f200, &bytes).unwrap();
    let hit = s.lookup(&toks, &[]).unwrap();
    assert_eq!(hit.len(), 200);
    assert!(s.load(&hit, |h| Some(h.buffer_lens.iter().map(|&l| vec![0u8; l as usize]).collect::<Vec<Vec<u8>>>())).is_err());
    assert!(!f200.exists(), "corrupt file must be unlinked");
    assert_eq!(s.stats().corrupt, 1);
    // Next lookup transparently falls back to the next-longest valid prefix.
    let (n150, bufs, _) = load(&s, &toks, &[]).unwrap();
    assert_eq!(n150, 150);
    assert_eq!(bufs, payload(2, &[10_000]));
    // Truncate the 150-token file.
    let f150 = kv_files(&d.0).into_iter().find(|p| kv_store::read_header(p).unwrap().tokens.len() == 150).unwrap();
    let len = fs::metadata(&f150).unwrap().len();
    fs::OpenOptions::new().write(true).open(&f150).unwrap().set_len(len - 100).unwrap();
    assert!(load(&s, &toks, &[]).is_none(), "truncated payload must be rejected");
    assert!(!f150.exists());
    assert_eq!(load(&s, &toks, &[]).unwrap().0, 100);
    // Concurrent deletion (ENOENT) is tolerated: entry is forgotten, no panic.
    let f100 = kv_files(&d.0).pop().unwrap();
    fs::remove_file(&f100).unwrap();
    assert!(load(&s, &toks, &[]).is_none());
    assert!(s.lookup(&toks, &[]).is_none());
    // Header corruption is detected at startup scan and the file removed.
    save(&s, &toks[..120], &[], payload(4, &[100]), false);
    let f120 = kv_files(&d.0).pop().unwrap();
    let mut b = fs::read(&f120).unwrap();
    b[70] ^= 1;
    fs::write(&f120, &b).unwrap();
    drop(s);
    let s2 = open(&d.0, 1 << 30, fp("a"));
    assert_eq!(s2.stats().entries, 0);
    assert!(!f120.exists());
}

#[test]
fn kv_store_files_are_private_and_stale_tmp_files_are_cleaned() {
    let d = TempDir::new("perms");
    let f = fp("a");
    let toks: Vec<u32> = (0..32).collect();
    {
        let s = open(&d.0, 1 << 30, f);
        save(&s, &toks[..16], &[], payload(1, &[128]), false);
    }
    let file = kv_files(&d.0).pop().unwrap();
    assert_eq!(fs::metadata(&file).unwrap().permissions().mode() & 0o777, 0o600);
    let sub = file.parent().unwrap().to_path_buf();
    assert_eq!(fs::metadata(&sub).unwrap().permissions().mode() & 0o777, 0o700);
    assert_eq!(fs::metadata(&d.0).unwrap().permissions().mode() & 0o777, 0o700);
    // Simulate a crash mid-write: an old temp file from a dead writer and one
    // left by an earlier process with our PID are removed; a fresh foreign one stays.
    let stale = sub.join(".tmp.999999.1");
    fs::write(&stale, b"partial").unwrap();
    let old = std::time::SystemTime::now() - std::time::Duration::from_secs(3600);
    fs::File::options().write(true).open(&stale).unwrap().set_modified(old).unwrap();
    let ours = sub.join(format!(".tmp.{}.77", std::process::id()));
    fs::write(&ours, b"partial").unwrap();
    let fresh = sub.join(".tmp.999998.1");
    fs::write(&fresh, b"in-flight").unwrap();
    let s = open(&d.0, 1 << 30, f);
    assert!(!stale.exists());
    assert!(!ours.exists());
    assert!(fresh.exists(), "a concurrently-writing process's fresh temp file must survive");
    assert_eq!(s.stats().entries, 1, "temp files are never indexed");
}

#[test]
fn kv_store_hard_disk_cap_evicts_lru_and_hits_refresh_order() {
    let d = TempDir::new("cap");
    let entry = 100_000usize;
    // Room for three entries (headers included) but not four.
    let cap = (entry as u64 + 4096) * 3 + 1000;
    let s = open(&d.0, cap, fp("a"));
    let base: Vec<u32> = (0..10).collect();
    let prompt = |k: u32| -> Vec<u32> { base.iter().copied().chain([1000 + k, 7]).collect() };
    for k in 0..3 {
        let p = prompt(k);
        save(&s, &p[..11], &[], payload(k as u8, &[entry]), false);
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    assert_eq!(s.stats().entries, 3);
    // Touch entry 0 so entry 1 becomes least recently used.
    assert_eq!(load(&s, &prompt(0), &[]).unwrap().0, 11);
    std::thread::sleep(std::time::Duration::from_millis(5));
    let p3 = prompt(3);
    save(&s, &p3[..11], &[], payload(3, &[entry]), false);
    let st = s.stats();
    assert_eq!(st.entries, 3);
    assert!(st.bytes <= cap, "disk usage {} exceeds cap {cap}", st.bytes);
    assert!(st.evictions >= 1);
    assert!(s.lookup(&prompt(1), &[]).is_none(), "LRU entry must be evicted");
    assert!(s.lookup(&prompt(0), &[]).is_some(), "recently hit entry must survive");
    assert!(s.lookup(&prompt(2), &[]).is_some());
    assert!(s.lookup(&prompt(3), &[]).is_some());
    let on_disk: u64 = kv_files(&d.0).iter().map(|p| fs::metadata(p).unwrap().len()).sum();
    assert!(on_disk <= cap);
    // A snapshot larger than the whole cap is rejected, never written.
    assert!(!s.submit(prompt(9)[..11].to_vec(), Vec::new(), 9, Vec::new(), Box::new(payload(9, &[cap as usize + 1])), false));
}

#[test]
fn kv_store_peer_hit_refreshes_lru_for_an_open_writer() {
    use std::time::{Duration, UNIX_EPOCH};

    let d = TempDir::new("peer-hit");
    let f = fp("shared");
    let cap = 90_000; // Two 40 KB snapshots plus headers.
    let seed = open(&d.0, cap, f);
    for k in 1..=2 {
        save(&seed, &[k], &[], payload(k as u8, &[40_000]), false);
    }
    drop(seed);

    // Give both stores the same initial order without relying on sleeps.
    for path in kv_files(&d.0) {
        let k = kv_store::read_header(&path).unwrap().tokens[0];
        let time = UNIX_EPOCH + Duration::from_secs(u64::from(k));
        fs::File::options().write(true).open(path).unwrap().set_modified(time).unwrap();
    }
    let writer = open(&d.0, cap, f);
    let peer = open(&d.0, cap, f);
    assert!(load(&peer, &[1, 7], &[]).is_some());
    save(&writer, &[3], &[], payload(3, &[40_000]), false);
    assert_eq!(writer.stats().evictions, 1);

    let check = open(&d.0, cap, f);
    assert!(check.lookup(&[1, 7], &[]).is_some(), "peer hit must survive eviction");
    assert!(check.lookup(&[2, 7], &[]).is_none());
    assert!(check.lookup(&[3, 7], &[]).is_some());
}

#[test]
fn kv_store_local_hit_advances_past_a_future_mtime() {
    use std::time::{Duration, SystemTime};

    let d = TempDir::new("lru-clock");
    let s = open(&d.0, 90_000, fp("clock")); // Room for two snapshots.
    let write = |k| save(&s, &[k], &[], payload(0, &[40_000]), false);
    write(1);
    let first = kv_files(&d.0).pop().unwrap();
    write(2);

    // Simulate a peer whose clock is ahead, then let the writer observe its hit.
    let ahead = SystemTime::now() + Duration::from_secs(3600);
    fs::File::options().write(true).open(first).unwrap().set_modified(ahead).unwrap();
    write(3);
    assert!(s.lookup(&[1, 7], &[]).is_some(), "writer missed the newer mtime");

    assert!(load(&s, &[3, 7], &[]).is_some());
    write(4);
    assert!(s.lookup(&[3, 7], &[]).is_some(), "local hit must outrank the observed mtime");
    assert!(s.lookup(&[1, 7], &[]).is_none());
}

#[test]
fn kv_store_cap_is_global_across_models_and_lru_survives_restart() {
    let d = TempDir::new("global");
    let entry = 50_000usize;
    let cap = (entry as u64 + 4096) * 2 + 100;
    let t: Vec<u32> = (0..40).collect();
    {
        let a = open(&d.0, cap, fp("model-a"));
        save(&a, &t[..20], &[], payload(1, &[entry]), false);
    }
    std::thread::sleep(std::time::Duration::from_millis(20));
    let b = open(&d.0, cap, fp("model-b"));
    save(&b, &t[..21], &[], payload(2, &[entry]), false);
    std::thread::sleep(std::time::Duration::from_millis(20));
    save(&b, &t[..22], &[], payload(3, &[entry]), false);
    let files = kv_files(&d.0);
    let total: u64 = files.iter().map(|p| fs::metadata(p).unwrap().len()).sum();
    assert!(total <= cap, "global usage {total} exceeds cap {cap}");
    assert_eq!(files.len(), 2);
    // Model A's older snapshot was the global LRU victim.
    let a = open(&d.0, cap, fp("model-a"));
    assert_eq!(a.stats().entries, 0);
    assert_eq!(b.stats().entries, 2);
}

#[test]
fn kv_store_ephemeral_checkpoints_are_superseded_and_clear_removes_all() {
    let d = TempDir::new("eph");
    let s = open(&d.0, 1 << 30, fp("a"));
    let t: Vec<u32> = (0..100).collect();
    save(&s, &t[..10], &[], payload(1, &[8]), false); // semantic, kept
    save(&s, &t[..40], &[], payload(2, &[8]), true); // periodic progress
    save(&s, &t[..80], &[], payload(3, &[8]), true); // supersedes 40
    assert_eq!(s.stats().entries, 2);
    assert_eq!(load(&s, &t[..50], &[]).unwrap().0, 10);
    assert_eq!(load(&s, &t, &[]).unwrap().0, 80);
    let (n, _) = s.clear();
    assert_eq!(n, 2);
    assert_eq!(s.stats().entries, 0);
    assert!(kv_files(&d.0).is_empty());
    // Directory-level management helpers (used by `inferrax cache status|clear`).
    save(&s, &t[..10], &[], payload(1, &[8]), false);
    let sum = kv_store::summarize_dir(&d.0);
    assert_eq!(sum.len(), 1);
    assert_eq!(sum[0].entries, 1);
    assert_eq!(sum[0].max_tokens, 10);
    assert_eq!(kv_store::clear_dir(&d.0).unwrap().0, 1);
    assert!(kv_files(&d.0).is_empty());
}

#[test]
fn kv_store_writer_backpressure_never_blocks() {
    let d = TempDir::new("backpressure");
    let mut cfg = KvStoreConfig::new(d.0.clone(), 1 << 30);
    cfg.queue_bytes = 64 << 10;
    let s = KvStore::open(cfg, fp("a")).unwrap();
    let t: Vec<u32> = (0..10_000).collect();
    let started = std::time::Instant::now();
    let mut accepted = 0;
    for k in 0..64usize {
        if s.submit(t[..100 + k].to_vec(), Vec::new(), 9, Vec::new(), Box::new(payload(k as u8, &[48 << 10])), false) {
            accepted += 1;
        }
    }
    assert!(started.elapsed() < std::time::Duration::from_secs(2), "submit must never block on I/O");
    s.flush();
    let st = s.stats();
    assert!(accepted >= 1);
    assert_eq!(st.writes as usize, accepted);
    assert_eq!(st.write_skips as usize, 64 - accepted);
}

#[test]
fn kv_store_concurrent_read_write_evict_stress() {
    let d = TempDir::new("stress");
    let entry = 20_000usize;
    let cap = (entry as u64 + 4096) * 6;
    let s = Arc::new(open(&d.0, cap, fp("a")));
    let base: Vec<u32> = (0..64).collect();
    let mut handles = Vec::new();
    for w in 0..4u32 {
        let s = Arc::clone(&s);
        let base = base.clone();
        handles.push(std::thread::spawn(move || {
            for k in 0..40u32 {
                let mut toks = base.clone();
                toks.push(10_000 + w * 1000 + k);
                let p = payload((w * 7 + k) as u8, &[entry]);
                let _ = s.submit(toks.clone(), Vec::new(), 9, Vec::new(), Box::new(p.clone()), k % 3 == 0);
                // Readers race eviction: every successful load must be bit-exact.
                let mut prompt = toks.clone();
                prompt.push(1);
                if let Some(hit) = s.lookup(&prompt, &[]) {
                    if let Ok((_, bufs)) = s.load(&hit, |h| {
                        Some(h.buffer_lens.iter().map(|&l| vec![0u8; l as usize]).collect::<Vec<Vec<u8>>>())
                    }) {
                        assert_eq!(bufs, p);
                    }
                }
            }
        }));
    }
    for h in handles {
        h.join().unwrap();
    }
    s.flush();
    let st = s.stats();
    assert!(st.bytes <= cap);
    let on_disk: u64 = kv_files(&d.0).iter().map(|p| fs::metadata(p).unwrap().len()).sum();
    assert!(on_disk <= cap);
    assert_eq!(st.corrupt, 0);
    // Every surviving entry is valid after a restart.
    drop(s);
    let s2 = open(&d.0, cap, fp("a"));
    assert_eq!(s2.stats().corrupt, 0);
    assert!(s2.stats().entries >= 1);
}

#[test]
fn kv_store_lookup_waits_for_matching_inflight_write_and_never_misses() {
    let d = TempDir::new("inflight");
    let s = open(&d.0, 1 << 30, fp("a"));
    let toks: Vec<u32> = (0..500).collect();
    let p = payload(99, &[512 << 10]);
    assert!(s.submit(toks[..400].to_vec(), Vec::new(), 9, b"m".to_vec(), Box::new(p.clone()), false));
    // Immediately look up without calling flush(): must hit the in-flight prefix!
    let (n, bufs, _) = load(&s, &toks, &[]).expect("lookup must wait for matching in-flight write");
    assert_eq!(n, 400);
    assert_eq!(bufs, p);
}

/// Build a CRC-valid `IRXKV001` header with arbitrary `buffer_lens` and `payload_len`
/// (used to craft adversarial sparse / zero-length-buffer test files).
fn craft_raw_header(
    fingerprint: Fingerprint,
    tokens: &[u32],
    kind: u32,
    buffer_lens: &[u64],
    meta: &[u8],
    payload_crc: u32,
) -> Vec<u8> {
    let mut var = Vec::new();
    for &t in tokens {
        var.extend_from_slice(&t.to_le_bytes());
    }
    for &l in buffer_lens {
        var.extend_from_slice(&l.to_le_bytes());
    }
    var.extend_from_slice(meta);
    let header_len = (128 + var.len()).div_ceil(64) * 64;
    var.resize(header_len - 128, 0);
    let payload_len: u64 = buffer_lens.iter().sum();
    let mut h = vec![0u8; 128];
    h[0..8].copy_from_slice(kv_store::MAGIC);
    h[8..12].copy_from_slice(&kv_store::FORMAT_VERSION.to_le_bytes());
    h[16..48].copy_from_slice(&fingerprint.0);
    h[48..56].copy_from_slice(&(header_len as u64).to_le_bytes());
    h[56..64].copy_from_slice(&payload_len.to_le_bytes());
    h[64..72].copy_from_slice(&(tokens.len() as u64).to_le_bytes());
    h[80..84].copy_from_slice(&(tokens.len() as u32).to_le_bytes());
    h[88..92].copy_from_slice(&kind.to_le_bytes());
    h[92..96].copy_from_slice(&(meta.len() as u32).to_le_bytes());
    h[96..100].copy_from_slice(&(buffer_lens.len() as u32).to_le_bytes());
    h[100..104].copy_from_slice(&payload_crc.to_le_bytes());
    h[104..108].copy_from_slice(&kv_store::crc32c_update(0, &var).to_le_bytes());
    let crc = kv_store::crc32c_update(0, &h[..124]);
    h[124..128].copy_from_slice(&crc.to_le_bytes());
    h.extend_from_slice(&var);
    h
}

#[test]
fn kv_store_rejects_sparse_oversized_and_zero_len_buffer_files() {
    let d = TempDir::new("adversarial");
    let f = fp("sparse");
    let cap = 1u64 << 20; // 1 MiB
    let toks: Vec<u32> = (0..128).collect();
    let s = open(&d.0, cap, f);

    // 1. Live sparse-file tampering (64 GiB st_size, ~4 KiB real disk, valid header CRCs):
    //    must be rejected BEFORE `alloc` is ever invoked, unlinked, and counted corrupt!
    save(&s, &toks[..64], &[], payload(1, &[128]), false);
    let target = kv_files(&d.0).pop().unwrap();
    let huge_payload: u64 = 64u64 << 30;
    let raw_hdr = craft_raw_header(f, &toks[..64], 6, &[huge_payload], b"m", 0);
    {
        let file = fs::OpenOptions::new().write(true).truncate(true).open(&target).unwrap();
        use std::io::Write;
        (&file).write_all(&raw_hdr).unwrap();
        file.set_len(raw_hdr.len() as u64 + huge_payload).unwrap();
    }
    let hit = s.lookup(&toks, &[]).unwrap();
    let res: Result<(_, Vec<Vec<u8>>), _> = s.load(&hit, |_h| {
        panic!("alloc must NEVER be called for an oversized sparse file");
    });
    assert!(res.is_err());
    assert!(!target.exists(), "oversized sparse file must be unlinked");
    assert_eq!(s.stats().corrupt, 1);

    // 2. Startup scan must immediately remove a crafted 64 GiB sparse file without indexing it.
    {
        let file = fs::OpenOptions::new().create(true).write(true).truncate(true).open(&target).unwrap();
        use std::io::Write;
        (&file).write_all(&raw_hdr).unwrap();
        file.set_len(raw_hdr.len() as u64 + huge_payload).unwrap();
    }
    drop(s);
    let s2 = open(&d.0, cap, f);
    assert_eq!(s2.stats().entries, 0);
    assert!(!target.exists(), "startup scan must remove oversized sparse file");

    // 3. Zero-length entry in `buffer_lens` must fail header validation (`corrupt = true`) & be unlinked.
    save(&s2, &toks[..64], &[], payload(2, &[128]), false);
    let target2 = kv_files(&d.0).pop().unwrap();
    let zero_hdr = craft_raw_header(f, &toks[..64], 6, &[0, 16], b"m", 0);
    let mut zero_file = zero_hdr;
    zero_file.extend_from_slice(&[0u8; 16]);
    fs::write(&target2, &zero_file).unwrap();
    assert!(kv_store::read_header(&target2).unwrap_err().contains("zero-length"));
    let hit2 = s2.lookup(&toks, &[]).unwrap();
    let res2: Result<(_, Vec<Vec<u8>>), _> = s2.load(&hit2, |_h| {
        panic!("alloc must NEVER be called for zero-length buffer_lens");
    });
    assert!(res2.is_err());
    assert!(!target2.exists(), "zero-length buffer file must be unlinked");
    assert_eq!(s2.stats().corrupt, 1);

    // 4. `submit` itself rejects zero-length payload buffers.
    assert!(!s2.submit(toks[..64].to_vec(), Vec::new(), 6, Vec::new(), Box::new(vec![Vec::new(), vec![1u8; 8]]), false));
    assert_eq!(s2.stats().write_skips, 1);
}

#[test]
fn kv_store_ignores_symlinks_in_summarize_and_load() {
    let d = TempDir::new("symlink");
    let ext = TempDir::new("symlink-ext");
    let f = fp("sym");
    let toks: Vec<u32> = (0..64).collect();
    let s = open(&d.0, 1 << 30, f);
    save(&s, &toks[..32], &[], payload(5, &[64]), false);
    let real_file = kv_files(&d.0).pop().unwrap();
    let outside = ext.0.join("outside.kvcache");
    fs::create_dir_all(&ext.0).unwrap();
    fs::copy(&real_file, &outside).unwrap();

    // Replace the indexed file with a symlink pointing outside.
    fs::remove_file(&real_file).unwrap();
    std::os::unix::fs::symlink(&outside, &real_file).unwrap();

    // `summarize_dir` must ignore symlinked `.kvcache` entries.
    assert!(kv_store::summarize_dir(&d.0).is_empty(), "summarize_dir must not follow symlinks");

    // `load` must refuse to follow the symlink and leave the external target untouched.
    let hit = s.lookup(&toks, &[]).unwrap();
    let res: Result<(_, Vec<Vec<u8>>), _> = s.load(&hit, |h| {
        Some(h.buffer_lens.iter().map(|&l| vec![0u8; l as usize]).collect())
    });
    assert!(res.is_err());
    assert!(outside.exists(), "external symlink target must never be deleted or modified");
}

#[test]
fn kv_store_active_job_counts_toward_queue_cap() {
    use std::sync::{Condvar, Mutex};

    struct BlockingPayload {
        data: Vec<u8>,
        gate: Arc<(Mutex<(bool, bool)>, Condvar)>,
    }
    impl kv_store::PayloadSource for BlockingPayload {
        fn count(&self) -> usize { 1 }
        fn bytes(&self, _index: usize) -> &[u8] {
            if std::thread::current().name() == Some("inferrax-kv-writer") {
                let (lock, cv) = &*self.gate;
                let mut g = lock.lock().unwrap();
                g.0 = true; // signal writer is actively holding this payload
                cv.notify_all();
                while !g.1 {
                    g = cv.wait(g).unwrap();
                }
            }
            &self.data
        }
    }

    let d = TempDir::new("active-cap");
    let mut cfg = KvStoreConfig::new(d.0.clone(), 1 << 30);
    cfg.queue_bytes = 100_000;
    let s = KvStore::open(cfg, fp("act")).unwrap();
    let gate = Arc::new((Mutex::new((false, false)), Condvar::new()));
    let toks: Vec<u32> = (0..100).collect();

    // Job 1 (70 KB) starts writing on the background thread and pauses mid-write.
    assert!(s.submit(
        toks[..40].to_vec(),
        Vec::new(),
        9,
        Vec::new(),
        Box::new(BlockingPayload { data: vec![7u8; 70_000], gate: Arc::clone(&gate) }),
        false,
    ));
    {
        let (lock, cv) = &*gate;
        let mut g = lock.lock().unwrap();
        while !g.0 {
            g = cv.wait(g).unwrap();
        }
    }
    // While Job 1 (70 KB) is actively writing, 70 KB + 40 KB = 110 KB > 100 KB queue_cap!
    assert!(!s.has_room(40_000), "active job bytes must be accounted in has_room");
    assert!(
        !s.submit(toks[..50].to_vec(), Vec::new(), 9, Vec::new(), Box::new(payload(2, &[40_000])), false),
        "active job bytes must prevent queued + active from exceeding queue_cap"
    );
    // Release Job 1 and wait for completion.
    {
        let (lock, cv) = &*gate;
        let mut g = lock.lock().unwrap();
        g.1 = true;
        cv.notify_all();
    }
    s.flush();
    // Once Job 1 finishes, `active_bytes` resets to 0 and Job 2 (40 KB) succeeds!
    assert!(s.has_room(40_000));
    assert!(s.submit(toks[..50].to_vec(), Vec::new(), 9, Vec::new(), Box::new(payload(2, &[40_000])), false));
    s.flush();
    assert_eq!(s.stats().writes, 2);
    assert_eq!(s.stats().write_skips, 1);
}

#[test]
fn kv_store_clear_wakes_lookup_waiter_and_submit_rejection_preserves_queued_job() {
    use std::sync::{Condvar, Mutex};

    struct BlockingPayload {
        data: Vec<u8>,
        gate: Arc<(Mutex<(bool, bool)>, Condvar)>,
    }
    impl kv_store::PayloadSource for BlockingPayload {
        fn count(&self) -> usize { 1 }
        fn bytes(&self, _index: usize) -> &[u8] {
            if std::thread::current().name() == Some("inferrax-kv-writer") {
                let (lock, cv) = &*self.gate;
                let mut g = lock.lock().unwrap();
                g.0 = true;
                cv.notify_all();
                while !g.1 {
                    g = cv.wait(g).unwrap();
                }
            }
            &self.data
        }
    }

    let d = TempDir::new("clear-coalesce");
    let mut cfg = KvStoreConfig::new(d.0.clone(), 1 << 30);
    cfg.queue_bytes = 100_000;
    let s = Arc::new(KvStore::open(cfg, fp("cc")).unwrap());
    let gate = Arc::new((Mutex::new((false, false)), Condvar::new()));
    let other_toks: Vec<u32> = (9000..9020).collect();
    let toks: Vec<u32> = (0..200).collect();

    // 1. Pause writer on unrelated Job 1 (60 KB) so Job 2 stays queued.
    assert!(s.submit(
        other_toks.clone(),
        Vec::new(),
        9,
        Vec::new(),
        Box::new(BlockingPayload { data: vec![1u8; 60_000], gate: Arc::clone(&gate) }),
        false,
    ));
    {
        let (lock, cv) = &*gate;
        let mut g = lock.lock().unwrap();
        while !g.0 {
            g = cv.wait(g).unwrap();
        }
    }
    // Queue Job 2 (ephemeral, 30 KB, tokens [0..50]). Total = 60 + 30 = 90 KB <= 100 KB.
    assert!(s.submit(toks[..50].to_vec(), Vec::new(), 9, Vec::new(), Box::new(payload(2, &[30_000])), true));

    // Submitting a superseding Job 3 (50 KB, tokens [0..80]) would need 60 + 50 = 110 KB > 100 KB
    // even after coalescing Job 2 -> MUST be rejected WITHOUT dropping Job 2!
    assert!(!s.submit(toks[..80].to_vec(), Vec::new(), 9, Vec::new(), Box::new(payload(3, &[50_000])), false));
    assert!(s.contains(&toks[..50], &[]), "rejected submit must NOT drop already-queued superseded job");

    // 2. Spawn a reader blocked in `lookup_bounded` waiting strictly on queued Job 2 (`toks[..50]`),
    //    then call `clear()` while Job 1 is STILL paused -> `clear()`'s `idle_cv.notify_all()` MUST
    //    wake `reader` BEFORE Job 1 is ever released!
    let (tx, rx) = std::sync::mpsc::channel();
    let s_reader = Arc::clone(&s);
    let q_toks = toks.clone();
    let reader = std::thread::spawn(move || {
        let res = s_reader.lookup_bounded(&q_toks, &[], 60);
        let _ = tx.send(res);
    });
    std::thread::sleep(std::time::Duration::from_millis(25));
    assert!(rx.try_recv().is_err(), "reader must be blocked waiting on queued Job 2");

    let s_clear = Arc::clone(&s);
    let clearer = std::thread::spawn(move || s_clear.clear());
    // Reader MUST wake up promptly from `clear()` even though Job 1 is still blocked!
    let hit = rx
        .recv_timeout(std::time::Duration::from_secs(2))
        .expect("clear() must notify idle_cv and wake lookup_bounded immediately");
    assert!(hit.is_none());
    reader.join().unwrap();

    // Now release Job 1 so `clear()` finishes `flush()`.
    {
        let (lock, cv) = &*gate;
        let mut g = lock.lock().unwrap();
        g.1 = true;
        cv.notify_all();
    }
    let _ = clearer.join().unwrap();

    // 3. Re-verify: when Job 2 IS NOT cleared, rejecting Job 3 preserves Job 2 and writes it to SSD.
    let gate2 = Arc::new((Mutex::new((false, false)), Condvar::new()));
    assert!(s.submit(
        other_toks,
        Vec::new(),
        9,
        Vec::new(),
        Box::new(BlockingPayload { data: vec![1u8; 60_000], gate: Arc::clone(&gate2) }),
        false,
    ));
    {
        let (lock, cv) = &*gate2;
        let mut g = lock.lock().unwrap();
        while !g.0 {
            g = cv.wait(g).unwrap();
        }
    }
    assert!(s.submit(toks[..50].to_vec(), Vec::new(), 9, Vec::new(), Box::new(payload(2, &[30_000])), true));
    assert!(!s.submit(toks[..80].to_vec(), Vec::new(), 9, Vec::new(), Box::new(payload(3, &[50_000])), false));
    {
        let (lock, cv) = &*gate2;
        let mut g = lock.lock().unwrap();
        g.1 = true;
        cv.notify_all();
    }
    s.flush();
    let (n, bufs, _) = load(&s, &toks, &[]).expect("preserved Job 2 must land on disk");
    assert_eq!(n, 50);
    assert_eq!(bufs, payload(2, &[30_000]));
}

#[test]
fn kv_store_future_mtime_and_same_pid_active_tmp_survive_open_and_clear_dir() {
    use std::sync::{Condvar, Mutex};

    struct BlockingPayload {
        data: Vec<u8>,
        gate: Arc<(Mutex<(bool, bool)>, Condvar)>,
    }
    impl kv_store::PayloadSource for BlockingPayload {
        fn count(&self) -> usize { 1 }
        fn bytes(&self, _index: usize) -> &[u8] {
            if std::thread::current().name() == Some("inferrax-kv-writer") {
                let (lock, cv) = &*self.gate;
                let mut g = lock.lock().unwrap();
                g.0 = true;
                cv.notify_all();
                while !g.1 {
                    g = cv.wait(g).unwrap();
                }
            }
            &self.data
        }
    }

    let d = TempDir::new("future-tmp");
    let f = fp("ftmp");
    let s1 = open(&d.0, 1 << 30, f);
    let sub = s1.dir().to_path_buf();

    // 1. A foreign temp file with a FUTURE mtime (clock skew) MUST NOT be treated as stale!
    let future_tmp = sub.join(".tmp.999997.42");
    fs::write(&future_tmp, b"skewed-live").unwrap();
    let future_time = std::time::SystemTime::now() + std::time::Duration::from_secs(3600);
    fs::File::options().write(true).open(&future_tmp).unwrap().set_modified(future_time).unwrap();

    // 2. Start an in-flight write on `s1` and pause mid-write while `s1` holds its `.tmp.<our_pid>.*`.
    let gate = Arc::new((Mutex::new((false, false)), Condvar::new()));
    let toks: Vec<u32> = (0..64).collect();
    assert!(s1.submit(
        toks[..32].to_vec(),
        Vec::new(),
        9,
        Vec::new(),
        Box::new(BlockingPayload { data: vec![5u8; 4096], gate: Arc::clone(&gate) }),
        false,
    ));
    {
        let (lock, cv) = &*gate;
        let mut g = lock.lock().unwrap();
        while !g.0 {
            g = cv.wait(g).unwrap();
        }
    }
    // Actively writing job must be counted in `pending_writes` even when `jobs` queue is empty.
    assert_eq!(s1.stats().pending_writes, 1);

    // 3. Opening a second store `s2` in the SAME process MUST preserve both `future_tmp`
    //    AND `s1`'s active `.tmp.<our_pid>.*`, and `s2`'s own writes must not collide on tmp_seq!
    let s2 = open(&d.0, 1 << 30, f);
    assert!(future_tmp.exists(), "future-mtime foreign temp file must survive open()");
    save(&s2, &toks[..40], &[], payload(8, &[512]), false);
    assert_eq!(s2.stats().writes, 1);

    // `clear_dir` must also leave fresh/future foreign temp files intact.
    let _ = kv_store::clear_dir(&d.0).unwrap();
    assert!(future_tmp.exists(), "future-mtime foreign temp file must survive clear_dir()");

    // Release `s1`'s active write: must still finish cleanly without ENOENT/collision!
    {
        let (lock, cv) = &*gate;
        let mut g = lock.lock().unwrap();
        g.1 = true;
        cv.notify_all();
    }
    s1.flush();
    assert_eq!(s1.stats().pending_writes, 0);
    assert_eq!(s1.stats().writes, 1);
    assert!(load(&s1, &toks, &[]).is_some(), "in-flight write must survive concurrent same-PID open()");
}

#[test]
fn kv_store_rejects_hardlinks_preserves_entry_on_alloc_none_and_validates_bounds() {
    let d = TempDir::new("hardlink");
    let ext = TempDir::new("hardlink-ext");
    let f = fp("hl");
    let toks: Vec<u32> = (0..128).collect();
    let s = open(&d.0, 1 << 30, f);
    save(&s, &toks[..64], &[], payload(3, &[256]), false);
    let real_file = kv_files(&d.0).pop().unwrap();

    // 1. Transient `alloc` returning `None` must NOT forget the valid snapshot or leak its bytes.
    let hit = s.lookup(&toks, &[]).unwrap();
    let fail: Result<(_, Vec<Vec<u8>>), _> = s.load(&hit, |_| None);
    assert!(fail.is_err());
    assert_eq!(s.stats().entries, 1, "transient alloc failure must keep valid snapshot indexed");
    assert_eq!(s.stats().corrupt, 0);
    let (n, bufs, _) = load(&s, &toks, &[]).expect("subsequent load after transient alloc failure must succeed");
    assert_eq!(n, 64);
    assert_eq!(bufs, payload(3, &[256]));

    // 2. Replace indexed file with a hardlink (`nlink == 2`) to an external file.
    fs::create_dir_all(&ext.0).unwrap();
    let external = ext.0.join("secret.dat");
    fs::copy(&real_file, &external).unwrap();
    let old_mtime = std::time::SystemTime::now() - std::time::Duration::from_secs(7200);
    fs::File::options().write(true).open(&external).unwrap().set_modified(old_mtime).unwrap();
    let mtime_before = fs::metadata(&external).unwrap().modified().unwrap();
    fs::remove_file(&real_file).unwrap();
    fs::hard_link(&external, &real_file).unwrap();

    assert!(kv_store::summarize_dir(&d.0).is_empty(), "summarize_dir must ignore hardlinks");
    let hit2 = s.lookup(&toks, &[]).unwrap();
    let hl_res: Result<(_, Vec<Vec<u8>>), _> = s.load(&hit2, |h| {
        Some(h.buffer_lens.iter().map(|&l| vec![0u8; l as usize]).collect())
    });
    assert!(hl_res.is_err(), "load must refuse hardlinked snapshot");
    assert!(external.exists());
    assert_eq!(
        fs::metadata(&external).unwrap().modified().unwrap(),
        mtime_before,
        "external hardlink target mtime must never be modified"
    );
    drop(s);
    let s2 = open(&d.0, 1 << 30, f);
    assert_eq!(s2.stats().entries, 0, "startup scan must ignore hardlinked files");

    // 3. `submit` rejects out-of-bounds image_keys and handles `cap_bytes == 0` cleanly.
    let bad_img = ImageSpanKey { start: 60, n_tokens: 10, hash: 1 };
    assert!(!s2.submit(toks[..64].to_vec(), vec![bad_img], 9, Vec::new(), Box::new(payload(1, &[64])), false));
    let zero_dir = TempDir::new("zero-cap");
    let sz = open(&zero_dir.0, 0, f);
    assert!(!sz.submit(toks[..16].to_vec(), Vec::new(), 9, Vec::new(), Box::new(payload(1, &[64])), false));
    assert_eq!(sz.stats().entries, 0);

    // 4. Straddling image span must NOT supersede a shorter text-only ephemeral snapshot.
    let img_dir = TempDir::new("straddle");
    let si = open(&img_dir.0, 1 << 30, f);
    save(&si, &toks[..50], &[], payload(1, &[64]), true);
    let straddle = ImageSpanKey { start: 40, n_tokens: 20, hash: 0xbeef };
    save(&si, &toks[..100], &[straddle], payload(2, &[64]), false);
    assert_eq!(si.stats().entries, 2, "straddling image span must not delete text-only ephemeral prefix");
    assert_eq!(load(&si, &toks[..60], &[]).unwrap().0, 50);

    // 5. Bloated header padding (var.len() > pad(FIXED + need) - FIXED) is rejected.
    let bloat = img_dir.0.join("bloat.kvcache");
    let mut var = Vec::new();
    for &t in &toks[..4] {
        var.extend_from_slice(&t.to_le_bytes());
    }
    var.extend_from_slice(&16u64.to_le_bytes());
    var.resize(4096 - 128, 0); // inflated far beyond exact 64-byte alignment
    let mut h = vec![0u8; 128];
    h[0..8].copy_from_slice(kv_store::MAGIC);
    h[8..12].copy_from_slice(&kv_store::FORMAT_VERSION.to_le_bytes());
    h[16..48].copy_from_slice(&f.0);
    h[48..56].copy_from_slice(&4096u64.to_le_bytes());
    h[56..64].copy_from_slice(&16u64.to_le_bytes());
    h[64..72].copy_from_slice(&4u64.to_le_bytes());
    h[80..84].copy_from_slice(&4u32.to_le_bytes());
    h[88..92].copy_from_slice(&9u32.to_le_bytes());
    h[96..100].copy_from_slice(&1u32.to_le_bytes());
    h[104..108].copy_from_slice(&kv_store::crc32c_update(0, &var).to_le_bytes());
    let hcrc = kv_store::crc32c_update(0, &h[..124]);
    h[124..128].copy_from_slice(&hcrc.to_le_bytes());
    h.extend_from_slice(&var);
    h.extend_from_slice(&[0u8; 16]);
    fs::write(&bloat, &h).unwrap();
    assert!(kv_store::read_header(&bloat).is_err(), "inflated header padding must be rejected");
}

#[test]
fn kv_store_multiprocess_shared_dir_enforces_cap_and_reconciles_external_deletes() {
    let d = TempDir::new("multiproc");
    let f = fp("shared");
    let entry = 40_000usize;
    let cap = (entry as u64 + 4096) * 3 + 1000;
    // Two independent stores opened simultaneously on the exact same model directory.
    let a = open(&d.0, cap, f);
    let b = open(&d.0, cap, f);
    let base: Vec<u32> = (0..16).collect();
    let prompt = |k: u32| -> Vec<u32> { base.iter().copied().chain([2000 + k, 7]).collect() };

    save(&a, &prompt(0)[..17], &[], payload(0, &[entry]), false);
    std::thread::sleep(std::time::Duration::from_millis(5));
    save(&a, &prompt(1)[..17], &[], payload(1, &[entry]), false);
    std::thread::sleep(std::time::Duration::from_millis(5));
    // `b` was opened BEFORE `a` wrote, yet `b`'s cap enforcement must see `a`'s files in `self.dir`!
    save(&b, &prompt(2)[..17], &[], payload(2, &[entry]), false);
    std::thread::sleep(std::time::Duration::from_millis(5));
    save(&b, &prompt(3)[..17], &[], payload(3, &[entry]), false);

    let on_disk: u64 = kv_files(&d.0).iter().map(|p| fs::metadata(p).unwrap().len()).sum();
    assert!(on_disk <= cap, "shared-dir multi-instance usage {on_disk} exceeded cap {cap}");
    assert_eq!(kv_files(&d.0).len(), 3);

    // Externally delete one of `b`'s files (simulating `cache clear` / peer unlink),
    // then save another entry on `b`: `b` must drop the vanished ghost cleanly and keep live files.
    let doomed = kv_files(&d.0).pop().unwrap();
    fs::remove_file(&doomed).unwrap();
    save(&b, &prompt(4)[..17], &[], payload(4, &[entry]), false);
    let on_disk2: u64 = kv_files(&d.0).iter().map(|p| fs::metadata(p).unwrap().len()).sum();
    assert!(on_disk2 <= cap);
    assert_eq!(kv_files(&d.0).len(), 3);

    // `a.clear()` must remove ALL snapshots in the shared model dir (including `b`'s).
    let (cleared, _) = a.clear();
    assert_eq!(cleared, 3);
    assert!(kv_files(&d.0).is_empty());

    // `clear_dir` refuses a regular file path and refuses a symlinked root.
    let reg = d.0.join("not-a-dir");
    fs::write(&reg, b"x").unwrap();
    assert!(kv_store::clear_dir(&reg).is_err());
    let sym = d.0.join("sym-root");
    std::os::unix::fs::symlink(&d.0, &sym).unwrap();
    assert!(kv_store::clear_dir(&sym).is_err());
}
