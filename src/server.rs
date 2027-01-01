//! OpenAI- and Anthropic-compatible local HTTP/1.1 + SSE inference server.
//!
//! Pure standard-library TCP networking paired with `serde_json`, `tokenizers`,
//! eSurge continuous batching (`Scheduler`), and optional `DFlash2` speculation.
//! Zero external web framework dependencies.
//!
//! Supported endpoints:
//! - `GET  /health`
//! - `GET  /v1/models`, `GET /v1/models/:id`
//! - `POST /v1/chat/completions` (OpenAI Chat Completions, sync & SSE streaming, thinking & tool calls)
//! - `POST /v1/responses` (OpenAI Responses API for Codex CLI, sync & SSE streaming, reasoning & tools)
//! - `POST /v1/completions` (OpenAI Legacy Completions, sync & SSE streaming)
//! - `POST /v1/messages` (Anthropic Messages API, sync & SSE streaming, thinking & tool_use)
//! - `POST /v1/messages/count_tokens` (Anthropic token counter)

use crate::{
    ActQuantMode, Checkpoint, DFlash2, GenerationControls, QuantFormat, SamplingParams, ToolCallMarkers,
    ToolNameGrammar,
    harness::{
        Harness, HarnessMessage, HarnessOutput, HarnessProtocol, HarnessServerMeta,
        HarnessToolCall, resolve_harness,
    },
    scheduler::{CacheLookup, DraftStats, PrefixCacheStats, Scheduler, SchedulerOptions},
    ui::{self, CompletedReqView, DashboardSample, LiveReqView, RequestLog, log_server_request_with_disk},
    vision::{
        EncodedImage, ImageInput, ImageSpan, PromptMultimodal, VisionConfig, VisionEncoder,
        decode_and_resize_rgb, smart_resize,
    },
};
use serde_json::{Map, Value, json};
use std::collections::{HashMap, HashSet, VecDeque};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
#[cfg(unix)]
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, mpsc};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tokenizers::Tokenizer;

const MAX_HEADER_BYTES: usize = 64 * 1024;
const MAX_BODY_BYTES: usize = 32 * 1024 * 1024;

/// Default HTTP listen port for `inferrax serve`.
pub const DEFAULT_PORT: u16 = 11559;

/// Configuration for [`Server`].
#[derive(Clone, Debug)]
pub struct ServerConfig {
    pub model_dir: PathBuf,
    pub model_name: String,
    pub host: String,
    pub port: u16,
    pub shared_cache_bytes: usize,
    /// True when the caller explicitly requested `shared_cache_bytes` (prevents auto-sizing override).
    pub shared_cache_explicit: bool,
    pub expert_cache_bytes: usize,
    /// Maximum concurrently active sequences (concurrency / `--cc`).
    pub max_sequences: usize,
    /// Maximum context length per request (`--max-model-len`).
    /// `None` uses `min(32768, max_position_embeddings)` for Qwen4 and the model's context limit otherwise.
    pub max_model_len: Option<usize>,
    pub token_budget: usize,
    pub lookahead: usize,
    /// True when the caller explicitly passed `--lookahead` (allows `--lookahead 0` to disable MTP/spec).
    pub lookahead_explicit: bool,
    pub draft_dir: Option<PathBuf>,
    /// Optional PEFT LoRA adapter directory (`--lora <DIR>`).
    pub lora_dir: Option<PathBuf>,
    pub draft_format: QuantFormat,
    /// True when the caller explicitly passed `--draft-format`.
    pub draft_format_explicit: bool,
    /// `None` enables adaptive Dinkelbach throughput sizing; `Some(v)` uses fixed cumulative clip.
    pub draft_clip: Option<f32>,
    /// Default reasoning effort for thinking-capable models (`"off"`, `"low"`, `"high"`, `"xhigh"`).
    pub default_thinking: String,
    /// Number of finished GPU decoder states kept warm for multi-turn prefix cache hits (`0` disables).
    pub prefix_cache_entries: usize,
    /// Persistent SSD prefix-cache root (`None` = `kv_store::default_cache_dir()`).
    pub prefix_cache_dir: Option<PathBuf>,
    /// Hard disk cap for the SSD prefix cache in bytes (`0` disables the SSD tier).
    pub prefix_cache_disk_bytes: u64,
    /// Minimum prefix length in tokens before persisting to SSD.
    pub prefix_cache_min_tokens: usize,
    /// Optional 256-bit key file (32 raw bytes or 64 hex chars) enabling AES-256-GCM at-rest encryption.
    pub prefix_cache_key_file: Option<PathBuf>,
    /// KV cache storage precision (`Fp16`, `Int8`, or `Fp32`).
    pub kv_cache: crate::KvCacheMode,
    /// Optional target-model weight quantization format (`--quant` / `--model-format`).
    pub target_quant: Option<QuantFormat>,
    /// Dynamic activation quantization mode (`--act-quant`).
    pub act_quant: ActQuantMode,
    /// Active serving harness (`"openai"`, `"chat"`, `"xerxes"`, etc.).
    pub harness: String,
    /// Emit concise per-request live telemetry lines to `stderr`.
    pub log_requests: bool,
}

/// Query total physical unified memory (`hw.memsize`) on macOS (`0` if unavailable).
pub fn total_memory_bytes() -> u64 {
    #[cfg(target_os = "macos")]
    {
        unsafe extern "C" {
            fn sysctlbyname(
                name: *const std::ffi::c_char,
                oldp: *mut std::ffi::c_void,
                oldlenp: *mut usize,
                newp: *const std::ffi::c_void,
                newlen: usize,
            ) -> std::ffi::c_int;
        }
        let mut mem: u64 = 0;
        let mut len = std::mem::size_of::<u64>();
        // SAFETY: `hw.memsize\0` is NUL-terminated and `mem` is valid for `len` bytes.
        let rc = unsafe {
            sysctlbyname(
                c"hw.memsize".as_ptr(),
                (&mut mem as *mut u64).cast(),
                &mut len,
                std::ptr::null(),
                0,
            )
        };
        if rc == 0 && mem > 0 {
            return mem;
        }
    }
    0
}

/// Query live available (immediately allocatable without swapping anonymous RAM) memory
/// bytes on macOS via Mach `host_statistics64(HOST_VM_INFO64)`.
/// Note: `os_proc_available_memory()` returns `0` for non-Jetsam macOS CLI processes, so
/// Mach VM statistics are required to reflect real-time RAM pressure when other apps are open.
pub fn available_memory_bytes() -> u64 {
    #[cfg(target_os = "macos")]
    {
        unsafe extern "C" {
            fn mach_host_self() -> u32;
            fn host_page_size(host: u32, out_page_size: *mut usize) -> i32;
            fn host_statistics64(
                host: u32,
                flavor: i32,
                host_info_out: *mut u32,
                host_info_out_cnt: *mut u32,
            ) -> i32;
            fn os_proc_available_memory() -> usize;
        }
        const HOST_VM_INFO64: i32 = 4;
        const HOST_VM_INFO64_COUNT: u32 = 104;
        // Exact `vm_statistics64_data_t` u32 word indices on macOS arm64/x86_64:
        // free=0, wire=3, purgeable=22, speculative=23, compressor=32, external=34, internal=35
        let mut info = [0u32; HOST_VM_INFO64_COUNT as usize];
        let mut count = HOST_VM_INFO64_COUNT;
        let mut page_size: usize = 0;
        let host = unsafe { mach_host_self() };
        let kr_ps = unsafe { host_page_size(host, &mut page_size) };
        let kr_vm = unsafe { host_statistics64(host, HOST_VM_INFO64, info.as_mut_ptr(), &mut count) };
        if kr_ps == 0 && kr_vm == 0 && page_size > 0 && count >= 36 {
            let ps = page_size as u64;
            let free = info[0] as u64;
            let wire = info[3] as u64;
            let purgeable = info[22] as u64;
            let speculative = info[23] as u64;
            let compressor = info[32] as u64;
            let external = info[34] as u64;
            let internal = info[35] as u64;
            let reclaimable = free
                .saturating_add(speculative)
                .saturating_add(external)
                .saturating_add(purgeable)
                .saturating_mul(ps);
            let total = total_memory_bytes();
            let non_reclaimable = wire
                .saturating_add(internal.saturating_sub(purgeable))
                .saturating_add(compressor)
                .saturating_mul(ps);
            let avail = if total > 0 {
                reclaimable.min(total.saturating_sub(non_reclaimable))
            } else {
                reclaimable
            };
            let jetsam = unsafe { os_proc_available_memory() } as u64;
            return if jetsam > 0 { avail.min(jetsam) } else { avail };
        }
        let avail = unsafe { os_proc_available_memory() };
        if avail > 0 {
            return avail as u64;
        }
    }
    0
}

/// Choose the recommended default DFlash2 lookahead depth for the current Mac.
/// Apple10 (M5+) hardware NAX with >= 44 GiB RAM uses the full branching-tree budget;
/// pre-M5 (Metal 4.0/3.2 without native NAX) and <= 36 GiB Macs default to 5 drafts
/// to avoid linear-verify / SLRU expert-cache thrashing.
pub fn default_dflash2_lookahead(model: &Checkpoint, draft: &DFlash2) -> usize {
    let gib = total_memory_bytes() >> 30;
    let enough_ram = gib == 0 || gib >= 44;
    if model.has_native_nax() && enough_ram {
        draft.max_tree_drafts()
    } else {
        5.min(draft.max_drafts())
    }
}

/// Choose the recommended default DFlash2 quantization format when the caller did not
/// pass `--draft-format`. Uses `MxFp8` for Inkling-2 and `MxFp4` otherwise (fastest
/// measured format on both Apple10 NAX and pre-M5 SIMT paths).
pub fn default_dflash2_format(model: &Checkpoint) -> QuantFormat {
    if model.is_inkling2_mtp_target() {
        QuantFormat::MxFp8
    } else {
        QuantFormat::MxFp4
    }
}

/// Non-destructive check for whether the remote HTTP client has closed or reset its TCP
/// socket (`MSG_PEEK | MSG_DONTWAIT`). Consumes zero bytes and returns `false` while live.
pub(crate) fn is_peer_disconnected(stream: &TcpStream) -> bool {
    #[cfg(unix)]
    {
        unsafe extern "C" {
            fn recv(
                fd: std::ffi::c_int,
                buf: *mut std::ffi::c_void,
                len: usize,
                flags: std::ffi::c_int,
            ) -> isize;
        }
        #[cfg(any(target_os = "macos", target_os = "freebsd", target_os = "netbsd", target_os = "openbsd"))]
        const FLAGS: std::ffi::c_int = 0x2 | 0x80; // MSG_PEEK | MSG_DONTWAIT
        #[cfg(target_os = "linux")]
        const FLAGS: std::ffi::c_int = 0x2 | 0x40; // MSG_PEEK | MSG_DONTWAIT
        let mut byte = 0u8;
        let n = unsafe { recv(stream.as_raw_fd(), (&mut byte as *mut u8).cast(), 1, FLAGS) };
        if n == 0 {
            return true;
        }
        if n < 0 {
            let kind = std::io::Error::last_os_error().kind();
            return !matches!(
                kind,
                std::io::ErrorKind::WouldBlock | std::io::ErrorKind::Interrupted
            );
        }
        false
    }
    #[cfg(not(unix))]
    {
        let _ = stream;
        false
    }
}

enum RecvPoll {
    Event(TokenEvent),
    Disconnected,
    PeerDisconnected,
}

const PEER_POLL_INTERVAL: Duration = Duration::from_millis(250);

fn recv_token_or_disconnect<F>(
    rx: &mpsc::Receiver<TokenEvent>,
    stream: &mut TcpStream,
    keepalive_every: Option<Duration>,
    mut on_keepalive: F,
) -> RecvPoll
where
    F: FnMut(&mut TcpStream) -> bool,
{
    let mut last_keepalive = Instant::now();
    loop {
        match rx.recv_timeout(PEER_POLL_INTERVAL) {
            Ok(ev) => return RecvPoll::Event(ev),
            Err(mpsc::RecvTimeoutError::Disconnected) => return RecvPoll::Disconnected,
            Err(mpsc::RecvTimeoutError::Timeout) => {
                if is_peer_disconnected(stream) {
                    return RecvPoll::PeerDisconnected;
                }
                if let Some(interval) = keepalive_every {
                    if last_keepalive.elapsed() >= interval {
                        if !on_keepalive(stream) {
                            return RecvPoll::PeerDisconnected;
                        }
                        last_keepalive = Instant::now();
                    }
                }
            }
        }
    }
}

/// Query physical unified memory (`hw.memsize`) to choose a sensible bounded
/// default MoE expert cache size when the caller does not pass `--expert-cache-mib`.
/// Experts remain 100% lazily loaded on demand within this hard bound.
pub fn default_expert_cache_bytes() -> usize {
    let mem = total_memory_bytes();
    if mem > 0 {
        let gib = mem >> 30;
        if gib >= 60 {
            return 24576 << 20;
        } else if gib >= 44 {
            return 16384 << 20;
        } else if gib >= 30 {
            // Stay safely below macOS's ~21 GiB wired GPU cap on 32-36 GiB Macs.
            return 8192 << 20;
        } else {
            let capped = ((mem as usize) / 4) & !((256 << 20) - 1);
            return capped.clamp(2048 << 20, 6144 << 20);
        }
    }
    8192 << 20
}

/// Recommended `(shared_cache_bytes, expert_cache_bytes)` for a loaded checkpoint
/// based on host memory, architecture, and per-layer weight bit widths.
pub fn recommended_cache_budgets(model: &Checkpoint) -> (usize, usize) {
    let model_type = model
        .text()
        .get("model_type")
        .and_then(Value::as_str)
        .unwrap_or("");
    let q4_prefix = if model.has("language_model.model.embed_tokens.weight") {
        "language_model.model"
    } else {
        "model"
    };
    let q4_head = if model.has("language_model.lm_head.weight") {
        "language_model.lm_head"
    } else {
        "lm_head"
    };
    let qwen4_wide_shared = model_type == "qwen4_moe_text"
        && [
            format!("{q4_prefix}.layers.0.mlp.shared_expert.gate_proj"),
            format!("{q4_prefix}.layers.0.linear_attn.in_proj_qkv"),
            format!("{q4_prefix}.layers.0.self_attn.q_proj"),
            format!("{q4_prefix}.layers.3.self_attn.q_proj"),
            format!("{q4_prefix}.layers.3.self_attn.o_proj"),
            q4_head.to_owned(),
        ]
        .iter()
        .any(|name| {
            model.inspect_matrix(name).ok().is_some_and(|m| {
                m.affine.is_some_and(|q| q.bits > 4)
                    || m.quant.is_some_and(|(f, _)| f.nominal_bits() > 4)
            })
        });
    let host_bytes = total_memory_bytes();
    let host_gib = host_bytes >> 30;
    let low_ram = host_gib > 0 && host_gib < 40;
    let shared_bytes = if matches!(model_type, "muse_glimmer" | "muse_glimmer_text") {
        // Dense transformer: size shared cache from actual non-vision, non-embedding weight bytes
        // (+16% for BF16 g64 scale/bias expansion & alignment) bounded to <= 78% of host RAM (`0 B` swap).
        let mut raw_bytes: u64 = 0;
        for (name, dtype, shape) in model.tensors() {
            if name.contains("vision") || name.contains("embed_tokens") || name.contains("perception") {
                continue;
            }
            let elems: u64 = shape.iter().try_fold(1u64, |acc, &d| acc.checked_mul(d as u64)).unwrap_or(0);
            raw_bytes = raw_bytes.saturating_add(elems.saturating_mul(dtype.bitsize() as u64).div_ceil(8));
        }
        let needed = (raw_bytes.saturating_mul(116) / 100).max(2048 << 20);
        let ram_cap = if host_bytes > 0 {
            let pct = host_bytes.saturating_mul(78) / 100;
            let headroom = host_bytes.saturating_sub(6 << 30);
            pct.max(headroom).min(host_bytes.saturating_sub(2 << 30)).max(2048 << 20)
        } else {
            needed
        };
        usize::try_from(needed.min(ram_cap)).unwrap_or(2048 << 20)
    } else if matches!(model_type, "deepseek_v41" | "deepseek_v41_text") {
        if model.is_janght_deepseek_v41() {
            if low_ram { 7168 << 20 } else { 8192 << 20 }
        } else if low_ram {
            10240 << 20
        } else {
            12288 << 20
        }
    } else if matches!(
        model_type,
        "deepseek_v3" | "deepseek_v3_text" | "deepseek_v32" | "deepseek_v4" | "deepseek_v2"
    ) {
        if low_ram { 4096 << 20 } else { 6144 << 20 }
    } else if model_type == "mistral_large5" {
        let wide_m5 = model.text().get("hidden_size").and_then(Value::as_u64).unwrap_or(0) > 3072;
        if wide_m5 {
            20480 << 20
        } else if low_ram {
            4096 << 20
        } else {
            6144 << 20
        }
    } else if matches!(model_type, "inkling2" | "inkling2_text") {
        if low_ram { 3072 << 20 } else { 4096 << 20 }
    } else if matches!(model_type, "inkling2_loop" | "inkling2_loop_text") {
        2048 << 20
    } else if matches!(model_type, "qwen3_5_text" | "qwen3_5") {
        if low_ram { 6144 << 20 } else { 10240 << 20 }
    } else if qwen4_wide_shared {
        if low_ram { 3072 << 20 } else { 5120 << 20 }
    } else {
        2048 << 20
    };
    let expert_bytes = if matches!(model_type, "qwen3_5_text" | "qwen3_5" | "muse_glimmer" | "muse_glimmer_text") {
        0
    } else if matches!(model_type, "deepseek_v41" | "deepseek_v41_text") {
        // Dynamically size the expert slab cache from both physical RAM and live Mach
        // `host_statistics64` reclaimable headroom so we maximize Zipf hit rate while
        // guaranteeing 0 B swap growth!
        // - 1.4-bit JANGHT (~7.8 GiB shared + 2.6 GiB resident DSpark MTP): ~32-36 GiB (~40-44% of all 384 experts)
        // - 3-bit affine (~10.7 GiB shared, or ~8.7 GiB under `--quant mxfp8`): ~28-31 GiB.
        if host_bytes >= (48 << 30) {
            let m3_mode = std::env::var("EMLX_METAL_VERSION").ok().as_deref() == Some("3");
            let avail = available_memory_bytes();
            let (host_cap, reserve) = if model.is_janght_deepseek_v41() {
                (
                    host_bytes.saturating_sub(34 << 30),
                    if m3_mode { 23u64 << 30 } else { 20u64 << 30 },
                )
            } else {
                let quant_bonus: u64 = if model.target_quant().is_some() { 2 << 30 } else { 0 };
                (
                    host_bytes.saturating_sub(35 << 30).saturating_add(quant_bonus),
                    if m3_mode { 22u64 << 30 } else { (19u64 << 30).saturating_sub(quant_bonus) },
                )
            };
            let dyn_cap = if avail > 0 {
                avail.saturating_sub(reserve).min(host_cap)
            } else {
                host_bytes.saturating_sub(reserve.saturating_add(14 << 30)).min(host_cap)
            };
            let aligned = dyn_cap & !((256u64 << 20) - 1);
            usize::try_from(aligned.max(8 << 30)).unwrap_or(default_expert_cache_bytes())
        } else if host_bytes > 0 {
            let cap = host_bytes.saturating_sub(18 << 30).max(4 << 30);
            usize::try_from(cap).unwrap_or(default_expert_cache_bytes())
        } else {
            default_expert_cache_bytes()
        }
    } else {
        default_expert_cache_bytes()
    };
    (shared_bytes, expert_bytes)
}

impl ServerConfig {
    pub fn new(model_dir: PathBuf) -> Self {
        let model_name = model_dir
            .file_name()
            .and_then(|s| s.to_str())
            .filter(|s| !s.is_empty())
            .unwrap_or("inferrax-model")
            .to_owned();
        Self {
            model_dir,
            model_name,
            host: "127.0.0.1".to_owned(),
            port: DEFAULT_PORT,
            shared_cache_bytes: 2048 << 20,
            shared_cache_explicit: false,
            expert_cache_bytes: default_expert_cache_bytes(),
            max_sequences: 8,
            max_model_len: None,
            token_budget: 24576,
            lookahead: 0,
            lookahead_explicit: false,
            draft_dir: None,
            lora_dir: None,
            draft_format: QuantFormat::MxFp4,
            draft_format_explicit: false,
            draft_clip: None,
            default_thinking: "high".to_owned(),
            prefix_cache_entries: 1,
            prefix_cache_dir: None,
            prefix_cache_disk_bytes: crate::kv_store::DEFAULT_DISK_CAP,
            prefix_cache_min_tokens: crate::scheduler::DEFAULT_DISK_MIN_TOKENS,
            prefix_cache_key_file: None,
            kv_cache: crate::KvCacheMode::Fp16,
            target_quant: None,
            act_quant: ActQuantMode::Auto,
            harness: "openai".to_owned(),
            log_requests: false,
        }
    }
}

/// Snapshot of live server metrics for shutdown summaries and dashboards.
#[derive(Clone, Default)]
pub struct ServerStats {
    pub prefix: PrefixCacheStats,
    pub draft: DraftStats,
    pub expert_resident_bytes: usize,
    pub expert_hits: usize,
    pub expert_misses: usize,
    pub shared_cache_bytes: usize,
    pub memory: crate::MemoryStats,
    pub active_requests: usize,
    pub total_requests: u64,
}

/// Minimal conversation turn for the interactive `inferrax chat` CLI.
#[derive(Clone, Debug)]
pub struct ChatTurn {
    pub role: String,
    pub content: String,
    pub reasoning: String,
}

/// Decoded delta emitted by [`ChatStream`].
#[derive(Debug, PartialEq, Eq)]
pub enum ChatDelta {
    Thinking(String),
    Text(String),
    ToolCall { name: String, arguments_json: String },
}

/// Reusable model-aware chat template & tokenizer for interactive CLI chat.
pub struct ChatFormatter(ChatTokenizer);

/// Incremental reasoning/text/tool stream parser for interactive CLI chat.
pub struct ChatStream(StreamParser);

impl ChatFormatter {
    pub fn load(model_dir: &Path, model_type: &str, eos_ids: Vec<u32>) -> Result<Self, String> {
        ChatTokenizer::load(model_dir, model_type, eos_ids).map(Self)
    }

    pub fn template_name(&self) -> &'static str {
        match self.0.kind {
            TemplateKind::Qwen4 => "qwen4",
            TemplateKind::Qwen35 => "qwen35",
            TemplateKind::ChatMl => "chatml",
            TemplateKind::Mistral => "mistral",
            TemplateKind::Inkling2 => "inkling2",
            TemplateKind::MuseGlimmer => "muse_glimmer",
            TemplateKind::DeepSeekV41 => "deepseek_v41",
            TemplateKind::Raw => "raw",
        }
    }

    pub fn tokenizer(&self) -> &Tokenizer {
        &self.0.tokenizer
    }

    pub fn is_eos(&self, id: u32) -> bool {
        self.0.is_eos(id)
    }

    pub fn render(&self, turns: &[ChatTurn], effort: &str) -> Result<(Vec<u32>, ChatStream), String> {
        let (ids, stream, _) = self.render_with_checkpoints(turns, effort)?;
        Ok((ids, stream))
    }

    pub fn render_with_checkpoints(
        &self,
        turns: &[ChatTurn],
        effort: &str,
    ) -> Result<(Vec<u32>, ChatStream, Vec<usize>), String> {
        let msgs: Vec<ChatMessage> = turns
            .iter()
            .map(|t| ChatMessage {
                role: t.role.clone(),
                content: t.content.clone(),
                reasoning: t.reasoning.clone(),
                tool_calls: Vec::new(),
                name: None,
                tool_call_id: None,
            })
            .collect();
        let (ids, think_close, bounds) =
            self.0.render_chat(&msgs, &[], effort, &RenderOptions::default())?;
        Ok((
            ids,
            ChatStream(StreamParser::new("cli".into(), Vec::new(), think_close, true)),
            bounds,
        ))
    }
}

impl ChatStream {
    pub fn push_token(&mut self, fmt: &ChatFormatter, id: u32) -> Result<Vec<ChatDelta>, String> {
        let mut raw = Vec::new();
        let _ = self.0.push_token(&fmt.0, id, &mut raw)?;
        Ok(raw
            .into_iter()
            .map(|c| match c {
                OutputChunk::Thinking(s) => ChatDelta::Thinking(s),
                OutputChunk::Text(s) => ChatDelta::Text(s),
                OutputChunk::ToolCall(tc) => ChatDelta::ToolCall {
                    name: tc.name,
                    arguments_json: tc.arguments_json,
                },
            })
            .collect())
    }

    pub fn finish(&mut self, fmt: &ChatFormatter) -> Result<Vec<ChatDelta>, String> {
        let mut raw = Vec::new();
        self.0.finish(&fmt.0, &mut raw)?;
        Ok(raw
            .into_iter()
            .map(|c| match c {
                OutputChunk::Thinking(s) => ChatDelta::Thinking(s),
                OutputChunk::Text(s) => ChatDelta::Text(s),
                OutputChunk::ToolCall(tc) => ChatDelta::ToolCall {
                    name: tc.name,
                    arguments_json: tc.arguments_json,
                },
            })
            .collect())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TemplateKind {
    Qwen4,
    Qwen35,
    ChatMl,
    Mistral,
    Inkling2,
    MuseGlimmer,
    DeepSeekV41,
    Raw,
}

struct ChatTokenizer {
    tokenizer: Tokenizer,
    kind: TemplateKind,
    order_qwen4_tools: bool,
    eos_ids: Vec<u32>,
    im_start: Option<u32>,
    im_end: Option<u32>,
    think_open: Option<u32>,
    think_close: Option<u32>,
    bos: Option<u32>,
    eos: Option<u32>,
    inst_open: Option<u32>,
    inst_close: Option<u32>,
    mistral_think_open: Option<u32>,
    mistral_think_close: Option<u32>,
    mistral_sys_open: Option<u32>,
    mistral_sys_close: Option<u32>,
    mistral_settings_open: Option<u32>,
    mistral_settings_close: Option<u32>,
    mistral_args: Option<u32>,
    mistral_tools_open: Option<u32>,
    mistral_tools_close: Option<u32>,
    mistral_tool_calls: Option<u32>,
    mistral_tool_results_open: Option<u32>,
    mistral_tool_results_close: Option<u32>,
    ink_bos: Option<u32>,
    ink_msg_sys: Option<u32>,
    ink_msg_user: Option<u32>,
    ink_msg_model: Option<u32>,
    ink_msg_tool: Option<u32>,
    ink_end_msg: Option<u32>,
    ink_end_sampling: Option<u32>,
    ink_content_text: Option<u32>,
    ink_content_thinking: Option<u32>,
    ink_content_xml: Option<u32>,
    ink_content_tool_json: Option<u32>,
    muse_start: Option<u32>,
    muse_message: Option<u32>,
    muse_eom: Option<u32>,
    muse_eot: Option<u32>,
    muse_end_of_text: Option<u32>,
    ds_bos: Option<u32>,
    ds_eos: Option<u32>,
    ds_system: Option<u32>,
    ds_user: Option<u32>,
    ds_assistant: Option<u32>,
}

impl ChatTokenizer {
    fn load(model_dir: &Path, model_type: &str, eos_ids: Vec<u32>) -> Result<Self, String> {
        let mut tokenizer = {
            let primary = model_dir.join("tokenizer.json");
            let compat = model_dir.join("tokenizer-compat").join("tokenizer.json");
            if primary.is_file() {
                Tokenizer::from_file(&primary)
                    .map_err(|e| format!("{}: {e}", primary.display()))?
            } else if compat.is_file() {
                Tokenizer::from_file(&compat)
                    .map_err(|e| format!("{}: {e}", compat.display()))?
            } else {
                let bytes = crate::rax::load_tokenizer_bytes(model_dir)?;
                Tokenizer::from_bytes(&bytes)
                    .map_err(|e| format!("embedded tokenizer.json in {}: {e}", model_dir.display()))?
            }
        };
        tokenizer.with_padding(None);
        tokenizer
            .with_truncation(None)
            .map_err(|e| format!("disabling truncation: {e}"))?;

        let im_start = tokenizer.token_to_id("<|im_start|>");
        let im_end = tokenizer.token_to_id("<|im_end|>");
        let think_open = tokenizer.token_to_id("<think>");
        let think_close = tokenizer.token_to_id("</think>");
        let bos = tokenizer.token_to_id("<s>");
        let eos = tokenizer.token_to_id("</s>");
        let inst_open = tokenizer.token_to_id("[INST]");
        let inst_close = tokenizer.token_to_id("[/INST]");
        let mistral_think_open = tokenizer.token_to_id("[THINK]");
        let mistral_think_close = tokenizer.token_to_id("[/THINK]");
        let mistral_sys_open = tokenizer.token_to_id("[SYSTEM_PROMPT]");
        let mistral_sys_close = tokenizer.token_to_id("[/SYSTEM_PROMPT]");
        let mistral_settings_open = tokenizer.token_to_id("[MODEL_SETTINGS]");
        let mistral_settings_close = tokenizer.token_to_id("[/MODEL_SETTINGS]");
        let mistral_args = tokenizer.token_to_id("[ARGS]");
        let mistral_tools_open = tokenizer.token_to_id("[AVAILABLE_TOOLS]");
        let mistral_tools_close = tokenizer.token_to_id("[/AVAILABLE_TOOLS]");
        let mistral_tool_calls = tokenizer.token_to_id("[TOOL_CALLS]");
        let mistral_tool_results_open = tokenizer.token_to_id("[TOOL_RESULTS]");
        let mistral_tool_results_close = tokenizer.token_to_id("[/TOOL_RESULTS]");
        let ink_bos = tokenizer.token_to_id("<|begin_of_text|>");
        let ink_msg_sys = tokenizer.token_to_id("<|message_system|>");
        let ink_msg_user = tokenizer.token_to_id("<|message_user|>");
        let ink_msg_model = tokenizer.token_to_id("<|message_model|>");
        let ink_msg_tool = tokenizer.token_to_id("<|message_tool|>");
        let ink_end_msg = tokenizer.token_to_id("<|end_message|>");
        let ink_end_sampling = tokenizer.token_to_id("<|content_model_end_sampling|>");
        let ink_content_text = tokenizer.token_to_id("<|content_text|>");
        let ink_content_thinking = tokenizer.token_to_id("<|content_thinking|>");
        let ink_content_xml = tokenizer.token_to_id("<|content_xml|>");
        let ink_content_tool_json = tokenizer.token_to_id("<|content_invoke_tool_json|>");
        let muse_start = tokenizer.token_to_id("<|start|>");
        let muse_message = tokenizer.token_to_id("<|message|>");
        let muse_eom = tokenizer.token_to_id("<|eom|>");
        let muse_eot = tokenizer.token_to_id("<|eot|>");
        let muse_end_of_text = tokenizer.token_to_id("<|end_of_text|>");
        let ds_bos = tokenizer.token_to_id("<｜begin▁of▁sentence｜>");
        let ds_eos = tokenizer.token_to_id("<｜end▁of▁sentence｜>");
        let ds_system = tokenizer.token_to_id("<｜System｜>");
        let ds_user = tokenizer.token_to_id("<｜User｜>");
        let ds_assistant = tokenizer.token_to_id("<｜Assistant｜>");

        let kind = if model_type.starts_with("deepseek_")
            && ds_user.is_some()
            && ds_assistant.is_some()
        {
            TemplateKind::DeepSeekV41
        } else if (model_type == "muse_glimmer" || model_type == "muse_glimmer_text")
            && muse_start.is_some()
            && muse_message.is_some()
            && muse_eot.is_some()
        {
            TemplateKind::MuseGlimmer
        } else if model_type.starts_with("inkling2")
            && ink_msg_sys.is_some()
            && ink_msg_user.is_some()
            && ink_msg_model.is_some()
            && ink_end_msg.is_some()
            && ink_content_text.is_some()
        {
            TemplateKind::Inkling2
        } else if model_type.starts_with("qwen4")
            && im_start.is_some()
            && im_end.is_some()
            && think_open.is_some()
            && think_close.is_some()
        {
            TemplateKind::Qwen4
        } else if model_type.starts_with("qwen3_5")
            && im_start.is_some()
            && im_end.is_some()
            && think_open.is_some()
            && think_close.is_some()
        {
            TemplateKind::Qwen35
        } else if im_start.is_some() && im_end.is_some() {
            TemplateKind::ChatMl
        } else if inst_open.is_some() && inst_close.is_some() {
            TemplateKind::Mistral
        } else if muse_start.is_some()
            && muse_message.is_some()
            && muse_eom.is_some()
            && muse_eot.is_some()
        {
            TemplateKind::MuseGlimmer
        } else if ds_user.is_some() && ds_assistant.is_some() {
            TemplateKind::DeepSeekV41
        } else {
            TemplateKind::Raw
        };

        Ok(Self {
            tokenizer,
            kind,
            order_qwen4_tools: kind == TemplateKind::Qwen4 && model_type.starts_with("qwen4"),
            eos_ids,
            im_start,
            im_end,
            think_open,
            think_close,
            bos,
            eos,
            inst_open,
            inst_close,
            mistral_think_open,
            mistral_think_close,
            mistral_sys_open,
            mistral_sys_close,
            mistral_settings_open,
            mistral_settings_close,
            mistral_args,
            mistral_tools_open,
            mistral_tools_close,
            mistral_tool_calls,
            mistral_tool_results_open,
            mistral_tool_results_close,
            ink_bos,
            ink_msg_sys,
            ink_msg_user,
            ink_msg_model,
            ink_msg_tool,
            ink_end_msg,
            ink_end_sampling,
            ink_content_text,
            ink_content_thinking,
            ink_content_xml,
            ink_content_tool_json,
            muse_start,
            muse_message,
            muse_eom,
            muse_eot,
            muse_end_of_text,
            ds_bos,
            ds_eos,
            ds_system,
            ds_user,
            ds_assistant,
        })
    }

    fn encode_plain(&self, text: &str) -> Result<Vec<u32>, String> {
        if text.is_empty() {
            return Ok(Vec::new());
        }
        self.tokenizer
            .encode(text, false)
            .map(|e| e.get_ids().to_vec())
            .map_err(|e| format!("encoding text: {e}"))
    }

    /// The single token that decodes to exactly `text`, if the vocabulary has one.
    fn token_for_text(&self, text: &str) -> Option<u32> {
        self.tokenizer
            .token_to_id(&byte_level_text(text))
            .or_else(|| self.tokenizer.token_to_id(text))
            .filter(|&id| self.tokenizer.decode(&[id], false).is_ok_and(|s| s == text))
    }

    /// Restriction of generated tool names to `tools`, for templates that open a call
    /// with one control token. DeepSeek and Muse open calls with ordinary text, so
    /// only the output parser rejects undeclared names there.
    fn tool_name_grammar(&self, tools: &[ToolSpec]) -> Option<Arc<ToolNameGrammar>> {
        let quoted = |t: &ToolSpec| Value::from(t.name.as_str()).to_string();
        let (markers, headers): (ToolCallMarkers, Vec<String>) = match self.kind {
            TemplateKind::Qwen4 | TemplateKind::Qwen35 | TemplateKind::ChatMl => {
                let mut headers: Vec<String> = tools.iter().map(|t| format!("\n<function={}>", t.name)).collect();
                if self.kind == TemplateKind::ChatMl {
                    // Older ChatML models were trained on JSON calls.
                    headers.extend(tools.iter().map(|t| format!("\n{{\"name\": {}", quoted(t))));
                }
                let markers = ToolCallMarkers {
                    open: self.tokenizer.token_to_id("<tool_call>")?,
                    close: Some(self.tokenizer.token_to_id("</tool_call>")?),
                    think_open: self.think_open,
                    think_close: self.think_close,
                };
                (markers, headers)
            }
            TemplateKind::Mistral => {
                self.mistral_args?;
                let markers = ToolCallMarkers {
                    open: self.mistral_tool_calls?,
                    close: None,
                    think_open: self.mistral_think_open,
                    think_close: self.mistral_think_close,
                };
                (markers, tools.iter().map(|t| format!("{}[ARGS]", t.name)).collect())
            }
            TemplateKind::Inkling2 => {
                let markers = ToolCallMarkers {
                    open: self.ink_content_tool_json?,
                    close: self.ink_end_msg,
                    think_open: self.ink_content_thinking,
                    think_close: self.ink_end_msg,
                };
                (markers, tools.iter().map(|t| format!("{{\"name\":{}", quoted(t))).collect())
            }
            _ => return None,
        };
        ToolNameGrammar::build(markers, &headers, |text| self.token_for_text(text)).map(Arc::new)
    }

    /// Whether a system message can add tools mid-chat without changing earlier tokens.
    /// Raw prompts have no tools, and Mistral templates without a system block move
    /// system text into a later user message.
    fn supports_dynamic_tools(&self) -> bool {
        match self.kind {
            TemplateKind::Raw => false,
            TemplateKind::Mistral => self.mistral_sys_open.is_some() && self.mistral_sys_close.is_some(),
            _ => true,
        }
    }

    /// Write the tools that system messages add mid-chat (`{"role": "system", "tools": [...]}`)
    /// into those messages, so the tool list at the top and the cached prompt stay the same.
    /// `messages` must be parsed from `body`. Returns every tool the model may call.
    fn announce_tools(
        &self,
        body: &Value,
        messages: &mut [ChatMessage],
        tools: &[ToolSpec],
        choice: &ToolChoice,
    ) -> Vec<ToolSpec> {
        let mut callable = tools.to_vec();
        let items = body.get("messages").and_then(Value::as_array).into_iter().flatten();
        // Parsing keeps one message per item and only ever reorders tool results.
        for (item, msg) in items.zip(messages) {
            if !matches!(msg.role.as_str(), "system" | "developer") {
                continue;
            }
            let added = parse_openai_tools(item.get("tools"));
            if added.is_empty() {
                continue;
            }
            if *choice != ToolChoice::None {
                if !msg.content.is_empty() {
                    msg.content.push_str("\n\n");
                }
                msg.content.push_str(&self.render_added_tools(&added, callable.is_empty()));
            }
            for tool in added {
                match callable.iter_mut().find(|t| t.name == tool.name) {
                    Some(known) => *known = tool,
                    None => callable.push(tool),
                }
            }
        }
        callable
    }

    /// Definitions in the format this template uses at the top of the prompt. The call
    /// instructions are repeated only if the prompt has none yet (`first`).
    fn render_added_tools(&self, added: &[ToolSpec], first: bool) -> String {
        let lines = |spec: fn(&ToolSpec) -> Value| {
            added.iter().map(|t| template_json(&spec(t))).collect::<Vec<_>>().join("\n")
        };
        let definitions = match self.kind {
            TemplateKind::Qwen4 | TemplateKind::ChatMl if first => return render_qwen_tools(added),
            TemplateKind::Qwen35 if first => return render_qwen35_tools(added),
            TemplateKind::MuseGlimmer if first => return render_muse_tool_defs(added),
            TemplateKind::DeepSeekV41 if first => return render_deepseek_v41_tools(added),
            TemplateKind::Qwen4 | TemplateKind::ChatMl | TemplateKind::Qwen35 => {
                format!("<tools>\n{}\n</tools>", lines(tool_spec_json))
            }
            TemplateKind::MuseGlimmer => {
                added.iter().map(render_muse_fn_line).collect::<String>().trim_start().to_owned()
            }
            TemplateKind::DeepSeekV41 => lines(tool_function_json),
            TemplateKind::Inkling2 => render_inkling2_tools(added),
            TemplateKind::Mistral | TemplateKind::Raw => render_mistral_tools_json(added),
        };
        format!("The following tools are now available. Call them like any other tool:\n\n{definitions}")
    }

    #[cfg(test)]
    fn decode_ids(&self, ids: &[u32]) -> Result<String, String> {
        self.decode_ids_mode(ids, true)
    }

    fn decode_ids_mode(&self, ids: &[u32], strip_inkling_headers: bool) -> Result<String, String> {
        let mut s = self
            .tokenizer
            .decode(ids, false)
            .map_err(|e| format!("decoding tokens: {e}"))?;
        if self.kind == TemplateKind::Inkling2 {
            if s.contains("<|content_model_end_sampling|>") {
                s = s.replace("<|content_model_end_sampling|>", "");
            }
            if strip_inkling_headers {
                for marker in ["<|message_model|>", "<|content_text|>"] {
                    if s.contains(marker) {
                        s = s.replace(marker, "");
                    }
                }
            }
        }
        if self.kind == TemplateKind::MuseGlimmer {
            for stop_tok in ["<|eot|>", "<|end_of_text|>"] {
                if s.contains(stop_tok) {
                    s = s.replace(stop_tok, "");
                }
            }
            if strip_inkling_headers {
                for marker in ["<|start|>", "<|message|>", "<|eom|>"] {
                    if s.contains(marker) {
                        s = s.replace(marker, "");
                    }
                }
            }
        }
        if self.kind == TemplateKind::DeepSeekV41 {
            for tok in ["<｜end▁of▁sentence｜>", "<｜begin▁of▁sentence｜>"] {
                if s.contains(tok) {
                    s = s.replace(tok, "");
                }
            }
        }
        Ok(s)
    }

    fn is_eos(&self, id: u32) -> bool {
        self.eos_ids.contains(&id)
            || self.im_end == Some(id)
            || self.im_start == Some(id)
            || self.eos == Some(id)
            || self.ink_end_sampling == Some(id)
            || (self.kind == TemplateKind::MuseGlimmer
                && (self.muse_eot == Some(id) || self.muse_end_of_text == Some(id)))
            || (self.kind == TemplateKind::DeepSeekV41 && self.ds_eos == Some(id))
    }

    fn extra_eos_ids(&self) -> Vec<u32> {
        let mut out = self.eos_ids.clone();
        for id in [self.im_end, self.im_start, self.eos, self.ink_end_sampling]
            .into_iter()
            .flatten()
        {
            if !out.contains(&id) {
                out.push(id);
            }
        }
        if self.kind == TemplateKind::MuseGlimmer {
            for id in [self.muse_eot, self.muse_end_of_text].into_iter().flatten() {
                if !out.contains(&id) {
                    out.push(id);
                }
            }
        }
        if self.kind == TemplateKind::DeepSeekV41 {
            if let Some(id) = self.ds_eos {
                if !out.contains(&id) {
                    out.push(id);
                }
            }
        }
        out
    }

    fn render_chat(
        &self,
        messages: &[ChatMessage],
        tools: &[ToolSpec],
        effort: &str,
        opts: &RenderOptions,
    ) -> Result<(Vec<u32>, Option<&'static str>, Vec<usize>), String> {
        let (ids, think, bounds, _) =
            self.render_chat_multimodal(messages, tools, effort, opts, None, &[])?;
        Ok((ids, think, bounds))
    }

    fn encode_content_with_images(
        &self,
        text: &str,
        vcfg: Option<&VisionConfig>,
        images: &[EncodedImage],
        ids: &mut Vec<u32>,
        spans: &mut Vec<ImageSpan>,
    ) -> Result<(), String> {
        const MARKER_START: &str = "\u{E000}IMG_";
        const MARKER_END: char = '\u{E001}';
        if vcfg.is_none() || images.is_empty() || !text.contains(MARKER_START) {
            ids.extend(self.encode_plain(text)?);
            return Ok(());
        }
        let vcfg = vcfg.unwrap();
        let mut rest = text;
        while let Some(pos) = rest.find(MARKER_START) {
            let head = &rest[..pos];
            if !head.is_empty() {
                ids.extend(self.encode_plain(head)?);
            }
            let after = &rest[pos + MARKER_START.len()..];
            let Some(end_pos) = after.find(MARKER_END) else {
                ids.extend(self.encode_plain(&rest[pos..])?);
                return Ok(());
            };
            let idx_str = &after[..end_pos];
            if let Ok(idx) = idx_str.parse::<usize>() {
                if let Some(img) = images.get(idx) {
                    ids.push(vcfg.vision_start_token_id);
                    let start = ids.len();
                    ids.resize(start + img.n_tokens, vcfg.image_token_id);
                    spans.push(ImageSpan {
                        start,
                        grid_thw: img.grid_thw,
                        n_tokens: img.n_tokens,
                        out_hidden: img.out_hidden,
                        hash: img.hash,
                        embeds: Arc::clone(&img.embeds),
                    });
                    ids.push(vcfg.vision_end_token_id);
                }
            }
            rest = &after[end_pos + MARKER_END.len_utf8()..];
        }
        if !rest.is_empty() {
            ids.extend(self.encode_plain(rest)?);
        }
        Ok(())
    }

    fn render_chat_multimodal(
        &self,
        messages: &[ChatMessage],
        tools: &[ToolSpec],
        effort: &str,
        opts: &RenderOptions,
        vcfg: Option<&VisionConfig>,
        images: &[EncodedImage],
    ) -> Result<(Vec<u32>, Option<&'static str>, Vec<usize>, Option<Arc<PromptMultimodal>>), String> {
        let effective_tools: &[ToolSpec] = match opts.tool_choice {
            ToolChoice::None => &[],
            _ => tools,
        };
        let mut extra_sys = String::new();
        if !effective_tools.is_empty() {
            match &opts.tool_choice {
                ToolChoice::Required => {
                    extra_sys.push_str("\nYou MUST call at least one of the provided tools.");
                }
                ToolChoice::Named(name) => {
                    extra_sys.push_str(&format!("\nYou MUST call the function `{name}`."));
                }
                ToolChoice::Auto | ToolChoice::None => {}
            }
            if opts.parallel_tool_calls == Some(false) {
                extra_sys.push_str("\nCall at most one tool in this turn.");
            }
        }
        match &opts.response_format {
            ResponseFormat::Text => {}
            ResponseFormat::JsonObject => {
                extra_sys.push_str("\nRespond with a single valid JSON object and no surrounding markdown or commentary.");
            }
            ResponseFormat::JsonSchema { name, schema } => {
                if self.kind != TemplateKind::MuseGlimmer {
                    extra_sys.push_str(&format!(
                        "\nRespond with a single valid JSON object conforming to schema `{name}`: {schema}"
                    ));
                }
            }
        }

        let mut ids = Vec::new();
        let mut boundaries = Vec::new();
        let mut spans = Vec::new();
        let initial_think_close: Option<&'static str>;
        match self.kind {
            TemplateKind::Qwen4 => {
                let im_s = self.im_start.unwrap();
                let im_e = self.im_end.unwrap();
                let th_s = self.think_open.unwrap();
                let th_e = self.think_close.unwrap();
                let nl = self.encode_plain("\n")?;
                // Qwen4 supports `xhigh`, `high`, `low`, and `off`.
                let qwen4_effort = match effort {
                    "medium" => "high",
                    other => other,
                };
                let preserve_thinking = opts.preserve_thinking.unwrap_or(true);
                let ordered = order_qwen4_chat_messages(messages);
                let last_user = if preserve_thinking {
                    None
                } else {
                    ordered.iter().rposition(|m| m.role == "user")
                };

                // Qwen4 control system block (matches tokenizer_config.json chat_template).
                ids.push(im_s);
                let mut sys_head = format!("system\nReasoning effort is set to {qwen4_effort}.");
                if !effective_tools.is_empty() {
                    sys_head.push_str("\n\n");
                    sys_head.push_str(&render_qwen_tools(effective_tools));
                }
                if !extra_sys.is_empty() {
                    sys_head.push_str(&extra_sys);
                }
                ids.extend(self.encode_plain(&sys_head)?);
                ids.push(im_e);
                ids.extend(&nl);
                if !effective_tools.is_empty() || !extra_sys.is_empty() {
                    boundaries.push(ids.len());
                }

                for (idx, msg) in ordered.iter().enumerate() {
                    match msg.role.as_str() {
                        "system" | "developer" => {
                            ids.push(im_s);
                            ids.extend(self.encode_plain("system\n")?);
                            self.encode_content_with_images(&msg.content, vcfg, images, &mut ids, &mut spans)?;
                            ids.push(im_e);
                            ids.extend(&nl);
                        }
                        "user" => {
                            ids.push(im_s);
                            ids.extend(self.encode_plain("user\n")?);
                            self.encode_content_with_images(&msg.content, vcfg, images, &mut ids, &mut spans)?;
                            ids.push(im_e);
                            ids.extend(&nl);
                        }
                        "assistant" => {
                            let (raw_reasoning, raw_content) = if msg.reasoning.is_empty() {
                                if let Some((r, c)) = split_inline_think(&msg.content) {
                                    (r, c)
                                } else {
                                    ("", msg.content.as_str())
                                }
                            } else {
                                (msg.reasoning.as_str(), msg.content.as_str())
                            };
                            let keep_reasoning = preserve_thinking
                                || last_user.is_none_or(|lu| idx >= lu);
                            let reasoning = if keep_reasoning { raw_reasoning.trim() } else { "" };
                            let content = raw_content.trim();
                            ids.push(im_s);
                            ids.extend(self.encode_plain("assistant\n")?);
                            ids.push(th_s);
                            if !reasoning.is_empty() {
                                ids.extend(self.encode_plain(reasoning)?);
                            }
                            ids.push(th_e);
                            if !content.is_empty() {
                                ids.extend(self.encode_plain(content)?);
                            }
                            if !msg.tool_calls.is_empty() {
                                ids.extend(self.encode_plain(&render_qwen_tool_calls(&msg.tool_calls))?);
                            }
                            ids.push(im_e);
                            ids.extend(&nl);
                        }
                        "tool" => {
                            ids.push(im_s);
                            ids.extend(self.encode_plain("tool\n")?);
                            self.encode_content_with_images(&msg.content, vcfg, images, &mut ids, &mut spans)?;
                            ids.extend(&nl);
                            ids.push(im_e);
                            ids.extend(&nl);
                        }
                        other => {
                            return Err(format!("unsupported message role: {other}"));
                        }
                    }
                    boundaries.push(ids.len());
                }
                ids.push(im_s);
                ids.extend(self.encode_plain("assistant\n")?);
                ids.push(th_s);
                if qwen4_effort == "off" {
                    ids.push(th_e);
                    initial_think_close = None;
                } else {
                    initial_think_close = Some("</think>");
                }
            }
            TemplateKind::Qwen35 => {
                let im_s = self.im_start.unwrap();
                let im_e = self.im_end.unwrap();
                let th_s = self.think_open.unwrap();
                let th_e = self.think_close.unwrap();
                let nl = self.encode_plain("\n")?;
                let nl2 = self.encode_plain("\n\n")?;

                // Match Qwen3.5 `chat_template.jinja`: merge tools, extra_sys, and leading
                // system/developer message into one `<|im_start|>system` block.
                let first_is_sys = messages
                    .first()
                    .is_some_and(|m| m.role == "system" || m.role == "developer");
                let has_sys_prefix = !effective_tools.is_empty() || !extra_sys.is_empty();
                let start_idx = if first_is_sys { 1 } else { 0 };
                if has_sys_prefix || first_is_sys {
                    ids.push(im_s);
                    ids.extend(self.encode_plain("system\n")?);
                    let mut wrote_any = false;
                    if !effective_tools.is_empty() {
                        ids.extend(self.encode_plain(&render_qwen35_tools(effective_tools))?);
                        wrote_any = true;
                    }
                    let extra_trimmed = extra_sys.trim_start_matches('\n');
                    if !extra_trimmed.is_empty() {
                        if wrote_any {
                            ids.extend(&nl2);
                        }
                        ids.extend(self.encode_plain(extra_trimmed)?);
                        wrote_any = true;
                    }
                    if first_is_sys {
                        let sys0 = messages[0].content.trim();
                        if !sys0.is_empty() {
                            if wrote_any {
                                ids.extend(&nl2);
                            }
                            self.encode_content_with_images(sys0, vcfg, images, &mut ids, &mut spans)?;
                        }
                    }
                    ids.push(im_e);
                    ids.extend(&nl);
                    boundaries.push(ids.len());
                }

                // Match Qwen3.5 `last_query_index`: reasoning is kept only for assistant turns
                // strictly after the latest non-tool-response user message (unless `preserve_thinking`
                // is explicitly enabled).
                let preserve_thinking = opts.preserve_thinking.unwrap_or(false);
                let last_query_index = messages.iter().enumerate().rev().find_map(|(idx, m)| {
                    if m.role == "user" {
                        let trimmed = m.content.trim();
                        if !(trimmed.starts_with("<tool_response>") && trimmed.ends_with("</tool_response>")) {
                            return Some(idx);
                        }
                    }
                    None
                });

                for idx in start_idx..messages.len() {
                    let msg = &messages[idx];
                    match msg.role.as_str() {
                        "system" | "developer" => {
                            ids.push(im_s);
                            ids.extend(self.encode_plain("system\n")?);
                            self.encode_content_with_images(msg.content.trim(), vcfg, images, &mut ids, &mut spans)?;
                            ids.push(im_e);
                            ids.extend(&nl);
                            boundaries.push(ids.len());
                        }
                        "user" => {
                            ids.push(im_s);
                            ids.extend(self.encode_plain("user\n")?);
                            self.encode_content_with_images(msg.content.trim(), vcfg, images, &mut ids, &mut spans)?;
                            ids.push(im_e);
                            ids.extend(&nl);
                            boundaries.push(ids.len());
                        }
                        "assistant" => {
                            let (reasoning, content) = if !msg.reasoning.is_empty() {
                                (msg.reasoning.trim(), msg.content.trim())
                            } else if let Some((r, c)) = split_inline_think(&msg.content) {
                                (r, c)
                            } else {
                                ("", msg.content.trim())
                            };
                            let keep_reasoning = preserve_thinking
                                || last_query_index.is_some_and(|lqi| idx > lqi);
                            ids.push(im_s);
                            ids.extend(self.encode_plain("assistant\n")?);
                            if keep_reasoning {
                                ids.push(th_s);
                                ids.extend(&nl);
                                if !reasoning.is_empty() {
                                    ids.extend(self.encode_plain(reasoning)?);
                                }
                                ids.extend(&nl);
                                ids.push(th_e);
                                ids.extend(&nl2);
                            }
                            if !content.is_empty() {
                                ids.extend(self.encode_plain(content)?);
                            }
                            if !msg.tool_calls.is_empty() {
                                ids.extend(self.encode_plain(&render_qwen35_tool_calls(
                                    !content.is_empty(),
                                    &msg.tool_calls,
                                ))?);
                            }
                            ids.push(im_e);
                            ids.extend(&nl);
                            boundaries.push(ids.len());
                        }
                        "tool" => {
                            let prev_is_tool = idx > start_idx && messages[idx - 1].role == "tool";
                            let next_is_tool = idx + 1 < messages.len() && messages[idx + 1].role == "tool";
                            if !prev_is_tool {
                                ids.push(im_s);
                                ids.extend(self.encode_plain("user")?);
                            }
                            ids.extend(self.encode_plain("\n<tool_response>\n")?);
                            self.encode_content_with_images(msg.content.trim(), vcfg, images, &mut ids, &mut spans)?;
                            ids.extend(self.encode_plain("\n</tool_response>")?);
                            if !next_is_tool {
                                ids.push(im_e);
                                ids.extend(&nl);
                                boundaries.push(ids.len());
                            }
                        }
                        other => {
                            return Err(format!("unsupported message role: {other}"));
                        }
                    }
                }
                ids.push(im_s);
                ids.extend(self.encode_plain("assistant\n")?);
                ids.push(th_s);
                if effort == "off" {
                    ids.extend(&nl2);
                    ids.push(th_e);
                    ids.extend(&nl2);
                    initial_think_close = None;
                } else {
                    ids.extend(&nl);
                    initial_think_close = Some("</think>");
                }
            }
            TemplateKind::ChatMl => {
                let im_s = self.im_start.unwrap();
                let im_e = self.im_end.unwrap();
                let nl = self.encode_plain("\n")?;
                if !effective_tools.is_empty() || !extra_sys.is_empty() {
                    ids.push(im_s);
                    let mut sys = String::from("system\n");
                    if !effective_tools.is_empty() {
                        sys.push_str(&render_qwen_tools(effective_tools));
                    }
                    sys.push_str(extra_sys.trim_start_matches('\n'));
                    ids.extend(self.encode_plain(&sys)?);
                    ids.push(im_e);
                    ids.extend(&nl);
                    boundaries.push(ids.len());
                }
                for msg in messages {
                    let role = if msg.role == "developer" { "system" } else { msg.role.as_str() };
                    ids.push(im_s);
                    ids.extend(self.encode_plain(&format!("{role}\n"))?);
                    if role == "assistant" && !msg.reasoning.is_empty() {
                        ids.extend(self.encode_plain(&format!("<think>{}</think>", msg.reasoning))?);
                    }
                    self.encode_content_with_images(&msg.content, vcfg, images, &mut ids, &mut spans)?;
                    if !msg.tool_calls.is_empty() {
                        ids.extend(self.encode_plain(&render_qwen_tool_calls(&msg.tool_calls))?);
                    }
                    ids.push(im_e);
                    ids.extend(&nl);
                    boundaries.push(ids.len());
                }
                ids.push(im_s);
                ids.extend(self.encode_plain("assistant\n")?);
                initial_think_close = None;
            }
            TemplateKind::Mistral => {
                if let Some(bos) = self.bos {
                    ids.push(bos);
                }
                let io = self.inst_open.unwrap();
                let ic = self.inst_close.unwrap();
                let is_m5 = self.mistral_settings_open.is_some() && self.mistral_settings_close.is_some();
                let m5_effort = match effort {
                    "off" | "none" | "minimal" => "low",
                    other => other,
                };
                let mut first_user = true;
                let mut system_buf = String::new();
                if !is_m5 && !effective_tools.is_empty() {
                    if let (Some(to), Some(tc)) = (self.mistral_tools_open, self.mistral_tools_close) {
                        ids.push(to);
                        ids.extend(self.encode_plain(&render_mistral_tools_json(effective_tools))?);
                        ids.push(tc);
                        boundaries.push(ids.len());
                    } else {
                        system_buf.push_str(&render_qwen_tools(effective_tools));
                    }
                }
                if !extra_sys.is_empty() {
                    if !system_buf.is_empty() {
                        system_buf.push('\n');
                    }
                    system_buf.push_str(extra_sys.trim_start_matches('\n'));
                }
                for msg in messages {
                    match msg.role.as_str() {
                        "system" | "developer" => {
                            if let (Some(so), Some(sc)) = (self.mistral_sys_open, self.mistral_sys_close) {
                                ids.push(so);
                                ids.extend(self.encode_plain(&msg.content)?);
                                if !system_buf.is_empty() {
                                    ids.extend(self.encode_plain("\n")?);
                                    ids.extend(self.encode_plain(&system_buf)?);
                                    system_buf.clear();
                                }
                                ids.push(sc);
                                boundaries.push(ids.len());
                            } else {
                                if !system_buf.is_empty() {
                                    system_buf.push('\n');
                                }
                                system_buf.push_str(&msg.content);
                            }
                        }
                        "user" => {
                            if !system_buf.is_empty() {
                                if let (Some(so), Some(sc)) = (self.mistral_sys_open, self.mistral_sys_close) {
                                    ids.push(so);
                                    ids.extend(self.encode_plain(&system_buf)?);
                                    ids.push(sc);
                                    system_buf.clear();
                                    boundaries.push(ids.len());
                                }
                            }
                            if first_user && is_m5 {
                                if !effective_tools.is_empty() {
                                    if let (Some(to), Some(tc)) = (self.mistral_tools_open, self.mistral_tools_close) {
                                        ids.push(to);
                                        ids.extend(self.encode_plain(&render_mistral_tools_json(effective_tools))?);
                                        ids.push(tc);
                                    }
                                }
                                ids.push(self.mistral_settings_open.unwrap());
                                ids.extend(self.encode_plain(&format!("{{\"reasoning_effort\": \"{m5_effort}\"}}"))?);
                                ids.push(self.mistral_settings_close.unwrap());
                                // Checkpoint right after [SYSTEM_PROMPT]+[AVAILABLE_TOOLS]+[MODEL_SETTINGS]!
                                boundaries.push(ids.len());
                                first_user = false;
                            }
                            ids.push(io);
                            if !system_buf.is_empty() {
                                ids.extend(self.encode_plain(&system_buf)?);
                                ids.extend(self.encode_plain("\n\n")?);
                                system_buf.clear();
                            }
                            self.encode_content_with_images(&msg.content, vcfg, images, &mut ids, &mut spans)?;
                            ids.push(ic);
                            boundaries.push(ids.len());
                        }
                        "tool" => {
                            if let (Some(tro), Some(trc)) =
                                (self.mistral_tool_results_open, self.mistral_tool_results_close)
                            {
                                ids.push(tro);
                                self.encode_content_with_images(&msg.content, vcfg, images, &mut ids, &mut spans)?;
                                ids.push(trc);
                            } else {
                                ids.push(io);
                                self.encode_content_with_images(&msg.content, vcfg, images, &mut ids, &mut spans)?;
                                ids.push(ic);
                            }
                            boundaries.push(ids.len());
                        }
                        "assistant" => {
                            if !msg.reasoning.is_empty() {
                                if let (Some(to), Some(tc)) =
                                    (self.mistral_think_open, self.mistral_think_close)
                                {
                                    ids.push(to);
                                    ids.extend(self.encode_plain(&msg.reasoning)?);
                                    ids.push(tc);
                                }
                            }
                            if !msg.content.is_empty() {
                                ids.extend(self.encode_plain(&msg.content)?);
                            }
                            if !msg.tool_calls.is_empty() {
                                if let (Some(tc_id), Some(args_id)) = (self.mistral_tool_calls, self.mistral_args) {
                                    for call in &msg.tool_calls {
                                        ids.push(tc_id);
                                        ids.extend(self.encode_plain(&call.name)?);
                                        ids.push(args_id);
                                        ids.extend(self.encode_plain(&call.arguments_json)?);
                                    }
                                } else if let Some(tc_id) = self.mistral_tool_calls {
                                    ids.push(tc_id);
                                    ids.extend(self.encode_plain(&render_mistral_tool_calls_json(&msg.tool_calls))?);
                                } else {
                                    ids.extend(self.encode_plain(&render_qwen_tool_calls(&msg.tool_calls))?);
                                }
                            }
                            if let Some(eos) = self.eos {
                                ids.push(eos);
                            }
                            boundaries.push(ids.len());
                        }
                        other => return Err(format!("unsupported message role: {other}")),
                    }
                }
                if !system_buf.is_empty() {
                    ids.push(io);
                    ids.extend(self.encode_plain(&system_buf)?);
                    ids.push(ic);
                    boundaries.push(ids.len());
                }
                if is_m5 {
                    // Mistral 5 emits [THINK]...[/THINK] natively per [MODEL_SETTINGS].
                    initial_think_close = None;
                } else if effort != "off" {
                    if let Some(to) = self.mistral_think_open {
                        ids.push(to);
                        initial_think_close = Some("[/THINK]");
                    } else {
                        initial_think_close = None;
                    }
                } else {
                    initial_think_close = None;
                }
            }
            TemplateKind::Inkling2 => {
                if let Some(bos) = self.ink_bos {
                    ids.push(bos);
                }
                let m_sys = self.ink_msg_sys.unwrap();
                let m_user = self.ink_msg_user.unwrap();
                let m_model = self.ink_msg_model.unwrap();
                let m_tool = self.ink_msg_tool.unwrap_or(m_user);
                let end_msg = self.ink_end_msg.unwrap();
                let c_text = self.ink_content_text.unwrap();
                let c_think = self.ink_content_thinking;
                let c_xml = self.ink_content_xml;
                let c_tool_json = self.ink_content_tool_json;
                let end_samp = self.ink_end_sampling;

                if !effective_tools.is_empty() {
                    ids.push(m_sys);
                    ids.extend(self.encode_plain("tool_declare")?);
                    if let Some(cx) = c_xml {
                        ids.push(cx);
                    } else {
                        ids.push(c_text);
                    }
                    ids.extend(self.encode_plain(&render_inkling2_tools(effective_tools))?);
                    ids.push(end_msg);
                    boundaries.push(ids.len());
                }

                let effort_str = match effort {
                    "off" | "none" => "0",
                    "minimal" => "0.1",
                    "low" => "0.2",
                    "medium" => "0.7",
                    "xhigh" | "max" => "0.99",
                    _ => "0.9",
                };
                let emit_effort = |ids: &mut Vec<u32>, bounds: &mut Vec<usize>| -> Result<(), String> {
                    ids.push(m_sys);
                    ids.push(c_text);
                    ids.extend(self.encode_plain(&format!("Thinking effort level: {effort_str}"))?);
                    ids.push(end_msg);
                    bounds.push(ids.len());
                    Ok(())
                };

                let mut effort_emitted = false;
                if !extra_sys.is_empty() {
                    ids.push(m_sys);
                    ids.push(c_text);
                    ids.extend(self.encode_plain(extra_sys.trim())?);
                    ids.push(end_msg);
                    boundaries.push(ids.len());
                }
                for msg in messages {
                    let is_sys = msg.role == "system" || msg.role == "developer";
                    if !effort_emitted && !is_sys {
                        emit_effort(&mut ids, &mut boundaries)?;
                        effort_emitted = true;
                    }
                    match msg.role.as_str() {
                        "system" | "developer" => {
                            ids.push(m_sys);
                            ids.push(c_text);
                            ids.extend(self.encode_plain(&msg.content)?);
                            ids.push(end_msg);
                            boundaries.push(ids.len());
                        }
                        "user" => {
                            ids.push(m_user);
                            ids.push(c_text);
                            self.encode_content_with_images(&msg.content, vcfg, images, &mut ids, &mut spans)?;
                            ids.push(end_msg);
                            boundaries.push(ids.len());
                        }
                        "tool" => {
                            ids.push(m_tool);
                            let tool_name = msg
                                .name
                                .as_deref()
                                .filter(|n| !n.is_empty())
                                .or_else(|| {
                                    let tid = msg.tool_call_id.as_deref()?;
                                    messages.iter().rev().find_map(|prev| {
                                        (prev.role == "assistant").then_some(&prev.tool_calls)?.iter().find_map(|tc| {
                                            (tc.id == tid && !tc.name.is_empty()).then_some(tc.name.as_str())
                                        })
                                    })
                                });
                            if let Some(tn) = tool_name {
                                ids.extend(self.encode_plain(tn)?);
                            }
                            ids.push(c_text);
                            self.encode_content_with_images(&msg.content, vcfg, images, &mut ids, &mut spans)?;
                            ids.push(end_msg);
                            boundaries.push(ids.len());
                        }
                        "assistant" => {
                            if let Some(ct) = c_think {
                                if !msg.reasoning.is_empty() {
                                    ids.push(m_model);
                                    ids.push(ct);
                                    ids.extend(self.encode_plain(&msg.reasoning)?);
                                    ids.push(end_msg);
                                }
                            }
                            if !msg.content.is_empty()
                                || (msg.tool_calls.is_empty() && msg.reasoning.is_empty())
                            {
                                ids.push(m_model);
                                ids.push(c_text);
                                ids.extend(self.encode_plain(&msg.content)?);
                                ids.push(end_msg);
                            }
                            for tc in &msg.tool_calls {
                                ids.push(m_model);
                                ids.extend(self.encode_plain(&tc.name)?);
                                if let Some(ctj) = c_tool_json {
                                    ids.push(ctj);
                                } else {
                                    ids.push(c_text);
                                }
                                // Match Inkling-2 `chat_template.jinja` exact key order:
                                // `{"name":...,"args":{...}}` with `args` keys sorted.
                                let args_val: Value = match serde_json::from_str::<Value>(&tc.arguments_json) {
                                    Ok(Value::Object(mut map)) => {
                                        map.sort_keys();
                                        Value::Object(map)
                                    }
                                    _ => json!({}),
                                };
                                let name_json = serde_json::to_string(&tc.name).unwrap_or_else(|_| "\"\"".into());
                                let args_json = serde_json::to_string(&args_val).unwrap_or_else(|_| "{}".into());
                                let payload = format!("{{\"name\":{name_json},\"args\":{args_json}}}");
                                ids.extend(self.encode_plain(&payload)?);
                                ids.push(end_msg);
                            }
                            if let Some(es) = end_samp {
                                ids.push(es);
                            }
                            boundaries.push(ids.len());
                        }
                        other => return Err(format!("unsupported message role: {other}")),
                    }
                }
                if !effort_emitted {
                    emit_effort(&mut ids, &mut boundaries)?;
                }
                if matches!(effort, "off" | "none") && effective_tools.is_empty() {
                    ids.push(m_model);
                    ids.push(c_text);
                }
                initial_think_close = None;
            }
            TemplateKind::MuseGlimmer => {
                if let Some(bos) = self.ink_bos {
                    ids.push(bos);
                }
                let t_start = self.muse_start.unwrap();
                let t_msg = self.muse_message.unwrap();
                let t_eot = self.muse_eot.unwrap();
                let t_eom = self.muse_eom.unwrap_or(t_eot);

                let (mut instructions, rest) = if let Some(first) = messages.first() {
                    if first.role == "system" || first.role == "developer" {
                        let norm = muse_esc(&first.content)
                            .replace("Reasoning effort", "Reasoning strength")
                            .replace("Reasoning Effort", "Reasoning Strength")
                            .replace("reasoning effort", "reasoning strength")
                            .replace("REASONING EFFORT", "REASONING STRENGTH");
                        (norm, &messages[1..])
                    } else {
                        (String::new(), messages)
                    }
                } else {
                    (String::new(), messages)
                };
                if !extra_sys.is_empty() {
                    if !instructions.is_empty() {
                        instructions.push('\n');
                    }
                    instructions.push_str(&muse_esc(extra_sys.trim()));
                }

                let mut sys_parts: Vec<String> = vec![
                    "You are an open source large language model trained by Meta Superintelligence Labs".to_owned(),
                    "Knowledge cutoff: 2026-02-28.".to_owned(),
                ];
                if !instructions.is_empty() {
                    sys_parts.push(instructions.clone());
                }
                if !effective_tools.is_empty() {
                    sys_parts.push(render_muse_tool_defs(effective_tools));
                }
                if let ResponseFormat::JsonSchema { schema, .. } = &opts.response_format {
                    sys_parts.push(format!(
                        "In your final response to the user's latest message the output must adhere to the following json schema: {}",
                        muse_esc(schema)
                    ));
                }
                if !instructions.to_ascii_lowercase().contains("reasoning strength:") {
                    let strength = match effort {
                        "low" | "minimal" | "off" | "none" => 8,
                        "medium" => 32,
                        "high" => 256,
                        "xhigh" | "max" => 512,
                        _ => 512,
                    };
                    sys_parts.push(format!("Reasoning strength: {strength}."));
                }
                sys_parts.push(render_muse_valid_recipients(effective_tools));

                ids.push(t_start);
                ids.extend(self.encode_plain("system")?);
                ids.push(t_msg);
                ids.extend(self.encode_plain(&sys_parts.join("\n\n"))?);
                ids.push(t_eot);
                boundaries.push(ids.len());

                for (idx, msg) in rest.iter().enumerate() {
                    let same_next = rest.get(idx + 1).is_some_and(|n| n.role == msg.role);
                    let end_tok = if same_next { t_eom } else { t_eot };
                    match msg.role.as_str() {
                        "system" | "developer" => {
                            ids.push(t_start);
                            ids.extend(self.encode_plain(&msg.role)?);
                            ids.push(t_msg);
                            ids.extend(self.encode_plain(&muse_esc(&msg.content))?);
                            ids.push(t_eot);
                            boundaries.push(ids.len());
                        }
                        "user" => {
                            ids.push(t_start);
                            ids.extend(self.encode_plain("user")?);
                            ids.push(t_msg);
                            let esc_body = muse_esc(&msg.content);
                            self.encode_content_with_images(&esc_body, vcfg, images, &mut ids, &mut spans)?;
                            ids.push(t_eot);
                            boundaries.push(ids.len());
                        }
                        "tool" => {
                            let tname = msg
                                .name
                                .as_deref()
                                .filter(|n| !n.is_empty())
                                .or_else(|| {
                                    let tid = msg.tool_call_id.as_deref()?;
                                    messages.iter().rev().find_map(|prev| {
                                        (prev.role == "assistant")
                                            .then_some(&prev.tool_calls)?
                                            .iter()
                                            .find_map(|tc| {
                                                (tc.id == tid && !tc.name.is_empty())
                                                    .then_some(tc.name.as_str())
                                            })
                                    })
                                })
                                .or_else(|| msg.tool_call_id.as_deref().filter(|s| !s.is_empty()))
                                .unwrap_or("tool");
                            ids.push(t_start);
                            ids.extend(self.encode_plain(&format!("tool {}", muse_esc_header(tname)))?);
                            ids.push(t_msg);
                            ids.extend(self.encode_plain(&format!(
                                "<tool_output name=\"{}\">\n{}\n</tool_output>",
                                muse_esc_attr(tname),
                                muse_esc(&msg.content)
                            ))?);
                            ids.push(t_eot);
                            boundaries.push(ids.len());
                        }
                        "assistant" => {
                            let body = muse_esc(&msg.content);
                            let has_follow = !msg.tool_calls.is_empty() || !body.is_empty();
                            if !msg.reasoning.is_empty() {
                                ids.push(t_start);
                                ids.extend(self.encode_plain("assistant to=self")?);
                                ids.push(t_msg);
                                ids.extend(self.encode_plain(&muse_esc(&msg.reasoning))?);
                                ids.push(if has_follow { t_eom } else { end_tok });
                            }
                            if !msg.tool_calls.is_empty() {
                                if !body.is_empty() {
                                    ids.push(t_start);
                                    ids.extend(self.encode_plain("assistant to=commentary")?);
                                    ids.push(t_msg);
                                    ids.extend(self.encode_plain(&body)?);
                                    ids.push(t_eom);
                                }
                                for (tc_i, tc) in msg.tool_calls.iter().enumerate() {
                                    ids.push(t_start);
                                    ids.extend(self.encode_plain(&format!(
                                        "assistant to={}",
                                        muse_esc_header(&tc.name)
                                    ))?);
                                    ids.push(t_msg);
                                    ids.extend(self.encode_plain(&render_muse_atem(tc))?);
                                    ids.push(if tc_i + 1 == msg.tool_calls.len() { end_tok } else { t_eom });
                                }
                            } else if !body.is_empty() || msg.reasoning.is_empty() {
                                ids.push(t_start);
                                ids.extend(self.encode_plain("assistant to=user")?);
                                ids.push(t_msg);
                                ids.extend(self.encode_plain(&body)?);
                                ids.push(end_tok);
                            }
                            boundaries.push(ids.len());
                        }
                        other => return Err(format!("unsupported message role: {other}")),
                    }
                }

                ids.push(t_start);
                ids.extend(self.encode_plain("assistant")?);
                initial_think_close = Some(MUSE_HEADER_SENTINEL);
            }
            TemplateKind::DeepSeekV41 => {
                // Exact DeepSeek-V4.1 chat_template.jinja implementation
                let thinking = !matches!(effort, "off" | "none");
                let budget: u32 = match effort {
                    "minimal" | "low" => 50,
                    "max" => 100,
                    _ => 75,
                };
                if let Some(bos) = self.ds_bos {
                    ids.push(bos);
                }
                let t_sys = self.ds_system;
                let t_user = self.ds_user.unwrap();
                let t_asst = self.ds_assistant.unwrap();
                let t_eos = self.ds_eos;
                let t_think_open = self.think_open;
                let t_think_close = self.think_close;

                #[derive(Clone)]
                enum DsBlock {
                    Text(String),
                    ToolResult { id: String, content: String },
                }
                #[derive(Clone)]
                struct DsMsg {
                    role: String,
                    content: String,
                    blocks: Vec<DsBlock>,
                    reasoning: String,
                    tool_calls: Vec<ToolCall>,
                }
                let mut merged: Vec<DsMsg> = Vec::new();
                for msg in messages {
                    match msg.role.as_str() {
                        "tool" => {
                            let tb = DsBlock::ToolResult {
                                id: msg.tool_call_id.clone().unwrap_or_default(),
                                content: msg.content.clone(),
                            };
                            if let Some(last) = merged.last_mut().filter(|m| m.role == "user") {
                                last.blocks.push(tb);
                            } else {
                                merged.push(DsMsg {
                                    role: "user".into(),
                                    content: String::new(),
                                    blocks: vec![tb],
                                    reasoning: String::new(),
                                    tool_calls: Vec::new(),
                                });
                            }
                        }
                        "user" => {
                            let tb = DsBlock::Text(msg.content.clone());
                            if let Some(last) = merged.last_mut().filter(|m| m.role == "user") {
                                last.blocks.push(tb);
                            } else {
                                merged.push(DsMsg {
                                    role: "user".into(),
                                    content: String::new(),
                                    blocks: vec![tb],
                                    reasoning: String::new(),
                                    tool_calls: Vec::new(),
                                });
                            }
                        }
                        _ => {
                            merged.push(DsMsg {
                                role: msg.role.clone(),
                                content: msg.content.clone(),
                                blocks: Vec::new(),
                                reasoning: msg.reasoning.clone(),
                                tool_calls: msg.tool_calls.clone(),
                            });
                        }
                    }
                }
                let mut prev_tc_ids: Vec<String> = Vec::new();
                for m in &mut merged {
                    if m.role == "assistant" && !m.tool_calls.is_empty() {
                        prev_tc_ids = m.tool_calls.iter().map(|tc| tc.id.clone()).collect();
                    } else if m.role == "user" && !prev_tc_ids.is_empty() {
                        let mut tr_indices = Vec::new();
                        let mut tr_blocks = Vec::new();
                        for (i, b) in m.blocks.iter().enumerate() {
                            if let DsBlock::ToolResult { id, .. } = b {
                                let ord = prev_tc_ids
                                    .iter()
                                    .position(|tc_id| !tc_id.is_empty() && tc_id == id)
                                    .unwrap_or(0);
                                tr_indices.push(i);
                                tr_blocks.push((ord, b.clone()));
                            }
                        }
                        if tr_blocks.len() > 1 {
                            tr_blocks.sort_by_key(|(ord, _)| *ord);
                            for (slot, (_, blk)) in tr_indices.into_iter().zip(tr_blocks) {
                                m.blocks[slot] = blk;
                            }
                        }
                    }
                }
                let has_tools = !effective_tools.is_empty();
                let need_sys_head = has_tools || !extra_sys.is_empty();
                if need_sys_head && merged.first().is_none_or(|m| m.role != "system" && m.role != "developer") {
                    merged.insert(0, DsMsg {
                        role: "system".into(),
                        content: String::new(),
                        blocks: Vec::new(),
                        reasoning: String::new(),
                        tool_calls: Vec::new(),
                    });
                }

                let mut last_user_idx: isize = -1;
                for (i, m) in merged.iter().enumerate() {
                    let starts_turn = (matches!(m.role.as_str(), "system" | "developer") && i > 0)
                        || (m.role == "user"
                            && (m.blocks.is_empty()
                                || m.blocks.iter().any(|b| matches!(b, DsBlock::Text(_)))));
                    if starts_turn {
                        last_user_idx = i as isize;
                    }
                }
                let effective_drop = !opts.preserve_thinking.unwrap_or(false) && !has_tools;

                for (idx, m) in merged.iter().enumerate() {
                    if idx == 0 {
                        if thinking || matches!(m.role.as_str(), "system" | "developer") {
                            if let Some(sys_tok) = t_sys {
                                ids.push(sys_tok);
                            }
                        }
                        if thinking && t_sys.is_some() {
                            ids.extend(self.encode_plain(&format!(
                                "Reasoning Effort: {budget} (range 1-100, the higher the value, the more thorough the reasoning)\n\n"
                            ))?);
                        }
                    }
                    match m.role.as_str() {
                        "system" | "developer" => {
                            if idx > 0 {
                                if let Some(sys_tok) = t_sys {
                                    ids.push(sys_tok);
                                }
                            }
                            let mut body = m.content.clone();
                            if idx == 0 && !extra_sys.is_empty() {
                                if !body.is_empty() {
                                    body.push_str("\n\n");
                                }
                                body.push_str(extra_sys.trim());
                            }
                            if idx == 0 && has_tools {
                                body.push_str("\n\n");
                                body.push_str(&render_deepseek_v41_tools(effective_tools));
                            }
                            if idx == 0 {
                                if let ResponseFormat::JsonSchema { schema, .. } = &opts.response_format {
                                    body.push_str("\n\n## Response Format:\n\nYou MUST strictly adhere to the following schema to reply:\n");
                                    body.push_str(schema);
                                }
                            }
                            ids.extend(self.encode_plain(&body)?);
                            boundaries.push(ids.len());
                        }
                        "user" => {
                            ids.push(t_user);
                            let mut parts = Vec::new();
                            for b in &m.blocks {
                                match b {
                                    DsBlock::Text(t) => parts.push(t.clone()),
                                    DsBlock::ToolResult { content, .. } => {
                                        parts.push(format!("<tool_result>{content}</tool_result>"));
                                    }
                                }
                            }
                            let joined = parts.join("\n\n");
                            self.encode_content_with_images(&joined, vcfg, images, &mut ids, &mut spans)?;
                            boundaries.push(ids.len());
                        }
                        "assistant" => {
                            if thinking && (!effective_drop || (idx as isize) > last_user_idx) {
                                ids.extend(self.encode_plain(&m.reasoning)?);
                                if let Some(tc) = t_think_close {
                                    ids.push(tc);
                                } else {
                                    ids.extend(self.encode_plain("</think>")?);
                                }
                            }
                            ids.extend(self.encode_plain(&m.content)?);
                            if !m.tool_calls.is_empty() {
                                ids.extend(self.encode_plain(&render_deepseek_v41_tool_calls(&m.tool_calls))?);
                            }
                            if let Some(eos) = t_eos {
                                ids.push(eos);
                            }
                            boundaries.push(ids.len());
                        }
                        other => return Err(format!("unsupported message role: {other}")),
                    }
                    let is_last = idx + 1 == merged.len();
                    let next_is_asst = merged
                        .get(idx + 1)
                        .is_some_and(|n| n.role == "assistant");
                    if (is_last || next_is_asst)
                        && (m.role == "user" || (matches!(m.role.as_str(), "system" | "developer") && idx > 0))
                    {
                        ids.push(t_asst);
                        let open_think = thinking && (!effective_drop || (idx as isize) >= last_user_idx);
                        if open_think {
                            if let Some(to) = t_think_open {
                                ids.push(to);
                            } else {
                                ids.extend(self.encode_plain("<think>")?);
                            }
                        } else if let Some(tc) = t_think_close {
                            ids.push(tc);
                        } else {
                            ids.extend(self.encode_plain("</think>")?);
                        }
                    }
                }
                if merged.is_empty() {
                    ids.push(t_asst);
                    if thinking {
                        if let Some(to) = t_think_open { ids.push(to); }
                    } else if let Some(tc) = t_think_close {
                        ids.push(tc);
                    }
                }
                initial_think_close = if thinking { Some("</think>") } else { None };
            }
            TemplateKind::Raw => {
                let mut text = String::new();
                if !extra_sys.is_empty() {
                    text.push_str("system: ");
                    text.push_str(extra_sys.trim_start_matches('\n'));
                    text.push('\n');
                }
                for msg in messages {
                    text.push_str(&msg.role);
                    text.push_str(": ");
                    text.push_str(&msg.content);
                    text.push('\n');
                }
                text.push_str("assistant: ");
                ids.extend(self.encode_plain(&text)?);
                initial_think_close = None;
            }
        }
        if ids.is_empty() {
            ids.extend(self.encode_plain(" ")?);
        }
        let multimodal = if let (Some(vc), false) = (vcfg, spans.is_empty()) {
            Some(Arc::new(PromptMultimodal::build(
                ids.len(),
                spans,
                vc.spatial_merge_size,
                vc.mrope_section,
                vc.mrope_interleaved,
                vc.rotary_pairs,
            )))
        } else {
            None
        };
        Ok((ids, initial_think_close, boundaries, multimodal))
    }
}

#[derive(Clone, Debug)]
struct ChatMessage {
    role: String,
    content: String,
    reasoning: String,
    tool_calls: Vec<ToolCall>,
    name: Option<String>,
    tool_call_id: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct ToolSpec {
    name: String,
    description: String,
    parameters: Value,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct ToolCall {
    id: String,
    name: String,
    arguments_json: String,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
enum ToolChoice {
    #[default]
    Auto,
    None,
    Required,
    Named(String),
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
enum ResponseFormat {
    #[default]
    Text,
    JsonObject,
    JsonSchema { name: String, schema: String },
}

#[derive(Clone, Debug, Default)]
struct RenderOptions {
    tool_choice: ToolChoice,
    response_format: ResponseFormat,
    parallel_tool_calls: Option<bool>,
    preserve_thinking: Option<bool>,
}

fn split_inline_think(content: &str) -> Option<(&str, &str)> {
    let (before_close, after_close) = content.split_once("</think>")?;
    let trimmed_before = before_close.trim_end_matches('\n');
    let reasoning = trimmed_before
        .rsplit_once("<think>")
        .map_or(trimmed_before, |(_, rhs)| rhs)
        .trim_start_matches('\n')
        .trim();
    let rest = after_close.trim_start_matches('\n').trim();
    Some((reasoning, rest))
}

fn order_qwen4_chat_messages<'a>(messages: &'a [ChatMessage]) -> Vec<&'a ChatMessage> {
    let mut out: Vec<&'a ChatMessage> = messages.iter().collect();
    let mut positions: HashMap<&str, usize> = HashMap::new();
    for run in out.chunk_by_mut(|a, b| a.role == "tool" && b.role == "tool") {
        let first = run[0];
        if first.role == "assistant" {
            positions.clear();
            for (i, tc) in first.tool_calls.iter().enumerate() {
                if !tc.id.is_empty() {
                    positions.entry(tc.id.as_str()).or_insert(i);
                }
            }
        } else if first.role == "tool" && run.len() > 1 {
            let pos = |m: &&ChatMessage| {
                m.tool_call_id
                    .as_deref()
                    .and_then(|id| positions.get(id).copied())
            };
            let text_only = |m: &&ChatMessage| !m.content.contains("\u{E000}IMG_");
            if run.iter().all(|m| text_only(m) && pos(m).is_some()) {
                run.sort_by_key(pos);
            }
        }
    }
    out
}

/// Serialize like the `tojson` filter of Hugging Face chat templates: keys in their
/// original order, with a space after each comma and colon.
fn template_json(value: &Value) -> String {
    struct Spaced;
    impl serde_json::ser::Formatter for Spaced {
        fn begin_array_value<W: ?Sized + Write>(&mut self, w: &mut W, first: bool) -> std::io::Result<()> {
            if first { Ok(()) } else { w.write_all(b", ") }
        }
        fn begin_object_key<W: ?Sized + Write>(&mut self, w: &mut W, first: bool) -> std::io::Result<()> {
            if first { Ok(()) } else { w.write_all(b", ") }
        }
        fn begin_object_value<W: ?Sized + Write>(&mut self, w: &mut W) -> std::io::Result<()> {
            w.write_all(b": ")
        }
    }
    let mut out = Vec::new();
    let mut ser = serde_json::Serializer::with_formatter(&mut out, Spaced);
    match serde::Serialize::serialize(value, &mut ser) {
        Ok(()) => String::from_utf8(out).unwrap_or_else(|_| value.to_string()),
        Err(_) => value.to_string(),
    }
}

/// Spell text the way byte-level BPE vocabularies store it (GPT-2 byte alphabet).
fn byte_level_text(text: &str) -> String {
    text.bytes()
        .map(|b| match b {
            33..=126 | 161..=172 | 174..=255 => char::from(b),
            0..=32 => char::from_u32(256 + u32::from(b)).unwrap_or_default(),
            127..=160 => char::from_u32(289 + u32::from(b - 127)).unwrap_or_default(),
            173 => '\u{143}',
        })
        .collect()
}

fn tool_function_json(t: &ToolSpec) -> Value {
    let mut function = Map::new();
    function.insert("name".into(), Value::from(t.name.as_str()));
    if !t.description.is_empty() {
        function.insert("description".into(), Value::from(t.description.as_str()));
    }
    function.insert("parameters".into(), t.parameters.clone());
    Value::Object(function)
}

fn tool_spec_json(t: &ToolSpec) -> Value {
    json!({"type": "function", "function": tool_function_json(t)})
}

fn render_mistral_tools_json(tools: &[ToolSpec]) -> String {
    template_json(&tools.iter().map(tool_spec_json).collect())
}

/// Inkling-2 sorts keys and omits spaces.
fn render_inkling2_tools(tools: &[ToolSpec]) -> String {
    let mut specs: Value = tools
        .iter()
        .map(|t| {
            json!({
                "description": t.description,
                "name": t.name,
                "parameters": t.parameters,
                "type": "function",
            })
        })
        .collect();
    specs.sort_all_objects();
    specs.to_string()
}

fn render_mistral_tool_calls_json(calls: &[ToolCall]) -> String {
    let arr: Vec<Value> = calls
        .iter()
        .map(|c| {
            let args = serde_json::from_str::<Value>(&c.arguments_json)
                .unwrap_or_else(|_| Value::String(c.arguments_json.clone()));
            json!({
                "name": c.name,
                "arguments": args,
                "id": c.id,
            })
        })
        .collect();
    Value::Array(arr).to_string()
}

fn render_qwen_tools(tools: &[ToolSpec]) -> String {
    let mut out = String::from(
        "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n\
         You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
    );
    for t in tools {
        out.push_str(&template_json(&tool_spec_json(t)));
        out.push('\n');
    }
    out.push_str(
        "</tools>\n\nIf you choose to call a function, use exactly this format:\n\
         <tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n\
         {parameter-value}\n</parameter>\n</function>\n</tool_call>",
    );
    out
}

fn render_qwen35_tools(tools: &[ToolSpec]) -> String {
    let mut out = String::from(
        "# Tools\n\nYou have access to the following functions:\n\n<tools>",
    );
    for t in tools {
        out.push('\n');
        out.push_str(&template_json(&tool_spec_json(t)));
    }
    out.push_str(
        "\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n\
         <tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n\
         <parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n\
         </function>\n</tool_call>\n\n\
         <IMPORTANT>\nReminder:\n\
         - Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n\
         - Required parameters MUST be specified\n\
         - You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n\
         - If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n\
         </IMPORTANT>",
    );
    out
}

fn render_qwen35_tool_calls(has_content: bool, calls: &[ToolCall]) -> String {
    let mut out = String::new();
    for (i, call) in calls.iter().enumerate() {
        if i == 0 {
            if has_content {
                out.push_str("\n\n");
            }
        } else {
            out.push('\n');
        }
        out.push_str("<tool_call>\n<function=");
        out.push_str(&call.name);
        out.push_str(">\n");
        if let Ok(Value::Object(map)) = serde_json::from_str::<Value>(&call.arguments_json) {
            for (k, v) in map {
                out.push_str("<parameter=");
                out.push_str(&k);
                out.push_str(">\n");
                match v {
                    Value::String(s) => out.push_str(&s),
                    other => out.push_str(&template_json(&other)),
                }
                out.push_str("\n</parameter>\n");
            }
        }
        out.push_str("</function>\n</tool_call>");
    }
    out
}

fn render_qwen_tool_calls(calls: &[ToolCall]) -> String {
    let mut out = String::new();
    for call in calls {
        out.push_str("<tool_call>\n<function=");
        out.push_str(&call.name);
        out.push_str(">\n");
        if let Ok(Value::Object(map)) = serde_json::from_str::<Value>(&call.arguments_json) {
            for (k, v) in map {
                out.push_str("<parameter=");
                out.push_str(&k);
                out.push_str(">\n");
                match v {
                    Value::String(s) => out.push_str(&s),
                    other => out.push_str(&template_json(&other)),
                }
                out.push_str("\n</parameter>\n");
            }
        }
        out.push_str("</function>\n</tool_call>");
    }
    out
}

fn strip_single_enclosing_newline(s: &str) -> &str {
    let s = s.strip_prefix("\r\n").or_else(|| s.strip_prefix('\n')).unwrap_or(s);
    s.strip_suffix("\r\n").or_else(|| s.strip_suffix('\n')).unwrap_or(s)
}

fn collect_tool_string_params(tools: &[ToolSpec]) -> HashMap<String, HashSet<String>> {
    let mut out = HashMap::new();
    for t in tools {
        let mut set = HashSet::new();
        if let Some(props) = t.parameters.get("properties").and_then(Value::as_object) {
            for (k, schema) in props {
                let is_string = match schema.get("type") {
                    Some(Value::String(s)) => s == "string",
                    Some(Value::Array(arr)) => {
                        arr.iter().any(|v| v.as_str() == Some("string"))
                            && arr.iter().all(|v| matches!(v.as_str(), Some("string") | Some("null")))
                    }
                    _ => false,
                };
                if is_string {
                    set.insert(k.clone());
                }
            }
        }
        if !set.is_empty() {
            out.insert(t.name.clone(), set);
        }
    }
    out
}

#[cfg_attr(not(test), allow(dead_code))]
fn parse_tool_call_body(body: &str, next_id: impl FnMut() -> String) -> Vec<ToolCall> {
    parse_tool_call_body_typed(body, None, next_id)
}

fn parse_tool_call_body_typed(
    body: &str,
    tool_string_params: Option<&HashMap<String, HashSet<String>>>,
    mut next_id: impl FnMut() -> String,
) -> Vec<ToolCall> {
    let trimmed = body.trim();
    // 1. Qwen4 / Qwen3.5 XML format: one or more complete
    //    `<function=NAME><parameter=K>V</parameter></function>` blocks.
    //    Truncated blocks (missing `</function>` or `</parameter>`) return empty
    //    so max_tokens truncation falls back to plain text instead of firing a
    //    corrupted tool call.
    if trimmed.contains("<function=") {
        let mut out = Vec::new();
        let mut rest = trimmed;
        while let Some(fstart) = rest.find("<function=") {
            rest = &rest[fstart + "<function=".len()..];
            let Some(gt) = rest.find('>') else {
                return Vec::new();
            };
            let name = rest[..gt].trim().to_owned();
            rest = &rest[gt + 1..];
            let Some(fend) = rest.find("</function>") else {
                return Vec::new();
            };
            let inner = &rest[..fend];
            rest = &rest[fend + "</function>".len()..];
            if name.is_empty() {
                continue;
            }
            let str_keys = tool_string_params.and_then(|m| m.get(&name));
            let mut args = Map::new();
            let mut pre = inner;
            while let Some(pstart) = pre.find("<parameter=") {
                pre = &pre[pstart + "<parameter=".len()..];
                let Some(pgt) = pre.find('>') else {
                    return Vec::new();
                };
                let key = pre[..pgt].trim().to_owned();
                pre = &pre[pgt + 1..];
                let Some(pend) = pre.find("</parameter>") else {
                    return Vec::new();
                };
                // Preserve leading indentation and trailing code whitespace; strip at most the
                // single template newline immediately inside `<parameter=K>\n...\n</parameter>`.
                let raw_val = strip_single_enclosing_newline(&pre[..pend]);
                let force_string = str_keys.is_some_and(|s| s.contains(&key));
                let val = if force_string {
                    Value::String(raw_val.to_owned())
                } else {
                    serde_json::from_str::<Value>(raw_val.trim())
                        .unwrap_or_else(|_| Value::String(raw_val.to_owned()))
                };
                args.insert(key, val);
                pre = &pre[pend + "</parameter>".len()..];
            }
            out.push(ToolCall {
                id: next_id(),
                name,
                arguments_json: Value::Object(args).to_string(),
            });
        }
        if !out.is_empty() {
            return out;
        }
    }
    // 2. JSON object or array fallback: {"name": "...", "arguments": {...}} or [{...}, ...]
    if let Ok(val) = serde_json::from_str::<Value>(trimmed) {
        return tool_calls_from_json_value(&val, next_id);
    }
    Vec::new()
}

fn find_unquoted_tag(s: &str, tag: &str) -> Option<usize> {
    let bytes = s.as_bytes();
    let tbytes = tag.as_bytes();
    if tbytes.is_empty() || bytes.len() < tbytes.len() {
        return None;
    }
    let mut in_str = false;
    let mut escaped = false;
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if in_str {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_str = false;
            }
            i += 1;
        } else {
            if b == b'"' {
                in_str = true;
                i += 1;
            } else if bytes[i..].starts_with(tbytes) {
                return Some(i);
            } else {
                i += 1;
            }
        }
    }
    None
}

fn find_xml_tool_call_end(buf: &str) -> Option<usize> {
    let trimmed = buf.trim_start();
    let lead = buf.len() - trimmed.len();
    if trimmed.starts_with("<function=") {
        let mut i = lead;
        let mut in_param = false;
        while i < buf.len() {
            let rest = &buf[i..];
            if in_param {
                let pe = rest.find("</parameter>")?;
                i += pe + "</parameter>".len();
                in_param = false;
            } else {
                let next_close = rest.find("</tool_call>");
                let next_param = rest.find("<parameter=");
                match (next_close, next_param) {
                    (Some(c), None) => return Some(i + c),
                    (Some(c), Some(p)) if c < p => return Some(i + c),
                    (_, Some(p)) => {
                        let after_open = i + p + "<parameter=".len();
                        let after_rest = &buf[after_open..];
                        let next_gt = after_rest.find('>');
                        let close_in_tag = after_rest.find("</tool_call>");
                        match (next_gt, close_in_tag) {
                            (Some(gt), Some(c)) if c < gt => return Some(after_open + c),
                            (Some(gt), _) => {
                                i = after_open + gt + 1;
                                in_param = true;
                            }
                            (None, Some(c)) => return Some(after_open + c),
                            (None, None) => return None,
                        }
                    }
                    (None, None) => return None,
                }
            }
        }
        None
    } else if trimmed.starts_with('{') || trimmed.starts_with('[') {
        if let Some(end) = find_balanced_json_end(trimmed) {
            let after_json = lead + end;
            buf[after_json..].find("</tool_call>").map(|p| after_json + p)
        } else {
            find_unquoted_tag(trimmed, "</tool_call>").map(|p| lead + p)
        }
    } else {
        buf.find("</tool_call>")
    }
}

fn tool_calls_from_json_value(val: &Value, mut next_id: impl FnMut() -> String) -> Vec<ToolCall> {
    let parse_obj = |map: &Map<String, Value>, id_fn: &mut dyn FnMut() -> String| -> Option<ToolCall> {
        let name = map
            .get("name")
            .and_then(Value::as_str)
            .or_else(|| map.get("function").and_then(|f| f.get("name")).and_then(Value::as_str))
            .map(str::trim)
            .filter(|s| !s.is_empty())?
            .to_owned();
        let raw_args = map
            .get("arguments")
            .or_else(|| map.get("args"))
            .or_else(|| map.get("input"))
            .or_else(|| map.get("function").and_then(|f| f.get("arguments")));
        let arguments_json = match raw_args {
            Some(Value::String(s)) if !s.trim().is_empty() => s.clone(),
            Some(Value::String(_)) | Some(Value::Null) | None => "{}".to_owned(),
            Some(other) => other.to_string(),
        };
        let id = map
            .get("id")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned)
            .unwrap_or_else(id_fn);
        Some(ToolCall {
            id,
            name,
            arguments_json,
        })
    };
    match val {
        Value::Object(map) => parse_obj(map, &mut next_id).into_iter().collect(),
        Value::Array(arr) => arr
            .iter()
            .filter_map(|v| v.as_object().and_then(|m| parse_obj(m, &mut next_id)))
            .collect(),
        _ => Vec::new(),
    }
}

/// Find the byte end (exclusive) of a balanced JSON container (`[...]` or `{...}`)
/// starting at byte 0 of `s`, respecting string literals and backslash escapes.
fn find_balanced_json_end(s: &str) -> Option<usize> {
    let bytes = s.as_bytes();
    let open = *bytes.first()?;
    if open != b'[' && open != b'{' {
        return None;
    }
    let mut depth = 0i32;
    let mut in_str = false;
    let mut escaped = false;
    for (i, &b) in bytes.iter().enumerate() {
        if in_str {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_str = false;
            }
        } else {
            match b {
                b'"' => in_str = true,
                b'[' | b'{' => depth += 1,
                b']' | b'}' => {
                    depth -= 1;
                    if depth == 0 {
                        return Some(i + 1);
                    }
                    if depth < 0 {
                        return None;
                    }
                }
                _ => {}
            }
        }
    }
    None
}

// ============================================================================
// Incremental BPE Detokenizer + Stop Sequence + Reasoning/Tool Stream Parser
// ============================================================================

const REASONING_TAGS: [(&str, &str); 4] = [
    ("<think>", "</think>"),
    ("<thought>", "</thought>"),
    ("[THINK]", "[/THINK]"),
    ("<|content_thinking|>", "<|end_message|>"),
];

#[derive(Debug, PartialEq, Eq)]
enum OutputChunk {
    Thinking(String),
    Text(String),
    ToolCall(ToolCall),
}

const MUSE_HEADER_SENTINEL: &str = "<|muse_header|>";

struct StreamParser {
    all_ids: Vec<u32>,
    window_start: usize,
    emitted_bytes: usize,
    pending_text: String,
    stop_sequences: Vec<String>,
    matched_stop: Option<String>,
    mode: ParseMode,
    muse_channels: bool,
    think_close: &'static str,
    tool_buf: String,
    tool_string_params: HashMap<String, HashSet<String>>,
    /// Tools the request declares. `None` accepts any name.
    declared_tools: Option<HashSet<String>>,
    parse_tags: bool,
    call_seq: u64,
    req_tag: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ParseMode {
    Thinking,
    Text,
    XmlToolCall,
    MistralToolCall,
    InklingHeader,
    InklingToolCall,
    MuseHeader,
    MuseToolCall,
    DsmlToolCall,
}

impl StreamParser {
    fn new(
        req_tag: String,
        stop_sequences: Vec<String>,
        initial_think_close: Option<&'static str>,
        parse_tags: bool,
    ) -> Self {
        let is_muse = parse_tags && initial_think_close == Some(MUSE_HEADER_SENTINEL);
        let mode = if is_muse {
            ParseMode::MuseHeader
        } else if initial_think_close.is_some() {
            ParseMode::Thinking
        } else {
            ParseMode::Text
        };
        Self {
            all_ids: Vec::new(),
            window_start: 0,
            emitted_bytes: 0,
            pending_text: String::new(),
            stop_sequences: stop_sequences
                .into_iter()
                .filter(|s| !s.is_empty())
                .collect(),
            matched_stop: None,
            mode,
            muse_channels: is_muse,
            think_close: if is_muse { "<|eom|>" } else { initial_think_close.unwrap_or("</think>") },
            tool_buf: String::new(),
            tool_string_params: HashMap::new(),
            declared_tools: None,
            parse_tags,
            call_seq: 0,
            req_tag,
        }
    }

    fn set_tools(&mut self, tools: &[ToolSpec]) {
        self.tool_string_params = collect_tool_string_params(tools);
        self.declared_tools = Some(tools.iter().map(|t| t.name.clone()).collect());
    }

    /// Whatever format it was written in, a call to an undeclared tool stays text.
    fn reject_undeclared_calls(&self, out: &mut [OutputChunk]) {
        let Some(declared) = &self.declared_tools else { return };
        for chunk in out {
            if let OutputChunk::ToolCall(tc) = chunk {
                if !declared.contains(&tc.name) {
                    let name = Value::from(tc.name.as_str());
                    *chunk = OutputChunk::Text(format!(
                        "<tool_call>\n{{\"name\": {name}, \"arguments\": {}}}\n</tool_call>",
                        tc.arguments_json
                    ));
                }
            }
        }
    }

    fn next_call_id(&mut self) -> String {
        self.call_seq += 1;
        format!("toolu_{}_{}", self.req_tag, self.call_seq)
    }

    fn push_token(
        &mut self,
        tok: &ChatTokenizer,
        id: u32,
        out: &mut Vec<OutputChunk>,
    ) -> Result<bool, String> {
        let strip_ink = !self.parse_tags;
        self.all_ids.push(id);
        let decoded = tok.decode_ids_mode(&self.all_ids[self.window_start..], strip_ink)?;
        if self.emitted_bytes > decoded.len() {
            self.emitted_bytes = decoded.len();
        }
        let start = decoded.floor_char_boundary(self.emitted_bytes);
        let mut held_incomplete = false;
        if decoded.len() > start {
            let delta = &decoded[start..];
            // Hold back trailing U+FFFD replacement bytes until the next token finishes UTF-8.
            if delta.ends_with('\u{FFFD}') {
                held_incomplete = true;
                let safe_end = delta
                    .char_indices()
                    .rev()
                    .find(|&(_, ch)| ch != '\u{FFFD}')
                    .map(|(i, ch)| i + ch.len_utf8())
                    .unwrap_or(0);
                if safe_end > 0 {
                    self.pending_text.push_str(&delta[..safe_end]);
                    self.emitted_bytes = start + safe_end;
                }
            } else {
                self.pending_text.push_str(delta);
                self.emitted_bytes = decoded.len();
            }
        }
        // Keep detokenization O(1) amortized on long responses by sliding the decode anchor
        // once a clean UTF-8 boundary is reached with a 32-token overlap prefix.
        if !held_incomplete && self.all_ids.len().saturating_sub(self.window_start) >= 128 {
            let new_start = self.all_ids.len().saturating_sub(32);
            if let Ok(rebased) = tok.decode_ids_mode(&self.all_ids[new_start..], strip_ink) {
                if !rebased.is_empty() {
                    self.window_start = new_start;
                    self.emitted_bytes = rebased.len();
                }
            }
        }
        Ok(self.drain(false, out))
    }

    fn finish(&mut self, tok: &ChatTokenizer, out: &mut Vec<OutputChunk>) -> Result<(), String> {
        if self.window_start < self.all_ids.len() {
            let decoded = tok.decode_ids_mode(&self.all_ids[self.window_start..], !self.parse_tags)?;
            let start = decoded.floor_char_boundary(self.emitted_bytes.min(decoded.len()));
            if decoded.len() > start {
                self.pending_text.push_str(&decoded[start..]);
                self.emitted_bytes = decoded.len();
            }
        }
        let _ = self.drain(true, out);
        Ok(())
    }

    /// Returns `true` if a stop sequence matched and generation should halt.
    fn drain(&mut self, eof: bool, out: &mut Vec<OutputChunk>) -> bool {
        let first_new = out.len();
        let stopped = self.drain_segments(eof, out);
        self.reject_undeclared_calls(&mut out[first_new..]);
        stopped
    }

    fn drain_segments(&mut self, eof: bool, out: &mut Vec<OutputChunk>) -> bool {
        // 1. Check stop sequences first so we never emit past a stop string.
        if !self.stop_sequences.is_empty() {
            let mut earliest: Option<(usize, &str)> = None;
            for stop in &self.stop_sequences {
                if let Some(pos) = self.pending_text.find(stop.as_str()) {
                    if earliest.is_none_or(|(best, _)| pos < best) {
                        earliest = Some((pos, stop.as_str()));
                    }
                }
            }
            if let Some((pos, stop)) = earliest {
                let stop_owned = stop.to_owned();
                let before = self.pending_text[..pos].to_owned();
                self.pending_text.clear();
                self.matched_stop = Some(stop_owned);
                self.process_segment(&before, true, out);
                return true;
            }
        }

        let hold_stop = if eof || self.stop_sequences.is_empty() {
            0
        } else {
            self.stop_sequences
                .iter()
                .map(|s| suffix_prefix_overlap(&self.pending_text, s))
                .max()
                .unwrap_or(0)
        };

        let avail_end = self.pending_text.len().saturating_sub(hold_stop);
        let ready = self.pending_text[..avail_end].to_owned();
        self.pending_text.drain(..avail_end);
        self.process_segment(&ready, eof, out);
        false
    }

    fn process_segment(&mut self, text: &str, eof: bool, out: &mut Vec<OutputChunk>) {
        if !self.parse_tags {
            if !text.is_empty() {
                out.push(OutputChunk::Text(text.to_owned()));
            }
            return;
        }
        let mut owned = text.to_owned();
        let mut cursor = 0usize;
        while cursor < owned.len() || (eof && !self.tool_buf.is_empty()) {
            let s = &owned[cursor..];
            match self.mode {
                ParseMode::Thinking => {
                    let close = self.think_close;
                    if let Some(pos) = s.find(close) {
                        if pos > 0 {
                            out.push(OutputChunk::Thinking(s[..pos].to_owned()));
                        }
                        cursor += pos + close.len();
                        self.mode = if self.muse_channels && close == "<|eom|>" {
                            self.tool_buf.clear();
                            ParseMode::MuseHeader
                        } else {
                            ParseMode::Text
                        };
                    } else {
                        let hold = if eof { 0 } else { suffix_prefix_overlap(s, close) };
                        let emit = s.len() - hold;
                        if emit > 0 {
                            out.push(OutputChunk::Thinking(s[..emit].to_owned()));
                        }
                        if hold > 0 {
                            self.pending_text.insert_str(0, &s[emit..]);
                        }
                        break;
                    }
                }
                ParseMode::Text => {
                    if s.is_empty() {
                        break;
                    }
                    // Find earliest reasoning or tool-call open tag.
                    #[derive(Clone, Copy)]
                    enum OpenTag {
                        Think(&'static str, usize),
                        XmlTool(usize),
                        MistralTool(usize),
                        InklingHeader(usize),
                        InklingTool(usize),
                        MuseHeader(usize),
                        MuseTool(usize),
                        DsmlTool(usize),
                        Skip(usize),
                    }
                    let mut earliest: Option<(usize, OpenTag)> = None;
                    for &(open, close) in &REASONING_TAGS {
                        if let Some(p) = s.find(open) {
                            if earliest.is_none_or(|(best, _)| p < best) {
                                earliest = Some((p, OpenTag::Think(close, open.len())));
                            }
                        }
                    }
                    if let Some(p) = s.find("<|message_model|>") {
                        if earliest.is_none_or(|(best, _)| p < best) {
                            earliest = Some((p, OpenTag::InklingHeader("<|message_model|>".len())));
                        }
                    }
                    if self.muse_channels {
                        for mtag in ["<|eom|>", "<|start|>"] {
                            if let Some(p) = s.find(mtag) {
                                if earliest.is_none_or(|(best, _)| p < best) {
                                    earliest = Some((p, OpenTag::MuseHeader(mtag.len())));
                                }
                            }
                        }
                        for end_tag in ["<|eot|>", "<|end_of_text|>"] {
                            if let Some(p) = s.find(end_tag) {
                                if earliest.is_none_or(|(best, _)| p < best) {
                                    earliest = Some((p, OpenTag::Skip(end_tag.len())));
                                }
                            }
                        }
                        if let Some(p) = s.find("<atem:function_calls>") {
                            if earliest.is_none_or(|(best, _)| p < best) {
                                earliest = Some((p, OpenTag::MuseTool("<atem:function_calls>".len())));
                            }
                        }
                    }
                    for skip_tag in [
                        "<|content_text|>",
                        "<|content_tool_error|>",
                        "<|content_invoke_tool_text|>",
                        "<|end_message|>",
                    ] {
                        if let Some(p) = s.find(skip_tag) {
                            if earliest.is_none_or(|(best, _)| p < best) {
                                earliest = Some((p, OpenTag::Skip(skip_tag.len())));
                            }
                        }
                    }
                    if let Some(p) = s.find("<|content_invoke_tool_json|>") {
                        if earliest.is_none_or(|(best, _)| p < best) {
                            earliest = Some((p, OpenTag::InklingTool("<|content_invoke_tool_json|>".len())));
                        }
                    }
                    if let Some(p) = s.find("<tool_call>") {
                        if earliest.is_none_or(|(best, _)| p < best) {
                            earliest = Some((p, OpenTag::XmlTool("<tool_call>".len())));
                        }
                    }
                    if let Some(p) = s.find("[TOOL_CALLS]") {
                        if earliest.is_none_or(|(best, _)| p < best) {
                            earliest = Some((p, OpenTag::MistralTool("[TOOL_CALLS]".len())));
                        }
                    }
                    if let Some(p) = s.find("<｜DSML｜ calls>") {
                        if earliest.is_none_or(|(best, _)| p < best) {
                            earliest = Some((p, OpenTag::DsmlTool("<｜DSML｜ calls>".len())));
                        }
                    }

                    match earliest {
                        Some((p, OpenTag::Think(close, len))) => {
                            if p > 0 {
                                out.push(OutputChunk::Text(s[..p].to_owned()));
                            }
                            cursor += p + len;
                            self.think_close = close;
                            self.mode = ParseMode::Thinking;
                        }
                        Some((p, OpenTag::Skip(len))) => {
                            if p > 0 {
                                out.push(OutputChunk::Text(s[..p].to_owned()));
                            }
                            cursor += p + len;
                        }
                        Some((p, OpenTag::InklingHeader(len))) => {
                            if p > 0 {
                                out.push(OutputChunk::Text(s[..p].to_owned()));
                            }
                            cursor += p + len;
                            self.tool_buf.clear();
                            self.mode = ParseMode::InklingHeader;
                        }
                        Some((p, OpenTag::MuseHeader(len))) => {
                            if p > 0 {
                                out.push(OutputChunk::Text(s[..p].to_owned()));
                            }
                            cursor += p + len;
                            self.tool_buf.clear();
                            self.mode = ParseMode::MuseHeader;
                        }
                        Some((p, OpenTag::MuseTool(len))) => {
                            if p > 0 {
                                out.push(OutputChunk::Text(s[..p].to_owned()));
                            }
                            cursor += p + len;
                            self.tool_buf.clear();
                            self.tool_buf.push_str("<atem:function_calls>");
                            self.mode = ParseMode::MuseToolCall;
                        }
                        Some((p, OpenTag::XmlTool(len))) => {
                            if p > 0 {
                                out.push(OutputChunk::Text(s[..p].to_owned()));
                            }
                            cursor += p + len;
                            self.tool_buf.clear();
                            self.mode = ParseMode::XmlToolCall;
                        }
                        Some((p, OpenTag::MistralTool(len))) => {
                            if p > 0 {
                                out.push(OutputChunk::Text(s[..p].to_owned()));
                            }
                            cursor += p + len;
                            self.tool_buf.clear();
                            self.mode = ParseMode::MistralToolCall;
                        }
                        Some((p, OpenTag::DsmlTool(len))) => {
                            if p > 0 {
                                out.push(OutputChunk::Text(s[..p].to_owned()));
                            }
                            cursor += p + len;
                            self.tool_buf.clear();
                            self.mode = ParseMode::DsmlToolCall;
                        }
                        Some((p, OpenTag::InklingTool(len))) => {
                            if p > 0 {
                                // Inkling-2 emits `<|message_model|><tool_name><|content_invoke_tool_json|>{...}`.
                                // Strip a standalone identifier prefix immediately before the tag.
                                let prefix = &s[..p];
                                let trimmed_prefix = prefix.trim();
                                let looks_like_bare_tool_name = !trimmed_prefix.is_empty()
                                    && trimmed_prefix.len() <= 64
                                    && trimmed_prefix
                                        .bytes()
                                        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'));
                                if !looks_like_bare_tool_name {
                                    out.push(OutputChunk::Text(prefix.to_owned()));
                                }
                            }
                            cursor += p + len;
                            self.tool_buf.clear();
                            self.mode = ParseMode::InklingToolCall;
                        }
                        None => {
                            let hold = if eof {
                                0
                            } else {
                                let muse_hold = if self.muse_channels {
                                    [
                                        suffix_prefix_overlap(s, "<|eom|>"),
                                        suffix_prefix_overlap(s, "<|start|>"),
                                        suffix_prefix_overlap(s, "<|eot|>"),
                                        suffix_prefix_overlap(s, "<|end_of_text|>"),
                                        suffix_prefix_overlap(s, "<atem:function_calls>"),
                                    ]
                                    .into_iter()
                                    .max()
                                    .unwrap_or(0)
                                } else {
                                    0
                                };
                                REASONING_TAGS
                                    .iter()
                                    .map(|&(open, _)| suffix_prefix_overlap(s, open))
                                    .chain([
                                        suffix_prefix_overlap(s, "<|message_model|>"),
                                        suffix_prefix_overlap(s, "<|content_text|>"),
                                        suffix_prefix_overlap(s, "<|content_tool_error|>"),
                                        suffix_prefix_overlap(s, "<|content_invoke_tool_text|>"),
                                        suffix_prefix_overlap(s, "<|end_message|>"),
                                        suffix_prefix_overlap(s, "<|content_invoke_tool_json|>"),
                                        suffix_prefix_overlap(s, "<tool_call>"),
                                        suffix_prefix_overlap(s, "[TOOL_CALLS]"),
                                        suffix_prefix_overlap(s, "<｜DSML｜ calls>"),
                                        muse_hold,
                                    ])
                                    .max()
                                    .unwrap_or(0)
                            };
                            let emit = s.len() - hold;
                            if emit > 0 {
                                out.push(OutputChunk::Text(s[..emit].to_owned()));
                            }
                            if hold > 0 {
                                self.pending_text.insert_str(0, &s[emit..]);
                            }
                            break;
                        }
                    }
                }
                ParseMode::InklingHeader => {
                    // Buffer the short Inkling-2 header between `<|message_model|>` and the
                    // content tag (`<|content_text|>`, `<|content_thinking|>`, or
                    // `<|content_invoke_tool_json|>`) so tool names never leak into visible text.
                    self.tool_buf.push_str(s);
                    let h = self.tool_buf.as_str();
                    #[derive(Clone, Copy)]
                    enum HdrTag {
                        Text(usize),
                        Think(usize),
                        Tool(usize),
                        End(usize),
                    }
                    let mut best: Option<(usize, HdrTag)> = None;
                    for (tag, kind) in [
                        ("<|content_text|>", HdrTag::Text("<|content_text|>".len())),
                        ("<|content_tool_error|>", HdrTag::Text("<|content_tool_error|>".len())),
                        ("<|content_invoke_tool_text|>", HdrTag::Text("<|content_invoke_tool_text|>".len())),
                        ("<|content_thinking|>", HdrTag::Think("<|content_thinking|>".len())),
                        ("<|content_invoke_tool_json|>", HdrTag::Tool("<|content_invoke_tool_json|>".len())),
                        ("<|end_message|>", HdrTag::End("<|end_message|>".len())),
                    ] {
                        if let Some(p) = h.find(tag) {
                            if best.is_none_or(|(b, _)| p < b) {
                                best = Some((p, kind));
                            }
                        }
                    }
                    if let Some((p, kind)) = best {
                        let tag_len = match kind {
                            HdrTag::Text(n) | HdrTag::Think(n) | HdrTag::Tool(n) | HdrTag::End(n) => n,
                        };
                        let remainder = h[p + tag_len..].to_owned();
                        self.tool_buf.clear();
                        match kind {
                            HdrTag::Text(_) | HdrTag::End(_) => {
                                self.mode = ParseMode::Text;
                            }
                            HdrTag::Think(_) => {
                                self.think_close = "<|end_message|>";
                                self.mode = ParseMode::Thinking;
                            }
                            HdrTag::Tool(_) => {
                                self.mode = ParseMode::InklingToolCall;
                            }
                        }
                        owned = remainder;
                        cursor = 0;
                    } else if eof || self.tool_buf.len() > 160 {
                        let fallback = std::mem::take(&mut self.tool_buf);
                        self.mode = ParseMode::Text;
                        if !fallback.is_empty() {
                            out.push(OutputChunk::Text(fallback));
                        }
                        break;
                    } else {
                        break;
                    }
                }
                ParseMode::XmlToolCall => {
                    // Append into `tool_buf` BEFORE searching for `</tool_call>` so closing tags
                    // split across token boundaries (e.g. `</tool_` + `call>`) match reliably,
                    // while ignoring literal `</tool_call>` inside XML parameter or JSON values.
                    self.tool_buf.push_str(s);
                    if let Some(pos) = find_xml_tool_call_end(&self.tool_buf) {
                        let body = self.tool_buf[..pos].to_owned();
                        let remainder = self.tool_buf[pos + "</tool_call>".len()..].to_owned();
                        self.tool_buf.clear();
                        self.mode = ParseMode::Text;
                        let str_params = &self.tool_string_params;
                        let mut seq = self.call_seq;
                        let tag = &self.req_tag;
                        let calls = parse_tool_call_body_typed(&body, Some(str_params), || {
                            seq += 1;
                            format!("toolu_{tag}_{seq}")
                        });
                        self.call_seq = seq;
                        if !calls.is_empty() {
                            for tc in calls {
                                out.push(OutputChunk::ToolCall(tc));
                            }
                        } else if !body.is_empty() {
                            out.push(OutputChunk::Text(format!("<tool_call>{body}</tool_call>")));
                        }
                        owned = remainder;
                        cursor = 0;
                    } else if eof && !self.tool_buf.is_empty() {
                        let body = std::mem::take(&mut self.tool_buf);
                        self.mode = ParseMode::Text;
                        let str_params = &self.tool_string_params;
                        let mut seq = self.call_seq;
                        let tag = &self.req_tag;
                        let calls = parse_tool_call_body_typed(&body, Some(str_params), || {
                            seq += 1;
                            format!("toolu_{tag}_{seq}")
                        });
                        self.call_seq = seq;
                        if !calls.is_empty() {
                            for tc in calls {
                                out.push(OutputChunk::ToolCall(tc));
                            }
                        } else {
                            out.push(OutputChunk::Text(format!("<tool_call>{body}")));
                        }
                        break;
                    } else {
                        break;
                    }
                }
                ParseMode::InklingToolCall => {
                    self.tool_buf.push_str(s);
                    let trimmed_start = self.tool_buf.len() - self.tool_buf.trim_start().len();
                    let body = &self.tool_buf[trimmed_start..];
                    // Check balanced JSON FIRST when starting with `{`/`[` so a literal
                    // `<|end_message|>` inside a JSON string argument does not split the call.
                    if (body.starts_with('{') || body.starts_with('['))
                        && find_balanced_json_end(body).is_some()
                    {
                        let end = find_balanced_json_end(body).unwrap();
                        let payload = body[..end].to_owned();
                        let remainder = body[end..].to_owned();
                        self.tool_buf.clear();
                        self.mode = ParseMode::Text;
                        if let Ok(val) = serde_json::from_str::<Value>(&payload) {
                            let calls = tool_calls_from_json_value(&val, || self.next_call_id());
                            if !calls.is_empty() {
                                for tc in calls {
                                    out.push(OutputChunk::ToolCall(tc));
                                }
                            } else if !payload.is_empty() {
                                out.push(OutputChunk::Text(payload));
                            }
                        } else if !payload.is_empty() {
                            out.push(OutputChunk::Text(payload));
                        }
                        owned = remainder;
                        cursor = 0;
                    } else if let Some(end_tag) = find_unquoted_tag(body, "<|end_message|>") {
                        let payload = body[..end_tag].trim().to_owned();
                        let remainder = body[end_tag + "<|end_message|>".len()..].to_owned();
                        self.tool_buf.clear();
                        self.mode = ParseMode::Text;
                        if let Ok(val) = serde_json::from_str::<Value>(&payload) {
                            let calls = tool_calls_from_json_value(&val, || self.next_call_id());
                            if !calls.is_empty() {
                                for tc in calls {
                                    out.push(OutputChunk::ToolCall(tc));
                                }
                            } else if !payload.is_empty() {
                                out.push(OutputChunk::Text(payload));
                            }
                        } else if !payload.is_empty() {
                            out.push(OutputChunk::Text(payload));
                        }
                        owned = remainder;
                        cursor = 0;
                    } else if eof && !self.tool_buf.is_empty() {
                        let payload = std::mem::take(&mut self.tool_buf);
                        self.mode = ParseMode::Text;
                        let trimmed = payload.trim();
                        if let Ok(val) = serde_json::from_str::<Value>(trimmed) {
                            let calls = tool_calls_from_json_value(&val, || self.next_call_id());
                            if !calls.is_empty() {
                                for tc in calls {
                                    out.push(OutputChunk::ToolCall(tc));
                                }
                            } else {
                                out.push(OutputChunk::Text(payload));
                            }
                        } else {
                            out.push(OutputChunk::Text(payload));
                        }
                        break;
                    } else {
                        break;
                    }
                }
                ParseMode::MistralToolCall => {
                    self.tool_buf.push_str(s);
                    let trimmed_start = self.tool_buf.len() - self.tool_buf.trim_start().len();
                    let body = &self.tool_buf[trimmed_start..];
                    if body.is_empty() {
                        if eof {
                            self.tool_buf.clear();
                            self.mode = ParseMode::Text;
                        }
                        break;
                    }
                    // Format A: `[TOOL_CALLS][{...}, ...]` or `[TOOL_CALLS]{...}`
                    if body.starts_with('[') || body.starts_with('{') {
                        if let Some(end) = find_balanced_json_end(body) {
                            let json_slice = body[..end].to_owned();
                            let remainder = body[end..].to_owned();
                            self.tool_buf.clear();
                            self.mode = ParseMode::Text;
                            if let Ok(val) = serde_json::from_str::<Value>(&json_slice) {
                                let calls = tool_calls_from_json_value(&val, || self.next_call_id());
                                if !calls.is_empty() {
                                    for tc in calls {
                                        out.push(OutputChunk::ToolCall(tc));
                                    }
                                } else {
                                    out.push(OutputChunk::Text(format!("[TOOL_CALLS]{json_slice}")));
                                }
                            } else {
                                out.push(OutputChunk::Text(format!("[TOOL_CALLS]{json_slice}")));
                            }
                            if !remainder.is_empty() {
                                owned = remainder;
                                cursor = 0;
                                continue;
                            }
                            break;
                        }
                        if eof {
                            let raw = std::mem::take(&mut self.tool_buf);
                            out.push(OutputChunk::Text(format!("[TOOL_CALLS]{raw}")));
                            self.mode = ParseMode::Text;
                        }
                        break;
                    }
                    // Format B: `[TOOL_CALLS]func_name[ARGS]{...}` (Mistral v11+)
                    if let Some(args_pos) = body.find("[ARGS]") {
                        let name = body[..args_pos].trim().to_owned();
                        let after_args = body[args_pos + "[ARGS]".len()..].trim_start();
                        if let Some(end) = find_balanced_json_end(after_args) {
                            let args_json = after_args[..end].to_owned();
                            let remainder = after_args[end..].to_owned();
                            let raw_prefix = body[..args_pos + "[ARGS]".len()].to_owned();
                            self.tool_buf.clear();
                            self.mode = ParseMode::Text;
                            if !name.is_empty() && serde_json::from_str::<Value>(&args_json).is_ok() {
                                out.push(OutputChunk::ToolCall(ToolCall {
                                    id: self.next_call_id(),
                                    name,
                                    arguments_json: args_json,
                                }));
                            } else {
                                out.push(OutputChunk::Text(format!("[TOOL_CALLS]{raw_prefix}{args_json}")));
                            }
                            if !remainder.is_empty() {
                                owned = remainder;
                                cursor = 0;
                                continue;
                            }
                            break;
                        }
                    }
                    if eof {
                        let raw = std::mem::take(&mut self.tool_buf);
                        out.push(OutputChunk::Text(format!("[TOOL_CALLS]{raw}")));
                        self.mode = ParseMode::Text;
                    }
                    break;
                }
                ParseMode::MuseHeader => {
                    // Muse Glimmer channel header: optional `<|eom|><|start|>assistant` +
                    // ` to=<recipient><|message|>`.
                    self.tool_buf.push_str(s);
                    if let Some(pos) = self.tool_buf.find("<|message|>") {
                        let hdr = self.tool_buf[..pos].to_owned();
                        let remainder = self.tool_buf[pos + "<|message|>".len()..].to_owned();
                        self.tool_buf.clear();
                        let recipient = extract_muse_recipient(&hdr);
                        match recipient {
                            Some("self") => {
                                self.think_close = "<|eom|>";
                                self.mode = ParseMode::Thinking;
                            }
                            Some("user") | Some("commentary") | None => {
                                self.mode = ParseMode::Text;
                            }
                            Some(_) => {
                                self.mode = ParseMode::MuseToolCall;
                            }
                        }
                        owned = remainder;
                        cursor = 0;
                    } else if eof || self.tool_buf.len() > 160 {
                        let raw = std::mem::take(&mut self.tool_buf);
                        let cleaned = raw
                            .replace("<|eom|>", "")
                            .replace("<|eot|>", "")
                            .replace("<|start|>", "")
                            .replace("<|end_of_text|>", "");
                        self.mode = ParseMode::Text;
                        let trimmed = cleaned.trim();
                        if !trimmed.is_empty() && !(eof && is_incomplete_muse_header(trimmed)) {
                            out.push(OutputChunk::Text(cleaned));
                        }
                        break;
                    } else {
                        break;
                    }
                }
                ParseMode::MuseToolCall => {
                    self.tool_buf.push_str(s);
                    let close_end = self
                        .tool_buf
                        .find("</atem:function_calls>")
                        .map(|p| (p + "</atem:function_calls>".len(), true))
                        .or_else(|| self.tool_buf.find("<|eom|>").map(|p| (p, false)));
                    if let Some((end_pos, is_atem_close)) = close_end {
                        let body = self.tool_buf[..end_pos].to_owned();
                        let skip = if is_atem_close { end_pos } else { end_pos + "<|eom|>".len() };
                        let remainder = self.tool_buf[skip..].to_owned();
                        self.tool_buf.clear();
                        self.mode = ParseMode::MuseHeader;
                        let str_params = &self.tool_string_params;
                        let mut seq = self.call_seq;
                        let tag = &self.req_tag;
                        let calls = parse_atem_tool_calls(&body, Some(str_params), || {
                            seq += 1;
                            format!("toolu_{tag}_{seq}")
                        });
                        self.call_seq = seq;
                        if !calls.is_empty() {
                            for tc in calls {
                                out.push(OutputChunk::ToolCall(tc));
                            }
                        } else if !body.trim().is_empty() {
                            out.push(OutputChunk::Text(body));
                        }
                        owned = remainder;
                        cursor = 0;
                    } else if eof && !self.tool_buf.is_empty() {
                        let body = std::mem::take(&mut self.tool_buf);
                        self.mode = ParseMode::Text;
                        let str_params = &self.tool_string_params;
                        let mut seq = self.call_seq;
                        let tag = &self.req_tag;
                        let calls = parse_atem_tool_calls(&body, Some(str_params), || {
                            seq += 1;
                            format!("toolu_{tag}_{seq}")
                        });
                        self.call_seq = seq;
                        if !calls.is_empty() {
                            for tc in calls {
                                out.push(OutputChunk::ToolCall(tc));
                            }
                        } else if !body.trim().is_empty() {
                            out.push(OutputChunk::Text(body));
                        }
                        break;
                    } else {
                        break;
                    }
                }
                ParseMode::DsmlToolCall => {
                    self.tool_buf.push_str(s);
                    let close_tag = "</｜DSML｜ calls>";
                    if let Some(end_pos) = self.tool_buf.find(close_tag) {
                        let body = self.tool_buf[..end_pos].to_owned();
                        let remainder = self.tool_buf[end_pos + close_tag.len()..].to_owned();
                        self.tool_buf.clear();
                        self.mode = ParseMode::Text;
                        let mut seq = self.call_seq;
                        let tag = &self.req_tag;
                        let calls = parse_dsml_tool_calls(&body, || {
                            seq += 1;
                            format!("toolu_{tag}_{seq}")
                        });
                        self.call_seq = seq;
                        if !calls.is_empty() {
                            for tc in calls {
                                out.push(OutputChunk::ToolCall(tc));
                            }
                        } else if !body.trim().is_empty() {
                            out.push(OutputChunk::Text(format!("<｜DSML｜ calls>{body}{close_tag}")));
                        }
                        owned = remainder;
                        cursor = 0;
                    } else if eof && !self.tool_buf.is_empty() {
                        let body = std::mem::take(&mut self.tool_buf);
                        self.mode = ParseMode::Text;
                        let mut seq = self.call_seq;
                        let tag = &self.req_tag;
                        let calls = parse_dsml_tool_calls(&body, || {
                            seq += 1;
                            format!("toolu_{tag}_{seq}")
                        });
                        self.call_seq = seq;
                        if !calls.is_empty() {
                            for tc in calls {
                                out.push(OutputChunk::ToolCall(tc));
                            }
                        } else {
                            out.push(OutputChunk::Text(format!("<｜DSML｜ calls>{body}")));
                        }
                        break;
                    } else {
                        break;
                    }
                }
            }
        }
    }
}

fn render_deepseek_v41_tools(tools: &[ToolSpec]) -> String {
    let mut schemas = Vec::with_capacity(tools.len());
    for t in tools {
        schemas.push(template_json(&tool_function_json(t)));
    }
    format!(
        "## Tools\n\nYou have access to a set of tools to help answer the user's question. \
         You can invoke tools by writing a \"<｜DSML｜ calls>\" block like the following:\n\n\
         <｜DSML｜ calls>\n\
         <｜DSML｜ invoke name=\"$TOOL_NAME\">\n\
         <｜DSML｜ parameter name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE</｜DSML｜ parameter>\n\
         ...\n\
         </｜DSML｜ invoke>\n\
         <｜DSML｜ invoke name=\"$TOOL_NAME2\">\n\
         ...\n\
         </｜DSML｜ invoke>\n\
         </｜DSML｜ calls>\n\n\
         String parameters should be specified as is and set `string=\"true\"`. \
         For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string=\"false\"`.\n\n\
         If thinking_mode is enabled (triggered by <think>), you MUST output your complete reasoning inside <think>...</think> BEFORE any tool calls or final response.\n\n\
         Otherwise, output directly after </think> with tool calls or final response.\n\n\
         ### Available Tool Schemas\n\n{}\n\n\
         You MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n",
        schemas.join("\n")
    )
}

fn render_deepseek_v41_tool_calls(calls: &[ToolCall]) -> String {
    let mut invokes = Vec::with_capacity(calls.len());
    for tc in calls {
        let mut params = Vec::new();
        if let Ok(Value::Object(map)) = serde_json::from_str::<Value>(&tc.arguments_json) {
            for (k, v) in map {
                let (is_str, val_str) = match v {
                    Value::String(s) => ("true", s),
                    other => ("false", template_json(&other)),
                };
                params.push(format!(
                    "<｜DSML｜ parameter name=\"{k}\" string=\"{is_str}\">{val_str}</｜DSML｜ parameter>"
                ));
            }
        }
        invokes.push(format!(
            "<｜DSML｜ invoke name=\"{}\">\n{}\n</｜DSML｜ invoke>",
            tc.name,
            params.join("\n")
        ));
    }
    format!("\n\n<｜DSML｜ calls>\n{}\n</｜DSML｜ calls>", invokes.join("\n"))
}

fn parse_dsml_tool_calls(body: &str, mut next_id: impl FnMut() -> String) -> Vec<ToolCall> {
    let mut out = Vec::new();
    let inv_open = "<｜DSML｜ invoke ";
    let inv_close = "</｜DSML｜ invoke>";
    let param_open = "<｜DSML｜ parameter ";
    let param_close = "</｜DSML｜ parameter>";
    let mut rest = body;
    while let Some(s) = rest.find(inv_open) {
        rest = &rest[s + inv_open.len()..];
        let Some(gt) = rest.find('>') else { break };
        let attrs = &rest[..gt];
        rest = &rest[gt + 1..];
        let Some(end) = rest.find(inv_close) else { break };
        let inner = &rest[..end];
        rest = &rest[end + inv_close.len()..];

        let name = extract_xml_attr(attrs, "name").unwrap_or_default().to_owned();
        if name.is_empty() {
            continue;
        }
        let mut args = Map::new();
        let mut pre = inner;
        while let Some(ps) = pre.find(param_open) {
            pre = &pre[ps + param_open.len()..];
            let Some(pgt) = pre.find('>') else { break };
            let pattrs = &pre[..pgt];
            pre = &pre[pgt + 1..];
            let Some(pend) = pre.find(param_close) else { break };
            let raw_val = &pre[..pend];
            pre = &pre[pend + param_close.len()..];
            let key = extract_xml_attr(pattrs, "name").unwrap_or_default().to_owned();
            if key.is_empty() {
                continue;
            }
            let is_str = extract_xml_attr(pattrs, "string")
                .is_none_or(|v| v.eq_ignore_ascii_case("true"));
            let val = if is_str {
                Value::String(raw_val.to_owned())
            } else {
                serde_json::from_str::<Value>(raw_val.trim())
                    .unwrap_or_else(|_| Value::String(raw_val.to_owned()))
            };
            args.insert(key, val);
        }
        out.push(ToolCall {
            id: next_id(),
            name,
            arguments_json: Value::Object(args).to_string(),
        });
    }
    out
}

fn muse_esc(value: &str) -> String {
    value
        .replace("<|", "< |")
        .replace("<image>", "< image>")
        .replace("<video>", "< video>")
}

fn muse_esc_header(value: &str) -> String {
    muse_esc(value).replace(['\r', '\n'], " ")
}

fn muse_esc_attr(value: &str) -> String {
    muse_esc_header(value)
        .replace('&', "&amp;")
        .replace('"', "&quot;")
        .replace('\'', "&#39;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

fn muse_unesc_attr(value: &str) -> String {
    value
        .replace("&gt;", ">")
        .replace("&lt;", "<")
        .replace("&#39;", "'")
        .replace("&quot;", "\"")
        .replace("&amp;", "&")
}

fn render_muse_atem(tc: &ToolCall) -> String {
    let mut s = format!(
        "<atem:function_calls>\n<atem:invoke name=\"{}\">\n",
        muse_esc_attr(&tc.name)
    );
    if let Ok(Value::Object(map)) = serde_json::from_str::<Value>(&tc.arguments_json) {
        for (k, v) in map {
            s.push_str(&format!("<atem:parameter name=\"{}\">", muse_esc_attr(&k)));
            match v {
                Value::Bool(b) => s.push_str(if b { "true" } else { "false" }),
                Value::Null => s.push_str("null"),
                Value::String(txt) => s.push_str(&muse_esc(&txt)),
                Value::Number(n) => s.push_str(&muse_esc(&n.to_string())),
                Value::Array(_) | Value::Object(_) => {
                    s.push_str(&muse_esc(&template_json(&v)));
                }
            }
            s.push_str("</atem:parameter>\n");
        }
    }
    s.push_str("</atem:invoke>\n</atem:function_calls>");
    s
}

fn render_muse_fn_line(tool: &ToolSpec) -> String {
    let name_json = serde_json::to_string(&tool.name).unwrap_or_else(|_| "\"\"".to_owned());
    let desc_json = serde_json::to_string(&tool.description).unwrap_or_else(|_| "\"\"".to_owned());
    let p_str = match &tool.parameters {
        Value::Object(map) if map.is_empty() => {
            "{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}".to_owned()
        }
        Value::Object(map) if !map.contains_key("additionalProperties") => {
            let raw = template_json(&tool.parameters);
            if let Some(prefix) = raw.strip_suffix('}') {
                format!("{prefix}, \"additionalProperties\": false}}")
            } else {
                raw
            }
        }
        Value::Null => {
            "{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}".to_owned()
        }
        other => template_json(other),
    };
    format!(
        "\n{{\"name\": {}, \"description\": {}, \"parameters\": {}}}",
        muse_esc(&name_json),
        muse_esc(&desc_json),
        muse_esc(&p_str)
    )
}

fn render_muse_tool_defs(tools: &[ToolSpec]) -> String {
    let mut out = String::from(
        "In this environment you have access to a set of tools you can use to answer the user's question.\n\n\
         You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n\
         <atem:function_calls>\n\
         <atem:invoke name=\"$FUNCTION_NAME\">\n\
         <atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n\
         ...\n\
         </atem:invoke>\n\
         </atem:function_calls>\n\n\
         String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.\n\
         Here are the functions available in JSONSchema format:\n\
         // Tool metadata\n\
         {\"name\": \"\", \"description\": \"\"}\n\
         // Function schemas",
    );
    for t in tools {
        out.push_str(&render_muse_fn_line(t));
    }
    out.push_str(
        "\n\n\
         Here are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:\n\
         (If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)\n\n\
         to=example_tool_name_1.example_function_name_1\n\n\
         <atem:function_calls>\n\
         <atem:invoke name=\"example_tool_name_1.example_function_name_1\">\n\
         <atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n\
         </atem:invoke>\n\
         </atem:function_calls>\n\n\
         to=example_tool_name_2.example_function_name_2\n\n\
         <atem:function_calls>\n\
         <atem:invoke name=\"example_tool_name_2.example_function_name_2\">\n\
         <atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\n\
         that can span\n\
         \"multiple\" lines\n\
         </atem:parameter>\n\
         <atem:parameter name=\"example_parameter_3\">value_3</atem:parameter>\n\
         </atem:invoke>\n\
         </atem:function_calls>\n\n\
         Tool Use Constraints:\n\
         You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message.",
    );
    out
}

fn render_muse_valid_recipients(tools: &[ToolSpec]) -> String {
    let mut recipients: Vec<String> = vec!["\"self\"".to_owned(), "\"commentary\"".to_owned()];
    let mut out = String::from(
        "Use the appropriate recipient for each message:\n\n\
         - \"self\": private reasoning and tool planning.\n\
         - \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n",
    );
    if let Some(first) = tools.first() {
        let label = format!("[func_name] (e.g., {})", first.name);
        recipients.push(format!("\"{}\"", muse_esc_header(&label)));
        out.push_str("- \"tool\" or \"[tool name]\": the name of the tool to call.\n");
    }
    recipients.push("\"user\"".to_owned());
    out.push_str(
        "- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n\
         # Valid recipients: ",
    );
    out.push_str(&recipients.join(", "));
    out.push('.');
    out
}

fn is_incomplete_muse_header(trimmed: &str) -> bool {
    // Strip partial `<|...` tag tail left when `max_tokens` interrupts a header mid-token.
    let head = trimmed.split("<|").next().unwrap_or(trimmed).trim();
    if head.is_empty() {
        return true;
    }
    // Partial or full role prefix (`assistant`, `tool`) before `to=...` / `<|message|>`.
    if "assistant".starts_with(head) || "tool".starts_with(head) {
        return true;
    }
    let after_role = head
        .strip_prefix("assistant")
        .or_else(|| head.strip_prefix("tool"))
        .map(str::trim_start)
        .unwrap_or(head);
    if after_role.is_empty() || "to=".starts_with(after_role) {
        return true;
    }
    if let Some(recip) = after_role.strip_prefix("to=") {
        return !recip.contains('\n') && !recip.contains(char::is_whitespace);
    }
    false
}

fn extract_muse_recipient(header: &str) -> Option<&str> {
    let pos = header.rfind("to=")?;
    let rest = header[pos + 3..].trim();
    let end = rest
        .find(|c: char| c.is_whitespace() || c == '<')
        .unwrap_or(rest.len());
    let name = &rest[..end];
    if name.is_empty() { None } else { Some(name) }
}

fn parse_atem_tool_calls<F: FnMut() -> String>(
    body: &str,
    tool_string_params: Option<&HashMap<String, HashSet<String>>>,
    mut next_id: F,
) -> Vec<ToolCall> {
    let mut calls = Vec::new();
    let mut rest = body;
    while let Some(inv_start) = rest.find("<atem:invoke") {
        let after_tag = &rest[inv_start + "<atem:invoke".len()..];
        let Some(gt) = after_tag.find('>') else { break };
        let attrs = &after_tag[..gt];
        let after_open = &after_tag[gt + 1..];
        let inv_end = after_open.find("</atem:invoke>").unwrap_or(after_open.len());
        let inner = &after_open[..inv_end];
        rest = if inv_end + "</atem:invoke>".len() <= after_open.len() {
            &after_open[inv_end + "</atem:invoke>".len()..]
        } else {
            ""
        };
        let Some(name_raw) = extract_xml_attr(attrs, "name") else { continue };
        let name = muse_unesc_attr(name_raw).trim().to_owned();
        if name.is_empty() {
            continue;
        }
        let str_set = tool_string_params.and_then(|m| m.get(&name));
        let mut args = serde_json::Map::new();
        let mut p_rest = inner;
        while let Some(ps) = p_rest.find("<atem:parameter") {
            let p_after = &p_rest[ps + "<atem:parameter".len()..];
            let Some(pgt) = p_after.find('>') else { break };
            let p_attrs = &p_after[..pgt];
            let p_body_start = &p_after[pgt + 1..];
            let Some(pe) = p_body_start.find("</atem:parameter>") else { break };
            let raw_val = &p_body_start[..pe];
            p_rest = &p_body_start[pe + "</atem:parameter>".len()..];
            let Some(pname_raw) = extract_xml_attr(p_attrs, "name") else { continue };
            let pname = muse_unesc_attr(pname_raw);
            let is_str_schema = str_set.is_some_and(|s| s.contains(&pname));
            let val = if is_str_schema {
                Value::String(raw_val.to_owned())
            } else {
                let trimmed = raw_val.trim();
                if trimmed.is_empty() {
                    Value::String(raw_val.to_owned())
                } else {
                    match serde_json::from_str::<Value>(trimmed) {
                        Ok(v @ (Value::Null | Value::Bool(_) | Value::Number(_) | Value::Array(_) | Value::Object(_))) => v,
                        _ => Value::String(raw_val.to_owned()),
                    }
                }
            };
            args.insert(pname, val);
        }
        calls.push(ToolCall {
            id: next_id(),
            name,
            arguments_json: serde_json::to_string(&Value::Object(args)).unwrap_or_else(|_| "{}".to_owned()),
        });
    }
    calls
}

fn extract_xml_attr<'a>(attrs: &'a str, key: &str) -> Option<&'a str> {
    for quote in ['"', '\''] {
        let pat = format!("{key}={quote}");
        if let Some(pos) = attrs.find(&pat) {
            let start = pos + pat.len();
            if let Some(end) = attrs[start..].find(quote) {
                return Some(&attrs[start..start + end]);
            }
        }
    }
    None
}

/// Largest suffix of `haystack` (in bytes, on a UTF-8 char boundary) that is a strict prefix of `needle`.
fn suffix_prefix_overlap(haystack: &str, needle: &str) -> usize {
    let max = haystack.len().min(needle.len().saturating_sub(1));
    let mut best = 0;
    for len in 1..=max {
        let start = haystack.len() - len;
        if haystack.is_char_boundary(start)
            && needle.is_char_boundary(len)
            && &haystack[start..] == &needle[..len]
        {
            best = len;
        }
    }
    best
}

// ============================================================================
// Persistent Dedicated GPU Engine Thread (Continuous Batching via Scheduler)
// ============================================================================

enum EngineMsg {
    Submit {
        id: String,
        prompt: Vec<u32>,
        controls: GenerationControls,
        checkpoints: Vec<usize>,
        multimodal: Option<Arc<PromptMultimodal>>,
        max_tokens: usize,
        method: &'static str,
        path: &'static str,
        stream: bool,
        ack: mpsc::SyncSender<Result<CacheLookup, String>>,
        tx: mpsc::Sender<TokenEvent>,
    },
    EncodeImages {
        images: Vec<Vec<u8>>,
        ack: mpsc::SyncSender<Result<Vec<EncodedImage>, String>>,
    },
    /// Drop warm RAM prefix decoders and every persisted SSD prefix state.
    ClearCache {
        ack: mpsc::SyncSender<(usize, usize, u64)>,
    },
    Cancel {
        id: String,
    },
    Shutdown,
}

#[derive(Clone)]
struct InFlightTrack {
    id: String,
    method: &'static str,
    path: &'static str,
    stream: bool,
    prompt_tokens: usize,
    cached_tokens: usize,
    disk_tokens: usize,
    output_tokens: usize,
    started: Instant,
    first_token_at: Option<Instant>,
}

impl InFlightTrack {
    /// `(elapsed_ms, ttft_ms, tok_s)` for this request as of `now`.
    fn live_rate(&self, now: Instant) -> (f64, Option<f64>, f64) {
        let elapsed_ms = now.duration_since(self.started).as_secs_f64() * 1000.0;
        let ttft_ms = self
            .first_token_at
            .map(|t| t.duration_since(self.started).as_secs_f64() * 1000.0);
        let tok_s = ui::compute_tok_s(self.output_tokens, elapsed_ms, ttft_ms);
        (elapsed_ms, ttft_ms, tok_s)
    }
}

#[derive(Clone, Default)]
struct LiveStats {
    prefix: PrefixCacheStats,
    draft: DraftStats,
    expert_resident_bytes: usize,
    expert_hits: usize,
    expert_misses: usize,
    shared_cache_bytes: usize,
    memory: crate::MemoryStats,
    active_requests: usize,
    total_requests: u64,
    /// Prompt tokens of every finished request (`recent` only keeps the last 32).
    prompt_tokens_total: u64,
    /// Time to first token of the latest request that produced one; kept while idle.
    last_ttft_ms: Option<f64>,
    in_flight: Vec<InFlightTrack>,
    recent: VecDeque<CompletedReqView>,
}

/// Thread-safe handle for polling live cyberpunk dashboard telemetry while `Server::run()` executes.
#[derive(Clone)]
pub struct ServerTelemetry {
    stats: Arc<Mutex<LiveStats>>,
    total_tokens_generated: Arc<AtomicU64>,
    kv_store: Option<Arc<crate::kv_store::KvStore>>,
}

impl ServerTelemetry {
    pub fn dashboard_sample(&self) -> DashboardSample {
        let now = Instant::now();
        let st = self.stats.lock().map(|g| g.clone()).unwrap_or_default();
        let disk = self.kv_store.as_ref().map(|k| k.stats()).or(st.prefix.disk);
        let in_flight = st
            .in_flight
            .iter()
            .map(|r| {
                let (elapsed_ms, ttft_ms, live_tok_s) = r.live_rate(now);
                LiveReqView {
                    method: r.method.to_owned(),
                    path: r.path.to_owned(),
                    stream: r.stream,
                    prompt_tokens: r.prompt_tokens,
                    cached_tokens: r.cached_tokens,
                    disk_tokens: r.disk_tokens,
                    output_tokens: r.output_tokens,
                    elapsed_ms,
                    ttft_ms,
                    live_tok_s,
                }
            })
            .collect();
        DashboardSample {
            active_requests: st.active_requests,
            total_requests: st.total_requests,
            total_tokens_generated: self.total_tokens_generated.load(Ordering::Relaxed),
            prefix_capacity: st.prefix.capacity,
            prefix_entries: st.prefix.entries,
            prefix_hits: st.prefix.hits,
            prefix_misses: st.prefix.misses,
            prefix_cached_tokens: st.prefix.cached_tokens_read,
            disk_enabled: disk.is_some(),
            disk_entries: disk.map_or(0, |d| d.entries),
            disk_bytes: disk.map_or(0, |d| d.bytes),
            disk_cap_bytes: disk.map_or(0, |d| d.cap_bytes),
            disk_hits: disk.map_or(0, |d| d.hits),
            disk_misses: disk.map_or(0, |d| d.misses),
            disk_tokens_restored: disk.map_or(0, |d| d.tokens_restored),
            draft_verified: st.draft.verified,
            draft_accepted: st.draft.accepted,
            draft_replayed: st.draft.replayed,
            expert_resident_bytes: st.expert_resident_bytes,
            expert_hits: st.expert_hits,
            expert_misses: st.expert_misses,
            shared_cache_bytes: st.shared_cache_bytes,
            phys_footprint_bytes: st.memory.phys_footprint_bytes,
            phys_footprint_peak_bytes: st.memory.phys_footprint_peak_bytes,
            metal_allocated_bytes: st.memory.metal_allocated_bytes,
            in_flight,
            recent: st.recent.into_iter().collect(),
        }
    }
}

#[derive(Debug)]
struct TokenEvent {
    token: Option<u32>,
    finished: bool,
    error: Option<String>,
}

struct EngineQueue {
    lock: Mutex<(Vec<EngineMsg>, bool)>,
    cv: Condvar,
    stop: Arc<AtomicBool>,
}

impl EngineQueue {
    fn new() -> Self {
        Self {
            lock: Mutex::new((Vec::new(), false)),
            cv: Condvar::new(),
            stop: Arc::new(AtomicBool::new(false)),
        }
    }

    fn bind_engine(self: &Arc<Self>) -> QueueCloseGuard {
        crate::bind_engine_stop(Arc::clone(&self.stop));
        QueueCloseGuard(Arc::clone(self))
    }

    fn shutdown(&self) {
        // Interrupt an active tick as well as waking an idle worker.
        self.stop.store(true, Ordering::Relaxed);
        self.push(EngineMsg::Shutdown);
    }

    fn close(&self) {
        let mut guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        guard.1 = true;
        for msg in guard.0.drain(..) {
            match msg {
                EngineMsg::Submit { ack, .. } => {
                    let _ = ack.send(Err("inference engine stopped".to_owned()));
                }
                EngineMsg::EncodeImages { ack, .. } => {
                    let _ = ack.send(Err("inference engine stopped".to_owned()));
                }
                EngineMsg::ClearCache { ack } => {
                    let _ = ack.send((0, 0, 0));
                }
                EngineMsg::Cancel { .. } | EngineMsg::Shutdown => {}
            }
        }
        self.cv.notify_all();
    }

    fn push(&self, msg: EngineMsg) {
        let mut guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        if guard.1 {
            match msg {
                EngineMsg::Submit { ack, .. } => {
                    let _ = ack.send(Err("inference engine stopped".to_owned()));
                }
                EngineMsg::EncodeImages { ack, .. } => {
                    let _ = ack.send(Err("inference engine stopped".to_owned()));
                }
                EngineMsg::ClearCache { ack } => {
                    let _ = ack.send((0, 0, 0));
                }
                EngineMsg::Cancel { .. } | EngineMsg::Shutdown => {}
            }
            return;
        }
        guard.0.push(msg);
        self.cv.notify_one();
    }

    fn drain_nonblocking(&self) -> Vec<EngineMsg> {
        let mut guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        std::mem::take(&mut guard.0)
    }

    fn wait_and_drain(&self) -> Vec<EngineMsg> {
        let mut guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        while guard.0.is_empty() && !guard.1 {
            guard = self.cv.wait(guard).unwrap_or_else(|e| e.into_inner());
        }
        std::mem::take(&mut guard.0)
    }
}

struct QueueCloseGuard(Arc<EngineQueue>);
impl Drop for QueueCloseGuard {
    fn drop(&mut self) {
        self.0.close();
    }
}

struct SharedState {
    config: ServerConfig,
    harness: Arc<dyn Harness>,
    tokenizer: ChatTokenizer,
    queue: Arc<EngineQueue>,
    stats: Arc<Mutex<LiveStats>>,
    total_tokens_generated: Arc<AtomicU64>,
    next_req_id: AtomicU64,
    created_unix: u64,
    draft_active: bool,
    spec_format: Option<String>,
    max_model_len: usize,
    vision_config: Option<VisionConfig>,
    lora_meta: Option<(usize, usize, usize)>,
    /// Resolved SSD prefix-cache root when the disk tier is enabled.
    disk_dir: Option<PathBuf>,
    /// Live handle to the persistent SSD store (for non-stale `/health` & HUD telemetry).
    kv_store: Option<Arc<crate::kv_store::KvStore>>,
    /// Sampling used for fields a request leaves out (from `generation_config.json`).
    sampling_defaults: SamplingParams,
    /// Active single-sequence prefill cancel signal (`(req_id, cancelled)`), allowing immediate
    /// mid-prefill abort when the remote TCP client disconnects.
    active_single_prefill: Arc<Mutex<Option<(String, Arc<AtomicBool>)>>>,
    /// True iff the listening socket is bound strictly to a loopback address (`127.0.0.1` / `::1`).
    bound_loopback: bool,
}

impl SharedState {
    fn next_id(&self) -> u64 {
        self.next_req_id.fetch_add(1, Ordering::Relaxed) + 1
    }

    fn allow_local_images(&self) -> bool {
        let h = self.config.host.trim().trim_matches(['[', ']']);
        matches!(h, "127.0.0.1" | "::1" | "localhost")
    }

    fn encode_images(&self, images: Vec<Vec<u8>>) -> Result<Vec<EncodedImage>, String> {
        if images.is_empty() {
            return Ok(Vec::new());
        }
        let (ack_tx, ack_rx) = mpsc::sync_channel(1);
        self.queue.push(EngineMsg::EncodeImages {
            images,
            ack: ack_tx,
        });
        ack_rx
            .recv()
            .map_err(|_| "inference engine stopped".to_owned())?
    }

    /// Token selection for a request: its sampling fields and declared tool names.
    fn generation_controls(
        &self,
        body: &Value,
        tools: &[ToolSpec],
        opts: &RenderOptions,
        starts_in_reasoning: bool,
    ) -> Result<GenerationControls, String> {
        let restrict = !tools.is_empty() && opts.tool_choice != ToolChoice::None;
        Ok(GenerationControls {
            sampling: SamplingParams::from_request(body, &self.sampling_defaults)?,
            tool_names: if restrict { self.tokenizer.tool_name_grammar(tools) } else { None },
            starts_in_reasoning,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn submit(
        &self,
        peer: &TcpStream,
        id: String,
        method: &'static str,
        path: &'static str,
        stream: bool,
        prompt: Vec<u32>,
        checkpoints: Vec<usize>,
        multimodal: Option<Arc<PromptMultimodal>>,
        max_tokens: usize,
        controls: GenerationControls,
    ) -> Result<(CacheLookup, mpsc::Receiver<TokenEvent>), String> {
        let (ack_tx, ack_rx) = mpsc::sync_channel(1);
        let (tx, rx) = mpsc::channel();
        self.queue.push(EngineMsg::Submit {
            id: id.clone(),
            prompt,
            controls,
            checkpoints,
            multimodal,
            max_tokens,
            method,
            path,
            stream,
            ack: ack_tx,
            tx,
        });
        loop {
            match ack_rx.recv_timeout(PEER_POLL_INTERVAL) {
                Ok(res) => {
                    let lookup = res?;
                    return Ok((lookup, rx));
                }
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    return Err("inference engine stopped".to_owned());
                }
                Err(mpsc::RecvTimeoutError::Timeout) => {
                    if is_peer_disconnected(peer) {
                        self.cancel(id);
                        return Err("client disconnected".to_owned());
                    }
                }
            }
        }
    }

    fn cancel(&self, id: String) {
        if let Ok(active) = self.active_single_prefill.lock() {
            if let Some((active_id, flag)) = active.as_ref() {
                if active_id == &id {
                    flag.store(true, Ordering::Relaxed);
                }
            }
        }
        if let Ok(mut st) = self.stats.lock() {
            st.in_flight.retain(|r| r.id != id);
        }
        self.queue.push(EngineMsg::Cancel { id });
    }

    fn clear_cache(&self) -> Result<(usize, usize, u64), String> {
        let (ack_tx, ack_rx) = mpsc::sync_channel(1);
        self.queue.push(EngineMsg::ClearCache { ack: ack_tx });
        ack_rx
            .recv()
            .map_err(|_| "inference engine stopped".to_owned())
    }

    fn finish_request(&self, id: &str, disk_tokens: usize, r: RequestLog<'_>) {
        let tok_s = ui::compute_tok_s(r.output_tokens, r.elapsed_ms, r.ttft_ms);
        if let Ok(mut st) = self.stats.lock() {
            // A short request can finish here before the engine thread stamps `first_token_at`.
            let unstamped = st
                .in_flight
                .iter()
                .any(|f| f.id == id && f.first_token_at.is_none());
            if unstamped && r.ttft_ms.is_some() {
                st.last_ttft_ms = r.ttft_ms;
            }
            st.prompt_tokens_total = st.prompt_tokens_total.saturating_add(r.prompt_tokens as u64);
            st.in_flight.retain(|f| f.id != id);
            if st.recent.len() >= 32 {
                st.recent.pop_front();
            }
            st.recent.push_back(CompletedReqView {
                clock: ui::clock_hms(),
                method: r.method.to_owned(),
                path: r.path.to_owned(),
                status: r.status,
                stream: r.stream,
                prompt_tokens: r.prompt_tokens,
                cached_tokens: r.cached_tokens,
                disk_tokens,
                miss_lcp: r.miss_lcp,
                miss_cached_len: r.miss_cached_len,
                output_tokens: r.output_tokens,
                elapsed_ms: r.elapsed_ms,
                ttft_ms: r.ttft_ms,
                tok_s,
                used_thinking: r.used_thinking,
                used_tools: r.used_tools,
            });
        }
        if self.config.log_requests {
            log_server_request_with_disk(&r, disk_tokens);
        }
    }
}

/// Running local HTTP/1.1 OpenAI + Anthropic inference server.
pub struct Server {
    listener: TcpListener,
    addr: SocketAddr,
    shared: Arc<SharedState>,
    shutdown: Arc<AtomicBool>,
    engine_thread: Option<JoinHandle<()>>,
}

impl Server {
    /// Load checkpoint, optional DFlash2 draft model, and tokenizer, start the dedicated
    /// GPU scheduler thread, and bind the TCP listener.
    ///
    /// # Safety
    /// Checkpoint and draft checkpoint files must remain immutable for the lifetime of the server.
    pub unsafe fn start(config: ServerConfig) -> Result<Self, String> {
        crate::clear_interrupt();
        let harness = resolve_harness(&config.harness)?;
        let bind_host = if config.host.contains(':') && !config.host.starts_with('[') {
            format!("[{}]", config.host)
        } else {
            config.host.clone()
        };
        let bind_addr = format!("{bind_host}:{}", config.port);
        let listener = TcpListener::bind(&bind_addr)
            .map_err(|e| format!("failed to bind {bind_addr}: {e}"))?;
        let addr = listener
            .local_addr()
            .map_err(|e| format!("failed to inspect local address: {e}"))?;
        listener
            .set_nonblocking(true)
            .map_err(|e| format!("failed to configure listener: {e}"))?;

        type InitBundle = (
            ChatTokenizer,
            bool,
            Option<String>,
            usize,
            Option<VisionConfig>,
            Option<(usize, usize, usize)>,
            usize,
            usize,
            Option<PathBuf>,
            Option<Arc<crate::kv_store::KvStore>>,
            SamplingParams,
        );
        let (init_tx, init_rx) = mpsc::sync_channel::<Result<InitBundle, String>>(1);
        let shared_queue = Arc::new(EngineQueue::new());
        let shared_stats = Arc::new(Mutex::new(LiveStats::default()));
        let shared_tokens = Arc::new(AtomicU64::new(0));
        let shared_prefill_cancel: Arc<Mutex<Option<(String, Arc<AtomicBool>)>>> =
            Arc::new(Mutex::new(None));
        let q_thread = Arc::clone(&shared_queue);
        let stats_thread = Arc::clone(&shared_stats);
        let tokens_thread = Arc::clone(&shared_tokens);
        let prefill_cancel_thread = Arc::clone(&shared_prefill_cancel);
        let mut cfg_for_thread = config.clone();

        let engine_thread = thread::Builder::new()
            .name("inferrax-engine".into())
            .spawn(move || {
                let _close_guard = q_thread.bind_engine();
                // SAFETY: caller upholds checkpoint immutability contract.
                let init = (|| -> Result<(Checkpoint, Option<DFlash2>, ChatTokenizer), String> {
                    let mut model = unsafe { Checkpoint::open(&cfg_for_thread.model_dir) }?;
                    model.set_target_quant(cfg_for_thread.target_quant);
                    model.set_act_quant(cfg_for_thread.act_quant);
                    let model_type = model
                        .text()
                        .get("model_type")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_owned();
                    let (rec_shared, rec_expert) = recommended_cache_budgets(&model);
                    let shared_budget = if !cfg_for_thread.shared_cache_explicit
                        && cfg_for_thread.shared_cache_bytes == (2048 << 20)
                    {
                        rec_shared
                    } else {
                        cfg_for_thread.shared_cache_bytes
                    };
                    let expert_budget = if cfg_for_thread.expert_cache_bytes == default_expert_cache_bytes() {
                        rec_expert
                    } else {
                        cfg_for_thread.expert_cache_bytes
                    };
                    model.set_shared_cache_bytes(shared_budget);
                    model.set_expert_cache_bytes(expert_budget)?;
                    cfg_for_thread.shared_cache_bytes = shared_budget;
                    cfg_for_thread.expert_cache_bytes = expert_budget;
                    if model_type == "mistral_large5" || model_type.starts_with("deepseek_") {
                        model.preflight_expert_slab()?;
                    }
                    model.set_kv_cache(cfg_for_thread.kv_cache);
                    if let Some(ldir) = &cfg_for_thread.lora_dir {
                        // SAFETY: caller upholds immutability contract on checkpoint and adapter directories.
                        unsafe { model.load_lora(ldir) }?;
                    }
                    let eos_ids = model.eos_ids().to_vec();
                    let chat_tok =
                        ChatTokenizer::load(&cfg_for_thread.model_dir, &model_type, eos_ids)?;
                    let draft = if let Some(dpath) = &cfg_for_thread.draft_dir {
                        if model.is_inkling2_mtp_target() && !Checkpoint::is_dflash2_dir(dpath) {
                            let fmt = if cfg_for_thread.draft_format_explicit {
                                cfg_for_thread.draft_format
                            } else {
                                QuantFormat::MxFp8
                            };
                            model.set_mtp_path(dpath, fmt)?;
                            None
                        } else {
                            let fmt = if cfg_for_thread.draft_format_explicit {
                                cfg_for_thread.draft_format
                            } else if DFlash2::is_native_affine4_dir(dpath) {
                                QuantFormat::Int4Affine
                            } else {
                                default_dflash2_format(&model)
                            };
                            cfg_for_thread.draft_format = fmt;
                            let mut d = unsafe {
                                DFlash2::open_with_format(dpath, &model, fmt)
                            }?;
                            d.set_use_selector(true);
                            match cfg_for_thread.draft_clip {
                                None => d.set_throughput_sizing(true, 0),
                                Some(c) => d.set_adaptive_clip(c, 0),
                            }
                            Some(d)
                        }
                    } else {
                        None
                    };
                    Ok((model, draft, chat_tok))
                })();

                let (model, draft, chat_tok) = match init {
                    Ok(v) => v,
                    Err(e) => {
                        let _ = init_tx.send(Err(e));
                        return;
                    }
                };

                let effective_max_model_len = match cfg_for_thread.max_model_len {
                    Some(n) => Some(n),
                    None => {
                        let mtype = model.text().get("model_type").and_then(Value::as_str).unwrap_or("");
                        if mtype == "qwen4_moe_text"
                            || mtype == "mistral_large5"
                            || mtype.starts_with("deepseek_")
                        {
                            let model_max = model
                                .text()
                                .get("max_position_embeddings")
                                .and_then(Value::as_u64)
                                .unwrap_or(32768) as usize;
                            Some(32768.min(model_max))
                        } else {
                            None
                        }
                    }
                };

                let mut builtin_mtp_depth = 0usize;
                let sched_res = match &draft {
                    Some(df) => {
                        let draft_limit = df.max_tree_drafts();
                        let max_d = if cfg_for_thread.lookahead > 0 {
                            cfg_for_thread.lookahead.min(draft_limit)
                        } else {
                            default_dflash2_lookahead(&model, df)
                        };
                        Scheduler::with_options(
                            &model,
                            Some(df),
                            SchedulerOptions {
                                max_sequences: cfg_for_thread.max_sequences,
                                token_budget: cfg_for_thread.token_budget,
                                lookahead: max_d,
                                max_model_len: effective_max_model_len,
                                prefix_cache_entries: cfg_for_thread.prefix_cache_entries,
                            },
                        )
                    }
                    None => {
                        let mut effective_lookahead = if cfg_for_thread.lookahead_explicit {
                            cfg_for_thread.lookahead
                        } else if cfg_for_thread.lookahead > 0 {
                            cfg_for_thread.lookahead
                        } else {
                            model.default_mtp_lookahead()
                        };
                        let opts = |la| SchedulerOptions {
                            max_sequences: cfg_for_thread.max_sequences,
                            token_budget: cfg_for_thread.token_budget,
                            lookahead: la,
                            max_model_len: effective_max_model_len,
                            prefix_cache_entries: cfg_for_thread.prefix_cache_entries,
                        };
                        let mut s = match Scheduler::with_options(&model, None, opts(effective_lookahead)) {
                            Err(error) if cfg_for_thread.lookahead == 0 && effective_lookahead > 0 && error.contains("lookahead requires resident") => {
                                eprintln!("warning: speculative decoding unavailable for this checkpoint ({error}); continuing without it");
                                effective_lookahead = 0;
                                Scheduler::with_options(&model, None, opts(0))
                            }
                            other => other,
                        };
                        if effective_lookahead > 0 && model.has_builtin_mtp() {
                            builtin_mtp_depth = effective_lookahead;
                        }
                        if let Ok(ref mut sched) = s {
                            if effective_lookahead > 0 && builtin_mtp_depth == 0 {
                                sched.set_draft_tokenizer(&chat_tok.tokenizer);
                            }
                        }
                        s
                    }
                };

                let mut vision_encoder = VisionConfig::from_checkpoint(&model).map(VisionEncoder::new);
                let vision_cfg_public = vision_encoder.as_ref().map(|v| v.config().clone());
                let mut sched = match sched_res {
                    Ok(mut s) => {
                        s.add_stop_ids(&chat_tok.extra_eos_ids());
                        let mut resolved_disk_dir: Option<PathBuf> = None;
                        let mut opened_kv_store: Option<Arc<crate::kv_store::KvStore>> = None;
                        if cfg_for_thread.prefix_cache_disk_bytes > 0 {
                            let explicit_dir = cfg_for_thread.prefix_cache_dir.is_some();
                            let dir = cfg_for_thread
                                .prefix_cache_dir
                                .clone()
                                .unwrap_or_else(crate::kv_store::default_cache_dir);
                            let mut kv_cfg = crate::kv_store::KvStoreConfig::new(
                                dir.clone(),
                                cfg_for_thread.prefix_cache_disk_bytes,
                            );
                            kv_cfg.label = cfg_for_thread.model_name.clone();
                            if let Some(key_path) = &cfg_for_thread.prefix_cache_key_file {
                                match crate::kv_store::load_encryption_key_file(key_path) {
                                    Ok(key) => kv_cfg.encryption_key = Some(key),
                                    Err(err) => {
                                        let _ = init_tx.send(Err(format!("failed to load prefix-cache key: {err}")));
                                        return;
                                    }
                                }
                            }
                            s.set_disk_min_tokens(cfg_for_thread.prefix_cache_min_tokens);
                            match s.open_disk_cache(kv_cfg) {
                                Ok(store) => {
                                    resolved_disk_dir = Some(dir);
                                    opened_kv_store = Some(store);
                                }
                                Err(err) if explicit_dir => {
                                    let _ = init_tx.send(Err(format!("failed to open SSD prefix cache: {err}")));
                                    return;
                                }
                                Err(err) => {
                                    eprintln!("warning: disabling SSD prefix cache ({err})");
                                }
                            }
                        }
                        let has_draft = draft.is_some() || builtin_mtp_depth > 0;
                        let spec_format = if draft.is_some() {
                            Some(cfg_for_thread.draft_format.name().to_owned())
                        } else if builtin_mtp_depth > 0 {
                            if model.has_inkling2_mtp() {
                                Some(format!(
                                    "mtp-dspark {} (depth={builtin_mtp_depth})",
                                    model.dspark_format().name()
                                ))
                            } else {
                                Some(format!("mtp (depth={builtin_mtp_depth})"))
                            }
                        } else {
                            None
                        };
                        let resolved_max_len = s.max_model_len();
                        if let Ok(mut st) = stats_thread.lock() {
                            st.prefix = s.prefix_cache_stats();
                            st.shared_cache_bytes = model.shared_cache_bytes();
                            st.memory = model.memory_stats();
                        }
                        let lora_meta = model
                            .lora()
                            .map(|l| (l.default_rank(), l.dense_count(), l.moe_count()));
                        let _ = init_tx.send(Ok((
                            chat_tok,
                            has_draft,
                            spec_format,
                            resolved_max_len,
                            vision_cfg_public,
                            lora_meta,
                            cfg_for_thread.shared_cache_bytes,
                            cfg_for_thread.expert_cache_bytes,
                            resolved_disk_dir,
                            opened_kv_store,
                            model.sampling_defaults(),
                        )));
                        s
                    }
                    Err(e) => {
                        let _ = init_tx.send(Err(e));
                        return;
                    }
                };

                struct PendingAck {
                    ack: mpsc::SyncSender<Result<CacheLookup, String>>,
                    method: &'static str,
                    path: &'static str,
                    stream: bool,
                    prompt_tokens: usize,
                    started: Instant,
                }
                let mut clients: HashMap<String, mpsc::Sender<TokenEvent>> = HashMap::new();
                let mut pending_acks: HashMap<String, PendingAck> = HashMap::new();
                let mut total_requests: u64 = 0;
                let mut last_mem_sync = Instant::now();
                let mut sync_stats = |sched: &Scheduler<'_>, model: &Checkpoint, active: usize, total: u64, force_mem: bool| {
                    if let Ok(mut st) = stats_thread.lock() {
                        st.prefix = sched.prefix_cache_stats();
                        st.draft = sched.draft_stats();
                        if let Some(es) = model.expert_stats() {
                            st.expert_resident_bytes = es.resident_bytes;
                            st.expert_hits = es.hits;
                            st.expert_misses = es.misses;
                        }
                        st.shared_cache_bytes = model.shared_cache_bytes();
                        if force_mem || last_mem_sync.elapsed() >= Duration::from_millis(250) {
                            st.memory = model.memory_stats();
                            last_mem_sync = Instant::now();
                        }
                        st.active_requests = active;
                        st.total_requests = total;
                    }
                };
                let flush_deferred_acks = |sched: &mut Scheduler<'_>,
                                               clients: &mut HashMap<String, mpsc::Sender<TokenEvent>>,
                                               pending_acks: &mut HashMap<String, PendingAck>,
                                               total_requests: &mut u64| {
                    for (id, res) in sched.take_deferred_results() {
                        if let Some(pa) = pending_acks.remove(&id) {
                            match res {
                                Ok(lookup) => {
                                    *total_requests += 1;
                                    if let Ok(mut st) = stats_thread.lock() {
                                        st.in_flight.push(InFlightTrack {
                                            id,
                                            method: pa.method,
                                            path: pa.path,
                                            stream: pa.stream,
                                            prompt_tokens: pa.prompt_tokens,
                                            cached_tokens: lookup.cached_tokens,
                                            disk_tokens: lookup.disk_tokens,
                                            output_tokens: 0,
                                            started: pa.started,
                                            first_token_at: None,
                                        });
                                    }
                                    let _ = pa.ack.send(Ok(lookup));
                                }
                                Err(e) => {
                                    clients.remove(&id);
                                    let _ = pa.ack.send(Err(e));
                                }
                            }
                        }
                    }
                };
                let mut prewarm_planes = model.prewarmable_expert_planes();
                let mut prewarm_cursor = (0usize, 0usize);
                let mut file_cache_released = false;
                loop {
                    let cmds = if sched.is_empty() && prewarm_planes.is_empty() {
                        // Idle once after startup/prewarm: packed weights live in Metal
                        // buffers; drop clean mmap file-cache pages once so they don't sit
                        // in Cached Files without re-evicting hot mmap tables between turns.
                        if !file_cache_released {
                            model.release_file_cache();
                            if let Some(d) = draft.as_ref() {
                                d.release_file_cache();
                            }
                            file_cache_released = true;
                        }
                        q_thread.wait_and_drain()
                    } else {
                        q_thread.drain_nonblocking()
                    };
                    let mut stop = false;
                    let mut stats_dirty = false;
                    for cmd in cmds {
                        match cmd {
                            EngineMsg::Shutdown => {
                                stop = true;
                            }
                            EngineMsg::Submit {
                                id,
                                prompt,
                                controls,
                                checkpoints,
                                multimodal,
                                max_tokens,
                                method,
                                path,
                                stream,
                                ack,
                                tx,
                            } => {
                                let prompt_tokens = prompt.len();
                                match sched.submit_with_controls(&id, prompt, max_tokens, &checkpoints, multimodal, controls) {
                                    Ok(lookup) => {
                                        if sched.is_deferred(&id) {
                                            clients.insert(id.clone(), tx);
                                            pending_acks.insert(
                                                id,
                                                PendingAck {
                                                    ack,
                                                    method,
                                                    path,
                                                    stream,
                                                    prompt_tokens,
                                                    started: Instant::now(),
                                                },
                                            );
                                        } else {
                                            total_requests += 1;
                                            if let Ok(mut st) = stats_thread.lock() {
                                                st.in_flight.push(InFlightTrack {
                                                    id: id.clone(),
                                                    method,
                                                    path,
                                                    stream,
                                                    prompt_tokens,
                                                    cached_tokens: lookup.cached_tokens,
                                                    disk_tokens: lookup.disk_tokens,
                                                    output_tokens: 0,
                                                    started: Instant::now(),
                                                    first_token_at: None,
                                                });
                                            }
                                            clients.insert(id, tx);
                                            let _ = ack.send(Ok(lookup));
                                        }
                                        stats_dirty = true;
                                    }
                                    Err(e) => {
                                        let _ = ack.send(Err(e));
                                    }
                                }
                            }
                            EngineMsg::EncodeImages { images, ack } => {
                                let res = match vision_encoder.as_mut() {
                                    Some(ve) => images
                                        .iter()
                                        .map(|raw| ve.encode_bytes(&model, raw))
                                        .collect::<Result<Vec<_>, _>>(),
                                    None => Err("loaded checkpoint does not have a vision encoder".into()),
                                };
                                let _ = ack.send(res);
                            }
                            EngineMsg::Cancel { id } => {
                                clients.remove(&id);
                                if let Some(pa) = pending_acks.remove(&id) {
                                    let _ = pa.ack.send(Err("cancelled".into()));
                                }
                                let _ = sched.cancel(&id);
                                flush_deferred_acks(&mut sched, &mut clients, &mut pending_acks, &mut total_requests);
                                stats_dirty = true;
                            }
                            EngineMsg::ClearCache { ack } => {
                                let ram = sched.prefix_cache_stats().entries;
                                sched.clear_prefix_cache();
                                let (files, bytes) = sched.clear_disk_cache();
                                sync_stats(&sched, &model, clients.len(), total_requests, true);
                                let _ = ack.send((ram, files, bytes));
                            }
                        }
                    }
                    if stop {
                        // Graceful drain: finish queued SSD snapshot writes before exit.
                        sched.flush_disk_cache();
                        for (_, pa) in pending_acks.drain() {
                            let _ = pa.ack.send(Err("inference engine stopped".into()));
                        }
                        break;
                    }
                    if stats_dirty {
                        sync_stats(&sched, &model, clients.len(), total_requests, true);
                    }
                    if sched.is_empty() {
                        if !prewarm_planes.is_empty() {
                            if !model.prewarm_expert_step(&prewarm_planes, &mut prewarm_cursor, 32) {
                                prewarm_planes.clear();
                                sync_stats(&sched, &model, clients.len(), total_requests, true);
                            }
                        }
                        continue;
                    }
                    let tick_res = if let Some(single_id) = sched.single_prefilling_id() {
                        let flag = Arc::new(AtomicBool::new(false));
                        if let Ok(mut slot) = prefill_cancel_thread.lock() {
                            *slot = Some((single_id, Arc::clone(&flag)));
                        }
                        let _cancel_guard = crate::enter_prefill_cancel(&flag);
                        let res = sched.tick();
                        if let Ok(mut slot) = prefill_cancel_thread.lock() {
                            *slot = None;
                        }
                        res
                    } else {
                        sched.tick()
                    };
                    match tick_res {
                        Ok(events) => {
                            flush_deferred_acks(&mut sched, &mut clients, &mut pending_acks, &mut total_requests);
                            let mut disconnected = Vec::new();
                            let mut tok_bumps: Vec<(String, usize)> = Vec::new();
                            let mut finished_ids: Vec<String> = Vec::new();
                            let mut batch_tokens: u64 = 0;
                            for ev in events {
                                let remove = ev.finished;
                                if ev.token.is_some() {
                                    batch_tokens += 1;
                                    if let Some(last) = tok_bumps.last_mut().filter(|(id, _)| *id == ev.id) {
                                        last.1 += 1;
                                    } else {
                                        tok_bumps.push((ev.id.clone(), 1));
                                    }
                                }
                                if let Some(tx) = clients.get(&ev.id) {
                                    if tx
                                        .send(TokenEvent {
                                            token: ev.token,
                                            finished: ev.finished,
                                            error: ev.error,
                                        })
                                        .is_err()
                                        && !remove
                                    {
                                        disconnected.push(ev.id.clone());
                                    }
                                }
                                if remove {
                                    clients.remove(&ev.id);
                                    finished_ids.push(ev.id);
                                }
                            }
                            if batch_tokens > 0 {
                                tokens_thread.fetch_add(batch_tokens, Ordering::Relaxed);
                            }
                            for id in disconnected {
                                clients.remove(&id);
                                finished_ids.push(id.clone());
                                let _ = sched.cancel(&id);
                            }
                            flush_deferred_acks(&mut sched, &mut clients, &mut pending_acks, &mut total_requests);
                            if !tok_bumps.is_empty() || !finished_ids.is_empty() {
                                if let Ok(mut st) = stats_thread.lock() {
                                    let now = Instant::now();
                                    let mut new_ttft_ms = None;
                                    for (id, n) in &tok_bumps {
                                        if let Some(f) = st.in_flight.iter_mut().find(|r| &r.id == id) {
                                            if f.first_token_at.is_none() {
                                                f.first_token_at = Some(now);
                                                new_ttft_ms = Some(
                                                    now.duration_since(f.started).as_secs_f64() * 1000.0,
                                                );
                                            }
                                            f.output_tokens += *n;
                                        }
                                    }
                                    if new_ttft_ms.is_some() {
                                        st.last_ttft_ms = new_ttft_ms;
                                    }
                                    if !finished_ids.is_empty() {
                                        st.in_flight.retain(|r| !finished_ids.iter().any(|fid| fid == &r.id));
                                    }
                                }
                            }
                            sync_stats(&sched, &model, clients.len(), total_requests, !finished_ids.is_empty());
                        }
                        Err(fatal) => {
                            for (_, pa) in pending_acks.drain() {
                                let _ = pa.ack.send(Err(fatal.clone()));
                            }
                            for (_, tx) in clients.drain() {
                                let _ = tx.send(TokenEvent {
                                    token: None,
                                    finished: true,
                                    error: Some(fatal.clone()),
                                });
                            }
                            if let Ok(mut st) = stats_thread.lock() {
                                st.active_requests = 0;
                                st.in_flight.clear();
                            }
                            q_thread.close();
                            if !crate::interrupted() {
                                eprintln!("inferrax-engine: fatal scheduler error: {fatal}");
                            }
                            break;
                        }
                    }
                }
            })
            .map_err(|e| format!("failed to spawn engine thread: {e}"))?;

        let (
            tokenizer,
            draft_active,
            spec_format,
            max_model_len,
            vision_config,
            lora_meta,
            resolved_shared_budget,
            resolved_expert_budget,
            disk_dir,
            kv_store,
            sampling_defaults,
        ) = init_rx
            .recv()
            .map_err(|_| "engine thread exited during startup".to_owned())??;

        let mut config = config;
        config.shared_cache_bytes = resolved_shared_budget;
        config.expert_cache_bytes = resolved_expert_budget;

        let created_unix = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);

        let shared = Arc::new(SharedState {
            config,
            harness,
            tokenizer,
            queue: shared_queue,
            stats: shared_stats,
            total_tokens_generated: shared_tokens,
            next_req_id: AtomicU64::new(0),
            created_unix,
            draft_active,
            spec_format,
            max_model_len,
            vision_config,
            lora_meta,
            disk_dir,
            kv_store,
            sampling_defaults,
            active_single_prefill: shared_prefill_cancel,
            bound_loopback: addr.ip().is_loopback(),
        });

        Ok(Self {
            listener,
            addr,
            shared,
            shutdown: Arc::new(AtomicBool::new(false)),
            engine_thread: Some(engine_thread),
        })
    }

    pub fn local_addr(&self) -> SocketAddr {
        self.addr
    }

    pub fn shutdown_handle(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.shutdown)
    }

    pub fn draft_active(&self) -> bool {
        self.shared.draft_active
    }

    pub fn spec_format(&self) -> Option<&str> {
        self.shared.spec_format.as_deref()
    }

    pub fn max_model_len(&self) -> usize {
        self.shared.max_model_len
    }

    pub fn concurrency(&self) -> usize {
        self.shared.config.max_sequences
    }

    pub fn lora_meta(&self) -> Option<(usize, usize, usize)> {
        self.shared.lora_meta
    }

    pub fn expert_cache_bytes(&self) -> usize {
        self.shared.config.expert_cache_bytes
    }

    pub fn disk_cache_dir(&self) -> Option<&Path> {
        self.shared.disk_dir.as_deref()
    }

    /// Cloneable live telemetry handle for polling charts/HUD while `run()` blocks.
    pub fn telemetry(&self) -> ServerTelemetry {
        ServerTelemetry {
            stats: Arc::clone(&self.shared.stats),
            total_tokens_generated: Arc::clone(&self.shared.total_tokens_generated),
            kv_store: self.shared.kv_store.clone(),
        }
    }

    pub fn stats(&self) -> ServerStats {
        let mut st = self.shared.stats.lock().map(|g| g.clone()).unwrap_or_default();
        if let Some(kv) = &self.shared.kv_store {
            st.prefix.disk = Some(kv.stats());
        }
        ServerStats {
            prefix: st.prefix,
            draft: st.draft,
            expert_resident_bytes: st.expert_resident_bytes,
            expert_hits: st.expert_hits,
            expert_misses: st.expert_misses,
            shared_cache_bytes: st.shared_cache_bytes,
            memory: st.memory,
            active_requests: st.active_requests,
            total_requests: st.total_requests,
        }
    }

    pub fn template_name(&self) -> &'static str {
        match self.shared.tokenizer.kind {
            TemplateKind::Qwen4 => "qwen4",
            TemplateKind::Qwen35 => "qwen35",
            TemplateKind::ChatMl => "chatml",
            TemplateKind::Mistral => "mistral",
            TemplateKind::Inkling2 => "inkling2",
            TemplateKind::MuseGlimmer => "muse_glimmer",
            TemplateKind::DeepSeekV41 => "deepseek_v41",
            TemplateKind::Raw => "raw",
        }
    }

    pub fn harness_name(&self) -> &'static str {
        self.shared.harness.name()
    }

    pub fn harness(&self) -> Arc<dyn Harness> {
        Arc::clone(&self.shared.harness)
    }

    pub fn supports_vision(&self) -> bool {
        self.shared.vision_config.is_some()
    }

    pub fn supports_thinking(&self) -> bool {
        matches!(
            self.shared.tokenizer.kind,
            TemplateKind::Qwen4
                | TemplateKind::Qwen35
                | TemplateKind::Mistral
                | TemplateKind::Inkling2
                | TemplateKind::MuseGlimmer
                | TemplateKind::DeepSeekV41
        )
    }

    pub fn harness_hint(&self) -> Option<String> {
        let raw = self.addr.to_string();
        let client_addr = if let Some(port) = raw.strip_prefix("0.0.0.0:") {
            format!("127.0.0.1:{port}")
        } else if let Some(port) = raw.strip_prefix("[::]:") {
            format!("[::1]:{port}")
        } else {
            raw
        };
        self.shared
            .harness
            .connection_hint(&client_addr, &self.shared.config.model_name)
    }

    /// Run the HTTP accept loop until [`shutdown_handle`](Self::shutdown_handle) is set.
    pub fn run(&self) -> Result<(), String> {
        let active_conns = Arc::new(AtomicUsize::new(0));
        let max_conns = (self.shared.config.max_sequences.saturating_mul(4) + 32).max(64);
        while !self.shutdown.load(Ordering::Relaxed) {
            match self.listener.accept() {
                Ok((mut stream, _peer)) => {
                    let prev = active_conns.fetch_add(1, Ordering::AcqRel);
                    if prev >= max_conns {
                        active_conns.fetch_sub(1, Ordering::AcqRel);
                        let _ = stream.set_nonblocking(false);
                        let _ = stream.set_write_timeout(Some(Duration::from_secs(2)));
                        openai_error(
                            &mut stream,
                            503,
                            "Service Unavailable",
                            "server_error",
                            "too many concurrent HTTP connections",
                        );
                        continue;
                    }
                    let state = Arc::clone(&self.shared);
                    let conns = Arc::clone(&active_conns);
                    let spawned = thread::Builder::new()
                        .name("inferrax-http".into())
                        .spawn(move || {
                            struct ConnGuard(Arc<AtomicUsize>);
                            impl Drop for ConnGuard {
                                fn drop(&mut self) {
                                    self.0.fetch_sub(1, Ordering::AcqRel);
                                }
                            }
                            let _guard = ConnGuard(conns);
                            handle_connection(stream, state);
                        });
                    if spawned.is_err() {
                        active_conns.fetch_sub(1, Ordering::AcqRel);
                    }
                }
                Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    thread::sleep(Duration::from_millis(5));
                }
                Err(e) => {
                    if self.shutdown.load(Ordering::Relaxed) {
                        break;
                    }
                    eprintln!("inferrax-http: accept error: {e}");
                    thread::sleep(Duration::from_millis(20));
                }
            }
        }
        Ok(())
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::Relaxed);
        self.shared.queue.shutdown();
        if let Some(handle) = self.engine_thread.take() {
            let _ = handle.join();
        }
    }
}

// ============================================================================
// HTTP/1.1 Transport Layer
// ============================================================================

struct HttpRequest {
    method: String,
    path: String,
    body: Vec<u8>,
}

#[derive(Debug)]
enum HttpReadErr {
    Closed,
    BadRequest(String),
    TooLarge(String),
    Io,
}

fn read_bounded_line(
    reader: &mut BufReader<TcpStream>,
    max_bytes: usize,
) -> Result<Option<Vec<u8>>, HttpReadErr> {
    let mut line = Vec::new();
    loop {
        let buf = reader.fill_buf().map_err(|_| HttpReadErr::Io)?;
        if buf.is_empty() {
            return if line.is_empty() {
                Ok(None)
            } else {
                Ok(Some(line))
            };
        }
        if let Some(pos) = buf.iter().position(|&b| b == b'\n') {
            let take = pos + 1;
            if line.len() + take > max_bytes {
                return Err(HttpReadErr::TooLarge("HTTP headers exceed 64 KiB".into()));
            }
            line.extend_from_slice(&buf[..take]);
            reader.consume(take);
            return Ok(Some(line));
        }
        let avail = buf.len();
        if line.len() + avail > max_bytes {
            return Err(HttpReadErr::TooLarge("HTTP headers exceed 64 KiB".into()));
        }
        line.extend_from_slice(buf);
        reader.consume(avail);
    }
}

fn read_http_request(stream: &mut TcpStream) -> Result<HttpRequest, HttpReadErr> {
    let mut reader = BufReader::new(stream.try_clone().map_err(|_| HttpReadErr::Io)?);
    let Some(req_bytes) = read_bounded_line(&mut reader, MAX_HEADER_BYTES)? else {
        return Err(HttpReadErr::Closed);
    };
    let mut header_bytes = req_bytes.len();
    let req_line = std::str::from_utf8(&req_bytes)
        .map_err(|_| HttpReadErr::BadRequest("invalid UTF-8 in HTTP request line".into()))?
        .trim_end_matches(['\r', '\n']);
    let mut parts = req_line.split_whitespace();
    let method = parts
        .next()
        .ok_or_else(|| HttpReadErr::BadRequest("missing HTTP method".into()))?
        .to_ascii_uppercase();
    let raw_target = parts
        .next()
        .ok_or_else(|| HttpReadErr::BadRequest("missing request path".into()))?;
    let path = raw_target.split('?').next().unwrap_or(raw_target).to_owned();

    let mut content_length: Option<usize> = None;
    let mut chunked = false;
    let mut expect_continue = false;

    loop {
        let remaining = MAX_HEADER_BYTES.saturating_sub(header_bytes);
        if remaining == 0 {
            return Err(HttpReadErr::TooLarge("HTTP headers exceed 64 KiB".into()));
        }
        let Some(raw_line) = read_bounded_line(&mut reader, remaining)? else {
            return Err(HttpReadErr::BadRequest("unexpected EOF in HTTP headers".into()));
        };
        header_bytes += raw_line.len();
        let line = String::from_utf8_lossy(&raw_line);
        let trimmed = line.trim_end_matches(['\r', '\n']);
        if trimmed.is_empty() {
            break;
        }
        if let Some((k, v)) = trimmed.split_once(':') {
            let key = k.trim().to_ascii_lowercase();
            let val = v.trim();
            match key.as_str() {
                "content-length" => {
                    if val.is_empty() || !val.bytes().all(|b| b.is_ascii_digit()) {
                        return Err(HttpReadErr::BadRequest("invalid Content-Length".into()));
                    }
                    let len = val
                        .parse::<usize>()
                        .map_err(|_| HttpReadErr::BadRequest("invalid Content-Length".into()))?;
                    if let Some(prev) = content_length {
                        if prev != len {
                            return Err(HttpReadErr::BadRequest(
                                "conflicting Content-Length headers".into(),
                            ));
                        }
                    }
                    content_length = Some(len);
                }
                "transfer-encoding" => {
                    if val.to_ascii_lowercase().contains("chunked") {
                        chunked = true;
                    }
                }
                "expect" => {
                    if val.eq_ignore_ascii_case("100-continue") {
                        expect_continue = true;
                    }
                }
                _ => {}
            }
        }
    }

    if !chunked {
        if let Some(len) = content_length {
            if len > MAX_BODY_BYTES {
                return Err(HttpReadErr::TooLarge("request body exceeds 32 MiB".into()));
            }
        }
    }

    if expect_continue {
        let _ = stream.write_all(b"HTTP/1.1 100 Continue\r\n\r\n");
        let _ = stream.flush();
    }

    let mut body = Vec::new();
    if chunked {
        loop {
            let Some(size_bytes) = read_bounded_line(&mut reader, 4096)? else {
                return Err(HttpReadErr::BadRequest("unexpected EOF in chunked body".into()));
            };
            let size_line = std::str::from_utf8(&size_bytes)
                .map_err(|_| HttpReadErr::BadRequest("invalid chunk length".into()))?;
            let size_hex = size_line
                .trim_end_matches(['\r', '\n'])
                .split(';')
                .next()
                .unwrap_or("")
                .trim();
            if size_hex.is_empty() || !size_hex.bytes().all(|b| b.is_ascii_hexdigit()) {
                return Err(HttpReadErr::BadRequest("invalid chunk length".into()));
            }
            let chunk_len = usize::from_str_radix(size_hex, 16)
                .map_err(|_| HttpReadErr::BadRequest("invalid chunk length".into()))?;
            if chunk_len == 0 {
                // Consume all optional trailer headers until the terminating empty CRLF line.
                let mut trailer_bytes = 0usize;
                loop {
                    let rem = MAX_HEADER_BYTES.saturating_sub(trailer_bytes);
                    if rem == 0 {
                        return Err(HttpReadErr::TooLarge("HTTP chunked trailers exceed 64 KiB".into()));
                    }
                    let Some(tline) = read_bounded_line(&mut reader, rem)? else {
                        break;
                    };
                    trailer_bytes += tline.len();
                    let trimmed = String::from_utf8_lossy(&tline);
                    if trimmed.trim_end_matches(['\r', '\n']).is_empty() {
                        break;
                    }
                }
                break;
            }
            if body.len().saturating_add(chunk_len) > MAX_BODY_BYTES {
                return Err(HttpReadErr::TooLarge("request body exceeds 32 MiB".into()));
            }
            let start = body.len();
            body.resize(start + chunk_len, 0);
            reader.read_exact(&mut body[start..]).map_err(|e| {
                if e.kind() == std::io::ErrorKind::UnexpectedEof {
                    HttpReadErr::BadRequest("unexpected EOF in chunked body".into())
                } else {
                    HttpReadErr::Io
                }
            })?;
            let mut crlf = [0u8; 2];
            reader.read_exact(&mut crlf).map_err(|e| {
                if e.kind() == std::io::ErrorKind::UnexpectedEof {
                    HttpReadErr::BadRequest("unexpected EOF after chunk data".into())
                } else {
                    HttpReadErr::Io
                }
            })?;
            if crlf != *b"\r\n" {
                return Err(HttpReadErr::BadRequest("invalid chunk terminator".into()));
            }
        }
    } else if let Some(len) = content_length {
        body.resize(len, 0);
        reader.read_exact(&mut body).map_err(|e| {
            if e.kind() == std::io::ErrorKind::UnexpectedEof {
                HttpReadErr::BadRequest("unexpected EOF in request body".into())
            } else {
                HttpReadErr::Io
            }
        })?;
    }

    Ok(HttpRequest { method, path, body })
}

fn write_json_response(stream: &mut TcpStream, status: u16, reason: &str, body: &Value) {
    let payload = body.to_string();
    let header = format!(
        "HTTP/1.1 {status} {reason}\r\n\
         Content-Type: application/json\r\n\
         Content-Length: {}\r\n\
         Access-Control-Allow-Origin: *\r\n\
         Access-Control-Allow-Headers: Authorization, Content-Type, X-Api-Key, Anthropic-Version, Anthropic-Beta, *\r\n\
         Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n\
         Connection: close\r\n\r\n",
        payload.len()
    );
    let _ = stream.write_all(header.as_bytes());
    let _ = stream.write_all(payload.as_bytes());
    let _ = stream.flush();
}

fn write_cors_preflight(stream: &mut TcpStream) {
    let resp = "HTTP/1.1 204 No Content\r\n\
                Access-Control-Allow-Origin: *\r\n\
                Access-Control-Allow-Headers: Authorization, Content-Type, X-Api-Key, Anthropic-Version, Anthropic-Beta, *\r\n\
                Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n\
                Access-Control-Max-Age: 86400\r\n\
                Content-Length: 0\r\n\
                Connection: close\r\n\r\n";
    let _ = stream.write_all(resp.as_bytes());
    let _ = stream.flush();
}

fn write_sse_headers(stream: &mut TcpStream) -> std::io::Result<()> {
    let hdr = "HTTP/1.1 200 OK\r\n\
               Content-Type: text/event-stream; charset=utf-8\r\n\
               Cache-Control: no-cache\r\n\
               X-Accel-Buffering: no\r\n\
               Access-Control-Allow-Origin: *\r\n\
               Access-Control-Allow-Headers: Authorization, Content-Type, X-Api-Key, Anthropic-Version, Anthropic-Beta, *\r\n\
               Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n\
               Connection: close\r\n\r\n";
    stream.write_all(hdr.as_bytes())?;
    stream.flush()
}

fn write_sse_data(stream: &mut TcpStream, data: &str) -> std::io::Result<()> {
    stream.write_all(b"data: ")?;
    stream.write_all(data.as_bytes())?;
    stream.write_all(b"\n\n")?;
    stream.flush()
}

fn write_anthropic_sse(stream: &mut TcpStream, event: &str, data: &Value) -> std::io::Result<()> {
    stream.write_all(b"event: ")?;
    stream.write_all(event.as_bytes())?;
    stream.write_all(b"\ndata: ")?;
    stream.write_all(data.to_string().as_bytes())?;
    stream.write_all(b"\n\n")?;
    stream.flush()
}

fn openai_error(stream: &mut TcpStream, status: u16, reason: &str, err_type: &str, msg: &str) {
    write_json_response(
        stream,
        status,
        reason,
        &json!({
            "error": {
                "message": msg,
                "type": err_type,
                "param": null,
                "code": null
            }
        }),
    );
}

fn anthropic_error(stream: &mut TcpStream, status: u16, reason: &str, err_type: &str, msg: &str) {
    write_json_response(
        stream,
        status,
        reason,
        &json!({
            "type": "error",
            "error": {
                "type": err_type,
                "message": msg
            }
        }),
    );
}

// ============================================================================
// Route Dispatch & OpenAI / Anthropic Handlers
// ============================================================================

fn model_card_json(state: &SharedState, id: &str) -> Value {
    let supports_thinking = matches!(
        state.tokenizer.kind,
        TemplateKind::Qwen4
            | TemplateKind::Qwen35
            | TemplateKind::Mistral
            | TemplateKind::Inkling2
            | TemplateKind::MuseGlimmer
            | TemplateKind::DeepSeekV41
    );
    let mut card = build_model_card_with_vision(
        id,
        state.created_unix,
        state.max_model_len,
        supports_thinking,
        &state.config.default_thinking,
        state.vision_config.is_some(),
    );
    card["supports_dynamic_tools"] = json!(state.tokenizer.supports_dynamic_tools());
    state.harness.decorate_model_card(&mut card);
    card
}

#[cfg_attr(not(test), allow(dead_code))]
fn build_model_card(
    id: &str,
    created_unix: u64,
    max_model_len: usize,
    supports_thinking: bool,
    default_thinking: &str,
) -> Value {
    build_model_card_with_vision(
        id,
        created_unix,
        max_model_len,
        supports_thinking,
        default_thinking,
        false,
    )
}

fn build_model_card_with_vision(
    id: &str,
    created_unix: u64,
    max_model_len: usize,
    supports_thinking: bool,
    default_thinking: &str,
    supports_vision: bool,
) -> Value {
    let efforts = ["off", "low", "medium", "high", "xhigh"];
    let valid_efforts = ["low", "medium", "high", "xhigh"];
    let mut supported_params = vec![
        "max_tokens",
        "max_completion_tokens",
        "stop",
        "tools",
        "tool_choice",
        "response_format",
    ];
    if supports_thinking {
        // Advertise multi-level `reasoning_effort` (not binary `enable_thinking`) so
        // OpenAI-compatible clients expose effort levels rather than an Off/On toggle.
        // `POST /v1/chat/completions` still accepts `enable_thinking` for compatibility.
        supported_params.extend_from_slice(&[
            "reasoning_effort",
            "reasoning",
            "include_reasoning",
        ]);
    }
    let mut card = json!({
        "id": id,
        "object": "model",
        "created": created_unix,
        "owned_by": "inferrax",
        "state": "loaded",
        "max_model_len": max_model_len,
        "context_length": max_model_len,
        "max_context_length": max_model_len,
        "loaded_context_length": max_model_len,
        "max_output_tokens": max_model_len,
        "max_completion_tokens": max_model_len,
        "supports_reasoning": supports_thinking,
        "supports_thinking_type": if supports_thinking { "both" } else { "no" },
        "vision": supports_vision,
        "multimodal": supports_vision,
        "input_modalities": if supports_vision { json!(["text", "image"]) } else { json!(["text"]) },
        "output_modalities": ["text"],
        "capabilities": {
            "reasoning": supports_thinking,
            "reasoning_effort": supports_thinking,
            "thinking": supports_thinking,
            "vision": supports_vision,
            "image": supports_vision,
            "multimodal": supports_vision,
            "tool_use": true,
            "function_calling": true,
            "trained_for_tool_use": true,
            "structured_outputs": true
        },
        "supported_parameters": supported_params
    });
    if supports_thinking {
        if let Some(obj) = card.as_object_mut() {
            if let Some(caps) = obj.get_mut("capabilities").and_then(Value::as_object_mut) {
                caps.insert("reasoning_efforts".into(), json!(efforts));
                caps.insert("thinking_levels".into(), json!(efforts));
            }
            let mut think_efforts = serde_json::Map::new();
            think_efforts.insert("support".into(), json!(true));
            think_efforts.insert("valid_efforts".into(), json!(valid_efforts));
            if valid_efforts.contains(&default_thinking) {
                think_efforts.insert("default_effort".into(), json!(default_thinking));
            }
            obj.insert("think_efforts".into(), Value::Object(think_efforts));
            obj.insert("reasoning_efforts".into(), json!(efforts));
            obj.insert("supported_reasoning_efforts".into(), json!(efforts));
            obj.insert("default_reasoning_effort".into(), json!(default_thinking));
            obj.insert(
                "default_parameters".into(),
                json!({ "reasoning_effort": default_thinking }),
            );
            obj.insert(
                "reasoning".into(),
                json!({
                    "supported": true,
                    "efforts": efforts,
                    "levels": efforts,
                    "options": efforts,
                    "supported_efforts": efforts,
                    "allowed_options": efforts,
                    "default_effort": default_thinking,
                    "default": default_thinking,
                    "mandatory": false
                }),
            );
            obj.insert(
                "thinking".into(),
                json!({
                    "supported": true,
                    "levels": efforts,
                    "efforts": efforts,
                    "default": default_thinking
                }),
            );
        }
    }
    card
}

fn handle_connection(mut stream: TcpStream, state: Arc<SharedState>) {
    let _ = stream.set_nonblocking(false);
    let _ = stream.set_nodelay(true);
    let _ = stream.set_read_timeout(Some(Duration::from_secs(60)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(300)));

    let req = match read_http_request(&mut stream) {
        Ok(r) => r,
        Err(HttpReadErr::Closed) => return,
        Err(HttpReadErr::BadRequest(msg)) => {
            openai_error(&mut stream, 400, "Bad Request", "invalid_request_error", &msg);
            return;
        }
        Err(HttpReadErr::TooLarge(msg)) => {
            openai_error(&mut stream, 413, "Payload Too Large", "invalid_request_error", &msg);
            return;
        }
        Err(HttpReadErr::Io) => return,
    };

    if req.method == "OPTIONS" {
        write_cors_preflight(&mut stream);
        return;
    }

    match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/health") | ("GET", "/") => {
            let st = state.stats.lock().map(|g| g.clone()).unwrap_or_default();
            let disk = state.kv_store.as_ref().map(|k| k.stats()).or(st.prefix.disk);
            let now = Instant::now();
            let live_tok_s = st
                .in_flight
                .iter()
                .fold(0.0, |sum, r| sum + r.live_rate(now).2);
            let template = match state.tokenizer.kind {
                TemplateKind::Qwen4 => "qwen4",
                TemplateKind::Qwen35 => "qwen35",
                TemplateKind::ChatMl => "chatml",
                TemplateKind::Mistral => "mistral",
                TemplateKind::Inkling2 => "inkling2",
                TemplateKind::MuseGlimmer => "muse_glimmer",
                TemplateKind::DeepSeekV41 => "deepseek_v41",
                TemplateKind::Raw => "raw",
            };
            let mut health = json!({
                    "status": "ok",
                    "engine": "inferrax",
                    "model": state.config.model_name,
                    "template": template,
                    "thinking": state.config.default_thinking,
                    "vision": state.vision_config.is_some(),
                    "max_model_len": state.max_model_len,
                    "concurrency": state.config.max_sequences,
                    "token_budget": state.config.token_budget,
                    "active_requests": st.active_requests,
                    "total_requests": st.total_requests,
                    "throughput": {
                        "output_tokens_total": state.total_tokens_generated.load(Ordering::Relaxed),
                        "prompt_tokens_total": st.prompt_tokens_total,
                        "live_tok_s": live_tok_s,
                        "last_ttft_ms": st.last_ttft_ms,
                    },
                    "lora": match state.lora_meta {
                        Some((rank, dense_modules, moe_modules)) => json!({
                            "enabled": true,
                            "rank": rank,
                            "dense_modules": dense_modules,
                            "moe_modules": moe_modules,
                        }),
                        None => Value::Null,
                    },
                    "speculative": {
                        "enabled": state.draft_active,
                        "format": match &state.spec_format {
                            Some(f) => Value::String(f.clone()),
                            None => Value::Null,
                        },
                        "verified": st.draft.verified,
                        "accepted": st.draft.accepted,
                        "replayed": st.draft.replayed,
                    },
                    "prefix_cache": {
                        "capacity": st.prefix.capacity,
                        "entries": st.prefix.entries,
                        "ram_entries": st.prefix.entries,
                        "hits": st.prefix.hits,
                        "misses": st.prefix.misses,
                        "cached_tokens_read": st.prefix.cached_tokens_read,
                        "disk_enabled": disk.is_some(),
                        "disk_dir": state.disk_dir.as_ref().map(|d| d.display().to_string()),
                        "disk_entries": disk.map_or(0, |d| d.entries),
                        "disk_bytes": disk.map_or(0, |d| d.bytes),
                        "disk_cap_bytes": disk.map_or(0, |d| d.cap_bytes),
                        "disk_hits": disk.map_or(0, |d| d.hits),
                        "disk_misses": disk.map_or(0, |d| d.misses),
                        "disk_tokens_restored": disk.map_or(0, |d| d.tokens_restored),
                        "disk_bytes_read": disk.map_or(0, |d| d.bytes_read),
                        "disk_bytes_written": disk.map_or(0, |d| d.bytes_written),
                        "disk_writes": disk.map_or(0, |d| d.writes),
                        "disk_write_skips": disk.map_or(0, |d| d.write_skips),
                        "disk_evictions": disk.map_or(0, |d| d.evictions),
                        "disk_corrupt": disk.map_or(0, |d| d.corrupt),
                        "disk_pending_writes": disk.map_or(0, |d| d.pending_writes),
                    },
                    "expert_cache": {
                        "resident_bytes": st.expert_resident_bytes,
                        "hits": st.expert_hits,
                        "misses": st.expert_misses,
                    },
                    "memory": {
                        "phys_footprint_bytes": st.memory.phys_footprint_bytes,
                        "phys_footprint_peak_bytes": st.memory.phys_footprint_peak_bytes,
                        "rss_peak_bytes": st.memory.rss_peak_bytes,
                        "metal_allocated_bytes": st.memory.metal_allocated_bytes,
                        "shared_cache_bytes": st.shared_cache_bytes,
                    }
                });
            state.harness.decorate_health(&mut health);
            write_json_response(&mut stream, 200, "OK", &health);
        }
        ("GET", "/props") => {
            write_json_response(
                &mut stream,
                200,
                "OK",
                &json!({
                    "default_generation_settings": {
                        "n_ctx": state.max_model_len,
                    },
                    "total_slots": state.config.max_sequences,
                    "model_path": state.config.model_name,
                    "modalities": {
                        "vision": state.vision_config.is_some(),
                    },
                }),
            );
        }
        ("GET", "/v1/models") | ("GET", "/models") | ("GET", "/api/v0/models") | ("GET", "/api/v1/models") => {
            write_json_response(
                &mut stream,
                200,
                "OK",
                &json!({
                    "object": "list",
                    "data": [model_card_json(&state, &state.config.model_name)]
                }),
            );
        }
        ("GET", p) if p.starts_with("/v1/models/") || p.starts_with("/api/v0/models/") || p.starts_with("/api/v1/models/") => {
            let requested = p
                .strip_prefix("/v1/models/")
                .or_else(|| p.strip_prefix("/api/v0/models/"))
                .or_else(|| p.strip_prefix("/api/v1/models/"))
                .unwrap_or("")
                .trim_matches('/');
            let decoded = requested.replace("%2F", "/").replace("%2f", "/");
            let id = if decoded.is_empty() {
                state.config.model_name.as_str()
            } else {
                decoded.as_str()
            };
            write_json_response(&mut stream, 200, "OK", &model_card_json(&state, id));
        }
        ("POST", "/v1/chat/completions") | ("POST", "/chat/completions") => {
            handle_openai_chat(&mut stream, &req.body, &state);
        }
        ("POST", "/v1/responses") | ("POST", "/responses") => {
            handle_openai_responses(&mut stream, &req.body, &state);
        }
        ("POST", "/v1/completions") | ("POST", "/completions") => {
            handle_openai_completions(&mut stream, &req.body, &state);
        }
        ("POST", "/v1/messages") | ("POST", "/messages") => {
            handle_anthropic_messages(&mut stream, &req.body, &state);
        }
        ("POST", "/v1/messages/count_tokens") | ("POST", "/messages/count_tokens") => {
            handle_anthropic_count_tokens(&mut stream, &req.body, &state);
        }
        ("POST", "/v1/cache/clear") => {
            let peer_loopback = stream.peer_addr().is_ok_and(|a| match a.ip() {
                std::net::IpAddr::V4(v4) => v4.is_loopback(),
                std::net::IpAddr::V6(v6) => {
                    v6.is_loopback() || v6.to_ipv4_mapped().is_some_and(|v4| v4.is_loopback())
                }
            });
            let is_loopback = state.bound_loopback && peer_loopback;
            if !is_loopback {
                openai_error(
                    &mut stream,
                    403,
                    "Forbidden",
                    "permission_error",
                    "cache management is only permitted on loopback-bound servers from loopback clients",
                );
                return;
            }
            match state.clear_cache() {
                Ok((ram, files, bytes)) => {
                    write_json_response(
                        &mut stream,
                        200,
                        "OK",
                        &json!({
                            "cleared": true,
                            "ram_entries_cleared": ram,
                            "disk_files_cleared": files,
                            "disk_bytes_freed": bytes,
                        }),
                    );
                }
                Err(e) => {
                    openai_error(&mut stream, 500, "Internal Server Error", "server_error", &e);
                }
            }
        }
        _ => {
            let meta = HarnessServerMeta {
                model_name: state.config.model_name.clone(),
                template: match state.tokenizer.kind {
                    TemplateKind::Qwen4 => "qwen4",
                    TemplateKind::Qwen35 => "qwen35",
                    TemplateKind::ChatMl => "chatml",
                    TemplateKind::Mistral => "mistral",
                    TemplateKind::Inkling2 => "inkling2",
                    TemplateKind::MuseGlimmer => "muse_glimmer",
                    TemplateKind::DeepSeekV41 => "deepseek_v41",
                    TemplateKind::Raw => "raw",
                }
                .to_owned(),
                default_thinking: state.config.default_thinking.clone(),
                max_model_len: state.max_model_len,
                concurrency: state.config.max_sequences,
                vision: state.vision_config.is_some(),
                harness_name: state.harness.name().to_owned(),
            };
            if let Some(resp) = state
                .harness
                .handle_route(&req.method, &req.path, &req.body, &meta)
            {
                write_json_response(&mut stream, resp.status, resp.reason, &resp.body);
                return;
            }
            openai_error(
                &mut stream,
                404,
                "Not Found",
                "not_found_error",
                &format!("unknown endpoint: {} {}", req.method, req.path),
            );
        }
    }
}

fn push_text_part(out: &mut String, after_placeholder: &mut bool, text: &str) {
    if text.is_empty() {
        return;
    }
    if *after_placeholder && !text.starts_with('\n') {
        out.push('\n');
    }
    *after_placeholder = false;
    out.push_str(text);
}

fn push_multimodal_placeholder(out: &mut String, after_placeholder: &mut bool, placeholder: &str) {
    if !out.is_empty() && !out.ends_with('\n') {
        out.push('\n');
    }
    out.push_str(placeholder);
    *after_placeholder = true;
}

fn extract_image_input_from_block(
    obj: &Map<String, Value>,
    allow_local_files: bool,
) -> Result<ImageInput, String> {
    // Anthropic format: {"type":"image","source":{"type":"base64","media_type":"image/png","data":"..."}}
    if let Some(src) = obj.get("source").and_then(Value::as_object) {
        let src_ty = src.get("type").and_then(Value::as_str).unwrap_or("");
        if src_ty == "base64" {
            let data = src
                .get("data")
                .and_then(Value::as_str)
                .ok_or("Anthropic image source missing 'data'")?;
            return Ok(ImageInput::Base64(data.to_owned()));
        }
        if let Some(url) = src.get("url").and_then(Value::as_str) {
            return parse_image_url(url, allow_local_files);
        }
    }
    // OpenAI Chat Completions format: {"type":"image_url","image_url":{"url":"..."}} or string
    if let Some(iu) = obj.get("image_url") {
        let url = iu
            .as_str()
            .or_else(|| iu.get("url").and_then(Value::as_str))
            .ok_or("image_url block missing 'url'")?;
        return parse_image_url(url, allow_local_files);
    }
    // Direct url or base64 field
    if let Some(url) = obj.get("url").and_then(Value::as_str) {
        return parse_image_url(url, allow_local_files);
    }
    if let Some(b64) = obj
        .get("data")
        .or_else(|| obj.get("image_base64"))
        .or_else(|| obj.get("image"))
        .and_then(Value::as_str)
    {
        if b64.starts_with("data:") || b64.starts_with("file://") || b64.starts_with("http://") || b64.starts_with("https://") {
            return parse_image_url(b64, allow_local_files);
        }
        return Ok(ImageInput::Base64(b64.to_owned()));
    }
    Err("image block missing recognizable base64 data or data:/file:// URL".into())
}

fn parse_image_url(url: &str, allow_local_files: bool) -> Result<ImageInput, String> {
    let trimmed = url.trim();
    if trimmed.starts_with("data:") {
        Ok(ImageInput::DataUrl(trimmed.to_owned()))
    } else if trimmed.starts_with("file://") || trimmed.starts_with('/') {
        if !allow_local_files {
            return Err("local file:// image paths are disabled when bound to a non-loopback host; send a base64 data:image/... URL instead".into());
        }
        Ok(ImageInput::FilePath(trimmed.to_owned()))
    } else if trimmed.starts_with("http://") || trimmed.starts_with("https://") {
        Err("remote http(s) image URLs are not fetched by inferrax; send a base64 data:image/... URL or local file:// path".into())
    } else {
        Ok(ImageInput::Base64(trimmed.to_owned()))
    }
}

fn extract_text_content(val: Option<&Value>) -> String {
    let mut unused = Vec::new();
    extract_content_parts(val, false, false, &mut unused).unwrap_or_default()
}

fn extract_content_parts(
    val: Option<&Value>,
    allow_images: bool,
    allow_local_files: bool,
    raw_images: &mut Vec<Vec<u8>>,
) -> Result<String, String> {
    match val {
        None | Some(Value::Null) => Ok(String::new()),
        Some(Value::String(s)) => Ok(s.clone()),
        Some(Value::Array(arr)) => {
            let mut out = String::new();
            let mut after_placeholder = false;
            for item in arr {
                if let Some(s) = item.as_str() {
                    push_text_part(&mut out, &mut after_placeholder, s);
                } else if let Some(obj) = item.as_object() {
                    let ty = obj.get("type").and_then(Value::as_str).unwrap_or("");
                    match ty {
                        "text" | "input_text" | "output_text" => {
                            if let Some(t) = obj
                                .get("text")
                                .or_else(|| obj.get("value"))
                                .and_then(Value::as_str)
                            {
                                push_text_part(&mut out, &mut after_placeholder, t);
                            }
                        }
                        "image_url" | "image" | "input_image" | "image_base64" => {
                            if allow_images {
                                let input = extract_image_input_from_block(obj, allow_local_files)?;
                                let bytes = input.load_bytes()?;
                                let idx = raw_images.len();
                                raw_images.push(bytes);
                                out.push_str(&format!("\u{E000}IMG_{idx}\u{E001}"));
                                after_placeholder = false;
                            } else {
                                push_multimodal_placeholder(
                                    &mut out,
                                    &mut after_placeholder,
                                    "[image omitted: inferrax is running in text-only mode]",
                                );
                            }
                        }
                        "input_audio" | "audio" => {
                            push_multimodal_placeholder(
                                &mut out,
                                &mut after_placeholder,
                                "[audio omitted: inferrax is running in text-only mode]",
                            );
                        }
                        "video_url" | "video" | "input_video" => {
                            push_multimodal_placeholder(
                                &mut out,
                                &mut after_placeholder,
                                "[video omitted: inferrax is running in text-only mode]",
                            );
                        }
                        "file" | "input_file" | "document" | "document_url" => {
                            if let Some(t) = obj
                                .get("text")
                                .or_else(|| obj.get("content"))
                                .and_then(Value::as_str)
                            {
                                push_text_part(&mut out, &mut after_placeholder, t);
                            } else {
                                push_multimodal_placeholder(
                                    &mut out,
                                    &mut after_placeholder,
                                    "[document omitted: inferrax is running in text-only mode]",
                                );
                            }
                        }
                        _ => {}
                    }
                }
            }
            Ok(out)
        }
        Some(other) => Ok(other.to_string()),
    }
}

fn extract_thinking_parts(val: Option<&Value>) -> String {
    let Some(Value::Array(arr)) = val else {
        return String::new();
    };
    let mut out = String::new();
    for item in arr {
        if let Some(obj) = item.as_object() {
            let ty = obj.get("type").and_then(Value::as_str).unwrap_or("");
            if ty == "thinking" || ty == "reasoning" {
                if let Some(t) = obj
                    .get("thinking")
                    .or_else(|| obj.get("reasoning"))
                    .or_else(|| obj.get("text"))
                    .and_then(Value::as_str)
                {
                    out.push_str(t);
                }
            }
        }
    }
    out
}

fn parse_stop_strings(val: Option<&Value>) -> Vec<String> {
    match val {
        Some(Value::String(s)) if !s.is_empty() => vec![s.clone()],
        Some(Value::Array(arr)) => arr
            .iter()
            .filter_map(|v| v.as_str().filter(|s| !s.is_empty()).map(ToOwned::to_owned))
            .collect(),
        _ => Vec::new(),
    }
}

fn parse_openai_tools(val: Option<&Value>) -> Vec<ToolSpec> {
    let Some(Value::Array(arr)) = val else {
        return Vec::new();
    };
    let mut tools = Vec::new();
    for item in arr {
        let f = item.get("function").unwrap_or(item);
        let Some(name) = f.get("name").and_then(Value::as_str) else {
            continue;
        };
        let description = f
            .get("description")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_owned();
        let parameters = f
            .get("parameters")
            .cloned()
            .unwrap_or_else(|| json!({"type": "object", "properties": {}}));
        tools.push(ToolSpec {
            name: name.to_owned(),
            description,
            parameters,
        });
    }
    tools
}

fn parse_anthropic_tools(val: Option<&Value>) -> Vec<ToolSpec> {
    let Some(Value::Array(arr)) = val else {
        return Vec::new();
    };
    let mut tools = Vec::new();
    for item in arr {
        let Some(name) = item.get("name").and_then(Value::as_str) else {
            continue;
        };
        let description = item
            .get("description")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_owned();
        let parameters = item
            .get("input_schema")
            .cloned()
            .unwrap_or_else(|| json!({"type": "object", "properties": {}}));
        tools.push(ToolSpec {
            name: name.to_owned(),
            description,
            parameters,
        });
    }
    tools
}

// Qwen4's compatibility template omits tool result IDs. Reorder each text
// run before dropping the IDs, only if every result has an explicit match.
fn order_qwen4_results(messages: &mut [&Value]) {
    let mut positions = HashMap::new();
    for run in messages.chunk_by_mut(|a, b| a["role"] == "tool" && b["role"] == "tool") {
        let first = run[0];
        if first["role"] == "assistant" {
            positions.clear();
            if let Some(calls) = first["tool_calls"].as_array() {
                for (i, call) in calls.iter().enumerate() {
                    if let Some(id) = call["id"].as_str() {
                        positions.entry(id).or_insert(i);
                    }
                }
            }
        } else if run.len() > 1 {
            let position = |msg: &&Value| {
                msg["tool_call_id"].as_str().and_then(|id| positions.get(id).copied())
            };
            let text_only = |msg: &&Value| match &msg["content"] {
                Value::Null | Value::String(_) => true,
                Value::Array(parts) => parts.iter().all(|p| p.is_string() || p["type"] == "text"),
                _ => false,
            };
            if run.iter().all(|m| text_only(m) && position(m).is_some()) {
                run.sort_by_key(position);
            }
        }
    }
}

#[cfg_attr(not(test), allow(dead_code))]
fn parse_openai_messages(body: &Value) -> Result<Vec<ChatMessage>, String> {
    parse_openai_messages_with_images(body, false, false, false).map(|(m, _)| m)
}

fn parse_openai_messages_with_images(
    body: &Value,
    allow_images: bool,
    allow_local_files: bool,
    order_qwen4_tools: bool,
) -> Result<(Vec<ChatMessage>, Vec<Vec<u8>>), String> {
    let arr = body
        .get("messages")
        .and_then(Value::as_array)
        .ok_or("missing or invalid 'messages' array")?;
    if arr.is_empty() {
        return Err("'messages' must not be empty".into());
    }
    let mut items: Vec<_> = arr.iter().collect();
    if order_qwen4_tools {
        order_qwen4_results(&mut items);
    }
    let mut out = Vec::with_capacity(arr.len());
    let mut raw_images = Vec::new();
    for item in items {
        let role = item
            .get("role")
            .and_then(Value::as_str)
            .ok_or("message missing 'role'")?
            .to_owned();
        let content = extract_content_parts(
            item.get("content"),
            allow_images,
            allow_local_files,
            &mut raw_images,
        )?;
        let mut reasoning = extract_text_content(
            item.get("reasoning_content")
                .or_else(|| item.get("reasoning")),
        );
        if reasoning.is_empty() {
            reasoning = extract_thinking_parts(item.get("content"));
        }
        let mut tool_calls = Vec::new();
        if let Some(Value::Array(tcs)) = item.get("tool_calls") {
            for tc in tcs {
                let id = tc
                    .get("id")
                    .and_then(Value::as_str)
                    .unwrap_or("call_0")
                    .to_owned();
                let f = tc.get("function").unwrap_or(tc);
                if let Some(name) = f.get("name").and_then(Value::as_str) {
                    let arguments_json = match f.get("arguments") {
                        Some(Value::String(s)) => s.clone(),
                        Some(other) => other.to_string(),
                        None => "{}".to_owned(),
                    };
                    tool_calls.push(ToolCall {
                        id,
                        name: name.to_owned(),
                        arguments_json,
                    });
                }
            }
        }
        let name = item
            .get("name")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned);
        let tool_call_id = item
            .get("tool_call_id")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned);
        out.push(ChatMessage {
            role,
            content,
            reasoning,
            tool_calls,
            name,
            tool_call_id,
        });
    }
    Ok((out, raw_images))
}

#[cfg_attr(not(test), allow(dead_code))]
fn parse_anthropic_messages(body: &Value) -> Result<Vec<ChatMessage>, String> {
    parse_anthropic_messages_with_images(body, false, false, false).map(|(m, _)| m)
}

fn parse_anthropic_messages_with_images(
    body: &Value,
    allow_images: bool,
    allow_local_files: bool,
    order_qwen4_tools: bool,
) -> Result<(Vec<ChatMessage>, Vec<Vec<u8>>), String> {
    let mut out = Vec::new();
    let mut raw_images = Vec::new();
    if let Some(sys) = body.get("system") {
        let text = extract_content_parts(Some(sys), allow_images, allow_local_files, &mut raw_images)?;
        if !text.is_empty() {
            out.push(ChatMessage {
                role: "system".to_owned(),
                content: text,
                reasoning: String::new(),
                tool_calls: Vec::new(),
                name: None,
                tool_call_id: None,
            });
        }
    }
    let arr = body
        .get("messages")
        .and_then(Value::as_array)
        .ok_or("missing or invalid 'messages' array")?;
    if arr.is_empty() {
        return Err("'messages' must not be empty".into());
    }
    for item in arr {
        let role = item
            .get("role")
            .and_then(Value::as_str)
            .ok_or("message missing 'role'")?;
        match item.get("content") {
            Some(Value::String(s)) => {
                out.push(ChatMessage {
                    role: role.to_owned(),
                    content: s.clone(),
                    reasoning: String::new(),
                    tool_calls: Vec::new(),
                    name: None,
                    tool_call_id: None,
                });
            }
            Some(Value::Array(blocks)) => {
                let mut text_buf = String::new();
                let mut after_placeholder = false;
                let mut think_buf = String::new();
                let mut tool_calls = Vec::new();
                let mut tool_results = Vec::new();
                for blk in blocks {
                    let ty = blk.get("type").and_then(Value::as_str).unwrap_or("");
                    match ty {
                        "text" => {
                            if let Some(t) = blk.get("text").and_then(Value::as_str) {
                                push_text_part(&mut text_buf, &mut after_placeholder, t);
                            }
                        }
                        "thinking" => {
                            if let Some(t) = blk.get("thinking").and_then(Value::as_str) {
                                think_buf.push_str(t);
                            }
                        }
                        "tool_use" => {
                            if let Some(name) = blk.get("name").and_then(Value::as_str) {
                                let id = blk
                                    .get("id")
                                    .and_then(Value::as_str)
                                    .unwrap_or("toolu_0")
                                    .to_owned();
                                let arguments_json = blk
                                    .get("input")
                                    .map(Value::to_string)
                                    .unwrap_or_else(|| "{}".to_owned());
                                tool_calls.push(ToolCall {
                                    id,
                                    name: name.to_owned(),
                                    arguments_json,
                                });
                            }
                        }
                        "tool_result" => {
                            let mut content = extract_content_parts(
                                blk.get("content"),
                                allow_images,
                                allow_local_files,
                                &mut raw_images,
                            )?;
                            if blk.get("is_error").and_then(Value::as_bool) == Some(true)
                                && !content.is_empty()
                            {
                                content = format!("[tool error] {content}");
                            }
                            let use_id = blk
                                .get("tool_use_id")
                                .and_then(Value::as_str)
                                .map(ToOwned::to_owned);
                            tool_results.push((use_id, content));
                        }
                        "image" | "image_url" | "input_image" | "image_base64" => {
                            if allow_images {
                                let obj = blk.as_object().ok_or("invalid image content block")?;
                                let input = extract_image_input_from_block(obj, allow_local_files)?;
                                let bytes = input.load_bytes()?;
                                let idx = raw_images.len();
                                raw_images.push(bytes);
                                text_buf.push_str(&format!("\u{E000}IMG_{idx}\u{E001}"));
                                after_placeholder = false;
                            } else {
                                push_multimodal_placeholder(
                                    &mut text_buf,
                                    &mut after_placeholder,
                                    "[image omitted: inferrax is running in text-only mode]",
                                );
                            }
                        }
                        "audio" | "input_audio" => {
                            push_multimodal_placeholder(
                                &mut text_buf,
                                &mut after_placeholder,
                                "[audio omitted: inferrax is running in text-only mode]",
                            );
                        }
                        "video" | "video_url" | "input_video" => {
                            push_multimodal_placeholder(
                                &mut text_buf,
                                &mut after_placeholder,
                                "[video omitted: inferrax is running in text-only mode]",
                            );
                        }
                        "document" | "file" | "input_file" | "document_url" => {
                            if let Some(t) = blk
                                .get("text")
                                .or_else(|| blk.get("source").and_then(|s| s.get("data")).filter(|_| {
                                    blk.get("source")
                                        .and_then(|s| s.get("type"))
                                        .and_then(Value::as_str)
                                        == Some("text")
                                }))
                                .and_then(Value::as_str)
                            {
                                push_text_part(&mut text_buf, &mut after_placeholder, t);
                            } else {
                                push_multimodal_placeholder(
                                    &mut text_buf,
                                    &mut after_placeholder,
                                    "[document omitted: inferrax is running in text-only mode]",
                                );
                            }
                        }
                        _ => {}
                    }
                }
                if order_qwen4_tools && tool_results.len() > 1 {
                    if let Some(prev) = out.last().filter(|m| m.role == "assistant" && !m.tool_calls.is_empty()) {
                        let order: HashMap<&str, usize> = prev
                            .tool_calls
                            .iter()
                            .enumerate()
                            .map(|(i, tc)| (tc.id.as_str(), i))
                            .collect();
                        if tool_results
                            .iter()
                            .all(|(id, _)| id.as_deref().is_some_and(|s| order.contains_key(s)))
                        {
                            tool_results.sort_by_key(|(id, _)| {
                                id.as_deref().and_then(|s| order.get(s).copied()).unwrap_or(usize::MAX)
                            });
                        }
                    }
                }
                let had_tool_results = !tool_results.is_empty();
                for (use_id, tr) in tool_results {
                    out.push(ChatMessage {
                        role: "tool".to_owned(),
                        content: tr,
                        reasoning: String::new(),
                        tool_calls: Vec::new(),
                        name: None,
                        tool_call_id: use_id,
                    });
                }
                if !text_buf.is_empty()
                    || !think_buf.is_empty()
                    || !tool_calls.is_empty()
                    || role == "assistant"
                    || !had_tool_results
                {
                    out.push(ChatMessage {
                        role: role.to_owned(),
                        content: text_buf,
                        reasoning: think_buf,
                        tool_calls,
                        name: None,
                        tool_call_id: None,
                    });
                }
            }
            _ => {
                out.push(ChatMessage {
                    role: role.to_owned(),
                    content: String::new(),
                    reasoning: String::new(),
                    tool_calls: Vec::new(),
                    name: None,
                    tool_call_id: None,
                });
            }
        }
    }
    Ok((out, raw_images))
}

fn normalize_effort(eff: &str) -> Option<&'static str> {
    match eff.trim().to_ascii_lowercase().as_str() {
        "off" | "none" | "disabled" | "false" => Some("off"),
        "low" | "minimal" => Some("low"),
        "medium" => Some("medium"),
        "high" | "enabled" | "auto" | "adaptive" | "true" => Some("high"),
        "xhigh" | "max" => Some("xhigh"),
        _ => None,
    }
}

fn resolve_openai_effort<'a>(body: &'a Value, default: &'a str) -> &'a str {
    if let Some(eff) = body
        .get("reasoning_effort")
        .and_then(Value::as_str)
        .and_then(normalize_effort)
    {
        return eff;
    }
    if let Some(eff) = body
        .get("reasoning")
        .and_then(|v| v.get("effort"))
        .and_then(Value::as_str)
        .and_then(normalize_effort)
    {
        return eff;
    }
    if let Some(en) = body.get("enable_thinking").and_then(Value::as_bool) {
        return if en { "high" } else { "off" };
    }
    if let Some(kwargs) = body.get("chat_template_kwargs") {
        if let Some(eff) = kwargs
            .get("reasoning_effort")
            .and_then(Value::as_str)
            .and_then(normalize_effort)
        {
            return eff;
        }
        if let Some(en) = kwargs.get("enable_thinking").and_then(Value::as_bool) {
            return if en { "high" } else { "off" };
        }
    }
    default
}

fn resolve_anthropic_effort<'a>(body: &'a Value, default: &'a str) -> &'a str {
    if let Some(th) = body.get("thinking") {
        match th.get("type").and_then(Value::as_str) {
            Some("disabled") => return "off",
            Some("enabled") | Some("adaptive") => {
                if let Some(eff) = body
                    .get("output_config")
                    .and_then(|v| v.get("effort"))
                    .and_then(Value::as_str)
                    .and_then(normalize_effort)
                {
                    return eff;
                }
                if let Some(budget) = th.get("budget_tokens").and_then(Value::as_u64) {
                    if budget > 0 && budget <= 2048 {
                        return "low";
                    }
                }
                return if default == "off" { "high" } else { default };
            }
            _ => {}
        }
    }
    if let Some(eff) = body
        .get("output_config")
        .and_then(|v| v.get("effort"))
        .and_then(Value::as_str)
        .and_then(normalize_effort)
    {
        return eff;
    }
    if let Some(eff) = body
        .get("reasoning_effort")
        .and_then(Value::as_str)
        .and_then(normalize_effort)
    {
        return eff;
    }
    if let Some(en) = body.get("enable_thinking").and_then(Value::as_bool) {
        return if en { "high" } else { "off" };
    }
    default
}

fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn parse_openai_tool_choice(val: Option<&Value>) -> ToolChoice {
    match val {
        Some(Value::String(s)) => match s.as_str() {
            "none" => ToolChoice::None,
            "required" => ToolChoice::Required,
            _ => ToolChoice::Auto,
        },
        Some(Value::Object(map)) => {
            if let Some(name) = map
                .get("function")
                .and_then(|f| f.get("name"))
                .and_then(Value::as_str)
                .or_else(|| map.get("name").and_then(Value::as_str))
            {
                ToolChoice::Named(name.to_owned())
            } else {
                ToolChoice::Auto
            }
        }
        _ => ToolChoice::Auto,
    }
}

fn parse_anthropic_tool_choice(val: Option<&Value>) -> ToolChoice {
    let Some(Value::Object(map)) = val else {
        return ToolChoice::Auto;
    };
    match map.get("type").and_then(Value::as_str).unwrap_or("auto") {
        "none" => ToolChoice::None,
        "any" => ToolChoice::Required,
        "tool" => map
            .get("name")
            .and_then(Value::as_str)
            .map(|n| ToolChoice::Named(n.to_owned()))
            .unwrap_or(ToolChoice::Required),
        _ => ToolChoice::Auto,
    }
}

fn anthropic_render_options(tool_choice: Option<&Value>, body: &Value) -> RenderOptions {
    RenderOptions {
        tool_choice: parse_anthropic_tool_choice(tool_choice),
        response_format: ResponseFormat::Text,
        parallel_tool_calls: tool_choice
            .and_then(|tc| tc.get("disable_parallel_tool_use"))
            .and_then(Value::as_bool)
            .map(|disable| !disable),
        preserve_thinking: parse_preserve_thinking(body),
    }
}

fn parse_preserve_thinking(val: &Value) -> Option<bool> {
    val.get("chat_template_kwargs")
        .and_then(|k| k.get("preserve_thinking"))
        .and_then(Value::as_bool)
        .or_else(|| val.get("preserve_thinking").and_then(Value::as_bool))
}

fn parse_max_tokens(
    val: &Value,
    keys: &[&str],
    default: usize,
    cap: usize,
) -> Result<usize, String> {
    let limit = cap.max(1);
    for &key in keys {
        if let Some(v) = val.get(key) {
            if v.is_null() {
                continue;
            }
            let Some(n) = v.as_u64() else {
                return Err(format!("'{key}' must be a positive integer"));
            };
            if n == 0 {
                return Err(format!("'{key}' must be at least 1"));
            }
            return Ok(usize::try_from(n).unwrap_or(usize::MAX).min(limit));
        }
    }
    Ok(default.min(limit))
}

struct ActiveRequestGuard<'a> {
    state: &'a SharedState,
    id: Option<String>,
}

impl<'a> ActiveRequestGuard<'a> {
    fn new(state: &'a SharedState, id: String) -> Self {
        Self {
            state,
            id: Some(id),
        }
    }

    fn disarm(&mut self) {
        self.id = None;
    }

    fn cancel_now(&mut self) {
        if let Some(id) = self.id.take() {
            self.state.cancel(id);
        }
    }
}

impl Drop for ActiveRequestGuard<'_> {
    fn drop(&mut self) {
        self.cancel_now();
    }
}

fn parse_response_format(val: Option<&Value>) -> ResponseFormat {
    let Some(Value::Object(map)) = val else {
        return ResponseFormat::Text;
    };
    match map.get("type").and_then(Value::as_str).unwrap_or("text") {
        "json_object" => ResponseFormat::JsonObject,
        "json_schema" => {
            let js = map.get("json_schema").unwrap_or(&Value::Null);
            let name = js
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or("response")
                .to_owned();
            let schema = js
                .get("schema")
                .map(Value::to_string)
                .unwrap_or_else(|| "{}".to_owned());
            ResponseFormat::JsonSchema { name, schema }
        }
        _ => ResponseFormat::Text,
    }
}

fn anthropic_has_cache_control(body: &Value) -> bool {
    let has_cc = |v: &Value| v.get("cache_control").is_some_and(|c| !c.is_null());
    if let Some(Value::Array(arr)) = body.get("system") {
        if arr.iter().any(has_cc) {
            return true;
        }
    }
    if let Some(Value::Array(arr)) = body.get("tools") {
        if arr.iter().any(has_cc) {
            return true;
        }
    }
    if let Some(Value::Array(msgs)) = body.get("messages") {
        for m in msgs {
            if let Some(Value::Array(blocks)) = m.get("content") {
                if blocks.iter().any(has_cc) {
                    return true;
                }
            }
        }
    }
    false
}

fn anthropic_usage_json(
    prompt_tokens: usize,
    cached_tokens: usize,
    output_tokens: usize,
    has_cache_control: bool,
    cache_enabled: bool,
) -> Value {
    let (input_tokens, cache_creation, cache_read) = if cached_tokens > 0 {
        (prompt_tokens.saturating_sub(cached_tokens), 0, cached_tokens)
    } else if has_cache_control && cache_enabled && prompt_tokens > 1 {
        (1, prompt_tokens - 1, 0)
    } else {
        (prompt_tokens, 0, 0)
    };
    json!({
        "input_tokens": input_tokens,
        "cache_creation_input_tokens": cache_creation,
        "cache_read_input_tokens": cache_read,
        "output_tokens": output_tokens
    })
}

fn openai_usage_json(prompt_tokens: usize, cached_tokens: usize, completion_tokens: usize) -> Value {
    json!({
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
        "prompt_tokens_details": {
            "cached_tokens": cached_tokens
        }
    })
}

fn apply_harness_prepare(
    harness: &dyn Harness,
    messages: &mut Vec<ChatMessage>,
    protocol: HarnessProtocol,
) {
    let mut meta: Vec<(Option<String>, Option<String>)> = Vec::with_capacity(messages.len());
    let mut hmsgs: Vec<HarnessMessage> = messages
        .drain(..)
        .map(|m| {
            meta.push((m.name, m.tool_call_id));
            HarnessMessage {
                role: m.role,
                content: m.content,
                reasoning: m.reasoning,
                tool_calls: m
                    .tool_calls
                    .into_iter()
                    .map(|tc| HarnessToolCall {
                        id: tc.id,
                        name: tc.name,
                        arguments_json: tc.arguments_json,
                    })
                    .collect(),
            }
        })
        .collect();
    harness.prepare_messages(&mut hmsgs, protocol);
    *messages = hmsgs
        .into_iter()
        .zip(meta)
        .map(|(m, (name, tool_call_id))| ChatMessage {
            role: m.role,
            content: m.content,
            reasoning: m.reasoning,
            tool_calls: m
                .tool_calls
                .into_iter()
                .map(|tc| ToolCall {
                    id: tc.id,
                    name: tc.name,
                    arguments_json: tc.arguments_json,
                })
                .collect(),
            name,
            tool_call_id,
        })
        .collect();
}

fn apply_harness_postprocess(
    harness: &dyn Harness,
    think_out: &mut String,
    text_out: &mut String,
    tool_calls: &mut Vec<ToolCall>,
) {
    let mut out = HarnessOutput {
        thinking: std::mem::take(think_out),
        text: std::mem::take(text_out),
        tool_calls: tool_calls
            .drain(..)
            .map(|tc| HarnessToolCall {
                id: tc.id,
                name: tc.name,
                arguments_json: tc.arguments_json,
            })
            .collect(),
    };
    let mut seq = 0usize;
    harness.postprocess_output(&mut out, &mut seq);
    *think_out = out.thinking;
    *text_out = out.text;
    *tool_calls = out
        .tool_calls
        .into_iter()
        .map(|tc| ToolCall {
            id: tc.id,
            name: tc.name,
            arguments_json: tc.arguments_json,
        })
        .collect();
}

// ---- OpenAI: POST /v1/chat/completions ----

fn handle_openai_chat(stream: &mut TcpStream, body: &[u8], state: &SharedState) {
    let val: Value = match serde_json::from_slice(body) {
        Ok(v) => v,
        Err(e) => {
            openai_error(stream, 400, "Bad Request", "invalid_request_error", &format!("invalid JSON: {e}"));
            return;
        }
    };
    let allow_images = state.vision_config.is_some();
    let allow_local = state.allow_local_images();
    let (mut messages, raw_images) = match parse_openai_messages_with_images(
        &val,
        allow_images,
        allow_local,
        state.tokenizer.order_qwen4_tools,
    ) {
        Ok(m) => m,
        Err(e) => {
            openai_error(stream, 400, "Bad Request", "invalid_request_error", &e);
            return;
        }
    };
    apply_harness_prepare(state.harness.as_ref(), &mut messages, HarnessProtocol::OpenAiChat);
    let encoded_images = match state.encode_images(raw_images) {
        Ok(imgs) => imgs,
        Err(e) => {
            openai_error(stream, 400, "Bad Request", "invalid_request_error", &e);
            return;
        }
    };
    let tools = parse_openai_tools(val.get("tools"));
    let effort = resolve_openai_effort(&val, &state.config.default_thinking);
    let opts = RenderOptions {
        tool_choice: parse_openai_tool_choice(val.get("tool_choice")),
        response_format: parse_response_format(val.get("response_format")),
        parallel_tool_calls: val.get("parallel_tool_calls").and_then(Value::as_bool),
        preserve_thinking: parse_preserve_thinking(&val),
    };
    let callable = state.tokenizer.announce_tools(&val, &mut messages, &tools, &opts.tool_choice);
    let (prompt_ids, initial_think_close, checkpoints, multimodal) = match state
        .tokenizer
        .render_chat_multimodal(
            &messages,
            &tools,
            effort,
            &opts,
            state.vision_config.as_ref(),
            &encoded_images,
        ) {
        Ok(v) => v,
        Err(e) => {
            openai_error(stream, 400, "Bad Request", "invalid_request_error", &e);
            return;
        }
    };
    let model = val
        .get("model")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .unwrap_or(&state.config.model_name)
        .to_owned();
    let max_tokens = match parse_max_tokens(
        &val,
        &["max_completion_tokens", "max_tokens"],
        state.max_model_len,
        state.max_model_len,
    ) {
        Ok(n) => n,
        Err(e) => {
            openai_error(stream, 400, "Bad Request", "invalid_request_error", &e);
            return;
        }
    };
    let stop_seqs = parse_stop_strings(val.get("stop"));
    let do_stream = val.get("stream").and_then(Value::as_bool).unwrap_or(false);
    let include_usage = val
        .get("stream_options")
        .and_then(|o| o.get("include_usage"))
        .and_then(Value::as_bool)
        .unwrap_or_else(|| state.harness.always_include_stream_usage());

    let seq_num = state.next_id();
    let req_id = format!("chatcmpl-{seq_num}");
    let controls = match state.generation_controls(&val, &callable, &opts, initial_think_close.is_some()) {
        Ok(c) => c,
        Err(e) => {
            openai_error(stream, 400, "Bad Request", "invalid_request_error", &e);
            return;
        }
    };
    let prompt_tokens = prompt_ids.len();
    let started = Instant::now();
    let (cache_lookup, rx) = match state.submit(
        stream,
        req_id.clone(),
        "POST",
        "/v1/chat/completions",
        do_stream,
        prompt_ids,
        checkpoints,
        multimodal,
        max_tokens,
        controls,
    ) {
        Ok(v) => v,
        Err(e) => {
            if e == "client disconnected" {
                return;
            }
            if e.contains("inference engine stopped") {
                openai_error(stream, 503, "Service Unavailable", "server_error", &e);
            } else {
                openai_error(stream, 400, "Bad Request", "invalid_request_error", &e);
            }
            return;
        }
    };
    let mut guard = ActiveRequestGuard::new(state, req_id.clone());
    let cached_tokens = cache_lookup.cached_tokens;
    let mut parser = StreamParser::new(format!("{seq_num}"), stop_seqs, initial_think_close, true);
    parser.set_tools(&callable);
    let created = unix_now();

    if do_stream {
        if write_sse_headers(stream).is_err() {
            return;
        }
        // Emit opening assistant role delta per OpenAI SSE convention.
        let first = json!({
            "id": req_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": null}]
        });
        if write_sse_data(stream, &first.to_string()).is_err() {
            return;
        }

        let mut completion_tokens = 0usize;
        let mut tool_idx = 0usize;
        let mut saw_thinking = false;
        let mut ttft_ms: Option<f64> = None;
        let mut saw_eos = false;
        let mut chunks = Vec::new();
        let mut stopped_by_seq = false;

        loop {
            let ev = match recv_token_or_disconnect(
                &rx,
                stream,
                Some(Duration::from_secs(15)),
                |s| s.write_all(b": keepalive\n\n").is_ok() && s.flush().is_ok(),
            ) {
                RecvPoll::Event(ev) => ev,
                RecvPoll::PeerDisconnected => return,
                RecvPoll::Disconnected => {
                    let err_chunk = json!({"error": {"message": "inference engine closed stream unexpectedly", "type": "server_error"}});
                    let _ = write_sse_data(stream, &err_chunk.to_string());
                    let _ = write_sse_data(stream, "[DONE]");
                    return;
                }
            };
            if ev.finished {
                guard.disarm();
            }
            if let Some(err) = ev.error {
                let err_chunk = json!({"error": {"message": err, "type": "server_error"}});
                let _ = write_sse_data(stream, &err_chunk.to_string());
                let _ = write_sse_data(stream, "[DONE]");
                return;
            }
            if let Some(tok) = ev.token {
                if ttft_ms.is_none() {
                    ttft_ms = Some(started.elapsed().as_secs_f64() * 1000.0);
                }
                completion_tokens += 1;
                if state.tokenizer.is_eos(tok) {
                    saw_eos = true;
                    guard.cancel_now();
                    break;
                } else {
                    chunks.clear();
                    let stop_hit = match parser.push_token(&state.tokenizer, tok, &mut chunks) {
                        Ok(hit) => hit,
                        Err(e) => {
                            let err_chunk = json!({"error": {"message": e, "type": "server_error"}});
                            let _ = write_sse_data(stream, &err_chunk.to_string());
                            let _ = write_sse_data(stream, "[DONE]");
                            return;
                        }
                    };
                    if chunks.iter().any(|c| matches!(c, OutputChunk::Thinking(_))) {
                        saw_thinking = true;
                    }
                    if !emit_openai_sse_chunks(
                        stream, &req_id, created, &model, &chunks, &mut tool_idx, state.harness.as_ref(),
                    ) {
                        return;
                    }
                    if stop_hit {
                        stopped_by_seq = true;
                        guard.cancel_now();
                        break;
                    }
                }
            }
            if ev.finished {
                break;
            }
        }
        if !stopped_by_seq {
            chunks.clear();
            let _ = parser.finish(&state.tokenizer, &mut chunks);
            if chunks.iter().any(|c| matches!(c, OutputChunk::Thinking(_))) {
                saw_thinking = true;
            }
            if !emit_openai_sse_chunks(
                stream,
                &req_id,
                created,
                &model,
                &chunks,
                &mut tool_idx,
                state.harness.as_ref(),
            ) {
                return;
            }
        }
        let finish_reason = if tool_idx > 0 {
            "tool_calls"
        } else if saw_eos || parser.matched_stop.is_some() {
            "stop"
        } else {
            "length"
        };
        let end_chunk = json!({
            "id": req_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}]
        });
        let _ = write_sse_data(stream, &end_chunk.to_string());
        if include_usage {
            let usage_chunk = json!({
                "id": req_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [],
                "usage": openai_usage_json(prompt_tokens, cached_tokens, completion_tokens)
            });
            let _ = write_sse_data(stream, &usage_chunk.to_string());
        }
        let _ = write_sse_data(stream, "[DONE]");
        state.finish_request(
            &req_id,
            cache_lookup.disk_tokens,
            RequestLog {
                method: "POST",
                path: "/v1/chat/completions",
                status: 200,
                stream: true,
                prompt_tokens,
                cached_tokens,
                miss_lcp: cache_lookup.miss_lcp,
                miss_cached_len: cache_lookup.miss_cached_len,
                output_tokens: completion_tokens,
                elapsed_ms: started.elapsed().as_secs_f64() * 1000.0,
                ttft_ms,
                used_thinking: saw_thinking,
                used_tools: tool_idx > 0,
            },
        );
        return;
    }

    // Non-streaming OpenAI chat completion
    let mut completion_tokens = 0usize;
    let mut ttft_ms: Option<f64> = None;
    let mut saw_eos = false;
    let mut text_out = String::new();
    let mut think_out = String::new();
    let mut tool_calls: Vec<ToolCall> = Vec::new();
    let mut chunks = Vec::new();
    let mut stopped_by_seq = false;
    let mut completed = false;

    loop {
        let ev = match recv_token_or_disconnect(&rx, stream, None, |_| true) {
            RecvPoll::Event(ev) => ev,
            RecvPoll::PeerDisconnected => return,
            RecvPoll::Disconnected => break,
        };
        if ev.finished {
            guard.disarm();
        }
        if let Some(err) = ev.error {
            openai_error(stream, 500, "Internal Server Error", "server_error", &err);
            return;
        }
        if let Some(tok) = ev.token {
            if ttft_ms.is_none() {
                ttft_ms = Some(started.elapsed().as_secs_f64() * 1000.0);
            }
            completion_tokens += 1;
            if state.tokenizer.is_eos(tok) {
                saw_eos = true;
                completed = true;
                guard.cancel_now();
                break;
            } else {
                chunks.clear();
                let stop_hit = match parser.push_token(&state.tokenizer, tok, &mut chunks) {
                    Ok(hit) => hit,
                    Err(e) => {
                        openai_error(stream, 500, "Internal Server Error", "server_error", &e);
                        return;
                    }
                };
                collect_chunks(&chunks, &mut think_out, &mut text_out, &mut tool_calls);
                if stop_hit {
                    stopped_by_seq = true;
                    completed = true;
                    guard.cancel_now();
                    break;
                }
            }
        }
        if ev.finished {
            completed = true;
            break;
        }
    }
    if !completed {
        openai_error(
            stream,
            503,
            "Service Unavailable",
            "server_error",
            "inference engine closed stream unexpectedly",
        );
        return;
    }
    if !stopped_by_seq {
        chunks.clear();
        let _ = parser.finish(&state.tokenizer, &mut chunks);
        collect_chunks(&chunks, &mut think_out, &mut text_out, &mut tool_calls);
    }
    apply_harness_postprocess(
        state.harness.as_ref(),
        &mut think_out,
        &mut text_out,
        &mut tool_calls,
    );

    let finish_reason = if !tool_calls.is_empty() {
        "tool_calls"
    } else if saw_eos || parser.matched_stop.is_some() {
        "stop"
    } else {
        "length"
    };

    let mut msg = Map::new();
    msg.insert("role".into(), json!("assistant"));
    if tool_calls.is_empty() || !text_out.is_empty() {
        msg.insert("content".into(), json!(text_out));
    } else {
        msg.insert("content".into(), Value::Null);
    }
    let used_thinking = !think_out.is_empty();
    let used_tools = !tool_calls.is_empty();
    if !think_out.is_empty() {
        msg.insert("reasoning_content".into(), json!(think_out));
    }
    if !tool_calls.is_empty() {
        let tcs: Vec<Value> = tool_calls
            .into_iter()
            .map(|tc| {
                json!({
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.name,
                        "arguments": tc.arguments_json
                    }
                })
            })
            .collect();
        msg.insert("tool_calls".into(), Value::Array(tcs));
    }

    write_json_response(
        stream,
        200,
        "OK",
        &json!({
            "id": req_id,
            "object": "chat.completion",
            "created": created,
            "model": model,
            "choices": [{
                "index": 0,
                "message": Value::Object(msg),
                "finish_reason": finish_reason
            }],
            "usage": openai_usage_json(prompt_tokens, cached_tokens, completion_tokens)
        }),
    );
    state.finish_request(
        &req_id,
        cache_lookup.disk_tokens,
        RequestLog {
            method: "POST",
            path: "/v1/chat/completions",
            status: 200,
            stream: false,
            prompt_tokens,
            cached_tokens,
            miss_lcp: cache_lookup.miss_lcp,
            miss_cached_len: cache_lookup.miss_cached_len,
            output_tokens: completion_tokens,
            elapsed_ms: started.elapsed().as_secs_f64() * 1000.0,
            ttft_ms,
            used_thinking,
            used_tools,
        },
    );
}

// ---- OpenAI Responses API: POST /v1/responses (Codex CLI & modern OpenAI SDKs) ----

fn parse_openai_responses_tools(raw: Option<&Value>) -> Vec<ToolSpec> {
    let Some(Value::Array(arr)) = raw else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for item in arr {
        let ty = item.get("type").and_then(Value::as_str).unwrap_or("function");
        if ty != "function" {
            continue;
        }
        // Responses API puts `{type: "function", name, description, parameters}` flat at top-level,
        // while Chat Completions nests under `item["function"]`. Accept both.
        let f = item.get("function").filter(|v| v.is_object()).unwrap_or(item);
        let Some(name) = f.get("name").and_then(Value::as_str) else {
            continue;
        };
        let description = f
            .get("description")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_owned();
        let parameters = f
            .get("parameters")
            .cloned()
            .unwrap_or_else(|| json!({"type": "object", "properties": {}}));
        out.push(ToolSpec {
            name: name.to_owned(),
            description,
            parameters,
        });
    }
    out
}

fn parse_openai_responses_input(
    body: &Value,
    allow_images: bool,
    allow_local_files: bool,
) -> Result<(Vec<ChatMessage>, Vec<Vec<u8>>), String> {
    let mut out = Vec::new();
    let mut raw_images = Vec::new();
    if let Some(inst) = body.get("instructions").and_then(Value::as_str) {
        if !inst.trim().is_empty() {
            out.push(ChatMessage {
                role: "system".to_owned(),
                content: inst.to_owned(),
                reasoning: String::new(),
                tool_calls: Vec::new(),
                name: None,
                tool_call_id: None,
            });
        }
    }
    match body.get("input") {
        Some(Value::String(s)) => {
            out.push(ChatMessage {
                role: "user".to_owned(),
                content: s.clone(),
                reasoning: String::new(),
                tool_calls: Vec::new(),
                name: None,
                tool_call_id: None,
            });
        }
        Some(Value::Array(items)) => {
            for item in items {
                if let Some(s) = item.as_str() {
                    out.push(ChatMessage {
                        role: "user".to_owned(),
                        content: s.to_owned(),
                        reasoning: String::new(),
                        tool_calls: Vec::new(),
                        name: None,
                        tool_call_id: None,
                    });
                    continue;
                }
                let ty = item.get("type").and_then(Value::as_str).unwrap_or("message");
                match ty {
                    "function_call" => {
                        let name = item
                            .get("name")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_owned();
                        if !name.is_empty() {
                            let id = item
                                .get("call_id")
                                .or_else(|| item.get("id"))
                                .and_then(Value::as_str)
                                .unwrap_or("call_0")
                                .to_owned();
                            let arguments_json = match item.get("arguments") {
                                Some(Value::String(s)) => s.clone(),
                                Some(other) => other.to_string(),
                                None => "{}".to_owned(),
                            };
                            let tc = ToolCall {
                                id,
                                name,
                                arguments_json,
                            };
                            if let Some(last) = out.last_mut().filter(|m| m.role == "assistant") {
                                last.tool_calls.push(tc);
                            } else {
                                out.push(ChatMessage {
                                    role: "assistant".to_owned(),
                                    content: String::new(),
                                    reasoning: String::new(),
                                    tool_calls: vec![tc],
                                    name: None,
                                    tool_call_id: None,
                                });
                            }
                        }
                    }
                    "function_call_output" => {
                        let content = extract_content_parts(
                            item.get("output"),
                            allow_images,
                            allow_local_files,
                            &mut raw_images,
                        )?;
                        let call_id = item
                            .get("call_id")
                            .and_then(Value::as_str)
                            .filter(|s| !s.is_empty())
                            .map(ToOwned::to_owned);
                        out.push(ChatMessage {
                            role: "tool".to_owned(),
                            content,
                            reasoning: String::new(),
                            tool_calls: Vec::new(),
                            name: None,
                            tool_call_id: call_id,
                        });
                    }
                    "reasoning" => {
                        let summary = item
                            .get("summary")
                            .and_then(Value::as_array)
                            .map(|arr| {
                                arr.iter()
                                    .filter_map(|p| p.get("text").and_then(Value::as_str))
                                    .collect::<Vec<_>>()
                                    .join("\n")
                            })
                            .unwrap_or_default();
                        if !summary.is_empty() {
                            if let Some(last) = out.last_mut().filter(|m| m.role == "assistant") {
                                if !last.reasoning.is_empty() {
                                    last.reasoning.push('\n');
                                }
                                last.reasoning.push_str(&summary);
                            } else {
                                out.push(ChatMessage {
                                    role: "assistant".to_owned(),
                                    content: String::new(),
                                    reasoning: summary,
                                    tool_calls: Vec::new(),
                                    name: None,
                                    tool_call_id: None,
                                });
                            }
                        }
                    }
                    _ => {
                        let role = item
                            .get("role")
                            .and_then(Value::as_str)
                            .unwrap_or("user")
                            .to_owned();
                        let content = extract_content_parts(
                            item.get("content"),
                            allow_images,
                            allow_local_files,
                            &mut raw_images,
                        )?;
                        let reasoning = extract_thinking_parts(item.get("content"));
                        // Merge an assistant message item right after a preceding `reasoning`
                        // item from the same turn instead of emitting two assistant turns.
                        if role == "assistant" {
                            if let Some(last) = out
                                .last_mut()
                                .filter(|m| m.role == "assistant" && m.content.is_empty() && m.tool_calls.is_empty())
                            {
                                last.content = content;
                                if !reasoning.is_empty() {
                                    if !last.reasoning.is_empty() {
                                        last.reasoning.push('\n');
                                    }
                                    last.reasoning.push_str(&reasoning);
                                }
                                continue;
                            }
                        }
                        out.push(ChatMessage {
                            role,
                            content,
                            reasoning,
                            tool_calls: Vec::new(),
                            name: None,
                            tool_call_id: None,
                        });
                    }
                }
            }
        }
        _ => return Err("missing or invalid 'input' field".into()),
    }
    if out.is_empty() {
        return Err("'input' must not be empty".into());
    }
    Ok((out, raw_images))
}

fn responses_usage_json(input_tokens: usize, cached_tokens: usize, output_tokens: usize) -> Value {
    json!({
        "input_tokens": input_tokens,
        "input_tokens_details": {
            "cached_tokens": cached_tokens
        },
        "output_tokens": output_tokens,
        "output_tokens_details": {
            "reasoning_tokens": 0
        },
        "total_tokens": input_tokens + output_tokens
    })
}

fn handle_openai_responses(stream: &mut TcpStream, body: &[u8], state: &SharedState) {
    let val: Value = match serde_json::from_slice(body) {
        Ok(v) => v,
        Err(e) => {
            openai_error(stream, 400, "Bad Request", "invalid_request_error", &format!("invalid JSON: {e}"));
            return;
        }
    };
    let allow_images = state.vision_config.is_some();
    let allow_local = state.allow_local_images();
    let (mut messages, raw_images) = match parse_openai_responses_input(&val, allow_images, allow_local) {
        Ok(m) => m,
        Err(e) => {
            openai_error(stream, 400, "Bad Request", "invalid_request_error", &e);
            return;
        }
    };
    apply_harness_prepare(state.harness.as_ref(), &mut messages, HarnessProtocol::OpenAiChat);
    let encoded_images = match state.encode_images(raw_images) {
        Ok(imgs) => imgs,
        Err(e) => {
            openai_error(stream, 400, "Bad Request", "invalid_request_error", &e);
            return;
        }
    };
    let tools = parse_openai_responses_tools(val.get("tools"));
    let effort = val
        .get("reasoning")
        .and_then(|r| r.get("effort"))
        .and_then(Value::as_str)
        .and_then(normalize_effort)
        .unwrap_or_else(|| resolve_openai_effort(&val, &state.config.default_thinking));
    let opts = RenderOptions {
        tool_choice: parse_openai_tool_choice(val.get("tool_choice")),
        response_format: parse_response_format(val.get("text").and_then(|t| t.get("format"))),
        parallel_tool_calls: val.get("parallel_tool_calls").and_then(Value::as_bool),
        preserve_thinking: parse_preserve_thinking(&val),
    };
    let (prompt_ids, initial_think_close, checkpoints, multimodal) = match state
        .tokenizer
        .render_chat_multimodal(
            &messages,
            &tools,
            effort,
            &opts,
            state.vision_config.as_ref(),
            &encoded_images,
        ) {
        Ok(v) => v,
        Err(e) => {
            openai_error(stream, 400, "Bad Request", "invalid_request_error", &e);
            return;
        }
    };
    let model = val
        .get("model")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .unwrap_or(&state.config.model_name)
        .to_owned();
    let max_tokens = match parse_max_tokens(
        &val,
        &["max_output_tokens", "max_tokens"],
        state.max_model_len,
        state.max_model_len,
    ) {
        Ok(n) => n,
        Err(e) => {
            openai_error(stream, 400, "Bad Request", "invalid_request_error", &e);
            return;
        }
    };
    let stop_seqs = parse_stop_strings(val.get("stop"));
    let do_stream = val.get("stream").and_then(Value::as_bool).unwrap_or(false);

    let seq_num = state.next_id();
    let resp_id = format!("resp_{seq_num:012}");
    let controls = match state.generation_controls(&val, &tools, &opts, initial_think_close.is_some()) {
        Ok(c) => c,
        Err(e) => {
            openai_error(stream, 400, "Bad Request", "invalid_request_error", &e);
            return;
        }
    };
    let prompt_tokens = prompt_ids.len();
    let started = Instant::now();
    let (cache_lookup, rx) = match state.submit(
        stream,
        resp_id.clone(),
        "POST",
        "/v1/responses",
        do_stream,
        prompt_ids,
        checkpoints,
        multimodal,
        max_tokens,
        controls,
    ) {
        Ok(v) => v,
        Err(e) => {
            if e == "client disconnected" {
                return;
            }
            if e.contains("inference engine stopped") {
                openai_error(stream, 503, "Service Unavailable", "server_error", &e);
            } else {
                openai_error(stream, 400, "Bad Request", "invalid_request_error", &e);
            }
            return;
        }
    };
    let mut guard = ActiveRequestGuard::new(state, resp_id.clone());
    let cached_tokens = cache_lookup.cached_tokens;
    let mut parser = StreamParser::new(format!("{seq_num}"), stop_seqs, initial_think_close, true);
    parser.set_tools(&tools);
    let created = unix_now();

    if do_stream {
        if write_sse_headers(stream).is_err() {
            return;
        }
        let mut sse_seq = 0u64;
        let mut send_ev = |stream: &mut TcpStream, kind: &str, mut payload: Value| -> bool {
            if let Some(obj) = payload.as_object_mut() {
                obj.insert("type".into(), json!(kind));
                obj.insert("sequence_number".into(), json!(sse_seq));
            }
            sse_seq += 1;
            write_anthropic_sse(stream, kind, &payload).is_ok()
        };

        let base_resp = |status: &str, output: Value, usage: Option<Value>| -> Value {
            let mut m = json!({
                "id": resp_id,
                "object": "response",
                "created_at": created,
                "status": status,
                "incomplete_details": if status == "incomplete" {
                    json!({"reason": "max_output_tokens"})
                } else {
                    Value::Null
                },
                "model": model,
                "output": output,
            });
            if let Some(u) = usage {
                m["usage"] = u;
            }
            m
        };
        if !send_ev(stream, "response.created", json!({"response": base_resp("in_progress", json!([]), None)}))
            || !send_ev(stream, "response.in_progress", json!({"response": base_resp("in_progress", json!([]), None)}))
        {
            return;
        }

        let mut output_tokens = 0usize;
        let mut ttft_ms: Option<f64> = None;
        let mut saw_eos = false;
        let mut stopped_by_seq = false;
        let mut chunks = Vec::new();
        let mut output_items: Vec<Value> = Vec::new();
        let mut next_output_idx = 0usize;

        let mut reason_item_id: Option<(usize, String)> = None;
        let mut reason_acc = String::new();
        let mut msg_item_id: Option<(usize, String)> = None;
        let mut text_acc = String::new();
        let mut saw_tools = false;

        let close_reasoning = |stream: &mut TcpStream,
                               send_ev: &mut dyn FnMut(&mut TcpStream, &str, Value) -> bool,
                               reason_item_id: &mut Option<(usize, String)>,
                               reason_acc: &mut String,
                               output_items: &mut Vec<Value>|
         -> bool {
            if let Some((oi, rid)) = reason_item_id.take() {
                let item = json!({
                    "id": rid,
                    "type": "reasoning",
                    "status": "completed",
                    "summary": [{"type": "summary_text", "text": reason_acc.clone()}]
                });
                let ok = send_ev(
                    stream,
                    "response.reasoning_summary_text.done",
                    json!({"item_id": rid, "output_index": oi, "summary_index": 0, "text": reason_acc.clone()}),
                ) && send_ev(
                    stream,
                    "response.output_item.done",
                    json!({"output_index": oi, "item": item}),
                );
                output_items.push(item);
                reason_acc.clear();
                ok
            } else {
                true
            }
        };

        let close_message = |stream: &mut TcpStream,
                             send_ev: &mut dyn FnMut(&mut TcpStream, &str, Value) -> bool,
                             msg_item_id: &mut Option<(usize, String)>,
                             text_acc: &mut String,
                             output_items: &mut Vec<Value>|
         -> bool {
            if let Some((oi, mid)) = msg_item_id.take() {
                let part = json!({"type": "output_text", "text": text_acc.clone(), "annotations": []});
                let item = json!({
                    "id": mid,
                    "type": "message",
                    "status": "completed",
                    "role": "assistant",
                    "content": [part.clone()]
                });
                let ok = send_ev(
                    stream,
                    "response.output_text.done",
                    json!({"item_id": mid, "output_index": oi, "content_index": 0, "text": text_acc.clone()}),
                ) && send_ev(
                    stream,
                    "response.content_part.done",
                    json!({"item_id": mid, "output_index": oi, "content_index": 0, "part": part}),
                ) && send_ev(
                    stream,
                    "response.output_item.done",
                    json!({"output_index": oi, "item": item}),
                );
                output_items.push(item);
                text_acc.clear();
                ok
            } else {
                true
            }
        };

        let mut emit_resp_chunks = |stream: &mut TcpStream, chs: &[OutputChunk]| -> bool {
            for ch in chs {
                match ch {
                    OutputChunk::Thinking(t) => {
                        if t.is_empty() {
                            continue;
                        }
                        if msg_item_id.is_some()
                            && !close_message(stream, &mut send_ev, &mut msg_item_id, &mut text_acc, &mut output_items)
                        {
                            return false;
                        }
                        if reason_item_id.is_none() {
                            let oi = next_output_idx;
                            next_output_idx += 1;
                            let rid = format!("rs_{seq_num}_{oi}");
                            let item = json!({"id": rid, "type": "reasoning", "status": "in_progress", "summary": []});
                            if !send_ev(stream, "response.output_item.added", json!({"output_index": oi, "item": item})) {
                                return false;
                            }
                            reason_item_id = Some((oi, rid));
                        }
                        let (oi, rid) = reason_item_id.as_ref().unwrap();
                        reason_acc.push_str(t);
                        if !send_ev(
                            stream,
                            "response.reasoning_summary_text.delta",
                            json!({"item_id": rid, "output_index": *oi, "summary_index": 0, "delta": t}),
                        ) {
                            return false;
                        }
                    }
                    OutputChunk::Text(t) => {
                        if t.is_empty() {
                            continue;
                        }
                        if reason_item_id.is_some()
                            && !close_reasoning(stream, &mut send_ev, &mut reason_item_id, &mut reason_acc, &mut output_items)
                        {
                            return false;
                        }
                        if msg_item_id.is_none() {
                            let oi = next_output_idx;
                            next_output_idx += 1;
                            let mid = format!("msg_{seq_num}_{oi}");
                            let item = json!({"id": mid, "type": "message", "status": "in_progress", "role": "assistant", "content": []});
                            let part = json!({"type": "output_text", "text": "", "annotations": []});
                            if !send_ev(stream, "response.output_item.added", json!({"output_index": oi, "item": item}))
                                || !send_ev(stream, "response.content_part.added", json!({"item_id": mid, "output_index": oi, "content_index": 0, "part": part}))
                            {
                                return false;
                            }
                            msg_item_id = Some((oi, mid));
                        }
                        let (oi, mid) = msg_item_id.as_ref().unwrap();
                        text_acc.push_str(t);
                        if !send_ev(
                            stream,
                            "response.output_text.delta",
                            json!({"item_id": mid, "output_index": *oi, "content_index": 0, "delta": t}),
                        ) {
                            return false;
                        }
                    }
                    OutputChunk::ToolCall(tc) => {
                        if !close_reasoning(stream, &mut send_ev, &mut reason_item_id, &mut reason_acc, &mut output_items)
                            || !close_message(stream, &mut send_ev, &mut msg_item_id, &mut text_acc, &mut output_items)
                        {
                            return false;
                        }
                        saw_tools = true;
                        let oi = next_output_idx;
                        next_output_idx += 1;
                        let mut norm = HarnessToolCall {
                            id: tc.id.clone(),
                            name: tc.name.clone(),
                            arguments_json: tc.arguments_json.clone(),
                        };
                        state.harness.normalize_tool_call(&mut norm, oi + 1);
                        let item_id = format!("fc_{seq_num}_{oi}");
                        let start_item = json!({
                            "id": item_id,
                            "type": "function_call",
                            "status": "in_progress",
                            "call_id": norm.id,
                            "name": norm.name,
                            "arguments": ""
                        });
                        let done_item = json!({
                            "id": item_id,
                            "type": "function_call",
                            "status": "completed",
                            "call_id": norm.id,
                            "name": norm.name,
                            "arguments": norm.arguments_json
                        });
                        if !send_ev(stream, "response.output_item.added", json!({"output_index": oi, "item": start_item}))
                            || !send_ev(stream, "response.function_call_arguments.delta", json!({"item_id": item_id, "output_index": oi, "delta": norm.arguments_json}))
                            || !send_ev(stream, "response.function_call_arguments.done", json!({"item_id": item_id, "output_index": oi, "arguments": norm.arguments_json}))
                            || !send_ev(stream, "response.output_item.done", json!({"output_index": oi, "item": done_item}))
                        {
                            return false;
                        }
                        output_items.push(done_item);
                    }
                }
            }
            true
        };

        loop {
            let ev = match recv_token_or_disconnect(
                &rx,
                stream,
                Some(Duration::from_secs(15)),
                |s| s.write_all(b": keepalive\n\n").is_ok() && s.flush().is_ok(),
            ) {
                RecvPoll::Event(ev) => ev,
                RecvPoll::PeerDisconnected => return,
                RecvPoll::Disconnected => {
                    let _ = send_ev(stream, "error", json!({"message": "inference engine closed stream unexpectedly"}));
                    return;
                }
            };
            if ev.finished {
                guard.disarm();
            }
            if let Some(err) = ev.error {
                let _ = send_ev(stream, "error", json!({"message": err}));
                return;
            }
            if let Some(tok) = ev.token {
                if ttft_ms.is_none() {
                    ttft_ms = Some(started.elapsed().as_secs_f64() * 1000.0);
                }
                output_tokens += 1;
                if state.tokenizer.is_eos(tok) {
                    saw_eos = true;
                    guard.cancel_now();
                    break;
                } else {
                    chunks.clear();
                    let stop_hit = match parser.push_token(&state.tokenizer, tok, &mut chunks) {
                        Ok(hit) => hit,
                        Err(e) => {
                            let _ = send_ev(stream, "error", json!({"message": e}));
                            return;
                        }
                    };
                    if !emit_resp_chunks(stream, &chunks) {
                        return;
                    }
                    if stop_hit {
                        stopped_by_seq = true;
                        guard.cancel_now();
                        break;
                    }
                }
            }
            if ev.finished {
                break;
            }
        }
        if !stopped_by_seq {
            chunks.clear();
            let _ = parser.finish(&state.tokenizer, &mut chunks);
            if !emit_resp_chunks(stream, &chunks) {
                return;
            }
        }
        if !close_reasoning(stream, &mut send_ev, &mut reason_item_id, &mut reason_acc, &mut output_items)
            || !close_message(stream, &mut send_ev, &mut msg_item_id, &mut text_acc, &mut output_items)
        {
            return;
        }
        let status = if !saw_tools && !saw_eos && parser.matched_stop.is_none() {
            "incomplete"
        } else {
            "completed"
        };
        let done_event = if status == "incomplete" {
            "response.incomplete"
        } else {
            "response.completed"
        };
        let used_thinking = output_items.iter().any(|i| i["type"] == "reasoning");
        let usage = responses_usage_json(prompt_tokens, cached_tokens, output_tokens);
        let _ = send_ev(
            stream,
            done_event,
            json!({"response": base_resp(status, Value::Array(output_items), Some(usage))}),
        );
        state.finish_request(
            &resp_id,
            cache_lookup.disk_tokens,
            RequestLog {
                method: "POST",
                path: "/v1/responses",
                status: 200,
                stream: true,
                prompt_tokens,
                cached_tokens,
                miss_lcp: cache_lookup.miss_lcp,
                miss_cached_len: cache_lookup.miss_cached_len,
                output_tokens,
                elapsed_ms: started.elapsed().as_secs_f64() * 1000.0,
                ttft_ms,
                used_thinking,
                used_tools: saw_tools,
            },
        );
        return;
    }

    // Non-streaming OpenAI Responses API response
    let mut output_tokens = 0usize;
    let mut ttft_ms: Option<f64> = None;
    let mut saw_eos = false;
    let mut think_out = String::new();
    let mut text_out = String::new();
    let mut tool_calls: Vec<ToolCall> = Vec::new();
    let mut chunks = Vec::new();
    let mut stopped_by_seq = false;
    let mut completed = false;

    loop {
        let ev = match recv_token_or_disconnect(&rx, stream, None, |_| true) {
            RecvPoll::Event(ev) => ev,
            RecvPoll::PeerDisconnected => return,
            RecvPoll::Disconnected => break,
        };
        if ev.finished {
            guard.disarm();
        }
        if let Some(err) = ev.error {
            openai_error(stream, 500, "Internal Server Error", "server_error", &err);
            return;
        }
        if let Some(tok) = ev.token {
            if ttft_ms.is_none() {
                ttft_ms = Some(started.elapsed().as_secs_f64() * 1000.0);
            }
            output_tokens += 1;
            if state.tokenizer.is_eos(tok) {
                saw_eos = true;
                completed = true;
                guard.cancel_now();
                break;
            } else {
                chunks.clear();
                let stop_hit = match parser.push_token(&state.tokenizer, tok, &mut chunks) {
                    Ok(hit) => hit,
                    Err(e) => {
                        openai_error(stream, 500, "Internal Server Error", "server_error", &e);
                        return;
                    }
                };
                collect_chunks(&chunks, &mut think_out, &mut text_out, &mut tool_calls);
                if stop_hit {
                    stopped_by_seq = true;
                    completed = true;
                    guard.cancel_now();
                    break;
                }
            }
        }
        if ev.finished {
            completed = true;
            break;
        }
    }
    if !completed {
        openai_error(
            stream,
            503,
            "Service Unavailable",
            "server_error",
            "inference engine closed stream unexpectedly",
        );
        return;
    }
    if !stopped_by_seq {
        chunks.clear();
        let _ = parser.finish(&state.tokenizer, &mut chunks);
        collect_chunks(&chunks, &mut think_out, &mut text_out, &mut tool_calls);
    }
    apply_harness_postprocess(
        state.harness.as_ref(),
        &mut think_out,
        &mut text_out,
        &mut tool_calls,
    );

    let used_thinking = !think_out.is_empty();
    let used_tools = !tool_calls.is_empty();
    let mut output_items = Vec::new();
    if used_thinking {
        output_items.push(json!({
            "id": format!("rs_{seq_num}_0"),
            "type": "reasoning",
            "status": "completed",
            "summary": [{"type": "summary_text", "text": think_out}]
        }));
    }
    if !text_out.is_empty() || tool_calls.is_empty() {
        output_items.push(json!({
            "id": format!("msg_{seq_num}_{}", output_items.len()),
            "type": "message",
            "status": "completed",
            "role": "assistant",
            "content": [{"type": "output_text", "text": text_out, "annotations": []}]
        }));
    }
    for (ti, tc) in tool_calls.into_iter().enumerate() {
        output_items.push(json!({
            "id": format!("fc_{seq_num}_{ti}"),
            "type": "function_call",
            "status": "completed",
            "call_id": tc.id,
            "name": tc.name,
            "arguments": tc.arguments_json
        }));
    }
    let status = if !used_tools && !saw_eos && parser.matched_stop.is_none() {
        "incomplete"
    } else {
        "completed"
    };
    let incomplete_details = if status == "incomplete" {
        json!({"reason": "max_output_tokens"})
    } else {
        Value::Null
    };
    write_json_response(
        stream,
        200,
        "OK",
        &json!({
            "id": resp_id,
            "object": "response",
            "created_at": created,
            "status": status,
            "incomplete_details": incomplete_details,
            "model": model,
            "output": output_items,
            "output_text": text_out,
            "usage": responses_usage_json(prompt_tokens, cached_tokens, output_tokens)
        }),
    );
    state.finish_request(
        &resp_id,
        cache_lookup.disk_tokens,
        RequestLog {
            method: "POST",
            path: "/v1/responses",
            status: 200,
            stream: false,
            prompt_tokens,
            cached_tokens,
            miss_lcp: cache_lookup.miss_lcp,
            miss_cached_len: cache_lookup.miss_cached_len,
            output_tokens,
            elapsed_ms: started.elapsed().as_secs_f64() * 1000.0,
            ttft_ms,
            used_thinking,
            used_tools,
        },
    );
}

fn emit_openai_sse_chunks(
    stream: &mut TcpStream,
    req_id: &str,
    created: u64,
    model: &str,
    chunks: &[OutputChunk],
    tool_idx: &mut usize,
    harness: &dyn Harness,
) -> bool {
    for ch in chunks {
        match ch {
            OutputChunk::Thinking(t) => {
                let mut payload = json!({
                    "id": req_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model,
                    "choices": [{"index": 0, "delta": {"reasoning_content": t}, "finish_reason": null}]
                });
                harness.format_openai_sse_chunk(&mut payload);
                if write_sse_data(stream, &payload.to_string()).is_err() {
                    return false;
                }
            }
            OutputChunk::Text(t) => {
                let mut payload = json!({
                    "id": req_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model,
                    "choices": [{"index": 0, "delta": {"content": t}, "finish_reason": null}]
                });
                harness.format_openai_sse_chunk(&mut payload);
                if write_sse_data(stream, &payload.to_string()).is_err() {
                    return false;
                }
            }
            OutputChunk::ToolCall(tc) => {
                let idx = *tool_idx;
                *tool_idx += 1;
                let mut norm = HarnessToolCall {
                    id: tc.id.clone(),
                    name: tc.name.clone(),
                    arguments_json: tc.arguments_json.clone(),
                };
                harness.normalize_tool_call(&mut norm, idx + 1);
                // Standard OpenAI SSE two-step tool call delta: header then arguments.
                let mut head = json!({
                    "id": req_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model,
                    "choices": [{
                        "index": 0,
                        "delta": {
                            "tool_calls": [{
                                "index": idx,
                                "id": norm.id,
                                "type": "function",
                                "function": {"name": norm.name, "arguments": ""}
                            }]
                        },
                        "finish_reason": null
                    }]
                });
                harness.format_openai_sse_chunk(&mut head);
                if write_sse_data(stream, &head.to_string()).is_err() {
                    return false;
                }
                let mut args = json!({
                    "id": req_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model,
                    "choices": [{
                        "index": 0,
                        "delta": {
                            "tool_calls": [{
                                "index": idx,
                                "function": {"arguments": norm.arguments_json}
                            }]
                        },
                        "finish_reason": null
                    }]
                });
                harness.format_openai_sse_chunk(&mut args);
                if write_sse_data(stream, &args.to_string()).is_err() {
                    return false;
                }
            }
        }
    }
    true
}

fn collect_chunks(
    chunks: &[OutputChunk],
    think_out: &mut String,
    text_out: &mut String,
    tool_calls: &mut Vec<ToolCall>,
) {
    for ch in chunks {
        match ch {
            OutputChunk::Thinking(t) => think_out.push_str(t),
            OutputChunk::Text(t) => text_out.push_str(t),
            OutputChunk::ToolCall(tc) => tool_calls.push(tc.clone()),
        }
    }
}

// ---- OpenAI: POST /v1/completions ----

fn handle_openai_completions(stream: &mut TcpStream, body: &[u8], state: &SharedState) {
    let val: Value = match serde_json::from_slice(body) {
        Ok(v) => v,
        Err(e) => {
            openai_error(stream, 400, "Bad Request", "invalid_request_error", &format!("invalid JSON: {e}"));
            return;
        }
    };
    let prompt_str = match val.get("prompt") {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(a)) if a.len() == 1 && a[0].is_string() => {
            a[0].as_str().unwrap().to_owned()
        }
        _ => {
            openai_error(stream, 400, "Bad Request", "invalid_request_error", "missing or invalid 'prompt' string");
            return;
        }
    };
    let prompt_ids = match state.tokenizer.encode_plain(&prompt_str) {
        Ok(ids) if !ids.is_empty() => ids,
        Ok(_) => {
            openai_error(stream, 400, "Bad Request", "invalid_request_error", "'prompt' produced zero tokens");
            return;
        }
        Err(e) => {
            openai_error(stream, 400, "Bad Request", "invalid_request_error", &e);
            return;
        }
    };
    let model = val
        .get("model")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .unwrap_or(&state.config.model_name)
        .to_owned();
    let max_tokens = match parse_max_tokens(&val, &["max_tokens"], state.max_model_len, state.max_model_len) {
        Ok(n) => n,
        Err(e) => {
            openai_error(stream, 400, "Bad Request", "invalid_request_error", &e);
            return;
        }
    };
    let stop_seqs = parse_stop_strings(val.get("stop"));
    let do_stream = val.get("stream").and_then(Value::as_bool).unwrap_or(false);
    let include_usage = val
        .get("stream_options")
        .and_then(|o| o.get("include_usage"))
        .and_then(Value::as_bool)
        .unwrap_or_else(|| state.harness.always_include_stream_usage());

    let seq_num = state.next_id();
    let req_id = format!("cmpl-{seq_num}");
    let controls = match state.generation_controls(&val, &[], &RenderOptions::default(), false) {
        Ok(c) => c,
        Err(e) => {
            openai_error(stream, 400, "Bad Request", "invalid_request_error", &e);
            return;
        }
    };
    let prompt_tokens = prompt_ids.len();
    let started = Instant::now();
    let (cache_lookup, rx) = match state.submit(
        stream,
        req_id.clone(),
        "POST",
        "/v1/completions",
        do_stream,
        prompt_ids,
        Vec::new(),
        None,
        max_tokens,
        controls,
    ) {
        Ok(v) => v,
        Err(e) => {
            if e == "client disconnected" {
                return;
            }
            if e.contains("inference engine stopped") {
                openai_error(stream, 503, "Service Unavailable", "server_error", &e);
            } else {
                openai_error(stream, 400, "Bad Request", "invalid_request_error", &e);
            }
            return;
        }
    };
    let mut guard = ActiveRequestGuard::new(state, req_id.clone());
    let cached_tokens = cache_lookup.cached_tokens;
    let mut parser = StreamParser::new(format!("{seq_num}"), stop_seqs, None, false);
    let created = unix_now();

    if do_stream {
        if write_sse_headers(stream).is_err() {
            return;
        }
        let mut completion_tokens = 0usize;
        let mut ttft_ms: Option<f64> = None;
        let mut saw_eos = false;
        let mut chunks = Vec::new();
        let mut stopped_by_seq = false;

        loop {
            let ev = match recv_token_or_disconnect(
                &rx,
                stream,
                Some(Duration::from_secs(15)),
                |s| s.write_all(b": keepalive\n\n").is_ok() && s.flush().is_ok(),
            ) {
                RecvPoll::Event(ev) => ev,
                RecvPoll::PeerDisconnected => return,
                RecvPoll::Disconnected => {
                    let _ = write_sse_data(
                        stream,
                        &json!({"error": {"message": "inference engine closed stream unexpectedly", "type": "server_error"}}).to_string(),
                    );
                    let _ = write_sse_data(stream, "[DONE]");
                    return;
                }
            };
            if ev.finished {
                guard.disarm();
            }
            if let Some(err) = ev.error {
                let _ = write_sse_data(stream, &json!({"error": {"message": err, "type": "server_error"}}).to_string());
                let _ = write_sse_data(stream, "[DONE]");
                return;
            }
            if let Some(tok) = ev.token {
                if ttft_ms.is_none() {
                    ttft_ms = Some(started.elapsed().as_secs_f64() * 1000.0);
                }
                completion_tokens += 1;
                if state.tokenizer.is_eos(tok) {
                    saw_eos = true;
                    guard.cancel_now();
                    break;
                } else {
                    chunks.clear();
                    let stop_hit = match parser.push_token(&state.tokenizer, tok, &mut chunks) {
                        Ok(hit) => hit,
                        Err(e) => {
                            let _ = write_sse_data(stream, &json!({"error": {"message": e, "type": "server_error"}}).to_string());
                            let _ = write_sse_data(stream, "[DONE]");
                            return;
                        }
                    };
                    for ch in &chunks {
                        if let OutputChunk::Text(t) = ch {
                            let p = json!({
                                "id": req_id, "object": "text_completion", "created": created, "model": model,
                                "choices": [{"index": 0, "text": t, "finish_reason": null}]
                            });
                            if write_sse_data(stream, &p.to_string()).is_err() {
                                return;
                            }
                        }
                    }
                    if stop_hit {
                        stopped_by_seq = true;
                        guard.cancel_now();
                        break;
                    }
                }
            }
            if ev.finished {
                break;
            }
        }
        if !stopped_by_seq {
            chunks.clear();
            let _ = parser.finish(&state.tokenizer, &mut chunks);
            for ch in &chunks {
                if let OutputChunk::Text(t) = ch {
                    let p = json!({
                        "id": req_id, "object": "text_completion", "created": created, "model": model,
                        "choices": [{"index": 0, "text": t, "finish_reason": null}]
                    });
                    if write_sse_data(stream, &p.to_string()).is_err() {
                        return;
                    }
                }
            }
        }
        let finish_reason = if saw_eos || parser.matched_stop.is_some() {
            "stop"
        } else {
            "length"
        };
        let end = json!({
            "id": req_id, "object": "text_completion", "created": created, "model": model,
            "choices": [{"index": 0, "text": "", "finish_reason": finish_reason}]
        });
        let _ = write_sse_data(stream, &end.to_string());
        if include_usage {
            let usage_chunk = json!({
                "id": req_id,
                "object": "text_completion",
                "created": created,
                "model": model,
                "choices": [],
                "usage": openai_usage_json(prompt_tokens, cached_tokens, completion_tokens)
            });
            let _ = write_sse_data(stream, &usage_chunk.to_string());
        }
        let _ = write_sse_data(stream, "[DONE]");
        state.finish_request(
            &req_id,
            cache_lookup.disk_tokens,
            RequestLog {
                method: "POST",
                path: "/v1/completions",
                status: 200,
                stream: true,
                prompt_tokens,
                cached_tokens,
                miss_lcp: cache_lookup.miss_lcp,
                miss_cached_len: cache_lookup.miss_cached_len,
                output_tokens: completion_tokens,
                elapsed_ms: started.elapsed().as_secs_f64() * 1000.0,
                ttft_ms,
                used_thinking: false,
                used_tools: false,
            },
        );
        return;
    }

    let mut completion_tokens = 0usize;
    let mut ttft_ms: Option<f64> = None;
    let mut saw_eos = false;
    let mut text_out = String::new();
    let mut chunks = Vec::new();
    let mut stopped_by_seq = false;
    let mut completed = false;
    loop {
        let ev = match recv_token_or_disconnect(&rx, stream, None, |_| true) {
            RecvPoll::Event(ev) => ev,
            RecvPoll::PeerDisconnected => return,
            RecvPoll::Disconnected => break,
        };
        if ev.finished {
            guard.disarm();
        }
        if let Some(err) = ev.error {
            openai_error(stream, 500, "Internal Server Error", "server_error", &err);
            return;
        }
        if let Some(tok) = ev.token {
            if ttft_ms.is_none() {
                ttft_ms = Some(started.elapsed().as_secs_f64() * 1000.0);
            }
            completion_tokens += 1;
            if state.tokenizer.is_eos(tok) {
                saw_eos = true;
                completed = true;
                guard.cancel_now();
                break;
            } else {
                chunks.clear();
                let stop_hit = match parser.push_token(&state.tokenizer, tok, &mut chunks) {
                    Ok(hit) => hit,
                    Err(e) => {
                        openai_error(stream, 500, "Internal Server Error", "server_error", &e);
                        return;
                    }
                };
                for ch in &chunks {
                    if let OutputChunk::Text(t) = ch {
                        text_out.push_str(t);
                    }
                }
                if stop_hit {
                    stopped_by_seq = true;
                    completed = true;
                    guard.cancel_now();
                    break;
                }
            }
        }
        if ev.finished {
            completed = true;
            break;
        }
    }
    if !completed {
        openai_error(
            stream,
            503,
            "Service Unavailable",
            "server_error",
            "inference engine closed stream unexpectedly",
        );
        return;
    }
    if !stopped_by_seq {
        chunks.clear();
        let _ = parser.finish(&state.tokenizer, &mut chunks);
        for ch in &chunks {
            if let OutputChunk::Text(t) = ch {
                text_out.push_str(t);
            }
        }
    }
    let finish_reason = if saw_eos || parser.matched_stop.is_some() {
        "stop"
    } else {
        "length"
    };
    write_json_response(
        stream,
        200,
        "OK",
        &json!({
            "id": req_id,
            "object": "text_completion",
            "created": created,
            "model": model,
            "choices": [{
                "index": 0,
                "text": text_out,
                "finish_reason": finish_reason
            }],
            "usage": openai_usage_json(prompt_tokens, cached_tokens, completion_tokens)
        }),
    );
    state.finish_request(
        &req_id,
        cache_lookup.disk_tokens,
        RequestLog {
            method: "POST",
            path: "/v1/completions",
            status: 200,
            stream: false,
            prompt_tokens,
            cached_tokens,
            miss_lcp: cache_lookup.miss_lcp,
            miss_cached_len: cache_lookup.miss_cached_len,
            output_tokens: completion_tokens,
            elapsed_ms: started.elapsed().as_secs_f64() * 1000.0,
            ttft_ms,
            used_thinking: false,
            used_tools: false,
        },
    );
}

// ---- Anthropic: POST /v1/messages/count_tokens ----

fn handle_anthropic_count_tokens(stream: &mut TcpStream, body: &[u8], state: &SharedState) {
    let val: Value = match serde_json::from_slice(body) {
        Ok(v) => v,
        Err(e) => {
            anthropic_error(stream, 400, "Bad Request", "invalid_request_error", &format!("invalid JSON: {e}"));
            return;
        }
    };
    let allow_images = state.vision_config.is_some();
    let allow_local = state.allow_local_images();
    let (mut messages, raw_images) = match parse_anthropic_messages_with_images(
        &val,
        allow_images,
        allow_local,
        state.tokenizer.order_qwen4_tools,
    ) {
        Ok(m) => m,
        Err(e) => {
            anthropic_error(stream, 400, "Bad Request", "invalid_request_error", &e);
            return;
        }
    };
    apply_harness_prepare(
        state.harness.as_ref(),
        &mut messages,
        HarnessProtocol::AnthropicMessages,
    );
    let stub_images: Vec<EncodedImage> = if let Some(vc) = state.vision_config.as_ref() {
        let mut stubs = Vec::with_capacity(raw_images.len());
        for raw in &raw_images {
            let (_, sw, sh) = match decode_and_resize_rgb(raw, 0, 0) {
                Ok(v) => v,
                Err(e) => {
                    anthropic_error(stream, 400, "Bad Request", "invalid_request_error", &e);
                    return;
                }
            };
            let (th, tw) = match smart_resize(sh, sw, vc.factor(), vc.min_pixels, vc.max_pixels) {
                Ok(v) => v,
                Err(e) => {
                    anthropic_error(stream, 400, "Bad Request", "invalid_request_error", &e);
                    return;
                }
            };
            let gh = (th as usize) / vc.patch_size;
            let gw = (tw as usize) / vc.patch_size;
            let n_tokens = (gh / vc.spatial_merge_size) * (gw / vc.spatial_merge_size);
            stubs.push(EncodedImage {
                hash: 0,
                grid_thw: [1, gh as u32, gw as u32],
                n_tokens,
                out_hidden: vc.out_hidden_size,
                embeds: Arc::new(Vec::new()),
            });
        }
        stubs
    } else {
        Vec::new()
    };
    let tools = parse_anthropic_tools(val.get("tools"));
    let effort = resolve_anthropic_effort(&val, &state.config.default_thinking);
    let opts = anthropic_render_options(val.get("tool_choice"), &val);
    match state.tokenizer.render_chat_multimodal(
        &messages,
        &tools,
        effort,
        &opts,
        state.vision_config.as_ref(),
        &stub_images,
    ) {
        Ok((ids, _, _, _)) => write_json_response(stream, 200, "OK", &json!({"input_tokens": ids.len()})),
        Err(e) => anthropic_error(stream, 400, "Bad Request", "invalid_request_error", &e),
    }
}

// ---- Anthropic: POST /v1/messages ----

#[derive(Clone, Copy, PartialEq, Eq)]
enum AnthropicBlock {
    None,
    Thinking(usize),
    Text(usize),
}

struct AnthropicSseState {
    open: AnthropicBlock,
    next_idx: usize,
    saw_tool_use: bool,
}

impl AnthropicSseState {
    fn new() -> Self {
        Self {
            open: AnthropicBlock::None,
            next_idx: 0,
            saw_tool_use: false,
        }
    }

    fn close_current(&mut self, stream: &mut TcpStream) -> bool {
        let (idx, is_thinking) = match self.open {
            AnthropicBlock::None => return true,
            AnthropicBlock::Thinking(i) => (i, true),
            AnthropicBlock::Text(i) => (i, false),
        };
        self.open = AnthropicBlock::None;
        if is_thinking {
            if write_anthropic_sse(
                stream,
                "content_block_delta",
                &json!({
                    "type": "content_block_delta",
                    "index": idx,
                    "delta": {"type": "signature_delta", "signature": "inferrax-local"}
                }),
            )
            .is_err()
            {
                return false;
            }
        }
        write_anthropic_sse(
            stream,
            "content_block_stop",
            &json!({"type": "content_block_stop", "index": idx}),
        )
        .is_ok()
    }

    fn emit(&mut self, stream: &mut TcpStream, chunks: &[OutputChunk], harness: &dyn Harness) -> bool {
        for ch in chunks {
            match ch {
                OutputChunk::Thinking(t) => {
                    if t.is_empty() {
                        continue;
                    }
                    let idx = match self.open {
                        AnthropicBlock::Thinking(i) => i,
                        _ => {
                            if !self.close_current(stream) {
                                return false;
                            }
                            let i = self.next_idx;
                            self.next_idx += 1;
                            self.open = AnthropicBlock::Thinking(i);
                            if write_anthropic_sse(
                                stream,
                                "content_block_start",
                                &json!({
                                    "type": "content_block_start",
                                    "index": i,
                                    "content_block": {"type": "thinking", "thinking": ""}
                                }),
                            )
                            .is_err()
                            {
                                return false;
                            }
                            i
                        }
                    };
                    if write_anthropic_sse(
                        stream,
                        "content_block_delta",
                        &json!({
                            "type": "content_block_delta",
                            "index": idx,
                            "delta": {"type": "thinking_delta", "thinking": t}
                        }),
                    )
                    .is_err()
                    {
                        return false;
                    }
                }
                OutputChunk::Text(t) => {
                    if t.is_empty() {
                        continue;
                    }
                    let idx = match self.open {
                        AnthropicBlock::Text(i) => i,
                        _ => {
                            if !self.close_current(stream) {
                                return false;
                            }
                            let i = self.next_idx;
                            self.next_idx += 1;
                            self.open = AnthropicBlock::Text(i);
                            if write_anthropic_sse(
                                stream,
                                "content_block_start",
                                &json!({
                                    "type": "content_block_start",
                                    "index": i,
                                    "content_block": {"type": "text", "text": ""}
                                }),
                            )
                            .is_err()
                            {
                                return false;
                            }
                            i
                        }
                    };
                    if write_anthropic_sse(
                        stream,
                        "content_block_delta",
                        &json!({
                            "type": "content_block_delta",
                            "index": idx,
                            "delta": {"type": "text_delta", "text": t}
                        }),
                    )
                    .is_err()
                    {
                        return false;
                    }
                }
                OutputChunk::ToolCall(tc) => {
                    if !self.close_current(stream) {
                        return false;
                    }
                    let i = self.next_idx;
                    self.next_idx += 1;
                    self.saw_tool_use = true;
                    let mut norm = HarnessToolCall {
                        id: tc.id.clone(),
                        name: tc.name.clone(),
                        arguments_json: tc.arguments_json.clone(),
                    };
                    harness.normalize_tool_call(&mut norm, i + 1);
                    if write_anthropic_sse(
                        stream,
                        "content_block_start",
                        &json!({
                            "type": "content_block_start",
                            "index": i,
                            "content_block": {
                                "type": "tool_use",
                                "id": norm.id,
                                "name": norm.name,
                                "input": {}
                            }
                        }),
                    )
                    .is_err()
                    {
                        return false;
                    }
                    let partial_json = normalize_anthropic_tool_input_json(&norm.arguments_json);
                    if write_anthropic_sse(
                        stream,
                        "content_block_delta",
                        &json!({
                            "type": "content_block_delta",
                            "index": i,
                            "delta": {
                                "type": "input_json_delta",
                                "partial_json": partial_json
                            }
                        }),
                    )
                    .is_err()
                    {
                        return false;
                    }
                    if write_anthropic_sse(
                        stream,
                        "content_block_stop",
                        &json!({"type": "content_block_stop", "index": i}),
                    )
                    .is_err()
                    {
                        return false;
                    }
                }
            }
        }
        true
    }
}

fn normalize_anthropic_tool_input_json(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return "{}".to_owned();
    }
    match serde_json::from_str::<Value>(trimmed) {
        Ok(Value::Object(map)) => Value::Object(map).to_string(),
        Ok(other) => json!({"value": other}).to_string(),
        Err(_) => json!({"raw": raw}).to_string(),
    }
}

fn handle_anthropic_messages(stream: &mut TcpStream, body: &[u8], state: &SharedState) {
    let val: Value = match serde_json::from_slice(body) {
        Ok(v) => v,
        Err(e) => {
            anthropic_error(stream, 400, "Bad Request", "invalid_request_error", &format!("invalid JSON: {e}"));
            return;
        }
    };
    let allow_images = state.vision_config.is_some();
    let allow_local = state.allow_local_images();
    let (mut messages, raw_images) = match parse_anthropic_messages_with_images(
        &val,
        allow_images,
        allow_local,
        state.tokenizer.order_qwen4_tools,
    ) {
        Ok(m) => m,
        Err(e) => {
            anthropic_error(stream, 400, "Bad Request", "invalid_request_error", &e);
            return;
        }
    };
    apply_harness_prepare(
        state.harness.as_ref(),
        &mut messages,
        HarnessProtocol::AnthropicMessages,
    );
    let encoded_images = match state.encode_images(raw_images) {
        Ok(imgs) => imgs,
        Err(e) => {
            anthropic_error(stream, 400, "Bad Request", "invalid_request_error", &e);
            return;
        }
    };
    let tools = parse_anthropic_tools(val.get("tools"));
    let effort = resolve_anthropic_effort(&val, &state.config.default_thinking);
    let opts = anthropic_render_options(val.get("tool_choice"), &val);
    let has_cache_control = anthropic_has_cache_control(&val);
    let cache_enabled = state.config.prefix_cache_entries > 0 || state.disk_dir.is_some();
    let (prompt_ids, initial_think_close, checkpoints, multimodal) = match state
        .tokenizer
        .render_chat_multimodal(
            &messages,
            &tools,
            effort,
            &opts,
            state.vision_config.as_ref(),
            &encoded_images,
        ) {
        Ok(v) => v,
        Err(e) => {
            anthropic_error(stream, 400, "Bad Request", "invalid_request_error", &e);
            return;
        }
    };
    let model = val
        .get("model")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .unwrap_or(&state.config.model_name)
        .to_owned();
    let max_tokens = match parse_max_tokens(&val, &["max_tokens"], state.max_model_len, state.max_model_len) {
        Ok(n) => n,
        Err(e) => {
            anthropic_error(stream, 400, "Bad Request", "invalid_request_error", &e);
            return;
        }
    };
    let stop_seqs = parse_stop_strings(val.get("stop_sequences"));
    let do_stream = val.get("stream").and_then(Value::as_bool).unwrap_or(false);

    let seq_num = state.next_id();
    let req_id = format!("msg_{seq_num:012}");
    let controls = match state.generation_controls(&val, &tools, &opts, initial_think_close.is_some()) {
        Ok(c) => c,
        Err(e) => {
            anthropic_error(stream, 400, "Bad Request", "invalid_request_error", &e);
            return;
        }
    };
    let input_tokens = prompt_ids.len();
    let started = Instant::now();
    let (cache_lookup, rx) = match state.submit(
        stream,
        req_id.clone(),
        "POST",
        "/v1/messages",
        do_stream,
        prompt_ids,
        checkpoints,
        multimodal,
        max_tokens,
        controls,
    ) {
        Ok(v) => v,
        Err(e) => {
            if e == "client disconnected" {
                return;
            }
            if e.contains("inference engine stopped") {
                anthropic_error(stream, 503, "Service Unavailable", "overloaded_error", &e);
            } else {
                anthropic_error(stream, 400, "Bad Request", "invalid_request_error", &e);
            }
            return;
        }
    };
    let mut guard = ActiveRequestGuard::new(state, req_id.clone());
    let cached_tokens = cache_lookup.cached_tokens;
    let mut parser = StreamParser::new(format!("{seq_num}"), stop_seqs, initial_think_close, true);
    parser.set_tools(&tools);

    if do_stream {
        if write_sse_headers(stream).is_err() {
            return;
        }
        let msg_start = json!({
            "type": "message_start",
            "message": {
                "id": req_id,
                "type": "message",
                "role": "assistant",
                "model": model,
                "content": [],
                "stop_reason": null,
                "stop_sequence": null,
                "usage": anthropic_usage_json(input_tokens, cached_tokens, 0, has_cache_control, cache_enabled)
            }
        });
        if write_anthropic_sse(stream, "message_start", &msg_start).is_err()
            || write_anthropic_sse(stream, "ping", &json!({"type": "ping"})).is_err()
        {
            return;
        }

        let mut sse = AnthropicSseState::new();
        let mut output_tokens = 0usize;
        let mut ttft_ms: Option<f64> = None;
        let mut saw_thinking = false;
        let mut saw_eos = false;
        let mut chunks = Vec::new();
        let mut stopped_by_seq = false;

        loop {
            let ev = match recv_token_or_disconnect(
                &rx,
                stream,
                Some(Duration::from_secs(15)),
                |s| write_anthropic_sse(s, "ping", &json!({"type": "ping"})).is_ok(),
            ) {
                RecvPoll::Event(ev) => ev,
                RecvPoll::PeerDisconnected => return,
                RecvPoll::Disconnected => {
                    let _ = write_anthropic_sse(
                        stream,
                        "error",
                        &json!({"type": "error", "error": {"type": "api_error", "message": "inference engine closed stream unexpectedly"}}),
                    );
                    return;
                }
            };
            if ev.finished {
                guard.disarm();
            }
            if let Some(err) = ev.error {
                let _ = write_anthropic_sse(
                    stream,
                    "error",
                    &json!({"type": "error", "error": {"type": "api_error", "message": err}}),
                );
                return;
            }
            if let Some(tok) = ev.token {
                if ttft_ms.is_none() {
                    ttft_ms = Some(started.elapsed().as_secs_f64() * 1000.0);
                }
                output_tokens += 1;
                if state.tokenizer.is_eos(tok) {
                    saw_eos = true;
                    guard.cancel_now();
                    break;
                } else {
                    chunks.clear();
                    let stop_hit = match parser.push_token(&state.tokenizer, tok, &mut chunks) {
                        Ok(hit) => hit,
                        Err(e) => {
                            let _ = write_anthropic_sse(
                                stream,
                                "error",
                                &json!({"type": "error", "error": {"type": "api_error", "message": e}}),
                            );
                            return;
                        }
                    };
                    if chunks.iter().any(|c| matches!(c, OutputChunk::Thinking(_))) {
                        saw_thinking = true;
                    }
                    if !sse.emit(stream, &chunks, state.harness.as_ref()) {
                        return;
                    }
                    if stop_hit {
                        stopped_by_seq = true;
                        guard.cancel_now();
                        break;
                    }
                }
            }
            if ev.finished {
                break;
            }
        }
        if !stopped_by_seq {
            chunks.clear();
            let _ = parser.finish(&state.tokenizer, &mut chunks);
            if chunks.iter().any(|c| matches!(c, OutputChunk::Thinking(_))) {
                saw_thinking = true;
            }
            if !sse.emit(stream, &chunks, state.harness.as_ref()) {
                return;
            }
        }
        if !sse.close_current(stream) {
            return;
        }
        if sse.next_idx == 0 {
            let _ = write_anthropic_sse(
                stream,
                "content_block_start",
                &json!({"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}),
            );
            let _ = write_anthropic_sse(
                stream,
                "content_block_stop",
                &json!({"type": "content_block_stop", "index": 0}),
            );
        }
        let (stop_reason, stop_seq) = if sse.saw_tool_use {
            ("tool_use", Value::Null)
        } else if let Some(seq) = parser.matched_stop.take() {
            ("stop_sequence", Value::String(seq))
        } else if saw_eos {
            ("end_turn", Value::Null)
        } else {
            ("max_tokens", Value::Null)
        };
        let _ = write_anthropic_sse(
            stream,
            "message_delta",
            &json!({
                "type": "message_delta",
                "delta": {
                    "stop_reason": stop_reason,
                    "stop_sequence": stop_seq
                },
                "usage": {
                    "output_tokens": output_tokens
                }
            }),
        );
        let _ = write_anthropic_sse(stream, "message_stop", &json!({"type": "message_stop"}));
        state.finish_request(
            &req_id,
            cache_lookup.disk_tokens,
            RequestLog {
                method: "POST",
                path: "/v1/messages",
                status: 200,
                stream: true,
                prompt_tokens: input_tokens,
                cached_tokens,
                miss_lcp: cache_lookup.miss_lcp,
                miss_cached_len: cache_lookup.miss_cached_len,
                output_tokens,
                elapsed_ms: started.elapsed().as_secs_f64() * 1000.0,
                ttft_ms,
                used_thinking: saw_thinking,
                used_tools: sse.saw_tool_use,
            },
        );
        return;
    }

    // Non-streaming Anthropic Messages response
    let mut output_tokens = 0usize;
    let mut ttft_ms: Option<f64> = None;
    let mut saw_eos = false;
    let mut think_out = String::new();
    let mut text_out = String::new();
    let mut tool_calls: Vec<ToolCall> = Vec::new();
    let mut chunks = Vec::new();
    let mut stopped_by_seq = false;
    let mut completed = false;

    loop {
        let ev = match recv_token_or_disconnect(&rx, stream, None, |_| true) {
            RecvPoll::Event(ev) => ev,
            RecvPoll::PeerDisconnected => return,
            RecvPoll::Disconnected => break,
        };
        if ev.finished {
            guard.disarm();
        }
        if let Some(err) = ev.error {
            anthropic_error(stream, 500, "Internal Server Error", "api_error", &err);
            return;
        }
        if let Some(tok) = ev.token {
            if ttft_ms.is_none() {
                ttft_ms = Some(started.elapsed().as_secs_f64() * 1000.0);
            }
            output_tokens += 1;
            if state.tokenizer.is_eos(tok) {
                saw_eos = true;
                completed = true;
                guard.cancel_now();
                break;
            } else {
                chunks.clear();
                let stop_hit = match parser.push_token(&state.tokenizer, tok, &mut chunks) {
                    Ok(hit) => hit,
                    Err(e) => {
                        anthropic_error(stream, 500, "Internal Server Error", "api_error", &e);
                        return;
                    }
                };
                collect_chunks(&chunks, &mut think_out, &mut text_out, &mut tool_calls);
                if stop_hit {
                    stopped_by_seq = true;
                    completed = true;
                    guard.cancel_now();
                    break;
                }
            }
        }
        if ev.finished {
            completed = true;
            break;
        }
    }
    if !completed {
        anthropic_error(
            stream,
            503,
            "Service Unavailable",
            "overloaded_error",
            "inference engine closed stream unexpectedly",
        );
        return;
    }
    if !stopped_by_seq {
        chunks.clear();
        let _ = parser.finish(&state.tokenizer, &mut chunks);
        collect_chunks(&chunks, &mut think_out, &mut text_out, &mut tool_calls);
    }
    apply_harness_postprocess(
        state.harness.as_ref(),
        &mut think_out,
        &mut text_out,
        &mut tool_calls,
    );

    let used_thinking = !think_out.is_empty();
    let mut content: Vec<Value> = Vec::new();
    if !think_out.is_empty() {
        content.push(json!({"type": "thinking", "thinking": think_out, "signature": "inferrax-local"}));
    }
    if !text_out.is_empty() || tool_calls.is_empty() {
        content.push(json!({"type": "text", "text": text_out}));
    }
    let saw_tool = !tool_calls.is_empty();
    for tc in tool_calls {
        let input = match serde_json::from_str::<Value>(&tc.arguments_json) {
            Ok(Value::Object(map)) => Value::Object(map),
            Ok(other) => json!({"value": other}),
            Err(_) => json!({"raw": tc.arguments_json}),
        };
        content.push(json!({
            "type": "tool_use",
            "id": tc.id,
            "name": tc.name,
            "input": input
        }));
    }
    let (stop_reason, stop_seq) = if saw_tool {
        ("tool_use", Value::Null)
    } else if let Some(seq) = parser.matched_stop.take() {
        ("stop_sequence", Value::String(seq))
    } else if saw_eos {
        ("end_turn", Value::Null)
    } else {
        ("max_tokens", Value::Null)
    };

    write_json_response(
        stream,
        200,
        "OK",
        &json!({
            "id": req_id,
            "type": "message",
            "role": "assistant",
            "model": model,
            "content": content,
            "stop_reason": stop_reason,
            "stop_sequence": stop_seq,
            "usage": anthropic_usage_json(input_tokens, cached_tokens, output_tokens, has_cache_control, cache_enabled)
        }),
    );
    state.finish_request(
        &req_id,
        cache_lookup.disk_tokens,
        RequestLog {
            method: "POST",
            path: "/v1/messages",
            status: 200,
            stream: false,
            prompt_tokens: input_tokens,
            cached_tokens,
            miss_lcp: cache_lookup.miss_lcp,
            miss_cached_len: cache_lookup.miss_cached_len,
            output_tokens,
            elapsed_ms: started.elapsed().as_secs_f64() * 1000.0,
            ttft_ms,
            used_thinking,
            used_tools: saw_tool,
        },
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shutting_down_one_engine_does_not_interrupt_another_prefill() {
        let queue = Arc::new(EngineQueue::new());
        let worker = Arc::clone(&queue);
        let (ready_tx, ready_rx) = mpsc::channel();
        let engine = thread::spawn(move || {
            let _close = worker.bind_engine();
            {
                let cancelled = AtomicBool::new(true);
                let _request = crate::enter_prefill_cancel(&cancelled);
                assert!(crate::interrupted());
            }
            let request = AtomicBool::new(false);
            let _request = crate::enter_prefill_cancel(&request);
            assert!(!crate::interrupted());
            ready_tx.send(()).unwrap();
            assert!(matches!(
                worker.wait_and_drain().as_slice(),
                [EngineMsg::Shutdown]
            ));
            assert!(crate::interrupted());
        });

        ready_rx.recv().unwrap();
        let request = AtomicBool::new(false);
        let _request = crate::enter_prefill_cancel(&request);
        queue.shutdown();
        engine.join().unwrap();
        assert!(!crate::interrupted());
    }

    #[test]
    fn parses_qwen_xml_and_json_tool_calls() {
        let mut seq = 0u64;
        let mut next_id = || {
            seq += 1;
            format!("toolu_{seq}")
        };
        let xml = "\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n";
        let calls = parse_tool_call_body(xml, &mut next_id);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "get_weather");
        let args: Value = serde_json::from_str(&calls[0].arguments_json).unwrap();
        assert_eq!(args["city"], "Paris");
        assert_eq!(args["days"], 3);

        let js = r#"{"name": "run_cmd", "arguments": {"cmd": "ls -la"}}"#;
        let calls2 = parse_tool_call_body(js, &mut next_id);
        assert_eq!(calls2.len(), 1);
        assert_eq!(calls2[0].name, "run_cmd");
        let args2: Value = serde_json::from_str(&calls2[0].arguments_json).unwrap();
        assert_eq!(args2["cmd"], "ls -la");
    }

    #[test]
    fn stream_parser_splits_thinking_text_tool_calls_and_stops() {
        let mut p = StreamParser::new("7".into(), vec!["STOP!".into()], Some("</think>"), true);
        let mut out = Vec::new();
        // Feed piece by piece across tag boundaries to test partial tag holdback.
        p.pending_text.push_str("step 1</thi");
        assert!(!p.drain(false, &mut out));
        p.pending_text.push_str("nk>Hello <tool_ca");
        assert!(!p.drain(false, &mut out));
        p.pending_text.push_str("ll><function=add><parameter=a>2</parameter><parameter=b>3</parameter></function></tool_call>done ST");
        assert!(!p.drain(false, &mut out));
        p.pending_text.push_str("OP!ignored tail");
        assert!(p.drain(false, &mut out));
        assert_eq!(p.matched_stop.as_deref(), Some("STOP!"));

        let mut think = String::new();
        let mut text = String::new();
        let mut tools = Vec::new();
        collect_chunks(&out, &mut think, &mut text, &mut tools);
        assert_eq!(think, "step 1");
        assert_eq!(text, "Hello done ");
        assert_eq!(tools.len(), 1);
        assert_eq!(tools[0].name, "add");
        let args: Value = serde_json::from_str(&tools[0].arguments_json).unwrap();
        assert_eq!(args["a"], 2);
        assert_eq!(args["b"], 3);
    }

    #[test]
    fn stream_parser_handles_mistral_think_thought_and_tool_calls() {
        // 1. Mistral [THINK]...[/THINK] + [TOOL_CALLS][{...}, {...}] across chunk boundaries
        let mut p = StreamParser::new("9".into(), Vec::new(), None, true);
        let mut out = Vec::new();
        p.pending_text.push_str("[THI");
        assert!(!p.drain(false, &mut out));
        p.pending_text.push_str("NK]plan A[/TH");
        assert!(!p.drain(false, &mut out));
        p.pending_text.push_str("INK]Calling [TOOL_CA");
        assert!(!p.drain(false, &mut out));
        p.pending_text.push_str(r#"LLS][{"name":"search","arguments":{"q":"rust [brackets]"}},{"name":"read","arguments":{"p":"a.rs"}}]"#);
        assert!(!p.drain(false, &mut out));
        p.pending_text.push_str(" <thought>re-check</thought>ok");
        assert!(!p.drain(true, &mut out));

        let mut think = String::new();
        let mut text = String::new();
        let mut tools = Vec::new();
        collect_chunks(&out, &mut think, &mut text, &mut tools);
        assert_eq!(think, "plan Are-check");
        assert_eq!(text, "Calling  ok");
        assert_eq!(tools.len(), 2);
        assert_eq!(tools[0].name, "search");
        assert_eq!(serde_json::from_str::<Value>(&tools[0].arguments_json).unwrap()["q"], "rust [brackets]");
        assert_eq!(tools[1].name, "read");

        // 2. Mistral v11 [TOOL_CALLS]name[ARGS]{...}
        let mut p2 = StreamParser::new("10".into(), Vec::new(), None, true);
        let mut out2 = Vec::new();
        p2.pending_text.push_str(r#"[TOOL_CALLS]calc[ARGS]{"expr":"6*7"}done"#);
        assert!(!p2.drain(true, &mut out2));
        let mut think2 = String::new();
        let mut text2 = String::new();
        let mut tools2 = Vec::new();
        collect_chunks(&out2, &mut think2, &mut text2, &mut tools2);
        assert_eq!(text2, "done");
        assert_eq!(tools2.len(), 1);
        assert_eq!(tools2[0].name, "calc");
        assert_eq!(serde_json::from_str::<Value>(&tools2[0].arguments_json).unwrap()["expr"], "6*7");
    }

    #[test]
    fn parses_tool_choice_response_format_and_cache_usage() {
        assert_eq!(parse_openai_tool_choice(Some(&json!("none"))), ToolChoice::None);
        assert_eq!(parse_openai_tool_choice(Some(&json!("required"))), ToolChoice::Required);
        assert_eq!(
            parse_openai_tool_choice(Some(&json!({"type": "function", "function": {"name": "foo"}}))),
            ToolChoice::Named("foo".into())
        );
        assert_eq!(parse_anthropic_tool_choice(Some(&json!({"type": "any"}))), ToolChoice::Required);
        assert_eq!(
            parse_anthropic_tool_choice(Some(&json!({"type": "tool", "name": "bar"}))),
            ToolChoice::Named("bar".into())
        );
        assert_eq!(
            parse_response_format(Some(&json!({"type": "json_object"}))),
            ResponseFormat::JsonObject
        );

        let u_miss_cc = anthropic_usage_json(100, 0, 12, true, true);
        assert_eq!(u_miss_cc["input_tokens"], 1);
        assert_eq!(u_miss_cc["cache_creation_input_tokens"], 99);
        assert_eq!(u_miss_cc["cache_read_input_tokens"], 0);

        let u_hit = anthropic_usage_json(120, 80, 10, true, true);
        assert_eq!(u_hit["input_tokens"], 40);
        assert_eq!(u_hit["cache_creation_input_tokens"], 0);
        assert_eq!(u_hit["cache_read_input_tokens"], 80);

        let oai = openai_usage_json(120, 80, 10);
        assert_eq!(oai["prompt_tokens"], 120);
        assert_eq!(oai["prompt_tokens_details"]["cached_tokens"], 80);
    }

    #[test]
    fn parses_anthropic_multi_block_history_with_tool_results() {
        let body = json!({
            "system": [{"type": "text", "text": "Be concise.", "cache_control": {"type": "ephemeral"}}],
            "messages": [
                {"role": "user", "content": [{"type": "text", "text": "What is 2+2?"}]},
                {"role": "assistant", "content": [
                    {"type": "thinking", "thinking": "call calc"},
                    {"type": "tool_use", "id": "toolu_1", "name": "calc", "input": {"expr": "2+2"}}
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "toolu_1", "content": "4"},
                    {"type": "text", "text": "Now answer."}
                ]}
            ]
        });
        assert!(anthropic_has_cache_control(&body));
        let msgs = parse_anthropic_messages(&body).unwrap();
        assert_eq!(msgs.len(), 5);
        assert_eq!(msgs[0].role, "system");
        assert_eq!(msgs[0].content, "Be concise.");
        assert_eq!(msgs[2].role, "assistant");
        assert_eq!(msgs[2].reasoning, "call calc");
        assert_eq!(msgs[2].tool_calls.len(), 1);
        assert_eq!(msgs[3].role, "tool");
        assert_eq!(msgs[3].content, "4");
        assert_eq!(msgs[4].role, "user");
        assert_eq!(msgs[4].content, "Now answer.");
    }

    #[test]
    fn resolves_openai_and_anthropic_reasoning_efforts() {
        assert_eq!(resolve_openai_effort(&json!({}), "high"), "high");
        assert_eq!(resolve_openai_effort(&json!({"reasoning_effort": "low"}), "high"), "low");
        assert_eq!(resolve_openai_effort(&json!({"reasoning_effort": "none"}), "high"), "off");
        assert_eq!(resolve_openai_effort(&json!({"reasoning": {"effort": "xhigh"}}), "high"), "xhigh");
        assert_eq!(resolve_openai_effort(&json!({"enable_thinking": false}), "high"), "off");
        assert_eq!(
            resolve_openai_effort(&json!({"chat_template_kwargs": {"enable_thinking": false}}), "high"),
            "off"
        );
        assert_eq!(
            resolve_anthropic_effort(&json!({"thinking": {"type": "disabled"}}), "high"),
            "off"
        );
        assert_eq!(
            resolve_anthropic_effort(&json!({"thinking": {"type": "enabled"}, "output_config": {"effort": "low"}}), "high"),
            "low"
        );
    }

    #[test]
    fn model_card_advertises_graded_think_efforts() {
        let on = build_model_card("m", 0, 32768, true, "high");
        assert_eq!(on["supports_reasoning"], json!(true));
        assert_eq!(on["supports_thinking_type"], json!("both"));
        assert_eq!(
            on["think_efforts"],
            json!({
                "support": true,
                "valid_efforts": ["low", "medium", "high", "xhigh"],
                "default_effort": "high"
            })
        );

        let off_default = build_model_card("m", 0, 32768, true, "off");
        assert_eq!(off_default["think_efforts"]["support"], json!(true));
        assert!(off_default["think_efforts"].get("default_effort").is_none());

        let no = build_model_card("m", 0, 32768, false, "high");
        assert_eq!(no["supports_reasoning"], json!(false));
        assert_eq!(no["supports_thinking_type"], json!("no"));
        assert_eq!(no["vision"], json!(false));
        assert_eq!(no["input_modalities"], json!(["text"]));
        assert!(no.get("think_efforts").is_none());
    }

    #[test]
    fn openai_and_anthropic_preserve_thinking_parts_and_deterministic_image_placeholders() {
        let body = json!({
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "What is in this screenshot?"},
                        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
                    ]
                },
                {
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": "image is omitted"},
                        {"type": "text", "text": "I cannot see images."}
                    ]
                }
            ]
        });
        let msgs = parse_openai_messages(&body).unwrap();
        assert_eq!(msgs.len(), 2);
        assert!(msgs[0].content.contains("What is in this screenshot?"));
        assert!(msgs[0].content.contains("[image omitted: inferrax is running in text-only mode]"));
        assert_eq!(msgs[1].reasoning, "image is omitted");
        assert_eq!(msgs[1].content, "I cannot see images.");

        // Same placeholder deterministically across Anthropic messages too:
        let anth = json!({
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"}},
                    {"type": "text", "text": "Describe."}
                ]
            }]
        });
        let amsgs = parse_anthropic_messages(&anth).unwrap();
        assert_eq!(
            amsgs[0].content,
            "[image omitted: inferrax is running in text-only mode]\nDescribe."
        );

        // Plain-text array parts preserve trailing newlines verbatim, while audio/video/document
        // parts normalize deterministically across OpenAI and Anthropic formats.
        assert_eq!(
            extract_text_content(Some(&json!([{"type": "text", "text": "line1\n"}]))),
            "line1\n"
        );
        let oai_mm = extract_text_content(Some(&json!([
            {"type": "text", "text": "Check these:"},
            {"type": "input_audio", "input_audio": {"data": "AA==", "format": "wav"}},
            {"type": "video_url", "video_url": {"url": "https://example.com/a.mp4"}},
            {"type": "file", "file": {"file_data": "PDF..."}},
            {"type": "text", "text": "Thanks."}
        ])));
        assert_eq!(
            oai_mm,
            "Check these:\n\
             [audio omitted: inferrax is running in text-only mode]\n\
             [video omitted: inferrax is running in text-only mode]\n\
             [document omitted: inferrax is running in text-only mode]\n\
             Thanks."
        );
        let anth_mm = parse_anthropic_messages(&json!({
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": "Check these:"},
                    {"type": "audio", "source": {"type": "base64", "data": "AA=="}},
                    {"type": "video", "source": {"type": "base64", "data": "BB=="}},
                    {"type": "document", "source": {"type": "base64", "media_type": "application/pdf", "data": "CC=="}},
                    {"type": "text", "text": "Thanks."}
                ]
            }]
        }))
        .unwrap();
        assert_eq!(anth_mm[0].content, oai_mm);
    }

    #[test]
    fn qwen4_resolves_parallel_text_results_before_rendering() {
        let mut body = json!({"messages": [
            {"role": "assistant", "tool_calls": [
                {"id": "z", "function": {"name": "first"}},
                {"id": "a", "function": {"name": "second"}}
            ]},
            {"role": "tool", "tool_call_id": "a", "content": "B"},
            {"role": "tool", "tool_call_id": "z", "content": "A"},
            {"role": "tool", "tool_call_id": "a", "content": "C"}
        ]});
        let results = |b: &Value, qwen4| {
            let (messages, images) = parse_openai_messages_with_images(b, true, true, qwen4).unwrap();
            let texts = messages.into_iter().skip(1).map(|m| m.content).collect::<Vec<_>>();
            (texts, images)
        };
        assert_eq!(results(&body, false).0, ["B", "A", "C"]);
        assert_eq!(results(&body, true).0, ["A", "B", "C"]);
        body["messages"][3]["tool_call_id"] = json!("unknown");
        assert_eq!(results(&body, true).0, ["B", "A", "C"]);
        body["messages"][3]["tool_call_id"] = json!("a");
        body["messages"][3]["content"] = json!([
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,SGVsbG8="}}
        ]);
        let (texts, images) = results(&body, true);
        assert_eq!(texts, ["B", "A", "\u{E000}IMG_0\u{E001}"]);
        assert_eq!(images.len(), 1);
        assert_eq!(images[0], b"Hello");
    }

    #[test]
    fn multimodal_image_extraction_and_vision_card() {
        let card = build_model_card_with_vision("qwen4", 0, 32768, true, "high", true);
        assert_eq!(card["vision"], json!(true));
        assert_eq!(card["multimodal"], json!(true));
        assert_eq!(card["input_modalities"], json!(["text", "image"]));
        assert_eq!(card["capabilities"]["vision"], json!(true));
        assert_eq!(card["capabilities"]["image"], json!(true));

        let oai = json!({
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,SGVsbG8="}},
                    {"type": "text", "text": "What is this?"}
                ]
            }]
        });
        let (msgs, imgs) = parse_openai_messages_with_images(&oai, true, true, false).unwrap();
        assert_eq!(imgs.len(), 1);
        assert_eq!(imgs[0], b"Hello");
        assert!(msgs[0].content.contains("\u{E000}IMG_0\u{E001}"));
        assert!(msgs[0].content.contains("What is this?"));

        let anth = json!({
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "V29ybGQ="}},
                    {"type": "text", "text": "Describe."}
                ]
            }]
        });
        let (amsgs, aimgs) = parse_anthropic_messages_with_images(&anth, true, true, false).unwrap();
        assert_eq!(aimgs.len(), 1);
        assert_eq!(aimgs[0], b"World");
        assert!(amsgs[0].content.contains("\u{E000}IMG_0\u{E001}"));

        // Remote http(s) URLs return a clear validation error.
        let remote = json!({
            "messages": [{
                "role": "user",
                "content": [{"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}]
            }]
        });
        assert!(parse_openai_messages_with_images(&remote, true, false, false).unwrap_err().contains("remote http(s)"));

        // Local file:// URLs are blocked when non-loopback (`allow_local_files = false`).
        let local = json!({
            "messages": [{
                "role": "user",
                "content": [{"type": "image_url", "image_url": {"url": "file:///etc/passwd"}}]
            }]
        });
        assert!(parse_openai_messages_with_images(&local, true, false, false).unwrap_err().contains("non-loopback"));
    }

    #[test]
    fn stream_parser_handles_split_xml_close_indentation_and_inkling2_tools() {
        // 1. Split `</tool_call>` across chunks + preserved indentation & JSON string param
        let mut p = StreamParser::new("42".into(), Vec::new(), None, true);
        p.set_tools(&[ToolSpec {
            name: "edit_file".into(),
            description: String::new(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "old_string": {"type": "string"},
                    "content": {"type": "string"},
                    "line": {"type": "integer"}
                }
            }),
        }]);
        let mut out = Vec::new();
        p.pending_text.push_str("<tool_call><function=edit_file><parameter=old_string>\n    let x = 1;\n</parameter><parameter=content>\n{\"a\": 1}\n</parameter><parameter=line>\n7\n</parameter></function></tool_");
        assert!(!p.drain(false, &mut out));
        p.pending_text.push_str("call>done");
        assert!(!p.drain(true, &mut out));
        let mut think = String::new();
        let mut text = String::new();
        let mut tools = Vec::new();
        collect_chunks(&out, &mut think, &mut text, &mut tools);
        assert_eq!(text, "done");
        assert_eq!(tools.len(), 1);
        let args: Value = serde_json::from_str(&tools[0].arguments_json).unwrap();
        assert_eq!(args["old_string"], "    let x = 1;");
        assert_eq!(args["content"], "{\"a\": 1}");
        assert_eq!(args["line"], 7);

        // 2. Inkling-2 `<|content_invoke_tool_json|>` with `"args"` key
        let mut p2 = StreamParser::new("43".into(), Vec::new(), None, true);
        let mut out2 = Vec::new();
        p2.pending_text.push_str(r#"read_file<|content_invoke_tool_json|>{"name":"read_file","args":{"path":"Cargo.toml"}}<|end_message|>ok"#);
        assert!(!p2.drain(true, &mut out2));
        let mut t2 = String::new();
        let mut x2 = String::new();
        let mut tc2 = Vec::new();
        collect_chunks(&out2, &mut t2, &mut x2, &mut tc2);
        assert_eq!(x2, "ok");
        assert_eq!(tc2.len(), 1);
        assert_eq!(tc2[0].name, "read_file");
        let a2: Value = serde_json::from_str(&tc2[0].arguments_json).unwrap();
        assert_eq!(a2["path"], "Cargo.toml");

        // 3. Responses API input & tool parser
        let req = json!({
            "instructions": "Be concise.",
            "input": [
                {"role": "user", "content": [{"type": "input_text", "text": "List files"}]},
                {"type": "function_call", "call_id": "call_1", "name": "ls", "arguments": "{\"path\":\".\"}"},
                {"type": "function_call_output", "call_id": "call_1", "output": "Cargo.toml"}
            ],
            "tools": [{"type": "function", "name": "ls", "description": "list", "parameters": {"type": "object"}}]
        });
        let (rmsgs, _) = parse_openai_responses_input(&req, false, false).unwrap();
        assert_eq!(rmsgs.len(), 4);
        assert_eq!(rmsgs[0].role, "system");
        assert_eq!(rmsgs[2].tool_calls.len(), 1);
        assert_eq!(rmsgs[3].role, "tool");
        let rtools = parse_openai_responses_tools(req.get("tools"));
        assert_eq!(rtools.len(), 1);
        assert_eq!(rtools[0].name, "ls");
    }

    #[test]
    fn qwen35_template_off_matches_jinja_and_stops_on_im_start() {
        let tok_json = json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [
                {"id": 0, "content": "<|im_start|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 1, "content": "<|im_end|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 2, "content": "<think>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 3, "content": "</think>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
            ],
            "normalizer": null,
            "pre_tokenizer": {"type": "WhitespaceSplit"},
            "post_processor": null,
            "decoder": null,
            "model": {
                "type": "WordLevel",
                "vocab": {
                    "<|im_start|>": 0, "<|im_end|>": 1, "<think>": 2, "</think>": 3,
                    "\n": 4, "\n\n": 5, "system": 6, "user": 7, "assistant": 8, "hello": 9, "world": 10
                },
                "unk_token": "hello"
            }
        });
        let dir = std::env::temp_dir().join(format!("inferrax-q35-tpl-{}", std::process::id()));
        let compat = dir.join("tokenizer-compat");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&compat).unwrap();
        // Also verifies tokenizer-compat/tokenizer.json fallback when root tokenizer.json is absent.
        std::fs::write(compat.join("tokenizer.json"), tok_json.to_string()).unwrap();

        let ct = ChatTokenizer::load(&dir, "qwen3_5", vec![1]).unwrap();
        assert_eq!(ct.kind, TemplateKind::Qwen35);
        assert!(ct.is_eos(0), "<|im_start|> must stop generation");
        assert!(ct.is_eos(1), "<|im_end|> must stop generation");

        let msgs = vec![ChatMessage {
            role: "user".into(),
            content: "hello".into(),
            reasoning: String::new(),
            tool_calls: Vec::new(),
            name: None,
            tool_call_id: None,
        }];
        let (ids_off, think_off, _) = ct.render_chat(&msgs, &[], "off", &RenderOptions::default()).unwrap();
        assert_eq!(think_off, None);
        let decoded_off = ct.decode_ids(&ids_off).unwrap();
        assert!(!decoded_off.contains("Reasoning effort"), "qwen3_5 must not emit Qwen4 effort header: {decoded_off}");
        // Must end with <think>, "\n\n", </think>, "\n\n" (Wait: WhitespaceSplit drops \n -> let's verify <think> .. </think>!).
        assert!(ids_off.contains(&2) && ids_off.contains(&3), "expected <think>/<\\/think> in {ids_off:?}");

        let (_, think_high, _) = ct.render_chat(&msgs, &[], "high", &RenderOptions::default()).unwrap();
        assert_eq!(think_high, Some("</think>"));

        let mut history = parse_openai_messages(&json!({"messages": [
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "world", "reasoning_content": "hello"},
            {"role": "user", "content": "<tool_response>hello</tool_response>"}
        ]}))
        .unwrap();
        let render = |turns: &[ChatMessage], effort: &str| {
            ct.render_chat(turns, &[], effort, &RenderOptions::default())
                .unwrap()
                .0
        };
        // A tool response continues the same query, so its reasoning still belongs here.
        let active = render(&history, "high");
        assert_eq!(active.iter().filter(|&&id| id == 2).count(), 2);
        history.push(msgs[0].clone());
        let mut answer_only = history.clone();
        answer_only[1].reasoning.clear();
        let mut inline = answer_only.clone();
        inline[1].content = "<think>hello</think>\n\nworld".into();
        for effort in ["off", "high"] {
            let expected = render(&answer_only, effort);
            assert_eq!(render(&history, effort), expected);
            assert_eq!(render(&inline, effort), expected);
            assert!(expected.contains(&10), "the visible answer must survive");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn inkling2_template_and_stream_parser_cleanly_separate_thinking_and_text() {
        let tok_json = json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [
                {"id": 0, "content": "<|message_system|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 1, "content": "<|message_user|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 2, "content": "<|message_model|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 3, "content": "<|message_tool|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 4, "content": "<|end_message|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 5, "content": "<|content_model_end_sampling|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 6, "content": "<|content_text|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 7, "content": "<|content_thinking|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 8, "content": "<|content_xml|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 9, "content": "<|content_invoke_tool_json|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 18, "content": "<|begin_of_text|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
            ],
            "normalizer": null,
            "pre_tokenizer": {"type": "WhitespaceSplit"},
            "post_processor": null,
            "decoder": null,
            "model": {
                "type": "WordLevel",
                "vocab": {
                    "<|message_system|>": 0, "<|message_user|>": 1, "<|message_model|>": 2,
                    "<|message_tool|>": 3, "<|end_message|>": 4, "<|content_model_end_sampling|>": 5,
                    "<|content_text|>": 6, "<|content_thinking|>": 7, "<|content_xml|>": 8,
                    "<|content_invoke_tool_json|>": 9,
                    "Thinking": 10, "effort": 11, "level:": 12, "0.9": 13, "0": 14,
                    "hello": 15, "plan": 16, "answer": 17, "<|begin_of_text|>": 18,
                    "shell": 19, "{\"name\":\"shell\",\"args\":{\"command\":\"ls\"}}": 20
                },
                "unk_token": "hello"
            }
        });
        let dir = std::env::temp_dir().join(format!("inferrax-ink2-tpl-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("tokenizer.json"), tok_json.to_string()).unwrap();

        let ct = ChatTokenizer::load(&dir, "inkling2_loop", vec![5]).unwrap();
        assert_eq!(ct.kind, TemplateKind::Inkling2);
        assert!(ct.is_eos(5), "<|content_model_end_sampling|> must stop generation");
        assert!(!ct.is_eos(4), "<|end_message|> must NOT stop generation mid-turn");

        let msgs = vec![ChatMessage {
            role: "user".into(),
            content: "hello".into(),
            reasoning: String::new(),
            tool_calls: Vec::new(),
            name: None,
            tool_call_id: None,
        }];
        let (ids, think_close, _) = ct.render_chat(&msgs, &[], "high", &RenderOptions::default()).unwrap();
        assert_eq!(think_close, None);
        // Must start with <|begin_of_text|> and contain Thinking effort level: 0.9 + user hello
        assert_eq!(ids, vec![18, 0, 6, 10, 11, 12, 13, 4, 1, 6, 15, 4]);
        // With effort="off" and no tools, directly prime <|message_model|><|content_text|>
        let (ids_off, think_off, _) = ct.render_chat(&msgs, &[], "off", &RenderOptions::default()).unwrap();
        assert_eq!(think_off, None);
        assert_eq!(ids_off, vec![18, 0, 6, 10, 11, 12, 14, 4, 1, 6, 15, 4, 2, 6]);

        // Tool result messages must carry the matching tool name after `<|message_tool|>`.
        let tool_msgs = vec![
            msgs[0].clone(),
            ChatMessage {
                role: "assistant".into(),
                content: String::new(),
                reasoning: String::new(),
                tool_calls: vec![ToolCall {
                    id: "call_1".into(),
                    name: "shell".into(),
                    arguments_json: "{\"command\":\"ls\"}".into(),
                }],
                name: None,
                tool_call_id: None,
            },
            ChatMessage {
                role: "tool".into(),
                content: "hello".into(),
                reasoning: String::new(),
                tool_calls: Vec::new(),
                name: None,
                tool_call_id: Some("call_1".into()),
            },
        ];
        let (tool_ids, _, _) = ct.render_chat(&tool_msgs, &[], "high", &RenderOptions::default()).unwrap();
        assert!(
            tool_ids.windows(4).any(|w| w == [3, 19, 6, 15]),
            "expected <|message_tool|>shell<|content_text|>hello in {tool_ids:?}"
        );

        // Verify streaming output separates thinking, text, and tool calls without leaking the
        // Inkling-2 `<|message_model|><tool_name><|content_invoke_tool_json|>` header name.
        let mut parser = StreamParser::new("t1".into(), Vec::new(), None, true);
        let mut chunks = Vec::new();
        for &tok in &[2u32, 7, 16, 4, 2, 6, 17, 4, 2, 19, 9, 20, 4] {
            parser.push_token(&ct, tok, &mut chunks).unwrap();
        }
        parser.finish(&ct, &mut chunks).unwrap();
        let thinking: String = chunks.iter().filter_map(|c| match c {
            OutputChunk::Thinking(s) => Some(s.as_str()),
            _ => None,
        }).collect();
        let text: String = chunks.iter().filter_map(|c| match c {
            OutputChunk::Text(s) => Some(s.as_str()),
            _ => None,
        }).collect();
        let calls: Vec<&ToolCall> = chunks.iter().filter_map(|c| match c {
            OutputChunk::ToolCall(tc) => Some(tc),
            _ => None,
        }).collect();
        assert_eq!(thinking.trim(), "plan");
        assert_eq!(text.trim(), "answer");
        assert!(!text.contains("shell"), "leaked tool header name into text: {text:?}");
        assert!(!text.contains("<|"), "leaked special token in text: {text:?}");
        assert!(!thinking.contains("<|"), "leaked special token in thinking: {thinking:?}");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "shell");

        let _ = std::fs::remove_dir_all(&dir);
    }

    fn make_byte_bpe_tokenizer(specials: &[&str]) -> Tokenizer {
        let mut vocab = Map::new();
        // Map ASCII printable + newline + common tokens directly via ByteLevel-compatible WordLevel
        // or simple Char/ByteLevel vocab so exact substrings round-trip cleanly.
        let mut next_id = 0u32;
        let mut added = Vec::new();
        for &sp in specials {
            vocab.insert(sp.to_owned(), json!(next_id));
            added.push(json!({
                "id": next_id,
                "content": sp,
                "single_word": false,
                "lstrip": false,
                "rstrip": false,
                "normalized": false,
                "special": true
            }));
            next_id += 1;
        }
        // Build a complete 256-byte ByteLevel alphabet so ANY UTF-8 string encodes & decodes losslessly.
        let mut bs: Vec<u32> = Vec::new();
        bs.extend(33u32..=126);
        bs.extend(161u32..=172);
        bs.extend(174u32..=255);
        let mut cs = bs.clone();
        let mut n = 0u32;
        for b in 0u32..256 {
            if !bs.contains(&b) {
                bs.push(b);
                cs.push(256 + n);
                n += 1;
            }
        }
        for c in cs {
            let s = char::from_u32(c).unwrap().to_string();
            vocab.insert(s, json!(next_id));
            next_id += 1;
        }
        let tok_json = json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": added,
            "normalizer": null,
            "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false},
            "post_processor": null,
            "decoder": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false},
            "model": {
                "type": "BPE",
                "vocab": Value::Object(vocab),
                "merges": []
            }
        });
        Tokenizer::from_bytes(tok_json.to_string().as_bytes()).unwrap()
    }

    fn load_chat_tokenizer(model_type: &str, specials: &[&str], eos: Vec<u32>) -> ChatTokenizer {
        static SEQ: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "inferrax-ct-reg-{}-{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let tok = make_byte_bpe_tokenizer(specials);
        tok.save(dir.join("tokenizer.json"), false).unwrap();
        let ct = ChatTokenizer::load(&dir, model_type, eos).unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        ct
    }

    #[test]
    fn qwen35_template_merges_system_tools_strips_prior_reasoning_and_groups_tools() {
        let ct = load_chat_tokenizer(
            "qwen3_5_text",
            &["<|im_start|>", "<|im_end|>", "<think>", "</think>"],
            vec![1],
        );
        assert_eq!(ct.kind, TemplateKind::Qwen35);
        let tools = vec![ToolSpec {
            name: "calc".into(),
            description: "compute".into(),
            parameters: json!({"type": "object", "properties": {"x": {"type": "integer"}}}),
        }];
        let msgs = vec![
            ChatMessage {
                role: "system".into(),
                content: "Be terse.".into(),
                reasoning: String::new(),
                tool_calls: Vec::new(),
                name: None,
                tool_call_id: None,
            },
            ChatMessage {
                role: "user".into(),
                content: "Q1".into(),
                reasoning: String::new(),
                tool_calls: Vec::new(),
                name: None,
                tool_call_id: None,
            },
            ChatMessage {
                role: "assistant".into(),
                content: "A1".into(),
                reasoning: "OLD_REASONING".into(),
                tool_calls: Vec::new(),
                name: None,
                tool_call_id: None,
            },
            ChatMessage {
                role: "user".into(),
                content: "Q2".into(),
                reasoning: String::new(),
                tool_calls: Vec::new(),
                name: None,
                tool_call_id: None,
            },
            ChatMessage {
                role: "assistant".into(),
                content: "Calling tools".into(),
                reasoning: "CURRENT_REASONING\n".into(),
                tool_calls: vec![
                    ToolCall { id: "c1".into(), name: "calc".into(), arguments_json: "{\"x\":1}".into() },
                    ToolCall { id: "c2".into(), name: "calc".into(), arguments_json: "{\"x\":2}".into() },
                ],
                name: None,
                tool_call_id: None,
            },
            ChatMessage {
                role: "tool".into(),
                content: "1".into(),
                reasoning: String::new(),
                tool_calls: Vec::new(),
                name: None,
                tool_call_id: Some("c1".into()),
            },
            ChatMessage {
                role: "tool".into(),
                content: "2".into(),
                reasoning: String::new(),
                tool_calls: Vec::new(),
                name: None,
                tool_call_id: Some("c2".into()),
            },
        ];

        let (ids, think_close, _) = ct.render_chat(&msgs, &tools, "high", &RenderOptions::default()).unwrap();
        assert_eq!(think_close, Some("</think>"));
        let rendered = ct.decode_ids(&ids).unwrap();

        // 1. Exactly ONE `<|im_start|>system\n` block merging `# Tools` + `\n\nBe terse.`.
        assert_eq!(rendered.matches("<|im_start|>system\n").count(), 1, "rendered={rendered}");
        assert!(rendered.contains("You have access to the following functions:"), "rendered={rendered}");
        assert!(rendered.contains("</IMPORTANT>\n\nBe terse.<|im_end|>\n"), "rendered={rendered}");

        // 2. Prior-turn reasoning before `last_query_index` (Q2) is stripped; current-turn reasoning kept once without double newlines.
        assert!(!rendered.contains("OLD_REASONING"), "must strip prior reasoning: {rendered}");
        assert!(rendered.contains("<|im_start|>assistant\nA1<|im_end|>\n"), "rendered={rendered}");
        assert!(
            rendered.contains("<|im_start|>assistant\n<think>\nCURRENT_REASONING\n</think>\n\nCalling tools\n\n<tool_call>\n<function=calc>"),
            "rendered={rendered}"
        );
        assert!(rendered.contains("</function>\n</tool_call>\n<tool_call>\n<function=calc>"), "rendered={rendered}");

        // 3. Consecutive tool messages grouped into ONE `<|im_start|>user` block.
        assert!(
            rendered.contains("<|im_start|>user\n<tool_response>\n1\n</tool_response>\n<tool_response>\n2\n</tool_response><|im_end|>\n"),
            "rendered={rendered}"
        );

        // 4. Explicit `preserve_thinking: Some(true)` retains prior reasoning.
        let mut opts_keep = RenderOptions::default();
        opts_keep.preserve_thinking = Some(true);
        let (ids_keep, _, _) = ct.render_chat(&msgs, &tools, "high", &opts_keep).unwrap();
        let rendered_keep = ct.decode_ids(&ids_keep).unwrap();
        assert!(rendered_keep.contains("OLD_REASONING"), "rendered_keep={rendered_keep}");
    }

    #[test]
    fn qwen4_template_reorders_tools_maps_medium_effort_and_respects_preserve_thinking() {
        let ct = load_chat_tokenizer(
            "qwen4_moe_text",
            &["<|im_start|>", "<|im_end|>", "<think>", "</think>"],
            vec![1],
        );
        assert_eq!(ct.kind, TemplateKind::Qwen4);
        let msgs = vec![
            ChatMessage { role: "user".into(), content: "U1".into(), reasoning: String::new(), tool_calls: Vec::new(), name: None, tool_call_id: None },
            ChatMessage {
                role: "assistant".into(),
                content: "A1".into(),
                reasoning: "R1".into(),
                tool_calls: vec![
                    ToolCall { id: "id_first".into(), name: "f1".into(), arguments_json: "{}".into() },
                    ToolCall { id: "id_second".into(), name: "f2".into(), arguments_json: "{}".into() },
                ],
                name: None,
                tool_call_id: None,
            },
            ChatMessage { role: "tool".into(), content: "SECOND_RES".into(), reasoning: String::new(), tool_calls: Vec::new(), name: None, tool_call_id: Some("id_second".into()) },
            ChatMessage { role: "tool".into(), content: "FIRST_RES".into(), reasoning: String::new(), tool_calls: Vec::new(), name: None, tool_call_id: Some("id_first".into()) },
            ChatMessage { role: "user".into(), content: "U2".into(), reasoning: String::new(), tool_calls: Vec::new(), name: None, tool_call_id: None },
            ChatMessage { role: "assistant".into(), content: "A2".into(), reasoning: "R2".into(), tool_calls: Vec::new(), name: None, tool_call_id: None },
        ];

        // Default `preserve_thinking` is true per Qwen4 Jinja, and `"medium"` maps to `"high"`.
        let (ids_def, _, _) = ct.render_chat(&msgs, &[], "medium", &RenderOptions::default()).unwrap();
        let def_str = ct.decode_ids(&ids_def).unwrap();
        assert!(def_str.contains("Reasoning effort is set to high."), "def_str={def_str}");
        assert!(def_str.contains("<think>R1</think>A1"), "def_str={def_str}");
        assert!(def_str.contains("<think>R2</think>A2"), "def_str={def_str}");
        let p_first = def_str.find("FIRST_RES").unwrap();
        let p_second = def_str.find("SECOND_RES").unwrap();
        assert!(p_first < p_second, "Qwen4 must reorder parallel tool results: {def_str}");

        // Explicit `preserve_thinking = Some(false)` strips reasoning strictly before `last_user` (U2).
        let mut opts_strip = RenderOptions::default();
        opts_strip.preserve_thinking = Some(false);
        let (ids_strip, _, _) = ct.render_chat(&msgs, &[], "high", &opts_strip).unwrap();
        let strip_str = ct.decode_ids(&ids_strip).unwrap();
        assert!(!strip_str.contains("R1"), "must strip R1 before last_user: {strip_str}");
        assert!(strip_str.contains("<think></think>A1"), "strip_str={strip_str}");
        assert!(strip_str.contains("<think>R2</think>A2"), "must preserve R2 after last_user: {strip_str}");
    }

    #[test]
    fn qwen4_template_boundaries_anchor_system_prompt_with_and_without_tools() {
        let ct = load_chat_tokenizer(
            "qwen4_moe_text",
            &["<|im_start|>", "<|im_end|>", "<think>", "</think>"],
            vec![1],
        );
        let long_sys = "system rules ".repeat(40);
        let msgs = vec![
            ChatMessage { role: "system".into(), content: long_sys, reasoning: String::new(), tool_calls: Vec::new(), name: None, tool_call_id: None },
            ChatMessage { role: "user".into(), content: "hi".into(), reasoning: String::new(), tool_calls: Vec::new(), name: None, tool_call_id: None },
        ];
        // Without tools/extra_sys: the tiny control block must NOT occupy boundaries[0];
        // boundaries[0] is the end of the user's system prompt!
        let (ids_no_tools, _, b_no_tools) = ct.render_chat(&msgs, &[], "high", &RenderOptions::default()).unwrap();
        assert_eq!(b_no_tools.len(), 2, "expected [end_of_system, end_of_user], got {b_no_tools:?}");
        assert!(b_no_tools[0] > 40, "first boundary must include the system prompt, got {b_no_tools:?}");
        assert!(b_no_tools[1] < ids_no_tools.len());

        // With tools: boundaries[0] is control+tools, boundaries[1] is end of system prompt,
        // boundaries[2] is end of user turn.
        let tools = vec![ToolSpec {
            name: "read_file".into(),
            description: "Read a file".into(),
            parameters: serde_json::json!({"type": "object", "properties": {"path": {"type": "string"}}}),
        }];
        let (ids_tools, _, b_tools) = ct.render_chat(&msgs, &tools, "high", &RenderOptions::default()).unwrap();
        assert_eq!(b_tools.len(), 3, "expected [end_of_tools, end_of_system, end_of_user], got {b_tools:?}");
        assert!(b_tools[0] < b_tools[1] && b_tools[1] < b_tools[2] && b_tools[2] < ids_tools.len());
    }

    #[test]
    fn tool_definitions_match_each_chat_template() {
        // Parsed from request text, so this also covers key order surviving the parser.
        let body: Value = serde_json::from_str(
            r#"{"tools":[{"type":"function","function":{"name":"ReadFile","description":"Read a file","parameters":{"type":"object","properties":{"path":{"type":"string"},"limit":{"type":"integer"}},"required":["path"]}}}]}"#,
        )
        .unwrap();
        let tools = parse_openai_tools(body.get("tools"));
        let line = r#"{"type": "function", "function": {"name": "ReadFile", "description": "Read a file", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "limit": {"type": "integer"}}, "required": ["path"]}}}"#;
        assert!(render_qwen_tools(&tools).contains(&format!("<tools>\n{line}\n</tools>")));
        assert!(render_qwen35_tools(&tools).contains(&format!("<tools>\n{line}\n</tools>")));
        assert_eq!(render_mistral_tools_json(&tools), format!("[{line}]"));

        // Inkling-2 sorts keys and omits spaces.
        let ink = load_chat_tokenizer(
            "inkling2_loop",
            &[
                "<|message_system|>", "<|message_user|>", "<|message_model|>", "<|end_message|>",
                "<|content_text|>", "<|content_thinking|>", "<|content_invoke_tool_json|>",
            ],
            vec![],
        );
        let msgs = [ChatMessage { role: "user".into(), content: "hi".into(), reasoning: String::new(), tool_calls: Vec::new(), name: None, tool_call_id: None }];
        let (ids, _, _) = ink.render_chat(&msgs, &tools, "high", &RenderOptions::default()).unwrap();
        let text = ink.decode_ids_mode(&ids, false).unwrap();
        let sorted = r#"[{"description":"Read a file","name":"ReadFile","parameters":{"properties":{"limit":{"type":"integer"},"path":{"type":"string"}},"required":["path"],"type":"object"},"type":"function"}]"#;
        assert!(text.contains(sorted), "{text}");
    }

    #[test]
    fn tool_name_grammar_covers_templates_with_a_call_token() {
        let tool = |name: &str| ToolSpec { name: name.into(), description: String::new(), parameters: json!({}) };
        let tools = [tool("ReadFile"), tool("mcp__a-b.c")];
        let qwen = ["<|im_start|>", "<|im_end|>", "<think>", "</think>", "<tool_call>", "</tool_call>"];
        for model in ["qwen4_moe_text", "qwen3_5_text", "other"] {
            let ct = load_chat_tokenizer(model, &qwen, vec![1]);
            assert!(ct.tool_name_grammar(&tools).is_some(), "{model}");
            for text in ["\n", " ", "a", "~", "{"] {
                let id = ct.token_for_text(text).unwrap();
                assert_eq!(ct.tokenizer.decode(&[id], false).unwrap(), text);
            }
        }
        let mistral = ["<s>", "</s>", "[INST]", "[/INST]", "[TOOL_CALLS]", "[ARGS]"];
        assert!(load_chat_tokenizer("mistral", &mistral, vec![1]).tool_name_grammar(&tools).is_some());
        // No single call token: these rely on the parser check alone.
        let muse = ["<|start|>", "<|message|>", "<|eom|>", "<|eot|>"];
        assert!(load_chat_tokenizer("muse_glimmer", &muse, vec![]).tool_name_grammar(&tools).is_none());
    }

    #[test]
    fn tools_added_mid_chat_keep_the_earlier_prompt_and_become_callable() {
        let im = ["<|im_start|>", "<|im_end|>", "<think>", "</think>"];
        let mistral = [
            "<s>", "</s>", "[INST]", "[/INST]", "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]", "[AVAILABLE_TOOLS]",
            "[/AVAILABLE_TOOLS]", "[TOOL_CALLS]", "[ARGS]", "[TOOL_RESULTS]", "[/TOOL_RESULTS]",
        ];
        let inkling = [
            "<|message_system|>", "<|message_user|>", "<|message_model|>", "<|message_tool|>", "<|end_message|>",
            "<|content_text|>", "<|content_thinking|>", "<|content_invoke_tool_json|>",
        ];
        let muse = ["<|start|>", "<|message|>", "<|eom|>", "<|eot|>"];
        let deepseek = [
            "<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>", "<｜System｜>", "<｜User｜>", "<｜Assistant｜>",
            "<think>", "</think>",
        ];
        let tool = |name: &str, param: &str| {
            json!({"type": "function", "function": {"name": name, "description": "d", "parameters":
                {"type": "object", "properties": {param: {"type": "string"}}}}})
        };
        let mut body = json!({
            "tools": [tool("ToolSearchTool", "query")],
            "messages": [
                {"role": "system", "content": "rules"},
                {"role": "user", "content": "make it"},
                {"role": "assistant", "content": "", "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "ToolSearchTool", "arguments": "{\"query\":\"a\"}"}}
                ]},
                {"role": "tool", "tool_call_id": "c1", "content": "loaded"}
            ]
        });
        let before = body.clone();
        body["messages"].as_array_mut().unwrap().push(json!({"role": "system", "tools": [tool("ArtifactTool", "kind")]}));
        let tools = parse_openai_tools(body.get("tools"));
        let opts = RenderOptions::default();

        for (model, specials, kind) in [
            ("qwen4_moe_text", &im[..], TemplateKind::Qwen4),
            ("qwen3_5_text", &im[..], TemplateKind::Qwen35),
            ("other", &im[..], TemplateKind::ChatMl),
            ("mistral", &mistral[..], TemplateKind::Mistral),
            ("inkling2_loop", &inkling[..], TemplateKind::Inkling2),
            ("muse_glimmer", &muse[..], TemplateKind::MuseGlimmer),
            ("deepseek_v41", &deepseek[..], TemplateKind::DeepSeekV41),
        ] {
            let ct = load_chat_tokenizer(model, specials, vec![1]);
            assert!(ct.kind == kind, "{model}");
            assert!(ct.supports_dynamic_tools(), "{model}");

            let mut msgs = parse_openai_messages(&before).unwrap();
            assert_eq!(ct.announce_tools(&before, &mut msgs, &tools, &ToolChoice::Auto), tools, "{model}");
            let (old, _, bounds) = ct.render_chat(&msgs, &tools, "high", &opts).unwrap();

            let mut msgs = parse_openai_messages(&body).unwrap();
            let callable = ct.announce_tools(&body, &mut msgs, &tools, &ToolChoice::Auto);
            let names: Vec<&str> = callable.iter().map(|t| t.name.as_str()).collect();
            assert_eq!(names, ["ToolSearchTool", "ArtifactTool"], "{model}");
            let (new, _, _) = ct.render_chat(&msgs, &tools, "high", &opts).unwrap();

            // Everything up to the end of the last old message is unchanged.
            let end = *bounds.last().unwrap();
            assert_eq!(new[..end], old[..end], "{model}");
            let added = ct.decode_ids_mode(&new[end..], false).unwrap();
            assert!(added.contains("\"ArtifactTool\"") && added.contains("\"kind\""), "{model}: {added}");
            assert!(!added.contains("ToolSearchTool"), "{model}: {added}");

            // `tool_choice: "none"` hides them, like the tools at the top.
            let mut msgs = parse_openai_messages(&body).unwrap();
            ct.announce_tools(&body, &mut msgs, &tools, &ToolChoice::None);
            assert!(msgs.last().unwrap().content.is_empty(), "{model}");
        }

        // Without tools at the top, the message also has to explain how to call one.
        let ct = load_chat_tokenizer("qwen4_moe_text", &im, vec![1]);
        let mut msgs = parse_openai_messages(&body).unwrap();
        ct.announce_tools(&body, &mut msgs, &[], &ToolChoice::Auto);
        assert!(msgs.last().unwrap().content.contains("<tool_call>"));
        assert!(!load_chat_tokenizer("mistral", &["<s>", "</s>", "[INST]", "[/INST]"], vec![1]).supports_dynamic_tools());
    }

    #[test]
    fn stream_parser_never_emits_undeclared_tools_in_any_format() {
        let tools = [ToolSpec { name: "ReadFile".into(), description: String::new(), parameters: json!({}) }];
        for (wrap, sentinel) in [
            ("<tool_call>\n<function=NAME>\n</function>\n</tool_call>", None),
            ("<tool_call>\n{\"name\": \"NAME\", \"arguments\": {}}\n</tool_call>", None),
            ("[TOOL_CALLS]NAME[ARGS]{}", None),
            ("[TOOL_CALLS][{\"name\": \"NAME\", \"arguments\": {}}]", None),
            ("<|content_invoke_tool_json|>{\"name\":\"NAME\",\"args\":{}}<|end_message|>", None),
            ("<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"NAME\">\n</｜DSML｜ invoke>\n</｜DSML｜ calls>", None),
            (" to=NAME<|message|><atem:function_calls>\n<atem:invoke name=\"NAME\">\n</atem:invoke>\n</atem:function_calls>", Some(MUSE_HEADER_SENTINEL)),
        ] {
            for (name, expected) in [("ReadFile", 1), ("Read", 0)] {
                let mut p = StreamParser::new("u".into(), Vec::new(), sentinel, true);
                p.set_tools(&tools);
                let mut out = Vec::new();
                p.pending_text.push_str(&wrap.replace("NAME", name));
                p.drain(true, &mut out);
                let (mut think, mut text, mut calls) = (String::new(), String::new(), Vec::new());
                collect_chunks(&out, &mut think, &mut text, &mut calls);
                assert_eq!(calls.len(), expected, "{name} in {wrap}");
                assert_eq!(text.contains("\"Read\""), expected == 0, "{name} in {wrap}: {text}");
            }
        }
    }

    #[test]
    fn inkling2_tool_call_serializes_name_before_args_and_handles_tool_error_tags() {
        let ct = load_chat_tokenizer(
            "inkling2_loop",
            &[
                "<|begin_of_text|>",
                "<|message_system|>",
                "<|message_user|>",
                "<|message_model|>",
                "<|message_tool|>",
                "<|end_message|>",
                "<|content_model_end_sampling|>",
                "<|content_text|>",
                "<|content_thinking|>",
                "<|content_xml|>",
                "<|content_invoke_tool_json|>",
                "<|content_tool_error|>",
                "<|content_invoke_tool_text|>",
            ],
            vec![6],
        );
        assert_eq!(ct.kind, TemplateKind::Inkling2);
        let msgs = vec![
            ChatMessage { role: "user".into(), content: "run".into(), reasoning: String::new(), tool_calls: Vec::new(), name: None, tool_call_id: None },
            ChatMessage {
                role: "assistant".into(),
                content: String::new(),
                reasoning: String::new(),
                tool_calls: vec![ToolCall {
                    id: "c1".into(),
                    name: "shell".into(),
                    arguments_json: r#"{"z":2,"a":1}"#.into(),
                }],
                name: None,
                tool_call_id: None,
            },
        ];
        let (ids, _, _) = ct.render_chat(&msgs, &[], "high", &RenderOptions::default()).unwrap();
        let rendered = ct.decode_ids_mode(&ids, false).unwrap();
        assert!(
            rendered.contains(r#"<|message_model|>shell<|content_invoke_tool_json|>{"name":"shell","args":{"a":1,"z":2}}<|end_message|>"#),
            "Inkling-2 must emit name before args with sorted arg keys: {rendered}"
        );

        // StreamParser handles `<|content_tool_error|>`, literal `<|end_message|>` inside JSON string,
        // and recovers from malformed `{oops<|end_message|>text`.
        let mut p = StreamParser::new("ink".into(), Vec::new(), None, true);
        let mut out = Vec::new();
        p.pending_text.push_str(
            r#"<|message_model|><|content_tool_error|>boom<|end_message|><|message_model|>write<|content_invoke_tool_json|>{"name":"write","args":{"body":"a<|end_message|>b"}}<|end_message|><|message_model|>bad<|content_invoke_tool_json|>{broken<|end_message|><|message_model|><|content_text|>recovered<|end_message|>"#,
        );
        assert!(!p.drain(true, &mut out));
        let mut think = String::new();
        let mut text = String::new();
        let mut tools = Vec::new();
        collect_chunks(&out, &mut think, &mut text, &mut tools);
        assert!(text.contains("boom"), "text={text:?}");
        assert!(text.contains("recovered"), "text={text:?}");
        assert_eq!(tools.len(), 1);
        assert_eq!(tools[0].name, "write");
        let args: Value = serde_json::from_str(&tools[0].arguments_json).unwrap();
        assert_eq!(args["body"], "a<|end_message|>b");
    }

    #[test]
    fn stream_parser_handles_truncated_tools_embedded_close_tags_utf8_and_invalid_mistral_args() {
        // 1. Truncated XML tool call at max_tokens (EOF) must NOT emit a corrupted ToolCall.
        let mut p = StreamParser::new("trunc".into(), Vec::new(), None, true);
        let mut out = Vec::new();
        p.pending_text.push_str("<tool_call><function=write_file><parameter=path>a.rs</parameter><parameter=content>fn main() {");
        assert!(!p.drain(true, &mut out));
        let mut think = String::new();
        let mut text = String::new();
        let mut tools = Vec::new();
        collect_chunks(&out, &mut think, &mut text, &mut tools);
        assert!(tools.is_empty(), "truncated XML tool call must not fire: {tools:?}");
        assert!(text.contains("<tool_call><function=write_file>"));

        // 2. Literal `</tool_call>` inside `<parameter=...>` must not terminate the tool call early.
        let mut p2 = StreamParser::new("embed".into(), Vec::new(), None, true);
        let mut out2 = Vec::new();
        p2.pending_text.push_str(
            "<tool_call>\n<function=edit>\n<parameter=code>\nlet tag = \"</tool_call>\";\n</parameter>\n</function>\n</tool_call>after",
        );
        assert!(!p2.drain(true, &mut out2));
        let mut t2 = String::new();
        let mut x2 = String::new();
        let mut tc2 = Vec::new();
        collect_chunks(&out2, &mut t2, &mut x2, &mut tc2);
        assert_eq!(x2, "after");
        assert_eq!(tc2.len(), 1);
        assert_eq!(tc2[0].name, "edit");
        let a2: Value = serde_json::from_str(&tc2[0].arguments_json).unwrap();
        assert_eq!(a2["code"], "let tag = \"</tool_call>\";");

        // 2b. Embedded `</tool_call>` inside a JSON string argument does not split prematurely,
        //     while malformed JSON inside `<tool_call>` recovers immediately on unquoted `</tool_call>`
        //     without waiting for EOF.
        let mut p2b = StreamParser::new("jsok".into(), Vec::new(), None, true);
        let mut out2b = Vec::new();
        p2b.pending_text
            .push_str("<tool_call>{\"name\":\"edit\",\"arguments\":{\"code\":\"</tool_call>");
        assert!(!p2b.drain(false, &mut out2b));
        assert!(out2b.is_empty(), "quoted </tool_call> must not close JSON tool call early");
        p2b.pending_text.push_str("\"}}</tool_call>Streamed");
        assert!(!p2b.drain(false, &mut out2b));
        let mut t2b = String::new();
        let mut x2b = String::new();
        let mut tc2b = Vec::new();
        collect_chunks(&out2b, &mut t2b, &mut x2b, &mut tc2b);
        assert_eq!(tc2b.len(), 1);
        assert_eq!(tc2b[0].name, "edit");
        assert_eq!(
            serde_json::from_str::<Value>(&tc2b[0].arguments_json).unwrap()["code"],
            "</tool_call>"
        );
        assert_eq!(x2b, "Streamed", "text after JSON tool call must stream before EOF");

        let mut p2c = StreamParser::new("jsbad".into(), Vec::new(), None, true);
        let mut out2c = Vec::new();
        p2c.pending_text
            .push_str("<tool_call>{\"name\":\"f\",\"args\":{123</tool_call>Normal text");
        assert!(!p2c.drain(false, &mut out2c));
        let mut t2c = String::new();
        let mut x2c = String::new();
        let mut tc2c = Vec::new();
        collect_chunks(&out2c, &mut t2c, &mut x2c, &mut tc2c);
        assert!(tc2c.is_empty(), "malformed JSON must fall back to text");
        assert!(
            x2c.ends_with("Normal text"),
            "malformed JSON inside <tool_call> must recover and stream immediately without EOF: {x2c:?}"
        );

        // 2c. Malformed XML missing `</function>` before `</tool_call>` recovers immediately
        //     outside open `<parameter=...>` tags without waiting for EOF.
        let mut p2d = StreamParser::new("xmlbad".into(), Vec::new(), None, true);
        let mut out2d = Vec::new();
        p2d.pending_text
            .push_str("<tool_call><function=f><parameter=x>1</parameter></tool_call>Normal text");
        assert!(!p2d.drain(false, &mut out2d));
        let mut t2d = String::new();
        let mut x2d = String::new();
        let mut tc2d = Vec::new();
        collect_chunks(&out2d, &mut t2d, &mut x2d, &mut tc2d);
        assert!(tc2d.is_empty(), "malformed XML missing </function> must fall back to text");
        assert!(
            x2d.ends_with("Normal text"),
            "malformed XML missing </function> must recover and stream immediately without EOF: {x2d:?}"
        );

        // 3. Mistral Format B rejects malformed JSON and empty names; JSON null args normalize to `{}`.
        let mut p3 = StreamParser::new("mbad".into(), Vec::new(), None, true);
        let mut out3 = Vec::new();
        p3.pending_text.push_str("[TOOL_CALLS]calc[ARGS]{not json}tail");
        assert!(!p3.drain(true, &mut out3));
        let mut t3 = String::new();
        let mut x3 = String::new();
        let mut tc3 = Vec::new();
        collect_chunks(&out3, &mut t3, &mut x3, &mut tc3);
        assert!(tc3.is_empty());
        assert!(x3.contains("[TOOL_CALLS]calc[ARGS]{not json}tail"));

        let mut seq = 0u64;
        let parsed = tool_calls_from_json_value(
            &json!([
                {"name": "", "arguments": {}},
                {"name": "ping", "arguments": null}
            ]),
            || {
                seq += 1;
                format!("id_{seq}")
            },
        );
        assert_eq!(parsed.len(), 1);
        assert_eq!(parsed[0].name, "ping");
        assert_eq!(parsed[0].arguments_json, "{}");

        // 4. Multi-byte UTF-8 split across individual byte tokens + across the 128-token window slide.
        let ct = load_chat_tokenizer("qwen4_moe_text", &["<|im_start|>", "<|im_end|>"], vec![1]);
        let sample = format!("{}😀中文é{}", "a".repeat(130), "🚀");
        let ids = ct.encode_plain(&sample).unwrap();
        assert!(ids.len() > 140, "expected byte-level tokens > 140, got {}", ids.len());
        let mut p4 = StreamParser::new("utf8".into(), Vec::new(), None, true);
        let mut out4 = Vec::new();
        for &id in &ids {
            assert!(!p4.push_token(&ct, id, &mut out4).unwrap());
        }
        p4.finish(&ct, &mut out4).unwrap();
        let mut t4 = String::new();
        let mut x4 = String::new();
        let mut tc4 = Vec::new();
        collect_chunks(&out4, &mut t4, &mut x4, &mut tc4);
        assert_eq!(x4, sample);
    }

    #[test]
    fn responses_input_merges_reasoning_and_assistant_message_and_validates_max_tokens() {
        let req = json!({
            "input": [
                {"role": "user", "content": "Hi"},
                {"type": "reasoning", "summary": [{"type": "summary_text", "text": "plan"}]},
                {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Running."}]},
                {"type": "function_call", "call_id": "c1", "name": "ls", "arguments": "{}"},
                {"type": "function_call_output", "call_id": "c1", "output": "ok"}
            ]
        });
        let (msgs, _) = parse_openai_responses_input(&req, false, false).unwrap();
        assert_eq!(msgs.len(), 3, "reasoning + assistant message + function_call must merge into 1 assistant turn: {msgs:?}");
        assert_eq!(msgs[1].role, "assistant");
        assert_eq!(msgs[1].reasoning, "plan");
        assert_eq!(msgs[1].content, "Running.");
        assert_eq!(msgs[1].tool_calls.len(), 1);

        // Anthropic user message with empty text block is preserved.
        let anth = json!({
            "messages": [{"role": "user", "content": [{"type": "text", "text": ""}]}]
        });
        let amsgs = parse_anthropic_messages(&anth).unwrap();
        assert_eq!(amsgs.len(), 1);
        assert_eq!(amsgs[0].role, "user");

        // Anthropic streaming partial_json normalization always produces a JSON object string.
        assert_eq!(normalize_anthropic_tool_input_json(""), "{}");
        assert_eq!(normalize_anthropic_tool_input_json("not json"), r#"{"raw":"not json"}"#);
        assert_eq!(normalize_anthropic_tool_input_json("123"), r#"{"value":123}"#);
        assert_eq!(normalize_anthropic_tool_input_json(r#"{"a":1}"#), r#"{"a":1}"#);

        // max_tokens validation rejects 0/negative/non-integer, defaults on absent/null, clamps large.
        assert!(parse_max_tokens(&json!({"max_tokens": 0}), &["max_tokens"], 256, 1024).is_err());
        assert!(parse_max_tokens(&json!({"max_tokens": -5}), &["max_tokens"], 256, 1024).is_err());
        assert!(parse_max_tokens(&json!({"max_tokens": "ten"}), &["max_tokens"], 256, 1024).is_err());
        assert_eq!(parse_max_tokens(&json!({"max_tokens": null}), &["max_tokens"], 256, 1024).unwrap(), 256);
        assert_eq!(parse_max_tokens(&json!({"max_tokens": 999999}), &["max_tokens"], 256, 1024).unwrap(), 1024);
    }

    #[test]
    fn muse_glimmer_template_and_stream_parser_parity() {
        let specials = [
            "<|begin_of_text|>",
            "<|end_of_text|>",
            "<|start|>",
            "<|message|>",
            "<|eom|>",
            "<|eot|>",
        ];
        let tok = load_chat_tokenizer("muse_glimmer", &specials, vec![]);
        assert_eq!(tok.kind, TemplateKind::MuseGlimmer);

        // Verify EOS policy: `<|eot|>` and `<|end_of_text|>` stop generation; `<|eom|>` does NOT.
        let id_end = tok.muse_end_of_text.unwrap();
        let id_eom = tok.muse_eom.unwrap();
        let id_eot = tok.muse_eot.unwrap();
        assert!(tok.is_eos(id_eot), "<|eot|> must be EOS");
        assert!(tok.is_eos(id_end), "<|end_of_text|> must be EOS");
        assert!(!tok.is_eos(id_eom), "<|eom|> must NOT be EOS (channel transition token)");

        // Verify `muse_glimmer_text` also selects `TemplateKind::MuseGlimmer`.
        let tok_text = load_chat_tokenizer("muse_glimmer_text", &specials, vec![]);
        assert_eq!(tok_text.kind, TemplateKind::MuseGlimmer);

        // Reasoning strength ladder matches Meta's official `test_glimmer_1_5_tokenizer.py`.
        let simple_msg = vec![ChatMessage {
            role: "user".into(),
            content: "Hello".into(),
            reasoning: String::new(),
            tool_calls: Vec::new(),
            name: None,
            tool_call_id: None,
        }];
        for (eff, expected) in [
            ("", "Reasoning strength: 512."),
            ("low", "Reasoning strength: 8."),
            ("medium", "Reasoning strength: 32."),
            ("high", "Reasoning strength: 256."),
            ("xhigh", "Reasoning strength: 512."),
        ] {
            let (ids, sentinel, _, _) = tok
                .render_chat_multimodal(&simple_msg, &[], eff, &RenderOptions::default(), None, &[])
                .unwrap();
            assert_eq!(sentinel, Some(MUSE_HEADER_SENTINEL));
            let rendered = tok.decode_ids_mode(&ids, false).unwrap();
            assert!(
                rendered.contains(expected),
                "effort={eff:?} missing {expected:?} in:\n{rendered}"
            );
            assert!(
                rendered.ends_with("<|start|>assistant"),
                "prompt must end with <|start|>assistant: {rendered:?}"
            );
        }

        // System prompt escaping, "Reasoning effort" -> "Reasoning strength", JSON schema,
        // ATEM tool definitions, tool call history, and `<tool_output>` formatting.
        let tools = vec![ToolSpec {
            name: "lookup".into(),
            description: "Look up a number".into(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "number": {"type": "integer"},
                    "label": {"type": "string"}
                },
                "required": ["number"]
            }),
        }];
        let conv = vec![
            ChatMessage {
                role: "system".into(),
                content: "Respect <|tag|> and Reasoning effort rules.".into(),
                reasoning: String::new(),
                tool_calls: Vec::new(),
                name: None,
                tool_call_id: None,
            },
            ChatMessage {
                role: "user".into(),
                content: "Look up 42 <image>.".into(),
                reasoning: String::new(),
                tool_calls: Vec::new(),
                name: None,
                tool_call_id: None,
            },
            ChatMessage {
                role: "assistant".into(),
                content: "Checking now.".into(),
                reasoning: "Need to query lookup.".into(),
                tool_calls: vec![ToolCall {
                    id: "call_a".into(),
                    name: "lookup".into(),
                    arguments_json: r#"{"number":42,"label":" ok "}"#.into(),
                }],
                name: None,
                tool_call_id: None,
            },
            ChatMessage {
                role: "tool".into(),
                content: "found".into(),
                reasoning: String::new(),
                tool_calls: Vec::new(),
                name: None,
                tool_call_id: Some("call_a".into()),
            },
        ];
        let opts = RenderOptions {
            response_format: ResponseFormat::JsonSchema {
                name: "caption".into(),
                schema: r#"{"type":"string"}"#.into(),
            },
            ..RenderOptions::default()
        };
        let (ids, _, _, _) = tok
            .render_chat_multimodal(&conv, &tools, "high", &opts, None, &[])
            .unwrap();
        let rendered = tok.tokenizer.decode(&ids, false).unwrap();
        assert!(
            !tok.decode_ids_mode(&ids, false).unwrap().contains("<|eot|>"),
            "decode_ids_mode must strip stop token <|eot|>"
        );
        assert!(rendered.contains("Respect < |tag|> and Reasoning strength rules."));
        assert!(rendered.contains("< image>"));
        assert!(rendered.contains(r#"must adhere to the following json schema: {"type":"string"}"#));
        assert!(rendered.contains(r#""additionalProperties": false"#));
        assert!(rendered.contains("# Valid recipients: \"self\", \"commentary\", \"[func_name] (e.g., lookup)\", \"user\"."));
        assert!(rendered.contains("<|start|>assistant to=self<|message|>Need to query lookup.<|eom|>"));
        assert!(rendered.contains("<|start|>assistant to=commentary<|message|>Checking now.<|eom|>"));
        assert!(rendered.contains("<|start|>assistant to=lookup<|message|><atem:function_calls>\n<atem:invoke name=\"lookup\">"));
        assert!(rendered.contains("<atem:parameter name=\"number\">42</atem:parameter>"));
        assert!(rendered.contains("<atem:parameter name=\"label\"> ok </atem:parameter>"));
        assert!(rendered.contains("<|start|>tool lookup<|message|><tool_output name=\"lookup\">\nfound\n</tool_output><|eot|>"));

        // StreamParser 1: Official HF `test_o200k_and_response_parser` trace streamed 1 char at a time.
        let mut p1 = StreamParser::new("mg1".into(), Vec::new(), Some(MUSE_HEADER_SENTINEL), true);
        let mut out1 = Vec::new();
        let stream1 = " to=self<|message|>plan<|eom|><|start|>assistant to=user<|message|>answer<|eot|>";
        for ch in stream1.chars() {
            p1.pending_text.push(ch);
            assert!(!p1.drain(false, &mut out1));
        }
        assert!(!p1.drain(true, &mut out1));
        let (mut think1, mut text1, mut calls1) = (String::new(), String::new(), Vec::new());
        collect_chunks(&out1, &mut think1, &mut text1, &mut calls1);
        assert_eq!(think1, "plan");
        assert_eq!(text1, "answer");
        assert!(calls1.is_empty());

        // StreamParser 2: Thinking + commentary + parallel ATEM tool calls (multiline, preserved
        // spaces on string-schema param, typed JSON scalars/arrays) streamed 1 char at a time.
        let mut p2 = StreamParser::new("mg2".into(), Vec::new(), Some(MUSE_HEADER_SENTINEL), true);
        let mut both_tools = tools.clone();
        both_tools.push(ToolSpec {
            name: "search".into(),
            description: String::new(),
            parameters: json!({"type": "object", "properties": {}}),
        });
        p2.set_tools(&both_tools);
        let mut out2 = Vec::new();
        let stream2 = concat!(
            " to=self<|message|>Thinking step.<|eom|>",
            "<|start|>assistant to=commentary<|message|>Running two calls.<|eom|>",
            "<|start|>assistant to=lookup<|message|><atem:function_calls>\n",
            "<atem:invoke name=\"lookup\">\n",
            "<atem:parameter name=\"number\">42</atem:parameter>\n",
            "<atem:parameter name=\"label\">  keep\nspaces  </atem:parameter>\n",
            "</atem:invoke>\n</atem:function_calls><|eom|>",
            "<|start|>assistant to=search<|message|><atem:function_calls>\n",
            "<atem:invoke name=\"search\">\n",
            "<atem:parameter name=\"tags\">[\"a\", \"b\"]</atem:parameter>\n",
            "<atem:parameter name=\"exact\">true</atem:parameter>\n",
            "</atem:invoke>\n</atem:function_calls><|eot|>",
        );
        for ch in stream2.chars() {
            p2.pending_text.push(ch);
            assert!(!p2.drain(false, &mut out2));
        }
        assert!(!p2.drain(true, &mut out2));
        let (mut think2, mut text2, mut calls2) = (String::new(), String::new(), Vec::new());
        collect_chunks(&out2, &mut think2, &mut text2, &mut calls2);
        assert_eq!(think2, "Thinking step.");
        assert_eq!(text2, "Running two calls.");
        assert_eq!(calls2.len(), 2);
        assert_eq!(calls2[0].name, "lookup");
        let a0: Value = serde_json::from_str(&calls2[0].arguments_json).unwrap();
        assert_eq!(a0["number"], 42);
        assert_eq!(a0["label"], "  keep\nspaces  ");
        assert_eq!(calls2[1].name, "search");
        let a1: Value = serde_json::from_str(&calls2[1].arguments_json).unwrap();
        assert_eq!(a1["tags"], json!(["a", "b"]));
        assert_eq!(a1["exact"], true);

        // The same output with `search` undeclared: only the declared call goes through.
        let mut p2u = StreamParser::new("mg2u".into(), Vec::new(), Some(MUSE_HEADER_SENTINEL), true);
        p2u.set_tools(&tools);
        let mut out2u = Vec::new();
        p2u.pending_text.push_str(stream2);
        assert!(!p2u.drain(true, &mut out2u));
        let (mut think2u, mut text2u, mut calls2u) = (String::new(), String::new(), Vec::new());
        collect_chunks(&out2u, &mut think2u, &mut text2u, &mut calls2u);
        assert_eq!(calls2u.iter().map(|c| c.name.as_str()).collect::<Vec<_>>(), ["lookup"]);
        assert!(text2u.contains("\"search\""), "a rejected call stays visible as text: {text2u}");

        // Reasoning-only assistant history turn (e.g. truncated while thinking) terminates
        // with `<|eot|>` before a user turn (NOT `<|eom|>`), and `<|eom|>` before another assistant turn.
        let trunc_conv = vec![
            ChatMessage {
                role: "user".into(),
                content: "Solve it.".into(),
                reasoning: String::new(),
                tool_calls: Vec::new(),
                name: None,
                tool_call_id: None,
            },
            ChatMessage {
                role: "assistant".into(),
                content: String::new(),
                reasoning: "Half-finished thought".into(),
                tool_calls: Vec::new(),
                name: None,
                tool_call_id: None,
            },
            ChatMessage {
                role: "user".into(),
                content: "Continue.".into(),
                reasoning: String::new(),
                tool_calls: Vec::new(),
                name: None,
                tool_call_id: None,
            },
        ];
        let (trunc_ids, _, _, _) = tok
            .render_chat_multimodal(&trunc_conv, &[], "high", &RenderOptions::default(), None, &[])
            .unwrap();
        let trunc_rendered = tok.tokenizer.decode(&trunc_ids, false).unwrap();
        assert!(
            trunc_rendered.contains("<|start|>assistant to=self<|message|>Half-finished thought<|eot|><|start|>user"),
            "reasoning-only assistant turn before user must close with <|eot|>: {trunc_rendered:?}"
        );

        // StreamParser EOF mid-MuseHeader (e.g. max_tokens hit before `<|message|>`) suppresses
        // incomplete header fragments instead of leaking them as visible text.
        for partial in [
            " to=self",
            " to=user<|mes",
            " to=self<|message|>plan<|eom|><|start|>assistant",
            " to=self<|message|>plan<|eom|><|start|>assistant to=user",
            " to=self<|message|>plan<|eom|><|start|>ass",
        ] {
            let mut p = StreamParser::new("mgeof".into(), Vec::new(), Some(MUSE_HEADER_SENTINEL), true);
            let mut out = Vec::new();
            for ch in partial.chars() {
                p.pending_text.push(ch);
                assert!(!p.drain(false, &mut out));
            }
            assert!(!p.drain(true, &mut out));
            let (mut th, mut tx, mut tc) = (String::new(), String::new(), Vec::new());
            collect_chunks(&out, &mut th, &mut tx, &mut tc);
            assert!(
                tx.is_empty(),
                "incomplete MuseHeader {partial:?} leaked text at EOF: {tx:?}"
            );
            assert!(tc.is_empty());
            if partial.contains("plan") {
                assert_eq!(th, "plan");
            }
        }
    }

    #[test]
    fn anthropic_effort_respects_server_default_and_budget() {
        // Issue #43 Finding 2: enabled/adaptive thinking without output_config.effort
        // falls back to server --effort (unless server default is "off", where it uses "high").
        let enabled = json!({"thinking": {"type": "enabled"}});
        let adaptive = json!({"thinking": {"type": "adaptive"}});
        assert_eq!(resolve_anthropic_effort(&enabled, "low"), "low");
        assert_eq!(resolve_anthropic_effort(&adaptive, "low"), "low");
        assert_eq!(resolve_anthropic_effort(&enabled, "xhigh"), "xhigh");
        assert_eq!(resolve_anthropic_effort(&enabled, "off"), "high");

        // Explicit output_config.effort always wins.
        let explicit = json!({"thinking": {"type": "enabled"}, "output_config": {"effort": "low"}});
        assert_eq!(resolve_anthropic_effort(&explicit, "high"), "low");

        // Small budget_tokens <= 2048 maps to low effort when output_config.effort is omitted.
        let small_budget = json!({"thinking": {"type": "enabled", "budget_tokens": 1024}});
        assert_eq!(resolve_anthropic_effort(&small_budget, "high"), "low");

        // Disabled thinking always turns reasoning off.
        let disabled = json!({"thinking": {"type": "disabled"}});
        assert_eq!(resolve_anthropic_effort(&disabled, "high"), "off");
    }

    #[test]
    fn peer_disconnect_detected_without_consuming_bytes() {
        // Issue #43 Finding 4: non-destructive MSG_PEEK | MSG_DONTWAIT disconnect probe.
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let mut client = TcpStream::connect(addr).unwrap();
        let (mut server, _) = listener.accept().unwrap();

        assert!(!is_peer_disconnected(&server));
        client.write_all(b"ping").unwrap();
        client.flush().unwrap();
        // Give loopback kernel a brief moment to deliver the bytes.
        std::thread::sleep(Duration::from_millis(20));
        assert!(!is_peer_disconnected(&server));

        // Verify zero bytes were consumed by the peek probe.
        let mut buf = [0u8; 4];
        server.read_exact(&mut buf).unwrap();
        assert_eq!(&buf, b"ping");
        assert!(!is_peer_disconnected(&server));

        drop(client);
        let mut saw_dead = false;
        for _ in 0..20 {
            if is_peer_disconnected(&server) {
                saw_dead = true;
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(saw_dead, "peer close must be detected immediately via MSG_PEEK");
    }

    #[test]
    fn fuzz_http_parser_and_all_tool_parsers_never_panic() {
        // Deterministic corpus + mutation fuzzing of HTTP request parsing and every
        // streaming tool-call / thinking protocol (XML, Mistral, Inkling, ATEM, DSML).
        let mut seed = 0xdead_beef_1337_c0deu64;
        let mut next = || -> u64 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            seed
        };

        // 1) HTTP request parser fuzzing over loopback TCP (malformed headers, invalid UTF-8,
        //    conflicting/huge Content-Length, truncated/bogus chunked encoding, trailers, Expect).
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let http_corpus: &[&[u8]] = &[
            b"",
            b"\r\n\r\n",
            b"POST /v1/chat/completions HTTP/1.1\r\nContent-Length: 2\r\n\r\n{}",
            b"POST /v1/chat/completions HTTP/1.1\r\nContent-Length: -5\r\n\r\n",
            b"POST /v1/chat/completions HTTP/1.1\r\nContent-Length: 99999999999999999999999\r\n\r\n",
            b"POST /v1/chat/completions HTTP/1.1\r\nContent-Length: 5\r\nContent-Length: 6\r\n\r\n12345",
            b"POST /v1/chat/completions HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n2\r\n{}\r\n0\r\n\r\n",
            b"POST /v1/chat/completions HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\nzz\r\n",
            b"POST /v1/chat/completions HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n10\r\nabc",
            b"POST /v1/chat/completions HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n0\r\nX-Tr: 1\r\n\r\n",
            b"POST /v1/chat/completions HTTP/1.1\r\nExpect: 100-continue\r\nContent-Length: 2\r\n\r\n{}",
            b"\xff\xfe /bad HTTP/1.1\r\n\r\n",
            b"GET\r\n\r\n",
            b"GET /health?a=1&b=2 HTTP/1.1\r\nNoColonHeader\r\n\r\n",
        ];
        for (idx, &base) in http_corpus.iter().enumerate() {
            for variant in 0..4usize {
                let mut payload = base.to_vec();
                if variant > 0 && !payload.is_empty() {
                    let pos = (next() >> 32) as usize % payload.len();
                    match variant {
                        1 => payload.truncate(pos),
                        2 => payload[pos] ^= ((next() >> 32) as u8) | 1,
                        _ => payload.insert(pos, (next() >> 32) as u8),
                    }
                }
                let mut client = TcpStream::connect(addr).unwrap();
                let (mut server, _) = listener.accept().unwrap();
                server.set_read_timeout(Some(Duration::from_millis(250))).unwrap();
                let _ = client.write_all(&payload);
                let _ = client.shutdown(std::net::Shutdown::Write);
                let res = read_http_request(&mut server);
                if idx == 2 && variant == 0 {
                    let req = res.expect("valid POST must succeed");
                    assert_eq!(req.method, "POST");
                    assert_eq!(req.path, "/v1/chat/completions");
                    assert_eq!(req.body, b"{}");
                } else if idx == 6 && variant == 0 {
                    let req = res.expect("valid chunked POST must succeed");
                    assert_eq!(req.body, b"{}");
                }
            }
        }

        // 2) Streaming parser + all 5 tool-call parsers across arbitrary multi-byte UTF-8 and chunk splits.
        let tokens_pool: &[&str] = &[
            "<think>", "</think>", "<tool_call>", "</tool_call>",
            "<function=run>", "</function>", "<parameter=x>", "</parameter>",
            "[TOOL_CALLS]", "<|content_invoke_tool_json|>", "<|end_message|>",
            "<|start|>assistant to=self<|message|>", "<|start|>assistant to=user<|message|>",
            "<|start|>assistant to=fs.read<|message|>", "<|eom|>", "<|eot|>",
            "<atem:function_calls>", "</atem:function_calls>",
            "<atem:invoke name=\"fn\">", "</atem:invoke>",
            "<atem:parameter name=\"p\">", "</atem:parameter>",
            "<\u{ff5c}DSML\u{ff5c}function_calls>", "</\u{ff5c}DSML\u{ff5c}function_calls>",
            "<\u{ff5c}DSML\u{ff5c}invoke name=\"g\">", "</\u{ff5c}DSML\u{ff5c}invoke>",
            "<\u{ff5c}DSML\u{ff5c}parameter name=\"k\" string=\"true\">", "</\u{ff5c}DSML\u{ff5c}parameter>",
            "{\"name\":\"f\",\"arguments\":{\"a\":1}}", "[{\"name\":\"m\",\"arguments\":{}}]",
            "hello", " \n\t ", "\"quoted\"", "\\escaped\\", "🚀日本語", "STOP", "<|", "</",
        ];
        let sentinels: &[Option<&str>] = &[None, Some("</think>"), Some(MUSE_HEADER_SENTINEL)];
        for case in 0..240usize {
            let n_parts = ((next() >> 32) as usize % 14) + 1;
            let mut doc = String::new();
            for _ in 0..n_parts {
                let piece = tokens_pool[(next() >> 32) as usize % tokens_pool.len()];
                if (next() & 7) == 0 && !piece.is_empty() {
                    // Truncate piece at an arbitrary UTF-8 char boundary to stress partial tags!
                    let chars: Vec<char> = piece.chars().collect();
                    let cut = ((next() >> 32) as usize % chars.len()).max(1);
                    for c in &chars[..cut] {
                        doc.push(*c);
                    }
                } else {
                    doc.push_str(piece);
                }
            }
            let init = sentinels[case % sentinels.len()];
            let stops = if case % 5 == 0 { vec!["STOP".to_owned()] } else { Vec::new() };
            let mut p = StreamParser::new(format!("fz{case}"), stops, init, true);
            let mut out = Vec::new();
            let step = (case % 7) + 1;
            let chars: Vec<char> = doc.chars().collect();
            for chunk in chars.chunks(step) {
                for &c in chunk {
                    p.pending_text.push(c);
                }
                if p.drain(false, &mut out) {
                    break;
                }
            }
            let _ = p.drain(true, &mut out);
            for ch in &out {
                if let OutputChunk::ToolCall(tc) = ch {
                    assert!(!tc.name.is_empty(), "emitted tool call with empty name on {doc:?}");
                    assert!(
                        serde_json::from_str::<Value>(&tc.arguments_json).is_ok(),
                        "emitted invalid JSON arguments {:?} on {doc:?}",
                        tc.arguments_json
                    );
                }
            }
            // Also hit direct parsers directly on the mutated string.
            let mut seq = 0usize;
            for tc in parse_tool_call_body(&doc, || { seq += 1; format!("x{seq}") }) {
                assert!(serde_json::from_str::<Value>(&tc.arguments_json).is_ok());
            }
            for tc in parse_atem_tool_calls(&doc, None, || { seq += 1; format!("a{seq}") }) {
                assert!(serde_json::from_str::<Value>(&tc.arguments_json).is_ok());
            }
            for tc in parse_dsml_tool_calls(&doc, || { seq += 1; format!("d{seq}") }) {
                assert!(serde_json::from_str::<Value>(&tc.arguments_json).is_ok());
            }
        }
    }
}
