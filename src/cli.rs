//! Unified ergonomic CLI argument parser for `inferrax`.
//!
//! Supports both:
//! - Explicit subcommands (`inferrax serve --model ...`, `inferrax serve <DIR> ...`,
//!   `inferrax pack`, `inferrax convert`, `inferrax push`, `inferrax inspect`, `inferrax chat`,
//!   `inferrax generate`, `inferrax decode`, `inferrax batch`, `inferrax bench-decode`,
//!   `inferrax bench-batch`, `inferrax bench`)
//! - Top-level direct serving shortcut when `--model` is supplied without a subcommand:
//!   `inferrax --model erfanzar/Qwen4-rax --harness xerxes --cc 4 --max-model-len 131k --quant mxfp4`

use crate::harness::resolve_harness;
use crate::hf::{validate_repo_id, validate_revision};
use crate::quant::{ActQuantMode, QuantFormat};
use crate::server::default_expert_cache_bytes;
use crate::{KvCacheMode, ServerConfig};
use std::path::PathBuf;

/// Parse a human-friendly token count (e.g. `32k`, `131k`, `131072`, `1m`, `262k`).
///
/// Convention:
/// - Plain integers are parsed verbatim (underscores and commas ignored).
/// - Standard binary LLM context aliases: `65k` -> `65_536`, `131k` -> `131_072`,
///   `262k` -> `262_144`, `524k` -> `524_288`.
/// - General `k` / `K` / `ki` / `Ki` suffix multiplies by `1024` (e.g. `32k` -> `32_768`,
///   `128k` -> `131_072`).
/// - General `m` / `M` / `mi` / `Mi` suffix multiplies by `1_048_576` (e.g. `1m` -> `1_048_576`).
pub fn parse_token_count(flag: &str, raw: &str, max: usize) -> Result<usize, String> {
    let clean: String = raw
        .trim()
        .chars()
        .filter(|&c| c != '_' && c != ',')
        .collect();
    if clean.is_empty() {
        return Err(format!("invalid {flag} value: '{raw}'"));
    }
    let low = clean.to_ascii_lowercase();
    let value: u64 = match low.as_str() {
        "65k" => 65_536,
        "131k" => 131_072,
        "262k" => 262_144,
        "524k" => 524_288,
        _ => {
            if let Some(num) = low
                .strip_suffix("kib")
                .or_else(|| low.strip_suffix("ki"))
                .or_else(|| low.strip_suffix('k'))
            {
                let base: u64 = num
                    .parse()
                    .map_err(|_| format!("invalid {flag} value: '{raw}'"))?;
                base.checked_mul(1024)
                    .ok_or_else(|| format!("{flag} value overflows: '{raw}'"))?
            } else if let Some(num) = low
                .strip_suffix("mib")
                .or_else(|| low.strip_suffix("mi"))
                .or_else(|| low.strip_suffix('m'))
            {
                let base: u64 = num
                    .parse()
                    .map_err(|_| format!("invalid {flag} value: '{raw}'"))?;
                base.checked_mul(1024 * 1024)
                    .ok_or_else(|| format!("{flag} value overflows: '{raw}'"))?
            } else {
                low.parse::<u64>()
                    .map_err(|_| format!("invalid {flag} value: '{raw}'"))?
            }
        }
    };
    let n = usize::try_from(value).map_err(|_| format!("{flag} out of range: '{raw}'"))?;
    if n == 0 || n > max {
        return Err(format!("{flag} must be between 1 and {max} (got {n})"));
    }
    Ok(n)
}

/// Parse a byte size with optional unit suffix (`B`, `K`/`KiB`, `M`/`MiB`, `G`/`GiB`, `T`/`TiB`).
///
/// When `default_unit_mib` is `true`, a bare integer without suffix is interpreted in MiB
/// (matching `--expert-cache-mib` and `--expert-cap 8192`).
pub fn parse_byte_size(flag: &str, raw: &str, default_unit_mib: bool) -> Result<u64, String> {
    let clean: String = raw
        .trim()
        .chars()
        .filter(|&c| c != '_' && c != ',')
        .collect();
    if clean.is_empty() {
        return Err(format!("invalid {flag} size: '{raw}'"));
    }
    let low = clean.to_ascii_lowercase();
    let (num_str, mult, allow_fraction): (&str, u64, bool) = if let Some(n) = low
        .strip_suffix("tib")
        .or_else(|| low.strip_suffix("tb"))
        .or_else(|| low.strip_suffix('t'))
    {
        (n, 1u64 << 40, true)
    } else if let Some(n) = low
        .strip_suffix("gib")
        .or_else(|| low.strip_suffix("gb"))
        .or_else(|| low.strip_suffix('g'))
    {
        (n, 1u64 << 30, true)
    } else if let Some(n) = low
        .strip_suffix("mib")
        .or_else(|| low.strip_suffix("mb"))
        .or_else(|| low.strip_suffix('m'))
    {
        (n, 1u64 << 20, true)
    } else if let Some(n) = low
        .strip_suffix("kib")
        .or_else(|| low.strip_suffix("kb"))
        .or_else(|| low.strip_suffix('k'))
    {
        (n, 1u64 << 10, true)
    } else if let Some(n) = low.strip_suffix('b') {
        (n, 1, false)
    } else {
        (
            low.as_str(),
            if default_unit_mib { 1u64 << 20 } else { 1 },
            false,
        )
    };

    if num_str.contains('.') {
        if !allow_fraction || num_str.starts_with('-') {
            return Err(format!("invalid {flag} size: '{raw}'"));
        }
        let f: f64 = num_str
            .parse()
            .ok()
            .filter(|v: &f64| v.is_finite() && *v >= 0.0)
            .ok_or_else(|| format!("invalid {flag} size: '{raw}'"))?;
        let scaled = (f * mult as f64).round();
        // `u64::MAX as f64` rounds up to 2^64 (18446744073709551616.0) in IEEE 754,
        // so any value `>= u64::MAX as f64` overflows `u64`.
        if !scaled.is_finite() || scaled < 0.0 || scaled >= (u64::MAX as f64) {
            return Err(format!("{flag} size overflows: '{raw}'"));
        }
        Ok(scaled as u64)
    } else {
        let n: u64 = num_str
            .parse()
            .map_err(|_| format!("invalid {flag} size: '{raw}'"))?;
        n.checked_mul(mult)
            .ok_or_else(|| format!("{flag} size overflows: '{raw}'"))
    }
}

fn positive(name: &str, value: &str, max: usize) -> Result<usize, String> {
    value
        .parse()
        .ok()
        .filter(|n| (1..=max).contains(n))
        .ok_or_else(|| format!("{name} must be between 1 and {max}"))
}

fn parse_thinking_effort(flag: &str, val: &str) -> Result<String, String> {
    let low = val.trim().to_ascii_lowercase();
    match low.as_str() {
        "off" | "none" => Ok("off".to_owned()),
        "low" | "minimal" => Ok("low".to_owned()),
        "medium" => Ok("medium".to_owned()),
        "high" => Ok("high".to_owned()),
        "xhigh" | "max" => Ok("xhigh".to_owned()),
        _ => Err(format!(
            "invalid {flag} value: '{val}' (expected off, low, medium, high, xhigh)"
        )),
    }
}

fn split_flag(tok: &str) -> (&str, Option<&str>) {
    if tok.starts_with("--") {
        if let Some((k, v)) = tok.split_once('=') {
            return (k, Some(v));
        }
    }
    (tok, None)
}

pub fn parse_bool_flag(flag: &str, eq_val: Option<&str>) -> Result<bool, String> {
    match eq_val {
        None => Ok(true),
        Some(v) => match v.trim().to_ascii_lowercase().as_str() {
            "true" | "1" | "yes" | "on" => Ok(true),
            "false" | "0" | "no" | "off" => Ok(false),
            _ => Err(format!(
                "invalid boolean value for {flag}: '{v}' (expected true or false)"
            )),
        },
    }
}

fn take_val<'a>(
    args: &'a [String],
    i: &mut usize,
    flag: &str,
    eq_val: Option<&'a str>,
) -> Result<&'a str, String> {
    if let Some(v) = eq_val {
        Ok(v)
    } else {
        let v = args
            .get(*i + 1)
            .ok_or_else(|| format!("{flag} requires a value"))?;
        *i += 1;
        Ok(v.as_str())
    }
}

fn parse_lookahead(flag: &str, val: &str) -> Result<usize, String> {
    let n: usize = val
        .parse()
        .map_err(|_| format!("invalid {flag}: '{val}' (expected integer 0..=15)"))?;
    if n > 15 {
        return Err(format!("{flag} must be between 0 and 15 (got {n})"));
    }
    Ok(n)
}

/// Parsed options for `inferrax serve`, `inferrax launch`, and top-level `inferrax --model ...`.
#[derive(Clone, Debug, PartialEq)]
pub struct ServeArgs {
    pub model: String,
    pub model_name: Option<String>,
    pub harness: String,
    pub host: String,
    pub port: u16,
    pub port_explicit: bool,
    pub shared_cache_bytes: usize,
    pub shared_cache_explicit: bool,
    pub expert_cache_bytes: usize,
    pub max_sequences: usize,
    pub max_model_len: Option<usize>,
    pub token_budget: usize,
    pub lookahead: usize,
    pub lookahead_explicit: bool,
    pub no_draft: bool,
    pub draft: Option<String>,
    pub lora: Option<PathBuf>,
    pub draft_format: QuantFormat,
    pub draft_format_explicit: bool,
    pub draft_clip: Option<f32>,
    pub default_thinking: String,
    pub prefix_cache_entries: usize,
    pub prefix_cache_dir: Option<PathBuf>,
    pub prefix_cache_disk_bytes: u64,
    pub prefix_cache_min_tokens: usize,
    pub prefix_cache_key_file: Option<PathBuf>,
    pub kv_cache: KvCacheMode,
    pub target_quant: Option<QuantFormat>,
    pub act_quant: ActQuantMode,
    pub plain_mode: bool,
    pub config_only: bool,
    pub harness_args: Vec<String>,
    pub revision: Option<String>,
    pub offline: bool,
}

impl ServeArgs {
    /// Convert parsed CLI arguments + resolved local model path into a [`ServerConfig`].
    pub fn into_server_config(
        &self,
        model_path: PathBuf,
        default_display_name: String,
        resolved_draft: Option<PathBuf>,
    ) -> ServerConfig {
        let mut cfg = ServerConfig::new(model_path);
        cfg.model_name = self.model_name.clone().unwrap_or(default_display_name);
        cfg.harness = self.harness.clone();
        cfg.host = self.host.clone();
        cfg.port = self.port;
        cfg.shared_cache_bytes = self.shared_cache_bytes;
        cfg.shared_cache_explicit = self.shared_cache_explicit;
        cfg.expert_cache_bytes = self.expert_cache_bytes;
        cfg.max_sequences = self.max_sequences;
        cfg.max_model_len = self.max_model_len;
        cfg.token_budget = self.token_budget;
        let disable_draft = self.no_draft || (self.lookahead_explicit && self.lookahead == 0);
        cfg.lookahead = if disable_draft { 0 } else { self.lookahead };
        cfg.lookahead_explicit = self.lookahead_explicit || self.no_draft;
        cfg.draft_dir = if disable_draft { None } else { resolved_draft };
        cfg.lora_dir = self.lora.clone();
        cfg.draft_format = self.draft_format;
        cfg.draft_format_explicit = self.draft_format_explicit;
        cfg.draft_clip = self.draft_clip;
        cfg.default_thinking = self.default_thinking.clone();
        cfg.prefix_cache_entries = self.prefix_cache_entries;
        cfg.prefix_cache_dir = self.prefix_cache_dir.clone();
        cfg.prefix_cache_disk_bytes = self.prefix_cache_disk_bytes;
        cfg.prefix_cache_min_tokens = self.prefix_cache_min_tokens;
        cfg.prefix_cache_key_file = self.prefix_cache_key_file.clone();
        cfg.kv_cache = self.kv_cache;
        cfg.target_quant = self.target_quant;
        cfg.act_quant = self.act_quant;
        cfg
    }
}

/// Parsed options for `inferrax chat`.
#[derive(Clone, Debug, PartialEq)]
pub struct ChatArgs {
    pub model: String,
    pub shared_cache_bytes: usize,
    pub shared_cache_explicit: bool,
    pub expert_cache_bytes: usize,
    pub kv_cache: KvCacheMode,
    pub max_model_len: Option<usize>,
    pub max_tokens: Option<usize>,
    pub lookahead: usize,
    pub lookahead_explicit: bool,
    pub no_draft: bool,
    pub draft: Option<String>,
    pub lora: Option<PathBuf>,
    pub draft_format: QuantFormat,
    pub draft_format_explicit: bool,
    pub draft_clip: Option<f32>,
    pub thinking: String,
    pub system_prompt: Option<String>,
    pub prefix_cache_entries: usize,
    pub prefix_cache_dir: Option<PathBuf>,
    pub prefix_cache_disk_bytes: u64,
    pub prefix_cache_min_tokens: usize,
    pub prefix_cache_key_file: Option<PathBuf>,
    pub target_quant: Option<QuantFormat>,
    pub act_quant: ActQuantMode,
    pub revision: Option<String>,
    pub offline: bool,
}

/// Parsed options for `inferrax pack` / `inferrax convert`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PackArgs {
    pub source: String,
    pub out: PathBuf,
    pub quant: Option<QuantFormat>,
    pub quant_lm_head: bool,
    pub shard_size_bytes: Option<u64>,
    pub push_repo: Option<String>,
    pub private: bool,
    pub message: Option<String>,
    pub revision: Option<String>,
    pub offline: bool,
}

/// Parsed options for `inferrax push`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PushArgs {
    pub source: PathBuf,
    pub repo_id: String,
    pub private: bool,
    pub quant: Option<QuantFormat>,
    pub quant_lm_head: bool,
    pub shard_size_bytes: Option<u64>,
    pub message: Option<String>,
    pub revision: String,
}

/// Parsed options for `inferrax inspect`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InspectArgs {
    pub target: String,
    pub filter: Option<String>,
    pub verify: bool,
    pub revision: Option<String>,
    pub offline: bool,
}

/// Subcommand for `inferrax cache`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CacheAction {
    Status,
    Clear,
}

/// Parsed options for `inferrax cache <status|clear>`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CacheArgs {
    pub action: CacheAction,
    pub dir: Option<PathBuf>,
}

/// Top-level parsed CLI command.
#[derive(Clone, Debug, PartialEq)]
pub enum CliCommand {
    Help(Option<String>),
    Version,
    Bench { small: bool },
    Inspect(InspectArgs),
    Cache(CacheArgs),
    Serve(ServeArgs),
    Chat(ChatArgs),
    Pack(PackArgs),
    Push(PushArgs),
    LegacyGeneration {
        cmd: String,
        model: String,
        rest: Vec<String>,
    },
}

/// Whether `-h`/`--help` appears as a flag in `args`. A help token right
/// after a flag that takes a separate value is that flag's value, matching
/// how `take_val` consumes it in the subcommand parsers, so
/// `--system --help` sets a system prompt instead of printing help. The
/// `--flag=value` spelling never reaches here as a bare help token.
fn help_requested(args: &[String]) -> bool {
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => return true,
            // Every flag in the parsers below that takes a separate value.
            "--model" | "-m" | "--harness" | "--host" | "--port" | "--model-name"
            | "--shared-cache-mib" | "--expert-cache-mib" | "--expert-cap"
            | "--max-sequences" | "--concurrency" | "--max-concurrency" | "--cc"
            | "--max-model-len" | "--token-budget" | "--lookahead" | "--draft" | "--lora"
            | "--draft-format" | "--draft-clip" | "--thinking" | "--effort"
            | "--prefix-cache-entries" | "--prefix-cache-dir" | "--prefix-cache-disk-size"
            | "--prefix-cache-disk-gb" | "--prefix-cache-min-tokens"
            | "--prefix-cache-key-file" | "--kv-cache" | "--quant" | "--model-format"
            | "--act-quant" | "--revision" | "--max-tokens" | "--system" | "--src"
            | "--out" | "-o" | "--shard-size" | "--push" | "--message" | "--repo"
            | "--filter" | "--dir" => i += 1,
            _ => {}
        }
        i += 1;
    }
    false
}

/// Parse CLI arguments (excluding `argv[0]`) into a structured [`CliCommand`].
pub fn parse_cli_args(raw_args: &[String]) -> Result<CliCommand, String> {
    if raw_args.is_empty() {
        return Err("Usage: inferrax <command> [options] (run `inferrax --help` for full usage)".into());
    }

    let first = raw_args[0].as_str();
    if matches!(first, "-h" | "--help") && raw_args.len() == 1 {
        return Ok(CliCommand::Help(None));
    }
    if first == "help" {
        return match raw_args.len() {
            1 => Ok(CliCommand::Help(None)),
            2 => Ok(CliCommand::Help(Some(raw_args[1].clone()))),
            _ => Err("Usage: inferrax help [command]".into()),
        };
    }
    if matches!(first, "-V" | "--version") && raw_args.len() == 1 {
        return Ok(CliCommand::Version);
    }

    // Only inspect flags before `--` when checking for `-h` / `--help` so
    // `inferrax serve --model ... --harness xerxes -- --help` forwards `--help` to the harness.
    let sep_pos = raw_args
        .iter()
        .position(|a| a == "--")
        .unwrap_or(raw_args.len());
    let before_sep = &raw_args[..sep_pos];

    // Subcommand-specific `--help` / `-h`.
    if !first.starts_with('-')
        && before_sep.len() >= 2
        && help_requested(&before_sep[1..])
    {
        return Ok(CliCommand::Help(Some(first.to_owned())));
    }

    // Top-level flag invocation (e.g. `inferrax --model erfanzar/Qwen4-rax --harness xerxes ...`)
    // defaults directly to `serve` mode!
    if first.starts_with('-') {
        if help_requested(before_sep) {
            return Ok(CliCommand::Help(None));
        }
        return parse_serve_args(raw_args).map(CliCommand::Serve);
    }

    match first {
        "bench" => match raw_args.len() {
            1 => Ok(CliCommand::Bench { small: false }),
            2 if raw_args[1] == "--small" => Ok(CliCommand::Bench { small: true }),
            _ => Err("Usage: inferrax bench [--small]".into()),
        },
        "serve" => parse_serve_args(&raw_args[1..]).map(CliCommand::Serve),
        "launch" => parse_launch_args(&raw_args[1..]).map(CliCommand::Serve),
        "chat" => parse_chat_args(&raw_args[1..]).map(CliCommand::Chat),
        "pack" | "convert" => parse_pack_args(&raw_args[1..]).map(CliCommand::Pack),
        "push" => parse_push_args(&raw_args[1..]).map(CliCommand::Push),
        "inspect" => parse_inspect_args(&raw_args[1..]).map(CliCommand::Inspect),
        "cache" => parse_cache_args(&raw_args[1..]).map(CliCommand::Cache),
        "decode" | "generate" | "bench-decode" | "batch" | "bench-batch" => {
            if raw_args.len() < 2 {
                return Err(format!("Usage: inferrax {first} <MODEL> ..."));
            }
            let slice = &raw_args[1..];
            let mut model: Option<String> = None;
            let mut rest: Vec<String> = Vec::with_capacity(slice.len());
            let mut first_pos_idx: Option<usize> = None;
            let mut i = 0;
            let mut after_sep = false;
            while i < slice.len() {
                let tok = slice[i].as_str();
                if after_sep {
                    if first_pos_idx.is_none() {
                        first_pos_idx = Some(rest.len());
                    }
                    rest.push(slice[i].clone());
                    i += 1;
                    continue;
                }
                if tok == "--" {
                    after_sep = true;
                    rest.push(slice[i].clone());
                    i += 1;
                    continue;
                }
                if !tok.starts_with('-') {
                    if first_pos_idx.is_none() {
                        first_pos_idx = Some(rest.len());
                    }
                    rest.push(slice[i].clone());
                    i += 1;
                    continue;
                }
                let (flag, eq_val) = split_flag(tok);
                if matches!(flag, "--model" | "-m") {
                    if model.is_some() {
                        return Err("duplicate --model specification".into());
                    }
                    let val = take_val(slice, &mut i, flag, eq_val)?;
                    model = Some(val.to_owned());
                    i += 1;
                    continue;
                }
                let takes_value = eq_val.is_none()
                    && matches!(
                        flag,
                        "--quant"
                            | "--model-format"
                            | "--act-quant"
                            | "--kv-cache"
                            | "--max-model-len"
                            | "--revision"
                            | "--expert-cache-mib"
                            | "--expert-cap"
                            | "--shared-cache-mib"
                            | "--lookahead"
                            | "--draft"
                            | "--draft-format"
                            | "--draft-clip"
                    );
                rest.push(slice[i].clone());
                if takes_value && i + 1 < slice.len() {
                    i += 1;
                    rest.push(slice[i].clone());
                }
                i += 1;
            }
            let (model, rest) = if let Some(m) = model {
                (m, rest)
            } else if let Some(pos) = first_pos_idx {
                let m = rest.remove(pos);
                (m, rest)
            } else {
                return Err(format!("Usage: inferrax {first} <MODEL> ..."));
            };
            Ok(CliCommand::LegacyGeneration {
                cmd: first.to_owned(),
                model,
                rest,
            })
        }
        other => Err(format!(
            "unknown command '{other}' (run `inferrax --help` for usage)"
        )),
    }
}

pub fn parse_launch_args(raw: &[String]) -> Result<ServeArgs, String> {
    if raw.is_empty() || raw[0].starts_with('-') {
        return Err(
            "Usage: inferrax launch <xerxes|hermes|claude|codex|opencode> --model <PATH|ORG/REPO> [options] [-- <harness args...>]"
                .into(),
        );
    }
    let h = resolve_harness(&raw[0])?;
    if !h.is_launcher() {
        return Err(format!(
            "harness '{}' is a server-only mode; launchable harnesses are: xerxes, hermes, claude, codex, opencode",
            h.name()
        ));
    }
    parse_serve_args_with_harness(&raw[1..], h.name().to_owned(), true)
}

pub fn parse_serve_args(raw: &[String]) -> Result<ServeArgs, String> {
    parse_serve_args_with_harness(raw, "openai".to_owned(), false)
}

fn parse_serve_args_with_harness(
    raw: &[String],
    initial_harness: String,
    locked_harness: bool,
) -> Result<ServeArgs, String> {
    let (args, harness_args) = match raw.iter().position(|a| a == "--") {
        Some(idx) => (&raw[..idx], raw[idx + 1..].to_vec()),
        None => (raw, Vec::new()),
    };
    let mut model: Option<String> = None;
    let mut model_name: Option<String> = None;
    let mut harness = initial_harness;
    let mut host = "127.0.0.1".to_owned();
    let mut port: u16 = crate::server::DEFAULT_PORT;
    let mut port_explicit = false;
    let mut shared_cache_bytes: usize = 2048 << 20;
    let mut shared_cache_explicit = false;
    let mut expert_cache_bytes: usize = default_expert_cache_bytes();
    let mut max_sequences: usize = 8;
    let mut max_model_len: Option<usize> = None;
    let mut token_budget: usize = 24576;
    let mut lookahead: usize = 0;
    let mut lookahead_explicit = false;
    let mut no_draft = false;
    let mut draft: Option<String> = None;
    let mut lora: Option<PathBuf> = None;
    let mut draft_format = QuantFormat::MxFp4;
    let mut draft_format_explicit = false;
    let mut draft_clip: Option<f32> = None;
    let mut default_thinking: Option<String> = None;
    let mut prefix_cache_entries: usize = 1;
    let mut prefix_cache_dir: Option<PathBuf> = None;
    let mut prefix_cache_disk_bytes: u64 = crate::kv_store::DEFAULT_DISK_CAP;
    let mut prefix_cache_min_tokens: usize = crate::scheduler::DEFAULT_DISK_MIN_TOKENS;
    let mut prefix_cache_key_file: Option<PathBuf> = std::env::var_os("INFERRAX_PREFIX_CACHE_KEY_FILE")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from);
    let mut kv_cache = KvCacheMode::Fp16;
    let mut target_quant: Option<QuantFormat> = None;
    let mut act_quant = ActQuantMode::Auto;
    let mut plain_mode = false;
    let mut config_only = false;
    let mut revision: Option<String> = None;
    let mut offline = false;

    let mut i = 0;
    while i < args.len() {
        let tok = args[i].as_str();
        if !tok.starts_with('-') {
            if model.is_some() {
                return Err(format!("unexpected positional argument: '{tok}'"));
            }
            model = Some(tok.to_owned());
            i += 1;
            continue;
        }
        let (flag, eq_val) = split_flag(tok);
        match flag {
            "--plain" | "--no-tui" => plain_mode = parse_bool_flag(flag, eq_val)?,
            "--config-only" | "--no-launch" => config_only = parse_bool_flag(flag, eq_val)?,
            "--offline" => offline = parse_bool_flag(flag, eq_val)?,
            "--no-draft" => no_draft = parse_bool_flag(flag, eq_val)?,
            "--model" | "-m" => {
                if model.is_some() {
                    return Err("duplicate --model specification".into());
                }
                let val = take_val(args, &mut i, flag, eq_val)?;
                model = Some(val.to_owned());
            }
            "--harness" => {
                if locked_harness {
                    return Err(format!(
                        "cannot combine `inferrax launch {harness}` with `--harness`"
                    ));
                }
                let val = take_val(args, &mut i, flag, eq_val)?;
                let h = resolve_harness(val)?;
                harness = h.name().to_owned();
            }
            "--host" => {
                host = take_val(args, &mut i, flag, eq_val)?.to_owned();
            }
            "--port" => {
                let val = take_val(args, &mut i, flag, eq_val)?;
                port = val
                    .parse()
                    .map_err(|_| format!("invalid --port value: {val}"))?;
                port_explicit = true;
            }
            "--model-name" => {
                model_name = Some(take_val(args, &mut i, flag, eq_val)?.to_owned());
            }
            "--shared-cache-mib" => {
                let val = take_val(args, &mut i, flag, eq_val)?;
                let bytes = parse_byte_size(flag, val, true)?;
                shared_cache_bytes =
                    usize::try_from(bytes).map_err(|_| "invalid --shared-cache-mib size")?;
                shared_cache_explicit = true;
            }
            "--expert-cache-mib" | "--expert-cap" => {
                let val = take_val(args, &mut i, flag, eq_val)?;
                let bytes = parse_byte_size(flag, val, true)?;
                expert_cache_bytes =
                    usize::try_from(bytes).map_err(|_| format!("invalid {flag} size"))?;
            }
            "--max-sequences" | "--concurrency" | "--max-concurrency" | "--cc" => {
                let val = take_val(args, &mut i, flag, eq_val)?;
                max_sequences = positive(flag, val, 4096)?;
            }
            "--max-model-len" => {
                let val = take_val(args, &mut i, flag, eq_val)?;
                max_model_len = Some(parse_token_count(flag, val, i32::MAX as usize - 1)?);
            }
            "--token-budget" => {
                let val = take_val(args, &mut i, flag, eq_val)?;
                token_budget = parse_token_count(flag, val, i32::MAX as usize)?;
            }
            "--lookahead" => {
                let val = take_val(args, &mut i, flag, eq_val)?;
                lookahead = parse_lookahead(flag, val)?;
                lookahead_explicit = true;
            }
            "--draft" => {
                draft = Some(take_val(args, &mut i, flag, eq_val)?.to_owned());
            }
            "--lora" => {
                lora = Some(PathBuf::from(take_val(args, &mut i, flag, eq_val)?));
            }
            "--draft-format" => {
                let val = take_val(args, &mut i, flag, eq_val)?;
                draft_format = QuantFormat::parse(val)?;
                draft_format_explicit = true;
            }
            "--draft-clip" => {
                let val = take_val(args, &mut i, flag, eq_val)?;
                if val.eq_ignore_ascii_case("auto") {
                    draft_clip = None;
                } else {
                    let v = val
                        .parse::<f32>()
                        .ok()
                        .filter(|v| v.is_finite() && (0.0..=1.0).contains(v))
                        .ok_or_else(|| format!("invalid --draft-clip: {val}"))?;
                    draft_clip = Some(v);
                }
            }
            "--thinking" | "--effort" => {
                let val = take_val(args, &mut i, flag, eq_val)?;
                default_thinking = Some(parse_thinking_effort(flag, val)?);
            }
            "--prefix-cache-entries" => {
                let val = take_val(args, &mut i, flag, eq_val)?;
                prefix_cache_entries = val
                    .parse()
                    .map_err(|_| format!("invalid --prefix-cache-entries: {val}"))?;
            }
            "--prefix-cache-dir" => {
                let val = take_val(args, &mut i, flag, eq_val)?;
                if val.is_empty() {
                    return Err("--prefix-cache-dir cannot be empty".into());
                }
                prefix_cache_dir = Some(PathBuf::from(val));
            }
            "--prefix-cache-disk-size" => {
                let val = take_val(args, &mut i, flag, eq_val)?;
                prefix_cache_disk_bytes = parse_byte_size(flag, val, false)?;
            }
            "--prefix-cache-disk-gb" => {
                let val = take_val(args, &mut i, flag, eq_val)?;
                let trimmed = val.trim();
                if trimmed.is_empty() {
                    return Err(format!("invalid {flag} size: '{val}'"));
                }
                let with_unit = if trimmed.chars().last().is_some_and(|c| c.is_ascii_alphabetic()) {
                    trimmed.to_owned()
                } else {
                    format!("{trimmed}g")
                };
                prefix_cache_disk_bytes = parse_byte_size(flag, &with_unit, false)?;
            }
            "--no-disk-cache" => {
                if parse_bool_flag(flag, eq_val)? {
                    prefix_cache_disk_bytes = 0;
                }
            }
            "--prefix-cache-min-tokens" => {
                let val = take_val(args, &mut i, flag, eq_val)?;
                prefix_cache_min_tokens = parse_token_count(flag, val, i32::MAX as usize)?;
            }
            "--prefix-cache-key-file" => {
                let val = take_val(args, &mut i, flag, eq_val)?;
                if val.is_empty() {
                    return Err(format!("{flag} path cannot be empty"));
                }
                prefix_cache_key_file = Some(PathBuf::from(val));
            }
            "--kv-cache" => {
                let val = take_val(args, &mut i, flag, eq_val)?;
                kv_cache = KvCacheMode::parse(val)?;
            }
            "--quant" | "--model-format" => {
                let val = take_val(args, &mut i, flag, eq_val)?;
                if val.eq_ignore_ascii_case("native") || val.eq_ignore_ascii_case("auto") {
                    target_quant = None;
                } else {
                    target_quant = Some(QuantFormat::parse(val)?);
                }
            }
            "--act-quant" => {
                let val = take_val(args, &mut i, flag, eq_val)?;
                act_quant = ActQuantMode::parse(val)?;
            }
            "--revision" => {
                let val = take_val(args, &mut i, flag, eq_val)?;
                validate_revision(val)?;
                revision = Some(val.to_owned());
            }
            other => return Err(format!("unknown serve option: {other}")),
        }
        i += 1;
    }

    let model = model.ok_or_else(|| {
        "missing model path or Hugging Face repo (pass --model <PATH|ORG/REPO> or positional <MODEL_DIR>)"
            .to_owned()
    })?;
    let default_thinking = match default_thinking {
        Some(t) => t,
        None => resolve_harness(&harness)?.default_thinking().to_owned(),
    };

    Ok(ServeArgs {
        model,
        model_name,
        harness,
        host,
        port,
        port_explicit,
        shared_cache_bytes,
        shared_cache_explicit,
        expert_cache_bytes,
        max_sequences,
        max_model_len,
        token_budget,
        lookahead,
        lookahead_explicit,
        no_draft,
        draft,
        lora,
        draft_format,
        draft_format_explicit,
        draft_clip,
        default_thinking,
        prefix_cache_entries,
        prefix_cache_dir,
        prefix_cache_disk_bytes,
        prefix_cache_min_tokens,
        prefix_cache_key_file,
        kv_cache,
        target_quant,
        act_quant,
        plain_mode,
        config_only,
        harness_args,
        revision,
        offline,
    })
}

pub fn parse_chat_args(raw: &[String]) -> Result<ChatArgs, String> {
    let args = raw;
    let mut model: Option<String> = None;
    let mut shared_cache_bytes: usize = 2048 << 20;
    let mut shared_cache_explicit = false;
    let mut expert_cache_bytes: usize = default_expert_cache_bytes();
    let mut kv_cache = KvCacheMode::Fp16;
    let mut max_model_len: Option<usize> = None;
    let mut max_tokens: Option<usize> = None;
    let mut lookahead: usize = 0;
    let mut lookahead_explicit = false;
    let mut no_draft = false;
    let mut draft: Option<String> = None;
    let mut lora: Option<PathBuf> = None;
    let mut draft_format = QuantFormat::MxFp4;
    let mut draft_format_explicit = false;
    let mut draft_clip: Option<f32> = None;
    let mut thinking = "high".to_owned();
    let mut system_prompt: Option<String> = None;
    let mut prefix_cache_entries: usize = 1;
    let mut prefix_cache_dir: Option<PathBuf> = None;
    let mut prefix_cache_disk_bytes: u64 = crate::kv_store::DEFAULT_DISK_CAP;
    let mut prefix_cache_min_tokens: usize = crate::scheduler::DEFAULT_DISK_MIN_TOKENS;
    let mut prefix_cache_key_file: Option<PathBuf> = std::env::var_os("INFERRAX_PREFIX_CACHE_KEY_FILE")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from);
    let mut target_quant: Option<QuantFormat> = None;
    let mut act_quant = ActQuantMode::Auto;
    let mut revision: Option<String> = None;
    let mut offline = false;

    let mut i = 0;
    while i < args.len() {
        let tok = args[i].as_str();
        if !tok.starts_with('-') {
            if model.is_some() {
                return Err(format!("unexpected positional argument: '{tok}'"));
            }
            model = Some(tok.to_owned());
            i += 1;
            continue;
        }
        let (flag, eq_val) = split_flag(tok);
        match flag {
            "--offline" => offline = parse_bool_flag(flag, eq_val)?,
            "--no-draft" => no_draft = parse_bool_flag(flag, eq_val)?,
            "--model" | "-m" => {
                if model.is_some() {
                    return Err("duplicate --model specification".into());
                }
                let val = take_val(args, &mut i, flag, eq_val)?;
                model = Some(val.to_owned());
            }
            "--shared-cache-mib" => {
                let val = take_val(args, &mut i, flag, eq_val)?;
                let bytes = parse_byte_size(flag, val, true)?;
                shared_cache_bytes =
                    usize::try_from(bytes).map_err(|_| "invalid --shared-cache-mib size")?;
                shared_cache_explicit = true;
            }
            "--expert-cache-mib" | "--expert-cap" => {
                let val = take_val(args, &mut i, flag, eq_val)?;
                let bytes = parse_byte_size(flag, val, true)?;
                expert_cache_bytes =
                    usize::try_from(bytes).map_err(|_| format!("invalid {flag} size"))?;
            }
            "--max-model-len" => {
                let val = take_val(args, &mut i, flag, eq_val)?;
                max_model_len = Some(parse_token_count(flag, val, i32::MAX as usize - 1)?);
            }
            "--max-tokens" => {
                let val = take_val(args, &mut i, flag, eq_val)?;
                max_tokens = Some(parse_token_count(flag, val, i32::MAX as usize - 1)?);
            }
            "--lookahead" => {
                let val = take_val(args, &mut i, flag, eq_val)?;
                lookahead = parse_lookahead(flag, val)?;
                lookahead_explicit = true;
            }
            "--draft" => {
                draft = Some(take_val(args, &mut i, flag, eq_val)?.to_owned());
            }
            "--lora" => {
                lora = Some(PathBuf::from(take_val(args, &mut i, flag, eq_val)?));
            }
            "--draft-format" => {
                let val = take_val(args, &mut i, flag, eq_val)?;
                draft_format = QuantFormat::parse(val)?;
                draft_format_explicit = true;
            }
            "--draft-clip" => {
                let val = take_val(args, &mut i, flag, eq_val)?;
                if val.eq_ignore_ascii_case("auto") {
                    draft_clip = None;
                } else {
                    let v = val
                        .parse::<f32>()
                        .ok()
                        .filter(|v| v.is_finite() && (0.0..=1.0).contains(v))
                        .ok_or_else(|| format!("invalid --draft-clip: {val}"))?;
                    draft_clip = Some(v);
                }
            }
            "--thinking" | "--effort" => {
                let val = take_val(args, &mut i, flag, eq_val)?;
                thinking = parse_thinking_effort(flag, val)?;
            }
            "--system" => {
                system_prompt = Some(take_val(args, &mut i, flag, eq_val)?.to_owned());
            }
            "--kv-cache" => {
                let val = take_val(args, &mut i, flag, eq_val)?;
                kv_cache = KvCacheMode::parse(val)?;
            }
            "--prefix-cache-entries" => {
                let val = take_val(args, &mut i, flag, eq_val)?;
                prefix_cache_entries = val
                    .parse()
                    .map_err(|_| format!("invalid --prefix-cache-entries: {val}"))?;
            }
            "--prefix-cache-dir" => {
                let val = take_val(args, &mut i, flag, eq_val)?;
                if val.is_empty() {
                    return Err("--prefix-cache-dir cannot be empty".into());
                }
                prefix_cache_dir = Some(PathBuf::from(val));
            }
            "--prefix-cache-disk-size" => {
                let val = take_val(args, &mut i, flag, eq_val)?;
                prefix_cache_disk_bytes = parse_byte_size(flag, val, false)?;
            }
            "--prefix-cache-disk-gb" => {
                let val = take_val(args, &mut i, flag, eq_val)?;
                let trimmed = val.trim();
                if trimmed.is_empty() {
                    return Err(format!("invalid {flag} size: '{val}'"));
                }
                let with_unit = if trimmed.chars().last().is_some_and(|c| c.is_ascii_alphabetic()) {
                    trimmed.to_owned()
                } else {
                    format!("{trimmed}g")
                };
                prefix_cache_disk_bytes = parse_byte_size(flag, &with_unit, false)?;
            }
            "--no-disk-cache" => {
                if parse_bool_flag(flag, eq_val)? {
                    prefix_cache_disk_bytes = 0;
                }
            }
            "--prefix-cache-min-tokens" => {
                let val = take_val(args, &mut i, flag, eq_val)?;
                prefix_cache_min_tokens = parse_token_count(flag, val, i32::MAX as usize)?;
            }
            "--prefix-cache-key-file" => {
                let val = take_val(args, &mut i, flag, eq_val)?;
                if val.is_empty() {
                    return Err(format!("{flag} path cannot be empty"));
                }
                prefix_cache_key_file = Some(PathBuf::from(val));
            }
            "--quant" | "--model-format" => {
                let val = take_val(args, &mut i, flag, eq_val)?;
                if val.eq_ignore_ascii_case("native") || val.eq_ignore_ascii_case("auto") {
                    target_quant = None;
                } else {
                    target_quant = Some(QuantFormat::parse(val)?);
                }
            }
            "--act-quant" => {
                let val = take_val(args, &mut i, flag, eq_val)?;
                act_quant = ActQuantMode::parse(val)?;
            }
            "--revision" => {
                let val = take_val(args, &mut i, flag, eq_val)?;
                validate_revision(val)?;
                revision = Some(val.to_owned());
            }
            other => return Err(format!("unknown chat option: {other}")),
        }
        i += 1;
    }

    let model = model.ok_or_else(|| {
        "missing model path or Hugging Face repo (pass --model <PATH|ORG/REPO> or positional <MODEL_DIR>)"
            .to_owned()
    })?;
    Ok(ChatArgs {
        model,
        shared_cache_bytes,
        shared_cache_explicit,
        expert_cache_bytes,
        kv_cache,
        max_model_len,
        max_tokens,
        lookahead,
        lookahead_explicit,
        no_draft,
        draft,
        lora,
        draft_format,
        draft_format_explicit,
        draft_clip,
        thinking,
        system_prompt,
        prefix_cache_entries,
        prefix_cache_dir,
        prefix_cache_disk_bytes,
        prefix_cache_min_tokens,
        prefix_cache_key_file,
        target_quant,
        act_quant,
        revision,
        offline,
    })
}

pub fn parse_pack_args(raw: &[String]) -> Result<PackArgs, String> {
    let args = raw;
    let mut source: Option<String> = None;
    let mut out: Option<PathBuf> = None;
    let mut quant: Option<QuantFormat> = None;
    let mut quant_lm_head = false;
    let mut shard_size_bytes: Option<u64> = None;
    let mut push_repo: Option<String> = None;
    let mut private = false;
    let mut message: Option<String> = None;
    let mut revision: Option<String> = None;
    let mut offline = false;

    let mut i = 0;
    while i < args.len() {
        let tok = args[i].as_str();
        if !tok.starts_with('-') {
            if source.is_none() {
                source = Some(tok.to_owned());
                i += 1;
                continue;
            }
            return Err(format!("unexpected positional argument: '{tok}'"));
        }
        let (flag, eq_val) = split_flag(tok);
        match flag {
            "--quant-lm-head" => quant_lm_head = parse_bool_flag(flag, eq_val)?,
            "--private" => private = parse_bool_flag(flag, eq_val)?,
            "--offline" => offline = parse_bool_flag(flag, eq_val)?,
            "--model" | "-m" | "--src" => {
                if source.is_some() {
                    return Err("duplicate source/model specification".into());
                }
                let val = take_val(args, &mut i, flag, eq_val)?;
                source = Some(val.to_owned());
            }
            "--out" | "-o" => {
                let val = take_val(args, &mut i, flag, eq_val)?;
                out = Some(PathBuf::from(val));
            }
            "--quant" | "--model-format" => {
                let val = take_val(args, &mut i, flag, eq_val)?;
                if val.eq_ignore_ascii_case("native") || val.eq_ignore_ascii_case("auto") {
                    quant = None;
                } else {
                    quant = Some(QuantFormat::parse(val)?);
                }
            }
            "--shard-size" => {
                let val = take_val(args, &mut i, flag, eq_val)?;
                let bytes = parse_byte_size(flag, val, false)?;
                if bytes < 64 * 1024 {
                    return Err("--shard-size must be at least 64KiB".into());
                }
                shard_size_bytes = Some(bytes);
            }
            "--push" => {
                let val = take_val(args, &mut i, flag, eq_val)?;
                validate_repo_id(val)?;
                push_repo = Some(val.to_owned());
            }
            "--message" => {
                message = Some(take_val(args, &mut i, flag, eq_val)?.to_owned());
            }
            "--revision" => {
                let val = take_val(args, &mut i, flag, eq_val)?;
                validate_revision(val)?;
                revision = Some(val.to_owned());
            }
            other => return Err(format!("unknown pack option: {other}")),
        }
        i += 1;
    }

    let source = source.ok_or("Usage: inferrax pack <SRC> --out <DST.rax|DIR> [--quant <FMT>]")?;
    let out = out.ok_or("pack/convert requires --out <DST.rax|DIR>")?;
    Ok(PackArgs {
        source,
        out,
        quant,
        quant_lm_head,
        shard_size_bytes,
        push_repo,
        private,
        message,
        revision,
        offline,
    })
}

pub fn parse_push_args(raw: &[String]) -> Result<PushArgs, String> {
    let args = raw;
    let mut source: Option<PathBuf> = None;
    let mut repo_id: Option<String> = None;
    let mut private = false;
    let mut quant: Option<QuantFormat> = None;
    let mut quant_lm_head = false;
    let mut shard_size_bytes: Option<u64> = None;
    let mut message: Option<String> = None;
    let mut revision = "main".to_owned();

    let mut i = 0;
    while i < args.len() {
        let tok = args[i].as_str();
        if !tok.starts_with('-') {
            if source.is_none() {
                source = Some(PathBuf::from(tok));
                i += 1;
                continue;
            }
            if repo_id.is_none() {
                validate_repo_id(tok)?;
                repo_id = Some(tok.to_owned());
                i += 1;
                continue;
            }
            return Err(format!("unexpected positional argument: '{tok}'"));
        }
        let (flag, eq_val) = split_flag(tok);
        match flag {
            "--private" => private = parse_bool_flag(flag, eq_val)?,
            "--quant-lm-head" => quant_lm_head = parse_bool_flag(flag, eq_val)?,
            "--model" | "-m" | "--src" => {
                if source.is_some() {
                    return Err("duplicate source path specification".into());
                }
                let val = take_val(args, &mut i, flag, eq_val)?;
                source = Some(PathBuf::from(val));
            }
            "--repo" => {
                if repo_id.is_some() {
                    return Err("duplicate repository specification".into());
                }
                let val = take_val(args, &mut i, flag, eq_val)?;
                validate_repo_id(val)?;
                repo_id = Some(val.to_owned());
            }
            "--quant" | "--model-format" => {
                let val = take_val(args, &mut i, flag, eq_val)?;
                if val.eq_ignore_ascii_case("native") || val.eq_ignore_ascii_case("auto") {
                    quant = None;
                } else {
                    quant = Some(QuantFormat::parse(val)?);
                }
            }
            "--shard-size" => {
                let val = take_val(args, &mut i, flag, eq_val)?;
                let bytes = parse_byte_size(flag, val, false)?;
                if bytes < 64 * 1024 {
                    return Err("--shard-size must be at least 64KiB".into());
                }
                shard_size_bytes = Some(bytes);
            }
            "--message" => {
                message = Some(take_val(args, &mut i, flag, eq_val)?.to_owned());
            }
            "--revision" => {
                let val = take_val(args, &mut i, flag, eq_val)?;
                validate_revision(val)?;
                revision = val.to_owned();
            }
            other => return Err(format!("unknown push option: {other}")),
        }
        i += 1;
    }

    let source = source.ok_or("Usage: inferrax push <LOCAL_DIR_OR_RAX> <ORG/REPO> [options]")?;
    let repo_id = repo_id.ok_or("Usage: inferrax push <LOCAL_DIR_OR_RAX> <ORG/REPO> [options]")?;
    Ok(PushArgs {
        source,
        repo_id,
        private,
        quant,
        quant_lm_head,
        shard_size_bytes,
        message,
        revision,
    })
}

pub fn parse_inspect_args(raw: &[String]) -> Result<InspectArgs, String> {
    let args = raw;
    let mut target: Option<String> = None;
    let mut filter: Option<String> = None;
    let mut verify = false;
    let mut revision: Option<String> = None;
    let mut offline = false;

    let mut i = 0;
    while i < args.len() {
        let tok = args[i].as_str();
        if !tok.starts_with('-') {
            if target.is_none() {
                target = Some(tok.to_owned());
            } else if filter.is_none() {
                filter = Some(tok.to_owned());
            } else {
                return Err(format!("unexpected positional argument: '{tok}'"));
            }
            i += 1;
            continue;
        }
        let (flag, eq_val) = split_flag(tok);
        match flag {
            "--verify" => verify = parse_bool_flag(flag, eq_val)?,
            "--offline" => offline = parse_bool_flag(flag, eq_val)?,
            "--model" | "-m" => {
                if target.is_some() {
                    return Err("duplicate target/model specification".into());
                }
                let val = take_val(args, &mut i, flag, eq_val)?;
                target = Some(val.to_owned());
            }
            "--filter" => {
                filter = Some(take_val(args, &mut i, flag, eq_val)?.to_owned());
            }
            "--revision" => {
                let val = take_val(args, &mut i, flag, eq_val)?;
                validate_revision(val)?;
                revision = Some(val.to_owned());
            }
            other => return Err(format!("unknown inspect option: {other}")),
        }
        i += 1;
    }

    let target = target.ok_or("Usage: inferrax inspect <DIR|FILE.rax|ORG/REPO> [FILTER] [--verify]")?;
    Ok(InspectArgs {
        target,
        filter,
        verify,
        revision,
        offline,
    })
}

pub fn parse_cache_args(raw: &[String]) -> Result<CacheArgs, String> {
    if raw.is_empty() {
        return Err("Usage: inferrax cache <status|clear> [--dir <PATH>]".into());
    }
    let action = match raw[0].as_str() {
        "status" => CacheAction::Status,
        "clear" => CacheAction::Clear,
        other => {
            return Err(format!(
                "unknown cache subcommand '{other}' (expected 'status' or 'clear')"
            ));
        }
    };
    let args = &raw[1..];
    let mut dir: Option<PathBuf> = None;
    let mut i = 0;
    while i < args.len() {
        let tok = args[i].as_str();
        let (flag, eq_val) = split_flag(tok);
        match flag {
            "--dir" | "--prefix-cache-dir" => {
                let val = take_val(args, &mut i, flag, eq_val)?;
                if val.is_empty() {
                    return Err(format!("{flag} cannot be empty"));
                }
                dir = Some(PathBuf::from(val));
            }
            other => return Err(format!("unknown cache option: {other}")),
        }
        i += 1;
    }
    Ok(CacheArgs { action, dir })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(raw: &[&str]) -> Vec<String> {
        raw.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn help_token_as_flag_value_is_consumed_as_the_value() {
        match parse_cli_args(&args(&["chat", "--model", "m", "--system", "--help"])).unwrap() {
            CliCommand::Chat(chat) => assert_eq!(chat.system_prompt.as_deref(), Some("--help")),
            other => panic!("expected chat, got {other:?}"),
        }
        match parse_cli_args(&args(&["serve", "--model", "m", "--model-name", "-h"])).unwrap() {
            CliCommand::Serve(serve) => assert_eq!(serve.model_name.as_deref(), Some("-h")),
            other => panic!("expected serve, got {other:?}"),
        }
        match parse_cli_args(&args(&["pack", "src", "--out", "dst", "--message", "--help"]))
            .unwrap()
        {
            CliCommand::Pack(pack) => assert_eq!(pack.message.as_deref(), Some("--help")),
            other => panic!("expected pack, got {other:?}"),
        }
    }

    #[test]
    fn standalone_help_token_still_requests_help() {
        for raw in [
            &["serve", "--help"][..],
            &["chat", "--offline", "--help"][..],
            &["serve", "--model", "m", "--help"][..],
            &["--model", "m", "--help"][..],
        ] {
            assert!(
                matches!(parse_cli_args(&args(raw)).unwrap(), CliCommand::Help(_)),
                "args={raw:?}"
            );
        }
    }
}
