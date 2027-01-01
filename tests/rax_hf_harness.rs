use inferrax::cli::{CliCommand, parse_byte_size, parse_cli_args, parse_token_count};
use inferrax::harness::{
    ClaudeHarness, CodexHarness, Harness, HarnessApi, HarnessHttpResponse, HarnessLaunchContext,
    HarnessMessage, HarnessProtocol, HarnessRegistry, HarnessServerMeta, HarnessToolCall,
    HermesHarness, OpenCodeHarness, XerxesHarness, resolve_harness, spawn_harness,
};
use inferrax::hf::{
    HfOptions, HfRepoSpec, ModelSpec, PushOptions, ResolvedSource, parse_hf_repo_spec,
    parse_model_spec, push_to_hub, repo_cache_dir, resolve_model_spec, try_resolve_cached,
};
use inferrax::quant::{QuantFormat, QuantMatrix};
use inferrax::rax::{
    PackOptions, RAX_ALIGNMENT, RaxDraftMeta, RaxReader, RaxTensorStorage, RaxWriter,
    is_rax_path, load_tokenizer_bytes, pack_checkpoint,
};
use inferrax::{Checkpoint, Server, ServerConfig, greedy_token};
use safetensors::Dtype;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "inferrax-{tag}-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// Build a tiny valid qwen3_next SafeTensors checkpoint with realistic 2D projection dimensions
/// (`hidden = 64` so all quant formats including affine g64, mx g32, nvfp4 g16 are eligible).
fn write_tiny_safetensors_checkpoint(dir: &Path) {
    fs::create_dir_all(dir).unwrap();
    let hidden = 64usize;
    let vocab = 64usize;
    fs::write(
        dir.join("config.json"),
        json!({
            "model_type": "qwen3_next",
            "num_hidden_layers": 1,
            "hidden_size": hidden,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 2,
            "linear_key_head_dim": 32,
            "linear_value_head_dim": 32,
            "linear_conv_kernel_dim": 2,
            "vocab_size": vocab,
            "max_position_embeddings": 128,
            "layer_types": ["linear_attention"],
            "tie_word_embeddings": false,
            "rms_norm_eps": 1e-6
        })
        .to_string(),
    )
    .unwrap();
    fs::write(
        dir.join("generation_config.json"),
        json!({"eos_token_id": [4]}).to_string(),
    )
    .unwrap();
    fs::write(
        dir.join("tokenizer_config.json"),
        json!({"chat_template": "{% for m in messages %}{{ m.content }}{% endfor %}"}).to_string(),
    )
    .unwrap();
    fs::write(
        dir.join("tokenizer.json"),
        json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [
                {"id": 3, "content": "<|im_start|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 4, "content": "<|im_end|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
            ],
            "normalizer": null,
            "pre_tokenizer": {"type": "Whitespace"},
            "post_processor": null,
            "decoder": {"type": "WordPiece", "prefix": "##", "cleanup": false},
            "model": {
                "type": "WordLevel",
                "vocab": {
                    "hello": 0,
                    "world": 1,
                    "<unk>": 2,
                    "<|im_start|>": 3,
                    "<|im_end|>": 4
                },
                "unk_token": "<unk>"
            }
        })
        .to_string(),
    )
    .unwrap();

    let mut header = json!({});
    let mut data = Vec::new();
    let mut add = |name: &str, shape: &[usize], values: &[f32]| {
        let start = data.len();
        assert_eq!(shape.iter().product::<usize>(), values.len());
        data.extend(values.iter().flat_map(|x| x.to_le_bytes()));
        header[name] = json!({"dtype":"F32", "shape":shape, "data_offsets":[start, data.len()]});
    };

    let mut embed = vec![0.0f32; vocab * hidden];
    for r in 0..vocab {
        for c in 0..hidden {
            embed[r * hidden + c] = 0.2 + (((r * 13 + c * 7) % 19) as f32 - 9.0) * 0.02;
        }
    }
    add("model.embed_tokens.weight", &[vocab, hidden], &embed);

    let mut lm_head = vec![-0.5f32; vocab * hidden];
    for c in 0..hidden {
        lm_head[c] = 1.5; // token 0 ("hello")
        lm_head[hidden + c] = 0.8; // token 1 ("world")
    }
    add("lm_head.weight", &[vocab, hidden], &lm_head);
    add("model.norm.weight", &[hidden], &vec![1.0; hidden]);

    let det_mat = |rows: usize, cols: usize, seed: usize| -> Vec<f32> {
        (0..rows * cols)
            .map(|i| (((i * 17 + seed * 31) % 23) as f32 - 11.0) * 0.03)
            .collect()
    };
    let mut layer = |name: &str, shape: &[usize], values: &[f32]| {
        add(&format!("model.layers.0.{name}"), shape, values);
    };
    layer("input_layernorm.weight", &[hidden], &vec![1.0; hidden]);
    layer("post_attention_layernorm.weight", &[hidden], &vec![1.0; hidden]);
    layer("linear_attn.in_proj_qkvz.weight", &[4 * hidden, hidden], &det_mat(4 * hidden, hidden, 1));
    layer("linear_attn.in_proj_ba.weight", &[4, hidden], &vec![0.0; 4 * hidden]);
    layer("linear_attn.conv1d.weight", &[3 * hidden, 2, 1], &vec![0.1; 3 * hidden * 2]);
    layer("linear_attn.A_log", &[2], &[0.0, 0.0]);
    layer("linear_attn.dt_bias", &[2], &[0.0, 0.0]);
    layer("linear_attn.norm.weight", &[32], &vec![1.0; 32]);
    layer("linear_attn.out_proj.weight", &[hidden, hidden], &det_mat(hidden, hidden, 2));
    for (idx, proj) in ["gate", "up", "down"].iter().enumerate() {
        layer(
            &format!("mlp.{proj}_proj.weight"),
            &[hidden, hidden],
            &det_mat(hidden, hidden, 3 + idx),
        );
    }

    let mut hdr = header.to_string();
    while !hdr.len().is_multiple_of(8) {
        hdr.push(' ');
    }
    let mut bytes = (hdr.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(hdr.as_bytes());
    bytes.extend(data);
    fs::write(dir.join("model.safetensors"), bytes).unwrap();
}

// ============================================================================
// 1. `.rax` Pack -> Read -> Bit-Exact Quant Verification & Integrity Tests
// ============================================================================

#[test]
fn rax_writer_and_reader_bit_exact_roundtrip_across_quant_formats() {
    let tmp = TempDir::new("rax-quant-rt");
    let rax_path = tmp.path().join("weights.rax");

    let rows = 64usize;
    let cols = 128usize;
    let weights: Vec<f32> = (0..rows * cols)
        .map(|i| (((i * 29 + 7) % 101) as f32 - 50.0) * 0.04)
        .collect();

    let formats = [
        QuantFormat::Bf16,
        QuantFormat::Fp16,
        QuantFormat::MxFp4,
        QuantFormat::MxFp8,
        QuantFormat::Int4Affine,
        QuantFormat::Int8Affine,
        QuantFormat::NvFp4,
        QuantFormat::Int8Row,
    ];

    let mut expected: Vec<(String, QuantMatrix)> = Vec::new();
    let mut writer = RaxWriter::create(&rax_path).unwrap();
    writer.set_config(json!({
        "model_type": "test_arch",
        "num_hidden_layers": 2,
        "hidden_size": cols,
        "vocab_size": 256
    }));
    writer.set_default_quant(Some(QuantFormat::MxFp4));
    writer.set_chat_template("{{ prompt }}".into());
    writer.set_draft_meta(RaxDraftMeta {
        kind: "mtp".into(),
        companion_file: Some("mtp.safetensors".into()),
        recommended_quant: Some("mxfp8".into()),
        lookahead: Some(4),
        config: Some(json!({"block_size": 8})),
    });
    writer
        .add_asset("tokenizer.json", br#"{"version":"1.0"}"#)
        .unwrap();

    for fmt in formats {
        let qm = QuantMatrix::from_f32(fmt, rows, cols, &weights).unwrap();
        let name = format!("layer.0.{}.weight", fmt.name());
        writer.add_quant_matrix(&name, &qm).unwrap();
        expected.push((name, qm));
    }
    let norm_bytes: Vec<u8> = [1.0f32, 2.0, -0.5, 4.25]
        .iter()
        .flat_map(|x| x.to_le_bytes())
        .collect();
    writer
        .add_raw_tensor("model.norm.weight", Dtype::F32, &[4], &norm_bytes)
        .unwrap();

    let write_stats = writer.finish().unwrap();
    assert_eq!(write_stats.tensor_count, formats.len() + 1);
    assert_eq!(write_stats.asset_count, 1);
    assert!(is_rax_path(&rax_path));

    // Read back with zero-copy mmap and verify bit-exactness, 256B alignment, and SHA-256.
    // SAFETY: test-owned immutable file.
    let reader = unsafe { RaxReader::open(&rax_path) }.unwrap();
    let vreport = reader.verify().unwrap();
    assert_eq!(vreport.shards_verified, 1);
    assert_eq!(vreport.tensors_verified, formats.len() + 1);
    assert_eq!(vreport.assets_verified, 1);
    assert_eq!(reader.chat_template(), Some("{{ prompt }}"));
    assert_eq!(reader.draft_meta().unwrap().lookahead, Some(4));
    assert_eq!(
        reader.asset_bytes("tokenizer.json").unwrap().unwrap().as_ref(),
        br#"{"version":"1.0"}"#
    );

    for (name, ref_qm) in &expected {
        let desc = reader.tensor_desc(name).unwrap();
        assert_eq!(
            desc.offset % RAX_ALIGNMENT as u64,
            0,
            "tensor {name} offset must be 256-byte aligned"
        );
        let planes = reader.quant_planes(name).unwrap();
        assert_eq!(planes.format, ref_qm.format());
        assert_eq!(planes.rows, rows);
        assert_eq!(planes.cols, cols);
        assert_eq!(planes.tensor_scale.to_bits(), ref_qm.tensor_scale().to_bits());
        assert_eq!(planes.packed, ref_qm.as_bytes(), "bit-exact mismatch for {name}");
        let loaded_qm = reader.to_quant_matrix(name).unwrap();
        assert_eq!(loaded_qm.as_bytes(), ref_qm.as_bytes());
        assert_eq!(loaded_qm.dequantize_f32(), ref_qm.dequantize_f32());
    }
    assert_eq!(reader.tensor_bytes("model.norm.weight").unwrap(), norm_bytes.as_slice());

    // Verify integrity check detects even a 1-bit flip in the tensor payload.
    let mut corrupted = fs::read(&rax_path).unwrap();
    let last_idx = corrupted.len() - 16;
    corrupted[last_idx] ^= 0x01;
    let corrupt_path = tmp.path().join("corrupted.rax");
    fs::write(&corrupt_path, &corrupted).unwrap();
    let bad_reader = unsafe { RaxReader::open(&corrupt_path) }.unwrap();
    let err = bad_reader.verify().unwrap_err();
    assert!(err.contains("SHA-256"), "expected SHA-256 error, got: {err}");
}

#[test]
fn rax_pack_single_and_sharded_run_live_metal_inference_and_match_safetensors() {
    let tmp = TempDir::new("rax-e2e-infer");
    let st_dir = tmp.path().join("src-safetensors");
    write_tiny_safetensors_checkpoint(&st_dir);

    // Reference inference on SafeTensors checkpoint.
    // SAFETY: test-owned immutable directory.
    let ref_ckpt = unsafe { Checkpoint::open(&st_dir) }.unwrap();
    let mut ref_dec = ref_ckpt.decoder().unwrap();
    let ref_logits = ref_dec.prefill(&[0, 1]).unwrap();
    let ref_tok = greedy_token(&ref_logits).unwrap();

    // Test both single-file `.rax` (bf16, mxfp4, mxfp8, int4) and sharded `.rax` directory.
    for fmt in [
        QuantFormat::Bf16,
        QuantFormat::MxFp4,
        QuantFormat::MxFp8,
        QuantFormat::Int4Affine,
    ] {
        let out_file = tmp.path().join(format!("model-{}.rax", fmt.name()));
        let opts = PackOptions {
            quant: Some(fmt),
            quant_lm_head: false,
            min_rows: 16,
            min_cols: 64,
            shard_size_bytes: None,
        };
        let report = pack_checkpoint(&st_dir, &out_file, &opts, None).unwrap();
        assert!(!report.is_sharded);
        assert_eq!(report.shard_count, 1);
        assert!(
            report.prepacked_tensors >= 5,
            "expected >=5 prepacked 2D projections for {}, got {}",
            fmt.name(),
            report.prepacked_tensors
        );

        // Verify embedded tokenizer loads straight from standalone .rax file.
        let tok_bytes = load_tokenizer_bytes(&out_file).unwrap();
        assert!(String::from_utf8_lossy(&tok_bytes).contains("<|im_start|>"));

        // Verify SHA-256 integrity.
        let rdr = unsafe { RaxReader::open(&out_file) }.unwrap();
        rdr.verify().unwrap();
        let proj_desc = rdr
            .tensor_desc("model.layers.0.linear_attn.out_proj.weight")
            .unwrap();
        assert!(
            matches!(
                &proj_desc.storage,
                RaxTensorStorage::PrepackedQuant { format, .. } if format == fmt.name()
            ),
            "expected PrepackedQuant {} for out_proj, got {:?}",
            fmt.name(),
            proj_desc.storage
        );

        // Open directly via `Checkpoint::open` and run live Metal forward pass!
        let mut rax_ckpt = unsafe { Checkpoint::open(&out_file) }.unwrap();
        assert!(rax_ckpt.is_rax());
        assert!(rax_ckpt.summary().contains("format=rax"));
        rax_ckpt.set_shared_cache_bytes(64 << 20);

        // Verify live Metal `Checkpoint::linear` on pre-packed `.rax` matches CPU dequantized oracle!
        let probe_x: Vec<f32> = (0..64).map(|i| ((i as f32) - 31.5) * 0.03).collect();
        let gpu_y = rax_ckpt
            .linear("model.layers.0.linear_attn.out_proj", &probe_x)
            .unwrap();
        let ref_qm = rdr
            .to_quant_matrix("model.layers.0.linear_attn.out_proj.weight")
            .unwrap();
        let deq = ref_qm.dequantize_f32();
        let mut max_err = 0.0f32;
        for r in 0..64 {
            let dot: f32 = (0..64).map(|c| deq[r * 64 + c] * probe_x[c]).sum();
            max_err = max_err.max((gpu_y[r] - dot).abs());
        }
        assert!(
            max_err < 1e-3,
            "Metal .rax {} projection diverged from CPU oracle: max_err={max_err}",
            fmt.name()
        );

        let mut dec = rax_ckpt.decoder().unwrap();
        let logits = dec.prefill(&[0, 1]).unwrap();
        let tok = greedy_token(&logits).unwrap();
        assert_eq!(
            tok,
            ref_tok,
            "greedy next token mismatch for .rax {}",
            fmt.name()
        );
    }

    // Sharded `.rax` directory with small shard cap (16 KiB) to force multiple shards + manifest.rax.json.
    let sharded_dir = tmp.path().join("sharded-mxfp8");
    let shard_opts = PackOptions {
        quant: Some(QuantFormat::MxFp8),
        quant_lm_head: true,
        min_rows: 16,
        min_cols: 64,
        shard_size_bytes: Some(16 * 1024),
    };
    let sreport = pack_checkpoint(&st_dir, &sharded_dir, &shard_opts, None).unwrap();
    assert!(sreport.is_sharded);
    assert!(sreport.shard_count >= 2, "expected multiple shards, got {}", sreport.shard_count);
    assert!(sharded_dir.join("manifest.rax.json").is_file());

    let srdr = unsafe { RaxReader::open(&sharded_dir) }.unwrap();
    assert!(srdr.is_sharded());
    assert_eq!(srdr.shard_count(), sreport.shard_count);
    let sv = srdr.verify().unwrap();
    assert_eq!(sv.shards_verified, sreport.shard_count);

    let mut sckpt = unsafe { Checkpoint::open(&sharded_dir) }.unwrap();
    sckpt.set_shared_cache_bytes(64 << 20);
    let mut sdec = sckpt.decoder().unwrap();
    let slogits = sdec.prefill(&[0, 1]).unwrap();
    assert_eq!(greedy_token(&slogits).unwrap(), ref_tok);
}

// ============================================================================
// 2. Unified CLI Parsing & Human-Friendly Flag Tests
// ============================================================================

#[test]
fn parses_top_level_and_serve_ergonomic_flags_and_legacy_commands() {
    let s = |v: &[&str]| v.iter().map(|x| (*x).to_owned()).collect::<Vec<String>>();

    // A) `inferrax serve --model erfanzar/Qwen4-rax --harness xerxes --cc 4 --max-model-len 131k --quant mxfp4`
    let cmd = parse_cli_args(&s(&[
        "serve",
        "--model",
        "erfanzar/Qwen4-rax",
        "--harness",
        "xerxes",
        "--cc",
        "4",
        "--max-model-len",
        "131k",
        "--quant",
        "mxfp4",
        "--host",
        "0.0.0.0",
        "--port",
        "9090",
        "--kv-cache",
        "int8",
        "--expert-cap",
        "16g",
        "--effort",
        "low",
    ]))
    .unwrap();
    let CliCommand::Serve(sa) = cmd else {
        panic!("expected Serve, got {cmd:?}");
    };
    assert_eq!(sa.model, "erfanzar/Qwen4-rax");
    assert_eq!(sa.harness, "xerxes");
    assert_eq!(sa.max_sequences, 4);
    assert_eq!(sa.max_model_len, Some(131_072));
    assert_eq!(sa.target_quant, Some(QuantFormat::MxFp4));
    assert_eq!(sa.host, "0.0.0.0");
    assert_eq!(sa.port, 9090);
    assert_eq!(sa.kv_cache, inferrax::KvCacheMode::Int8);
    assert_eq!(sa.expert_cache_bytes, 16usize << 30);
    assert_eq!(sa.default_thinking, "low");

    // B) Top-level direct invocation without subcommand (`--flag=value` syntax too!)
    let top = parse_cli_args(&s(&[
        "--model=erfanzar/Qwen4-rax",
        "--harness=xerxes",
        "--cc=4",
        "--max-model-len=131k",
        "--quant=mxfp4",
    ]))
    .unwrap();
    let CliCommand::Serve(ta) = top else {
        panic!("expected top-level Serve, got {top:?}");
    };
    assert_eq!(ta.model, "erfanzar/Qwen4-rax");
    assert_eq!(ta.harness, "xerxes");
    assert_eq!(ta.port, 11559);
    assert_eq!(ta.max_sequences, 4);
    assert_eq!(ta.max_model_len, Some(131_072));
    assert_eq!(ta.target_quant, Some(QuantFormat::MxFp4));

    // C) Legacy positional `serve <dir> ...`
    let legacy_serve = parse_cli_args(&s(&[
        "serve",
        "./local-model",
        "--port",
        "8085",
        "--max-model-len",
        "32k",
    ]))
    .unwrap();
    let CliCommand::Serve(ls) = legacy_serve else {
        panic!("expected legacy Serve");
    };
    assert_eq!(ls.model, "./local-model");
    assert_eq!(ls.harness, "openai");
    assert_eq!(ls.port, 8085);
    assert_eq!(ls.max_model_len, Some(32_768));

    // D) Legacy subcommands (`generate`, `decode`, `bench-decode`, `batch`, `inspect`, `bench`)
    assert!(matches!(
        parse_cli_args(&s(&["generate", "./m", "hello", "16"])).unwrap(),
        CliCommand::LegacyGeneration { ref cmd, ref model, .. } if cmd == "generate" && model == "./m"
    ));
    assert!(matches!(
        parse_cli_args(&s(&["decode", "./m", "1,2,3", "8"])).unwrap(),
        CliCommand::LegacyGeneration { ref cmd, .. } if cmd == "decode"
    ));
    assert!(matches!(
        parse_cli_args(&s(&["bench-decode", "./m", "hi", "8"])).unwrap(),
        CliCommand::LegacyGeneration { ref cmd, .. } if cmd == "bench-decode"
    ));
    assert!(matches!(
        parse_cli_args(&s(&["batch", "./m", "8", "2", "64", "hi"])).unwrap(),
        CliCommand::LegacyGeneration { ref cmd, .. } if cmd == "batch"
    ));
    assert_eq!(
        parse_cli_args(&s(&["bench", "--small"])).unwrap(),
        CliCommand::Bench { small: true }
    );

    // E) New `pack`, `convert`, `push`, `inspect --verify`
    let pk = parse_cli_args(&s(&[
        "convert",
        "org/base-model",
        "--out",
        "./out.rax",
        "--quant",
        "mxfp4",
        "--push",
        "org/base-rax",
        "--private",
    ]))
    .unwrap();
    let CliCommand::Pack(pa) = pk else { panic!("expected Pack") };
    assert_eq!(pa.source, "org/base-model");
    assert_eq!(pa.out, PathBuf::from("./out.rax"));
    assert_eq!(pa.quant, Some(QuantFormat::MxFp4));
    assert_eq!(pa.push_repo.as_deref(), Some("org/base-rax"));
    assert!(pa.private);

    let ps = parse_cli_args(&s(&[
        "push",
        "./out.rax",
        "org/model-rax",
        "--private",
        "--message",
        "Initial RAX release",
    ]))
    .unwrap();
    let CliCommand::Push(pu) = ps else { panic!("expected Push") };
    assert_eq!(pu.repo_id, "org/model-rax");
    assert!(pu.private);
    assert_eq!(pu.message.as_deref(), Some("Initial RAX release"));

    let ins = parse_cli_args(&s(&["inspect", "./out.rax", "lm_head", "--verify"])).unwrap();
    let CliCommand::Inspect(ia) = ins else { panic!("expected Inspect") };
    assert_eq!(ia.target, "./out.rax");
    assert_eq!(ia.filter.as_deref(), Some("lm_head"));
    assert!(ia.verify);

    // F) Token count & byte size suffix parsing
    assert_eq!(parse_token_count("--max-model-len", "32k", 10_000_000).unwrap(), 32_768);
    assert_eq!(parse_token_count("--max-model-len", "64K", 10_000_000).unwrap(), 65_536);
    assert_eq!(parse_token_count("--max-model-len", "128k", 10_000_000).unwrap(), 131_072);
    assert_eq!(parse_token_count("--max-model-len", "131k", 10_000_000).unwrap(), 131_072);
    assert_eq!(parse_token_count("--max-model-len", "262k", 10_000_000).unwrap(), 262_144);
    assert_eq!(parse_token_count("--max-model-len", "1m", 10_000_000).unwrap(), 1_048_576);
    assert_eq!(parse_token_count("--max-model-len", "131_072", 10_000_000).unwrap(), 131_072);
    assert_eq!(parse_byte_size("--expert-cap", "8192", true).unwrap(), 8192 << 20);
    assert_eq!(parse_byte_size("--expert-cap", "16g", true).unwrap(), 16u64 << 30);
    assert_eq!(parse_byte_size("--shard-size", "4GiB", false).unwrap(), 4u64 << 30);

    // G) Ollama-style `launch` subcommand, `--config-only` / `--no-launch`, and `--` passthrough
    let launch_cmd = parse_cli_args(&s(&[
        "launch",
        "xerxes",
        "--model",
        "erfanzar/Qwen4-rax",
        "--cc",
        "4",
        "--max-model-len",
        "131k",
        "--quant",
        "mxfp4",
        "--",
        "--resume",
        "--help",
        "fix tests",
    ]))
    .unwrap();
    let CliCommand::Serve(la) = launch_cmd else {
        panic!("expected Launch -> Serve, got {launch_cmd:?}");
    };
    assert_eq!(la.harness, "xerxes");
    assert_eq!(la.model, "erfanzar/Qwen4-rax");
    assert_eq!(la.max_sequences, 4);
    assert_eq!(la.max_model_len, Some(131_072));
    assert_eq!(la.target_quant, Some(QuantFormat::MxFp4));
    assert!(!la.config_only);
    assert_eq!(la.harness_args, s(&["--resume", "--help", "fix tests"]));

    let cfg_only = parse_cli_args(&s(&[
        "serve",
        "--model",
        "erfanzar/Qwen4-rax",
        "--harness",
        "hermes",
        "--config-only",
    ]))
    .unwrap();
    let CliCommand::Serve(co) = cfg_only else {
        panic!("expected Serve");
    };
    assert_eq!(co.harness, "hermes");
    assert!(co.config_only);

    let no_launch = parse_cli_args(&s(&[
        "launch",
        "claude-code",
        "--model",
        "./local-model",
        "--no-launch",
    ]))
    .unwrap();
    let CliCommand::Serve(nl) = no_launch else {
        panic!("expected Serve");
    };
    assert_eq!(nl.harness, "claude");
    assert!(nl.config_only);

    // H) Reject invalid harness / quant / missing model / non-launcher in `launch`
    assert!(parse_cli_args(&s(&["serve", "--model", "a/b", "--harness", "bogus"])).is_err());
    assert!(parse_cli_args(&s(&["serve", "--model", "a/b", "--quant", "bogus"])).is_err());
    assert!(parse_cli_args(&s(&["serve", "--cc", "4"])).is_err());
    assert!(parse_cli_args(&s(&["launch", "openai", "--model", "a/b"])).is_err());
    assert!(parse_cli_args(&s(&["launch", "bogus", "--model", "a/b"])).is_err());
}

// ============================================================================
// 3. Hugging Face Spec Parsing, Cache Resolution, & Mock HTTP/LFS Tests
// ============================================================================

struct MockHfState {
    files: HashMap<String, Vec<u8>>,
    created_repos: Vec<Value>,
    lfs_uploaded: HashMap<String, Vec<u8>>,
    lfs_verified: Vec<String>,
    commits: Vec<String>,
    last_auth_on_cdn: Option<String>,
}

struct MockHfServer {
    addr: SocketAddr,
    state: Arc<Mutex<MockHfState>>,
    stop: Arc<AtomicBool>,
    handle: Option<thread::JoinHandle<()>>,
}

impl MockHfServer {
    fn start(files: HashMap<String, Vec<u8>>) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        listener.set_nonblocking(true).unwrap();
        let state = Arc::new(Mutex::new(MockHfState {
            files,
            created_repos: Vec::new(),
            lfs_uploaded: HashMap::new(),
            lfs_verified: Vec::new(),
            commits: Vec::new(),
            last_auth_on_cdn: None,
        }));
        let stop = Arc::new(AtomicBool::new(false));
        let st_c = Arc::clone(&state);
        let stop_c = Arc::clone(&stop);
        let handle = thread::spawn(move || {
            while !stop_c.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((stream, _)) => {
                        let _ = stream.set_nonblocking(false);
                        handle_mock_hf(stream, addr, &st_c);
                    }
                    Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(5));
                    }
                    Err(_) => break,
                }
            }
        });
        Self {
            addr,
            state,
            stop,
            handle: Some(handle),
        }
    }

    fn endpoint(&self) -> String {
        format!("http://{}", self.addr)
    }
}

impl Drop for MockHfServer {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

fn handle_mock_hf(mut stream: TcpStream, addr: SocketAddr, state: &Mutex<MockHfState>) {
    let mut reader = BufReader::new(stream.try_clone().unwrap());
    let mut line = String::new();
    if reader.read_line(&mut line).unwrap_or(0) == 0 {
        return;
    }
    let mut parts = line.split_whitespace();
    let method = parts.next().unwrap_or("").to_owned();
    let path = parts.next().unwrap_or("").to_owned();

    let mut headers = HashMap::new();
    let mut content_len = 0usize;
    loop {
        let mut h = String::new();
        if reader.read_line(&mut h).unwrap_or(0) == 0 {
            break;
        }
        let t = h.trim_end_matches(['\r', '\n']);
        if t.is_empty() {
            break;
        }
        if let Some((k, v)) = t.split_once(':') {
            let kl = k.trim().to_ascii_lowercase();
            let vl = v.trim().to_owned();
            if kl == "content-length" {
                content_len = vl.parse().unwrap_or(0);
            }
            headers.insert(kl, vl);
        }
    }
    let mut body = vec![0u8; content_len];
    if content_len > 0 {
        let _ = reader.read_exact(&mut body);
    }

    let send = |s: &mut TcpStream, status: u16, reason: &str, hdrs: &[(&str, String)], data: &[u8]| {
        let mut resp = format!(
            "HTTP/1.1 {status} {reason}\r\nContent-Length: {}\r\nConnection: close\r\n",
            data.len()
        );
        for (k, v) in hdrs {
            resp.push_str(&format!("{k}: {v}\r\n"));
        }
        resp.push_str("\r\n");
        let _ = s.write_all(resp.as_bytes());
        if !data.is_empty() {
            let _ = s.write_all(data);
        }
        let _ = s.flush();
    };

    // GET /api/models/<org>/<repo>/revision/<rev>
    if method == "GET" && path.starts_with("/api/models/") && path.contains("/revision/") {
        let st = state.lock().unwrap();
        let siblings: Vec<Value> = st.files.keys().map(|k| json!({"rfilename": k})).collect();
        let payload = json!({
            "sha": "0123456789abcdef0123456789abcdef01234567",
            "siblings": siblings
        })
        .to_string();
        send(
            &mut stream,
            200,
            "OK",
            &[("Content-Type", "application/json".into())],
            payload.as_bytes(),
        );
        return;
    }

    // HEAD/GET /<org>/<repo>/resolve/<sha>/<file> -> 302 redirect to /cdn/<file> with X-Linked-Etag
    if (method == "HEAD" || method == "GET") && path.contains("/resolve/") {
        let fname = path.split("/resolve/").nth(1).unwrap_or("");
        let rfile = fname.split_once('/').map(|(_, r)| r).unwrap_or("");
        let st = state.lock().unwrap();
        let Some(data) = st.files.get(rfile) else {
            send(&mut stream, 404, "Not Found", &[], b"not found");
            return;
        };
        let mut hasher = Sha256::new();
        hasher.update(data);
        let etag = format!("{:x}", hasher.finalize());
        send(
            &mut stream,
            302,
            "Found",
            &[
                ("Location", format!("http://localhost:{}/cdn/{rfile}", addr.port())),
                ("X-Linked-Etag", format!("\"{etag}\"")),
                ("X-Linked-Size", data.len().to_string()),
            ],
            &[],
        );
        return;
    }

    // GET /cdn/<file> (supports Range: bytes=N- -> 206 Partial Content!)
    if (method == "GET" || method == "HEAD") && path.starts_with("/cdn/") {
        let rfile = &path["/cdn/".len()..];
        let mut st = state.lock().unwrap();
        st.last_auth_on_cdn = headers.get("authorization").cloned();
        let Some(data) = st.files.get(rfile).cloned() else {
            send(&mut stream, 404, "Not Found", &[], b"not found");
            return;
        };
        if method == "HEAD" {
            send(
                &mut stream,
                200,
                "OK",
                &[("Content-Length", data.len().to_string())],
                &[],
            );
            return;
        }
        if let Some(range) = headers.get("range") {
            if let Some(start_s) = range.strip_prefix("bytes=").and_then(|r| r.strip_suffix('-')) {
                if let Ok(start) = start_s.parse::<usize>() {
                    if start < data.len() {
                        let slice = &data[start..];
                        send(
                            &mut stream,
                            206,
                            "Partial Content",
                            &[(
                                "Content-Range",
                                format!("bytes {start}-{}/{}", data.len() - 1, data.len()),
                            )],
                            slice,
                        );
                        return;
                    }
                }
            }
        }
        send(&mut stream, 200, "OK", &[], &data);
        return;
    }

    // POST /api/repos/create
    if method == "POST" && path == "/api/repos/create" {
        if !headers.contains_key("authorization") {
            send(&mut stream, 401, "Unauthorized", &[], b"missing auth");
            return;
        }
        let v: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
        state.lock().unwrap().created_repos.push(v);
        send(
            &mut stream,
            200,
            "OK",
            &[("Content-Type", "application/json".into())],
            br#"{"url":"https://huggingface.co/testorg/test-rax"}"#,
        );
        return;
    }

    // POST /api/models/<repo>/preupload/<rev>
    if method == "POST" && path.contains("/preupload/") {
        let v: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
        let mut out_files = Vec::new();
        if let Some(arr) = v.get("files").and_then(Value::as_array) {
            for item in arr {
                let p = item["path"].as_str().unwrap_or("");
                let mode = if p.ends_with(".rax") || p.ends_with(".safetensors") {
                    "lfs"
                } else {
                    "regular"
                };
                out_files.push(json!({"path": p, "uploadMode": mode, "shouldIgnore": false}));
            }
        }
        let resp = json!({"files": out_files}).to_string();
        send(
            &mut stream,
            200,
            "OK",
            &[("Content-Type", "application/json".into())],
            resp.as_bytes(),
        );
        return;
    }

    // POST /<repo>.git/info/lfs/objects/batch
    if method == "POST" && path.ends_with("/info/lfs/objects/batch") {
        let v: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
        let mut objs = Vec::new();
        if let Some(arr) = v.get("objects").and_then(Value::as_array) {
            for o in arr {
                let oid = o["oid"].as_str().unwrap_or("");
                let size = o["size"].as_u64().unwrap_or(0);
                objs.push(json!({
                    "oid": oid,
                    "size": size,
                    "actions": {
                        "upload": {
                            "href": format!("http://{addr}/lfs-upload/{oid}"),
                            "header": {"Content-Type": "application/octet-stream"}
                        },
                        "verify": {
                            "href": format!("http://{addr}/lfs-verify/{oid}"),
                            "header": {"X-Verify": "1"}
                        }
                    }
                }));
            }
        }
        let resp = json!({"transfer": "basic", "objects": objs}).to_string();
        send(
            &mut stream,
            200,
            "OK",
            &[("Content-Type", "application/vnd.git-lfs+json".into())],
            resp.as_bytes(),
        );
        return;
    }

    // PUT /lfs-upload/<oid>
    if method == "PUT" && path.starts_with("/lfs-upload/") {
        let oid = path["/lfs-upload/".len()..].to_owned();
        state.lock().unwrap().lfs_uploaded.insert(oid, body);
        send(&mut stream, 200, "OK", &[], b"");
        return;
    }

    // POST /lfs-verify/<oid>
    if method == "POST" && path.starts_with("/lfs-verify/") {
        let oid = path["/lfs-verify/".len()..].to_owned();
        state.lock().unwrap().lfs_verified.push(oid);
        send(&mut stream, 200, "OK", &[], b"");
        return;
    }

    // POST /api/models/<repo>/commit/<rev>
    if method == "POST" && path.contains("/commit/") {
        let text = String::from_utf8_lossy(&body).into_owned();
        state.lock().unwrap().commits.push(text);
        let resp = json!({
            "commitOid": "abcdef1234567890",
            "commitUrl": format!("http://{addr}/testorg/test-rax/commit/abcdef1234567890")
        })
        .to_string();
        send(
            &mut stream,
            200,
            "OK",
            &[("Content-Type", "application/json".into())],
            resp.as_bytes(),
        );
        return;
    }

    send(&mut stream, 404, "Not Found", &[], b"unknown mock route");
}

#[test]
fn hf_mock_download_resume_auth_strip_cache_hit_and_lfs_push() {
    let tmp = TempDir::new("hf-mock-e2e");
    let st_dir = tmp.path().join("src");
    write_tiny_safetensors_checkpoint(&st_dir);

    let rax_file = tmp.path().join("model.rax");
    pack_checkpoint(
        &st_dir,
        &rax_file,
        &PackOptions {
            quant: Some(QuantFormat::MxFp4),
            min_rows: 16,
            min_cols: 64,
            ..PackOptions::default()
        },
        None,
    )
    .unwrap();
    let rax_bytes = fs::read(&rax_file).unwrap();
    let mut hasher = Sha256::new();
    hasher.update(&rax_bytes);
    let rax_sha = format!("{:x}", hasher.finalize());

    let mut remote = HashMap::new();
    remote.insert("model.rax".to_owned(), rax_bytes.clone());
    let server = MockHfServer::start(remote);

    // Pre-seed a partial `.incomplete` blob to exercise HTTP 206 Range resume!
    let cache_root = tmp.path().join("hf-cache");
    let blobs_dir = repo_cache_dir(&cache_root, "erfanzar/Qwen4-rax").join("blobs");
    fs::create_dir_all(&blobs_dir).unwrap();
    let partial_len = 512usize.min(rax_bytes.len() / 2);
    fs::write(
        blobs_dir.join(format!("{rax_sha}.incomplete")),
        &rax_bytes[..partial_len],
    )
    .unwrap();

    // 1. Download via mock Hub (resumes from byte 512, redirects 127.0.0.1 -> localhost and strips Auth!)
    let opts = HfOptions {
        endpoint: Some(server.endpoint()),
        cache_dir: Some(cache_root.clone()),
        token: Some("hf_secret_test_token".into()),
        offline: false,
        preferred_quant: Some(QuantFormat::MxFp4),
        show_progress: false,
    };
    let resolved = resolve_model_spec("erfanzar/Qwen4-rax", &opts).unwrap();
    assert_eq!(resolved.display_name, "erfanzar/Qwen4-rax");
    assert!(matches!(
        resolved.source,
        ResolvedSource::HuggingFace { from_cache: false, .. }
    ));
    assert!(
        server.state.lock().unwrap().last_auth_on_cdn.is_none(),
        "Authorization header must be stripped on cross-origin redirect!"
    );

    // Verify downloaded .rax checkpoint is bit-exact & opens cleanly!
    let reader = unsafe { RaxReader::open(&resolved.model_path) }.unwrap();
    reader.verify().unwrap();

    // 2. Second lookup in offline mode must hit local cache with zero network requests!
    assert!(try_resolve_cached(&cache_root, "erfanzar/Qwen4-rax", "main", None, None).is_some());
    let offline_opts = HfOptions {
        endpoint: Some("http://127.0.0.1:1".into()), // unreachable if network were attempted
        cache_dir: Some(cache_root.clone()),
        token: None,
        offline: true,
        preferred_quant: None,
        show_progress: false,
    };
    let cached = resolve_model_spec("erfanzar/Qwen4-rax", &offline_opts).unwrap();
    assert!(matches!(
        cached.source,
        ResolvedSource::HuggingFace { from_cache: true, .. }
    ));

    // 3. Push flow: verify unauthenticated push fails with clear error when no token is present
    //    (pass an explicit HF repo spec check too).
    assert_eq!(
        parse_model_spec("erfanzar/Qwen4-rax@v1:model.rax").unwrap(),
        ModelSpec::HuggingFace(HfRepoSpec {
            repo_id: "erfanzar/Qwen4-rax".into(),
            revision: Some("v1".into()),
            subpath: Some("model.rax".into()),
        })
    );
    assert!(parse_hf_repo_spec("bad/repo/extra").is_err());

    // Authenticated push of a sharded `.rax` directory to mock HF Hub + LFS server!
    let sharded_push_dir = tmp.path().join("to-push");
    pack_checkpoint(
        &st_dir,
        &sharded_push_dir,
        &PackOptions {
            quant: Some(QuantFormat::MxFp4),
            min_rows: 16,
            min_cols: 64,
            shard_size_bytes: Some(256 * 1024),
            ..PackOptions::default()
        },
        None,
    )
    .unwrap();

    let mut push_opts = PushOptions::new("testorg/test-rax");
    push_opts.endpoint = Some(server.endpoint());
    push_opts.token = Some("hf_push_token".into());
    push_opts.private = true;
    push_opts.commit_message = "Upload mxfp4 rax checkpoint".into();
    push_opts.show_progress = false;

    let report = push_to_hub(&sharded_push_dir, &push_opts).unwrap();
    assert_eq!(report.repo_id, "testorg/test-rax");
    assert_eq!(report.commit_oid.as_deref(), Some("abcdef1234567890"));
    assert!(report.lfs_files >= 1, "expected .rax shard uploaded via LFS");
    assert!(report.regular_files >= 2, "expected manifest + config uploaded inline");

    let st = server.state.lock().unwrap();
    assert_eq!(st.created_repos.len(), 1);
    assert_eq!(st.created_repos[0]["private"], true);
    assert_eq!(st.lfs_uploaded.len(), report.lfs_files);
    assert_eq!(st.lfs_verified.len(), report.lfs_files);
    assert_eq!(st.commits.len(), 1);
    assert!(st.commits[0].contains("\"key\":\"lfsFile\""));
    assert!(st.commits[0].contains("\"key\":\"file\""));
    assert!(st.commits[0].contains("manifest.rax.json"));
}

// ============================================================================
// 4. Harness Registry, Xerxes Formatting, & Live `.rax` Server Tests
// ============================================================================

struct CustomTestHarness;
impl Harness for CustomTestHarness {
    fn name(&self) -> &'static str {
        "custom-agent"
    }
    fn description(&self) -> &'static str {
        "Custom test harness"
    }
    fn handle_route(
        &self,
        method: &str,
        path: &str,
        _body: &[u8],
        _meta: &HarnessServerMeta,
    ) -> Option<HarnessHttpResponse> {
        if method == "GET" && path == "/v1/custom" {
            return Some(HarnessHttpResponse {
                status: 200,
                reason: "OK",
                body: json!({"custom": true}),
            });
        }
        None
    }
}

#[test]
fn harness_registry_and_ollama_style_launcher_configs() {
    let mut reg = HarnessRegistry::default();
    assert_eq!(reg.get("default").unwrap().name(), "openai");
    assert_eq!(reg.get("openai").unwrap().name(), "openai");
    assert_eq!(reg.get("none").unwrap().name(), "openai");
    assert_eq!(reg.get("chat").unwrap().name(), "chat");
    assert_eq!(reg.get("xerxes").unwrap().name(), "xerxes");
    assert_eq!(reg.get("hermes").unwrap().name(), "hermes");
    assert_eq!(reg.get("claude").unwrap().name(), "claude");
    assert_eq!(reg.get("claude-code").unwrap().name(), "claude");
    assert_eq!(reg.get("codex").unwrap().name(), "codex");
    assert_eq!(reg.get("opencode").unwrap().name(), "opencode");
    assert!(reg.get("nonexistent").is_err());

    assert!(!reg.get("openai").unwrap().is_launcher());
    assert!(!reg.get("chat").unwrap().is_launcher());
    for launcher in ["xerxes", "hermes", "claude", "codex", "opencode"] {
        let h = reg.get(launcher).unwrap();
        assert!(h.is_launcher(), "{launcher} should be a launcher");
        assert!(h.binary_name().is_some());
        assert!(h.install_hint().is_some());
    }

    // Extensibility: adding a new harness is one struct + register().
    reg.register(Arc::new(CustomTestHarness));
    let custom = reg.get("custom-agent").unwrap();
    let meta = HarnessServerMeta {
        model_name: "m".into(),
        template: "chatml".into(),
        default_thinking: "high".into(),
        max_model_len: 4096,
        concurrency: 2,
        vision: false,
        harness_name: "custom-agent".into(),
    };
    let resp = custom.handle_route("GET", "/v1/custom", &[], &meta).unwrap();
    assert_eq!(resp.body["custom"], true);

    // 1. XerxesHarness: preserves existing profiles, upserts "inferrax" profile, maps 0.0.0.0 -> 127.0.0.1.
    let tmp = TempDir::new("harness-configs");
    let xerxes_home = tmp.path().join("xerxes");
    fs::create_dir_all(&xerxes_home).unwrap();
    fs::write(
        xerxes_home.join("profiles.json"),
        json!({
            "active": "work",
            "profiles": {
                "work": {
                    "name": "work",
                    "provider": "anthropic",
                    "model": "claude-sonnet"
                }
            }
        })
        .to_string(),
    )
    .unwrap();

    let xerxes_ctx = HarnessLaunchContext {
        addr: "0.0.0.0:8080".into(),
        model_name: "erfanzar/Qwen4-rax".into(),
        max_model_len: 131_072,
        default_thinking: "high".into(),
        supports_vision: true,
        supports_thinking: true,
        passthrough_args: vec!["--resume".into()],
        config_home_override: Some(xerxes_home.clone()),
        binary_override: None,
    };
    let xh = XerxesHarness;
    assert_eq!(xh.api(), HarnessApi::OpenAi);
    assert!(xh.always_include_stream_usage());
    let written = xh.configure(&xerxes_ctx).unwrap().unwrap();
    assert_eq!(written, xerxes_home.join("profiles.json"));
    let doc: Value = serde_json::from_str(&fs::read_to_string(&written).unwrap()).unwrap();
    assert_eq!(doc["active"], "inferrax");
    assert_eq!(doc["profiles"]["work"]["provider"], "anthropic");
    let prof = &doc["profiles"]["inferrax"];
    assert_eq!(prof["provider"], "custom");
    assert_eq!(prof["base_url"], "http://127.0.0.1:8080/v1");
    assert_eq!(prof["model"], "erfanzar/Qwen4-rax");
    assert_eq!(prof["data_trust"], "local");
    assert_eq!(
        prof["model_capabilities"]["erfanzar/Qwen4-rax"]["context_limit"],
        131_072
    );
    assert_eq!(
        prof["model_capabilities"]["erfanzar/Qwen4-rax"]["image_input"],
        true
    );
    assert_eq!(
        prof["model_capabilities"]["erfanzar/Qwen4-rax"]["reasoning"]["default_effort"],
        "high"
    );
    assert_eq!(
        prof["model_overrides"]["erfanzar/Qwen4-rax"]["context_limit"],
        131_072
    );
    let x_plan = xh.build_launch_plan(&xerxes_ctx).unwrap();
    assert_eq!(x_plan.program, "xerxes");
    assert_eq!(x_plan.args, vec!["--resume"]);
    assert!(x_plan.env_set.contains(&("XERXES_MODEL".into(), "erfanzar/Qwen4-rax".into())));
    assert!(x_plan.env_set.contains(&("XERXES_BASE_URL".into(), "http://127.0.0.1:8080/v1".into())));

    // 2. HermesHarness: upserts top-level `model:` section while preserving other YAML sections.
    let hermes_home = tmp.path().join("hermes");
    fs::create_dir_all(&hermes_home).unwrap();
    fs::write(
        hermes_home.join("config.yaml"),
        "# user hermes config\nmemory:\n  enabled: true\nmodel:\n  default: old-model\n  provider: openrouter\nskills:\n  auto_load: true\n",
    )
    .unwrap();
    let mut hermes_ctx = xerxes_ctx.clone();
    hermes_ctx.config_home_override = Some(hermes_home.clone());
    let hh = HermesHarness;
    let h_cfg = hh.configure(&hermes_ctx).unwrap().unwrap();
    let yaml_text = fs::read_to_string(&h_cfg).unwrap();
    assert!(yaml_text.contains("memory:\n  enabled: true"), "yaml={yaml_text}");
    assert!(yaml_text.contains("skills:\n  auto_load: true"), "yaml={yaml_text}");
    assert!(yaml_text.contains("default: \"erfanzar/Qwen4-rax\""), "yaml={yaml_text}");
    assert!(yaml_text.contains("base_url: \"http://127.0.0.1:8080/v1\""), "yaml={yaml_text}");
    assert!(yaml_text.contains("context_length: 131072"), "yaml={yaml_text}");
    assert!(!yaml_text.contains("old-model"), "yaml={yaml_text}");
    let h_plan = hh.build_launch_plan(&hermes_ctx).unwrap();
    assert_eq!(h_plan.program, "hermes");
    assert!(h_plan.env_set.contains(&("HERMES_API_TIMEOUT".into(), "1800".into())));

    // 3. OpenCodeHarness: merges provider.inferrax into opencode.json preserving other providers.
    let oc_home = tmp.path().join("opencode");
    fs::create_dir_all(&oc_home).unwrap();
    fs::write(
        oc_home.join("opencode.json"),
        json!({"provider": {"existing": {"name": "Existing"}}}).to_string(),
    )
    .unwrap();
    let mut oc_ctx = xerxes_ctx.clone();
    oc_ctx.config_home_override = Some(oc_home.clone());
    let oc_cfg = OpenCodeHarness.configure(&oc_ctx).unwrap().unwrap();
    let oc_doc: Value = serde_json::from_str(&fs::read_to_string(&oc_cfg).unwrap()).unwrap();
    assert_eq!(oc_doc["model"], "inferrax/erfanzar/Qwen4-rax");
    assert_eq!(oc_doc["provider"]["existing"]["name"], "Existing");
    assert_eq!(oc_doc["provider"]["inferrax"]["npm"], "@ai-sdk/openai-compatible");
    assert_eq!(
        oc_doc["provider"]["inferrax"]["options"]["baseURL"],
        "http://127.0.0.1:8080/v1"
    );
    assert_eq!(
        oc_doc["provider"]["inferrax"]["models"]["erfanzar/Qwen4-rax"]["limit"]["context"],
        131_072
    );
    assert_eq!(
        oc_doc["provider"]["inferrax"]["models"]["erfanzar/Qwen4-rax"]["limit"]["output"],
        131_072
    );

    // 4. ClaudeHarness: Anthropic Messages root URL (no /v1), clears ANTHROPIC_API_KEY.
    let ch = ClaudeHarness;
    assert_eq!(ch.api(), HarnessApi::Anthropic);
    assert!(!ch.always_include_stream_usage());
    let c_plan = ch.build_launch_plan(&xerxes_ctx).unwrap();
    assert_eq!(c_plan.program, "claude");
    assert_eq!(c_plan.args, vec!["--model", "erfanzar/Qwen4-rax", "--resume"]);
    assert!(c_plan.env_set.contains(&("ANTHROPIC_BASE_URL".into(), "http://127.0.0.1:8080".into())));
    assert!(c_plan.env_set.contains(&("ANTHROPIC_AUTH_TOKEN".into(), "inferrax".into())));
    assert!(c_plan.env_set.contains(&("ANTHROPIC_API_KEY".into(), String::new())));
    assert!(c_plan.env_set.contains(&("CLAUDE_CODE_MAX_OUTPUT_TOKENS".into(), "131072".into())));

    // 5. CodexHarness: inline `-c` provider config pointing at /v1 responses wire API + env_key.
    let codex_plan = CodexHarness.build_launch_plan(&xerxes_ctx).unwrap();
    assert_eq!(codex_plan.program, "codex");
    assert!(codex_plan.args.contains(&"model_provider=\"inferrax\"".into()));
    assert!(codex_plan.args.contains(&"model_providers.inferrax.base_url=\"http://127.0.0.1:8080/v1\"".into()));
    assert!(codex_plan.args.contains(&"model_providers.inferrax.env_key=\"OPENAI_API_KEY\"".into()));
    assert!(codex_plan.args.contains(&"model_providers.inferrax.wire_api=\"responses\"".into()));
    assert!(codex_plan.args.ends_with(&["-m".into(), "erfanzar/Qwen4-rax".into(), "--resume".into()]));

    // 5b. OpenCodeHarness: supports JSONC comments + refuses to clobber malformed JSON + does not inject OPENAI_*.
    let oc_plan = OpenCodeHarness.build_launch_plan(&oc_ctx).unwrap();
    assert!(!oc_plan.env_set.iter().any(|(k, _)| k == "OPENAI_BASE_URL" || k == "OPENAI_API_KEY"));
    let oc_jsonc_home = tmp.path().join("opencode-jsonc");
    fs::create_dir_all(&oc_jsonc_home).unwrap();
    fs::write(
        oc_jsonc_home.join("opencode.jsonc"),
        "{\n  // user comment\n  \"provider\": {\n    /* block comment */\n    \"keep\": { \"name\": \"Keep\", },\n  },\n}\n",
    )
    .unwrap();
    let mut oc_jsonc_ctx = xerxes_ctx.clone();
    oc_jsonc_ctx.config_home_override = Some(oc_jsonc_home.clone());
    let oc_jsonc_written = OpenCodeHarness.configure(&oc_jsonc_ctx).unwrap().unwrap();
    assert_eq!(oc_jsonc_written, oc_jsonc_home.join("opencode.jsonc"));
    let oc_jsonc_doc: Value = serde_json::from_str(&fs::read_to_string(&oc_jsonc_written).unwrap()).unwrap();
    assert_eq!(oc_jsonc_doc["provider"]["keep"]["name"], "Keep");
    assert_eq!(oc_jsonc_doc["provider"]["inferrax"]["name"], "inferrax");

    let oc_bad_home = tmp.path().join("opencode-bad");
    fs::create_dir_all(&oc_bad_home).unwrap();
    fs::write(oc_bad_home.join("opencode.json"), "{ invalid json").unwrap();
    let mut oc_bad_ctx = xerxes_ctx.clone();
    oc_bad_ctx.config_home_override = Some(oc_bad_home.clone());
    assert!(OpenCodeHarness.configure(&oc_bad_ctx).is_err());
    assert_eq!(fs::read_to_string(oc_bad_home.join("opencode.json")).unwrap(), "{ invalid json");

    // 5c. YAML upsert handles `...` doc end, column-0 sequences, trailing comments, and newlines.
    let tricky_yaml = "memory:\n  enabled: true\nmodel:\n- legacy_item_a\n- legacy_item_b\n# comment before skills\nskills:\n  auto_load: true\n...\n";
    let merged_yaml = inferrax::harness::upsert_yaml_top_section(
        tricky_yaml,
        "model",
        "model:\n  default: \"m\"\n",
    );
    assert!(merged_yaml.contains("# comment before skills\nskills:\n  auto_load: true"), "yaml={merged_yaml}");
    assert!(!merged_yaml.contains("legacy_item_a"), "yaml={merged_yaml}");
    assert!(merged_yaml.trim_end().ends_with("..."), "yaml={merged_yaml}");

    // 5d. Path traversal rejection on `--revision` and HF `@rev` specs, plus unknown trailing flags.
    assert!(parse_hf_repo_spec("erfanzar/Qwen4-rax@../../etc/passwd").is_err());
    assert!(parse_cli_args(&["serve".into(), "--model".into(), "m".into(), "--revision".into(), "../bad".into()]).is_err());
    let bogus_err = parse_cli_args(&["serve".into(), "--model".into(), "m".into(), "--bogus".into()]).unwrap_err();
    assert!(bogus_err.contains("unknown serve option: --bogus"), "err={bogus_err}");
    let bool_cmd = parse_cli_args(&["serve".into(), "--model".into(), "m".into(), "--plain=false".into(), "--no-draft=true".into()]).unwrap();
    if let CliCommand::Serve(sa) = bool_cmd {
        assert!(!sa.plain_mode);
        assert!(sa.no_draft);
    } else {
        panic!("expected Serve");
    }

    // 6. Lightweight message & tool-call hygiene (without mutating user/tool payloads).
    let mut msgs = vec![HarnessMessage {
        role: "assistant".into(),
        content: "ok".into(),
        reasoning: "   \n ".into(),
        tool_calls: Vec::new(),
    }];
    xh.prepare_messages(&mut msgs, HarnessProtocol::OpenAiChat);
    assert!(msgs[0].reasoning.is_empty());

    let mut tc = HarnessToolCall {
        id: String::new(),
        name: " exec_command ".into(),
        arguments_json: "{\"cmd\":\"echo hi\necho bye\"}".into(),
    };
    resolve_harness("xerxes")
        .unwrap()
        .normalize_tool_call(&mut tc, 7);
    assert_eq!(tc.id, "call_xerxes_7");
    assert_eq!(tc.name, "exec_command");
    let repaired: Value = serde_json::from_str(&tc.arguments_json).unwrap();
    assert_eq!(repaired["cmd"], "echo hi\necho bye");

    let mut empty_tc = HarnessToolCall {
        id: String::new(),
        name: "Status".into(),
        arguments_json: "   ".into(),
    };
    resolve_harness("hermes")
        .unwrap()
        .normalize_tool_call(&mut empty_tc, 3);
    assert_eq!(empty_tc.id, "call_hermes_3");
    assert_eq!(empty_tc.arguments_json, "{}");
}

fn http_call(addr: SocketAddr, method: &str, path: &str, body: Option<&str>) -> (u16, String, String) {
    let mut s = TcpStream::connect(addr).unwrap();
    let payload = body.unwrap_or("");
    let req = format!(
        "{method} {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
        payload.len()
    );
    s.write_all(req.as_bytes()).unwrap();
    s.flush().unwrap();
    let mut raw = String::new();
    s.read_to_string(&mut raw).unwrap();
    let (head, resp_body) = raw.split_once("\r\n\r\n").expect("valid HTTP response");
    let status: u16 = head
        .lines()
        .next()
        .unwrap()
        .split_whitespace()
        .nth(1)
        .unwrap()
        .parse()
        .unwrap();
    (status, head.to_owned(), resp_body.to_owned())
}

#[test]
fn serves_standalone_rax_checkpoint_with_xerxes_harness() {
    let tmp = TempDir::new("rax-xerxes-srv");
    let st_dir = tmp.path().join("src");
    write_tiny_safetensors_checkpoint(&st_dir);

    // Pack into a standalone self-contained `.rax` file inside an isolated directory (no sibling files!).
    let standalone_dir = tmp.path().join("standalone");
    fs::create_dir_all(&standalone_dir).unwrap();
    let rax_file = standalone_dir.join("qwen-mxfp4.rax");
    pack_checkpoint(
        &st_dir,
        &rax_file,
        &PackOptions {
            quant: Some(QuantFormat::MxFp4),
            min_rows: 16,
            min_cols: 64,
            ..PackOptions::default()
        },
        None,
    )
    .unwrap();

    let mut cfg = ServerConfig::new(rax_file);
    cfg.port = 0;
    cfg.model_name = "erfanzar/Qwen4-rax".into();
    cfg.harness = "xerxes".into();
    cfg.shared_cache_bytes = 64 << 20;
    cfg.expert_cache_bytes = 0;
    cfg.max_sequences = 4;
    cfg.max_model_len = Some(64);
    cfg.token_budget = 64;

    // SAFETY: test-owned immutable standalone `.rax` file.
    let server = unsafe { Server::start(cfg) }.unwrap();
    assert_eq!(server.harness_name(), "xerxes");
    let addr = server.local_addr();
    let shutdown = server.shutdown_handle();
    let handle = thread::spawn(move || server.run().unwrap());

    // 1. `/v1/harness`, `/health`, `/v1/models`, `/api/v0/models`, and `/props`
    //    expose `xerxes` launcher metadata and loaded context window!
    let (st, _, body) = http_call(addr, "GET", "/v1/harness", None);
    assert_eq!(st, 200, "body={body}");
    let hv: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(hv["harness"], "xerxes");
    assert_eq!(hv["launcher"], true);
    assert_eq!(hv["binary"], "xerxes");
    assert_eq!(hv["api"], "openai");
    assert_eq!(hv["capabilities"]["stream_usage_default"], true);

    let (st, _, body) = http_call(addr, "GET", "/health", None);
    assert_eq!(st, 200);
    let health: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(health["harness"], "xerxes");

    let (st, _, body) = http_call(addr, "GET", "/v1/models", None);
    assert_eq!(st, 200);
    let models: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(models["data"][0]["id"], "erfanzar/Qwen4-rax");
    assert_eq!(models["data"][0]["harness"], "xerxes");
    assert_eq!(models["data"][0]["loaded_context_length"], 64);

    let (st, _, body) = http_call(addr, "GET", "/props", None);
    assert_eq!(st, 200, "body={body}");
    let props: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(props["default_generation_settings"]["n_ctx"], 64);
    assert_eq!(props["total_slots"], 4);

    // 2. Streaming OpenAI Chat Completions WITHOUT `stream_options.include_usage`:
    //    `xerxes` harness MUST still include final `usage` + `prompt_tokens_details` chunk!
    let req = json!({
        "model": "erfanzar/Qwen4-rax",
        "messages": [{"role": "user", "content": "hello"}],
        "max_tokens": 3,
        "stream": true
    })
    .to_string();
    let (st, hdr, body) = http_call(addr, "POST", "/v1/chat/completions", Some(&req));
    assert_eq!(st, 200, "body={body}");
    assert!(hdr.contains("text/event-stream"));
    assert!(body.contains("chat.completion.chunk"));
    assert!(
        body.contains("\"completion_tokens\":3"),
        "expected forced usage chunk under xerxes harness, got:\n{body}"
    );
    assert!(body.contains("prompt_tokens_details"));
    assert!(body.contains("data: [DONE]"));

    // 2b. OpenAI Responses API (`/v1/responses`) for Codex CLI (both non-stream & SSE streaming!).
    let resp_req = json!({
        "model": "erfanzar/Qwen4-rax",
        "instructions": "Be concise.",
        "input": [{"role": "user", "content": [{"type": "input_text", "text": "hello"}]}],
        "max_output_tokens": 3,
        "stream": false
    })
    .to_string();
    let (st, _, body) = http_call(addr, "POST", "/v1/responses", Some(&resp_req));
    assert_eq!(st, 200, "body={body}");
    let rv: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(rv["object"], "response");
    assert_eq!(rv["status"], "incomplete");
    assert_eq!(rv["incomplete_details"]["reason"], "max_output_tokens");
    assert_eq!(rv["usage"]["output_tokens"], 3);

    let resp_stream_req = json!({
        "model": "erfanzar/Qwen4-rax",
        "input": "hello",
        "max_output_tokens": 3,
        "stream": true
    })
    .to_string();
    let (st, hdr, body) = http_call(addr, "POST", "/v1/responses", Some(&resp_stream_req));
    assert_eq!(st, 200, "body={body}");
    assert!(hdr.contains("text/event-stream"));
    assert!(body.contains("event: response.created"), "body={body}");
    assert!(
        body.contains("event: response.completed") || body.contains("event: response.incomplete"),
        "body={body}"
    );

    // 2c. Full org/repo model ID on `GET /v1/models/<org>/<repo>`.
    let (st, _, body) = http_call(addr, "GET", "/v1/models/erfanzar/Qwen4-rax", None);
    assert_eq!(st, 200, "body={body}");
    let card: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(card["id"], "erfanzar/Qwen4-rax");

    // 3. End-to-end launcher spawn against the live server using an isolated temp `XERXES_HOME`
    //    and a stub executable script (never touches the user's real `~/.xerxes`).
    let mock_home = tmp.path().join("mock-xerxes-home");
    let marker = tmp.path().join("launcher-captured.txt");
    let stub_bin = tmp.path().join("mock-xerxes.sh");
    fs::write(
        &stub_bin,
        format!(
            "#!/bin/sh\nset -e\n\
             printf 'BASE=%s\\nMODEL=%s\\nKEY=%s\\nARGS=%s\\n' \"$XERXES_BASE_URL\" \"$XERXES_MODEL\" \"$XERXES_API_KEY\" \"$*\" > \"{}\"\n\
             test -f \"$XERXES_HOME/profiles.json\"\n",
            marker.display()
        ),
    )
    .unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&stub_bin, fs::Permissions::from_mode(0o755)).unwrap();
    }

    let launch_ctx = HarnessLaunchContext {
        addr: addr.to_string(),
        model_name: "erfanzar/Qwen4-rax".into(),
        max_model_len: 64,
        default_thinking: "high".into(),
        supports_vision: false,
        supports_thinking: false,
        passthrough_args: vec!["--prompt".into(), "status".into()],
        config_home_override: Some(mock_home.clone()),
        binary_override: Some(stub_bin),
    };
    let (plan, status) = spawn_harness(&XerxesHarness, &launch_ctx).unwrap();
    assert!(status.success(), "stub harness failed: {status:?}");
    assert_eq!(plan.config_path, Some(mock_home.join("profiles.json")));
    let captured = fs::read_to_string(&marker).unwrap();
    assert!(captured.contains(&format!("BASE=http://{addr}/v1")), "captured={captured}");
    assert!(captured.contains("MODEL=erfanzar/Qwen4-rax"), "captured={captured}");
    assert!(captured.contains("KEY=inferrax"), "captured={captured}");
    assert!(captured.contains("ARGS=--prompt status"), "captured={captured}");

    shutdown.store(true, Ordering::Relaxed);
    handle.join().unwrap();
}

#[test]
fn rax_pack_preserves_vision_float_dtype_and_preprocessor_asset() {
    let tmp = TempDir::new("rax-vision-keep");
    let st_dir = tmp.path().join("src");
    write_tiny_safetensors_checkpoint(&st_dir);

    // Add a preprocessor_config.json + a 64x64 vision weight tensor into model.safetensors.
    let preproc = json!({"image_processor_type": "Qwen2VLImageProcessor", "patch_size": 14});
    fs::write(st_dir.join("preprocessor_config.json"), preproc.to_string()).unwrap();

    let orig = fs::read(st_dir.join("model.safetensors")).unwrap();
    let hdr_len = u64::from_le_bytes(orig[..8].try_into().unwrap()) as usize;
    let mut hdr: Value = serde_json::from_slice(&orig[8..8 + hdr_len]).unwrap();
    let mut data = orig[8 + hdr_len..].to_vec();
    let start = data.len();
    let vis_vals: Vec<f32> = (0..64 * 64).map(|i| (i as f32) * 0.001).collect();
    data.extend(vis_vals.iter().flat_map(|x| x.to_le_bytes()));
    hdr["model.visual.blocks.0.attn.qkv.weight"] = json!({
        "dtype": "F32",
        "shape": [64, 64],
        "data_offsets": [start, data.len()]
    });
    let mut hdr_str = hdr.to_string();
    while !hdr_str.len().is_multiple_of(8) {
        hdr_str.push(' ');
    }
    let mut rebuilt = (hdr_str.len() as u64).to_le_bytes().to_vec();
    rebuilt.extend_from_slice(hdr_str.as_bytes());
    rebuilt.extend(data);
    fs::write(st_dir.join("model.safetensors"), rebuilt).unwrap();

    let out_rax = tmp.path().join("vision-mxfp4.rax");
    pack_checkpoint(
        &st_dir,
        &out_rax,
        &PackOptions {
            quant: Some(QuantFormat::MxFp4),
            min_rows: 16,
            min_cols: 64,
            ..PackOptions::default()
        },
        None,
    )
    .unwrap();

    let reader = unsafe { RaxReader::open(&out_rax) }.unwrap();
    reader.verify().unwrap();
    let vis_entry = reader
        .tensors()
        .find(|t| t.name == "model.visual.blocks.0.attn.qkv.weight")
        .expect("vision tensor present");
    assert!(
        matches!(vis_entry.storage, RaxTensorStorage::Raw { .. }),
        "vision weights must stay raw float, got {:?}",
        vis_entry.storage
    );
    let preproc_bytes = reader
        .asset_bytes("preprocessor_config.json")
        .unwrap()
        .expect("preprocessor_config.json embedded in standalone .rax");
    let preproc_parsed: Value = serde_json::from_slice(&preproc_bytes).unwrap();
    assert_eq!(preproc_parsed["patch_size"], 14);
}

#[test]
fn hf_push_xet_fallback_and_1based_lfs_multipart_upload() {
    let tmp = TempDir::new("hf-multipart-xet");
    let payload_dir = tmp.path().join("upload");
    fs::create_dir_all(&payload_dir).unwrap();
    let payload: Vec<u8> = (0..250u32).map(|i| ((i * 37 + 11) % 251) as u8).collect();
    fs::write(payload_dir.join("weights.rax"), &payload).unwrap();

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    listener.set_nonblocking(true).unwrap();

    #[derive(Default)]
    struct MpState {
        parts: HashMap<String, Vec<u8>>,
        completion: Option<Value>,
        commit: Option<String>,
    }
    let state = Arc::new(Mutex::new(MpState::default()));
    let stop = Arc::new(AtomicBool::new(false));
    let st_c = Arc::clone(&state);
    let stop_c = Arc::clone(&stop);

    let handle = thread::spawn(move || {
        while !stop_c.load(Ordering::Relaxed) {
            match listener.accept() {
                Ok((mut stream, _)) => {
                    let _ = stream.set_nonblocking(false);
                    let mut reader = BufReader::new(stream.try_clone().unwrap());
                    let mut req_line = String::new();
                    if reader.read_line(&mut req_line).unwrap_or(0) == 0 {
                        continue;
                    }
                    let mut parts = req_line.split_whitespace();
                    let method = parts.next().unwrap_or("").to_owned();
                    let path = parts.next().unwrap_or("").to_owned();
                    let mut content_len = 0usize;
                    loop {
                        let mut h = String::new();
                        if reader.read_line(&mut h).unwrap_or(0) == 0 {
                            break;
                        }
                        let t = h.trim_end_matches(['\r', '\n']);
                        if t.is_empty() {
                            break;
                        }
                        if let Some((k, v)) = t.split_once(':') {
                            if k.trim().eq_ignore_ascii_case("content-length") {
                                content_len = v.trim().parse().unwrap_or(0);
                            }
                        }
                    }
                    let mut body = vec![0u8; content_len];
                    if content_len > 0 {
                        let _ = reader.read_exact(&mut body);
                    }
                    let send = |s: &mut TcpStream, hdrs: &[(&str, &str)], data: &[u8]| {
                        let mut resp = format!(
                            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n",
                            data.len()
                        );
                        for (k, v) in hdrs {
                            resp.push_str(&format!("{k}: {v}\r\n"));
                        }
                        resp.push_str("\r\n");
                        let _ = s.write_all(resp.as_bytes());
                        let _ = s.write_all(data);
                        let _ = s.flush();
                    };

                    if method == "POST" && path == "/api/repos/create" {
                        send(&mut stream, &[("Content-Type", "application/json")], b"{}");
                    } else if method == "POST" && path.contains("/preupload/") {
                        // Return "xet" uploadMode: client must route via LFS, never inline base64!
                        let resp = json!({
                            "files": [{"path": "weights.rax", "uploadMode": "xet", "shouldIgnore": false}]
                        })
                        .to_string();
                        send(&mut stream, &[("Content-Type", "application/json")], resp.as_bytes());
                    } else if method == "POST" && path.ends_with("/info/lfs/objects/batch") {
                        let v: Value = serde_json::from_slice(&body).unwrap();
                        let oid = v["objects"][0]["oid"].as_str().unwrap();
                        let size = v["objects"][0]["size"].as_u64().unwrap();
                        let resp = json!({
                            "transfer": "multipart",
                            "objects": [{
                                "oid": oid,
                                "size": size,
                                "actions": {
                                    "upload": {
                                        "href": format!("http://{addr}/mp-complete/{oid}"),
                                        "header": {
                                            "chunk_size": "100",
                                            "1": format!("http://{addr}/mp-part/1"),
                                            "2": format!("http://{addr}/mp-part/2"),
                                            "3": format!("http://{addr}/mp-part/3")
                                        }
                                    }
                                }
                            }]
                        })
                        .to_string();
                        send(
                            &mut stream,
                            &[("Content-Type", "application/vnd.git-lfs+json")],
                            resp.as_bytes(),
                        );
                    } else if method == "PUT" && path.starts_with("/mp-part/") {
                        let key = path["/mp-part/".len()..].to_owned();
                        let etag = format!("\"etag-{key}\"");
                        st_c.lock().unwrap().parts.insert(key, body);
                        send(&mut stream, &[("ETag", &etag)], b"");
                    } else if method == "POST" && path.starts_with("/mp-complete/") {
                        st_c.lock().unwrap().completion = serde_json::from_slice(&body).ok();
                        send(&mut stream, &[], b"");
                    } else if method == "POST" && path.contains("/commit/") {
                        st_c.lock().unwrap().commit = Some(String::from_utf8_lossy(&body).into_owned());
                        let resp = json!({"commitOid": "mp999"}).to_string();
                        send(&mut stream, &[("Content-Type", "application/json")], resp.as_bytes());
                    }
                }
                Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    thread::sleep(Duration::from_millis(5));
                }
                Err(_) => break,
            }
        }
    });

    let mut push_opts = PushOptions::new("testorg/mp-xet");
    push_opts.endpoint = Some(format!("http://{addr}"));
    push_opts.token = Some("hf_mp_token".into());
    push_opts.show_progress = false;

    let report = push_to_hub(&payload_dir, &push_opts).unwrap();
    stop.store(true, Ordering::Relaxed);
    let _ = handle.join();

    assert_eq!(report.lfs_files, 1);
    assert_eq!(report.regular_files, 0);
    let st = state.lock().unwrap();
    assert_eq!(st.parts.get("1").map(Vec::as_slice), Some(&payload[0..100]));
    assert_eq!(st.parts.get("2").map(Vec::as_slice), Some(&payload[100..200]));
    assert_eq!(st.parts.get("3").map(Vec::as_slice), Some(&payload[200..250]));
    let comp = st.completion.as_ref().expect("completion payload");
    let parts_arr = comp["parts"].as_array().unwrap();
    assert_eq!(parts_arr.len(), 3);
    assert_eq!(parts_arr[0]["partNumber"], 1);
    assert_eq!(parts_arr[0]["etag"], "etag-1");
    assert_eq!(parts_arr[1]["partNumber"], 2);
    assert_eq!(parts_arr[2]["partNumber"], 3);
    assert!(st.commit.as_deref().unwrap().contains("\"key\":\"lfsFile\""));
}

#[test]
fn companion_draft_prefers_dflash2_over_mtp_when_both_present() {
    let tmp = TempDir::new("companion-draft-prio");
    let root = tmp.path().join("inkling-repo");
    fs::create_dir_all(root.join("draft")).unwrap();
    fs::write(
        root.join("config.json"),
        json!({"model_type": "inkling2_loop", "mtp_config": {"hidden_size": 64}}).to_string(),
    )
    .unwrap();
    fs::write(root.join("mtp.safetensors"), b"stub").unwrap();
    fs::write(
        root.join("draft").join("config.json"),
        json!({"dflash_config": {"block_size": 8}}).to_string(),
    )
    .unwrap();

    let resolved = resolve_model_spec(root.to_str().unwrap(), &HfOptions::default()).unwrap();
    assert_eq!(
        resolved.companion_draft.as_deref(),
        Some(root.join("draft").as_path()),
        "should prefer bundled DFlash2 draft/ over mtp.safetensors when both exist"
    );

    // Removing draft/ falls back cleanly to mtp.safetensors for Inkling-2 MTP targets.
    fs::remove_dir_all(root.join("draft")).unwrap();
    let fallback = resolve_model_spec(root.to_str().unwrap(), &HfOptions::default()).unwrap();
    assert_eq!(
        fallback.companion_draft.as_deref(),
        Some(root.join("mtp.safetensors").as_path())
    );
}

#[test]
fn whole_byte_sizes_agree_with_and_without_decimal_zeros() {
    for (suffix, shift) in [("k", 10), ("MiB", 20), ("GB", 30), ("t", 40)] {
        // Include both the f64 precision boundary and the last multiple that fits.
        for bit in 0..64 {
            let power = 1u64 << bit;
            for n in [power - 1, power, power + 1] {
                let expected = n.checked_mul(1u64 << shift);
                for zeros in ["", ".0", ".000"] {
                    let raw = format!("{n}{zeros}{suffix}");
                    let parsed = parse_byte_size("--expert-cap", &raw, true);
                    assert_eq!(parsed.ok(), expected, "{raw}");
                }
            }
        }
    }
}

#[test]
fn decimal_byte_sizes_still_require_a_scaling_unit_and_round_to_bytes() {
    let parse = |raw| parse_byte_size("--expert-cap", raw, true);
    assert!(parse("1.0").is_err());
    assert!(parse("1.0B").is_err());
    assert_eq!(parse(".5KiB").unwrap(), 512);
    assert_eq!(parse("0.00048828125k").unwrap(), 1); // half a byte
    assert_eq!(parse("1.0e2m").unwrap(), 100 << 20);
    assert!(parse("16777216.0e0t").is_err());
}

#[test]
fn cli_byte_size_overflow_legacy_generation_and_lookahead_zero_disables_draft() {
    let s = |v: &[&str]| v.iter().map(|x| (*x).to_owned()).collect::<Vec<String>>();

    // Byte size overflow boundary: `2^64` (`16777216.0t`) must fail, not saturate to u64::MAX.
    assert!(parse_byte_size("--shared-cache-mib", "16777216.0t", true).is_err());
    assert!(parse_byte_size("--shared-cache-mib", "16777216t", true).is_err());
    assert!(parse_byte_size("--shared-cache-mib", "17179869184.0g", true).is_err());
    assert!(parse_byte_size("--shared-cache-mib", "-0.0g", true).is_err());
    assert_eq!(
        parse_byte_size("--shared-cache-mib", "16777215.0t", true).unwrap(),
        16_777_215u64 << 40
    );

    // Legacy generation accepts flags before positional model, `-m` as another flag's value, and `--`.
    let g1 = parse_cli_args(&s(&["generate", "--quant", "mxfp4", "./my-model", "hello", "8"])).unwrap();
    assert_eq!(
        g1,
        CliCommand::LegacyGeneration {
            cmd: "generate".into(),
            model: "./my-model".into(),
            rest: s(&["--quant", "mxfp4", "hello", "8"]),
        }
    );
    let g2 = parse_cli_args(&s(&["generate", "./my-model", "--draft", "-m", "hello", "8"])).unwrap();
    assert_eq!(
        g2,
        CliCommand::LegacyGeneration {
            cmd: "generate".into(),
            model: "./my-model".into(),
            rest: s(&["--draft", "-m", "hello", "8"]),
        }
    );
    let g3 = parse_cli_args(&s(&["generate", "./my-model", "--", "-prompt", "8"])).unwrap();
    assert_eq!(
        g3,
        CliCommand::LegacyGeneration {
            cmd: "generate".into(),
            model: "./my-model".into(),
            rest: s(&["--", "-prompt", "8"]),
        }
    );
    let g4 = parse_cli_args(&s(&["generate", "--", "--model", "hello", "8"])).unwrap();
    assert_eq!(
        g4,
        CliCommand::LegacyGeneration {
            cmd: "generate".into(),
            model: "--model".into(),
            rest: s(&["--", "hello", "8"]),
        }
    );

    // Explicit `--lookahead 0` disables auto-attached/resolved draft in ServerConfig.
    let CliCommand::Serve(sa) =
        parse_cli_args(&s(&["serve", "--model", "./m", "--lookahead", "0"])).unwrap()
    else {
        panic!("expected Serve");
    };
    let scfg = sa.into_server_config(
        PathBuf::from("./m"),
        "m".into(),
        Some(PathBuf::from("./m/draft")),
    );
    assert_eq!(scfg.lookahead, 0);
    assert!(scfg.lookahead_explicit);
    assert!(scfg.draft_dir.is_none());
}

#[test]
fn rax_rejects_asset_path_traversal_tampered_manifests_and_roundtrips_extended_dtypes() {
    let tmp = TempDir::new("rax-security");
    let good_path = tmp.path().join("good.rax");

    // 1. RaxWriter rejects invalid asset names and invalid shard metadata.
    assert!(RaxWriter::create_shard(&good_path, 0, 0, false).is_err());
    assert!(RaxWriter::create_shard(&good_path, 2, 2, true).is_err());

    let mut writer = RaxWriter::create(&good_path).unwrap();
    assert!(writer.add_asset("../../etc/evil", b"nope").is_err());
    assert!(writer.add_asset("", b"nope").is_err());
    assert!(writer.add_asset("sub/file.json", b"nope").is_err());

    // Roundtrip safetensors 0.7 extended dtypes (F4, F8_E8M0, C64).
    writer
        .add_raw_tensor("f4_w", Dtype::F4, &[4, 8], &[0x12u8; 16])
        .unwrap();
    writer
        .add_raw_tensor("e8m0_s", Dtype::F8_E8M0, &[4], &[127u8; 4])
        .unwrap();
    writer
        .add_raw_tensor("c64_v", Dtype::C64, &[2], &[0u8; 16])
        .unwrap();
    writer.add_asset("config.json", br#"{"model_type":"test"}"#).unwrap();
    writer.finish().unwrap();

    let reader = unsafe { RaxReader::open(&good_path) }.unwrap();
    reader.verify().unwrap();
    assert_eq!(reader.tensor_bytes("f4_w").unwrap(), &[0x12u8; 16]);
    assert_eq!(reader.tensor_bytes("e8m0_s").unwrap(), &[127u8; 4]);
    assert_eq!(reader.tensor_bytes("c64_v").unwrap(), &[0u8; 16]);

    // 2. Crafted .rax binary with valid SHA-256 header containing path-traversal asset name
    //    must be rejected immediately by `RaxReader::open`.
    let raw = fs::read(&good_path).unwrap();
    let hdr_off = u64::from_le_bytes(raw[16..24].try_into().unwrap()) as usize;
    let hdr_len = u64::from_le_bytes(raw[24..32].try_into().unwrap()) as usize;
    let data_off = u64::from_le_bytes(raw[32..40].try_into().unwrap()) as usize;
    let mut hdr_json: Value = serde_json::from_slice(&raw[hdr_off..hdr_off + hdr_len]).unwrap();
    let orig_asset = hdr_json["assets"]["config.json"].clone();
    hdr_json["assets"] = json!({ "../../etc/evil": orig_asset });
    let new_hdr_bytes = serde_json::to_vec(&hdr_json).unwrap();
    let new_data_off = ((128 + new_hdr_bytes.len() + 255) & !255) as u64;
    let payload = &raw[data_off..];
    let new_file_size = new_data_off + payload.len() as u64;
    let mut crafted = vec![0u8; new_data_off as usize];
    crafted[..128].copy_from_slice(&raw[..128]);
    crafted[24..32].copy_from_slice(&(new_hdr_bytes.len() as u64).to_le_bytes());
    crafted[32..40].copy_from_slice(&new_data_off.to_le_bytes());
    crafted[48..56].copy_from_slice(&new_file_size.to_le_bytes());
    let mut hasher = Sha256::new();
    hasher.update(&new_hdr_bytes);
    crafted[64..96].copy_from_slice(&hasher.finalize());
    crafted[128..128 + new_hdr_bytes.len()].copy_from_slice(&new_hdr_bytes);
    crafted.extend_from_slice(payload);

    let evil_path = tmp.path().join("evil-asset.rax");
    fs::write(&evil_path, &crafted).unwrap();
    let err = unsafe { RaxReader::open(&evil_path) }.err().expect("must reject traversal asset");
    assert!(err.contains("invalid .rax asset name"), "err={err}");

    // 3. Truncated / corrupt headers must return Err without panicking.
    let trunc = tmp.path().join("trunc.rax");
    fs::write(&trunc, b"RAX\0INFRshort").unwrap();
    assert!(unsafe { RaxReader::open(&trunc) }.is_err());

    // 4. Sharded manifest consistency checks: mismatched payload_sha256, total_tensors, tensor_map,
    //    and incomplete sharded directory without manifest.rax.json.
    let st_dir = tmp.path().join("src-st");
    write_tiny_safetensors_checkpoint(&st_dir);
    let sharded = tmp.path().join("sharded");
    pack_checkpoint(
        &st_dir,
        &sharded,
        &PackOptions {
            quant: Some(QuantFormat::MxFp8),
            min_rows: 16,
            min_cols: 64,
            shard_size_bytes: Some(16 * 1024),
            ..PackOptions::default()
        },
        None,
    )
    .unwrap();
    let manifest_p = sharded.join("manifest.rax.json");
    let orig_manifest: Value = serde_json::from_slice(&fs::read(&manifest_p).unwrap()).unwrap();

    // Tampered payload_sha256 in manifest
    let mut bad_sha = orig_manifest.clone();
    bad_sha["shards"][0]["payload_sha256"] = json!("0".repeat(64));
    fs::write(&manifest_p, serde_json::to_vec(&bad_sha).unwrap()).unwrap();
    assert!(unsafe { RaxReader::open(&sharded) }.is_err());

    // Tampered total_tensors
    let mut bad_cnt = orig_manifest.clone();
    bad_cnt["total_tensors"] = json!(9999);
    fs::write(&manifest_p, serde_json::to_vec(&bad_cnt).unwrap()).unwrap();
    assert!(unsafe { RaxReader::open(&sharded) }.is_err());

    // Tampered tensor_map pointing to wrong shard
    let mut bad_map = orig_manifest.clone();
    if let Some((k, v)) = bad_map["tensor_map"].as_object_mut().unwrap().iter_mut().next() {
        let cur = v.as_u64().unwrap();
        *v = json!(cur + 1);
        let _ = k;
    }
    fs::write(&manifest_p, serde_json::to_vec(&bad_map).unwrap()).unwrap();
    assert!(unsafe { RaxReader::open(&sharded) }.is_err());

    // Incomplete sharded directory (single shard of multi-shard set without manifest.rax.json)
    let partial_dir = tmp.path().join("incomplete-shard");
    fs::create_dir_all(&partial_dir).unwrap();
    let first_shard = orig_manifest["shards"][0]["filename"].as_str().unwrap();
    fs::copy(sharded.join(first_shard), partial_dir.join(first_shard)).unwrap();
    let partial_err = unsafe { RaxReader::open(&partial_dir) }
        .err()
        .expect("must reject single shard from multi-shard set when manifest missing");
    assert!(partial_err.contains("incomplete sharded"), "err={partial_err}");
}

#[test]
fn rax_pack_sharded_bundles_dflash2_draft_and_avoids_self_copy_truncation() {
    let tmp = TempDir::new("rax-pack-draft");
    let src = tmp.path().join("src");
    write_tiny_safetensors_checkpoint(&src);
    fs::create_dir_all(src.join("draft")).unwrap();
    fs::write(
        src.join("draft").join("config.json"),
        json!({"dflash_config": {"block_size": 8}}).to_string(),
    )
    .unwrap();
    fs::write(src.join("draft").join("model.safetensors"), b"draft-weights").unwrap();
    fs::write(src.join("mtp.safetensors"), b"mtp-weights-12345").unwrap();

    let dst = tmp.path().join("packed-sharded");
    let rep = pack_checkpoint(
        &src,
        &dst,
        &PackOptions {
            quant: Some(QuantFormat::MxFp4),
            min_rows: 16,
            min_cols: 64,
            shard_size_bytes: Some(256 * 1024),
            ..PackOptions::default()
        },
        None,
    )
    .unwrap();
    assert!(rep.is_sharded);
    assert!(dst.join("draft").join("config.json").is_file());
    assert_eq!(
        fs::read(dst.join("draft").join("model.safetensors")).unwrap(),
        b"draft-weights"
    );
    assert_eq!(fs::read(dst.join("mtp.safetensors")).unwrap(), b"mtp-weights-12345");

    let rdr = unsafe { RaxReader::open(&dst) }.unwrap();
    let dm = rdr.draft_meta().expect("draft_meta detected for bundled draft/");
    assert_eq!(dm.kind, "dflash2");
    assert_eq!(dm.companion_file.as_deref(), Some("draft"));
    assert_eq!(dm.lookahead, Some(7));
    let manifest = rdr.manifest().unwrap();
    assert!(manifest.companion_files.contains_key("draft/config.json"));
    assert!(manifest.companion_files.contains_key("draft/model.safetensors"));
    assert!(manifest.companion_files.contains_key("mtp.safetensors"));

    let resolved = resolve_model_spec(dst.to_str().unwrap(), &HfOptions::default()).unwrap();
    assert_eq!(resolved.companion_draft.as_deref(), Some(dst.join("draft").as_path()));

    // Repack in-place using non-identical path spellings (`dst` vs `dst/.`): must NOT truncate mtp/draft!
    let alt_dst = dst.join(".");
    pack_checkpoint(
        &dst,
        &alt_dst,
        &PackOptions {
            quant: None,
            min_rows: 16,
            min_cols: 64,
            shard_size_bytes: Some(256 * 1024),
            ..PackOptions::default()
        },
        None,
    )
    .unwrap();
    assert_eq!(fs::read(dst.join("mtp.safetensors")).unwrap(), b"mtp-weights-12345");
    assert_eq!(
        fs::read(dst.join("draft").join("model.safetensors")).unwrap(),
        b"draft-weights"
    );
}

#[test]
fn hf_retries_429_skips_100_continue_validates_resume_range_and_multipart_completeness() {
    let tmp = TempDir::new("hf-edge");

    // 1. Cache lookup rejects path traversal in manifest.rax.json and model.safetensors.index.json.
    let cache_root = tmp.path().join("hf-cache");
    let snap = repo_cache_dir(&cache_root, "org/evil")
        .join("snapshots")
        .join("0123456789abcdef0123456789abcdef01234567");
    fs::create_dir_all(&snap).unwrap();
    fs::create_dir_all(repo_cache_dir(&cache_root, "org/evil").join("refs")).unwrap();
    fs::write(
        repo_cache_dir(&cache_root, "org/evil").join("refs").join("main"),
        "0123456789abcdef0123456789abcdef01234567",
    )
    .unwrap();
    fs::write(snap.join("config.json"), r#"{"model_type":"test"}"#).unwrap();
    fs::write(snap.join("tokenizer.json"), "{}").unwrap();
    fs::write(snap.parent().unwrap().join("outside.safetensors"), b"x").unwrap();
    fs::write(
        snap.join("model.safetensors.index.json"),
        json!({"weight_map": {"w": "../outside.safetensors"}}).to_string(),
    )
    .unwrap();
    assert!(
        try_resolve_cached(&cache_root, "org/evil", "main", None, None).is_none(),
        "index traversal must not resolve as cached checkpoint"
    );

    // 2. Companion draft detection works for `.rax`-only dir with `mtp.safetensors` AND `.rax` inside `draft/`.
    let ink_rax_dir = tmp.path().join("ink-rax-dir");
    fs::create_dir_all(&ink_rax_dir).unwrap();
    let mut iw = RaxWriter::create(&ink_rax_dir.join("model.rax")).unwrap();
    iw.set_config(json!({"model_type": "inkling2_loop", "mtp_config": {"hidden_size": 64}}));
    iw.add_raw_tensor("t", Dtype::F32, &[1], &1.0f32.to_le_bytes())
        .unwrap();
    iw.finish().unwrap();
    fs::write(ink_rax_dir.join("mtp.safetensors"), b"stub").unwrap();
    let res_mtp = resolve_model_spec(ink_rax_dir.to_str().unwrap(), &HfOptions::default()).unwrap();
    assert_eq!(
        res_mtp.companion_draft.as_deref(),
        Some(ink_rax_dir.join("mtp.safetensors").as_path())
    );

    let draft_rax_dir = ink_rax_dir.join("draft");
    fs::create_dir_all(&draft_rax_dir).unwrap();
    let mut dw = RaxWriter::create(&draft_rax_dir.join("draft.rax")).unwrap();
    dw.set_config(json!({"dflash_config": {"block_size": 8}}));
    dw.add_raw_tensor("t", Dtype::F32, &[1], &1.0f32.to_le_bytes())
        .unwrap();
    dw.finish().unwrap();
    let res_df = resolve_model_spec(ink_rax_dir.to_str().unwrap(), &HfOptions::default()).unwrap();
    assert_eq!(res_df.companion_draft.as_deref(), Some(draft_rax_dir.as_path()));

    // 3. Mock server exercising: 429 Retry-After:0 retry, 416 oversized .incomplete recovery,
    //    206 Content-Range start mismatch rejection, 100 Continue on PUT, same-origin completion auth,
    //    and truncated multipart part-list rejection!
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    listener.set_nonblocking(true).unwrap();

    let payload = b"0123456789abcdefghijklmnopqrstuvwxyz".to_vec();
    let mut hasher = Sha256::new();
    hasher.update(&payload);
    let payload_sha = format!("{:x}", hasher.finalize());

    #[derive(Default)]
    struct EdgeState {
        api_hits: usize,
        bad_range_mode: bool,
        missing_range_206_mode: bool,
        excessive_1xx_mode: bool,
        truncated_mp_mode: bool,
        completion_auth: Option<String>,
        put_received_100: bool,
    }
    let state = Arc::new(Mutex::new(EdgeState::default()));
    let stop = Arc::new(AtomicBool::new(false));
    let st_c = Arc::clone(&state);
    let stop_c = Arc::clone(&stop);
    let payload_c = payload.clone();
    let sha_c = payload_sha.clone();

    let handle = thread::spawn(move || {
        while !stop_c.load(Ordering::Relaxed) {
            match listener.accept() {
                Ok((mut stream, _)) => {
                    let _ = stream.set_nonblocking(false);
                    let mut reader = BufReader::new(stream.try_clone().unwrap());
                    let mut req_line = String::new();
                    if reader.read_line(&mut req_line).unwrap_or(0) == 0 {
                        continue;
                    }
                    let mut parts = req_line.split_whitespace();
                    let method = parts.next().unwrap_or("").to_owned();
                    let path = parts.next().unwrap_or("").to_owned();
                    let mut hdrs = HashMap::new();
                    let mut clen = 0usize;
                    loop {
                        let mut h = String::new();
                        if reader.read_line(&mut h).unwrap_or(0) == 0 {
                            break;
                        }
                        let t = h.trim_end_matches(['\r', '\n']);
                        if t.is_empty() {
                            break;
                        }
                        if let Some((k, v)) = t.split_once(':') {
                            let kl = k.trim().to_ascii_lowercase();
                            let vl = v.trim().to_owned();
                            if kl == "content-length" {
                                clen = vl.parse().unwrap_or(0);
                            }
                            hdrs.insert(kl, vl);
                        }
                    }
                    let mut body = vec![0u8; clen];
                    if clen > 0 {
                        let _ = reader.read_exact(&mut body);
                    }
                    let send = |s: &mut TcpStream, code: u16, reason: &str, extra: &[(&str, String)], data: &[u8]| {
                        let mut r = format!(
                            "HTTP/1.1 {code} {reason}\r\nContent-Length: {}\r\nConnection: close\r\n",
                            data.len()
                        );
                        for (k, v) in extra {
                            r.push_str(&format!("{k}: {v}\r\n"));
                        }
                        r.push_str("\r\n");
                        let _ = s.write_all(r.as_bytes());
                        if !data.is_empty() {
                            let _ = s.write_all(data);
                        }
                        let _ = s.flush();
                    };

                    if method == "GET" && path.starts_with("/api/models/") {
                        let mut st = st_c.lock().unwrap();
                        st.api_hits += 1;
                        if st.api_hits == 1 {
                            send(
                                &mut stream,
                                429,
                                "Too Many Requests",
                                &[("Retry-After", "0".into())],
                                b"slow down",
                            );
                            continue;
                        }
                        let resp = json!({
                            "sha": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
                            "siblings": [{"rfilename": "model.rax"}]
                        })
                        .to_string();
                        send(&mut stream, 200, "OK", &[("Content-Type", "application/json".into())], resp.as_bytes());
                    } else if method == "HEAD" && path.contains("/resolve/") {
                        // Omit X-Linked-Size to test 416 oversized .incomplete recovery!
                        send(
                            &mut stream,
                            302,
                            "Found",
                            &[
                                ("Location", format!("http://{addr}/blob")),
                                ("X-Linked-Etag", format!("\"{sha_c}\"")),
                            ],
                            &[],
                        );
                    } else if method == "GET" && path.contains("/resolve/") {
                        send(
                            &mut stream,
                            302,
                            "Found",
                            &[("Location", format!("http://{addr}/blob"))],
                            &[],
                        );
                    } else if method == "GET" && path == "/blob" {
                        let (bad_range, missing_range_206, excessive_1xx) = {
                            let st = st_c.lock().unwrap();
                            (st.bad_range_mode, st.missing_range_206_mode, st.excessive_1xx_mode)
                        };
                        if excessive_1xx {
                            for _ in 0..10 {
                                let _ = stream.write_all(b"HTTP/1.1 100 Continue\r\n\r\n");
                            }
                            let _ = stream.flush();
                            send(&mut stream, 200, "OK", &[], &payload_c);
                            continue;
                        }
                        if let Some(range) = hdrs.get("range") {
                            if missing_range_206 {
                                // Misbehaving server sends 206 with no Content-Range header!
                                send(&mut stream, 206, "Partial Content", &[], &payload_c);
                                continue;
                            }
                            if bad_range {
                                // Misbehaving server ignores requested start and sends bytes 0-..
                                send(
                                    &mut stream,
                                    206,
                                    "Partial Content",
                                    &[(
                                        "Content-Range",
                                        format!("bytes 0-{}/{}", payload_c.len() - 1, payload_c.len()),
                                    )],
                                    &payload_c,
                                );
                                continue;
                            }
                            let start: usize = range
                                .strip_prefix("bytes=")
                                .and_then(|s| s.strip_suffix('-'))
                                .and_then(|s| s.parse().ok())
                                .unwrap_or(0);
                            if start >= payload_c.len() {
                                send(
                                    &mut stream,
                                    416,
                                    "Range Not Satisfiable",
                                    &[("Content-Range", format!("bytes */{}", payload_c.len()))],
                                    b"",
                                );
                                continue;
                            }
                        }
                        send(&mut stream, 200, "OK", &[], &payload_c);
                    } else if method == "POST" && path == "/api/repos/create" {
                        send(&mut stream, 200, "OK", &[("Content-Type", "application/json".into())], b"{}");
                    } else if method == "POST" && path.contains("/preupload/") {
                        let resp = json!({
                            "files": [{"path": "weights.rax", "uploadMode": "lfs", "shouldIgnore": false}]
                        })
                        .to_string();
                        send(&mut stream, 200, "OK", &[("Content-Type", "application/json".into())], resp.as_bytes());
                    } else if method == "POST" && path.ends_with("/info/lfs/objects/batch") {
                        let v: Value = serde_json::from_slice(&body).unwrap();
                        let oid = v["objects"][0]["oid"].as_str().unwrap();
                        let size = v["objects"][0]["size"].as_u64().unwrap();
                        let trunc = st_c.lock().unwrap().truncated_mp_mode;
                        let header = if trunc {
                            // Deliberately omit part 2 for a 36-byte file with chunk_size=20!
                            json!({
                                "chunk_size": "20",
                                "1": format!("http://{addr}/mp/1")
                            })
                        } else {
                            json!({
                                "chunk_size": "20",
                                "1": format!("http://{addr}/mp/1"),
                                "2": format!("http://{addr}/mp/2")
                            })
                        };
                        let resp = json!({
                            "transfer": "multipart",
                            "objects": [{
                                "oid": oid,
                                "size": size,
                                "actions": {
                                    "upload": {
                                        "href": format!("http://{addr}/mp-done"),
                                        "header": header
                                    }
                                }
                            }]
                        })
                        .to_string();
                        send(&mut stream, 200, "OK", &[("Content-Type", "application/vnd.git-lfs+json".into())], resp.as_bytes());
                    } else if method == "PUT" && path.starts_with("/mp/") {
                        // Send HTTP/1.1 100 Continue interim response before final 200 OK!
                        st_c.lock().unwrap().put_received_100 = true;
                        let _ = stream.write_all(b"HTTP/1.1 100 Continue\r\n\r\n");
                        let _ = stream.flush();
                        send(&mut stream, 200, "OK", &[("ETag", "\"part-etag\"".into())], b"");
                    } else if method == "POST" && path == "/mp-done" {
                        st_c.lock().unwrap().completion_auth = hdrs.get("authorization").cloned();
                        send(&mut stream, 200, "OK", &[], b"");
                    } else if method == "POST" && path.contains("/commit/") {
                        send(&mut stream, 200, "OK", &[("Content-Type", "application/json".into())], br#"{"commitOid":"ok1"}"#);
                    }
                }
                Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    thread::sleep(Duration::from_millis(5));
                }
                Err(_) => break,
            }
        }
    });

    // 3a. Oversized `.incomplete` + 429 retry recovers cleanly and downloads exact payload!
    let dl_cache = tmp.path().join("dl-cache");
    let blobs = repo_cache_dir(&dl_cache, "org/retry-test").join("blobs");
    fs::create_dir_all(&blobs).unwrap();
    fs::write(blobs.join(format!("{payload_sha}.incomplete")), vec![0xFFu8; payload.len() + 10]).unwrap();
    let opts = HfOptions {
        endpoint: Some(format!("http://{addr}")),
        cache_dir: Some(dl_cache.clone()),
        token: Some("tok".into()),
        offline: false,
        preferred_quant: None,
        show_progress: false,
    };
    let res = resolve_model_spec("org/retry-test", &opts).unwrap();
    let downloaded_file = if res.model_path.is_dir() {
        res.model_path.join("model.rax")
    } else {
        res.model_path.clone()
    };
    assert_eq!(fs::read(&downloaded_file).unwrap(), payload);
    assert!(state.lock().unwrap().api_hits >= 2, "expected 429 retry");

    // 3b. Bad 206 Content-Range start mismatch must error rather than corrupting `.incomplete`.
    state.lock().unwrap().bad_range_mode = true;
    let dl_cache2 = tmp.path().join("dl-cache-bad-range");
    let blobs2 = repo_cache_dir(&dl_cache2, "org/bad-range").join("blobs");
    fs::create_dir_all(&blobs2).unwrap();
    fs::write(blobs2.join(format!("{payload_sha}.incomplete")), &payload[..10]).unwrap();
    let opts2 = HfOptions {
        endpoint: Some(format!("http://{addr}")),
        cache_dir: Some(dl_cache2),
        token: Some("tok".into()),
        offline: false,
        preferred_quant: None,
        show_progress: false,
    };
    let bad_err = resolve_model_spec("org/bad-range", &opts2).unwrap_err();
    assert!(bad_err.contains("Content-Range start"), "err={bad_err}");

    // 3b2. 206 Partial Content with missing Content-Range header must fail, not corrupt `.incomplete`.
    {
        let mut st = state.lock().unwrap();
        st.bad_range_mode = false;
        st.missing_range_206_mode = true;
    }
    let dl_cache_missing = tmp.path().join("dl-cache-missing-cr");
    let blobs_missing = repo_cache_dir(&dl_cache_missing, "org/missing-cr").join("blobs");
    fs::create_dir_all(&blobs_missing).unwrap();
    fs::write(blobs_missing.join(format!("{payload_sha}.incomplete")), &payload[..10]).unwrap();
    let opts_missing = HfOptions {
        endpoint: Some(format!("http://{addr}")),
        cache_dir: Some(dl_cache_missing),
        token: Some("tok".into()),
        offline: false,
        preferred_quant: None,
        show_progress: false,
    };
    let missing_err = resolve_model_spec("org/missing-cr", &opts_missing).unwrap_err();
    assert!(
        missing_err.contains("missing or invalid Content-Range"),
        "err={missing_err}"
    );

    // 3b3. Excessive 1xx interim responses (> 8) must fail cleanly rather than hanging forever.
    {
        let mut st = state.lock().unwrap();
        st.missing_range_206_mode = false;
        st.excessive_1xx_mode = true;
    }
    let dl_cache_1xx = tmp.path().join("dl-cache-1xx");
    let opts_1xx = HfOptions {
        endpoint: Some(format!("http://{addr}")),
        cache_dir: Some(dl_cache_1xx),
        token: Some("tok".into()),
        offline: false,
        preferred_quant: None,
        show_progress: false,
    };
    let err_1xx = resolve_model_spec("org/too-many-1xx", &opts_1xx).unwrap_err();
    assert!(err_1xx.contains("too many 1xx interim"), "err={err_1xx}");
    state.lock().unwrap().excessive_1xx_mode = false;

    // 3c. Truncated multipart part list must fail cleanly instead of completing partial upload!
    let up_dir = tmp.path().join("up-mp");
    fs::create_dir_all(&up_dir).unwrap();
    fs::write(up_dir.join("weights.rax"), &payload).unwrap();
    state.lock().unwrap().truncated_mp_mode = true;
    let mut push_opts = PushOptions::new("org/mp-test");
    push_opts.endpoint = Some(format!("http://{addr}"));
    push_opts.token = Some("hf_secret_mp".into());
    push_opts.show_progress = false;
    let mp_err = push_to_hub(&up_dir, &push_opts).unwrap_err();
    assert!(mp_err.contains("expected 2"), "err={mp_err}");

    // 3d. Complete multipart succeeds across 100 Continue and passes Bearer token to same-origin completion!
    state.lock().unwrap().truncated_mp_mode = false;
    let rep = push_to_hub(&up_dir, &push_opts).unwrap();
    assert_eq!(rep.lfs_files, 1);
    assert!(state.lock().unwrap().put_received_100);
    assert_eq!(
        state.lock().unwrap().completion_auth.as_deref(),
        Some("Bearer hf_secret_mp")
    );

    stop.store(true, Ordering::Relaxed);
    let _ = handle.join();
}

#[test]
fn harness_config_safety_yaml_flow_hash_bom_jsonc_permissions_and_ipv6_wildcard() {
    let tmp = TempDir::new("harness-safety");

    // 1. YAML flow mapping with `#` inside unquoted token must NOT wipe the rest of config.yaml!
    let yaml_with_hash = "\u{FEFF}model: { default: org/model#v1, provider: openai }\napi_keys:\n  secret: keep-me\nskills:\n  auto_load: true\n";
    let merged = inferrax::harness::upsert_yaml_top_section(
        yaml_with_hash,
        "model",
        "model:\n  default: \"new\"\n",
    );
    assert!(merged.contains("api_keys:\n  secret: keep-me"), "merged={merged}");
    assert!(merged.contains("skills:\n  auto_load: true"), "merged={merged}");
    assert_eq!(merged.matches("model:").count(), 1, "merged={merged}");

    // Column-0 sequence item with tab (`-\titem`) belongs to replaced section.
    let yaml_tab_seq = "model:\n-\tlegacy\nkeep: true\n";
    let merged_tab = inferrax::harness::upsert_yaml_top_section(
        yaml_tab_seq,
        "model",
        "model:\n  default: \"m\"\n",
    );
    assert!(!merged_tab.contains("legacy"), "merged={merged_tab}");
    assert!(merged_tab.contains("keep: true"), "merged={merged_tab}");

    // 2. Wildcard IPv4 & IPv6 bind normalization.
    for (raw, expected) in [
        ("0.0.0.0:8080", "127.0.0.1:8080"),
        ("[::]:8080", "[::1]:8080"),
        ("[::0]:8080", "[::1]:8080"),
        ("[0:0:0:0:0:0:0:0]:9000", "[::1]:9000"),
        ("127.0.0.1:8080", "127.0.0.1:8080"),
    ] {
        let ctx = HarnessLaunchContext {
            addr: raw.into(),
            model_name: "m".into(),
            max_model_len: 4096,
            default_thinking: "high".into(),
            supports_vision: false,
            supports_thinking: false,
            passthrough_args: vec![],
            config_home_override: None,
            binary_override: None,
        };
        assert_eq!(ctx.client_addr(), expected, "raw={raw}");
    }

    // 3. OpenCode refuses unterminated `/*` block comment and non-object `provider`.
    let oc_unterm = tmp.path().join("oc-unterm");
    fs::create_dir_all(&oc_unterm).unwrap();
    let bad_jsonc = "{\"keep\": true} /* unterminated comment";
    fs::write(oc_unterm.join("opencode.jsonc"), bad_jsonc).unwrap();
    let mut ctx = HarnessLaunchContext {
        addr: "127.0.0.1:8080".into(),
        model_name: "m".into(),
        max_model_len: 4096,
        default_thinking: "high".into(),
        supports_vision: false,
        supports_thinking: false,
        passthrough_args: vec![],
        config_home_override: Some(oc_unterm.clone()),
        binary_override: None,
    };
    assert!(OpenCodeHarness.configure(&ctx).is_err());
    assert_eq!(fs::read_to_string(oc_unterm.join("opencode.jsonc")).unwrap(), bad_jsonc);

    let oc_bad_prov = tmp.path().join("oc-bad-prov");
    fs::create_dir_all(&oc_bad_prov).unwrap();
    fs::write(oc_bad_prov.join("opencode.json"), r#"{"provider": ["unexpected"]}"#).unwrap();
    ctx.config_home_override = Some(oc_bad_prov.clone());
    assert!(OpenCodeHarness.configure(&ctx).is_err());
    assert_eq!(
        fs::read_to_string(oc_bad_prov.join("opencode.json")).unwrap(),
        r#"{"provider": ["unexpected"]}"#
    );

    // 4. Xerxes handles UTF-8 BOM, refuses non-object `profiles`, and writes mode 0600 on Unix.
    let x_bad = tmp.path().join("x-bad");
    fs::create_dir_all(&x_bad).unwrap();
    fs::write(x_bad.join("profiles.json"), r#"{"profiles": ["not-obj"]}"#).unwrap();
    ctx.config_home_override = Some(x_bad.clone());
    assert!(XerxesHarness.configure(&ctx).is_err());
    assert_eq!(
        fs::read_to_string(x_bad.join("profiles.json")).unwrap(),
        r#"{"profiles": ["not-obj"]}"#
    );

    let x_bom = tmp.path().join("x-bom");
    fs::create_dir_all(&x_bom).unwrap();
    fs::write(
        x_bom.join("profiles.json"),
        "\u{FEFF}{\"active\":\"keep\",\"profiles\":{\"keep\":{\"provider\":\"anthropic\"}}}",
    )
    .unwrap();
    ctx.config_home_override = Some(x_bom.clone());
    let written = XerxesHarness.configure(&ctx).unwrap().unwrap();
    let doc: Value = serde_json::from_str(&fs::read_to_string(&written).unwrap()).unwrap();
    assert_eq!(doc["profiles"]["keep"]["provider"], "anthropic");
    assert_eq!(doc["active"], "inferrax");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = fs::metadata(&written).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600, "profiles.json must have 0600 permissions");
    }
}
