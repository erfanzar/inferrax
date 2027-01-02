use inferrax::{Checkpoint, GenerationControls, SamplingParams, ToolCallMarkers, ToolNameGrammar, greedy_token, scheduler::{Event, Scheduler}};
use serde_json::{Value, json};
use std::{fs, path::PathBuf, sync::atomic::{AtomicUsize, Ordering}};

// A real, tiny Qwen4 checkpoint, not a scheduler mock. Uniform causal attention
// makes [0,0,0,1] predict differently from [1], despite the same final token.
// The gated attention shape selects the existing Metal-resident KV-state path.
// Four residual streams, nonzero hyperconnection projections and a dense SwiGLU
// exercise the trunk without needing any expert shards or external checkpoint.
struct Fixture(PathBuf);

#[derive(Clone, Copy)]
enum PackedPlanes { Standard, GateOverflow, Distinct, DistinctQ8, DownOverflow, AttentionOverflow, Mixer, MixerOverflow, HeadOverflow }

#[derive(Default)]
struct Shard {
    header: serde_json::Map<String, Value>,
    data: Vec<u8>,
    extra_layers: usize,
}

impl Shard {
    fn add(&mut self, name: &str, dtype: &str, shape: &[usize], bytes: &[u8]) {
        // Identical weights but independent causal histories.
        if let Some(suffix) = name.strip_prefix("model.layers.0.") {
            for i in 1..2 + self.extra_layers {
                self.add(&format!("model.layers.{i}.{suffix}"), dtype, shape, bytes);
            }
        }
        let start = self.data.len();
        self.data.extend_from_slice(bytes);
        self.header.insert(format!("language_model.{name}"), json!({
            "dtype":dtype, "shape":shape, "data_offsets":[start,self.data.len()]
        }));
    }

    fn floats(&mut self, name: &str, shape: &[usize], values: &[f32]) {
        assert_eq!(shape.iter().product::<usize>(), values.len(), "{name}");
        self.add(name, "F32", shape, &values.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>());
    }

    fn integers(&mut self, name: &str, values: &[i64]) {
        self.add(name, "I64", &[values.len()], &values.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>());
    }

    fn distinct_planes(&mut self, base: &str, n: usize, projection: usize, kind: PackedPlanes) {
        // Rectangular SwiGLU also exposes a swapped input/output stride on down.
        let (rows, cols) = if projection == 2 { (256, 512) } else { (512, 256) };
        let q8 = matches!(kind, PackedPlanes::DistinctQ8);
        let row_bytes = if q8 { cols } else { cols / 2 };
        let shape = |width| if n == 4 { vec![n, rows, width] } else { vec![rows, width] };
        let mut codes = Vec::new();
        let mut scales = Vec::new();
        let mut biases = Vec::new();
        for plane in 0..n {
            // Shared is a fifth expert, not a copy of switch_mlp[0].
            let id = if n == 1 { 4 } else { plane };
            let tag = 5 * projection + id;
            codes.extend((0..rows * row_bytes).map(|i| (i * 13 + i / 27 + tag * 37) as u8));
            for group in 0..rows * cols / 64 {
                // A four-step BF16 exponent shift compensates for the extra four code bits.
                let base_scale = if q8 { 0x3900 } else { 0x3b00 };
                let mut scale = base_scale + 24 * projection + 4 * id + group % 4;
                let bias = 0xbc50 + 34 * projection + 6 * id + group % 5;
                if matches!(kind, PackedPlanes::DownOverflow) && projection == 2 && id == 0 {
                    // Even 15 * 2^123 is finite; only the down dot product overflows.
                    scale = 0x7d00;
                }
                scales.extend((scale as u16).to_le_bytes());
                biases.extend((bias as u16).to_le_bytes());
            }
        }
        self.add(&format!("{base}.weight"), "U32", &shape(row_bytes / 4), &codes);
        self.add(&format!("{base}.scales"), "BF16", &shape(cols / 64), &scales);
        self.add(&format!("{base}.biases"), "BF16", &shape(cols / 64), &biases);
    }

    fn bytes(self) -> Vec<u8> {
        let mut header = Value::Object(self.header).to_string();
        while !header.len().is_multiple_of(8) { header.push(' '); }
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(header.as_bytes());
        bytes.extend(self.data);
        bytes
    }
}

impl Fixture {
    // Two 256-wide layers use actual affine packed expert buffers. Opposite
    // embeddings reverse the route; expert 3 must never be touched.
    fn packed(recurrent: bool, overflow: bool) -> Self {
        let planes = if overflow { PackedPlanes::GateOverflow } else { PackedPlanes::Standard };
        Self::packed_depth(recurrent, planes, 2)
    }

    fn packed_depth(recurrent: bool, planes: PackedPlanes, depth: usize) -> Self {
        let f = Self::build(false, true);
        let mut cfg: Value = serde_json::from_slice(&fs::read(f.0.join("config.json")).unwrap()).unwrap();
        let t = &mut cfg["text_config"];
        t["hidden_size"] = json!(256);
        t["num_experts"] = json!(4);
        t["num_experts_per_tok"] = json!(2);
        t["num_hidden_layers"] = json!(depth);
        t["layer_types"] = json!(vec!["indexed_attention"; depth]);
        if recurrent {
            t["layer_types"][1] = json!("linear_attention");
            t["linear_num_key_heads"] = json!(1);
            t["linear_num_value_heads"] = json!(1);
            t["linear_key_head_dim"] = json!(2);
            t["linear_value_head_dim"] = json!(2);
            t["linear_conv_kernel_dim"] = json!(2);
        }
        let bits = if matches!(planes, PackedPlanes::DistinctQ8) { 8 } else { 4 };
        cfg["quantization"] = json!({"bits":bits,"group_size":64,"mode":"affine"});
        fs::write(f.0.join("config.json"), cfg.to_string()).unwrap();
        let mut s = Shard { extra_layers: depth - 2, ..Shard::default() };
        let row: Vec<_> = (0..256).map(|i| (i % 7 + 1) as f32 * 0.2).collect();
        let opposite: Vec<_> = row.iter().map(|x| -x).collect();
        let mut weights = [row.clone(), opposite.clone(), vec![0.1;256], vec![0.;256]].concat();
        s.floats("model.embed_tokens.weight", &[4,256], &weights);
        if matches!(planes, PackedPlanes::HeadOverflow) {
            // Only the dot product overflows. Token 3 has a zero embedding.
            weights[3 * 256..].fill(f32::MAX);
        }
        s.floats("lm_head.weight", &[4,256], &weights);
        let layer = "model.layers.0";
        for base in ["model.layers.0.attn_hyper_connection", "model.layers.0.mlp_hyper_connection",
                     "model.hyper_connection_mixer"] {
            s.floats(&format!("{base}.hc_norm.weight"), &[1024], &[0.;1024]);
            if matches!(planes, PackedPlanes::Mixer | PackedPlanes::MixerOverflow) && base != "model.hyper_connection_mixer" {
                // Different weights in each stream expose wrong up-row strides.
                let down: Vec<_> = (0..256 * 1024).map(|i| (i % 13 + 1) as f32 * 0.00005).collect();
                s.floats(&format!("{base}.input_mix_weight_down.weight"), &[256,1024], &down);
                let up = format!("{base}.input_mix_weight_up");
                let codes: Vec<_> = (0..1024 * 128).map(|i| (i * 3 + i / 47) as u8).collect();
                let mut scales = 0x3c00_u16.to_le_bytes().repeat(4096);
                if matches!(planes, PackedPlanes::MixerOverflow) {
                    scales[8190..].copy_from_slice(&0x7f7f_u16.to_le_bytes());
                }
                s.add(&format!("{up}.weight"), "U32", &[1024,32], &codes);
                s.add(&format!("{up}.scales"), "BF16", &[1024,4], &scales);
                s.add(&format!("{up}.biases"), "BF16", &[1024,4], &0xbd60_u16.to_le_bytes().repeat(4096));
            } else {
                s.floats(&format!("{base}.input_mix_weight_down.weight"), &[2,1024], &[0.;2048]);
                s.floats(&format!("{base}.input_mix_weight_up.weight"), &[1024,2], &[0.;2048]);
            }
            if base != "model.hyper_connection_mixer" {
                s.floats(&format!("{base}.block_inject_weight.weight"), &[4,1024], &[0.0002;4096]);
            }
        }
        for name in ["q", "k"] {
            s.floats(&format!("{layer}.self_attn.{name}_norm.weight"), &[2], &[0.;2]);
        }
        for (name, rows, cols) in [("q",4,256), ("k",2,256), ("v",2,256), ("o",256,2)] {
            let mut values = vec![0.01; rows * cols];
            if !recurrent && matches!(planes, PackedPlanes::AttentionOverflow) && name == "q" {
                values[2 * cols..].fill(f32::MAX); // query gate, not the query itself
            }
            s.floats(&format!("{layer}.self_attn.{name}_proj.weight"), &[rows,cols], &values);
        }
        let gates = [vec![0.02;256], vec![-0.02;256], vec![0.;256], vec![0.;256]].concat();
        if recurrent {
            let b = "model.layers.1.linear_attn";
            s.floats(&format!("{b}.conv1d.weight"), &[6,2,1], &[0.3,0.5].repeat(6));
            s.floats(&format!("{b}.norm.weight"), &[2], &[1.,1.]);
            s.floats(&format!("{b}.dt_bias"), &[1], &[0.]);
            s.floats(&format!("{b}.A_log"), &[1], &[0.]);
            for (p, r, k) in [("in_proj_qkv",6,256), ("in_proj_z",2,256), ("in_proj_b",1,256),
                              ("in_proj_a",1,256), ("out_proj",256,2)] {
                let mut values: Vec<_> = (0..r*k).map(|i| (i % 5 + 1) as f32 * 0.002).collect();
                if matches!(planes, PackedPlanes::AttentionOverflow) && p == "in_proj_b" {
                    values.fill(f32::MAX);
                }
                s.floats(&format!("{b}.{p}.weight"), &[r,k], &values);
            }
        }
        s.floats(&format!("{layer}.mlp.gate.weight"), &[4,256], &gates);
        s.floats(&format!("{layer}.mlp.shared_expert_gate.weight"), &[1,256], &[0.002;256]);
        for (prefix, n) in [("switch_mlp", 4), ("shared_expert", 1)] {
            for (projection, name) in ["gate", "up", "down"].into_iter().enumerate() {
                let base = format!("{layer}.mlp.{prefix}.{name}_proj");
                if matches!(planes, PackedPlanes::Distinct | PackedPlanes::DistinctQ8 | PackedPlanes::DownOverflow) {
                    s.distinct_planes(&base, n, projection, planes);
                    continue;
                }
                let shape = |cols| if n == 4 { vec![n,256,cols] } else { vec![256,cols] };
                let offset = match name { "gate" => 0, "up" => 13, _ => 41 };
                let codes: Vec<_> = (0..n*32768).map(|i| (i * 13 + i / 27 + offset) as u8).collect();
                s.add(&format!("{base}.weight"), "U32", &shape(32), &codes);
                let mut scales = 0x3b80_u16.to_le_bytes().repeat(n*1024);
                if matches!(planes, PackedPlanes::GateOverflow) && prefix == "switch_mlp" && name == "gate" {
                    // Only positive embeddings select the overflowing expert 0.
                    scales[..2048].copy_from_slice(&0x7f7f_u16.to_le_bytes().repeat(1024));
                }
                s.add(&format!("{base}.scales"), "BF16", &shape(4), &scales);
                s.add(&format!("{base}.biases"), "BF16", &shape(4), &0xbcc0_u16.to_le_bytes().repeat(n*1024));
            }
        }
        fs::write(f.0.join("model.safetensors"), s.bytes()).unwrap();
        f
    }

    fn new(ple: bool) -> Self {
        Self::build(ple, false)
    }

    fn build(ple: bool, routed: bool) -> Self {
        Self::with_bad_token(ple, routed, f32::NAN)
    }

    fn with_bad_token(ple: bool, routed: bool, bad: f32) -> Self {
        Self::with_router(ple, routed, bad, false)
    }

    fn with_router(ple: bool, routed: bool, bad: f32, overflow: bool) -> Self {
        Self::tiny(ple, routed, bad, overflow, false)
    }

    fn tiny(ple: bool, routed: bool, bad: f32, overflow: bool, stop: bool) -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!("emlx-qwen4-batch-{}-{}",
            std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)));
        fs::create_dir(&dir).unwrap();
        let fixture = Self(dir);
        fs::write(fixture.0.join("config.json"), json!({
            "model_type":"qwen4_moe", "text_config":{
                "model_type":"qwen4_moe_text", "num_hidden_layers":2,
                "hidden_size":2, "vocab_size":4, "hc_count":4,
                "num_experts":2, "num_experts_per_tok":1,
                "layer_types":["indexed_attention","indexed_attention"], "num_attention_heads":1,
                "num_key_value_heads":1, "head_dim":2, "attn_output_gate":true,
                "partial_rotary_factor":0., "rms_norm_eps":1e-6,
                "indexer_budget":32, "indexer_compress_ratio":1,
                "max_position_embeddings":32, "tie_word_embeddings":false,
                "ple_layer_ids":if ple { vec![1,2] } else { vec![] },
                "ngram_size":2, "heads_per_ngram":1, "ple_embed_dim":4,
                "split_ngram_parts":1, "ple_conv_kernel_size":2, "eos_token_id":3
            }
        }).to_string()).unwrap();
        // PLE uses the text EOS as its history sentinel. Ordinarily disable
        // generation EOS so the reference and scheduler do the same work.
        if !stop {
            fs::write(fixture.0.join("generation_config.json"), json!({"eos_token_id":[]}).to_string()).unwrap();
        }
        let mut s = Shard::default();
        if stop {
            // With the attention output disabled, 3 → 0 → 1 → EOS while
            // 2 → 2 keeps the independent peer running past that boundary.
            s.floats("model.embed_tokens.weight", &[4,2], &[1.,0., 0.,1., -1.,0., 0.,-1.]);
            s.floats("lm_head.weight", &[4,2], &[0.,-1., 1.,0., -1.,0., 0.,1.]);
        } else {
            s.floats("model.embed_tokens.weight", &[4,2], &[1.,0., 0.,1., bad,0., -1.,-1.]);
            s.floats("lm_head.weight", &[4,2], &[1.,0., 0.,1., -2.,-2., -3.,-3.]);
        }
        for base in ["model.layers.0.attn_hyper_connection", "model.layers.0.mlp_hyper_connection",
                     "model.hyper_connection_mixer"] {
            let offset = if overflow && base.ends_with("mlp_hyper_connection") { 4. } else { 0. };
            s.floats(&format!("{base}.hc_norm.weight"), &[8], &[offset;8]);
            s.floats(&format!("{base}.input_mix_weight_down.weight"), &[2,8],
                &[0.03,-0.01, 0.02,0.01, -0.02,0.03, 0.01,0.02,
                  -0.01,0.02, 0.03,-0.01, 0.01,0.02, 0.02,0.01]);
            s.floats(&format!("{base}.input_mix_weight_up.weight"), &[8,2],
                &[0.04,-0.02, 0.01,0.03, 0.02,0.01, -0.01,0.04,
                  0.03,0.02, 0.01,-0.02, -0.02,0.01, 0.02,0.03]);
            if base != "model.hyper_connection_mixer" {
                let weights: Vec<f32> = (0..32).map(|i| (i % 5) as f32 * 0.01 - 0.02).collect();
                s.floats(&format!("{base}.block_inject_weight.weight"), &[4,8], &weights);
            }
        }
        let layer = "model.layers.0";
        s.floats(&format!("{layer}.self_attn.q_proj.weight"), &[4,2], &[0.;8]);
        s.floats(&format!("{layer}.self_attn.k_proj.weight"), &[2,2], &[0.;4]);
        s.floats(&format!("{layer}.self_attn.v_proj.weight"), &[2,2], &[1.,0.,0.,1.]);
        let gain = if stop { 0. } else { 16. };
        s.floats(&format!("{layer}.self_attn.o_proj.weight"), &[2,2], &[gain,0.,0.,gain]);
        for name in ["q", "k"] {
            s.floats(&format!("{layer}.self_attn.{name}_norm.weight"), &[2], &[0.;2]);
        }
        for name in ["gate", "up"] {
            s.floats(&format!("{layer}.mlp.{name}_proj.weight"), &[2,2], &[0.25,0.,0.,0.25]);
        }
        s.floats(&format!("{layer}.mlp.down_proj.weight"), &[2,2], &[0.05,0.,0.,0.05]);
        if routed {
            // Positive embeddings select plane zero. Token 3 is finite, but its
            // negative embedding selects the bad down projection AFTER attention.
            let base = format!("{layer}.mlp");
            s.floats(&format!("{base}.gate.weight"), &[2,2], &[1.,1.,-1.,-1.]);
            let shared = if overflow { [0., f32::MAX] } else { [0.;2] };
            s.floats(&format!("{base}.shared_expert_gate.weight"), &[1,2], &shared);
            for name in ["gate", "up", "down"] {
                let mut weights = [0.1,0.,0.,0.1, 0.1,0.,0.,0.1];
                if name == "down" { weights[4] = f32::NAN; }
                s.floats(&format!("{base}.switch_mlp.{name}_proj.weight"), &[2,2,2], &weights);
                s.floats(&format!("{base}.shared_expert.{name}_proj.weight"), &[2,2], &[0.;4]);
            }
        }
        if ple {
            let base = format!("{layer}.ple");
            s.integers(&format!("{base}.ple_embedding.layer_multipliers"), &[1,3]);
            s.integers(&format!("{base}.ple_embedding.ngram_heads_vocab_sizes"), &[7]);
            s.integers(&format!("{base}.ple_embedding.ngram_heads_offsets"), &[0]);
            let table: Vec<f32> = (0..28).map(|i| ((i * 3 + 1) % 11) as f32 * 0.02 - 0.1).collect();
            s.floats(&format!("{base}.ple_embedding.ngram_embedding.shards.0.weight"), &[7,4], &table);
            s.floats(&format!("{base}.key_proj.weight"), &[8,4], &[0.1;32]);
            s.floats(&format!("{base}.value_proj.weight"), &[2,4], &[0.02,-0.01,0.01,0.02, -0.01,0.02,0.02,0.01]);
            for name in ["key", "query", "conv"] {
                s.floats(&format!("{base}.norm_{name}.weight"), &[8], &[0.;8]);
            }
            s.floats(&format!("{base}.conv1d.weight"), &[8,2,1], &[0.005,0.01].repeat(8));
        }
        fs::write(fixture.0.join("model.safetensors"), s.bytes()).unwrap();
        fixture
    }

    fn open(&self) -> Checkpoint {
        // SAFETY: this fixture owns its shard and never modifies it while mapped.
        unsafe { Checkpoint::open(&self.0) }.unwrap()
    }
}

impl Drop for Fixture {
    fn drop(&mut self) { fs::remove_dir_all(&self.0).unwrap(); }
}

// Match prefill's single vocabulary projection without using its batched trunk.
fn serial_prompt(decoder: &mut inferrax::Decoder<'_>, prompt: &[u32]) -> Vec<f32> {
    let (&last, prefix) = prompt.split_last().unwrap();
    for token in prefix { decoder.advance(std::slice::from_ref(token)).unwrap(); }
    decoder.step(last).unwrap()
}

fn reference(c: &Checkpoint, prompt: &[u32], count: usize) -> Vec<u32> {
    let mut decoder = c.decoder().unwrap();
    let mut logits = serial_prompt(&mut decoder, prompt);
    let mut result = Vec::new();
    for i in 0..count {
        let token = greedy_token(&logits).unwrap();
        result.push(token);
        // No extra final step: compare the waits for exactly the scheduler's work.
        if i + 1 < count { logits = decoder.step(token).unwrap(); }
    }
    result
}

#[test]
fn qwen4_single_prompt_batches_across_tiles_with_exact_continuation() {
    let prompt = [0,1,1,0,0,1,0,1, 1,0,0,1,1,0,1,0, 0];
    for (ple, routed) in [(false, false), (true, false), (true, true)] {
        let fixture = Fixture::build(ple, routed);
        let c = fixture.open();
        let mut scalar = c.decoder().unwrap();
        let mut expected = Vec::new();
        for token in prompt { expected = scalar.step(token).unwrap(); }

        let before = c.metal_waits();
        assert_eq!(serial_prompt(&mut c.decoder().unwrap(), &prompt), expected);
        let serial_waits = c.metal_waits() - before;

        let mut batched = c.decoder().unwrap();
        let before = c.metal_waits();
        let dispatches = c.batched_dispatches();
        assert_eq!(batched.prefill(&prompt).unwrap(), expected);
        let waits = c.metal_waits() - before;
        let batches = c.batched_dispatches() - dispatches;
        assert!(batches >= 2, "single prompt needs shared trunk projections, got {batches}");
        assert!(waits > 0 && waits < serial_waits, "prefill waits {waits}, serial {serial_waits}");

        let mut chunked = c.decoder().unwrap();
        chunked.advance(&prompt[..10]).unwrap();
        assert_eq!(chunked.prefill(&prompt[10..]).unwrap(), expected);
        for token in [1,0,1] {
            let next = scalar.step(token).unwrap();
            assert_eq!(batched.step(token).unwrap(), next);
            assert_eq!(chunked.step(token).unwrap(), next);
        }
    }
}

#[test]
fn qwen4_cached_routes_group_layers_and_recover_on_miss() {
    for recurrent in [false, true] { check_cached_routes(recurrent); }
}

#[test]
fn qwen4_packed_mixer_matches_longer_grid_and_rejects_raw_overflow() {
    for kind in [PackedPlanes::Mixer, PackedPlanes::MixerOverflow] {
        let f = Fixture::packed_depth(true, kind, 2);
        let mut c = f.open();
        c.set_shared_cache_bytes(16 << 20);
        c.set_expert_cache_bytes(2 << 20).unwrap();
        let tokens = [0, 1, 0, 0, 1, 0, 1, 1];
        if matches!(kind, PackedPlanes::MixerOverflow) {
            for n in [1, 2, 8] {
                let err = c.decoder().unwrap().prefill(&tokens[..n]).unwrap_err();
                assert!(err.contains("non-finite") && err.contains("mixer"), "{err}");
            }
            continue;
        }
        let expected = c.decoder().unwrap().prefill(&tokens).unwrap();
        let reads = c.expert_stats().unwrap().bytes_read;
        for n in [1, 2, 4, 8] {
            let mut d = c.decoder().unwrap();
            let mut got = Vec::new();
            for span in tokens.chunks(n) { got = d.prefill(span).unwrap(); }
            assert_eq!(got, expected, "mixer tile {n}");
            assert_eq!(c.expert_stats().unwrap().bytes_read, reads);
        }
    }
}

#[test]
fn qwen4_batch_cli_opts_into_verified_generation_for_user_prompts() {
    let f = Fixture::new(true);
    fs::write(f.0.join("tokenizer.json"), json!({
        "version":"1.0", "model":{"type":"WordLevel","vocab":{"A":0,"B":1},"unk_token":"A"},
        "pre_tokenizer":{"type":"Whitespace"}
    }).to_string()).unwrap();
    let run = |cmd, options: &[&str]| std::process::Command::new(env!("CARGO_BIN_EXE_inferrax"))
        .arg(cmd).arg(&f.0).args(["5", "2", "16", "A A A", "B B B"]).args(options).output().unwrap();
    let bench = |options: &[&str]| {
        let out = run("bench-batch", options);
        assert!(out.status.success(), "{out:?}");
        serde_json::from_slice::<Value>(&out.stdout).unwrap()
    };
    let ordinary = bench(&[]);
    let options = ["--shared-cache-mib", "1", "--lookahead", "3", "--expert-cache-mib", "1"];
    let fast = bench(&options);
    assert_eq!(fast["requests"], ordinary["requests"]);
    assert_eq!(fast["drafts"], json!({"verified":6,"accepted":6,"replayed":0}));
    assert!(ordinary.get("drafts").is_none());
    let out = run("batch", &options);
    assert!(out.status.success(), "{out:?}");
    let rows: Vec<Value> = String::from_utf8(out.stdout).unwrap().lines()
        .map(|s| serde_json::from_str(s).unwrap()).collect();
    assert_eq!(json!(rows), ordinary["requests"]);
    for opts in [&["--lookahead", "16"][..], &["--lookahead", "-1"], &["--lookahead", "0", "--lookahead", "3"]] {
        assert!(!run("batch", opts).status.success());
    }
}

#[test]
fn qwen4_verified_scheduler_clips_windows_and_preserves_each_history() {
    let fixture = Fixture::new(true);
    let c = fixture.open();
    assert!(Scheduler::with_lookahead(&c, 2, 16, 16).is_err());
    let prompts = [vec![0; 6], vec![1; 6], vec![1,1,1,1,1,1,0,1,0,1,0]];
    let refs: Vec<_> = prompts.iter().map(|p| reference(&c, p, 10)).collect();
    assert_eq!(refs[2][..2], [1,1], "alternating suffix must provoke rejection");
    for budget in [1, 3, 5, 7, 16] {
        let mut s = Scheduler::with_lookahead(&c, 2, budget, 7).unwrap();
        for (i, p) in prompts.iter().enumerate() {
            s.submit(&i.to_string(), p.clone(), 10).unwrap();
        }
        let mut events = Vec::new();
        let mut multi = false;
        for _ in 0..100 {
            if s.is_empty() { break; }
            let tick = s.tick().unwrap();
            assert!(tick.len() <= budget);
            multi |= tick.iter().filter(|e| e.id == "0").count() > 1;
            events.extend(tick);
        }
        for (i, expected) in refs.iter().enumerate() {
            assert_sequence(&events, &i.to_string(), expected);
        }
        assert_eq!(multi, budget > 1);
        let stats = s.draft_stats();
        if budget > 1 {
            assert!(stats.verified > stats.accepted && stats.accepted > 0, "{budget}: {stats:?}");
            assert_eq!(stats.replayed, 0, "a mismatch should repair state without another trunk pass");
        } else { assert_eq!(stats.verified, 0); }
    }
}

// Outputs of two concurrent requests, plus how many drafts were verified and accepted.
fn controlled(c: &Checkpoint, lookahead: usize, prompts: &[Vec<u32>], controls: &GenerationControls)
    -> (Vec<Vec<u32>>, usize, usize)
{
    let mut s = Scheduler::with_lookahead(c, 2, 16, lookahead).unwrap();
    for (i, p) in prompts.iter().enumerate() {
        s.submit_with_controls(&i.to_string(), p.clone(), 12, &[], None, controls.clone()).unwrap();
    }
    let events = drain(&mut s);
    assert!(events.iter().all(|e| e.error.is_none()), "{events:?}");
    let out = (0..prompts.len()).map(|i| events.iter().filter(|e| e.id == i.to_string())
        .filter_map(|e| e.token).collect()).collect();
    (out, s.draft_stats().verified, s.draft_stats().accepted)
}

#[test]
fn qwen4_drafting_does_not_change_sampled_output() {
    let fixture = Fixture::with_bad_token(true, false, 0.5);
    let c = fixture.open();
    let prompts = [vec![0; 6], vec![1,1,1,1,1,1,0,1,0,1,0]];
    // One candidate left: sampling must reproduce the greedy reference.
    let top1 = SamplingParams { temperature: 1.0, top_k: 1, ..SamplingParams::GREEDY };
    let (out, _, accepted) = controlled(&c, 7, &prompts, &GenerationControls { sampling: top1, ..Default::default() });
    for (p, got) in prompts.iter().zip(&out) { assert_eq!(*got, reference(&c, p, 12)); }
    assert!(accepted > 0);

    let (mut verified, mut accepted, mut distinct) = (0, 0, std::collections::BTreeSet::new());
    for seed in 0..12 {
        let sampling = SamplingParams { temperature: 1.0, top_p: 0.98, seed: Some(seed), ..SamplingParams::GREEDY };
        let controls = GenerationControls { sampling, ..Default::default() };
        let (plain, none, _) = controlled(&c, 0, &prompts, &controls);
        let (drafted, v, a) = controlled(&c, 7, &prompts, &controls);
        assert_eq!(none, 0);
        assert_eq!(plain, drafted, "seed {seed}");
        verified += v;
        accepted += a;
        distinct.insert(plain);
    }
    assert!(distinct.len() > 1, "sampling must vary with the seed");
    assert!(verified > accepted && accepted > 0, "both outcomes must occur: {accepted}/{verified}");
}

#[test]
fn qwen4_fused_top_k_shares_a_wait_with_greedy_and_respects_tool_names() {
    let f = Fixture::packed_depth(true, PackedPlanes::Distinct, 2);
    let mut c = f.open();
    c.set_shared_cache_bytes(4 << 20);
    c.set_expert_cache_bytes(2 << 20).unwrap();
    c.decoder().unwrap().advance(&[0, 1, 0, 1]).unwrap();
    let sampling = SamplingParams { temperature: 100., top_k: 3, seed: Some(37), ..SamplingParams::GREEDY };
    let controls = GenerationControls { sampling, ..Default::default() };
    let (plain, _, _) = controlled(&c, 0, &[vec![0; 5]], &controls);
    let markers = ToolCallMarkers { open: 0, close: None, think_open: None, think_close: None };
    let grammar = ToolNameGrammar::build(markers, &["n".into()], |s| (s == "n").then_some(1)).unwrap();
    let tool = GenerationControls {
        sampling: SamplingParams { top_k: 1, ..sampling },
        tool_names: Some(std::sync::Arc::new(grammar)),
        starts_in_reasoning: false,
    };
    let mut s = Scheduler::new(&c, 3, 16).unwrap();
    s.submit("greedy", vec![0; 5], 12).unwrap();
    s.submit_with_controls("sample", vec![0; 5], 12, &[], None, controls).unwrap();
    s.submit_with_controls("tool", vec![0; 5], 2, &[], None, tool).unwrap();
    let before = c.metal_waits();
    let mut events = s.tick().unwrap();
    assert_eq!(c.metal_waits() - before, 1, "all three reductions must fuse");
    let before = c.metal_waits();
    events.extend(s.tick().unwrap());
    assert_eq!(c.metal_waits() - before, 2, "only the grammar row needs a full projection");
    events.extend(drain(&mut s));
    assert_sequence(&events, "greedy", &[0; 12]);
    assert_sequence(&events, "sample", &plain[0]);
    assert_sequence(&events, "tool", &[0, 1]);
}

#[test]
fn qwen4_fused_top_k_rejects_only_the_nonfinite_row() {
    let f = Fixture::packed_depth(true, PackedPlanes::HeadOverflow, 2);
    let mut c = f.open();
    c.set_shared_cache_bytes(4 << 20);
    c.set_expert_cache_bytes(2 << 20).unwrap();
    c.decoder().unwrap().advance(&[0, 1, 3]).unwrap();
    let sampling = SamplingParams { temperature: 1., top_k: 1, seed: Some(3), ..SamplingParams::GREEDY };
    let mut s = Scheduler::new(&c, 3, 16).unwrap();
    for (id, prompt) in [("first", 3), ("overflow", 1), ("last", 3)] {
        s.submit_with_controls(id, vec![prompt], 1, &[], None, GenerationControls { sampling, ..Default::default() }).unwrap();
    }
    let before = c.metal_waits();
    let events = drain(&mut s);
    assert_eq!(c.metal_waits() - before, 1, "the bad row must not trigger a batch fallback");
    assert_sequence(&events, "first", &[0]);
    assert_sequence(&events, "last", &[0]);
    let bad = events.iter().find(|e| e.id == "overflow").unwrap();
    assert!(bad.finished && bad.token.is_none());
    assert!(bad.error.as_deref().is_some_and(|e| e.contains("non-finite logit")), "{bad:?}");
}

#[test]
fn qwen4_fused_top_k_drafting_matches_full_logits() {
    let f = Fixture::packed_depth(true, PackedPlanes::Distinct, 2);
    let mut c = f.open();
    c.set_shared_cache_bytes(4 << 20);
    c.set_expert_cache_bytes(2 << 20).unwrap();
    let prompts = [vec![0; 5], vec![1; 5]];
    let mut distinct = std::collections::BTreeSet::new();
    let mut verified = 0;
    for seed in 0..4 {
        let sampling = SamplingParams { temperature: 100., top_k: 4, top_p: 0.98, min_p: 0.02, seed: Some(seed) };
        let controls = GenerationControls { sampling, ..Default::default() };
        // Four entries are the entire fixture vocabulary. k=0 and k>32 use
        // full logits; the same seed and nucleus must draw the same tokens.
        let (plain, _, _) = controlled(&c, 0, &prompts, &controls);
        for top_k in [0, 33] {
            let full = GenerationControls { sampling: SamplingParams { top_k, ..sampling }, ..Default::default() };
            assert_eq!(controlled(&c, 0, &prompts, &full).0, plain, "seed={seed}, k={top_k}");
        }
        let (drafted, n, _) = controlled(&c, 3, &prompts, &controls);
        assert_eq!(drafted, plain, "seed={seed}");
        verified += n;
        distinct.insert(plain);
    }
    assert!(verified > 0 && distinct.len() > 1);

    // Confirm the sampled linear verify path really projects in the trunk CB.
    let mut s = Scheduler::with_lookahead(&c, 2, 16, 3).unwrap();
    let sampling = SamplingParams { temperature: 1., top_k: 1, seed: Some(1), ..SamplingParams::GREEDY };
    s.submit_with_controls("a", prompts[0].clone(), 10, &[], None, GenerationControls { sampling, ..Default::default() }).unwrap();
    s.submit("b", prompts[1].clone(), 10).unwrap();
    s.tick().unwrap();
    let before = c.metal_waits();
    assert_eq!(s.tick().unwrap().len(), 8);
    assert_eq!(c.metal_waits() - before, 1, "no standalone projection in mixed verify");
    assert!(s.draft_stats().accepted > 0);
}

#[test]
fn qwen4_drafting_cannot_bypass_the_tool_name_restriction() {
    let fixture = Fixture::with_bad_token(true, false, 0.5);
    let c = fixture.open();
    // Token 0 opens a call and only token 1 may follow. The model and the prompt
    // lookup drafts both want 0 again.
    let markers = ToolCallMarkers { open: 0, close: None, think_open: None, think_close: None };
    let grammar = ToolNameGrammar::build(markers, &["n".into()], |t| (t == "n").then_some(1)).unwrap();
    let grammar = std::sync::Arc::new(grammar);
    let prompts = [vec![0; 6], vec![1,1,1,1,1,1,0,1,0,1,0]];
    assert_eq!(reference(&c, &prompts[0], 2), [0, 0]);
    let hot = SamplingParams { temperature: 2.0, seed: Some(5), ..SamplingParams::GREEDY };
    for sampling in [SamplingParams::GREEDY, hot] {
        let controls = GenerationControls { sampling, tool_names: Some(grammar.clone()), starts_in_reasoning: false };
        let (plain, _, _) = controlled(&c, 0, &prompts, &controls);
        let (drafted, _, _) = controlled(&c, 7, &prompts, &controls);
        assert_eq!(plain, drafted);
        assert_eq!(plain[0].len(), 12);
        assert!(plain.iter().flatten().any(|&t| t == 0));
        for out in &plain {
            assert!(out.windows(2).all(|w| w[0] != 0 || w[1] == 1), "{out:?}");
        }
    }
}

#[test]
fn qwen4_verified_scheduler_stops_on_bonus_or_correction_not_proposed_eos() {
    let f = Fixture::tiny(false, false, 0., false, true);
    let c = f.open();
    for (prompt, window, verified, replayed) in [
        (vec![3,0,1,3,0,1,3], 3, 1, 0), // [1, EOS, 0]: truncate before EOS
        (vec![3,0,1,0,3,0,1,0,3], 3, 2, 0), // [1, 0, EOS]: accept 1, correct 0 to EOS
        (vec![3,0,1,0,3,0,1,0,3], 1, 1, 0), // accept 1, emit bonus EOS
    ] {
        let mut s = Scheduler::with_lookahead(&c, 2, 16, window).unwrap();
        s.submit("stop", prompt, 7).unwrap();
        s.submit("peer", vec![2], 7).unwrap();
        let mut events = s.tick().unwrap();
        events.extend(s.tick().unwrap());
        assert_sequence(&events, "stop", &[0, 1, 3]);
        assert_eq!(s.draft_stats().verified, verified);
        assert_eq!(s.draft_stats().accepted, 1);
        assert_eq!(s.draft_stats().replayed, replayed);
        events.extend(drain(&mut s));
        assert_sequence(&events, "stop", &[0, 1, 3]);
        assert_sequence(&events, "peer", &[2; 7]);
    }
}

#[test]
fn qwen4_verified_scheduler_stops_at_context_and_drops_cancelled_proposals() {
    let fixture = Fixture::new(true);
    let c = fixture.open();
    let mut s = Scheduler::with_lookahead(&c, 2, 32, 7).unwrap();
    s.submit("near", vec![0; 29], 14).unwrap();
    s.submit("reuse", vec![1; 3], 12).unwrap();
    let mut events = s.tick().unwrap();
    assert_eq!(events.len(), 2);
    s.cancel("reuse").unwrap();
    events.extend(s.tick().unwrap());
    assert_sequence(&events, "near", &[0; 4]);
    assert!(events.iter().any(|e| e.id == "reuse" && e.error.as_deref() == Some("cancelled")));
    assert_eq!(s.draft_stats().accepted, 2);
    s.submit("reuse", vec![0; 4], 5).unwrap();
    assert_sequence(&drain(&mut s), "reuse", &[0; 5]);
}

#[test]
fn qwen4_verified_delta_peers_do_not_wait_for_snapshot_copies() {
    let f = Fixture::packed_depth(true, PackedPlanes::Distinct, 2);
    let mut c = f.open();
    c.set_shared_cache_bytes(4 << 20);
    c.set_expert_cache_bytes(2 << 20).unwrap();
    let a = reference(&c, &[0; 5], 10);
    let b = reference(&c, &[1; 5], 10);
    assert_eq!(a, [0; 10]);
    assert_eq!(b, [1; 10]);
    let mut s = Scheduler::with_lookahead(&c, 2, 16, 3).unwrap();
    s.submit("a", vec![0; 5], 10).unwrap();
    s.submit("b", vec![1; 5], 10).unwrap();
    let mut events = s.tick().unwrap();
    for _ in 0..2 {
        let before = c.metal_waits();
        let tick = s.tick().unwrap();
        assert_eq!(tick.len(), 8);
        assert_eq!(c.metal_waits() - before, 1, "fused trunk, final mixer and head");
        events.extend(tick);
    }
    events.extend(drain(&mut s));
    assert_sequence(&events, "a", &a);
    assert_sequence(&events, "b", &b);
}

#[test]
fn qwen4_repair_prefix_uses_no_second_trunk_even_at_position_zero() {
    for recurrent in [false, true] {
        let fixture = Fixture::packed_depth(recurrent, PackedPlanes::Distinct, 2);
        let mut c = fixture.open();
        c.set_shared_cache_bytes(4 << 20);
        c.set_expert_cache_bytes(2 << 20).unwrap();
        c.decoder().unwrap().advance(&[0, 1, 0, 1]).unwrap();
        let mut d = c.decoder().unwrap();
        let mut serial = c.decoder().unwrap();
        for (len, keep) in [(16, 3), (6, 1), (12, 4), (5, 5), (4, 3)] {
            let input = u32::from(keep % 2 == 0);
            let mut ids = Vec::new();
            let mut next = input;
            for _ in 0..keep {
                next = serial.greedy(&[next]).unwrap();
                ids.push(next);
            }
            let mut drafts = ids[..keep - 1].to_vec();
            drafts.resize(len - 1, u32::from(next == 0));
            let before = c.metal_waits();
            assert_eq!(d.verify_greedy(input, &drafts).unwrap(), ids);
            let waits = c.metal_waits() - before;
            assert_eq!(waits, 1, "len={len} keep={keep}");
            assert_eq!(d.step(next).unwrap(), serial.step(next).unwrap());
        }
    }
}

#[test]
fn qwen4_full_verification_span_preserves_accepted_and_rejected_histories() {
    for recurrent in [false, true] {
        let f = Fixture::packed_depth(recurrent, PackedPlanes::Distinct, 2);
        let mut c = f.open();
        c.set_shared_cache_bytes(4 << 20);
        c.set_expert_cache_bytes(2 << 20).unwrap();
        for (len, accepted) in [(9, 8), (11, 10), (13, 9), (16, 0), (16, 14), (16, 15)] {
            let mut serial = c.decoder().unwrap();
            let mut test = c.decoder().unwrap();
            let prefix = [0, 1, 0, 1, 0];
            let input = serial.greedy(&prefix).unwrap();
            assert_eq!(test.greedy(&prefix).unwrap(), input);
            let mut expected = Vec::new();
            let mut next = input;
            for _ in 0..=accepted {
                next = serial.greedy(&[next]).unwrap();
                expected.push(next);
            }
            let mut drafts = expected[..accepted].to_vec();
            drafts.resize(len - 1, u32::from(next == 0));
            assert_eq!(test.verify_greedy(input, &drafts).unwrap(), expected);
            assert_eq!(test.step(next).unwrap(), serial.step(next).unwrap());
        }
        let mut s = Scheduler::with_lookahead(&c, 1, 16, 15).unwrap();
        s.submit("long", vec![1; 4], 17).unwrap();
        let mut events = s.tick().unwrap();
        assert_eq!(events.len(), 1);
        events.extend(s.tick().unwrap());
        assert_sequence(&events, "long", &[1; 17]);
        assert_eq!(s.draft_stats().accepted, 15);
    }
}

#[test]
fn qwen4_verify_rejects_at_every_offset_and_restores_exact_history() {
    for fixture in [Fixture::new(true), Fixture::packed_depth(true, PackedPlanes::Distinct, 2)] {
        let mut c = fixture.open();
        c.set_shared_cache_bytes(4 << 20);
        c.set_expert_cache_bytes(2 << 20).unwrap();
        for matched in 0..=7 {
            let prefix = [0, 1, 0, 1, 0, 1, 0, 0, 1, 0, 1, 1, 0, 0, 1];
            let mut reference = c.decoder().unwrap();
            let mut verified = c.decoder().unwrap();
            let input = reference.greedy(&prefix).unwrap();
            assert_eq!(verified.greedy(&prefix).unwrap(), input);
            let mut next = input;
            let mut expected = Vec::new();
            for _ in 0..=matched {
                next = reference.greedy(&[next]).unwrap();
                expected.push(next);
            }
            let mut draft = expected[..matched].to_vec();
            if matched < 7 {
                draft.push(u32::from(next == 0));
                draft.resize(7, 0);
            }
            assert_eq!(verified.verify_greedy(input, &draft).unwrap(), expected);
            for id in [next, 1, 0, 1] {
                assert_eq!(verified.step(id).unwrap(), reference.step(id).unwrap(), "accepted {matched} then {id}");
            }
        }
    }
}

#[test]
fn qwen4_verify_does_not_publish_a_failed_suffix_or_overrun_context() {
    let fixture = Fixture::new(true);
    let c = fixture.open();
    let mut verified = c.decoder().unwrap();
    let mut reference = c.decoder().unwrap();
    let x = reference.greedy(&[0; 16]).unwrap();
    assert_eq!(verified.greedy(&[0; 16]).unwrap(), x);
    assert!(verified.verify_greedy(x, &[4]).is_err());
    assert!(verified.verify_greedy(x, &[0; 16]).is_err());
    // Token 2's invalid embedding belongs to an uncommitted draft only.
    for _ in 0..2 {
        let next = reference.greedy(&[x]).unwrap();
        assert_eq!(verified.verify_greedy(x, &[2, 0]).unwrap(), [next]);
    }
    assert_eq!(verified.prefill(&[0; 13]).unwrap(), reference.prefill(&[0; 13]).unwrap());
    assert!(verified.verify_greedy(1, &[0]).is_err());
    assert_eq!(verified.step(1).unwrap(), reference.step(1).unwrap());
    assert!(verified.verify_greedy(0, &[]).is_err());
}

#[test]
fn qwen4_greedy_matches_logits_and_preserves_continuation_across_cache_modes() {
    let f = Fixture::packed_depth(true, PackedPlanes::Distinct, 2);
    let mut c = f.open();
    for shared in [0, 4 << 20] {
        c.set_shared_cache_bytes(shared);
        c.set_expert_cache_bytes(2 << 20).unwrap();
        let mut reference = c.decoder().unwrap();
        let mut sampled = c.decoder().unwrap();
        for input in [&[0, 1, 0, 1][..], &[0], &[1], &[0, 1]] {
            let expected = inferrax::greedy_token(&reference.prefill(input).unwrap()).unwrap();
            assert_eq!(sampled.greedy(input).unwrap(), expected);
        }
        assert_eq!(sampled.step(0).unwrap(), reference.step(0).unwrap());
    }
}

#[test]
fn qwen4_resident_distinct_expert_planes_match_cold_tiles_and_singletons() {
    let f = Fixture::packed_depth(false, PackedPlanes::Distinct, 2);
    let mut c = f.open();
    c.set_shared_cache_bytes(4 << 20);
    let plane_bytes = 256 * 512 * 9 / 16;
    // Both signs in the final slot: [shared, 0, 2] vs [shared, 1, 2].
    for tokens in [&[0][..], &[1], &[0, 1, 1], &[1, 0, 0, 1, 0, 1, 1, 0]] {
        // Reset the expert table so every reference takes the miss path.
        c.set_expert_cache_bytes(2 << 20).unwrap();
        let cold = c.decoder().unwrap().prefill(tokens).unwrap();
        let reads = c.expert_stats().unwrap().bytes_read;
        let selected = if tokens.len() == 1 { 2 } else { 3 };
        assert_eq!(reads, 2 * selected * 3 * plane_bytes, "tokens={tokens:?}");

        let before = c.metal_waits();
        let warm = c.decoder().unwrap().prefill(tokens).unwrap();
        assert_eq!(c.metal_waits() - before, 2, "fused resident trunk/final mixer and head");
        assert_eq!(warm, cold, "resident tile changed logits: {tokens:?}");
        assert_eq!(serial_prompt(&mut c.decoder().unwrap(), tokens), cold, "singletons: {tokens:?}");
        assert_eq!(c.expert_stats().unwrap().bytes_read, reads, "tokens={tokens:?}");
    }
}

#[test]
fn qwen4_resident_moe_q8_g64_matches_unfused_logits_and_tree() {
    let fixture = Fixture::packed_depth(true, PackedPlanes::DistinctQ8, 2);
    let mut unfused = fixture.open();
    unfused.set_shared_cache_bytes(4 << 20);
    unfused.set_kv_fp16(true);
    // No expert table on the oracle, so it cannot call resident MoE.
    let mut fused = fixture.open();
    fused.set_shared_cache_bytes(4 << 20);
    fused.set_expert_cache_bytes(4 << 20).unwrap();
    fused.set_kv_fp16(true);
    let tokens = [0, 1, 1, 0, 1, 1, 1, 0];
    fused.decoder().unwrap().advance(&tokens).unwrap();
    let reads = fused.expert_stats().unwrap().bytes_read;
    // Two layers, three selected experts, three projections, 64 codes + 2 BF16 per group.
    assert_eq!(reads, 2 * 3 * 3 * 256 * 512 * 68 / 64);
    let close = |got: &[f32], want: &[f32]| {
        assert_eq!(got.len(), want.len());
        for (a, b) in got.iter().zip(want) {
            assert!((a - b).abs() <= 2e-5 * (1. + b.abs()), "q8 logits: {got:?} vs {want:?}");
        }
    };
    let mut oracle = unfused.decoder().unwrap();
    for i in 0..tokens.len() {
        let want = oracle.step(tokens[i]).unwrap();
        let mut decoder = fused.decoder().unwrap();
        let before = fused.metal_waits();
        let got = decoder.prefill(&tokens[..=i]).unwrap();
        assert_eq!(fused.metal_waits() - before, 2, "q8 span {} fell back", i + 1);
        close(&got, &want);
    }

    // Seven draft nodes, including a sibling off the accepted path. Check the
    // accepted path, the bonus token and the next logits after state repair.
    let mut decoder = fused.decoder().unwrap();
    let anchor = decoder.greedy(&tokens).unwrap();
    let mut next = anchor;
    let mut expected = Vec::new();
    for _ in 0..4 {
        next = greedy_token(&oracle.step(next).unwrap()).unwrap();
        expected.push(next);
    }
    let wrong = |token: u32| (token + 1) % 2;
    let tree = [anchor, wrong(expected[0]), expected[0], 0, 1,
                wrong(expected[1]), expected[1], expected[2]];
    let emitted = decoder.verify_tree_greedy(&tree, &[-1, 0, 0, 1, 1, 2, 2, 6]).unwrap();
    assert_eq!(emitted, expected);
    close(&decoder.step(next).unwrap(), &oracle.step(next).unwrap());
    assert_eq!(fused.expert_stats().unwrap().bytes_read, reads);
}

#[test]
fn qwen4_repeated_experts_keep_nonadjacent_rows_and_odd_tails_in_order() {
    let f = Fixture::packed_depth(true, PackedPlanes::Distinct, 2);
    let mut c = f.open();
    c.set_shared_cache_bytes(4 << 20);
    c.set_expert_cache_bytes(2 << 20).unwrap();
    // Both signs use shared and expert 2, but only slots 0, 3 and 7
    // select expert 0. Changing the span also changes the final unpaired row.
    let tokens = [0, 1, 1, 0, 1, 1, 1, 0];
    let mut reference = c.decoder().unwrap();
    let expected: Vec<_> = tokens.iter().map(|&id| reference.step(id).unwrap()).collect();
    let reads = c.expert_stats().unwrap().bytes_read;
    for n in 2..=tokens.len() {
        let mut d = c.decoder().unwrap();
        let before = c.metal_waits();
        assert_eq!(d.prefill(&tokens[..n]).unwrap(), expected[n - 1], "span {n}");
        assert_eq!(c.metal_waits() - before, 2, "span {n} did not stay resident");
        for i in n..tokens.len() {
            assert_eq!(d.step(tokens[i]).unwrap(), expected[i], "continuation {i} after {n}");
        }
        assert_eq!(c.expert_stats().unwrap().bytes_read, reads);
    }
}

#[test]
fn qwen4_resident_down_only_overflow_rejects_the_warm_tile_without_rereading() {
    let f = Fixture::packed_depth(false, PackedPlanes::DownOverflow, 2);
    let mut c = f.open();
    c.set_shared_cache_bytes(4 << 20);
    c.set_expert_cache_bytes(2 << 20).unwrap();
    let healthy = c.decoder().unwrap().step(1).unwrap();
    let cold = c.decoder().unwrap().step(0).unwrap_err();
    assert!(cold.contains("non-finite"), "{cold}");
    let reads = c.expert_stats().unwrap().bytes_read;

    // Only the second row routes to expert 0. Its failed down projection must
    // invalidate this history, but not the cache or an independent decoder.
    let mut d = c.decoder().unwrap();
    let err = d.prefill(&[1, 0]).unwrap_err();
    assert!(err.contains("non-finite resident expert"), "{err}");
    assert!(d.step(1).unwrap_err().contains("invalid after failed step"));
    assert_eq!(c.decoder().unwrap().step(1).unwrap(), healthy);
    assert_eq!(c.expert_stats().unwrap().bytes_read, reads);
}

#[test]
fn qwen4_prompt_attention_runs_as_causal_grids_and_matches_serial_continuation() {
    for recurrent in [false, true] {
        let f = Fixture::packed(recurrent, false);
        let mut c = f.open();
        c.set_shared_cache_bytes(4 << 20);
        c.set_expert_cache_bytes(1 << 20).unwrap();
        let mut serial = c.decoder().unwrap();
        let mut tiled = c.decoder().unwrap();
        for tokens in [&[0, 1, 0, 0, 1, 1, 0, 1][..], &[1, 1, 0], &[1, 0, 1, 0, 0, 1, 0, 1], &[0]] {
            let expected = serial_prompt(&mut serial, tokens);
            let before = c.metal_waits();
            assert_eq!(tiled.prefill(tokens).unwrap(), expected, "recurrent={recurrent} tokens={tokens:?}");
            assert_eq!(c.metal_waits() - before, 2, "fused causal tile/final mixer and head");
        }
    }
}

#[test]
fn qwen4_deep_prompt_reuses_layer_scratch_without_replaying_state() {
    let f = Fixture::packed_depth(true, PackedPlanes::Distinct, 18);
    let mut c = f.open();
    c.set_shared_cache_bytes(16 << 20);
    c.set_expert_cache_bytes(16 << 20).unwrap();
    let mut serial = c.decoder().unwrap();
    let mut tiled = c.decoder().unwrap();
    for tokens in [&[0, 1, 0, 1, 0, 1, 0, 0][..], &[1, 0, 1, 1, 0, 1, 0, 1], &[0]] {
        let expected = serial_prompt(&mut serial, tokens);
        let before = c.metal_waits();
        let reads = c.expert_stats().unwrap().bytes_read;
        assert_eq!(tiled.prefill(tokens).unwrap(), expected);
        assert_eq!(c.expert_stats().unwrap().bytes_read, reads);
        assert_eq!(c.metal_waits() - before, 2, "one deep prompt submission/final mixer and head");
    }
}

#[test]
fn qwen4_deep_warm_prefix_shares_a_wait_and_recovers_a_cold_suffix() {
    let f = Fixture::packed_depth(true, PackedPlanes::Standard, 12);
    let mut c = f.open();
    c.set_shared_cache_bytes(8 << 20);
    c.set_expert_cache_bytes(8 << 20).unwrap();
    let mut cold = c.decoder().unwrap();
    let mut warm = c.decoder().unwrap();
    for token in [0, 1, 0] {
        let expected = cold.step(token).unwrap();
        let before = c.metal_waits();
        assert_eq!(warm.step(token).unwrap(), expected);
        assert_eq!(c.metal_waits() - before, 2, "one resident wait/final mixer and head");
    }
}

#[test]
fn qwen4_resident_requests_share_projections_but_not_histories() {
    for recurrent in [false, true] {
        let f = Fixture::packed(recurrent, false);
        let mut c = f.open();
        c.set_shared_cache_bytes(4 << 20);
        c.set_expert_cache_bytes(1 << 20).unwrap();
        let a = reference(&c, &[0], 4);
        let b = reference(&c, &[1], 4);
        assert_ne!(a, b);
        let reads = c.expert_stats().unwrap().bytes_read;
        let mut s = Scheduler::new(&c, 2, 8).unwrap();
        s.submit("a", vec![0], 4).unwrap();
        s.submit("b", vec![1], 4).unwrap();
        let before = c.metal_waits();
        let batches = c.batched_dispatches();
        let events = drain(&mut s);
        assert_sequence(&events, "a", &a);
        assert_sequence(&events, "b", &b);
        assert_eq!(reads, c.expert_stats().unwrap().bytes_read);
        let waits = c.metal_waits() - before;
        assert!(waits <= 4 * 4, "expected one routed submission per tick, got {waits} total waits");
        assert!(c.batched_dispatches() - batches >= 4 * 2 * 12, "trunk projections not shared");
    }
}

#[test]
fn qwen4_full_peer_prompts_share_one_trunk_and_recover_cold_routes() {
    let a = [0, 1, 0, 1, 1, 0, 1, 0];
    let b = [1, 0, 1, 0, 0, 1, 0, 1];
    for recurrent in [false, true] {
        let f = Fixture::packed_depth(recurrent, PackedPlanes::Distinct, 2);
        let mut c = f.open();
        c.set_shared_cache_bytes(4 << 20);
        c.set_expert_cache_bytes(2 << 20).unwrap();
        let mut reference_model = f.open();
        reference_model.set_shared_cache_bytes(4 << 20);
        reference_model.set_expert_cache_bytes(2 << 20).unwrap();
        let expected = [reference(&reference_model, &a, 3), reference(&reference_model, &b, 3)];
        for warm in [false, true] {
            let mut s = Scheduler::new(&c, 2, 16).unwrap();
            s.submit("a", a.to_vec(), 3).unwrap();
            s.submit("b", b.to_vec(), 3).unwrap();
            let before = c.metal_waits();
            let reads = c.expert_stats().unwrap().bytes_read;
            let mut events = s.tick().unwrap();
            if warm {
                assert_eq!(c.expert_stats().unwrap().bytes_read, reads);
                assert_eq!(c.metal_waits() - before, 1, "shared fused trunk, final mixer and head");
            }
            events.extend(drain(&mut s));
            assert_sequence(&events, "a", &expected[0]);
            assert_sequence(&events, "b", &expected[1]);
        }
    }
}

#[test]
fn qwen4_raw_attention_gate_overflow_isolated_in_peer_spans() {
    // Both sigmoid gates could hide infinity. Only the last token of the
    // bad history should trip a bit, including bit 15 in the second span.
    for recurrent in [false, true] {
        let f = Fixture::packed_depth(recurrent, PackedPlanes::AttentionOverflow, 2);
        let mut c = f.open();
        c.set_shared_cache_bytes(4 << 20);
        c.set_expert_cache_bytes(1 << 20).unwrap();
        let healthy = reference(&c, &[3; 8], 1);
        for order in [[0, 3], [3, 0]] {
            let mut s = Scheduler::new(&c, 2, 16).unwrap();
            for token in order {
                let mut prompt = vec![3; 8];
                prompt[7] = token;
                s.submit(&token.to_string(), prompt, 1).unwrap();
            }
            let events = drain(&mut s);
            assert_sequence(&events, "3", &healthy);
            let bad: Vec<_> = events.iter().filter(|e| e.id == "0").collect();
            assert_eq!(bad.len(), 1);
            assert!(bad[0].error.as_deref().is_some_and(|e| e.contains("non-finite attention")), "{bad:?}");
        }
    }
}

#[test]
fn qwen4_resident_overflow_does_not_abort_a_healthy_peer() {
    let f = Fixture::packed(true, true);
    let mut c = f.open();
    c.set_shared_cache_bytes(4 << 20);
    c.set_expert_cache_bytes(1 << 20).unwrap();
    let healthy = reference(&c, &[1], 4);
    assert!(c.decoder().unwrap().step(0).is_err());
    for order in [[0, 1], [1, 0]] {
        let mut s = Scheduler::new(&c, 2, 8).unwrap();
        for token in order { s.submit(&token.to_string(), vec![token], 4).unwrap(); }
        let events = drain(&mut s);
        assert_sequence(&events, "1", &healthy);
        let bad: Vec<_> = events.iter().filter(|e| e.id == "0").collect();
        assert_eq!(bad.len(), 1);
        assert!(bad[0].error.as_deref().is_some_and(|e| e.contains("non-finite")), "{bad:?}");
    }
}

#[test]
fn qwen4_nonfinite_expert_is_fatal_on_cold_load_and_resident_reuse() {
    let f = Fixture::packed(true, true);
    let mut c = f.open();
    c.set_shared_cache_bytes(4 << 20);
    c.set_expert_cache_bytes(1 << 20).unwrap();
    let mut reads = 0;
    for warm in [false, true] {
        let mut d = c.decoder().unwrap();
        let err = d.step(0).unwrap_err();
        assert!(err.contains("non-finite"), "{err}");
        assert!(d.step(0).unwrap_err().contains("invalid after failed step"));
        let current = c.expert_stats().unwrap().bytes_read;
        if warm {
            assert!(err.contains("resident expert"), "{err}");
            assert_eq!(current, reads);
        } else {
            assert!(current > 0);
            reads = current;
        }
    }
}

fn check_cached_routes(recurrent: bool) {
    let f = Fixture::packed(recurrent, false);
    let mut c = f.open();
    c.set_shared_cache_bytes(4 << 20);
    c.set_expert_cache_bytes(1 << 20).unwrap();
    let mut reference = f.open();
    reference.set_shared_cache_bytes(4 << 20);
    let mut baseline = reference.decoder().unwrap();
    let mut cold = c.decoder().unwrap();
    let mut warm = c.decoder().unwrap();
    let plane = 256 * 256 * 9 / 16;
    for (i, tokens) in [&[0][..], &[0,1,1,0,1,0,0,1], &[1], &[0,1,0]].into_iter().enumerate() {
        let expected = baseline.prefill(tokens).unwrap();
        let first = cold.prefill(tokens).unwrap();
        let reads = c.expert_stats().unwrap().bytes_read;
        assert_eq!(reads, 2 * 3 * plane * if i == 0 { 2 } else { 3 });
        let before = c.metal_waits();
        let hit = warm.prefill(tokens).unwrap();
        let waits = c.metal_waits() - before;
        for (a, b) in hit.iter().zip(&expected) {
            assert!((a - b).abs() <= 2e-5 * (1. + b.abs()), "{a} vs {b}");
        }
        assert_eq!(hit, first, "cache hit changed logits: recurrent={recurrent} tile={i} reference={expected:?}");
        assert_eq!(reads, c.expert_stats().unwrap().bytes_read);
        assert_eq!(waits, 2, "expected fused grouped layers/final mixer and head only");
    }
}

#[test]
fn qwen4_late_router_overflow_discards_the_whole_fallback_span() {
    // Width two uses the native attention chain but host expert selection.
    let f = Fixture::with_router(false, true, f32::NAN, true);
    let mut c = f.open();
    c.set_shared_cache_bytes(1 << 20);
    c.decoder().unwrap().step(0).unwrap();
    let mut d = c.decoder().unwrap();
    let error = d.prefill(&[0, 1]).unwrap_err();
    assert!(error.contains("non-finite"), "{error}");
    assert!(d.step(0).unwrap_err().contains("invalid after failed step"));
}

#[test]
fn qwen4_ple_projects_a_whole_prompt_once_per_layer() {
    let mut waits = [0; 2];
    for ple in [false, true] {
        let f = Fixture::new(ple);
        let c = f.open();
        let mut d = c.decoder().unwrap();
        let mut serial = c.decoder().unwrap();
        let prompt = [0, 1, 0, 0, 1, 1, 1, 0];
        let expected = serial_prompt(&mut serial, &prompt);
        let before = c.metal_waits();
        assert_eq!(d.prefill(&prompt).unwrap(), expected);
        waits[ple as usize] = c.metal_waits() - before;
        assert_eq!(d.step(1).unwrap(), serial.step(1).unwrap());
    }
    assert_eq!(waits[1] - waits[0], 2, "one shared key/value submission per PLE layer");
}

#[test]
fn qwen4_decoder_reuses_only_budgeted_auxiliaries_across_requests() {
    // GQA q/k norms: 16 bytes per layer. Delta: 48 bytes of convolution
    // taps and 16 of dt/log/norm. PLE: 64 bytes of taps per layer.
    for (f, full) in [(Fixture::packed(true, false), 80), (Fixture::new(true), 160)] {
        let mut c = f.open();
        for budget in [16, full, full + 1, 0] {
            c.set_shared_cache_bytes(budget);
            let retained = budget.min(full);
            assert_eq!(c.shared_cache_bytes(), 0);
            let mut a = c.decoder().unwrap();
            assert_eq!(c.shared_cache_bytes(), retained);
            let mut b = c.decoder().unwrap();
            assert_eq!(c.shared_cache_bytes(), retained);
            let y = a.prefill(&[0, 1, 0]).unwrap();
            a.advance(&[1, 1]).unwrap();
            assert_eq!(b.prefill(&[0, 1, 0]).unwrap(), y);
        }
    }
}

#[test]
fn qwen4_shared_norms_charge_decoded_bytes_once_and_reset() {
    // Fail during normalization, before a projection can claim cache space.
    let f = Fixture::with_bad_token(false, false, 1e20);
    let mut c = f.open();
    // Two pairs of q/k norms claim up to 32 bytes before the mixer.
    for (budget, retained) in [(31, 24), (32, 32), (63, 32), (64, 64), (0, 0)] {
        c.set_shared_cache_bytes(budget);
        assert_eq!(c.shared_cache_bytes(), 0);
        for _ in 0..2 {
            assert!(c.decoder().unwrap().step(2).unwrap_err().contains("non-finite"));
            assert_eq!(c.shared_cache_bytes(), retained);
        }
    }
}

#[test]
fn qwen4_mixer_rejects_overflow_before_it_can_be_normalized_to_zero() {
    let f = Fixture::with_bad_token(false, true, 1e20);
    for cache in [1 << 20, 0] {
        let mut c = f.open();
        c.set_shared_cache_bytes(cache);
        let mut d = c.decoder().unwrap();
        let err = d.prefill(&[0,2,1]).unwrap_err();
        assert!(err.contains("non-finite"), "{err}");
        assert!(d.step(0).unwrap_err().contains("invalid after failed step"));
        assert!(c.decoder().unwrap().step(1).is_ok());
    }
}

#[test]
fn qwen4_resident_route_chain_matches_reference_and_waits_only_for_routes_and_experts() {
    let f = Fixture::build(false, true);
    let reference = f.open();
    let mut baseline = reference.decoder().unwrap();
    let mut c = f.open();
    c.set_shared_cache_bytes(1 << 20);
    c.set_expert_cache_bytes(512).unwrap();
    let mut d = c.decoder().unwrap();
    let mut serial = c.decoder().unwrap();
    for tokens in [&[0,1,1,0,1,0,0,1][..], &[0], &[1,0,0], &[1]] {
        let expected = baseline.prefill(tokens).unwrap();
        let before = c.metal_waits();
        let got = d.prefill(tokens).unwrap();
        let waits = c.metal_waits() - before;
        assert_eq!(got.len(), expected.len());
        for (&a, b) in got.iter().zip(expected) {
            assert!((a - b).abs() < 1e-5, "{a} vs {b}");
        }
        assert!(waits <= 2 * 2 + tokens.len() as u64 + 1, "unfused layer: {waits} waits");
        assert_eq!(got, serial_prompt(&mut serial, tokens));
    }
    assert_eq!(c.expert_stats().unwrap().bytes_read, 2 * 3 * 2 * 2 * 4);
    // Not enough room for both mixers: stay with the ordinary attention path.
    let mut partial = f.open();
    partial.set_shared_cache_bytes(128);
    let prompt = [0,1,0,1];
    assert_eq!(partial.decoder().unwrap().prefill(&prompt).unwrap(),
               reference.decoder().unwrap().prefill(&prompt).unwrap());
}

#[test]
fn qwen4_prompt_shares_both_mixers_without_replaying_attention() {
    let fixture = Fixture::new(false);
    let c = fixture.open();
    let prompt = [0,1,1,0,1,1,1,0];
    let expected = serial_prompt(&mut c.decoder().unwrap(), &prompt);
    let before = c.metal_waits();
    let mut d = c.decoder().unwrap();
    assert_eq!(d.prefill(&prompt).unwrap(), expected);
    // Two layers: one ordered attention span, two grouped mixers and one
    // dense MLP each. Allow the final mixer on every token and one head.
    let waits = c.metal_waits() - before;
    assert!(waits <= 2 * (1 + 2 + 1) + 8 + 1, "unshared attention: {waits} waits");
}

#[test]
fn qwen4_prefill_validates_before_mutation_and_poisons_on_runtime_failure() {
    let fixture = Fixture::new(true);
    let c = fixture.open();
    let mut decoder = c.decoder().unwrap();
    decoder.step(1).unwrap();
    let before = c.metal_waits();
    assert!(decoder.prefill(&[]).unwrap_err().contains("empty prompt"));
    assert!(decoder.prefill(&[0,0,0,0,0,0,0,0,4]).unwrap_err().contains("outside vocabulary"));
    assert!(decoder.prefill(&[0;32]).unwrap_err().contains("context limit"));
    assert_eq!(c.metal_waits(), before);
    assert_eq!(decoder.prefill(&[0,1]).unwrap(), serial_prompt(&mut c.decoder().unwrap(), &[1,0,1]));
    let error = decoder.advance(&[0,1,1,0,0,0,1,0,1,2,0]).unwrap_err();
    assert!(error.starts_with("position 12:"), "{error}");
    assert!(decoder.step(0).unwrap_err().contains("cache invalid"));
}

fn drain(s: &mut Scheduler<'_>) -> Vec<Event> {
    let mut events = Vec::new();
    for _ in 0..100 {
        if s.is_empty() { return events; }
        events.extend(s.tick().unwrap());
    }
    panic!("Qwen4 scheduler failed to drain");
}

fn assert_sequence(events: &[Event], id: &str, expected: &[u32]) {
    let own: Vec<_> = events.iter().filter(|e| e.id == id).collect();
    assert!(own.iter().all(|e| e.error.is_none()), "{id}: {own:?}");
    assert_eq!(own.iter().filter_map(|e| e.token).collect::<Vec<_>>(), expected, "{id}");
    assert_eq!(own.iter().filter(|e| e.finished).count(), 1, "{id}: {own:?}");
    assert!(own.last().unwrap().finished, "{id}: {own:?}");
}

fn layer_batching(ple: bool) {
    let fixture = Fixture::new(ple);
    let c = fixture.open();
    let prompts = [vec![0,0,0,1], vec![1]];
    let before = c.metal_waits();
    let expected: Vec<_> = prompts.iter().map(|p| reference(&c, p, 4)).collect();
    let scalar_waits = c.metal_waits() - before;
    assert_ne!(expected[0], expected[1], "fixture must expose per-sequence attention history");
    assert_eq!(expected[0][0], 0);
    assert_eq!(expected[1][0], 1);
    let mut s = Scheduler::new(&c, 2, 8).unwrap();
    for (i, prompt) in prompts.iter().enumerate() {
        s.submit(&i.to_string(), prompt.clone(), 4).unwrap();
    }
    let before_waits = c.metal_waits();
    let before_batches = c.batched_dispatches();
    let events = drain(&mut s);
    let waits = c.metal_waits() - before_waits;
    let batches = c.batched_dispatches() - before_batches;
    for (i, expected) in expected.iter().enumerate() {
        assert_sequence(&events, &i.to_string(), expected);
    }
    assert!(waits > 0 && scalar_waits > 0, "fixture must execute real Metal work");
    assert!(waits < scalar_waits, "batched waits {waits} must be fewer than scalar waits {scalar_waits}");
    // Both rows emit on four ticks: vocabulary projection alone produces four
    // batched dispatches. This must remain red for the old serial-trunk path.
    assert!(batches > 4,
        "Qwen4 trunk must batch beyond four vocabulary dispatches: batches={batches}, waits={waits}, scalar_waits={scalar_waits}, ple={ple}");
}

#[test]
fn qwen4_batches_layers_not_just_vocabulary_with_fewer_waits() {
    layer_batching(false);
}

#[test]
fn qwen4_ple_batches_layers_not_just_vocabulary_with_fewer_waits() {
    layer_batching(true);
}

#[test]
fn qwen4_unequal_prompt_chunks_preserve_kv_and_ple_histories() {
    let fixture = Fixture::new(true);
    let c = fixture.open();
    let prompts = [vec![0,0,0,1], vec![1], vec![1,0,1,1,0,1,0,1,1,0,1,0,0]];
    let expected: Vec<_> = prompts.iter().map(|p| reference(&c, p, 4)).collect();
    assert_ne!(expected[0], expected[1]);
    for budget in [1,2,3,8,18] {
        let mut s = Scheduler::new(&c, 3, budget).unwrap();
        for (i, prompt) in prompts.iter().enumerate() {
            s.submit(&i.to_string(), prompt.clone(), 4).unwrap();
        }
        let events = drain(&mut s);
        assert_eq!(events.len(), 12, "budget={budget}: {events:?}");
        for (i, expected) in expected.iter().enumerate() {
            assert_sequence(&events, &i.to_string(), expected);
        }
    }
}

#[test]
fn qwen4_cancel_partial_prompt_and_admit_late_row_without_reusing_state() {
    let fixture = Fixture::new(true);
    let c = fixture.open();
    let short = reference(&c, &[1], 3);
    let late = reference(&c, &[0,0,0,1], 3);
    let mut s = Scheduler::new(&c, 2, 2).unwrap();
    s.submit("cancel", vec![0,0,0,0,1], 3).unwrap();
    s.submit("short", vec![1], 3).unwrap();
    assert!(s.tick().unwrap().is_empty());
    s.submit("late", vec![0,0,0,1], 3).unwrap();
    assert!(s.tick().unwrap().is_empty());
    s.cancel("cancel").unwrap();
    let events = drain(&mut s);
    let cancelled: Vec<_> = events.iter().filter(|e| e.id == "cancel").collect();
    assert_eq!(cancelled.len(), 1);
    assert!(cancelled[0].finished && cancelled[0].token.is_none());
    assert_eq!(cancelled[0].error.as_deref(), Some("cancelled"));
    assert_sequence(&events, "short", &short);
    assert_sequence(&events, "late", &late);
    // Reusing the cancelled ID must allocate fresh KV, n-gram and conv history.
    s.submit("cancel", vec![1], 3).unwrap();
    assert_sequence(&drain(&mut s), "cancel", &short);
}

#[test]
fn qwen4_failed_expert_does_not_replay_attention_for_healthy_rows() {
    let fixture = Fixture::build(true, true);
    let mut c = fixture.open();
    c.set_shared_cache_bytes(1 << 20);
    let expected_a = reference(&c, &[0,0,0,1], 4);
    let expected_b = reference(&c, &[1], 4);
    assert_ne!(expected_a, expected_b);
    let mut s = Scheduler::new(&c, 3, 8).unwrap();
    s.submit("a", vec![0,0,0,1], 4).unwrap();
    s.submit("bad", vec![3], 4).unwrap();
    s.submit("b", vec![1], 4).unwrap();
    let before = c.batched_dispatches();
    let mut events = s.tick().unwrap();
    assert!(c.batched_dispatches() - before > 1, "must reach shared MLP projections");
    let bad = events.iter().find(|e| e.id == "bad").unwrap();
    assert!(bad.finished && bad.token.is_none());
    let error = bad.error.as_deref().unwrap();
    assert!(error.contains("switch_mlp.down_proj") && error.contains("expert 1")
        && error.contains("non-finite"), "{error}");
    events.extend(drain(&mut s));
    assert_sequence(&events, "a", &expected_a);
    assert_sequence(&events, "b", &expected_b);
}

#[test]
fn qwen4_nonfinite_row_isolated_at_every_batch_position() {
    let fixture = Fixture::new(true);
    let c = fixture.open();
    let prompts = [vec![0,0,0,1], vec![1]];
    let expected: Vec<_> = prompts.iter().map(|p| reference(&c, p, 3)).collect();
    for bad_index in 0..3 {
        let mut s = Scheduler::new(&c, 3, 8).unwrap();
        let mut healthy = 0;
        for i in 0..3 {
            let prompt = if i == bad_index { vec![0,2,1,0,0,0,0,0,1] } else {
                let prompt = prompts[healthy].clone();
                healthy += 1;
                prompt
            };
            s.submit(&i.to_string(), prompt, 3).unwrap();
        }
        let events = drain(&mut s);
        let bad_id = bad_index.to_string();
        let bad: Vec<_> = events.iter().filter(|e| e.id == bad_id).collect();
        assert_eq!(bad.len(), 1, "{events:?}");
        assert!(bad[0].finished && bad[0].token.is_none() && bad[0].error.is_some(), "{bad:?}");
        let mut healthy = 0;
        for i in 0..3 {
            if i != bad_index {
                assert_sequence(&events, &i.to_string(), &expected[healthy]);
                healthy += 1;
            }
        }
        s.submit(&bad_id, prompts[1].clone(), 3).unwrap();
        assert_sequence(&drain(&mut s), &bad_id, &expected[1]);
    }
}

#[test]
fn qwen4_resident_moe_oq4e_8bit_g128_and_unsloth_5bit_down_match_host_oracle() {
    #[derive(Clone, Copy)]
    enum Variant { Oq4eG128Shared, Unsloth5BitDown }

    for variant in [Variant::Oq4eG128Shared, Variant::Unsloth5BitDown] {
        let f = Fixture::build(false, true);
        let mut cfg: Value = serde_json::from_slice(&fs::read(f.0.join("config.json")).unwrap()).unwrap();
        let t = &mut cfg["text_config"];
        t["hidden_size"] = json!(256);
        t["num_experts"] = json!(4);
        t["num_experts_per_tok"] = json!(2);
        t["num_hidden_layers"] = json!(2);
        t["layer_types"] = json!(["indexed_attention", "linear_attention"]);
        t["linear_num_key_heads"] = json!(1);
        t["linear_num_value_heads"] = json!(1);
        t["linear_key_head_dim"] = json!(2);
        t["linear_value_head_dim"] = json!(2);
        t["linear_conv_kernel_dim"] = json!(2);

        let mut qcfg = serde_json::Map::new();
        qcfg.insert("bits".into(), json!(4));
        qcfg.insert("group_size".into(), json!(64));
        qcfg.insert("mode".into(), json!("affine"));
        match variant {
            Variant::Oq4eG128Shared => {
                for l in 0..2 {
                    for p in ["gate", "up", "down"] {
                        qcfg.insert(
                            format!("language_model.model.layers.{l}.mlp.shared_expert.{p}_proj"),
                            json!({"bits": 8, "group_size": 128, "mode": "affine"}),
                        );
                    }
                }
                qcfg.insert(
                    "language_model.lm_head".into(),
                    json!({"bits": 6, "group_size": 64, "mode": "affine"}),
                );
            }
            Variant::Unsloth5BitDown => {
                // Deliberately omit `language_model.` prefix just like Unsloth checkpoints.
                for l in 0..2 {
                    for p in ["gate", "up", "down"] {
                        qcfg.insert(
                            format!("model.layers.{l}.mlp.shared_expert.{p}_proj"),
                            json!({"bits": 8, "group_size": 64, "mode": "affine"}),
                        );
                    }
                    qcfg.insert(
                        format!("model.layers.{l}.mlp.switch_mlp.down_proj"),
                        json!({"bits": 5, "group_size": 64, "mode": "affine"}),
                    );
                }
            }
        }
        cfg["quantization"] = Value::Object(qcfg);
        fs::write(f.0.join("config.json"), cfg.to_string()).unwrap();
    fs::write(f.0.join("generation_config.json"), json!({"eos_token_id": []}).to_string()).unwrap();

        let mut s = Shard::default();
        let row: Vec<f32> = (0..256).map(|i| (i % 7 + 1) as f32 * 0.2).collect();
        let opposite: Vec<f32> = row.iter().map(|x| -x).collect();
        let weights = [row.clone(), opposite.clone(), vec![0.1; 256], vec![0.05; 256]].concat();
        s.floats("model.embed_tokens.weight", &[4, 256], &weights);
        match variant {
            Variant::Oq4eG128Shared => {
                // 6-bit group-64 BF16 lm_head: [4, 48] U32 weights, [4, 4] BF16 scales/biases.
                let codes: Vec<u8> = (0..4 * 48 * 4).map(|i| (i * 19 + 7) as u8).collect();
                let scales = 0x3b80_u16.to_le_bytes().repeat(16);
                let biases = 0xbcc0_u16.to_le_bytes().repeat(16);
                s.add("lm_head.weight", "U32", &[4, 48], &codes);
                s.add("lm_head.scales", "BF16", &[4, 4], &scales);
                s.add("lm_head.biases", "BF16", &[4, 4], &biases);
            }
            Variant::Unsloth5BitDown => {
                s.floats("lm_head.weight", &[4, 256], &weights);
            }
        }
        let layer = "model.layers.0";
        for base in [
            "model.layers.0.attn_hyper_connection",
            "model.layers.0.mlp_hyper_connection",
            "model.hyper_connection_mixer",
        ] {
            s.floats(&format!("{base}.hc_norm.weight"), &[1024], &[0.0; 1024]);
            s.floats(&format!("{base}.input_mix_weight_down.weight"), &[2, 1024], &[0.0; 2048]);
            s.floats(&format!("{base}.input_mix_weight_up.weight"), &[1024, 2], &[0.0; 2048]);
            if base != "model.hyper_connection_mixer" {
                s.floats(&format!("{base}.block_inject_weight.weight"), &[4, 1024], &[0.0002; 4096]);
            }
        }
        for name in ["q", "k"] {
            s.floats(&format!("{layer}.self_attn.{name}_norm.weight"), &[2], &[0.0; 2]);
        }
        for (name, rows, cols) in [("q", 4, 256), ("k", 2, 256), ("v", 2, 256), ("o", 256, 2)] {
            s.floats(&format!("{layer}.self_attn.{name}_proj.weight"), &[rows, cols], &vec![0.01; rows * cols]);
        }
        let b = "model.layers.1.linear_attn";
        s.floats(&format!("{b}.conv1d.weight"), &[6, 2, 1], &[0.3, 0.5].repeat(6));
        s.floats(&format!("{b}.norm.weight"), &[2], &[1.0, 1.0]);
        s.floats(&format!("{b}.dt_bias"), &[1], &[0.0]);
        s.floats(&format!("{b}.A_log"), &[1], &[0.0]);
        for (p, r, k) in [
            ("in_proj_qkv", 6, 256),
            ("in_proj_z", 2, 256),
            ("in_proj_b", 1, 256),
            ("in_proj_a", 1, 256),
            ("out_proj", 256, 2),
        ] {
            let values: Vec<_> = (0..r * k).map(|i| (i % 5 + 1) as f32 * 0.002).collect();
            s.floats(&format!("{b}.{p}.weight"), &[r, k], &values);
        }
        let gates = [vec![0.02; 256], vec![-0.02; 256], vec![0.005; 256], vec![-0.005; 256]].concat();
        s.floats(&format!("{layer}.mlp.gate.weight"), &[4, 256], &gates);
        s.floats(&format!("{layer}.mlp.shared_expert_gate.weight"), &[1, 256], &[0.002; 256]);

        // Shared expert weights
        for (pi, name) in ["gate", "up", "down"].into_iter().enumerate() {
            let base = format!("{layer}.mlp.shared_expert.{name}_proj");
            let codes: Vec<u8> = (0..256 * 256).map(|i| (i * 17 + i / 31 + pi * 29) as u8).collect();
            s.add(&format!("{base}.weight"), "U32", &[256, 64], &codes);
            match variant {
                Variant::Oq4eG128Shared => {
                    let scales: Vec<u8> = (0..256 * 2)
                        .flat_map(|g| ((0x3a80u16 + (g % 7) as u16 * 8) as u16).to_le_bytes())
                        .collect();
                    let biases: Vec<u8> = (0..256 * 2)
                        .flat_map(|g| ((0xbc40u16 + (g % 5) as u16 * 8) as u16).to_le_bytes())
                        .collect();
                    s.add(&format!("{base}.scales"), "BF16", &[256, 2], &scales);
                    s.add(&format!("{base}.biases"), "BF16", &[256, 2], &biases);
                }
                Variant::Unsloth5BitDown => {
                    let scales: Vec<u8> = (0..256 * 4)
                        .flat_map(|g| ((0x3a80u16 + (g % 7) as u16 * 8) as u16).to_le_bytes())
                        .collect();
                    let biases: Vec<u8> = (0..256 * 4)
                        .flat_map(|g| ((0xbc40u16 + (g % 5) as u16 * 8) as u16).to_le_bytes())
                        .collect();
                    s.add(&format!("{base}.scales"), "BF16", &[256, 4], &scales);
                    s.add(&format!("{base}.biases"), "BF16", &[256, 4], &biases);
                }
            }
        }
        // Routed experts
        for (pi, name) in ["gate", "up", "down"].into_iter().enumerate() {
            let base = format!("{layer}.mlp.switch_mlp.{name}_proj");
            let is_q5 = matches!(variant, Variant::Unsloth5BitDown) && name == "down";
            if is_q5 {
                // 5-bit g64: 256 cols -> 40 U32 words/row (160 bytes/row).
                let codes: Vec<u8> = (0..4 * 256 * 160).map(|i| (i * 23 + i / 19 + 53) as u8).collect();
                let scales: Vec<u8> = (0..4 * 256 * 4)
                    .flat_map(|g| ((0x3b00u16 + (g % 9) as u16 * 8) as u16).to_le_bytes())
                    .collect();
                let biases: Vec<u8> = (0..4 * 256 * 4)
                    .flat_map(|g| ((0xbc80u16 + (g % 7) as u16 * 8) as u16).to_le_bytes())
                    .collect();
                s.add(&format!("{base}.weight"), "U32", &[4, 256, 40], &codes);
                s.add(&format!("{base}.scales"), "BF16", &[4, 256, 4], &scales);
                s.add(&format!("{base}.biases"), "BF16", &[4, 256, 4], &biases);
            } else {
                let codes: Vec<u8> = (0..4 * 32768).map(|i| (i * 13 + i / 27 + pi * 41) as u8).collect();
                let scales = 0x3b80_u16.to_le_bytes().repeat(4 * 1024);
                let biases = 0xbcc0_u16.to_le_bytes().repeat(4 * 1024);
                s.add(&format!("{base}.weight"), "U32", &[4, 256, 32], &codes);
                s.add(&format!("{base}.scales"), "BF16", &[4, 256, 4], &scales);
                s.add(&format!("{base}.biases"), "BF16", &[4, 256, 4], &biases);
            }
        }
        fs::write(f.0.join("model.safetensors"), s.bytes()).unwrap();

        // 1) Uncached host fallback oracle (uses scalar affine_gemv for 8b/g128 and 5b/g64).
        let cold = f.open();
        let ref_a = reference(&cold, &[0, 0, 1], 4);
        let ref_b = reference(&cold, &[1, 0], 4);

        // 2) Warm Resident GPU MoE path (shared_cache + slabbed expert_cache).
        let mut warm = f.open();
        warm.set_shared_cache_bytes(64 << 20);
        warm.set_expert_cache_bytes(64 << 20).unwrap();
        // Warm up selected experts once, then run fresh requests and verify resident waits + parity.
        let mut sched = Scheduler::new(&warm, 2, 16).unwrap();
        sched.submit("warm_a", vec![0, 0, 1], 4).unwrap();
        sched.submit("warm_b", vec![1, 0], 4).unwrap();
        let evs = drain(&mut sched);
        assert_sequence(&evs, "warm_a", &ref_a);
        assert_sequence(&evs, "warm_b", &ref_b);

        // Now all needed experts are resident in GPU slabs -> single-CB resident decode!
        let before_waits = warm.metal_waits();
        let mut sched2 = Scheduler::new(&warm, 2, 16).unwrap();
        sched2.submit("a", vec![0, 0, 1], 4).unwrap();
        sched2.submit("b", vec![1, 0], 4).unwrap();
        let evs2 = drain(&mut sched2);
        let warm_waits = warm.metal_waits() - before_waits;
        assert_sequence(&evs2, "a", &ref_a);
        assert_sequence(&evs2, "b", &ref_b);
        // Without resident MoE, 2 layers x (attn + swiglu) x 6 ticks would exceed 24 waits.
        assert!(
            warm_waits <= 10,
            "expected resident GPU MoE execution (<= 10 waits), got {warm_waits}"
        );
    }
}

#[test]
fn qwen4_batched_prefill_oq4e_8bit_g128_and_unsloth_5bit_down_match_serial() {
    #[derive(Clone, Copy)]
    enum Variant { Oq4eG128Shared, Unsloth5BitDown }

    for variant in [Variant::Oq4eG128Shared, Variant::Unsloth5BitDown] {
        let f = Fixture::build(false, true);
        let mut cfg: Value = serde_json::from_slice(&fs::read(f.0.join("config.json")).unwrap()).unwrap();
        let t = &mut cfg["text_config"];
        t["hidden_size"] = json!(2048);
        t["num_attention_heads"] = json!(4);
        t["num_key_value_heads"] = json!(2);
        t["head_dim"] = json!(64);
        t["num_experts"] = json!(256);
        t["num_experts_per_tok"] = json!(2);
        t["num_hidden_layers"] = json!(1);
        t["indexer_budget"] = json!(128);
        t["max_position_embeddings"] = json!(128);
        t["layer_types"] = json!(["indexed_attention"]);
        t["rope_parameters"] = json!({"rope_theta": 10000.0, "partial_rotary_factor": 1.0});

        let mut qcfg = serde_json::Map::new();
        qcfg.insert("bits".into(), json!(4));
        qcfg.insert("group_size".into(), json!(64));
        qcfg.insert("mode".into(), json!("affine"));
        match variant {
            Variant::Oq4eG128Shared => {
                for p in ["gate", "up", "down"] {
                    qcfg.insert(
                        format!("language_model.model.layers.0.mlp.shared_expert.{p}_proj"),
                        json!({"bits": 8, "group_size": 128, "mode": "affine"}),
                    );
                }
            }
            Variant::Unsloth5BitDown => {
                for p in ["gate", "up", "down"] {
                    qcfg.insert(
                        format!("model.layers.0.mlp.shared_expert.{p}_proj"),
                        json!({"bits": 8, "group_size": 64, "mode": "affine"}),
                    );
                }
                qcfg.insert(
                    "model.layers.0.mlp.switch_mlp.down_proj".into(),
                    json!({"bits": 5, "group_size": 64, "mode": "affine"}),
                );
            }
        }
        cfg["quantization"] = Value::Object(qcfg);
        fs::write(f.0.join("config.json"), cfg.to_string()).unwrap();

        let mut header = serde_json::Map::new();
        let mut data = Vec::new();
        let mut add = |name: &str, dtype: &str, shape: &[usize], bytes: &[u8]| {
            let start = data.len();
            data.extend_from_slice(bytes);
            header.insert(
                format!("language_model.{name}"),
                json!({"dtype": dtype, "shape": shape, "data_offsets": [start, data.len()]}),
            );
        };
        let add_f32 = |add: &mut dyn FnMut(&str, &str, &[usize], &[u8]), name: &str, shape: &[usize], vals: &[f32]| {
            assert_eq!(shape.iter().product::<usize>(), vals.len(), "{name}");
            let bytes: Vec<u8> = vals.iter().flat_map(|x| x.to_le_bytes()).collect();
            add(name, "F32", shape, &bytes);
        };

        let mut emb = Vec::with_capacity(4 * 2048);
        for tok in 0..4usize {
            for c in 0..2048usize {
                let sgn = if ((tok + c) % 3) == 0 { -1.0 } else { 1.0 };
                emb.push(sgn * (((tok * 17 + c) % 11 + 1) as f32) * 0.04);
            }
        }
        add_f32(&mut add, "model.embed_tokens.weight", &[4, 2048], &emb);
        add_f32(&mut add, "lm_head.weight", &[4, 2048], &emb);

        let layer = "model.layers.0";
        for base in [
            "model.layers.0.attn_hyper_connection",
            "model.layers.0.mlp_hyper_connection",
            "model.hyper_connection_mixer",
        ] {
            add_f32(&mut add, &format!("{base}.hc_norm.weight"), &[8192], &[0.0; 8192]);
            let down: Vec<f32> = (0..64 * 8192).map(|i| (((i * 7) % 11) as f32 - 5.0) * 0.0002).collect();
            let up: Vec<f32> = (0..8192 * 64).map(|i| (((i * 5) % 9) as f32 - 4.0) * 0.0005).collect();
            add_f32(&mut add, &format!("{base}.input_mix_weight_down.weight"), &[64, 8192], &down);
            add_f32(&mut add, &format!("{base}.input_mix_weight_up.weight"), &[8192, 64], &up);
            if base != "model.hyper_connection_mixer" {
                add_f32(&mut add, &format!("{base}.block_inject_weight.weight"), &[4, 8192], &[0.0003; 32768]);
            }
        }
        for name in ["q", "k"] {
            add_f32(&mut add, &format!("{layer}.self_attn.{name}_norm.weight"), &[64], &[0.0; 64]);
        }
        for (name, rows, cols) in [("q", 512, 2048), ("k", 128, 2048), ("v", 128, 2048), ("o", 2048, 256)] {
            let vals: Vec<f32> = (0..rows * cols).map(|i| (((i * 13) % 17) as f32 - 8.0) * 0.001).collect();
            add_f32(&mut add, &format!("{layer}.self_attn.{name}_proj.weight"), &[rows, cols], &vals);
        }
        // Router selects distinct experts across tokens.
        let router: Vec<f32> = (0..256 * 2048)
            .map(|i| {
                let e = i / 2048;
                let c = i % 2048;
                ((((e * 31 + c * 7) % 19) as f32) - 9.0) * 0.002
            })
            .collect();
        add_f32(&mut add, &format!("{layer}.mlp.gate.weight"), &[256, 2048], &router);
        add_f32(&mut add, &format!("{layer}.mlp.shared_expert_gate.weight"), &[1, 2048], &[0.002; 2048]);

        // Shared expert (width=2048, hidden=128): 8-bit/g128 on all 3 projections for oQ4e,
        // 8-bit/g64 for Unsloth. hidden=128 also exercises the multi-K-tile double-buffer loop
        // (k=0, 64) in prefill_moe_down_u5 / prefill_moe_down_u4!
        let hidden = 128usize;
        for (pi, (name, rows, cols)) in [("gate", hidden, 2048usize), ("up", hidden, 2048), ("down", 2048, hidden)].into_iter().enumerate() {
            let base = format!("{layer}.mlp.shared_expert.{name}_proj");
            let codes: Vec<u8> = (0..rows * cols).map(|i| (i * 17 + i / 29 + pi * 31) as u8).collect();
            add(&format!("{base}.weight"), "U32", &[rows, cols / 4], &codes);
            let groups = cols / if matches!(variant, Variant::Oq4eG128Shared) { 128 } else { 64 };
            let scales: Vec<u8> = (0..rows * groups)
                .flat_map(|g| ((0x3a00u16 + (g % 7) as u16 * 8) as u16).to_le_bytes())
                .collect();
            let biases: Vec<u8> = (0..rows * groups)
                .flat_map(|g| ((0xbc00u16 + (g % 5) as u16 * 8) as u16).to_le_bytes())
                .collect();
            add(&format!("{base}.scales"), "BF16", &[rows, groups], &scales);
            add(&format!("{base}.biases"), "BF16", &[rows, groups], &biases);
        }

        // Routed experts: 256 experts x (gate/up 4-bit g64, down 4-bit g64 or 5-bit g64).
        for (pi, (name, rows, cols)) in [("gate", hidden, 2048usize), ("up", hidden, 2048), ("down", 2048, hidden)].into_iter().enumerate() {
            let base = format!("{layer}.mlp.switch_mlp.{name}_proj");
            let is_q5 = matches!(variant, Variant::Unsloth5BitDown) && name == "down";
            let groups = cols / 64;
            if is_q5 {
                // 5-bit g64: 64 cols -> 10 U32 words/row (40 bytes/row).
                let row_words = (cols / 32) * 5;
                let row_bytes = row_words * 4;
                let mut codes = vec![0u8; 256 * rows * row_bytes];
                for e in 0..256usize {
                    let seed = (e * 37 + 11) as u8;
                    for (j, b) in codes[e * rows * row_bytes..(e + 1) * rows * row_bytes].iter_mut().enumerate() {
                        *b = seed.wrapping_add((j * 13 + j / 17) as u8);
                    }
                }
                let scales = 0x3a80_u16.to_le_bytes().repeat(256 * rows * groups);
                let biases = 0xbc40_u16.to_le_bytes().repeat(256 * rows * groups);
                add(&format!("{base}.weight"), "U32", &[256, rows, row_words], &codes);
                add(&format!("{base}.scales"), "BF16", &[256, rows, groups], &scales);
                add(&format!("{base}.biases"), "BF16", &[256, rows, groups], &biases);
            } else {
                let row_words = cols / 8;
                let row_bytes = row_words * 4;
                let mut codes = vec![0u8; 256 * rows * row_bytes];
                for e in 0..256usize {
                    let seed = (e * 29 + pi * 41 + 3) as u8;
                    for (j, b) in codes[e * rows * row_bytes..(e + 1) * rows * row_bytes].iter_mut().enumerate() {
                        *b = seed.wrapping_add((j * 11 + j / 23) as u8);
                    }
                }
                let scales = 0x3a80_u16.to_le_bytes().repeat(256 * rows * groups);
                let biases = 0xbc40_u16.to_le_bytes().repeat(256 * rows * groups);
                add(&format!("{base}.weight"), "U32", &[256, rows, row_words], &codes);
                add(&format!("{base}.scales"), "BF16", &[256, rows, groups], &scales);
                add(&format!("{base}.biases"), "BF16", &[256, rows, groups], &biases);
            }
        }

        let mut hdr = Value::Object(header).to_string();
        while !hdr.len().is_multiple_of(8) { hdr.push(' '); }
        let mut st_bytes = (hdr.len() as u64).to_le_bytes().to_vec();
        st_bytes.extend_from_slice(hdr.as_bytes());
        st_bytes.extend_from_slice(&data);
        fs::write(f.0.join("model.safetensors"), st_bytes).unwrap();

        let prompt: Vec<u32> = (0..64).map(|i| ((i * 3 + i / 5) % 4) as u32).collect();

        // 1) Serial single-token reference (cold cache -> never enters try_prefill).
        let cold = f.open();
        let ref_tokens = reference(&cold, &prompt, 3);

        // 2) Batched prefill path via Scheduler (budget >= 64, warm shared + slabbed expert cache).
        let mut warm = f.open();
        warm.set_shared_cache_bytes(256 << 20);
        warm.set_expert_cache_bytes(256 << 20).unwrap();
        let before_waits = warm.metal_waits();
        let mut sched = Scheduler::new(&warm, 1, 128).unwrap();
        sched.submit("p", prompt.clone(), 3).unwrap();
        let evs = drain(&mut sched);
        let prefill_waits = warm.metal_waits() - before_waits;
        assert_sequence(&evs, "p", &ref_tokens);

        // Metal 3.2 (simdgroup_matrix), 4.0, and 4.1 must ALL take the layer-major batched prefill
        // path (<= 25 waits for 64-token prompt + 2 decode steps, vs > 100 waits if prefill were skipped!).
        assert!(
            prefill_waits <= 25,
            "expected layer-major batched prefill (<= 25 waits), got {prefill_waits}"
        );
    }
}

#[test]
fn qwen4_sparse_qsa_matches_host_oracle_across_decode_and_batched_prefill() {
    let f = Fixture::build(false, true);
    let mut cfg: Value = serde_json::from_slice(&fs::read(f.0.join("config.json")).unwrap()).unwrap();
    let t = &mut cfg["text_config"];
    t["hidden_size"] = json!(2048);
    t["num_attention_heads"] = json!(4);
    t["num_key_value_heads"] = json!(2);
    t["head_dim"] = json!(64);
    t["num_experts"] = json!(256);
    t["num_experts_per_tok"] = json!(2);
    t["num_hidden_layers"] = json!(1);
    t["indexer_n_heads"] = json!(4);
    t["indexer_kv_heads"] = json!(1);
    t["indexer_head_dim"] = json!(128);
    t["indexer_budget"] = json!(16);
    t["indexer_compress_ratio"] = json!(4);
    t["max_position_embeddings"] = json!(128);
    t["layer_types"] = json!(["indexed_attention"]);
    t["rope_parameters"] = json!({"rope_theta": 10000.0, "partial_rotary_factor": 1.0});
    cfg["quantization"] = json!({"bits": 4, "group_size": 64, "mode": "affine"});
    fs::write(f.0.join("config.json"), cfg.to_string()).unwrap();

    let mut header = serde_json::Map::new();
    let mut data = Vec::new();
    let mut add = |name: &str, dtype: &str, shape: &[usize], bytes: &[u8]| {
        let start = data.len();
        data.extend_from_slice(bytes);
        header.insert(
            format!("language_model.{name}"),
            json!({"dtype": dtype, "shape": shape, "data_offsets": [start, data.len()]}),
        );
    };
    let add_f32 = |add: &mut dyn FnMut(&str, &str, &[usize], &[u8]), name: &str, shape: &[usize], vals: &[f32]| {
        assert_eq!(shape.iter().product::<usize>(), vals.len(), "{name}");
        let bytes: Vec<u8> = vals.iter().flat_map(|x| x.to_le_bytes()).collect();
        add(name, "F32", shape, &bytes);
    };

    let mut emb = Vec::with_capacity(4 * 2048);
    for tok in 0..4usize {
        for c in 0..2048usize {
            let sgn = if ((tok * 5 + c) % 3) == 0 { -1.0 } else { 1.0 };
            emb.push(sgn * (((tok * 19 + c * 7) % 13 + 1) as f32) * 0.04);
        }
    }
    add_f32(&mut add, "model.embed_tokens.weight", &[4, 2048], &emb);
    add_f32(&mut add, "lm_head.weight", &[4, 2048], &emb);

    let layer = "model.layers.0";
    for base in [
        "model.layers.0.attn_hyper_connection",
        "model.layers.0.mlp_hyper_connection",
        "model.hyper_connection_mixer",
    ] {
        add_f32(&mut add, &format!("{base}.hc_norm.weight"), &[8192], &[0.0; 8192]);
        let down: Vec<f32> = (0..64 * 8192).map(|i| (((i * 7) % 11) as f32 - 5.0) * 0.0002).collect();
        let up: Vec<f32> = (0..8192 * 64).map(|i| (((i * 5) % 9) as f32 - 4.0) * 0.0005).collect();
        add_f32(&mut add, &format!("{base}.input_mix_weight_down.weight"), &[64, 8192], &down);
        add_f32(&mut add, &format!("{base}.input_mix_weight_up.weight"), &[8192, 64], &up);
        if base != "model.hyper_connection_mixer" {
            add_f32(&mut add, &format!("{base}.block_inject_weight.weight"), &[4, 8192], &[0.0003; 32768]);
        }
    }
    for name in ["q", "k"] {
        add_f32(&mut add, &format!("{layer}.self_attn.{name}_norm.weight"), &[64], &[0.0; 64]);
    }
    for (name, rows, cols) in [("q", 512, 2048), ("k", 128, 2048), ("v", 128, 2048), ("o", 2048, 256)] {
        let vals: Vec<f32> = (0..rows * cols).map(|i| (((i * 13) % 17) as f32 - 8.0) * 0.002).collect();
        add_f32(&mut add, &format!("{layer}.self_attn.{name}_proj.weight"), &[rows, cols], &vals);
    }
    // QSA indexer weights: (4 + 1) * 128 = 640 rows x 2048 cols, plus q/k layernorm weights (zero-centered).
    let idx_w: Vec<f32> = (0..640 * 2048)
        .map(|i| ((((i * 29 + i / 17) % 23) as f32) - 11.0) * 0.003)
        .collect();
    add_f32(&mut add, &format!("{layer}.self_attn.indexer.index_qk_proj.weight"), &[640, 2048], &idx_w);
    let qnw: Vec<f32> = (0..128).map(|i| (i as f32 - 64.0) * 0.002).collect();
    let knw: Vec<f32> = (0..128).map(|i| (64.0 - i as f32) * 0.002).collect();
    add_f32(&mut add, &format!("{layer}.self_attn.indexer.q_layernorm.weight"), &[128], &qnw);
    add_f32(&mut add, &format!("{layer}.self_attn.indexer.k_layernorm.weight"), &[128], &knw);

    let router: Vec<f32> = (0..256 * 2048)
        .map(|i| ((((i / 2048 * 31 + (i % 2048) * 7) % 19) as f32) - 9.0) * 0.002)
        .collect();
    add_f32(&mut add, &format!("{layer}.mlp.gate.weight"), &[256, 2048], &router);
    add_f32(&mut add, &format!("{layer}.mlp.shared_expert_gate.weight"), &[1, 2048], &[0.002; 2048]);

    let hidden = 128usize;
    for (pi, (name, rows, cols)) in [("gate", hidden, 2048usize), ("up", hidden, 2048), ("down", 2048, hidden)].into_iter().enumerate() {
        let base = format!("{layer}.mlp.shared_expert.{name}_proj");
        let row_words = cols / 8;
        let codes: Vec<u8> = (0..rows * row_words * 4).map(|i| (i * 17 + i / 29 + pi * 31) as u8).collect();
        let groups = cols / 64;
        let scales = 0x3a80_u16.to_le_bytes().repeat(rows * groups);
        let biases = 0xbc40_u16.to_le_bytes().repeat(rows * groups);
        add(&format!("{base}.weight"), "U32", &[rows, row_words], &codes);
        add(&format!("{base}.scales"), "BF16", &[rows, groups], &scales);
        add(&format!("{base}.biases"), "BF16", &[rows, groups], &biases);
    }
    for (pi, (name, rows, cols)) in [("gate", hidden, 2048usize), ("up", hidden, 2048), ("down", 2048, hidden)].into_iter().enumerate() {
        let base = format!("{layer}.mlp.switch_mlp.{name}_proj");
        let row_words = cols / 8;
        let row_bytes = row_words * 4;
        let groups = cols / 64;
        let mut codes = vec![0u8; 256 * rows * row_bytes];
        for e in 0..256usize {
            let seed = (e * 29 + pi * 41 + 3) as u8;
            for (j, b) in codes[e * rows * row_bytes..(e + 1) * rows * row_bytes].iter_mut().enumerate() {
                *b = seed.wrapping_add((j * 11 + j / 23) as u8);
            }
        }
        let scales = 0x3a80_u16.to_le_bytes().repeat(256 * rows * groups);
        let biases = 0xbc40_u16.to_le_bytes().repeat(256 * rows * groups);
        add(&format!("{base}.weight"), "U32", &[256, rows, row_words], &codes);
        add(&format!("{base}.scales"), "BF16", &[256, rows, groups], &scales);
        add(&format!("{base}.biases"), "BF16", &[256, rows, groups], &biases);
    }

    // Add zero bias tensors so a second config with `attention_bias: true` executes the
    // independent host CPU QSA oracle in `src/qwen.rs` on the exact same weights.
    for (name, len) in [("q", 512), ("k", 128), ("v", 128), ("o", 2048)] {
        add_f32(&mut add, &format!("{layer}.self_attn.{name}_proj.bias"), &[len], &vec![0.0; len]);
    }

    let mut hdr = Value::Object(header).to_string();
    while !hdr.len().is_multiple_of(8) { hdr.push(' '); }
    let mut st_bytes = (hdr.len() as u64).to_le_bytes().to_vec();
    st_bytes.extend_from_slice(hdr.as_bytes());
    st_bytes.extend_from_slice(&data);
    fs::write(f.0.join("model.safetensors"), &st_bytes).unwrap();

    // 67 tokens = 4x past the 16-token QSA sparse boundary, ending on partial tail length 3!
    let prompt: Vec<u32> = (0..67).map(|i| ((i * 5 + i / 3 + (i % 7)) % 4) as u32).collect();

    // 1) Pure host CPU QSA oracle (attention_bias: true bypasses resident GPU attention).
    let oracle_dir = f.0.with_extension("oracle");
    fs::create_dir_all(&oracle_dir).unwrap();
    let mut oracle_cfg = cfg.clone();
    oracle_cfg["text_config"]["attention_bias"] = json!(true);
    fs::write(oracle_dir.join("config.json"), oracle_cfg.to_string()).unwrap();
    for entry in fs::read_dir(&f.0).unwrap() {
        let p = entry.unwrap().path();
        if let Some(name) = p.file_name().and_then(|n| n.to_str()) {
            if name != "config.json" && name != "model.safetensors" {
                let _ = fs::copy(&p, oracle_dir.join(name));
            }
        }
    }
    fs::write(oracle_dir.join("model.safetensors"), &st_bytes).unwrap();
    let oracle_ckpt = unsafe { Checkpoint::open(&oracle_dir) }.unwrap();
    let mut oracle_dec = oracle_ckpt.decoder().unwrap();
    let oracle_logits_prompt = serial_prompt(&mut oracle_dec, &prompt);
    let mut oracle_tokens = Vec::new();
    let mut oracle_logits = vec![oracle_logits_prompt];
    for step in 0..8 {
        let tok = greedy_token(oracle_logits.last().unwrap()).unwrap();
        oracle_tokens.push(tok);
        if step + 1 < 8 {
            oracle_logits.push(oracle_dec.step(tok).unwrap());
        }
    }
    let _ = fs::remove_dir_all(&oracle_dir);

    // 2) Resident GPU QSA decode (step-by-step via Decoder: FP32, FP16, and INT8 KV).
    for kv_mode in [inferrax::KvCacheMode::Fp32, inferrax::KvCacheMode::Fp16, inferrax::KvCacheMode::Int8] {
        let mut ckpt = f.open();
        ckpt.set_kv_cache(kv_mode);
        ckpt.set_shared_cache_bytes(256 << 20);
        ckpt.set_expert_cache_bytes(256 << 20).unwrap();
        let mut dec = ckpt.decoder().unwrap();
        let mut cur_logits = serial_prompt(&mut dec, &prompt);
        let tol = if kv_mode == inferrax::KvCacheMode::Int8 { 5e-2 } else { 2e-2 };
        let max_err = cur_logits.iter().zip(&oracle_logits[0]).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(
            max_err < tol,
            "GPU QSA decode prompt logit mismatch (kv={kv_mode:?}): max_err={max_err}, got={cur_logits:?}, want={:?}",
            oracle_logits[0]
        );
        for step in 0..8 {
            let tok = greedy_token(&cur_logits).unwrap();
            assert_eq!(tok, oracle_tokens[step], "GPU QSA decode token mismatch at step {step} (kv={kv_mode:?})");
            if step + 1 < 8 {
                cur_logits = dec.step(tok).unwrap();
                let err = cur_logits.iter().zip(&oracle_logits[step + 1]).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                assert!(err < tol, "GPU QSA decode step {step} logit mismatch (kv={kv_mode:?}): err={err}");
            }
        }
    }

    // 3) Layer-major batched GPU QSA prefill + decode continuation (FP32, FP16, and INT8 KV).
    for kv_mode in [inferrax::KvCacheMode::Fp32, inferrax::KvCacheMode::Fp16, inferrax::KvCacheMode::Int8] {
        let mut warm = f.open();
        warm.set_kv_cache(kv_mode);
        warm.set_shared_cache_bytes(256 << 20);
        warm.set_expert_cache_bytes(256 << 20).unwrap();
        let before_waits = warm.metal_waits();
        let mut sched = Scheduler::new(&warm, 1, 128).unwrap();
        sched.submit("qsa", prompt.clone(), 8).unwrap();
        let evs = drain(&mut sched);
        let prefill_waits = warm.metal_waits() - before_waits;
        assert_sequence(&evs, "qsa", &oracle_tokens);
        assert!(
            prefill_waits <= 45,
            "expected batched GPU QSA prefill (<= 45 waits, kv={kv_mode:?}), got {prefill_waits}"
        );
    }

    // 4) Multi-sequence concurrent batched GPU QSA decoding (2 sequences past sparse boundary).
    let mut warm2 = f.open();
    warm2.set_shared_cache_bytes(256 << 20);
    warm2.set_expert_cache_bytes(256 << 20).unwrap();
    let mut sched2 = Scheduler::new(&warm2, 2, 128).unwrap();
    sched2.submit("seq_a", prompt.clone(), 8).unwrap();
    sched2.submit("seq_b", prompt.clone(), 8).unwrap();
    let evs2 = drain(&mut sched2);
    assert_sequence(&evs2, "seq_a", &oracle_tokens);
    assert_sequence(&evs2, "seq_b", &oracle_tokens);
}

#[test]
fn qwen4_wy_nax_deltanet_128_and_qsa_dk256_match_oracle() {
    // 2-layer Qwen4 fixture with REAL Qwen4-35B-A3B head dimensions:
    // Layer 0: GatedDeltaNet (nk=2, nv=4, dk=128, dv=128) -> exercises Chunked WY-Form Metal 4.1 NAX!
    // Layer 1: QSA indexed_attention (heads=8, nk=1 -> G=8, dk=256, budget=16, R=4) -> exercises
    //          prefill_qsa_score_nax, prefill_gqa_qsa_sparse_nax, gqa_qsa_sparse_kv, and gqa_qsa_sparse_split!
    let f = Fixture::build(false, true);
    let mut cfg: Value = serde_json::from_slice(&fs::read(f.0.join("config.json")).unwrap()).unwrap();
    let t = &mut cfg["text_config"];
    t["hidden_size"] = json!(2048);
    t["num_attention_heads"] = json!(8);
    t["num_key_value_heads"] = json!(1);
    t["head_dim"] = json!(256);
    t["linear_num_key_heads"] = json!(2);
    t["linear_num_value_heads"] = json!(4);
    t["linear_key_head_dim"] = json!(128);
    t["linear_value_head_dim"] = json!(128);
    t["linear_conv_kernel_dim"] = json!(4);
    t["num_experts"] = json!(256);
    t["num_experts_per_tok"] = json!(2);
    t["num_hidden_layers"] = json!(2);
    t["indexer_n_heads"] = json!(4);
    t["indexer_kv_heads"] = json!(1);
    t["indexer_head_dim"] = json!(128);
    t["indexer_budget"] = json!(16);
    t["indexer_compress_ratio"] = json!(4);
    t["max_position_embeddings"] = json!(256);
    t["layer_types"] = json!(["linear_attention", "indexed_attention"]);
    t["rope_parameters"] = json!({"rope_theta": 10000.0, "partial_rotary_factor": 0.25});
    cfg["quantization"] = json!({"bits": 4, "group_size": 64, "mode": "affine"});
    fs::write(f.0.join("config.json"), cfg.to_string()).unwrap();

    let mut header = serde_json::Map::new();
    let mut data = Vec::new();
    let mut add = |name: &str, dtype: &str, shape: &[usize], bytes: &[u8]| {
        let start = data.len();
        data.extend_from_slice(bytes);
        header.insert(
            format!("language_model.{name}"),
            json!({"dtype": dtype, "shape": shape, "data_offsets": [start, data.len()]}),
        );
    };
    let add_f32 = |add: &mut dyn FnMut(&str, &str, &[usize], &[u8]), name: &str, shape: &[usize], vals: &[f32]| {
        assert_eq!(shape.iter().product::<usize>(), vals.len(), "{name}");
        let bytes: Vec<u8> = vals.iter().flat_map(|x| x.to_le_bytes()).collect();
        add(name, "F32", shape, &bytes);
    };

    let mut emb = Vec::with_capacity(4 * 2048);
    for tok in 0..4usize {
        for c in 0..2048usize {
            let sgn = if ((tok * 5 + c) % 3) == 0 { -1.0 } else { 1.0 };
            emb.push(sgn * (((tok * 19 + c * 7) % 13 + 1) as f32) * 0.04);
        }
    }
    add_f32(&mut add, "model.embed_tokens.weight", &[4, 2048], &emb);
    add_f32(&mut add, "lm_head.weight", &[4, 2048], &emb);
    add_f32(&mut add, "model.hyper_connection_mixer.hc_norm.weight", &[8192], &[0.0; 8192]);
    let down: Vec<f32> = (0..64 * 8192).map(|i| (((i * 7) % 11) as f32 - 5.0) * 0.0002).collect();
    let up: Vec<f32> = (0..8192 * 64).map(|i| (((i * 5) % 9) as f32 - 4.0) * 0.0005).collect();
    add_f32(&mut add, "model.hyper_connection_mixer.input_mix_weight_down.weight", &[64, 8192], &down);
    add_f32(&mut add, "model.hyper_connection_mixer.input_mix_weight_up.weight", &[8192, 64], &up);

    let add_u4 = |add: &mut dyn FnMut(&str, &str, &[usize], &[u8]), base: &str, rows: usize, cols: usize, seed: usize| {
        let codes: Vec<u8> = (0..rows * (cols / 2))
            .map(|i| ((i.wrapping_mul(17 + seed) ^ (i / 29) ^ (seed * 31)) & 0xff) as u8)
            .collect();
        let groups = cols / 64;
        let scales: Vec<u8> = (0..rows * groups)
            .flat_map(|g| ((0x3900u16 + ((g + seed) % 7) as u16 * 8) as u16).to_le_bytes())
            .collect();
        let biases: Vec<u8> = (0..rows * groups)
            .flat_map(|g| ((0xbb00u16 + ((g + seed) % 5) as u16 * 8) as u16).to_le_bytes())
            .collect();
        add(&format!("{base}.weight"), "U32", &[rows, cols / 8], &codes);
        add(&format!("{base}.scales"), "BF16", &[rows, groups], &scales);
        add(&format!("{base}.biases"), "BF16", &[rows, groups], &biases);
    };

    for li in 0..2usize {
        let layer = format!("model.layers.{li}");
        for (si, suffix) in ["attn_hyper_connection", "mlp_hyper_connection"].into_iter().enumerate() {
            let base = format!("{layer}.{suffix}");
            add_f32(&mut add, &format!("{base}.hc_norm.weight"), &[8192], &[0.0; 8192]);
            add_u4(&mut add, &format!("{base}.input_mix_weight_down"), 64, 8192, 1 + li * 6 + si * 3);
            add_u4(&mut add, &format!("{base}.input_mix_weight_up"), 8192, 64, 2 + li * 6 + si * 3);
            add_u4(&mut add, &format!("{base}.block_inject_weight"), 4, 8192, 3 + li * 6 + si * 3);
        }
        if li == 0 {
            // Linear attention: qkv=(2*2*128 + 4*128)=1024, z=512, b=4, a=4, out=2048x512
            let qkv_w: Vec<f32> = (0..1024 * 2048).map(|i| (((i * 13 + i / 31) % 19) as f32 - 9.0) * 0.002).collect();
            let z_w: Vec<f32> = (0..512 * 2048).map(|i| (((i * 11 + i / 23) % 17) as f32 - 8.0) * 0.002).collect();
            let b_w: Vec<f32> = (0..4 * 2048).map(|i| (((i * 7 + i / 13) % 15) as f32 - 7.0) * 0.003).collect();
            let a_w: Vec<f32> = (0..4 * 2048).map(|i| (((i * 5 + i / 19) % 13) as f32 - 6.0) * 0.003).collect();
            let o_w: Vec<f32> = (0..2048 * 512).map(|i| (((i * 17 + i / 29) % 17) as f32 - 8.0) * 0.002).collect();
            add_f32(&mut add, &format!("{layer}.linear_attn.in_proj_qkv.weight"), &[1024, 2048], &qkv_w);
            add_f32(&mut add, &format!("{layer}.linear_attn.in_proj_z.weight"), &[512, 2048], &z_w);
            add_f32(&mut add, &format!("{layer}.linear_attn.in_proj_b.weight"), &[4, 2048], &b_w);
            add_f32(&mut add, &format!("{layer}.linear_attn.in_proj_a.weight"), &[4, 2048], &a_w);
            add_f32(&mut add, &format!("{layer}.linear_attn.out_proj.weight"), &[2048, 512], &o_w);
            let conv_w: Vec<f32> = (0..1024 * 4).map(|i| (((i * 3) % 7) as f32 - 3.0) * 0.08).collect();
            add_f32(&mut add, &format!("{layer}.linear_attn.conv1d.weight"), &[1024, 4, 1], &conv_w);
            add_f32(&mut add, &format!("{layer}.linear_attn.dt_bias"), &[4], &[-0.5, -0.2, 0.1, 0.4]);
            add_f32(&mut add, &format!("{layer}.linear_attn.A_log"), &[4], &[-1.2, -0.8, -0.4, 0.2]);
            add_f32(&mut add, &format!("{layer}.linear_attn.norm.weight"), &[128], &[1.0; 128]);
        } else {
            // QSA indexed_attention: heads=8, nk=1 (G=8), dk=256
            for name in ["q", "k"] {
                add_f32(&mut add, &format!("{layer}.self_attn.{name}_norm.weight"), &[256], &[0.0; 256]);
            }
            for (name, rows, cols) in [("q", 4096, 2048), ("k", 256, 2048), ("v", 256, 2048), ("o", 2048, 2048)] {
                let vals: Vec<f32> = (0..rows * cols).map(|i| (((i * 13 + i / 37) % 17) as f32 - 8.0) * 0.0015).collect();
                add_f32(&mut add, &format!("{layer}.self_attn.{name}_proj.weight"), &[rows, cols], &vals);
            }
            let idx_w: Vec<f32> = (0..640 * 2048).map(|i| ((((i * 29 + i / 17) % 23) as f32) - 11.0) * 0.003).collect();
            add_f32(&mut add, &format!("{layer}.self_attn.indexer.index_qk_proj.weight"), &[640, 2048], &idx_w);
            let qnw: Vec<f32> = (0..128).map(|i| (i as f32 - 64.0) * 0.002).collect();
            let knw: Vec<f32> = (0..128).map(|i| (64.0 - i as f32) * 0.002).collect();
            add_f32(&mut add, &format!("{layer}.self_attn.indexer.q_layernorm.weight"), &[128], &qnw);
            add_f32(&mut add, &format!("{layer}.self_attn.indexer.k_layernorm.weight"), &[128], &knw);
        }
        let router: Vec<f32> = (0..256 * 2048).map(|i| ((((i / 2048 * 31 + (i % 2048) * 7 + li) % 19) as f32) - 9.0) * 0.002).collect();
        add_f32(&mut add, &format!("{layer}.mlp.gate.weight"), &[256, 2048], &router);
        add_f32(&mut add, &format!("{layer}.mlp.shared_expert_gate.weight"), &[1, 2048], &[0.002; 2048]);
        let hidden = 128usize;
        for (pi, (name, rows, cols)) in [("gate", hidden, 2048usize), ("up", hidden, 2048), ("down", 2048, hidden)].into_iter().enumerate() {
            let base = format!("{layer}.mlp.shared_expert.{name}_proj");
            let codes: Vec<u8> = (0..rows * (cols / 8) * 4).map(|i| (i * 17 + i / 29 + pi * 31 + li) as u8).collect();
            let groups = cols / 64;
            let scales = 0x3a80_u16.to_le_bytes().repeat(rows * groups);
            let biases = 0xbc40_u16.to_le_bytes().repeat(rows * groups);
            add(&format!("{base}.weight"), "U32", &[rows, cols / 8], &codes);
            add(&format!("{base}.scales"), "BF16", &[rows, groups], &scales);
            add(&format!("{base}.biases"), "BF16", &[rows, groups], &biases);
        }
        for (pi, (name, rows, cols)) in [("gate", hidden, 2048usize), ("up", hidden, 2048), ("down", 2048, hidden)].into_iter().enumerate() {
            let base = format!("{layer}.mlp.switch_mlp.{name}_proj");
            let row_bytes = (cols / 8) * 4;
            let groups = cols / 64;
            let mut codes = vec![0u8; 256 * rows * row_bytes];
            for e in 0..256usize {
                let seed = (e * 29 + pi * 41 + li * 7 + 3) as u8;
                for (j, b) in codes[e * rows * row_bytes..(e + 1) * rows * row_bytes].iter_mut().enumerate() {
                    *b = seed.wrapping_add((j * 11 + j / 23) as u8);
                }
            }
            let scales = 0x3a80_u16.to_le_bytes().repeat(256 * rows * groups);
            let biases = 0xbc40_u16.to_le_bytes().repeat(256 * rows * groups);
            add(&format!("{base}.weight"), "U32", &[256, rows, cols / 8], &codes);
            add(&format!("{base}.scales"), "BF16", &[256, rows, groups], &scales);
            add(&format!("{base}.biases"), "BF16", &[256, rows, groups], &biases);
        }
    }
    let mut hdr = Value::Object(header).to_string();
    while !hdr.len().is_multiple_of(8) { hdr.push(' '); }
    let mut st_bytes = (hdr.len() as u64).to_le_bytes().to_vec();
    st_bytes.extend_from_slice(hdr.as_bytes());
    st_bytes.extend_from_slice(&data);
    fs::write(f.0.join("model.safetensors"), &st_bytes).unwrap();

    // 131 tokens: 2 full 64-token WY chunks + 3-token tail, AND 8x past the 16-token QSA sparse boundary!
    let prompt: Vec<u32> = (0..131).map(|i| ((i * 5 + i / 3 + (i % 7)) % 4) as u32).collect();

    // 1) Serial token-by-token reference (never enters try_prefill; uses exact serial delta + decode QSA).
    let mut ref_ckpt = f.open();
    ref_ckpt.set_kv_fp16(true);
    let mut ref_dec = ref_ckpt.decoder().unwrap();
    let ref_logits_prompt = serial_prompt(&mut ref_dec, &prompt);
    let mut ref_tokens = Vec::new();
    let mut ref_logits = vec![ref_logits_prompt];
    for step in 0..8 {
        let tok = greedy_token(ref_logits.last().unwrap()).unwrap();
        ref_tokens.push(tok);
        if step + 1 < 8 {
            ref_logits.push(ref_dec.step(tok).unwrap());
        }
    }

    // 2) Batched GPU prefill (WY-NAX DeltaNet + QSA-NAX dk=256 G=8) + Split-K QSA decode continuation (FP16 AND INT8 KV)!
    for kv_mode in [inferrax::KvCacheMode::Fp16, inferrax::KvCacheMode::Int8] {
        let mut warm = f.open();
        warm.set_kv_cache(kv_mode);
        warm.set_shared_cache_bytes(256 << 20);
        warm.set_expert_cache_bytes(256 << 20).unwrap();
        let mut dec = warm.decoder().unwrap();
        let got_prompt = dec.prefill(&prompt).unwrap();
        let tol = if kv_mode == inferrax::KvCacheMode::Int8 { 8e-2 } else { 3e-2 };
        let max_err = got_prompt.iter().zip(&ref_logits[0]).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(
            max_err < tol,
            "WY-NAX DeltaNet / QSA-NAX dk=256 prompt logit mismatch ({kv_mode:?}): max_err={max_err}, got={got_prompt:?}, want={:?}",
            ref_logits[0]
        );
        let mut cur = got_prompt;
        for step in 0..8 {
            let tok = greedy_token(&cur).unwrap();
            assert_eq!(tok, ref_tokens[step], "WY-NAX / QSA-NAX decode token mismatch at step {step} ({kv_mode:?})");
            if step + 1 < 8 {
                cur = dec.step(tok).unwrap();
                let err = cur.iter().zip(&ref_logits[step + 1]).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                assert!(err < tol, "WY-NAX / QSA-NAX decode step {step} logit mismatch ({kv_mode:?}): err={err}, got={cur:?}, want={:?}", ref_logits[step + 1]);
            }
        }
        // Also exercise multi-token verify_greedy (gqa_qsa_sparse_split_nax on Metal 4.1 & gqa_qsa_sparse_split_multi on Metal 3.2)!
        if kv_mode == inferrax::KvCacheMode::Int8 {
            let mut dec2 = warm.decoder().unwrap();
            let p_logits = dec2.prefill(&prompt).unwrap();
            let first = greedy_token(&p_logits).unwrap();
            let accepted = dec2.verify_greedy(first, &ref_tokens[1..5]).unwrap();
            assert_eq!(accepted, &ref_tokens[1..6], "QSA INT8 verify_greedy mismatch");
        }
    }
}

#[test]
fn qwen4_resident_moe_512_indirect_and_nax64_match_serial() {
    check_qwen4_resident_moe_512(false);
}

#[test]
fn qwen4_resident_moe_q8_production_shape_matches_unfused() {
    check_qwen4_resident_moe_512(true);
}

fn check_q8_prefill_tiles(warm: &Checkpoint, prefix: &[u32], tail: &[u32]) {
    // Run with INFERRAX_Q8_WIDE_PREFILL=1 to exercise paired QSA and the
    // compact expert grid. A 13-token hit leaves both image edges and the
    // final text tile unaligned. Compare to real eight-row submissions.
    use inferrax::vision::{ImageSpan, PromptMultimodal};
    for side in [0, 4, 8] {
        let mm = (side != 0).then(|| {
            let n_tokens = side * side / 4;
            let spans = [28, 52].map(|start| ImageSpan {
                start, grid_thw: [1, side as u32, side as u32], n_tokens, out_hidden: 2048, hash: start as u64,
                embeds: (0..n_tokens * 2048).map(|i| ((i + start) % 37) as f32 / 37.).collect::<Vec<_>>().into(),
            });
            std::sync::Arc::new(PromptMultimodal::build(prefix.len(), spans.into(), 2, [8, 12, 12], true, 32))
        });
        let mut wide = warm.decoder().unwrap();
        let mut narrow = warm.decoder().unwrap();
        for dec in [&mut wide, &mut narrow] {
            dec.set_multimodal(mm.clone());
            dec.advance(&prefix[..13]).unwrap();
        }
        let mut suffix = &prefix[13..];
        let before = warm.metal_waits();
        let mut got = wide.prefill(suffix).unwrap();
        // One submission per tile and one for the head. The ordinary
        // 16-row path uses five tiles. With pairing enabled, short tiles
        // cover both small images and text pairing resumes at 61..77.
        // The two 8x8 grids cover 32 of 67 rows, so stay on stock tiles.
        let tiles = match (std::env::var("INFERRAX_Q8_WIDE_PREFILL").as_deref(), side) {
            (Ok("1"), 4) => 8,
            (Ok("1"), 0) => 6,
            _ => 5,
        };
        assert_eq!(warm.metal_waits() - before, tiles + 1, "Q8 grid={side}");
        while suffix.len() > 8 {
            narrow.advance(&suffix[..8]).unwrap();
            suffix = &suffix[8..];
        }
        let mut want = narrow.prefill(suffix).unwrap();
        for (step, token) in [None, Some(tail[0]), Some(tail[1])].into_iter().enumerate() {
            if let Some(token) = token {
                got = wide.step(token).unwrap();
                want = narrow.step(token).unwrap();
            }
            assert_eq!(wide.position(), Some(prefix.len() + step));
            assert_eq!(wide.position(), narrow.position());
            assert_eq!(got.len(), want.len());
            assert_eq!(greedy_token(&got).unwrap(), greedy_token(&want).unwrap());
            assert!(got.iter().zip(&want).all(|(a, b)| (a - b).abs() < 3e-2),
                "Q8 grid={side}, step={step}: {got:?} vs {want:?}");
        }
    }
}

fn check_qwen4_resident_moe_512(q8: bool) {
    // 1-layer Qwen4 fixture with REAL Qwen4-35B-A3B MoE & QSA dimensions:
    // hidden_size=2048, moe_intermediate_size=512, num_experts=256, k=8, indexer_n_heads=16, D=128.
    // Exercises 3-bucket indirect dispatch (Lo 1..2, Mid 3..4 R=2, Hi 5..8 NAX64 / Metal 3.2 R=2),
    // zero-sum-array down_4_once, qsa_score_blocks_nax, and direct-bitmap sorted qsa_union_verify_blocks!
    let f = Fixture::build(false, true);
    let mut cfg: Value = serde_json::from_slice(&fs::read(f.0.join("config.json")).unwrap()).unwrap();
    let t = &mut cfg["text_config"];
    t["vocab_size"] = json!(8);
    t["hidden_size"] = json!(2048);
    t["moe_intermediate_size"] = json!(512);
    t["shared_expert_intermediate_size"] = json!(512);
    t["num_attention_heads"] = json!(8);
    t["num_key_value_heads"] = json!(1);
    t["head_dim"] = json!(256);
    t["num_experts"] = json!(256);
    t["num_experts_per_tok"] = json!(8);
    t["num_hidden_layers"] = json!(1);
    t["indexer_n_heads"] = json!(16);
    t["indexer_kv_heads"] = json!(1);
    t["indexer_head_dim"] = json!(128);
    t["indexer_budget"] = json!(16);
    t["indexer_compress_ratio"] = json!(4);
    t["max_position_embeddings"] = json!(512);
    t["layer_types"] = json!(["indexed_attention"]);
    t["rope_parameters"] = json!({"rope_theta": 10000.0, "partial_rotary_factor": 0.25});
    cfg["quantization"] = json!({"bits": 4, "group_size": 64, "mode": "affine"});
    if q8 {
        cfg["quantization"]["bits"] = json!(8);
        for kind in ["attn_hyper_connection", "mlp_hyper_connection"] {
            for part in ["input_mix_weight_down", "input_mix_weight_up", "block_inject_weight"] {
                let name = format!("language_model.model.layers.0.{kind}.{part}");
                cfg["quantization"][name] = json!({"bits": 4, "group_size": 64, "mode": "affine"});
            }
        }
    }
    fs::write(f.0.join("config.json"), cfg.to_string()).unwrap();

    let mut header = serde_json::Map::new();
    let mut data = Vec::new();
    let mut add = |name: &str, dtype: &str, shape: &[usize], bytes: &[u8]| {
        let start = data.len();
        data.extend_from_slice(bytes);
        header.insert(
            format!("language_model.{name}"),
            json!({"dtype": dtype, "shape": shape, "data_offsets": [start, data.len()]}),
        );
    };
    let add_f32 = |add: &mut dyn FnMut(&str, &str, &[usize], &[u8]), name: &str, shape: &[usize], vals: &[f32]| {
        assert_eq!(shape.iter().product::<usize>(), vals.len(), "{name}");
        let bytes: Vec<u8> = vals.iter().flat_map(|x| x.to_le_bytes()).collect();
        add(name, "F32", shape, &bytes);
    };
    let add_affine = |add: &mut dyn FnMut(&str, &str, &[usize], &[u8]), base: &str, rows: usize, cols: usize, seed: usize, eight: bool| {
        let row_bytes = if eight { cols } else { cols / 2 };
        let scale = if eight { 0x3700u16 } else { 0x3900u16 };
        let codes: Vec<u8> = (0..rows * row_bytes)
            .map(|i| ((i.wrapping_mul(17 + seed) ^ (i / 29) ^ (seed * 31)) & 0xff) as u8)
            .collect();
        let groups = cols / 64;
        let scales: Vec<u8> = (0..rows * groups)
            .flat_map(|g| (scale + ((g + seed) % 7) as u16 * 8).to_le_bytes())
            .collect();
        let biases: Vec<u8> = (0..rows * groups)
            .flat_map(|g| ((0xbb00u16 + ((g + seed) % 5) as u16 * 8) as u16).to_le_bytes())
            .collect();
        add(&format!("{base}.weight"), "U32", &[rows, row_bytes / 4], &codes);
        add(&format!("{base}.scales"), "BF16", &[rows, groups], &scales);
        add(&format!("{base}.biases"), "BF16", &[rows, groups], &biases);
    };

    let mut emb = Vec::with_capacity(8 * 2048);
    for tok in 0..8usize {
        for c in 0..2048usize {
            let sgn = if ((tok * 5 + c) % 3) == 0 { -1.0 } else { 1.0 };
            emb.push(sgn * (((tok * 19 + c * 7) % 13 + 1) as f32) * 0.04);
        }
    }
    add_f32(&mut add, "model.embed_tokens.weight", &[8, 2048], &emb);
    add_f32(&mut add, "lm_head.weight", &[8, 2048], &emb);
    add_f32(&mut add, "model.hyper_connection_mixer.hc_norm.weight", &[8192], &[0.0; 8192]);
    let down: Vec<f32> = (0..64 * 8192).map(|i| (((i * 7) % 11) as f32 - 5.0) * 0.0002).collect();
    let up: Vec<f32> = (0..8192 * 64).map(|i| (((i * 5) % 9) as f32 - 4.0) * 0.0005).collect();
    add_f32(&mut add, "model.hyper_connection_mixer.input_mix_weight_down.weight", &[64, 8192], &down);
    add_f32(&mut add, "model.hyper_connection_mixer.input_mix_weight_up.weight", &[8192, 64], &up);

    let layer = "model.layers.0";
    for (si, suffix) in ["attn_hyper_connection", "mlp_hyper_connection"].into_iter().enumerate() {
        let base = format!("{layer}.{suffix}");
        add_f32(&mut add, &format!("{base}.hc_norm.weight"), &[8192], &[0.0; 8192]);
        add_affine(&mut add, &format!("{base}.input_mix_weight_down"), 64, 8192, 1 + si * 3, false);
        add_affine(&mut add, &format!("{base}.input_mix_weight_up"), 8192, 64, 2 + si * 3, false);
        add_affine(&mut add, &format!("{base}.block_inject_weight"), 4, 8192, 3 + si * 3, false);
    }
    for name in ["q", "k"] {
        add_f32(&mut add, &format!("{layer}.self_attn.{name}_norm.weight"), &[256], &[0.0; 256]);
    }
    for (name, rows, cols) in [("q", 4096, 2048), ("k", 256, 2048), ("v", 256, 2048), ("o", 2048, 2048)] {
        let vals: Vec<f32> = (0..rows * cols).map(|i| (((i * 13 + i / 37) % 17) as f32 - 8.0) * 0.0015).collect();
        add_f32(&mut add, &format!("{layer}.self_attn.{name}_proj.weight"), &[rows, cols], &vals);
    }
    let idx_w: Vec<f32> = (0..(17 * 128) * 2048).map(|i| ((((i * 29 + i / 17) % 23) as f32) - 11.0) * 0.003).collect();
    add_f32(&mut add, &format!("{layer}.self_attn.indexer.index_qk_proj.weight"), &[17 * 128, 2048], &idx_w);
    let qnw: Vec<f32> = (0..128).map(|i| (i as f32 - 64.0) * 0.002).collect();
    let knw: Vec<f32> = (0..128).map(|i| (64.0 - i as f32) * 0.002).collect();
    add_f32(&mut add, &format!("{layer}.self_attn.indexer.q_layernorm.weight"), &[128], &qnw);
    add_f32(&mut add, &format!("{layer}.self_attn.indexer.k_layernorm.weight"), &[128], &knw);

    // Biased router weights so tokens share some hot experts (cnt=5..8 -> NAX64!) and some cold experts (cnt=1..4 -> Lo/Mid!).
    let router: Vec<f32> = (0..256 * 2048).map(|i| {
        let e = i / 2048;
        let base = if e < 4 { 0.04 } else { 0.0 };
        base + ((((e * 31 + (i % 2048) * 7) % 19) as f32) - 9.0) * 0.002
    }).collect();
    add_f32(&mut add, &format!("{layer}.mlp.gate.weight"), &[256, 2048], &router);
    add_f32(&mut add, &format!("{layer}.mlp.shared_expert_gate.weight"), &[1, 2048], &[0.002; 2048]);
    let hidden = 512usize;
    for (pi, (name, rows, cols)) in [("gate", hidden, 2048usize), ("up", hidden, 2048), ("down", 2048, hidden)].into_iter().enumerate() {
        let base = format!("{layer}.mlp.shared_expert.{name}_proj");
        add_affine(&mut add, &base, rows, cols, 10 + pi, q8);
    }
    for (pi, (name, rows, cols)) in [("gate", hidden, 2048usize), ("up", hidden, 2048), ("down", 2048, hidden)].into_iter().enumerate() {
        let base = format!("{layer}.mlp.switch_mlp.{name}_proj");
        let row_bytes = if q8 { cols } else { cols / 2 };
        let groups = cols / 64;
        let mut codes = vec![0u8; 256 * rows * row_bytes];
        for e in 0..256usize {
            let seed = (e * 29 + pi * 41 + 3) as u8;
            for (j, b) in codes[e * rows * row_bytes..(e + 1) * rows * row_bytes].iter_mut().enumerate() {
                *b = seed.wrapping_add((j * 11 + j / 23) as u8);
            }
        }
        let scale = if q8 { 0x3880_u16 } else { 0x3a80_u16 };
        let scales = scale.to_le_bytes().repeat(256 * rows * groups);
        let biases = 0xbc40_u16.to_le_bytes().repeat(256 * rows * groups);
        add(&format!("{base}.weight"), "U32", &[256, rows, row_bytes / 4], &codes);
        add(&format!("{base}.scales"), "BF16", &[256, rows, groups], &scales);
        add(&format!("{base}.biases"), "BF16", &[256, rows, groups], &biases);
    }
    let mut hdr = Value::Object(header).to_string();
    while !hdr.len().is_multiple_of(8) { hdr.push(' '); }
    let mut st_bytes = (hdr.len() as u64).to_le_bytes().to_vec();
    st_bytes.extend_from_slice(hdr.as_bytes());
    st_bytes.extend_from_slice(&data);
    fs::write(f.0.join("model.safetensors"), &st_bytes).unwrap();

    // Prime past the 16-block (64-token) QSA sparse threshold so sparse QSA + sorted bitmap + NAX scorer run!
    let prefix: Vec<u32> = (0..80).map(|i| ((i * 3 + i / 5) % 8) as u32).collect();
    let tail: Vec<u32> = vec![0, 1, 2, 3, 4, 5, 6, 7];

    // 1) Serial count=1 ground truth.
    let mut ref_ckpt = f.open();
    ref_ckpt.set_kv_fp16(true);
    ref_ckpt.set_shared_cache_bytes(256 << 20);
    if !q8 { ref_ckpt.set_expert_cache_bytes(512 << 20).unwrap(); }
    let mut ref_dec = ref_ckpt.decoder().unwrap();
    let _ = serial_prompt(&mut ref_dec, &prefix);
    let mut want_logits = Vec::new();
    for &tok in &tail {
        want_logits.push(ref_dec.step(tok).unwrap());
    }

    if q8 {
        let mut warm = f.open();
        warm.set_kv_fp16(true);
        warm.set_shared_cache_bytes(256 << 20);
        warm.set_expert_cache_bytes(1024 << 20).unwrap();
        assert_eq!(warm.prewarm_experts(), 3);
        let reads = warm.expert_stats().unwrap().bytes_read;
        check_q8_prefill_tiles(&warm, &prefix, &tail);
        for span in 1..=tail.len() {
            let mut dec = warm.decoder().unwrap();
            dec.advance(&prefix).unwrap();
            let before = warm.metal_waits();
            let got = dec.prefill(&tail[..span]).unwrap();
            assert_eq!(warm.metal_waits() - before, 2, "q8 span {span} fell back");
            assert_eq!(dec.position(), Some(prefix.len() + span));
            let want = &want_logits[span - 1];
            assert_eq!(got.len(), want.len());
            for (a, b) in got.iter().zip(want) {
                assert!((a - b).abs() < 3e-2, "q8 span {span}: {got:?} vs {want:?}");
            }
            assert_eq!(warm.expert_stats().unwrap().bytes_read, reads);
        }
        return;
    }

    // 2) Batched spans count = 2, 3, 4, 5, 6, 7, 8 via verify-size chunks (Lo, Mid, Hi/NAX64!).
    for span in [2usize, 3, 4, 5, 6, 7, 8] {
        let mut warm = f.open();
        warm.set_kv_fp16(true);
        warm.set_shared_cache_bytes(256 << 20);
        warm.set_expert_cache_bytes(512 << 20).unwrap();
        let mut dec = warm.decoder().unwrap();
        let _ = dec.prefill(&prefix).unwrap();
        let got = dec.prefill(&tail[..span]).unwrap();
        let err = got.iter().zip(&want_logits[span - 1]).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(
            err < 3e-2,
            "MoE 512 indirect/NAX64 + QSA-NAX mismatch at span={span}: err={err}, got={got:?}, want={:?}",
            want_logits[span - 1]
        );
        // Repeat warm resident_paired_down_nax (span == 8) to catch threadgroup-memory races.
        if span == 8 {
            let mut warm_ref: Option<Vec<f32>> = None;
            for r in 0..5 {
                let mut dec2 = warm.decoder().unwrap();
                let _ = dec2.prefill(&prefix).unwrap();
                let got2 = dec2.prefill(&tail[..span]).unwrap();
                if let Some(ref first_warm) = warm_ref {
                    assert_eq!(&got2, first_warm, "warm resident_paired_down_nax diverged on repeat {r}");
                } else {
                    warm_ref = Some(got2);
                }
            }
        }
    }

    // 3) Batched prefill (>= 256 tokens) must be bit-identical across cold (multi-group miss),
    //    partial (hit + miss overlap), and fully warm (single-group) expert cache states!
    let long_prompt: Vec<u32> = (0..264).map(|i| ((i * 5 + i / 3) % 8) as u32).collect();
    let mut c_det = f.open();
    c_det.set_kv_fp16(true);
    c_det.set_shared_cache_bytes(256 << 20);
    c_det.set_expert_cache_bytes(512 << 20).unwrap();
    // Cold (0 hits -> multi-group miss chunks via prefill_moe_rank_store/combine)
    let cold_long = c_det.decoder().unwrap().prefill(&long_prompt).unwrap();
    // Fully warm (all hits -> single-group prefill_moe_wave_add)
    let warm_long = c_det.decoder().unwrap().prefill(&long_prompt).unwrap();
    // Partial (reset cache, warm a subset via short prefix, then run full prompt -> hit+miss overlap!)
    c_det.set_expert_cache_bytes(512 << 20).unwrap();
    let _ = c_det.decoder().unwrap().prefill(&tail).unwrap();
    let partial_long = c_det.decoder().unwrap().prefill(&long_prompt).unwrap();
    assert_eq!(cold_long, warm_long, "cold vs warm batched prefill diverged");
    assert_eq!(partial_long, warm_long, "partial-overlap vs warm batched prefill diverged");
}

#[test]
fn qwen4_tree_verify_matches_serial() {
    // Part A: Small PLE + GQA + routed MoE fixture AND small GQA + DeltaNet (dk=2) + packed routed MoE fixture
    // across both FP16 KV and INT8 KV (tests delta_conv_tree, delta_update_tree, gqa_prepare_tree,
    // gqa_tree_attn, ple_conv_add_tree, ple_tree_compact, gqa_tree_compact, delta_repair).
    for kv_mode in [inferrax::KvCacheMode::Fp16, inferrax::KvCacheMode::Int8] {
    for (label_base, f) in [("ple_gqa", Fixture::build(true, true)), ("delta2_gqa", Fixture::packed(true, false))] {
        let label = format!("{label_base}/{kv_mode:?}");
        let mut ckpt = f.open();
        ckpt.set_shared_cache_bytes(4 << 20);
        ckpt.set_expert_cache_bytes(1 << 20).unwrap();
        ckpt.set_kv_cache(kv_mode);
        let prompt = [0u32, 1, 0, 1, 1, 0];
        let mut serial = ckpt.decoder().unwrap();
        let mut logits = serial_prompt(&mut serial, &prompt);
        let mut expected = Vec::new();
        for _ in 0..10 {
            let tok = greedy_token(&logits).unwrap();
            expected.push(tok);
            logits = serial.step(tok).unwrap();
        }
        // Build trees whose winning branch matches expected[1..] at various shapes/branches.
        let root = expected[0];
        let wrong = |t: u32| (t + 1) % 2;
        let trees: Vec<(&str, Vec<u32>, Vec<i8>, usize)> = vec![
            // Root only (0 drafts accepted)
            (
                "root_only",
                vec![root, wrong(expected[1]), wrong(expected[1]), 0, 1, 0, 1, 0],
                vec![-1, 0, 0, 1, 1, 2, 2, 3],
                1,
            ),
            // Branch 0 deep accept (3 drafts accepted: indices 0 -> 1 -> 3 -> 5)
            (
                "branch0_deep",
                vec![root, expected[1], wrong(expected[1]), expected[2], wrong(expected[2]), expected[3], 0, 1],
                vec![-1, 0, 0, 1, 1, 3, 2, 2],
                4,
            ),
            // Non-contiguous Branch 1 deep accept (3 drafts accepted: indices 0 -> 2 -> 6 -> 7)
            (
                "branch1_deep",
                vec![root, wrong(expected[1]), expected[1], 0, 1, wrong(expected[2]), expected[2], expected[3]],
                vec![-1, 0, 0, 1, 1, 2, 2, 6],
                4,
            ),
            // 16-node wide+deep tree accepting non-contiguous branch (indices 0 -> 3 -> 8 -> 12 -> 15)
            (
                "16node_branch2",
                vec![
                    root,
                    wrong(expected[1]), wrong(expected[1]), expected[1],
                    0, 1, 0, wrong(expected[2]), expected[2],
                    0, 1, wrong(expected[3]), expected[3],
                    0, wrong(expected[4]), expected[4],
                ],
                vec![
                    -1,
                    0, 0, 0,
                    1, 1, 2, 3, 3,
                    4, 7, 8, 8,
                    9, 12, 12,
                ],
                5,
            ),
        ];
        for (name, tree_tokens, parents, want_emitted) in trees {
            let mut dec = ckpt.decoder().unwrap();
            let _ = dec.prefill(&prompt).unwrap();
            let emitted = dec.verify_tree_greedy(&tree_tokens, &parents).unwrap();
            assert_eq!(emitted.len(), want_emitted, "{label}/{name}: emitted={emitted:?}, expected={expected:?}");
            assert_eq!(&emitted[..], &expected[1..1 + want_emitted], "{label}/{name}: emitted mismatch");
            // Continue 4 more serial steps and compare exact logits against a fresh serial decoder!
            let mut ref_dec = ckpt.decoder().unwrap();
            let _ = serial_prompt(&mut ref_dec, &prompt);
            let mut ref_tok = root;
            for _ in 0..want_emitted {
                let l = ref_dec.step(ref_tok).unwrap();
                ref_tok = greedy_token(&l).unwrap();
            }
            let mut cur_tok = *emitted.last().unwrap();
            assert_eq!(cur_tok, ref_tok, "{label}/{name}: post-tree anchor mismatch");
            for step in 0..4 {
                let got_l = dec.step(cur_tok).unwrap();
                let want_l = ref_dec.step(cur_tok).unwrap();
                let err = got_l.iter().zip(&want_l).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                assert!(err < 1e-4, "{label}/{name} post-tree step {step}: max_err={err}, got={got_l:?}, want={want_l:?}");
                cur_tok = greedy_token(&got_l).unwrap();
                assert_eq!(cur_tok, greedy_token(&want_l).unwrap(), "{label}/{name} post-tree token mismatch at step {step}");
            }
        }
    }
    }

    // Part B: Production-shape 2-layer fixture (Layer 0: DeltaNet dk=128/dv=128/conv=4,
    // Layer 1: QSA dk=256/G=8/FP16-KV/indexer_n_heads=16/budget=16/R=4, both with 256x512 k=8 3-bucket MoE)
    // exercising delta_all_head_tree, gqa_qsa_sparse_split_sram, qsa_union_verify_blocks (16-bit bitmap),
    // resident_select_match_256 (count=16), resident_gate_up_hi_dyn, resident_down_4_hi_dyn, and emlx_tree_accept!
    {
        let f = Fixture::build(false, true);
        let mut cfg: Value = serde_json::from_slice(&fs::read(f.0.join("config.json")).unwrap()).unwrap();
        let t = &mut cfg["text_config"];
        t["vocab_size"] = json!(8);
        t["hidden_size"] = json!(2048);
        t["moe_intermediate_size"] = json!(512);
        t["shared_expert_intermediate_size"] = json!(512);
        t["num_attention_heads"] = json!(8);
        t["num_key_value_heads"] = json!(1);
        t["head_dim"] = json!(256);
        t["linear_num_key_heads"] = json!(2);
        t["linear_num_value_heads"] = json!(4);
        t["linear_key_head_dim"] = json!(128);
        t["linear_value_head_dim"] = json!(128);
        t["linear_conv_kernel_dim"] = json!(4);
        t["num_experts"] = json!(256);
        t["num_experts_per_tok"] = json!(8);
        t["num_hidden_layers"] = json!(2);
        t["indexer_n_heads"] = json!(16);
        t["indexer_kv_heads"] = json!(1);
        t["indexer_head_dim"] = json!(128);
        t["indexer_budget"] = json!(16);
        t["indexer_compress_ratio"] = json!(4);
        t["max_position_embeddings"] = json!(256);
        t["layer_types"] = json!(["linear_attention", "indexed_attention"]);
        t["rope_parameters"] = json!({"rope_theta": 10000.0, "partial_rotary_factor": 0.25});
        cfg["quantization"] = json!({"bits": 4, "group_size": 64, "mode": "affine"});
        fs::write(f.0.join("config.json"), cfg.to_string()).unwrap();

        let mut header = serde_json::Map::new();
        let mut data = Vec::new();
        let mut add = |name: &str, dtype: &str, shape: &[usize], bytes: &[u8]| {
            let start = data.len();
            data.extend_from_slice(bytes);
            header.insert(
                format!("language_model.{name}"),
                json!({"dtype": dtype, "shape": shape, "data_offsets": [start, data.len()]}),
            );
        };
        let add_f32 = |add: &mut dyn FnMut(&str, &str, &[usize], &[u8]), name: &str, shape: &[usize], vals: &[f32]| {
            assert_eq!(shape.iter().product::<usize>(), vals.len(), "{name}");
            let bytes: Vec<u8> = vals.iter().flat_map(|x| x.to_le_bytes()).collect();
            add(name, "F32", shape, &bytes);
        };
        let add_u4 = |add: &mut dyn FnMut(&str, &str, &[usize], &[u8]), base: &str, rows: usize, cols: usize, seed: usize| {
            let codes: Vec<u8> = (0..rows * (cols / 2))
                .map(|i| ((i.wrapping_mul(17 + seed) ^ (i / 29) ^ (seed * 31)) & 0xff) as u8)
                .collect();
            let groups = cols / 64;
            let scales: Vec<u8> = (0..rows * groups)
                .flat_map(|g| ((0x3900u16 + ((g + seed) % 7) as u16 * 8) as u16).to_le_bytes())
                .collect();
            let biases: Vec<u8> = (0..rows * groups)
                .flat_map(|g| ((0xbb00u16 + ((g + seed) % 5) as u16 * 8) as u16).to_le_bytes())
                .collect();
            add(&format!("{base}.weight"), "U32", &[rows, cols / 8], &codes);
            add(&format!("{base}.scales"), "BF16", &[rows, groups], &scales);
            add(&format!("{base}.biases"), "BF16", &[rows, groups], &biases);
        };

        let mut emb = Vec::with_capacity(8 * 2048);
        for tok in 0..8usize {
            for c in 0..2048usize {
                let sgn = if ((tok * 5 + c) % 3) == 0 { -1.0 } else { 1.0 };
                emb.push(sgn * (((tok * 19 + c * 7) % 13 + 1) as f32) * 0.04);
            }
        }
        add_f32(&mut add, "model.embed_tokens.weight", &[8, 2048], &emb);
        add_f32(&mut add, "lm_head.weight", &[8, 2048], &emb);
        add_f32(&mut add, "model.hyper_connection_mixer.hc_norm.weight", &[8192], &[0.0; 8192]);
        let down: Vec<f32> = (0..64 * 8192).map(|i| (((i * 7) % 11) as f32 - 5.0) * 0.0002).collect();
        let up: Vec<f32> = (0..8192 * 64).map(|i| (((i * 5) % 9) as f32 - 4.0) * 0.0005).collect();
        add_f32(&mut add, "model.hyper_connection_mixer.input_mix_weight_down.weight", &[64, 8192], &down);
        add_f32(&mut add, "model.hyper_connection_mixer.input_mix_weight_up.weight", &[8192, 64], &up);

        for li in 0..2usize {
            let layer = format!("model.layers.{li}");
            for (si, suffix) in ["attn_hyper_connection", "mlp_hyper_connection"].into_iter().enumerate() {
                let base = format!("{layer}.{suffix}");
                add_f32(&mut add, &format!("{base}.hc_norm.weight"), &[8192], &[0.0; 8192]);
                add_u4(&mut add, &format!("{base}.input_mix_weight_down"), 64, 8192, 1 + li * 6 + si * 3);
                add_u4(&mut add, &format!("{base}.input_mix_weight_up"), 8192, 64, 2 + li * 6 + si * 3);
                add_u4(&mut add, &format!("{base}.block_inject_weight"), 4, 8192, 3 + li * 6 + si * 3);
            }
            if li == 0 {
                let qkv_w: Vec<f32> = (0..1024 * 2048).map(|i| (((i * 13 + i / 31) % 19) as f32 - 9.0) * 0.002).collect();
                let z_w: Vec<f32> = (0..512 * 2048).map(|i| (((i * 11 + i / 23) % 17) as f32 - 8.0) * 0.002).collect();
                let b_w: Vec<f32> = (0..4 * 2048).map(|i| (((i * 7 + i / 13) % 15) as f32 - 7.0) * 0.003).collect();
                let a_w: Vec<f32> = (0..4 * 2048).map(|i| (((i * 5 + i / 19) % 13) as f32 - 6.0) * 0.003).collect();
                let o_w: Vec<f32> = (0..2048 * 512).map(|i| (((i * 17 + i / 29) % 17) as f32 - 8.0) * 0.002).collect();
                add_f32(&mut add, &format!("{layer}.linear_attn.in_proj_qkv.weight"), &[1024, 2048], &qkv_w);
                add_f32(&mut add, &format!("{layer}.linear_attn.in_proj_z.weight"), &[512, 2048], &z_w);
                add_f32(&mut add, &format!("{layer}.linear_attn.in_proj_b.weight"), &[4, 2048], &b_w);
                add_f32(&mut add, &format!("{layer}.linear_attn.in_proj_a.weight"), &[4, 2048], &a_w);
                add_f32(&mut add, &format!("{layer}.linear_attn.out_proj.weight"), &[2048, 512], &o_w);
                let conv_w: Vec<f32> = (0..1024 * 4).map(|i| (((i * 3) % 7) as f32 - 3.0) * 0.08).collect();
                add_f32(&mut add, &format!("{layer}.linear_attn.conv1d.weight"), &[1024, 4, 1], &conv_w);
                add_f32(&mut add, &format!("{layer}.linear_attn.dt_bias"), &[4], &[-0.5, -0.2, 0.1, 0.4]);
                add_f32(&mut add, &format!("{layer}.linear_attn.A_log"), &[4], &[-1.2, -0.8, -0.4, 0.2]);
                add_f32(&mut add, &format!("{layer}.linear_attn.norm.weight"), &[128], &[1.0; 128]);
            } else {
                for name in ["q", "k"] {
                    add_f32(&mut add, &format!("{layer}.self_attn.{name}_norm.weight"), &[256], &[0.0; 256]);
                }
                for (name, rows, cols) in [("q", 4096, 2048), ("k", 256, 2048), ("v", 256, 2048), ("o", 2048, 2048)] {
                    let vals: Vec<f32> = (0..rows * cols).map(|i| (((i * 13 + i / 37) % 17) as f32 - 8.0) * 0.0015).collect();
                    add_f32(&mut add, &format!("{layer}.self_attn.{name}_proj.weight"), &[rows, cols], &vals);
                }
                let idx_w: Vec<f32> = (0..(17 * 128) * 2048).map(|i| ((((i * 29 + i / 17) % 23) as f32) - 11.0) * 0.003).collect();
                add_f32(&mut add, &format!("{layer}.self_attn.indexer.index_qk_proj.weight"), &[17 * 128, 2048], &idx_w);
                let qnw: Vec<f32> = (0..128).map(|i| (i as f32 - 64.0) * 0.002).collect();
                let knw: Vec<f32> = (0..128).map(|i| (64.0 - i as f32) * 0.002).collect();
                add_f32(&mut add, &format!("{layer}.self_attn.indexer.q_layernorm.weight"), &[128], &qnw);
                add_f32(&mut add, &format!("{layer}.self_attn.indexer.k_layernorm.weight"), &[128], &knw);
            }
            // Biased router so count=16 drives hot experts with cnt=9..16 (exercises hi_dyn!) + cold cnt=1..4.
            let router: Vec<f32> = (0..256 * 2048).map(|i| {
                let e = i / 2048;
                let base = if e < 4 { 0.05 } else { 0.0 };
                base + ((((e * 31 + (i % 2048) * 7 + li) % 19) as f32) - 9.0) * 0.002
            }).collect();
            add_f32(&mut add, &format!("{layer}.mlp.gate.weight"), &[256, 2048], &router);
            add_f32(&mut add, &format!("{layer}.mlp.shared_expert_gate.weight"), &[1, 2048], &[0.002; 2048]);
            for (pi, (name, rows, cols)) in [("gate", 512usize, 2048usize), ("up", 512, 2048), ("down", 2048, 512)].into_iter().enumerate() {
                add_u4(&mut add, &format!("{layer}.mlp.shared_expert.{name}_proj"), rows, cols, 10 + li * 4 + pi);
            }
            for (pi, (name, rows, cols)) in [("gate", 512usize, 2048usize), ("up", 512, 2048), ("down", 2048, 512)].into_iter().enumerate() {
                let base = format!("{layer}.mlp.switch_mlp.{name}_proj");
                let row_bytes = (cols / 8) * 4;
                let groups = cols / 64;
                let mut codes = vec![0u8; 256 * 512 * row_bytes];
                let total_rows = rows;
                codes.resize(256 * total_rows * row_bytes, 0);
                for e in 0..256usize {
                    let seed = (e * 29 + pi * 41 + li * 7 + 3) as u8;
                    for (j, b) in codes[e * total_rows * row_bytes..(e + 1) * total_rows * row_bytes].iter_mut().enumerate() {
                        *b = seed.wrapping_add((j * 11 + j / 23) as u8);
                    }
                }
                let scales = 0x3a80_u16.to_le_bytes().repeat(256 * total_rows * groups);
                let biases = 0xbc40_u16.to_le_bytes().repeat(256 * total_rows * groups);
                add(&format!("{base}.weight"), "U32", &[256, total_rows, cols / 8], &codes);
                add(&format!("{base}.scales"), "BF16", &[256, total_rows, groups], &scales);
                add(&format!("{base}.biases"), "BF16", &[256, total_rows, groups], &biases);
            }
        }
        let mut hdr = Value::Object(header).to_string();
        while !hdr.len().is_multiple_of(8) { hdr.push(' '); }
        let mut st_bytes = (hdr.len() as u64).to_le_bytes().to_vec();
        st_bytes.extend_from_slice(hdr.as_bytes());
        st_bytes.extend_from_slice(&data);
        fs::write(f.0.join("model.safetensors"), &st_bytes).unwrap();

        // 78 tokens -> pos0 = 78 (mod 4 == 2), so accepting >= 2 tokens crosses a QSA R=4 block
        // boundary (78..82 -> block 19 completed -> exercises qsa_pool_blocks inside emlx_tree_accept!)
        // AND > 64 tokens so sparse QSA top-K + union bitmap + sparse split SRAM all execute!
        let prefix: Vec<u32> = (0..78).map(|i| ((i * 5 + i / 3 + (i % 7)) % 8) as u32).collect();

        let mut ckpt = f.open();
        ckpt.set_kv_fp16(true);
        ckpt.set_shared_cache_bytes(256 << 20);
        ckpt.set_expert_cache_bytes(512 << 20).unwrap();

        // Warm all 256 experts? Just run serial reference first (which also warms resident experts).
        let mut serial = ckpt.decoder().unwrap();
        let mut ref_logits = serial_prompt(&mut serial, &prefix);
        let mut expected = Vec::new();
        let mut serial_step_logits = Vec::new();
        for _ in 0..11 {
            let tok = greedy_token(&ref_logits).unwrap();
            expected.push(tok);
            ref_logits = serial.step(tok).unwrap();
            serial_step_logits.push(ref_logits.clone());
        }
        let root = expected[0];
        let wrong = |t: u32, off: u32| (t + off) % 8;

        // Test 16-node trees accepting:
        // 1) Root only (length 1)
        // 2) Branch 0 deep (length 5 -> crosses QSA block boundary 78->83)
        // 3) Non-contiguous Branch 1 deep (0 -> 2 -> 7 -> 11 -> 15 -> crosses QSA block boundary 78->83)
        // 4) Non-contiguous Branch 2 length 3 (0 -> 3 -> 9 -> crosses QSA block boundary 78->81)
        let cases: Vec<(&str, Vec<u32>, Vec<i8>, usize)> = vec![
            (
                "prod16_root_only",
                vec![
                    root,
                    wrong(expected[1], 1), wrong(expected[1], 2), wrong(expected[1], 3),
                    0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3,
                ],
                vec![-1, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 5, 6, 7, 8, 9],
                1,
            ),
            (
                "prod16_branch0_len5",
                vec![
                    root,
                    expected[1], wrong(expected[1], 1), wrong(expected[1], 2),
                    expected[2], wrong(expected[2], 1), 0, 1,
                    expected[3], wrong(expected[3], 1), 2, 3,
                    expected[4], wrong(expected[4], 1), 4, 5,
                ],
                vec![-1, 0, 0, 0, 1, 1, 2, 3, 4, 4, 6, 7, 8, 8, 10, 11],
                5,
            ),
            (
                "prod16_branch1_noncontig_len5",
                vec![
                    root,
                    wrong(expected[1], 1), expected[1], wrong(expected[1], 2),
                    0, 1, wrong(expected[2], 1), expected[2],
                    2, 3, wrong(expected[3], 1), expected[3],
                    4, 5, wrong(expected[4], 1), expected[4],
                ],
                vec![-1, 0, 0, 0, 1, 1, 2, 2, 3, 3, 7, 7, 4, 6, 11, 11],
                5,
            ),
            (
                "prod16_branch2_len3",
                vec![
                    root,
                    wrong(expected[1], 1), wrong(expected[1], 2), expected[1],
                    0, 1, 2, 3, wrong(expected[2], 1), expected[2],
                    4, 5, 6, 7, wrong(expected[3], 1), wrong(expected[3], 2),
                ],
                vec![-1, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 5, 6, 7, 9, 9],
                3,
            ),
        ];

        for (name, tree_tokens, parents, want_emitted) in cases {
            let mut dec = ckpt.decoder().unwrap();
            let _ = dec.prefill(&prefix).unwrap();
            // Run once to warm any cold experts, then repeat on fresh decoder to hit full resident GPU path!
            let emitted = dec.verify_tree_greedy(&tree_tokens, &parents).unwrap();
            assert_eq!(emitted.len(), want_emitted, "{name}: emitted={emitted:?}, expected={expected:?}");
            assert_eq!(&emitted[..], &expected[1..1 + want_emitted], "{name}: emitted mismatch");

            // Continue 5 serial steps after tree compaction + qsa_pool_blocks and compare exact logits!
            let mut cur_tok = *emitted.last().unwrap();
            for step in 0..5 {
                let got_l = dec.step(cur_tok).unwrap();
                let want_l = &serial_step_logits[want_emitted + step];
                let err = got_l.iter().zip(want_l).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                assert!(
                    err < 5e-2,
                    "{name} post-tree step {step} logit mismatch: max_err={err}, got={got_l:?}, want={want_l:?}"
                );
                let got_tok = greedy_token(&got_l).unwrap();
                let want_tok = greedy_token(want_l).unwrap();
                assert_eq!(got_tok, want_tok, "{name} post-tree token mismatch at step {step}");
                cur_tok = got_tok;
            }
        }
    }
}

#[test]
fn qwen4_concurrent_shared_prefix_clones_warm_and_coalesces_cold() {
    // Regression test for Issue #15 Finding 2:
    // 4 concurrent requests sharing a >= 512-token prefix must:
    //  1) Cold wave: coalesce into 1 leader prefill of the shared prefix + GPU blit-clones
    //     for the 3 deferred peers (matching independent fresh decoders bit-for-bit).
    //  2) Warm wave: clone the warm prefix cache entry for all 4 simultaneous requests
    //     instead of popping it exclusively for request 1.
    let f = Fixture::with_bad_token(true, false, 0.5);
    // Raise max_position_embeddings above 600 so we exercise the >= 512-token coalescing path.
    let cfg_path = f.0.join("config.json");
    let mut cfg: Value = serde_json::from_str(&fs::read_to_string(&cfg_path).unwrap()).unwrap();
    cfg["text_config"]["max_position_embeddings"] = json!(1024);
    cfg["text_config"]["indexer_budget"] = json!(1024);
    fs::write(&cfg_path, cfg.to_string()).unwrap();

    let ckpt = f.open();
    let shared_prefix: Vec<u32> = (0..540).map(|i| ((i * 3 + (i / 11)) % 3) as u32).collect();
    let suffixes: [Vec<u32>; 4] = [
        vec![0, 1, 2, 0],
        vec![1, 2, 0, 1],
        vec![2, 0, 1, 2],
        vec![0, 2, 1, 0],
    ];
    let prompts: Vec<Vec<u32>> = suffixes
        .iter()
        .map(|suf| {
            let mut p = shared_prefix.clone();
            p.extend_from_slice(suf);
            p
        })
        .collect();

    // Ground-truth outputs from independent fresh decoders.
    let mut expected: Vec<Vec<u32>> = Vec::new();
    for p in &prompts {
        let mut d = ckpt.decoder().unwrap();
        let mut l = d.prefill(p).unwrap();
        let mut out = Vec::new();
        for _ in 0..4 {
            let t = greedy_token(&l).unwrap();
            out.push(t);
            l = d.step(t).unwrap();
        }
        expected.push(out);
    }

    let mut sched = Scheduler::new(&ckpt, 4, 256).unwrap();
    sched.set_prefix_cache_capacity(4);

    // Wave 1 (cold): submit all 4 simultaneously -> req 0 is leader, reqs 1..3 defer & coalesce.
    for (i, p) in prompts.iter().enumerate() {
        sched.submit(&format!("cold-{i}"), p.clone(), 4).unwrap();
    }
    let mut cold_out: [Vec<u32>; 4] = Default::default();
    for _ in 0..200 {
        if sched.is_empty() { break; }
        for ev in sched.tick().unwrap() {
            assert!(ev.error.is_none(), "unexpected error on {}: {:?}", ev.id, ev.error);
            if let Some(tok) = ev.token {
                let idx: usize = ev.id.strip_prefix("cold-").unwrap().parse().unwrap();
                cold_out[idx].push(tok);
            }
        }
    }
    assert!(sched.is_empty());
    for i in 0..4 {
        assert_eq!(cold_out[i], expected[i], "cold coalesced output mismatch for peer {i}");
    }

    // Wave 2 (warm): submit 4 more requests sharing the same 540-token prefix simultaneously.
    // All 4 must hit the warm prefix cache via GPU state cloning (cached_tokens >= 540).
    let warm_suffixes: [Vec<u32>; 4] = [
        vec![1, 0, 2, 1],
        vec![2, 1, 0, 2],
        vec![0, 1, 1, 2],
        vec![2, 2, 0, 1],
    ];
    let mut warm_expected = Vec::new();
    for suf in &warm_suffixes {
        let mut p = shared_prefix.clone();
        p.extend_from_slice(suf);
        let mut d = ckpt.decoder().unwrap();
        let mut l = d.prefill(&p).unwrap();
        let mut out = Vec::new();
        for _ in 0..3 {
            let t = greedy_token(&l).unwrap();
            out.push(t);
            l = d.step(t).unwrap();
        }
        warm_expected.push((p, out));
    }
    for (i, (p, _)) in warm_expected.iter().enumerate() {
        let hit = sched.submit_with_checkpoints(&format!("warm-{i}"), p.clone(), 3, &[]).unwrap();
        assert!(
            hit.cached_tokens >= 540,
            "warm concurrent peer {i} should hit cloned prefix >= 540, got {}",
            hit.cached_tokens
        );
    }
    let mut warm_out: [Vec<u32>; 4] = Default::default();
    for _ in 0..200 {
        if sched.is_empty() { break; }
        for ev in sched.tick().unwrap() {
            assert!(ev.error.is_none(), "unexpected error on {}: {:?}", ev.id, ev.error);
            if let Some(tok) = ev.token {
                let idx: usize = ev.id.strip_prefix("warm-").unwrap().parse().unwrap();
                warm_out[idx].push(tok);
            }
        }
    }
    assert!(sched.is_empty());
    for i in 0..4 {
        assert_eq!(warm_out[i], warm_expected[i].1, "warm cloned output mismatch for peer {i}");
    }
}

#[test]
fn qwen4_active_decoding_leader_clones_and_preserves_all_four_cache_snapshots() {
    // Regression test for Issue #15 Finding 2 follow-up:
    // 1) When a cold leader finishes its single-chunk prefill and enters active decoding
    //    BEFORE queued peers arrive (still in `self.sequences`, not yet in `prefix_cache`),
    //    the peers must still GPU-clone the active leader's shared prefix snapshot instead
    //    of missing cache and re-prefilling from scratch.
    // 2) After 4 concurrent requests complete into a 4-entry prefix cache, `trim_cache_snapshots`
    //    must preserve anchor snapshots on ALL 4 entries (not wipe entries 0..1).
    let f = Fixture::with_bad_token(true, false, 0.5);
    let cfg_path = f.0.join("config.json");
    let mut cfg: Value = serde_json::from_str(&fs::read_to_string(&cfg_path).unwrap()).unwrap();
    cfg["text_config"]["max_position_embeddings"] = json!(1024);
    cfg["text_config"]["indexer_budget"] = json!(1024);
    fs::write(&cfg_path, cfg.to_string()).unwrap();

    let ckpt = f.open();
    let shared_prefix: Vec<u32> = (0..540).map(|i| ((i * 3 + (i / 11)) % 3) as u32).collect();
    let suffixes: [Vec<u32>; 4] = [
        vec![0, 1, 2, 0],
        vec![1, 2, 0, 1],
        vec![2, 0, 1, 2],
        vec![0, 2, 1, 0],
    ];
    let prompts: Vec<Vec<u32>> = suffixes
        .iter()
        .map(|suf| {
            let mut p = shared_prefix.clone();
            p.extend_from_slice(suf);
            p
        })
        .collect();

    let mut expected: Vec<Vec<u32>> = Vec::new();
    for p in &prompts {
        let mut d = ckpt.decoder().unwrap();
        let mut l = d.prefill(p).unwrap();
        let mut out = Vec::new();
        for _ in 0..4 {
            let t = greedy_token(&l).unwrap();
            out.push(t);
            l = d.step(t).unwrap();
        }
        expected.push(out);
    }

    // Large token budget (> 544) so leader finishes full prefill in ONE tick and enters decode.
    let mut sched = Scheduler::new(&ckpt, 4, 1024).unwrap();
    sched.set_prefix_cache_capacity(4);

    // Submit leader alone with semantic checkpoint at 540 and tick ONCE -> leader is now decoding!
    sched.submit_with_checkpoints("late-0", prompts[0].clone(), 4, &[540]).unwrap();
    let mut outs: [Vec<u32>; 4] = Default::default();
    for ev in sched.tick().unwrap() {
        assert!(ev.error.is_none());
        if let Some(tok) = ev.token {
            outs[0].push(tok);
        }
    }
    assert_eq!(outs[0].len(), 1, "leader must have finished prefill and entered decode");

    // Now submit peers 1..3 while leader 0 is actively decoding (not yet in prefix_cache).
    for i in 1..4 {
        let hit = sched
            .submit_with_checkpoints(&format!("late-{i}"), prompts[i].clone(), 4, &[540])
            .unwrap();
        assert_eq!(
            hit.cached_tokens, 540,
            "peer {i} must GPU-clone active decoding leader's 540-token snapshot"
        );
    }

    for _ in 0..100 {
        if sched.is_empty() { break; }
        for ev in sched.tick().unwrap() {
            assert!(ev.error.is_none(), "unexpected error on {}: {:?}", ev.id, ev.error);
            if let Some(tok) = ev.token {
                let idx: usize = ev.id.strip_prefix("late-").unwrap().parse().unwrap();
                outs[idx].push(tok);
            }
        }
    }
    assert!(sched.is_empty());
    for i in 0..4 {
        assert_eq!(outs[i], expected[i], "active-leader cloned output mismatch for peer {i}");
    }

    // Now submit 4 warm requests with distinct suffixes matching entries across the full 4-entry
    // cache; all 4 must hit >= 540 cached tokens because `trim_cache_snapshots` preserves anchors.
    for i in 0..4 {
        let mut p = shared_prefix.clone();
        p.extend_from_slice(&[2, (i as u32) % 3, 1, 2]);
        let hit = sched
            .submit_with_checkpoints(&format!("warm4-{i}"), p, 2, &[540])
            .unwrap();
        assert!(
            hit.cached_tokens >= 540,
            "warm request {i} should hit preserved snapshot >= 540, got {}",
            hit.cached_tokens
        );
    }
}

#[test]
fn qwen4_qsa_tree_accept_offset_and_deterministic_topk() {
    // Regression test for Issue #44:
    // Exact production Qwen4 shapes (`width=2048, nq=8, nk=1, dk=256, indexer_n_heads=4,
    // indexer_head_dim=128, compress_ratio=4, block_topk=4`) exercising `qsa_score_blocks_nax`,
    // `qsa_topk_blocks`, `qsa_union_verify_blocks`, `gqa_qsa_sparse_split_nax`, `gqa_tree_compact`,
    // and `qsa_pool_blocks` across BOTH FP16 and INT8 KV cache:
    //  1) 3 consecutive multi-step `verify_tree_greedy` rounds with near-zero `k_layernorm`
    //     weights (`1 + w`) must match the serial single-step oracle across generated blocks.
    //  2) Single-token QSA sparse attention must be bit-exact deterministic even under ties.
    let dir = std::env::temp_dir().join(format!("emlx-qwen4-qsa-issue44-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let f = Fixture(dir);
    let cfg = r#"{
        "model_type": "qwen4_moe",
        "quantization": {"bits": 4, "group_size": 64, "mode": "affine"},
        "text_config": {
            "model_type": "qwen4_moe_text",
            "vocab_size": 8,
            "hidden_size": 2048,
            "hc_count": 4,
            "attn_output_gate": true,
            "tie_word_embeddings": false,
            "eos_token_id": 7,
            "intermediate_size": 512,
            "moe_intermediate_size": 512,
            "shared_expert_intermediate_size": 512,
            "num_attention_heads": 8,
            "num_key_value_heads": 1,
            "head_dim": 256,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "num_experts": 256,
            "num_experts_per_tok": 8,
            "num_hidden_layers": 2,
            "indexer_n_heads": 4,
            "indexer_kv_heads": 1,
            "indexer_head_dim": 128,
            "indexer_budget": 16,
            "indexer_compress_ratio": 4,
            "max_position_embeddings": 256,
            "rms_norm_eps": 1e-6,
            "layer_types": ["linear_attention", "indexed_attention"],
            "ple_layer_ids": [],
            "ngram_size": 2,
            "heads_per_ngram": 1,
            "ple_embed_dim": 4,
            "split_ngram_parts": 1,
            "ple_conv_kernel_size": 2,
            "rope_parameters": {"rope_theta": 10000.0, "partial_rotary_factor": 0.25}
        }
    }"#;
    fs::write(f.0.join("config.json"), cfg).unwrap();
    fs::write(f.0.join("generation_config.json"), r#"{"eos_token_id":[]}"#).unwrap();

    let mut header = serde_json::Map::new();
    let mut data = Vec::new();
    let mut add = |name: &str, dtype: &str, shape: &[usize], bytes: &[u8]| {
        let start = data.len();
        data.extend_from_slice(bytes);
        header.insert(
            format!("language_model.{name}"),
            json!({"dtype": dtype, "shape": shape, "data_offsets": [start, data.len()]}),
        );
    };
    let add_f32 = |add: &mut dyn FnMut(&str, &str, &[usize], &[u8]), name: &str, shape: &[usize], vals: &[f32]| {
        assert_eq!(shape.iter().product::<usize>(), vals.len(), "{name}");
        let bytes: Vec<u8> = vals.iter().flat_map(|x| x.to_le_bytes()).collect();
        add(name, "F32", shape, &bytes);
    };
    let add_u4 = |add: &mut dyn FnMut(&str, &str, &[usize], &[u8]), base: &str, rows: usize, cols: usize, seed: usize| {
        let codes: Vec<u8> = (0..rows * (cols / 2))
            .map(|i| ((i.wrapping_mul(17 + seed) ^ (i / 29) ^ (seed * 31)) & 0xff) as u8)
            .collect();
        let groups = cols / 64;
        let scales: Vec<u8> = (0..rows * groups)
            .flat_map(|g| ((0x3900u16 + ((g + seed) % 7) as u16 * 8) as u16).to_le_bytes())
            .collect();
        let biases: Vec<u8> = (0..rows * groups)
            .flat_map(|g| ((0xbb00u16 + ((g + seed) % 5) as u16 * 8) as u16).to_le_bytes())
            .collect();
        add(&format!("{base}.weight"), "U32", &[rows, cols / 8], &codes);
        add(&format!("{base}.scales"), "BF16", &[rows, groups], &scales);
        add(&format!("{base}.biases"), "BF16", &[rows, groups], &biases);
    };

    let mut emb = Vec::with_capacity(8 * 2048);
    for tok in 0..8usize {
        for c in 0..2048usize {
            let sgn = if ((tok * 5 + c) % 3) == 0 { -1.0 } else { 1.0 };
            emb.push(sgn * (((tok * 19 + c * 7) % 13 + 1) as f32) * 0.04);
        }
    }
    add_f32(&mut add, "model.embed_tokens.weight", &[8, 2048], &emb);
    add_f32(&mut add, "lm_head.weight", &[8, 2048], &emb);
    add_f32(&mut add, "model.hyper_connection_mixer.hc_norm.weight", &[8192], &[0.0; 8192]);
    let down: Vec<f32> = (0..64 * 8192).map(|i| (((i * 7) % 11) as f32 - 5.0) * 0.0002).collect();
    let up: Vec<f32> = (0..8192 * 64).map(|i| (((i * 5) % 9) as f32 - 4.0) * 0.0005).collect();
    add_f32(&mut add, "model.hyper_connection_mixer.input_mix_weight_down.weight", &[64, 8192], &down);
    add_f32(&mut add, "model.hyper_connection_mixer.input_mix_weight_up.weight", &[8192, 64], &up);

    for li in 0..2usize {
        let layer = format!("model.layers.{li}");
        for (si, suffix) in ["attn_hyper_connection", "mlp_hyper_connection"].into_iter().enumerate() {
            let base = format!("{layer}.{suffix}");
            add_f32(&mut add, &format!("{base}.hc_norm.weight"), &[8192], &[0.0; 8192]);
            add_u4(&mut add, &format!("{base}.input_mix_weight_down"), 64, 8192, 1 + li * 6 + si * 3);
            add_u4(&mut add, &format!("{base}.input_mix_weight_up"), 8192, 64, 2 + li * 6 + si * 3);
            add_u4(&mut add, &format!("{base}.block_inject_weight"), 4, 8192, 3 + li * 6 + si * 3);
        }
        if li == 0 {
            let qkv_w: Vec<f32> = (0..1024 * 2048).map(|i| (((i * 13 + i / 31) % 19) as f32 - 9.0) * 0.002).collect();
            let z_w: Vec<f32> = (0..512 * 2048).map(|i| (((i * 11 + i / 23) % 17) as f32 - 8.0) * 0.002).collect();
            let b_w: Vec<f32> = (0..4 * 2048).map(|i| (((i * 7 + i / 13) % 15) as f32 - 7.0) * 0.003).collect();
            let a_w: Vec<f32> = (0..4 * 2048).map(|i| (((i * 5 + i / 19) % 13) as f32 - 6.0) * 0.003).collect();
            let o_w: Vec<f32> = (0..2048 * 512).map(|i| (((i * 17 + i / 29) % 17) as f32 - 8.0) * 0.002).collect();
            add_f32(&mut add, &format!("{layer}.linear_attn.in_proj_qkv.weight"), &[1024, 2048], &qkv_w);
            add_f32(&mut add, &format!("{layer}.linear_attn.in_proj_z.weight"), &[512, 2048], &z_w);
            add_f32(&mut add, &format!("{layer}.linear_attn.in_proj_b.weight"), &[4, 2048], &b_w);
            add_f32(&mut add, &format!("{layer}.linear_attn.in_proj_a.weight"), &[4, 2048], &a_w);
            add_f32(&mut add, &format!("{layer}.linear_attn.out_proj.weight"), &[2048, 512], &o_w);
            let conv_w: Vec<f32> = (0..1024 * 4).map(|i| (((i * 3) % 7) as f32 - 3.0) * 0.08).collect();
            add_f32(&mut add, &format!("{layer}.linear_attn.conv1d.weight"), &[1024, 4, 1], &conv_w);
            add_f32(&mut add, &format!("{layer}.linear_attn.dt_bias"), &[4], &[-0.5, -0.2, 0.1, 0.4]);
            add_f32(&mut add, &format!("{layer}.linear_attn.A_log"), &[4], &[-1.2, -0.8, -0.4, 0.2]);
            add_f32(&mut add, &format!("{layer}.linear_attn.norm.weight"), &[128], &[1.0; 128]);
        } else {
            for name in ["q", "k"] {
                add_f32(&mut add, &format!("{layer}.self_attn.{name}_norm.weight"), &[256], &[0.0; 256]);
            }
            for (name, rows, cols, scale) in [
                ("q", 4096usize, 2048usize, 0.004f32),
                ("k", 256, 2048, 0.004),
                ("v", 256, 2048, 0.015),
                ("o", 2048, 2048, 0.004),
            ] {
                let vals: Vec<f32> = (0..rows * cols)
                    .map(|i| (((i * 13 + i / 37) % 17) as f32 - 8.0) * scale)
                    .collect();
                add_f32(&mut add, &format!("{layer}.self_attn.{name}_proj.weight"), &[rows, cols], &vals);
            }
            // Qwen4 real indexer shape: n_heads=4, head_dim=128 -> 5*128 = 640 rows.
            let idx_w: Vec<f32> = (0..(5 * 128) * 2048)
                .map(|i| ((((i * 29 + i / 17) % 23) as f32) - 11.0) * 0.006)
                .collect();
            add_f32(&mut add, &format!("{layer}.self_attn.indexer.index_qk_proj.weight"), &[5 * 128, 2048], &idx_w);
            // Near-zero k_layernorm weights (`1 + w` parameterization): dropping offset=1.0
            // shrinks pooled block_k by ~20x and drops generated blocks from top-k!
            let qnw: Vec<f32> = (0..128).map(|i| (i as f32 - 64.0) * 0.0005).collect();
            let knw: Vec<f32> = (0..128).map(|i| (64.0 - i as f32) * 0.0005).collect();
            add_f32(&mut add, &format!("{layer}.self_attn.indexer.q_layernorm.weight"), &[128], &qnw);
            add_f32(&mut add, &format!("{layer}.self_attn.indexer.k_layernorm.weight"), &[128], &knw);
        }
        let router: Vec<f32> = (0..256 * 2048)
            .map(|i| {
                let e = i / 2048;
                let base = if e < 4 { 0.05 } else { 0.0 };
                base + ((((e * 31 + (i % 2048) * 7 + li) % 19) as f32) - 9.0) * 0.002
            })
            .collect();
        add_f32(&mut add, &format!("{layer}.mlp.gate.weight"), &[256, 2048], &router);
        add_f32(&mut add, &format!("{layer}.mlp.shared_expert_gate.weight"), &[1, 2048], &[0.002; 2048]);
        for (pi, (name, rows, cols)) in [("gate", 512usize, 2048usize), ("up", 512, 2048), ("down", 2048, 512)]
            .into_iter()
            .enumerate()
        {
            add_u4(&mut add, &format!("{layer}.mlp.shared_expert.{name}_proj"), rows, cols, 10 + li * 4 + pi);
        }
        for (pi, (name, rows, cols)) in [("gate", 512usize, 2048usize), ("up", 512, 2048), ("down", 2048, 512)]
            .into_iter()
            .enumerate()
        {
            let base = format!("{layer}.mlp.switch_mlp.{name}_proj");
            let row_bytes = (cols / 8) * 4;
            let groups = cols / 64;
            let mut codes = vec![0u8; 256 * rows * row_bytes];
            for e in 0..256usize {
                let seed = (e * 29 + pi * 41 + li * 7 + 3) as u8;
                for (j, b) in codes[e * rows * row_bytes..(e + 1) * rows * row_bytes].iter_mut().enumerate() {
                    *b = seed.wrapping_add((j * 11 + j / 23) as u8);
                }
            }
            let scales = 0x3a80_u16.to_le_bytes().repeat(256 * rows * groups);
            let biases = 0xbc40_u16.to_le_bytes().repeat(256 * rows * groups);
            add(&format!("{base}.weight"), "U32", &[256, rows, cols / 8], &codes);
            add(&format!("{base}.scales"), "BF16", &[256, rows, groups], &scales);
            add(&format!("{base}.biases"), "BF16", &[256, rows, groups], &biases);
        }
    }
    let mut hdr = Value::Object(header).to_string();
    while !hdr.len().is_multiple_of(8) {
        hdr.push(' ');
    }
    let mut st_bytes = (hdr.len() as u64).to_le_bytes().to_vec();
    st_bytes.extend_from_slice(hdr.as_bytes());
    st_bytes.extend_from_slice(&data);
    fs::write(f.0.join("model.safetensors"), &st_bytes).unwrap();

    // 78-token prompt (> indexer_budget=16 -> sparse QSA active) + 3 consecutive multi-step
    // non-contiguous branching-tree rounds crossing QSA blocks 19, 20, 21, 22!
    let prefix: Vec<u32> = (0..78).map(|i| ((i * 5 + i / 3 + (i % 7)) % 8) as u32).collect();
    for kv_mode in [inferrax::KvCacheMode::Fp16, inferrax::KvCacheMode::Int8] {
        let mut ckpt = unsafe { Checkpoint::open(&f.0) }.unwrap();
        ckpt.set_kv_cache(kv_mode);
        ckpt.set_shared_cache_bytes(256 << 20);
        ckpt.set_expert_cache_bytes(512 << 20).unwrap();

        let mut serial = ckpt.decoder().unwrap();
        let mut ref_l = serial_prompt(&mut serial, &prefix);
        let mut exp_toks = Vec::new();
        let mut exp_logits = Vec::new();
        for _ in 0..20 {
            let tok = greedy_token(&ref_l).unwrap();
            exp_toks.push(tok);
            ref_l = serial.step(tok).unwrap();
            exp_logits.push(ref_l.clone());
        }

        let mut dec = ckpt.decoder().unwrap();
        let _ = dec.prefill(&prefix).unwrap();
        let mut cursor = 0usize;
        for round in 0..3 {
            let r0 = exp_toks[cursor];
            let r1 = exp_toks[cursor + 1];
            let r2 = exp_toks[cursor + 2];
            let r3 = exp_toks[cursor + 3];
            let r4 = exp_toks[cursor + 4];
            let wrong = |t: u32, d: u32| (t + d) % 8;
            let tree = vec![
                r0,
                wrong(r1, 1), r1, wrong(r1, 2),
                0, 1, wrong(r2, 1), r2,
                2, 3, wrong(r3, 1), r3,
                4, 5, wrong(r4, 1), r4,
            ];
            let parents = vec![-1, 0, 0, 0, 1, 1, 2, 2, 3, 3, 7, 7, 4, 6, 11, 11];
            let emitted = dec.verify_tree_greedy(&tree, &parents).unwrap();
            assert_eq!(
                emitted,
                exp_toks[cursor + 1..cursor + 6],
                "{kv_mode:?} round {round}: tree emitted mismatch"
            );
            cursor += 5;
        }
        let mut cur_tok = exp_toks[cursor];
        for step in 0..4 {
            let got_l = dec.step(cur_tok).unwrap();
            let want_l = &exp_logits[cursor + step];
            let err = got_l.iter().zip(want_l).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(
                err < 5e-2,
                "{kv_mode:?} post-tree step {step} logit drift {err:.5} (got={got_l:?}, want={want_l:?})"
            );
            assert_eq!(greedy_token(&got_l).unwrap(), greedy_token(want_l).unwrap());
            cur_tok = greedy_token(&got_l).unwrap();
        }
    }

    // Determinism check under exact tied QSA block scores (repeated 4-token blocks).
    let mut ckpt = unsafe { Checkpoint::open(&f.0) }.unwrap();
    ckpt.set_kv_cache(inferrax::KvCacheMode::Int8);
    ckpt.set_shared_cache_bytes(256 << 20);
    ckpt.set_expert_cache_bytes(512 << 20).unwrap();
    let tied_prompt: Vec<u32> = [0u32, 1, 2, 3].iter().copied().cycle().take(80).collect();
    let run_once = || -> Vec<u32> {
        let mut d = ckpt.decoder().unwrap();
        let l = d.prefill(&tied_prompt).unwrap();
        let t0 = greedy_token(&l).unwrap();
        let l1 = d.step(t0).unwrap();
        l1.iter().map(|v| v.to_bits()).collect()
    };
    let bits0 = run_once();
    for trial in 1..=5 {
        assert_eq!(
            run_once(),
            bits0,
            "single-token QSA sparse attention must be bit-exact deterministic (trial {trial})"
        );
    }
}

#[test]
fn qwen4_native_mtp_matches_serial_and_speculates() {
    // Build a 256-wide packed hybrid Qwen4 fixture (full + linear attention, 4-bit routed MoE)
    // and attach a native Qwen4 MTP head (`language_model.mtp.*`).
    let f = Fixture::packed(true, false);
    let cfg_path = f.0.join("config.json");
    let mut cfg: Value = serde_json::from_str(&fs::read_to_string(&cfg_path).unwrap()).unwrap();
    cfg["text_config"]["mtp"] = json!({
        "hybrid": true,
        "layer_types": ["full_attention"],
        "num_hidden_layers": 1,
        "rope_theta": 10000000
    });
    cfg["text_config"]["mtp_num_hidden_layers"] = json!(1);
    cfg["text_config"]["mtp_use_dedicated_embeddings"] = json!(false);
    fs::write(&cfg_path, cfg.to_string()).unwrap();

    // Load existing safetensors and append native `language_model.mtp.*` tensors.
    let st_path = f.0.join("model.safetensors");
    let orig_bytes = fs::read(&st_path).unwrap();
    let hdr_len = u64::from_le_bytes(orig_bytes[..8].try_into().unwrap()) as usize;
    let mut header: serde_json::Map<String, Value> =
        serde_json::from_slice(&orig_bytes[8..8 + hdr_len]).unwrap();
    let mut data = orig_bytes[8 + hdr_len..].to_vec();
    let mut add = |name: &str, dtype: &str, shape: &[usize], bytes: &[u8]| {
        let start = data.len();
        data.extend_from_slice(bytes);
        header.insert(
            format!("language_model.{name}"),
            json!({"dtype": dtype, "shape": shape, "data_offsets": [start, data.len()]}),
        );
    };
    let mut add_f32 = |name: &str, shape: &[usize], vals: &[f32]| {
        assert_eq!(shape.iter().product::<usize>(), vals.len(), "{name}");
        let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        add(name, "F32", shape, &bytes);
    };

    // MTP pre-FC norms & projections (zero-centered RMSNorm offset + near-identity fc projections).
    add_f32("mtp.pre_fc_norm_embedding.weight", &[256], &[0.0; 256]);
    add_f32("mtp.pre_fc_norm_hidden.weight", &[1024], &[0.0; 1024]);
    let mut fc_e = vec![0.0f32; 256 * 256];
    let mut fc_h = vec![0.0f32; 256 * 256];
    for i in 0..256 {
        fc_e[i * 256 + i] = 0.25;
        fc_h[i * 256 + i] = 0.75;
    }
    add_f32("mtp.fc_embedding.weight", &[256, 256], &fc_e);
    add_f32("mtp.fc_hidden.weight", &[256, 256], &fc_h);

    // Clone layer 0's attention, hyperconnections, MoE, and final mixer weights into `mtp.*`.
    let copy_keys: Vec<(String, String)> = header
        .keys()
        .filter_map(|k| {
            if let Some(suf) = k.strip_prefix("language_model.model.layers.0.") {
                Some((k.clone(), format!("language_model.mtp.layers.0.{suf}")))
            } else if let Some(suf) = k.strip_prefix("language_model.model.hyper_connection_mixer.") {
                Some((k.clone(), format!("language_model.mtp.hyper_connection_mixer.{suf}")))
            } else {
                None
            }
        })
        .collect();
    for (src_k, dst_k) in copy_keys {
        let entry = header[&src_k].clone();
        let offs = entry["data_offsets"].as_array().unwrap();
        let s0 = offs[0].as_u64().unwrap() as usize;
        let s1 = offs[1].as_u64().unwrap() as usize;
        let start = data.len();
        data.extend_from_within(s0..s1);
        header.insert(
            dst_k,
            json!({
                "dtype": entry["dtype"],
                "shape": entry["shape"],
                "data_offsets": [start, data.len()]
            }),
        );
    }
    let mut hdr_str = Value::Object(header).to_string();
    while !hdr_str.len().is_multiple_of(8) {
        hdr_str.push(' ');
    }
    let mut out_bytes = (hdr_str.len() as u64).to_le_bytes().to_vec();
    out_bytes.extend_from_slice(hdr_str.as_bytes());
    out_bytes.extend_from_slice(&data);
    fs::write(&st_path, out_bytes).unwrap();

    let ckpt = f.open();
    assert!(ckpt.has_qwen4_mtp(), "expected has_qwen4_mtp() == true");
    assert!(ckpt.has_builtin_mtp(), "expected has_builtin_mtp() == true");

    let prompt = vec![0u32, 1, 2, 0, 1, 2];
    let steps = 12usize;

    // Ground-truth serial greedy tokens without MTP.
    let mut serial_dec = ckpt.decoder().unwrap();
    let mut logits = serial_dec.prefill(&prompt).unwrap();
    let mut expected = Vec::with_capacity(steps);
    for _ in 0..steps {
        let tok = greedy_token(&logits).unwrap();
        expected.push(tok);
        logits = serial_dec.step(tok).unwrap();
    }

    // Speculative decode using native Qwen4 MTP (depth=3) + prefix cache reuse.
    let mut sched = Scheduler::with_options(
        &ckpt,
        None,
        inferrax::scheduler::SchedulerOptions {
            max_sequences: 2,
            token_budget: 64,
            lookahead: 3,
            max_model_len: None,
            prefix_cache_entries: 4,
        },
    )
    .unwrap();
    sched.submit("mtp-1", prompt.clone(), steps).unwrap();
    let mut got1 = Vec::new();
    for _ in 0..100 {
        if sched.is_empty() {
            break;
        }
        for ev in sched.tick().unwrap() {
            assert!(ev.error.is_none(), "mtp-1 error: {:?}", ev.error);
            if let Some(tok) = ev.token {
                got1.push(tok);
            }
        }
    }
    assert!(sched.is_empty());
    assert_eq!(got1, expected, "Qwen4 native MTP output diverged from serial greedy");
    let stats = sched.draft_stats();
    assert!(
        stats.verified > 0,
        "expected Qwen4 native MTP to propose and verify drafts, got {stats:?}"
    );

    // Second request sharing prefix exercises Qwen4Mtp snapshot/restore/clone.
    let prompt2 = vec![0u32, 1, 2, 0, 1, 2, 1];
    let mut serial_dec2 = ckpt.decoder().unwrap();
    let mut logits2 = serial_dec2.prefill(&prompt2).unwrap();
    let mut expected2 = Vec::with_capacity(8);
    for _ in 0..8 {
        let tok = greedy_token(&logits2).unwrap();
        expected2.push(tok);
        logits2 = serial_dec2.step(tok).unwrap();
    }
    sched.submit("mtp-2", prompt2, 8).unwrap();
    let mut got2 = Vec::new();
    for _ in 0..100 {
        if sched.is_empty() {
            break;
        }
        for ev in sched.tick().unwrap() {
            assert!(ev.error.is_none(), "mtp-2 error: {:?}", ev.error);
            if let Some(tok) = ev.token {
                got2.push(tok);
            }
        }
    }
    assert!(sched.is_empty());
    assert_eq!(got2, expected2, "Qwen4 native MTP prefix-cached output diverged");
}

#[test]
fn qwen4_batch_caps_routed_groups_over_8_seqs_and_16_rows() {
    // Regression: Qwen4::forward_batch_capturing previously grouped ready rows by
    // (start, len, rope_delta) without capping group.len() <= 8 or group.len() * len <= 16,
    // causing State::routed to reject >8 sequences or >16 total rows under concurrent serving.
    let f = Fixture::packed(true, false);
    let mut c = f.open();
    c.set_shared_cache_bytes(8 << 20);
    c.set_expert_cache_bytes(2 << 20).unwrap();

    // 1) 10 concurrent 1-token sequences at identical start position (group.len() == 10 > 8).
    let ref0 = reference(&c, &[0], 4);
    let ref1 = reference(&c, &[1], 4);
    let mut s = Scheduler::new(&c, 12, 64).unwrap();
    for i in 0..10 {
        let p = if i % 2 == 0 { vec![0] } else { vec![1] };
        s.submit(&format!("s{i}"), p, 4).unwrap();
    }
    let events = drain(&mut s);
    for i in 0..10 {
        let expected = if i % 2 == 0 { &ref0 } else { &ref1 };
        assert_sequence(&events, &format!("s{i}"), expected);
    }

    // 2) 4 concurrent 6-token sequences at identical start position (4 * 6 = 24 > 16 rows).
    let p_a = vec![0, 1, 0, 1, 0, 1];
    let p_b = vec![1, 0, 1, 0, 1, 0];
    let ref_a = reference(&c, &p_a, 4);
    let ref_b = reference(&c, &p_b, 4);
    let mut s2 = Scheduler::new(&c, 8, 64).unwrap();
    for i in 0..4 {
        let p = if i % 2 == 0 { p_a.clone() } else { p_b.clone() };
        s2.submit(&format!("m{i}"), p, 4).unwrap();
    }
    let events2 = drain(&mut s2);
    for i in 0..4 {
        let expected = if i % 2 == 0 { &ref_a } else { &ref_b };
        assert_sequence(&events2, &format!("m{i}"), expected);
    }
}

#[test]
fn qwen4_shared_meta_survives_shared_cache_resize() {
    // Regression: Routed::shared_meta previously cached raw MTLBuffer pointers in a OnceCell
    // forever without checking Checkpoint::shared_identity(), risking UAF when the shared
    // cache is resized or cleared between sessions.
    let f = Fixture::packed(true, false);
    let mut c = f.open();
    c.set_shared_cache_bytes(4 << 20);
    c.set_expert_cache_bytes(2 << 20).unwrap();
    let expected = c.decoder().unwrap().prefill(&[0, 1, 0, 1]).unwrap();

    // Force a full shared-cache rebuild (new shared_identity generation).
    c.set_shared_cache_bytes(8 << 20);
    let got = c.decoder().unwrap().prefill(&[0, 1, 0, 1]).unwrap();
    assert_eq!(got, expected, "logits diverged after shared cache resize");
}

#[test]
fn qwen4_mtp_respects_reduced_context_limit_and_multimodal_rope() {
    // Regression:
    // 1. Qwen4Mtp stored `limit` inside Rc<MtpShared>, so set_context_limit never updated
    //    propose()'s tent_pos check, and clone_live lost limit & rope_delta.
    // 2. Multimodal prompts with negative rope_delta previously ran MTP pending_tokens from
    //    committed_pos == 0 with scalar time + rope_delta < 0 instead of 3D MRoPE positions.
    let f = Fixture::packed(true, false);
    let cfg_path = f.0.join("config.json");
    let mut cfg: Value = serde_json::from_str(&fs::read_to_string(&cfg_path).unwrap()).unwrap();
    cfg["text_config"]["partial_rotary_factor"] = json!(1.0);
    cfg["text_config"]["rope_theta"] = json!(10000.0);
    cfg["text_config"]["rope_scaling"] = json!({"type": "mrope", "mrope_section": [1, 0, 0]});
    cfg["text_config"]["mtp"] = json!({
        "hybrid": true,
        "layer_types": ["full_attention"],
        "num_hidden_layers": 1,
        "rope_theta": 10000.0
    });
    cfg["text_config"]["mtp_num_hidden_layers"] = json!(1);
    cfg["text_config"]["mtp_use_dedicated_embeddings"] = json!(false);
    fs::write(&cfg_path, cfg.to_string()).unwrap();

    // Append native language_model.mtp.* tensors (same layout as qwen4_native_mtp_matches_serial_and_speculates).
    let st_path = f.0.join("model.safetensors");
    let orig_bytes = fs::read(&st_path).unwrap();
    let hdr_len = u64::from_le_bytes(orig_bytes[..8].try_into().unwrap()) as usize;
    let mut header: serde_json::Map<String, Value> =
        serde_json::from_slice(&orig_bytes[8..8 + hdr_len]).unwrap();
    let mut data = orig_bytes[8 + hdr_len..].to_vec();
    let mut add_f32 = |name: &str, shape: &[usize], vals: &[f32]| {
        let start = data.len();
        data.extend(vals.iter().flat_map(|v| v.to_le_bytes()));
        header.insert(
            format!("language_model.{name}"),
            json!({"dtype": "F32", "shape": shape, "data_offsets": [start, data.len()]}),
        );
    };
    add_f32("mtp.pre_fc_norm_embedding.weight", &[256], &[0.0; 256]);
    add_f32("mtp.pre_fc_norm_hidden.weight", &[1024], &[0.0; 1024]);
    let mut fc_e = vec![0.0f32; 256 * 256];
    let mut fc_h = vec![0.0f32; 256 * 256];
    for i in 0..256 {
        fc_e[i * 256 + i] = 0.25;
        fc_h[i * 256 + i] = 0.75;
    }
    add_f32("mtp.fc_embedding.weight", &[256, 256], &fc_e);
    add_f32("mtp.fc_hidden.weight", &[256, 256], &fc_h);
    let copy_keys: Vec<(String, String)> = header
        .keys()
        .filter_map(|k| {
            if let Some(suf) = k.strip_prefix("language_model.model.layers.0.") {
                Some((k.clone(), format!("language_model.mtp.layers.0.{suf}")))
            } else if let Some(suf) = k.strip_prefix("language_model.model.hyper_connection_mixer.") {
                Some((k.clone(), format!("language_model.mtp.hyper_connection_mixer.{suf}")))
            } else {
                None
            }
        })
        .collect();
    for (src_k, dst_k) in copy_keys {
        let entry = header[&src_k].clone();
        let offs = entry["data_offsets"].as_array().unwrap();
        let (s0, s1) = (offs[0].as_u64().unwrap() as usize, offs[1].as_u64().unwrap() as usize);
        let start = data.len();
        data.extend_from_within(s0..s1);
        header.insert(
            dst_k,
            json!({"dtype": entry["dtype"], "shape": entry["shape"], "data_offsets": [start, data.len()]}),
        );
    }
    let mut hdr_str = Value::Object(header).to_string();
    while !hdr_str.len().is_multiple_of(8) { hdr_str.push(' '); }
    let mut out_bytes = (hdr_str.len() as u64).to_le_bytes().to_vec();
    out_bytes.extend_from_slice(hdr_str.as_bytes());
    out_bytes.extend_from_slice(&data);
    fs::write(&st_path, out_bytes).unwrap();

    let mut ckpt = f.open();
    ckpt.set_shared_cache_bytes(8 << 20);
    ckpt.set_expert_cache_bytes(2 << 20).unwrap();
    let prompt = vec![0u32, 2, 2, 2, 2, 1, 0, 1];
    let img_embeds = std::sync::Arc::new(vec![0.15f32; 4 * 256]);
    let mm = std::sync::Arc::new(inferrax::vision::PromptMultimodal::build(
        prompt.len(),
        vec![inferrax::vision::ImageSpan {
            start: 1,
            grid_thw: [1, 4, 4],
            n_tokens: 4,
            out_hidden: 256,
            hash: 0xbeef,
            embeds: img_embeds,
        }],
        2,
        [1, 0, 0],
        false,
        1,
    ));
    assert!(mm.rope_delta < 0, "expected negative rope_delta, got {}", mm.rope_delta);

    // Serial multimodal reference with reduced max_model_len = 16.
    let mut ref_dec = ckpt.decoder_with_max_model_len(Some(16)).unwrap();
    ref_dec.set_multimodal(Some(mm.clone()));
    let mut logits = ref_dec.prefill(&prompt).unwrap();
    let mut expected = Vec::new();
    for _ in 0..8 {
        let tok = greedy_token(&logits).unwrap();
        expected.push(tok);
        if expected.len() < 8 {
            logits = ref_dec.step(tok).unwrap();
        }
    }

    // Speculative multimodal generation with native Qwen4 MTP + reduced max_model_len = 16 + prefix cache!
    let mut sched = Scheduler::with_options(
        &ckpt,
        None,
        inferrax::scheduler::SchedulerOptions {
            max_sequences: 2,
            token_budget: 32,
            lookahead: 3,
            max_model_len: Some(16),
            prefix_cache_entries: 4,
        },
    )
    .unwrap();
    sched.submit_multimodal("mm-1", prompt.clone(), 8, &[], Some(mm.clone())).unwrap();
    let events1 = drain(&mut sched);
    assert_sequence(&events1, "mm-1", &expected);
    assert!(sched.draft_stats().verified > 0, "expected multimodal MTP drafts");

    // Second request sharing the exact multimodal prefix exercises clone_live / restore with
    // reduced max_model_len and negative rope_delta!
    sched.submit_multimodal("mm-2", prompt, 8, &[], Some(mm)).unwrap();
    let events2 = drain(&mut sched);
    assert_sequence(&events2, "mm-2", &expected);
}

/// Build a tiny Qwen4 fixture with PLE enabled and a hybrid layer stack (GQA + DeltaNet)
/// or QSA sparse attention, or native MTP, for persistent SSD prefix-cache round-trip tests.
fn temp_ssd_dir(tag: &str) -> PathBuf {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let dir = std::env::temp_dir().join(format!(
        "emlx-qwen4-ssd-{tag}-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

/// Attach a native `language_model.mtp.*` head (cloning layer 0) to a packed Qwen4 fixture.
fn attach_qwen4_mtp(f: &Fixture) {
    let cfg_path = f.0.join("config.json");
    let mut cfg: Value = serde_json::from_str(&fs::read_to_string(&cfg_path).unwrap()).unwrap();
    cfg["text_config"]["mtp"] = json!({
        "hybrid": true,
        "layer_types": ["full_attention"],
        "num_hidden_layers": 1,
        "rope_theta": 10000000
    });
    cfg["text_config"]["mtp_num_hidden_layers"] = json!(1);
    cfg["text_config"]["mtp_use_dedicated_embeddings"] = json!(false);
    fs::write(&cfg_path, cfg.to_string()).unwrap();

    let st_path = f.0.join("model.safetensors");
    let orig_bytes = fs::read(&st_path).unwrap();
    let hdr_len = u64::from_le_bytes(orig_bytes[..8].try_into().unwrap()) as usize;
    let mut header: serde_json::Map<String, Value> =
        serde_json::from_slice(&orig_bytes[8..8 + hdr_len]).unwrap();
    let mut data = orig_bytes[8 + hdr_len..].to_vec();
    let mut add_f32 = |name: &str, shape: &[usize], vals: &[f32]| {
        assert_eq!(shape.iter().product::<usize>(), vals.len(), "{name}");
        let start = data.len();
        data.extend(vals.iter().flat_map(|v| v.to_le_bytes()));
        header.insert(
            format!("language_model.{name}"),
            json!({"dtype": "F32", "shape": shape, "data_offsets": [start, data.len()]}),
        );
    };
    add_f32("mtp.pre_fc_norm_embedding.weight", &[256], &[0.0; 256]);
    add_f32("mtp.pre_fc_norm_hidden.weight", &[1024], &[0.0; 1024]);
    let mut fc_e = vec![0.0f32; 256 * 256];
    let mut fc_h = vec![0.0f32; 256 * 256];
    for i in 0..256 {
        fc_e[i * 256 + i] = 0.25;
        fc_h[i * 256 + i] = 0.75;
    }
    add_f32("mtp.fc_embedding.weight", &[256, 256], &fc_e);
    add_f32("mtp.fc_hidden.weight", &[256, 256], &fc_h);
    let copy_keys: Vec<(String, String)> = header
        .keys()
        .filter_map(|k| {
            if let Some(suf) = k.strip_prefix("language_model.model.layers.0.") {
                Some((k.clone(), format!("language_model.mtp.layers.0.{suf}")))
            } else if let Some(suf) = k.strip_prefix("language_model.model.hyper_connection_mixer.") {
                Some((k.clone(), format!("language_model.mtp.hyper_connection_mixer.{suf}")))
            } else {
                None
            }
        })
        .collect();
    for (src_k, dst_k) in copy_keys {
        let entry = header[&src_k].clone();
        let offs = entry["data_offsets"].as_array().unwrap();
        let (s0, s1) = (offs[0].as_u64().unwrap() as usize, offs[1].as_u64().unwrap() as usize);
        let start = data.len();
        data.extend_from_within(s0..s1);
        header.insert(
            dst_k,
            json!({"dtype": entry["dtype"], "shape": entry["shape"], "data_offsets": [start, data.len()]}),
        );
    }
    let mut hdr_str = Value::Object(header).to_string();
    while !hdr_str.len().is_multiple_of(8) { hdr_str.push(' '); }
    let mut out_bytes = (hdr_str.len() as u64).to_le_bytes().to_vec();
    out_bytes.extend_from_slice(hdr_str.as_bytes());
    out_bytes.extend_from_slice(&data);
    fs::write(&st_path, out_bytes).unwrap();
}

/// Build a compact Qwen4 QSA fixture (sparse indexer past budget=16, compress_ratio=4).
fn make_qwen4_qsa_fixture() -> Fixture {
    let f = Fixture::build(false, true);
    let mut cfg: Value = serde_json::from_slice(&fs::read(f.0.join("config.json")).unwrap()).unwrap();
    let t = &mut cfg["text_config"];
    t["hidden_size"] = json!(256);
    t["num_attention_heads"] = json!(4);
    t["num_key_value_heads"] = json!(2);
    t["head_dim"] = json!(64);
    t["num_experts"] = json!(4);
    t["num_experts_per_tok"] = json!(2);
    t["num_hidden_layers"] = json!(2);
    t["indexer_n_heads"] = json!(2);
    t["indexer_kv_heads"] = json!(1);
    t["indexer_head_dim"] = json!(64);
    t["indexer_budget"] = json!(16);
    t["indexer_compress_ratio"] = json!(4);
    t["max_position_embeddings"] = json!(128);
    t["layer_types"] = json!(["indexed_attention", "linear_attention"]);
    t["linear_num_key_heads"] = json!(1);
    t["linear_num_value_heads"] = json!(1);
    t["linear_key_head_dim"] = json!(4);
    t["linear_value_head_dim"] = json!(4);
    t["linear_conv_kernel_dim"] = json!(4);
    t["ple_layer_ids"] = json!([1]);
    t["ngram_size"] = json!(2);
    t["heads_per_ngram"] = json!(1);
    t["ple_embed_dim"] = json!(64);
    t["split_ngram_parts"] = json!(1);
    t["ple_conv_kernel_size"] = json!(2);
    t["eos_token_id"] = json!(3);
    t["rope_parameters"] = json!({"rope_theta": 10000.0, "partial_rotary_factor": 1.0});
    cfg["quantization"] = json!({"bits": 4, "group_size": 64, "mode": "affine"});
    fs::write(f.0.join("config.json"), cfg.to_string()).unwrap();

    let mut header = serde_json::Map::new();
    let mut data = Vec::new();
    let mut add = |name: &str, dtype: &str, shape: &[usize], bytes: &[u8]| {
        let start = data.len();
        data.extend_from_slice(bytes);
        header.insert(
            format!("language_model.{name}"),
            json!({"dtype": dtype, "shape": shape, "data_offsets": [start, data.len()]}),
        );
    };
    let add_f32 = |add: &mut dyn FnMut(&str, &str, &[usize], &[u8]), name: &str, shape: &[usize], vals: &[f32]| {
        assert_eq!(shape.iter().product::<usize>(), vals.len(), "{name}");
        let bytes: Vec<u8> = vals.iter().flat_map(|x| x.to_le_bytes()).collect();
        add(name, "F32", shape, &bytes);
    };
    let emb: Vec<f32> = (0..4 * 256).map(|i| {
        let (tok, c) = (i / 256, i % 256);
        let sgn = if (tok * 5 + c) % 3 == 0 { -1.0 } else { 1.0 };
        sgn * (((tok * 19 + c * 7) % 13 + 1) as f32) * 0.05
    }).collect();
    add_f32(&mut add, "model.embed_tokens.weight", &[4, 256], &emb);
    add_f32(&mut add, "lm_head.weight", &[4, 256], &emb);
    add_f32(&mut add, "model.hyper_connection_mixer.hc_norm.weight", &[1024], &[0.0; 1024]);
    add_f32(&mut add, "model.hyper_connection_mixer.input_mix_weight_down.weight", &[4, 1024], &[0.001; 4096]);
    add_f32(&mut add, "model.hyper_connection_mixer.input_mix_weight_up.weight", &[1024, 4], &[0.001; 4096]);

    for li in 0..2usize {
        let layer = format!("model.layers.{li}");
        for sub in ["attn_hyper_connection", "mlp_hyper_connection"] {
            let base = format!("{layer}.{sub}");
            add_f32(&mut add, &format!("{base}.hc_norm.weight"), &[1024], &[0.0; 1024]);
            add_f32(&mut add, &format!("{base}.input_mix_weight_down.weight"), &[4, 1024], &[0.0005; 4096]);
            add_f32(&mut add, &format!("{base}.input_mix_weight_up.weight"), &[1024, 4], &[0.0005; 4096]);
            add_f32(&mut add, &format!("{base}.block_inject_weight.weight"), &[4, 1024], &[0.0003; 4096]);
        }
        if li == 0 {
            for name in ["q", "k"] {
                add_f32(&mut add, &format!("{layer}.self_attn.{name}_norm.weight"), &[64], &[0.0; 64]);
            }
            for (name, rows, cols) in [("q", 512, 256), ("k", 128, 256), ("v", 128, 256), ("o", 256, 256)] {
                let vals: Vec<f32> = (0..rows * cols).map(|i| (((i * 13 + rows) % 17) as f32 - 8.0) * 0.004).collect();
                add_f32(&mut add, &format!("{layer}.self_attn.{name}_proj.weight"), &[rows, cols], &vals);
            }
            // QSA indexer: (2 + 1) * 64 = 192 rows x 256 cols.
            let idx_w: Vec<f32> = (0..192 * 256).map(|i| (((i * 29 + i / 17) % 23) as f32 - 11.0) * 0.004).collect();
            add_f32(&mut add, &format!("{layer}.self_attn.indexer.index_qk_proj.weight"), &[192, 256], &idx_w);
            add_f32(&mut add, &format!("{layer}.self_attn.indexer.q_layernorm.weight"), &[64], &[0.0; 64]);
            add_f32(&mut add, &format!("{layer}.self_attn.indexer.k_layernorm.weight"), &[64], &[0.0; 64]);
            // GPU-resident PLE on layer 0 (`ple_layer_ids = [1]`): affine-4bit key/value projections -> ring buffer.
            let ple = format!("{layer}.ple");
            let add_i64 = |add: &mut dyn FnMut(&str, &str, &[usize], &[u8]), name: &str, vals: &[i64]| {
                let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
                add(name, "I64", &[vals.len()], &bytes);
            };
            add_i64(&mut add, &format!("{ple}.ple_embedding.layer_multipliers"), &[1, 3]);
            add_i64(&mut add, &format!("{ple}.ple_embedding.ngram_heads_vocab_sizes"), &[7]);
            add_i64(&mut add, &format!("{ple}.ple_embedding.ngram_heads_offsets"), &[0]);
            let tbl: Vec<f32> = (0..7 * 64).map(|i| ((i * 5 + 1) % 13) as f32 * 0.015 - 0.09).collect();
            add_f32(&mut add, &format!("{ple}.ple_embedding.ngram_embedding.shards.0.weight"), &[7, 64], &tbl);
            for (pname, rows, seed) in [("key_proj", 1024usize, 3usize), ("value_proj", 256usize, 7usize)] {
                let base = format!("{ple}.{pname}");
                let codes: Vec<u8> = (0..rows * 32).map(|i| (i * 11 + i / 17 + seed * 29) as u8).collect();
                add(&format!("{base}.weight"), "U32", &[rows, 8], &codes);
                add(&format!("{base}.scales"), "BF16", &[rows, 1], &0x3a80_u16.to_le_bytes().repeat(rows));
                add(&format!("{base}.biases"), "BF16", &[rows, 1], &0xbc40_u16.to_le_bytes().repeat(rows));
            }
            for nm in ["key", "query", "conv"] {
                add_f32(&mut add, &format!("{ple}.norm_{nm}.weight"), &[1024], &[0.0; 1024]);
            }
            add_f32(&mut add, &format!("{ple}.conv1d.weight"), &[1024, 2, 1], &[0.005, 0.01].repeat(1024));
        } else {
            let b = format!("{layer}.linear_attn");
            add_f32(&mut add, &format!("{b}.conv1d.weight"), &[12, 4, 1], &[0.1, 0.2, 0.3, 0.4].repeat(12));
            add_f32(&mut add, &format!("{b}.norm.weight"), &[4], &[1.0; 4]);
            add_f32(&mut add, &format!("{b}.dt_bias"), &[1], &[0.0]);
            add_f32(&mut add, &format!("{b}.A_log"), &[1], &[-1.0]);
            for (p, r, k) in [("in_proj_qkv", 12, 256), ("in_proj_z", 4, 256), ("in_proj_b", 1, 256),
                              ("in_proj_a", 1, 256), ("out_proj", 256, 4)] {
                let vals: Vec<f32> = (0..r * k).map(|i| (((i * 7 + r) % 11) as f32 - 5.0) * 0.003).collect();
                add_f32(&mut add, &format!("{b}.{p}.weight"), &[r, k], &vals);
            }
        }
        let gates = [vec![0.02; 256], vec![-0.02; 256], vec![0.01; 256], vec![-0.01; 256]].concat();
        add_f32(&mut add, &format!("{layer}.mlp.gate.weight"), &[4, 256], &gates);
        add_f32(&mut add, &format!("{layer}.mlp.shared_expert_gate.weight"), &[1, 256], &[0.002; 256]);
        for (prefix, n) in [("switch_mlp", 4usize), ("shared_expert", 1)] {
            for (pi, name) in ["gate", "up", "down"].into_iter().enumerate() {
                let base = format!("{layer}.mlp.{prefix}.{name}_proj");
                let shape = |cols| if n == 4 { vec![n, 256, cols] } else { vec![256, cols] };
                let codes: Vec<u8> = (0..n * 32768).map(|i| (i * 13 + i / 27 + pi * 19 + li * 7) as u8).collect();
                add(&format!("{base}.weight"), "U32", &shape(32), &codes);
                add(&format!("{base}.scales"), "BF16", &shape(4), &0x3b80_u16.to_le_bytes().repeat(n * 1024));
                add(&format!("{base}.biases"), "BF16", &shape(4), &0xbcc0_u16.to_le_bytes().repeat(n * 1024));
            }
        }
    }
    let mut hdr = Value::Object(header).to_string();
    while !hdr.len().is_multiple_of(8) { hdr.push(' '); }
    let mut st = (hdr.len() as u64).to_le_bytes().to_vec();
    st.extend_from_slice(hdr.as_bytes());
    st.extend_from_slice(&data);
    fs::write(f.0.join("model.safetensors"), &st).unwrap();
    f
}

fn greedy_cont(dec: &mut inferrax::Decoder<'_>, first_logits: Vec<f32>, steps: usize) -> Vec<u32> {
    let mut out = Vec::with_capacity(steps);
    let mut logits = first_logits;
    for i in 0..steps {
        let tok = greedy_token(&logits).unwrap();
        out.push(tok);
        if i + 1 < steps {
            logits = dec.step(tok).unwrap();
        }
    }
    out
}

#[test]
fn qwen4_ssd_prefix_roundtrip_ple_hybrid_qsa_and_mtp() {
    use inferrax::kv_store::{KvStore, KvStoreConfig};

    // 1) PLE-enabled Qwen4 (GQA + PLE n-grams + ShortConv + GPU ring), FP16 and INT8 KV.
    //    Test both GPU-resident PLE (`shared_cache > 0` => ring + gpu_pos > 0) and CPU-fallback
    //    PLE (`shared_cache == 0` => ShortConv history).
    let f_ple = Fixture::with_bad_token(true, false, 0.5);
    let prompt_ple: Vec<u32> = vec![0, 1, 2, 0, 1, 3, 2, 1, 0, 2, 1, 0, 1, 2];
    let p_ple = 9usize;
    for (shared_bytes, tag) in [(64 << 20, "gpu-ple"), (0, "cpu-ple")] {
        for kv_mode in [inferrax::KvCacheMode::Fp16, inferrax::KvCacheMode::Int8] {
            let mut ckpt = f_ple.open();
            ckpt.set_kv_cache(kv_mode);
            ckpt.set_shared_cache_bytes(shared_bytes);
            let dir = temp_ssd_dir(&format!("{tag}-{kv_mode:?}"));
            let mut cold = ckpt.decoder().unwrap();
            let cold_l = cold.prefill(&prompt_ple).unwrap();
            let expected = greedy_cont(&mut cold, cold_l, 6);

            let fp = ckpt.kv_fingerprint(cold.context_limit(), tag);
            {
                let store = KvStore::open(KvStoreConfig::new(dir.clone(), 64 << 20), fp).unwrap();
                let mut a = ckpt.decoder().unwrap();
                a.prefill(&prompt_ple[..p_ple]).unwrap();
                a.persist_prefix(&store, &prompt_ple[..p_ple], &[]).unwrap();
                assert_eq!(store.stats().entries, 1);
                assert!(store.stats().bytes > 0);
                eprintln!("qwen4 {tag} kv={kv_mode:?} pos={p_ple} exported_bytes={}", store.stats().bytes);
            }
            // Brand-new KvStore::open on the same dir + fresh decoder B.
            let store2 = KvStore::open(KvStoreConfig::new(dir.clone(), 64 << 20), fp).unwrap();
            let mut b = ckpt.decoder().unwrap();
            let restored = b.restore_prefix(&store2, &prompt_ple, &[]).unwrap();
            assert_eq!(restored, p_ple, "{tag} {kv_mode:?}: restored pos mismatch");
            let b_l = b.prefill(&prompt_ple[p_ple..]).unwrap();
            let got = greedy_cont(&mut b, b_l, 6);
            assert_eq!(got, expected, "{tag} {kv_mode:?}: continuation diverged from cold");
            let _ = fs::remove_dir_all(&dir);
        }
    }

    // 2) Hybrid QSA + DeltaNet Qwen4:
    //    - pos = 27 (past sparse QSA budget=16, trims KV, qsa_raw_k, and qsa_block_k)
    //    - pos = 3  (< compress_ratio=4, so qsa_block_k has 0 complete blocks / copy=0)
    let f_qsa = make_qwen4_qsa_fixture();
    let prompt_qsa: Vec<u32> = (0..38).map(|i| ((i * 5 + i / 3 + (i % 7)) % 4) as u32).collect();
    for p_qsa in [3usize, 27usize] {
        for kv_mode in [inferrax::KvCacheMode::Fp16, inferrax::KvCacheMode::Int8] {
            let mut ckpt = f_qsa.open();
            ckpt.set_kv_cache(kv_mode);
            ckpt.set_shared_cache_bytes(64 << 20);
            ckpt.set_expert_cache_bytes(64 << 20).unwrap();
            let dir = temp_ssd_dir(&format!("qsa-p{p_qsa}-{kv_mode:?}"));
            let mut cold = ckpt.decoder().unwrap();
            let cold_l = cold.prefill(&prompt_qsa).unwrap();
            let expected = greedy_cont(&mut cold, cold_l, 6);

            let fp = ckpt.kv_fingerprint(cold.context_limit(), "");
            let exported_bytes: u64;
            {
                let store = KvStore::open(KvStoreConfig::new(dir.clone(), 64 << 20), fp).unwrap();
                let mut a = ckpt.decoder().unwrap();
                a.prefill(&prompt_qsa[..p_qsa]).unwrap();
                a.persist_prefix(&store, &prompt_qsa[..p_qsa], &[]).unwrap();
                exported_bytes = store.stats().bytes;
                eprintln!("qwen4 qsa+delta kv={kv_mode:?} pos={p_qsa} exported_bytes={exported_bytes}");
            }
            assert!(exported_bytes > 0);
            let store2 = KvStore::open(KvStoreConfig::new(dir.clone(), 64 << 20), fp).unwrap();
            let mut b = ckpt.decoder().unwrap();
            let restored = b.restore_prefix(&store2, &prompt_qsa, &[]).unwrap();
            assert_eq!(restored, p_qsa, "QSA p={p_qsa} {kv_mode:?}: restored pos mismatch");
            let b_l = b.prefill(&prompt_qsa[p_qsa..]).unwrap();
            let got = greedy_cont(&mut b, b_l, 6);
            assert_eq!(got, expected, "QSA p={p_qsa} {kv_mode:?}: continuation diverged from cold");
            let _ = fs::remove_dir_all(&dir);
        }
    }

    // 3) Hybrid Qwen4 with native MTP enabled:
    //    (a) Persist after prefill (`committed_pos == 0`, `pending_tokens` + `last_target_hc` populated)
    //    (b) Persist mid-generation after `propose_mtp` + `verify_greedy` (`committed_pos > 0` + `last_target_hc`)
    //    Verify both greedy continuation and MTP draft proposals match cold bit-for-bit.
    let f_mtp = Fixture::packed(true, false);
    attach_qwen4_mtp(&f_mtp);
    let prompt_mtp: Vec<u32> = vec![0, 1, 2, 0, 1, 2, 1, 0, 2, 1, 0, 1];
    let p_mtp = 7usize;
    for kv_mode in [inferrax::KvCacheMode::Fp16, inferrax::KvCacheMode::Int8] {
        let mut ckpt = f_mtp.open();
        ckpt.set_kv_cache(kv_mode);

        // Cold reference with MTP enabled for both greedy tokens and first-step draft parity.
        let mut cold = ckpt.decoder().unwrap();
        assert!(cold.has_builtin_mtp());
        cold.enable_mtp().unwrap();
        let cold_l = cold.prefill(&prompt_mtp).unwrap();
        let cold_first = greedy_token(&cold_l).unwrap();
        let cold_drafts = cold.propose_mtp(cold_first, 3).unwrap();
        assert!(!cold_drafts.is_empty(), "expected Qwen4 MTP to propose drafts");
        let mut expected = vec![cold_first];
        let mut cold_cur = cold_first;
        let mut cold_l2 = cold.step(cold_cur).unwrap();
        for _ in 1..8 {
            cold_cur = greedy_token(&cold_l2).unwrap();
            expected.push(cold_cur);
            cold_l2 = cold.step(cold_cur).unwrap();
        }

        // (a) Persist right after prefill(&prompt_mtp[..p_mtp]).
        let dir_a = temp_ssd_dir(&format!("mtp-a-{kv_mode:?}"));
        let fp = ckpt.kv_fingerprint(cold.context_limit(), "mtp");
        {
            let store = KvStore::open(KvStoreConfig::new(dir_a.clone(), 64 << 20), fp).unwrap();
            let mut a = ckpt.decoder().unwrap();
            a.enable_mtp().unwrap();
            a.prefill(&prompt_mtp[..p_mtp]).unwrap();
            a.persist_prefix(&store, &prompt_mtp[..p_mtp], &[]).unwrap();
            eprintln!("qwen4 mtp(prefill) kv={kv_mode:?} pos={p_mtp} exported_bytes={}", store.stats().bytes);
        }
        let store2 = KvStore::open(KvStoreConfig::new(dir_a.clone(), 64 << 20), fp).unwrap();
        let mut b = ckpt.decoder().unwrap();
        b.enable_mtp().unwrap();
        assert_eq!(b.restore_prefix(&store2, &prompt_mtp, &[]).unwrap(), p_mtp);
        let b_l = b.prefill(&prompt_mtp[p_mtp..]).unwrap();
        let mut cur = greedy_token(&b_l).unwrap();
        assert_eq!(cur, cold_first);
        let first_drafts = b.propose_mtp(cur, 3).unwrap();
        assert_eq!(first_drafts, cold_drafts, "MTP {kv_mode:?}: restored drafts diverged from cold");
        let mut got = vec![cur];
        let verified = b.verify_greedy(cur, &first_drafts).unwrap();
        for t in verified {
            if got.len() < expected.len() { got.push(t); cur = t; }
        }
        while got.len() < expected.len() {
            let drafts = b.propose_mtp(cur, 3).unwrap();
            for t in b.verify_greedy(cur, &drafts).unwrap() {
                if got.len() < expected.len() { got.push(t); cur = t; }
            }
        }
        assert_eq!(got, expected, "MTP(a) {kv_mode:?}: restored MTP+verify diverged from cold");

        // (b) Persist after an MTP propose + verify cycle (`committed_pos > 0` in MTP KV!).
        let dir_b = temp_ssd_dir(&format!("mtp-b-{kv_mode:?}"));
        let mut history = prompt_mtp.clone();
        let persisted_len: usize;
        let expected_after: Vec<u32>;
        let expected_drafts_after: Vec<u32>;
        {
            let store = KvStore::open(KvStoreConfig::new(dir_b.clone(), 64 << 20), fp).unwrap();
            let mut a = ckpt.decoder().unwrap();
            a.enable_mtp().unwrap();
            let a_l = a.prefill(&prompt_mtp).unwrap();
            let first = greedy_token(&a_l).unwrap();
            let d0 = a.propose_mtp(first, 3).unwrap();
            let v0 = a.verify_greedy(first, &d0).unwrap();
            // `a` consumed `first` and any accepted drafts (`v0.len()` tokens total); last of `v0` is pending.
            history.push(first);
            history.extend_from_slice(&v0[..v0.len() - 1]);
            persisted_len = history.len();
            assert_eq!(a.position(), Some(persisted_len));
            a.persist_prefix(&store, &history, &[]).unwrap();
            eprintln!("qwen4 mtp(committed) kv={kv_mode:?} pos={persisted_len} exported_bytes={}", store.stats().bytes);
            // Continue `a` itself as ground truth for post-persist drafts + tokens.
            let next_in = *v0.last().unwrap();
            expected_drafts_after = a.propose_mtp(next_in, 3).unwrap();
            let mut ea = vec![next_in];
            let mut cur_a = next_in;
            for t in a.verify_greedy(cur_a, &expected_drafts_after).unwrap() {
                ea.push(t); cur_a = t;
            }
            while ea.len() < 6 {
                let da = a.propose_mtp(cur_a, 3).unwrap();
                for t in a.verify_greedy(cur_a, &da).unwrap() {
                    if ea.len() < 6 { ea.push(t); cur_a = t; }
                }
            }
            expected_after = ea;
        }
        let store_b2 = KvStore::open(KvStoreConfig::new(dir_b.clone(), 64 << 20), fp).unwrap();
        let mut b2 = ckpt.decoder().unwrap();
        b2.enable_mtp().unwrap();
        let mut query = history.clone();
        query.push(expected_after[0]);
        assert_eq!(b2.restore_prefix(&store_b2, &query, &[]).unwrap(), persisted_len);
        let b2_drafts = b2.propose_mtp(expected_after[0], 3).unwrap();
        assert_eq!(b2_drafts, expected_drafts_after, "MTP(b) {kv_mode:?}: committed MTP drafts diverged");
        let mut got_b2 = vec![expected_after[0]];
        let mut cur_b2 = expected_after[0];
        for t in b2.verify_greedy(cur_b2, &b2_drafts).unwrap() {
            if got_b2.len() < expected_after.len() { got_b2.push(t); cur_b2 = t; }
        }
        while got_b2.len() < expected_after.len() {
            let db = b2.propose_mtp(cur_b2, 3).unwrap();
            for t in b2.verify_greedy(cur_b2, &db).unwrap() {
                if got_b2.len() < expected_after.len() { got_b2.push(t); cur_b2 = t; }
            }
        }
        assert_eq!(got_b2, expected_after, "MTP(b) {kv_mode:?}: committed MTP continuation diverged");

        // Negative checks:
        // (1) Mismatched context_limit rejected cleanly.
        let mut bad_lim = ckpt.decoder_with_max_model_len(Some(cold.context_limit() - 1)).unwrap();
        bad_lim.enable_mtp().unwrap();
        assert!(bad_lim.restore_prefix(&store2, &prompt_mtp, &[]).is_err());

        // (2) Snapshot saved WITHOUT enable_mtp() must be rejected by an MTP-enabled fresh decoder.
        let dir_nomtp = temp_ssd_dir(&format!("nomtp-{kv_mode:?}"));
        {
            let store_nm = KvStore::open(KvStoreConfig::new(dir_nomtp.clone(), 64 << 20), fp).unwrap();
            let mut a_nm = ckpt.decoder().unwrap();
            a_nm.prefill(&prompt_mtp[..p_mtp]).unwrap();
            a_nm.persist_prefix(&store_nm, &prompt_mtp[..p_mtp], &[]).unwrap();
            let mut b_mtp = ckpt.decoder().unwrap();
            b_mtp.enable_mtp().unwrap();
            assert!(b_mtp.restore_prefix(&store_nm, &prompt_mtp, &[]).is_err());
        }
        let _ = fs::remove_dir_all(&dir_a);
        let _ = fs::remove_dir_all(&dir_b);
        let _ = fs::remove_dir_all(&dir_nomtp);
    }

    // 4) Malicious / corrupted metadata must never panic or over-allocate.
    {
        let ckpt = f_ple.open();
        let d0 = ckpt.decoder().unwrap();
        let fp = ckpt.kv_fingerprint(d0.context_limit(), "malicious");
        let crafted: &[(&str, Vec<u8>, Vec<Vec<u8>>)] = &[
            ("empty", vec![], vec![]),
            ("bad-version", vec![99, 0, 0, 0], vec![]),
            ("huge-layer-count", {
                let mut m = vec![1u8];
                m.extend_from_slice(&(d0.context_limit() as u64).to_le_bytes());
                m.extend_from_slice(&0i32.to_le_bytes());
                m.extend_from_slice(&u64::MAX.to_le_bytes());
                m
            }, vec![]),
            ("truncated-with-payload", vec![1u8, 32, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0], vec![vec![0u8; 16]]),
        ];
        for (name, meta, payload) in crafted {
            let dir = temp_ssd_dir(&format!("bad-{name}"));
            let store = KvStore::open(KvStoreConfig::new(dir.clone(), 16 << 20), fp).unwrap();
            assert!(store.submit(prompt_ple[..4].to_vec(), vec![], 5, meta.clone(), Box::new(payload.clone()), false));
            store.flush();
            let mut dec = ckpt.decoder().unwrap();
            assert!(dec.restore_prefix(&store, &prompt_ple, &[]).is_err(), "malicious meta {name} should fail");
            assert_eq!(dec.position(), None);
            let _ = fs::remove_dir_all(&dir);
        }

        // Regression: out-of-range `rope_delta` (+1 and i32::MIN) must be rejected cleanly.
        let dir_rd = temp_ssd_dir("qwen4-bad-rope-delta");
        let st_rd = KvStore::open(KvStoreConfig::new(dir_rd.clone(), 64 << 20), fp).unwrap();
        let mut a = ckpt.decoder().unwrap();
        a.prefill(&prompt_ple[..4]).unwrap();
        a.persist_prefix(&st_rd, &prompt_ple[..4], &[]).unwrap();
        let hit = st_rd.lookup(&prompt_ple, &[]).unwrap();
        let (hdr, raw_bufs): (_, Vec<Vec<u8>>) = st_rd
            .load(&hit, |h| Some(h.buffer_lens.iter().map(|&l| vec![0u8; l as usize]).collect()))
            .unwrap();
        for bad_delta in [1i32, -5i32, i32::MIN] {
            let mut m = hdr.meta.clone();
            // Layout: [v1:1][limit:8][rope_delta:4]...
            m[9..13].copy_from_slice(&bad_delta.to_le_bytes());
            let dir_b = temp_ssd_dir(&format!("qwen4-rd-{bad_delta}"));
            let st_b = KvStore::open(KvStoreConfig::new(dir_b.clone(), 64 << 20), fp).unwrap();
            assert!(st_b.submit(prompt_ple[..4].to_vec(), vec![], hdr.kind, m, Box::new(raw_bufs.clone()), false));
            st_b.flush();
            let mut dec = ckpt.decoder().unwrap();
            assert!(
                dec.restore_prefix(&st_b, &prompt_ple, &[]).is_err(),
                "Qwen4 invalid rope_delta={bad_delta} must be rejected"
            );
            let _ = fs::remove_dir_all(&dir_b);
        }
        let _ = fs::remove_dir_all(&dir_rd);
    }

    // 5) Regression: Qwen4 QSA mid-block 3D MRoPE boundary across SSD persist -> restore.
    //    Image occupies tokens [2..6) (2x2 merged grid, compress_ratio=4), so QSA block 1
    //    covers tokens [4..8) where token 4 has non-scalar 3D MRoPE [2, 3, 2]. Restoring at
    //    pos=6 and prefilling trailing text [6..24) must pool block 1 with token 4's exact 3D MRoPE!
    {
        use inferrax::vision::{ImageSpan, PromptMultimodal};
        use std::sync::Arc;

        let mut ckpt = f_qsa.open();
        ckpt.set_kv_cache(inferrax::KvCacheMode::Fp16);
        ckpt.set_shared_cache_bytes(64 << 20);
        ckpt.set_expert_cache_bytes(64 << 20).unwrap();
        let prompt_mm: Vec<u32> = (0..24).map(|i| ((i * 3 + 1) % 4) as u32).collect();
        let embeds: Vec<f32> = (0..4 * 256).map(|i| ((i as f32) * 0.13).sin() * 0.2).collect();
        let span = ImageSpan {
            start: 2,
            grid_thw: [1, 4, 4], // merged 2x2 = 4 image tokens at positions [2..6)
            n_tokens: 4,
            out_hidden: 256,
            hash: 0xfeed_beef,
            embeds: Arc::new(embeds),
        };
        let mm = Arc::new(PromptMultimodal::build(prompt_mm.len(), vec![span], 2, [11, 11, 10], true, 32));
        let keys = mm.keys();

        let mut cold = ckpt.decoder().unwrap();
        cold.set_multimodal(Some(Arc::clone(&mm)));
        let cold_l = cold.prefill(&prompt_mm).unwrap();
        let want = greedy_cont(&mut cold, cold_l.clone(), 4);

        let dir_mm = temp_ssd_dir("qwen4-qsa-mrope-midblock");
        let fp_mm = ckpt.kv_fingerprint(cold.context_limit(), "qsa-mm");
        {
            let store = KvStore::open(KvStoreConfig::new(dir_mm.clone(), 64 << 20), fp_mm).unwrap();
            let mut a = ckpt.decoder().unwrap();
            a.set_multimodal(Some(Arc::clone(&mm)));
            a.prefill(&prompt_mm[..6]).unwrap();
            a.persist_prefix(&store, &prompt_mm[..6], &keys).unwrap();
        }
        let store2 = KvStore::open(KvStoreConfig::new(dir_mm.clone(), 64 << 20), fp_mm).unwrap();
        let mut b = ckpt.decoder().unwrap();
        assert_eq!(b.restore_prefix(&store2, &prompt_mm, &keys).unwrap(), 6);
        b.set_multimodal(Some(Arc::clone(&mm)));
        let bl = b.prefill(&prompt_mm[6..]).unwrap();
        let max_diff = bl.iter().zip(&cold_l).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
        assert!(max_diff < 1e-3, "Qwen4 QSA mid-block 3D MRoPE logits diverged: max_diff={max_diff}");
        let got = greedy_cont(&mut b, bl, 4);
        assert_eq!(got, want, "Qwen4 QSA mid-block 3D MRoPE SSD restore must match cold decode bit-exact");
        let _ = fs::remove_dir_all(&dir_mm);
    }
}

#[test]
fn qwen4_heterogeneous_positions_cc4_matches_serial() {
    // 4 concurrent requests at distinct prompt lengths/positions exercising cc=4 batched
    // decode (heterogeneous `pos` + staggered completion + late arrival) bit-exact vs serial.
    let f = Fixture::with_bad_token(true, false, 0.5);
    let ckpt = f.open();
    let specs: [(&str, Vec<u32>, usize); 5] = [
        ("het-0", vec![0, 1, 2], 8),
        ("het-1", vec![1, 2, 0, 1, 2, 0, 1], 10),
        ("het-2", vec![2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0], 6),
        ("het-3", vec![0, 2, 1, 0, 2, 1, 0, 2, 1, 0, 2, 1, 0, 2, 1, 0, 2], 12),
        ("het-4", vec![1, 0, 2, 1, 0], 7),
    ];

    let mut expected = std::collections::HashMap::new();
    for (id, prompt, max_new) in &specs {
        let mut d = ckpt.decoder().unwrap();
        let mut logits = d.prefill(prompt).unwrap();
        let mut out = Vec::with_capacity(*max_new);
        for _ in 0..*max_new {
            let tok = greedy_token(&logits).unwrap();
            out.push(tok);
            if out.len() < *max_new {
                logits = d.step(tok).unwrap();
            }
        }
        expected.insert((*id).to_string(), out);
    }

    let mut sched = Scheduler::new(&ckpt, 4, 256).unwrap();
    for (id, prompt, max_new) in &specs[..4] {
        sched.submit(id, prompt.clone(), *max_new).unwrap();
    }
    let mut got: std::collections::HashMap<String, Vec<u32>> = std::collections::HashMap::new();
    let mut ticks = 0usize;
    let mut submitted_late = false;
    while !sched.is_empty() {
        for ev in sched.tick().unwrap() {
            assert!(ev.error.is_none(), "unexpected error for {}: {:?}", ev.id, ev.error);
            if let Some(tok) = ev.token {
                got.entry(ev.id).or_default().push(tok);
            }
        }
        ticks += 1;
        if !submitted_late && ticks == 4 {
            let (id, prompt, max_new) = &specs[4];
            sched.submit(id, prompt.clone(), *max_new).unwrap();
            submitted_late = true;
        }
    }
    for (id, _, _) in &specs {
        assert_eq!(
            got.get(*id).map(Vec::as_slice),
            Some(expected[*id].as_slice()),
            "heterogeneous cc=4 Qwen4 decode diverged for {id}"
        );
    }
}
