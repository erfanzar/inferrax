//! Clef decision models: `/v1/systemone` end to end on a tiny synthetic release, and an
//! opt-in parity check against the release's own loader on the real model.

use inferrax::{Checkpoint, Server, ServerConfig, clef};
use serde_json::{Value, json};
use std::fs;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;
use std::time::Instant;

struct Fixture(PathBuf);

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn safetensors(tensors: &[(String, Vec<usize>)], value: impl Fn(&str, usize) -> f32) -> Vec<u8> {
    let mut header = serde_json::Map::new();
    let mut data = Vec::new();
    for (name, shape) in tensors {
        let start = data.len();
        for i in 0..shape.iter().product::<usize>() {
            data.extend(value(name, i).to_le_bytes());
        }
        header.insert(name.clone(), json!({"dtype": "F32", "shape": shape, "data_offsets": [start, data.len()]}));
    }
    let mut header = Value::Object(header).to_string();
    while !header.len().is_multiple_of(8) {
        header.push(' ');
    }
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend(header.into_bytes());
    bytes.extend(data);
    bytes
}

/// A one-layer Qwen3.5 with hidden size 2, plus a head of width 4 when `head_hidden` is set.
fn fixture(head_hidden: Option<usize>) -> Fixture {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let dir = std::env::temp_dir().join(format!(
        "inferrax-clef-test-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    fs::create_dir_all(&dir).unwrap();
    let write = |name: &str, value: Value| fs::write(dir.join(name), value.to_string()).unwrap();
    write("config.json", json!({
        "model_type": "qwen3_5", "num_hidden_layers": 1, "hidden_size": 2,
        "linear_num_key_heads": 1, "linear_num_value_heads": 1,
        "linear_key_head_dim": 1, "linear_value_head_dim": 1, "linear_conv_kernel_dim": 2,
        "vocab_size": 5, "max_position_embeddings": 4096,
        "layer_types": ["linear_attention"], "tie_word_embeddings": false, "rms_norm_eps": 1e-6
    }));
    write("generation_config.json", json!({"eos_token_id": [4]}));
    let special = |id: u32, content: &str| {
        json!({"id": id, "content": content, "single_word": false, "lstrip": false,
               "rstrip": false, "normalized": false, "special": true})
    };
    write("tokenizer.json", json!({
        "version": "1.0", "truncation": null, "padding": null,
        "added_tokens": [special(3, "<|im_start|>"), special(4, "<|im_end|>")],
        "normalizer": null, "pre_tokenizer": {"type": "Whitespace"}, "post_processor": null,
        "decoder": {"type": "WordPiece", "prefix": "##", "cleanup": false},
        "model": {"type": "WordLevel", "unk_token": "<unk>",
                  "vocab": {"hello": 0, "world": 1, "<unk>": 2, "<|im_start|>": 3, "<|im_end|>": 4}}
    }));

    let layer = |name: &str| format!("model.layers.0.{name}");
    let mut backbone: Vec<(String, Vec<usize>)> = vec![
        ("model.embed_tokens.weight".into(), vec![5, 2]),
        ("lm_head.weight".into(), vec![5, 2]),
        ("model.norm.weight".into(), vec![2]),
        (layer("input_layernorm.weight"), vec![2]),
        (layer("post_attention_layernorm.weight"), vec![2]),
        (layer("linear_attn.in_proj_qkvz.weight"), vec![4, 2]),
        (layer("linear_attn.in_proj_ba.weight"), vec![2, 2]),
        (layer("linear_attn.conv1d.weight"), vec![3, 2, 1]),
        (layer("linear_attn.A_log"), vec![1]),
        (layer("linear_attn.dt_bias"), vec![1]),
        (layer("linear_attn.norm.weight"), vec![1]),
        (layer("linear_attn.out_proj.weight"), vec![2, 1]),
    ];
    for proj in ["gate", "up", "down"] {
        backbone.push((layer(&format!("mlp.{proj}_proj.weight")), vec![2, 2]));
    }
    let value = |_: &str, i: usize| ((i * 7 + 3) % 11) as f32 * 0.1 - 0.4;
    fs::write(dir.join("model.safetensors"), safetensors(&backbone, value)).unwrap();

    if let Some(h) = head_hidden {
        let (d, ff) = (4usize, 8usize);
        write("joint_head_config.json", json!({
            "hidden_size": h, "width": d, "routing_layers": 1, "layers": 1, "heads": 2, "feedforward": ff
        }));
        let mut head: Vec<(String, Vec<usize>)> = Vec::new();
        fn linear(head: &mut Vec<(String, Vec<usize>)>, name: &str, inputs: usize, outputs: usize, bias: bool) {
            head.push((format!("{name}.weight"), vec![outputs, inputs]));
            if bias {
                head.push((format!("{name}.bias"), vec![outputs]));
            }
        }
        for p in ["memory", "question", "option_question", "global", "option_context", "option_lexical"] {
            linear(&mut head, &format!("{p}_projection"), h, d, false);
        }
        linear(&mut head, "evidence_layers.0.feedforward.0", d, ff, true);
        linear(&mut head, "evidence_layers.0.feedforward.3", ff, d, true);
        linear(&mut head, "layers.0.linear1", d, ff, true);
        linear(&mut head, "layers.0.linear2", ff, d, true);
        linear(&mut head, "residual_scorer.0", d * 4, d, true);
        linear(&mut head, "residual_scorer.3", d, 1, true);
        for a in ["evidence_layers.0.attention", "layers.0.self_attn", "layers.0.multihead_attn"] {
            linear(&mut head, &format!("{a}.out_proj"), d, d, true);
            head.push((format!("{a}.in_proj_weight"), vec![3 * d, d]));
            head.push((format!("{a}.in_proj_bias"), vec![3 * d]));
        }
        for (name, width) in [
            ("hidden_norm", h), ("option_summary_norm", d), ("field_norm", d), ("option_norm", d),
            ("evidence_layers.0.query_norm", d), ("evidence_layers.0.memory_norm", d),
            ("evidence_layers.0.feedforward_norm", d), ("layers.0.norm1", d), ("layers.0.norm2", d),
            ("layers.0.norm3", d),
        ] {
            head.push((format!("{name}.weight"), vec![width]));
            head.push((format!("{name}.bias"), vec![width]));
        }
        head.push(("type_embedding.weight".into(), vec![3, d]));
        for scalar in ["prior_logit_scale", "joint_logit_scale", "residual_gate"] {
            head.push((scalar.into(), vec![]));
        }
        fs::write(dir.join("joint_head.safetensors"), safetensors(&head, value)).unwrap();
    }
    Fixture(dir)
}

fn config(f: &Fixture) -> ServerConfig {
    let mut cfg = ServerConfig::new(f.0.clone());
    cfg.port = 0;
    cfg.shared_cache_bytes = 0;
    cfg.expert_cache_bytes = 0;
    cfg.prefix_cache_disk_bytes = 0;
    cfg
}

fn serve(f: &Fixture, test: impl FnOnce(SocketAddr)) {
    // SAFETY: the fixture stays immutable until the server thread has joined.
    let server = unsafe { Server::start(config(f)) }.unwrap();
    let addr = server.local_addr();
    let shutdown = server.shutdown_handle();
    let handle = thread::spawn(move || server.run().unwrap());
    test(addr);
    shutdown.store(true, Ordering::SeqCst);
    handle.join().unwrap();
}

fn post(addr: SocketAddr, path: &str, body: &str) -> (u16, Value) {
    let mut s = TcpStream::connect(addr).unwrap();
    write!(
        s,
        "POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )
    .unwrap();
    let mut raw = String::new();
    s.read_to_string(&mut raw).unwrap();
    let (head, body) = raw.split_once("\r\n\r\n").unwrap();
    let status = head.split_whitespace().nth(1).unwrap().parse().unwrap();
    (status, serde_json::from_str(body).unwrap())
}

const REQUEST: &str = r#"{"model":"m","state":{"text":"hello world"},"questions":{
    "c":{"type":"choice","instructions":"hello","criteria":{"b":"world","a":"hello"}},
    "n":{"type":"noul"},
    "s":{"type":"score","criteria":["hello","world","hello world"]}}}"#;

#[test]
fn serves_systemone_and_refuses_chat_for_a_decision_model() {
    let f = fixture(Some(2));
    serve(&f, |addr| {
        let (status, body) = post(addr, "/v1/systemone", REQUEST);
        assert_eq!(status, 200, "{body}");
        let answers = &body["answers"];
        let sum = |v: &Value| v.as_object().unwrap().values().map(|p| p.as_f64().unwrap()).sum::<f64>();
        assert!((sum(&answers["c"]["probabilities"]) - 1.0).abs() < 1e-3);
        assert!((sum(&answers["s"]["probabilities"]) - 1.0).abs() < 1e-3);
        assert!((0.0..=1.0).contains(&answers["n"]["noul"].as_f64().unwrap()));
        assert!(["a", "b"].contains(&answers["c"]["choice"].as_str().unwrap()));
        assert_eq!(answers["s"]["legend"]["2"], "hello world");
        assert_eq!(body["usage"]["output_tokens"], 0);
        assert!(body["usage"]["input_tokens"].as_u64().unwrap() > 0);
        // The same request gives the same answer: nothing is carried over between requests.
        assert_eq!(post(addr, "/v1/systemone", REQUEST).1["answers"], body["answers"]);

        let (status, body) = post(addr, "/v1/chat/completions", r#"{"messages":[{"role":"user","content":"hello"}]}"#);
        assert_eq!(status, 400, "{body}");
        assert!(body["error"]["message"].as_str().unwrap().contains("/v1/systemone"));
        assert_eq!(post(addr, "/v1/systemone", r#"{"model":"m","state":1,"questions":{}}"#).0, 400);

        let with_image = |image: &str| {
            let mut request: Value = serde_json::from_str(REQUEST).unwrap();
            request["images"] = serde_json::json!([image]);
            let (status, body) = post(addr, "/v1/systemone", &request.to_string());
            assert_eq!(status, 400, "{body}");
            body["error"]["message"].as_str().unwrap().to_owned()
        };
        assert!(with_image("file:///etc/hosts").contains("files and links are not read"));
        assert!(with_image("https://example.com/a.png").contains("files and links are not read"));
        // Bare base64 of a JPEG starts with a slash; it is not a path.
        assert!(!with_image("/9j/4AAQSkZJRg==").contains("file"));
    });
}

#[test]
fn a_repeated_state_is_read_once_and_answers_the_same() {
    let f = fixture(Some(2));
    serve(&f, |addr| {
        let ask = |state: &str, instructions: &str| {
            let body = serde_json::json!({"model": "m", "state": state, "questions": {
                "c": {"type": "choice", "instructions": instructions, "criteria": {"a": "hello", "b": "world"}}}});
            let (status, body) = post(addr, "/v1/systemone", &body.to_string());
            assert_eq!(status, 200, "{body}");
            (body["answers"].clone(), body["usage"]["cached_tokens"].as_u64().unwrap())
        };
        // The same request without anything remembered.
        let fresh = |state: &str, instructions: &str| {
            assert_eq!(post(addr, "/v1/cache/clear", "{}").0, 200);
            let (answers, cached) = ask(state, instructions);
            assert_eq!(cached, 0);
            answers
        };
        let state = "hello world ".repeat(8);
        let longer = format!("{state} world hello");
        assert_eq!(ask(&state, "hello").1, 0);

        let (other_question, cached) = ask(&state, "world hello");
        assert!(cached > 0);
        let (appended, more) = ask(&longer, "world");
        assert_eq!(more, cached, "the appended state starts with the remembered one");
        let (appended_again, further) = ask(&longer, "hello");
        assert!(further > cached, "the memo moved to the end of the longer state");
        assert_eq!(ask(&"world hello ".repeat(8), "hello").1, 0, "another state is read in full");

        assert_eq!(other_question, fresh(&state, "world hello"));
        assert_eq!(appended, fresh(&longer, "world"));
        assert_eq!(appended_again, fresh(&longer, "hello"));
    });
}

#[test]
fn a_chat_model_has_no_systemone() {
    let f = fixture(None);
    serve(&f, |addr| {
        let (status, body) = post(addr, "/v1/systemone", REQUEST);
        assert_eq!(status, 400, "{body}");
    });
}

#[test]
fn a_head_that_does_not_fit_the_backbone_stops_the_server() {
    let f = fixture(Some(8));
    // SAFETY: the fixture is not modified while the server holds it.
    let error = unsafe { Server::start(config(&f)) }.err().expect("start must fail");
    assert!(error.contains("decision head"), "{error}");
}

/// Real weights against the reference loader. `CLEF_REFERENCE` holds `reference.json`
/// (per case: the reference `ids` and `logits`) and `requests/<case>.json`. Run with
/// `CLEF_MODEL_DIR=<model> CLEF_REFERENCE=<dir> cargo test --release --test clef -- --ignored --nocapture`.
#[test]
#[ignore = "needs a downloaded Clef model and reference outputs"]
fn matches_the_reference_on_the_real_model() {
    let model = PathBuf::from(std::env::var_os("CLEF_MODEL_DIR").expect("CLEF_MODEL_DIR"));
    let reference = PathBuf::from(std::env::var_os("CLEF_REFERENCE").expect("CLEF_REFERENCE"));
    let expected: Value = serde_json::from_slice(&fs::read(reference.join("reference.json")).unwrap()).unwrap();

    let tokenizer = tokenizers::Tokenizer::from_file(model.join("tokenizer.json")).unwrap();
    let head = clef::JointHead::load(&model).unwrap();
    // SAFETY: the model directory is not modified during the test.
    let mut checkpoint = unsafe { Checkpoint::open(&model) }.unwrap();
    checkpoint.set_shared_cache_bytes(8 << 30);

    for (name, want) in expected.as_object().unwrap() {
        // The raw bytes, so that the questions keep the order they were written in.
        let body = fs::read(reference.join("requests").join(format!("{name}.json"))).unwrap();
        let request = clef::Request::parse(&body).unwrap();
        if !request.images.is_empty() {
            continue; // images go through the server's vision encoder
        }
        let encoded = clef::encode(&tokenizer, &request, &[], clef::DEFAULT_MAX_LENGTH).unwrap();
        let want_ids: Vec<u32> = want["ids"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();

        let started = Instant::now();
        let mut decoder = checkpoint.decoder_with_max_model_len(Some(encoded.ids.len())).unwrap();
        let hidden = decoder.hidden_states(&encoded.ids).unwrap();
        let backbone = started.elapsed();
        let started = Instant::now();
        let logits = head.logits(&encoded, &request, hidden, |t| decoder.output_row(t)).unwrap();
        let head_time = started.elapsed();

        let worst = logits
            .iter()
            .zip(want["logits"].as_array().unwrap())
            .flat_map(|(ours, theirs)| {
                ours.iter().zip(theirs.as_array().unwrap()).map(|(a, b)| (a - b.as_f64().unwrap() as f32).abs())
            })
            .fold(0.0f32, f32::max);
        println!(
            "{name}: {} tokens, ids identical: {}, max logit difference {worst:.4}, backbone {:.0} ms, head {:.0} ms",
            encoded.ids.len(),
            encoded.ids == want_ids,
            backbone.as_secs_f64() * 1e3,
            head_time.as_secs_f64() * 1e3,
        );
        assert_eq!(encoded.ids, want_ids, "{name}");
        assert!(worst < 0.25, "{name}: logits differ by {worst}");
    }
}
