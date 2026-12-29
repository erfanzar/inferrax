//! Cloudflare Clef decision models: a Qwen3.5 backbone plus a "joint schema head".
//!
//! A request is a `state` and a set of typed questions; the answer is a probability
//! for every allowed option, from one prefill. No tokens are generated.
//!
//! The backbone runs on the GPU like any Qwen3.5 checkpoint. The head is small and
//! runs on the CPU with Accelerate, following `joint_schema_model.py` of the release.

use std::{fmt, path::Path, sync::Arc};

use safetensors::{Dtype, SafeTensors};
use serde::de::{Deserialize, Deserializer, MapAccess, Visitor};
use serde_json::{Map, Value, json};
use tokenizers::Tokenizer;

use crate::{Checkpoint, Decoder, decoder::PromptSnapshot, vision::PromptMultimodal};

const SYSTEM_PROMPT: &str = "Read the complete state and schema. Decide every field jointly. Each answer \
must be exactly one of that field's allowed options.";
const HEAD_CONFIG: &str = "joint_head_config.json";
const HEAD_WEIGHTS: &str = "joint_head.safetensors";
/// Default prompt limit of the reference implementation.
pub const DEFAULT_MAX_LENGTH: usize = 16_384;
const MAX_QUESTIONS: usize = 64;
const MAX_OPTIONS: usize = 1024;
const LN_EPS: f32 = 1e-5;

// --------------------------------------------------------------------------- request

/// A JSON object that keeps the order of its keys: questions are numbered in the
/// prompt in the order the caller wrote them.
#[derive(Debug, Default)]
struct Ordered(Vec<(String, Value)>);

impl<'de> Deserialize<'de> for Ordered {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct V;
        impl<'de> Visitor<'de> for V {
            type Value = Ordered;
            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("an object of questions keyed by id")
            }
            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Ordered, A::Error> {
                let mut out: Vec<(String, Value)> = Vec::new();
                while let Some((k, v)) = map.next_entry::<String, Value>()? {
                    match out.iter_mut().find(|(existing, _)| *existing == k) {
                        Some(slot) => slot.1 = v,
                        None => out.push((k, v)),
                    }
                }
                Ok(Ordered(out))
            }
        }
        deserializer.deserialize_map(V)
    }
}

#[derive(serde::Deserialize)]
struct RawRequest {
    model: Option<String>,
    #[serde(default, deserialize_with = "present")]
    state: Option<Value>,
    #[serde(default)]
    questions: Ordered,
    #[serde(default)]
    images: Vec<String>,
}

/// `"state": null` is a state; only a missing key is not.
fn present<'de, D: Deserializer<'de>>(d: D) -> Result<Option<Value>, D::Error> {
    Value::deserialize(d).map(Some)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Noul,
    Choice,
    Score,
}

#[derive(Debug)]
struct Question {
    id: String,
    kind: Kind,
    instructions: String,
    /// `(option id, description)` in the order they are scored.
    options: Vec<(String, Value)>,
}

#[derive(Debug)]
pub struct Request {
    model: String,
    state: Value,
    questions: Vec<Question>,
    pub images: Vec<String>,
}

impl Request {
    pub fn parse(body: &[u8]) -> Result<Self, String> {
        let raw: RawRequest = serde_json::from_slice(body).map_err(|e| format!("invalid request: {e}"))?;
        let (Some(model), Some(state)) = (raw.model, raw.state) else {
            return Err("model and state are required".into());
        };
        if raw.questions.0.is_empty() {
            return Err("at least one question is required".into());
        }
        if raw.questions.0.len() > MAX_QUESTIONS {
            return Err(format!("at most {MAX_QUESTIONS} questions per request"));
        }
        let questions = raw
            .questions
            .0
            .into_iter()
            .map(|(id, q)| Question::parse(id, &q))
            .collect::<Result<Vec<_>, _>>()?;
        if questions.iter().map(|q| q.options.len()).sum::<usize>() > MAX_OPTIONS {
            return Err(format!("at most {MAX_OPTIONS} options per request"));
        }
        Ok(Self { model, state, questions, images: raw.images })
    }
}

impl Question {
    fn parse(id: String, q: &Value) -> Result<Self, String> {
        let kind = match q.get("type").and_then(Value::as_str) {
            Some("noul") => Kind::Noul,
            Some("choice") => Kind::Choice,
            Some("score") => Kind::Score,
            _ => return Err(format!("{id}: type must be noul, choice, or score")),
        };
        let instructions = match q.get("instructions") {
            None | Some(Value::Null) => id.clone(),
            Some(Value::String(s)) if s.is_empty() => id.clone(),
            Some(v) => render(v),
        };
        let criteria = q.get("criteria");
        let options = match kind {
            Kind::Noul => {
                let given = criteria.and_then(Value::as_object);
                [
                    ("true", "The proposition is true or the answer is yes."),
                    ("false", "The proposition is false or the answer is no."),
                ]
                .into_iter()
                .map(|(key, text)| {
                    let value = given.and_then(|m| m.get(key)).cloned().unwrap_or_else(|| text.into());
                    (key.to_owned(), value)
                })
                .collect()
            }
            // serde_json keeps object keys sorted, which is the order the model was trained with.
            Kind::Choice => criteria
                .and_then(Value::as_object)
                .map(|m| m.iter().map(|(k, v)| (k.clone(), v.clone())).collect::<Vec<_>>())
                .unwrap_or_default(),
            Kind::Score => criteria
                .and_then(Value::as_array)
                .map(|a| a.iter().enumerate().map(|(i, v)| (i.to_string(), v.clone())).collect())
                .unwrap_or_default(),
        };
        if options.is_empty() {
            return Err(format!(
                "{id}: criteria must be a non-empty {}",
                if kind == Kind::Score { "array" } else { "object" }
            ));
        }
        Ok(Self { id, kind, instructions, options })
    }

    fn type_name(&self) -> &'static str {
        match self.kind {
            Kind::Noul => "noul",
            Kind::Choice => "choice",
            Kind::Score => "score",
        }
    }
}

/// Python's `json.dumps(v, ensure_ascii=False, separators=(",", ":"), sort_keys=True)`;
/// strings are passed through. The prompt has to match the training one exactly.
fn render(value: &Value) -> String {
    match value {
        Value::String(s) => s.clone(),
        other => {
            let mut out = String::new();
            write_json(other, &mut out);
            out
        }
    }
}

fn write_json(value: &Value, out: &mut String) {
    match value {
        Value::Number(n) if n.is_f64() => out.push_str(&python_float(n.as_f64().unwrap_or(0.0))),
        Value::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_json(item, out);
            }
            out.push(']');
        }
        Value::Object(map) => write_object(map, out),
        other => out.push_str(&other.to_string()),
    }
}

fn write_object(map: &Map<String, Value>, out: &mut String) {
    out.push('{');
    for (i, (k, v)) in map.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(&Value::String(k.clone()).to_string());
        out.push(':');
        write_json(v, out);
    }
    out.push('}');
}

fn python_float(f: f64) -> String {
    let sci = format!("{f:e}");
    let Some((mantissa, exp)) = sci.split_once('e') else { return sci };
    let exp: i32 = exp.parse().unwrap_or(0);
    if f != 0.0 && !(-4..16).contains(&exp) {
        let sign = if exp < 0 { '-' } else { '+' };
        return format!("{mantissa}e{sign}{:02}", exp.abs());
    }
    let fixed = f.to_string();
    if fixed.contains('.') { fixed } else { format!("{fixed}.0") }
}

// --------------------------------------------------------------------------- encoding

struct Spans {
    question: (usize, usize),
    options: Vec<(usize, usize)>,
}

/// The token ids of one request and where each question and option sits in them.
pub struct Encoded {
    pub ids: Vec<u32>,
    /// Where image placeholder tokens start (directly after the system prompt).
    pub media_offset: usize,
    /// One past the last token of the state: everything before it does not depend on the questions.
    pub state_end: usize,
    spans: Vec<Spans>,
}

/// `media` is the already tokenized image placeholder block (empty for text).
/// Unlike the reference server, an over-long state is an error, never silently cut.
pub fn encode(tokenizer: &Tokenizer, request: &Request, media: &[u32], max_length: usize) -> Result<Encoded, String> {
    let tok = |text: &str| -> Result<Vec<u32>, String> {
        tokenizer
            .encode_fast(text, false)
            .map(|e| e.get_ids().to_vec())
            .map_err(|e| format!("tokenizer: {e}"))
    };
    let mut schema = tok("\n\nSCHEMA FIELDS:\n")?;
    let mut spans = Vec::with_capacity(request.questions.len());
    for (index, q) in request.questions.iter().enumerate() {
        schema.extend(tok(&format!(
            "\nFIELD {}\nID: {}\nTYPE: {}\nINSTRUCTION: ",
            index + 1,
            q.id,
            q.type_name()
        ))?);
        let start = schema.len();
        schema.extend(tok(&q.instructions)?);
        let question = (start, schema.len());
        schema.extend(tok("\nALLOWED OPTIONS:\n")?);
        let mut options = Vec::with_capacity(q.options.len());
        for (oi, (id, description)) in q.options.iter().enumerate() {
            schema.extend(tok(&format!("OPTION {}: ", oi + 1))?);
            let start = schema.len();
            let mut semantics = Map::new();
            semantics.insert("option_id".into(), id.clone().into());
            if !description.is_null() {
                semantics.insert("description".into(), description.clone());
            }
            let mut text = String::new();
            write_object(&semantics, &mut text);
            schema.extend(tok(&text)?);
            options.push((start, schema.len()));
            schema.extend(tok("\n")?);
        }
        schema.extend(tok("END FIELD\n")?);
        if question.0 == question.1 {
            return Err(format!("{}: instructions produced no tokens", q.id));
        }
        spans.push(Spans { question, options });
    }

    let mut ids = tok(&format!(
        "<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n<|im_start|>user\nSTATE:\n"
    ))?;
    let media_offset = ids.len();
    ids.extend_from_slice(media);
    let suffix = tok("\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nJOINT SCHEMA DECISIONS:")?;
    let state = tok(&render(&request.state))?;
    let total = ids.len() + state.len() + schema.len() + suffix.len();
    if total > max_length {
        return Err(format!("request needs {total} tokens; maximum is {max_length}"));
    }
    ids.extend(state);
    let offset = ids.len();
    let state_end = offset;
    for s in &mut spans {
        s.question = (s.question.0 + offset, s.question.1 + offset);
        for o in &mut s.options {
            *o = (o.0 + offset, o.1 + offset);
        }
    }
    ids.extend(schema);
    ids.extend(suffix);
    Ok(Encoded { ids, media_offset, state_end, spans })
}

// --------------------------------------------------------------------------- tensors

#[link(name = "Accelerate", kind = "framework")]
unsafe extern "C" {
    fn cblas_sgemm(
        order: i32,
        trans_a: i32,
        trans_b: i32,
        m: i32,
        n: i32,
        k: i32,
        alpha: f32,
        a: *const f32,
        lda: i32,
        b: *const f32,
        ldb: i32,
        beta: f32,
        c: *mut f32,
        ldc: i32,
    );
}

unsafe extern "C" {
    fn erff(x: f32) -> f32;
}

const ROW_MAJOR: i32 = 101;
const NO_TRANS: i32 = 111;
const TRANS: i32 = 112;

/// Row-major matrix.
#[derive(Clone)]
struct Mat {
    rows: usize,
    cols: usize,
    data: Vec<f32>,
}

impl Mat {
    fn zeros(rows: usize, cols: usize) -> Self {
        Self { rows, cols, data: vec![0.0; rows * cols] }
    }
    fn row(&self, i: usize) -> &[f32] {
        &self.data[i * self.cols..(i + 1) * self.cols]
    }
    fn row_mut(&mut self, i: usize) -> &mut [f32] {
        &mut self.data[i * self.cols..(i + 1) * self.cols]
    }
    fn add_assign(&mut self, other: &Mat) {
        for (a, b) in self.data.iter_mut().zip(&other.data) {
            *a += b;
        }
    }
    /// Adds the rows of `other` below; an empty matrix takes them over.
    fn append(&mut self, other: Mat) {
        if self.rows == 0 {
            *self = other;
            return;
        }
        assert_eq!(self.cols, other.cols, "head row width");
        self.rows += other.rows;
        self.data.extend_from_slice(&other.data);
    }
    /// Adds one vector to every row.
    fn add_row(&mut self, v: &[f32]) {
        for row in self.data.chunks_exact_mut(self.cols) {
            for (a, b) in row.iter_mut().zip(v) {
                *a += b;
            }
        }
    }
    fn gelu(mut self) -> Self {
        for x in &mut self.data {
            // SAFETY: erff is the C math library function and has no preconditions.
            *x = 0.5 * *x * (1.0 + unsafe { erff(*x * std::f32::consts::FRAC_1_SQRT_2) });
        }
        self
    }
    /// Mean of rows `start..end`.
    fn mean(&self, (start, end): (usize, usize)) -> Vec<f32> {
        let mut out = vec![0.0f32; self.cols];
        for i in start..end {
            for (o, v) in out.iter_mut().zip(self.row(i)) {
                *o += v;
            }
        }
        let n = (end - start) as f32;
        out.iter_mut().for_each(|v| *v /= n);
        out
    }
    fn from_rows(rows: &[Vec<f32>]) -> Self {
        let cols = rows.first().map_or(0, Vec::len);
        Self { rows: rows.len(), cols, data: rows.concat() }
    }
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn norm(a: &[f32]) -> f32 {
    dot(a, a).sqrt()
}

fn softmax(x: &mut [f32]) {
    let max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0;
    for v in x.iter_mut() {
        *v = (*v - max).exp();
        sum += *v;
    }
    x.iter_mut().for_each(|v| *v /= sum);
}

/// `weight` is `out x in`, as PyTorch stores it.
#[derive(Clone)]
struct Linear {
    weight: Mat,
    bias: Option<Vec<f32>>,
}

impl Linear {
    fn apply(&self, x: &Mat) -> Mat {
        assert_eq!(x.cols, self.weight.cols, "head linear shape");
        let mut y = Mat::zeros(x.rows, self.weight.rows);
        // SAFETY: x is rows x in, weight out x in, y rows x out; strides match those shapes.
        unsafe {
            cblas_sgemm(
                ROW_MAJOR, NO_TRANS, TRANS,
                x.rows as i32, self.weight.rows as i32, x.cols as i32,
                1.0, x.data.as_ptr(), x.cols as i32,
                self.weight.data.as_ptr(), self.weight.cols as i32,
                0.0, y.data.as_mut_ptr(), y.cols as i32,
            );
        }
        if let Some(bias) = &self.bias {
            y.add_row(bias);
        }
        y
    }
    fn apply_vec(&self, x: &[f32]) -> Vec<f32> {
        self.apply(&Mat { rows: 1, cols: x.len(), data: x.to_vec() }).data
    }
}

struct LayerNorm {
    weight: Vec<f32>,
    bias: Vec<f32>,
}

impl LayerNorm {
    fn apply(&self, x: &Mat) -> Mat {
        let mut y = x.clone();
        let n = x.cols as f32;
        for row in y.data.chunks_exact_mut(x.cols) {
            let mean = row.iter().sum::<f32>() / n;
            let var = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n;
            let scale = (var + LN_EPS).sqrt().recip();
            for ((v, w), b) in row.iter_mut().zip(&self.weight).zip(&self.bias) {
                *v = (*v - mean) * scale * w + b;
            }
        }
        y
    }
}

/// `torch.nn.MultiheadAttention`, batch size one, no mask.
struct Attention {
    query: Linear,
    key: Linear,
    value: Linear,
    out: Linear,
    heads: usize,
}

impl Attention {
    fn apply(&self, queries: &Mat, memory: &Mat) -> Mat {
        let (q, k, v) = (self.query.apply(queries), self.key.apply(memory), self.value.apply(memory));
        let width = q.cols;
        let dim = width / self.heads;
        let (n, len) = (q.rows, k.rows);
        let mut out = Mat::zeros(n, width);
        let mut scores = Mat::zeros(n, len);
        for head in 0..self.heads {
            let off = head * dim;
            // SAFETY: each head is a `dim`-wide column block of an `_ x width` matrix, addressed
            // by offsetting the pointer and keeping the stride at `width`.
            unsafe {
                cblas_sgemm(
                    ROW_MAJOR, NO_TRANS, TRANS,
                    n as i32, len as i32, dim as i32,
                    (dim as f32).sqrt().recip(), q.data.as_ptr().add(off), width as i32,
                    k.data.as_ptr().add(off), width as i32,
                    0.0, scores.data.as_mut_ptr(), len as i32,
                );
            }
            scores.data.chunks_exact_mut(len).for_each(softmax);
            // SAFETY: as above; `scores` is `n x len` and `out` is `n x width`.
            unsafe {
                cblas_sgemm(
                    ROW_MAJOR, NO_TRANS, NO_TRANS,
                    n as i32, dim as i32, len as i32,
                    1.0, scores.data.as_ptr(), len as i32,
                    v.data.as_ptr().add(off), width as i32,
                    0.0, out.data.as_mut_ptr().add(off), width as i32,
                );
            }
        }
        self.out.apply(&out)
    }
}

struct EvidenceLayer {
    query_norm: LayerNorm,
    memory_norm: LayerNorm,
    attention: Attention,
    ff_norm: LayerNorm,
    ff1: Linear,
    ff2: Linear,
}

impl EvidenceLayer {
    fn apply(&self, mut queries: Mat, memory: &Mat) -> Mat {
        let routed = self.attention.apply(&self.query_norm.apply(&queries), &self.memory_norm.apply(memory));
        queries.add_assign(&routed);
        let ff = self.ff2.apply(&self.ff1.apply(&self.ff_norm.apply(&queries)).gelu());
        queries.add_assign(&ff);
        queries
    }
}

/// `torch.nn.TransformerDecoderLayer(norm_first=True, activation="gelu")`.
struct DecoderLayer {
    self_attn: Attention,
    cross_attn: Attention,
    linear1: Linear,
    linear2: Linear,
    norm1: LayerNorm,
    norm2: LayerNorm,
    norm3: LayerNorm,
}

impl DecoderLayer {
    fn apply(&self, mut x: Mat, memory: &Mat) -> Mat {
        let h = self.norm1.apply(&x);
        x.add_assign(&self.self_attn.apply(&h, &h));
        let cross = self.cross_attn.apply(&self.norm2.apply(&x), memory);
        x.add_assign(&cross);
        let ff = self.linear2.apply(&self.linear1.apply(&self.norm3.apply(&x)).gelu());
        x.add_assign(&ff);
        x
    }
}

// --------------------------------------------------------------------------- loading

#[derive(serde::Deserialize)]
struct HeadConfig {
    hidden_size: usize,
    width: usize,
    routing_layers: usize,
    layers: usize,
    heads: usize,
    feedforward: usize,
}

struct Weights<'a>(SafeTensors<'a>);

impl Weights<'_> {
    fn floats(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>, String> {
        let t = self.0.tensor(name).map_err(|e| format!("{HEAD_WEIGHTS}: {name}: {e}"))?;
        if t.shape() != shape {
            return Err(format!("{HEAD_WEIGHTS}: {name}: shape {:?}, expected {shape:?}", t.shape()));
        }
        let bytes = t.data();
        match t.dtype() {
            Dtype::BF16 => Ok(bytes
                .chunks_exact(2)
                .map(|b| half::bf16::from_le_bytes([b[0], b[1]]).to_f32())
                .collect()),
            Dtype::F16 => Ok(bytes
                .chunks_exact(2)
                .map(|b| half::f16::from_le_bytes([b[0], b[1]]).to_f32())
                .collect()),
            Dtype::F32 => Ok(bytes
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect()),
            other => Err(format!("{HEAD_WEIGHTS}: {name}: unsupported dtype {other:?}")),
        }
    }
    fn mat(&self, name: &str, rows: usize, cols: usize) -> Result<Mat, String> {
        Ok(Mat { rows, cols, data: self.floats(name, &[rows, cols])? })
    }
    fn linear(&self, name: &str, inputs: usize, outputs: usize, bias: bool) -> Result<Linear, String> {
        Ok(Linear {
            weight: self.mat(&format!("{name}.weight"), outputs, inputs)?,
            bias: bias.then(|| self.floats(&format!("{name}.bias"), &[outputs])).transpose()?,
        })
    }
    fn norm(&self, name: &str, width: usize) -> Result<LayerNorm, String> {
        Ok(LayerNorm {
            weight: self.floats(&format!("{name}.weight"), &[width])?,
            bias: self.floats(&format!("{name}.bias"), &[width])?,
        })
    }
    fn attention(&self, name: &str, width: usize, heads: usize) -> Result<Attention, String> {
        let weight = self.floats(&format!("{name}.in_proj_weight"), &[3 * width, width])?;
        let bias = self.floats(&format!("{name}.in_proj_bias"), &[3 * width])?;
        let part = |i: usize| Linear {
            weight: Mat { rows: width, cols: width, data: weight[i * width * width..(i + 1) * width * width].to_vec() },
            bias: Some(bias[i * width..(i + 1) * width].to_vec()),
        };
        Ok(Attention {
            query: part(0),
            key: part(1),
            value: part(2),
            out: self.linear(&format!("{name}.out_proj"), width, width, true)?,
            heads,
        })
    }
    fn scalar(&self, name: &str) -> Result<f32, String> {
        Ok(self.floats(name, &[])?[0])
    }
}

pub struct JointHead {
    pub hidden_size: usize,
    hidden_norm: LayerNorm,
    memory_projection: Linear,
    question_projection: Linear,
    option_question_projection: Linear,
    global_projection: Linear,
    option_context_projection: Linear,
    option_lexical_projection: Linear,
    type_embedding: Mat,
    evidence: Vec<EvidenceLayer>,
    option_summary_norm: LayerNorm,
    layers: Vec<DecoderLayer>,
    field_norm: LayerNorm,
    option_norm: LayerNorm,
    scorer1: Linear,
    scorer2: Linear,
    prior_logit_scale: f32,
    joint_logit_scale: f32,
    residual_gate: f32,
}

impl JointHead {
    /// Whether a model directory is a Clef release.
    pub fn is_present(model_dir: &Path) -> bool {
        model_dir.join(HEAD_CONFIG).is_file() && model_dir.join(HEAD_WEIGHTS).is_file()
    }

    pub fn load(model_dir: &Path) -> Result<Self, String> {
        let config = std::fs::read(model_dir.join(HEAD_CONFIG)).map_err(|e| format!("{HEAD_CONFIG}: {e}"))?;
        let c: HeadConfig = serde_json::from_slice(&config).map_err(|e| format!("{HEAD_CONFIG}: {e}"))?;
        if c.heads == 0 || c.width == 0 || !c.width.is_multiple_of(c.heads) || c.layers > 64 || c.routing_layers > 64 {
            return Err(format!("{HEAD_CONFIG}: invalid width, heads or layer counts"));
        }
        let bytes = std::fs::read(model_dir.join(HEAD_WEIGHTS)).map_err(|e| format!("{HEAD_WEIGHTS}: {e}"))?;
        let w = Weights(SafeTensors::deserialize(&bytes).map_err(|e| format!("{HEAD_WEIGHTS}: {e}"))?);
        let (h, d, ff) = (c.hidden_size, c.width, c.feedforward);
        let projection = |name: &str| w.linear(name, h, d, false);
        Ok(Self {
            hidden_size: h,
            hidden_norm: w.norm("hidden_norm", h)?,
            memory_projection: projection("memory_projection")?,
            question_projection: projection("question_projection")?,
            option_question_projection: projection("option_question_projection")?,
            global_projection: projection("global_projection")?,
            option_context_projection: projection("option_context_projection")?,
            option_lexical_projection: projection("option_lexical_projection")?,
            type_embedding: w.mat("type_embedding.weight", 3, d)?,
            evidence: (0..c.routing_layers)
                .map(|i| {
                    let p = format!("evidence_layers.{i}");
                    Ok(EvidenceLayer {
                        query_norm: w.norm(&format!("{p}.query_norm"), d)?,
                        memory_norm: w.norm(&format!("{p}.memory_norm"), d)?,
                        attention: w.attention(&format!("{p}.attention"), d, c.heads)?,
                        ff_norm: w.norm(&format!("{p}.feedforward_norm"), d)?,
                        ff1: w.linear(&format!("{p}.feedforward.0"), d, ff, true)?,
                        ff2: w.linear(&format!("{p}.feedforward.3"), ff, d, true)?,
                    })
                })
                .collect::<Result<_, String>>()?,
            option_summary_norm: w.norm("option_summary_norm", d)?,
            layers: (0..c.layers)
                .map(|i| {
                    let p = format!("layers.{i}");
                    Ok(DecoderLayer {
                        self_attn: w.attention(&format!("{p}.self_attn"), d, c.heads)?,
                        cross_attn: w.attention(&format!("{p}.multihead_attn"), d, c.heads)?,
                        linear1: w.linear(&format!("{p}.linear1"), d, ff, true)?,
                        linear2: w.linear(&format!("{p}.linear2"), ff, d, true)?,
                        norm1: w.norm(&format!("{p}.norm1"), d)?,
                        norm2: w.norm(&format!("{p}.norm2"), d)?,
                        norm3: w.norm(&format!("{p}.norm3"), d)?,
                    })
                })
                .collect::<Result<_, String>>()?,
            field_norm: w.norm("field_norm", d)?,
            option_norm: w.norm("option_norm", d)?,
            scorer1: w.linear("residual_scorer.0", d * 4, d, true)?,
            scorer2: w.linear("residual_scorer.3", d, 1, true)?,
            prior_logit_scale: w.scalar("prior_logit_scale")?,
            joint_logit_scale: w.scalar("joint_logit_scale")?,
            residual_gate: w.scalar("residual_gate")?,
        })
    }

    /// What the head keeps of backbone rows it will only attend over: their projection,
    /// `width` values per token instead of `hidden_size`.
    fn remember(&self, hidden: Vec<f32>) -> Result<Mat, String> {
        if self.hidden_size == 0 || !hidden.len().is_multiple_of(self.hidden_size) {
            return Err("backbone hidden states do not match the head".into());
        }
        let rows = hidden.len() / self.hidden_size;
        let h = self.hidden_norm.apply(&Mat { rows, cols: self.hidden_size, data: hidden });
        Ok(self.memory_projection.apply(&h))
    }

    /// One logit per option of every question.
    ///
    /// `hidden` holds the backbone's final normalized states, `ids.len() * hidden_size` values.
    /// `output_row` returns the output-embedding row of a token.
    pub fn logits(
        &self,
        encoded: &Encoded,
        request: &Request,
        hidden: Vec<f32>,
        output_row: impl FnMut(u32) -> Result<Vec<f32>, String>,
    ) -> Result<Vec<Vec<f32>>, String> {
        self.score(encoded, request, Mat::zeros(0, self.memory_projection.weight.rows), hidden, output_row)
    }

    /// `earlier` is [`Self::remember`] of the first rows, `hidden` the raw states of the rest,
    /// which must cover every question and option.
    fn score(
        &self,
        encoded: &Encoded,
        request: &Request,
        earlier: Mat,
        hidden: Vec<f32>,
        mut output_row: impl FnMut(u32) -> Result<Vec<f32>, String>,
    ) -> Result<Vec<Vec<f32>>, String> {
        let (len, skip) = (encoded.ids.len(), earlier.rows);
        if skip >= len || hidden.len() != (len - skip) * self.hidden_size {
            return Err("backbone hidden states do not match the head".into());
        }
        if encoded.spans.iter().any(|s| s.question.0 < skip || s.options.iter().any(|o| o.0 < skip)) {
            return Err("questions must follow the remembered rows".into());
        }
        let h = self.hidden_norm.apply(&Mat { rows: len - skip, cols: self.hidden_size, data: hidden });
        let mut memory = earlier;
        memory.append(self.memory_projection.apply(&h));
        let global = h.row(len - skip - 1);
        let global_field = self.global_projection.apply_vec(global);
        // Mean of `h` over a span given in prompt positions.
        let mean = |(start, end): (usize, usize)| h.mean((start - skip, end - skip));

        let question_vectors: Vec<Vec<f32>> = encoded.spans.iter().map(|s| mean(s.question)).collect();
        let mut lexical = Vec::with_capacity(encoded.spans.len());
        let mut queries = Vec::new();
        for (spans, question_vector) in encoded.spans.iter().zip(&question_vectors) {
            let context = Mat::from_rows(&spans.options.iter().map(|&s| mean(s)).collect::<Vec<_>>());
            let mut words = Mat::zeros(spans.options.len(), self.hidden_size);
            for (i, &(start, end)) in spans.options.iter().enumerate() {
                for &id in &encoded.ids[start..end] {
                    let row = output_row(id)?;
                    if row.len() != self.hidden_size {
                        return Err("output embedding width does not match the head".into());
                    }
                    for (o, v) in words.row_mut(i).iter_mut().zip(&row) {
                        *o += v / (end - start) as f32;
                    }
                }
            }
            let mut q = self.option_context_projection.apply(&context);
            q.add_assign(&self.option_lexical_projection.apply(&words));
            q.add_row(&self.option_question_projection.apply_vec(question_vector));
            queries.extend_from_slice(&q.data);
            lexical.push(words);
        }

        let width = memory.cols;
        let mut routed = Mat { rows: queries.len() / width, cols: width, data: queries };
        for layer in &self.evidence {
            routed = layer.apply(routed, &memory);
        }
        let mut split = Vec::with_capacity(encoded.spans.len());
        let mut at = 0;
        for spans in &encoded.spans {
            let n = spans.options.len();
            split.push(Mat { rows: n, cols: width, data: routed.data[at * width..(at + n) * width].to_vec() });
            at += n;
        }

        let base = self.question_projection.apply(&Mat::from_rows(&question_vectors));
        let summaries: Vec<Vec<f32>> = split
            .iter()
            .enumerate()
            .map(|(i, options)| {
                let mut weights: Vec<f32> =
                    (0..options.rows).map(|j| dot(options.row(j), base.row(i)) / (width as f32).sqrt()).collect();
                softmax(&mut weights);
                let mut summary = vec![0.0; width];
                for (j, &weight) in weights.iter().enumerate() {
                    for (s, v) in summary.iter_mut().zip(options.row(j)) {
                        *s += weight * v;
                    }
                }
                summary
            })
            .collect();
        let mut fields = self.option_summary_norm.apply(&Mat::from_rows(&summaries));
        fields.add_assign(&base);
        fields.add_row(&global_field);
        for (i, q) in request.questions.iter().enumerate() {
            let kind = match q.kind {
                Kind::Noul => 0,
                Kind::Choice => 1,
                Kind::Score => 2,
            };
            for (f, v) in fields.row_mut(i).iter_mut().zip(self.type_embedding.row(kind)) {
                *f += v;
            }
        }
        for layer in &self.layers {
            fields = layer.apply(fields, &memory);
        }
        let fields = self.field_norm.apply(&fields);

        let prior_scale = self.prior_logit_scale.min(100.0f32.ln()).exp();
        let joint_scale = self.joint_logit_scale.min(100.0f32.ln()).exp();
        let gate = 1.0 / (1.0 + (-self.residual_gate).exp());
        let logits = split
            .iter()
            .zip(&lexical)
            .enumerate()
            .map(|(i, (routed, words))| {
                let mut anchor: Vec<f32> = question_vectors[i].iter().zip(global).map(|(a, b)| a + b).collect();
                let n = norm(&anchor).max(1e-12);
                anchor.iter_mut().for_each(|v| *v /= n);

                let options = self.option_norm.apply(routed);
                let field = fields.row(i);
                let mut features = Mat::zeros(options.rows, width * 4);
                for j in 0..options.rows {
                    let option = options.row(j);
                    let row = features.row_mut(j);
                    for k in 0..width {
                        row[k] = field[k];
                        row[width + k] = option[k];
                        row[2 * width + k] = field[k] * option[k];
                        row[3 * width + k] = (field[k] - option[k]).abs();
                    }
                }
                let residual = self.scorer2.apply(&self.scorer1.apply(&features).gelu());
                (0..options.rows)
                    .map(|j| {
                        let prior = prior_scale * dot(words.row(j), &anchor) / norm(words.row(j)).max(1e-12);
                        let cosine = dot(field, options.row(j)) / (norm(field) * norm(options.row(j))).max(1e-8);
                        prior + gate * (joint_scale * cosine + residual.data[j])
                    })
                    .collect()
            })
            .collect();
        Ok(logits)
    }
}

// --------------------------------------------------------------------------- decision

/// The last state tokens kept back from the memo: text appended to a state can change how
/// its old end is split into tokens.
const HELD_BACK: usize = 4;

/// The last state read, kept so that more questions about it, or about the same state with
/// text added at its end, cost only the new tokens.
pub struct Memo<'a> {
    decoder: Decoder<'a>,
    /// Prompt tokens up to [`HELD_BACK`] before the end of the state.
    prefix: Vec<u32>,
    /// Decoder state right after `prefix`.
    snapshot: PromptSnapshot,
    /// [`JointHead::remember`] of the rows of `prefix`.
    memory: Mat,
}

/// Run the backbone once and score every option. Text requests reuse and replace `memo`;
/// requests with images neither read nor touch it.
pub fn decide<'a>(
    head: &JointHead,
    checkpoint: &'a Checkpoint,
    request: &Request,
    encoded: &Encoded,
    multimodal: Option<Arc<PromptMultimodal>>,
    memo: &mut Option<Memo<'a>>,
) -> Result<Value, String> {
    let output_row = |decoder: &Decoder<'_>, token| decoder.output_row(token);
    if multimodal.is_some() {
        let mut decoder = checkpoint.decoder()?;
        decoder.set_multimodal(multimodal);
        let hidden = decoder.hidden_states(&encoded.ids)?;
        let logits = head.logits(encoded, request, hidden, |t| output_row(&decoder, t))?;
        return response(request, encoded, logits, 0);
    }

    let keep = encoded.state_end.saturating_sub(HELD_BACK);
    let prefix = &encoded.ids[..keep];
    // Anything that fails from here on leaves no memo behind.
    let reused = memo.take().filter(|m| prefix.starts_with(&m.prefix)).and_then(|mut m| {
        m.decoder.restore_prompt_snapshot(&m.snapshot).then_some(m)
    });
    let (mut decoder, mut memory, snapshot, cached) = match reused {
        Some(m) => (m.decoder, m.memory, Some(m.snapshot), m.prefix.len()),
        None => (checkpoint.decoder()?, Mat::zeros(0, 0), None, 0),
    };
    let snapshot = if cached < prefix.len() {
        memory.append(head.remember(decoder.hidden_states(&prefix[cached..])?)?);
        decoder.snapshot_prompt()
    } else {
        snapshot
    };
    let hidden = decoder.hidden_states(&encoded.ids[keep..])?;
    // The head takes the memory by value; the copy to keep is `width` floats per state token.
    let kept = memory.clone();
    let logits = head.score(encoded, request, memory, hidden, |t| output_row(&decoder, t))?;
    let answer = response(request, encoded, logits, cached)?;
    *memo = snapshot.map(|snapshot| Memo { decoder, prefix: prefix.to_vec(), snapshot, memory: kept });
    Ok(answer)
}

// --------------------------------------------------------------------------- response

fn round4(v: f32) -> f64 {
    (f64::from(v) * 10_000.0).round() / 10_000.0
}

/// The Jev/SystemOne `/v1/systemone` response body.
pub fn response(
    request: &Request,
    encoded: &Encoded,
    logits: Vec<Vec<f32>>,
    cached_tokens: usize,
) -> Result<Value, String> {
    let mut answers = Map::new();
    for (q, mut p) in request.questions.iter().zip(logits) {
        softmax(&mut p);
        if p.iter().any(|v| !v.is_finite()) {
            return Err("non-finite logit in the decision head".into());
        }
        let best = (1..p.len()).fold(0, |best, i| if p[i] > p[best] { i } else { best });
        let probabilities: Map<String, Value> =
            q.options.iter().zip(&p).map(|((id, _), &v)| (id.clone(), round4(v).into())).collect();
        let answer = match q.kind {
            Kind::Noul => json!({"type": "noul", "noul": round4(p[0])}),
            Kind::Choice => json!({
                "type": "choice",
                "choice": q.options[best].0,
                "confidence": round4(p[best]),
                "probabilities": probabilities,
            }),
            Kind::Score => {
                let score: f32 = p.iter().enumerate().map(|(i, v)| i as f32 * v).sum();
                let legend: Map<String, Value> =
                    q.options.iter().map(|(id, d)| (id.clone(), d.clone())).collect();
                json!({
                    "type": "score",
                    "score": round4(score),
                    "confidence": round4(p[best]),
                    "legend": legend,
                    "probabilities": probabilities,
                })
            }
        };
        answers.insert(q.id.clone(), answer);
    }
    Ok(json!({
        "model": request.model,
        "answers": answers,
        "usage": {"input_tokens": encoded.ids.len(), "output_tokens": 0, "cached_tokens": cached_tokens},
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn renders_like_python_json_dumps() {
        let v: Value = serde_json::from_str(
            r#"{"b": [1, 1250.0, 1e-7, 1e16, -0.5, 100000.0, true, null], "a": "đ \"x\"\n"}"#,
        )
        .unwrap();
        assert_eq!(
            render(&v),
            "{\"a\":\"đ \\\"x\\\"\\n\",\"b\":[1,1250.0,1e-07,1e+16,-0.5,100000.0,true,null]}"
        );
        assert_eq!(render(&Value::String("as is".into())), "as is");
    }

    #[test]
    fn keeps_question_order_and_orders_options_like_the_reference() {
        let r = Request::parse(
            br#"{"model":"m","state":null,"questions":{
                "z":{"type":"choice","criteria":{"b":"B","a":"A"}},
                "a":{"type":"noul","instructions":""},
                "s":{"type":"score","criteria":["low","high"]}}}"#,
        )
        .unwrap();
        let ids: Vec<_> = r.questions.iter().map(|q| q.id.as_str()).collect();
        assert_eq!(ids, ["z", "a", "s"]);
        let options = |i: usize| r.questions[i].options.iter().map(|o| o.0.as_str()).collect::<Vec<_>>();
        assert_eq!(options(0), ["a", "b"]);
        assert_eq!(options(1), ["true", "false"]);
        assert_eq!(options(2), ["0", "1"]);
        assert_eq!(r.questions[1].instructions, "a");
    }

    #[test]
    fn rejects_bad_requests() {
        for body in [
            r#"{"state":1,"questions":{"q":{"type":"noul"}}}"#,
            r#"{"model":"m","questions":{"q":{"type":"noul"}}}"#,
            r#"{"model":"m","state":1,"questions":{}}"#,
            r#"{"model":"m","state":1,"questions":{"q":{"type":"yes"}}}"#,
            r#"{"model":"m","state":1,"questions":{"q":{"type":"choice"}}}"#,
            r#"{"model":"m","state":1,"questions":{"q":{"type":"score","criteria":[]}}}"#,
        ] {
            assert!(Request::parse(body.as_bytes()).is_err(), "{body}");
        }
    }

    #[test]
    fn attention_matches_a_hand_computed_case() {
        let identity = || Linear {
            weight: Mat { rows: 2, cols: 2, data: vec![1.0, 0.0, 0.0, 1.0] },
            bias: None,
        };
        let attention =
            Attention { query: identity(), key: identity(), value: identity(), out: identity(), heads: 1 };
        let q = Mat { rows: 1, cols: 2, data: vec![2.0, 0.0] };
        let memory = Mat { rows: 2, cols: 2, data: vec![1.0, 0.0, 0.0, 1.0] };
        let out = attention.apply(&q, &memory);
        let weight = (2.0f32 / 2.0f32.sqrt()).exp() / ((2.0f32 / 2.0f32.sqrt()).exp() + 1.0);
        assert!((out.data[0] - weight).abs() < 1e-6 && (out.data[1] - (1.0 - weight)).abs() < 1e-6);
    }
}
