//! Writes text with a published model of the Llama family.
//!
//! Download one first, for example
//! [SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M) (270 MB):
//!
//! ```bash
//! mkdir -p models/SmolLM2-135M && cd models/SmolLM2-135M && \
//!     curl -fL --remote-name-all \
//!     https://huggingface.co/HuggingFaceTB/SmolLM2-135M/resolve/main/{config.json,tokenizer.json,model.safetensors}
//! ```
//!
//! ```bash
//! cargo run --release --features rocblas,miopen --example llama -- \
//!     models/SmolLM2-135M "The three most important inventions are"
//! ```
//!
//! A third argument sets how many tokens to write at most.
//!
//! With `--tune` at the end, it first looks for the fastest matrix products, see
//! [`Blas::tune`]. That takes some seconds. It saves the result next to the model, and
//! uses it from then on, also without `--tune`.
//!
//! To chat, use a model that was made for it, such as
//! [SmolLM2-360M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct).
//! It also needs `tokenizer_config.json`, which has the format of its chats. A system
//! message can follow. If there is a `generation_config.json`, tokens are drawn the way
//! it recommends:
//!
//! ```bash
//! cargo run --release --features rocblas,miopen --example llama -- \
//!     models/SmolLM2-360M-Instruct --chat "You are a friendly pirate."
//! ```
//!
//! Works for models with the architecture of Llama 1 to 3, Qwen2 or Qwen3, such as
//! [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B). That one thinks before it
//! answers, unless the message ends with `/no_think`. Others are refused, see
//! `Config::read`. Large ones come in several files, which
//! `model.safetensors.index.json` lists. Download that as well then.

use hpc::blas::{Blas, MatMut, MatRef, Scalar};
use hpc::nn::{
    self, Activation, Attention, Element, HeadNorm, KvCache, Nn, RotaryScaling, TensorFile,
    TensorMut, TensorRef, bf16, f16,
};
use hpc::{Buffer, Device, Stream};
use minijinja::{Environment, context, syntax::SyntaxConfig, value::Serde};
use serde_json::Value;
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    io::{BufRead, Write},
    path::Path,
    time::Instant,
};
use tokenizers::{DecodeOptions, EncodeOptions, Tokenizer};

/// Element type of the model. `f32` and `bf16` work too. For SmolLM2, `f16` is as fast
/// as `bf16` and much closer to `f32`, but larger values than 65504 would overflow.
type Real = f16;

/// The most tokens of a text, or of a chat with its answer. Some models allow fewer.
const CONTEXT: usize = 8192;
/// How many of them to read at once. More need more memory.
const STEP: usize = 512;
/// Room for an answer. Longer chats forget their first messages.
const ANSWER: usize = 512;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;

/// The types all parts need.
trait Number: Element + Scalar<Factor = f32> {}
impl Number for f32 {}
impl Number for f16 {}
impl Number for bf16 {}

#[derive(Debug, Clone)]
struct Config {
    /// Number of different tokens.
    vocab: usize,
    /// Features per token.
    width: usize,
    /// Features inside each MLP.
    hidden: usize,
    layers: usize,
    /// Heads for queries, and for keys and values. Several of the former can share
    /// one of the latter.
    heads: usize,
    kv_heads: usize,
    /// Features per head. All heads together can have more than a token.
    size: usize,
    /// Base of the rotary positions.
    rotary: f32,
    scaling: Option<RotaryScaling>,
    epsilon: f32,
    /// Whether queries, keys and values have a bias, as in Qwen2.
    biased: bool,
    /// Whether queries and keys have a norm, as in Qwen3.
    normed: bool,
    /// Whether the scores use the same matrix as the embedding.
    tied: bool,
    /// The most tokens it was made for.
    longest: usize,
    /// Tokens that end a text.
    ends: Vec<u32>,
}

/// One token or a list.
fn ends(json: &Value) -> Vec<u32> {
    let ids = match json {
        Value::Array(ids) => ids.iter().filter_map(Value::as_u64).collect(),
        id => Vec::from_iter(id.as_u64()),
    };
    ids.into_iter().map(|id| id as u32).collect()
}

impl Config {
    fn read(path: &Path) -> Result<Self> {
        let json: Value = serde_json::from_slice(&fs::read(path)?)?;
        let size = |key: &str| match json[key].as_u64() {
            Some(n) if n > 0 => Ok(n as usize),
            _ => Err(format!("config: no size `{key}`")),
        };
        // Newer files keep everything about rotary positions together.
        let (rotary, scaling) = match &json["rope_parameters"] {
            Value::Null => (&json, &json["rope_scaling"]),
            all => (all, all),
        };
        let kind = match &scaling["rope_type"] {
            Value::Null => &scaling["type"], // in old files
            kind => kind,
        };
        let architecture = json["model_type"].as_str().unwrap_or_default();
        let supported = ["llama", "qwen2", "qwen3"].contains(&architecture)
            && json["use_sliding_window"] != true
            && json["hidden_act"] == "silu"
            && json["attention_bias"] != true
            && json["mlp_bias"] != true
            && (kind.is_null() || kind == "default" || kind == "llama3");
        if !supported {
            return Err(
                "config: only the architectures of Llama 1 to 3, Qwen2 and Qwen3 are supported"
                    .into(),
            );
        }
        let scaling = if kind == "llama3" {
            let number = |key: &str| match scaling[key].as_f64() {
                Some(x) => Ok(x as f32),
                None => Err(format!("config: no number `{key}` for rotary positions")),
            };
            Some(RotaryScaling {
                factor: number("factor")?,
                low_freq_factor: number("low_freq_factor")?,
                high_freq_factor: number("high_freq_factor")?,
                original_context: number("original_max_position_embeddings")? as usize,
            })
        } else {
            None
        };
        let heads = size("num_attention_heads")?;
        let width = size("hidden_size")?;
        let config = Config {
            vocab: size("vocab_size")?,
            width,
            hidden: size("intermediate_size")?,
            layers: size("num_hidden_layers")?,
            heads,
            kv_heads: match json["num_key_value_heads"] {
                Value::Null => heads,
                _ => size("num_key_value_heads")?,
            },
            size: match json["head_dim"] {
                Value::Null if width.is_multiple_of(heads) => width / heads,
                _ => size("head_dim")?,
            },
            rotary: rotary["rope_theta"].as_f64().unwrap_or(10000.0) as f32,
            scaling,
            epsilon: json["rms_norm_eps"].as_f64().unwrap_or(1e-6) as f32,
            biased: architecture == "qwen2",
            normed: architecture == "qwen3",
            tied: json["tie_word_embeddings"] == true,
            longest: size("max_position_embeddings")?,
            ends: ends(&json["eos_token_id"]),
        };
        if !config.size.is_multiple_of(2) || !heads.is_multiple_of(config.kv_heads) {
            return Err(format!("config: sizes do not fit together: {config:?}").into());
        }
        Ok(config)
    }

    /// Features of the query of a token, and of what attention computes for it.
    fn query(&self) -> usize {
        self.heads * self.size
    }

    /// Features of the query, key and value of a token.
    fn qkv(&self) -> usize {
        (self.heads + 2 * self.kv_heads) * self.size
    }

    /// Where feature `i` of a query or key of one head is in the file.
    ///
    /// Rotary positions turn pairs of features. In the file, the partner of a feature
    /// is half a head away, here it is the next one.
    fn paired(&self, i: usize) -> usize {
        i / 2 + i % 2 * (self.size / 2)
    }
}

/// The weights in one or several files, with checked shapes. Only reads those that are
/// asked for, to need little main memory.
struct Weights<'a> {
    stream: &'a Stream,
    files: Vec<TensorFile>,
}

impl<'a> Weights<'a> {
    fn open(stream: &'a Stream, dir: &Path) -> Result<Self> {
        let index = dir.join("model.safetensors.index.json");
        let mut names = BTreeSet::from(["model.safetensors".to_string()]);
        if index.exists() {
            // Says which file has which weight.
            let json: Value = serde_json::from_slice(&fs::read(index)?)?;
            names = serde_json::from_value::<BTreeMap<String, String>>(json["weight_map"].clone())?
                .into_values()
                .collect();
        }
        let open = |name| TensorFile::open(dir.join(name));
        let files = names.iter().map(open).collect::<hpc::Result<_>>()?;
        Ok(Weights { stream, files })
    }

    fn values<T: Number>(&self, name: &str, shape: &[usize]) -> Result<Vec<T>> {
        let file = self.files.iter().find(|f| f.shape(name).is_ok());
        let file = file.ok_or(format!("there is no `{name}`"))?;
        let found = file.shape(name)?;
        if found != shape {
            return Err(format!("`{name}` has shape {found:?}, expected {shape:?}").into());
        }
        Ok(file.read(name)?)
    }

    fn load<T: Number>(&self, name: &str, shape: &[usize]) -> Result<Buffer<T>> {
        let values = self.values(&format!("{name}.weight"), shape)?;
        Ok(Buffer::from_slice(self.stream, &values)?)
    }

    /// One matrix that computes queries, keys and values, as [`Attention`] takes
    /// them.
    ///
    /// The rows of a head for queries and keys change places, see [`Config::paired`].
    fn qkv<T: Number>(&self, layer: &str, c: &Config) -> Result<Buffer<T>> {
        self.joined(layer, "weight", c, &[c.width])
    }

    /// The same for what is added to them.
    fn qkv_bias<T: Number>(&self, layer: &str, c: &Config) -> Result<Buffer<T>> {
        self.joined(layer, "bias", c, &[])
    }

    /// What the norm of queries or keys multiplies the features of each head by.
    fn head_norm<T: Number>(&self, layer: &str, part: &str, c: &Config) -> Result<Buffer<T>> {
        let name = format!("{layer}.self_attn.{part}_norm.weight");
        let values = self.values::<T>(&name, &[c.size])?;
        let values: Vec<T> = (0..c.size).map(|i| values[c.paired(i)]).collect();
        Ok(Buffer::from_slice(self.stream, &values)?)
    }

    fn joined<T: Number>(
        &self,
        layer: &str,
        kind: &str,
        c: &Config,
        row: &[usize],
    ) -> Result<Buffer<T>> {
        let size = c.size;
        let len: usize = row.iter().product();
        let mut all = Vec::with_capacity(c.qkv() * len);
        for (part, heads) in [("q", c.heads), ("k", c.kv_heads), ("v", c.kv_heads)] {
            let name = format!("{layer}.self_attn.{part}_proj.{kind}");
            let values = self.values::<T>(&name, &[&[heads * size], row].concat())?;
            for head in 0..heads {
                for i in 0..size {
                    let row = match part {
                        "v" => i,
                        _ => c.paired(i),
                    };
                    let start = (head * size + row) * len;
                    all.extend_from_slice(&values[start..start + len]);
                }
            }
        }
        Ok(Buffer::from_slice(self.stream, &all)?)
    }
}

struct Layer<T> {
    attention_norm: Buffer<T>,
    qkv: Buffer<T>,
    qkv_bias: Option<Buffer<T>>,
    /// For queries and keys.
    head_norms: Option<[Buffer<T>; 2]>,
    out: Buffer<T>,
    mlp_norm: Buffer<T>,
    gate: Buffer<T>,
    up: Buffer<T>,
    down: Buffer<T>,
}

struct Model<'s, T> {
    config: Config,
    /// The most texts at once, and the most tokens that attention looks back on.
    batch: usize,
    context: usize,
    /// The most to compute at once.
    step: usize,
    stream: &'s Stream,
    nn: Nn<'s>,
    blas: Blas<'s>,

    /// `[vocab, width]`
    embedding: Buffer<T>,
    layers: Vec<Layer<T>>,
    norm: Buffer<T>,
    /// Like `embedding`, which it is the same as if `None`.
    head: Option<Buffer<T>>,

    attention: Attention<T>,
    cache: KvCache<T>,
    /// The new tokens, and which of them are the last of each text.
    ids: Buffer<u32>,
    /// Looks up the same row for every token.
    zeros: Buffer<u32>,
    /// `[tokens, width]`, the vectors that all layers add to.
    state: Buffer<T>,
    normed: Buffer<T>,
    /// `[tokens, config.query()]`, and later the vectors to compute scores from.
    mixed: Buffer<T>,
    /// `[tokens, config.qkv()]`, before and after the norm of queries and keys, if
    /// there is one.
    projected: Buffer<T>,
    normed_qkv: Buffer<T>,
    /// `[tokens, hidden]`
    wide: [Buffer<T>; 3],
    /// `[texts, vocab]`
    scores: Buffer<T>,
}

/// `y = W * x + keep * y` for `n` tokens. In the file, `w` is `[outputs, inputs]` in
/// row-major order. As `blas` stores matrices by column, that is the transpose.
fn linear<T: Number>(
    blas: &mut Blas,
    w: &Buffer<T>,
    [outputs, inputs]: [usize; 2],
    x: &Buffer<T>,
    n: usize,
    keep: f32,
    y: &mut Buffer<T>,
) -> hpc::Result<()> {
    let w = MatRef::new(w, inputs, outputs)?.t();
    let x = MatRef::new(x, inputs, n)?;
    blas.gemm(1.0, w, x, keep, MatMut::new(y, outputs, n)?)
}

/// Prepares for calls of [`linear`] with the same sizes. Overwrites `y`.
fn tune<T: Number>(
    blas: &mut Blas,
    w: &Buffer<T>,
    [outputs, inputs]: [usize; 2],
    x: &Buffer<T>,
    n: usize,
    keep: f32,
    y: &mut Buffer<T>,
) -> hpc::Result<()> {
    let w = MatRef::new(w, inputs, outputs)?.t();
    let x = MatRef::new(x, inputs, n)?;
    blas.tune(1.0, w, x, keep, MatMut::new(y, outputs, n)?)?;
    Ok(())
}

impl<'s, T: Number> Model<'s, T> {
    /// `dir` has `config.json` and the weights.
    fn load(s: &'s Stream, dir: &Path, [batch, context]: [usize; 2], step: usize) -> Result<Self> {
        let mut c = Config::read(&dir.join("config.json"))?;
        // Models for chats may only have the end of an answer here.
        if let Ok(json) = fs::read(dir.join("generation_config.json")) {
            let json: Value = serde_json::from_slice(&json)?;
            c.ends.extend(ends(&json["eos_token_id"]));
        }
        let w = Weights::open(s, dir)?;
        let context = context.min(c.longest);
        let step = context.min(step);
        let layer = |i| -> Result<_> {
            let name = format!("model.layers.{i}");
            let load = |part: &str, shape: &[usize]| w.load(&format!("{name}.{part}"), shape);
            Ok(Layer {
                attention_norm: load("input_layernorm", &[c.width])?,
                qkv: w.qkv(&name, &c)?,
                qkv_bias: match c.biased {
                    true => Some(w.qkv_bias(&name, &c)?),
                    false => None,
                },
                head_norms: match c.normed {
                    true => Some([w.head_norm(&name, "q", &c)?, w.head_norm(&name, "k", &c)?]),
                    false => None,
                },
                out: load("self_attn.o_proj", &[c.width, c.query()])?,
                mlp_norm: load("post_attention_layernorm", &[c.width])?,
                gate: load("mlp.gate_proj", &[c.hidden, c.width])?,
                up: load("mlp.up_proj", &[c.hidden, c.width])?,
                down: load("mlp.down_proj", &[c.width, c.hidden])?,
            })
        };
        let attention = Attention::with_step(s, c.heads, [batch, context, c.query()], step)?;
        let attention = attention.with_kv_heads(c.kv_heads)?;
        let attention = match c.scaling {
            Some(scaling) => attention.with_scaled_rotary(c.rotary, scaling)?,
            None => attention.with_rotary(c.rotary)?,
        };
        let n = batch * step;
        let room = |features: usize| Buffer::zeroed(s, n * features);
        Ok(Model {
            batch,
            context,
            step,
            stream: s,
            nn: Nn::new(s)?,
            blas: Blas::new(s)?,
            embedding: w.load("model.embed_tokens", &[c.vocab, c.width])?,
            layers: (0..c.layers).map(layer).collect::<Result<_>>()?,
            norm: w.load("model.norm", &[c.width])?,
            head: match c.tied {
                true => None,
                false => Some(w.load("lm_head", &[c.vocab, c.width])?),
            },
            cache: KvCache::new(s, &attention, c.layers)?,
            attention,
            ids: Buffer::zeroed(s, n + batch)?,
            zeros: Buffer::zeroed(s, n)?,
            state: room(c.width)?,
            normed: room(c.width)?,
            mixed: room(c.width.max(c.query()))?,
            projected: room(c.qkv())?,
            normed_qkv: room(if c.normed { c.qkv() } else { 0 })?,
            wide: [room(c.hidden)?, room(c.hidden)?, room(c.hidden)?],
            scores: Buffer::zeroed(s, batch * c.vocab)?,
            config: c,
        })
    }

    /// Finds the fastest matrix products for writing `batch` texts at once.
    fn tune(&mut self) -> hpc::Result<()> {
        let (c, n) = (&self.config, self.batch);
        self.cache.clear_all();
        let Some(layer) = self.layers.first() else {
            return Ok(());
        };
        let head = self.head.as_ref().unwrap_or(&self.embedding);
        let [gate, active, _] = &mut self.wide;
        // The same as in `extend` and `next`. All layers have the same sizes.
        let (blas, x) = (&mut self.blas, &self.normed);
        let keep = if c.biased { 1.0 } else { 0.0 };
        let shape = [c.qkv(), c.width];
        tune(blas, &layer.qkv, shape, x, n, keep, &mut self.projected)?;
        tune(blas, &layer.gate, [c.hidden, c.width], x, n, 0.0, gate)?;
        let (x, y) = (&self.mixed, &mut self.state);
        tune(blas, &layer.out, [c.width, c.query()], x, n, 1.0, y)?;
        tune(blas, &layer.down, [c.width, c.hidden], active, n, 1.0, y)?;
        tune(blas, head, [c.vocab, c.width], x, n, 0.0, &mut self.scores)
    }

    /// Continues each text with up to `step` new tokens, or none. Leaves a
    /// vector for each of them in `normed`, with shape `[texts, most tokens, width]`.
    ///
    /// Texts can grow without end, but once there are more than `context` tokens,
    /// only by one at a time.
    fn extend(&mut self, new: &[&[u32]]) -> hpc::Result<()> {
        let (c, nn, blas) = (&self.config, &mut self.nn, &mut self.blas);
        let counts: Vec<usize> = new.iter().map(|ids| ids.len()).collect();
        let (texts, tokens) = (new.len(), counts.iter().copied().max().unwrap_or(0));
        self.cache.advance(nn, &counts)?;
        let (n, room) = (texts * tokens, self.batch * self.step);
        let mut numbers = vec![0; room + self.batch];
        for (text, ids) in new.iter().enumerate() {
            let start = text * tokens;
            numbers[start..start + ids.len()].copy_from_slice(ids);
            numbers[room + text] = (start + ids.len().saturating_sub(1)) as u32;
        }
        self.stream.write(&numbers, &mut self.ids)?;

        let (inner, all) = ([c.width], [n, c.width]);
        nn.embedding(
            TensorRef::new(&self.embedding, &[c.vocab, c.width])?,
            TensorRef::new(&self.ids, &[n])?,
            TensorMut::new(&mut self.state, &all)?,
        )?;
        let [gate, active, up] = &mut self.wide;
        let normed = &mut self.normed;
        for (i, layer) in self.layers.iter().enumerate() {
            // x += attention(norm(x))
            nn.rms_norm(
                TensorRef::new(&layer.attention_norm, &inner)?,
                c.epsilon,
                TensorRef::new(&self.state, &all)?,
                TensorMut::new(normed, &all)?,
            )?;
            let shape = [c.qkv(), c.width];
            let y = &mut self.projected;
            let mut keep = 0.0;
            if let Some(bias) = &layer.qkv_bias {
                // Every token starts with a copy of it.
                nn.embedding(
                    TensorRef::new(bias, &[1, c.qkv()])?,
                    TensorRef::new(&self.zeros, &[n])?,
                    TensorMut::new(y, &[n, c.qkv()])?,
                )?;
                keep = 1.0;
            }
            linear(blas, &layer.qkv, shape, normed, n, keep, y)?;
            let shape = [texts, tokens, c.qkv()];
            let mut qkv = &self.projected;
            if let Some([query, key]) = &layer.head_norms {
                let norm = HeadNorm {
                    query: TensorRef::new(query, &[c.size])?,
                    key: TensorRef::new(key, &[c.size])?,
                    epsilon: c.epsilon,
                };
                let y = TensorMut::new(&mut self.normed_qkv, &shape)?;
                self.attention
                    .normalize(nn, norm, TensorRef::new(qkv, &shape)?, y)?;
                qkv = &self.normed_qkv;
            }
            self.attention.extend(
                nn,
                blas,
                i,
                TensorRef::new(qkv, &shape)?,
                TensorMut::new(&mut self.mixed, &[texts, tokens, c.query()])?,
                &mut self.cache,
            )?;
            let shape = [c.width, c.query()];
            linear(
                blas,
                &layer.out,
                shape,
                &self.mixed,
                n,
                1.0,
                &mut self.state,
            )?;

            // x += down(silu(gate(norm(x))) * up(norm(x)))
            nn.rms_norm(
                TensorRef::new(&layer.mlp_norm, &inner)?,
                c.epsilon,
                TensorRef::new(&self.state, &all)?,
                TensorMut::new(normed, &all)?,
            )?;
            let shape = [c.hidden, c.width];
            linear(blas, &layer.gate, shape, normed, n, 0.0, gate)?;
            linear(blas, &layer.up, shape, normed, n, 0.0, up)?;
            let wide = [n, c.hidden];
            nn.activation(
                Activation::Silu,
                TensorRef::new(gate, &wide)?,
                TensorMut::new(active, &wide)?,
            )?;
            nn.mul(TensorRef::new(up, &wide)?, TensorMut::new(active, &wide)?)?;
            let shape = [c.width, c.hidden];
            linear(blas, &layer.down, shape, active, n, 1.0, &mut self.state)?;
        }
        nn.rms_norm(
            TensorRef::new(&self.norm, &inner)?,
            c.epsilon,
            TensorRef::new(&self.state, &all)?,
            TensorMut::new(normed, &all)?,
        )
    }

    /// Like [`extend`](Self::extend), but every text needs new tokens. Returns the
    /// scores for the token that follows, `vocab` for each text.
    fn next(&mut self, new: &[&[u32]]) -> hpc::Result<Vec<f32>> {
        assert!(new.iter().all(|ids| !ids.is_empty()));
        // Long ones take several steps, all of which end in the last.
        let most = new.iter().map(|ids| ids.len()).max().unwrap_or(0);
        for later in (0..most.div_ceil(self.step)).rev() {
            let part = |ids: &&[u32]| {
                let at = |later: usize| ids.len().saturating_sub(later * self.step);
                at(later + 1)..at(later)
            };
            let parts: Vec<_> = new.iter().map(|ids| &ids[part(ids)]).collect();
            self.extend(&parts)?;
        }
        let (c, texts) = (&self.config, new.len());
        let tokens = most.min(self.step);
        // Looks up rows of the result.
        self.nn.embedding(
            TensorRef::new(&self.normed, &[texts * tokens, c.width])?,
            TensorRef::with_offset(&self.ids, self.batch * self.step, &[texts])?,
            TensorMut::new(&mut self.mixed, &[texts, c.width])?,
        )?;
        let head = self.head.as_ref().unwrap_or(&self.embedding);
        let (shape, y) = ([c.vocab, c.width], &mut self.scores);
        linear(&mut self.blas, head, shape, &self.mixed, texts, 0.0, y)?;
        let mut scores = self.stream.read(&self.scores)?;
        scores.truncate(texts * c.vocab);
        Ok(nn::to_f32(scores))
    }
}

/// SplitMix64.
struct Rng(u64);

impl Rng {
    /// From 0 up to 1.
    fn uniform(&mut self) -> f32 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        ((z ^ (z >> 31)) >> 40) as f32 / (1u64 << 24) as f32
    }
}

/// How to draw the next token from the scores. Works as in Hugging Face transformers.
#[derive(Debug, Clone, PartialEq)]
struct Sampling {
    /// Higher ones choose unlikely tokens more often. 0 always takes the best.
    temperature: f64,
    /// Only draws from this many of the best tokens. 0 is for all.
    top_k: usize,
    /// Only draws from the best tokens that have this probability together.
    top_p: f64,
    /// Makes tokens less likely that the text already has, if greater than 1.
    penalty: f32,
}

impl Sampling {
    #[cfg(test)]
    const GREEDY: Sampling = Sampling {
        temperature: 0.0,
        top_k: 0,
        top_p: 1.0,
        penalty: 1.0,
    };

    /// What `generation_config.json` recommends, if there is one that does.
    fn read(dir: &Path) -> Result<Self> {
        let json = match fs::read(dir.join("generation_config.json")) {
            Ok(json) => serde_json::from_slice(&json)?,
            Err(_) => Value::Null,
        };
        Self::from_json(&json)
    }

    fn from_json(json: &Value) -> Result<Self> {
        let number = |key: &str, default: f64| match &json[key] {
            Value::Null => Ok(default),
            value => value
                .as_f64()
                .ok_or(format!("generation_config: `{key}` is not a number")),
        };
        // Always taking the best makes small models repeat themselves, so that is not
        // the default here.
        let temperature = if json["do_sample"] == true { 1.0 } else { 0.7 };
        let sampling = Sampling {
            temperature: number("temperature", temperature)?,
            top_k: number("top_k", 50.0)? as usize,
            top_p: number("top_p", 1.0)?,
            penalty: number("repetition_penalty", 1.0)? as f32,
        };
        if sampling.temperature < 0.0 || sampling.top_p <= 0.0 || sampling.penalty <= 0.0 {
            return Err(format!("generation_config: cannot use {sampling:?}").into());
        }
        Ok(sampling)
    }

    /// The tokens to draw from and their probabilities, the best first. `seen` tells
    /// for each token whether the text has it.
    fn choices(&self, scores: &mut [f32], seen: &[bool]) -> Vec<(u32, f64)> {
        if self.penalty != 1.0 {
            for (score, _) in scores.iter_mut().zip(seen).filter(|(_, seen)| **seen) {
                *score *= if *score < 0.0 {
                    self.penalty
                } else {
                    1.0 / self.penalty
                };
            }
        }
        let scores = &*scores;
        let ids = 0..scores.len() as u32;
        let score = |id: u32| scores[id as usize];
        if self.temperature == 0.0 {
            let best = ids.max_by(|&a, &b| score(a).total_cmp(&score(b)));
            return best.map(|id| (id, 1.0)).into_iter().collect();
        }
        let better = |a: &u32, b: &u32| score(*b).total_cmp(&score(*a));
        let mut best: Vec<u32> = ids.collect();
        if (1..best.len()).contains(&self.top_k) {
            best.select_nth_unstable_by(self.top_k, better);
            best.truncate(self.top_k);
        }
        best.sort_unstable_by(better);
        let top = f64::from(score(best[0]));
        let weight = |id: u32| ((f64::from(score(id)) - top) / self.temperature).exp();
        let mut choices: Vec<_> = best.into_iter().map(|id| (id, weight(id))).collect();
        if self.top_p < 1.0 {
            let enough = self.top_p * choices.iter().map(|c| c.1).sum::<f64>();
            let mut sum = 0.0;
            let count = choices.iter().take_while(|c| {
                let needed = sum < enough;
                sum += c.1;
                needed
            });
            let count = count.count();
            choices.truncate(count);
        }
        let sum: f64 = choices.iter().map(|c| c.1).sum();
        choices.iter_mut().for_each(|c| c.1 /= sum);
        choices
    }

    /// Draws one token.
    fn pick(&self, scores: &mut [f32], seen: &[bool], rng: &mut Rng) -> u32 {
        let choices = self.choices(scores, seen);
        let mut left = f64::from(rng.uniform());
        for &(id, probability) in &choices {
            left -= probability;
            if left < 0.0 {
                return id;
            }
        }
        choices[0].0 // after a rounding error
    }
}

/// Continues one text after another.
struct Writer<'s, T> {
    model: Model<'s, T>,
    tokenizer: Tokenizer,
    rng: Rng,
    sampling: Sampling,
    /// The tokens in the cache of the model.
    seen: Vec<u32>,
}

struct Written {
    ids: Vec<u32>,
    /// Tokens per second after the first, which includes reading the text before.
    speed: f64,
}

impl<'s, T: Number> Writer<'s, T> {
    fn load(s: &'s Stream, dir: &Path, context: usize) -> Result<Self> {
        Ok(Writer {
            model: Model::load(s, dir, [1, context], STEP)?,
            tokenizer: tokenizers::from_file(dir.join("tokenizer.json"))?,
            rng: Rng(1),
            sampling: Sampling::read(dir)?,
            seen: Vec::new(),
        })
    }

    fn encode(&self, text: &str, options: &EncodeOptions) -> Result<Vec<u32>> {
        Ok(self.tokenizer.encode(text, options).wait()?[0]
            .ids()
            .to_vec())
    }

    /// Keeps the tokens at the start of the cache that are the same in `ids`, except
    /// for the last of `ids`, which has to be read to get scores. Returns their number.
    fn keep(&mut self, ids: &[u32]) -> Result<usize> {
        let pairs = self.seen.iter().zip(ids);
        let mut same = pairs.take_while(|(a, b)| a == b).count();
        same = same.min(ids.len().saturating_sub(1));
        // A text that outgrew the cache has lost its start.
        if same == 0 || self.seen.len() > self.model.context {
            self.seen.clear();
            self.model.cache.clear_all();
            return Ok(0);
        }
        self.model.cache.truncate(0, same)?;
        self.seen.truncate(same);
        Ok(same)
    }

    /// Writes what follows `ids`, up to `most` tokens, and passes on the text piece
    /// by piece. Only reads what comes after the first difference to the last call.
    fn write(
        &mut self,
        ids: &[u32],
        most: usize,
        mut show: impl FnMut(&str) -> Result<()>,
    ) -> Result<Written> {
        let same = self.keep(ids)?;
        let mut new = ids[same..].to_vec();
        let options = DecodeOptions::default();
        let mut text = self.tokenizer.decode_stream(ids.to_vec(), options);
        let mut written = Vec::new();
        let mut used = vec![false; self.model.config.vocab];
        // The rest follows with the tokens to read.
        ids[..same].iter().for_each(|&id| used[id as usize] = true);
        let mut start = Instant::now();
        while written.len() < most {
            let mut seen = std::mem::take(&mut self.seen); // empty in case of an error
            new.iter().for_each(|&id| used[id as usize] = true);
            let mut scores = self.model.next(&[&new])?;
            seen.extend(&new);
            self.seen = seen;
            let id = self.sampling.pick(&mut scores, &used, &mut self.rng);
            if written.is_empty() {
                start = Instant::now();
            }
            if self.model.config.ends.contains(&id) {
                break;
            }
            written.push(id);
            // Nothing while a character is incomplete.
            if let Some(piece) = text.step(&[id])? {
                show(&piece)?;
            }
            new = vec![id];
        }
        let count = written.len().saturating_sub(1) as f64;
        Ok(Written {
            ids: written,
            speed: count / start.elapsed().as_secs_f64(),
        })
    }
}

/// How a model expects chats to be written, as a Jinja template.
struct Template {
    source: String,
    bos: String,
    eos: String,
}

impl Template {
    fn read(dir: &Path) -> Result<Self> {
        let path = dir.join("tokenizer_config.json");
        let json = fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        let json: Value = serde_json::from_slice(&json)?;
        let token = |key: &str| {
            let token = json[key].as_str().or(json[key]["content"].as_str());
            token.unwrap_or_default().to_string()
        };
        // Some models have it in a file of its own, and some have several.
        let own = dir.join("chat_template.jinja");
        let several = json["chat_template"].as_array();
        let default = several.and_then(|all| all.iter().find(|t| t["name"] == "default"));
        let source = if own.exists() {
            Some(fs::read_to_string(own)?)
        } else {
            let source = default.map_or(&json["chat_template"], |t| &t["template"]);
            source.as_str().map(String::from)
        };
        Ok(Template {
            source: source.ok_or("this model has no format for chats")?,
            bos: token("bos_token"),
            eos: token("eos_token"),
        })
    }

    /// The whole chat as text, up to where the next answer starts. Messages have a
    /// `role` and `content`.
    fn render(&self, messages: &[Value]) -> Result<String> {
        // As in Hugging Face transformers, which the templates are written for.
        let mut env = Environment::new();
        let syntax = SyntaxConfig::builder()
            .trim_blocks(true)
            .lstrip_blocks(true)
            .build()?;
        env.set_syntax(syntax);
        env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        env.add_function("raise_exception", |why: String| {
            let kind = minijinja::ErrorKind::InvalidOperation;
            Err::<String, _>(minijinja::Error::new(kind, why))
        });
        let values = context! {
            messages => minijinja::Value::from(Serde(messages)),
            bos_token => self.bos.as_str(),
            eos_token => self.eos.as_str(),
            add_generation_prompt => true,
        };
        Ok(env.render_str(&self.source, values)?)
    }
}

struct Chat<'s, T> {
    writer: Writer<'s, T>,
    template: Template,
    messages: Vec<Value>,
}

impl<T: Number> Chat<'_, T> {
    fn add(&mut self, role: &str, content: &str) {
        let message = serde_json::json!({ "role": role, "content": content });
        self.messages.push(message);
    }

    /// The tokens of the chat so far. Forgets the oldest questions and answers if
    /// there is no room. `None` if that is not enough.
    fn prompt(&mut self) -> Result<Option<Vec<u32>>> {
        let mut messages = self.messages.clone();
        loop {
            let text = self.template.render(&messages)?;
            // The template has added the special tokens.
            let ids = self.writer.encode(&text, &EncodeOptions::no_specials())?;
            if ids.len() + ANSWER.min(self.writer.model.context / 2) <= self.writer.model.context {
                self.messages = messages;
                return Ok(Some(ids));
            }
            let first = usize::from(messages[0]["role"] == "system");
            if messages.len() < first + 3 {
                return Ok(None);
            }
            messages.drain(first..first + 2);
        }
    }

    /// `None` if the question is too long. It is not part of the chat then.
    fn answer(
        &mut self,
        question: &str,
        show: impl FnMut(&str) -> Result<()>,
    ) -> Result<Option<Written>> {
        self.add("user", question);
        let Some(ids) = self.prompt()? else {
            self.messages.pop();
            return Ok(None);
        };
        let room = self.writer.model.context - ids.len();
        let written = self.writer.write(&ids, room, show)?;
        let options = DecodeOptions::default();
        let text = self.writer.tokenizer.decode(&written.ids, &options)?;
        self.add("assistant", &text);
        Ok(Some(written))
    }
}

fn show(piece: &str) -> Result<()> {
    print!("{piece}");
    Ok(std::io::stdout().flush()?)
}

fn main() -> Result<()> {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let tune = args.pop_if(|last| last == "--tune").is_some();
    let mut args = args.into_iter();
    let dir = args.next().unwrap_or("models/SmolLM2-135M".into());
    let prompt = args.next();
    let prompt = prompt.unwrap_or("The three most important inventions are".into());
    let last = args.next();
    let dir = Path::new(&dir);
    if !dir.join("config.json").exists() {
        let dir = dir.display();
        return Err(format!("no model in {dir}. See the top of examples/llama.rs").into());
    }
    let template = match prompt.as_str() {
        "--chat" => Some(Template::read(dir)?),
        _ => None,
    };

    let start = Instant::now();
    let stream = Stream::new(Device::first_discrete()?)?;
    let mut writer = Writer::<Real>::load(&stream, dir, CONTEXT)?;
    println!("loaded in {:.1} s", start.elapsed().as_secs_f64());
    let tuning = dir.join("tuning.txt");
    if writer.model.blas.load_tuning(&tuning)? || tune {
        let start = Instant::now();
        writer.model.tune()?;
        println!("tuned in {:.1} s", start.elapsed().as_secs_f64());
        // Also without `--tune`: the file may have been for other sizes.
        writer.model.blas.save_tuning(&tuning)?;
    }
    println!();

    if let Some(template) = template {
        let mut chat = Chat {
            writer,
            template,
            messages: Vec::new(),
        };
        if let Some(system) = last {
            chat.add("system", &system);
        }
        println!("Write a message, or press Ctrl+D to leave.");
        show("\n> ")?;
        for line in std::io::stdin().lock().lines() {
            let line = line?;
            if !line.trim().is_empty() {
                println!();
                match chat.answer(line.trim(), show)? {
                    Some(_) => println!(),
                    None => println!("That message is too long."),
                }
            }
            show("\n> ")?;
        }
        println!();
        return Ok(());
    }

    let most: usize = last.map_or(Ok(200), |a| a.parse())?;
    let ids = writer.encode(&prompt, &EncodeOptions::default())?;
    if ids.is_empty() || ids.len() > writer.model.context {
        return Err(format!(
            "the prompt has {} tokens, not 1 to {}",
            ids.len(),
            writer.model.context
        )
        .into());
    }
    print!("{prompt}");
    let Written { ids, speed } = writer.write(&ids, most, show)?;
    println!("\n\n{} tokens, {speed:.0} per second", ids.len());
    Ok(())
}

/// The expected results are from Hugging Face transformers 5.27, with `f32` on a CPU.
#[cfg(test)]
mod tests {
    use super::*;

    fn data(name: &str) -> std::path::PathBuf {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"));
        root.join("tests/data").join(name)
    }

    fn json(path: &Path) -> Value {
        serde_json::from_slice(&fs::read(path).unwrap()).unwrap()
    }

    fn ids(value: &Value) -> Vec<u32> {
        let ids = value.as_array().unwrap().iter();
        ids.map(|id| id.as_u64().unwrap() as u32).collect()
    }

    fn stream() -> Stream {
        Stream::new(Device::first_discrete().unwrap()).unwrap()
    }

    fn best(scores: &[f32]) -> u32 {
        let best = scores.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1));
        best.unwrap().0 as u32
    }

    /// Tiny models with random weights. The first has two query heads for each key
    /// head and a separate matrix for the scores. The second has scaled positions and
    /// comes in several files. In the last, the heads have more features together than a
    /// token.
    fn tiny<T: Number>(eps: f32) {
        tiny_model::<T>("tiny-llama", eps);
        tiny_model::<T>("tiny-llama-scaled", eps);
        tiny_model::<T>("tiny-qwen2", eps);
        tiny_model::<T>("tiny-qwen3", eps);
    }

    fn tiny_model<T: Number>(name: &str, eps: f32) {
        let s = stream();
        let dir = data(name);
        let expected = json(&dir.join("expected.json"));
        let ids = ids(&expected["ids"]);
        let expected: Vec<Vec<f32>> = serde_json::from_value(expected["logits"].clone()).unwrap();
        let mut model = Model::<T>::load(&s, &dir, [2, 20], 20).unwrap();
        let check = |got: &[f32], last: usize| {
            let pairs = got.iter().zip(&expected[last]);
            let far = pairs.map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
            assert_eq!(got.len(), 40);
            assert!(far < eps, "{name}, token {last}: off by {far}");
        };
        // One at a time, all at once, and two different texts.
        for i in 0..20 {
            check(&model.next(&[&ids[i..=i]]).unwrap(), i);
        }
        for n in 1..=20 {
            model.cache.clear_all();
            check(&model.next(&[&ids[..n]]).unwrap(), n - 1);
        }
        model.cache.clear_all();
        let got = model.next(&[&ids[..12], &ids[..5]]).unwrap();
        check(&got[..40], 11);
        check(&got[40..], 4);
        let got = model.next(&[&ids[12..13], &ids[5..9]]).unwrap();
        check(&got[..40], 12);
        check(&got[40..], 8);
        // In several steps, of which the second text needs fewer.
        for step in [1, 3, 7] {
            let mut model = Model::<T>::load(&s, &dir, [2, 20], step).unwrap();
            let got = model.next(&[&ids[..17], &ids[..4]]).unwrap();
            check(&got[..40], 16);
            check(&got[40..], 3);
            let got = model.next(&[&ids[17..18], &ids[4..19]]).unwrap();
            check(&got[..40], 17);
            check(&got[40..], 18);
        }
    }

    #[test]
    fn tiny_f32() {
        tiny::<f32>(1e-3);
    }

    #[test]
    fn tiny_f16() {
        tiny::<f16>(0.05);
    }

    #[test]
    fn tiny_bf16() {
        tiny::<bf16>(0.4);
    }

    /// The download is not part of the repository.
    #[test]
    fn writes_the_same_as_the_original() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("models/SmolLM2-135M");
        if !dir.join("model.safetensors").exists() {
            eprintln!("skipped: no model in {}", dir.display());
            return;
        }
        let s = stream();
        let tokenizer = tokenizers::from_file(dir.join("tokenizer.json")).unwrap();
        let mut model = Model::<f32>::load(&s, &dir, [1, 64], STEP).unwrap();
        model.tune().unwrap(); // must not change what it writes
        for case in json(&data("smollm2-135m.json")).as_array().unwrap() {
            let prompt = case["prompt"].as_str().unwrap();
            let encoded = tokenizer.encode(prompt, &EncodeOptions::default());
            let mut new = encoded.wait().unwrap()[0].ids().to_vec();
            assert_eq!(new, ids(&case["ids"]));
            let mut stream = tokenizer.decode_stream(new.clone(), DecodeOptions::default());
            let (mut written, mut text) = (Vec::new(), String::new());
            model.cache.clear_all();
            for _ in 0..40 {
                let id = best(&model.next(&[&new]).unwrap());
                text += &stream.step(&[id]).unwrap().unwrap_or_default();
                written.push(id);
                new = vec![id];
            }
            assert_eq!(written, ids(&case["greedy"]), "{prompt}");
            assert_eq!(text, case["text"].as_str().unwrap());
        }
    }

    /// Compares the probabilities with those of transformers.
    #[test]
    fn draws_tokens_like_the_original() {
        let expected = json(&data("sampling.json"));
        let numbers = expected["scores"].as_array().unwrap();
        let scores: Vec<f32> = numbers.iter().map(|x| x.as_f64().unwrap() as f32).collect();
        let mut seen = vec![false; scores.len()];
        for id in ids(&expected["seen"]) {
            seen[id as usize] = true;
        }
        for case in expected["cases"].as_array().unwrap() {
            let sampling = Sampling::from_json(case).unwrap();
            let choices = sampling.choices(&mut scores.clone(), &seen);
            let all = case["probabilities"].as_object().unwrap();
            assert_eq!(choices.len(), all.len(), "{sampling:?}");
            assert!(choices.is_sorted_by(|a, b| a.1 >= b.1));
            for (id, p) in &choices {
                let e = all[&id.to_string()].as_f64().unwrap();
                assert!((p - e).abs() < 1e-6, "{sampling:?}, {id}: {p}, not {e}");
            }
            // Draws them that often. The error is about 5 standard deviations.
            let (mut rng, mut counts) = (Rng(7), vec![0; scores.len()]);
            for _ in 0..20000 {
                counts[sampling.pick(&mut scores.clone(), &seen, &mut rng) as usize] += 1;
            }
            for (id, p) in choices {
                let share = f64::from(std::mem::take(&mut counts[id as usize])) / 20000.0;
                assert!(
                    (share - p).abs() < 0.018,
                    "{sampling:?}, {id}: {share}, not {p}"
                );
            }
            assert!(counts.iter().all(|&n| n == 0));
        }

        let best = (0..scores.len()).max_by(|&a, &b| scores[a].total_cmp(&scores[b]));
        let greedy = Sampling::GREEDY.pick(&mut scores.clone(), &seen, &mut Rng(1));
        assert_eq!(Some(greedy as usize), best);
        let read = |text: &str| Sampling::from_json(&serde_json::from_str(text).unwrap());
        assert_eq!(read("{}").unwrap(), read("null").unwrap());
        assert!(read(r#"{"top_p": 0}"#).is_err());
        assert!(read(r#"{"temperature": "high"}"#).is_err());
    }

    #[test]
    fn refuses_other_architectures() {
        let config = fs::read_to_string(data("tiny-llama/config.json")).unwrap();
        let path = std::env::temp_dir().join(format!("hpc-test-{}.json", std::process::id()));
        let read = |from: &str, to: &str| {
            assert!(config.contains(from));
            fs::write(&path, config.replace(from, to)).unwrap();
            let config = Config::read(&path);
            fs::remove_file(&path).unwrap();
            config
        };
        assert!(read("silu", "silu").is_ok());
        for (from, to) in [
            (r#""llama""#, r#""qwen3_moe""#),
            (r#""llama""#, r#""qwen2", "use_sliding_window": true"#),
            ("silu", "gelu"),
            (r#""attention_bias": false"#, r#""attention_bias": true"#),
            (r#""mlp_bias": false"#, r#""mlp_bias": true"#),
            (r#""default""#, r#""yarn""#),
            (r#""head_dim": 12"#, r#""head_dim": 15"#),
            (r#""num_key_value_heads": 2"#, r#""num_key_value_heads": 3"#),
            (r#""hidden_size": 48"#, r#""hidden_size": 0"#),
        ] {
            assert!(read(from, to).is_err(), "{to}");
        }
        let biased = |to| read(r#""llama""#, to).unwrap().biased;
        assert!(biased(r#""qwen2""#) && !biased(r#""llama""#));
        let normed = |to| read(r#""llama""#, to).unwrap().normed;
        assert!(normed(r#""qwen3""#) && !normed(r#""qwen2""#));
        // Needs its numbers.
        assert!(read(r#""default""#, r#""llama3""#).is_err());
        // As in the files of Llama 3.1, which are older.
        let old = r#""rope_theta": 7.0, "rope_scaling": {"rope_type": "llama3", "factor": 8.0,
            "low_freq_factor": 1.0, "high_freq_factor": 4.0,
            "original_max_position_embeddings": 8192}, "unused": {"#;
        let old = read(r#""rope_parameters": {"#, old).unwrap();
        let scaling = RotaryScaling {
            factor: 8.0,
            low_freq_factor: 1.0,
            high_freq_factor: 4.0,
            original_context: 8192,
        };
        assert_eq!((old.rotary, old.scaling), (7.0, Some(scaling)));
    }

    #[test]
    fn formats_chats() {
        let cases = json(&data("chat.json"));
        for case in cases["templates"].as_array().unwrap() {
            let text = |key: &str| case[key].as_str().unwrap().to_string();
            let template = Template {
                source: text("template"),
                bos: text("bos"),
                eos: text("eos"),
            };
            let messages = case["messages"].as_array().unwrap();
            let got = template.render(messages).unwrap();
            assert_eq!(got, text("expected"), "{}", case["name"]);
            if case["name"] == "own" {
                // Two answers in a row, which the template refuses.
                let twice = serde_json::json!([{ "role": "assistant", "content": "" }]);
                let error = template.render(twice.as_array().unwrap()).unwrap_err();
                assert!(error.to_string().contains("must alternate"), "{error}");
            }
        }
    }

    /// The downloads are not part of the repository.
    #[test]
    fn answers_the_same_as_the_original() {
        chats_like("SmolLM2-360M-Instruct", "chat.json", 512);
    }

    #[test]
    fn answers_the_same_as_qwen() {
        chats_like("Qwen2.5-0.5B-Instruct", "chat-qwen2.5.json", 512);
    }

    /// Thinks before the first answer.
    #[test]
    fn answers_the_same_as_qwen3() {
        chats_like("Qwen3-0.6B", "chat-qwen3.json", 1024);
    }

    fn chats_like(model: &str, expected: &str, context: usize) {
        let models = Path::new(env!("CARGO_MANIFEST_DIR")).join("models");
        let dir = models.join(model);
        if !dir.join("model.safetensors").exists() {
            eprintln!("skipped: no model in {}", dir.display());
            return;
        }
        let s = stream();
        let new_chat = |context| {
            let mut writer = Writer::<f32>::load(&s, &dir, context).unwrap();
            writer.sampling = Sampling::GREEDY;
            Chat {
                writer,
                template: Template::read(&dir).unwrap(),
                messages: Vec::new(),
            }
        };
        let mut chat = new_chat(context);
        let mut last = 0;
        for turn in json(&data(expected))["turns"].as_array().unwrap() {
            // It goes on without reading everything again. The format of Qwen3 leaves
            // out what the model thought before, so there only up to the last answer.
            let (seen, prompt) = (chat.writer.seen.clone(), ids(&turn["prompt"]));
            let kept = chat.writer.keep(&prompt).unwrap();
            assert_eq!(chat.writer.model.cache.lens(), [kept]);
            assert!(kept == seen.len() || model.starts_with("Qwen3") && kept >= last);
            last = prompt.len() - 5; // without the start of the answer
            let mut shown = String::new();
            let show = |piece: &str| {
                shown += piece;
                Ok(())
            };
            let written = chat.answer(turn["question"].as_str().unwrap(), show);
            assert_eq!(written.unwrap().unwrap().ids, ids(&turn["reply"]));
            assert_eq!(shown, turn["text"].as_str().unwrap());
            assert!(chat.writer.seen.starts_with(&ids(&turn["prompt"])));
        }

        // Without room, it forgets the first messages, but not the system's.
        let mut chat = new_chat(128);
        chat.add("system", "Be brief.");
        for i in 0..6 {
            let question = format!("What is {i} plus {i}?");
            assert!(chat.answer(&question, |_| Ok(())).unwrap().is_some());
            assert!(chat.writer.seen.len() <= 128);
            assert_eq!(chat.messages[0]["role"], "system");
            assert_eq!(chat.messages[1]["role"], "user");
        }
        assert!(chat.messages.len() < 13);
        let before = chat.messages.clone();
        assert!(
            chat.answer(&"long ".repeat(200), |_| Ok(()))
                .unwrap()
                .is_none()
        );
        assert_eq!(chat.messages, before);
        assert!(chat.answer("Hi", |_| Ok(())).unwrap().is_some());
    }
}
