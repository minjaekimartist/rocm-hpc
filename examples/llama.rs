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
//! Works for models with the architecture of Llama 1 to 3. Others are refused, see
//! `Config::read`. Large ones come in several files, which
//! `model.safetensors.index.json` lists. Download that as well then.

use hpc::blas::{Blas, MatMut, MatRef, Scalar};
use hpc::nn::{
    Activation, Attention, Checkpoint, Element, KvCache, Nn, RotaryScaling, TensorMut, TensorRef,
    bf16, f16,
};
use hpc::{Buffer, Device, Stream};
use serde_json::Value;
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    io::Write,
    path::Path,
    time::Instant,
};
use tokenizers::{DecodeOptions, EncodeOptions};

/// Element type of the model. `f32` and `bf16` work too. For SmolLM2, `f16` is as fast
/// as `bf16` and much closer to `f32`, but larger values than 65504 would overflow.
type Real = f16;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;

/// The types all parts need.
trait Number: Element + Scalar<Factor = f32> + Into<f32> {
    fn new(x: f32) -> Self;
}

impl Number for f32 {
    fn new(x: f32) -> Self {
        x
    }
}

impl Number for f16 {
    fn new(x: f32) -> Self {
        f16::from_f32(x)
    }
}

impl Number for bf16 {
    fn new(x: f32) -> Self {
        bf16::from_f32(x)
    }
}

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
    /// Base of the rotary positions.
    rotary: f32,
    scaling: Option<RotaryScaling>,
    epsilon: f32,
    /// Whether the scores use the same matrix as the embedding.
    tied: bool,
    /// Tokens that end a text.
    ends: Vec<u32>,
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
        let supported = json["model_type"] == "llama"
            && json["hidden_act"] == "silu"
            && json["attention_bias"] != true
            && json["mlp_bias"] != true
            && (kind.is_null() || kind == "default" || kind == "llama3");
        if !supported {
            return Err("config: only the architecture of Llama 1 to 3 is supported".into());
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
        let ends = match &json["eos_token_id"] {
            Value::Array(ids) => ids.iter().filter_map(Value::as_u64).collect(),
            id => Vec::from_iter(id.as_u64()),
        };
        let config = Config {
            vocab: size("vocab_size")?,
            width: size("hidden_size")?,
            hidden: size("intermediate_size")?,
            layers: size("num_hidden_layers")?,
            heads,
            kv_heads: match json["num_key_value_heads"] {
                Value::Null => heads,
                _ => size("num_key_value_heads")?,
            },
            rotary: rotary["rope_theta"].as_f64().unwrap_or(10000.0) as f32,
            scaling,
            epsilon: json["rms_norm_eps"].as_f64().unwrap_or(1e-6) as f32,
            tied: json["tie_word_embeddings"] == true,
            ends: ends.into_iter().map(|id| id as u32).collect(),
        };
        let size = config.width / heads;
        let fits = config.width.is_multiple_of(heads)
            && size.is_multiple_of(2)
            && heads.is_multiple_of(config.kv_heads)
            && json["head_dim"].as_u64().is_none_or(|n| n == size as u64);
        if !fits {
            return Err(format!("config: sizes do not fit together: {config:?}").into());
        }
        Ok(config)
    }

    /// Features of the query, key and value of a token.
    fn qkv(&self) -> usize {
        self.width + 2 * self.kv_heads * self.width / self.heads
    }
}

/// The weights in one or several files, with checked shapes.
struct Weights<'a> {
    stream: &'a Stream,
    files: Vec<Checkpoint>,
}

impl<'a> Weights<'a> {
    fn read(stream: &'a Stream, dir: &Path) -> Result<Self> {
        let index = dir.join("model.safetensors.index.json");
        let mut names = BTreeSet::from(["model.safetensors".to_string()]);
        if index.exists() {
            // Says which file has which weight.
            let json: Value = serde_json::from_slice(&fs::read(index)?)?;
            names = serde_json::from_value::<BTreeMap<String, String>>(json["weight_map"].clone())?
                .into_values()
                .collect();
        }
        let read = |name| Checkpoint::read(dir.join(name));
        let files = names.iter().map(read).collect::<hpc::Result<_>>()?;
        Ok(Weights { stream, files })
    }

    fn values(&self, name: &str, shape: &[usize]) -> Result<&[f32]> {
        let name = format!("{name}.weight");
        let file = self.files.iter().find(|f| f.values(&name).is_ok());
        let file = file.ok_or(format!("there is no `{name}`"))?;
        let found = file.shape(&name)?;
        if found != shape {
            return Err(format!("`{name}` has shape {found:?}, expected {shape:?}").into());
        }
        Ok(file.values(&name)?)
    }

    fn load<T: Number>(&self, name: &str, shape: &[usize]) -> Result<Buffer<T>> {
        self.upload(self.values(name, shape)?)
    }

    fn upload<T: Number>(&self, values: &[f32]) -> Result<Buffer<T>> {
        let values: Vec<T> = values.iter().map(|&x| T::new(x)).collect();
        Ok(Buffer::from_slice(self.stream, &values)?)
    }

    /// One matrix that computes queries, keys and values, as [`Attention`] takes
    /// them.
    ///
    /// Rotary positions turn pairs of features. In the file, the partner of a feature
    /// is half a head away, here it is the next one. So the rows of a head for queries
    /// and keys change places.
    fn qkv<T: Number>(&self, layer: &str, c: &Config) -> Result<Buffer<T>> {
        let size = c.width / c.heads;
        let mut all = Vec::with_capacity(c.qkv() * c.width);
        for (part, heads) in [("q", c.heads), ("k", c.kv_heads), ("v", c.kv_heads)] {
            let name = format!("{layer}.self_attn.{part}_proj");
            let values = self.values(&name, &[heads * size, c.width])?;
            for head in 0..heads {
                for i in 0..size {
                    let row = match part {
                        "v" => i,
                        _ => i / 2 + i % 2 * (size / 2),
                    };
                    let start = (head * size + row) * c.width;
                    all.extend_from_slice(&values[start..start + c.width]);
                }
            }
        }
        self.upload(&all)
    }
}

struct Layer<T> {
    attention_norm: Buffer<T>,
    qkv: Buffer<T>,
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
    /// `[tokens, width]`, the vectors that all layers add to.
    state: Buffer<T>,
    normed: Buffer<T>,
    mixed: Buffer<T>,
    /// `[tokens, config.qkv()]`
    projected: Buffer<T>,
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

impl<'s, T: Number> Model<'s, T> {
    /// `dir` has `config.json` and the weights.
    fn load(s: &'s Stream, dir: &Path, [batch, context]: [usize; 2]) -> Result<Self> {
        let c = Config::read(&dir.join("config.json"))?;
        let w = Weights::read(s, dir)?;
        let layer = |i| -> Result<_> {
            let name = format!("model.layers.{i}");
            let load = |part: &str, shape: &[usize]| w.load(&format!("{name}.{part}"), shape);
            Ok(Layer {
                attention_norm: load("input_layernorm", &[c.width])?,
                qkv: w.qkv(&name, &c)?,
                out: load("self_attn.o_proj", &[c.width, c.width])?,
                mlp_norm: load("post_attention_layernorm", &[c.width])?,
                gate: load("mlp.gate_proj", &[c.hidden, c.width])?,
                up: load("mlp.up_proj", &[c.hidden, c.width])?,
                down: load("mlp.down_proj", &[c.width, c.hidden])?,
            })
        };
        let attention = Attention::new(s, c.heads, [batch, context, c.width])?;
        let attention = attention.with_kv_heads(c.kv_heads)?;
        let attention = match c.scaling {
            Some(scaling) => attention.with_scaled_rotary(c.rotary, scaling)?,
            None => attention.with_rotary(c.rotary)?,
        };
        let n = batch * context;
        let room = |features: usize| Buffer::zeroed(s, n * features);
        Ok(Model {
            batch,
            context,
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
            state: room(c.width)?,
            normed: room(c.width)?,
            mixed: room(c.width)?,
            projected: room(c.qkv())?,
            wide: [room(c.hidden)?, room(c.hidden)?, room(c.hidden)?],
            scores: Buffer::zeroed(s, batch * c.vocab)?,
            config: c,
        })
    }

    /// Continues each text with new tokens, any number of which can be 0. Leaves a
    /// vector for each of them in `normed`, with shape `[texts, most tokens, width]`.
    ///
    /// Texts can grow without end, but once there are more than `context` tokens,
    /// only by one at a time.
    fn extend(&mut self, new: &[&[u32]]) -> hpc::Result<()> {
        let (c, nn, blas) = (&self.config, &mut self.nn, &mut self.blas);
        let counts: Vec<usize> = new.iter().map(|ids| ids.len()).collect();
        let (texts, tokens) = (new.len(), counts.iter().copied().max().unwrap_or(0));
        self.cache.advance(nn, &counts)?;
        let (n, room) = (texts * tokens, self.batch * self.context);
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
            linear(blas, &layer.qkv, shape, normed, n, 0.0, &mut self.projected)?;
            self.attention.extend(
                nn,
                blas,
                i,
                TensorRef::new(&self.projected, &[texts, tokens, c.qkv()])?,
                TensorMut::new(&mut self.mixed, &[texts, tokens, c.width])?,
                &mut self.cache,
            )?;
            let shape = [c.width, c.width];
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
        self.extend(new)?;
        let (c, texts) = (&self.config, new.len());
        let tokens = new.iter().map(|ids| ids.len()).max().unwrap_or(0);
        // Looks up rows of the result.
        self.nn.embedding(
            TensorRef::new(&self.normed, &[texts * tokens, c.width])?,
            TensorRef::with_offset(&self.ids, self.batch * self.context, &[texts])?,
            TensorMut::new(&mut self.mixed, &[texts, c.width])?,
        )?;
        let head = self.head.as_ref().unwrap_or(&self.embedding);
        let (shape, y) = ([c.vocab, c.width], &mut self.scores);
        linear(&mut self.blas, head, shape, &self.mixed, texts, 0.0, y)?;
        let mut scores = self.stream.read(&self.scores)?;
        scores.truncate(texts * c.vocab);
        Ok(scores.into_iter().map(Into::into).collect())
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

/// Draws one of the 40 tokens with the highest scores.
fn pick(scores: &[f32], temperature: f32, rng: &mut Rng) -> u32 {
    let mut best: Vec<u32> = (0..scores.len() as u32).collect();
    let score = |id: u32| scores[id as usize];
    let count = best.len().min(40);
    if count < best.len() {
        best.select_nth_unstable_by(count, |&a, &b| score(b).total_cmp(&score(a)));
        best.truncate(count);
    }
    let top = best.iter().map(|&id| score(id)).fold(f32::MIN, f32::max);
    let weight = |id: u32| ((score(id) - top) / temperature).exp();
    let mut left = rng.uniform() * best.iter().map(|&id| weight(id)).sum::<f32>();
    for &id in &best {
        left -= weight(id);
        if left < 0.0 {
            return id;
        }
    }
    best[0]
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let dir = args.next().unwrap_or("models/SmolLM2-135M".into());
    let prompt = args.next();
    let prompt = prompt.unwrap_or("The three most important inventions are".into());
    let most: usize = args.next().map_or(Ok(200), |a| a.parse())?;
    let dir = Path::new(&dir);
    if !dir.join("config.json").exists() {
        let dir = dir.display();
        return Err(format!("no model in {dir}. See the top of examples/llama.rs").into());
    }

    let tokenizer = tokenizers::from_file(dir.join("tokenizer.json"))?;
    let encoded = tokenizer.encode(prompt.as_str(), &EncodeOptions::default());
    let ids = encoded.wait()?[0].ids().to_vec();
    let context = 1024;
    if ids.is_empty() || ids.len() > context {
        return Err(format!("the prompt has {} tokens, not 1 to {context}", ids.len()).into());
    }

    let start = Instant::now();
    let stream = Stream::new(Device::first_discrete()?)?;
    let mut model = Model::<Real>::load(&stream, dir, [1, context])?;
    println!("loaded in {:.1} s\n", start.elapsed().as_secs_f64());

    print!("{prompt}");
    let mut text = tokenizer.decode_stream(ids.clone(), DecodeOptions::default());
    let mut rng = Rng(1);
    let (mut new, mut written) = (ids, 0);
    let mut start = Instant::now();
    while written < most {
        let id = pick(&model.next(&[&new])?, 0.7, &mut rng);
        if written == 0 {
            start = Instant::now(); // the first one includes compiling kernels
        }
        if model.config.ends.contains(&id) {
            break;
        }
        written += 1;
        // Nothing while a character is incomplete.
        print!("{}", text.step(&[id])?.unwrap_or_default());
        std::io::stdout().flush()?;
        new = vec![id];
    }
    let speed = written.saturating_sub(1) as f64 / start.elapsed().as_secs_f64();
    println!("\n\n{written} tokens, {speed:.0} per second");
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
    /// comes in several files.
    fn tiny<T: Number>(eps: f32) {
        tiny_model::<T>("tiny-llama", eps);
        tiny_model::<T>("tiny-llama-scaled", eps);
    }

    fn tiny_model<T: Number>(name: &str, eps: f32) {
        let s = stream();
        let dir = data(name);
        let expected = json(&dir.join("expected.json"));
        let ids = ids(&expected["ids"]);
        let expected: Vec<Vec<f32>> = serde_json::from_value(expected["logits"].clone()).unwrap();
        let mut model = Model::<T>::load(&s, &dir, [2, 20]).unwrap();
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
        let mut model = Model::<f32>::load(&s, &dir, [1, 64]).unwrap();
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
            (r#""llama""#, r#""qwen2""#),
            ("silu", "gelu"),
            (r#""attention_bias": false"#, r#""attention_bias": true"#),
            (r#""mlp_bias": false"#, r#""mlp_bias": true"#),
            (r#""default""#, r#""yarn""#),
            (r#""head_dim": 12"#, r#""head_dim": 16"#),
            (r#""num_key_value_heads": 2"#, r#""num_key_value_heads": 3"#),
            (r#""hidden_size": 48"#, r#""hidden_size": 0"#),
        ] {
            assert!(read(from, to).is_err(), "{to}");
        }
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
}
