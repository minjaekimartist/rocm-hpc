//! A small GPT that learns to write text, one character at a time.
//!
//! ```bash
//! cargo run --release --features rocblas,miopen --example transformer
//! ```
//!
//! It learns from this crate's own source code, or from a text file given as the
//! first argument. The second argument is the number of steps.
//!
//! The third is a checkpoint. If the file exists, training continues from there,
//! otherwise it is created. It is updated every 100 steps. The learning rate
//! depends on the number of steps, so give the same one when continuing.
//!
//! ```bash
//! cargo run --release --features rocblas,miopen --example transformer -- \
//!     book.txt 5000 book.safetensors
//! ```
//!
//! Tensors are row-major, but `blas` matrices are stored column by column. So a
//! tensor `[rows, features]` is a matrix with `features` rows here, and a layer
//! computes `W * x` with one input per column.

use hpc::blas::{Blas, MatMut, MatRef, Scalar};
use hpc::nn::{
    self, Activation, Adam, Attention, AttentionState, Checkpoint, Element, Init, KvCache, Mask,
    Nn, NormGrads, Param, TensorMut, TensorRef, bf16,
};
use hpc::{Buffer, Device, Result, Stream};
use std::{collections::BTreeSet, io::Write, path::Path, time::Instant};

/// Element type of the model. `f32` works too. `f16` would need a gradient scale.
type Real = bf16;

const EPSILON: f32 = 1e-5;
/// Longer gradients are cut down to this.
const MAX_NORM: f32 = 1.0;

#[derive(Clone, Copy)]
struct Config {
    /// Number of different tokens.
    vocab: usize,
    /// The most tokens that attention looks back on.
    context: usize,
    batch: usize,
    /// Features per token.
    width: usize,
    heads: usize,
    layers: usize,
    /// The part of what each layer adds that is left out in training.
    dropout: f32,
}

/// The types all parts need.
trait Number: Element + Scalar<Factor = f32> {}
impl<T: Element + Scalar<Factor = f32>> Number for T {}

struct Gpu<'s> {
    stream: &'s Stream,
    nn: Nn<'s>,
    blas: Blas<'s>,
    /// The length of all gradients in the last step.
    norm: Buffer<f32>,
}

/// Which values to leave out, or `None` to keep all.
type Dropout = Option<(f32, u64)>;

impl Gpu<'_> {
    /// `y = x + dropout(added)`
    fn add_dropped<T: Number>(
        &mut self,
        (rate, seed): (f32, u64),
        x: &Buffer<T>,
        added: &Buffer<T>,
        shape: [usize; 2],
        y: &mut Buffer<T>,
    ) -> Result<()> {
        let added = TensorRef::new(added, &shape)?;
        let nn = &mut self.nn;
        nn.dropout(rate, seed, added, TensorMut::new(y, &shape)?)?;
        nn.add(TensorRef::new(x, &shape)?, TensorMut::new(y, &shape)?)
    }

    /// The gradient of what a layer added to its input, from that of the sum. Uses `to`
    /// if it is not the same.
    fn undo_dropout<'a, T: Number>(
        &mut self,
        dropout: Dropout,
        d: &'a Buffer<T>,
        shape: [usize; 2],
        to: &'a mut Buffer<T>,
    ) -> Result<&'a Buffer<T>> {
        let Some((rate, seed)) = dropout else {
            return Ok(d);
        };
        let (from, y) = (TensorRef::new(d, &shape)?, TensorMut::new(to, &shape)?);
        self.nn.dropout(rate, seed, from, y)?;
        Ok(to)
    }
}

/// A parameter and its gradient.
struct Weight<T> {
    param: Param<T>,
    grad: Buffer<T>,
    /// Whether to apply weight decay, which only matrices need.
    decay: bool,
}

impl<T: Number> Weight<T> {
    fn new(s: &Stream, values: &[f32], decay: bool) -> Result<Self> {
        Ok(Weight {
            param: Param::new(s, values)?,
            grad: Buffer::zeroed(s, values.len())?,
            decay,
        })
    }

    /// A matrix.
    fn random(nn: &mut Nn, rng: &mut Rng, len: usize, deviation: f32) -> Result<Self> {
        Ok(Weight {
            param: Param::random(nn, Init::Normal { deviation }, rng.next(), len)?,
            grad: Buffer::zeroed(nn.stream(), len)?,
            decay: true,
        })
    }
}

/// `y = W * x` for each token.
struct Linear<T> {
    w: Weight<T>,
    inputs: usize,
    outputs: usize,
}

impl<T: Number> Linear<T> {
    fn new(nn: &mut Nn, rng: &mut Rng, inputs: usize, outputs: usize, std: f32) -> Result<Self> {
        let w = Weight::random(nn, rng, inputs * outputs, std)?;
        Ok(Linear { w, inputs, outputs })
    }

    fn matrix(&self) -> Result<MatRef<'_, T>> {
        MatRef::new(self.w.param.value(), self.outputs, self.inputs)
    }

    /// `y = W * x + keep * y` for `n` tokens.
    fn forward(
        &self,
        gpu: &mut Gpu,
        x: &Buffer<T>,
        n: usize,
        keep: f32,
        y: &mut Buffer<T>,
    ) -> Result<()> {
        let x = MatRef::new(x, self.inputs, n)?;
        let y = MatMut::new(y, self.outputs, n)?;
        gpu.blas.gemm(1.0, self.matrix()?, x, keep, y)
    }

    fn backward(
        &mut self,
        gpu: &mut Gpu,
        dy: &Buffer<T>,
        x: &Buffer<T>,
        n: usize,
        dx: &mut Buffer<T>,
    ) -> Result<()> {
        let dy = MatRef::new(dy, self.outputs, n)?;
        let x = MatRef::new(x, self.inputs, n)?;
        let dw = MatMut::new(&mut self.w.grad, self.outputs, self.inputs)?;
        gpu.blas.gemm(1.0, dy, x.t(), 0.0, dw)?;
        let dx = MatMut::new(dx, self.inputs, n)?;
        gpu.blas.gemm(1.0, self.matrix()?.t(), dy, 0.0, dx)
    }
}

struct Norm<T> {
    scale: Weight<T>,
    bias: Weight<T>,
    width: usize,
}

impl<T: Number> Norm<T> {
    fn new(s: &Stream, width: usize) -> Result<Self> {
        Ok(Norm {
            scale: Weight::new(s, &vec![1.0; width], false)?,
            bias: Weight::new(s, &vec![0.0; width], false)?,
            width,
        })
    }

    fn forward(&self, gpu: &mut Gpu, x: &Buffer<T>, n: usize, y: &mut Buffer<T>) -> Result<()> {
        let (inner, all) = ([self.width], [n, self.width]);
        gpu.nn.layer_norm(
            TensorRef::new(self.scale.param.value(), &inner)?,
            TensorRef::new(self.bias.param.value(), &inner)?,
            EPSILON,
            TensorRef::new(x, &all)?,
            TensorMut::new(y, &all)?,
        )
    }

    fn backward(
        &mut self,
        gpu: &mut Gpu,
        dy: &Buffer<T>,
        x: &Buffer<T>,
        n: usize,
        dx: &mut Buffer<T>,
    ) -> Result<()> {
        let (inner, all) = ([self.width], [n, self.width]);
        gpu.nn.layer_norm_backward(
            TensorRef::new(self.scale.param.value(), &inner)?,
            EPSILON,
            TensorRef::new(dy, &all)?,
            TensorRef::new(x, &all)?,
            NormGrads {
                x: TensorMut::new(dx, &all)?,
                scale: TensorMut::new(&mut self.scale.grad, &inner)?,
                bias: TensorMut::new(&mut self.bias.grad, &inner)?,
            },
        )
    }
}

/// Lets each token gather information from earlier ones.
struct AttentionLayer<T> {
    norm: Norm<T>,
    /// Queries, keys and values, next to each other for each token.
    qkv: Linear<T>,
    out: Linear<T>,
    // From the last forward pass, for the backward pass.
    normed: Buffer<T>,
    projected: Buffer<T>,
    state: AttentionState<T>,
    mixed: Buffer<T>,
    dropout: Dropout,
}

/// Works on each token separately.
struct Mlp<T> {
    norm: Norm<T>,
    up: Linear<T>,
    down: Linear<T>,
    normed: Buffer<T>,
    hidden: Buffer<T>,
    active: Buffer<T>,
    dropout: Dropout,
}

/// Memory that layers use one after another.
struct Scratch<T> {
    /// `[tokens, width]`
    a: Buffer<T>,
    b: Buffer<T>,
    /// `[tokens, 4 * width]`
    wide_a: Buffer<T>,
    wide_b: Buffer<T>,
    attention: Attention<T>,
}

impl<T: Number> AttentionLayer<T> {
    fn new(nn: &mut Nn, rng: &mut Rng, c: &Config, attention: &Attention<T>) -> Result<Self> {
        let s = nn.stream();
        let n = c.batch * c.context;
        Ok(AttentionLayer {
            norm: Norm::new(s, c.width)?,
            qkv: Linear::new(nn, rng, c.width, 3 * c.width, 0.02)?,
            out: Linear::new(nn, rng, c.width, c.width, c.residual_std())?,
            normed: Buffer::zeroed(s, n * c.width)?,
            projected: Buffer::zeroed(s, n * 3 * c.width)?,
            state: AttentionState::new(s, attention)?,
            mixed: Buffer::zeroed(s, n * c.width)?,
            dropout: None,
        })
    }

    /// `y = x + dropout(attention(norm(x)))`
    fn forward(
        &mut self,
        gpu: &mut Gpu,
        scratch: &mut Scratch<T>,
        x: &Buffer<T>,
        [batch, tokens]: [usize; 2],
        y: &mut Buffer<T>,
    ) -> Result<()> {
        let (n, width) = (batch * tokens, self.qkv.inputs);
        self.norm.forward(gpu, x, n, &mut self.normed)?;
        self.qkv
            .forward(gpu, &self.normed, n, 0.0, &mut self.projected)?;
        scratch.attention.forward(
            &mut gpu.nn,
            &mut gpu.blas,
            Mask::Causal,
            TensorRef::new(&self.projected, &[batch, tokens, 3 * width])?,
            TensorMut::new(&mut self.mixed, &[batch, tokens, width])?,
            &mut self.state,
        )?;
        if let Some(dropout) = self.dropout {
            self.out.forward(gpu, &self.mixed, n, 0.0, &mut scratch.a)?;
            return gpu.add_dropped(dropout, x, &scratch.a, [n, width], y);
        }
        gpu.stream.copy(x, y)?;
        self.out.forward(gpu, &self.mixed, n, 1.0, y)
    }

    /// `x += attention(norm(x))` for the tokens that are new in `cache`.
    fn extend(
        &mut self,
        gpu: &mut Gpu,
        scratch: &mut Scratch<T>,
        (cache, layer): (&mut KvCache<T>, usize),
        [batch, tokens]: [usize; 2],
        x: &mut Buffer<T>,
    ) -> Result<()> {
        let (n, width) = (batch * tokens, self.qkv.inputs);
        self.norm.forward(gpu, x, n, &mut self.normed)?;
        self.qkv
            .forward(gpu, &self.normed, n, 0.0, &mut self.projected)?;
        scratch.attention.extend(
            &mut gpu.nn,
            &mut gpu.blas,
            layer,
            TensorRef::new(&self.projected, &[batch, tokens, 3 * width])?,
            TensorMut::new(&mut self.mixed, &[batch, tokens, width])?,
            cache,
        )?;
        self.out.forward(gpu, &self.mixed, n, 1.0, x)
    }

    /// Turns `d` from the gradient for `y` into the one for `x`.
    fn backward(
        &mut self,
        gpu: &mut Gpu,
        scratch: &mut Scratch<T>,
        x: &Buffer<T>,
        [batch, tokens]: [usize; 2],
        d: &mut Buffer<T>,
    ) -> Result<()> {
        let (n, width) = (batch * tokens, self.qkv.inputs);
        let Scratch {
            a,
            b,
            wide_a: dqkv,
            attention,
            ..
        } = scratch;
        let shape = [n, width];
        let dy = gpu.undo_dropout(self.dropout, d, shape, a)?;
        self.out.backward(gpu, dy, &self.mixed, n, b)?;
        attention.backward(
            &mut gpu.nn,
            &mut gpu.blas,
            TensorRef::new(b, &[batch, tokens, width])?,
            &self.state,
            TensorMut::new(dqkv, &[batch, tokens, 3 * width])?,
        )?;
        self.qkv.backward(gpu, dqkv, &self.normed, n, a)?;
        self.norm.backward(gpu, a, x, n, b)?;
        gpu.nn
            .add(TensorRef::new(b, &shape)?, TensorMut::new(d, &shape)?)
    }
}

impl<T: Number> Mlp<T> {
    fn new(nn: &mut Nn, rng: &mut Rng, c: &Config) -> Result<Self> {
        let s = nn.stream();
        let n = c.batch * c.context;
        Ok(Mlp {
            norm: Norm::new(s, c.width)?,
            up: Linear::new(nn, rng, c.width, 4 * c.width, 0.02)?,
            down: Linear::new(nn, rng, 4 * c.width, c.width, c.residual_std())?,
            normed: Buffer::zeroed(s, n * c.width)?,
            hidden: Buffer::zeroed(s, n * 4 * c.width)?,
            active: Buffer::zeroed(s, n * 4 * c.width)?,
            dropout: None,
        })
    }

    /// `y = x + dropout(mlp(norm(x)))` for `n` tokens.
    fn forward(
        &mut self,
        gpu: &mut Gpu,
        scratch: &mut Scratch<T>,
        x: &Buffer<T>,
        n: usize,
        y: &mut Buffer<T>,
    ) -> Result<()> {
        self.norm.forward(gpu, x, n, &mut self.normed)?;
        if let Some(dropout) = self.dropout {
            self.run(gpu, n, 0.0, &mut scratch.a)?;
            let shape = [n, self.down.outputs];
            return gpu.add_dropped(dropout, x, &scratch.a, shape, y);
        }
        gpu.stream.copy(x, y)?;
        self.run(gpu, n, 1.0, y)
    }

    /// `x += mlp(norm(x))` for `n` tokens.
    fn extend(&mut self, gpu: &mut Gpu, n: usize, x: &mut Buffer<T>) -> Result<()> {
        self.norm.forward(gpu, x, n, &mut self.normed)?;
        self.run(gpu, n, 1.0, x)
    }

    /// `y = mlp(normed) + keep * y`
    fn run(&mut self, gpu: &mut Gpu, n: usize, keep: f32, y: &mut Buffer<T>) -> Result<()> {
        self.up
            .forward(gpu, &self.normed, n, 0.0, &mut self.hidden)?;
        let shape = [n, self.up.outputs];
        gpu.nn.activation(
            Activation::Gelu,
            TensorRef::new(&self.hidden, &shape)?,
            TensorMut::new(&mut self.active, &shape)?,
        )?;
        self.down.forward(gpu, &self.active, n, keep, y)
    }

    /// Turns `d` from the gradient for `y` into the one for `x`.
    fn backward(
        &mut self,
        gpu: &mut Gpu,
        scratch: &mut Scratch<T>,
        x: &Buffer<T>,
        n: usize,
        d: &mut Buffer<T>,
    ) -> Result<()> {
        let Scratch {
            a,
            b,
            wide_a,
            wide_b,
            ..
        } = scratch;
        let shape = [n, self.down.outputs];
        let dy = gpu.undo_dropout(self.dropout, d, shape, a)?;
        self.down.backward(gpu, dy, &self.active, n, wide_a)?;
        let shape = [n, self.up.outputs];
        gpu.nn.activation_backward(
            Activation::Gelu,
            TensorRef::new(wide_a, &shape)?,
            TensorRef::new(&self.hidden, &shape)?,
            TensorMut::new(wide_b, &shape)?,
        )?;
        self.up.backward(gpu, wide_b, &self.normed, n, a)?;
        self.norm.backward(gpu, a, x, n, b)?;
        let shape = [n, self.up.inputs];
        gpu.nn
            .add(TensorRef::new(b, &shape)?, TensorMut::new(d, &shape)?)
    }
}

impl Config {
    /// Each layer adds to its input twice. This keeps the sum from growing.
    fn residual_std(&self) -> f32 {
        0.02 / (2.0 * self.layers as f32).sqrt()
    }
}

struct Model<'s, T> {
    config: Config,
    gpu: Gpu<'s>,
    /// `[vocab, width]`
    tokens: Weight<T>,
    layers: Vec<(AttentionLayer<T>, Mlp<T>)>,
    norm: Norm<T>,
    head: Linear<T>,
    /// The input of each attention and MLP, and the output of the last one.
    states: Vec<Buffer<T>>,
    normed: Buffer<T>,
    logits: Buffer<T>,
    dlogits: Buffer<T>,
    /// The gradient on its way back.
    d: Buffer<T>,
    scratch: Scratch<T>,
    ids: Buffer<u32>,
    targets: Buffer<u32>,
    loss: Buffer<f32>,
    cache: KvCache<T>,
    /// The texts in `cache`, including what it has dropped. Empty if they do not
    /// belong to the current weights.
    cached: Vec<Vec<u32>>,
    /// For `next`: the new tokens, and which of them are the last of each text. Then
    /// their vectors, and the scores.
    new: Buffer<u32>,
    state: Buffer<T>,
    scores: Buffer<T>,
}

impl<'s, T: Number> Model<'s, T> {
    fn new(stream: &'s Stream, config: Config, seed: u64) -> Result<Self> {
        let (c, s) = (&config, stream);
        assert!(c.width.is_multiple_of(c.heads));
        let n = c.batch * c.context;
        let mut rng = Rng(seed);
        let attention = Attention::new(s, c.heads, [c.batch, c.context, c.width])?;
        let attention = attention.with_rotary(10000.0)?; // the only sign of order
        let cache = KvCache::new(s, &attention, c.layers)?;
        let (mut nn, mut layers) = (Nn::new(s)?, Vec::new());
        for _ in 0..c.layers {
            let first = AttentionLayer::new(&mut nn, &mut rng, c, &attention)?;
            layers.push((first, Mlp::new(&mut nn, &mut rng, c)?));
        }
        Ok(Model {
            tokens: Weight::random(&mut nn, &mut rng, c.vocab * c.width, 0.02)?,
            head: Linear::new(&mut nn, &mut rng, c.width, c.vocab, 0.02)?,
            gpu: Gpu {
                stream,
                nn,
                blas: Blas::new(s)?,
                norm: Buffer::zeroed(s, 1)?,
            },
            layers,
            norm: Norm::new(s, c.width)?,
            states: (0..=2 * c.layers)
                .map(|_| Buffer::zeroed(s, n * c.width))
                .collect::<Result<_>>()?,
            normed: Buffer::zeroed(s, n * c.width)?,
            logits: Buffer::zeroed(s, n * c.vocab)?,
            dlogits: Buffer::zeroed(s, n * c.vocab)?,
            d: Buffer::zeroed(s, n * c.width)?,
            scratch: Scratch {
                a: Buffer::zeroed(s, n * c.width)?,
                b: Buffer::zeroed(s, n * c.width)?,
                wide_a: Buffer::zeroed(s, n * 4 * c.width)?,
                wide_b: Buffer::zeroed(s, n * 4 * c.width)?,
                attention,
            },
            ids: Buffer::zeroed(s, n)?,
            targets: Buffer::zeroed(s, n)?,
            loss: Buffer::zeroed(s, 1)?,
            cache,
            cached: Vec::new(),
            new: Buffer::zeroed(s, n + c.batch)?,
            state: Buffer::zeroed(s, n * c.width)?,
            scores: Buffer::zeroed(s, c.batch * c.vocab)?,
            config,
        })
    }

    /// Runs everything but the last matrix on sequences of `tokens` tokens. The seed is
    /// for dropout, which is only for training.
    fn forward(&mut self, ids: &[u32], tokens: usize, seed: Option<u64>) -> Result<()> {
        let (c, gpu) = (self.config, &mut self.gpu);
        let (n, batch) = (ids.len(), ids.len() / tokens);
        assert!(tokens <= c.context && batch <= c.batch && batch * tokens == n);
        // Buffers are for full batches, and `write` replaces all of one.
        let mut padded = ids.to_vec();
        padded.resize(c.batch * c.context, 0);
        gpu.stream.write(&padded, &mut self.ids)?;

        let shape = [n, c.width];
        gpu.nn.embedding(
            TensorRef::new(self.tokens.param.value(), &[c.vocab, c.width])?,
            TensorRef::new(&self.ids, &[n])?,
            TensorMut::new(&mut self.states[0], &shape)?,
        )?;
        for (i, (attention, mlp)) in self.layers.iter_mut().enumerate() {
            let (x, rest) = self.states[2 * i..].split_at_mut(1);
            let (y, z) = rest.split_at_mut(1);
            let shape = [batch, tokens];
            // Another seed for each of them.
            let seed = seed.filter(|_| c.dropout > 0.0);
            let dropout = |i| seed.map(|s| (c.dropout, s.wrapping_add(i as u64)));
            (attention.dropout, mlp.dropout) = (dropout(2 * i), dropout(2 * i + 1));
            let scratch = &mut self.scratch;
            attention.forward(gpu, scratch, &x[0], shape, &mut y[0])?;
            mlp.forward(gpu, scratch, &y[0], n, &mut z[0])?;
        }
        let last = &self.states[2 * c.layers];
        self.norm.forward(gpu, last, n, &mut self.normed)
    }

    /// Adds tokens to each text in the cache, and computes only what is new. Leaves
    /// the results for the last token of each at the start of `scratch.a`.
    fn extend(&mut self, new: &[&[u32]]) -> Result<()> {
        let (c, gpu, texts) = (self.config, &mut self.gpu, new.len());
        let counts: Vec<usize> = new.iter().map(|ids| ids.len()).collect();
        let tokens = counts.iter().copied().max().unwrap_or(0);
        let (n, room) = (texts * tokens, c.batch * c.context);
        let mut numbers = vec![0; room + c.batch];
        for (text, ids) in new.iter().enumerate() {
            for (i, &id) in ids.iter().enumerate() {
                numbers[text * tokens + i] = id;
            }
            numbers[room + text] = (text * tokens + ids.len() - 1) as u32;
        }
        gpu.stream.write(&numbers, &mut self.new)?;
        self.cache.advance(&mut gpu.nn, &counts)?;

        let shape = [n, c.width];
        gpu.nn.embedding(
            TensorRef::new(self.tokens.param.value(), &[c.vocab, c.width])?,
            TensorRef::new(&self.new, &[n])?,
            TensorMut::new(&mut self.state, &shape)?,
        )?;
        for (i, (attention, mlp)) in self.layers.iter_mut().enumerate() {
            let (scratch, cache) = (&mut self.scratch, (&mut self.cache, i));
            attention.extend(gpu, scratch, cache, [texts, tokens], &mut self.state)?;
            mlp.extend(gpu, n, &mut self.state)?;
        }
        self.norm.forward(gpu, &self.state, n, &mut self.normed)?;
        // Looks up rows of the result.
        gpu.nn.embedding(
            TensorRef::new(&self.normed, &shape)?,
            TensorRef::with_offset(&self.new, room, &[texts])?,
            TensorMut::new(&mut self.scratch.a, &[texts, c.width])?,
        )
    }

    /// Queues the loss, and leaves its gradient for the logits in `dlogits`.
    fn queue_loss(&mut self, ids: &[u32], targets: &[u32], seed: Option<u64>) -> Result<()> {
        let c = self.config;
        assert!(ids.len() == c.batch * c.context && targets.len() == ids.len());
        self.forward(ids, c.context, seed)?;
        let (gpu, n) = (&mut self.gpu, ids.len());
        gpu.stream.write(targets, &mut self.targets)?;
        self.head
            .forward(gpu, &self.normed, n, 0.0, &mut self.logits)?;
        gpu.nn.cross_entropy(
            TensorRef::new(&self.logits, &[n, c.vocab])?,
            TensorRef::new(&self.targets, &[n])?,
            1.0,
            TensorMut::new(&mut self.loss, &[1])?,
            Some(TensorMut::new(&mut self.dlogits, &[n, c.vocab])?),
        )
    }

    /// Waits for the last loss.
    fn read_loss(&self) -> Result<f32> {
        Ok(self.gpu.stream.read(&self.loss)?[0])
    }

    /// Computes all gradients after `queue_loss`.
    fn backward(&mut self) -> Result<()> {
        let (c, gpu, d) = (self.config, &mut self.gpu, &mut self.d);
        let n = c.batch * c.context;
        let scratch = &mut self.scratch;
        self.head
            .backward(gpu, &self.dlogits, &self.normed, n, &mut scratch.a)?;
        let last = &self.states[2 * c.layers];
        self.norm.backward(gpu, &scratch.a, last, n, d)?;
        for (i, (attention, mlp)) in self.layers.iter_mut().enumerate().rev() {
            mlp.backward(gpu, scratch, &self.states[2 * i + 1], n, d)?;
            let shape = [c.batch, c.context];
            attention.backward(gpu, scratch, &self.states[2 * i], shape, d)?;
        }
        gpu.nn.embedding_backward(
            TensorRef::new(&self.ids, &[n])?,
            TensorRef::new(d, &[n, c.width])?,
            TensorMut::new(&mut self.tokens.grad, &[c.vocab, c.width])?,
        )
    }

    fn weights(&mut self) -> (&mut Gpu<'s>, Vec<&mut Weight<T>>) {
        self.cached.clear(); // the caller may change them
        let mut all = vec![&mut self.tokens, &mut self.head.w];
        all.extend([&mut self.norm.scale, &mut self.norm.bias]);
        for (attention, mlp) in &mut self.layers {
            all.extend([&mut attention.qkv.w, &mut attention.out.w]);
            all.extend([&mut attention.norm.scale, &mut attention.norm.bias]);
            all.extend([&mut mlp.up.w, &mut mlp.down.w]);
            all.extend([&mut mlp.norm.scale, &mut mlp.norm.bias]);
        }
        (&mut self.gpu, all)
    }

    fn update(&mut self, adam: &Adam) -> Result<()> {
        let (gpu, mut weights) = self.weights();
        gpu.nn.clip_grads(
            MAX_NORM,
            1.0,
            weights.iter_mut().map(|w| &mut w.grad),
            TensorMut::new(&mut gpu.norm, &[1])?,
        )?;
        for w in weights {
            let weight_decay = if w.decay { adam.weight_decay } else { 0.0 };
            let adam = Adam {
                weight_decay,
                ..*adam
            };
            gpu.nn.adam(&adam, &mut w.param, &w.grad)?;
        }
        Ok(())
    }

    /// Adds all weights and the state of the optimizer to a checkpoint.
    fn save(&mut self, checkpoint: &mut Checkpoint) -> Result<()> {
        let (gpu, weights) = self.weights();
        for (i, w) in weights.into_iter().enumerate() {
            checkpoint.save_param(gpu.stream, &format!("weight.{i}"), &w.param)?;
        }
        Ok(())
    }

    fn load(&mut self, checkpoint: &Checkpoint) -> Result<()> {
        let (gpu, weights) = self.weights();
        for (i, w) in weights.into_iter().enumerate() {
            checkpoint.load_param(gpu.stream, &format!("weight.{i}"), &mut w.param)?;
        }
        Ok(())
    }

    /// Scores for the token that follows each text. There can be up to `batch` texts.
    ///
    /// This is fast for texts that continue the one in the same place in the last
    /// call. Others start from the last `context` tokens. Texts can grow without
    /// end, as the cache then drops the oldest tokens.
    fn next(&mut self, texts: &[Vec<u32>]) -> Result<Vec<Vec<f32>>> {
        let (c, n) = (self.config, texts.len());
        assert!(n <= c.batch && texts.iter().all(|t| !t.is_empty()));
        let mut cached = std::mem::take(&mut self.cached); // empty in case of an error
        if cached.is_empty() {
            self.cache.clear_all();
            cached = vec![Vec::new(); c.batch];
        }
        let mut new = Vec::new();
        for (i, (text, old)) in texts.iter().zip(&cached).enumerate() {
            let added = text.len().saturating_sub(old.len());
            let fits = added == 1 || self.cache.lens()[i] + added <= c.context;
            if added > 0 && fits && !old.is_empty() && text.starts_with(old) {
                new.push(&text[old.len()..]);
            } else {
                self.cache.clear(i);
                new.push(&text[text.len().saturating_sub(c.context)..]);
            }
        }
        self.extend(&new)?;
        for (old, text) in cached.iter_mut().zip(texts) {
            old.clone_from(text);
        }
        self.cached = cached;

        let gpu = &mut self.gpu;
        self.head
            .forward(gpu, &self.scratch.a, n, 0.0, &mut self.scores)?;
        let scores = gpu.stream.read(&self.scores)?;
        let scores = nn::to_f32(scores);
        Ok(scores.chunks(c.vocab).take(n).map(<[_]>::to_vec).collect())
    }
}

/// SplitMix64. Good enough for weights and samples.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }

    /// From 0 up to 1.
    fn uniform(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }
}

/// Random pieces of `text`, and for each token the one that follows.
fn sample_batch(text: &[u32], c: &Config, rng: &mut Rng) -> (Vec<u32>, Vec<u32>) {
    let (mut ids, mut targets) = (Vec::new(), Vec::new());
    for _ in 0..c.batch {
        let start = rng.below(text.len() - c.context);
        ids.extend(&text[start..start + c.context]);
        targets.extend(&text[start + 1..=start + c.context]);
    }
    (ids, targets)
}

/// Picks a token by its probability. Lower temperatures take fewer risks.
fn pick(logits: &[f32], temperature: f32, rng: &mut Rng) -> u32 {
    let top = logits.iter().copied().fold(f32::MIN, f32::max);
    let weights = logits.iter().map(|x| ((x - top) / temperature).exp());
    let mut left = rng.uniform() * weights.clone().sum::<f32>();
    for (i, w) in weights.enumerate() {
        left -= w;
        if left < 0.0 {
            return i as u32;
        }
    }
    logits.len() as u32 - 1
}

/// The loss on `test` of always going by the previous token alone, with counts
/// from `train`. A model that learns more than pairs has to beat it.
fn pair_loss(train: &[u32], test: &[u32], vocab: usize) -> f32 {
    let mut counts = vec![0.1; vocab * vocab]; // no pair is impossible
    for p in train.windows(2) {
        counts[p[0] as usize * vocab + p[1] as usize] += 1.0;
    }
    let loss = |p: &[u32]| {
        let row = &counts[p[0] as usize * vocab..][..vocab];
        -(row[p[1] as usize] / row.iter().sum::<f64>()).ln()
    };
    (test.windows(2).map(loss).sum::<f64>() / (test.len() - 1) as f64) as f32
}

fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let text = match args.next() {
        Some(path) => std::fs::read_to_string(path)?,
        None => [
            include_str!("../src/blas.rs"),
            include_str!("../src/buffer.rs"),
            include_str!("../src/kernel.rs"),
            include_str!("../src/nn.rs"),
            include_str!("../src/nn/backward.rs"),
            include_str!("../src/nn/sequence.rs"),
            include_str!("../src/nn/train.rs"),
            include_str!("../src/pool.rs"),
            include_str!("../src/stream.rs"),
        ]
        .concat(),
    };
    let steps: usize = args.next().map_or(Ok(800), |a| a.parse())?;
    let file = args.next();

    let chars: Vec<char> = text.chars().collect::<BTreeSet<_>>().into_iter().collect();
    let encode = |c| chars.binary_search(&c).unwrap() as u32;
    let ids: Vec<u32> = text.chars().map(encode).collect();
    let config = Config {
        vocab: chars.len(),
        context: 128,
        batch: 32,
        width: 256,
        heads: 8,
        layers: 4,
        dropout: 0.2,
    };
    // The model never trains on the last tenth.
    let (train, test) = ids.split_at(ids.len() / 10 * 9);
    if test.len() <= config.context {
        return Err("the text is too short".into());
    }

    let stream = Stream::new(Device::first_discrete()?)?;
    let mut model = Model::<Real>::new(&stream, config, 1)?;
    let size: usize = model.weights().1.iter().map(|w| w.grad.len()).sum();
    println!(
        "{} characters, {} different, {:.1}M parameters",
        ids.len(),
        chars.len(),
        size as f32 / 1e6
    );
    let pairs = pair_loss(train, test, config.vocab);
    println!("going by the previous character alone: test loss {pairs:.2}");

    let mut rng = Rng(2);
    let mut start = 0;
    if let Some(file) = file.as_ref().filter(|f| Path::new(f).exists()) {
        let checkpoint = Checkpoint::read(file)?;
        // Tokens are positions in `chars`.
        if checkpoint.get::<String>("chars")? != chars.iter().collect::<String>() {
            return Err(format!("{file} was trained on a text with other characters").into());
        }
        model.load(&checkpoint)?;
        rng = Rng(checkpoint.get("rng")?);
        start = checkpoint.get("step")?;
        println!("continuing from step {start} of {file}");
    }
    // The same pieces each time, so that losses compare.
    let mut rng_test = Rng(3);
    let tests: Vec<_> = (0..8)
        .map(|_| sample_batch(test, &config, &mut rng_test))
        .collect();
    let (mut busy, mut since) = (0.0, Instant::now());
    for step in start..=steps {
        let state = rng.0;
        let (ids, targets) = sample_batch(train, &config, &mut rng);
        let seed = Some(rng.0);
        model.queue_loss(&ids, &targets, seed)?;
        if step % 100 == 0 || step == steps {
            let loss = model.read_loss()?;
            busy += since.elapsed().as_secs_f64();
            let mut test_loss = 0.0;
            for (ids, targets) in &tests {
                model.queue_loss(ids, targets, None)?;
                test_loss += model.read_loss()? / tests.len() as f32;
            }
            let norm = stream.read(&model.gpu.norm)?[0]; // of the step before
            println!("step {step:5}: loss {loss:.3}, test loss {test_loss:.3}, gradient {norm:.2}");
            if let Some(file) = &file {
                let mut checkpoint = Checkpoint::new();
                model.save(&mut checkpoint)?;
                checkpoint.set("chars", chars.iter().collect::<String>());
                checkpoint.set("rng", state); // to draw this batch again
                checkpoint.set("step", step);
                checkpoint.write(file)?;
            }
            since = Instant::now();
            if step == steps {
                break;
            }
            model.queue_loss(&ids, &targets, seed)?; // for `backward`
        }
        model.backward()?;
        // Up for the first steps, then slowly down to a tenth.
        let (warm, done) = (step as f32 / 100.0, step as f32 / steps as f32);
        let cosine = 0.55 + 0.45 * (std::f32::consts::PI * done).cos();
        model.update(&Adam {
            learning_rate: 1e-3 * cosine * (warm + 0.01).min(1.0),
            betas: [0.9, 0.99],
            weight_decay: 0.1,
            ..Default::default()
        })?;
    }
    if start < steps {
        let steps = (steps - start) as f64;
        println!(
            "{:.1} ms per step, {:.0} characters per second",
            busy * 1e3 / steps,
            steps * (config.batch * config.context) as f64 / busy
        );
    }
    println!();

    let mut texts = vec![test[..32].to_vec()];
    let decode = |ids: &[u32]| -> String { ids.iter().map(|&i| chars[i as usize]).collect() };
    print!("{}", decode(&texts[0]));
    let start = Instant::now();
    for _ in 0..500 {
        let id = pick(&model.next(&texts)?[0], 0.7, &mut rng);
        texts[0].push(id);
        print!("{}", decode(&[id]));
        std::io::stdout().flush()?;
    }
    let speed = 500.0 / start.elapsed().as_secs_f64();
    println!("\n\n{speed:.0} characters per second for one text");

    // Several at once take little longer than one. They can have any length.
    let mut texts: Vec<Vec<u32>> = (0..config.batch)
        .map(|_| {
            let (start, len) = (rng.below(test.len() - 64), 1 + rng.below(64));
            test[start..start + len].to_vec()
        })
        .collect();
    let start = Instant::now();
    for _ in 0..500 {
        let scores = model.next(&texts)?;
        for (text, scores) in texts.iter_mut().zip(scores) {
            text.push(pick(&scores, 0.7, &mut rng));
        }
    }
    let speed = (500 * texts.len()) as f64 / start.elapsed().as_secs_f64();
    println!(
        "{speed:.0} characters per second for {} texts at once",
        texts.len()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const SMALL: Config = Config {
        vocab: 11,
        context: 12,
        batch: 3,
        width: 24,
        heads: 3,
        layers: 2,
        dropout: 0.0,
    };

    fn stream() -> Stream {
        Stream::new(Device::first_discrete().unwrap()).unwrap()
    }

    /// Each token follows from the two before it.
    fn text() -> Vec<u32> {
        let mut text = vec![1, 2];
        for i in 2..500 {
            text.push((text[i - 1] + 2 * text[i - 2] + 1) % 11);
        }
        text
    }

    fn train<T: Number>(model: &mut Model<T>, steps: usize) -> f32 {
        train_with(model, steps, 3e-3, &mut Rng(5))
    }

    fn train_with<T: Number>(
        model: &mut Model<T>,
        steps: usize,
        learning_rate: f32,
        rng: &mut Rng,
    ) -> f32 {
        let text = text();
        for _ in 0..steps {
            let (ids, targets) = sample_batch(&text, &SMALL, rng);
            model.queue_loss(&ids, &targets, Some(rng.0)).unwrap();
            model.backward().unwrap();
            let adam = Adam {
                learning_rate,
                ..Default::default()
            };
            model.update(&adam).unwrap();
        }
        model.read_loss().unwrap()
    }

    /// Moves each parameter along its gradient. The loss has to change by the
    /// length of the gradient times the distance.
    #[test]
    fn gradients_match_the_loss() {
        for dropout in [0.0, 0.3] {
            gradients_match_with(Config { dropout, ..SMALL });
        }
    }

    fn gradients_match_with(config: Config) {
        let s = stream();
        let mut model = Model::<f32>::new(&s, config, 1).unwrap();
        train(&mut model, 20); // away from the small initial weights
        let mut rng = Rng(9);
        let ids: Vec<u32> = (0..36).map(|_| rng.below(11) as u32).collect();
        let targets: Vec<u32> = (0..36).map(|_| rng.below(11) as u32).collect();
        // Always the same seed, so that the loss does not change by chance.
        let seed = Some(7);
        model.queue_loss(&ids, &targets, seed).unwrap();
        model.backward().unwrap();
        let read = |w: &mut Weight<f32>| (w.param.read(&s).unwrap(), s.read(&w.grad).unwrap());
        let all: Vec<_> = model.weights().1.into_iter().map(read).collect();
        assert_eq!(all.len(), 4 + 8 * 2);
        for (i, (values, grad)) in all.iter().enumerate() {
            let length = grad.iter().map(|g| g * g).sum::<f32>().sqrt();
            assert!(length > 1e-3, "parameter {i} has gradient {length}");
            let h = 0.0025; // more, and the slope itself changes on the way
            let mut loss = |h: f32| {
                let moved = values.iter().zip(grad).map(|(v, g)| v + h * g / length);
                let moved: Vec<f32> = moved.collect();
                model.weights().1[i].param = Param::new(&s, &moved).unwrap();
                model.queue_loss(&ids, &targets, seed).unwrap();
                model.read_loss().unwrap()
            };
            let slope = (loss(h) - loss(-h)) / (2.0 * h);
            loss(0.0);
            let error = (slope - length).abs();
            assert!(
                error < 0.02 * length + 2e-4,
                "parameter {i}: slope {slope}, gradient {length}"
            );
        }
    }

    #[test]
    fn tokens_do_not_see_later_ones() {
        let s = stream();
        let mut model = Model::<f32>::new(&s, SMALL, 1).unwrap();
        let (width, mut ids) = (SMALL.width, text()[..36].to_vec());
        model.forward(&ids, 12, None).unwrap();
        let before = s.read(&model.normed).unwrap();
        ids[7] = (ids[7] + 1) % 11; // in the first sequence
        model.forward(&ids, 12, None).unwrap();
        let after = s.read(&model.normed).unwrap();
        for token in 0..36 {
            let range = token * width..(token + 1) * width;
            let far = before[range.clone()]
                .iter()
                .zip(&after[range])
                .any(|(a, b)| (a - b).abs() > 1e-5);
            assert_eq!(far, (7..12).contains(&token), "token {token}");
        }
    }

    /// Compares `next` with computing every token again, one text at a time.
    fn cache_changes_nothing<T: Number>(tolerance: f32) {
        /// Far more than any tolerance, and less than a real change makes here.
        const CHANGED: f32 = 0.03;
        let s = stream();
        let mut model = Model::<T>::new(&s, SMALL, 1).unwrap();
        train(&mut model, 60); // before, attention hardly matters
        // The largest difference for each text.
        let far = |a: &[Vec<f32>], b: &[Vec<f32>]| -> Vec<f32> {
            assert_eq!(a.len(), b.len());
            let one = |(a, b): (&Vec<f32>, &Vec<f32>)| {
                assert_eq!(a.len(), b.len());
                let pairs = a.iter().zip(b);
                pairs.map(|(a, b)| (a - b).abs()).fold(0.0, f32::max)
            };
            a.iter().zip(b).map(one).collect()
        };
        let same = |a: &[Vec<f32>], b: &[Vec<f32>]| far(a, b).iter().all(|&x| x < tolerance);
        let changed = |a: &[Vec<f32>], b: &[Vec<f32>]| far(a, b).iter().any(|&x| x > CHANGED);
        let again = |model: &mut Model<T>, texts: &[Vec<u32>]| -> Vec<Vec<f32>> {
            let one = |text: &Vec<u32>| {
                model.cached.clear();
                model.next(std::slice::from_ref(text)).unwrap().remove(0)
            };
            texts.iter().map(one).collect()
        };
        let first = |texts: &[Vec<u32>], n: usize| -> Vec<Vec<u32>> {
            texts.iter().map(|t| t[..n].to_vec()).collect()
        };
        let mut rng = Rng(4);
        // Fewer texts than heads, and as many, which take different paths.
        for count in 1..=SMALL.batch {
            let mut texts: Vec<Vec<u32>> = (0..count)
                .map(|_| (0..40).map(|_| rng.below(11) as u32).collect())
                .collect();
            // Until the context is full, computing again gives the same.
            let expected: Vec<_> = (1..=12)
                .map(|n| again(&mut model, &first(&texts, n)))
                .collect();
            model.cached.clear();
            for n in 1..=12 {
                let got = model.next(&first(&texts, n)).unwrap();
                assert_eq!(model.cached[..count], first(&texts, n));
                assert!(model.cache.lens()[..count].iter().all(|&len| len == n));
                let off = far(&got, &expected[n - 1]);
                assert!(same(&got, &expected[n - 1]), "{count} texts, {n}: {off:?}");
            }

            // It does use the cache: with that of other texts, the result is another.
            let (eight, nine) = (first(&texts, 8), first(&texts, 9));
            let others: Vec<Vec<u32>> = eight
                .iter()
                .map(|t| t.iter().map(|id| (id + 1) % 11).collect())
                .collect();
            model.next(&others).unwrap();
            model.cached[..count].clone_from_slice(&eight);
            assert!(changed(&model.next(&nine).unwrap(), &expected[8]));

            // Several tokens at a time.
            model.next(&first(&texts, 3)).unwrap();
            assert!(same(&model.next(&eight).unwrap(), &expected[7]));

            // It does not use one that no longer fits: after another text, other
            // sequences, or new weights.
            model.next(&eight).unwrap();
            let last = &mut texts[count - 1];
            last[7] = (last[7] + 1) % 11; // the last one in the cache
            let nine = first(&texts, 9);
            let got = model.next(&nine).unwrap();
            assert!(same(&got, &again(&mut model, &nine)));
            assert!(changed(&got, &expected[8]));
            let eight = first(&texts, 8);
            model.next(&eight).unwrap();
            model.forward(&[3; 36], 12, None).unwrap();
            assert!(same(&model.next(&nine).unwrap(), &got));
            model.next(&eight).unwrap();
            model.update(&Adam::default()).unwrap();
            let after = model.next(&nine).unwrap();
            assert!(same(&after, &again(&mut model, &nine)));
            train(&mut model, 5); // for the next count
        }
    }

    /// The cache has to agree with the code for training, which computes all tokens
    /// at once.
    #[test]
    fn cache_agrees_with_training() {
        let s = stream();
        let mut model = Model::<f32>::new(&s, SMALL, 1).unwrap();
        train(&mut model, 20);
        let ids = text()[..12].to_vec();
        let mut padded = ids.clone();
        padded.resize(36, 0);
        model.forward(&padded, 12, None).unwrap();
        let n = 36;
        model
            .head
            .forward(&mut model.gpu, &model.normed, n, 0.0, &mut model.logits)
            .unwrap();
        let expected = s.read(&model.logits).unwrap();
        for i in 1..=12 {
            let got = model.next(&[ids[..i].to_vec()]).unwrap().remove(0);
            let pairs = got.iter().zip(&expected[(i - 1) * 11..]);
            let far = pairs.map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
            assert!(far < 1e-4, "off by {far} after {i}");
        }
    }

    /// Texts of different lengths, each of which starts over at another time. Most
    /// grow longer than the context.
    #[test]
    fn texts_do_not_affect_each_other() {
        let s = stream();
        let mut model = Model::<f32>::new(&s, SMALL, 1).unwrap();
        train(&mut model, 20);
        let mut rng = Rng(8);
        let mut texts: Vec<Vec<u32>> = vec![vec![1], vec![2, 3, 4, 5, 6], vec![7, 8, 9]];
        let mut steps = Vec::new();
        for _ in 0..60 {
            let got = model.next(&texts).unwrap();
            steps.push((texts.clone(), got));
            for text in &mut texts {
                if rng.below(30) == 0 {
                    text.clear(); // another one takes its place
                }
                for _ in 0..1 + rng.below(20) / 18 * 3 {
                    text.push(rng.below(11) as u32);
                }
            }
        }
        let longest = steps.iter().flat_map(|(t, _)| t.iter().map(Vec::len)).max();
        assert!(longest > Some(3 * SMALL.context));
        for i in 0..texts.len() {
            model.cached.clear();
            for (texts, got) in &steps {
                let alone = model.next(&texts[i..=i]).unwrap().remove(0);
                let pairs = alone.iter().zip(&got[i]);
                let far = pairs.map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
                assert!(far < 1e-4, "text {i} is off by {far}");
            }
        }
    }

    #[test]
    fn cache_changes_nothing_in_f32() {
        cache_changes_nothing::<f32>(1e-4);
    }

    #[test]
    fn cache_changes_nothing_in_bf16() {
        cache_changes_nothing::<bf16>(0.01);
    }

    #[test]
    fn continues_from_a_checkpoint() {
        let s = stream();
        let config = Config {
            dropout: 0.1,
            ..SMALL
        };
        let mut rng = Rng(5);
        let mut model = Model::<bf16>::new(&s, config, 1).unwrap();
        train_with(&mut model, 30, 3e-3, &mut rng);
        let mut checkpoint = Checkpoint::new();
        model.save(&mut checkpoint).unwrap();
        let state = rng.0;
        let read = |model: &mut Model<bf16>| -> Vec<f32> {
            let weights = model.weights().1.into_iter();
            weights.flat_map(|w| w.param.read(&s).unwrap()).collect()
        };
        train_with(&mut model, 5, 3e-3, &mut rng);
        let expected = read(&mut model);

        // How far the weights end up from those of the run without a break.
        let distance = |forget: bool| {
            // Another seed, so that anything not loaded shows.
            let mut model = Model::<bf16>::new(&s, config, 2).unwrap();
            model.load(&checkpoint).unwrap();
            for w in model.weights().1.into_iter().filter(|_| forget) {
                w.param = Param::new(&s, &w.param.read(&s).unwrap()).unwrap();
            }
            train_with(&mut model, 5, 3e-3, &mut Rng(state));
            let got = read(&mut model);
            let squares = got.iter().zip(&expected).map(|(a, b)| (a - b) * (a - b));
            squares.sum::<f32>().sqrt()
        };
        // Embedding gradients add up in any order, so it need not be 0. Without the
        // state of the optimizer it is far more.
        let (with, without) = (distance(false), distance(true));
        assert!(with < 0.05 * without, "{with}, without state {without}");
        println!("{with}, without state {without}");
    }

    fn learns<T: Number>() {
        let s = stream();
        let mut model = Model::<T>::new(&s, SMALL, 1).unwrap();
        let first = train(&mut model, 1);
        train(&mut model, 300);
        // Smaller steps at the end, as the last large one may have been a bad one.
        let last = train_with(&mut model, 200, 3e-4, &mut Rng(6));
        // The first token of each piece does not determine the second, so 0 is
        // out of reach.
        assert!(
            first > 2.0 && last < 0.4,
            "loss went from {first} to {last}"
        );
        // Write on from sequences shorter than the context, then longer.
        let text = text();
        let mut written = vec![text[..4].to_vec()];
        for _ in 4..40 {
            let logits = model.next(&written).unwrap().remove(0);
            let best = |a: &usize, b: &usize| logits[*a].total_cmp(&logits[*b]);
            written[0].push((0..11).max_by(best).unwrap() as u32);
        }
        assert_eq!(written[0], text[..40]);
    }

    #[test]
    fn learns_in_f32() {
        learns::<f32>();
    }

    #[test]
    fn learns_in_bf16() {
        learns::<bf16>();
    }
}
