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

use hpc::blas::{BatchMut, BatchRef, Blas, MatMut, MatRef, Scalar};
use hpc::nn::{
    Activation, Adam, Checkpoint, Element, Mask, Nn, NormGrads, Param, TensorMut, TensorRef, bf16,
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
    /// The most tokens the model can look back on.
    context: usize,
    batch: usize,
    /// Features per token.
    width: usize,
    heads: usize,
    layers: usize,
}

/// The types all parts need.
trait Number: Element + Scalar<Factor = f32> + Into<f32> {}
impl<T: Element + Scalar<Factor = f32> + Into<f32>> Number for T {}

struct Gpu<'s> {
    stream: &'s Stream,
    nn: Nn<'s>,
    blas: Blas<'s>,
    /// The length of all gradients in the last step.
    norm: Buffer<f32>,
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
}

/// Which tokens of a buffer to use: `first`, `first + step`, and so on.
#[derive(Clone, Copy)]
struct Every {
    first: usize,
    step: usize,
}

const ALL: Every = Every { first: 0, step: 1 };

/// `y = W * x` for each token.
struct Linear<T> {
    w: Weight<T>,
    inputs: usize,
    outputs: usize,
}

impl<T: Number> Linear<T> {
    fn new(s: &Stream, rng: &mut Rng, inputs: usize, outputs: usize, std: f32) -> Result<Self> {
        let w = Weight::new(s, &rng.normal(inputs * outputs, std), true)?;
        Ok(Linear { w, inputs, outputs })
    }

    fn matrix(&self) -> Result<MatRef<'_, T>> {
        MatRef::new(self.w.param.value(), self.outputs, self.inputs)
    }

    /// `y = W * x + keep * y` for `n` tokens.
    fn forward(
        &self,
        gpu: &mut Gpu,
        (x, from): (&Buffer<T>, Every),
        n: usize,
        keep: f32,
        (y, to): (&mut Buffer<T>, Every),
    ) -> Result<()> {
        let (i, o) = (self.inputs, self.outputs);
        let x = MatRef::with_layout(x, from.first * i, i, n, from.step * i)?;
        let y = MatMut::with_layout(y, to.first * o, o, n, to.step * o)?;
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
struct Attention<T> {
    norm: Norm<T>,
    /// Queries, keys and values, next to each other for each token.
    qkv: Linear<T>,
    out: Linear<T>,
    heads: usize,
    // From the last forward pass, for the backward pass.
    normed: Buffer<T>,
    /// The output of `qkv`. `step` finds the keys and values of earlier tokens here.
    projected: Buffer<T>,
    /// `[heads, batch, tokens, tokens]`
    weights: Buffer<T>,
    mixed: Buffer<T>,
}

/// Works on each token separately.
struct Mlp<T> {
    norm: Norm<T>,
    up: Linear<T>,
    down: Linear<T>,
    normed: Buffer<T>,
    hidden: Buffer<T>,
    active: Buffer<T>,
}

/// Memory that layers use one after another.
struct Scratch<T> {
    /// `[tokens, width]`
    a: Buffer<T>,
    b: Buffer<T>,
    /// `[tokens, 4 * width]`
    wide_a: Buffer<T>,
    wide_b: Buffer<T>,
    /// Like `Attention::weights`.
    scores: Buffer<T>,
    dweights: Buffer<T>,
}

impl<T: Number> Attention<T> {
    fn new(s: &Stream, rng: &mut Rng, c: &Config) -> Result<Self> {
        let n = c.batch * c.context;
        Ok(Attention {
            norm: Norm::new(s, c.width)?,
            qkv: Linear::new(s, rng, c.width, 3 * c.width, 0.02)?,
            out: Linear::new(s, rng, c.width, c.width, c.residual_std())?,
            heads: c.heads,
            normed: Buffer::zeroed(s, n * c.width)?,
            projected: Buffer::zeroed(s, n * 3 * c.width)?,
            weights: Buffer::zeroed(s, c.heads * n * c.context)?,
            mixed: Buffer::zeroed(s, n * c.width)?,
        })
    }

    /// `y = x + attention(norm(x))`
    fn forward(
        &mut self,
        gpu: &mut Gpu,
        scratch: &mut Scratch<T>,
        x: &Buffer<T>,
        [batch, tokens]: [usize; 2],
        y: &mut Buffer<T>,
    ) -> Result<()> {
        let n = batch * tokens;
        self.norm.forward(gpu, x, n, &mut self.normed)?;
        self.qkv
            .forward(gpu, (&self.normed, ALL), n, 0.0, (&mut self.projected, ALL))?;

        let split = Split::new(self.qkv.inputs, self.heads, batch, tokens);
        for head in 0..self.heads {
            let [q, k, _] = split.qkv(&self.projected, head)?;
            let scores = split.scores_mut(&mut scratch.scores, head)?;
            gpu.blas
                .gemm_batched(split.scale(), k.t(), q, 0.0, scores)?;
        }
        let shape = [self.heads * batch, tokens, tokens];
        gpu.nn.attention_softmax(
            Mask::Causal,
            TensorRef::new(&scratch.scores, &shape)?,
            TensorMut::new(&mut self.weights, &shape)?,
        )?;
        for head in 0..self.heads {
            let [.., v] = split.qkv(&self.projected, head)?;
            let weights = split.scores(&self.weights, head)?;
            let mixed = split.mixed_mut(&mut self.mixed, head)?;
            gpu.blas.gemm_batched(1.0, v, weights, 0.0, mixed)?;
        }

        gpu.stream.copy(x, y)?;
        self.out.forward(gpu, (&self.mixed, ALL), n, 1.0, (y, ALL))
    }

    /// `x += attention(norm(x))` for one token at `place` in each of `texts`
    /// sequences. The tokens before it have to be in `projected`, from `forward`
    /// with sequences of `context` tokens or from `step`.
    fn step(
        &mut self,
        gpu: &mut Gpu,
        scratch: &mut Scratch<T>,
        [context, texts]: [usize; 2],
        place: usize,
        x: &mut Buffer<T>,
    ) -> Result<()> {
        self.norm.forward(gpu, x, texts, &mut self.normed)?;
        let to = Every {
            first: place,
            step: context,
        };
        self.qkv.forward(
            gpu,
            (&self.normed, ALL),
            texts,
            0.0,
            (&mut self.projected, to),
        )?;

        let (width, heads, keys) = (self.qkv.inputs, self.heads, place + 1);
        let (size, ld) = (width / heads, 3 * width);
        // How far apart texts and heads are in `projected`, the scores and `mixed`.
        let text = (texts, [context * ld, keys, width]);
        let head = (heads, [size, texts * keys, size]);
        // Batches of whichever there are more of, so that there are fewer.
        let ((batches, apart), (count, stride)) = if texts < heads {
            (text, head)
        } else {
            (head, text)
        };
        let part = |x, batch, i, first, tokens| {
            let offset = batch * apart[0] + first * ld + i * width;
            BatchRef::with_layout(x, offset, size, tokens, ld, stride[0], count)
        };
        let scale = 1.0 / (size as f32).sqrt();
        for batch in 0..batches {
            let q = part(&self.projected, batch, 0, place, 1)?;
            let k = part(&self.projected, batch, 1, 0, keys)?;
            let (y, offset) = (&mut scratch.scores, batch * apart[1]);
            let y = BatchMut::with_layout(y, offset, keys, 1, keys, stride[1], count)?;
            gpu.blas.gemm_batched(scale, k.t(), q, 0.0, y)?;
        }
        let shape = [heads * texts, 1, keys];
        gpu.nn.attention_softmax(
            Mask::None, // there are no later tokens
            TensorRef::new(&scratch.scores, &shape)?,
            TensorMut::new(&mut self.weights, &shape)?,
        )?;
        for batch in 0..batches {
            let v = part(&self.projected, batch, 2, 0, keys)?;
            let (w, offset) = (&self.weights, batch * apart[1]);
            let w = BatchRef::with_layout(w, offset, keys, 1, keys, stride[1], count)?;
            let (y, offset) = (&mut self.mixed, batch * apart[2]);
            let y = BatchMut::with_layout(y, offset, size, 1, size, stride[2], count)?;
            gpu.blas.gemm_batched(1.0, v, w, 0.0, y)?;
        }
        self.out
            .forward(gpu, (&self.mixed, ALL), texts, 1.0, (x, ALL))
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
        let n = batch * tokens;
        let dmixed = &mut scratch.a;
        self.out.backward(gpu, d, &self.mixed, n, dmixed)?;

        let split = Split::new(self.qkv.inputs, self.heads, batch, tokens);
        let dqkv = &mut scratch.wide_a;
        for head in 0..self.heads {
            let [.., v] = split.qkv(&self.projected, head)?;
            let dmixed = split.mixed(dmixed, head)?;
            let dweights = split.scores_mut(&mut scratch.dweights, head)?;
            gpu.blas.gemm_batched(1.0, v.t(), dmixed, 0.0, dweights)?;
            let weights = split.scores(&self.weights, head)?;
            let dv = split.qkv_mut(dqkv, head, 2)?;
            gpu.blas.gemm_batched(1.0, dmixed, weights.t(), 0.0, dv)?;
        }
        let shape = [self.heads * batch, tokens, tokens];
        gpu.nn.attention_softmax_backward(
            TensorRef::new(&scratch.dweights, &shape)?,
            TensorRef::new(&self.weights, &shape)?,
            TensorMut::new(&mut scratch.scores, &shape)?,
        )?;
        for head in 0..self.heads {
            let [q, k, _] = split.qkv(&self.projected, head)?;
            let dscores = split.scores(&scratch.scores, head)?;
            let dq = split.qkv_mut(dqkv, head, 0)?;
            gpu.blas.gemm_batched(split.scale(), k, dscores, 0.0, dq)?;
            let dk = split.qkv_mut(dqkv, head, 1)?;
            gpu.blas
                .gemm_batched(split.scale(), q, dscores.t(), 0.0, dk)?;
        }

        self.qkv
            .backward(gpu, dqkv, &self.normed, n, &mut scratch.a)?;
        self.norm.backward(gpu, &scratch.a, x, n, &mut scratch.b)?;
        let shape = [n, self.qkv.inputs];
        gpu.nn.add(
            TensorRef::new(&scratch.b, &shape)?,
            TensorMut::new(d, &shape)?,
        )
    }
}

/// Finds the matrices of each attention head. Each batch has one per sequence.
struct Split {
    width: usize,
    /// Features per head.
    size: usize,
    batch: usize,
    tokens: usize,
}

impl Split {
    fn new(width: usize, heads: usize, batch: usize, tokens: usize) -> Self {
        let size = width / heads;
        Split {
            width,
            size,
            batch,
            tokens,
        }
    }

    /// Keeps scores from growing with the size of a head.
    fn scale(&self) -> f32 {
        1.0 / (self.size as f32).sqrt()
    }

    /// Queries, keys and values: `size` rows, and one column per token.
    fn qkv<'a, T>(&self, x: &'a Buffer<T>, head: usize) -> Result<[BatchRef<'a, T>; 3]> {
        let part = |i| {
            let (offset, ld) = (i * self.width + head * self.size, 3 * self.width);
            let stride = self.tokens * ld;
            BatchRef::with_layout(x, offset, self.size, self.tokens, ld, stride, self.batch)
        };
        Ok([part(0)?, part(1)?, part(2)?])
    }

    fn qkv_mut<'a, T>(
        &self,
        x: &'a mut Buffer<T>,
        head: usize,
        part: usize,
    ) -> Result<BatchMut<'a, T>> {
        let (offset, ld) = (part * self.width + head * self.size, 3 * self.width);
        let stride = self.tokens * ld;
        BatchMut::with_layout(x, offset, self.size, self.tokens, ld, stride, self.batch)
    }

    /// One row per key and one column per query.
    fn scores<'a, T>(&self, x: &'a Buffer<T>, head: usize) -> Result<BatchRef<'a, T>> {
        let (t, square) = (self.tokens, self.tokens * self.tokens);
        BatchRef::with_layout(x, head * self.batch * square, t, t, t, square, self.batch)
    }

    fn scores_mut<'a, T>(&self, x: &'a mut Buffer<T>, head: usize) -> Result<BatchMut<'a, T>> {
        let (t, square) = (self.tokens, self.tokens * self.tokens);
        BatchMut::with_layout(x, head * self.batch * square, t, t, t, square, self.batch)
    }

    /// The output: `size` rows, and one column per token.
    fn mixed<'a, T>(&self, x: &'a Buffer<T>, head: usize) -> Result<BatchRef<'a, T>> {
        let (offset, ld) = (head * self.size, self.width);
        let stride = self.tokens * ld;
        BatchRef::with_layout(x, offset, self.size, self.tokens, ld, stride, self.batch)
    }

    fn mixed_mut<'a, T>(&self, x: &'a mut Buffer<T>, head: usize) -> Result<BatchMut<'a, T>> {
        let (offset, ld) = (head * self.size, self.width);
        let stride = self.tokens * ld;
        BatchMut::with_layout(x, offset, self.size, self.tokens, ld, stride, self.batch)
    }
}

impl<T: Number> Mlp<T> {
    fn new(s: &Stream, rng: &mut Rng, c: &Config) -> Result<Self> {
        let n = c.batch * c.context;
        Ok(Mlp {
            norm: Norm::new(s, c.width)?,
            up: Linear::new(s, rng, c.width, 4 * c.width, 0.02)?,
            down: Linear::new(s, rng, 4 * c.width, c.width, c.residual_std())?,
            normed: Buffer::zeroed(s, n * c.width)?,
            hidden: Buffer::zeroed(s, n * 4 * c.width)?,
            active: Buffer::zeroed(s, n * 4 * c.width)?,
        })
    }

    /// `y = x + mlp(norm(x))` for `n` tokens.
    fn forward(&mut self, gpu: &mut Gpu, x: &Buffer<T>, n: usize, y: &mut Buffer<T>) -> Result<()> {
        self.norm.forward(gpu, x, n, &mut self.normed)?;
        gpu.stream.copy(x, y)?;
        self.add_to(gpu, n, y)
    }

    /// `x += mlp(norm(x))` for `n` tokens.
    fn step(&mut self, gpu: &mut Gpu, n: usize, x: &mut Buffer<T>) -> Result<()> {
        self.norm.forward(gpu, x, n, &mut self.normed)?;
        self.add_to(gpu, n, x)
    }

    /// `y += mlp(normed)`
    fn add_to(&mut self, gpu: &mut Gpu, n: usize, y: &mut Buffer<T>) -> Result<()> {
        self.up
            .forward(gpu, (&self.normed, ALL), n, 0.0, (&mut self.hidden, ALL))?;
        let shape = [n, self.up.outputs];
        gpu.nn.activation(
            Activation::Gelu,
            TensorRef::new(&self.hidden, &shape)?,
            TensorMut::new(&mut self.active, &shape)?,
        )?;
        self.down
            .forward(gpu, (&self.active, ALL), n, 1.0, (y, ALL))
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
        self.down.backward(gpu, d, &self.active, n, wide_a)?;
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
    /// `[vocab, width]` and `[context, width]`
    tokens: Weight<T>,
    positions: Weight<T>,
    layers: Vec<(Attention<T>, Mlp<T>)>,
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
    /// 0, 1, 2, ... for each sequence.
    places: Buffer<u32>,
    loss: Buffer<f32>,
    /// The tokens of each text whose keys and values are in `Attention::projected`,
    /// where each has room for `context` of them.
    cached: Vec<Vec<u32>>,
    // For `next`: the new tokens and then their places, their vectors, and the
    // scores.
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
        let mut layers = Vec::new();
        for _ in 0..c.layers {
            layers.push((Attention::new(s, &mut rng, c)?, Mlp::new(s, &mut rng, c)?));
        }
        let scores = c.heads * n * c.context;
        Ok(Model {
            gpu: Gpu {
                stream,
                nn: Nn::new(s)?,
                blas: Blas::new(s)?,
                norm: Buffer::zeroed(s, 1)?,
            },
            tokens: Weight::new(s, &rng.normal(c.vocab * c.width, 0.02), true)?,
            positions: Weight::new(s, &rng.normal(c.context * c.width, 0.02), true)?,
            layers,
            norm: Norm::new(s, c.width)?,
            head: Linear::new(s, &mut rng, c.width, c.vocab, 0.02)?,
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
                scores: Buffer::zeroed(s, scores)?,
                dweights: Buffer::zeroed(s, scores)?,
            },
            ids: Buffer::zeroed(s, n)?,
            targets: Buffer::zeroed(s, n)?,
            places: Buffer::zeroed(s, n)?,
            loss: Buffer::zeroed(s, 1)?,
            cached: Vec::new(),
            new: Buffer::zeroed(s, 2 * c.batch)?,
            state: Buffer::zeroed(s, c.batch * c.width)?,
            scores: Buffer::zeroed(s, c.batch * c.vocab)?,
            config,
        })
    }

    /// Runs everything but the last matrix on sequences of `tokens` tokens.
    fn forward(&mut self, ids: &[u32], tokens: usize) -> Result<()> {
        let (c, gpu) = (self.config, &mut self.gpu);
        let (n, batch) = (ids.len(), ids.len() / tokens);
        assert!(tokens <= c.context && batch <= c.batch && batch * tokens == n);
        self.cached.clear();
        // Buffers are for full batches, and `write` replaces all of one.
        let mut padded = ids.to_vec();
        padded.resize(c.batch * c.context, 0);
        gpu.stream.write(&padded, &mut self.ids)?;
        let places: Vec<u32> = (0..padded.len()).map(|i| (i % tokens) as u32).collect();
        gpu.stream.write(&places, &mut self.places)?;

        let shape = [n, c.width];
        gpu.nn.embedding(
            TensorRef::new(self.tokens.param.value(), &[c.vocab, c.width])?,
            TensorRef::new(&self.ids, &[n])?,
            TensorMut::new(&mut self.states[0], &shape)?,
        )?;
        gpu.nn.embedding(
            TensorRef::new(self.positions.param.value(), &[c.context, c.width])?,
            TensorRef::new(&self.places, &[n])?,
            TensorMut::new(&mut self.scratch.a, &shape)?,
        )?;
        gpu.nn.add(
            TensorRef::new(&self.scratch.a, &shape)?,
            TensorMut::new(&mut self.states[0], &shape)?,
        )?;
        for (i, (attention, mlp)) in self.layers.iter_mut().enumerate() {
            let (x, rest) = self.states[2 * i..].split_at_mut(1);
            let (y, z) = rest.split_at_mut(1);
            let shape = [batch, tokens];
            attention.forward(gpu, &mut self.scratch, &x[0], shape, &mut y[0])?;
            mlp.forward(gpu, &y[0], n, &mut z[0])?;
        }
        let last = &self.states[2 * c.layers];
        self.norm.forward(gpu, last, n, &mut self.normed)
    }

    /// Adds one token to each text in `cached`, and computes only what is new.
    /// Leaves the results at the start of `normed`.
    fn step(&mut self, ids: &[u32]) -> Result<()> {
        let (c, gpu, n) = (self.config, &mut self.gpu, ids.len());
        let place = self.cached[0].len();
        assert!(n == self.cached.len() && place < c.context);
        let mut new = vec![place as u32; 2 * c.batch];
        new[..n].copy_from_slice(ids);
        gpu.stream.write(&new, &mut self.new)?;
        let shape = [n, c.width];
        gpu.nn.embedding(
            TensorRef::new(self.tokens.param.value(), &[c.vocab, c.width])?,
            TensorRef::new(&self.new, &[n])?,
            TensorMut::new(&mut self.state, &shape)?,
        )?;
        gpu.nn.embedding(
            TensorRef::new(self.positions.param.value(), &[c.context, c.width])?,
            TensorRef::with_offset(&self.new, c.batch, &[n])?,
            TensorMut::new(&mut self.scratch.a, &shape)?,
        )?;
        gpu.nn.add(
            TensorRef::new(&self.scratch.a, &shape)?,
            TensorMut::new(&mut self.state, &shape)?,
        )?;
        for (attention, mlp) in &mut self.layers {
            let sizes = [c.context, n];
            attention.step(gpu, &mut self.scratch, sizes, place, &mut self.state)?;
            mlp.step(gpu, n, &mut self.state)?;
        }
        self.norm.forward(gpu, &self.state, n, &mut self.normed)?;
        for (text, &id) in self.cached.iter_mut().zip(ids) {
            text.push(id);
        }
        Ok(())
    }

    /// Queues the loss, and leaves its gradient for the logits in `dlogits`.
    fn queue_loss(&mut self, ids: &[u32], targets: &[u32]) -> Result<()> {
        let c = self.config;
        assert!(ids.len() == c.batch * c.context && targets.len() == ids.len());
        self.forward(ids, c.context)?;
        let (gpu, n) = (&mut self.gpu, ids.len());
        gpu.stream.write(targets, &mut self.targets)?;
        self.head
            .forward(gpu, (&self.normed, ALL), n, 0.0, (&mut self.logits, ALL))?;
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
        for (table, ids, entries) in [
            (&mut self.tokens, &self.ids, c.vocab),
            (&mut self.positions, &self.places, c.context),
        ] {
            gpu.nn.embedding_backward(
                TensorRef::new(ids, &[n])?,
                TensorRef::new(d, &[n, c.width])?,
                TensorMut::new(&mut table.grad, &[entries, c.width])?,
            )?;
        }
        Ok(())
    }

    fn weights(&mut self) -> (&mut Gpu<'s>, Vec<&mut Weight<T>>) {
        self.cached.clear(); // the caller may change them
        let mut all = vec![&mut self.tokens, &mut self.positions, &mut self.head.w];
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

    /// Scores for the token that follows each text. All have to be equally long, and
    /// there can be up to `batch` of them.
    ///
    /// This is fast if each text is one token longer than in the last call. When
    /// the context is full, the older half is dropped and the rest computed again,
    /// as each token gets a new position. Dropping one at a time would need that
    /// for every token.
    fn next(&mut self, texts: &[Vec<u32>]) -> Result<Vec<Vec<f32>>> {
        let (c, n, len) = (self.config, texts.len(), texts[0].len());
        assert!(n <= c.batch && len > 0 && texts.iter().all(|t| t.len() == len));
        let half = c.context.div_ceil(2);
        let start = len.saturating_sub(c.context).div_ceil(half) * half;
        let last = len - start - 1;
        let known = |(text, cached): (&Vec<u32>, &Vec<u32>)| text[start..len - 1] == *cached;
        let from =
            if last > 0 && self.cached.len() == n && texts.iter().zip(&self.cached).all(known) {
                let ids: Vec<u32> = texts.iter().map(|t| t[len - 1]).collect();
                self.step(&ids)?;
                ALL
            } else {
                // Filled up, so that there is room to go on. Tokens do not see later ones.
                let mut ids = Vec::new();
                for (i, text) in texts.iter().enumerate() {
                    ids.extend(&text[start..]);
                    ids.resize((i + 1) * c.context, 0);
                }
                self.forward(&ids, c.context)?;
                self.cached = texts.iter().map(|t| t[start..].to_vec()).collect();
                Every {
                    first: last,
                    step: c.context,
                }
            };
        let (gpu, y) = (&mut self.gpu, &mut self.scores);
        self.head
            .forward(gpu, (&self.normed, from), n, 0.0, (y, ALL))?;
        let scores: Vec<f32> = gpu.stream.read(y)?.into_iter().map(Into::into).collect();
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

    fn normal(&mut self, n: usize, std: f32) -> Vec<f32> {
        let one = |_| {
            let radius = (-2.0 * (1.0 - self.uniform()).ln()).sqrt();
            std * radius * (std::f32::consts::TAU * self.uniform()).cos()
        };
        (0..n).map(one).collect()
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
    let steps: usize = args.next().map_or(Ok(600), |a| a.parse())?;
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
        model.queue_loss(&ids, &targets)?;
        if step % 100 == 0 || step == steps {
            let loss = model.read_loss()?;
            busy += since.elapsed().as_secs_f64();
            let mut test_loss = 0.0;
            for (ids, targets) in &tests {
                model.queue_loss(ids, targets)?;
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
            model.queue_loss(&ids, &targets)?; // for `backward`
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

    // Several at once take little longer than one.
    let mut texts: Vec<Vec<u32>> = (0..config.batch)
        .map(|_| {
            let start = rng.below(test.len() - 32);
            test[start..start + 32].to_vec()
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
            model.queue_loss(&ids, &targets).unwrap();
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
        let s = stream();
        let mut model = Model::<f32>::new(&s, SMALL, 1).unwrap();
        train(&mut model, 20); // away from the small initial weights
        let mut rng = Rng(9);
        let ids: Vec<u32> = (0..36).map(|_| rng.below(11) as u32).collect();
        let targets: Vec<u32> = (0..36).map(|_| rng.below(11) as u32).collect();
        model.queue_loss(&ids, &targets).unwrap();
        model.backward().unwrap();
        let read = |w: &mut Weight<f32>| (w.param.read(&s).unwrap(), s.read(&w.grad).unwrap());
        let all: Vec<_> = model.weights().1.into_iter().map(read).collect();
        assert_eq!(all.len(), 5 + 8 * 2);
        for (i, (values, grad)) in all.iter().enumerate() {
            let length = grad.iter().map(|g| g * g).sum::<f32>().sqrt();
            assert!(length > 1e-3, "parameter {i} has gradient {length}");
            let h = 0.01;
            let mut loss = |h: f32| {
                let moved = values.iter().zip(grad).map(|(v, g)| v + h * g / length);
                let moved: Vec<f32> = moved.collect();
                model.weights().1[i].param = Param::new(&s, &moved).unwrap();
                model.queue_loss(&ids, &targets).unwrap();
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
        model.forward(&ids, 12).unwrap();
        let before = s.read(&model.normed).unwrap();
        ids[7] = (ids[7] + 1) % 11; // in the first sequence
        model.forward(&ids, 12).unwrap();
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
        train(&mut model, 20);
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
            // Past the context of 12 several times.
            let expected: Vec<_> = (1..=40)
                .map(|n| again(&mut model, &first(&texts, n)))
                .collect();
            model.cached.clear();
            for n in 1..=40 {
                let got = model.next(&first(&texts, n)).unwrap();
                let window = model.cached[0].len();
                assert!(if n <= 12 {
                    window == n
                } else {
                    window > 6 && window <= 12
                });
                for (cached, text) in model.cached.iter().zip(&texts) {
                    assert_eq!(cached, &text[n - window..n]);
                }
                let off = far(&got, &expected[n - 1]);
                assert!(same(&got, &expected[n - 1]), "{count} texts, {n}: {off:?}");
            }

            // It does use the cache: without the contents, the result is another.
            let (eight, nine) = (first(&texts, 8), first(&texts, 9));
            model.next(&eight).unwrap();
            let projected = &mut model.layers[0].0.projected;
            *projected = Buffer::zeroed(&s, projected.len()).unwrap();
            assert!(changed(&model.next(&nine).unwrap(), &expected[8]));

            // It does not use one that no longer fits: after another text, other
            // sequences, or new weights.
            model.next(&eight).unwrap();
            let last = &mut texts[count - 1];
            last[3] = (last[3] + 1) % 11;
            let nine = first(&texts, 9);
            let got = model.next(&nine).unwrap();
            assert!(same(&got, &again(&mut model, &nine)));
            assert!(changed(&got, &expected[8]));
            let eight = first(&texts, 8);
            model.next(&eight).unwrap();
            model.forward(&[3; 36], 12).unwrap();
            assert!(same(&model.next(&nine).unwrap(), &got));
            model.next(&eight).unwrap();
            model.update(&Adam::default()).unwrap();
            let after = model.next(&nine).unwrap();
            assert!(same(&after, &again(&mut model, &nine)));
            train(&mut model, 5); // for the next count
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
        let mut rng = Rng(5);
        let mut model = Model::<bf16>::new(&s, SMALL, 1).unwrap();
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
            let mut model = Model::<bf16>::new(&s, SMALL, 2).unwrap();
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
