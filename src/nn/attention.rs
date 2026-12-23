//! Attention with several heads, for training and for writing one token at a time.

use super::*;
use crate::blas::{BatchMut, BatchRef, Blas, Scalar};

/// Attention with several heads: lets tokens gather information from each other.
///
/// Every token has a query, a key and a value, each `width` features long and
/// split evenly between the heads. The tokens whose keys fit a query best
/// contribute most of the output. Computing `qkv` from the tokens, and what
/// follows the output, are matrix products of your own.
///
/// This holds only working memory, so all layers of a model can share one. What a
/// layer has to remember is in an [`AttentionState`] when training, and in a
/// [`KvCache`] when writing text.
///
/// Needs the `rocblas` feature as well.
///
/// ```no_run
/// use hpc::{Buffer, Device, Stream, blas::Blas};
/// use hpc::nn::{Attention, AttentionState, Mask, Nn, TensorMut, TensorRef};
///
/// # fn main() -> hpc::Result<()> {
/// let stream = Stream::new(Device::first_discrete()?)?;
/// let (mut nn, mut blas) = (Nn::new(&stream)?, Blas::new(&stream)?);
/// let (batch, tokens, width) = (32, 128, 256);
/// let mut attention = Attention::<f32>::new(&stream, 8, [batch, tokens, width])?;
/// let mut state = AttentionState::new(&stream, &attention)?;
/// let qkv = Buffer::<f32>::zeroed(&stream, batch * tokens * 3 * width)?;
/// let mut y = Buffer::<f32>::zeroed(&stream, batch * tokens * width)?;
/// attention.forward(
///     &mut nn,
///     &mut blas,
///     Mask::Causal,
///     TensorRef::new(&qkv, &[batch, tokens, 3 * width])?,
///     TensorMut::new(&mut y, &[batch, tokens, width])?,
///     &mut state,
/// )?;
/// # Ok(())
/// # }
/// ```
#[derive(Debug)]
pub struct Attention<T> {
    sizes: Sizes,
    /// Weights in `extend`, and the gradient for weights and scores in `backward`.
    scores: Buffer<T>,
    // Like `AttentionState::q`. `backward` keeps gradients in these.
    mixed: Buffer<T>,
    q: Buffer<T>,
    k: Buffer<T>,
    v: Buffer<T>,
}

/// What [`Attention::backward`] needs from [`Attention::forward`]. Each layer needs
/// its own.
#[derive(Debug)]
pub struct AttentionState<T> {
    sizes: Sizes,
    /// `[texts * heads, tokens, width / heads]`, and the same for the others.
    q: Buffer<T>,
    k: Buffer<T>,
    v: Buffer<T>,
    /// `[texts * heads, queries, keys]`
    weights: Buffer<T>,
    /// Texts and tokens of the last forward pass.
    last: Option<[usize; 2]>,
}

/// The keys and values of earlier tokens, so that [`Attention::extend`] only
/// computes new ones. Each layer needs its own.
///
/// They depend on the weights of the model and on all earlier tokens. After a
/// change to either, use [`clear`](Self::clear).
#[derive(Debug)]
pub struct KvCache<T> {
    sizes: Sizes,
    /// `[texts * heads, room for tokens, width / heads]`
    k: Buffer<T>,
    v: Buffer<T>,
    texts: usize,
    len: usize,
}

/// The largest sizes that fit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Sizes {
    heads: usize,
    batch: usize,
    tokens: usize,
    width: usize,
}

impl Sizes {
    fn features(&self) -> usize {
        self.batch * self.tokens * self.width
    }

    fn scores(&self) -> usize {
        self.batch * self.heads * self.tokens * self.tokens
    }

    /// Features per head.
    fn size(&self) -> usize {
        self.width / self.heads
    }

    /// Checks the shapes of `qkv` and `y`, and returns the texts and tokens.
    fn check(&self, what: &str, qkv: &[usize], y: &[usize]) -> Result<[usize; 2]> {
        let &[texts, tokens, features] = qkv else {
            return invalid(format!("{what}: qkv must have 3 dimensions, not {qkv:?}"));
        };
        if texts > self.batch || tokens > self.tokens || features != 3 * self.width {
            return invalid(format!(
                "{what}: qkv has shape {qkv:?}, expected up to {:?}",
                [self.batch, self.tokens, 3 * self.width]
            ));
        }
        same(&format!("{what} y"), y, &[texts, tokens, self.width])?;
        Ok([texts, tokens])
    }

    fn matches(&self, what: &str, other: &Sizes) -> Result<()> {
        if self == other {
            return Ok(());
        }
        invalid(format!(
            "{what} was made for other sizes: {other:?}, not {self:?}"
        ))
    }
}

impl<T: Element + Scalar<Factor = f32>> AttentionState<T> {
    pub fn new(stream: &Stream, attention: &Attention<T>) -> Result<Self> {
        let sizes = attention.sizes;
        Ok(AttentionState {
            sizes,
            q: Buffer::zeroed(stream, sizes.features())?,
            k: Buffer::zeroed(stream, sizes.features())?,
            v: Buffer::zeroed(stream, sizes.features())?,
            weights: Buffer::zeroed(stream, sizes.scores())?,
            last: None,
        })
    }
}

impl<T: Element + Scalar<Factor = f32>> KvCache<T> {
    /// An empty cache with room for the `batch` and `tokens` of `attention`.
    pub fn new(stream: &Stream, attention: &Attention<T>) -> Result<Self> {
        let sizes = attention.sizes;
        Ok(KvCache {
            sizes,
            k: Buffer::zeroed(stream, sizes.features())?,
            v: Buffer::zeroed(stream, sizes.features())?,
            texts: 0,
            len: 0,
        })
    }
}

impl<T> KvCache<T> {
    /// The number of tokens in each text so far.
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The most tokens that fit.
    pub fn capacity(&self) -> usize {
        self.sizes.tokens
    }

    /// Forgets all tokens, so that other texts can start. Keeps the memory.
    pub fn clear(&mut self) {
        self.len = 0;
    }
}

impl<T: Element + Scalar<Factor = f32>> Attention<T> {
    /// For up to `batch` texts of up to `tokens` tokens. `heads` must divide `width`.
    ///
    /// Memory for the weights grows with the square of `tokens`.
    pub fn new(stream: &Stream, heads: usize, [batch, tokens, width]: [usize; 3]) -> Result<Self> {
        if [heads, batch, tokens, width].contains(&0) || !width.is_multiple_of(heads) {
            return invalid(format!(
                "attention: cannot split {batch} texts of {tokens} tokens with {width} features \
                 between {heads} heads"
            ));
        }
        // Also makes sure that the kernels can count in 32 bits.
        let fits = |sizes: &[usize]| {
            let count = sizes.iter().try_fold(1usize, |n, &d| n.checked_mul(d));
            count.is_some_and(|n| n <= i32::MAX as usize)
        };
        if !fits(&[3, batch, tokens, width]) || !fits(&[batch, heads, tokens, tokens]) {
            return Err(Error::SizeOverflow);
        }
        let sizes = Sizes {
            heads,
            batch,
            tokens,
            width,
        };
        Ok(Attention {
            sizes,
            scores: Buffer::zeroed(stream, sizes.scores())?,
            mixed: Buffer::zeroed(stream, sizes.features())?,
            q: Buffer::zeroed(stream, sizes.features())?,
            k: Buffer::zeroed(stream, sizes.features())?,
            v: Buffer::zeroed(stream, sizes.features())?,
        })
    }

    /// Computes `y`, `[texts, tokens, width]`, from `qkv`, `[texts, tokens, 3 * width]`,
    /// which has the query, key and value of each token after one another.
    ///
    /// `nn` and `blas` must use the same stream. `state` keeps what
    /// [`backward`](Self::backward) needs.
    pub fn forward(
        &mut self,
        nn: &mut Nn<'_>,
        blas: &mut Blas<'_>,
        mask: Mask,
        qkv: TensorRef<'_, T>,
        y: TensorMut<'_, T>,
        state: &mut AttentionState<T>,
    ) -> Result<()> {
        let what = "attention forward";
        let sizes = self.sizes;
        let [texts, tokens] = sizes.check(what, qkv.shape(), y.shape())?;
        sizes.matches("AttentionState", &state.sizes)?;
        same_stream(nn, blas)?;
        state.last = None; // in case of an error
        let AttentionState {
            q, k, v, weights, ..
        } = state;
        nn.split_heads(&sizes, qkv, [&mut *q, &mut *k, &mut *v], tokens, 0)?;
        let counts = [texts * sizes.heads, tokens, tokens];
        attend(
            nn,
            blas,
            mask,
            sizes.size(),
            [q, k, v],
            tokens,
            counts,
            weights,
            &mut self.mixed,
        )?;
        nn.join_heads(&sizes, [&self.mixed], y)?;
        state.last = Some([texts, tokens]);
        Ok(())
    }

    /// Gradient of [`forward`](Self::forward) for `qkv`, given the one for `y`.
    ///
    /// `state` has to come from that forward pass.
    pub fn backward(
        &mut self,
        nn: &mut Nn<'_>,
        blas: &mut Blas<'_>,
        dy: TensorRef<'_, T>,
        state: &AttentionState<T>,
        dqkv: TensorMut<'_, T>,
    ) -> Result<()> {
        let what = "attention backward";
        let sizes = self.sizes;
        let [texts, tokens] = sizes.check(what, dqkv.shape(), dy.shape())?;
        sizes.matches("AttentionState", &state.sizes)?;
        same_stream(nn, blas)?;
        if state.last != Some([texts, tokens]) {
            return invalid(format!(
                "{what}: dy is for {texts} texts of {tokens} tokens, but the last forward pass \
                 was for {:?}",
                state.last
            ));
        }
        let (size, count) = (sizes.size(), texts * sizes.heads);
        let features = |x| BatchRef::new(x, size, tokens, count);
        let (q, k, v) = (
            features(&state.q)?,
            features(&state.k)?,
            features(&state.v)?,
        );
        let weights = BatchRef::new(&state.weights, tokens, tokens, count)?;
        let scale = scale(size);

        nn.split_heads(&sizes, dy, [&mut self.mixed], tokens, 0)?;
        let dmixed = features(&self.mixed)?;
        let dweights = BatchMut::new(&mut self.scores, tokens, tokens, count)?;
        blas.gemm_batched(1.0, v.t(), dmixed, 0.0, dweights)?;
        let dv = BatchMut::new(&mut self.v, size, tokens, count)?;
        blas.gemm_batched(1.0, dmixed, weights.t(), 0.0, dv)?;
        let shape = [count, tokens, tokens];
        let y = TensorRef::new(&state.weights, &shape)?;
        let d = TensorMut::new(&mut self.scores, &shape)?;
        nn.softmax_backward_in_place(y, d)?;
        let dscores = BatchRef::new(&self.scores, tokens, tokens, count)?;
        let dq = BatchMut::new(&mut self.q, size, tokens, count)?;
        blas.gemm_batched(scale, k, dscores, 0.0, dq)?;
        let dk = BatchMut::new(&mut self.k, size, tokens, count)?;
        blas.gemm_batched(scale, q, dscores.t(), 0.0, dk)?;
        nn.join_heads(&sizes, [&self.q, &self.k, &self.v], dqkv)
    }

    /// Adds tokens to the end of the texts in `cache`, and computes the output `y`
    /// for only those. They see themselves and all earlier tokens.
    ///
    /// Gives the same as [`forward`](Self::forward) with [`Mask::Causal`] on whole
    /// texts. The number of texts can change only when the cache is empty.
    pub fn extend(
        &mut self,
        nn: &mut Nn<'_>,
        blas: &mut Blas<'_>,
        qkv: TensorRef<'_, T>,
        y: TensorMut<'_, T>,
        cache: &mut KvCache<T>,
    ) -> Result<()> {
        let what = "attention extend";
        let sizes = self.sizes;
        let [texts, tokens] = sizes.check(what, qkv.shape(), y.shape())?;
        sizes.matches("KvCache", &cache.sizes)?;
        same_stream(nn, blas)?;
        if cache.len > 0 && cache.texts != texts {
            return invalid(format!(
                "{what}: the cache holds {} texts, not {texts}",
                cache.texts
            ));
        }
        let keys = cache.len + tokens;
        if keys > sizes.tokens {
            return invalid(format!(
                "{what}: no room for {tokens} more tokens after {} of {}",
                cache.len, sizes.tokens
            ));
        }
        let (q, k, v) = (&mut self.q, &mut cache.k, &mut cache.v);
        nn.split_heads(
            &sizes,
            qkv,
            [&mut *q, &mut *k, &mut *v],
            sizes.tokens,
            cache.len,
        )?;
        // A single token has no later ones to hide.
        let mask = if tokens > 1 { Mask::Causal } else { Mask::None };
        let counts = [texts * sizes.heads, tokens, keys];
        let (weights, mixed) = (&mut self.scores, &mut self.mixed);
        attend(
            nn,
            blas,
            mask,
            sizes.size(),
            [q, k, v],
            sizes.tokens,
            counts,
            weights,
            mixed,
        )?;
        nn.join_heads(&sizes, [&self.mixed], y)?;
        (cache.texts, cache.len) = (texts, keys);
        Ok(())
    }
}

/// Keeps scores from growing with the size of a head.
fn scale(size: usize) -> f32 {
    1.0 / (size as f32).sqrt()
}

/// Computes the attention weights and the output of every head. `k` and `v` have
/// room for `room` tokens in each.
#[allow(clippy::too_many_arguments)]
fn attend<T: Element + Scalar<Factor = f32>>(
    nn: &mut Nn<'_>,
    blas: &mut Blas<'_>,
    mask: Mask,
    size: usize,
    [q, k, v]: [&Buffer<T>; 3],
    room: usize,
    [count, queries, keys]: [usize; 3],
    weights: &mut Buffer<T>,
    mixed: &mut Buffer<T>,
) -> Result<()> {
    // `blas` is column-major, so a head has one column per token, and the weights
    // one per query.
    let q = BatchRef::new(q, size, queries, count)?;
    let k = BatchRef::with_layout(k, 0, size, keys, size, room * size, count)?;
    let v = BatchRef::with_layout(v, 0, size, keys, size, room * size, count)?;
    let scores = BatchMut::new(weights, keys, queries, count)?;
    blas.gemm_batched(scale(size), k.t(), q, 0.0, scores)?;
    let shape = [count, queries, keys];
    nn.softmax_in_place(mask, TensorMut::new(weights, &shape)?)?;
    let weights = BatchRef::new(weights, keys, queries, count)?;
    let mixed = BatchMut::new(mixed, size, queries, count)?;
    blas.gemm_batched(1.0, v, weights, 0.0, mixed)
}

/// Otherwise the steps could run in any order.
fn same_stream(nn: &Nn<'_>, blas: &Blas<'_>) -> Result<()> {
    if nn.stream.as_raw() == blas.stream().as_raw() {
        return Ok(());
    }
    invalid("attention: nn and blas must use the same stream".into())
}

impl Nn<'_> {
    /// Moves each part of `x`, `[texts, tokens, parts * width]`, to a buffer of its
    /// own as `[texts * heads, tokens, width / heads]`.
    ///
    /// All but the first have room for `room` tokens, and start at token `place`.
    fn split_heads<T: Element, const PARTS: usize>(
        &mut self,
        sizes: &Sizes,
        x: TensorRef<'_, T>,
        to: [&mut Buffer<T>; PARTS],
        room: usize,
        place: usize,
    ) -> Result<()> {
        let &[texts, tokens, features] = x.shape() else {
            unreachable!("checked by the caller")
        };
        // What the kernel relies on. `sizes` has made sure that this fits.
        assert!(features == PARTS * sizes.width && place + tokens <= room);
        let rows = |i| if i == 0 { tokens } else { room };
        for (i, to) in to.iter().enumerate() {
            assert!(texts * rows(i) * sizes.width <= to.len());
        }
        self.uses(&[x.memory])?;
        for to in &to {
            self.uses(&[to.memory()])?;
        }
        let kernel = self.kernels::<T>()?.split_heads;
        let part = |i: usize| to.get(i).map_or(0, |b| b.raw() as u64);
        let count = x.shape.count() as u32;
        // SAFETY: the arguments match the kernel in `nn.hip`. It reads `count`
        // elements, and writes within the sizes checked above.
        unsafe {
            self.stream.launch(
                &kernel,
                Grid::covering(count, 256),
                (
                    part(0),
                    part(1),
                    part(2),
                    x.ptr as u64,
                    count,
                    PARTS as u32,
                    tokens as u32,
                    sizes.heads as u32,
                    sizes.size() as u32,
                    room as u32,
                    place as u32,
                ),
            )
        }
    }

    /// The opposite of `split_heads`, without unused room.
    fn join_heads<T: Element, const PARTS: usize>(
        &mut self,
        sizes: &Sizes,
        from: [&Buffer<T>; PARTS],
        y: TensorMut<'_, T>,
    ) -> Result<()> {
        let &[_, tokens, features] = y.shape() else {
            unreachable!("checked by the caller")
        };
        let count = y.shape.count();
        assert!(features == PARTS * sizes.width);
        assert!(from.iter().all(|b| count / PARTS <= b.len()));
        self.uses(&[y.memory])?;
        self.uses(&from.map(|b| b.memory()))?;
        let kernel = self.kernels::<T>()?.join_heads;
        let part = |i: usize| from.get(i).map_or(0, |b| b.raw() as u64);
        // SAFETY: the arguments match the kernel in `nn.hip`. It writes `count`
        // elements, and reads as many in total from the parts.
        unsafe {
            self.stream.launch(
                &kernel,
                Grid::covering(count as u32, 256),
                (
                    y.ptr as u64,
                    part(0),
                    part(1),
                    part(2),
                    count as u32,
                    PARTS as u32,
                    tokens as u32,
                    sizes.heads as u32,
                    sizes.size() as u32,
                ),
            )
        }
    }
}
