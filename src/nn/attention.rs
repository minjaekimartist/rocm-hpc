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
/// layer has to remember is in an [`AttentionState`] when training. For writing
/// text, a [`KvCache`] holds it for all layers.
///
/// By itself, attention ignores the order of tokens. Either add something that
/// depends on the position to the input of the model, or use
/// [`with_rotary`](Self::with_rotary).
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
    /// `[texts * heads, tokens, width / heads]`, and the same for the others, but
    /// with as many heads as they have.
    q: Buffer<T>,
    k: Buffer<T>,
    v: Buffer<T>,
    /// `[texts * heads, queries, keys]`
    weights: Buffer<T>,
    /// Texts and tokens of the last forward pass.
    last: Option<[usize; 2]>,
}

/// The keys and values of earlier tokens in every layer, so that
/// [`Attention::extend`] only computes new ones.
///
/// Texts can have different lengths, and start and end independently. For each step
/// of the model, call [`advance`](Self::advance) with the number of new tokens of
/// each text, and then `extend` once for each layer.
///
/// The contents depend on the weights of the model. When those change, use
/// [`clear_all`](Self::clear_all).
///
/// ```no_run
/// # use hpc::{Buffer, Stream, blas::Blas};
/// # use hpc::nn::{Attention, KvCache, Nn, TensorMut, TensorRef};
/// # fn step(
/// #     stream: &Stream, nn: &mut Nn, blas: &mut Blas, attention: &mut Attention<f32>,
/// #     qkv: &Buffer<f32>, y: &mut Buffer<f32>, layers: usize, width: usize,
/// # ) -> hpc::Result<()> {
/// let mut cache = KvCache::new(stream, attention, layers)?;
/// // Two texts, one starting with 5 tokens and one with 3.
/// cache.advance(nn, &[5, 3])?;
/// for layer in 0..layers {
///     // Compute `qkv` for this layer. The last 2 rows of the second text are ignored.
///     let x = TensorRef::new(qkv, &[2, 5, 3 * width])?;
///     attention.extend(nn, blas, layer, x, TensorMut::new(y, &[2, 5, width])?, &mut cache)?;
/// }
/// // The first goes on, and another takes the place of the second.
/// cache.clear(1);
/// cache.advance(nn, &[1, 4])?;
/// # Ok(())
/// # }
/// ```
#[derive(Debug)]
pub struct KvCache<T> {
    sizes: Sizes,
    layers: Vec<CacheLayer<T>>,
    /// The number of tokens in each text.
    lens: Vec<usize>,
    /// Texts that became shorter, and may have left something behind.
    cut: Vec<bool>,
    /// For each text, its length before the current step and the number of new
    /// tokens.
    steps: Buffer<u32>,
    /// `[texts, new tokens, kept tokens]` of the current step, each the most of any
    /// text.
    step: [usize; 3],
}

#[derive(Debug)]
struct CacheLayer<T> {
    /// `[batch * shared heads, room for tokens, width / heads]`
    k: Buffer<T>,
    v: Buffer<T>,
    /// Whether it still has to do the current step.
    waiting: bool,
}

/// The largest sizes that fit, and how to use them.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Sizes {
    heads: usize,
    /// Heads for keys, and for values. Each is for the same number of neighboring
    /// heads for queries.
    shared: usize,
    batch: usize,
    /// The most to keep of a text.
    tokens: usize,
    /// The most to compute at once.
    step: usize,
    width: usize,
    rotary: Option<Rotary>,
}

/// Rotary positions, as the kernels take them.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
struct Rotary {
    base: f32,
    factor: f32,
    low: f32,
    high: f32,
    context: f32,
}

/// Slows down some of the rotary positions, as in Llama 3.1. That lets a model that
/// was trained on short texts learn to use longer ones.
///
/// Each pair of features turns at a speed of its own. What counts is how many full
/// turns it makes in `original_context` tokens:
///
/// - up to `low_freq_factor`: it becomes slower by `factor`
/// - from `high_freq_factor`: it stays the same
/// - in between: a mix of both
///
/// The names are those in the configuration files of models, except for
/// `original_context`, which is `original_max_position_embeddings` there.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RotaryScaling {
    pub factor: f32,
    pub low_freq_factor: f32,
    pub high_freq_factor: f32,
    pub original_context: usize,
}

/// Parameters for [`Attention::normalize`]: what to multiply each feature of a head by
/// after the norm. All heads share them. They have the shape `[width / heads]`.
#[derive(Debug, Clone, Copy)]
pub struct HeadNorm<'a, T> {
    pub query: TensorRef<'a, T>,
    pub key: TensorRef<'a, T>,
    /// Keeps the norm from dividing by 0.
    pub epsilon: f32,
}

impl Sizes {
    fn features(&self) -> usize {
        self.batch * self.step * self.width
    }

    /// Features of the key of each token, and of the value.
    fn shared_width(&self) -> usize {
        self.shared * self.size()
    }

    fn shared_features(&self) -> usize {
        self.batch * self.step * self.shared_width()
    }

    /// Like `shared_features`, but for all tokens that a cache keeps.
    fn kept_features(&self) -> usize {
        self.batch * self.tokens * self.shared_width()
    }

    /// Features of `parts` next to each other, the first of which is for queries or
    /// the output.
    fn joined(&self, parts: usize) -> usize {
        self.width + (parts - 1) * self.shared_width()
    }

    /// How many heads for queries use the same key.
    fn group(&self) -> usize {
        self.heads / self.shared
    }

    fn scores(&self) -> usize {
        self.batch * self.heads * self.step * self.tokens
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
        if texts > self.batch || tokens > self.step || features != self.joined(3) {
            return invalid(format!(
                "{what}: qkv has shape {qkv:?}, expected up to {:?}",
                [self.batch, self.step, self.joined(3)]
            ));
        }
        same(&format!("{what} y"), y, &[texts, tokens, self.width])?;
        Ok([texts, tokens])
    }

    /// Returns the number of tokens in all texts.
    fn check_norm<T>(
        &self,
        what: &str,
        norm: &HeadNorm<'_, T>,
        x: &[usize],
        y: &[usize],
    ) -> Result<usize> {
        let &[texts, tokens, features] = x else {
            return invalid(format!("{what}: qkv must have 3 dimensions, not {x:?}"));
        };
        same(&format!("{what} qkv"), &[features], &[self.joined(3)])?;
        same(&format!("{what} y"), y, x)?;
        same(&format!("{what} query"), norm.query.shape(), &[self.size()])?;
        same(&format!("{what} key"), norm.key.shape(), &[self.size()])?;
        positive(what, norm.epsilon)?;
        Ok(texts * tokens)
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
            k: Buffer::zeroed(stream, sizes.shared_features())?,
            v: Buffer::zeroed(stream, sizes.shared_features())?,
            weights: Buffer::zeroed(stream, sizes.scores())?,
            last: None,
        })
    }
}

impl<T: Element + Scalar<Factor = f32>> KvCache<T> {
    /// An empty cache for `layers` layers, with room for the `batch` and `tokens` of
    /// `attention`.
    pub fn new(stream: &Stream, attention: &Attention<T>, layers: usize) -> Result<Self> {
        let sizes = attention.sizes;
        let layer = |_| {
            Ok(CacheLayer {
                k: Buffer::zeroed(stream, sizes.kept_features())?,
                v: Buffer::zeroed(stream, sizes.kept_features())?,
                waiting: false,
            })
        };
        Ok(KvCache {
            sizes,
            layers: (0..layers).map(layer).collect::<Result<_>>()?,
            lens: vec![0; sizes.batch],
            cut: vec![false; sizes.batch],
            steps: Buffer::zeroed(stream, 2 * sizes.batch)?,
            step: [0; 3],
        })
    }

    /// Starts a step that adds `new[i]` tokens to text `i`. That can be 0, and texts
    /// after the last in `new` stay as they are.
    ///
    /// Every layer has to finish the step with [`Attention::extend`] before the next
    /// one. If something fails in between, use [`clear_all`](Self::clear_all).
    ///
    /// A full text cannot grow, unless the attention uses
    /// [rotary positions](Attention::with_rotary). Then it can by one token per step.
    ///
    /// This copies the numbers to the GPU, and so waits for earlier work.
    pub fn advance(&mut self, nn: &mut Nn<'_>, new: &[usize]) -> Result<()> {
        let what = "KvCache::advance";
        if let Some(layer) = self.layers.iter().position(|l| l.waiting) {
            return invalid(format!("{what}: layer {layer} has not done the last step"));
        }
        if new.len() > self.sizes.batch {
            return invalid(format!(
                "{what}: {} texts, but there is room for {}",
                new.len(),
                self.sizes.batch
            ));
        }
        let most = new.iter().copied().max().unwrap_or(0);
        if most == 0 {
            return invalid(format!("{what}: no new tokens"));
        }
        let (room, step) = (self.sizes.tokens, self.sizes.step);
        if let Some(i) = new.iter().position(|&n| n > step) {
            return invalid(format!(
                "{what}: {} new tokens in text {i}, but at most {step} fit in one step",
                new[i]
            ));
        }
        for (i, (&len, &new)) in self.lens.iter().zip(new).enumerate() {
            let fits = new <= room.saturating_sub(len);
            // Several at once would replace tokens that the first of them should see.
            let slides = self.sizes.rotary.is_some() && new <= 1 && len < u32::MAX as usize;
            if !fits && !slides {
                let hint = match self.sizes.rotary {
                    Some(_) => ". A full text can grow by one at a time",
                    None => "",
                };
                return invalid(format!(
                    "{what}: no room for {new} more tokens after {len} of {room} in text \
                     {i}{hint}"
                ));
            }
        }
        let mut steps = vec![0; 2 * self.sizes.batch];
        for (i, len) in self.lens.iter().enumerate() {
            steps[2 * i] = *len as u32;
            steps[2 * i + 1] = new.get(i).map_or(0, |&n| n as u32);
        }
        nn.stream.write(&steps, &mut self.steps)?;
        // Masked values count 0 times, but that is NaN if one of them is not finite.
        // So a text must not find those of tokens that are gone.
        if self.cut.iter().zip(new).any(|(&cut, &n)| cut && n > 0) {
            for layer in &mut self.layers {
                nn.clear_unused(&self.sizes, &mut layer.v, &self.steps)?;
            }
        }
        let mut all = 0;
        for (i, &new) in new.iter().enumerate().filter(|(_, n)| **n > 0) {
            self.cut[i] = false;
            self.lens[i] += new;
            all = all.max(self.lens[i]);
        }
        self.step = [new.len(), most, all.min(room)];
        for layer in &mut self.layers {
            layer.waiting = true;
        }
        Ok(())
    }
}

impl<T> KvCache<T> {
    /// The number of tokens in each text, including those of the current step. With
    /// rotary positions, that can be more than the capacity.
    pub fn lens(&self) -> &[usize] {
        &self.lens
    }

    /// The most tokens to keep of a text.
    pub fn capacity(&self) -> usize {
        self.sizes.tokens
    }

    /// Forgets the tokens of one text, so that another can take its place.
    ///
    /// Panics if there is no room for that many texts.
    pub fn clear(&mut self, text: usize) {
        self.cut[text] |= self.lens[text] > 0;
        self.lens[text] = 0;
    }

    /// Forgets all but the first `len` tokens of one text, so that it can go on in
    /// another way. Does nothing if it is not longer.
    ///
    /// This is an error during a step, and if the text has grown past the capacity,
    /// because its first tokens are gone then. [`clear`](Self::clear) still works.
    ///
    /// Panics if there is no room for that many texts.
    pub fn truncate(&mut self, text: usize, len: usize) -> Result<()> {
        let what = "KvCache::truncate";
        let (now, room) = (self.lens[text], self.sizes.tokens);
        if len >= now {
            return Ok(());
        }
        if let Some(layer) = self.layers.iter().position(|l| l.waiting) {
            return invalid(format!("{what}: layer {layer} has not done the last step"));
        }
        if now > room && len > 0 {
            return invalid(format!(
                "{what}: text {text} has lost its first tokens, as it has {now} with room for {room}"
            ));
        }
        self.cut[text] = true;
        self.lens[text] = len;
        Ok(())
    }

    /// Forgets all texts, and any step that is not finished. Keeps the memory.
    pub fn clear_all(&mut self) {
        (0..self.lens.len()).for_each(|text| self.clear(text));
        for layer in &mut self.layers {
            layer.waiting = false;
        }
    }
}

impl<T: Element + Scalar<Factor = f32>> Attention<T> {
    /// For up to `batch` texts of up to `tokens` tokens. `heads` must divide `width`.
    ///
    /// Memory for the weights grows with the square of `tokens`. For writing long
    /// texts, use [`with_step`](Self::with_step).
    pub fn new(stream: &Stream, heads: usize, sizes: [usize; 3]) -> Result<Self> {
        Self::with_step(stream, heads, sizes, sizes[1])
    }

    /// Like [`new`](Self::new), but computes at most `step` tokens of a text at once.
    /// A [`KvCache`] still has room for all `tokens`.
    ///
    /// Memory for the weights then grows with `step * tokens`. Texts with more new
    /// tokens take several steps, which gives the same result.
    pub fn with_step(
        stream: &Stream,
        heads: usize,
        [batch, tokens, width]: [usize; 3],
        step: usize,
    ) -> Result<Self> {
        if step == 0 || step > tokens && tokens > 0 {
            return invalid(format!(
                "attention: cannot compute {step} of {tokens} tokens at once"
            ));
        }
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
        if !fits(&[3, batch, tokens, width]) || !fits(&[batch, heads, step, tokens]) {
            return Err(Error::SizeOverflow);
        }
        let sizes = Sizes {
            heads,
            shared: heads,
            batch,
            tokens,
            step,
            width,
            rotary: None,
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

    /// Uses rotary positions (RoPE): how well a query fits a key also depends on how
    /// far apart the two tokens are. A usual `base` is 10000.
    ///
    /// Each head's features are turned in pairs of neighbors, 0 with 1, 2 with 3 and
    /// so on, as in the original paper. Some models pair the first half with the
    /// second instead, and their weights need reordering.
    ///
    /// As only distances matter, a full text in a [`KvCache`] can go on: each new
    /// token replaces the oldest.
    ///
    /// Call this before making an [`AttentionState`] or [`KvCache`]. The number of
    /// features per head must be even.
    pub fn with_rotary(self, base: f32) -> Result<Self> {
        // A factor of 1 changes nothing.
        let none = RotaryScaling {
            factor: 1.0,
            low_freq_factor: 1.0,
            high_freq_factor: 2.0,
            original_context: 1,
        };
        self.with_scaled_rotary(base, none)
    }

    /// Like [`with_rotary`](Self::with_rotary), with some of the positions slowed
    /// down.
    pub fn with_scaled_rotary(mut self, base: f32, scaling: RotaryScaling) -> Result<Self> {
        let size = self.sizes.size();
        if !size.is_multiple_of(2) || !base.is_finite() || base < 1.0 {
            return invalid(format!(
                "attention: rotary positions need an even number of features per head and a \
                 base of at least 1, not {size} and {base}"
            ));
        }
        let rotary = Rotary {
            base,
            factor: scaling.factor,
            low: scaling.low_freq_factor,
            high: scaling.high_freq_factor,
            context: scaling.original_context as f32,
        };
        let finite = rotary.factor.is_finite() && rotary.high.is_finite();
        let ordered = rotary.factor >= 1.0 && rotary.low > 0.0 && rotary.low < rotary.high;
        if !finite || !ordered || scaling.original_context == 0 {
            return invalid(format!(
                "attention: rotary scaling needs a factor of at least 1, a context, and a low \
                 factor between 0 and the high one, not {scaling:?}"
            ));
        }
        self.sizes.rotary = Some(rotary);
        Ok(self)
    }

    /// Uses fewer heads for keys and values, each for the same number of neighboring
    /// heads for queries, as in grouped-query attention. A [`KvCache`] then needs
    /// less memory. `kv_heads` must divide the number of heads.
    ///
    /// The key and value of a token become shorter: `kv_heads * width / heads`
    /// features each. So `qkv` has `width + 2 * kv_heads * width / heads` instead of
    /// `3 * width`.
    ///
    /// Call this before making an [`AttentionState`] or [`KvCache`].
    pub fn with_kv_heads(mut self, kv_heads: usize) -> Result<Self> {
        let heads = self.sizes.heads;
        if kv_heads == 0 || !heads.is_multiple_of(kv_heads) {
            return invalid(format!(
                "attention: {heads} heads cannot share {kv_heads} for keys and values"
            ));
        }
        self.sizes.shared = kv_heads;
        Ok(self)
    }

    /// Applies an [RMS norm](Nn::rms_norm) to the query and key of every head, as in
    /// Qwen3, and copies the values. `y` can then be the `qkv` of
    /// [`forward`](Self::forward) or [`extend`](Self::extend). Both have the shape
    /// `[texts, tokens, features]` described there.
    pub fn normalize(
        &self,
        nn: &mut Nn<'_>,
        norm: HeadNorm<'_, T>,
        x: TensorRef<'_, T>,
        y: TensorMut<'_, T>,
    ) -> Result<()> {
        let sizes = &self.sizes;
        sizes.check_norm("attention normalize", &norm, x.shape(), y.shape())?;
        nn.uses(&[norm.query.memory, norm.key.memory, x.memory, y.memory])?;
        let kernel = nn.kernels::<T>()?.head_norm;
        // SAFETY: the arguments match the kernel in `nn.hip`. Each block stays within
        // its row of `size` elements, and reads as many of a scale.
        unsafe {
            nn.stream.launch(
                &kernel,
                sequence::rows(x.shape.count(), sizes.size()),
                (
                    y.ptr as u64,
                    x.ptr as u64,
                    norm.query.ptr as u64,
                    norm.key.ptr as u64,
                    sizes.size() as u32,
                    sizes.heads as u32,
                    sizes.shared as u32,
                    norm.epsilon,
                ),
            )
        }
    }

    /// Gradients of [`normalize`](Self::normalize), for `x` and for the parameters,
    /// given the one for `y`. `norm` and `x` are the same as there.
    #[allow(clippy::too_many_arguments)]
    pub fn normalize_backward(
        &self,
        nn: &mut Nn<'_>,
        norm: HeadNorm<'_, T>,
        dy: TensorRef<'_, T>,
        x: TensorRef<'_, T>,
        dx: TensorMut<'_, T>,
        dquery: TensorMut<'_, T>,
        dkey: TensorMut<'_, T>,
    ) -> Result<()> {
        let what = "attention normalize_backward";
        let sizes = &self.sizes;
        let tokens = sizes.check_norm(what, &norm, x.shape(), dy.shape())?;
        same(&format!("{what} dx"), dx.shape(), x.shape())?;
        same(&format!("{what} dquery"), dquery.shape(), &[sizes.size()])?;
        same(&format!("{what} dkey"), dkey.shape(), &[sizes.size()])?;
        nn.uses(&[norm.query.memory, norm.key.memory, dy.memory, x.memory])?;
        nn.uses(&[dx.memory, dquery.memory, dkey.memory])?;
        let kernel = nn.kernels::<T>()?.head_norm_backward;
        let (size, heads, shared) = (sizes.size(), sizes.heads, sizes.shared);
        let every = heads + 2 * shared;
        let stats = nn.workspace(tokens * every * 2 * size_of::<f32>())?;
        // SAFETY: as in `normalize`. It also writes two numbers per row to `stats`.
        unsafe {
            nn.stream.launch(
                &kernel,
                sequence::rows(x.shape.count(), size),
                (
                    dx.ptr as u64,
                    stats as u64,
                    dy.ptr as u64,
                    x.ptr as u64,
                    norm.query.ptr as u64,
                    norm.key.ptr as u64,
                    size as u32,
                    heads as u32,
                    shared as u32,
                    norm.epsilon,
                ),
            )?;
        }
        for (to, first, count) in [(&dquery, 0, heads), (&dkey, heads, shared)] {
            let (rows, which) = ([tokens * count, size], [every, first, count]);
            nn.feature_grads(to, None, dy.ptr, x.ptr, stats, rows, which)?;
        }
        Ok(())
    }

    /// Computes `y`, `[texts, tokens, width]`, from `qkv`, `[texts, tokens, 3 * width]`,
    /// which has the query, key and value of each token after one another. With
    /// [`with_kv_heads`](Self::with_kv_heads), the last two are shorter.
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
        nn.split_heads(&sizes, qkv, [&mut *q, &mut *k, &mut *v], None)?;
        let counts = [texts, tokens, tokens];
        let rows = Rows::Same(mask);
        let mixed = &mut self.mixed;
        attend(nn, blas, rows, &sizes, [q, k, v], counts, weights, mixed)?;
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
        // As in `attend`, with all queries that use the same key in one matrix. So
        // the products also add up what they contribute to its gradient.
        let (size, count) = (sizes.size(), texts * sizes.shared);
        let queries = tokens * sizes.group();
        let q = BatchRef::new(&state.q, size, queries, count)?;
        let k = BatchRef::new(&state.k, size, tokens, count)?;
        let v = BatchRef::new(&state.v, size, tokens, count)?;
        let weights = BatchRef::new(&state.weights, tokens, queries, count)?;
        let scale = scale(size);

        nn.split_heads(&sizes, dy, [&mut self.mixed], None)?;
        let dmixed = BatchRef::new(&self.mixed, size, queries, count)?;
        let dweights = BatchMut::new(&mut self.scores, tokens, queries, count)?;
        blas.gemm_batched(1.0, v.t(), dmixed, 0.0, dweights)?;
        let dv = BatchMut::new(&mut self.v, size, tokens, count)?;
        blas.gemm_batched(1.0, dmixed, weights.t(), 0.0, dv)?;
        let shape = [texts * sizes.heads, tokens, tokens];
        let y = TensorRef::new(&state.weights, &shape)?;
        let d = TensorMut::new(&mut self.scores, &shape)?;
        nn.softmax_backward_in_place(y, d)?;
        let dscores = BatchRef::new(&self.scores, tokens, queries, count)?;
        let dq = BatchMut::new(&mut self.q, size, queries, count)?;
        blas.gemm_batched(scale, k, dscores, 0.0, dq)?;
        let dk = BatchMut::new(&mut self.k, size, tokens, count)?;
        blas.gemm_batched(scale, q, dscores.t(), 0.0, dk)?;
        nn.join_heads(&sizes, [&self.q, &self.k, &self.v], dqkv)
    }

    /// Does one layer's part of the step that [`KvCache::advance`] started: adds the
    /// new tokens to the cache, and computes the output `y` for only those. They see
    /// themselves and all earlier tokens of their text.
    ///
    /// `qkv` is like for [`forward`](Self::forward), `[texts, tokens, 3 * width]`, where `tokens` is the most
    /// that any text adds. Texts with fewer have theirs first, and get an output of 0
    /// for the rest.
    ///
    /// Gives the same as [`forward`](Self::forward) with [`Mask::Causal`] on each
    /// whole text. In a text that goes on after it is full, tokens see only the last
    /// [`capacity`](KvCache::capacity) tokens, including themselves.
    pub fn extend(
        &mut self,
        nn: &mut Nn<'_>,
        blas: &mut Blas<'_>,
        layer: usize,
        qkv: TensorRef<'_, T>,
        y: TensorMut<'_, T>,
        cache: &mut KvCache<T>,
    ) -> Result<()> {
        let what = "attention extend";
        let sizes = self.sizes;
        let [texts, tokens] = sizes.check(what, qkv.shape(), y.shape())?;
        sizes.matches("KvCache", &cache.sizes)?;
        same_stream(nn, blas)?;
        let layers = cache.layers.len();
        let Some(CacheLayer { k, v, waiting }) = cache.layers.get_mut(layer) else {
            return invalid(format!("{what}: layer {layer} of a cache for {layers}"));
        };
        if !*waiting {
            return invalid(format!(
                "{what}: layer {layer} has done this step, so call KvCache::advance first"
            ));
        }
        let [step_texts, step_tokens, all] = cache.step;
        if [texts, tokens] != [step_texts, step_tokens] {
            return invalid(format!(
                "{what}: qkv is for {texts} texts and {tokens} tokens, but the step for \
                 {step_texts} and {step_tokens}"
            ));
        }
        let (q, steps) = (&mut self.q, &cache.steps);
        nn.split_heads(&sizes, qkv, [&mut *q, &mut *k, &mut *v], Some(steps))?;
        let counts = [texts, tokens, all];
        let (weights, mixed) = (&mut self.scores, &mut self.mixed);
        let rows = Rows::PerText(steps);
        attend(nn, blas, rows, &sizes, [q, k, v], counts, weights, mixed)?;
        nn.join_heads(&sizes, [&self.mixed], y)?;
        *waiting = false;
        Ok(())
    }
}

/// For the kernels, where a base of 0 stands for none. Only queries and keys have
/// positions, not a single part, which is the output.
fn rotary<const PARTS: usize>(sizes: &Sizes) -> Rotary {
    match sizes.rotary {
        Some(rotary) if PARTS == 3 => rotary,
        _ => bytemuck::Zeroable::zeroed(),
    }
}

/// Which keys each query sees.
enum Rows<'a> {
    Same(Mask),
    /// As `KvCache::steps` says. Keys and values have room for all tokens.
    PerText(&'a Buffer<u32>),
}

/// Keeps scores from growing with the size of a head.
fn scale(size: usize) -> f32 {
    1.0 / (size as f32).sqrt()
}

/// Computes the attention weights and the output of every head.
#[allow(clippy::too_many_arguments)]
fn attend<T: Element + Scalar<Factor = f32>>(
    nn: &mut Nn<'_>,
    blas: &mut Blas<'_>,
    rows: Rows<'_>,
    sizes: &Sizes,
    [q, k, v]: [&Buffer<T>; 3],
    [texts, queries, keys]: [usize; 3],
    weights: &mut Buffer<T>,
    mixed: &mut Buffer<T>,
) -> Result<()> {
    // `blas` is column-major, so a head has one column per token, and the weights
    // one per query. Heads that use the same key are next to each other, so their
    // queries are the columns of one matrix.
    let (size, count) = (sizes.size(), texts * sizes.shared);
    let columns = queries * sizes.group();
    let stride = match rows {
        Rows::Same(_) => keys * size,
        Rows::PerText(_) => sizes.tokens * size,
    };
    let q = BatchRef::new(q, size, columns, count)?;
    let k = BatchRef::with_layout(k, 0, size, keys, size, stride, count)?;
    let v = BatchRef::with_layout(v, 0, size, keys, size, stride, count)?;
    let scores = BatchMut::new(weights, keys, columns, count)?;
    blas.gemm_batched(scale(size), k.t(), q, 0.0, scores)?;
    let scores = TensorMut::new(weights, &[texts * sizes.heads, queries, keys])?;
    match rows {
        Rows::Same(mask) => nn.softmax_in_place(mask, scores)?,
        Rows::PerText(steps) => nn.softmax_per_text(sizes, scores, steps)?,
    }
    let weights = BatchRef::new(weights, keys, columns, count)?;
    let mixed = BatchMut::new(mixed, size, columns, count)?;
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
    /// Moves each part of `x`, `[texts, tokens, features]`, to a buffer of its own as
    /// `[texts * heads, tokens, width / heads]`. All but the first have the heads for
    /// keys and values.
    ///
    /// With `steps`, from a [`KvCache`], all but the first have room for all tokens,
    /// each text starts at its place, and tokens it does not have are left out.
    fn split_heads<T: Element, const PARTS: usize>(
        &mut self,
        sizes: &Sizes,
        x: TensorRef<'_, T>,
        to: [&mut Buffer<T>; PARTS],
        steps: Option<&Buffer<u32>>,
    ) -> Result<()> {
        let &[texts, tokens, features] = x.shape() else {
            unreachable!("checked by the caller")
        };
        // What the kernel relies on. `KvCache::advance` keeps each text within the
        // room.
        let room = if steps.is_some() {
            sizes.tokens
        } else {
            tokens
        };
        assert!(features == sizes.joined(PARTS));
        assert!(steps.is_none_or(|s| 2 * texts <= s.len()));
        for (i, to) in to.iter().enumerate() {
            let each = match i {
                0 => tokens * sizes.width,
                _ => room * sizes.shared_width(),
            };
            assert!(texts * each <= to.len());
        }
        if let Some(steps) = steps {
            self.uses(&[steps.memory()])?;
        }
        self.uses(&[x.memory])?;
        for to in &to {
            self.uses(&[to.memory()])?;
        }
        let kernel = self.kernels::<T>()?.split_heads;
        let rotary = rotary::<PARTS>(sizes);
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
                    sizes.shared as u32,
                    sizes.size() as u32,
                    room as u32,
                    steps.map_or(0, |s| s.raw() as u64),
                    rotary,
                ),
            )
        }
    }

    /// Sets what is after the kept tokens to 0 in `x`, `[batch * shared heads, tokens,
    /// width / heads]`, for texts that grow in this step.
    fn clear_unused<T: Element>(
        &mut self,
        sizes: &Sizes,
        x: &mut Buffer<T>,
        steps: &Buffer<u32>,
    ) -> Result<()> {
        let count = sizes.kept_features();
        assert!(count <= x.len() && 2 * sizes.batch <= steps.len());
        self.uses(&[x.memory(), steps.memory()])?;
        let kernel = self.kernels::<T>()?.clear_unused;
        // SAFETY: the arguments match the kernel in `nn.hip`. It stays within
        // `count` elements of `x`, and reads two numbers per text.
        unsafe {
            self.stream.launch(
                &kernel,
                Grid::covering(count as u32, 256),
                (
                    x.raw() as u64,
                    count as u32,
                    sizes.shared as u32,
                    sizes.tokens as u32,
                    sizes.size() as u32,
                    steps.raw() as u64,
                ),
            )
        }
    }

    /// Turns scores into weights, where queries see only the tokens of their text up
    /// to themselves.
    fn softmax_per_text<T: Element>(
        &mut self,
        sizes: &Sizes,
        x: TensorMut<'_, T>,
        steps: &Buffer<u32>,
    ) -> Result<()> {
        let &[count, queries, keys] = x.shape() else {
            unreachable!("checked by the caller")
        };
        assert!(count / sizes.heads * 2 <= steps.len());
        self.uses(&[x.memory, steps.memory()])?;
        let kernel = self.kernels::<T>()?.softmax_per_text;
        // SAFETY: the arguments match the kernel in `nn.hip`. Each block stays
        // within its row of `keys` elements, and reads two numbers for its text.
        unsafe {
            self.stream.launch(
                &kernel,
                sequence::rows(x.shape.count(), keys),
                (
                    x.ptr as u64,
                    keys as u32,
                    queries as u32,
                    sizes.heads as u32,
                    steps.raw() as u64,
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
        let &[texts, tokens, features] = y.shape() else {
            unreachable!("checked by the caller")
        };
        let count = y.shape.count();
        assert!(features == sizes.joined(PARTS));
        for (i, from) in from.iter().enumerate() {
            let width = if i == 0 {
                sizes.width
            } else {
                sizes.shared_width()
            };
            assert!(texts * tokens * width <= from.len());
        }
        self.uses(&[y.memory])?;
        self.uses(&from.map(|b| b.memory()))?;
        let kernel = self.kernels::<T>()?.join_heads;
        let rotary = rotary::<PARTS>(sizes);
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
                    sizes.shared as u32,
                    sizes.size() as u32,
                    rotary,
                ),
            )
        }
    }
}
