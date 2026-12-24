//! What transformers need on top of the other layers.

use super::*;

/// What [`Nn::attention_softmax`] leaves out.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mask {
    /// Every token sees every other.
    None,
    /// Tokens see only themselves and earlier ones, as in language models. If there
    /// are fewer queries than keys, they belong to the last tokens.
    Causal,
}

/// # Transformers
///
/// These work for every element type. With the `rocblas` feature, there is also
/// `Attention`, and `Blas` for matrix products. `examples/transformer.rs`
/// is a complete language model.
impl Nn<'_> {
    /// Adds `x` to `y`, for example for residual connections or to accumulate
    /// gradients.
    pub fn add<T: Element>(&mut self, x: TensorRef<'_, T>, y: TensorMut<'_, T>) -> Result<()> {
        let kernel = self.kernels::<T>()?.add;
        self.combine("add y", &kernel, x, y)
    }

    /// Multiplies `y` by `x`, element by element, for example for gates. The gradient
    /// for one factor is the one for the product times the other factor.
    pub fn mul<T: Element>(&mut self, x: TensorRef<'_, T>, y: TensorMut<'_, T>) -> Result<()> {
        let kernel = self.kernels::<T>()?.mul;
        self.combine("mul y", &kernel, x, y)
    }

    /// `kernel` is `add` or `mul`.
    fn combine<T: Element>(
        &mut self,
        what: &str,
        kernel: &Kernel,
        x: TensorRef<'_, T>,
        y: TensorMut<'_, T>,
    ) -> Result<()> {
        same(what, y.shape(), x.shape())?;
        self.uses(&[x.memory, y.memory])?;
        let count = x.shape.count();
        // SAFETY: the arguments match the kernels in `nn.hip`, which stay within
        // `count` elements of each tensor.
        unsafe {
            self.stream.launch(
                kernel,
                elementwise::<T>(count),
                (y.ptr as u64, x.ptr as u64, count as u32),
            )
        }
    }

    /// RMS norm, as in Llama: `y = scale * x / sqrt(mean(x * x) + epsilon)`.
    ///
    /// Like [`layer_norm`](Self::layer_norm), it works over the last dimensions of
    /// `x`, which `scale` has the shape of.
    pub fn rms_norm<T: Element>(
        &mut self,
        scale: TensorRef<'_, T>,
        epsilon: f32,
        x: TensorRef<'_, T>,
        y: TensorMut<'_, T>,
    ) -> Result<()> {
        let (_, features) = layer_norm_sizes(scale.shape(), x.shape())?;
        same("rms_norm y", y.shape(), x.shape())?;
        positive("rms_norm", epsilon)?;
        self.uses(&[scale.memory, x.memory, y.memory])?;
        let kernel = self.kernels::<T>()?.rms_norm;
        // SAFETY: the arguments match the kernel in `nn.hip`. Each block stays
        // within its row of `features` elements, and reads as many of `scale`.
        unsafe {
            self.stream.launch(
                &kernel,
                rows(x.shape.count(), features),
                (
                    y.ptr as u64,
                    x.ptr as u64,
                    scale.ptr as u64,
                    features as u32,
                    epsilon,
                ),
            )
        }
    }

    /// Looks up rows of `table`, for example the vectors of tokens.
    ///
    /// `table` has the shape `[entries, features]`. `y` has the shape of `ids`
    /// with `features` appended. An ID that is not in the table gives NaN.
    pub fn embedding<T: Element>(
        &mut self,
        table: TensorRef<'_, T>,
        ids: TensorRef<'_, u32>,
        y: TensorMut<'_, T>,
    ) -> Result<()> {
        let [entries, features] = embedding_sizes(table.shape(), ids.shape(), y.shape())?;
        self.uses(&[table.memory, ids.memory, y.memory])?;
        let kernel = self.kernels::<T>()?.embedding;
        let count = y.shape.count() as u32;
        // SAFETY: the arguments match the kernel in `nn.hip`. It writes `count`
        // elements, reads one ID for each `features` of them, and checks IDs
        // before using them as an index.
        unsafe {
            self.stream.launch(
                &kernel,
                Grid::covering(count, 256),
                (
                    y.ptr as u64,
                    table.ptr as u64,
                    ids.ptr as u64,
                    count,
                    entries,
                    features,
                ),
            )
        }
    }

    /// Gradient of [`embedding`](Self::embedding) for the table. Rows that no ID
    /// refers to get zero, and IDs that are not in the table are left out.
    ///
    /// The order of additions varies, so the last digits can differ between runs.
    pub fn embedding_backward<T: Element>(
        &mut self,
        ids: TensorRef<'_, u32>,
        dy: TensorRef<'_, T>,
        dtable: TensorMut<'_, T>,
    ) -> Result<()> {
        let [entries, features] = embedding_sizes(dtable.shape(), ids.shape(), dy.shape())?;
        self.uses(&[ids.memory, dy.memory, dtable.memory])?;
        let kernels = self.kernels::<T>()?;
        let size = dtable.shape.count();
        // Added up in f32, for precision and as there are no 16-bit atomics.
        let sums = self.workspace(size * size_of::<f32>())? as u64;
        let count = dy.shape.count() as u32;
        // SAFETY: the arguments match the kernels in `nn.hip`. They stay within
        // `size` elements of `sums` and `dtable`, `count` of `dy` and one ID for
        // each `features` of those, and check IDs before using them as an index.
        unsafe {
            let all = Grid::covering(size as u32, 256);
            self.stream
                .launch(&kernels.clear_sums, all, (sums, size as u32))?;
            self.stream.launch(
                &kernels.embedding_sums,
                Grid::covering(count, 256),
                (
                    sums,
                    dy.ptr as u64,
                    ids.ptr as u64,
                    count,
                    entries,
                    features,
                ),
            )?;
            self.stream.launch(
                &kernels.store_sums,
                all,
                (dtable.ptr as u64, sums, size as u32),
            )
        }
    }

    /// Softmax over the last dimension, for attention: turns scores
    /// `[..., queries, keys]` into weights that add up to 1 for each query.
    ///
    /// Masked keys get a weight of 0. [`softmax`](Self::softmax) works on the
    /// second dimension instead.
    pub fn attention_softmax<T: Element>(
        &mut self,
        mask: Mask,
        x: TensorRef<'_, T>,
        y: TensorMut<'_, T>,
    ) -> Result<()> {
        attention_sizes(mask, x.shape())?;
        same("attention_softmax y", y.shape(), x.shape())?;
        self.uses(&[x.memory, y.memory])?;
        self.launch_softmax(mask, x.ptr, y)
    }

    /// Like [`attention_softmax`](Self::attention_softmax), replacing the scores.
    #[cfg(feature = "rocblas")]
    pub(super) fn softmax_in_place<T: Element>(
        &mut self,
        mask: Mask,
        x: TensorMut<'_, T>,
    ) -> Result<()> {
        self.uses(&[x.memory])?;
        self.launch_softmax(mask, x.ptr, x)
    }

    /// `x` has the shape of `y`, and can be the same memory.
    fn launch_softmax<T: Element>(
        &mut self,
        mask: Mask,
        x: *const T,
        y: TensorMut<'_, T>,
    ) -> Result<()> {
        let [queries, keys] = attention_sizes(mask, y.shape())?;
        let kernel = self.kernels::<T>()?.attention_softmax;
        let causal = if mask == Mask::Causal { queries } else { 0 };
        // SAFETY: the arguments match the kernel in `nn.hip`. Each block stays
        // within its row of `keys` elements, and is done reading an element before
        // it writes there.
        unsafe {
            self.stream.launch(
                &kernel,
                rows(y.shape.count(), keys),
                (y.ptr as u64, x as u64, keys as u32, causal as u32),
            )
        }
    }

    /// Gradient of [`attention_softmax`](Self::attention_softmax) with any mask.
    /// It takes the output `y` of the forward pass, not its input.
    pub fn attention_softmax_backward<T: Element>(
        &mut self,
        dy: TensorRef<'_, T>,
        y: TensorRef<'_, T>,
        dx: TensorMut<'_, T>,
    ) -> Result<()> {
        attention_sizes(Mask::None, y.shape())?;
        same("attention_softmax_backward dy", dy.shape(), y.shape())?;
        same("attention_softmax_backward dx", dx.shape(), y.shape())?;
        self.uses(&[dy.memory, y.memory, dx.memory])?;
        self.launch_softmax_backward(dy.ptr, y, dx)
    }

    /// Like [`attention_softmax_backward`](Self::attention_softmax_backward),
    /// replacing the gradient for the output with the one for the scores.
    #[cfg(feature = "rocblas")]
    pub(super) fn softmax_backward_in_place<T: Element>(
        &mut self,
        y: TensorRef<'_, T>,
        d: TensorMut<'_, T>,
    ) -> Result<()> {
        same("attention_softmax_backward dy", d.shape(), y.shape())?;
        self.uses(&[y.memory, d.memory])?;
        self.launch_softmax_backward(d.ptr, y, d)
    }

    /// All have the same shape, and `dx` can be the same memory as `dy`.
    fn launch_softmax_backward<T: Element>(
        &mut self,
        dy: *const T,
        y: TensorRef<'_, T>,
        dx: TensorMut<'_, T>,
    ) -> Result<()> {
        let [_, keys] = attention_sizes(Mask::None, y.shape())?;
        let kernel = self.kernels::<T>()?.attention_softmax_backward;
        // SAFETY: as in `launch_softmax`.
        unsafe {
            self.stream.launch(
                &kernel,
                rows(y.shape.count(), keys),
                (dx.ptr as u64, dy as u64, y.ptr as u64, keys as u32),
            )
        }
    }
}

/// One block per row. The kernels need a power of two.
pub(super) fn rows(count: usize, len: usize) -> Grid {
    let threads = len.next_power_of_two().min(256);
    Grid::new((count / len) as u32, threads as u32)
}

/// The number of queries and keys.
fn attention_sizes(mask: Mask, shape: &[usize]) -> Result<[usize; 2]> {
    match *shape {
        [.., queries, keys] if mask == Mask::Causal && queries > keys => invalid(format!(
            "attention_softmax: a causal mask needs at least as many keys as queries, not \
             {queries} queries and {keys} keys"
        )),
        [.., queries, keys] => Ok([queries, keys]),
        _ => invalid("attention_softmax: needs at least 2 dimensions".into()),
    }
}

/// The number of entries and features of a table.
fn embedding_sizes(table: &[usize], ids: &[usize], y: &[usize]) -> Result<[u32; 2]> {
    let &[entries, features] = table else {
        return invalid(format!(
            "embedding: table must have 2 dimensions, not {table:?}"
        ));
    };
    same("embedding y", y, &[ids, &[features]].concat())?;
    Ok([entries as u32, features as u32])
}
