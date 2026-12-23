//! What transformers need on top of the other layers.

use super::*;

/// What [`Nn::attention_softmax`] leaves out.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mask {
    /// Every token sees every other.
    None,
    /// Tokens see only themselves and earlier ones, as in language models. The
    /// last two dimensions must be equal.
    Causal,
}

/// # Transformers
///
/// These work for every element type. For matrix products, use
/// [`Blas`](crate::blas::Blas) with the `rocblas` feature. `examples/transformer.rs`
/// is a complete language model.
impl Nn<'_> {
    /// Adds `x` to `y`, for example for residual connections or to accumulate
    /// gradients.
    pub fn add<T: Element>(&mut self, x: TensorRef<'_, T>, y: TensorMut<'_, T>) -> Result<()> {
        same("add y", y.shape(), x.shape())?;
        self.uses(&[x.memory, y.memory])?;
        let kernel = self.kernels::<T>()?.add;
        let count = x.shape.count();
        // SAFETY: the arguments match the kernel in `nn.hip`, which stays within
        // `count` elements of each tensor.
        unsafe {
            self.stream.launch(
                &kernel,
                elementwise::<T>(count),
                (y.ptr as u64, x.ptr as u64, count as u32),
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
        let [queries, keys] = attention_sizes(x.shape())?;
        if mask == Mask::Causal && queries != keys {
            return invalid(format!(
                "attention_softmax: a causal mask needs as many queries as keys, not {queries} and {keys}"
            ));
        }
        same("attention_softmax y", y.shape(), x.shape())?;
        self.uses(&[x.memory, y.memory])?;
        let kernel = self.kernels::<T>()?.attention_softmax;
        let causal = u32::from(mask == Mask::Causal);
        // SAFETY: the arguments match the kernel in `nn.hip`. Each block stays
        // within its row of `keys` elements.
        unsafe {
            self.stream.launch(
                &kernel,
                rows(x.shape.count(), keys),
                (y.ptr as u64, x.ptr as u64, keys as u32, causal),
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
        let [_, keys] = attention_sizes(y.shape())?;
        same("attention_softmax_backward dy", dy.shape(), y.shape())?;
        same("attention_softmax_backward dx", dx.shape(), y.shape())?;
        self.uses(&[dy.memory, y.memory, dx.memory])?;
        let kernel = self.kernels::<T>()?.attention_softmax_backward;
        // SAFETY: as in `attention_softmax`.
        unsafe {
            self.stream.launch(
                &kernel,
                rows(y.shape.count(), keys),
                (dx.ptr as u64, dy.ptr as u64, y.ptr as u64, keys as u32),
            )
        }
    }
}

/// One block per row. The kernels need a power of two.
fn rows(count: usize, len: usize) -> Grid {
    let threads = len.next_power_of_two().min(256);
    Grid::new((count / len) as u32, threads as u32)
}

fn attention_sizes(shape: &[usize]) -> Result<[usize; 2]> {
    match shape {
        &[.., queries, keys] => Ok([queries, keys]),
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
