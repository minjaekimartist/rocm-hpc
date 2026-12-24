//! Dense linear algebra through rocBLAS.
//!
//! Matrices can hold `f32`, `f64`, or the half-precision types [`f16`](struct@f16) and
//! [`bf16`]. Operations on vectors and with triangular matrices work in `f32` and `f64`.
//! All of them also take [`Complex`] numbers of `f32` or `f64`, the same ones as the `fft`
//! module.

use crate::{
    Buffer, Stream,
    buffer::Memory,
    error::{Error, Result, check_blas},
    sys::rocblas as rb,
};
use bytemuck::Pod;
pub use half::{bf16, f16};
pub use num_complex::Complex;
use std::{
    collections::HashMap,
    fmt::Display,
    fs, io,
    marker::PhantomData,
    path::Path,
    ptr::null_mut,
    time::{Duration, Instant},
};

pub(crate) mod functions;
mod pieces;
mod vector;
#[cfg(feature = "rocsolver")]
pub(crate) use vector::substitute;
pub use vector::{Float, Side, Triangle, VecMut, VecRef};

/// A read-only matrix stored **column by column** in a [`Buffer`].
#[derive(Debug, Clone, Copy)]
pub struct MatRef<'a, T> {
    pub(crate) ptr: *const T,
    pub(crate) memory: &'a Memory,
    /// Size as stored, before `transposed` is applied.
    rows: usize,
    cols: usize,
    pub(crate) ld: usize,
    pub(crate) transposed: bool,
    /// Only for complex numbers.
    conjugated: bool,
    _buffer: PhantomData<&'a Buffer<T>>,
}

/// A writable matrix stored **column by column** in a [`Buffer`].
#[derive(Debug)]
pub struct MatMut<'a, T> {
    pub(crate) ptr: *mut T,
    pub(crate) memory: &'a Memory,
    pub(crate) rows: usize,
    pub(crate) cols: usize,
    pub(crate) ld: usize,
    _buffer: PhantomData<&'a mut Buffer<T>>,
}

impl<'a, T> MatRef<'a, T> {
    /// Views the first `rows * cols` elements as a matrix.
    pub fn new(buffer: &'a Buffer<T>, rows: usize, cols: usize) -> Result<Self> {
        Self::with_layout(buffer, 0, rows, cols, rows.max(1))
    }

    /// Views part of a larger matrix. The first element is at `offset`, and
    /// consecutive columns start `ld` elements apart.
    pub fn with_layout(
        buffer: &'a Buffer<T>,
        offset: usize,
        rows: usize,
        cols: usize,
        ld: usize,
    ) -> Result<Self> {
        check_layout(buffer.len(), offset, rows, cols, ld)?;
        Ok(MatRef {
            // Not dereferenced here; `check_layout` keeps it in bounds.
            ptr: buffer.raw().wrapping_add(offset),
            memory: buffer.memory(),
            rows,
            cols,
            ld,
            transposed: false,
            conjugated: false,
            _buffer: PhantomData,
        })
    }

    /// The transpose. Moves no data.
    pub fn t(mut self) -> Self {
        self.transposed = !self.transposed;
        self
    }

    /// (rows, columns), with any transpose applied.
    pub fn shape(&self) -> (usize, usize) {
        if self.transposed {
            (self.cols, self.rows)
        } else {
            (self.rows, self.cols)
        }
    }

    /// Uses this one matrix for all `count` products of a batch.
    pub fn repeat(self, count: usize) -> BatchRef<'a, T> {
        BatchRef {
            first: self,
            stride: 0,
            count,
        }
    }

    /// The conjugate transpose, which for real numbers is the same as [`t`](Self::t).
    /// Moves no data.
    ///
    /// Together with `t`, only the conjugation is left. rocBLAS cannot do that, so it is
    /// an error when the matrix is used.
    pub fn h(mut self) -> Self
    where
        T: Scalar,
    {
        self.conjugated ^= T::COMPLEX;
        self.t()
    }

    pub(crate) fn op(&self) -> Result<rb::rocblas_operation> {
        match (self.transposed, self.conjugated) {
            (false, false) => Ok(rb::rocblas_operation::rocblas_operation_none),
            (true, false) => Ok(rb::rocblas_operation::rocblas_operation_transpose),
            (true, true) => Ok(rb::rocblas_operation::rocblas_operation_conjugate_transpose),
            (false, true) => Err(Error::OnlyConjugated),
        }
    }
}

impl<'a, T> MatMut<'a, T> {
    /// The same matrix, borrowed for a shorter time.
    #[cfg(feature = "rocsolver")]
    pub(crate) fn reborrow(&mut self) -> MatMut<'_, T> {
        MatMut {
            ptr: self.ptr,
            memory: self.memory,
            rows: self.rows,
            cols: self.cols,
            ld: self.ld,
            _buffer: PhantomData,
        }
    }

    /// The same matrix, only for reading.
    #[cfg(feature = "rocsolver")]
    pub(crate) fn view(&self) -> MatRef<'_, T> {
        MatRef {
            ptr: self.ptr,
            memory: self.memory,
            rows: self.rows,
            cols: self.cols,
            ld: self.ld,
            transposed: false,
            conjugated: false,
            _buffer: PhantomData,
        }
    }

    /// Views the first `rows * cols` elements as a matrix.
    pub fn new(buffer: &'a mut Buffer<T>, rows: usize, cols: usize) -> Result<Self> {
        Self::with_layout(buffer, 0, rows, cols, rows.max(1))
    }

    /// Views part of a larger matrix. See [`MatRef::with_layout`].
    pub fn with_layout(
        buffer: &'a mut Buffer<T>,
        offset: usize,
        rows: usize,
        cols: usize,
        ld: usize,
    ) -> Result<Self> {
        check_layout(buffer.len(), offset, rows, cols, ld)?;
        Ok(MatMut {
            ptr: buffer.raw().wrapping_add(offset),
            memory: buffer.memory(),
            rows,
            cols,
            ld,
            _buffer: PhantomData,
        })
    }

    /// (rows, columns).
    pub fn shape(&self) -> (usize, usize) {
        (self.rows, self.cols)
    }
}

/// Read-only matrices of the same size, evenly spaced in one [`Buffer`].
#[derive(Debug, Clone, Copy)]
pub struct BatchRef<'a, T> {
    first: MatRef<'a, T>,
    stride: usize,
    count: usize,
}

/// Writable matrices of the same size, evenly spaced in one [`Buffer`].
#[derive(Debug)]
pub struct BatchMut<'a, T> {
    pub(crate) first: MatMut<'a, T>,
    pub(crate) stride: usize,
    pub(crate) count: usize,
}

impl<'a, T> BatchRef<'a, T> {
    /// Views `count` matrices stored directly after one another.
    pub fn new(buffer: &'a Buffer<T>, rows: usize, cols: usize, count: usize) -> Result<Self> {
        let stride = rows.checked_mul(cols).ok_or(Error::SizeOverflow)?;
        Self::with_layout(buffer, 0, rows, cols, rows.max(1), stride, count)
    }

    /// Like [`MatRef::with_layout`], with consecutive matrices starting
    /// `stride` elements apart. They may overlap.
    pub fn with_layout(
        buffer: &'a Buffer<T>,
        offset: usize,
        rows: usize,
        cols: usize,
        ld: usize,
        stride: usize,
        count: usize,
    ) -> Result<Self> {
        let first = MatRef::with_layout(buffer, offset, rows, cols, ld)?;
        check_batch(buffer.len(), offset, extent(rows, cols, ld), stride, count)?;
        Ok(BatchRef {
            first,
            stride,
            count,
        })
    }

    /// Transposes every matrix. Moves no data.
    pub fn t(mut self) -> Self {
        self.first = self.first.t();
        self
    }

    /// The conjugate transpose of every matrix. See [`MatRef::h`].
    pub fn h(mut self) -> Self
    where
        T: Scalar,
    {
        self.first = self.first.h();
        self
    }

    /// (rows, columns) of each matrix, with any transpose applied.
    pub fn shape(&self) -> (usize, usize) {
        self.first.shape()
    }

    /// Number of matrices.
    pub fn count(&self) -> usize {
        self.count
    }
}

impl<'a, T> BatchMut<'a, T> {
    /// Views `count` matrices stored directly after one another.
    pub fn new(buffer: &'a mut Buffer<T>, rows: usize, cols: usize, count: usize) -> Result<Self> {
        let stride = rows.checked_mul(cols).ok_or(Error::SizeOverflow)?;
        Self::with_layout(buffer, 0, rows, cols, rows.max(1), stride, count)
    }

    /// Like [`BatchRef::with_layout`], but the matrices must not overlap.
    pub fn with_layout(
        buffer: &'a mut Buffer<T>,
        offset: usize,
        rows: usize,
        cols: usize,
        ld: usize,
        stride: usize,
        count: usize,
    ) -> Result<Self> {
        let len = buffer.len();
        let first = MatMut::with_layout(buffer, offset, rows, cols, ld)?;
        let extent = extent(rows, cols, ld);
        check_batch(len, offset, extent, stride, count)?;
        if count > 1 && extent.is_some_and(|e| stride < e) {
            return Err(Error::InvalidBatch {
                count,
                stride,
                offset,
                len,
            });
        }
        Ok(BatchMut {
            first,
            stride,
            count,
        })
    }

    /// (rows, columns) of each matrix.
    pub fn shape(&self) -> (usize, usize) {
        self.first.shape()
    }

    /// Number of matrices.
    pub fn count(&self) -> usize {
        self.count
    }
}

/// Elements from the first to the last one used, or `None` on overflow.
fn extent(rows: usize, cols: usize, ld: usize) -> Option<usize> {
    if rows == 0 || cols == 0 {
        return Some(0);
    }
    (cols - 1).checked_mul(ld)?.checked_add(rows)
}

/// rocBLAS takes sizes as i64.
fn fits_i64(sizes: &[usize]) -> bool {
    sizes.iter().all(|&n| i64::try_from(n).is_ok())
}

fn check_layout(len: usize, offset: usize, rows: usize, cols: usize, ld: usize) -> Result<()> {
    let end = extent(rows, cols, ld).and_then(|n| n.checked_add(offset));
    if ld >= rows.max(1) && fits_i64(&[rows, cols, ld]) && end.is_some_and(|end| end <= len) {
        Ok(())
    } else {
        Err(Error::InvalidMatrix {
            rows,
            cols,
            ld,
            offset,
            len,
        })
    }
}

fn check_batch(
    len: usize,
    offset: usize,
    extent: Option<usize>,
    stride: usize,
    count: usize,
) -> Result<()> {
    let end = match extent {
        Some(0) => Some(offset),
        _ => count
            .saturating_sub(1)
            .checked_mul(stride)
            .zip(extent)
            .and_then(|(start, n)| start.checked_add(n)?.checked_add(offset)),
    };
    if fits_i64(&[stride, count]) && end.is_some_and(|end| end <= len) {
        Ok(())
    } else {
        Err(Error::InvalidBatch {
            count,
            stride,
            offset,
            len,
        })
    }
}

/// Runs rocBLAS routines on one stream.
///
/// It owns GPU workspace, so create one per stream and keep it.
#[derive(Debug)]
pub struct Blas<'s> {
    raw: rb::rocblas_handle,
    stream: &'s Stream,
    /// The kernels that [`tune`](Self::tune) found.
    tuned: HashMap<Product, i32>,
    /// All results of `tune`, including those from a file, and those where nothing
    /// was faster than rocBLAS's choice, which is kernel 0.
    known: HashMap<Product, (i32, Tuned)>,
    /// For products in pieces.
    space: pieces::Workspace,
    /// Kernels of [`solver`](crate::solver), by the type of elements.
    #[cfg(feature = "rocsolver")]
    pub(crate) lu: Vec<(u32, crate::solver::LuKernels)>,
    #[cfg(feature = "rocsolver")]
    pub(crate) general: Vec<(u32, crate::solver::GeneralKernels)>,
}

/// Everything that rocBLAS chooses a kernel by.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct Product {
    ty: u32,
    /// 0 as it is, 1 transposed, 2 also conjugated.
    ops: [u8; 2],
    /// `m`, `n`, `k`, and the distance between columns of each matrix.
    sizes: [i64; 6],
    factors: [[u8; 16]; 2],
}

impl Product {
    fn new<T: Scalar>(g: &sealed::Gemm<T>) -> Self {
        let op = |op| match op {
            rb::rocblas_operation::rocblas_operation_none => 0,
            rb::rocblas_operation::rocblas_operation_transpose => 1,
            _ => 2,
        };
        let bytes = |factor: T::Factor| {
            let mut all = [0; 16];
            all[..size_of::<T::Factor>()].copy_from_slice(bytemuck::bytes_of(&factor));
            all
        };
        Product {
            ty: T::DATA.0,
            ops: [op(g.a.op), op(g.b.op)],
            sizes: [g.m, g.n, g.k, g.a.ld, g.b.ld, g.ldc],
            factors: [bytes(g.alpha), bytes(g.beta)],
        }
    }
}

/// The first line of files with results. Has the version of the format.
const TUNING: &str = "hpc tuning 1";

impl Product {
    fn to_text(&self) -> String {
        let [a, b] = self.ops;
        let sizes = self.sizes.map(|n| n.to_string()).join(" ");
        let [alpha, beta] = self.factors.map(u128::from_le_bytes);
        format!("{} {a} {b} {sizes} {alpha} {beta}", self.ty)
    }
}

/// The opposite of what `save_tuning` does for each result.
fn parse_result(line: &str) -> Option<(Product, (i32, Tuned))> {
    let mut words = line.split(' ');
    // As `u128`, or `i128` for those that can be negative.
    let mut number = || {
        let word = words.next()?;
        word.parse::<i128>()
            .ok()
            .or_else(|| Some(word.parse::<u128>().ok()? as i128))
    };
    let op = |n| u8::try_from(n).ok().filter(|&op| op <= 2);
    let ty = number()?.try_into().ok()?;
    let ops = [op(number()?)?, op(number()?)?];
    let mut sizes = [0; 6];
    for size in &mut sizes {
        *size = number()?.try_into().ok()?;
    }
    let mut factor = || Some(number()?.to_le_bytes());
    let factors = [factor()?, factor()?];
    let kernel = number()?.try_into().ok()?;
    let mut time = || Some(Duration::from_nanos(number()?.try_into().ok()?));
    let (before, after) = (time()?, time()?);
    let product = Product {
        ty,
        ops,
        sizes,
        factors,
    };
    let result = (product, (kernel, Tuned { before, after }));
    words.next().is_none().then_some(result)
}

fn tuning_error(path: &Path, e: impl Display) -> Error {
    Error::Tuning(format!("{}: {e}", path.display()))
}

/// What [`Blas::tune`] achieved: how long the product takes on the GPU.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Tuned {
    /// With the kernel that rocBLAS chooses.
    pub before: Duration,
    /// With the one that is used from now on. The same as `before` if none was
    /// clearly faster.
    pub after: Duration,
}

// SAFETY: a handle may move between threads, but not be used by two at once,
// so there is no `Sync` and every routine takes `&mut self`.
unsafe impl Send for Blas<'_> {}

impl<'s> Blas<'s> {
    pub fn new(stream: &'s Stream) -> Result<Self> {
        stream.device().with_current(|| {
            let mut raw = null_mut();
            // SAFETY: `raw` is a valid destination, and the stream belongs to
            // the current device and outlives the handle.
            unsafe {
                check_blas("rocblas_create_handle", rb::rocblas_create_handle(&mut raw))?;
                let blas = Blas {
                    raw,
                    stream,
                    tuned: HashMap::new(),
                    known: HashMap::new(),
                    space: pieces::Workspace::default(),
                    #[cfg(feature = "rocsolver")]
                    lu: Vec::new(),
                    #[cfg(feature = "rocsolver")]
                    general: Vec::new(),
                };
                check_blas(
                    "rocblas_set_stream",
                    rb::rocblas_set_stream(raw, stream.as_raw()),
                )?;
                // Our scalars are host references.
                check_blas(
                    "rocblas_set_pointer_mode",
                    rb::rocblas_set_pointer_mode(
                        raw,
                        rb::rocblas_pointer_mode::rocblas_pointer_mode_host,
                    ),
                )?;
                Ok(blas)
            }
        })
    }

    pub fn stream(&self) -> &'s Stream {
        self.stream
    }

    /// Queues the matrix product `c = alpha * a * b + beta * c` and returns
    /// without waiting for it.
    ///
    /// Use [`MatRef::t`] or [`MatRef::h`] to transpose an input. If `beta` is zero, the old
    /// contents of `c` are ignored, even if they are NaN.
    ///
    /// For [`f16`](struct@f16) and [`bf16`], sums are accumulated in `f32` and rounded once at
    /// the end, and `alpha` and `beta` are `f32`.
    ///
    /// The first call in a process also loads rocBLAS's kernels, which is slow.
    ///
    /// rocBLAS is very slow for products like inner products of long vectors, where both
    /// inputs are long and the result is small. In all types except the half-precision ones,
    /// these are computed in pieces, which takes some memory, and waits when that has to grow.
    ///
    /// ```no_run
    /// # use hpc::{*, blas::*};
    /// # fn main() -> Result<()> {
    /// # let stream = Stream::new(Device::first_discrete()?)?;
    /// let mut blas = Blas::new(&stream)?;
    /// // Column by column: [1 3; 2 4] * [5 7; 6 8]
    /// let a = Buffer::from_slice(&stream, &[1.0f32, 2.0, 3.0, 4.0])?;
    /// let b = Buffer::from_slice(&stream, &[5.0f32, 6.0, 7.0, 8.0])?;
    /// let mut c = Buffer::zeroed(&stream, 4)?;
    /// blas.gemm(
    ///     1.0,
    ///     MatRef::new(&a, 2, 2)?,
    ///     MatRef::new(&b, 2, 2)?,
    ///     0.0,
    ///     MatMut::new(&mut c, 2, 2)?,
    /// )?;
    /// assert_eq!(stream.read(&c)?, [23.0, 34.0, 31.0, 46.0]);
    /// # Ok(())
    /// # }
    /// ```
    pub fn gemm<T: Scalar>(
        &mut self,
        alpha: T::Factor,
        a: MatRef<'_, T>,
        b: MatRef<'_, T>,
        beta: T::Factor,
        c: MatMut<'_, T>,
    ) -> Result<()> {
        self.run(alpha, a.repeat(1), b.repeat(1), beta, &c, 0, 1)
    }

    /// Queues `c[i] = alpha * a[i] * b[i] + beta * c[i]` for a whole batch.
    ///
    /// For many small matrices this is much faster than calling
    /// [`gemm`](Self::gemm) in a loop. To use the same matrix in every product,
    /// such as shared weights, pass [`MatRef::repeat`].
    ///
    /// ```no_run
    /// # use hpc::{*, blas::*};
    /// # fn f(blas: &mut Blas, x: &Buffer<bf16>, w: &Buffer<bf16>, y: &mut Buffer<bf16>) -> Result<()> {
    /// // 32 inputs of 128 x 64, all multiplied by the same 64 x 256 weights.
    /// blas.gemm_batched(
    ///     1.0,
    ///     BatchRef::new(x, 128, 64, 32)?,
    ///     MatRef::new(w, 64, 256)?.repeat(32),
    ///     0.0,
    ///     BatchMut::new(y, 128, 256, 32)?,
    /// )
    /// # }
    /// ```
    pub fn gemm_batched<T: Scalar>(
        &mut self,
        alpha: T::Factor,
        a: BatchRef<'_, T>,
        b: BatchRef<'_, T>,
        beta: T::Factor,
        c: BatchMut<'_, T>,
    ) -> Result<()> {
        if a.count != b.count || a.count != c.count {
            return Err(Error::BatchMismatch {
                a: a.count,
                b: b.count,
                c: c.count,
            });
        }
        self.run(alpha, a, b, beta, &c.first, c.stride, c.count)
    }

    /// Finds the fastest kernel for a product, which [`gemm`](Self::gemm) then uses
    /// for it.
    ///
    /// rocBLAS has hundreds of kernels and guesses which one is best. For some sizes,
    /// another is several times as fast. This tries all of them, which can take
    /// seconds, so it is for products that you compute thousands of times.
    ///
    /// Takes the same arguments as [`gemm`](Self::gemm), but leaves **meaningless
    /// values in `c`**. Applies to products with the same element type, sizes, layouts,
    /// transposes, `alpha` and `beta`, for as long as this `Blas` exists. The buffers
    /// can be others. Results can differ in the last digit, because kernels add
    /// numbers in different orders.
    ///
    /// Nothing else should use the GPU meanwhile, or the times are wrong. This uses a
    /// beta feature of rocBLAS.
    ///
    /// To not repeat this in every run, use [`save_tuning`](Self::save_tuning) and
    /// [`load_tuning`](Self::load_tuning). Products with a result are not tried again.
    pub fn tune<T: Scalar>(
        &mut self,
        alpha: T::Factor,
        a: MatRef<'_, T>,
        b: MatRef<'_, T>,
        beta: T::Factor,
        c: MatMut<'_, T>,
    ) -> Result<Tuned> {
        let g = self.prepare(alpha, a.repeat(1), b.repeat(1), beta, &c, 0, 1)?;
        if g.m == 0 || g.n == 0 || g.k == 0 {
            let none = Duration::ZERO;
            return Ok(Tuned {
                before: none,
                after: none,
            });
        }
        let stream = self.stream;
        let product = Product::new(&g);
        let plan = self.plan(&g)?;
        let known = self.known.get(&product).copied();
        let (before, best) = stream.device().with_current(|| {
            // SAFETY: as in `run`.
            let list = |list, count: &mut i32| unsafe {
                let code = sealed::kernels(&g, list, count);
                check_blas("rocblas_gemm_ex_get_solutions", code)
            };
            let mut count = 0;
            list(null_mut(), &mut count)?;
            let mut kernels = vec![0; count as usize];
            list(kernels.as_mut_ptr(), &mut count)?;
            kernels.truncate(count as usize);
            // A file could name one that cannot compute this.
            if let Some((kernel, t)) = known
                && (kernel == 0 || kernels.contains(&kernel))
            {
                return Ok((t.before, (t.after, Some(kernel).filter(|&k| k != 0))));
            }
            // Time for each of several runs in a row. `None` if a kernel does not work.
            let time = |kernel: Option<i32>, runs: u32| -> Result<Option<Duration>> {
                stream.synchronize()?;
                let start = Instant::now();
                for _ in 0..runs {
                    // SAFETY: as in `run`.
                    if unsafe { compute(&g, kernel, plan) }.is_err() {
                        return Ok(None);
                    }
                }
                stream.synchronize()?;
                Ok(Some(start.elapsed() / runs))
            };
            // The GPU needs a moment to reach its full speed.
            time(None, 50)?;
            let mut rough = Vec::new();
            for &kernel in &kernels {
                time(Some(kernel), 1)?; // loads it
                if let Some(t) = time(Some(kernel), 2)? {
                    rough.push((t, kernel));
                }
            }
            rough.sort();
            // The best ones again, more precisely.
            let precise = |kernel| -> Result<Duration> {
                let mut best = Duration::MAX;
                for _ in 0..3 {
                    best = best.min(time(kernel, 20)?.unwrap_or(Duration::MAX));
                }
                Ok(best)
            };
            let before = precise(None)?;
            let mut best = (before, None);
            for &(_, kernel) in rough.iter().take(12) {
                best = best.min((precise(Some(kernel))?, Some(kernel)));
            }
            Ok::<_, Error>((before, best))
        })?;
        // Smaller differences may be chance.
        let (kernel, after) = match best {
            (after, Some(kernel)) if after < before.mul_f64(0.95) => {
                self.tuned.insert(product.clone(), kernel);
                (kernel, after)
            }
            _ => {
                self.tuned.remove(&product);
                (0, before)
            }
        };
        let result = Tuned { before, after };
        self.known.insert(product, (kernel, result));
        Ok(result)
    }

    /// Writes all results of [`tune`](Self::tune) to a file, including those that were
    /// [loaded](Self::load_tuning). Replaces the file if there is one.
    pub fn save_tuning(&self, path: impl AsRef<Path>) -> Result<()> {
        let path = path.as_ref();
        let mut lines: Vec<String> = self
            .known
            .iter()
            .map(|(product, (kernel, t))| {
                let times = [t.before, t.after].map(|t| t.as_nanos());
                format!("{} {kernel} {} {}\n", product.to_text(), times[0], times[1])
            })
            .collect();
        lines.sort(); // the same file for the same results
        let text = self.tuning_header()? + &lines.concat();
        // Under another name first, so that nobody reads half of it.
        let mut partial = path.as_os_str().to_owned();
        partial.push(format!(".{}.partial", std::process::id()));
        fs::write(&partial, text)
            .and_then(|()| fs::rename(&partial, path))
            .map_err(|e| {
                let _ = fs::remove_file(&partial);
                tuning_error(path, e)
            })
    }

    /// Reads results that [`save_tuning`](Self::save_tuning) wrote. Then,
    /// [`tune`](Self::tune) takes almost no time for products that are in the file. It
    /// still has to be called for each.
    ///
    /// Returns `false` if there is no file, or if it is for another version of rocBLAS
    /// or another type of GPU, where the results do not apply.
    pub fn load_tuning(&mut self, path: impl AsRef<Path>) -> Result<bool> {
        let path = path.as_ref();
        let text = match fs::read_to_string(path) {
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(false),
            text => text.map_err(|e| tuning_error(path, e))?,
        };
        if !text.starts_with(TUNING) {
            return Err(tuning_error(path, "not a file of `save_tuning`"));
        }
        let Some(lines) = text.strip_prefix(&self.tuning_header()?) else {
            return Ok(false);
        };
        let results = lines.lines().map(|line| {
            let result = parse_result(line);
            result.ok_or_else(|| tuning_error(path, format!("cannot read `{line}`")))
        });
        // All or nothing.
        let results = results.collect::<Result<Vec<_>>>()?;
        self.known.extend(results);
        Ok(true)
    }

    /// What the numbers of the kernels depend on.
    fn tuning_header(&self) -> Result<String> {
        let mut size = 0;
        // SAFETY: a valid destination.
        check_blas("rocblas_get_version_string_size", unsafe {
            rb::rocblas_get_version_string_size(&mut size)
        })?;
        let mut version = vec![0u8; size];
        // SAFETY: has room for `size` characters.
        check_blas("rocblas_get_version_string", unsafe {
            rb::rocblas_get_version_string(version.as_mut_ptr().cast(), size)
        })?;
        let version = String::from_utf8_lossy(&version);
        let version = version.trim_end_matches('\0');
        let info = self.stream.device().info()?;
        Ok(format!(
            "{TUNING}\nrocBLAS {version}\n{}, {}\n",
            info.name, info.arch
        ))
    }

    #[allow(clippy::too_many_arguments)]
    fn run<T: Scalar>(
        &mut self,
        alpha: T::Factor,
        a: BatchRef<'_, T>,
        b: BatchRef<'_, T>,
        beta: T::Factor,
        c: &MatMut<'_, T>,
        stride_c: usize,
        count: usize,
    ) -> Result<()> {
        let g = self.prepare(alpha, a, b, beta, c, stride_c, count)?;
        let tuned = match count {
            1 if !self.tuned.is_empty() => self.tuned.get(&Product::new(&g)).copied(),
            _ => None,
        };
        let plan = match tuned {
            Some(_) => None,
            None => self.plan(&g)?,
        };
        self.stream.device().with_current(|| {
            // SAFETY: all matrices are in bounds and on this device, the shapes
            // agree, outputs do not overlap each other, and `c` is borrowed
            // mutably so it overlaps no input. Host scalars are read before the
            // call returns, and dropping the buffers early is fine.
            unsafe { compute(&g, tuned, plan) }
        })
    }

    /// Checks the shapes, and waits for other streams that use the matrices.
    ///
    /// Takes `c` by reference only to share code. The caller owns it mutably.
    #[allow(clippy::too_many_arguments)]
    fn prepare<T: Scalar>(
        &mut self,
        alpha: T::Factor,
        a: BatchRef<'_, T>,
        b: BatchRef<'_, T>,
        beta: T::Factor,
        c: &MatMut<'_, T>,
        stride_c: usize,
        count: usize,
    ) -> Result<sealed::Gemm<T>> {
        let ((m, k), (kb, n)) = (a.shape(), b.shape());
        if k != kb || c.shape() != (m, n) {
            return Err(Error::ShapeMismatch {
                a: a.shape(),
                b: b.shape(),
                c: c.shape(),
            });
        }
        for memory in [a.first.memory, b.first.memory, c.memory] {
            memory.use_on(self.stream)?;
        }
        // The casts are lossless: `check_layout` and `check_batch` made sure.
        let input = |x: BatchRef<'_, T>| {
            Ok::<_, Error>(sealed::Input {
                op: x.first.op()?,
                ptr: x.first.ptr,
                ld: x.first.ld as i64,
                stride: x.stride as i64,
            })
        };
        Ok(sealed::Gemm {
            handle: self.raw,
            m: m as i64,
            n: n as i64,
            k: k as i64,
            alpha,
            a: input(a)?,
            b: input(b)?,
            beta,
            c: c.ptr,
            ldc: c.ld as i64,
            stride_c: stride_c as i64,
            count: count as i64,
        })
    }

    /// The rocBLAS handle, for use with [`sys::rocblas`](crate::sys::rocblas).
    /// Do not destroy it, and restore any setting you change.
    pub fn as_raw(&mut self) -> rb::rocblas_handle {
        self.raw
    }
}

/// Queues a product with this kernel, or with what is best without one.
///
/// # Safety
/// As for the rocBLAS function, and as for `pieces::compute`.
unsafe fn compute<T: Scalar>(
    g: &sealed::Gemm<T>,
    kernel: Option<i32>,
    plan: Option<pieces::Plan<T>>,
) -> Result<()> {
    // SAFETY: guaranteed by the caller.
    unsafe {
        match kernel {
            Some(kernel) => check_blas("rocblas_gemm", sealed::gemm_with(g, kernel)),
            None => pieces::compute(g, plan),
        }
    }
}

impl Drop for Blas<'_> {
    fn drop(&mut self) {
        // Queued routines may still use the handle's workspace.
        let _ = self.stream.synchronize();
        let _ = self.stream.device().with_current(|| {
            // SAFETY: created by rocblas_create_handle and destroyed once.
            check_blas("rocblas_destroy_handle", unsafe {
                rb::rocblas_destroy_handle(self.raw)
            })
        });
    }
}

/// Matrix element types: `f32`, `f64`, [`f16`](struct@f16), [`bf16`], and [`Complex`]
/// numbers of `f32` or `f64`.
pub trait Scalar: Pod + sealed::Sealed {
    /// Type of the scalars `alpha` and `beta`.
    type Factor: Pod;
}
impl Scalar for f32 {
    type Factor = f32;
}
impl Scalar for f64 {
    type Factor = f64;
}
impl Scalar for Complex<f32> {
    type Factor = Self;
}
impl Scalar for Complex<f64> {
    type Factor = Self;
}
impl Scalar for f16 {
    type Factor = f32;
}
impl Scalar for bf16 {
    type Factor = f32;
}

pub(crate) mod sealed {
    use super::{Complex, Scalar, bf16, f16, rb};

    pub struct Input<T> {
        pub op: rb::rocblas_operation,
        pub ptr: *const T,
        pub ld: i64,
        pub stride: i64,
    }

    pub struct Gemm<T: Scalar> {
        pub handle: rb::rocblas_handle,
        pub m: i64,
        pub n: i64,
        pub k: i64,
        pub alpha: T::Factor,
        pub a: Input<T>,
        pub b: Input<T>,
        pub beta: T::Factor,
        pub c: *mut T,
        pub ldc: i64,
        pub stride_c: i64,
        pub count: i64,
    }

    pub trait Sealed: Sized {
        const DATA: rb::rocblas_datatype;
        /// Of sums and of the scalars.
        const COMPUTE: rb::rocblas_datatype;
        const COMPLEX: bool = false;
        /// Only for types whose results can be added up without losing accuracy.
        const ONE: Option<Self> = None;
        /// Computes with the kernel that rocBLAS chooses.
        ///
        /// # Safety
        /// As for the rocBLAS function.
        unsafe fn gemm(g: &Gemm<Self>) -> rb::rocblas_status
        where
            Self: Scalar;
        /// Queues `c = sum of parts + beta * c` for `count` results of a product. `ones` has as
        /// many ones. Only for types with `ONE`.
        ///
        /// # Safety
        /// As for the rocBLAS function.
        unsafe fn add_up(
            _g: &Gemm<Self>,
            _parts: *const Self,
            _ones: *const Self,
            _count: i64,
        ) -> rb::rocblas_status
        where
            Self: Scalar,
        {
            rb::rocblas_status::rocblas_status_not_implemented
        }
    }

    macro_rules! same_precision {
        ($t:ty, $dt:ident, $f:path, $gemv:path, $complex:literal, $one:expr) => {
            impl Sealed for $t {
                const DATA: rb::rocblas_datatype = rb::rocblas_datatype::$dt;
                const COMPUTE: rb::rocblas_datatype = Self::DATA;
                const COMPLEX: bool = $complex;
                const ONE: Option<Self> = Some($one);
                unsafe fn add_up(
                    g: &Gemm<Self>,
                    parts: *const Self,
                    ones: *const Self,
                    count: i64,
                ) -> rb::rocblas_status {
                    let one: Self = $one;
                    // For each column of the result, the columns with that number in all parts
                    // are a matrix, which is multiplied by the ones.
                    // SAFETY: guaranteed by the caller.
                    unsafe {
                        $gemv(
                            g.handle,
                            rb::rocblas_operation::rocblas_operation_none,
                            g.m,
                            count,
                            (&raw const one).cast(),
                            parts.cast(),
                            g.m * g.n,
                            g.m,
                            ones.cast(),
                            1,
                            0,
                            (&raw const g.beta).cast(),
                            g.c.cast(),
                            1,
                            g.ldc,
                            g.n,
                        )
                    }
                }
                unsafe fn gemm(g: &Gemm<Self>) -> rb::rocblas_status {
                    let (alpha, beta) = (&raw const g.alpha, &raw const g.beta);
                    // SAFETY: guaranteed by the caller. The complex types have the same
                    // layout as those of rocBLAS.
                    unsafe {
                        $f(
                            g.handle,
                            g.a.op,
                            g.b.op,
                            g.m,
                            g.n,
                            g.k,
                            alpha.cast(),
                            g.a.ptr.cast(),
                            g.a.ld,
                            g.a.stride,
                            g.b.ptr.cast(),
                            g.b.ld,
                            g.b.stride,
                            beta.cast(),
                            g.c.cast(),
                            g.ldc,
                            g.stride_c,
                            g.count,
                        )
                    }
                }
            }
        };
    }
    same_precision!(
        f32,
        rocblas_datatype_f32_r,
        rb::rocblas_sgemm_strided_batched_64,
        rb::rocblas_sgemv_strided_batched_64,
        false,
        1.0
    );
    same_precision!(
        f64,
        rocblas_datatype_f64_r,
        rb::rocblas_dgemm_strided_batched_64,
        rb::rocblas_dgemv_strided_batched_64,
        false,
        1.0
    );
    same_precision!(
        Complex<f32>,
        rocblas_datatype_f32_c,
        rb::rocblas_cgemm_strided_batched_64,
        rb::rocblas_cgemv_strided_batched_64,
        true,
        Complex::new(1.0, 0.0)
    );
    same_precision!(
        Complex<f64>,
        rocblas_datatype_f64_c,
        rb::rocblas_zgemm_strided_batched_64,
        rb::rocblas_zgemv_strided_batched_64,
        true,
        Complex::new(1.0, 0.0)
    );

    macro_rules! computed_in_f32 {
        ($t:ty, $dt:ident) => {
            impl Sealed for $t {
                const DATA: rb::rocblas_datatype = rb::rocblas_datatype::$dt;
                const COMPUTE: rb::rocblas_datatype = rb::rocblas_datatype::rocblas_datatype_f32_r;
                unsafe fn gemm(g: &Gemm<Self>) -> rb::rocblas_status {
                    let standard = rb::rocblas_gemm_algo::rocblas_gemm_algo_standard;
                    // SAFETY: guaranteed by the caller.
                    unsafe { any_type(g, standard, 0) }
                }
            }
        };
    }
    computed_in_f32!(f16, rocblas_datatype_f16_r);
    computed_in_f32!(bf16, rocblas_datatype_bf16_r);

    /// Computes with one of the [`kernels`].
    ///
    /// # Safety
    /// As for the rocBLAS function.
    pub unsafe fn gemm_with<T: Scalar>(g: &Gemm<T>, kernel: i32) -> rb::rocblas_status {
        let by_index = rb::rocblas_gemm_algo::rocblas_gemm_algo_solution_index;
        // SAFETY: guaranteed by the caller.
        unsafe { any_type(g, by_index, kernel) }
    }

    unsafe fn any_type<T: Scalar>(
        g: &Gemm<T>,
        algo: rb::rocblas_gemm_algo,
        kernel: i32,
    ) -> rb::rocblas_status {
        // SAFETY: guaranteed by the caller. The output `d` may be the same matrix as
        // `c`.
        unsafe {
            rb::rocblas_gemm_strided_batched_ex_64(
                g.handle,
                g.a.op,
                g.b.op,
                g.m,
                g.n,
                g.k,
                (&raw const g.alpha).cast(),
                g.a.ptr.cast(),
                T::DATA,
                g.a.ld,
                g.a.stride,
                g.b.ptr.cast(),
                T::DATA,
                g.b.ld,
                g.b.stride,
                (&raw const g.beta).cast(),
                g.c.cast(),
                T::DATA,
                g.ldc,
                g.stride_c,
                g.c.cast(),
                T::DATA,
                g.ldc,
                g.stride_c,
                g.count,
                T::COMPUTE,
                algo,
                kernel,
                rb::rocblas_gemm_flags::rocblas_gemm_flags_none.0,
            )
        }
    }

    /// Lists the kernels for one product, or only counts them if `list` is null.
    ///
    /// # Safety
    /// As for the rocBLAS function. `list` has room for `count` numbers.
    pub unsafe fn kernels<T: Scalar>(
        g: &Gemm<T>,
        list: *mut i32,
        count: &mut i32,
    ) -> rb::rocblas_status {
        let int = |n: i64| i32::try_from(n).ok();
        let sizes = [g.m, g.n, g.k, g.a.ld, g.b.ld, g.ldc].map(int);
        let [Some(m), Some(n), Some(k), Some(lda), Some(ldb), Some(ldc)] = sizes else {
            return rb::rocblas_status::rocblas_status_invalid_size;
        };
        // SAFETY: guaranteed by the caller.
        unsafe {
            rb::rocblas_gemm_ex_get_solutions(
                g.handle,
                g.a.op,
                g.b.op,
                m,
                n,
                k,
                (&raw const g.alpha).cast(),
                g.a.ptr.cast(),
                T::DATA,
                lda,
                g.b.ptr.cast(),
                T::DATA,
                ldb,
                (&raw const g.beta).cast(),
                g.c.cast_const().cast(),
                T::DATA,
                ldc,
                g.c.cast(),
                T::DATA,
                ldc,
                T::COMPUTE,
                rb::rocblas_gemm_algo::rocblas_gemm_algo_solution_index,
                rb::rocblas_gemm_flags::rocblas_gemm_flags_none.0,
                list,
                count,
            )
        }
    }
}
