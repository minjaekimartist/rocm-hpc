//! Dense linear algebra through rocBLAS.
//!
//! Matrices can hold `f32`, `f64`, or the half-precision types [`f16`](struct@f16) and
//! [`bf16`].

use crate::{
    Buffer, Stream,
    buffer::Memory,
    error::{Error, Result, check_blas},
    sys::rocblas as rb,
};
use bytemuck::Pod;
pub use half::{bf16, f16};
use std::{marker::PhantomData, ptr::null_mut};

/// A read-only matrix stored **column by column** in a [`Buffer`].
#[derive(Debug, Clone, Copy)]
pub struct MatRef<'a, T> {
    ptr: *const T,
    memory: &'a Memory,
    /// Size as stored, before `transposed` is applied.
    rows: usize,
    cols: usize,
    ld: usize,
    transposed: bool,
    _buffer: PhantomData<&'a Buffer<T>>,
}

/// A writable matrix stored **column by column** in a [`Buffer`].
#[derive(Debug)]
pub struct MatMut<'a, T> {
    ptr: *mut T,
    memory: &'a Memory,
    rows: usize,
    cols: usize,
    ld: usize,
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

    fn op(&self) -> rb::rocblas_operation {
        if self.transposed {
            rb::rocblas_operation::rocblas_operation_transpose
        } else {
            rb::rocblas_operation::rocblas_operation_none
        }
    }
}

impl<'a, T> MatMut<'a, T> {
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
    first: MatMut<'a, T>,
    stride: usize,
    count: usize,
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
                let blas = Blas { raw, stream };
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
    /// Use [`MatRef::t`] to transpose an input. If `beta` is zero, the old
    /// contents of `c` are ignored, even if they are NaN.
    ///
    /// For [`f16`](struct@f16) and [`bf16`], sums are accumulated in `f32` and rounded once at
    /// the end, and `alpha` and `beta` are `f32`.
    ///
    /// The first call in a process also loads rocBLAS's kernels, which is slow.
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

    /// Takes `c` by reference only to share code. The caller owns it mutably.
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
        let input = |x: BatchRef<'_, T>| sealed::Input {
            op: x.first.op(),
            ptr: x.first.ptr,
            ld: x.first.ld as i64,
            stride: x.stride as i64,
        };
        let args = sealed::Gemm {
            handle: self.raw,
            m: m as i64,
            n: n as i64,
            k: k as i64,
            alpha,
            a: input(a),
            b: input(b),
            beta,
            c: c.ptr,
            ldc: c.ld as i64,
            stride_c: stride_c as i64,
            count: count as i64,
        };
        self.stream.device().with_current(|| {
            // SAFETY: all matrices are in bounds and on this device, the shapes
            // agree, outputs do not overlap each other, and `c` is borrowed
            // mutably so it overlaps no input. Host scalars are read before the
            // call returns, and dropping the buffers early is fine.
            check_blas("rocblas_gemm", unsafe { T::gemm(&args) })
        })
    }

    /// The rocBLAS handle, for use with [`sys::rocblas`](crate::sys::rocblas).
    /// Do not destroy it, and restore any setting you change.
    pub fn as_raw(&mut self) -> rb::rocblas_handle {
        self.raw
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

/// Matrix element types: `f32`, `f64`, [`f16`](struct@f16) and [`bf16`].
pub trait Scalar: Pod + sealed::Sealed {
    /// Type of the scalars `alpha` and `beta`.
    type Factor: Copy;
}
impl Scalar for f32 {
    type Factor = f32;
}
impl Scalar for f64 {
    type Factor = f64;
}
impl Scalar for f16 {
    type Factor = f32;
}
impl Scalar for bf16 {
    type Factor = f32;
}

mod sealed {
    use super::{Scalar, bf16, f16, rb};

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
        /// # Safety
        /// As for the rocBLAS function.
        unsafe fn gemm(g: &Gemm<Self>) -> rb::rocblas_status
        where
            Self: Scalar;
    }

    macro_rules! same_precision {
        ($t:ty, $f:path) => {
            impl Sealed for $t {
                unsafe fn gemm(g: &Gemm<Self>) -> rb::rocblas_status {
                    // SAFETY: guaranteed by the caller.
                    unsafe {
                        $f(
                            g.handle, g.a.op, g.b.op, g.m, g.n, g.k, &g.alpha, g.a.ptr, g.a.ld,
                            g.a.stride, g.b.ptr, g.b.ld, g.b.stride, &g.beta, g.c, g.ldc,
                            g.stride_c, g.count,
                        )
                    }
                }
            }
        };
    }
    same_precision!(f32, rb::rocblas_sgemm_strided_batched_64);
    same_precision!(f64, rb::rocblas_dgemm_strided_batched_64);

    /// Stored as `$dt`, computed in f32.
    macro_rules! computed_in_f32 {
        ($t:ty, $dt:ident) => {
            impl Sealed for $t {
                unsafe fn gemm(g: &Gemm<Self>) -> rb::rocblas_status {
                    let dt = rb::rocblas_datatype::$dt;
                    // SAFETY: guaranteed by the caller. The output `d` may be
                    // the same matrix as `c`.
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
                            dt,
                            g.a.ld,
                            g.a.stride,
                            g.b.ptr.cast(),
                            dt,
                            g.b.ld,
                            g.b.stride,
                            (&raw const g.beta).cast(),
                            g.c.cast(),
                            dt,
                            g.ldc,
                            g.stride_c,
                            g.c.cast(),
                            dt,
                            g.ldc,
                            g.stride_c,
                            g.count,
                            rb::rocblas_datatype::rocblas_datatype_f32_r,
                            rb::rocblas_gemm_algo::rocblas_gemm_algo_standard,
                            0,
                            rb::rocblas_gemm_flags::rocblas_gemm_flags_none.0,
                        )
                    }
                }
            }
        };
    }
    computed_in_f32!(f16, rocblas_datatype_f16_r);
    computed_in_f32!(bf16, rocblas_datatype_bf16_r);
}
