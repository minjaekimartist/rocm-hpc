//! Operations on vectors, and with triangular matrices.

use super::*;

/// Element types of vectors, and of triangular systems: `f32`, `f64`, and [`Complex`]
/// numbers of them.
pub trait Float: Scalar<Factor = Self> + sealed::Vectors + std::ops::Neg<Output = Self> {
    /// Type of lengths: `f32` or `f64`.
    type Real: Float<Real = Self::Real>;
}
impl Float for f32 {
    type Real = f32;
}
impl Float for f64 {
    type Real = f64;
}
impl Float for Complex<f32> {
    type Real = f32;
}
impl Float for Complex<f64> {
    type Real = f64;
}

/// A read-only vector in a [`Buffer`]. A `&Buffer` is one with all its elements.
#[derive(Debug, Clone, Copy)]
pub struct VecRef<'a, T> {
    ptr: *const T,
    memory: &'a Memory,
    len: usize,
    step: usize,
    _buffer: PhantomData<&'a Buffer<T>>,
}

/// A writable vector in a [`Buffer`]. A `&mut Buffer` is one with all its elements.
#[derive(Debug)]
pub struct VecMut<'a, T> {
    ptr: *mut T,
    memory: &'a Memory,
    len: usize,
    step: usize,
    _buffer: PhantomData<&'a mut Buffer<T>>,
}

impl<'a, T> VecRef<'a, T> {
    /// Views `len` elements. The first is at `offset`, and each other one is `step`
    /// after the one before it.
    ///
    /// For a column of a matrix, `step` is 1. For a row, it is the distance between
    /// columns, which is the number of rows if there are no gaps.
    pub fn with_layout(
        buffer: &'a Buffer<T>,
        offset: usize,
        len: usize,
        step: usize,
    ) -> Result<Self> {
        // The same as a matrix with one row.
        check_layout(buffer.len(), offset, 1, len, step)?;
        Ok(VecRef {
            ptr: buffer.raw().wrapping_add(offset),
            memory: buffer.memory(),
            len,
            step,
            _buffer: PhantomData,
        })
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl<'a, T> VecMut<'a, T> {
    /// Views part of a buffer. See [`VecRef::with_layout`].
    pub fn with_layout(
        buffer: &'a mut Buffer<T>,
        offset: usize,
        len: usize,
        step: usize,
    ) -> Result<Self> {
        check_layout(buffer.len(), offset, 1, len, step)?;
        Ok(VecMut {
            ptr: buffer.raw().wrapping_add(offset),
            memory: buffer.memory(),
            len,
            step,
            _buffer: PhantomData,
        })
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl<'a, T> From<&'a Buffer<T>> for VecRef<'a, T> {
    fn from(buffer: &'a Buffer<T>) -> Self {
        VecRef {
            ptr: buffer.raw(),
            memory: buffer.memory(),
            len: buffer.len(),
            step: 1,
            _buffer: PhantomData,
        }
    }
}

impl<'a, T> From<&'a mut Buffer<T>> for VecMut<'a, T> {
    fn from(buffer: &'a mut Buffer<T>) -> Self {
        VecMut {
            ptr: buffer.raw(),
            memory: buffer.memory(),
            len: buffer.len(),
            step: 1,
            _buffer: PhantomData,
        }
    }
}

/// Which part of a matrix [`Blas::trsm`] uses. It does not read the other one.
///
/// This is about the matrix as it is stored, before any [`MatRef::t`] or [`MatRef::h`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Triangle {
    /// The diagonal and what is below it.
    Lower,
    /// The diagonal and what is above it.
    Upper,
    /// What is below the diagonal, which counts as all ones and is not read either.
    UnitLower,
    /// What is above the diagonal, which counts as all ones and is not read either.
    UnitUpper,
}

/// Where the unknown matrix `x` of [`Blas::trsm`] is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Side {
    /// `a * x = alpha * b`: each column of `b` is a system.
    Left,
    /// `x * a = alpha * b`: each row of `b` is a system.
    Right,
}

fn same_len(src: usize, dst: usize) -> Result<()> {
    if src == dst {
        return Ok(());
    }
    Err(Error::LengthMismatch { src, dst })
}

impl Blas<'_> {
    /// Calls rocBLAS once the memory may be used on our stream.
    fn call(
        &mut self,
        name: &'static str,
        memory: &[&Memory],
        run: impl FnOnce(rb::rocblas_handle) -> rb::rocblas_status,
    ) -> Result<()> {
        memory.iter().try_for_each(|m| m.use_on(self.stream))?;
        let handle = self.raw;
        let device = self.stream.device();
        device.with_current(|| check_blas(name, run(handle)))
    }

    /// Queues `y = alpha * x + y`.
    ///
    /// ```no_run
    /// # use hpc::{*, blas::*};
    /// # fn f(blas: &mut Blas, x: &Buffer<f64>, y: &mut Buffer<f64>) -> Result<()> {
    /// blas.axpy(-0.5, x, &mut *y)?;
    /// let length = blas.nrm2(&*y)?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn axpy<'a, T: Float>(
        &mut self,
        alpha: T,
        x: impl Into<VecRef<'a, T>>,
        y: impl Into<VecMut<'a, T>>,
    ) -> Result<()> {
        let (x, y) = (x.into(), y.into());
        same_len(x.len, y.len)?;
        let [n, dx, dy] = [x.len, x.step, y.step].map(|v| v as i64);
        // SAFETY: here and below, vectors and matrices are in bounds and on this device,
        // sizes agree, and outputs are borrowed mutably. Host scalars are read before
        // the call returns.
        self.call("rocblas_axpy", &[x.memory, y.memory], |h| unsafe {
            T::axpy(h, n, &alpha, x.ptr, dx, y.ptr, dy)
        })
    }

    /// Queues `x = alpha * x`.
    pub fn scal<'a, T: Float>(&mut self, alpha: T, x: impl Into<VecMut<'a, T>>) -> Result<()> {
        let x = x.into();
        let [n, dx] = [x.len, x.step].map(|v| v as i64);
        // SAFETY: see `axpy`.
        self.call("rocblas_scal", &[x.memory], |h| unsafe {
            T::scal(h, n, &alpha, x.ptr, dx)
        })
    }

    /// The dot product: the sum of `x[i] * y[i]`. **Waits for the GPU.**
    ///
    /// For complex numbers, see also [`dotc`](Self::dotc).
    pub fn dot<'a, T: Float>(
        &mut self,
        x: impl Into<VecRef<'a, T>>,
        y: impl Into<VecRef<'a, T>>,
    ) -> Result<T> {
        let (x, y) = (x.into(), y.into());
        same_len(x.len, y.len)?;
        let [n, dx, dy] = [x.len, x.step, y.step].map(|v| v as i64);
        let mut result = T::zeroed();
        // SAFETY: see `axpy`. With a result on the host, rocBLAS waits until it is there.
        self.call("rocblas_dot", &[x.memory, y.memory], |h| unsafe {
            T::dot(h, n, x.ptr, dx, y.ptr, dy, &mut result)
        })?;
        Ok(result)
    }

    /// The inner product of complex vectors: the sum of `conj(x[i]) * y[i]`. For real
    /// numbers, this is the same as [`dot`](Self::dot). **Waits for the GPU.**
    ///
    /// ```no_run
    /// # use hpc::{*, blas::*};
    /// # fn main() -> Result<()> {
    /// # let stream = Stream::new(Device::first_discrete()?)?;
    /// # let mut blas = Blas::new(&stream)?;
    /// let x = Buffer::from_slice(&stream, &[Complex::new(3.0f64, 4.0)])?;
    /// assert_eq!(blas.dotc(&x, &x)?, Complex::new(25.0, 0.0));
    /// assert_eq!(blas.dot(&x, &x)?, Complex::new(-7.0, 24.0));
    /// assert_eq!(blas.nrm2(&x)?, 5.0);
    /// # Ok(())
    /// # }
    /// ```
    pub fn dotc<'a, T: Float>(
        &mut self,
        x: impl Into<VecRef<'a, T>>,
        y: impl Into<VecRef<'a, T>>,
    ) -> Result<T> {
        let (x, y) = (x.into(), y.into());
        same_len(x.len, y.len)?;
        let [n, dx, dy] = [x.len, x.step, y.step].map(|v| v as i64);
        let mut result = T::zeroed();
        // SAFETY: see `dot`.
        self.call("rocblas_dotc", &[x.memory, y.memory], |h| unsafe {
            T::dotc(h, n, x.ptr, dx, y.ptr, dy, &mut result)
        })?;
        Ok(result)
    }

    /// The length of a vector: the square root of the sum of all `|x[i]|²`, which is a
    /// real number. **Waits for the GPU.**
    ///
    /// The squares have to fit in `T`. In `f32`, elements above about 1e19 give infinity,
    /// and those below about 1e-23 count as 0. In `f64`, that is 1e154 and 1e-162.
    pub fn nrm2<'a, T: Float>(&mut self, x: impl Into<VecRef<'a, T>>) -> Result<T::Real> {
        let x = x.into();
        let [n, dx] = [x.len, x.step].map(|v| v as i64);
        let mut result: T::Real = bytemuck::Zeroable::zeroed();
        // SAFETY: see `dot`.
        self.call("rocblas_nrm2", &[x.memory], |h| unsafe {
            T::nrm2(h, n, x.ptr, dx, &mut result)
        })?;
        Ok(result)
    }

    /// Queues the product with a vector `y = alpha * a * x + beta * y`.
    ///
    /// Use [`MatRef::t`] or [`MatRef::h`] to transpose `a`. If `beta` is zero, the old contents of `y` are
    /// ignored, even if they are NaN.
    pub fn gemv<'a, T: Float>(
        &mut self,
        alpha: T,
        a: MatRef<'_, T>,
        x: impl Into<VecRef<'a, T>>,
        beta: T,
        y: impl Into<VecMut<'a, T>>,
    ) -> Result<()> {
        let (x, y) = (x.into(), y.into());
        let (rows, cols) = a.shape();
        if x.len != cols || y.len != rows {
            return Err(Error::ShapeMismatch {
                a: a.shape(),
                b: (x.len, 1),
                c: (y.len, 1),
            });
        }
        let (op, memory) = (a.op()?, [a.memory, x.memory, y.memory]);
        let [dx, dy] = [x.step, y.step].map(|v| v as i64);
        if cols == 0 {
            // Leaves `beta * y`, which rocBLAS would skip. It reads neither the matrix
            // nor `x` if `alpha` is zero, so this one only has to look valid.
            let (n, zero) = (rows as i64, T::zeroed());
            let none = rb::rocblas_operation::rocblas_operation_none;
            // SAFETY: see `axpy` and above.
            return self.call("rocblas_gemv", &memory, |h| unsafe {
                T::gemv(
                    h,
                    none,
                    n,
                    1,
                    &zero,
                    y.ptr,
                    n.max(1),
                    y.ptr,
                    1,
                    &beta,
                    y.ptr,
                    dy,
                )
            });
        }
        let [m, n, ld] = [a.rows, a.cols, a.ld].map(|v| v as i64);
        // SAFETY: see `axpy`.
        self.call("rocblas_gemv", &memory, |h| unsafe {
            T::gemv(h, op, m, n, &alpha, a.ptr, ld, x.ptr, dx, &beta, y.ptr, dy)
        })
    }

    /// Queues solving a system with a triangular matrix: `a * x = alpha * b`, or
    /// `x * a = alpha * b`. The solution `x` replaces `b`.
    ///
    /// Use [`MatRef::t`] or [`MatRef::h`] to transpose `a`. A zero on the diagonal gives infinity or NaN,
    /// not an error.
    ///
    /// For other matrices, see the `solver` module.
    ///
    /// ```no_run
    /// # use hpc::{*, blas::*};
    /// # fn main() -> Result<()> {
    /// # let stream = Stream::new(Device::first_discrete()?)?;
    /// let mut blas = Blas::new(&stream)?;
    /// // 2x = 4 and x + 4y = 10. The element above the diagonal is not read.
    /// let a = Buffer::from_slice(&stream, &[2.0f64, 1.0, f64::NAN, 4.0])?;
    /// let mut b = Buffer::from_slice(&stream, &[4.0f64, 10.0])?;
    /// let (l, x) = (MatRef::new(&a, 2, 2)?, MatMut::new(&mut b, 2, 1)?);
    /// blas.trsm(Side::Left, Triangle::Lower, 1.0, l, x)?;
    /// assert_eq!(stream.read(&b)?, [2.0, 2.0]);
    /// # Ok(())
    /// # }
    /// ```
    pub fn trsm<T: Float>(
        &mut self,
        side: Side,
        triangle: Triangle,
        alpha: T,
        a: MatRef<'_, T>,
        b: MatMut<'_, T>,
    ) -> Result<()> {
        let unknowns = match side {
            Side::Left => b.rows,
            Side::Right => b.cols,
        };
        if a.shape() != (unknowns, unknowns) {
            let (a, b) = (a.shape(), b.shape());
            return Err(match side {
                Side::Left => Error::ShapeMismatch { a, b, c: b },
                Side::Right => Error::ShapeMismatch { a: b, b: a, c: b },
            });
        }
        let one_system = matches!(side, Side::Left) && b.cols == 1;
        let unit = matches!(triangle, Triangle::UnitLower | Triangle::UnitUpper);
        let side = match side {
            Side::Left => rb::rocblas_side::rocblas_side_left,
            Side::Right => rb::rocblas_side::rocblas_side_right,
        };
        let part = match triangle {
            Triangle::Lower | Triangle::UnitLower => rb::rocblas_fill::rocblas_fill_lower,
            Triangle::Upper | Triangle::UnitUpper => rb::rocblas_fill::rocblas_fill_upper,
        };
        let diagonal = match triangle {
            Triangle::Lower | Triangle::Upper => rb::rocblas_diagonal::rocblas_diagonal_non_unit,
            _ => rb::rocblas_diagonal::rocblas_diagonal_unit,
        };
        let op = a.op()?;
        let [m, n, lda, ldb] = [b.rows, b.cols, a.ld, b.ld].map(|v| v as i64);
        let bytes = bytemuck::bytes_of(&alpha);
        if one_system && !unit && b.rows > safe::<T>() && bytes.iter().any(|&b| b != 0) {
            let one = T::ONE.expect("exists for these types");
            // SAFETY: see `axpy`. The triangle is on the left, so `a` has `m` rows.
            return self.call("rocblas_trsv", &[a.memory, b.memory], |h| unsafe {
                if bytes != bytemuck::bytes_of(&one) {
                    let status = T::scal(h, m, &alpha, b.ptr, 1);
                    if status != rb::rocblas_status::rocblas_status_success {
                        return status;
                    }
                }
                substitute(h, part, op, diagonal, b.rows, a.ptr, a.ld, b.ptr, false)
            });
        }
        // SAFETY: see `axpy`.
        self.call("rocblas_trsm", &[a.memory, b.memory], |h| unsafe {
            T::trsm(
                h, side, part, op, diagonal, m, n, &alpha, a.ptr, lda, b.ptr, ldb,
            )
        })
    }
}

/// The largest triangle that `rocblas_trsv` always solves right. See [`substitute`].
fn safe<T>() -> usize {
    if size_of::<T>() > 8 { 128 } else { 256 }
}

/// Queues solving `op(a) * y = x` for one vector, in place of `x`.
///
/// `rocblas_trsv` of ROCm 7.1 multiplies elements of the diagonal with each other, after five
/// blocks of 64 rows, or 32 for `Complex<f64>`. If they are far from 1, that is too large or too
/// small for the type, and the result is infinite or just wrong: beyond 1e19 or 1e-19 in `f32`, and
/// 1e154 or 1e-154 in `f64`. `rocblas_trsm` uses it for a single column. So unless the diagonal is
/// known to be `ordinary`, this only solves with small triangles, and multiplies with the rest.
/// That takes longer. `bugs/rocblas-trsv` has the details, and a program that shows it.
///
/// # Safety
/// As for `rocblas_trsv`.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn substitute<T: Float>(
    h: rb::rocblas_handle,
    part: rb::rocblas_fill,
    op: rb::rocblas_operation,
    diagonal: rb::rocblas_diagonal,
    n: usize,
    a: *const T,
    ld: usize,
    x: *mut T,
    ordinary: bool,
) -> rb::rocblas_status {
    if ordinary || n <= safe::<T>() {
        // SAFETY: guaranteed by the caller.
        return unsafe { T::trsv(h, part, op, diagonal, n as i64, a, ld as i64, x, 1) };
    }
    let k = n.div_ceil(2 * safe::<T>()) * safe::<T>();
    let lower = part == rb::rocblas_fill::rocblas_fill_lower;
    let plain = op == rb::rocblas_operation::rocblas_operation_none;
    let one = T::ONE.expect("exists for these types");
    let minus = -one;
    let ends = [(0, k), (k, n - k)];
    // The elements off the diagonal, next to the first part or above the second.
    let (rows, cols, corner) = if lower {
        (n - k, k, k)
    } else {
        (k, n - k, k * ld)
    };
    let (first, second) = if lower == plain {
        (ends[0], ends[1])
    } else {
        (ends[1], ends[0])
    };
    // SAFETY: guaranteed by the caller, and all parts are inside of `a` and `x`.
    unsafe {
        let solve = |(at, len): (usize, usize)| {
            substitute(
                h,
                part,
                op,
                diagonal,
                len,
                a.add(at + at * ld),
                ld,
                x.add(at),
                false,
            )
        };
        let status = solve(first);
        if status != rb::rocblas_status::rocblas_status_success {
            return status;
        }
        let (from, to) = (x.add(first.0).cast_const(), x.add(second.0));
        let (rows, cols, ld) = (rows as i64, cols as i64, ld as i64);
        let status = T::gemv(
            h,
            op,
            rows,
            cols,
            &minus,
            a.add(corner),
            ld,
            from,
            1,
            &one,
            to,
            1,
        );
        if status != rb::rocblas_status::rocblas_status_success {
            return status;
        }
        solve(second)
    }
}

mod sealed {
    use super::{Float, functions::functions, rb};

    functions! { Vectors:
        axpy(n: i64, alpha: *const Self, x: *const Self, dx: i64, y: *mut Self, dy: i64)
            = rb::rocblas_saxpy_64, rb::rocblas_daxpy_64, rb::rocblas_caxpy_64, rb::rocblas_zaxpy_64;
        scal(n: i64, alpha: *const Self, x: *mut Self, dx: i64)
            = rb::rocblas_sscal_64, rb::rocblas_dscal_64, rb::rocblas_cscal_64, rb::rocblas_zscal_64;
        dot(n: i64, x: *const Self, dx: i64, y: *const Self, dy: i64, result: *mut Self)
            = rb::rocblas_sdot_64, rb::rocblas_ddot_64, rb::rocblas_cdotu_64, rb::rocblas_zdotu_64;
        dotc(n: i64, x: *const Self, dx: i64, y: *const Self, dy: i64, result: *mut Self)
            = rb::rocblas_sdot_64, rb::rocblas_ddot_64, rb::rocblas_cdotc_64, rb::rocblas_zdotc_64;
        nrm2(n: i64, x: *const Self, dx: i64, result: *mut <Self as Float>::Real)
            = rb::rocblas_snrm2_64, rb::rocblas_dnrm2_64, rb::rocblas_scnrm2_64, rb::rocblas_dznrm2_64;
        gemv(op: rb::rocblas_operation, m: i64, n: i64, alpha: *const Self, a: *const Self,
             lda: i64, x: *const Self, dx: i64, beta: *const Self, y: *mut Self, dy: i64)
            = rb::rocblas_sgemv_64, rb::rocblas_dgemv_64, rb::rocblas_cgemv_64, rb::rocblas_zgemv_64;
        trsm(side: rb::rocblas_side, part: rb::rocblas_fill, op: rb::rocblas_operation,
             diagonal: rb::rocblas_diagonal, m: i64, n: i64, alpha: *const Self,
             a: *const Self, lda: i64, b: *mut Self, ldb: i64)
            = rb::rocblas_strsm_64, rb::rocblas_dtrsm_64, rb::rocblas_ctrsm_64, rb::rocblas_ztrsm_64;
        trsv(part: rb::rocblas_fill, op: rb::rocblas_operation, diagonal: rb::rocblas_diagonal,
             n: i64, a: *const Self, lda: i64, x: *mut Self, dx: i64)
            = rb::rocblas_strsv_64, rb::rocblas_dtrsv_64, rb::rocblas_ctrsv_64, rb::rocblas_ztrsv_64;
    }
}
