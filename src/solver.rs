//! Linear systems, least squares, eigenvalues and singular values through rocSOLVER.
//!
//! Works on the matrices of the [`blas`](crate::blas) module, in `f32`, `f64`, and complex
//! numbers of them, and uses the workspace of a [`Blas`]. Except for singular values, everything happens in
//! place: the matrix you pass is overwritten, also if there is an error. Copy it first if
//! you still need it.
//!
//! Factorizations wait for the GPU, to find out whether they worked. Solving with one
//! does not.
//!
//! ```no_run
//! # use hpc::{*, blas::*, solver::*};
//! # fn main() -> Result<()> {
//! # let stream = Stream::new(Device::first_discrete()?)?;
//! let mut blas = Blas::new(&stream)?;
//! // 2x + y = 5 and x + 3y = 10. Matrices are stored column by column.
//! let mut a = Buffer::from_slice(&stream, &[2.0f64, 1.0, 1.0, 3.0])?;
//! let mut b = Buffer::from_slice(&stream, &[5.0f64, 10.0])?;
//! let lu = Lu::new(&mut blas, MatMut::new(&mut a, 2, 2)?)?;
//! lu.solve(&mut blas, MatMut::new(&mut b, 2, 1)?)?;
//! let x = stream.read(&b)?; // about [1.0, 3.0]
//! # Ok(())
//! # }
//! ```
//!
//! For many small systems, use [`LuBatch`] or [`CholeskyBatch`].
//!
//! If a matrix contains NaN or infinity, results can be NaN without an error.

use crate::{
    Buffer,
    blas::{BatchMut, Blas, Complex, Float, MatMut, substitute},
    error::{Error, Result, check_blas},
    sys::{rocblas as rb, rocsolver::rocblas_evect},
};

mod batch;
mod cholesky;
mod condition;
mod general;
mod lu;
mod noise;
// Negated comparisons are true for NaN.
#[allow(clippy::neg_cmp_op_on_partial_ord)]
mod schur;
mod svd;
pub use batch::{CholeskyBatch, LuBatch};
pub(crate) use general::Kernels as GeneralKernels;
pub use general::{GeneralEigenvectors, general_eigenvalues, general_eigenvectors};
pub(crate) use lu::Kernels as LuKernels;
use svd::sealed::Number;
pub use svd::{Svd, singular_values};

/// Element types that rocSOLVER works with: `f32`, `f64`, and
/// [`Complex`] numbers of them.
pub trait Field:
    Float<Real: svd::sealed::Number>
    + sealed::Lapack
    + batch::sealed::Batched
    + svd::sealed::Orthogonal
    + svd::sealed::Number
    + general::sealed::General
{
}
impl Field for f32 {}
impl Field for f64 {}
impl Field for Complex<f32> {}
impl Field for Complex<f64> {}

/// The real ones of these: `f32` and `f64`.
pub trait Real: Field + Float<Real = Self> {}
impl Real for f32 {}
impl Real for f64 {}

/// A square matrix, factored into triangular ones with row exchanges. Solves systems
/// with that matrix, for any number of right-hand sides.
#[derive(Debug)]
pub struct Lu<'a, T> {
    factors: MatMut<'a, T>,
    pivots: Buffer<i32>,
    /// Whether `substitute` may take the fast way for the upper triangle.
    ordinary: bool,
}

impl<'a, T: Field> Lu<'a, T> {
    /// Factors `a`, and keeps the result in its place. This waits for the GPU.
    ///
    /// Returns [`Error::Singular`] if that is not possible. With rounding errors, a
    /// matrix without a unique solution can still seem to have one. To find out, use
    /// [`condition`](Self::condition).
    pub fn new(blas: &mut Blas<'_>, a: MatMut<'a, T>) -> Result<Self> {
        square("Lu", &a)?;
        a.memory.use_on(blas.stream())?;
        // SAFETY: `a` is a valid matrix of this size on this device.
        let (pivots, info) = unsafe { lu::factor(blas, &Matrices::one(&a)?)? };
        match info[0] {
            0 => Ok(Lu {
                factors: a,
                pivots,
                ordinary: info[1] == 0,
            }),
            column => Err(Error::Singular { column: column - 1 }),
        }
    }

    /// Queues solving `a * x = b`, and returns without waiting. Each column of `b` is
    /// one system, and is replaced by its solution.
    pub fn solve(&self, blas: &mut Blas<'_>, b: MatMut<'_, T>) -> Result<()> {
        self.solve_with(blas, rb::rocblas_operation::rocblas_operation_none, b)
    }

    /// Like [`solve`](Self::solve), for the transpose of `a`.
    pub fn solve_transposed(&self, blas: &mut Blas<'_>, b: MatMut<'_, T>) -> Result<()> {
        self.solve_with(blas, rb::rocblas_operation::rocblas_operation_transpose, b)
    }

    /// Like [`solve`](Self::solve), for the conjugate transpose of `a`, which is
    /// [`MatRef::h`](crate::blas::MatRef::h).
    pub fn solve_conjugate_transposed(&self, blas: &mut Blas<'_>, b: MatMut<'_, T>) -> Result<()> {
        let op = rb::rocblas_operation::rocblas_operation_conjugate_transpose;
        self.solve_with(blas, op, b)
    }

    fn solve_with(
        &self,
        blas: &mut Blas<'_>,
        op: rb::rocblas_operation,
        b: MatMut<'_, T>,
    ) -> Result<()> {
        let a = &self.factors;
        let Some([n, count, lda, ldb]) = system("Lu::solve", a, &b)? else {
            return Ok(());
        };
        for memory in [a.memory, self.pivots.memory(), b.memory] {
            memory.use_on(blas.stream())?;
        }
        let pivots = self.pivots.raw().cast_const();
        if count == 1 {
            // Not `getrs`, see `substitute`.
            return call(blas, "rocsolver_laswp", |handle| {
                // SAFETY: as below. There are `n` pivots.
                unsafe { self.solve_one(handle, op, n, b.ptr, ldb) }
            });
        }
        call(blas, "rocsolver_getrs", |handle| {
            // SAFETY: the factors and pivots are from `getrf`, which only `new` can
            // write here. `b` has as many rows, and all are on this device.
            unsafe { T::getrs(handle, op, n, count, a.ptr, lda, pivots, b.ptr, ldb) }
        })
    }

    /// Queues solving a system for one vector `x`, with `n` > 0 elements.
    ///
    /// # Safety
    /// As for `rocsolver_getrs`.
    unsafe fn solve_one(
        &self,
        handle: rb::rocblas_handle,
        op: rb::rocblas_operation,
        n: i32,
        x: *mut T,
        ldx: i32,
    ) -> rb::rocblas_status {
        let (a, pivots) = (&self.factors, self.pivots.raw().cast_const());
        let l = (LOWER, rb::rocblas_diagonal::rocblas_diagonal_unit, true);
        let u = (
            rb::rocblas_fill::rocblas_fill_upper,
            rb::rocblas_diagonal::rocblas_diagonal_non_unit,
            self.ordinary,
        );
        // a = p * l * u, and its transpose is uᵀ * lᵀ * pᵀ.
        let plain = op == rb::rocblas_operation::rocblas_operation_none;
        let steps = if plain { [l, u] } else { [u, l] };
        // SAFETY: guaranteed by the caller. A step of -1 exchanges the rows back.
        unsafe {
            let exchange = |step| T::laswp(handle, 1, x, ldx, 1, n, pivots, step);
            let mut status = rb::rocblas_status::rocblas_status_success;
            if plain {
                status = exchange(1);
            }
            for (part, diagonal, ordinary) in steps {
                if status == rb::rocblas_status::rocblas_status_success {
                    status = substitute(
                        handle, part, op, diagonal, n as usize, a.ptr, a.ld, x, ordinary,
                    );
                }
            }
            if !plain && status == rb::rocblas_status::rocblas_status_success {
                status = exchange(-1);
            }
            status
        }
    }
}

/// A symmetric positive definite matrix, factored into a triangular one times its
/// transpose. Faster than [`Lu`], for matrices of this kind.
///
/// A complex matrix has to be Hermitian: equal to its conjugate transpose.
#[derive(Debug)]
pub struct Cholesky<'a, T> {
    factor: MatMut<'a, T>,
}

const LOWER: rb::rocblas_fill = rb::rocblas_fill::rocblas_fill_lower;

impl<'a, T: Field> Cholesky<'a, T> {
    /// Factors `a`, and keeps the result in its place. This waits for the GPU.
    ///
    /// Only uses the diagonal and what is below it, and leaves the rest as it is.
    ///
    /// Returns [`Error::NotPositiveDefinite`] if it is not.
    pub fn new(blas: &mut Blas<'_>, a: MatMut<'a, T>) -> Result<Self> {
        square("Cholesky", &a)?;
        a.memory.use_on(blas.stream())?;
        // SAFETY: `a` is a valid matrix of this size on this device.
        match unsafe { cholesky::factor(blas, &Matrices::one(&a)?)? }[0] {
            0 => Ok(Cholesky { factor: a }),
            size => Err(Error::NotPositiveDefinite { size }),
        }
    }

    /// Queues solving `a * x = b`, and returns without waiting. Each column of `b` is
    /// one system, and is replaced by its solution.
    pub fn solve(&self, blas: &mut Blas<'_>, b: MatMut<'_, T>) -> Result<()> {
        let a = &self.factor;
        let Some([n, count, lda, ldb]) = system("Cholesky::solve", a, &b)? else {
            return Ok(());
        };
        for memory in [a.memory, b.memory] {
            memory.use_on(blas.stream())?;
        }
        call(blas, "rocsolver_potrs", |handle| {
            // SAFETY: the factor is from `potrf`. `b` has as many rows, and both are on
            // this device.
            unsafe { T::potrs(handle, LOWER, n, count, a.ptr, lda, b.ptr, ldb) }
        })
    }
}

/// Finds `x` so that `a * x` is as close as possible to `b`, for `a` with at least as
/// many rows as columns. This waits for the GPU.
///
/// Each column of `b` is a problem of its own. The solution replaces its first
/// `a.cols` rows. The sum of the squares of the remaining rows is then the squared
/// distance. Overwrites `a`, and `b` also if there is an error.
///
/// Returns [`Error::Singular`] if a column of `a` is exactly a combination of others,
/// or if only rounding errors tell them apart. There are many solutions then, and
/// [`Svd::solve`] finds the shortest. Columns may be of very different sizes.
pub fn least_squares<T: Field>(
    blas: &mut Blas<'_>,
    a: MatMut<'_, T>,
    b: MatMut<'_, T>,
) -> Result<()> {
    let ((rows, cols), (b_rows, count)) = (a.shape(), b.shape());
    if rows < cols || b_rows != rows {
        return Err(Error::InvalidSystem(format!(
            "least_squares: needs at least as many rows as columns, and as many in `b`, \
             not {rows}x{cols} and {b_rows}x{count}"
        )));
    }
    let [m, n, count, lda, ldb] = [int(rows)?, int(cols)?, int(count)?, int(a.ld)?, int(b.ld)?];
    a.memory.use_on(blas.stream())?;
    b.memory.use_on(blas.stream())?;
    if n == 0 || count == 0 {
        return Ok(());
    }
    // Columns of length 1 instead, because rocSOLVER goes wrong when the squares of
    // small ones underflow. With a * scales * y = b, the solution is x = scales * y.
    let scales = noise::column_scales(blas, a.view())?;
    let scales = Buffer::from_slice(blas.stream(), &scales)?;
    let (left, right) = (
        rb::rocblas_side::rocblas_side_left,
        rb::rocblas_side::rocblas_side_right,
    );
    call(blas, "rocblas_dgmm", |handle| {
        // SAFETY: `a` is a valid m x n matrix, with a scale for each column. It may work
        // in place.
        unsafe {
            T::dgmm(
                handle,
                right,
                m,
                n,
                a.ptr,
                lda,
                scales.as_ptr(),
                1,
                a.ptr,
                lda,
            )
        }
    })?;
    let none = rb::rocblas_operation::rocblas_operation_none;
    let info = factor(blas, "rocsolver_gels", n.min(count), |handle, info| {
        // SAFETY: both are valid matrices of these sizes on this device. They are
        // borrowed mutably, so they do not overlap.
        unsafe { T::gels(handle, none, m, n, count, a.ptr, lda, b.ptr, ldb, info) }
    })?;
    if info != 0 {
        return Err(Error::Singular {
            column: info as usize - 1,
        });
    }
    // `a` now has a triangle, with how much of each column the ones before it cannot
    // give on the diagonal. The columns had a length of about 1.
    let mut diagonal = Buffer::zeroed(blas.stream(), cols)?;
    let to = diagonal.as_mut_ptr();
    let step = lda.checked_add(1).ok_or(Error::SizeOverflow)?;
    call(blas, "rocblas_geam", |handle| {
        let (one, zero) = (T::from_double(1.0), T::from_double(0.0));
        // SAFETY: seen as a matrix with one row and columns that are `lda + 1` apart, the
        // diagonal is inside `a`, and `diagonal` has as many elements.
        unsafe {
            T::geam(
                handle, none, none, 1, n, &one, a.ptr, step, &zero, a.ptr, step, to, 1,
            )
        }
    })?;
    let limit = 4.0 * T::ROUNDING * (rows as f64).sqrt();
    let diagonal = blas.stream().read(&diagonal)?;
    if let Some(column) = diagonal.iter().position(|x| x.size() <= limit) {
        return Err(Error::Singular { column });
    }
    call(blas, "rocblas_dgmm", |handle| {
        // SAFETY: the solution is in the first n rows of `b`.
        unsafe {
            T::dgmm(
                handle,
                left,
                n,
                count,
                b.ptr,
                ldb,
                scales.as_ptr(),
                1,
                b.ptr,
                ldb,
            )
        }
    })
}

/// The eigenvalues of a symmetric matrix, in ascending order. A complex matrix has to be
/// Hermitian: equal to its conjugate transpose. They are then still real numbers. This waits for the GPU.
///
/// Only uses the diagonal and what is below it. Overwrites all of `a`. For other matrices, use
/// [`general_eigenvalues`].
pub fn eigenvalues<T: Field>(blas: &mut Blas<'_>, a: MatMut<'_, T>) -> Result<Buffer<T::Real>> {
    let none = rocblas_evect::rocblas_evect_none;
    eigen("eigenvalues", blas, none, a)
}

/// Like [`eigenvalues`], and replaces `a` by the eigenvectors. Column `i` belongs to
/// value `i`. They have length 1, and are at right angles to each other.
pub fn eigenvectors<T: Field>(blas: &mut Blas<'_>, a: MatMut<'_, T>) -> Result<Buffer<T::Real>> {
    let all = rocblas_evect::rocblas_evect_original;
    eigen("eigenvectors", blas, all, a)
}

fn eigen<T: Field>(
    what: &str,
    blas: &mut Blas<'_>,
    vectors: rocblas_evect,
    a: MatMut<'_, T>,
) -> Result<Buffer<T::Real>> {
    let n = square(what, &a)?;
    let ld = int(a.ld)?;
    a.memory.use_on(blas.stream())?;
    let mut values = Buffer::zeroed(blas.stream(), a.rows)?;
    let mut work = Buffer::<T::Real>::zeroed(blas.stream(), a.rows)?;
    let (d, e) = (values.as_mut_ptr(), work.as_mut_ptr());
    let mut input = noise::Input::new(blas, a)?;
    if input.solve_zero(blas)? {
        return Ok(values);
    }
    // The first result is nearly always right.
    for seed in 1..=5 {
        let a = input.prepare(blas, seed)?;
        let info = factor(blas, "rocsolver_syevd", n, |handle, info| {
            // SAFETY: `a` is a valid matrix of this size on this device, and the others
            // have `n` elements.
            unsafe { T::syevd(handle, vectors, LOWER, n, a.ptr, ld, d, e, info) }
        })?;
        let checked = vectors == rocblas_evect::rocblas_evect_original;
        let fits = |blas: &mut Blas<'_>, input: &noise::Input<'_, T>| match checked {
            true => input.fits(blas, &values),
            false => input.finite(blas, &values),
        };
        if info == 0 && fits(blas, &input)? {
            blas.scal(T::Real::from_double(input.size()), &mut values)?;
            return Ok(values);
        }
    }
    Err(Error::NoConvergence)
}

/// One or more matrices of the same size.
struct Matrices<T> {
    a: *mut T,
    n: usize,
    ld: usize,
    /// From one matrix to the next.
    stride: usize,
    count: usize,
}

impl<T> Matrices<T> {
    fn one(a: &MatMut<'_, T>) -> Result<Self> {
        Ok(Matrices {
            a: a.ptr,
            n: a.rows,
            ld: a.ld,
            stride: a.ld.checked_mul(a.rows).ok_or(Error::SizeOverflow)?,
            count: 1,
        })
    }

    fn all(a: &BatchMut<'_, T>) -> Self {
        Matrices {
            a: a.first.ptr,
            n: a.first.rows,
            ld: a.first.ld,
            stride: a.stride,
            count: a.count,
        }
    }
}

/// Runs a routine that reports problems on the GPU, waits, and returns what it
/// reported. Does nothing if `n` is 0.
fn factor(
    blas: &mut Blas<'_>,
    name: &'static str,
    n: i32,
    f: impl FnOnce(rb::rocblas_handle, *mut i32) -> rb::rocblas_status,
) -> Result<i32> {
    if n == 0 {
        return Ok(0);
    }
    let stream = blas.stream();
    let mut info = Buffer::zeroed(stream, 1)?;
    let to = info.as_mut_ptr();
    call(blas, name, |handle| f(handle, to))?;
    Ok(stream.read(&info)?[0])
}

fn call(
    blas: &mut Blas<'_>,
    name: &'static str,
    f: impl FnOnce(rb::rocblas_handle) -> rb::rocblas_status,
) -> Result<()> {
    let handle = blas.as_raw();
    let device = blas.stream().device();
    device.with_current(|| check_blas(name, f(handle)))
}

/// rocSOLVER takes sizes as i32.
fn int(n: usize) -> Result<i32> {
    n.try_into().map_err(|_| Error::SizeOverflow)
}

fn square<T>(what: &str, a: &MatMut<'_, T>) -> Result<i32> {
    match a.shape() {
        (rows, cols) if rows == cols => int(rows),
        (rows, cols) => Err(Error::InvalidSystem(format!(
            "{what}: needs a square matrix, not {rows}x{cols}"
        ))),
    }
}

/// The size, number of right-hand sides, and distances between columns. `None` if there
/// is nothing to solve.
fn system<T>(what: &str, a: &MatMut<'_, T>, b: &MatMut<'_, T>) -> Result<Option<[i32; 4]>> {
    let (n, (rows, count)) = (a.rows, b.shape());
    if rows != n {
        return Err(Error::InvalidSystem(format!(
            "{what}: the right-hand side needs {n} rows, not {rows}"
        )));
    }
    let sizes = [int(n)?, int(count)?, int(a.ld)?, int(b.ld)?];
    Ok((n > 0 && count > 0).then_some(sizes))
}

mod sealed {
    use super::{rb, rocblas_evect};
    use crate::{
        blas::{Float, functions::functions},
        sys::rocsolver as rs,
    };

    functions! { Lapack:
        getrs(op: rb::rocblas_operation, n: i32, count: i32, a: *mut Self, lda: i32,
              p: *const i32, b: *mut Self, ldb: i32)
            = rs::rocsolver_sgetrs, rs::rocsolver_dgetrs, rs::rocsolver_cgetrs,
              rs::rocsolver_zgetrs;
        laswp(n: i32, a: *mut Self, lda: i32, first: i32, last: i32, p: *const i32, dp: i32)
            = rs::rocsolver_slaswp, rs::rocsolver_dlaswp, rs::rocsolver_claswp,
              rs::rocsolver_zlaswp;
        potrs(part: rb::rocblas_fill, n: i32, count: i32, a: *mut Self, lda: i32,
              b: *mut Self, ldb: i32)
            = rs::rocsolver_spotrs, rs::rocsolver_dpotrs, rs::rocsolver_cpotrs,
              rs::rocsolver_zpotrs;
        gels(op: rb::rocblas_operation, m: i32, n: i32, count: i32, a: *mut Self, lda: i32,
              b: *mut Self, ldb: i32, info: *mut i32)
            = rs::rocsolver_sgels, rs::rocsolver_dgels, rs::rocsolver_cgels,
              rs::rocsolver_zgels;
        syevd(vectors: rocblas_evect, part: rb::rocblas_fill, n: i32, a: *mut Self, lda: i32,
              d: *mut <Self as Float>::Real, e: *mut <Self as Float>::Real, info: *mut i32)
            = rs::rocsolver_ssyevd, rs::rocsolver_dsyevd, rs::rocsolver_cheevd,
              rs::rocsolver_zheevd;
    }
}
