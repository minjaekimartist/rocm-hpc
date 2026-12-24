//! Many systems of the same size at once.

use super::*;
use crate::blas::BatchMut;

/// Many square matrices of the same size, each factored like [`Lu`].
///
/// For small matrices, this is much faster than one after another.
#[derive(Debug)]
pub struct LuBatch<'a, T> {
    factors: BatchMut<'a, T>,
    pivots: Buffer<i32>,
    failed: Vec<usize>,
}

/// Many symmetric (or Hermitian) positive definite matrices of the same size, each factored like
/// [`Cholesky`].
///
/// Up to a size of about 64, [`LuBatch`] was faster on an MI100, unlike for single
/// matrices. This one also finds out whether they are positive definite.
#[derive(Debug)]
pub struct CholeskyBatch<'a, T> {
    factors: BatchMut<'a, T>,
    failed: Vec<usize>,
}

impl<'a, T: Field> LuBatch<'a, T> {
    /// Factors every matrix, and keeps the results in their place. This waits for the
    /// GPU.
    ///
    /// Singular matrices are not an error, so that they do not get in the way of the
    /// others. **Check [`failed`](Self::failed).**
    ///
    /// ```no_run
    /// # use hpc::{*, blas::*, solver::*};
    /// # fn f(blas: &mut Blas, a: &mut Buffer<f64>, b: &mut Buffer<f64>) -> Result<()> {
    /// // 10,000 systems with 16 unknowns each.
    /// let lu = LuBatch::new(blas, BatchMut::new(a, 16, 16, 10_000)?)?;
    /// assert!(lu.failed().is_empty());
    /// lu.solve(blas, BatchMut::new(b, 16, 1, 10_000)?)?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn new(blas: &mut Blas<'_>, a: BatchMut<'a, T>) -> Result<Self> {
        let n = square("LuBatch", &a.first)?;
        let (ld, stride, count) = (int(a.first.ld)?, a.stride as i64, int(a.count)?);
        let len = a.first.rows.checked_mul(a.count);
        let mut pivots = Buffer::zeroed(blas.stream(), len.ok_or(Error::SizeOverflow)?)?;
        a.first.memory.use_on(blas.stream())?;
        let p = pivots.as_mut_ptr();
        let name = "rocsolver_getrf_strided_batched";
        let failed = factor_all(blas, name, n, a.count, |handle, info| {
            // SAFETY: `a` has valid matrices of this size on this device that do not
            // overlap, and there is a pivot for each column of each.
            unsafe {
                let a = a.first.ptr;
                T::getrf_batch(handle, n, n, a, ld, stride, p, n.into(), info, count)
            }
        })?;
        Ok(LuBatch {
            factors: a,
            pivots,
            failed,
        })
    }

    /// Which matrices are singular, counted from 0. Their solutions are meaningless.
    pub fn failed(&self) -> &[usize] {
        &self.failed
    }

    /// Queues solving `a[i] * x[i] = b[i]` for all of them, and returns without
    /// waiting. Each column of `b[i]` is one system, and is replaced by its solution.
    pub fn solve(&self, blas: &mut Blas<'_>, b: BatchMut<'_, T>) -> Result<()> {
        let none = rb::rocblas_operation::rocblas_operation_none;
        self.solve_with(blas, none, b)
    }

    /// Like [`solve`](Self::solve), for the transpose of each `a[i]`.
    pub fn solve_transposed(&self, blas: &mut Blas<'_>, b: BatchMut<'_, T>) -> Result<()> {
        let transpose = rb::rocblas_operation::rocblas_operation_transpose;
        self.solve_with(blas, transpose, b)
    }

    /// Like [`solve`](Self::solve), for the conjugate transpose of each `a[i]`, which is
    /// [`MatRef::h`](crate::blas::MatRef::h).
    pub fn solve_conjugate_transposed(
        &self,
        blas: &mut Blas<'_>,
        b: BatchMut<'_, T>,
    ) -> Result<()> {
        let op = rb::rocblas_operation::rocblas_operation_conjugate_transpose;
        self.solve_with(blas, op, b)
    }

    fn solve_with(
        &self,
        blas: &mut Blas<'_>,
        op: rb::rocblas_operation,
        b: BatchMut<'_, T>,
    ) -> Result<()> {
        let a = &self.factors;
        let Some(([n, columns, lda, ldb], count)) = systems("LuBatch::solve", a, &b)? else {
            return Ok(());
        };
        for memory in [a.first.memory, self.pivots.memory(), b.first.memory] {
            memory.use_on(blas.stream())?;
        }
        let pivots = self.pivots.raw().cast_const();
        let (sa, sb) = (a.stride as i64, b.stride as i64);
        let (a, b) = (a.first.ptr, b.first.ptr);
        call(blas, "rocsolver_getrs_strided_batched", |handle| {
            // SAFETY: the factors and pivots are from `getrf`, which only `new` can
            // write here. Each `b` has as many rows, and all are on this device.
            unsafe {
                T::getrs_batch(
                    handle,
                    op,
                    n,
                    columns,
                    a,
                    lda,
                    sa,
                    pivots,
                    n.into(),
                    b,
                    ldb,
                    sb,
                    count,
                )
            }
        })
    }
}

impl<'a, T: Field> CholeskyBatch<'a, T> {
    /// Factors every matrix, and keeps the results in their place. This waits for the
    /// GPU.
    ///
    /// Only uses the diagonals and what is below them, and leaves the rest as it is.
    ///
    /// Matrices that are not positive definite are not an error, so that they do not
    /// get in the way of the others. **Check [`failed`](Self::failed).**
    pub fn new(blas: &mut Blas<'_>, a: BatchMut<'a, T>) -> Result<Self> {
        square("CholeskyBatch", &a.first)?;
        a.first.memory.use_on(blas.stream())?;
        let all = cholesky::Matrices {
            a: a.first.ptr,
            n: a.first.rows,
            ld: a.first.ld,
            stride: a.stride,
            count: a.count,
        };
        // SAFETY: `a` has valid matrices of this size on this device that do not overlap.
        let info = unsafe { cholesky::factor(blas, &all)? };
        let failed = (0..info.len()).filter(|&i| info[i] != 0).collect();
        Ok(CholeskyBatch { factors: a, failed })
    }

    /// Which matrices are not positive definite, counted from 0. Their solutions are
    /// meaningless.
    pub fn failed(&self) -> &[usize] {
        &self.failed
    }

    /// Queues solving `a[i] * x[i] = b[i]` for all of them, and returns without
    /// waiting. Each column of `b[i]` is one system, and is replaced by its solution.
    pub fn solve(&self, blas: &mut Blas<'_>, b: BatchMut<'_, T>) -> Result<()> {
        let a = &self.factors;
        let sizes = systems("CholeskyBatch::solve", a, &b)?;
        let Some(([n, columns, lda, ldb], count)) = sizes else {
            return Ok(());
        };
        for memory in [a.first.memory, b.first.memory] {
            memory.use_on(blas.stream())?;
        }
        let (sa, sb) = (a.stride as i64, b.stride as i64);
        let (a, b) = (a.first.ptr, b.first.ptr);
        call(blas, "rocsolver_potrs_strided_batched", |handle| {
            // SAFETY: the factors are from `potrf`. Each `b` has as many rows, and all
            // are on this device.
            unsafe { T::potrs_batch(handle, LOWER, n, columns, a, lda, sa, b, ldb, sb, count) }
        })
    }
}

/// Like [`factor`] for a batch. Returns the matrices with problems.
fn factor_all(
    blas: &mut Blas<'_>,
    name: &'static str,
    n: i32,
    count: usize,
    f: impl FnOnce(rb::rocblas_handle, *mut i32) -> rb::rocblas_status,
) -> Result<Vec<usize>> {
    if n == 0 || count == 0 {
        return Ok(Vec::new());
    }
    let stream = blas.stream();
    let mut info = Buffer::zeroed(stream, count)?;
    let to = info.as_mut_ptr();
    call(blas, name, |handle| f(handle, to))?;
    let info = stream.read(&info)?.into_iter().enumerate();
    Ok(info.filter(|&(_, i)| i != 0).map(|(at, _)| at).collect())
}

/// Like [`system`], and the number of matrices.
fn systems<T: Field>(
    what: &str,
    a: &BatchMut<'_, T>,
    b: &BatchMut<'_, T>,
) -> Result<Option<([i32; 4], i32)>> {
    if a.count != b.count {
        return Err(Error::InvalidSystem(format!(
            "{what}: there are {} matrices, but right-hand sides for {}",
            a.count, b.count
        )));
    }
    let sizes = system(what, &a.first, &b.first)?;
    Ok(sizes.zip(Some(int(a.count)?)).filter(|&(_, n)| n > 0))
}

pub(super) mod sealed {
    use crate::{
        blas::{Float, functions::functions},
        sys::{rocblas as rb, rocsolver as rs},
    };

    functions! { Batched:
        trsm_batch(side: rb::rocblas_side, part: rb::rocblas_fill, op: rb::rocblas_operation,
              diagonal: rb::rocblas_diagonal, m: i32, n: i32, alpha: *const Self,
              a: *const Self, lda: i32, sa: i64, b: *mut Self, ldb: i32, sb: i64, count: i32)
            = rb::rocblas_strsm_strided_batched, rb::rocblas_dtrsm_strided_batched,
              rb::rocblas_ctrsm_strided_batched, rb::rocblas_ztrsm_strided_batched;
        herk_batch(part: rb::rocblas_fill, op: rb::rocblas_operation, n: i32, k: i32,
              alpha: *const <Self as Float>::Real, a: *const Self, lda: i32, sa: i64,
              beta: *const <Self as Float>::Real, c: *mut Self, ldc: i32, sc: i64, count: i32)
            = rb::rocblas_ssyrk_strided_batched, rb::rocblas_dsyrk_strided_batched,
              rb::rocblas_cherk_strided_batched, rb::rocblas_zherk_strided_batched;
        getrf_batch(m: i32, n: i32, a: *mut Self, lda: i32, sa: i64, p: *mut i32, sp: i64,
              info: *mut i32, count: i32)
            = rs::rocsolver_sgetrf_strided_batched, rs::rocsolver_dgetrf_strided_batched,
              rs::rocsolver_cgetrf_strided_batched, rs::rocsolver_zgetrf_strided_batched;
        getrs_batch(op: rb::rocblas_operation, n: i32, columns: i32, a: *mut Self, lda: i32,
              sa: i64, p: *const i32, sp: i64, b: *mut Self, ldb: i32, sb: i64, count: i32)
            = rs::rocsolver_sgetrs_strided_batched, rs::rocsolver_dgetrs_strided_batched,
              rs::rocsolver_cgetrs_strided_batched, rs::rocsolver_zgetrs_strided_batched;
        potrf_batch(part: rb::rocblas_fill, n: i32, a: *mut Self, lda: i32, sa: i64,
              info: *mut i32, count: i32)
            = rs::rocsolver_spotrf_strided_batched, rs::rocsolver_dpotrf_strided_batched,
              rs::rocsolver_cpotrf_strided_batched, rs::rocsolver_zpotrf_strided_batched;
        potrs_batch(part: rb::rocblas_fill, n: i32, columns: i32, a: *mut Self, lda: i32,
              sa: i64, b: *mut Self, ldb: i32, sb: i64, count: i32)
            = rs::rocsolver_spotrs_strided_batched, rs::rocsolver_dpotrs_strided_batched,
              rs::rocsolver_cpotrs_strided_batched, rs::rocsolver_zpotrs_strided_batched;
    }
}
