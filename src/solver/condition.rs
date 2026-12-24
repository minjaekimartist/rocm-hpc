//! How much a factored matrix magnifies errors.

use super::*;
use crate::blas::{MatRef, Side, Triangle};

impl<T: Real> Lu<'_, T> {
    /// Estimates the condition number of the matrix: how much larger the relative error
    /// of a solution can be than that of the numbers it is computed from. This waits for
    /// the GPU, and can take about as long as factoring the matrix.
    ///
    /// 1 is ideal. At 1e6, up to 6 digits are lost, of about 16 in `f64` and 7 in `f32`.
    /// From about 1e15 in `f64` and 1e6 in `f32`, solutions can be all noise.
    ///
    /// This is the largest singular value divided by the smallest. The estimate is
    /// usually a little too small, and rarely less than half.
    ///
    /// ```no_run
    /// # use hpc::{*, blas::*, solver::*};
    /// # fn f(blas: &mut Blas, a: &mut Buffer<f64>) -> Result<()> {
    /// let lu = Lu::new(blas, MatMut::new(a, 1000, 1000)?)?;
    /// if lu.condition(blas)? > 1e12 {
    ///     println!("the solution has 4 digits at most");
    /// }
    /// # Ok(())
    /// # }
    /// ```
    pub fn condition(&self, blas: &mut Blas<'_>) -> Result<f64> {
        // Exchanging rows does not change it.
        let a = self.factors.view();
        condition(blas, [(Triangle::UnitLower, a), (Triangle::Upper, a)])
    }
}

impl<T: Real> Cholesky<'_, T> {
    /// Estimates the condition number of the matrix. See [`Lu::condition`].
    pub fn condition(&self, blas: &mut Blas<'_>) -> Result<f64> {
        let a = self.factor.view();
        condition(blas, [(Triangle::Lower, a), (Triangle::Lower, a.t())])
    }
}

fn t<T>((triangle, a): (Triangle, MatRef<'_, T>)) -> (Triangle, MatRef<'_, T>) {
    (triangle, a.t())
}

/// Of the product of two triangular matrices.
fn condition<T: Real>(blas: &mut Blas<'_>, [l, r]: [(Triangle, MatRef<'_, T>); 2]) -> Result<f64> {
    let n = l.1.shape().0;
    if n == 0 {
        return Ok(1.0);
    }
    // a = l * r, and its transpose is rᵀ * lᵀ.
    let largest = largest(blas, n, |blas, x, transposed| {
        for part in if transposed { [t(l), t(r)] } else { [r, l] } {
            multiply(blas, part, x)?;
        }
        Ok(())
    })?;
    let inverse = self::largest(blas, n, |blas, x, transposed| {
        for (triangle, a) in if transposed { [t(r), t(l)] } else { [l, r] } {
            let x = MatMut::new(x, n, COLUMNS)?;
            blas.trsm(Side::Left, triangle, T::from_double(1.0), a, x)?;
        }
        Ok(())
    })?;
    let condition = largest * inverse;
    // The inverse is too large for the type.
    Ok(if condition.is_nan() {
        f64::INFINITY
    } else {
        condition.max(1.0)
    })
}

/// How many vectors to try at once.
const COLUMNS: usize = 4;

/// Estimates the largest singular value of an `n` x `n` matrix, which `apply` multiplies
/// with, or with its transpose. Doing both in turn makes the parts that grow most win.
fn largest<T: Real>(
    blas: &mut Blas<'_>,
    n: usize,
    apply: impl Fn(&mut Blas<'_>, &mut Buffer<T>, bool) -> Result<()>,
) -> Result<f64> {
    let stream = blas.stream();
    let mut x = noise::matrix::<T>(blas, n, COLUMNS, 1.0, 7)?;
    let mut size = noise::length(stream.read(&x)?.iter().map(|x| x.to_double()));
    let mut growth = 0.0;
    for step in 0..6 {
        blas.scal(T::from_double(1.0 / size), &mut x)?;
        apply(blas, &mut x, step % 2 == 1)?;
        size = noise::length(stream.read(&x)?.iter().map(|x| x.to_double()));
        if size == 0.0 || !size.is_finite() {
            return Ok(size);
        }
        growth = size.max(growth);
    }
    Ok(growth)
}

/// Queues `x = a * x` for a triangular `a`.
fn multiply<T: Real>(
    blas: &mut Blas<'_>,
    (triangle, a): (Triangle, MatRef<'_, T>),
    x: &mut Buffer<T>,
) -> Result<()> {
    let part = match triangle {
        Triangle::Lower | Triangle::UnitLower => rb::rocblas_fill::rocblas_fill_lower,
        Triangle::Upper | Triangle::UnitUpper => rb::rocblas_fill::rocblas_fill_upper,
    };
    let diagonal = match triangle {
        Triangle::Lower | Triangle::Upper => rb::rocblas_diagonal::rocblas_diagonal_non_unit,
        _ => rb::rocblas_diagonal::rocblas_diagonal_unit,
    };
    let op = match a.transposed {
        true => rb::rocblas_operation::rocblas_operation_transpose,
        false => rb::rocblas_operation::rocblas_operation_none,
    };
    let (n, ld, columns) = (int(a.shape().0)?, int(a.ld)?, COLUMNS as i32);
    a.memory.use_on(blas.stream())?;
    let (left, one, x) = (
        rb::rocblas_side::rocblas_side_left,
        T::from_double(1.0),
        x.as_mut_ptr(),
    );
    call(blas, "rocblas_trmm", |handle| {
        // SAFETY: `a` is a valid n x n matrix on this device, and `x` is n x COLUMNS. It
        // may work in place.
        unsafe {
            T::trmm(
                handle, left, part, op, diagonal, n, columns, &one, a.ptr, ld, x, n, x, n,
            )
        }
    })
}
