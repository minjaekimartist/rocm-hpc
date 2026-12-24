//! The singular value decomposition.
//!
//! rocSOLVER's own accurate routine is slow, and its fast ones lose half of the digits.
//! This instead splits `a` into an orthogonal matrix `x` and a symmetric one, with
//! `a = x * h`, by the QDWH iteration of Nakatsukasa and Higham. The eigenvectors of `h`
//! are then the right singular vectors. Every step keeps full accuracy, and nearly all
//! the work is in matrix products and other operations that suit a GPU.

use super::*;
use crate::blas::{MatRef, Side, Triangle};

/// Any matrix as `u * diag(values) * vᵀ`: its singular values, and the vectors that
/// belong to them. For complex numbers, `vᵀ` is the conjugate transpose.
///
/// Shows how much each direction matters. Leaving out the smallest values gives the best
/// approximation of a matrix with fewer numbers.
///
/// ```no_run
/// # use hpc::{*, blas::*, solver::*};
/// # fn f(blas: &mut Blas, a: &Buffer<f64>, b: &Buffer<f64>, x: &mut Buffer<f64>) -> Result<()> {
/// // 1000 equations, 200 unknowns, and some columns may depend on others.
/// let svd = Svd::new(blas, MatRef::new(a, 1000, 200)?)?;
/// println!("rank {}", svd.rank(1e-12));
/// svd.solve(blas, 1e-12, MatRef::new(b, 1000, 1)?, MatMut::new(x, 200, 1)?)?;
/// # Ok(())
/// # }
/// ```
#[derive(Debug)]
pub struct Svd<T: Field> {
    rows: usize,
    cols: usize,
    /// The left singular vectors: a matrix of `rows` x `values.len()`. Its columns have
    /// length 1, and are at right angles to each other.
    pub u: Buffer<T>,
    /// The singular values, from the largest to the smallest. As many as `a` has rows or
    /// columns, whichever is less. None is negative.
    pub values: Vec<T::Real>,
    /// The right singular vectors: a matrix of `cols` x `values.len()`, with one vector
    /// in each column like `u`. Not transposed, unlike in LAPACK and NumPy.
    pub v: Buffer<T>,
}

impl<T: Field> Svd<T> {
    /// Decomposes `a`, and leaves it as it is. This waits for the GPU.
    ///
    /// Values are accurate to a rounding error of the largest one. Much smaller ones than
    /// that are noise.
    ///
    /// Returns [`Error::NoConvergence`] if `a` contains NaN or infinity.
    pub fn new(blas: &mut Blas<'_>, a: MatRef<'_, T>) -> Result<Self> {
        let (rows, cols) = a.shape();
        let (u, values, v) = decompose(blas, a, true)?;
        Ok(Svd {
            rows,
            cols,
            u,
            values,
            v,
        })
    }

    /// How many values are larger than `tolerance` times the largest one.
    ///
    /// Rounding errors make values that should be 0 a little larger. With exact data,
    /// 1e-12 is a good choice for `f64`, and 1e-5 for `f32`. With measured data, use its
    /// relative error.
    pub fn rank(&self, tolerance: f64) -> usize {
        let limit = self.values.first().map_or(0.0, |x| x.to_double()) * tolerance;
        self.values
            .iter()
            .take_while(|x| x.to_double() > limit)
            .count()
    }

    /// Queues finding `x` so that `a * x` is as close as possible to `b`, and returns
    /// without waiting. Each column of `b` is a problem of its own.
    ///
    /// Unlike [`least_squares`], this works for any `a`. If there are many solutions, it
    /// gives the shortest. Only uses the first [`rank(tolerance)`](Self::rank) values.
    pub fn solve(
        &self,
        blas: &mut Blas<'_>,
        tolerance: f64,
        b: MatRef<'_, T>,
        x: MatMut<'_, T>,
    ) -> Result<()> {
        let ((rows, count), (x_rows, x_count)) = (b.shape(), x.shape());
        if (rows, x_rows, count) != (self.rows, self.cols, x_count) {
            return Err(Error::InvalidSystem(format!(
                "Svd::solve: for a matrix of {}x{}, `b` cannot be {rows}x{count} and `x` \
                 {x_rows}x{x_count}",
                self.rows, self.cols
            )));
        }
        let (k, rank) = (self.values.len(), self.rank(tolerance));
        if x_rows == 0 || count == 0 {
            return Ok(());
        }
        // With no values left, or no equations, the answer is 0. One row of zeros gives
        // that without another case.
        let stream = blas.stream();
        let inverse = |(i, x): (usize, &T::Real)| if i < rank { 1.0 / x.to_double() } else { 0.0 };
        let inverse: Vec<T> = self
            .values
            .iter()
            .enumerate()
            .map(inverse)
            .map(T::from_double)
            .collect();
        if k == 0 {
            let zeros = Buffer::zeroed(stream, x_rows)?;
            let one = Buffer::zeroed(stream, count)?;
            let (zeros, one) = (
                MatRef::new(&zeros, x_rows, 1)?,
                MatRef::new(&one, 1, count)?,
            );
            return blas.gemm(T::from_double(0.0), zeros, one, T::from_double(0.0), x);
        }
        let inverse = Buffer::from_slice(stream, &inverse)?;
        let (one, zero) = (T::from_double(1.0), T::from_double(0.0));
        let mut parts = Buffer::zeroed(stream, len(k, count)?)?;
        let to = MatMut::new(&mut parts, k, count)?;
        blas.gemm(one, MatRef::new(&self.u, rows, k)?.h(), b, zero, to)?;
        let (ki, ci, p) = (int(k)?, int(count)?, parts.as_mut_ptr());
        let left = rb::rocblas_side::rocblas_side_left;
        call(blas, "rocblas_dgmm", |handle| {
            // SAFETY: `parts` is k x count, and there are k values. It may work in place.
            unsafe { T::dgmm(handle, left, ki, ci, p, ki, inverse.as_ptr(), 1, p, ki) }
        })?;
        let v = MatRef::new(&self.v, x_rows, k)?;
        blas.gemm(one, v, MatRef::new(&parts, k, count)?, zero, x)
    }
}

/// The singular values of any matrix, from the largest to the smallest. This waits for
/// the GPU, and leaves `a` as it is. A little faster than [`Svd`].
pub fn singular_values<T: Field>(blas: &mut Blas<'_>, a: MatRef<'_, T>) -> Result<Vec<T::Real>> {
    Ok(decompose(blas, a, false)?.1)
}

type Parts<T> = (Buffer<T>, Vec<<T as Float>::Real>, Buffer<T>);

/// Returns `u`, the values, and `v`. Both matrices are empty without `vectors`.
fn decompose<T: Field>(blas: &mut Blas<'_>, a: MatRef<'_, T>, vectors: bool) -> Result<Parts<T>> {
    let (rows, cols) = a.shape();
    if rows < cols {
        let mut copy = Buffer::zeroed(blas.stream(), 0)?;
        let mut flipped = a.h();
        if flipped.op().is_err() {
            // A transposed view would only be conjugated, so make it an ordinary matrix.
            copy = Buffer::zeroed(blas.stream(), len(rows, cols)?)?;
            add(blas, 1.0, a, 0.0, a, MatMut::new(&mut copy, rows, cols)?)?;
            flipped = MatRef::new(&copy, rows, cols)?.h();
        }
        let (v, values, u) = decompose(blas, flipped, vectors)?;
        drop(copy);
        return Ok((u, values, v));
    }
    let (m, n, stream) = (rows, cols, blas.stream());
    let none = || Buffer::zeroed(stream, 0);
    if n == 0 {
        return Ok((none()?, Vec::new(), none()?));
    }
    let (one, zero) = (T::from_double(1.0), T::from_double(0.0));

    // Scaled to a length of 1, without overflow or underflow on the way.
    let mut q = Buffer::zeroed(stream, len(m, n)?)?;
    add(blas, 1.0, a, 0.0, a, MatMut::new(&mut q, m, n)?)?;
    let (mut length, mut scale) = (blas.nrm2(&q)?.to_double(), 1.0);
    let small = length < T::SMALL_LENGTH;
    if small || length.is_infinite() {
        scale = if small {
            T::LARGE_SCALE
        } else {
            1.0 / T::LARGE_SCALE
        };
        blas.scal(T::from_double(scale), &mut q)?;
        length = blas.nrm2(&q)?.to_double();
    }
    if !length.is_finite() {
        return Err(Error::NoConvergence);
    }
    if length > 0.0 {
        blas.scal(T::from_double(1.0 / length), &mut q)?;
    }

    // With more rows than columns, continue with the triangle of a = q * r.
    let square = if m > n {
        let size = T::ROUNDING / (m as f64 * n as f64).sqrt();
        let noise = noise::matrix::<T>(blas, n, n, size, 1)?;
        for start in (0..m).step_by(n) {
            let rows = n.min(m - start);
            add_in_place(blas, &noise, n, rows, &mut q, start, m)?;
        }
        let r = qr(blas, m, n, &mut q, vectors)?;
        Some(r)
    } else {
        None
    };
    let small = square.as_ref().unwrap_or(&q);
    let x = orthogonal(blas, n, small)?;

    // Its negative, so that the eigenvalues start with the largest value.
    let mut h = Buffer::zeroed(stream, n * n)?;
    let (left, right) = (MatRef::new(&x, n, n)?.h(), MatRef::new(small, n, n)?);
    blas.gemm(one, left, right, zero, MatMut::new(&mut h, n, n)?)?;
    let mut v = Buffer::zeroed(stream, n * n)?;
    let h = MatRef::new(&h, n, n)?;
    add(blas, -0.5, h, -0.5, h.h(), MatMut::new(&mut v, n, n)?)?;
    let to = MatMut::new(&mut v, n, n)?;
    let values = if vectors {
        eigenvectors(blas, to)?
    } else {
        eigenvalues(blas, to)?
    };
    let values = stream.read(&values)?.into_iter();
    let values = values
        .map(|x| T::Real::from_double((-x.to_double()).max(0.0) * length / scale))
        .collect();
    if !vectors {
        return Ok((none()?, values, none()?));
    }

    let mut u = Buffer::zeroed(stream, n * n)?;
    let (left, right) = (MatRef::new(&x, n, n)?, MatRef::new(&v, n, n)?);
    blas.gemm(one, left, right, zero, MatMut::new(&mut u, n, n)?)?;
    if m > n {
        let mut all = Buffer::zeroed(stream, m * n)?;
        let (left, right) = (MatRef::new(&q, m, n)?, MatRef::new(&u, n, n)?);
        blas.gemm(one, left, right, zero, MatMut::new(&mut all, m, n)?)?;
        u = all;
    }
    Ok((u, values, v))
}

/// Finds the orthogonal matrix that is closest to `a`, which is `n` x `n` with a length
/// of at most about 1.
fn orthogonal<T: Field>(blas: &mut Blas<'_>, n: usize, a: &Buffer<T>) -> Result<Buffer<T>> {
    let stream = blas.stream();
    let mut x = Buffer::zeroed(stream, n * n)?;
    stream.copy(a, &mut x)?;
    if iterate(blas, n, &mut x, 0)? {
        return Ok(x);
    }
    // A direction that `a` maps to 0 stays 0. Any direction is right for those, so add
    // noise that is no larger than rounding errors to get one.
    let mut x = noise::matrix(blas, n, n, T::ROUNDING / n as f64, 1)?;
    blas.axpy(T::from_double(1.0), a, &mut x)?;
    if iterate(blas, n, &mut x, 8)? {
        return Ok(x);
    }
    Err(Error::NoConvergence)
}

/// Moves all singular values of `x` to 1, and returns whether that worked. Starts over up
/// to `again` times, which values far below the rounding errors need.
fn iterate<T: Field>(
    blas: &mut Blas<'_>,
    n: usize,
    x: &mut Buffer<T>,
    mut again: usize,
) -> Result<bool> {
    let stream = blas.stream();
    let mut diagonal = vec![T::from_double(0.0); n * n];
    diagonal
        .iter_mut()
        .step_by(n + 1)
        .for_each(|x| *x = T::from_double(1.0));
    let identity = Buffer::from_slice(stream, &diagonal)?;
    let mut next = Buffer::zeroed(stream, n * n)?;

    // All values are assumed to be between this and 1.
    let start = T::ROUNDING / 100.0;
    let mut low = start;
    // How far from 1 a value can be, so that one more step is enough.
    let close = T::ROUNDING.cbrt();
    let mut last = false;
    while !last {
        if low > 1.0 - close {
            // The squares of the values add up to the square of the length.
            let missing = n as f64 - blas.nrm2(&*x)?.to_double().powi(2);
            last = missing.abs() < 2.0 * close;
            if !last && low >= 1.0 - T::ROUNDING {
                // Some were smaller than assumed, and have only grown so far.
                if again == 0 || missing.is_nan() {
                    return Ok(false);
                }
                again -= 1;
                low = if missing.abs() < 0.1 { 0.5 } else { start };
            }
        }
        // Weights that raise the smallest values as much as possible: a value s becomes
        // s * (a + b * s²) / (1 + c * s²). Limited to where `stacked` is accurate, so
        // very small values take another step.
        let from = low.max((T::ROUNDING * 100.0).powf(0.75) * 1.5);
        let l2 = from * from;
        let d = (4.0 * (1.0 - l2) / (l2 * l2)).cbrt();
        let root = (1.0 + d).sqrt();
        let a = root + 0.5 * (8.0 - 4.0 * d + 8.0 * (2.0 - l2) / (l2 * root)).sqrt();
        let b = (a - 1.0).powi(2) / 4.0;
        let c = a + b - 1.0;
        low = (low * (a + b * low * low) / (1.0 + c * low * low)).min(1.0);

        // next = b/c * x + (a - b/c) * x * (1 + c * xᵀx)⁻¹
        stream.copy(x, &mut next)?;
        let (keep, change) = (b / c, a - b / c);
        if c <= 100.0 {
            // 1 + c * xᵀx = z * zᵀ
            let z = gram(blas, n, c, x, None, &identity)?;
            let z = MatRef::new(&z, n, n)?;
            for z in [z.h(), z] {
                let to = MatMut::new(&mut next, n, n)?;
                blas.trsm(Side::Right, Triangle::Lower, T::from_double(1.0), z, to)?;
            }
            blas.scal(T::from_double(change), &mut next)?;
            blas.axpy(T::from_double(keep), &*x, &mut next)?;
        } else {
            // The same from [√c * x; 1] = [q1; q2] * r, which loses no digits.
            let (q1, q2) = stacked(blas, n, c, x, &identity)?;
            let by = T::from_double(change / c.sqrt());
            let (q1, q2) = (MatRef::new(&q1, n, n)?, MatRef::new(&q2, n, n)?.h());
            blas.gemm(
                by,
                q1,
                q2,
                T::from_double(keep),
                MatMut::new(&mut next, n, n)?,
            )?;
        }
        std::mem::swap(x, &mut next);
    }
    Ok(true)
}

/// An orthogonal basis for the columns of `[√c * x; 1]`, as its two halves.
fn stacked<T: Field>(
    blas: &mut Blas<'_>,
    n: usize,
    c: f64,
    x: &Buffer<T>,
    identity: &Buffer<T>,
) -> Result<(Buffer<T>, Buffer<T>)> {
    let stream = blas.stream();
    let mut q1 = Buffer::zeroed(stream, n * n)?;
    let mut q2 = Buffer::zeroed(stream, n * n)?;
    // Two rounds of Cholesky, several times as fast as Householder's method. The second
    // one repairs what the first one loses.
    blas.axpy(T::from_double(c.sqrt()), x, &mut q1)?;
    stream.copy(identity, &mut q2)?;
    for round in 0..2 {
        let z = if round == 0 {
            gram(blas, n, c, x, None, identity)?
        } else {
            gram(blas, n, 1.0, &q1, Some(&q2), identity)?
        };
        for q in [&mut q1, &mut q2] {
            let (z, to) = (MatRef::new(&z, n, n)?.h(), MatMut::new(q, n, n)?);
            blas.trsm(Side::Right, Triangle::Lower, T::from_double(1.0), z, to)?;
        }
    }
    Ok((q1, q2))
}

/// The lower Cholesky factor of `1 + c * xᵀx`, or of `c * xᵀx + yᵀy`.
fn gram<T: Field>(
    blas: &mut Blas<'_>,
    n: usize,
    c: f64,
    x: &Buffer<T>,
    y: Option<&Buffer<T>>,
    identity: &Buffer<T>,
) -> Result<Buffer<T>> {
    let stream = blas.stream();
    let mut z = Buffer::zeroed(stream, n * n)?;
    let one = T::from_double(1.0);
    match y {
        Some(y) => {
            let y = MatRef::new(y, n, n)?;
            blas.gemm(
                one,
                y.h(),
                y,
                T::from_double(0.0),
                MatMut::new(&mut z, n, n)?,
            )?;
        }
        None => stream.copy(identity, &mut z)?,
    }
    let x = MatRef::new(x, n, n)?;
    blas.gemm(T::from_double(c), x.h(), x, one, MatMut::new(&mut z, n, n)?)?;
    match Cholesky::new(blas, MatMut::new(&mut z, n, n)?) {
        // Always positive definite, unless there is a NaN.
        Err(Error::NotPositiveDefinite { .. }) => Err(Error::NoConvergence),
        other => other.map(drop),
    }?;
    Ok(z)
}

/// Splits the `m` x `n` matrix `a`, with `m >= n`, into `q * r`. Returns `r`, and
/// replaces `a` by `q` if `keep` is set.
fn qr<T: Field>(
    blas: &mut Blas<'_>,
    m: usize,
    n: usize,
    a: &mut Buffer<T>,
    keep: bool,
) -> Result<Buffer<T>> {
    let stream = blas.stream();
    let mut tau = Buffer::zeroed(stream, n)?;
    let mut r = Buffer::zeroed(stream, n * n)?;
    let (mi, ni, p, t) = (int(m)?, int(n)?, a.as_mut_ptr(), tau.as_mut_ptr());
    call(blas, "rocsolver_geqrf", |handle| {
        // SAFETY: `a` is m x n without gaps, and there is a `tau` for each column.
        unsafe { T::geqrf(handle, mi, ni, p, mi, t) }
    })?;
    // What is below the diagonal is not part of `r`, so multiply only with the triangle.
    let mut identity = vec![T::from_double(0.0); n * n];
    identity
        .iter_mut()
        .step_by(n + 1)
        .for_each(|x| *x = T::from_double(1.0));
    stream.write(&identity, &mut r)?;
    let (upper, to) = (rb::rocblas_fill::rocblas_fill_upper, r.as_mut_ptr());
    call(blas, "rocblas_trmm", |handle| {
        let (left, one) = (rb::rocblas_side::rocblas_side_left, T::from_double(1.0));
        let op = rb::rocblas_operation::rocblas_operation_none;
        let any = rb::rocblas_diagonal::rocblas_diagonal_non_unit;
        // SAFETY: the triangle is in the first n rows of `a`, and `r` is n x n.
        unsafe {
            T::trmm(
                handle, left, upper, op, any, ni, ni, &one, p, mi, to, ni, to, ni,
            )
        }
    })?;
    if keep {
        call(blas, "rocsolver_orgqr", |handle| {
            // SAFETY: `a` and `tau` are from `geqrf`, with these sizes.
            unsafe { T::orgqr(handle, mi, ni, ni, p, mi, t) }
        })?;
    }
    Ok(r)
}

/// Queues `c = alpha * a + beta * b`.
pub(super) fn add<T: Field>(
    blas: &mut Blas<'_>,
    alpha: f64,
    a: MatRef<'_, T>,
    beta: f64,
    b: MatRef<'_, T>,
    c: MatMut<'_, T>,
) -> Result<()> {
    let (rows, cols) = c.shape();
    assert!(a.shape() == (rows, cols) && b.shape() == (rows, cols));
    let (op_a, op_b) = (a.op()?, b.op()?);
    let [m, n, lda, ldb, ldc] = [int(rows)?, int(cols)?, int(a.ld)?, int(b.ld)?, int(c.ld)?];
    for memory in [a.memory, b.memory, c.memory] {
        memory.use_on(blas.stream())?;
    }
    let (x, y) = (T::from_double(alpha), T::from_double(beta));
    call(blas, "rocblas_geam", |handle| {
        // SAFETY: all are valid matrices of this size on this device. `c` is borrowed
        // mutably, so it does not overlap the others.
        unsafe {
            T::geam(
                handle, op_a, op_b, m, n, &x, a.ptr, lda, &y, b.ptr, ldb, c.ptr, ldc,
            )
        }
    })
}

/// Queues adding the first rows of the `n` x `n` matrix `a` to part of `to`, whose
/// columns are `ld` apart.
fn add_in_place<T: Field>(
    blas: &mut Blas<'_>,
    a: &Buffer<T>,
    n: usize,
    rows: usize,
    to: &mut Buffer<T>,
    start: usize,
    ld: usize,
) -> Result<()> {
    let to = MatMut::with_layout(to, start, rows, n, ld)?;
    let [m, cols, ld] = [int(rows)?, int(n)?, int(ld)?];
    let (none, one) = (
        rb::rocblas_operation::rocblas_operation_none,
        T::from_double(1.0),
    );
    call(blas, "rocblas_geam", |handle| {
        // SAFETY: both are valid matrices with these rows. It may work in place.
        unsafe {
            let (a, to) = (a.as_ptr(), to.ptr);
            T::geam(
                handle, none, none, m, cols, &one, a, cols, &one, to, ld, to, ld,
            )
        }
    })
}

fn len(rows: usize, cols: usize) -> Result<usize> {
    rows.checked_mul(cols).ok_or(Error::SizeOverflow)
}

pub(super) mod sealed {
    use crate::{
        blas::{Complex, functions::functions},
        sys::{rocblas as rb, rocsolver as rs},
    };
    use rb::rocblas_operation as Op;

    pub trait Number: Copy {
        /// The relative rounding error.
        const ROUNDING: f64;
        /// Squares of shorter lengths may lose digits to underflow.
        const SMALL_LENGTH: f64;
        /// Brings the squares of the smallest numbers, and with its inverse those of the
        /// largest, to where they neither underflow nor overflow.
        const LARGE_SCALE: f64;
        /// 2 to the power of this, and its inverse, are normal numbers.
        const LARGEST_POWER: f64;
        fn from_double(x: f64) -> Self {
            Self::from_parts(x, 0.0)
        }
        /// Real numbers ignore `im`.
        fn from_parts(re: f64, im: f64) -> Self;
        fn parts(self) -> (f64, f64);
        /// The real part.
        fn to_double(self) -> f64 {
            self.parts().0
        }
        /// The absolute value.
        fn size(self) -> f64 {
            let (re, im) = self.parts();
            re.hypot(im)
        }
    }
    impl Number for f32 {
        const ROUNDING: f64 = f32::EPSILON as f64;
        const SMALL_LENGTH: f64 = 1.0 / (1u64 << 50) as f64;
        const LARGE_SCALE: f64 = (1u128 << 80) as f64;
        const LARGEST_POWER: f64 = 126.0;
        fn from_parts(re: f64, _: f64) -> Self {
            re as f32
        }
        fn parts(self) -> (f64, f64) {
            (self.into(), 0.0)
        }
    }
    impl Number for f64 {
        const ROUNDING: f64 = f64::EPSILON;
        // 2 to the power of -400 and 600.
        const SMALL_LENGTH: f64 = f64::from_bits((1023 - 400) << 52);
        const LARGE_SCALE: f64 = f64::from_bits((1023 + 600) << 52);
        const LARGEST_POWER: f64 = 1022.0;
        fn from_parts(re: f64, _: f64) -> Self {
            re
        }
        fn parts(self) -> (f64, f64) {
            (self, 0.0)
        }
    }
    impl<T: Number> Number for Complex<T> {
        const ROUNDING: f64 = T::ROUNDING;
        const SMALL_LENGTH: f64 = T::SMALL_LENGTH;
        const LARGE_SCALE: f64 = T::LARGE_SCALE;
        const LARGEST_POWER: f64 = T::LARGEST_POWER;
        fn from_parts(re: f64, im: f64) -> Self {
            Complex::new(T::from_double(re), T::from_double(im))
        }
        fn parts(self) -> (f64, f64) {
            (self.re.to_double(), self.im.to_double())
        }
    }

    functions! { Orthogonal:
        geqrf(m: i32, n: i32, a: *mut Self, lda: i32, tau: *mut Self)
            = rs::rocsolver_sgeqrf, rs::rocsolver_dgeqrf, rs::rocsolver_cgeqrf,
              rs::rocsolver_zgeqrf;
        larfg(n: i32, alpha: *mut Self, x: *mut Self, dx: i32, tau: *mut Self)
            = rs::rocsolver_slarfg, rs::rocsolver_dlarfg, rs::rocsolver_clarfg,
              rs::rocsolver_zlarfg;
        orgqr(m: i32, n: i32, k: i32, a: *mut Self, lda: i32, tau: *mut Self)
            = rs::rocsolver_sorgqr, rs::rocsolver_dorgqr, rs::rocsolver_cungqr,
              rs::rocsolver_zungqr;
        geam(op_a: Op, op_b: Op, m: i32, n: i32, alpha: *const Self, a: *const Self, lda: i32,
              beta: *const Self, b: *const Self, ldb: i32, c: *mut Self, ldc: i32)
            = rb::rocblas_sgeam, rb::rocblas_dgeam, rb::rocblas_cgeam, rb::rocblas_zgeam;
        dgmm(side: rb::rocblas_side, m: i32, n: i32, a: *const Self, lda: i32,
              x: *const Self, step: i32, c: *mut Self, ldc: i32)
            = rb::rocblas_sdgmm, rb::rocblas_ddgmm, rb::rocblas_cdgmm, rb::rocblas_zdgmm;
        symm(side: rb::rocblas_side, part: rb::rocblas_fill, m: i32, n: i32, alpha: *const Self,
              a: *const Self, lda: i32, b: *const Self, ldb: i32, beta: *const Self,
              c: *mut Self, ldc: i32)
            = rb::rocblas_ssymm, rb::rocblas_dsymm, rb::rocblas_chemm, rb::rocblas_zhemm;
        trmm(side: rb::rocblas_side, part: rb::rocblas_fill, op: Op, diagonal: rb::rocblas_diagonal,
              m: i32, n: i32, alpha: *const Self, a: *const Self, lda: i32, b: *const Self,
              ldb: i32, c: *mut Self, ldc: i32)
            = rb::rocblas_strmm, rb::rocblas_dtrmm, rb::rocblas_ctrmm, rb::rocblas_ztrmm;
    }
}
