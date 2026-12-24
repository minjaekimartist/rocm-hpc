//! Protection from wrong results of rocSOLVER.
//!
//! Its reflections stop being orthogonal, without an error, when the square of a
//! column's length underflows. In `f32` that already happens at 1e-20, which the
//! rounding errors of a simple matrix, such as one of equal numbers, can reach. Noise as
//! small as the rounding errors of the largest elements keeps every column above that.
//!
//! For complex numbers, even a column of zeros gives NaN in larger matrices, such as the
//! identity.
//!
//! In rare cases, its search for eigenvectors goes wrong too. That depends on the exact
//! numbers, so other noise helps.

use super::{svd::add, *};
use crate::blas::MatRef;

/// A `rows` x `cols` matrix of random numbers up to `size`. The same `seed` always gives
/// the same ones.
pub(super) fn matrix<T: Field>(
    blas: &Blas<'_>,
    rows: usize,
    cols: usize,
    size: f64,
    seed: u64,
) -> Result<Buffer<T>> {
    let parts = if T::COMPLEX { 2 } else { 1 };
    let mut numbers = numbers(rows * cols * parts, seed).map(|x| x * size);
    let mut next = || numbers.next().unwrap_or(0.0);
    let mut one = || T::from_parts(next(), if T::COMPLEX { next() } else { 0.0 });
    let numbers: Vec<T> = (0..rows * cols).map(|_| one()).collect();
    Buffer::from_slice(blas.stream(), &numbers)
}

/// Random numbers from -1 to 1.
fn numbers(count: usize, seed: u64) -> impl Iterator<Item = f64> {
    let mut state = seed;
    (0..count).map(move |_| {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (state >> 32) as f64 / f64::from(1u32 << 31) - 1.0
    })
}

/// The length of a vector, without squares that could underflow or overflow.
pub(super) fn length<'a, T: Field>(x: impl IntoIterator<Item = &'a T>) -> f64 {
    x.into_iter().map(|x| x.size()).fold(0.0, f64::hypot)
}

/// How many random vectors to try a matrix with. A single one can happen to be at right
/// angles to all that matters.
const TRIES: usize = 8;

/// A symmetric or Hermitian matrix, of which only the lower triangle counts.
pub(super) struct Input<'a, T> {
    a: MatMut<'a, T>,
    original: Buffer<T>,
    /// About the length of the matrix, as a power of 2. `None` if there is nothing to
    /// scale, or a NaN.
    size: Option<f64>,
    /// Whether all elements are 0.
    zero: bool,
    /// `TRIES` random vectors of 1 and -1, and the products of the matrix with them.
    signs: Vec<T>,
    product: Vec<T>,
}

impl<'a, T: Field> Input<'a, T> {
    pub(super) fn new(blas: &mut Blas<'_>, a: MatMut<'a, T>) -> Result<Self> {
        let n = a.rows;
        let stream = blas.stream();
        let mut original = Buffer::zeroed(stream, n * n)?;
        let signs = numbers(n * TRIES, 99).map(|x| T::from_double(x.signum()));
        let signs: Vec<T> = signs.collect();
        let mut product = Buffer::zeroed(stream, n * TRIES)?;
        if n > 0 {
            add(
                blas,
                1.0,
                a.view(),
                0.0,
                a.view(),
                MatMut::new(&mut original, n, n)?,
            )?;
            let x = Buffer::from_slice(stream, &signs)?;
            let (one, zero) = (T::from_double(1.0), T::from_double(0.0));
            let (ni, a, y) = (int(n)?, original.as_ptr(), product.as_mut_ptr());
            call(blas, "rocblas_symm", |handle| {
                let (x, tries) = (x.as_ptr(), TRIES as i32);
                let left = rb::rocblas_side::rocblas_side_left;
                // SAFETY: the matrix is n x n, and the others are n x TRIES.
                unsafe {
                    T::symm(
                        handle, left, LOWER, ni, tries, &one, a, ni, x, ni, &zero, y, ni,
                    )
                }
            })?;
        }
        let product = stream.read(&product)?;
        // For random signs, the length of a product is close to that of the matrix.
        let mut length = length(&product) / (TRIES as f64).sqrt();
        let mut zero = false;
        if length == 0.0 {
            // Either all zeros, or the products happen to cancel out.
            let all = stream.read(&original)?;
            let lower = all.iter().enumerate().filter(|(i, _)| i % n >= i / n);
            length = lower.fold(0.0, |m, (i, x)| {
                let diagonal = i % (n + 1) == 0;
                f64::max(
                    m,
                    if diagonal {
                        x.to_double().abs()
                    } else {
                        x.size()
                    },
                )
            });
            zero = length == 0.0;
        }
        let power = length.log2().round();
        let size = power.clamp(-T::LARGEST_POWER, T::LARGEST_POWER).exp2();
        let usable = length > 0.0 && length.is_finite();
        Ok(Input {
            a,
            original,
            size: usable.then_some(size),
            zero,
            signs,
            product,
        })
    }

    /// If the matrix is 0, writes unit vectors as its eigenvectors, and returns `true`.
    pub(super) fn solve_zero(&mut self, blas: &mut Blas<'_>) -> Result<bool> {
        let n = self.a.rows;
        if self.zero {
            let one = |i| T::from_double(if i % (n + 1) == 0 { 1.0 } else { 0.0 });
            let identity: Vec<T> = (0..n * n).map(one).collect();
            let identity = Buffer::from_slice(blas.stream(), &identity)?;
            let identity = MatRef::new(&identity, n, n)?;
            add(blas, 1.0, identity, 0.0, identity, self.a.reborrow())?;
        }
        Ok(self.zero)
    }

    /// What `prepare` divides by.
    pub(super) fn size(&self) -> f64 {
        self.size.unwrap_or(1.0)
    }

    /// Writes the matrix to where the result belongs, scaled to a length of about 1, and
    /// with noise.
    pub(super) fn prepare(&mut self, blas: &mut Blas<'_>, seed: u64) -> Result<&MatMut<'a, T>> {
        let (n, size) = (self.a.rows, self.size());
        let amount = if self.size.is_some() {
            T::ROUNDING / (n as f64).sqrt()
        } else {
            0.0
        };
        if n > 0 {
            let noise = matrix(blas, n, n, amount, seed)?;
            let (original, noise) = (
                MatRef::new(&self.original, n, n)?,
                MatRef::new(&noise, n, n)?,
            );
            add(blas, 1.0 / size, original, 1.0, noise, self.a.reborrow())?;
        }
        Ok(&self.a)
    }

    /// Whether the values are numbers, unless there was a NaN before.
    pub(super) fn finite(&self, blas: &Blas<'_>, values: &Buffer<T::Real>) -> Result<bool> {
        let values = blas.stream().read(values)?;
        Ok(self.size.is_none() || values.iter().all(|x| x.to_double().is_finite()))
    }

    /// Whether `a`, now with the vectors in its columns, is orthogonal and gives the
    /// products from before. Much faster than checking every element.
    pub(super) fn fits(&self, blas: &mut Blas<'_>, values: &Buffer<T::Real>) -> Result<bool> {
        let Some(size) = self.size else {
            return Ok(true);
        };
        let stream = blas.stream();
        let mut times = |a: MatRef<'_, T>, x: &[T]| -> Result<Vec<T>> {
            let mut y = Buffer::zeroed(stream, x.len())?;
            let n = x.len() / TRIES;
            let x = Buffer::from_slice(stream, x)?;
            let (one, zero) = (T::from_double(1.0), T::from_double(0.0));
            let to = MatMut::new(&mut y, n, TRIES)?;
            blas.gemm(one, a, MatRef::new(&x, n, TRIES)?, zero, to)?;
            stream.read(&y)
        };
        let values = stream.read(values)?;
        let vectors = self.a.view();
        let parts = times(vectors.h(), &self.signs)?;
        let values = values.iter().cycle().map(|x| x.to_double());
        let scaled = parts.iter().zip(values).map(|(x, by)| {
            let (re, im) = x.parts();
            T::from_parts(re * by, im * by)
        });
        let scaled: Vec<T> = scaled.collect();
        let distance = |a: &[T], b: &[T], by: f64| {
            let squares = a.iter().zip(b).map(|(a, b)| {
                let ((a, ai), (b, bi)) = (a.parts(), b.parts());
                (a - b * by).powi(2) + (ai - bi * by).powi(2)
            });
            squares.sum::<f64>().sqrt()
        };
        let limit = 200.0 * T::ROUNDING * (TRIES as f64).sqrt();
        let turned = distance(&times(vectors, &parts)?, &self.signs, 1.0);
        let rebuilt = distance(&times(vectors, &scaled)?, &self.product, 1.0 / size);
        Ok(turned <= limit * (self.a.rows as f64).sqrt() && rebuilt <= limit)
    }
}

/// Powers of 2 that bring each column of `a` to a length of about 1. Multiplying by them
/// loses no digits.
pub(super) fn column_scales<T: Field>(blas: &mut Blas<'_>, a: MatRef<'_, T>) -> Result<Vec<T>> {
    let ((m, n), stream) = (a.shape(), blas.stream());
    // The products with random vectors show the length without squares, which could
    // underflow or overflow.
    let random = matrix::<T>(blas, m, TRIES, 1.0 / (m as f64).sqrt(), 99)?;
    let mut products = Buffer::zeroed(stream, n * TRIES)?;
    let (one, zero) = (T::from_double(1.0), T::from_double(0.0));
    let to = MatMut::new(&mut products, n, TRIES)?;
    blas.gemm(one, a.h(), MatRef::new(&random, m, TRIES)?, zero, to)?;
    let products = stream.read(&products)?;
    let scale = |column: usize| {
        let of_column = products[column..].iter().step_by(n);
        // The random numbers are uniform, with squares of 1/3 on average.
        // Twice that for complex ones, which hardly matters here.
        let length = length(of_column) * (3.0 * m as f64 / TRIES as f64).sqrt();
        if length == 0.0 || !length.is_finite() {
            return one;
        }
        let power = -length.log2().round();
        T::from_double(power.clamp(-T::LARGEST_POWER, T::LARGEST_POWER).exp2())
    };
    Ok((0..n).map(scale).collect())
}
