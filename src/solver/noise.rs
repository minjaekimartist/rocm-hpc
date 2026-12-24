//! Protection from wrong results of rocSOLVER.
//!
//! Its reflections stop being orthogonal, without an error, when the square of a
//! column's length underflows. In `f32` that already happens at 1e-20, which the
//! rounding errors of a simple matrix, such as one of equal numbers, can reach. Noise as
//! small as the rounding errors of the largest elements keeps every column above that.
//!
//! In rare cases, its search for eigenvectors goes wrong too. That depends on the exact
//! numbers, so other noise helps.

use super::{svd::add, *};
use crate::blas::MatRef;

/// A `rows` x `cols` matrix of random numbers up to `size`. The same `seed` always gives
/// the same ones.
pub(super) fn matrix<T: Real>(
    blas: &Blas<'_>,
    rows: usize,
    cols: usize,
    size: f64,
    seed: u64,
) -> Result<Buffer<T>> {
    let numbers = numbers(rows * cols, seed).map(|x| T::from_double(x * size));
    Buffer::from_slice(blas.stream(), &numbers.collect::<Vec<_>>())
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
pub(super) fn length(x: impl Iterator<Item = f64>) -> f64 {
    x.fold(0.0, f64::hypot)
}

/// How many random vectors to try a matrix with. A single one can happen to be at right
/// angles to all that matters.
const TRIES: usize = 8;

/// A symmetric matrix, of which only the lower triangle counts.
pub(super) struct Input<'a, T> {
    a: MatMut<'a, T>,
    original: Buffer<T>,
    /// About the length of the matrix, as a power of 2. `None` if there is nothing to
    /// scale, or a NaN.
    size: Option<f64>,
    /// `TRIES` random vectors of 1 and -1, and the products of the matrix with them.
    signs: Vec<f64>,
    product: Vec<f64>,
}

impl<'a, T: Real> Input<'a, T> {
    pub(super) fn new(blas: &mut Blas<'_>, a: MatMut<'a, T>) -> Result<Self> {
        let n = a.rows;
        let stream = blas.stream();
        let mut original = Buffer::zeroed(stream, n * n)?;
        let signs: Vec<f64> = numbers(n * TRIES, 99).map(f64::signum).collect();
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
            let x: Vec<T> = signs.iter().map(|&x| T::from_double(x)).collect();
            let x = Buffer::from_slice(stream, &x)?;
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
        let product: Vec<f64> = stream
            .read(&product)?
            .iter()
            .map(|x| x.to_double())
            .collect();
        // For random signs, the length of a product is close to that of the matrix.
        let length = length(product.iter().copied()) / (TRIES as f64).sqrt();
        let size = length.log2().round().exp2();
        let inverse = T::from_double(1.0 / size).to_double();
        let usable = size > 0.0 && size.is_finite() && inverse.is_finite() && inverse > 0.0;
        Ok(Input {
            a,
            original,
            size: usable.then_some(size),
            signs,
            product,
        })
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

    /// Whether `a`, now with the vectors in its columns, is orthogonal and gives the
    /// products from before. Much faster than checking every element.
    pub(super) fn fits(&self, blas: &mut Blas<'_>, values: &Buffer<T>) -> Result<bool> {
        let Some(size) = self.size else {
            return Ok(true);
        };
        let stream = blas.stream();
        let mut times = |a: MatRef<'_, T>, x: &[f64]| -> Result<Vec<f64>> {
            let x: Vec<T> = x.iter().map(|&x| T::from_double(x)).collect();
            let mut y = Buffer::zeroed(stream, x.len())?;
            let n = x.len() / TRIES;
            let x = Buffer::from_slice(stream, &x)?;
            let (one, zero) = (T::from_double(1.0), T::from_double(0.0));
            let to = MatMut::new(&mut y, n, TRIES)?;
            blas.gemm(one, a, MatRef::new(&x, n, TRIES)?, zero, to)?;
            Ok(stream.read(&y)?.iter().map(|x| x.to_double()).collect())
        };
        let vectors = self.a.view();
        let parts = times(vectors.t(), &self.signs)?;
        let values = stream.read(values)?;
        let values = values.iter().cycle().map(|x| x.to_double());
        let scaled: Vec<f64> = parts.iter().zip(values).map(|(x, by)| x * by).collect();
        let distance = |a: &[f64], b: &[f64], by: f64| {
            let squares = a.iter().zip(b).map(|(a, b)| (a - b * by).powi(2));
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
pub(super) fn column_scales<T: Real>(blas: &mut Blas<'_>, a: MatRef<'_, T>) -> Result<Vec<T>> {
    let ((m, n), stream) = (a.shape(), blas.stream());
    // The products with random vectors show the length without squares, which could
    // underflow or overflow.
    let random = matrix::<T>(blas, m, TRIES, 1.0 / (m as f64).sqrt(), 99)?;
    let mut products = Buffer::zeroed(stream, n * TRIES)?;
    let (one, zero) = (T::from_double(1.0), T::from_double(0.0));
    let to = MatMut::new(&mut products, n, TRIES)?;
    blas.gemm(one, a.t(), MatRef::new(&random, m, TRIES)?, zero, to)?;
    let products = stream.read(&products)?;
    let scale = |column: usize| {
        let of_column = products[column..].iter().step_by(n);
        // The random numbers are uniform, with squares of 1/3 on average.
        let length =
            length(of_column.map(|x| x.to_double())) * (3.0 * m as f64 / TRIES as f64).sqrt();
        if length == 0.0 || !length.is_finite() {
            return one;
        }
        let power = -length.log2().round();
        T::from_double(power.clamp(-T::LARGEST_POWER, T::LARGEST_POWER).exp2())
    };
    Ok((0..n).map(scale).collect())
}
