//! The Cholesky factorization of matrices of any size.
//!
//! `rocsolver_potrf` can give wrong factors when another thread or program uses the GPU, mostly
//! without an error. Up to at least ROCm 7.2.4, its kernel misses a barrier: threads that arrive
//! late take the square root of a diagonal element twice. Only the elements from 65 rows below
//! the diagonal on are computed by threads that can be late, so blocks of up to 64 are safe.
//! This uses it only for these, and combines them with rocBLAS.
//!
//! `bugs/rocsolver-potrf` has the details, and a program that shows it.

use super::*;

/// The largest size to use rocSOLVER for. More is not safe, see above.
const BLOCK: usize = 64;

/// One or more matrices of the same size. Only their lower triangles count.
pub(super) struct Matrices<T> {
    pub a: *mut T,
    pub n: usize,
    pub ld: usize,
    /// From one matrix to the next.
    pub stride: usize,
    pub count: usize,
}

/// Factors all of them in place, and waits. Returns 0 for each matrix that is positive definite,
/// and for others the size of the first leading part that is not.
///
/// # Safety
/// The matrices must be valid, on the device of `blas`, ready for its stream, and not overlap.
pub(super) unsafe fn factor<T: Field>(
    blas: &mut Blas<'_>,
    all: &Matrices<T>,
) -> Result<Vec<usize>> {
    if all.n == 0 || all.count == 0 {
        return Ok(vec![0; all.count]);
    }
    for size in [all.n, all.ld, all.count] {
        int(size)?;
    }
    let stream = blas.stream();
    let blocks = all.n.div_ceil(BLOCK);
    let len = blocks.checked_mul(all.count).ok_or(Error::SizeOverflow)?;
    let mut info = Buffer::<i32>::zeroed(stream, len)?;
    // SAFETY: guaranteed by the caller, and there is an `info` for each block of each matrix.
    unsafe { split(blas, all, 0, all.n, info.as_mut_ptr())? };
    let info = stream.read(&info)?;
    // After the first problem in a matrix, its other blocks are meaningless.
    let first = |matrix: usize| {
        let mut sizes = info[matrix..].iter().step_by(all.count).enumerate();
        sizes.find_map(|(block, &size)| (size != 0).then_some(block * BLOCK + size as usize))
    };
    Ok((0..all.count).map(|m| first(m).unwrap_or(0)).collect())
}

/// Queues factoring the part with `n` rows and columns that starts at `at` on the diagonal.
/// `at` is a multiple of `BLOCK`.
///
/// # Safety
/// As for `factor`. `info` needs an element for each block of each matrix.
unsafe fn split<T: Field>(
    blas: &mut Blas<'_>,
    all: &Matrices<T>,
    at: usize,
    n: usize,
    info: *mut i32,
) -> Result<()> {
    // These fit, because `factor` checked the largest ones.
    let (ld, stride, count) = (all.ld as i32, all.stride as i64, all.count as i32);
    // SAFETY of all pointers: these parts are inside of each matrix.
    let part = |row: usize, col: usize| unsafe { all.a.add(row + col * all.ld) };
    if n <= BLOCK {
        return call(blas, "rocsolver_potrf_strided_batched", |handle| unsafe {
            let info = info.add(at / BLOCK * all.count);
            T::potrf_batch(
                handle,
                LOWER,
                n as i32,
                part(at, at),
                ld,
                stride,
                info,
                count,
            )
        });
    }
    //     [a11    ]   [l11    ]   [l11ᴴ l21ᴴ]
    //     [a21 a22] = [l21 l22] * [     l22ᴴ]
    // Halves need the fewest and largest products. But for a batch, rocBLAS solves triangles
    // of more than 64 columns one matrix after another.
    let k = if all.count == 1 {
        n.div_ceil(BLOCK) / 2 * BLOCK
    } else {
        BLOCK
    };
    let (next, rest) = (at + k, n - k);
    let (ki, ri) = (k as i32, rest as i32);
    let (one, minus, plus) = (
        T::from_double(1.0),
        T::Real::from_double(-1.0),
        T::Real::from_double(1.0),
    );
    // SAFETY: as above, and the parts do not overlap.
    unsafe {
        split(blas, all, at, k, info)?;
        call(blas, "rocblas_trsm_strided_batched", |handle| {
            T::trsm_batch(
                handle,
                rb::rocblas_side::rocblas_side_right,
                LOWER,
                rb::rocblas_operation::rocblas_operation_conjugate_transpose,
                rb::rocblas_diagonal::rocblas_diagonal_non_unit,
                ri,
                ki,
                &one,
                part(at, at),
                ld,
                stride,
                part(next, at),
                ld,
                stride,
                count,
            )
        })?;
        call(blas, "rocblas_herk_strided_batched", |handle| {
            T::herk_batch(
                handle,
                LOWER,
                rb::rocblas_operation::rocblas_operation_none,
                ri,
                ki,
                &minus,
                part(next, at),
                ld,
                stride,
                &plus,
                part(next, next),
                ld,
                stride,
                count,
            )
        })?;
        split(blas, all, next, rest, info)
    }
}
