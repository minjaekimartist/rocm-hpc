//! The LU factorization of one or more matrices of any size.
//!
//! Two of the kernels behind `rocsolver_getrf` have mistakes, in ROCm 7.1:
//!
//! - One for panels skips the best pivot after some row exchanges. Factors are less accurate
//!   then, and matrices with many zeros can even seem to be singular. Not fixed yet in 10.2.
//! - One for small matrices misses a barrier, so more than 64 rows are not safe. Fixed after 7.2.4.
//!
//! The batched version only uses the second one for up to 64 rows. The version with 64-bit sizes
//! uses neither, but is slower. So this uses the first for small matrices, also for a single
//! one, and the second for all others.
//!
//! `bugs/rocsolver-getrf` has the details, and a program that shows it.

use super::*;

/// The largest size for the version with 32-bit sizes. More is not safe, see above.
const SMALL: usize = 64;

/// Factors all of them in place, and waits. Returns the pivots, counted from 1, and for each
/// matrix 0 or the first column without one.
///
/// # Safety
/// The matrices must be valid, on the device of `blas`, ready for its stream, and not overlap.
pub(super) unsafe fn factor<T: Field>(
    blas: &mut Blas<'_>,
    all: &Matrices<T>,
) -> Result<(Buffer<i32>, Vec<usize>)> {
    let len = all.n.checked_mul(all.count).ok_or(Error::SizeOverflow)?;
    let stream = blas.stream();
    let mut pivots = Buffer::<i32>::zeroed(stream, len)?;
    if len == 0 {
        return Ok((pivots, vec![0; all.count]));
    }
    let (n, ld, count) = (int(all.n)?, int(all.ld)?, int(all.count)?);
    let stride = all.stride as i64;
    if all.n <= SMALL {
        let mut info = Buffer::<i32>::zeroed(stream, all.count)?;
        let (p, i) = (pivots.as_mut_ptr(), info.as_mut_ptr());
        // SAFETY: guaranteed by the caller, and there is a pivot for each column of each.
        call(blas, "rocsolver_getrf_strided_batched", |handle| unsafe {
            T::getrf_batch(handle, n, n, all.a, ld, stride, p, n.into(), i, count)
        })?;
        let info = stream.read(&info)?;
        return Ok((pivots, info.into_iter().map(|i| i as usize).collect()));
    }
    let mut wide = Buffer::<i64>::zeroed(stream, len)?;
    let mut info = Buffer::<i64>::zeroed(stream, all.count)?;
    let (p, i) = (wide.as_mut_ptr(), info.as_mut_ptr());
    let (n, ld, count) = (n.into(), ld.into(), count.into());
    // SAFETY: as above.
    call(
        blas,
        "rocsolver_getrf_strided_batched_64",
        |handle| unsafe { T::getrf_wide(handle, n, n, all.a, ld, stride, p, n, i, count) },
    )?;
    // Solving takes 32-bit pivots. They fit, because `n` does.
    let narrow: Vec<i32> = stream.read(&wide)?.into_iter().map(|p| p as i32).collect();
    let pivots = Buffer::from_slice(stream, &narrow)?;
    let info = stream.read(&info)?;
    Ok((pivots, info.into_iter().map(|i| i as usize).collect()))
}
