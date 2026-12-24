//! Products where the summed dimension `k` is much larger than the others, such as inner
//! products of long vectors.
//!
//! rocBLAS chooses kernels for these that can take 100 times too long. This cuts the inputs
//! along `k` into short pieces, multiplies these as a batch, and adds up the results.

use super::{
    Blas, Scalar,
    sealed::{Gemm, Input},
};
use bytemuck::Zeroable;

use crate::{
    Buffer, Stream,
    error::{Result, check_blas},
    sys::rocblas as rb,
};

/// Within these limits, pieces were faster in nearly all measurements.
const LARGEST_RESULT: i64 = 512;
const LEAST_K: i64 = 4096;
const LEAST_RATIO: i64 = 32;

/// Memory for the results of the pieces. Grows when needed.
#[derive(Debug, Default)]
pub(super) struct Workspace {
    parts: Option<Buffer<u8>>,
    /// Vectors of ones, by the type of elements.
    ones: Vec<(u32, usize, Buffer<u8>)>,
}

/// How to cut one product.
#[derive(Debug, Clone, Copy)]
pub(super) struct Plan<T> {
    /// The length of a piece, and how many there are. A shorter one can remain.
    piece: i64,
    count: i64,
    /// Room for `count` results of `m * n` elements.
    parts: *mut T,
    /// `count` ones.
    ones: *const T,
}

/// The length and number of pieces, if they are worth it.
fn pieces(m: i64, n: i64, k: i64) -> Option<(i64, i64)> {
    let large = m.max(n);
    if m.min(n) < 1 || large > LARGEST_RESULT || k < LEAST_K.max(LEAST_RATIO * large) {
        return None;
    }
    // Short ones are the fastest, but not too many of them. The results take at most 1/16 of
    // the memory of the inputs.
    let piece = (k / 2048).clamp(256, 4096).max(8 * large);
    Some((piece, k / piece))
}

impl<T: Scalar> Gemm<T> {
    /// The same product with only a part of `k`, starting at `first`.
    fn part(&self, first: i64, k: i64) -> Self {
        // `k` goes along the columns of `a`, unless it is transposed, and along the rows of `b`.
        let none = rb::rocblas_operation::rocblas_operation_none;
        let input = |x: &Input<T>, along_columns: bool| {
            let step = if along_columns { x.ld } else { 1 };
            Input {
                op: x.op,
                ptr: x.ptr.wrapping_add((first * step) as usize),
                ld: x.ld,
                stride: k * step,
            }
        };
        Gemm {
            a: input(&self.a, self.a.op == none),
            b: input(&self.b, self.b.op != none),
            k,
            ..*self
        }
    }
}

impl Blas<'_> {
    /// How to compute this product in pieces, if that is faster. Can allocate memory, which
    /// waits for the GPU if there was some before.
    pub(super) fn plan<T: Scalar>(&mut self, g: &Gemm<T>) -> Result<Option<Plan<T>>> {
        let (Some(one), 1) = (T::ONE, g.count) else {
            return Ok(None);
        };
        let Some((piece, count)) = pieces(g.m, g.n, g.k) else {
            return Ok(None);
        };
        let bytes = (g.m * g.n * count) as usize * size_of::<T>();
        let space = &mut self.space;
        if space.parts.as_ref().is_none_or(|p| p.len() < bytes) {
            space.parts = None;
            // SAFETY: only written by the pieces, and then read by the sum.
            match unsafe { Buffer::uninit(self.stream.device(), bytes) } {
                Ok(parts) => space.parts = Some(parts),
                // It also works without, only slower.
                Err(_) => return Ok(None),
            }
        }
        let ones = space.ones(self.stream, one, count as usize)?;
        Ok(space.parts.as_mut().map(|parts| Plan {
            piece,
            count,
            parts: parts.as_mut_ptr().cast(),
            ones,
        }))
    }
}

impl Workspace {
    fn ones<T: Scalar>(&mut self, stream: &Stream, one: T, count: usize) -> Result<*const T> {
        let ty = T::DATA.0;
        let known = self.ones.iter().position(|o| o.0 == ty);
        let at = match known {
            Some(at) if self.ones[at].1 >= count => at,
            _ => {
                let count = count.next_power_of_two().max(4096);
                let ones = Buffer::from_slice(stream, bytemuck::cast_slice(&vec![one; count]))?;
                if let Some(at) = known {
                    self.ones.swap_remove(at);
                }
                self.ones.push((ty, count, ones));
                self.ones.len() - 1
            }
        };
        Ok(self.ones[at].2.as_ptr().cast())
    }
}

/// Queues a product with the kernels that rocBLAS chooses, in pieces if there is a plan.
///
/// # Safety
/// As for the rocBLAS function. The plan must be for this product, and its memory still there.
pub(super) unsafe fn compute<T: Scalar>(g: &Gemm<T>, plan: Option<Plan<T>>) -> Result<()> {
    // SAFETY of all calls: the pieces are inside of the inputs, and `plan` made room for their
    // results.
    let whole = |g: &Gemm<T>| check_blas("rocblas_gemm", unsafe { T::gemm(g) });
    let (Some(plan), Some(one)) = (plan, T::ONE) else {
        return whole(g);
    };
    // The types with `ONE` are also those of their factors.
    let one: T::Factor = bytemuck::pod_read_unaligned(bytemuck::bytes_of(&one));
    let zero = T::Factor::zeroed();
    whole(&Gemm {
        beta: zero,
        c: plan.parts,
        ldc: g.m,
        stride_c: g.m * g.n,
        count: plan.count,
        ..g.part(0, plan.piece)
    })?;
    check_blas("rocblas_gemv", unsafe {
        T::add_up(g, plan.parts, plan.ones, plan.count)
    })?;
    let done = plan.piece * plan.count;
    if done < g.k {
        whole(&Gemm {
            beta: one,
            ..g.part(done, g.k - done)
        })?;
    }
    Ok(())
}
