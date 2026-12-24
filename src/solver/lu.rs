//! The LU factorization of one or more matrices of any size.
//!
//! Two of the kernels behind `rocsolver_getrf` have mistakes, in ROCm 7.1:
//!
//! - One for panels skips the best pivot after some row exchanges. Factors are less accurate
//!   then, and matrices with many zeros can even seem to be singular. Not fixed yet in 10.2.
//! - One for small matrices misses a barrier, so more than 64 rows are not safe. Fixed after 7.2.4.
//!
//! The batched version only uses the second one for up to 64 rows, so this uses it for these,
//! also for a single matrix. `bugs/rocsolver-getrf` has the details, and a program that shows
//! it. The version with 64-bit sizes is right too, but slow.
//!
//! Larger ones are split into halves again and again, down to narrow panels. Kernels in `lu.hip`
//! factor these and exchange rows, and the rest is products from rocBLAS.

use super::*;
use crate::{
    Grid, Kernel, Module, Stream,
    blas::sealed::{Gemm, Input},
};

/// The largest size for rocSOLVER. More is not safe, see above.
const SMALL: usize = 64;

/// The most columns of a panel. `lu.hip` gets it from here.
const WIDTH: usize = 32;

/// The most rows for the first kind of panel, and for the second. There, a thread has few
/// registers, so the second is not for `Complex<f64>`.
const SHORT: usize = 256;
fn medium<T>() -> usize {
    if size_of::<T>() > 8 { SHORT } else { 512 }
}

/// The kernels in `lu.hip`, for one type of elements.
#[derive(Debug, Clone)]
pub(crate) struct Kernels {
    short_panel: Kernel,
    medium_panel: Kernel,
    tall_step: Kernel,
    tall_finish: Kernel,
    exchange: Kernel,
    check_diagonal: Kernel,
}

impl Kernels {
    fn new<T: Field>(stream: &Stream) -> Result<Self> {
        let real = if size_of::<T::Real>() == 8 {
            "-DREAL=double"
        } else {
            "-DREAL=float"
        };
        let width = format!("-DWIDTH={WIDTH}");
        let rows = format!("-DROWS={ROWS}");
        let mut options = vec!["-O3", real, &width, &rows];
        if T::COMPLEX {
            options.push("-DCOMPLEX");
        }
        let (device, source) = (stream.device(), include_str!("lu.hip"));
        let module = match crate::cache_dir() {
            Some(dir) => Module::compile_cached(device, source, &options, dir)?,
            None => Module::compile(device, source, &options)?,
        };
        Ok(Kernels {
            short_panel: module.kernel("short_panel")?,
            medium_panel: module.kernel("medium_panel")?,
            tall_step: module.kernel("tall_step")?,
            tall_finish: module.kernel("tall_finish")?,
            exchange: module.kernel("exchange")?,
            check_diagonal: module.kernel("check_diagonal")?,
        })
    }
}

/// Factors all of them in place, and waits. Returns the pivots, counted from 1, and for each
/// matrix 0 or the first column without one. For a single matrix, one more element is 0 if the
/// diagonal of `u` is ordinary, as [`substitute`] needs it.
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
        return Ok((pivots, vec![0; all.count + 1]));
    }
    let (n, ld, count) = (int(all.n)?, int(all.ld)?, int(all.count)?);
    let stride = all.stride as i64;
    let mut info = Buffer::<i32>::zeroed(stream, all.count + 1)?;
    let (p, i) = (pivots.as_mut_ptr(), info.as_mut_ptr());
    if all.n <= SMALL {
        // SAFETY: guaranteed by the caller, and there is a pivot for each column of each.
        call(blas, "rocsolver_getrf_strided_batched", |handle| unsafe {
            T::getrf_batch(handle, n, n, all.a, ld, stride, p, n.into(), i, count)
        })?;
    } else {
        let known = blas.lu.iter().position(|k| k.0 == T::DATA.0);
        let at = match known {
            Some(at) => at,
            None => {
                blas.lu.push((T::DATA.0, Kernels::new::<T>(stream)?));
                blas.lu.len() - 1
            }
        };
        let kernels = blas.lu[at].1.clone();
        // Three numbers for each pivot.
        let mut moves = Buffer::<[i32; 3]>::zeroed(stream, len)?;
        // For tall panels: the best row of each block for each column, those chosen, and
        // which others are still open.
        let tall = if all.n > medium::<T>() { all.count } else { 0 };
        let blocks = all.n.div_ceil(ROWS as usize) * WIDTH * 2 * size_of::<T::Real>();
        let blocks = blocks.checked_mul(tall).ok_or(Error::SizeOverflow)?;
        let mut found = Buffer::<u8>::zeroed(stream, blocks)?;
        let mut chosen = Buffer::<i32>::zeroed(stream, WIDTH * tall)?;
        let mut open = Buffer::<i32>::zeroed(stream, all.n * tall)?;
        let mut lu = Factoring {
            handle: blas.as_raw(),
            stream,
            kernels,
            all,
            pivots: p,
            info: i,
            moves: moves.as_mut_ptr(),
            found: found.as_mut_ptr() as u64,
            chosen: chosen.as_mut_ptr() as u64,
            open: open.as_mut_ptr() as u64,
        };
        // SAFETY: guaranteed by the caller, and the buffers have room for all matrices.
        unsafe { lu.factor(0, all.n)? };
        if all.count == 1 {
            let args = (all.a as u64, ld, n, i.wrapping_add(1) as u64);
            // SAFETY: the kernel only reads the diagonal, and `info` has one more element.
            unsafe {
                stream.launch(
                    &lu.kernels.check_diagonal,
                    Grid::covering(n as u32, 256),
                    args,
                )?
            };
        }
    }
    let info = stream.read(&info)?;
    Ok((pivots, info.into_iter().map(|i| i as usize).collect()))
}

/// The rows for each block of a tall panel. Few of them spread the work over the whole GPU.
/// `lu.hip` gets it from here.
const ROWS: u32 = 64;

/// What all steps have in common. Every step does the same for each matrix. Its places are
/// inside of the matrices, and sizes fit into i32, because `factor` checked the largest ones.
struct Factoring<'a, 's, T> {
    handle: rb::rocblas_handle,
    stream: &'s Stream,
    kernels: Kernels,
    all: &'a Matrices<T>,
    pivots: *mut i32,
    info: *mut i32,
    moves: *mut [i32; 3],
    found: u64,
    chosen: u64,
    open: u64,
}

/// The larger part first, and as a multiple of the width of a panel.
fn half(n: usize) -> usize {
    n.div_ceil(2 * WIDTH) * WIDTH
}

impl<T: Field> Factoring<'_, '_, T> {
    fn part(&self, row: usize, column: usize) -> *mut T {
        self.all.a.wrapping_add(row + column * self.all.ld)
    }

    /// Queues factoring the columns from `at` to `at + width`, and all rows from `at` on.
    ///
    /// # Safety
    /// For this and all others: the memory must be valid and ready for the stream.
    unsafe fn factor(&mut self, at: usize, width: usize) -> Result<()> {
        let rows = self.all.n - at;
        // SAFETY: guaranteed by the caller, and the parts do not overlap.
        unsafe {
            if width <= WIDTH {
                return self.panel(at, width);
            }
            let left = half(width);
            let (next, right) = (at + left, width - left);
            self.factor(at, left)?;
            self.apply(at, left, next, right)?;
            self.product(
                (next, at),
                (at, next),
                (next, next),
                rows - left,
                right,
                left,
            )?;
            self.factor(next, right)?;
            self.exchange(next, right, at, left, true, false)
        }
    }

    unsafe fn panel(&mut self, at: usize, width: usize) -> Result<()> {
        let (all, s, k) = (self.all, self.stream, &self.kernels);
        let rows = all.n - at;
        let a = self.part(at, at) as u64;
        let (ld, stride) = (all.ld as i32, all.stride as i64);
        let (m, n, offset) = (rows as i32, width as i32, at as i32);
        let (pivots, step) = (self.pivots.wrapping_add(at) as u64, all.n as i32);
        let info = self.info as u64;
        let moves = self.moves.wrapping_add(at) as u64;
        let count = all.count as u32;
        if rows <= medium::<T>() {
            let kernel = if rows <= SHORT {
                &k.short_panel
            } else {
                &k.medium_panel
            };
            let args = (a, ld, stride, m, n, pivots, step, info, offset, moves);
            // SAFETY: the arguments match, and the kernel has a thread for each row.
            return unsafe { s.launch(kernel, Grid::new(count, rows as u32), args) };
        }
        let blocks = (rows as u32).div_ceil(ROWS);
        let search = Grid {
            blocks: [blocks, count, 1],
            block_size: [ROWS, 1, 1],
        };
        let (found, chosen, open) = (self.found, self.chosen, self.open);
        for column in 0..=n {
            let args = (
                a, ld, stride, m, n, column, found, chosen, open, step, info, offset,
            );
            // SAFETY: the arguments match, and there is room for all blocks and matrices.
            unsafe { s.launch(&k.tall_step, search, args)? };
        }
        let args = (n, chosen, pivots, step, offset, moves);
        // SAFETY: as above.
        unsafe {
            s.launch(&k.tall_finish, Grid::new(count, 64), args)?;
            self.exchange(at, width, at, width, true, false)
        }
    }

    /// Queues exchanging rows of other columns like the `width` pivots from `at` on say, and
    /// solving `l * x = b` for their rows with these pivots.
    unsafe fn apply(&mut self, at: usize, width: usize, to: usize, columns: usize) -> Result<()> {
        // SAFETY: guaranteed by the caller.
        unsafe {
            if width <= WIDTH {
                return self.exchange(at, width, to, columns, true, true);
            }
            self.exchange(at, width, to, columns, true, false)?;
            self.solve(at, width, to, columns)
        }
    }

    unsafe fn solve(&mut self, at: usize, width: usize, to: usize, columns: usize) -> Result<()> {
        // SAFETY: guaranteed by the caller.
        unsafe {
            if width <= WIDTH {
                return self.exchange(at, width, to, columns, false, true);
            }
            let top = half(width);
            let (next, rest) = (at + top, width - top);
            self.solve(at, top, to, columns)?;
            self.product((next, at), (at, to), (next, to), rest, columns, top)?;
            self.solve(next, rest, to, columns)
        }
    }

    unsafe fn exchange(
        &mut self,
        at: usize,
        width: usize,
        to: usize,
        columns: usize,
        exchanges: bool,
        solve: bool,
    ) -> Result<()> {
        let all = self.all;
        // Two blocks for each of the GPU's units, if there are enough columns.
        let per_block = (columns * all.count / 240).clamp(8, 64) as u32;
        let grid = Grid {
            blocks: [(columns as u32).div_ceil(per_block), all.count as u32, 1],
            block_size: [64, 1, 1],
        };
        let l = if solve { self.part(at, at) as u64 } else { 0 };
        let moves = if exchanges { self.moves as u64 } else { 0 };
        let args = (
            self.part(0, to) as u64,
            all.ld as i32,
            all.stride as i64,
            columns as i32,
            width as i32,
            moves,
            all.n as i32,
            at as i32,
            l,
            per_block as i32,
        );
        // SAFETY: the arguments match, and the pivots are rows of the matrix.
        unsafe { self.stream.launch(&self.kernels.exchange, grid, args) }
    }

    /// Queues `c -= a * b` for parts that start at these rows and columns.
    unsafe fn product(
        &mut self,
        a: (usize, usize),
        b: (usize, usize),
        c: (usize, usize),
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        let all = self.all;
        let (ld, stride) = (all.ld as i64, all.stride as i64);
        let input = |at: (usize, usize)| Input {
            op: rb::rocblas_operation::rocblas_operation_none,
            ptr: self.part(at.0, at.1).cast_const(),
            ld,
            stride,
        };
        // Complex and real numbers are their own factors.
        let factor = |x: f64| bytemuck::pod_read_unaligned(bytemuck::bytes_of(&T::from_double(x)));
        let g = Gemm::<T> {
            handle: self.handle,
            m: m as i64,
            n: n as i64,
            k: k as i64,
            alpha: factor(-1.0),
            a: input(a),
            b: input(b),
            beta: factor(1.0),
            c: self.part(c.0, c.1),
            ldc: ld,
            stride_c: stride,
            count: all.count as i64,
        };
        let device = self.stream.device();
        // SAFETY: guaranteed by the caller, and `c` does not overlap with the others.
        device.with_current(|| check_blas("rocblas_gemm", unsafe { T::gemm(&g) }))
    }
}
