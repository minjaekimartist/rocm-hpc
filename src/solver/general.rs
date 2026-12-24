//! Eigenvalues of non-symmetric matrices. rocSOLVER 3.31 has no routine for them.
//!
//! First, reflectors bring the matrix into Hessenberg form: zero below the first subdiagonal.
//! They come in panels, like in LAPACK's `gehrd`, all on the GPU.
//!
//! Then the QR algorithm of `schur.rs` finds the eigenvalues. Bulges move along the diagonal
//! in windows, on the CPU. What a window's reflectors do to the rest of the matrix is a product
//! with a small matrix, on the GPU. That is most of the work. The GPU first updates what the next
//! window needs, and then the rest, while the CPU already works on that window.
//!
//! For eigenvectors, both also change the rest of the matrix, and collect all reflectors in `q`. Then
//! `a = q * t * q^H`, where `t` is triangular. The GPU solves for the vectors of `t`, a block of
//! rows after the other, and multiplies them by `q`.

use super::{
    schur::{self, Found, Shifts, Square, Window},
    *,
};
use crate::{
    Event, Grid, HostBuffer, Kernel, Module, Stream,
    blas::sealed::{Gemm, Input},
};
use std::ops::Range;

const NONE: rb::rocblas_operation = rb::rocblas_operation::rocblas_operation_none;
const ADJOINT: rb::rocblas_operation = rb::rocblas_operation::rocblas_operation_conjugate_transpose;

/// The columns of a panel. `general.hip` gets it from here.
const WIDTH: usize = 32;
/// Matrices of up to this size are left to the CPU, and also parts of others.
const SMALL: usize = 300;
/// The rows that are solved at once for eigenvectors, with a thread each.
const BLOCK: usize = 64;

/// The kernels in `general.hip`, for one type of elements.
#[derive(Debug, Clone)]
pub(crate) struct Kernels {
    copy: Kernel,
    band: Kernel,
    tile_sums: Kernel,
    add_tiles: Kernel,
    rescale: Kernel,
    take_reflector: Kernel,
    times_t: Kernel,
    add_to_t: Kernel,
    identity: Kernel,
    solve_vectors: Kernel,
    finish_vectors: Kernel,
}

impl Kernels {
    fn new<T: Field>(stream: &Stream) -> Result<Self> {
        let real = if size_of::<T::Real>() == 8 {
            "-DREAL=double"
        } else {
            "-DREAL=float"
        };
        let width = format!("-DWIDTH={WIDTH}");
        let block = format!("-DBLOCK={BLOCK}");
        let mut options = vec!["-O3", real, &width, &block];
        if T::COMPLEX {
            options.push("-DCOMPLEX");
        }
        let (device, source) = (stream.device(), include_str!("general.hip"));
        let module = match crate::cache_dir() {
            Some(dir) => Module::compile_cached(device, source, &options, dir)?,
            None => Module::compile(device, source, &options)?,
        };
        Ok(Kernels {
            copy: module.kernel("copy")?,
            band: module.kernel("band")?,
            tile_sums: module.kernel("tile_sums")?,
            add_tiles: module.kernel("add_tiles")?,
            rescale: module.kernel("rescale")?,
            take_reflector: module.kernel("take_reflector")?,
            times_t: module.kernel("times_t")?,
            add_to_t: module.kernel("add_to_t")?,
            identity: module.kernel("identity")?,
            solve_vectors: module.kernel("solve_vectors")?,
            finish_vectors: module.kernel("finish_vectors")?,
        })
    }
}

/// The eigenvalues of any square matrix, in no particular order. This waits for the GPU, and
/// also uses the CPU. Overwrites `a`.
///
/// They are complex numbers, also for a real matrix. There, those that are not real come in pairs
/// `x + iy` and `x - iy`, one after the other.
///
/// For a symmetric or Hermitian matrix, [`eigenvalues`] is much faster and more accurate.
///
/// Returns [`Error::NoConvergence`] if `a` contains NaN or infinity.
///
/// ```no_run
/// # use hpc::{*, blas::*, solver::*};
/// # fn main() -> Result<()> {
/// # let stream = Stream::new(Device::first_discrete()?)?;
/// let mut blas = Blas::new(&stream)?;
/// // Turns vectors by 90 degrees, so none of them keeps its direction.
/// let mut a = Buffer::from_slice(&stream, &[0.0f64, 1.0, -1.0, 0.0])?;
/// let values = general_eigenvalues(&mut blas, MatMut::new(&mut a, 2, 2)?)?;
/// // i and -i
/// # Ok(())
/// # }
/// ```
pub fn general_eigenvalues<T: Field>(
    blas: &mut Blas<'_>,
    a: MatMut<'_, T>,
) -> Result<Vec<Complex<T::Real>>> {
    T::general_eigenvalues(blas, a)
}

/// Eigenvalues with their eigenvectors, from [`general_eigenvectors`].
#[derive(Debug)]
pub struct GeneralEigenvectors<R> {
    /// As from [`general_eigenvalues`].
    pub values: Vec<Complex<R>>,
    /// As many rows and columns as the matrix, column by column. Column `i` belongs to value `i`,
    /// and has length 1.
    pub vectors: Buffer<Complex<R>>,
}

/// Like [`general_eigenvalues`], and also finds the eigenvectors: `a * v = value * v`. Overwrites `a`.
///
/// Unlike for a symmetric matrix, they are not at right angles to each other. Some matrices have fewer
/// different eigenvectors than rows. Then several columns are nearly or exactly the same.
///
/// Needs memory on the GPU for four more matrices like `a`, or three if it is complex.
///
/// ```no_run
/// # use hpc::{*, blas::*, solver::*};
/// # fn main() -> Result<()> {
/// # let stream = Stream::new(Device::first_discrete()?)?;
/// let mut blas = Blas::new(&stream)?;
/// // Column by column: [1 2; 0 3]
/// let mut a = Buffer::from_slice(&stream, &[1.0f64, 0.0, 2.0, 3.0])?;
/// let found = general_eigenvectors(&mut blas, MatMut::new(&mut a, 2, 2)?)?;
/// // 1 with (1, 0), and 3 with (0.707, 0.707)
/// let vectors = stream.read(&found.vectors)?;
/// # Ok(())
/// # }
/// ```
pub fn general_eigenvectors<T: Field>(
    blas: &mut Blas<'_>,
    a: MatMut<'_, T>,
) -> Result<GeneralEigenvectors<T::Real>> {
    T::general_eigenvectors(blas, a)
}

pub(super) mod sealed {
    use super::*;

    /// Leads to the functions for one type. Bounds on the numbers of `schur.rs` would bring all of their
    /// functions to everyone who uses [`Field`].
    pub trait General: Float {
        fn general_eigenvalues(
            blas: &mut Blas<'_>,
            a: MatMut<'_, Self>,
        ) -> Result<Vec<Complex<Self::Real>>>;
        fn general_eigenvectors(
            blas: &mut Blas<'_>,
            a: MatMut<'_, Self>,
        ) -> Result<GeneralEigenvectors<Self::Real>>;
    }
    macro_rules! general {
        ($($t:ty),*) => {$(
            impl General for $t {
                fn general_eigenvalues(
                    blas: &mut Blas<'_>,
                    a: MatMut<'_, Self>,
                ) -> Result<Vec<Complex<Self::Real>>> {
                    Ok(find("general_eigenvalues", blas, a, false)?.values)
                }
                fn general_eigenvectors(
                    blas: &mut Blas<'_>,
                    a: MatMut<'_, Self>,
                ) -> Result<GeneralEigenvectors<Self::Real>> {
                    find("general_eigenvectors", blas, a, true)
                }
            }
        )*};
    }
    general!(f32, f64, Complex<f32>, Complex<f64>);
}

/// The elements of a matrix, for both the GPU and the CPU.
trait Item: Field + schur::Element<R = <Self as Float>::Real> {}
impl<T: Field + schur::Element<R = <T as Float>::Real>> Item for T {}

type Vectors<T> = Buffer<Complex<<T as Float>::Real>>;

/// The vectors are empty if they are not wanted.
fn find<T: Item>(
    what: &str,
    blas: &mut Blas<'_>,
    a: MatMut<'_, T>,
    vectors: bool,
) -> Result<GeneralEigenvectors<T::Real>> {
    let n = square(what, &a)? as usize;
    int(a.ld)?;
    a.memory.use_on(blas.stream())?;
    let stream = blas.stream();
    // A square matrix, or nothing.
    let len = if vectors {
        n.checked_mul(n).ok_or(Error::SizeOverflow)?
    } else {
        0
    };
    if n == 0 {
        return Ok(GeneralEigenvectors {
            values: Vec::new(),
            vectors: Buffer::zeroed(stream, 0)?,
        });
    }
    let known = blas.general.iter().position(|k| k.0 == T::DATA.0);
    let at = match known {
        Some(at) => at,
        None => {
            blas.general.push((T::DATA.0, Kernels::new::<T>(stream)?));
            blas.general.len() - 1
        }
    };
    let kernels = blas.general[at].1.clone();
    let largest = room(n);
    let mut q = Buffer::<T>::zeroed(stream, len)?;
    let mut work = Work {
        handle: blas.as_raw(),
        stream,
        kernels,
        a: a.ptr,
        ld: a.ld,
        n,
        q: vectors.then_some(q.as_mut_ptr()),
        down: HostBuffer::zeroed(largest * largest)?,
        up: [
            HostBuffer::zeroed(2 * largest * largest)?,
            HostBuffer::zeroed(2 * largest * largest)?,
        ],
        turn: 0,
        band: HostBuffer::zeroed(3 * n)?,
        element: HostBuffer::zeroed(1)?,
        event: Event::new(stream.device())?,
    };
    let Some((power, powers)) = work.balance()? else {
        // Any vectors will do.
        let one = Complex::new(T::Real::from_double(1.0), T::Real::from_double(0.0));
        let all: Vec<_> = (0..len)
            .map(|i| if i % (n + 1) == 0 { one } else { zero() })
            .collect();
        return Ok(GeneralEigenvectors {
            values: vec![zero(); n],
            vectors: Buffer::from_slice(stream, &all)?,
        });
    };
    if n > SMALL {
        work.reduce()?;
    }
    let mut values = work.values()?;
    let vectors = if vectors {
        work.vectors(&values, &powers)?
    } else {
        Buffer::zeroed(stream, 0)?
    };
    let scale = |x: T::Real| {
        let powers = power.map(|p| f64::from(p).exp2());
        T::Real::from_double(x.to_double() * powers[0] * powers[1])
    };
    for value in &mut values {
        *value = Complex::new(scale(value.re), scale(value.im));
    }
    Ok(GeneralEigenvectors { values, vectors })
}

/// The most rows of a window for a matrix of size `n`.
fn room(n: usize) -> usize {
    if n <= SMALL {
        return n;
    }
    let (shifts, window) = schur::plan(n);
    SMALL.max(reach(shifts / 2)).max(2 * window)
}

/// The rows of the windows that `count` bulges move through.
fn reach(count: usize) -> usize {
    6 * count + 64
}

fn zero<R: Number>() -> Complex<R> {
    Complex::new(R::from_double(0.0), R::from_double(0.0))
}

fn stuck(_: schur::Stuck) -> Error {
    Error::NoConvergence
}

/// A matrix on the GPU, and memory of the CPU that both use to exchange parts of it.
struct Work<'s, T: Item> {
    handle: rb::rocblas_handle,
    stream: &'s Stream,
    kernels: Kernels,
    a: *mut T,
    ld: usize,
    n: usize,
    /// For eigenvectors: the product of all reflectors, with columns that are `n` apart.
    q: Option<*mut T>,
    /// The last window from the GPU.
    down: HostBuffer<T>,
    /// The last two windows for it, and their reflectors.
    up: [HostBuffer<T>; 2],
    turn: usize,
    band: HostBuffer<T>,
    element: HostBuffer<T>,
    event: Event,
}

impl<T: Item> Drop for Work<'_, T> {
    fn drop(&mut self) {
        // After an error, the GPU could still use the memory of the CPU.
        let _ = self.stream.synchronize();
    }
}

impl<T: Item> Work<'_, T> {
    fn part(&self, row: usize, column: usize) -> *mut T {
        self.a.wrapping_add(row + column * self.ld)
    }

    /// Queues copying a part of a matrix.
    ///
    /// # Safety
    /// Both have to be valid for these sizes, and stay so until it is done.
    unsafe fn copy(
        &self,
        (from, ld_from): (*const T, usize),
        (to, ld_to): (*mut T, usize),
        rows: usize,
        columns: usize,
    ) -> Result<()> {
        if rows == 0 || columns == 0 {
            return Ok(());
        }
        let grid = Grid {
            blocks: [(rows as u32).div_ceil(256), (columns as u32).div_ceil(4), 1],
            block_size: [256, 1, 1],
        };
        let (rows, columns) = (rows as i32, columns as i32);
        let args = (
            from as u64,
            ld_from as i32,
            to as u64,
            ld_to as i32,
            rows,
            columns,
        );
        // SAFETY: guaranteed by the caller.
        unsafe { self.stream.launch(&self.kernels.copy, grid, args) }
    }

    /// Queues `c = alpha * a * b + beta * c`, where `c` has `m` rows and `n` columns.
    ///
    /// # Safety
    /// All have to be valid for these sizes and the stream, and `c` must not overlap with others.
    #[allow(clippy::too_many_arguments)]
    unsafe fn product(
        &self,
        alpha: f64,
        (op_a, a, lda): (rb::rocblas_operation, *const T, usize),
        (op_b, b, ldb): (rb::rocblas_operation, *const T, usize),
        beta: f64,
        (c, ldc): (*mut T, usize),
        [m, n, k]: [usize; 3],
    ) -> Result<()> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        let input = |op, ptr, ld: usize| Input {
            op,
            ptr,
            ld: ld as i64,
            stride: 0,
        };
        // Complex and real numbers are their own factors.
        let factor = |x: f64| bytemuck::pod_read_unaligned(bytemuck::bytes_of(&T::from_double(x)));
        let g = Gemm::<T> {
            handle: self.handle,
            m: m as i64,
            n: n as i64,
            k: k as i64,
            alpha: factor(alpha),
            a: input(op_a, a, lda),
            b: input(op_b, b, ldb),
            beta: factor(beta),
            c,
            ldc: ldc as i64,
            stride_c: 0,
            count: 1,
        };
        let device = self.stream.device();
        // SAFETY: guaranteed by the caller.
        device.with_current(|| check_blas("rocblas_gemm", unsafe { T::gemm(&g) }))
    }

    /// Reads the diagonal and the elements next to it.
    fn read_band(&mut self) -> Result<()> {
        let to = self.band.as_mut_ptr() as u64;
        let args = (self.a as u64, self.ld as i32, self.n as i32, to);
        let grid = Grid::covering(self.n as u32, 256);
        // SAFETY: the matrix has this size, and there are three elements for each row.
        unsafe { self.stream.launch(&self.kernels.band, grid, args)? };
        self.stream.synchronize()
    }

    /// Scales the matrix, such that its largest elements are around 1, and rows and columns are
    /// of similar size. Returns two powers of 2 that undo the first, and those of all rows, or `None` if
    /// all are zero.
    fn balance(&mut self) -> Result<Option<([i32; 2], Vec<i32>)>> {
        let (n, stream) = (self.n, self.stream);
        let tiles = n.div_ceil(64);
        let mut sums = Buffer::<f64>::zeroed(stream, 2 * tiles * n)?;
        let mut both = Buffer::<f64>::zeroed(stream, 2 * n)?;
        let mut undo = [0, 0];
        let mut total = vec![0; n];
        for round in 0..20 {
            let grid = Grid {
                blocks: [tiles as u32, tiles as u32, 1],
                block_size: [64, 1, 1],
            };
            let (rows, count) = (n as i32, tiles as i32);
            let to = sums.as_mut_ptr() as u64;
            let args = (self.a as u64, self.ld as i32, rows, count, to);
            // SAFETY: there is room for one sum per row and tile, and for the columns.
            unsafe {
                stream.launch(&self.kernels.tile_sums, grid, args)?;
                let grid = Grid::covering(2 * n as u32, 256);
                let args = (&sums, rows, count, &mut both);
                stream.launch(&self.kernels.add_tiles, grid, args)?;
            }
            let all = stream.read(&both)?;
            let (rows, columns) = all.split_at(n);
            let powers = schur::balance(rows, columns);
            let mut power = 0;
            if round == 0 {
                self.read_band()?;
                let diagonal = self.band.iter().step_by(3);
                let diagonal =
                    diagonal.map(|x| x.re().to_double().abs() + x.im().to_double().abs());
                let sizes = rows.iter().map(|x| x * 60f64.exp2()).chain(diagonal);
                // Keeps NaN.
                let largest = sizes.fold(0.0f64, |m, x| if x <= m || m.is_nan() { m } else { x });
                if largest == 0.0 {
                    return Ok(None);
                }
                if !largest.is_finite() {
                    return Err(Error::NoConvergence);
                }
                power = -(largest.log2().floor() as i32);
                // In two steps, because 2 to this power may be too large.
                undo = [-power / 2, -power - -power / 2];
            } else if powers.is_none() {
                break;
            }
            let powers = powers.unwrap_or_else(|| vec![0; n]);
            for (total, power) in total.iter_mut().zip(&powers) {
                *total += power;
            }
            let powers = Buffer::from_slice(stream, &powers)?;
            let grid = Grid {
                blocks: [(n as u32).div_ceil(256), (n as u32).div_ceil(16), 1],
                block_size: [256, 1, 1],
            };
            let args = (self.a as u64, self.ld as i32, n as i32, &powers, power);
            // SAFETY: the matrix has this size, and there is a power for each row.
            unsafe { stream.launch(&self.kernels.rescale, grid, args)? };
        }
        Ok(Some((undo, total)))
    }

    /// Queues the reduction to Hessenberg form.
    fn reduce(&mut self) -> Result<()> {
        let (n, stream) = (self.n, self.stream);
        let mut v = Buffer::<T>::zeroed(stream, n * WIDTH)?;
        let mut w = Buffer::<T>::zeroed(stream, n * WIDTH)?;
        let mut t = Buffer::<T>::zeroed(stream, WIDTH * WIDTH)?;
        let mut x = Buffer::<T>::zeroed(stream, WIDTH)?;
        let mut tau = Buffer::<T>::zeroed(stream, 1)?;
        let mut space = Buffer::<T>::zeroed(stream, n * WIDTH)?;
        let wanted = if self.q.is_some() { n * WIDTH } else { 0 };
        let mut y = Buffer::<T>::zeroed(stream, wanted)?;
        let y = y.as_mut_ptr();
        let (v, w, t) = (v.as_mut_ptr(), w.as_mut_ptr(), t.as_mut_ptr());
        let (x, tau, space) = (x.as_mut_ptr(), tau.as_mut_ptr(), space.as_mut_ptr());
        let (one, minus, zero) = (
            T::from_double(1.0),
            T::from_double(-1.0),
            T::from_double(0.0),
        );
        let (handle, ld) = (self.handle, self.ld);
        let device = stream.device();
        let all = Grid::covering(n as u32, 256);
        let small = Grid::new(1, WIDTH as u32);
        // `y = alpha * op(a) * x + beta * y`
        let gemv = |op,
                    [rows, columns]: [usize; 2],
                    alpha: &T,
                    a: *const T,
                    lda: usize,
                    x: *const T,
                    beta: &T,
                    y: *mut T| {
            if rows == 0 || columns == 0 {
                return Ok(());
            }
            let (m, n, lda) = (rows as i64, columns as i64, lda as i64);
            // SAFETY: only called below, with parts of the matrix and the buffers above.
            device.with_current(|| {
                check_blas("rocblas_gemv", unsafe {
                    T::gemv(handle, op, m, n, alpha, a, lda, x, 1, beta, y, 1)
                })
            })
        };
        let mut first = 0;
        while first + 2 < n {
            let width = WIDTH.min(n - 2 - first);
            for k in 0..width {
                let column = first + k;
                let (to, below) = (self.part(0, column), column + 1);
                // The rows from `first + 1` on are those of all reflectors in this panel.
                let top = first + 1;
                let from_top = |p: *mut T| p.wrapping_add(top);
                if k > 0 {
                    // What the last ones do to this column, from the right, and from the left.
                    gemv(NONE, [n, k], &minus, w, n, x, &one, to)?;
                    let (vt, bt) = (from_top(v), from_top(to));
                    gemv(ADJOINT, [n - top, k], &one, vt, n, bt, &zero, x)?;
                    // SAFETY: all have these sizes.
                    unsafe {
                        let args = (t as u64, x as u64, k as i32);
                        stream.launch(&self.kernels.times_t, small, args)?;
                    }
                    gemv(NONE, [n - top, k], &minus, vt, n, x, &one, bt)?;
                }
                let new = v.wrapping_add(k * n);
                device.with_current(|| {
                    let (alpha, rest) = (to.wrapping_add(below), to.wrapping_add(below + 1));
                    // SAFETY: these are the elements below the diagonal.
                    check_blas("rocsolver_larfg", unsafe {
                        T::larfg(handle, (n - below) as i32, alpha, rest, 1, tau)
                    })
                })?;
                // SAFETY: both have `n` rows.
                unsafe {
                    let args = (to as u64, new as u64, below as i32, n as i32);
                    stream.launch(&self.kernels.take_reflector, all, args)?;
                }
                let (tail, start) = (self.part(0, below), new.wrapping_add(below));
                let product = w.wrapping_add(k * n);
                gemv(NONE, [n, n - below], &one, tail, ld, start, &zero, product)?;
                let vb = v.wrapping_add(below);
                gemv(ADJOINT, [n - below, k], &one, vb, n, start, &zero, x)?;
                // SAFETY: `t` and `x` have room, and `v` has a row `below`.
                unsafe {
                    let (k, row) = (k as i32, v.wrapping_add(below) as u64);
                    let args = (t as u64, x as u64, tau as u64, k, row, n as i32);
                    stream.launch(&self.kernels.add_to_t, small, args)?;
                }
            }
            if let Some(q) = self.q {
                let (qt, vt) = (q.wrapping_add((first + 1) * n), v.wrapping_add(first + 1));
                let columns = n - first - 1;
                if first == 0 {
                    let args = (q as u64, n as i32);
                    // SAFETY: it has `n` rows and columns.
                    unsafe { stream.launch(&self.kernels.identity, all, args)? };
                }
                // SAFETY: all have these sizes.
                unsafe {
                    self.product(
                        1.0,
                        (NONE, qt, n),
                        (NONE, vt, n),
                        0.0,
                        (space, n),
                        [n, width, columns],
                    )?;
                    self.product(
                        1.0,
                        (NONE, space, n),
                        (NONE, t, WIDTH),
                        0.0,
                        (y, n),
                        [n, width, width],
                    )?;
                    self.product(
                        -1.0,
                        (NONE, y, n),
                        (ADJOINT, vt, n),
                        1.0,
                        (qt, n),
                        [n, columns, width],
                    )?;
                }
            }
            // The same for the columns after the panel.
            let next = first + width;
            let (rest, top) = (n - next, first + 1);
            let (vt, vn) = (v.wrapping_add(top), v.wrapping_add(next));
            let to = self.part(0, next);
            // SAFETY: all parts are inside of the matrix and the buffers.
            unsafe {
                self.product(
                    1.0,
                    (NONE, w, n),
                    (NONE, t, WIDTH),
                    0.0,
                    (space, n),
                    [n, width, width],
                )?;
                self.product(
                    -1.0,
                    (NONE, space, n),
                    (ADJOINT, vn, n),
                    1.0,
                    (to, ld),
                    [n, rest, width],
                )?;
                let to = self.part(top, next);
                self.product(
                    1.0,
                    (ADJOINT, vt, n),
                    (NONE, to, ld),
                    0.0,
                    (space, WIDTH),
                    [width, rest, n - top],
                )?;
                // `w` is not needed any more.
                self.product(
                    1.0,
                    (NONE, vt, n),
                    (ADJOINT, t, WIDTH),
                    0.0,
                    (w, n),
                    [n - top, width, width],
                )?;
                self.product(
                    -1.0,
                    (NONE, w, n),
                    (NONE, space, WIDTH),
                    1.0,
                    (to, ld),
                    [n - top, rest, width],
                )?;
            }
            first = next;
        }
        Ok(())
    }

    /// Queues reading the window with these rows and columns.
    fn fetch(&mut self, at: Range<usize>) -> Result<()> {
        let (from, size) = (self.part(at.start, at.start), at.len());
        let to = self.down.as_mut_ptr();
        // SAFETY: there is room for the largest window.
        unsafe { self.copy((from, self.ld), (to, size), size, size)? };
        self.event.record_on(self.stream)
    }

    /// Waits for it.
    fn fetched(&self, size: usize) -> Result<Square<T>> {
        self.event.synchronize()?;
        let mut window = Square::zero(size);
        let columns = window.data.chunks_exact_mut(window.ld);
        for (to, column) in columns.zip(self.down.chunks_exact(size)) {
            to[..size].copy_from_slice(column);
        }
        Ok(window)
    }

    /// Queues replacing the window at `at`, and copying its reflectors to `z`.
    fn send(&mut self, at: usize, window: &Square<T>, all: &Square<T>, z: *mut T) -> Result<()> {
        let size = window.n;
        self.turn ^= 1;
        let up = &mut self.up[self.turn];
        let mut to = up.chunks_exact_mut(size);
        for from in [window, all] {
            for (to, column) in to.by_ref().zip(from.data.chunks_exact(from.ld)).take(size) {
                to.copy_from_slice(&column[..size]);
            }
        }
        let up = up.as_ptr();
        // SAFETY: the window is a part of the matrix, and `z` has room for the largest one. Before
        // this memory is used again, the CPU waits for a window that comes after this.
        unsafe {
            self.copy((up, size), (self.part(at, at), self.ld), size, size)?;
            self.copy((up.wrapping_add(size * size), size), (z, size), size, size)
        }
    }

    /// Queues multiplying these rows by `z^H` from the left.
    fn change_rows(
        &self,
        rows: Range<usize>,
        columns: Range<usize>,
        z: *mut T,
        space: *mut T,
    ) -> Result<()> {
        let (size, count) = (rows.len(), columns.len());
        let part = self.part(rows.start, columns.start);
        // SAFETY: a part of the matrix, and there is room for a copy.
        unsafe {
            self.copy((part, self.ld), (space, size), size, count)?;
            self.product(
                1.0,
                (ADJOINT, z, size),
                (NONE, space, size),
                0.0,
                (part, self.ld),
                [size, count, size],
            )
        }
    }

    /// Queues multiplying these columns by `z` from the right, and also those of `q`.
    fn change_columns(
        &self,
        rows: Range<usize>,
        columns: Range<usize>,
        z: *mut T,
        space: *mut T,
    ) -> Result<()> {
        let part = self.part(rows.start, columns.start);
        self.multiply((part, self.ld), rows.len(), columns.len(), z, space)?;
        match self.q {
            Some(q) => {
                let part = q.wrapping_add(columns.start * self.n);
                self.multiply((part, self.n), self.n, columns.len(), z, space)
            }
            None => Ok(()),
        }
    }

    fn multiply(
        &self,
        (part, ld): (*mut T, usize),
        count: usize,
        size: usize,
        z: *mut T,
        space: *mut T,
    ) -> Result<()> {
        // SAFETY: as above.
        unsafe {
            self.copy((part, ld), (space, count), count, size)?;
            self.product(
                1.0,
                (NONE, space, count),
                (NONE, z, size),
                0.0,
                (part, ld),
                [count, size, size],
            )
        }
    }

    /// The eigenvalues of a matrix in Hessenberg form, or of any small one.
    fn values(&mut self) -> Result<Vec<Complex<T::Real>>> {
        let (n, stream) = (self.n, self.stream);
        if n <= SMALL {
            self.fetch(0..n)?;
            let mut a = self.fetched(n)?;
            let Some(q) = self.q else {
                return schur::eigenvalues(&mut a).map_err(stuck);
            };
            let z = schur::triangular(&mut a).map_err(stuck)?;
            self.send(0, &a, &z, q)?;
            let mut values = Vec::with_capacity(n);
            schur::diagonal(&a, 0, n, &mut values);
            return Ok(values);
        }
        let largest = room(n);
        let mut z = Buffer::<T>::zeroed(stream, largest * largest)?;
        let mut space = Buffer::<T>::zeroed(stream, largest * n)?;
        let (z, space) = (z.as_mut_ptr(), space.as_mut_ptr());
        let mut values = vec![zero(); n];
        // Where the matrix falls apart.
        let mut cut = vec![false; n];
        cut[0] = true;
        let (mut to, mut tries) = (n, 0);
        while to > 0 {
            self.read_band()?;
            let band = &self.band;
            let block = |k: usize| {
                [
                    band[3 * k],
                    band[3 * k + 1],
                    band[3 * k + 2],
                    band[3 * k + 3],
                ]
            };
            for (k, cut) in cut[..to].iter_mut().enumerate().skip(1) {
                *cut |= schur::negligible(block(k - 1));
            }
            let from = (0..to).rev().find(|&k| cut[k]).unwrap_or(0);
            let size = to - from;
            if size <= SMALL {
                self.fetch(from..to)?;
                let mut part = self.fetched(size)?;
                if self.q.is_some() {
                    let mut reflectors = Square::identity(size);
                    schur::iterate(&mut part, Some(&mut reflectors)).map_err(stuck)?;
                    self.send(from, &part, &reflectors, z)?;
                    self.change_rows(from..to, to..n, z, space)?;
                    self.change_columns(0..from, from..to, z, space)?;
                    let mut found = Vec::with_capacity(size);
                    schur::diagonal(&part, 0, size, &mut found);
                    values[from..to].copy_from_slice(&found);
                } else {
                    let found = schur::values(&mut part).map_err(stuck)?;
                    values[from..to].copy_from_slice(&found);
                }
                (to, tries) = (from, 0);
                continue;
            }
            tries += 1;
            if tries > 300 {
                return Err(Error::NoConvergence);
            }
            let (count, window) = schur::plan(size);
            let window = (window + tries / 6 * 8).min(2 * window);
            let at = to - window;
            let side = self.band[3 * (at - 1) + 2];
            let end = block(to - 2);
            self.fetch(at..to)?;
            let mut part = self.fetched(window)?;
            let Found {
                done,
                mut shifts,
                change,
            } = schur::deflate(&mut part, side);
            if let Some((reflectors, side)) = change {
                self.send(at, &part, &reflectors, z)?;
                let (above, after) = self.others(&(from..to));
                self.change_columns(above..at, at..to, z, space)?;
                self.change_rows(at..to, to..after, z, space)?;
                self.element[0] = side;
                let element = self.element.as_ptr();
                // SAFETY: one element, and the CPU waits for the GPU before it is used again.
                unsafe { self.copy((element, 1), (self.part(at, at - 1), 1), 1, 1)? };
                let mut found = Vec::with_capacity(done);
                schur::diagonal(&part, window - done, window, &mut found);
                values[to - done..to].copy_from_slice(&found);
                to -= done;
                tries = 0;
            }
            if done * 100 > window * schur::NIBBLE {
                continue;
            }
            shifts.drain(..shifts.len().saturating_sub(count / 2));
            if tries > 0 && tries % schur::PATIENCE == 0 {
                let band = &self.band;
                shifts = schur::other_shifts(from, to, count, |i, j| band[3 * j + 2 * (i - j)]);
            } else if shifts.is_empty() {
                shifts = schur::pairs::<T>(&schur::pair(end));
            }
            self.sweep(from..to, &shifts, z, space)?;
        }
        Ok(values)
    }

    /// How far changes reach: from the first row, and to the last column. Eigenvalues only need this
    /// part of the matrix, but vectors need all.
    fn others(&self, part: &Range<usize>) -> (usize, usize) {
        match self.q {
            Some(_) => (0, self.n),
            None => (part.start, part.end),
        }
    }

    /// Queues solving for the eigenvectors, once the matrix is triangular. `values` are on its diagonal,
    /// and `powers` those that balanced the original.
    fn vectors(&mut self, values: &[Complex<T::Real>], powers: &[i32]) -> Result<Vectors<T>> {
        let (n, stream) = (self.n, self.stream);
        let Some(q) = self.q else {
            return Buffer::zeroed(stream, 0);
        };
        let len = n * n;
        let mut x = Buffer::<T>::zeroed(stream, len)?;
        let x = x.as_mut_ptr();
        let on_gpu = Buffer::from_slice(stream, values)?;
        // The second row of a 2x2 block.
        let second = |k: usize| !T::COMPLEX && k < n && values[k].im.to_double() < 0.0;
        let mut end = n;
        while end > 0 {
            let mut first = end.saturating_sub(BLOCK);
            first += usize::from(second(first));
            let (size, count) = (end - first, n - first);
            let args = (
                self.part(first, first) as u64,
                self.ld as i32,
                size as i32,
                x.wrapping_add(first * n) as u64,
                n as i32,
                first as i32,
                on_gpu.as_ptr().wrapping_add(first) as u64,
            );
            // SAFETY: there is a value and a column of `x` for each block of threads. The product is of
            // parts of these matrices.
            unsafe {
                let grid = Grid::new(count as u32, BLOCK as u32);
                stream.launch(&self.kernels.solve_vectors, grid, args)?;
                self.product(
                    -1.0,
                    (NONE, self.part(0, first), self.ld),
                    (NONE, x.wrapping_add(first + first * n), n),
                    1.0,
                    (x.wrapping_add(first * n), n),
                    [first, count, size],
                )?;
            }
            end = first;
        }
        // Only the differences matter.
        let most = powers.iter().copied().max().unwrap_or(0);
        let powers: Vec<i32> = powers.iter().map(|p| p - most).collect();
        let powers = Buffer::from_slice(stream, &powers)?;
        let mut out = Buffer::zeroed(stream, len)?;
        // SAFETY: all of them have `n` rows and columns. The triangular matrix is not needed any more.
        unsafe {
            let a = (self.a, self.ld);
            self.product(1.0, (NONE, q, n), (NONE, x, n), 0.0, a, [n, n, n])?;
            let args = (
                self.a as u64,
                self.ld as i32,
                n as i32,
                &powers,
                &on_gpu,
                &mut out,
            );
            let grid = Grid::new(n as u32, 256);
            stream.launch(&self.kernels.finish_vectors, grid, args)?;
        }
        Ok(out)
    }

    /// Queues moving a bulge for each pair of shifts through this part of the matrix.
    fn sweep(
        &mut self,
        all: Range<usize>,
        shifts: &[Shifts<T>],
        z: *mut T,
        space: *mut T,
    ) -> Result<()> {
        let most = reach(shifts.len());
        let (above, after) = self.others(&all);
        let mut at = all.start..(all.start + most).min(all.end);
        self.fetch(at.clone())?;
        loop {
            let size = at.len();
            let mut part = self.fetched(size)?;
            let mut reflectors = Square::identity(size);
            let mut window = Window {
                h: &mut part,
                z: Some(&mut reflectors),
                from: 0,
                to: size,
                more: at.end < all.end,
                first: 0,
                end: size,
            };
            let last = if at.start == all.start {
                window.start(shifts)
            } else {
                window.go_on(shifts.len())
            };
            self.send(at.start, &part, &reflectors, z)?;
            if at.end == all.end {
                self.change_rows(at.clone(), all.end..after, z, space)?;
                return self.change_columns(above..at.start, at, z, space);
            }
            let start = at.start + last;
            let next = start..(start + most).min(all.end);
            self.change_rows(at.clone(), at.end..next.end, z, space)?;
            self.fetch(next.clone())?;
            self.change_rows(at.clone(), next.end..after, z, space)?;
            self.change_columns(above..at.start, at, z, space)?;
            at = next;
        }
    }
}
