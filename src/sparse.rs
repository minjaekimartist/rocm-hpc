//! Sparse matrices through hipSPARSE, which only store the elements that are not zero.
//!
//! [`Sparse`] multiplies vectors and other sparse matrices. [`conjugate_gradient`] solves large systems with
//! symmetric positive definite matrices, such as those from heat or elasticity, and
//! [`bicgstab`] and the sturdier [`gmres`] are for other ones, such as those from flow. All work in `f32` and `f64`, and
//! with [`Complex`] numbers of them, for waves or quantum systems. There, "symmetric" means
//! Hermitian: elements on both sides of the diagonal are conjugates of each other.
//!
//! With the `rocsolver` feature, `lowest_eigenvectors` finds a few eigenvalues of matrices that
//! are too large for the `solver` module.
//!
//! ```no_run
//! # use hpc::{*, sparse::*};
//! # fn main() -> Result<()> {
//! # let stream = Stream::new(Device::first_discrete()?)?;
//! // 2x - y = 0 and -x + 2y = 3, as (row, column, value).
//! let elements = [(0, 0, 2.0f64), (0, 1, -1.0), (1, 0, -1.0), (1, 1, 2.0)];
//! let mut a = Sparse::from_triplets(&stream, 2, 2, &elements)?;
//! let b = Buffer::from_slice(&stream, &[0.0, 3.0])?;
//! let mut x = Buffer::zeroed(&stream, 2)?; // the first guess
//! let end = conjugate_gradient(&mut a, &b, &mut x, 1e-10, 100)?;
//! assert!(end.converged); // x is about [1.0, 2.0]
//! # Ok(())
//! # }
//! ```

use crate::{
    Args, Buffer, Grid, Kernel, Module, Stream,
    error::{Error, Result, check_sparse},
    sys::hipsparse as hs,
};
use bytemuck::{Pod, Zeroable};
use multigrid::{Csr, Next};
pub use num_complex::Complex;
use std::{cmp::Reverse, ffi::c_void, ops::Range, ptr::null_mut};

#[cfg(feature = "rocsolver")]
mod eigen;
mod file;
mod galerkin;
mod gmres;
mod multigrid;
mod product;
mod update;
#[cfg(feature = "rocsolver")]
pub use eigen::{Eigen, lowest_eigenvectors};
pub use file::read_dense_matrix_market;
pub use gmres::gmres;

/// Element types of sparse matrices: `f32`, `f64`, and [`Complex`] numbers of them.
pub trait Field: Pod + sealed::Number {}
impl Field for f32 {}
impl Field for f64 {}
impl Field for Complex<f32> {}
impl Field for Complex<f64> {}

/// The real ones of these: `f32` and `f64`.
pub trait Real: Field {}
impl Real for f32 {}
impl Real for f64 {}

/// A sparse matrix on the GPU, stored row by row (CSR). Has at most `i32::MAX` elements.
#[derive(Debug)]
pub struct Sparse<'s, T> {
    stream: &'s Stream,
    shape: [usize; 2],
    len: usize,
    handle: hs::hipsparseHandle_t,
    /// For products with the matrix, by `Op`. Made when first needed.
    plans: [Option<Plan>; 3],
    offsets: Buffer<i32>,
    columns: Buffer<i32>,
    values: Buffer<T>,
    /// Only for square matrices.
    helper: Option<Helper<'s, T>>,
    /// For the solvers. Made when first needed.
    kernels: Option<Kernels>,
    pattern: update::Pattern,
    origin: update::Origin,
    /// Only for products, made when first needed.
    update: Option<update::Update>,
}

/// Of numbers that are all positive, or all negative.
fn sign(positive: bool, negative: bool) -> f64 {
    match (positive, negative) {
        (true, _) => 1.0,
        (_, true) => -1.0,
        _ => 0.0,
    }
}

/// The preconditioner: something that is close to the inverse of the matrix.
#[derive(Debug)]
struct Helper<'s, T> {
    /// One divided by the diagonal, or 1 where that is 0.
    scale: Buffer<T>,
    /// Where each element of the diagonal is in the values, or -1.
    diagonal: Buffer<i32>,
    /// The sign of the real parts of the diagonal, or 0 if they do not all have the same. If this is
    /// not known, `bad` is, on the GPU: whether one is not positive, and whether one is not negative.
    sign: Option<f64>,
    bad: Buffer<i32>,
    /// Used instead of `scale`, if there is one.
    better: Option<Better<'s, T>>,
}

impl<T> Helper<'_, T> {
    fn sign(&mut self, stream: &Stream) -> Result<f64> {
        if self.sign.is_none() {
            let bad = stream.read(&self.bad)?;
            self.sign = Some(sign(bad[0] == 0, bad[1] == 0));
        }
        Ok(self.sign.expect("set above"))
    }

    fn is_positive(&mut self, stream: &Stream) -> Result<bool> {
        Ok(self.sign(stream)? > 0.0)
    }
}

#[derive(Debug)]
enum Better<'s, T> {
    Lu(Box<Factors<'s, T>>),
    Multigrid {
        levels: Vec<Level>,
        setup: galerkin::Setup<'s>,
    },
}

/// One matrix for multigrid, and the vectors for it.
#[derive(Debug)]
struct Level {
    n: u32,
    a: Rows<f32>,
    weights: Buffer<f32>,
    b: Buffer<f32>,
    x: Buffer<f32>,
    /// For intermediate results.
    y: Buffer<f32>,
    next: Next<Rows<f32>>,
}

impl Level {
    fn new(stream: &Stream, from: &multigrid::Level) -> Result<Self> {
        let n = from.a.rows();
        let rows = |a: &Csr| Rows::new(stream, &[0, a.rows() as u32], &a.parts(), &a.columns);
        let full = |a: &Csr| {
            let mut to = rows(a)?;
            to.set(stream, a)?;
            Ok::<_, Error>(to)
        };
        let mut level = Level {
            n: n as u32,
            a: rows(&from.a)?,
            weights: Buffer::zeroed(stream, n)?,
            b: Buffer::zeroed(stream, n)?,
            x: Buffer::zeroed(stream, n)?,
            y: Buffer::zeroed(stream, n)?,
            next: match &from.next {
                Next::Coarser { down, up } => Next::Coarser {
                    down: full(down)?,
                    up: full(up)?,
                },
                Next::Inverse(inverse) => Next::Inverse(rows(inverse)?),
                Next::Nothing => Next::Nothing,
            },
        };
        level.set(stream, from)?;
        Ok(level)
    }

    /// Takes over everything that depends on the values of the matrix.
    fn set(&mut self, stream: &Stream, from: &multigrid::Level) -> Result<()> {
        self.a.set(stream, &from.a)?;
        let weights: Vec<f32> = from.weights.iter().map(|&w| w as f32).collect();
        stream.write(&weights, &mut self.weights)?;
        if let (Next::Inverse(to), Next::Inverse(from)) = (&mut self.next, &from.next) {
            to.set(stream, from)?;
        }
        Ok(())
    }
}

/// The order of rows for [`Sparse::incomplete_lu`].
///
/// The GPU can only compute rows at the same time that do not depend on each other.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Order {
    /// As in the matrix. This often needs the fewest steps, but on a grid, each of them is
    /// slow, because rows depend on each other in long chains.
    Original,
    /// Rows are sorted into a few groups without dependencies, as with the two colors of a
    /// chessboard. Steps are fast, and there are more of them.
    Colored,
}

/// An incomplete LU factorization. See `sparse.hip` for the arrays.
#[derive(Debug)]
struct Factors<'s, T> {
    rows: Buffer<i32>,
    /// One divided by the diagonal of the upper factor.
    inverse: Buffer<T>,
    lower: Rows<T>,
    upper: Rows<T>,
    /// Where each group of independent rows starts, and the end.
    groups: Vec<u32>,
    /// The solution in the order of the factors.
    w: Buffer<T>,
    whole: Whole<'s, T>,
}

/// Both factors as one matrix with their order of rows, which is how hipSPARSE computes them.
#[derive(Debug)]
struct Whole<'s, T> {
    stream: &'s Stream,
    matrix: hs::hipsparseMatDescr_t,
    info: hs::csrilu02Info_t,
    work: Buffer<u8>,
    /// Which value of the original matrix each element starts from.
    source: Buffer<i32>,
    offsets: Buffer<i32>,
    diagonal: Buffer<i32>,
    columns: Buffer<i32>,
    values: Buffer<T>,
}

impl<T> Drop for Whole<'_, T> {
    fn drop(&mut self) {
        // It may still be in use.
        let _ = self.stream.synchronize();
        let _ = self.stream.device().with_current(|| {
            // SAFETY: created by hipSPARSE and destroyed once.
            unsafe {
                if !self.info.is_null() {
                    let code = hs::hipsparseDestroyCsrilu02Info(self.info);
                    check_sparse("hipsparseDestroyCsrilu02Info", code)?;
                }
                if !self.matrix.is_null() {
                    let code = hs::hipsparseDestroyMatDescr(self.matrix);
                    check_sparse("hipsparseDestroyMatDescr", code)?;
                }
            }
            Ok::<_, Error>(())
        });
    }
}

impl<T: Field> Whole<'_, T> {
    /// Prepares for computing the factors.
    fn analyse(&mut self, handle: hs::hipsparseHandle_t) -> Result<()> {
        let (n, len) = (self.diagonal.len() as i32, self.values.len() as i32);
        let offsets = self.offsets.raw().cast_const();
        let columns = self.columns.raw().cast_const();
        let values = self.values.raw();
        let device = self.stream.device();
        let mut size = 0;
        // SAFETY of all calls: valid destinations, a valid matrix with ascending columns and
        // a full diagonal on this device, and a workspace of the size that was asked for.
        device.with_current(|| unsafe {
            let code = hs::hipsparseCreateMatDescr(&mut self.matrix);
            check_sparse("hipsparseCreateMatDescr", code)?;
            let code = hs::hipsparseCreateCsrilu02Info(&mut self.info);
            check_sparse("hipsparseCreateCsrilu02Info", code)?;
            let code = T::ilu_size(
                handle,
                n,
                len,
                self.matrix,
                values,
                offsets,
                columns,
                self.info,
                &mut size,
            );
            check_sparse("hipsparseXcsrilu02_bufferSize", code)
        })?;
        self.work = Buffer::zeroed(self.stream, size as usize)?;
        let work = self.work.as_mut_ptr().cast();
        device.with_current(|| unsafe {
            let policy = hs::hipsparseSolvePolicy_t::HIPSPARSE_SOLVE_POLICY_USE_LEVEL;
            let code = T::ilu_analysis(
                handle,
                n,
                len,
                self.matrix,
                values,
                offsets,
                columns,
                self.info,
                policy,
                work,
            );
            check_sparse("hipsparseXcsrilu02_analysis", code)
        })
    }

    /// Replaces the values by those of the factors. Returns the first row with a 0 on the
    /// diagonal, if there is one.
    fn factor(&mut self, handle: hs::hipsparseHandle_t) -> Result<Option<usize>> {
        let (n, len) = (self.diagonal.len() as i32, self.values.len() as i32);
        let offsets = self.offsets.raw().cast_const();
        let columns = self.columns.raw().cast_const();
        let values = self.values.raw();
        let work = self.work.as_mut_ptr().cast();
        let mut zero = -1;
        // SAFETY: as for `analyse`, which ran before with the same arguments.
        let code = self.stream.device().with_current(|| unsafe {
            let policy = hs::hipsparseSolvePolicy_t::HIPSPARSE_SOLVE_POLICY_USE_LEVEL;
            let code = T::ilu(
                handle,
                n,
                len,
                self.matrix,
                values,
                offsets,
                columns,
                self.info,
                policy,
                work,
            );
            check_sparse("hipsparseXcsrilu02", code)?;
            let code = hs::hipsparseXcsrilu02_zeroPivot(handle, self.info, &mut zero);
            Ok::<_, Error>(code)
        })?;
        if code == hs::hipsparseStatus_t::HIPSPARSE_STATUS_ZERO_PIVOT {
            return Ok(Some(zero as usize));
        }
        check_sparse("hipsparseXcsrilu02_zeroPivot", code)?;
        Ok(None)
    }
}

/// Rows of elements, in the order that is best for the GPU. See `sparse.hip`.
#[derive(Debug)]
struct Rows<T> {
    starts: Buffer<u32>,
    lengths: Buffer<i32>,
    columns: Buffer<i32>,
    values: Buffer<T>,
    stride: u32,
}

/// How many threads run together on the GPU.
const WAVE: usize = 64;

/// Where the elements of `Rows` are.
struct Places {
    starts: Vec<usize>,
    stride: usize,
    end: usize,
}

impl Places {
    /// For rows with these parts of the elements.
    fn new(groups: &[u32], parts: &[Range<usize>]) -> Self {
        // Rows that run together share a block, which is as wide as the longest of them.
        let total: usize = parts.iter().map(|p| p.len()).sum();
        let mut starts = Vec::with_capacity(parts.len());
        let mut end = 0;
        for group in groups.windows(2) {
            for wave in parts[group[0] as usize..group[1] as usize].chunks(WAVE) {
                starts.extend((0..wave.len()).map(|lane| end + lane));
                end += WAVE * wave.iter().map(|p| p.len()).max().unwrap_or(0);
            }
        }
        let mut stride = WAVE;
        // A few very long rows can waste too much memory. Then store them row by row.
        if end > (4 * total + (1 << 20)).min(u32::MAX as usize) {
            (stride, end) = (1, total);
            let mut next = 0;
            for (start, part) in starts.iter_mut().zip(parts) {
                *start = next;
                next += part.len();
            }
        }
        Places {
            starts,
            stride,
            end,
        }
    }

    /// Puts something about each element in its place.
    fn arrange<A: Pod + Send + Sync>(&self, parts: &[Range<usize>], from: &[A]) -> Vec<A> {
        let (starts, stride) = (&self.starts, self.stride);
        let mut to = vec![A::zeroed(); self.end];
        // Each thread writes the blocks of some rows, which are next to each other.
        let each = parts.len().div_ceil(multigrid::threads()).max(4096);
        let mut pieces = Vec::new();
        let mut rest = (&mut to[..], 0);
        for first in (0..parts.len()).step_by(each) {
            // Blocks can begin at any row, so go on to the start of the next one.
            let begins = |r: &usize| stride == 1 || starts[*r].is_multiple_of(WAVE);
            let next = |r: usize| (r..parts.len()).find(begins).unwrap_or(parts.len());
            let rows = next(first)..next((first + each).min(parts.len()));
            let stop = starts.get(rows.end).copied().unwrap_or(self.end);
            let (piece, others) = rest.0.split_at_mut(stop - rest.1);
            pieces.push((rows, rest.1, piece));
            rest = (others, stop);
        }
        multigrid::in_parallel(pieces, |(rows, before, piece)| {
            for r in rows {
                for (k, from) in from[parts[r].clone()].iter().enumerate() {
                    piece[starts[r] - before + k * stride] = *from;
                }
            }
        });
        to
    }
}

impl<T: Field> Rows<T> {
    /// From the elements in the given part of `columns` for each row, with zeros as values.
    fn new(
        stream: &Stream,
        groups: &[u32],
        parts: &[Range<usize>],
        columns: &[i32],
    ) -> Result<Self> {
        let places = Places::new(groups, parts);
        let starts: Vec<u32> = places.starts.iter().map(|&s| s as u32).collect();
        let lengths: Vec<i32> = parts.iter().map(|p| p.len() as i32).collect();
        Ok(Rows {
            starts: Buffer::from_slice(stream, &starts)?,
            lengths: Buffer::from_slice(stream, &lengths)?,
            columns: Buffer::from_slice(stream, &places.arrange(parts, columns))?,
            values: Buffer::zeroed(stream, places.end)?,
            stride: places.stride as u32,
        })
    }
}

impl Rows<f32> {
    /// For rows of these lengths, as a single group. All elements are 0.
    fn with_space(stream: &Stream, parts: &[Range<usize>]) -> Result<Self> {
        let places = Places::new(&[0, parts.len() as u32], parts);
        let starts: Vec<u32> = places.starts.iter().map(|&s| s as u32).collect();
        let lengths: Vec<i32> = parts.iter().map(|p| p.len() as i32).collect();
        Ok(Rows {
            starts: Buffer::from_slice(stream, &starts)?,
            lengths: Buffer::from_slice(stream, &lengths)?,
            columns: Buffer::zeroed(stream, places.end)?,
            values: Buffer::zeroed(stream, places.end)?,
            stride: places.stride as u32,
        })
    }

    /// Takes over the values of the matrix that this was made for, as a single group.
    fn set(&mut self, stream: &Stream, a: &Csr) -> Result<()> {
        let parts = a.parts();
        let values: Vec<f32> = a.values.iter().map(|&v| v as f32).collect();
        let places = Places::new(&[0, a.rows() as u32], &parts);
        stream.write(&places.arrange(&parts, &values), &mut self.values)
    }
}

/// What hipSPARSE knows about a product.
#[derive(Debug)]
struct Plan {
    matrix: hs::hipsparseSpMatDescr_t,
    x: hs::hipsparseDnVecDescr_t,
    y: hs::hipsparseDnVecDescr_t,
    work: Option<Buffer<u8>>,
}

// SAFETY: the handles may move between threads, but not be used by two at once, so there
// is no `Sync` and every product takes `&mut self`.
unsafe impl<T: Send> Send for Sparse<'_, T> {}

impl<'s, T: Field> Sparse<'s, T> {
    /// From elements as `(row, column, value)`, in any order. Those at the same place are
    /// added up.
    pub fn from_triplets(
        stream: &'s Stream,
        rows: usize,
        cols: usize,
        elements: &[(usize, usize, T)],
    ) -> Result<Self> {
        check_shape(rows, cols, elements.len())?;
        // Sort by row, by counting.
        let mut starts = vec![0; rows + 1];
        for &(r, c, _) in elements {
            if r >= rows || c >= cols {
                return Err(invalid(format!(
                    "an element at ({r}, {c}) is outside of the {rows}x{cols} matrix"
                )));
            }
            starts[r + 1] += 1;
        }
        for r in 0..rows {
            starts[r + 1] += starts[r];
        }
        let mut next = starts.clone();
        let mut sorted = vec![(0, T::zeroed()); elements.len()];
        for &(r, c, value) in elements {
            sorted[next[r]] = (c as i32, value);
            next[r] += 1;
        }
        let mut offsets = vec![0];
        let mut columns = Vec::with_capacity(elements.len());
        let mut values: Vec<T> = Vec::with_capacity(elements.len());
        for row in starts.windows(2) {
            let row = &mut sorted[row[0]..row[1]];
            row.sort_by_key(|&(c, _)| c);
            let start = columns.len();
            for &(c, value) in &*row {
                if columns.len() > start && columns.last() == Some(&c) {
                    let sum = values.last_mut().expect("as many as columns");
                    *sum = sum.plus(value);
                } else {
                    columns.push(c);
                    values.push(value);
                }
            }
            offsets.push(columns.len() as i32);
        }
        Self::upload(stream, cols, &offsets, &columns, &values)
    }

    /// From the usual three arrays (CSR). The elements of row `i` are those from
    /// `offsets[i]` to before `offsets[i + 1]`, with ascending columns.
    pub fn from_csr(
        stream: &'s Stream,
        cols: usize,
        offsets: &[i32],
        columns: &[i32],
        values: &[T],
    ) -> Result<Self> {
        check_shape(offsets.len().saturating_sub(1), cols, columns.len())?;
        if columns.len() != values.len() {
            return Err(invalid(format!(
                "there are {} columns, but {} values",
                columns.len(),
                values.len()
            )));
        }
        let ends = [offsets[0], offsets[offsets.len() - 1]];
        if ends != [0, columns.len() as i32] || !offsets.is_sorted() {
            return Err(invalid(format!(
                "the offsets have to ascend from 0 to the number of elements, {}",
                columns.len()
            )));
        }
        for (r, row) in offsets.windows(2).enumerate() {
            // GPU kernels trust these, so they have to be right.
            let row = &columns[row[0] as usize..row[1] as usize];
            let inside = row.iter().all(|&c| c >= 0 && (c as usize) < cols);
            if !inside || !row.is_sorted_by(|a, b| a < b) {
                return Err(invalid(format!(
                    "the columns of row {r} have to ascend, and be less than {cols}"
                )));
            }
        }
        Self::upload(stream, cols, offsets, columns, values)
    }

    /// The arrays must be valid.
    fn upload(
        stream: &'s Stream,
        cols: usize,
        offsets: &[i32],
        columns: &[i32],
        values: &[T],
    ) -> Result<Self> {
        let rows = offsets.len() - 1;
        let helper = if rows == cols {
            let place = |r: usize| {
                let row = offsets[r] as usize..offsets[r + 1] as usize;
                let at = columns[row.clone()].binary_search(&(r as i32));
                at.map_or(-1, |at| (row.start + at) as i32)
            };
            let diagonal: Vec<i32> = (0..rows).map(place).collect();
            let (mut positive, mut negative) = (true, true);
            let one_over = |&at: &i32| {
                let d = usize::try_from(at).map_or(T::zeroed(), |at| values[at]);
                positive &= d.real() > 0.0;
                negative &= d.real() < 0.0;
                match d == T::zeroed() {
                    true => T::new(1.0),
                    false => d.inverse(),
                }
            };
            let scale: Vec<T> = diagonal.iter().map(one_over).collect();
            Some(Helper {
                scale: Buffer::from_slice(stream, &scale)?,
                diagonal: Buffer::from_slice(stream, &diagonal)?,
                sign: Some(sign(positive, negative)),
                bad: Buffer::zeroed(stream, 2)?,
                better: None,
            })
        } else {
            None
        };
        let mut matrix = Sparse {
            stream,
            shape: [rows, cols],
            len: values.len(),
            handle: null_mut(),
            plans: [None, None, None],
            offsets: Buffer::from_slice(stream, offsets)?,
            columns: Buffer::from_slice(stream, columns)?,
            values: Buffer::from_slice(stream, values)?,
            helper,
            kernels: None,
            pattern: update::Pattern::new(),
            origin: update::Origin::Elements,
            update: None,
        };
        matrix.connect()?;
        Ok(matrix)
    }

    /// Creates the handle.
    fn connect(&mut self) -> Result<()> {
        self.stream.device().with_current(|| {
            // SAFETY: a valid destination, and then a valid handle and stream. If the
            // second call fails, `drop` destroys the handle.
            unsafe {
                check_sparse("hipsparseCreate", hs::hipsparseCreate(&mut self.handle))?;
                let code = hs::hipsparseSetStream(self.handle, self.stream.as_raw());
                check_sparse("hipsparseSetStream", code)
            }
        })
    }

    /// Rows and columns.
    pub fn shape(&self) -> (usize, usize) {
        (self.shape[0], self.shape[1])
    }

    /// The number of stored elements.
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The same matrix with all elements, column by column, as `blas` and `solver`
    /// need it. Queued without waiting for the GPU.
    ///
    /// Good for small systems that no solver here can handle: `solver::Lu` does not depend on luck.
    /// It takes memory for `rows * cols` elements, which is 0.8 GB for 10,000 rows in `f64`.
    pub fn to_dense(&self) -> Result<Buffer<T>> {
        let ([rows, cols], stream) = (self.shape, self.stream);
        let len = rows.checked_mul(cols).ok_or(Error::SizeOverflow)?;
        let mut to = Buffer::zeroed(stream, len)?;
        let kernels = match &self.kernels {
            Some(kernels) => kernels.clone(),
            None => Kernels::new::<T>(stream)?,
        };
        let n = rows as u32;
        let args = (&mut to, &self.offsets, &self.columns, &self.values, n);
        // SAFETY: the arguments match, and there is a place for each row and column.
        unsafe { stream.launch(&kernels.spread, Grid::covering(n, BLOCK), args)? };
        Ok(to)
    }

    /// Replaces the values of all stored elements, row by row, in the order of
    /// [`from_csr`](Self::from_csr). Everything else about the matrix stays, so this is much
    /// faster than making a new one.
    ///
    /// The solvers go on using an earlier [`multigrid`](Self::multigrid) or
    /// [`incomplete_lu`](Self::incomplete_lu) for the old values. That is right as long as
    /// the values do not change much, but takes more steps the more they do. Use
    /// [`refresh`](Self::refresh) to bring it up to date.
    pub fn set_values(&mut self, values: &[T]) -> Result<()> {
        self.check_values(values.len())?;
        self.stream.write(values, &mut self.values)?;
        self.changed()
    }

    /// Like [`set_values`](Self::set_values), from values that are already on the GPU.
    /// Returns without waiting for it.
    pub fn set_values_from(&mut self, values: &Buffer<T>) -> Result<()> {
        self.check_values(values.len())?;
        self.stream.copy(values, &mut self.values)?;
        self.changed()
    }

    /// Like [`set_values`](Self::set_values), from elements like those for
    /// [`from_triplets`](Self::from_triplets). Stored elements that are not among them
    /// become 0.
    ///
    /// Returns [`Error::InvalidSystem`] if there is one where the matrix does not store any.
    /// Nothing changes then.
    pub fn set_triplets(&mut self, elements: &[(usize, usize, T)]) -> Result<()> {
        let offsets = self.stream.read(&self.offsets)?;
        let columns = self.stream.read(&self.columns)?;
        let mut values = vec![T::zeroed(); self.len];
        for &(r, c, value) in elements {
            let inside = r < self.shape[0] && c < self.shape[1];
            let at = inside.then(|| {
                let start = offsets[r] as usize;
                let row = &columns[start..offsets[r + 1] as usize];
                row.binary_search(&(c as i32)).ok().map(|at| start + at)
            });
            let Some(at) = at.flatten() else {
                return Err(invalid(format!(
                    "the matrix does not store an element at ({r}, {c})"
                )));
            };
            values[at] = values[at].plus(value);
        }
        self.set_values(&values)
    }

    fn check_values(&self, len: usize) -> Result<()> {
        match len == self.len {
            true => Ok(()),
            false => Err(invalid(format!(
                "the matrix stores {} elements, so it can not take {len} values",
                self.len
            ))),
        }
    }

    /// The largest sum of the sizes of the elements in a row, which no eigenvalue exceeds.
    /// Infinite if there is a NaN.
    #[cfg(feature = "rocsolver")]
    fn largest_row(&self) -> Result<f64> {
        let offsets = self.stream.read(&self.offsets)?;
        let values = self.stream.read(&self.values)?;
        let row = |row: &[i32]| {
            let row = &values[row[0] as usize..row[1] as usize];
            let size = |v: &T| v.real().hypot(v.imaginary());
            let sum = row.iter().map(size).sum::<f64>();
            if sum.is_nan() { f64::INFINITY } else { sum }
        };
        Ok(offsets.windows(2).map(row).fold(0.0, f64::max))
    }

    /// Queues updating the diagonal after new values.
    fn changed(&mut self) -> Result<()> {
        let kernels = self.kernels()?;
        let (stream, n) = (self.stream, self.shape[0] as u32);
        let Some(helper) = &mut self.helper else {
            return Ok(());
        };
        stream.fill_zero(&mut helper.bad)?;
        helper.sign = None;
        let (scale, bad) = (&mut helper.scale, &mut helper.bad);
        let args = (scale, bad, &helper.diagonal, &self.values, n);
        // SAFETY: the arguments match. `diagonal` has places inside of the values, or -1.
        unsafe { stream.launch(&kernels.invert_diagonal, Grid::covering(n, BLOCK), args) }
    }

    fn kernels(&mut self) -> Result<Kernels> {
        if self.kernels.is_none() {
            self.kernels = Some(Kernels::new::<T>(self.stream)?);
        }
        Ok(self.kernels.clone().expect("made above"))
    }

    /// Computes [`multigrid`](Self::multigrid) or [`incomplete_lu`](Self::incomplete_lu),
    /// whichever you called last, for the current values. This is faster than calling it
    /// again, because it reuses everything that only depends on where elements are. Waits
    /// for the GPU. If you called neither, there is nothing to do.
    ///
    /// For multigrid, the first call takes longer than later ones, because it prepares them. From
    /// then on, it keeps about 4 times the memory of an `f64` matrix on the GPU. If there is not
    /// enough, this does the same as calling `multigrid` again.
    ///
    /// Multigrid keeps the way in which it combined unknowns for the old values. That is
    /// fine if values change by a few times. If neighbors that were alike now differ by
    /// much more, such as 1000 times, the solvers can need several times as many steps. Call
    /// `multigrid` again then.
    ///
    /// Returns the same errors as these. The solvers then only scale by the diagonal.
    pub fn refresh(&mut self) -> Result<()> {
        let Some(helper) = &mut self.helper else {
            return Ok(());
        };
        // Put back if everything works.
        match helper.better.take() {
            None => Ok(()),
            Some(Better::Lu(factors)) => self.compute_lu(factors),
            Some(Better::Multigrid { levels, setup }) => {
                let Some((levels, setup)) = self.refresh_multigrid(levels, setup)? else {
                    return self.multigrid();
                };
                if let Some(helper) = &mut self.helper {
                    helper.better = Some(Better::Multigrid { levels, setup });
                }
                Ok(())
            }
        }
    }

    /// Makes both solvers use an incomplete LU factorization of this matrix, instead of
    /// only scaling by the diagonal. This waits for the GPU, and replaces an earlier one.
    ///
    /// The solvers then need fewer steps, and can solve more systems, but each step takes
    /// longer. **Try whether it is faster for yours**: for easy systems, it often is not.
    /// It is meant for those that otherwise take very many steps or do not converge.
    ///
    /// The factors only have elements where the matrix has some. With what
    /// [`refresh`](Self::refresh) needs, they take about 3 times the memory of the matrix.
    ///
    /// This is for matrices with few elements in each row, about 30 at most. With more, hardly any
    /// rows are independent, and each step can take 100 times as long as without this.
    ///
    /// For some symmetric positive definite matrices, such as those of stiff structures, the
    /// factors are not positive definite. [`conjugate_gradient`] then stops early. Use it without
    /// this, or [`bicgstab`].
    ///
    /// Returns [`Error::InvalidSystem`] if an element of the diagonal is not stored or
    /// becomes 0. The solvers then only scale by the diagonal.
    pub fn incomplete_lu(&mut self, order: Order) -> Result<()> {
        let [n, cols] = self.shape;
        let Some(helper) = &mut self.helper else {
            return Err(invalid(format!(
                "incomplete_lu: needs a square matrix, not {n}x{cols}"
            )));
        };
        helper.better = None;
        let offsets = self.stream.read(&self.offsets)?;
        let columns = self.stream.read(&self.columns)?;
        let row = |r: usize| offsets[r] as usize..offsets[r + 1] as usize;
        for r in 0..n {
            if columns[row(r)].binary_search(&(r as i32)).is_err() {
                return Err(invalid(format!(
                    "incomplete_lu: element {r} of the diagonal is not stored"
                )));
            }
        }
        let group_of = match order {
            Order::Original => chains(&offsets, &columns),
            Order::Colored => colors(&offsets, &columns),
        };
        // Sort by group, by counting.
        let count = group_of.iter().max().map_or(0, |&g| g as usize + 1);
        let mut groups = vec![0; count + 1];
        for &g in &group_of {
            groups[g as usize + 1] += 1;
        }
        for g in 0..count {
            groups[g + 1] += groups[g];
        }
        let mut next = groups.clone();
        let mut old = vec![0; n];
        for (r, &g) in group_of.iter().enumerate() {
            old[next[g as usize] as usize] = r;
            next[g as usize] += 1;
        }
        // The order in a group does not matter for the result, but rows that run together
        // should have similar lengths.
        for g in groups.windows(2) {
            old[g[0] as usize..g[1] as usize].sort_by_key(|&r| Reverse(row(r).len()));
        }
        let mut new = vec![0i32; n];
        for (i, &r) in old.iter().enumerate() {
            new[r] = i as i32;
        }
        let mut offsets = vec![0];
        let (mut sorted, mut source) = (Vec::with_capacity(self.len), Vec::new());
        source.reserve_exact(self.len);
        let mut diagonal = Vec::with_capacity(n);
        let mut elements = Vec::new();
        for (i, &r) in old.iter().enumerate() {
            elements.clear();
            elements.extend(row(r).map(|k| (new[columns[k] as usize], k as i32)));
            elements.sort_unstable();
            let before = elements.iter().take_while(|e| e.0 < i as i32).count();
            diagonal.push((sorted.len() + before) as i32);
            for &(c, k) in &elements {
                sorted.push(c);
                source.push(k);
            }
            offsets.push(sorted.len() as i32);
        }
        let stream = self.stream;
        let triangle = |part: &dyn Fn(usize) -> Range<i32>| {
            let part = |i| part(i).start as usize..part(i).end as usize;
            let parts: Vec<_> = (0..n).map(part).collect();
            Rows::new(stream, &groups, &parts, &sorted)
        };
        let lower = triangle(&|i| offsets[i]..diagonal[i])?;
        let upper = triangle(&|i| diagonal[i] + 1..offsets[i + 1])?;
        let rows: Vec<i32> = old.iter().map(|&r| r as i32).collect();
        let mut whole = Whole {
            stream,
            matrix: null_mut(),
            info: null_mut(),
            work: Buffer::zeroed(stream, 0)?,
            source: Buffer::from_slice(stream, &source)?,
            offsets: Buffer::from_slice(stream, &offsets)?,
            diagonal: Buffer::from_slice(stream, &diagonal)?,
            columns: Buffer::from_slice(stream, &sorted)?,
            values: Buffer::zeroed(stream, self.len)?,
        };
        whole.analyse(self.handle)?;
        self.compute_lu(Box::new(Factors {
            rows: Buffer::from_slice(stream, &rows)?,
            inverse: Buffer::zeroed(stream, n)?,
            lower,
            upper,
            groups,
            w: Buffer::zeroed(stream, n)?,
            whole,
        }))
    }

    /// Computes the factors for the current values, and uses them from now on.
    fn compute_lu(&mut self, mut f: Box<Factors<'s, T>>) -> Result<()> {
        let k = self.kernels()?;
        let (stream, n, len) = (self.stream, self.shape[0] as u32, self.len as u32);
        let mut factor = 1.0;
        if T::PARTS == 2 {
            // hipSPARSE divides by complex numbers with squares, which can be too small or
            // too large for the type. A power of 2 does not add rounding errors.
            let size = Work::new(stream, k.clone(), len)?.norm(&self.values)?;
            let exponent = (size / f64::from(len).sqrt()).log2().round();
            if exponent.is_finite() {
                factor = (-exponent).clamp(-120.0, 120.0).exp2();
            }
        }
        let whole = &mut f.whole;
        let args = (&mut whole.values, &self.values, &whole.source, factor, len);
        // SAFETY: the arguments match, and `source` has places inside of the values.
        unsafe { stream.launch(&k.gather, Grid::covering(len, BLOCK), args)? };
        if let Some(i) = whole.factor(self.handle)? {
            return Err(invalid(format!(
                "incomplete_lu: element {} of the diagonal becomes 0",
                stream.read(&f.rows)?[i]
            )));
        }
        let args = (
            &mut f.inverse,
            &mut f.lower.values,
            &mut f.upper.values,
            &whole.values,
            &whole.offsets,
            &whole.diagonal,
            factor,
            &f.lower.starts,
            f.lower.stride,
            &f.upper.starts,
            f.upper.stride,
            n,
        );
        // SAFETY: the arguments match, and both triangles were made for these rows.
        unsafe { stream.launch(&k.split, Grid::covering(n, BLOCK), args)? };
        if let Some(helper) = &mut self.helper {
            helper.better = Some(Better::Lu(f));
        }
        Ok(())
    }

    /// Makes both solvers use multigrid instead of only scaling by the diagonal. This
    /// waits for the GPU, and replaces an earlier one, or [`incomplete_lu`].
    ///
    /// This is for **large systems where each unknown is close to the average of its
    /// neighbors**, such as from heat, diffusion, pressure or electric fields. For these, the
    /// number of steps hardly grows with the size. It works out smaller systems from the
    /// elements alone, so any grid or mesh is fine. For systems of another kind, such as
    /// elasticity or strong flow, it can take more steps or not converge.
    ///
    /// The preparation can take longer than solving, so keep the matrix for further solutions.
    /// On the GPU, the result needs roughly 2 times the memory of an `f64` matrix, or 3 times that
    /// of an `f32` one. The preparation itself needs about 6 times that of an `f64` matrix for a
    /// short time. If there is not enough, the CPU does more of the work, which takes about 3 times
    /// as long. [`refresh`](Self::refresh) can need more memory.
    ///
    /// For complex matrices, it only uses the real parts of the elements, and the sizes of the
    /// imaginary parts on the diagonal. That is good if the real parts make a system of the
    /// kind above, such as for heat that comes and goes periodically. It helps less, or not
    /// at all, the more the imaginary parts outside of the diagonal matter.
    ///
    /// Returns [`Error::InvalidSystem`] unless all of the diagonal is positive, or all of it is
    /// negative. For complex numbers, this is about the real parts.
    ///
    /// [`incomplete_lu`]: Self::incomplete_lu
    pub fn multigrid(&mut self) -> Result<()> {
        let [n, cols] = self.shape;
        let Some(helper) = &mut self.helper else {
            return Err(invalid(format!(
                "multigrid: needs a square matrix, not {n}x{cols}"
            )));
        };
        helper.better = None;
        let (levels, ups) = self.new_levels()?;
        let setup = galerkin::Setup::Ways(ups);
        if let Some(helper) = &mut self.helper {
            helper.better = Some(Better::Multigrid { levels, setup });
        }
        Ok(())
    }

    /// The sign of the diagonal, if multigrid can use the matrix. It works with the negated one if
    /// that is -1, which is just as good, because the solvers do not mind a factor.
    fn multigrid_sign(&mut self) -> Result<f64> {
        let helper = self.helper.as_mut().expect("the matrix is square");
        match helper.sign(self.stream)? {
            0.0 => Err(invalid(
                "multigrid: the diagonal has to be all positive or all negative".into(),
            )),
            sign => Ok(sign),
        }
    }

    /// The current values, if multigrid can use them, with a positive diagonal.
    fn multigrid_values(&mut self) -> Result<Vec<f64>> {
        let sign = self.multigrid_sign()?;
        let stream = self.stream;
        let helper = self.helper.as_ref().expect("the matrix is square");
        let values = stream.read(&self.values)?;
        if !values.iter().all(|v| v.is_finite()) {
            return Err(invalid("multigrid: an element is not finite".into()));
        }
        let mut real: Vec<f64> = values.iter().map(|v| sign * v.real()).collect();
        if T::PARTS == 2 {
            // For a matrix k + i * d, where d is diagonal, k + |d| is a much better
            // approximation than k.
            for at in stream.read(&helper.diagonal)? {
                let at = at as usize; // all are there, because they are not 0
                real[at] += values[at].imaginary().abs();
            }
        }
        Ok(real)
    }

    /// Queues `y = alpha * a * x + beta * y`, and returns without waiting for it. If
    /// `beta` is 0, `y` can have any values before.
    ///
    /// The first call analyses the matrix, which waits for the GPU.
    pub fn multiply(&mut self, alpha: T, x: &Buffer<T>, beta: T, y: &mut Buffer<T>) -> Result<()> {
        self.run(Op::Plain, alpha, x, beta, y)
    }

    /// Like [`multiply`](Self::multiply), with the transpose of the matrix. This does not
    /// conjugate complex numbers.
    ///
    /// This is slower, and the last digits can differ from run to run. If you need it
    /// often, make a second matrix with [`transposed`](Self::transposed).
    pub fn multiply_transposed(
        &mut self,
        alpha: T,
        x: &Buffer<T>,
        beta: T,
        y: &mut Buffer<T>,
    ) -> Result<()> {
        self.run(Op::Transposed, alpha, x, beta, y)
    }

    /// Like [`multiply_transposed`](Self::multiply_transposed), with the conjugate transpose
    /// of the matrix. For real numbers, there is no difference.
    pub fn multiply_conjugate_transposed(
        &mut self,
        alpha: T,
        x: &Buffer<T>,
        beta: T,
        y: &mut Buffer<T>,
    ) -> Result<()> {
        // So that real matrices do not need another plan.
        let op = match T::PARTS {
            1 => Op::Transposed,
            _ => Op::ConjugateTransposed,
        };
        self.run(op, alpha, x, beta, y)
    }

    fn run(&mut self, op: Op, alpha: T, x: &Buffer<T>, beta: T, y: &mut Buffer<T>) -> Result<()> {
        let [mut y_len, mut x_len] = self.shape;
        if op != Op::Plain {
            std::mem::swap(&mut x_len, &mut y_len);
        }
        for (what, len, needed) in [("x", x.len(), x_len), ("y", y.len(), y_len)] {
            if len != needed {
                return Err(invalid(format!(
                    "the product needs {needed} elements in `{what}`, not {len}"
                )));
            }
        }
        x.memory().use_on(self.stream)?;
        y.memory().use_on(self.stream)?;
        if beta == T::zeroed() {
            // For long rows, rocSPARSE computes 0 * y, which can be NaN.
            self.stream.fill_zero(y)?;
        }
        self.queue(op, alpha, x, beta, y)
    }

    /// The vectors must have the right sizes, and may be used on this stream. If `beta` is
    /// 0, `y` has to be finite.
    fn queue(&mut self, op: Op, alpha: T, x: &Buffer<T>, beta: T, y: &mut Buffer<T>) -> Result<()> {
        // SAFETY: guaranteed by the callers, which are all in this module.
        unsafe { self.queue_raw(op, alpha, x.raw(), beta, y.raw()) }
    }

    /// Like `queue`, for vectors that can be part of a buffer.
    ///
    /// # Safety
    /// Both must have the right sizes, and may be used on this stream.
    unsafe fn queue_raw(&mut self, op: Op, alpha: T, x: *mut T, beta: T, y: *mut T) -> Result<()> {
        let new = self.plans[op as usize].is_none();
        if new {
            self.plans[op as usize] = Some(Plan {
                matrix: null_mut(),
                x: null_mut(),
                y: null_mut(),
                work: None,
            });
        }
        let ready = if new { self.prepare(op, x, y) } else { Ok(()) };
        if ready.is_err() {
            // So that the next call does not use half a plan.
            if let Some(plan) = self.plans[op as usize].take() {
                self.destroy(&plan);
            }
            return ready;
        }
        let plan = self.plans[op as usize].as_ref().expect("made above");
        let work = plan.work.as_ref().map_or(null_mut(), |w| w.raw().cast());
        self.stream.device().with_current(|| {
            // SAFETY: the vectors have the sizes from `prepare`, and all memory is on
            // this device. hipSPARSE reads the factors before it returns.
            unsafe {
                let code = hs::hipsparseDnVecSetValues(plan.x, x.cast());
                check_sparse("hipsparseDnVecSetValues", code)?;
                let code = hs::hipsparseDnVecSetValues(plan.y, y.cast());
                check_sparse("hipsparseDnVecSetValues", code)?;
                let (alpha, beta) = ((&raw const alpha).cast(), (&raw const beta).cast());
                let code = hs::hipsparseSpMV(
                    self.handle,
                    op.raw(),
                    alpha,
                    plan.matrix,
                    plan.x,
                    beta,
                    plan.y,
                    T::DATA_TYPE,
                    op.algorithm(),
                    work,
                );
                check_sparse("hipsparseSpMV", code)
            }
        })
    }

    /// Fills in the empty plan. Each direction has its own description of the matrix,
    /// because hipSPARSE keeps the result of the analysis there.
    fn prepare(&mut self, op: Op, x: *mut T, y: *mut T) -> Result<()> {
        let [rows, cols] = self.shape.map(|n| n as i64);
        let len = self.len as i64;
        let (x_len, y_len) = match op {
            Op::Plain => (cols, rows),
            _ => (rows, cols),
        };
        let (offsets, columns) = (self.offsets.raw().cast(), self.columns.raw().cast());
        let values = self.values.raw().cast();
        let (handle, one) = (self.handle, T::new(1.0));
        let one: *const c_void = (&raw const one).cast();
        let plan = self.plans[op as usize]
            .as_mut()
            .expect("the caller made it");
        let device = self.stream.device();
        let int = hs::hipsparseIndexType_t::HIPSPARSE_INDEX_32I;
        let base = hs::hipsparseIndexBase_t::HIPSPARSE_INDEX_BASE_ZERO;
        let mut size = 0;
        // SAFETY: valid destinations, arrays that were checked and live as long as the
        // plan, and vectors of the right sizes.
        device.with_current(|| unsafe {
            let code = hs::hipsparseCreateCsr(
                &mut plan.matrix,
                rows,
                cols,
                len,
                offsets,
                columns,
                values,
                int,
                int,
                base,
                T::DATA_TYPE,
            );
            check_sparse("hipsparseCreateCsr", code)?;
            for (to, v, len) in [(&mut plan.x, x, x_len), (&mut plan.y, y, y_len)] {
                let code = hs::hipsparseCreateDnVec(to, len, v.cast(), T::DATA_TYPE);
                check_sparse("hipsparseCreateDnVec", code)?;
            }
            let code = hs::hipsparseSpMV_bufferSize(
                handle,
                op.raw(),
                one,
                plan.matrix,
                plan.x,
                one,
                plan.y,
                T::DATA_TYPE,
                op.algorithm(),
                &mut size,
            );
            check_sparse("hipsparseSpMV_bufferSize", code)
        })?;
        // It wants null for size 0, which is what an empty buffer has.
        // SAFETY: only hipSPARSE uses it, and does not expect anything in it.
        let work = unsafe { Buffer::<u8>::uninit(device, size)? };
        let to = work.raw().cast();
        plan.work = Some(work);
        // SAFETY: as above, and `to` has the size that was asked for.
        device.with_current(|| unsafe {
            let code = hs::hipsparseSpMV_preprocess(
                handle,
                op.raw(),
                one,
                plan.matrix,
                plan.x,
                one,
                plan.y,
                T::DATA_TYPE,
                op.algorithm(),
                to,
            );
            check_sparse("hipsparseSpMV_preprocess", code)
        })
    }
}

impl<T> Sparse<'_, T> {
    /// Nothing may use the plan any more, also on the GPU.
    fn destroy(&self, plan: &Plan) {
        let _ = self.stream.device().with_current(|| {
            // SAFETY: created by hipSPARSE and destroyed once.
            unsafe {
                if !plan.matrix.is_null() {
                    let code = hs::hipsparseDestroySpMat(plan.matrix.cast_const());
                    check_sparse("hipsparseDestroySpMat", code)?;
                }
                for v in [plan.x, plan.y] {
                    if !v.is_null() {
                        let code = hs::hipsparseDestroyDnVec(v.cast_const());
                        check_sparse("hipsparseDestroyDnVec", code)?;
                    }
                }
            }
            Ok::<_, Error>(())
        });
    }
}

impl<T> Drop for Sparse<'_, T> {
    fn drop(&mut self) {
        // Queued products may still use the results of the analysis.
        let _ = self.stream.synchronize();
        for plan in self.plans.iter().flatten() {
            self.destroy(plan);
        }
        if !self.handle.is_null() {
            let _ = self.stream.device().with_current(|| {
                // SAFETY: created by hipsparseCreate and destroyed once.
                check_sparse("hipsparseDestroy", unsafe {
                    hs::hipsparseDestroy(self.handle)
                })
            });
        }
    }
}

/// How [`conjugate_gradient`], [`bicgstab`] or [`gmres`] ended.
#[derive(Debug, Clone, Copy, PartialEq)]
#[must_use = "`x` may not be a solution"]
pub struct Solved {
    /// Whether `residual` is as small as you asked for.
    pub converged: bool,
    pub steps: usize,
    /// The length of `b - a * x`, relative to the length of `b`. This is computed from
    /// the final `x`.
    pub residual: f64,
}

/// Solves `a * x = b` step by step, for a symmetric positive definite matrix, or a
/// Hermitian one with complex numbers. This waits for the GPU.
///
/// Starts from the values in `x`, so a good guess saves steps, and zeros are fine. Stops
/// when the residual (see [`Solved`]) is at most `tolerance`, after `max_steps`, or when
/// rounding errors prevent any more progress. The larger the system, the earlier that
/// happens: with millions of unknowns, `f32` may not even reach 1e-4, so prefer `f64`.
///
/// Scales the system by the diagonal of `a` (the Jacobi preconditioner), unless you called
/// [`Sparse::multigrid`] or [`Sparse::incomplete_lu`].
///
/// Returns [`Error::InvalidSystem`] if it notices that `a` is not positive definite. It
/// does **not** check whether `a` is symmetric, and does not converge if it is not. Use
/// [`bicgstab`] then, also for complex matrices that are symmetric but not Hermitian.
///
/// The first call for a matrix loads some kernels, and compiles them if they are not in
/// [`cache_dir`](crate::cache_dir) yet.
pub fn conjugate_gradient<T: Field>(
    a: &mut Sparse<'_, T>,
    b: &Buffer<T>,
    x: &mut Buffer<T>,
    tolerance: f64,
    max_steps: usize,
) -> Result<Solved> {
    let what = "conjugate_gradient";
    solve(what, a, b, x, tolerance, |a, helper, size, w, x| {
        let indefinite = || invalid(format!("{what}: the matrix is not positive definite"));
        let (stream, n) = (w.stream, b.len());
        if !helper.is_positive(stream)? {
            return Err(indefinite());
        }
        let [mut r, mut p, mut q] = vectors(stream, n)?;
        let Helper { scale, better, .. } = helper;
        // Only `better` needs this.
        let mut z = Buffer::zeroed(stream, if better.is_some() { n } else { 0 })?;
        let one = T::new(1.0);
        let mut steps = 0;
        let mut last = f64::INFINITY;
        loop {
            let residual = w.residual(a, b, x, &mut r)? / size;
            let converged = residual <= tolerance;
            let progress = residual < last / 2.0; // false for NaN
            if converged || !progress || steps >= max_steps {
                return Ok(Solved {
                    converged,
                    steps,
                    residual,
                });
            }
            last = residual;
            let k = w.kernels.clone();
            // SAFETY of all launches: see `Work::map`.
            unsafe {
                if let Some(better) = better {
                    w.apply(better, &r, &mut z)?;
                    stream.copy(&z, &mut p)?;
                    w.map(&k.curvature, |s, n, m| (s, &r, &z, n, m))?;
                } else {
                    w.map(&k.start, |s, n, m| (s, &mut p, &r, &*scale, n, m))?;
                }
                w.start(limit::<T>(tolerance, residual) * size)?;
            }
            while steps < max_steps {
                for _ in 0..batch(steps, max_steps, better.is_some()) {
                    a.queue(Op::Plain, one, &p, T::new(0.0), &mut q)?;
                    unsafe {
                        w.map(&k.curvature, |s, n, m| (s, &p, &q, n, m))?;
                        w.finish(&k.finish_curvature)?;
                        w.map_with_state(&k.advance, |state, s, n, m| {
                            (state, s, &mut *x, &mut r, &p, &q, &*scale, n, m)
                        })?;
                        if let Some(better) = better {
                            w.finish(&k.finish_residual)?;
                            w.apply(better, &r, &mut z)?;
                            w.map(&k.curvature, |s, n, m| (s, &r, &z, n, m))?;
                            w.finish(&k.finish_beta)?;
                            w.map_with_state(&k.direction_lu, |state, _, n, m| {
                                (state, &mut p, &z, n, m)
                            })?;
                        } else {
                            w.finish(&k.finish_advance)?;
                            w.map_with_state(&k.direction, |state, _, n, m| {
                                (state, &mut p, &r, &*scale, n, m)
                            })?;
                        }
                    }
                }
                let state = w.state()?;
                steps = state.steps as usize;
                match state.end {
                    RUNNING => {}
                    INDEFINITE => return Err(indefinite()),
                    _ => break,
                }
            }
        }
    })
}

/// Solves `a * x = b` step by step, for any square matrix (the BiCGSTAB method). This
/// waits for the GPU.
///
/// Like [`conjugate_gradient`], which is faster and more reliable for the matrices that it
/// supports. A step here has two products with the matrix.
///
/// **This does not work for every matrix.** It usually does if the diagonal is large
/// compared to the rest of each row, and [`Sparse::incomplete_lu`] can help. If it gets
/// stuck, [`Solved::converged`] is false, and `x` is the best solution so far, which may be
/// the one that you passed. Try [`gmres`] then.
pub fn bicgstab<T: Field>(
    a: &mut Sparse<'_, T>,
    b: &Buffer<T>,
    x: &mut Buffer<T>,
    tolerance: f64,
    max_steps: usize,
) -> Result<Solved> {
    solve("bicgstab", a, b, x, tolerance, |a, helper, size, w, x| {
        let (stream, n) = (w.stream, b.len());
        let [mut r, mut r0, mut p, mut y, mut v, mut z, mut t, mut best] = vectors(stream, n)?;
        let Helper { scale, better, .. } = helper;
        let (one, zero) = (T::new(1.0), T::new(0.0));
        let mut steps = 0;
        // The residual of `best`.
        let mut last = f64::INFINITY;
        loop {
            let residual = w.residual(a, b, x, &mut r)? / size;
            let converged = residual <= tolerance;
            let progress = residual < last / 2.0; // false for NaN
            if converged || !progress || steps >= max_steps {
                let better = converged || residual < last || last == f64::INFINITY;
                if !better {
                    stream.copy(&best, x)?;
                }
                return Ok(Solved {
                    converged,
                    steps,
                    residual: if better { residual } else { last },
                });
            }
            last = residual;
            stream.copy(x, &mut best)?;
            let k = w.kernels.clone();
            // SAFETY of all launches: see `Work::map`.
            unsafe {
                w.map(&k.bi_start, |s, n, m| {
                    (s, &mut r0, &mut p, &mut y, &r, &*scale, n, m)
                })?;
                if let Some(better) = better {
                    w.apply(better, &p, &mut y)?;
                }
                w.start(limit::<T>(tolerance, residual) * size)?;
            }
            while steps < max_steps {
                for _ in 0..batch(steps, max_steps, better.is_some()) {
                    a.queue(Op::Plain, one, &y, zero, &mut v)?;
                    unsafe {
                        w.map(&k.curvature, |s, n, m| (s, &r0, &v, n, m))?;
                        w.finish(&k.finish_alpha)?;
                        w.map_with_state(&k.half_step, |state, _, n, m| {
                            (state, &mut r, &mut z, &v, &*scale, n, m)
                        })?;
                        if let Some(better) = better {
                            w.apply(better, &r, &mut z)?;
                        }
                    }
                    a.queue(Op::Plain, one, &z, zero, &mut t)?;
                    unsafe {
                        w.map(&k.stabilize, |s, n, m| (s, &r, &t, n, m))?;
                        w.finish(&k.finish_stabilize)?;
                        w.map_with_state(&k.full_step, |state, s, n, m| {
                            (state, s, &mut *x, &mut r, &r0, &y, &z, &t, n, m)
                        })?;
                        w.finish(&k.finish_full_step)?;
                        w.map_with_state(&k.turn, |state, _, n, m| {
                            (state, &mut p, &mut y, &r, &v, &*scale, n, m)
                        })?;
                        if let Some(better) = better {
                            w.apply(better, &p, &mut y)?;
                        }
                    }
                }
                let state = w.state()?;
                steps = state.steps as usize;
                if state.end != RUNNING {
                    break;
                }
            }
        }
    })
}

/// What the solvers have in common: checks everything, handles `b` = 0, and calls `run`
/// with `a`, its preconditioner, the length of `b`, a workspace and `x`.
fn solve<T: Field>(
    what: &str,
    a: &mut Sparse<'_, T>,
    b: &Buffer<T>,
    x: &mut Buffer<T>,
    tolerance: f64,
    run: impl FnOnce(
        &mut Sparse<'_, T>,
        &mut Helper<'_, T>,
        f64,
        &mut Work<'_>,
        &mut Buffer<T>,
    ) -> Result<Solved>,
) -> Result<Solved> {
    let ([rows, cols], stream) = (a.shape, a.stream);
    if [cols, b.len(), x.len()] != [rows; 3] {
        return Err(invalid(format!(
            "{what}: needs a square matrix and vectors of that size, not {rows}x{cols}, {} \
             and {}",
            b.len(),
            x.len()
        )));
    }
    if tolerance.is_nan() || tolerance < 0.0 {
        return Err(invalid(format!(
            "{what}: the tolerance can not be {tolerance}"
        )));
    }
    b.memory().use_on(stream)?;
    x.memory().use_on(stream)?;
    let kernels = a.kernels()?;
    let mut work = Work::new(stream, kernels, rows as u32)?;
    let size = work.norm(b)?;
    if size == 0.0 {
        stream.fill_zero(x)?;
        return Ok(Solved {
            converged: true,
            steps: 0,
            residual: 0.0,
        });
    }
    work.size = size;
    // Only taken out while `a` is in use, so that both can be borrowed.
    let mut helper = a.helper.take().expect("square matrices have one");
    let result = run(a, &mut helper, size, &mut work, x);
    a.helper = Some(helper);
    result
}

fn vectors<T: Field, const N: usize>(stream: &Stream, n: usize) -> Result<[Buffer<T>; N]> {
    let all = (0..N).map(|_| Buffer::zeroed(stream, n));
    let all = all.collect::<Result<Vec<_>>>()?;
    Ok(all.try_into().expect("made as many"))
}

/// The relative residual to stop at, and then compute the real one, when starting from
/// `residual`. Once it is that much smaller, only rounding errors are left in it.
fn limit<T: Field>(tolerance: f64, residual: f64) -> f64 {
    tolerance.max(residual * 10.0 * T::EPS)
}

/// How many steps to queue before looking at the state. Those after the end do nothing but
/// take time, so this is only a small part of the ones so far, above all for slow steps.
fn batch(steps: usize, max_steps: usize, slow: bool) -> usize {
    let least = if slow { 1 } else { 4 };
    (steps / 16).clamp(least, 32).min(max_steps - steps)
}

macro_rules! kernels {
    ($($name:ident)*) => {
        /// From `sparse.hip`.
        // Some are only for eigenvalues.
        #[cfg_attr(not(feature = "rocsolver"), allow(dead_code))]
        #[derive(Debug, Clone)]
        struct Kernels {
            $($name: Kernel,)*
        }

        impl Kernels {
            fn new<T: Field>(stream: &Stream) -> Result<Self> {
                let options = [&["-O3"], T::DEFINES].concat();
                let (device, source) = (stream.device(), include_str!("sparse.hip"));
                let module = match crate::cache_dir() {
                    Some(dir) => Module::compile_cached(device, source, &options, dir)?,
                    None => Module::compile(device, source, &options)?,
                };
                Ok(Kernels {
                    $($name: module.kernel(stringify!($name))?,)*
                })
            }
        }
    };
}
kernels! {
    squares finish_squares
    start finish_start curvature finish_curvature advance finish_advance direction
    bi_start finish_alpha half_step stabilize finish_stabilize full_step finish_full_step turn
    lower upper finish_residual finish_beta direction_lu
    enter leave first_smooth smooth remaining times add_times
    invert_diagonal gather split
    first_vector project finish_project subtract finish_length next_vector combine improve
    move_vector put_unit noise
    find_diagonal most_elements conjugate spread
    real_parts add_damping largest divide row_weights arrange
}

/// Like in `sparse.hip`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct State {
    pq: f64,
    rr: f64,
    enough: f64,
    end: f64,
    steps: f64,
    /// Only for the GPU, which uses half of it for real numbers.
    rest: [f64; 8],
}

// SAFETY: only has `f64` fields, so there is no padding, and all bytes are valid.
unsafe impl Zeroable for State {}
unsafe impl Pod for State {}

/// Values of `State::end`.
const RUNNING: f64 = 0.0;
const INDEFINITE: f64 = 2.0;

const BLOCK: u32 = 256;
/// Enough to fill the GPU, and few enough to add up their sums quickly.
const MOST_BLOCKS: usize = 1024;

/// Runs the kernels of a solver on vectors with `n` elements.
struct Work<'a> {
    stream: &'a Stream,
    kernels: Kernels,
    n: u32,
    /// Three for each block.
    sums: Buffer<f64>,
    state: Buffer<State>,
    /// The length of the right side.
    size: f64,
}

impl<'a> Work<'a> {
    fn new(stream: &'a Stream, kernels: Kernels, n: u32) -> Result<Self> {
        Ok(Work {
            stream,
            kernels,
            n,
            sums: Buffer::zeroed(stream, 3 * MOST_BLOCKS)?,
            state: Buffer::zeroed(stream, 1)?,
            size: 1.0,
        })
    }

    fn blocks(&self) -> u32 {
        self.n.div_ceil(4 * BLOCK).min(MOST_BLOCKS as u32)
    }

    /// Queues a kernel for whole vectors. `args` gets the sums, the number of elements, and
    /// how many of these each block has.
    ///
    /// # Safety
    /// The arguments must match the kernel in `sparse.hip`, and all vectors must have `n`
    /// elements.
    unsafe fn map<'w, A: Args>(
        &'w mut self,
        kernel: &Kernel,
        args: impl FnOnce(&'w mut Buffer<f64>, u32, u32) -> A,
    ) -> Result<()> {
        unsafe { self.map_with_state(kernel, |_, sums, n, per_block| args(sums, n, per_block)) }
    }

    /// Like `map`, for kernels that also read the state.
    ///
    /// # Safety
    /// As for `map`.
    unsafe fn map_with_state<'w, A: Args>(
        &'w mut self,
        kernel: &Kernel,
        args: impl FnOnce(&'w Buffer<State>, &'w mut Buffer<f64>, u32, u32) -> A,
    ) -> Result<()> {
        let (blocks, n) = (self.blocks(), self.n);
        let args = args(&self.state, &mut self.sums, n, n.div_ceil(blocks));
        // SAFETY: the caller guarantees the arguments. The kernels stay within `n` elements
        // of each vector and three sums for each block.
        unsafe { self.stream.launch(kernel, Grid::new(blocks, BLOCK), args) }
    }

    /// Queues a kernel that adds up the sums and updates the state.
    ///
    /// # Safety
    /// It must take these, and the number of blocks.
    unsafe fn finish(&mut self, kernel: &Kernel) -> Result<()> {
        let blocks = self.blocks();
        let args = (&mut self.state, &self.sums, blocks);
        // SAFETY: guaranteed by the caller. It reads three sums for each block.
        unsafe { self.stream.launch(kernel, Grid::new(1, BLOCK), args) }
    }

    /// Queues starting with the current sum as `rz`, until the residual is `enough`.
    fn start(&mut self, enough: f64) -> Result<()> {
        let blocks = self.blocks();
        let args = (&mut self.state, &self.sums, blocks, enough * enough);
        let kernel = &self.kernels.finish_start;
        // SAFETY: the arguments match, and it reads three sums for each block.
        unsafe { self.stream.launch(kernel, Grid::new(1, BLOCK), args) }
    }

    /// Queues computing `z` from `r`, so that the matrix times `z` is about `r`, except for
    /// a constant factor, which does not matter to the solvers.
    ///
    /// # Safety
    /// Both must have `n` elements and be usable on this stream.
    unsafe fn apply<T: Field>(
        &self,
        better: &mut Better<'_, T>,
        r: &Buffer<T>,
        z: &mut Buffer<T>,
    ) -> Result<()> {
        // SAFETY: guaranteed by the caller.
        unsafe {
            match better {
                Better::Lu(factors) => self.solve_lu(factors, r, z),
                Better::Multigrid { levels, .. } => {
                    (0..T::PARTS).try_for_each(|part| self.cycle(levels, part, r, z))
                }
            }
        }
    }

    /// Queues one round through all levels: smooth, solve what remains on the next level,
    /// and smooth again. That is symmetric if the matrix is.
    ///
    /// This is for one part of complex numbers, and leaves the other one in `z` as it is.
    ///
    /// # Safety
    /// As for `apply`, and `part` must be less than `T::PARTS`.
    unsafe fn cycle<T: Field>(
        &self,
        levels: &mut [Level],
        part: u32,
        r: &Buffer<T>,
        z: &mut Buffer<T>,
    ) -> Result<()> {
        let (stream, k) = (self.stream, &self.kernels);
        let grid = |n| Grid::covering(n, BLOCK);
        macro_rules! run {
            ($kernel:ident, $n:expr, ($($arg:expr),*) $(, $rows:expr)?) => {{
                let n: u32 = $n;
                run!(@ $kernel, n, ($($arg),*) $(, $rows)?)
            }};
            (@ $kernel:ident, $n:ident, ($($arg:expr),*)) => {
                stream.launch(&k.$kernel, grid($n), ($($arg,)* $n))?
            };
            (@ $kernel:ident, $n:ident, ($($arg:expr),*), $rows:expr) => {{
                let m: &Rows<f32> = $rows;
                let (starts, lengths) = (&m.starts, &m.lengths);
                let args = ($($arg,)* starts, lengths, &m.columns, &m.values, m.stride, $n);
                stream.launch(&k.$kernel, grid($n), args)?
            }};
        }
        // SAFETY of all launches: the arguments match. `multigrid` made matrices and vectors
        // whose sizes fit together, with `n` rows on the first level.
        unsafe {
            run!(enter, self.n, (&mut levels[0].b, r, 1.0 / self.size, part));
            for i in 0..levels.len() {
                let (l, rest) = levels[i..].split_first_mut().expect("not empty");
                if let Next::Inverse(inverse) = &l.next {
                    run!(times, l.n, (&mut l.x, &l.b), inverse);
                    continue;
                }
                run!(first_smooth, l.n, (&mut l.x, &l.b, &l.weights));
                if let Next::Coarser { down, .. } = &l.next {
                    run!(remaining, l.n, (&mut l.y, &l.x, &l.b), &l.a);
                    run!(times, rest[0].n, (&mut rest[0].b, &l.y), down);
                }
            }
            for i in (0..levels.len()).rev() {
                let (l, rest) = levels[i..].split_first_mut().expect("not empty");
                if let Next::Coarser { up, .. } = &l.next {
                    run!(add_times, l.n, (&mut l.x, &rest[0].x), up);
                }
                if !matches!(l.next, Next::Inverse(_)) {
                    run!(smooth, l.n, (&mut l.y, &l.x, &l.b, &l.weights), &l.a);
                    std::mem::swap(&mut l.x, &mut l.y);
                }
            }
            run!(leave, self.n, (z, &levels[0].x, part));
        }
        Ok(())
    }

    /// Queues solving `l * u * z = r`. All vectors have `n` elements.
    ///
    /// # Safety
    /// The vectors must be usable on this stream.
    unsafe fn solve_lu<T: Field>(
        &self,
        f: &mut Factors<'_, T>,
        r: &Buffer<T>,
        z: &mut Buffer<T>,
    ) -> Result<()> {
        let k = &self.kernels;
        let groups = || f.groups.windows(2).map(|g| (g[0], g[1] - g[0]));
        let t = &f.lower;
        for (first, count) in groups() {
            let args = (
                &mut f.w, r, &f.rows, &t.starts, &t.lengths, &t.columns, &t.values, t.stride,
                first, count,
            );
            let grid = Grid::covering(count, BLOCK);
            // SAFETY: the arguments match. `incomplete_lu` made the factors, whose columns
            // are less than `n`, and groups of rows that only need earlier ones.
            unsafe { self.stream.launch(&k.lower, grid, args)? };
        }
        let t = &f.upper;
        for (first, count) in groups().rev() {
            let args = (
                &mut *z, &mut f.w, &f.rows, &f.inverse, &t.starts, &t.lengths, &t.columns,
                &t.values, t.stride, first, count,
            );
            let grid = Grid::covering(count, BLOCK);
            // SAFETY: as above, with later ones.
            unsafe { self.stream.launch(&k.upper, grid, args)? };
        }
        Ok(())
    }

    /// The length of `v`, which has `n` elements. Waits for the GPU.
    fn norm<T: Field>(&mut self, v: &Buffer<T>) -> Result<f64> {
        let k = self.kernels.clone();
        // SAFETY: the arguments match.
        unsafe {
            self.map(&k.squares, |sums, n, per_block| (sums, v, n, per_block))?;
            self.finish(&k.finish_squares)?;
        }
        Ok(self.state()?.rr.sqrt())
    }

    /// Computes `r = b - a * x` and its length. The solvers update `r` in each step, but
    /// that drifts away from the truth. Waits for the GPU.
    fn residual<T: Field>(
        &mut self,
        a: &mut Sparse<'_, T>,
        b: &Buffer<T>,
        x: &Buffer<T>,
        r: &mut Buffer<T>,
    ) -> Result<f64> {
        self.stream.copy(b, r)?;
        a.multiply(T::new(-1.0), x, T::new(1.0), r)?;
        self.norm(r)
    }

    /// Waits for the GPU.
    fn state(&self) -> Result<State> {
        Ok(self.stream.read(&self.state)?[0])
    }
}

/// What to do with the matrix in a product.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Op {
    Plain,
    Transposed,
    ConjugateTransposed,
}

impl Op {
    fn raw(self) -> hs::hipsparseOperation_t {
        type Raw = hs::hipsparseOperation_t;
        match self {
            Op::Plain => Raw::HIPSPARSE_OPERATION_NON_TRANSPOSE,
            Op::Transposed => Raw::HIPSPARSE_OPERATION_TRANSPOSE,
            Op::ConjugateTransposed => Raw::HIPSPARSE_OPERATION_CONJUGATE_TRANSPOSE,
        }
    }

    /// The default one is the fastest, but does not support the transpose.
    fn algorithm(self) -> hs::hipsparseSpMVAlg_t {
        match self {
            Op::Plain => hs::hipsparseSpMVAlg_t::HIPSPARSE_SPMV_ALG_DEFAULT,
            _ => hs::hipsparseSpMVAlg_t::HIPSPARSE_SPMV_CSR_ALG2,
        }
    }
}

/// For each row, the length of the longest chain of rows before it that depend on each
/// other. Rows with the same length are independent. This also counts dependencies in the
/// other direction, since these matter for the upper factor.
fn chains(offsets: &[i32], columns: &[i32]) -> Vec<u32> {
    let mut length = vec![0; offsets.len() - 1];
    for r in 0..length.len() {
        let row = &columns[offsets[r] as usize..offsets[r + 1] as usize];
        let before = row.iter().take_while(|&&c| (c as usize) < r);
        let most = before.map(|&c| length[c as usize] + 1).max();
        length[r] = length[r].max(most.unwrap_or(0));
        // Rows after this one, even if these do not have an element for it.
        for &c in row.iter().rev().take_while(|&&c| c as usize > r) {
            length[c as usize] = length[c as usize].max(length[r] + 1);
        }
    }
    length
}

/// Gives each row the first number that no row has which depends on it, or the other way
/// round.
fn colors(offsets: &[i32], columns: &[i32]) -> Vec<u32> {
    let n = offsets.len() - 1;
    let row = |r: usize| &columns[offsets[r] as usize..offsets[r + 1] as usize];
    // The rows that have an element in each column.
    let mut starts = vec![0; n + 1];
    for &c in columns {
        starts[c as usize + 1] += 1;
    }
    for c in 0..n {
        starts[c + 1] += starts[c];
    }
    let mut next = starts.clone();
    let mut users = vec![0i32; columns.len()];
    for r in 0..n {
        for &c in row(r) {
            users[next[c as usize]] = r as i32;
            next[c as usize] += 1;
        }
    }
    let mut color = vec![u32::MAX; n];
    // The last row that could not have each color.
    let mut taken = Vec::new();
    for r in 0..n {
        for &other in row(r).iter().chain(&users[starts[r]..starts[r + 1]]) {
            let c = color[other as usize];
            if c != u32::MAX {
                taken[c as usize] = r;
            }
        }
        let free = taken.iter().position(|&t| t != r).unwrap_or(taken.len());
        if free == taken.len() {
            taken.push(usize::MAX);
        }
        color[r] = free as u32;
    }
    color
}

fn invalid(why: String) -> Error {
    Error::InvalidSystem(why)
}

fn check_shape(rows: usize, cols: usize, len: usize) -> Result<()> {
    if rows == 0 || cols == 0 {
        return Err(invalid(format!(
            "a sparse matrix can not have the size {rows}x{cols}"
        )));
    }
    match rows.max(cols).max(len) >= i32::MAX as usize {
        true => Err(Error::SizeOverflow),
        false => Ok(()),
    }
}

mod sealed {
    use super::{Complex, hs};
    use std::ffi::c_void;

    /// # Safety
    /// As for the hipSPARSE functions.
    #[allow(clippy::missing_safety_doc, clippy::too_many_arguments)]
    pub trait Number: Copy + Send + Sync + PartialEq {
        const DATA_TYPE: hs::hipDataType;
        /// The distance from 1 to the next number.
        const EPS: f64;
        /// 2 for complex numbers, or 1.
        const PARTS: u32;
        /// For compiling `sparse.hip`.
        const DEFINES: &[&str];
        fn new(x: f64) -> Self;
        fn real(self) -> f64;
        fn imaginary(self) -> f64;
        fn is_finite(self) -> bool;
        /// One divided by this, which is not 0.
        fn inverse(self) -> Self;
        /// Ignores the imaginary part for real numbers.
        fn from_parts(re: f64, im: f64) -> Self;
        fn plus(self, other: Self) -> Self;
        unsafe fn ilu_size(
            h: hs::hipsparseHandle_t,
            n: i32,
            len: i32,
            matrix: hs::hipsparseMatDescr_t,
            values: *mut Self,
            offsets: *const i32,
            columns: *const i32,
            info: hs::csrilu02Info_t,
            size: *mut i32,
        ) -> hs::hipsparseStatus_t;
        unsafe fn ilu_analysis(
            h: hs::hipsparseHandle_t,
            n: i32,
            len: i32,
            matrix: hs::hipsparseMatDescr_t,
            values: *const Self,
            offsets: *const i32,
            columns: *const i32,
            info: hs::csrilu02Info_t,
            policy: hs::hipsparseSolvePolicy_t,
            work: *mut c_void,
        ) -> hs::hipsparseStatus_t;
        unsafe fn ilu(
            h: hs::hipsparseHandle_t,
            n: i32,
            len: i32,
            matrix: hs::hipsparseMatDescr_t,
            values: *mut Self,
            offsets: *const i32,
            columns: *const i32,
            info: hs::csrilu02Info_t,
            policy: hs::hipsparseSolvePolicy_t,
            work: *mut c_void,
        ) -> hs::hipsparseStatus_t;
    }

    macro_rules! number {
        (
            $t:ty, $data:ident, $eps:expr, $parts:literal, $defines:expr, $size:ident, $analysis:ident, $ilu:ident,
            { $($methods:tt)* }
        ) => {
            // SAFETY of all calls: guaranteed by the caller.
            impl Number for $t {
                const DATA_TYPE: hs::hipDataType = hs::hipDataType::$data;
                const EPS: f64 = $eps;
                const PARTS: u32 = $parts;
                const DEFINES: &[&str] = &$defines;
                $($methods)*
                fn plus(self, other: Self) -> Self {
                    self + other
                }
                unsafe fn ilu_size(
                    h: hs::hipsparseHandle_t,
                    n: i32,
                    len: i32,
                    matrix: hs::hipsparseMatDescr_t,
                    values: *mut Self,
                    offsets: *const i32,
                    columns: *const i32,
                    info: hs::csrilu02Info_t,
                    size: *mut i32,
                ) -> hs::hipsparseStatus_t {
                    unsafe {
                        hs::$size(h, n, len, matrix, values.cast(), offsets, columns, info, size)
                    }
                }
                unsafe fn ilu_analysis(
                    h: hs::hipsparseHandle_t,
                    n: i32,
                    len: i32,
                    matrix: hs::hipsparseMatDescr_t,
                    values: *const Self,
                    offsets: *const i32,
                    columns: *const i32,
                    info: hs::csrilu02Info_t,
                    policy: hs::hipsparseSolvePolicy_t,
                    work: *mut c_void,
                ) -> hs::hipsparseStatus_t {
                    unsafe {
                        hs::$analysis(
                            h, n, len, matrix, values.cast(), offsets, columns, info, policy, work,
                        )
                    }
                }
                unsafe fn ilu(
                    h: hs::hipsparseHandle_t,
                    n: i32,
                    len: i32,
                    matrix: hs::hipsparseMatDescr_t,
                    values: *mut Self,
                    offsets: *const i32,
                    columns: *const i32,
                    info: hs::csrilu02Info_t,
                    policy: hs::hipsparseSolvePolicy_t,
                    work: *mut c_void,
                ) -> hs::hipsparseStatus_t {
                    unsafe {
                        hs::$ilu(
                            h, n, len, matrix, values.cast(), offsets, columns, info, policy, work,
                        )
                    }
                }
            }
        };
    }
    number!(
        f32,
        HIP_R_32F,
        f32::EPSILON as f64,
        1,
        ["-DREAL=float"],
        hipsparseScsrilu02_bufferSize,
        hipsparseScsrilu02_analysis,
        hipsparseScsrilu02,
        {
            fn new(x: f64) -> Self {
                x as f32
            }
            fn real(self) -> f64 {
                self.into()
            }
            fn imaginary(self) -> f64 {
                0.0
            }
            fn is_finite(self) -> bool {
                self.is_finite()
            }
            fn from_parts(re: f64, _im: f64) -> Self {
                re as f32
            }
            fn inverse(self) -> Self {
                1.0 / self
            }
        }
    );
    number!(
        f64,
        HIP_R_64F,
        f64::EPSILON,
        1,
        ["-DREAL=double"],
        hipsparseDcsrilu02_bufferSize,
        hipsparseDcsrilu02_analysis,
        hipsparseDcsrilu02,
        {
            fn new(x: f64) -> Self {
                x
            }
            fn real(self) -> f64 {
                self
            }
            fn imaginary(self) -> f64 {
                0.0
            }
            fn is_finite(self) -> bool {
                self.is_finite()
            }
            fn from_parts(re: f64, _im: f64) -> Self {
                re
            }
            fn inverse(self) -> Self {
                1.0 / self
            }
        }
    );
    number!(
        Complex<f32>,
        HIP_C_32F,
        f32::EPSILON as f64,
        2,
        ["-DREAL=float", "-DCOMPLEX"],
        hipsparseCcsrilu02_bufferSize,
        hipsparseCcsrilu02_analysis,
        hipsparseCcsrilu02,
        {
            fn new(x: f64) -> Self {
                Complex::new(x as f32, 0.0)
            }
            fn real(self) -> f64 {
                self.re.into()
            }
            fn imaginary(self) -> f64 {
                self.im.into()
            }
            fn is_finite(self) -> bool {
                self.re.is_finite() && self.im.is_finite()
            }
            fn from_parts(re: f64, im: f64) -> Self {
                Complex::new(re as f32, im as f32)
            }
            fn inverse(self) -> Self {
                // Scaled, because squares could overflow.
                let size = self.re.abs().max(self.im.abs());
                (self / size).inv() / size
            }
        }
    );
    number!(
        Complex<f64>,
        HIP_C_64F,
        f64::EPSILON,
        2,
        ["-DREAL=double", "-DCOMPLEX"],
        hipsparseZcsrilu02_bufferSize,
        hipsparseZcsrilu02_analysis,
        hipsparseZcsrilu02,
        {
            fn new(x: f64) -> Self {
                Complex::new(x, 0.0)
            }
            fn real(self) -> f64 {
                self.re
            }
            fn imaginary(self) -> f64 {
                self.im
            }
            fn is_finite(self) -> bool {
                self.re.is_finite() && self.im.is_finite()
            }
            fn from_parts(re: f64, im: f64) -> Self {
                Complex::new(re, im)
            }
            fn inverse(self) -> Self {
                // Scaled, because squares could overflow.
                let size = self.re.abs().max(self.im.abs());
                (self / size).inv() / size
            }
        }
    );
}
