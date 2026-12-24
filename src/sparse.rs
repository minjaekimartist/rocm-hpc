//! Sparse matrices through hipSPARSE, which only store the elements that are not zero.
//!
//! [`Sparse`] multiplies vectors. [`conjugate_gradient`] solves large systems with
//! symmetric positive definite matrices, such as those from heat or elasticity, and
//! [`bicgstab`] is for other ones, such as those from flow. All work in `f32` and `f64`.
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
use std::{ffi::c_void, ptr::null_mut};

/// Element types of sparse matrices: `f32` and `f64`.
pub trait Real: Pod + sealed::Number {}
impl Real for f32 {}
impl Real for f64 {}

/// A sparse matrix on the GPU, stored row by row (CSR). Has at most `i32::MAX` elements.
#[derive(Debug)]
pub struct Sparse<'s, T> {
    stream: &'s Stream,
    shape: [usize; 2],
    len: usize,
    handle: hs::hipsparseHandle_t,
    /// For products with the matrix and its transpose. Made when first needed.
    plans: [Option<Plan>; 2],
    offsets: Buffer<i32>,
    columns: Buffer<i32>,
    values: Buffer<T>,
    /// One divided by the diagonal, or 1 where that is 0. Only for square matrices.
    scale: Option<Buffer<T>>,
    /// Whether all of the diagonal is positive.
    positive: bool,
    /// For the solvers. Made when first needed.
    kernels: Option<Kernels>,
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

impl<'s, T: Real> Sparse<'s, T> {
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
        let diagonal = |r: usize| {
            let row = offsets[r] as usize..offsets[r + 1] as usize;
            let at = columns[row.clone()].binary_search(&(r as i32));
            at.map_or(0.0, |at| values[row][at].get())
        };
        let mut positive = true;
        let scale = (rows == cols).then(|| {
            let one_over = |r| {
                let d = diagonal(r);
                positive &= d > 0.0;
                T::new(if d == 0.0 { 1.0 } else { 1.0 / d })
            };
            (0..rows).map(one_over).collect::<Vec<T>>()
        });
        let mut matrix = Sparse {
            stream,
            shape: [rows, cols],
            len: values.len(),
            handle: null_mut(),
            plans: [None, None],
            offsets: Buffer::from_slice(stream, offsets)?,
            columns: Buffer::from_slice(stream, columns)?,
            values: Buffer::from_slice(stream, values)?,
            scale: scale.map(|s| Buffer::from_slice(stream, &s)).transpose()?,
            positive,
            kernels: None,
        };
        stream.device().with_current(|| {
            // SAFETY: a valid destination, and then a valid handle and stream. If the
            // second call fails, `drop` destroys the handle.
            unsafe {
                check_sparse("hipsparseCreate", hs::hipsparseCreate(&mut matrix.handle))?;
                let code = hs::hipsparseSetStream(matrix.handle, stream.as_raw());
                check_sparse("hipsparseSetStream", code)
            }
        })?;
        Ok(matrix)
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

    /// Queues `y = alpha * a * x + beta * y`, and returns without waiting for it. If
    /// `beta` is 0, `y` can have any values before.
    ///
    /// The first call analyses the matrix, which waits for the GPU.
    pub fn multiply(&mut self, alpha: T, x: &Buffer<T>, beta: T, y: &mut Buffer<T>) -> Result<()> {
        self.run(false, alpha, x, beta, y)
    }

    /// Like [`multiply`](Self::multiply), with the transpose of the matrix.
    ///
    /// This is slower, and the last digits can differ from run to run. If you need it
    /// often, make a second matrix with rows and columns exchanged.
    pub fn multiply_transposed(
        &mut self,
        alpha: T,
        x: &Buffer<T>,
        beta: T,
        y: &mut Buffer<T>,
    ) -> Result<()> {
        self.run(true, alpha, x, beta, y)
    }

    fn run(
        &mut self,
        transposed: bool,
        alpha: T,
        x: &Buffer<T>,
        beta: T,
        y: &mut Buffer<T>,
    ) -> Result<()> {
        let [mut y_len, mut x_len] = self.shape;
        if transposed {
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
        if beta.get() == 0.0 {
            // For long rows, rocSPARSE computes 0 * y, which can be NaN.
            self.stream.fill_zero(y)?;
        }
        self.queue(transposed, alpha, x, beta, y)
    }

    /// The vectors must have the right sizes, and may be used on this stream. If `beta` is
    /// 0, `y` has to be finite.
    fn queue(
        &mut self,
        transposed: bool,
        alpha: T,
        x: &Buffer<T>,
        beta: T,
        y: &mut Buffer<T>,
    ) -> Result<()> {
        let new = self.plans[usize::from(transposed)].is_none();
        if new {
            self.plans[usize::from(transposed)] = Some(Plan {
                matrix: null_mut(),
                x: null_mut(),
                y: null_mut(),
                work: None,
            });
        }
        let ready = if new {
            self.prepare(transposed, x, y)
        } else {
            Ok(())
        };
        if ready.is_err() {
            // So that the next call does not use half a plan.
            if let Some(plan) = self.plans[usize::from(transposed)].take() {
                self.destroy(&plan);
            }
            return ready;
        }
        let plan = self.plans[usize::from(transposed)]
            .as_ref()
            .expect("made above");
        let work = plan.work.as_ref().map_or(null_mut(), |w| w.raw().cast());
        self.stream.device().with_current(|| {
            // SAFETY: the vectors have the sizes from `prepare`, and all memory is on
            // this device. hipSPARSE reads the factors before it returns.
            unsafe {
                let code = hs::hipsparseDnVecSetValues(plan.x, x.raw().cast());
                check_sparse("hipsparseDnVecSetValues", code)?;
                let code = hs::hipsparseDnVecSetValues(plan.y, y.raw().cast());
                check_sparse("hipsparseDnVecSetValues", code)?;
                let (alpha, beta) = ((&raw const alpha).cast(), (&raw const beta).cast());
                let code = hs::hipsparseSpMV(
                    self.handle,
                    op(transposed),
                    alpha,
                    plan.matrix,
                    plan.x,
                    beta,
                    plan.y,
                    T::DATA_TYPE,
                    algorithm(transposed),
                    work,
                );
                check_sparse("hipsparseSpMV", code)
            }
        })
    }

    /// Fills in the empty plan. Each direction has its own description of the matrix,
    /// because hipSPARSE keeps the result of the analysis there.
    fn prepare(&mut self, transposed: bool, x: &Buffer<T>, y: &Buffer<T>) -> Result<()> {
        let [rows, cols] = self.shape.map(|n| n as i64);
        let len = self.len as i64;
        let (offsets, columns) = (self.offsets.raw().cast(), self.columns.raw().cast());
        let values = self.values.raw().cast();
        let (handle, op, one) = (self.handle, op(transposed), T::new(1.0));
        let one: *const c_void = (&raw const one).cast();
        let plan = self.plans[usize::from(transposed)]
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
            for (to, v) in [(&mut plan.x, x), (&mut plan.y, y)] {
                let code =
                    hs::hipsparseCreateDnVec(to, v.len() as i64, v.raw().cast(), T::DATA_TYPE);
                check_sparse("hipsparseCreateDnVec", code)?;
            }
            let code = hs::hipsparseSpMV_bufferSize(
                handle,
                op,
                one,
                plan.matrix,
                plan.x,
                one,
                plan.y,
                T::DATA_TYPE,
                algorithm(transposed),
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
                op,
                one,
                plan.matrix,
                plan.x,
                one,
                plan.y,
                T::DATA_TYPE,
                algorithm(transposed),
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

/// How [`conjugate_gradient`] or [`bicgstab`] ended.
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

/// Solves `a * x = b` step by step, for a symmetric positive definite matrix. This waits
/// for the GPU.
///
/// Starts from the values in `x`, so a good guess saves steps, and zeros are fine. Stops
/// when the residual (see [`Solved`]) is at most `tolerance`, after `max_steps`, or when
/// rounding errors prevent any more progress. The larger the system, the earlier that
/// happens: with millions of unknowns, `f32` may not even reach 1e-4, so prefer `f64`.
///
/// Scales the system by the diagonal of `a` (the Jacobi preconditioner).
///
/// Returns [`Error::InvalidSystem`] if it notices that `a` is not positive definite. It
/// does **not** check whether `a` is symmetric, and does not converge if it is not. Use
/// [`bicgstab`] then.
///
/// The first call for a matrix loads some kernels, and compiles them if they are not in
/// [`cache_dir`](crate::cache_dir) yet.
pub fn conjugate_gradient<T: Real>(
    a: &mut Sparse<'_, T>,
    b: &Buffer<T>,
    x: &mut Buffer<T>,
    tolerance: f64,
    max_steps: usize,
) -> Result<Solved> {
    let what = "conjugate_gradient";
    solve(what, a, b, x, tolerance, |a, scale, size, w, x| {
        let indefinite = || invalid(format!("{what}: the matrix is not positive definite"));
        if !a.positive {
            return Err(indefinite());
        }
        let (stream, n) = (w.stream, b.len());
        let [mut r, mut p, mut q] = vectors(stream, n)?;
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
                w.map(&k.start, |s, n, m| (s, &mut p, &r, scale, n, m))?;
                w.start(limit::<T>(tolerance, residual) * size)?;
            }
            while steps < max_steps {
                for _ in 0..batch(steps, max_steps) {
                    a.queue(false, one, &p, T::new(0.0), &mut q)?;
                    unsafe {
                        w.map(&k.curvature, |s, n, m| (s, &p, &q, n, m))?;
                        w.finish(&k.finish_curvature)?;
                        w.map_with_state(&k.advance, |state, s, n, m| {
                            (state, s, &mut *x, &mut r, &p, &q, scale, n, m)
                        })?;
                        w.finish(&k.finish_advance)?;
                        w.map_with_state(&k.direction, |state, _, n, m| {
                            (state, &mut p, &r, scale, n, m)
                        })?;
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
/// compared to the rest of each row. If it gets stuck, [`Solved::converged`] is false, and
/// `x` is the best solution so far, which may be the one that you passed.
pub fn bicgstab<T: Real>(
    a: &mut Sparse<'_, T>,
    b: &Buffer<T>,
    x: &mut Buffer<T>,
    tolerance: f64,
    max_steps: usize,
) -> Result<Solved> {
    solve("bicgstab", a, b, x, tolerance, |a, scale, size, w, x| {
        let (stream, n) = (w.stream, b.len());
        let [mut r, mut r0, mut p, mut y, mut v, mut z, mut t, mut best] = vectors(stream, n)?;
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
                    (s, &mut r0, &mut p, &mut y, &r, scale, n, m)
                })?;
                w.start(limit::<T>(tolerance, residual) * size)?;
            }
            while steps < max_steps {
                for _ in 0..batch(steps, max_steps) {
                    a.queue(false, one, &y, zero, &mut v)?;
                    unsafe {
                        w.map(&k.curvature, |s, n, m| (s, &r0, &v, n, m))?;
                        w.finish(&k.finish_alpha)?;
                        w.map_with_state(&k.half_step, |state, _, n, m| {
                            (state, &mut r, &mut z, &v, scale, n, m)
                        })?;
                    }
                    a.queue(false, one, &z, zero, &mut t)?;
                    unsafe {
                        w.map(&k.stabilize, |s, n, m| (s, &r, &t, n, m))?;
                        w.finish(&k.finish_stabilize)?;
                        w.map_with_state(&k.full_step, |state, s, n, m| {
                            (state, s, &mut *x, &mut r, &r0, &y, &z, &t, n, m)
                        })?;
                        w.finish(&k.finish_full_step)?;
                        w.map_with_state(&k.turn, |state, _, n, m| {
                            (state, &mut p, &mut y, &r, &v, scale, n, m)
                        })?;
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

/// What both solvers have in common: checks everything, handles `b` = 0, and calls `run`
/// with `a`, its scale, the length of `b`, a workspace and `x`.
fn solve<T: Real>(
    what: &str,
    a: &mut Sparse<'_, T>,
    b: &Buffer<T>,
    x: &mut Buffer<T>,
    tolerance: f64,
    run: impl FnOnce(
        &mut Sparse<'_, T>,
        &Buffer<T>,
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
    if a.kernels.is_none() {
        a.kernels = Some(Kernels::new::<T>(stream)?);
    }
    let mut work = Work {
        stream,
        kernels: a.kernels.clone().expect("made above"),
        n: rows as u32,
        sums: Buffer::zeroed(stream, 2 * MOST_BLOCKS)?,
        state: Buffer::zeroed(stream, 1)?,
    };
    let size = work.norm(b)?;
    if size == 0.0 {
        stream.fill_zero(x)?;
        return Ok(Solved {
            converged: true,
            steps: 0,
            residual: 0.0,
        });
    }
    // Only taken out while `a` is in use, so that both can be borrowed.
    let scale = a.scale.take().expect("square matrices have one");
    let result = run(a, &scale, size, &mut work, x);
    a.scale = Some(scale);
    result
}

fn vectors<T: Real, const N: usize>(stream: &Stream, n: usize) -> Result<[Buffer<T>; N]> {
    let all = (0..N).map(|_| Buffer::zeroed(stream, n));
    let all = all.collect::<Result<Vec<_>>>()?;
    Ok(all.try_into().expect("made as many"))
}

/// The relative residual to stop at, and then compute the real one, when starting from
/// `residual`. Once it is that much smaller, only rounding errors are left in it.
fn limit<T: Real>(tolerance: f64, residual: f64) -> f64 {
    tolerance.max(residual * 10.0 * T::EPS)
}

/// How many steps to queue before looking at the state. Those after the end do nothing but
/// take time, so this is only a small part of the ones so far.
fn batch(steps: usize, max_steps: usize) -> usize {
    (steps / 16).clamp(4, 32).min(max_steps - steps)
}

macro_rules! kernels {
    ($($name:ident)*) => {
        /// From `sparse.hip`.
        #[derive(Debug, Clone)]
        struct Kernels {
            $($name: Kernel,)*
        }

        impl Kernels {
            fn new<T: Real>(stream: &Stream) -> Result<Self> {
                let options = ["-O3", T::DEFINE];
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
}

/// Like in `sparse.hip`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct State {
    rz: f64,
    pq: f64,
    rr: f64,
    enough: f64,
    alpha: f64,
    beta: f64,
    end: f64,
    steps: f64,
    omega: f64,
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
    /// Two for each block.
    sums: Buffer<f64>,
    state: Buffer<State>,
}

impl Work<'_> {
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
        // of each vector and two sums for each block.
        unsafe { self.stream.launch(kernel, Grid::new(blocks, BLOCK), args) }
    }

    /// Queues a kernel that adds up the sums and updates the state.
    ///
    /// # Safety
    /// It must take these, and the number of blocks.
    unsafe fn finish(&mut self, kernel: &Kernel) -> Result<()> {
        let blocks = self.blocks();
        let args = (&mut self.state, &self.sums, blocks);
        // SAFETY: guaranteed by the caller. It reads two sums for each block.
        unsafe { self.stream.launch(kernel, Grid::new(1, BLOCK), args) }
    }

    /// Queues starting with the current sum as `rz`, until the residual is `enough`.
    fn start(&mut self, enough: f64) -> Result<()> {
        let blocks = self.blocks();
        let args = (&mut self.state, &self.sums, blocks, enough * enough);
        let kernel = &self.kernels.finish_start;
        // SAFETY: the arguments match, and it reads two sums for each block.
        unsafe { self.stream.launch(kernel, Grid::new(1, BLOCK), args) }
    }

    /// The length of `v`, which has `n` elements. Waits for the GPU.
    fn norm<T: Real>(&mut self, v: &Buffer<T>) -> Result<f64> {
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
    fn residual<T: Real>(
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

/// The default one is the fastest, but does not support the transpose.
fn algorithm(transposed: bool) -> hs::hipsparseSpMVAlg_t {
    if transposed {
        hs::hipsparseSpMVAlg_t::HIPSPARSE_SPMV_CSR_ALG2
    } else {
        hs::hipsparseSpMVAlg_t::HIPSPARSE_SPMV_ALG_DEFAULT
    }
}

fn op(transposed: bool) -> hs::hipsparseOperation_t {
    if transposed {
        hs::hipsparseOperation_t::HIPSPARSE_OPERATION_TRANSPOSE
    } else {
        hs::hipsparseOperation_t::HIPSPARSE_OPERATION_NON_TRANSPOSE
    }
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
    use super::hs;

    pub trait Number: Copy {
        const DATA_TYPE: hs::hipDataType;
        /// The distance from 1 to the next number.
        const EPS: f64;
        /// For compiling `sparse.hip`.
        const DEFINE: &str;
        fn new(x: f64) -> Self;
        fn get(self) -> f64;
        fn plus(self, other: Self) -> Self;
    }

    macro_rules! number {
        ($t:ty, $data:ident, $define:literal) => {
            impl Number for $t {
                const DATA_TYPE: hs::hipDataType = hs::hipDataType::$data;
                const EPS: f64 = <$t>::EPSILON as f64;
                const DEFINE: &str = $define;
                fn new(x: f64) -> Self {
                    x as $t
                }
                fn get(self) -> f64 {
                    self.into()
                }
                fn plus(self, other: Self) -> Self {
                    self + other
                }
            }
        };
    }
    number!(f32, HIP_R_32F, "-DREAL=float");
    number!(f64, HIP_R_64F, "-DREAL=double");
}
