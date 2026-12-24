//! Sparse matrices through hipSPARSE, which only store the elements that are not zero.
//!
//! [`Sparse`] multiplies vectors, and [`conjugate_gradient`] solves large systems, such
//! as those from simulations. Both work in `f32` and `f64`.
//!
//! ```no_run
//! # use hpc::{*, blas::*, sparse::*};
//! # fn main() -> Result<()> {
//! # let stream = Stream::new(Device::first_discrete()?)?;
//! // 2x - y = 0 and -x + 2y = 3, as (row, column, value).
//! let elements = [(0, 0, 2.0f64), (0, 1, -1.0), (1, 0, -1.0), (1, 1, 2.0)];
//! let mut a = Sparse::from_triplets(&stream, 2, 2, &elements)?;
//! let mut blas = Blas::new(&stream)?;
//! let b = Buffer::from_slice(&stream, &[0.0, 3.0])?;
//! let mut x = Buffer::zeroed(&stream, 2)?; // the first guess
//! let end = conjugate_gradient(&mut blas, &mut a, &b, &mut x, 1e-10, 100)?;
//! assert!(end.converged); // x is about [1.0, 2.0]
//! # Ok(())
//! # }
//! ```

use crate::{
    Buffer, Stream,
    blas::{Blas, Scalar},
    error::{Error, Result, check_blas, check_sparse},
    sys::{hipsparse as hs, rocblas as rb},
};
use std::{ffi::c_void, ptr::null_mut};

/// Element types of sparse matrices: `f32` and `f64`.
pub trait Real: Scalar + sealed::Vector {}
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
    /// One divided by the diagonal, if the matrix is square and all of it is positive.
    scale: Option<Buffer<T>>,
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
        let one_over = |r: usize| {
            let row = offsets[r] as usize..offsets[r + 1] as usize;
            let at = columns[row.clone()].binary_search(&(r as i32)).ok()?;
            let value = values[row][at].get();
            (value > 0.0).then(|| T::new(1.0 / value))
        };
        let scale = (rows == cols).then(|| (0..rows).map(one_over).collect::<Option<Vec<T>>>());
        let scale = scale.flatten();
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

/// How [`conjugate_gradient`] ended.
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
/// for the GPU in every step.
///
/// Starts from the values in `x`, so a good guess saves steps, and zeros are fine. Stops
/// when the residual (see [`Solved`]) is at most `tolerance`, after `max_steps`, or when
/// rounding errors prevent any more progress. The larger the system, the earlier that
/// happens: with millions of unknowns, `f32` may not even reach 1e-4, so prefer `f64`.
///
/// Scales the system by the diagonal of `a` (the Jacobi preconditioner).
///
/// Returns [`Error::InvalidSystem`] if it notices that `a` is not positive definite. It
/// does **not** check whether `a` is symmetric, and does not converge if it is not.
pub fn conjugate_gradient<T: Real>(
    blas: &mut Blas<'_>,
    a: &mut Sparse<'_, T>,
    b: &Buffer<T>,
    x: &mut Buffer<T>,
    tolerance: f64,
    max_steps: usize,
) -> Result<Solved> {
    let (n, stream) = (a.shape[0], a.stream);
    if a.shape != [b.len(); 2] || x.len() != n {
        return Err(invalid(format!(
            "conjugate_gradient: needs a square matrix and vectors of that size, not {}x{n}, \
             {} and {}",
            a.shape[1],
            b.len(),
            x.len()
        )));
    }
    if blas.stream().as_raw() != stream.as_raw() {
        return Err(invalid(
            "conjugate_gradient: `blas` and `a` have to be on the same stream".into(),
        ));
    }
    if tolerance.is_nan() || tolerance < 0.0 {
        return Err(invalid(format!(
            "conjugate_gradient: the tolerance can not be {tolerance}"
        )));
    }
    let indefinite = || invalid("conjugate_gradient: the matrix is not positive definite".into());
    // Only taken out while `a` is in use, so that both can be borrowed.
    let scale = a.scale.take().ok_or_else(indefinite)?;
    let result = (|| {
        b.memory().use_on(stream)?;
        x.memory().use_on(stream)?;
        let size = norm(blas, b)?;
        if size == 0.0 {
            stream.fill_zero(x)?;
            return Ok(Solved {
                converged: true,
                steps: 0,
                residual: 0.0,
            });
        }
        let one = T::new(1.0);
        let [mut r, mut z, mut p, mut q] = [
            Buffer::zeroed(stream, n)?,
            Buffer::zeroed(stream, n)?,
            Buffer::zeroed(stream, n)?,
            Buffer::zeroed(stream, n)?,
        ];
        let mut steps = 0;
        let mut last = f64::INFINITY;
        loop {
            // `r` is updated in each step and drifts away from the truth, so compute it.
            stream.copy(b, &mut r)?;
            a.multiply(T::new(-1.0), x, one, &mut r)?;
            let residual = norm(blas, &r)? / size;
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
            // Once `r` is that much smaller, only rounding errors are left in it.
            let enough = tolerance.max(residual * 10.0 * T::EPS);
            product(blas, &scale, &r, &mut z)?;
            stream.copy(&z, &mut p)?;
            let mut rz = dot(blas, &r, &z)?;
            while steps < max_steps {
                a.multiply(one, &p, T::new(0.0), &mut q)?;
                let pq = dot(blas, &p, &q)?;
                if pq < 0.0 || pq.is_nan() {
                    return Err(indefinite());
                }
                if pq == 0.0 || rz == 0.0 {
                    break; // too small for `T`
                }
                let alpha = rz / pq;
                add(blas, alpha, &p, x)?;
                add(blas, -alpha, &q, &mut r)?;
                steps += 1;
                if norm(blas, &r)? / size <= enough {
                    break;
                }
                product(blas, &scale, &r, &mut z)?;
                let new = dot(blas, &r, &z)?;
                // p = z + new / rz * p
                times(blas, new / rz, &mut p)?;
                add(blas, 1.0, &z, &mut p)?;
                rz = new;
            }
        }
    })();
    a.scale = Some(scale);
    result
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

// These are for vectors of the same length, on the stream of `blas`.

fn call(
    blas: &mut Blas<'_>,
    name: &'static str,
    f: impl FnOnce(rb::rocblas_handle) -> rb::rocblas_status,
) -> Result<()> {
    let handle = blas.as_raw();
    let device = blas.stream().device();
    device.with_current(|| check_blas(name, f(handle)))
}

/// Waits for the GPU.
fn norm<T: Real>(blas: &mut Blas<'_>, x: &Buffer<T>) -> Result<f64> {
    let mut result = T::new(0.0);
    call(blas, "rocblas_nrm2", |handle| {
        // SAFETY: all of `x`, and a valid destination that is written before returning.
        unsafe { T::nrm2(handle, x.len() as i64, x.raw(), &mut result) }
    })?;
    Ok(result.get())
}

/// Waits for the GPU.
fn dot<T: Real>(blas: &mut Blas<'_>, x: &Buffer<T>, y: &Buffer<T>) -> Result<f64> {
    let mut result = T::new(0.0);
    call(blas, "rocblas_dot", |handle| {
        // SAFETY: as in `norm`.
        unsafe { T::dot(handle, x.len() as i64, x.raw(), y.raw(), &mut result) }
    })?;
    Ok(result.get())
}

/// `y += alpha * x`
fn add<T: Real>(blas: &mut Blas<'_>, alpha: f64, x: &Buffer<T>, y: &mut Buffer<T>) -> Result<()> {
    call(blas, "rocblas_axpy", |handle| {
        // SAFETY: all of both, and the factor is read before returning.
        unsafe { T::axpy(handle, x.len() as i64, &T::new(alpha), x.raw(), y.raw()) }
    })
}

/// `x *= alpha`
fn times<T: Real>(blas: &mut Blas<'_>, alpha: f64, x: &mut Buffer<T>) -> Result<()> {
    call(blas, "rocblas_scal", |handle| {
        // SAFETY: as in `add`.
        unsafe { T::scal(handle, x.len() as i64, &T::new(alpha), x.raw()) }
    })
}

/// `z = x * y`, element by element.
fn product<T: Real>(
    blas: &mut Blas<'_>,
    x: &Buffer<T>,
    y: &Buffer<T>,
    z: &mut Buffer<T>,
) -> Result<()> {
    call(blas, "rocblas_dgmm", |handle| {
        // SAFETY: `y` and `z` are matrices with one column, and `x` is a diagonal.
        unsafe { T::dgmm(handle, x.len() as i64, y.raw(), x.raw(), z.raw()) }
    })
}

mod sealed {
    use super::{hs, rb};
    use rb::{rocblas_handle as Handle, rocblas_status as Status};

    /// # Safety
    /// As for the rocBLAS functions.
    #[allow(clippy::missing_safety_doc)]
    pub trait Vector: Copy {
        const DATA_TYPE: hs::hipDataType;
        /// The distance from 1 to the next number.
        const EPS: f64;
        fn new(x: f64) -> Self;
        fn get(self) -> f64;
        fn plus(self, other: Self) -> Self;
        unsafe fn nrm2(h: Handle, n: i64, x: *const Self, to: *mut Self) -> Status;
        unsafe fn dot(h: Handle, n: i64, x: *const Self, y: *const Self, to: *mut Self) -> Status;
        unsafe fn axpy(
            h: Handle,
            n: i64,
            alpha: *const Self,
            x: *const Self,
            y: *mut Self,
        ) -> Status;
        unsafe fn scal(h: Handle, n: i64, alpha: *const Self, x: *mut Self) -> Status;
        unsafe fn dgmm(h: Handle, n: i64, a: *const Self, x: *const Self, c: *mut Self) -> Status;
    }

    macro_rules! vector {
        ($t:ty, $data:ident, $nrm2:ident, $dot:ident, $axpy:ident, $scal:ident, $dgmm:ident) => {
            // SAFETY of all calls: guaranteed by the caller.
            impl Vector for $t {
                const DATA_TYPE: hs::hipDataType = hs::hipDataType::$data;
                const EPS: f64 = <$t>::EPSILON as f64;
                fn new(x: f64) -> Self {
                    x as $t
                }
                fn get(self) -> f64 {
                    self.into()
                }
                fn plus(self, other: Self) -> Self {
                    self + other
                }
                unsafe fn nrm2(h: Handle, n: i64, x: *const Self, to: *mut Self) -> Status {
                    unsafe { rb::$nrm2(h, n, x, 1, to) }
                }
                unsafe fn dot(
                    h: Handle,
                    n: i64,
                    x: *const Self,
                    y: *const Self,
                    to: *mut Self,
                ) -> Status {
                    unsafe { rb::$dot(h, n, x, 1, y, 1, to) }
                }
                unsafe fn axpy(
                    h: Handle,
                    n: i64,
                    alpha: *const Self,
                    x: *const Self,
                    y: *mut Self,
                ) -> Status {
                    unsafe { rb::$axpy(h, n, alpha, x, 1, y, 1) }
                }
                unsafe fn scal(h: Handle, n: i64, alpha: *const Self, x: *mut Self) -> Status {
                    unsafe { rb::$scal(h, n, alpha, x, 1) }
                }
                unsafe fn dgmm(
                    h: Handle,
                    n: i64,
                    a: *const Self,
                    x: *const Self,
                    c: *mut Self,
                ) -> Status {
                    let left = rb::rocblas_side::rocblas_side_left;
                    unsafe { rb::$dgmm(h, left, n, 1, a, n, x, 1, c, n) }
                }
            }
        };
    }
    vector!(
        f32,
        HIP_R_32F,
        rocblas_snrm2_64,
        rocblas_sdot_64,
        rocblas_saxpy_64,
        rocblas_sscal_64,
        rocblas_sdgmm_64
    );
    vector!(
        f64,
        HIP_R_64F,
        rocblas_dnrm2_64,
        rocblas_ddot_64,
        rocblas_daxpy_64,
        rocblas_dscal_64,
        rocblas_ddgmm_64
    );
}
