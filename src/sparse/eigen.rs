//! The lowest eigenvalues of large matrices, with the LOBPCG method.
//!
//! It looks for the best approximations among the combinations of three blocks of vectors: the
//! current ones, the last changes, and what the preconditioner makes of the errors. The first
//! two are `q` below, and the third is `w`. All of them are kept at right angles, as in "A
//! robust and efficient implementation of LOBPCG" by Duersch, Shao, Yang and Gu, since the
//! plain method breaks down close to the solution.

use super::{Better, Complex, Field, Helper, Op, Sparse, Work, invalid, vectors};
use crate::{
    Buffer, Grid, Stream,
    blas::{BatchMut, BatchRef, Blas, Float, MatMut, MatRef, Side, Triangle, VecMut},
    error::Result,
    solver,
};

type C = Complex<f64>;

/// What [`lowest_eigenvectors`] found.
#[derive(Debug)]
#[must_use = "it may not have converged"]
pub struct Eigen<T> {
    /// Whether all residuals are as small as you asked for, or as rounding errors allow.
    pub converged: bool,
    pub steps: usize,
    /// In ascending order.
    pub values: Vec<f64>,
    /// One after another, in the order of `values`. They have length 1, and are at right
    /// angles to each other.
    pub vectors: Buffer<T>,
    /// The length of `a * v - value * v` for each vector `v`. There is an eigenvalue at most
    /// this far from the value.
    pub residuals: Vec<f64>,
}

/// Finds the `count` lowest eigenvalues of a symmetric matrix, or a Hermitian one with complex
/// numbers, and their eigenvectors. This waits for the GPU.
///
/// This is for **large matrices and few eigenvalues**, up to about 50. For small matrices, or
/// all eigenvalues, use [`solver::eigenvectors`](crate::solver::eigenvectors). For the highest
/// eigenvalues, use the negated matrix.
///
/// Stops when every residual (see [`Eigen`]) is at most `tolerance` times the size of its
/// eigenvalue, or as small as rounding errors allow, or after `max_steps`. The errors of
/// eigenvalues are often much smaller than the residuals: about their squares.
///
/// It can take very many steps if the lowest eigenvalues are close together compared to the
/// highest one, as for fine grids. [`Sparse::multigrid`] or [`Sparse::incomplete_lu`] then
/// help a lot, if the matrix suits them.
///
/// Needs memory for about 11 vectors for each eigenvalue, and more for less than 16. `blas` has
/// to be on the stream of the matrix. This does **not** check whether the matrix is symmetric.
pub fn lowest_eigenvectors<T>(
    blas: &mut Blas<'_>,
    a: &mut Sparse<'_, T>,
    count: usize,
    tolerance: f64,
    max_steps: usize,
) -> Result<Eigen<T>>
where
    T: Field + solver::Field + Float<Real: Field>,
{
    let what = "lowest_eigenvectors";
    let ([n, cols], stream) = (a.shape, a.stream);
    if n != cols {
        return Err(invalid(format!(
            "{what}: needs a square matrix, not {n}x{cols}"
        )));
    }
    if count == 0 || count > n {
        return Err(invalid(format!(
            "{what}: a {n}x{n} matrix does not have {count} lowest eigenvalues"
        )));
    }
    if tolerance.is_nan() || tolerance < 0.0 {
        return Err(invalid(format!(
            "{what}: the tolerance can not be {tolerance}"
        )));
    }
    if blas.stream().as_raw() != stream.as_raw() {
        return Err(invalid(format!(
            "{what}: `blas` is on another stream than the matrix"
        )));
    }
    let size = a.largest_row()?;
    if !size.is_finite() {
        return Err(invalid(format!("{what}: an element is not finite")));
    }
    let kernels = a.kernels()?;
    let work = Work::new(stream, kernels, n as u32)?;
    // More than asked for, since the last ones converge slowly.
    let block = (count + (count / 4).max(4)).min(n);
    let [r, z] = vectors(stream, n)?;
    let mut search = Search {
        blas,
        stream,
        n,
        block,
        size: if size == 0.0 { 1.0 } else { size },
        q: Buffer::zeroed(stream, 2 * block * n)?,
        aq: Buffer::zeroed(stream, 2 * block * n)?,
        spare: Buffer::zeroed(stream, 2 * block * n)?,
        w: Buffer::zeroed(stream, block * n)?,
        aw: Buffer::zeroed(stream, block * n)?,
        small: Buffer::zeroed(stream, 9 * block * block)?,
        r,
        z,
        inner: Inner::new(stream, n, 2 * block)?,
        work,
    };
    // Only taken out while `a` is in use, so that both can be borrowed.
    let mut helper = a.helper.take().expect("square matrices have one");
    let result = search.run(a, &mut helper, count, tolerance, max_steps);
    a.helper = Some(helper);
    result
}

struct Search<'a, 'b, 's, T> {
    blas: &'a mut Blas<'b>,
    stream: &'s Stream,
    n: usize,
    /// How many eigenvectors it works on.
    block: usize,
    /// At least the size of the largest eigenvalue. Everything is for the matrix divided by
    /// this, to avoid extreme values.
    size: f64,
    /// The current eigenvectors, and then the last changes.
    q: Buffer<T>,
    /// The matrix times these.
    aq: Buffer<T>,
    /// As large as `q`.
    spare: Buffer<T>,
    w: Buffer<T>,
    aw: Buffer<T>,
    /// For small matrices.
    small: Buffer<T>,
    r: Buffer<T>,
    z: Buffer<T>,
    inner: Inner<T>,
    work: Work<'s>,
}

impl<T> Search<'_, '_, '_, T>
where
    T: Field + solver::Field + Float<Real: Field>,
{
    fn run(
        &mut self,
        a: &mut Sparse<'_, T>,
        helper: &mut Helper<'_, T>,
        count: usize,
        tolerance: f64,
        max_steps: usize,
    ) -> Result<Eigen<T>> {
        let (n, block) = (self.n, self.block);
        // With both signs, scaling can cancel out all progress.
        let positive = helper.is_positive(self.stream)?;
        // Start with random vectors, which are in `w` as if they were the first changes.
        for column in 0..block {
            self.noise(column)?;
        }
        let mut found = self.straighten(0, block)?;
        // Dependent ones are possible for very small matrices.
        let mut seed = block;
        while found < block {
            for column in found..block {
                seed += 1;
                self.noise_from(column, seed)?;
            }
            found = self.straighten(0, block)?;
        }
        self.multiply_w(a, block)?;
        // The number of vectors in `q`, and of new ones in `w`.
        let (mut old, mut new) = (0, block);
        let mut steps = 0;
        loop {
            let values = self.improve(&mut old, new)?;
            let mut fresh = false;
            let (lengths, enough) = loop {
                let lengths = self.errors(&values)?;
                let enough = |j: usize| {
                    let rounding = 10.0 * T::EPS;
                    lengths[j] <= rounding.max(tolerance * values[j].abs())
                };
                let enough: Vec<bool> = (0..block).map(enough).collect();
                if fresh || !enough[..count].iter().all(|&e| e) {
                    break (lengths, enough);
                }
                // `aq` drifts away from the truth, so compute it again before the end.
                self.multiply_q(a)?;
                fresh = true;
            };
            let converged = enough[..count].iter().all(|&e| e);
            let mut stop = converged || steps >= max_steps;
            if !stop {
                // Go on with those that need it.
                new = 0;
                for (j, _) in enough.iter().enumerate().filter(|(_, e)| !**e) {
                    self.precondition(helper, positive, j, new)?;
                    new += 1;
                }
                new = self.straighten(old, new)?;
                // Then `q` already has all that there is.
                stop = new == 0;
            }
            if stop {
                let mut vectors = Buffer::zeroed(self.stream, count * n)?;
                for j in 0..count {
                    move_vector(&self.work, &mut vectors, j, &self.q, j)?;
                }
                let scaled = |v: &[f64]| v[..count].iter().map(|v| v * self.size).collect();
                return Ok(Eigen {
                    converged,
                    steps,
                    values: scaled(&values),
                    vectors,
                    residuals: scaled(&lengths),
                });
            }
            self.multiply_w(a, new)?;
            steps += 1;
        }
    }

    fn noise(&mut self, column: usize) -> Result<()> {
        self.noise_from(column, column)
    }

    /// Queues filling a column of `w` with random numbers.
    fn noise_from(&mut self, column: usize, seed: usize) -> Result<()> {
        let k = &self.work.kernels.noise;
        let at = (column * self.n) as u64;
        let args = (&mut self.w, at, (seed * self.n) as u64, self.n as u32);
        // SAFETY: the arguments match, and `w` has this column.
        unsafe {
            self.stream
                .launch(k, Grid::covering(self.n as u32, super::BLOCK), args)
        }
    }

    /// Finds the best approximations among the combinations of `old` vectors in `q` and `new`
    /// ones in `w`. Puts these into `q`, followed by the changes, and updates `old`. Returns
    /// the eigenvalues.
    fn improve(&mut self, old: &mut usize, new: usize) -> Result<Vec<f64>> {
        let (n, block, all) = (self.n, self.block, *old + new);
        // How the vectors overlap, which is only almost the identity, and the matrix as these
        // vectors see it.
        let mut overlap = Small::new(all, all);
        let mut seen = Small::new(all, all);
        for (to, times_a) in [(&mut overlap, false), (&mut seen, true)] {
            let (q, w) = match times_a {
                true => (&self.aq, &self.aw),
                false => (&self.q, &self.w),
            };
            let (inner, small) = (&mut self.inner, &mut self.small);
            for (left, i, rows, right, j, cols) in [
                (&self.q, 0, *old, q, 0, *old),
                (&self.q, 0, *old, w, *old, new),
                (&self.w, *old, new, w, *old, new),
            ] {
                let size = [n, rows, cols];
                to.put(i, j, &inner.read(self.blas, size, left, right, small)?);
            }
            to.mirror();
        }
        let factor = overlap.cholesky();
        // With r as the factor, the vectors times 1/r are exactly at right angles.
        factor.divide_right(&mut seen);
        seen.conjugate_transpose();
        factor.divide_right(&mut seen);
        let (values, vectors) = self.eigen(&seen)?;
        let best = vectors.columns(0..block);
        // The changes are what does not come from the vectors before, which are the first ones.
        let mut both = best;
        if *old > 0 {
            for j in 0..block {
                let mut change = both.column(j).to_vec();
                change[..block].fill(C::ZERO);
                both.append_straight(change, 100.0 * T::EPS);
            }
        }
        factor.divide_left(&mut both);
        let next = both.cols;
        for a in [false, true] {
            let (q, w) = match a {
                false => (&mut self.q, &self.w),
                true => (&mut self.aq, &self.aw),
            };
            let mut keep = T::zeroed();
            if *old > 0 {
                upload(self.stream, &mut self.small, &both.rows(0..*old))?;
                self.blas.gemm(
                    T::new(1.0),
                    MatRef::new(q, n, *old)?,
                    MatRef::new(&self.small, *old, next)?,
                    T::zeroed(),
                    MatMut::new(&mut self.spare, n, next)?,
                )?;
                keep = T::new(1.0);
            }
            upload(self.stream, &mut self.small, &both.rows(*old..all))?;
            self.blas.gemm(
                T::new(1.0),
                MatRef::new(w, n, new)?,
                MatRef::new(&self.small, new, next)?,
                keep,
                MatMut::new(&mut self.spare, n, next)?,
            )?;
            std::mem::swap(q, &mut self.spare);
        }
        *old = next;
        Ok(values[..block].to_vec())
    }

    /// Eigenvalues and eigenvectors of a small matrix.
    fn eigen(&mut self, a: &Small) -> Result<(Vec<f64>, Small)> {
        upload(self.stream, &mut self.small, a)?;
        let values =
            solver::eigenvectors(self.blas, MatMut::new(&mut self.small, a.rows, a.cols)?)?;
        let values = self.stream.read(&values)?;
        let vectors = download(self.stream, &self.small, a.rows, a.cols)?;
        Ok((values.iter().map(|&v| real(v)).collect(), vectors))
    }

    /// Puts the matrix times each vector minus its eigenvalue times the vector into `w`, and
    /// returns their lengths.
    fn errors(&mut self, values: &[f64]) -> Result<Vec<f64>> {
        let (n, block) = (self.n, self.block);
        for j in 0..block {
            move_vector(&self.work, &mut self.w, j, &self.aq, j)?;
        }
        let mut diagonal = Small::new(block, block);
        for (j, &value) in values.iter().enumerate() {
            *diagonal.at(j, j) = value.into();
        }
        upload(self.stream, &mut self.small, &diagonal)?;
        self.blas.gemm(
            T::new(-1.0),
            MatRef::new(&self.q, n, block)?,
            MatRef::new(&self.small, block, block)?,
            T::new(1.0),
            MatMut::new(&mut self.w, n, block)?,
        )?;
        let size = [n, block, block];
        let mut squares = self
            .inner
            .read(self.blas, size, &self.w, &self.w, &mut self.small)?;
        Ok((0..block).map(|j| squares.at(j, j).re.sqrt()).collect())
    }

    /// Queues putting the preconditioned column `from` of `w` into column `to`, with length 1.
    fn precondition(
        &mut self,
        helper: &mut Helper<'_, T>,
        positive: bool,
        from: usize,
        to: usize,
    ) -> Result<()> {
        let k = self.work.kernels.clone();
        let w = &mut self.work;
        let source = (from * self.n) as u64;
        let grid = Grid::covering(self.n as u32, super::BLOCK);
        let n = self.n as u32;
        // SAFETY of all launches: the arguments match, and `w` has these columns.
        unsafe {
            let args = (&mut self.r, 0u64, &self.w, source, n);
            self.stream.launch(&k.move_vector, grid, args)?;
            match &mut helper.better {
                Some(better) => apply(w, better, &self.r, &mut self.z)?,
                None if !positive => self.stream.copy(&self.r, &mut self.z)?,
                None => {
                    let scale = &helper.scale;
                    w.map(&k.start, |s, n, m| (s, &mut self.z, &self.r, scale, n, m))?;
                }
            }
            w.map(&k.squares, |s, n, m| (s, &self.z, n, m))?;
            w.finish(&k.finish_squares)?;
            let args = (&mut self.w, (to * self.n) as u64, &self.z, &w.state, n);
            self.stream.launch(&k.put_unit, grid, args)
        }
    }

    /// Makes the first `new` vectors in `w` orthonormal, and at right angles to the first
    /// `old` ones in `q`. Returns how many there are then, without those that depend on others.
    fn straighten(&mut self, old: usize, mut new: usize) -> Result<usize> {
        let n = self.n;
        // Each round leaves errors, which are smaller the closer the vectors were already.
        for _ in 0..5 {
            if new == 0 {
                break;
            }
            if old > 0 {
                let size = [n, old, new];
                self.inner
                    .queue(self.blas, size, &self.q, &self.w, &mut self.small)?;
                self.blas.gemm(
                    T::new(-1.0),
                    MatRef::new(&self.q, n, old)?,
                    MatRef::new(&self.small, old, new)?,
                    T::new(1.0),
                    MatMut::new(&mut self.w, n, new)?,
                )?;
            }
            let size = [n, new, new];
            let overlap = self
                .inner
                .read(self.blas, size, &self.w, &self.w, &mut self.small)?;
            let (keep, factor, worst) = overlap.independent(100.0 * T::EPS);
            for (to, &from) in keep.iter().enumerate().filter(|(to, from)| to != *from) {
                move_vector(&self.work, &mut self.r, 0, &self.w, from)?;
                move_vector(&self.work, &mut self.w, to, &self.r, 0)?;
            }
            new = keep.len();
            if new == 0 {
                break;
            }
            upload(self.stream, &mut self.small, &factor)?;
            self.blas.trsm(
                Side::Right,
                Triangle::Upper,
                T::new(1.0),
                MatRef::new(&self.small, new, new)?,
                MatMut::new(&mut self.w, n, new)?,
            )?;
            if worst > 0.9 {
                break;
            }
        }
        Ok(new)
    }

    /// Queues computing `aw`.
    fn multiply_w(&mut self, a: &mut Sparse<'_, T>, count: usize) -> Result<()> {
        multiply(a, self.size, count, &self.w, &mut self.aw)
    }

    /// Queues computing `aq` for the eigenvectors.
    fn multiply_q(&mut self, a: &mut Sparse<'_, T>) -> Result<()> {
        multiply(a, self.size, self.block, &self.q, &mut self.aq)
    }
}

/// # Safety
/// As for `Work::apply`.
unsafe fn apply<T: Field>(
    work: &Work<'_>,
    better: &mut Better<'_, T>,
    r: &Buffer<T>,
    z: &mut Buffer<T>,
) -> Result<()> {
    // SAFETY: guaranteed by the caller.
    unsafe { work.apply(better, r, z) }
}

/// Queues `y = a / size * x` for the first `count` columns, and leaves the others alone. `y`
/// has to be finite, since rocSPARSE can compute 0 * y for long rows.
fn multiply<T: Field>(
    a: &mut Sparse<'_, T>,
    size: f64,
    count: usize,
    x: &Buffer<T>,
    y: &mut Buffer<T>,
) -> Result<()> {
    let n = a.shape[0];
    assert!(count * n <= x.len().min(y.len()));
    for j in 0..count {
        let (x, y) = (x.raw().wrapping_add(j * n), y.raw().wrapping_add(j * n));
        // SAFETY: both have this column, and are on this stream.
        unsafe { a.queue_raw(Op::Plain, T::new(1.0 / size), x, T::zeroed(), y)? };
    }
    Ok(())
}

/// Queues copying one column to a column of another buffer.
fn move_vector<T: Field>(
    work: &Work<'_>,
    to: &mut Buffer<T>,
    to_column: usize,
    from: &Buffer<T>,
    from_column: usize,
) -> Result<()> {
    let n = work.n as usize;
    assert!((to_column + 1) * n <= to.len() && (from_column + 1) * n <= from.len());
    let args = (
        to,
        (to_column * n) as u64,
        from,
        (from_column * n) as u64,
        work.n,
    );
    let grid = Grid::covering(work.n, super::BLOCK);
    // SAFETY: the arguments match, and the columns are inside.
    unsafe { work.stream.launch(&work.kernels.move_vector, grid, args) }
}

/// Computes inner products of long vectors. rocBLAS can take more than 100 times too long for
/// that, but not for a batch of short pieces, which then have to be added up.
struct Inner<T> {
    piece: usize,
    count: usize,
    parts: Buffer<T>,
    ones: Buffer<T>,
}

impl<T: Field + Float> Inner<T> {
    /// For up to `most` vectors with `n` elements on each side.
    fn new(stream: &Stream, n: usize, most: usize) -> Result<Self> {
        let piece = (n / 2048).clamp(256, 4096);
        let count = n / piece;
        Ok(Inner {
            piece,
            count,
            parts: Buffer::zeroed(stream, most * most * count)?,
            ones: Buffer::from_slice(stream, &vec![T::new(1.0); count])?,
        })
    }

    /// Queues computing those of the first `rows` columns of `x` and `cols` of `y`, which have
    /// `n` elements. None of these may be 0.
    fn queue(
        &mut self,
        blas: &mut Blas<'_>,
        [n, rows, cols]: [usize; 3],
        x: &Buffer<T>,
        y: &Buffer<T>,
        to: &mut Buffer<T>,
    ) -> Result<()> {
        let (one, zero) = (T::new(1.0), T::zeroed());
        let (piece, count) = (self.piece, self.count);
        if count > 0 {
            blas.gemm_batched(
                one,
                BatchRef::with_layout(x, 0, piece, rows, n, piece, count)?.h(),
                BatchRef::with_layout(y, 0, piece, cols, n, piece, count)?,
                zero,
                BatchMut::new(&mut self.parts, rows, cols, count)?,
            )?;
            blas.gemv(
                one,
                MatRef::new(&self.parts, rows * cols, count)?,
                &self.ones,
                zero,
                VecMut::with_layout(to, 0, rows * cols, 1)?,
            )?;
        }
        let done = piece * count;
        if done < n {
            blas.gemm(
                one,
                MatRef::with_layout(x, done, n - done, rows, n)?.h(),
                MatRef::with_layout(y, done, n - done, cols, n)?,
                if count > 0 { one } else { zero },
                MatMut::new(to, rows, cols)?,
            )?;
        }
        Ok(())
    }

    /// Like `queue`, and waits for the result. Uses `small` for it.
    fn read(
        &mut self,
        blas: &mut Blas<'_>,
        size: [usize; 3],
        x: &Buffer<T>,
        y: &Buffer<T>,
        small: &mut Buffer<T>,
    ) -> Result<Small> {
        let [_, rows, cols] = size;
        if rows == 0 || cols == 0 {
            return Ok(Small::new(rows, cols));
        }
        self.queue(blas, size, x, y, small)?;
        download(blas.stream(), small, rows, cols)
    }
}

fn real<T: Field>(x: T) -> f64 {
    <T as super::sealed::Number>::real(x)
}

fn upload<T: Field>(stream: &Stream, to: &mut Buffer<T>, a: &Small) -> Result<()> {
    let number = |v: &C| <T as super::sealed::Number>::from_parts(v.re, v.im);
    let mut values: Vec<T> = a.v.iter().map(number).collect();
    values.resize(to.len(), T::zeroed());
    stream.write(&values, to)
}

fn download<T: Field>(
    stream: &Stream,
    from: &Buffer<T>,
    rows: usize,
    cols: usize,
) -> Result<Small> {
    let values = stream.read(from)?;
    let number = |&v: &T| C::new(real(v), <T as super::sealed::Number>::imaginary(v));
    Ok(Small {
        rows,
        cols,
        v: values[..rows * cols].iter().map(number).collect(),
    })
}

/// A small matrix in main memory, column by column.
#[derive(Debug, Clone)]
struct Small {
    rows: usize,
    cols: usize,
    v: Vec<C>,
}

fn dot(x: &[C], y: &[C]) -> C {
    x.iter().zip(y).map(|(x, y)| x.conj() * y).sum()
}

/// `y -= f * x`
fn subtract(y: &mut [C], f: C, x: &[C]) {
    y.iter_mut().zip(x).for_each(|(y, x)| *y -= f * x);
}

impl Small {
    fn new(rows: usize, cols: usize) -> Self {
        Small {
            rows,
            cols,
            v: vec![C::ZERO; rows * cols],
        }
    }

    fn at(&mut self, i: usize, j: usize) -> &mut C {
        &mut self.v[i + j * self.rows]
    }

    fn column(&self, j: usize) -> &[C] {
        &self.v[j * self.rows..(j + 1) * self.rows]
    }

    fn columns(&self, which: std::ops::Range<usize>) -> Small {
        Small {
            rows: self.rows,
            cols: which.len(),
            v: self.v[which.start * self.rows..which.end * self.rows].to_vec(),
        }
    }

    fn rows(&self, which: std::ops::Range<usize>) -> Small {
        let columns = (0..self.cols).flat_map(|j| &self.column(j)[which.clone()]);
        Small {
            rows: which.len(),
            cols: self.cols,
            v: columns.copied().collect(),
        }
    }

    fn put(&mut self, i: usize, j: usize, part: &Small) {
        for c in 0..part.cols {
            let start = i + (j + c) * self.rows;
            self.v[start..start + part.rows].copy_from_slice(part.column(c));
        }
    }

    /// Fills in what is below the diagonal of a Hermitian matrix.
    fn mirror(&mut self) {
        for j in 0..self.cols {
            for i in j + 1..self.rows {
                *self.at(i, j) = self.at(j, i).conj();
            }
        }
    }

    fn conjugate_transpose(&mut self) {
        let mut to = Small::new(self.cols, self.rows);
        for j in 0..self.cols {
            for i in 0..self.rows {
                *to.at(j, i) = self.at(i, j).conj();
            }
        }
        *self = to;
    }

    /// The upper triangle `r` with `r^H * r` equal to this one, which has to be close to the
    /// identity.
    fn cholesky(&self) -> Small {
        self.independent(0.0).1
    }

    /// For the inner products of some vectors: which of them do not depend on earlier ones,
    /// the Cholesky factor for only these, and how independent the worst one is, from 0 to 1.
    fn independent(&self, least: f64) -> (Vec<usize>, Small, f64) {
        let mut keep: Vec<usize> = Vec::new();
        let mut factor: Vec<Vec<C>> = Vec::new();
        let mut worst = 1.0f64;
        for j in 0..self.cols {
            let from = self.column(j);
            let mut column: Vec<C> = Vec::with_capacity(self.rows);
            for (i, &row) in keep.iter().enumerate() {
                let known = dot(&factor[i][..i], &column);
                column.push((from[row] - known) / factor[i][i].re);
            }
            let left = from[j].re - column.iter().map(|v| v.norm_sqr()).sum::<f64>();
            // Also false for NaN.
            if left > least * from[j].re {
                worst = worst
                    .min(left / from[j].re)
                    .min(from[j].re.min(1.0 / from[j].re));
                column.push(left.sqrt().into());
                factor.push(column);
                keep.push(j);
            } else {
                worst = 0.0;
            }
        }
        let mut to = Small::new(keep.len(), keep.len());
        for (j, column) in factor.iter().enumerate() {
            to.v[j * keep.len()..][..column.len()].copy_from_slice(column);
        }
        (keep, to, worst)
    }

    /// `a = a / self`, for an upper triangle.
    fn divide_right(&self, a: &mut Small) {
        for j in 0..self.cols {
            let (before, rest) = a.v.split_at_mut(j * a.rows);
            let column = &mut rest[..a.rows];
            for (k, &f) in self.column(j)[..j].iter().enumerate() {
                subtract(column, f, &before[k * a.rows..][..a.rows]);
            }
            let d = self.column(j)[j];
            column.iter_mut().for_each(|v| *v /= d);
        }
    }

    /// `a = 1 / self * a`, for an upper triangle.
    fn divide_left(&self, a: &mut Small) {
        for column in a.v.chunks_mut(self.rows) {
            for i in (0..self.rows).rev() {
                column[i] /= self.column(i)[i];
                let (rest, last) = column.split_at_mut(i);
                subtract(rest, last[0], &self.column(i)[..i]);
            }
        }
    }

    /// Adds a column after making it orthonormal to the others, unless it is shorter than
    /// `least` or depends on them.
    fn append_straight(&mut self, mut column: Vec<C>, least: f64) {
        for least in [least, 1e-3, 1e-3] {
            let length = dot(&column, &column).re.sqrt();
            // Also for NaN.
            if length.is_nan() || length <= least {
                return;
            }
            column.iter_mut().for_each(|v| *v /= length);
            for j in 0..self.cols {
                let f = dot(self.column(j), &column);
                subtract(&mut column, f, self.column(j));
            }
        }
        let length = dot(&column, &column).re.sqrt();
        self.v.extend(column.iter().map(|v| v / length));
        self.cols += 1;
    }
}
