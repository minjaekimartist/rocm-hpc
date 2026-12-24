//! The GMRES method, restarted, with the preconditioner on the right.

use super::{
    BLOCK, Better, Complex, Field, Helper, Op, Solved, Sparse, Work, batch, invalid, solve, vectors,
};
use crate::{Buffer, Grid, error::Result};

type C = Complex<f64>;

/// Solves `a * x = b` step by step, for any square matrix (the GMRES method). This waits for the
/// GPU.
///
/// Like [`bicgstab`](super::bicgstab), but **sturdier**: each step makes the residual as small as
/// possible with everything found so far, so it does not jump around or break down. In return, it
/// has to keep a vector for each step. After `restart` of them, it starts again from the current
/// solution, which bounds memory and time, and forgets what it found. Larger values help for
/// difficult systems, and 30 to 100 is common. Steps take longer the more vectors there are.
///
/// **Try `bicgstab` first.** Where that works, it is usually faster, such as for most flows. This
/// is for systems where it fails, above all where elements across the diagonal have opposite
/// signs and the diagonal is small. It needs memory for `restart` + 7 vectors.
///
/// It uses [`Sparse::multigrid`] or [`Sparse::incomplete_lu`] if you called one, and scales by the
/// diagonal otherwise. A step has one product with the matrix, and `bicgstab` has two.
///
/// It can still get stuck, above all if `restart` is too small. It stops when that many steps gain
/// less than 1%. Then [`Solved::converged`] is false, and `x` is the best solution so far.
pub fn gmres<T: Field>(
    a: &mut Sparse<'_, T>,
    b: &Buffer<T>,
    x: &mut Buffer<T>,
    tolerance: f64,
    max_steps: usize,
    restart: usize,
) -> Result<Solved> {
    if restart == 0 {
        return Err(invalid("gmres: `restart` can not be 0".into()));
    }
    solve("gmres", a, b, x, tolerance, |a, helper, size, w, x| {
        let (stream, n) = (w.stream, b.len());
        let most = restart.min(n).min(max_steps.max(1));
        let [mut r, mut p, mut z, mut q, mut best] = vectors(stream, n)?;
        let mut space = Space {
            basis: Buffer::zeroed(
                stream,
                n.checked_mul(most + 1).ok_or(crate::Error::SizeOverflow)?,
            )?,
            sums: Buffer::zeroed(stream, wide::<T>((most + 1) * w.blocks() as usize))?,
            columns: Buffer::zeroed(stream, wide::<T>((most + 1) * most))?,
            factors: Buffer::zeroed(stream, wide::<T>(most + 1))?,
            most,
        };
        let Helper { scale, better, .. } = helper;
        // The preconditioner always gets vectors of length 1.
        w.size = 1.0;
        // Multigrid rounds to `f32`, so the vectors of a cycle do not tell the residual more
        // exactly than this.
        let exact = match better {
            Some(Better::Multigrid { .. }) => T::EPS.max(1e-6),
            _ => T::EPS,
        };
        let mut steps = 0;
        // The residual of `best`.
        let mut last = f64::INFINITY;
        loop {
            let length = w.residual(a, b, x, &mut r)?;
            let residual = length / size;
            let converged = residual <= tolerance;
            let progress = residual < 0.99 * last; // false for NaN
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
            let enough = tolerance.max(residual * 10.0 * exact) / residual;
            let k = w.kernels.clone();
            // SAFETY: the arguments match, and the basis has `most + 1` vectors.
            unsafe {
                w.map(&k.first_vector, |_, n, m| {
                    (
                        &mut space.basis,
                        &mut p,
                        &mut z,
                        &r,
                        &*scale,
                        1.0 / length,
                        n,
                        m,
                    )
                })?;
            }
            let mut small = Small::new();
            let (mut made, mut running) = (0, true);
            while running && made < most && steps + made < max_steps {
                let more = batch(steps + made, max_steps, better.is_some()).min(most - made);
                for j in made..made + more {
                    if let Some(better) = better {
                        // SAFETY: both have `n` elements, on this stream.
                        unsafe { w.apply(better, &p, &mut z)? };
                    }
                    a.queue(Op::Plain, T::new(1.0), &z, T::new(0.0), &mut q)?;
                    space.extend(w, j, &mut q, [&mut p, &mut z], scale)?;
                }
                let columns = space.columns(stream)?;
                for j in made..made + more {
                    let column = &columns[j * (most + 1)..][..j + 2];
                    running = small.add(column, T::EPS) && small.residual() > enough;
                    if !running {
                        break;
                    }
                }
                made += more;
            }
            steps += small.len().max(1);
            let y = small.solution(T::EPS);
            let factor = y.iter().map(|y| y.norm_sqr()).sum::<f64>().sqrt();
            if factor == 0.0 || !factor.is_finite() {
                // Nothing helps, so the next round stops.
                last = residual;
                continue;
            }
            space.set_factors(stream, y.iter().map(|y| y / factor))?;
            let count = y.len() as u32;
            // SAFETY of all launches: the arguments match, and `count` is at most `most`.
            unsafe {
                w.map(&k.combine, |_, n, m| {
                    (
                        &mut p,
                        &mut z,
                        &space.basis,
                        &space.factors,
                        &*scale,
                        count,
                        n,
                        m,
                    )
                })?;
                if let Some(better) = better {
                    w.apply(better, &p, &mut z)?;
                }
                w.map(&k.improve, |_, n, m| (&mut *x, &z, factor * length, n, m))?;
            }
        }
    })
}

/// How many `f64` it takes for this many real or complex numbers.
fn wide<T: Field>(count: usize) -> usize {
    count * T::PARTS as usize
}

/// The vectors of a cycle, which have length 1 and are at right angles.
struct Space<T> {
    basis: Buffer<T>,
    /// For each vector, one from each block.
    sums: Buffer<f64>,
    /// For each vector v of the basis, how the matrix times the preconditioned v is made of the
    /// basis.
    columns: Buffer<f64>,
    /// For intermediate results.
    factors: Buffer<f64>,
    most: usize,
}

impl<T: Field> Space<T> {
    /// Queues making vector `j + 1` from `q`, and stores it in `p`, too, and preconditioned with
    /// the diagonal in `z`.
    fn extend(
        &mut self,
        w: &mut Work<'_>,
        j: usize,
        q: &mut Buffer<T>,
        [p, z]: [&mut Buffer<T>; 2],
        scale: &Buffer<T>,
    ) -> Result<()> {
        let k = w.kernels.clone();
        let (count, blocks) = (j as u32 + 1, w.blocks());
        let at = (j * (self.most + 1)) as u32;
        // SAFETY of all launches: the arguments match. The basis has `most + 1` vectors, and all
        // others have a place for each.
        unsafe {
            // Once is not exact enough.
            for again in 0..2u32 {
                w.map(&k.project, |_, n, m| {
                    (&mut self.sums, &self.basis, &*q, count, blocks, n, m)
                })?;
                let args = (
                    &mut self.columns,
                    &mut self.factors,
                    &self.sums,
                    at,
                    blocks,
                    again,
                );
                w.stream
                    .launch(&k.finish_project, Grid::new(count, BLOCK), args)?;
                w.map(&k.subtract, |sums, n, m| {
                    (sums, &mut *q, &self.basis, &self.factors, count, n, m)
                })?;
            }
            let args = (&mut self.columns, &w.sums, at + count, blocks);
            w.stream
                .launch(&k.finish_length, Grid::new(1, BLOCK), args)?;
            w.map(&k.next_vector, |_, n, m| {
                (
                    &mut self.basis,
                    p,
                    z,
                    &*q,
                    scale,
                    &self.columns,
                    at + count,
                    count,
                    n,
                    m,
                )
            })
        }
    }

    /// Waits for the GPU.
    fn columns(&self, stream: &crate::Stream) -> Result<Vec<C>> {
        let values = stream.read(&self.columns)?;
        Ok(match T::PARTS {
            1 => values.into_iter().map(C::from).collect(),
            _ => values.chunks(2).map(|v| C::new(v[0], v[1])).collect(),
        })
    }

    fn set_factors(&mut self, stream: &crate::Stream, y: impl Iterator<Item = C>) -> Result<()> {
        let mut values = Vec::with_capacity(self.factors.len());
        for y in y {
            values.push(y.re);
            if T::PARTS == 2 {
                values.push(y.im);
            }
        }
        values.resize(self.factors.len(), 0.0);
        stream.write(&values, &mut self.factors)
    }
}

/// Looks for the combination of vectors that leaves the smallest residual, compared to that at the
/// start of the cycle.
struct Small {
    /// Of an upper triangular matrix. Column `j` has `j + 1` elements.
    columns: Vec<Vec<C>>,
    /// Each turns two neighboring rows, so that the lower one gets 0.
    turns: Vec<(f64, C)>,
    right: Vec<C>,
    /// The residual after each vector, starting with none.
    residuals: Vec<f64>,
    /// The lengths of the original columns.
    sizes: Vec<f64>,
}

impl Small {
    fn new() -> Self {
        Small {
            columns: Vec::new(),
            turns: Vec::new(),
            right: vec![C::from(1.0)],
            residuals: vec![1.0],
            sizes: Vec::new(),
        }
    }

    fn len(&self) -> usize {
        self.columns.len()
    }

    fn residual(&self) -> f64 {
        self.residuals[self.len()]
    }

    /// Adds a vector. The last element of the column is the length of what is new in it. Returns
    /// false if there can not be more.
    fn add(&mut self, column: &[C], eps: f64) -> bool {
        let j = self.len();
        let size = column.iter().map(|v| v.norm_sqr()).sum::<f64>().sqrt();
        let mut column = column.to_vec();
        for (i, &(c, s)) in self.turns.iter().enumerate() {
            let (above, below) = (column[i], column[i + 1]);
            column[i] = above * c + s * below;
            column[i + 1] = below * c - s.conj() * above;
        }
        let new = column.pop().expect("has at least two").re;
        // What is left after rounding errors.
        let new = if new <= 10.0 * eps * size { 0.0 } else { new };
        let own = column[j].norm();
        let length = own.hypot(new);
        if !length.is_finite() || length <= 10.0 * eps * size {
            return false; // the matrix is singular, or nearly
        }
        let direction = match own {
            0.0 => C::from(1.0),
            _ => column[j] / own,
        };
        let (c, s) = (own / length, direction * (new / length));
        column[j] = direction * length;
        self.columns.push(column);
        self.turns.push((c, s));
        self.right.push(-s.conj() * self.right[j]);
        self.residuals.push(self.right[j + 1].norm());
        self.right[j] *= c;
        self.sizes.push(size);
        new > 0.0
    }

    /// The factors of the vectors. If the matrix is nearly singular, the last ones can need such
    /// large factors that rounding errors take away more than they gain, so this may use fewer.
    fn solution(&self, eps: f64) -> Vec<C> {
        let (mut best, mut least) = (Vec::new(), 1.0);
        for count in (1..=self.len()).rev() {
            let y = self.solution_of(count);
            let sizes = y.iter().zip(&self.sizes).map(|(y, size)| y.norm() * size);
            let rounding = 10.0 * eps * sizes.sum::<f64>();
            let residual = self.residuals[count];
            if residual >= least {
                break; // with fewer, it only gets larger
            }
            if residual + rounding < least {
                (best, least) = (y, residual + rounding);
                if rounding <= residual / 10.0 {
                    break;
                }
            }
        }
        best
    }

    fn solution_of(&self, count: usize) -> Vec<C> {
        let mut y = self.right[..count].to_vec();
        for (j, column) in self.columns[..count].iter().enumerate().rev() {
            y[j] /= column[j];
            let v = y[j];
            for (y, a) in y.iter_mut().zip(&column[..j]) {
                *y -= a * v;
            }
        }
        y
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The best combination of the columns, compared with others close to it.
    #[test]
    fn finds_the_smallest_residual() {
        let value = |i: usize, j: usize| {
            let v = ((i * 37 + j * 101 + 13) % 29) as f64 / 29.0 - 0.4;
            C::new(v, ((i * 11 + j * 7) % 13) as f64 / 13.0 - 0.5)
        };
        let columns: Vec<Vec<C>> = (0..6)
            .map(|j| {
                let mut column: Vec<C> = (0..=j).map(|i| value(i, j)).collect();
                column.push(C::from(0.3 + j as f64 / 10.0));
                column
            })
            .collect();
        let residual = |y: &[C]| {
            let mut left = [C::from(0.0); 7];
            left[0] = C::from(1.0);
            for (y, column) in y.iter().zip(&columns) {
                left.iter_mut().zip(column).for_each(|(l, v)| *l -= y * v);
            }
            left.iter().map(|l| l.norm_sqr()).sum::<f64>().sqrt()
        };
        let mut small = Small::new();
        for (j, column) in columns.iter().enumerate() {
            assert!(small.add(column, f64::EPSILON));
            let y = small.solution(f64::EPSILON);
            assert_eq!(y.len(), j + 1);
            assert!((residual(&y) - small.residual()).abs() < 1e-13, "{j}");
            for i in 0..y.len() {
                for change in [C::new(1e-3, 0.0), C::new(0.0, 1e-3)] {
                    for sign in [-1.0, 1.0] {
                        let mut other = y.clone();
                        other[i] += change * sign;
                        assert!(residual(&other) > small.residual(), "{j} {i}");
                    }
                }
            }
        }
    }
}
