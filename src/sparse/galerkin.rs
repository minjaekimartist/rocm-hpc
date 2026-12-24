//! The part of multigrid that runs on the GPU: it computes the matrices of all levels, for the
//! first setup and again for new values.
//!
//! Each matrix is a product of three, `down * a * up`. For new values, `up` stays the same, and so
//! do the places of all elements.

use super::{
    BLOCK, Field, Kernels, Level, MOST_BLOCKS, Rows, Sparse, invalid,
    multigrid::{self, Csr, Next},
};
use crate::{Buffer, Grid, Stream, error::Result};

/// What it takes to compute new values.
#[derive(Debug)]
pub(super) enum Setup<'s> {
    /// Only the ways up between levels, in main memory, because not everyone needs new values.
    Ways(Vec<Csr>),
    Chain(Chain<'s>),
}

/// The matrices of all levels in full precision.
#[derive(Debug)]
pub(super) struct Chain<'s> {
    matrices: Vec<Sparse<'s, f64>>,
    /// From each level to the next one.
    ways: Vec<Way<'s>>,
}

#[derive(Debug)]
struct Way<'s> {
    up: Sparse<'s, f64>,
    down: Sparse<'s, f64>,
    /// The matrix times `up`.
    half: Sparse<'s, f64>,
}

impl<'s> Way<'s> {
    /// Returns the matrix of the next level, too.
    fn new(a: &Sparse<'s, f64>, up: &Csr) -> Result<(Self, Sparse<'s, f64>)> {
        let (offsets, columns, values) = up.sorted();
        let mut up = Sparse::upload(a.stream, up.cols, &offsets, &columns, &values)?;
        up.helper = None; // only for solvers
        let down = up.transposed()?;
        let half = a.product(&up)?;
        let mut next = down.product(&half)?;
        next.helper = None;
        Ok((Way { up, down, half }, next))
    }
}

fn to_cpu(a: &Sparse<'_, f64>) -> Result<Csr> {
    Ok(Csr {
        cols: a.shape[1],
        offsets: offsets(a)?,
        columns: a.stream.read(&a.columns)?,
        values: a.stream.read(&a.values)?,
    })
}

fn offsets(a: &Sparse<'_, f64>) -> Result<Vec<usize>> {
    let offsets = a.stream.read(&a.offsets)?;
    Ok(offsets.into_iter().map(|o| o as usize).collect())
}

/// The same matrix in the order that the solvers read.
fn arranged(a: &Sparse<'_, f64>, kernels: &Kernels) -> Result<Rows<f32>> {
    let offsets = offsets(a)?;
    let parts: Vec<_> = offsets.windows(2).map(|r| r[0]..r[1]).collect();
    let mut to = Rows::with_space(a.stream, &parts)?;
    arrange(a, kernels, &mut to)?;
    Ok(to)
}

/// `to` has to be made for a matrix with the same number of elements in each row.
fn arrange(a: &Sparse<'_, f64>, kernels: &Kernels, to: &mut Rows<f32>) -> Result<()> {
    let n = a.shape[0] as u32;
    let args = (
        &mut to.values,
        &mut to.columns,
        &to.starts,
        to.stride,
        &a.values,
        &a.columns,
        &a.offsets,
        n,
    );
    // SAFETY: the arguments match, and the rows have the same lengths.
    unsafe {
        a.stream
            .launch(&kernels.arrange, Grid::covering(n, BLOCK), args)
    }
}

/// Queues computing the weights, and sets `bad` if one is not finite.
fn weigh(
    a: &Sparse<'_, f64>,
    kernels: &Kernels,
    weights: &mut Buffer<f32>,
    bad: &mut Buffer<i32>,
) -> Result<()> {
    let n = a.shape[0] as u32;
    let args = (weights, bad, &a.values, &a.offsets, n);
    // SAFETY: the arguments match, and there is a weight for each row.
    unsafe {
        a.stream
            .launch(&kernels.row_weights, Grid::covering(n, BLOCK), args)
    }
}

fn inverted(stream: &Stream, inverse: &Csr) -> Result<Rows<f32>> {
    let groups = [0, inverse.rows() as u32];
    let mut to = Rows::new(stream, &groups, &inverse.parts(), &inverse.columns)?;
    to.set(stream, inverse)?;
    Ok(to)
}

/// Like `multigrid::levels`, but only what is about groups of unknowns is on the CPU. Also returns
/// the ways up.
fn levels(mut a: Sparse<'_, f64>, kernels: &Kernels) -> Result<(Vec<Level>, Vec<Csr>)> {
    let stream = a.stream;
    let mut bad = Buffer::<i32>::zeroed(stream, 1)?;
    let (mut levels, mut ups) = (Vec::new(), Vec::new());
    loop {
        let here = to_cpu(&a)?;
        let n = here.rows();
        let inverse = (n <= multigrid::SMALL).then(|| here.inverse()).flatten();
        let last = inverse.is_some() || levels.len() + 1 == multigrid::MOST_LEVELS;
        let up = if last {
            None
        } else {
            multigrid::way_up(&here, levels.len())
        };
        drop(here);
        let mut level = Level {
            n: n as u32,
            a: arranged(&a, kernels)?,
            weights: Buffer::zeroed(stream, n)?,
            b: Buffer::zeroed(stream, n)?,
            x: Buffer::zeroed(stream, n)?,
            y: Buffer::zeroed(stream, n)?,
            next: match &inverse {
                Some(inverse) => Next::Inverse(inverted(stream, inverse)?),
                None => Next::Nothing,
            },
        };
        weigh(&a, kernels, &mut level.weights, &mut bad)?;
        let Some(up) = up else {
            levels.push(level);
            break;
        };
        let (way, next) = Way::new(&a, &up)?;
        // Free these early, since the rest can need as much memory.
        let Way {
            up: to_here,
            down,
            half,
        } = way;
        drop((a, half));
        level.next = Next::Coarser {
            down: arranged(&down, kernels)?,
            up: arranged(&to_here, kernels)?,
        };
        levels.push(level);
        ups.push(up);
        a = next;
    }
    match stream.read(&bad)?[0] {
        0 => Ok((levels, ups)),
        _ => Err(invalid("multigrid: a weight is not finite".into())),
    }
}

impl<'s> Chain<'s> {
    /// For the first matrix, which has its values, and the levels made for earlier ones.
    fn new(first: Sparse<'s, f64>, ups: &[Csr], levels: &[Level]) -> Result<Self> {
        let stream = first.stream;
        let mut chain = Chain {
            matrices: vec![first],
            ways: Vec::new(),
        };
        for (up, level) in ups.iter().zip(&levels[1..]) {
            let a = chain.matrices.last().expect("starts with one");
            let (way, next) = Way::new(a, up)?;
            // The level has places for these.
            let lengths = stream.read(&level.a.lengths)?;
            let found = offsets(&next)?;
            let found = found.windows(2).map(|r| (r[1] - r[0]) as i32);
            if !found.eq(lengths) {
                return Err(invalid("multigrid: found other elements".into()));
            }
            chain.matrices.push(next);
            chain.ways.push(way);
        }
        Ok(chain)
    }

    /// Computes everything after the first matrix.
    fn update(&mut self) -> Result<()> {
        for (i, way) in self.ways.iter_mut().enumerate() {
            let (before, after) = self.matrices.split_at_mut(i + 1);
            way.half.set_product(&before[i], &way.up)?;
            after[0].set_product(&way.down, &way.half)?;
        }
        Ok(())
    }

    /// Passes the values on to the levels that the solvers use. Returns false if that does not
    /// work.
    fn finish(&self, stream: &Stream, kernels: &Kernels, levels: &mut [Level]) -> Result<bool> {
        let mut bad = Buffer::<i32>::zeroed(stream, 1)?;
        for (level, a) in levels.iter_mut().zip(&self.matrices) {
            weigh(a, kernels, &mut level.weights, &mut bad)?;
            arrange(a, kernels, &mut level.a)?;
            if let Next::Inverse(to) = &mut level.next {
                let Some(inverse) = to_cpu(a)?.inverse() else {
                    return Ok(false);
                };
                to.set(stream, &inverse)?;
            }
        }
        Ok(stream.read(&bad)?[0] == 0)
    }
}

impl<'s, T: Field> Sparse<'s, T> {
    /// Makes all levels.
    pub(super) fn new_levels(&mut self) -> Result<(Vec<Level>, Vec<Csr>)> {
        self.multigrid_sign()?; // the CPU could not do more
        if self.len > 0
            && let Ok(mut values) = Buffer::zeroed(self.stream, self.len)
        {
            self.put_real_values(&mut values)?;
            let kernels = self.kernels()?;
            let made = self.real(values).and_then(|a| levels(a, &kernels));
            if made.is_ok() {
                return made;
            }
        }
        // For example because the GPU does not have enough memory for the products.
        self.new_levels_from_cpu()
    }

    fn new_levels_from_cpu(&mut self) -> Result<(Vec<Level>, Vec<Csr>)> {
        let stream = self.stream;
        let values = self.multigrid_values()?;
        let offsets = stream.read(&self.offsets)?;
        let a = Csr {
            cols: self.shape[1],
            offsets: offsets.into_iter().map(|o| o as usize).collect(),
            columns: stream.read(&self.columns)?,
            values,
        };
        let (mut levels, mut ups) = (Vec::new(), Vec::new());
        for from in multigrid::levels(a) {
            levels.push(Level::new(stream, &from)?);
            if let Next::Coarser { up, .. } = from.next {
                ups.push(up);
            }
        }
        Ok((levels, ups))
    }

    /// Brings the levels up to date. Returns `None` if this needs a new setup.
    pub(super) fn refresh_multigrid(
        &mut self,
        mut levels: Vec<Level>,
        setup: Setup<'s>,
    ) -> Result<Option<(Vec<Level>, Setup<'s>)>> {
        self.multigrid_sign()?;
        let chain = match setup {
            Setup::Chain(mut chain) => {
                self.put_real_values(&mut chain.matrices[0].values)?;
                chain.update()?;
                chain
            }
            Setup::Ways(ups) => {
                if self.len == 0 {
                    return Ok(None);
                }
                let Ok(mut values) = Buffer::zeroed(self.stream, self.len) else {
                    return Ok(None);
                };
                self.put_real_values(&mut values)?;
                let first = self.real(values);
                match first.and_then(|a| Chain::new(a, &ups, &levels)) {
                    Ok(chain) => chain,
                    Err(_) => return Ok(None),
                }
            }
        };
        let works = chain.finish(self.stream, &self.kernels()?, &mut levels)?;
        Ok(works.then_some((levels, Setup::Chain(chain))))
    }

    /// A matrix with its elements in the same places, and these values.
    fn real(&self, values: Buffer<f64>) -> Result<Sparse<'s, f64>> {
        let stream = self.stream;
        let mut a = Sparse::<f64>::empty(stream, self.shape[0], self.shape[1])?;
        a.helper = None;
        a.columns = Buffer::zeroed(stream, self.len)?;
        stream.copy(&self.offsets, &mut a.offsets)?;
        stream.copy(&self.columns, &mut a.columns)?;
        a.values = values;
        a.len = self.len;
        Ok(a)
    }

    /// Like `multigrid_values`, on the GPU, and divided by the largest one.
    fn put_real_values(&mut self, to: &mut Buffer<f64>) -> Result<()> {
        let sign = self.multigrid_sign()?;
        let (kernels, stream) = (self.kernels()?, self.stream);
        let (n, len) = (self.shape[0] as u32, self.len as u32);
        let per_block = len
            .div_ceil(MOST_BLOCKS as u32)
            .max(1)
            .next_multiple_of(BLOCK);
        let blocks = len.div_ceil(per_block);
        let mut largest = Buffer::<f64>::zeroed(stream, blocks as usize)?;
        let everything = Grid::covering(len, BLOCK);
        // SAFETY of all launches: the arguments match. All of the diagonal is stored, because it
        // is not 0.
        unsafe {
            stream.launch(
                &kernels.real_parts,
                everything,
                (&mut *to, &self.values, len),
            )?;
            if T::PARTS == 2 {
                let helper = self.helper.as_ref().expect("the matrix is square");
                let args = (&mut *to, &helper.diagonal, &self.values, sign, n);
                stream.launch(&kernels.add_damping, Grid::covering(n, BLOCK), args)?;
            }
            let args = (&mut largest, &*to, len, per_block);
            stream.launch(&kernels.largest, Grid::new(blocks, BLOCK), args)?;
        }
        let largest = stream.read(&largest)?.into_iter();
        let largest = largest.fold(0.0, f64::max);
        if !largest.is_finite() {
            return Err(invalid("multigrid: an element is not finite".into()));
        }
        // SAFETY: as above.
        unsafe { stream.launch(&kernels.divide, everything, (to, sign * largest, len)) }
    }
}

/// These need a GPU.
#[cfg(test)]
mod tests {
    use super::super::{Better, Complex};
    use super::*;
    use crate::Device;

    /// A cube with `n` unknowns in each direction, and values that depend on `seed`.
    fn cube<T: Field>(
        n: usize,
        seed: usize,
        value: impl Fn(f64, f64) -> T,
    ) -> Vec<(usize, usize, T)> {
        let mut a = Vec::new();
        for i in 0..n * n * n {
            let own = [i % n, i / n % n, i / n / n];
            let mut sum = 0.01;
            for (step, at) in [1, n, n * n].into_iter().zip(own) {
                // The same from both sides.
                let v = |low: usize| 1.0 + ((low * 7 + step * seed) % 5) as f64 / 4.0;
                if at > 0 {
                    a.push((i, i - step, value(-v(i - step), 0.0)));
                    sum += v(i - step);
                }
                if at + 1 < n {
                    a.push((i, i + step, value(-v(i), 0.0)));
                    sum += v(i);
                }
            }
            a.push((i, i, value(sum, -0.2 * (i % 3) as f64)));
        }
        a
    }

    /// The elements of each row, sorted by column.
    fn rows(s: &Stream, a: &Rows<f32>) -> Vec<Vec<(i32, f32)>> {
        let (columns, values) = (s.read(&a.columns).unwrap(), s.read(&a.values).unwrap());
        let (starts, lengths) = (s.read(&a.starts).unwrap(), s.read(&a.lengths).unwrap());
        let row = |(&start, &len): (&u32, &i32)| {
            let places = (0..len as usize).map(|k| start as usize + k * a.stride as usize);
            let mut row: Vec<_> = places.map(|at| (columns[at], values[at])).collect();
            row.sort_by_key(|e| e.0);
            row
        };
        starts.iter().zip(&lengths).map(row).collect()
    }

    fn better<'s, T>(m: &mut Sparse<'s, T>) -> Better<'s, T> {
        m.helper.as_mut().unwrap().better.take().unwrap()
    }

    /// Compares each level with what the CPU computes from the same ways up.
    fn check<T: Field>(m: &mut Sparse<'_, T>, levels: &[Level], ups: &[Csr], what: &str) {
        let s = m.stream;
        let mut values = m.multigrid_values().unwrap();
        multigrid::without_extremes(&mut values);
        let read = s.read(&m.offsets).unwrap();
        let mut a = Csr {
            cols: m.shape[1],
            offsets: read.into_iter().map(|o| o as usize).collect(),
            columns: s.read(&m.columns).unwrap(),
            values,
        };
        assert_eq!(levels.len(), ups.len() + 1);
        for (i, level) in levels.iter().enumerate() {
            let close = |a: f32, b: f64| (f64::from(a) - b).abs() <= 1e-5 * b.abs().max(1e-3);
            let same = |got: &Rows<f32>, right: &Csr, part: &str| {
                let (offsets, columns, values) = right.sorted();
                for (r, row) in rows(s, got).iter().enumerate() {
                    let right = offsets[r] as usize..offsets[r + 1] as usize;
                    let same = row.len() == right.len()
                        && (row.iter().zip(right))
                            .all(|(e, k)| e.0 == columns[k] && close(e.1, values[k]));
                    assert!(same, "{what}, {part} of level {i}, row {r}: {row:?}");
                }
            };
            same(&level.a, &a, "matrix");
            let weights = s.read(&level.weights).unwrap();
            let right = multigrid::weights(&a);
            assert!(
                weights.iter().zip(right).all(|(&g, r)| close(g, r)),
                "{what}, {i}"
            );
            match &level.next {
                Next::Coarser {
                    down: got_down,
                    up: got_up,
                } => {
                    let (up, down) = (&ups[i], ups[i].transposed());
                    same(got_down, &down, "way down");
                    same(got_up, up, "way up");
                    a = down.times(&a.times(up));
                }
                Next::Inverse(inverse) => same(inverse, &a.inverse().unwrap(), "inverse"),
                Next::Nothing => {}
            }
        }
    }

    fn matches_the_cpu<T: Field>(value: impl Fn(f64, f64) -> T) {
        let s = Stream::new(Device::first_discrete().unwrap()).unwrap();
        for n in [5, 24] {
            let size = n * n * n;
            let new = |seed| cube(n, seed, &value);
            let mut m = Sparse::from_triplets(&s, size, size, &new(1)).unwrap();
            let (on_cpu, ups) = m.new_levels_from_cpu().unwrap();
            check(&mut m, &on_cpu, &ups, "on the CPU");
            m.multigrid().unwrap();
            let Better::Multigrid {
                levels,
                setup: Setup::Ways(ups),
            } = better(&mut m)
            else {
                panic!("not a new multigrid");
            };
            assert_eq!(levels.len(), on_cpu.len());
            assert!(levels.len() == 1 || n > 5);
            check(&mut m, &levels, &ups, "new");
            let mut now = Better::Multigrid {
                levels,
                setup: Setup::Ways(ups.clone()),
            };
            for seed in 2..5 {
                m.helper.as_mut().unwrap().better = Some(now);
                m.set_triplets(&new(seed)).unwrap();
                m.refresh().unwrap();
                now = better(&mut m);
                let Better::Multigrid {
                    levels,
                    setup: Setup::Chain(_),
                } = &now
                else {
                    panic!("refreshed in another way");
                };
                check(&mut m, levels, &ups, "refreshed");
            }
        }
    }

    #[test]
    fn levels_match_the_cpu() {
        matches_the_cpu(|re, _| re);
        matches_the_cpu(|re, _| re as f32);
        matches_the_cpu(Complex::<f64>::new);
        // With a negative diagonal.
        matches_the_cpu(|re, _| -re);
        matches_the_cpu(|re, im| Complex::new(-re, im));
        matches_the_cpu(|re, im| Complex::new(re as f32, im as f32));
    }
}
