//! Computes the matrices of multigrid again for new values, on the GPU.
//!
//! The first setup is on the CPU, see `multigrid.rs`. The way between levels stays, so each matrix
//! is a product of three, whose elements stay in place: `down * a * up`.

use super::{
    BLOCK, Field, Kernels, Level, MOST_BLOCKS, Sparse, invalid,
    multigrid::{self, Csr, Next},
};
use crate::{Buffer, Grid, Stream, error::Result};

/// What it takes to compute new values.
#[derive(Debug)]
pub(super) enum Setup<'s> {
    /// On the CPU, without the values of `a` and the weights. Before the first refresh, and if
    /// the GPU can not do it, for example because there is not enough memory.
    Cpu {
        levels: Vec<multigrid::Level>,
        try_gpu: bool,
    },
    Gpu(Chain<'s>),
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

impl<'s> Chain<'s> {
    /// For the first matrix, which has its values, and the levels that the CPU made for it.
    fn new(first: Sparse<'s, f64>, levels: &[multigrid::Level]) -> Result<Self> {
        let stream = first.stream;
        let mut chain = Chain {
            matrices: vec![first],
            ways: Vec::new(),
        };
        let upload = |a: &Csr| {
            let (offsets, columns, values) = a.sorted();
            let mut a = Sparse::upload(stream, a.cols, &offsets, &columns, &values)?;
            a.helper = None; // only for solvers
            Ok::<_, crate::Error>(a)
        };
        for pair in levels.windows(2) {
            let Next::Coarser { down, up } = &pair[0].next else {
                break;
            };
            let (down, up) = (upload(down)?, upload(up)?);
            let a = chain.matrices.last().expect("starts with one");
            let half = a.product(&up)?;
            let mut next = down.product(&half)?;
            next.helper = None;
            // The GPU has places for these from the CPU.
            let offsets = stream.read(&next.offsets)?;
            let expected = pair[1].a.offsets.iter();
            if !offsets.iter().map(|&o| o as usize).eq(expected.copied()) {
                return Err(invalid("multigrid: found other elements".into()));
            }
            chain.matrices.push(next);
            chain.ways.push(Way { up, down, half });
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
            let grid = Grid::covering(level.n, BLOCK);
            let args = (&mut level.weights, &mut bad, &a.values, &a.offsets, level.n);
            // SAFETY: the arguments match, and `new` made sure that the rows of both have the same
            // lengths.
            unsafe { stream.launch(&kernels.row_weights, grid, args)? };
            let to = &mut level.a;
            let args = (
                &mut to.values,
                &mut to.columns,
                &to.starts,
                to.stride,
                &a.values,
                &a.columns,
                &a.offsets,
                level.n,
            );
            // SAFETY: as above.
            unsafe { stream.launch(&kernels.arrange, grid, args)? };
            if let Next::Inverse(to) = &mut level.next {
                let offsets = stream.read(&a.offsets)?;
                let small = Csr {
                    cols: a.shape[1],
                    offsets: offsets.into_iter().map(|o| o as usize).collect(),
                    columns: stream.read(&a.columns)?,
                    values: stream.read(&a.values)?,
                };
                let Some(inverse) = small.inverse() else {
                    return Ok(false);
                };
                to.set(stream, &inverse)?;
            }
        }
        Ok(stream.read(&bad)?[0] == 0)
    }
}

impl<'s, T: Field> Sparse<'s, T> {
    /// Brings the levels up to date. Returns `None` if this needs a new setup.
    pub(super) fn refresh_multigrid(
        &mut self,
        mut levels: Vec<Level>,
        setup: Setup<'s>,
    ) -> Result<Option<(Vec<Level>, Setup<'s>)>> {
        self.check_diagonal()?;
        let (mut all, try_gpu) = match setup {
            Setup::Gpu(mut chain) => {
                self.put_real_values(&mut chain.matrices[0].values)?;
                chain.update()?;
                let works = chain.finish(self.stream, &self.kernels()?, &mut levels)?;
                return Ok(works.then_some((levels, Setup::Gpu(chain))));
            }
            Setup::Cpu { levels, try_gpu } => (levels, try_gpu),
        };
        if try_gpu {
            let mut values = Buffer::zeroed(self.stream, self.len)?;
            self.put_real_values(&mut values)?;
            if let Ok(chain) = self.chain(values, &all) {
                let works = chain.finish(self.stream, &self.kernels()?, &mut levels)?;
                return Ok(works.then_some((levels, Setup::Gpu(chain))));
            }
        }
        let values = self.multigrid_values()?;
        if !multigrid::refresh(&mut all, values) {
            return Ok(None);
        }
        for (level, from) in levels.iter_mut().zip(&mut all) {
            level.set(self.stream, from)?;
            from.forget();
        }
        let setup = Setup::Cpu {
            levels: all,
            try_gpu: false,
        };
        Ok(Some((levels, setup)))
    }

    fn chain(&self, values: Buffer<f64>, levels: &[multigrid::Level]) -> Result<Chain<'s>> {
        let stream = self.stream;
        let mut first = Sparse::<f64>::empty(stream, self.shape[0], self.shape[1])?;
        first.helper = None;
        first.columns = Buffer::zeroed(stream, self.len)?;
        stream.copy(&self.offsets, &mut first.offsets)?;
        stream.copy(&self.columns, &mut first.columns)?;
        first.values = values;
        first.len = self.len;
        Chain::new(first, levels)
    }

    /// Like `multigrid_values`, on the GPU, and divided by the largest one. The diagonal has to be
    /// positive.
    fn put_real_values(&mut self, to: &mut Buffer<f64>) -> Result<()> {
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
        // is positive.
        unsafe {
            stream.launch(
                &kernels.real_parts,
                everything,
                (&mut *to, &self.values, len),
            )?;
            if T::PARTS == 2 {
                let helper = self.helper.as_ref().expect("the matrix is square");
                let args = (&mut *to, &helper.diagonal, &self.values, n);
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
        unsafe { stream.launch(&kernels.divide, everything, (to, largest, len)) }
    }
}

/// These need a GPU.
#[cfg(test)]
mod tests {
    use super::super::{Better, Complex, Rows};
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

    fn matches_the_cpu<T: Field>(value: impl Fn(f64, f64) -> T) {
        let s = Stream::new(Device::first_discrete().unwrap()).unwrap();
        for n in [5, 24] {
            let size = n * n * n;
            let new = |seed| Sparse::from_triplets(&s, size, size, &cube(n, seed, &value)).unwrap();
            let (mut gpu, mut cpu) = (new(1), new(1));
            gpu.multigrid().unwrap();
            cpu.multigrid().unwrap();
            for seed in 2..5 {
                for m in [&mut gpu, &mut cpu] {
                    m.set_triplets(&cube(n, seed, &value)).unwrap();
                }
                if let Better::Multigrid { levels, setup } = better(&mut cpu) {
                    let Setup::Cpu { levels: all, .. } = setup else {
                        panic!("not on the CPU");
                    };
                    let setup = Setup::Cpu {
                        levels: all,
                        try_gpu: false,
                    };
                    let better = Better::Multigrid { levels, setup };
                    cpu.helper.as_mut().unwrap().better = Some(better);
                }
                gpu.refresh().unwrap();
                cpu.refresh().unwrap();
                let (g, c) = (better(&mut gpu), better(&mut cpu));
                let (
                    Better::Multigrid { levels: gl, setup },
                    Better::Multigrid {
                        levels: cl,
                        setup: cs,
                    },
                ) = (g, c)
                else {
                    panic!("not multigrid");
                };
                assert!(matches!(setup, Setup::Gpu(_)) && matches!(cs, Setup::Cpu { .. }));
                assert_eq!(gl.len(), cl.len());
                assert!(gl.len() == 1 || n > 5);
                for (i, (g, c)) in gl.iter().zip(&cl).enumerate() {
                    let close = |a: f32, b: f32| (a - b).abs() <= 1e-5 * b.abs().max(1e-3);
                    let same = |g: &Rows<f32>, c: &Rows<f32>, what: &str| {
                        for (r, (g, c)) in rows(&s, g).iter().zip(rows(&s, c)).enumerate() {
                            let same =
                                |(g, c): (&(i32, f32), &(i32, f32))| g.0 == c.0 && close(g.1, c.1);
                            let all = g.len() == c.len() && g.iter().zip(&c).all(same);
                            assert!(all, "{n}, {what} of level {i}, row {r}: {g:?}, {c:?}");
                        }
                    };
                    same(&g.a, &c.a, "matrix");
                    if let (Next::Inverse(g), Next::Inverse(c)) = (&g.next, &c.next) {
                        same(g, c, "inverse");
                    }
                    let (g, c) = (s.read(&g.weights).unwrap(), s.read(&c.weights).unwrap());
                    assert!(g.iter().zip(&c).all(|(&g, &c)| close(g, c)), "level {i}");
                }
                // Put them back for the next round.
                let better = Better::Multigrid { levels: gl, setup };
                gpu.helper.as_mut().unwrap().better = Some(better);
                let better = Better::Multigrid {
                    levels: cl,
                    setup: cs,
                };
                cpu.helper.as_mut().unwrap().better = Some(better);
            }
        }
    }

    #[test]
    fn refreshing_matches_the_cpu() {
        matches_the_cpu(|re, _| re);
        matches_the_cpu(|re, _| re as f32);
        matches_the_cpu(Complex::<f64>::new);
        matches_the_cpu(|re, im| Complex::new(re as f32, im as f32));
    }
}
