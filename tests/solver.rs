//! Checks results by what defines them, computed on the CPU in `f64`. Needs a discrete
//! AMD GPU. Run with `cargo test --features rocsolver`.
#![cfg(feature = "rocsolver")]

use hpc::{
    Buffer, Device, Error, Stream,
    blas::{BatchMut, Blas, MatMut, MatRef},
    solver::{
        Cholesky, CholeskyBatch, Lu, LuBatch, Real, eigenvalues, eigenvectors, least_squares,
    },
};

fn stream() -> Stream {
    Stream::new(Device::first_discrete().unwrap()).unwrap()
}

trait Num: Real + PartialEq + std::fmt::Debug {
    const EPS: f64;
    fn new(x: f64) -> Self;
    fn get(self) -> f64;
}
impl Num for f32 {
    const EPS: f64 = f32::EPSILON as f64;
    fn new(x: f64) -> Self {
        x as f32
    }
    fn get(self) -> f64 {
        self.into()
    }
}
impl Num for f64 {
    const EPS: f64 = f64::EPSILON;
    fn new(x: f64) -> Self {
        x
    }
    fn get(self) -> f64 {
        self
    }
}

/// A matrix on the CPU, column by column.
#[derive(Clone)]
struct Mat {
    rows: usize,
    cols: usize,
    x: Vec<f64>,
}

impl Mat {
    /// Repeatable values in -1..1, as `T` holds them.
    fn random<T: Num>(rows: usize, cols: usize, seed: u32) -> Mat {
        let mut state = seed * 7919 + 1;
        let mut next = || {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            T::new(f64::from(state >> 8) / f64::from(1 << 23) - 1.0).get()
        };
        let x = (0..rows * cols).map(|_| next()).collect();
        Mat { rows, cols, x }
    }
    fn at(&self, r: usize, c: usize) -> f64 {
        self.x[r + c * self.rows]
    }
    fn t(&self) -> Mat {
        let x = (0..self.rows).flat_map(|r| (0..self.cols).map(move |c| self.at(r, c)));
        Mat {
            rows: self.cols,
            cols: self.rows,
            x: x.collect(),
        }
    }
    fn times(&self, other: &Mat) -> Mat {
        assert_eq!(self.cols, other.rows);
        let mut x = vec![0.0; self.rows * other.cols];
        for (c, to) in x.chunks_mut(self.rows).enumerate() {
            for (k, from) in self.x.chunks(self.rows).enumerate() {
                let by = other.at(k, c);
                to.iter_mut().zip(from).for_each(|(t, f)| *t += f * by);
            }
        }
        Mat {
            rows: self.rows,
            cols: other.cols,
            x,
        }
    }
    fn largest(&self) -> f64 {
        self.x.iter().fold(0.0, |m, x| m.max(x.abs()))
    }
    fn minus(&self, other: &Mat) -> Mat {
        assert_eq!((self.rows, self.cols), (other.rows, other.cols));
        let x = self.x.iter().zip(&other.x).map(|(a, b)| a - b).collect();
        Mat { x, ..*self }
    }
    fn map(mut self, f: impl Fn(usize, usize, f64) -> f64) -> Mat {
        let rows = self.rows;
        for (i, x) in self.x.iter_mut().enumerate() {
            *x = f(i % rows, i / rows, *x);
        }
        self
    }
}

const OFFSET: usize = 5;
const EXTRA: usize = 3;
const OUTSIDE: f64 = 77.0;

/// A matrix as part of a larger one, whose other elements have to stay as they are.
struct Gpu<T> {
    buffer: Buffer<T>,
    rows: usize,
    cols: usize,
}

impl<T: Num> Gpu<T> {
    fn new(s: &Stream, m: &Mat) -> Self {
        let ld = m.rows + EXTRA;
        let mut all = vec![T::new(OUTSIDE); OFFSET + ld * m.cols + 1];
        for (i, &x) in m.x.iter().enumerate() {
            all[OFFSET + i % m.rows + i / m.rows * ld] = T::new(x);
        }
        Gpu {
            buffer: Buffer::from_slice(s, &all).unwrap(),
            rows: m.rows,
            cols: m.cols,
        }
    }
    fn view(&mut self) -> MatMut<'_, T> {
        let (rows, cols) = (self.rows, self.cols);
        MatMut::with_layout(&mut self.buffer, OFFSET, rows, cols, rows + EXTRA).unwrap()
    }
    #[track_caller]
    fn read(&self, s: &Stream) -> Mat {
        let (ld, all) = (self.rows + EXTRA, s.read(&self.buffer).unwrap());
        let mut x = Vec::new();
        for (i, &v) in all.iter().enumerate() {
            let at = i.wrapping_sub(OFFSET);
            if i >= OFFSET && at % ld < self.rows && at / ld < self.cols {
                x.push(v.get());
            } else {
                assert_eq!(v, T::new(OUTSIDE), "wrote outside, at {i}");
            }
        }
        Mat {
            rows: self.rows,
            cols: self.cols,
            x,
        }
    }
}

/// Checks that `a * x` is `b`, up to rounding errors.
#[track_caller]
fn solves<T: Num>(what: &str, a: &Mat, x: &Mat, b: &Mat) {
    let error = a.times(x).minus(b).largest();
    let scale = a.rows as f64 * a.largest() * x.largest() + b.largest();
    assert!(error <= 20.0 * T::EPS * scale, "{what}: off by {error}");
    assert!(x.largest() > 0.0);
}

/// Sizes on both sides of where rocSOLVER changes to working in blocks.
const SIZES: [usize; 6] = [1, 2, 7, 64, 150, 333];

fn lu<T: Num>() {
    let s = stream();
    let mut blas = Blas::new(&s).unwrap();
    for n in SIZES {
        let a = Mat::random::<T>(n, n, 1);
        let mut ga = Gpu::<T>::new(&s, &a);
        let lu = Lu::new(&mut blas, ga.view()).unwrap();
        for count in [1, 4] {
            let b = Mat::random::<T>(n, count, 2);
            let mut x = Gpu::<T>::new(&s, &b);
            lu.solve(&mut blas, x.view()).unwrap();
            solves::<T>(&format!("lu {n}"), &a, &x.read(&s), &b);
            let mut x = Gpu::<T>::new(&s, &b);
            lu.solve_transposed(&mut blas, x.view()).unwrap();
            solves::<T>(&format!("lu {n} transposed"), &a.t(), &x.read(&s), &b);
        }
        drop(lu);
        ga.read(&s); // nothing outside has changed
    }
}

fn cholesky<T: Num>() {
    let s = stream();
    let mut blas = Blas::new(&s).unwrap();
    for n in SIZES {
        let m = Mat::random::<T>(n, n, 1);
        // Rounded, and still exactly symmetric.
        let a = m.times(&m.t());
        let a = a.map(|r, c, x| T::new(x + if r == c { 1.0 } else { 0.0 }).get());
        // It must not use what is above the diagonal.
        let lower = a.clone().map(|r, c, x| if r < c { 55.0 } else { x });
        let mut ga = Gpu::<T>::new(&s, &lower);
        let cholesky = Cholesky::new(&mut blas, ga.view()).unwrap();
        for count in [1, 4] {
            let b = Mat::random::<T>(n, count, 2);
            let mut x = Gpu::<T>::new(&s, &b);
            cholesky.solve(&mut blas, x.view()).unwrap();
            solves::<T>(&format!("cholesky {n}"), &a, &x.read(&s), &b);
        }
        ga.read(&s).map(|r, c, x| {
            assert!(r >= c || x == 55.0);
            x
        });
    }
}

fn eigen<T: Num>() {
    let s = stream();
    let mut blas = Blas::new(&s).unwrap();
    for n in SIZES {
        let m = Mat::random::<T>(n, n, 1);
        let a = Mat {
            x: m.x
                .iter()
                .zip(&m.t().x)
                .map(|(a, b)| T::new(a + b).get())
                .collect(),
            ..m
        };
        let lower = a.clone().map(|r, c, x| if r < c { 55.0 } else { x });
        let mut v = Gpu::<T>::new(&s, &lower);
        let values = eigenvectors(&mut blas, v.view()).unwrap();
        let values: Vec<f64> = s.read(&values).unwrap().into_iter().map(T::get).collect();
        let v = v.read(&s);
        assert_eq!(values.len(), n);
        assert!(values.is_sorted());
        let largest = values.iter().fold(0.0, |m: f64, x| m.max(x.abs()));
        let limit = 20.0 * T::EPS * n as f64 * largest;
        // a * v = v * values
        let error = a.times(&v).minus(&v.clone().map(|_, c, x| x * values[c]));
        assert!(error.largest() <= limit, "{n}: off by {}", error.largest());
        let one = v
            .t()
            .times(&v)
            .map(|r, c, x| x - f64::from(u8::from(r == c)));
        assert!(one.largest() <= 20.0 * T::EPS * n as f64);

        let mut only = Gpu::<T>::new(&s, &lower);
        let same = eigenvalues(&mut blas, only.view()).unwrap();
        for (a, b) in s.read(&same).unwrap().into_iter().zip(&values) {
            assert!((a.get() - b).abs() <= limit, "{n}: {} and {b}", a.get());
        }
        only.read(&s);
    }
}

fn least<T: Num>() {
    let s = stream();
    let mut blas = Blas::new(&s).unwrap();
    for (rows, cols) in [(1, 1), (5, 2), (64, 64), (200, 30), (400, 150)] {
        let what = format!("{rows}x{cols}");
        let a = Mat::random::<T>(rows, cols, 1);
        let b = Mat::random::<T>(rows, 3, 2);
        let (mut ga, mut gb) = (Gpu::<T>::new(&s, &a), Gpu::<T>::new(&s, &b));
        least_squares(&mut blas, ga.view(), gb.view()).unwrap();
        ga.read(&s);
        let all = gb.read(&s);
        let part = |from: usize, to: usize| Mat {
            rows: to - from,
            cols: 3,
            x: all
                .x
                .chunks(rows)
                .flat_map(|c| c[from..to].to_vec())
                .collect(),
        };
        let x = part(0, cols);
        // What is left is at right angles to every column.
        let left = b.minus(&a.times(&x));
        let scale = rows as f64 * (b.largest() + cols as f64 * x.largest());
        let error = a.t().times(&left).largest();
        assert!(error <= 20.0 * T::EPS * scale, "{what}: off by {error}");
        let squares = |m: &Mat, c: usize| -> f64 {
            m.x.chunks(m.rows)
                .nth(c)
                .unwrap()
                .iter()
                .map(|x| x * x)
                .sum()
        };
        for c in (0..3).filter(|_| rows > cols) {
            let (e, got) = (squares(&left, c), squares(&part(cols, rows), c));
            assert!(
                (e - got).abs() <= 200.0 * T::EPS * scale,
                "{what}: {got}, not {e}"
            );
        }
    }
}

macro_rules! each_type {
    ($($name:ident: $f:ident;)*) => {$(
        mod $name {
            #[test]
            fn in_f32() {
                super::$f::<f32>();
            }
            #[test]
            fn in_f64() {
                super::$f::<f64>();
            }
        }
    )*};
}
each_type! {
    lu_solves: lu;
    cholesky_solves: cholesky;
    eigenvectors_fit: eigen;
    least_squares_fit: least;
}

#[test]
fn problems_are_errors() {
    let s = stream();
    let mut blas = Blas::new(&s).unwrap();
    let buffer = |x: &[f64]| Buffer::from_slice(&s, x).unwrap();
    fn view(b: &mut Buffer<f64>, rows: usize, cols: usize) -> MatMut<'_, f64> {
        MatMut::new(b, rows, cols).unwrap()
    }

    // The second column is twice the first.
    let mut a = buffer(&[1.0, 2.0, 2.0, 4.0]);
    let r = Lu::new(&mut blas, view(&mut a, 2, 2)).map(drop);
    assert_eq!(r, Err(Error::Singular { column: 1 }));
    let mut a = buffer(&[1.0, 2.0, 0.0, 0.0]);
    let mut b = buffer(&[1.0, 2.0]);
    let r = least_squares(&mut blas, view(&mut a, 2, 2), view(&mut b, 2, 1));
    assert_eq!(r, Err(Error::Singular { column: 1 }));
    // Eigenvalues 3 and -1.
    let mut a = buffer(&[1.0, 2.0, 2.0, 1.0]);
    let r = Cholesky::new(&mut blas, view(&mut a, 2, 2)).map(drop);
    assert_eq!(r, Err(Error::NotPositiveDefinite { size: 2 }));

    let invalid = |r: hpc::Result<()>, part: &str| match r {
        Err(Error::InvalidSystem(why)) => assert!(why.contains(part), "{why}"),
        r => panic!("expected an error about {part:?}, got {r:?}"),
    };
    let mut wide = buffer(&[1.0; 6]);
    invalid(Lu::new(&mut blas, view(&mut wide, 2, 3)).map(drop), "2x3");
    invalid(
        Cholesky::new(&mut blas, view(&mut wide, 3, 2)).map(drop),
        "3x2",
    );
    invalid(
        eigenvalues(&mut blas, view(&mut wide, 2, 3)).map(drop),
        "2x3",
    );
    let r = least_squares(&mut blas, view(&mut wide, 2, 3), view(&mut b, 2, 1));
    invalid(r, "2x3");
    let r = least_squares(&mut blas, view(&mut wide, 3, 2), view(&mut b, 2, 1));
    invalid(r, "2x1");
    let mut a = buffer(&[2.0, 0.0, 0.0, 4.0]);
    let lu = Lu::new(&mut blas, view(&mut a, 2, 2)).unwrap();
    invalid(lu.solve(&mut blas, view(&mut wide, 3, 2)), "2 rows, not 3");
    // Nothing to do.
    let mut b = buffer(&[1.0, 2.0]); // the errors above have overwritten it
    lu.solve(&mut blas, view(&mut wide, 2, 0)).unwrap();
    lu.solve(&mut blas, view(&mut b, 2, 1)).unwrap();
    assert_eq!(s.read(&b).unwrap(), [0.5, 0.5]);
    let mut none = buffer(&[]);
    let empty = Lu::new(&mut blas, view(&mut none, 0, 0)).unwrap();
    empty.solve(&mut blas, view(&mut wide, 0, 2)).unwrap();
    assert_eq!(s.read(&wide).unwrap(), [1.0; 6]);
    let mut none = buffer(&[]);
    assert_eq!(
        eigenvectors(&mut blas, view(&mut none, 0, 0))
            .unwrap()
            .len(),
        0
    );
}

/// Solving right after a product that is still running, without waiting in between.
#[test]
fn works_with_products() {
    let s = stream();
    let mut blas = Blas::new(&s).unwrap();
    let n = 300;
    let (m, x) = (Mat::random::<f64>(n, n, 1), Mat::random::<f64>(n, 2, 2));
    let (gm, gx) = (
        Buffer::from_slice(&s, &m.x).unwrap(),
        Buffer::from_slice(&s, &x.x).unwrap(),
    );
    let mut b = Buffer::zeroed(&s, 2 * n).unwrap();
    let mut a = Buffer::from_slice(&s, &m.x).unwrap();
    let lu = Lu::new(&mut blas, MatMut::new(&mut a, n, n).unwrap()).unwrap();
    let (vm, vx) = (
        MatRef::new(&gm, n, n).unwrap(),
        MatRef::new(&gx, n, 2).unwrap(),
    );
    blas.gemm(1.0, vm, vx, 0.0, MatMut::new(&mut b, n, 2).unwrap())
        .unwrap();
    lu.solve(&mut blas, MatMut::new(&mut b, n, 2).unwrap())
        .unwrap();
    for (got, e) in s.read(&b).unwrap().iter().zip(&x.x) {
        assert!((got - e).abs() < 1e-9, "{got}, not {e}");
    }
}

/// Matrices with gaps between their columns, and between each other.
struct GpuBatch<T> {
    buffer: Buffer<T>,
    rows: usize,
    cols: usize,
    count: usize,
}

impl<T: Num> GpuBatch<T> {
    fn stride(&self) -> usize {
        (self.rows + EXTRA) * self.cols + 2
    }
    fn new(s: &Stream, all: &[Mat]) -> Self {
        let (rows, cols) = (all[0].rows, all[0].cols);
        let mut batch = GpuBatch {
            buffer: Buffer::zeroed(s, 0).unwrap(),
            rows,
            cols,
            count: all.len(),
        };
        let stride = batch.stride();
        let mut to = vec![T::new(OUTSIDE); OFFSET + stride * all.len()];
        for (i, m) in all.iter().enumerate() {
            for (j, &x) in m.x.iter().enumerate() {
                to[OFFSET + i * stride + j % rows + j / rows * (rows + EXTRA)] = T::new(x);
            }
        }
        batch.buffer = Buffer::from_slice(s, &to).unwrap();
        batch
    }
    fn view(&mut self) -> BatchMut<'_, T> {
        let (rows, cols, count, stride) = (self.rows, self.cols, self.count, self.stride());
        let b = &mut self.buffer;
        BatchMut::with_layout(b, OFFSET, rows, cols, rows + EXTRA, stride, count).unwrap()
    }
    #[track_caller]
    fn read(&self, s: &Stream) -> Vec<Mat> {
        let (rows, cols, ld) = (self.rows, self.cols, self.rows + EXTRA);
        let mut all = vec![
            Mat {
                rows,
                cols,
                x: Vec::new()
            };
            self.count
        ];
        for (i, v) in s.read(&self.buffer).unwrap().into_iter().enumerate() {
            let at = i.wrapping_sub(OFFSET);
            let in_one = at % self.stride();
            if i >= OFFSET && in_one % ld < rows && in_one / ld < cols {
                all[at / self.stride()].x.push(v.get());
            } else {
                assert_eq!(v, T::new(OUTSIDE), "wrote outside, at {i}");
            }
        }
        all
    }
}

/// The number of matrices for each size.
const BATCHES: [(usize, usize); 7] = [
    (1, 5),
    (2, 300),
    (3, 1),
    (8, 100),
    (33, 50),
    (100, 9),
    (200, 4),
];

fn lu_batch<T: Num>() {
    let s = stream();
    let mut blas = Blas::new(&s).unwrap();
    for (n, count) in BATCHES {
        let mut a: Vec<Mat> = (0..count)
            .map(|i| Mat::random::<T>(n, n, 10 + i as u32))
            .collect();
        // Some with a column of zeros, which must not affect the others.
        let singular: Vec<usize> = (0..count).filter(|i| i % 7 == 3).collect();
        for &i in &singular {
            a[i].x[..n].fill(0.0);
        }
        let mut ga = GpuBatch::<T>::new(&s, &a);
        let lu = LuBatch::new(&mut blas, ga.view()).unwrap();
        assert_eq!(lu.failed(), singular);
        for columns in [1, 3] {
            let b: Vec<Mat> = (0..count)
                .map(|i| Mat::random::<T>(n, columns, 500 + i as u32))
                .collect();
            for transposed in [false, true] {
                let mut x = GpuBatch::<T>::new(&s, &b);
                if transposed {
                    lu.solve_transposed(&mut blas, x.view()).unwrap();
                } else {
                    lu.solve(&mut blas, x.view()).unwrap();
                }
                for (i, x) in x.read(&s).iter().enumerate() {
                    if !singular.contains(&i) {
                        let a = if transposed { a[i].t() } else { a[i].clone() };
                        solves::<T>(&format!("lu batch {n} [{i}] {transposed}"), &a, x, &b[i]);
                    }
                }
            }
        }
        ga.read(&s);
    }
}

fn cholesky_batch<T: Num>() {
    let s = stream();
    let mut blas = Blas::new(&s).unwrap();
    for (n, count) in BATCHES {
        let wrong: Vec<usize> = (0..count).filter(|i| i % 7 == 3).collect();
        let a: Vec<Mat> = (0..count)
            .map(|i| {
                let m = Mat::random::<T>(n, n, 10 + i as u32);
                let last = if wrong.contains(&i) {
                    -1e3 * n as f64
                } else {
                    1.0
                };
                m.times(&m.t()).map(|r, c, x| {
                    let more = if r != c {
                        0.0
                    } else if r == n - 1 {
                        last
                    } else {
                        1.0
                    };
                    T::new(x + more).get()
                })
            })
            .collect();
        let lower: Vec<Mat> = a
            .iter()
            .map(|a| a.clone().map(|r, c, x| if r < c { 55.0 } else { x }))
            .collect();
        let mut ga = GpuBatch::<T>::new(&s, &lower);
        let cholesky = CholeskyBatch::new(&mut blas, ga.view()).unwrap();
        assert_eq!(cholesky.failed(), wrong);
        for columns in [1, 3] {
            let b: Vec<Mat> = (0..count)
                .map(|i| Mat::random::<T>(n, columns, 500 + i as u32))
                .collect();
            let mut x = GpuBatch::<T>::new(&s, &b);
            cholesky.solve(&mut blas, x.view()).unwrap();
            for (i, x) in x
                .read(&s)
                .iter()
                .enumerate()
                .filter(|(i, _)| !wrong.contains(i))
            {
                solves::<T>(&format!("cholesky batch {n} [{i}]"), &a[i], x, &b[i]);
            }
        }
        for m in ga.read(&s) {
            m.map(|r, c, x| {
                assert!(r >= c || x == 55.0);
                x
            });
        }
    }
}

#[test]
fn batches_f32() {
    lu_batch::<f32>();
    cholesky_batch::<f32>();
}

#[test]
fn batches_f64() {
    lu_batch::<f64>();
    cholesky_batch::<f64>();
}

#[test]
fn wrong_batches_are_errors() {
    let s = stream();
    let mut blas = Blas::new(&s).unwrap();
    let mut a = Buffer::<f64>::from_slice(&s, &[2.0; 12]).unwrap();
    let mut b = Buffer::<f64>::zeroed(&s, 12).unwrap();
    fn invalid<R>(r: hpc::Result<R>) {
        assert!(matches!(r, Err(Error::InvalidSystem(_))));
    }
    invalid(LuBatch::new(
        &mut blas,
        BatchMut::new(&mut a, 2, 3, 2).unwrap(),
    ));
    invalid(CholeskyBatch::new(
        &mut blas,
        BatchMut::new(&mut a, 2, 3, 2).unwrap(),
    ));
    let lu = LuBatch::new(&mut blas, BatchMut::new(&mut a, 1, 1, 12).unwrap()).unwrap();
    invalid(lu.solve(&mut blas, BatchMut::new(&mut b, 1, 1, 11).unwrap()));
    invalid(lu.solve(&mut blas, BatchMut::new(&mut b, 2, 1, 6).unwrap()));
    // Nothing to do.
    for (n, count) in [(0, 3), (3, 0)] {
        let lu = LuBatch::new(&mut blas, BatchMut::new(&mut a, n, n, count).unwrap()).unwrap();
        lu.solve(&mut blas, BatchMut::new(&mut b, n, 1, count).unwrap())
            .unwrap();
        assert!(lu.failed().is_empty());
        let c = CholeskyBatch::new(&mut blas, BatchMut::new(&mut a, n, n, count).unwrap());
        c.unwrap()
            .solve(&mut blas, BatchMut::new(&mut b, n, 1, count).unwrap())
            .unwrap();
    }
}
