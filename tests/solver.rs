//! Checks results by what defines them, computed on the CPU in `f64`. Needs a discrete
//! AMD GPU. Run with `cargo test --features rocsolver`.
#![cfg(feature = "rocsolver")]

use hpc::{
    Buffer, Device, Error, Stream,
    blas::{BatchMut, Blas, MatMut, MatRef},
    solver::{
        Cholesky, CholeskyBatch, Lu, LuBatch, Real, Svd, eigenvalues, eigenvectors, least_squares,
        singular_values,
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

/// Checks all that defines the decomposition of `a`, and returns the values.
#[track_caller]
fn check_svd<T: Num>(s: &Stream, blas: &mut Blas, what: &str, a: &Mat) -> Vec<f64> {
    let a = &a.clone().map(|_, _, x| T::new(x).get());
    let mut ga = Gpu::<T>::new(s, a);
    let (m, n, k) = (a.rows, a.cols, a.rows.min(a.cols));
    let _ = ga.view();
    let view = MatRef::with_layout(&ga.buffer, OFFSET, m, n, m + EXTRA).unwrap();
    let svd = Svd::new(blas, view).unwrap();
    let get = |b: &Buffer<T>, rows| Mat {
        rows,
        cols: k,
        x: s.read(b).unwrap().into_iter().map(T::get).collect(),
    };
    let (u, v) = (get(&svd.u, m), get(&svd.v, n));
    let values: Vec<f64> = svd.values.iter().map(|x| x.get()).collect();
    assert_eq!(values.len(), k);
    assert!(
        values.iter().all(|&x| x >= 0.0) && values.is_sorted_by(|a, b| a >= b),
        "{what}"
    );
    let limit = 20.0 * T::EPS * (k as f64).sqrt();
    for (name, q) in [("u", &u), ("v", &v)] {
        let error = q
            .t()
            .times(q)
            .map(|r, c, x| if r == c { x - 1.0 } else { x })
            .largest();
        assert!(error <= limit, "{what}: {name} is not orthogonal: {error}");
    }
    let error = u
        .map(|_, c, x| x * values[c])
        .times(&v.t())
        .minus(a)
        .largest();
    assert!(
        error <= limit * values[0],
        "{what}: off by {error}, of {}",
        values[0]
    );
    // Only the values, and of the transpose.
    let only = singular_values(blas, view.t()).unwrap();
    for (x, y) in only.iter().zip(&values) {
        assert!(
            (x.get() - y).abs() <= limit * values[0],
            "{what}: {x:?} {y}"
        );
    }
    let after = ga.read(s);
    assert!(after.minus(a).largest() == 0.0, "changed `a`");
    values
}

/// A matrix with these singular values.
fn with_values<T: Num>(rows: usize, cols: usize, values: &[f64]) -> Mat {
    let reflect = |mut m: Mat, seed| {
        let v = Mat::random::<f64>(m.rows, 1, seed).x;
        let l: f64 = v.iter().map(|x| x * x).sum();
        for column in m.x.chunks_mut(m.rows) {
            let by = 2.0 / l * column.iter().zip(&v).map(|(a, b)| a * b).sum::<f64>();
            column.iter_mut().zip(&v).for_each(|(a, b)| *a -= by * b);
        }
        m
    };
    let zero = Mat {
        rows,
        cols,
        x: vec![0.0; rows * cols],
    };
    let d = zero.map(|r, c, _| if r == c { values[r] } else { 0.0 });
    let m = reflect(reflect(d, 3).t(), 4).t();
    m.map(|_, _, x| T::new(x).get())
}

fn svd<T: Num>() {
    let s = stream();
    let mut blas = Blas::new(&s).unwrap();
    for (m, n) in [
        (1, 1),
        (2, 2),
        (7, 7),
        (150, 150),
        (333, 333),
        (5, 1),
        (1, 6),
        (90, 40),
        (31, 200),
        (300, 299),
    ] {
        check_svd::<T>(
            &s,
            &mut blas,
            &format!("random {m}x{n}"),
            &Mat::random::<T>(m, n, 5),
        );
        // From 1 to below the rounding errors, and many equal ones.
        let k = m.min(n);
        let falling = |i| T::EPS.powf(1.2 * i as f64 / k as f64);
        let steps = |i| if i < k / 2 { 3.0 } else { 1e-3 };
        for (name, all) in [
            ("falling", (0..k).map(falling).collect::<Vec<_>>()),
            ("steps", (0..k).map(steps).collect()),
        ] {
            let got = check_svd::<T>(
                &s,
                &mut blas,
                &format!("{name} {m}x{n}"),
                &with_values::<T>(m, n, &all),
            );
            for (x, y) in got.iter().zip(&all) {
                assert!(
                    (x - y).abs() <= 40.0 * T::EPS * all[0] * (k as f64).sqrt(),
                    "{name} {m}x{n}: {x}, not {y}"
                );
            }
        }
    }
}

fn svd_without_full_rank<T: Num>() {
    let s = stream();
    let mut blas = Blas::new(&s).unwrap();
    for (m, n) in [(1, 1), (6, 6), (60, 60), (80, 30), (30, 80), (200, 200)] {
        let zero = Mat {
            rows: m,
            cols: n,
            x: vec![0.0; m * n],
        };
        let values = check_svd::<T>(&s, &mut blas, "zeros", &zero);
        assert!(values.iter().all(|&x| x == 0.0));
        let one = zero
            .clone()
            .map(|r, c, _| if (r, c) == (m - 1, 0) { -2.0 } else { 0.0 });
        check_svd::<T>(&s, &mut blas, "one element", &one);
        check_svd::<T>(&s, &mut blas, "all equal", &zero.clone().map(|_, _, _| 3.0));
        // Ones next to the diagonal: singular, although every step looks harmless.
        let shift = zero
            .clone()
            .map(|r, c, _| if c == r + 1 { 1.0 } else { 0.0 });
        check_svd::<T>(&s, &mut blas, "shift", &shift);
        // Falls far below the rounding errors, without any that would hide it.
        let tiny = zero.clone().map(|r, c, _| {
            if r == c {
                0.1f64.powi(r as i32 % 30)
            } else {
                0.0
            }
        });
        check_svd::<T>(&s, &mut blas, "diagonal", &tiny);
        let half = Mat::random::<T>(m, n, 8).map(|_, c, x| if c % 2 == 0 { x } else { 0.0 });
        check_svd::<T>(&s, &mut blas, "empty columns", &half);
    }
}

fn svd_of_extremes<T: Num>(by: f64) {
    let s = stream();
    let mut blas = Blas::new(&s).unwrap();
    let a = Mat::random::<T>(40, 25, 5);
    let normal = check_svd::<T>(&s, &mut blas, "normal", &a);
    for by in [by, 1.0 / by] {
        let a = a.clone().map(|_, _, x| x * by);
        let got = check_svd::<T>(&s, &mut blas, "extreme", &a);
        for (x, y) in got.iter().zip(&normal) {
            assert!(
                (x / by - y).abs() <= 1e3 * T::EPS * normal[0],
                "{by}: {x} {y}"
            );
        }
    }
    for bad in [f64::NAN, f64::INFINITY] {
        for (m, n) in [(9, 9), (9, 5), (5, 9)] {
            let a = Mat::random::<T>(m, n, 5).map(|r, c, x| if (r, c) == (3, 2) { bad } else { x });
            let mut ga = Gpu::<T>::new(&s, &a);
            let _ = ga.view();
            let view = MatRef::with_layout(&ga.buffer, OFFSET, m, n, m + EXTRA).unwrap();
            assert!(matches!(
                Svd::new(&mut blas, view),
                Err(Error::NoConvergence)
            ));
        }
    }
}

fn svd_solves<T: Num>() {
    let s = stream();
    let mut blas = Blas::new(&s).unwrap();
    for (m, n, rank) in [
        (50, 20, 20),
        (50, 20, 7),
        (20, 50, 20),
        (20, 50, 3),
        (30, 30, 29),
        (8, 8, 0),
    ] {
        let values: Vec<f64> = (0..m.min(n))
            .map(|i| if i < rank { 2.0 - i as f64 / 40.0 } else { 0.0 })
            .collect();
        let a = with_values::<T>(m, n, &values);
        let mut ga = Gpu::<T>::new(&s, &a);
        let _ = ga.view();
        let view = MatRef::with_layout(&ga.buffer, OFFSET, m, n, m + EXTRA).unwrap();
        let svd = Svd::new(&mut blas, view).unwrap();
        assert_eq!(svd.rank(1e-4), rank);
        let b = Mat::random::<T>(m, 3, 6);
        let gb = Gpu::<T>::new(&s, &b);
        let mut x = Gpu::<T>::new(&s, &Mat::random::<T>(n, 3, 7));
        let gb = MatRef::with_layout(&gb.buffer, OFFSET, m, 3, m + EXTRA).unwrap();
        svd.solve(&mut blas, 1e-4, gb, x.view()).unwrap();
        let x = x.read(&s);
        // What is left is at right angles to all columns of `a`.
        let left = a.t().times(&a.times(&x).minus(&b)).largest();
        assert!(left <= 1e3 * T::EPS, "{m}x{n} {rank}: {left}");
        // The shortest solution has no part that `a` maps to 0.
        let v = Mat {
            rows: n,
            cols: m.min(n),
            x: s.read(&svd.v).unwrap().into_iter().map(T::get).collect(),
        };
        let inside = v.clone().map(|_, c, x| if c < rank { x } else { 0.0 });
        let error = inside.times(&v.t().times(&x)).minus(&x).largest();
        assert!(error <= 1e3 * T::EPS, "{m}x{n} {rank}: {error}");
    }
}

#[test]
fn svd_f32() {
    svd::<f32>();
}

#[test]
fn svd_f64() {
    svd::<f64>();
}

#[test]
fn svd_of_hard_cases() {
    svd_without_full_rank::<f32>();
    svd_without_full_rank::<f64>();
    for by in [1e10, 1e18, 1e20, 1e36] {
        svd_of_extremes::<f32>(by);
    }
    svd_of_extremes::<f64>(1e300);
}

#[test]
fn svd_solves_anything() {
    svd_solves::<f32>();
    svd_solves::<f64>();
    let s = stream();
    let mut blas = Blas::new(&s).unwrap();
    let a = Buffer::<f64>::zeroed(&s, 12).unwrap();
    let mut x = Buffer::<f64>::from_slice(&s, &[5.0; 4]).unwrap();
    // Wrong sizes, and nothing to do.
    let svd = Svd::new(&mut blas, MatRef::new(&a, 4, 3).unwrap()).unwrap();
    for (rows, cols, count) in [(3, 3, 1), (4, 4, 1)] {
        let b = MatRef::new(&a, rows, 1).unwrap();
        let x = MatMut::new(&mut x, cols, count).unwrap();
        assert!(matches!(
            svd.solve(&mut blas, 0.0, b, x),
            Err(Error::InvalidSystem(_))
        ));
    }
    for (rows, cols) in [(0, 4), (4, 0), (0, 0)] {
        let svd = Svd::new(&mut blas, MatRef::new(&a, rows, cols).unwrap()).unwrap();
        assert!(svd.values.is_empty() && svd.rank(0.0) == 0);
        let (b, x) = (
            MatRef::new(&a, rows, 1).unwrap(),
            MatMut::new(&mut x, cols, 1).unwrap(),
        );
        svd.solve(&mut blas, 0.0, b, x).unwrap();
    }
    assert_eq!(s.read(&x).unwrap(), [0.0; 4]);
}

/// Leftovers of these fall far below the rounding errors, where rocSOLVER alone stops
/// being orthogonal, and gives wrong values in `f32`.
fn eigen_of_hard_cases<T: Num>() {
    let s = stream();
    let mut blas = Blas::new(&s).unwrap();
    for n in [1, 6, 40, 60, 200] {
        let r = Mat::random::<T>(n, n, 9);
        let link = |i: usize, j: usize, by: f64| if (i == 0) != (j == 0) { by } else { 1.0 };
        type Case<'a> = (&'a str, Box<dyn Fn(usize, usize) -> f64 + 'a>);
        let cases: [Case; 7] = [
            ("zeros", Box::new(|_, _| 0.0)),
            ("equal", Box::new(|_, _| 3.0)),
            ("small", Box::new(|_, _| 1e-25)),
            (
                "diagonal",
                Box::new(|i, j| if i == j { i as f64 } else { 0.0 }),
            ),
            (
                "falling",
                Box::new(|i, j| r.at(i, j) * 0.7f64.powi((i + j) as i32)),
            ),
            (
                "link 1e-21",
                Box::new(|i, j| r.at(i, j) * link(i, j, 1e-21)),
            ),
            (
                "link 1e-22",
                Box::new(|i, j| r.at(i, j) * link(i, j, 1e-22)),
            ),
        ];
        for (name, f) in cases {
            let zero = Mat {
                rows: n,
                cols: n,
                x: vec![0.0; n * n],
            };
            let a = zero.map(|i, j, _| T::new(f(i.max(j), i.min(j))).get());
            let mut v = Gpu::<T>::new(&s, &a);
            let values = eigenvectors(&mut blas, v.view()).unwrap();
            let read = |b| -> Vec<f64> { s.read(b).unwrap().into_iter().map(T::get).collect() };
            let (values, v) = (read(&values), v.read(&s));
            let limit = 20.0 * <T as Num>::EPS * (n as f64).sqrt();
            let error = v
                .t()
                .times(&v)
                .map(|r, c, x| if r == c { x - 1.0 } else { x })
                .largest();
            assert!(error <= limit, "{name} {n}: not orthogonal: {error}");
            let size = values.iter().fold(0.0, |m: f64, x| m.max(x.abs()));
            let back = v.clone().map(|_, c, x| x * values[c]).times(&v.t());
            assert!(
                back.minus(&a).largest() <= limit * size,
                "{name} {n}: wrong"
            );
            let mut only = Gpu::<T>::new(&s, &a);
            let only = read(&eigenvalues(&mut blas, only.view()).unwrap());
            for (x, y) in only.iter().zip(&values) {
                assert!((x - y).abs() <= limit * size, "{name} {n}: {x} {y}");
            }
        }
    }
}

#[test]
fn eigenvectors_of_hard_cases() {
    eigen_of_hard_cases::<f32>();
    eigen_of_hard_cases::<f64>();
}

/// The same for the first step of tall matrices.
#[test]
fn svd_of_falling_columns() {
    let s = stream();
    let mut blas = Blas::new(&s).unwrap();
    let a = Mat::random::<f32>(700, 150, 9).map(|r, c, x| x * 0.7f64.powi((r + c) as i32));
    check_svd::<f32>(&s, &mut blas, "falling", &a);
    check_svd::<f64>(&s, &mut blas, "falling", &a);
}

/// Every column has to be at a right angle to what is left, however small it is.
fn least_squares_of_sizes<T: Num>(sizes: &[f64]) {
    let s = stream();
    let mut blas = Blas::new(&s).unwrap();
    for (m, n) in [(30, 30), (60, 20), (300, 100)] {
        let base = Mat::random::<T>(m, n, 5);
        let mixed = |c: usize| sizes[c * 7 % sizes.len()];
        let mut cases = vec![base.clone().map(|_, c, x| x * mixed(c))];
        cases.extend(sizes.iter().map(|by| base.clone().map(|_, _, x| x * by)));
        for (i, a) in cases.into_iter().enumerate() {
            let a = a.map(|_, _, x| T::new(x).get());
            let b = Mat::random::<T>(m, 2, 6);
            let (mut ga, mut x) = (Gpu::<T>::new(&s, &a), Gpu::<T>::new(&s, &b));
            least_squares(&mut blas, ga.view(), x.view()).unwrap();
            let x = x.read(&s);
            // With columns of about the same size, so that no error hides behind others.
            let length = |c: usize| a.x[c * m..][..m].iter().fold(0.0, |l: f64, x| l.hypot(*x));
            let even = a.clone().map(|_, c, v| v / length(c));
            let y = Mat {
                rows: n,
                cols: 2,
                x: vec![0.0; n * 2],
            };
            let y = y.map(|r, c, _| x.at(r, c) * length(r));
            let left = even.t().times(&even.times(&y).minus(&b)).largest();
            let limit = 20.0 * <T as Num>::EPS * m as f64 * (1.0 + y.largest());
            assert!(left <= limit, "{m}x{n} case {i}: {left}, more than {limit}");
        }
    }
}

#[test]
fn least_squares_of_any_size() {
    least_squares_of_sizes::<f32>(&[1.0, 1e-18, 1e-21, 1e-24, 1e-30, 1e19, 1e25]);
    least_squares_of_sizes::<f64>(&[1.0, 1e-150, 1e-160, 1e-200, 1e155, 1e200]);
}

/// Eigenvalues grow with the matrix, also where squares underflow or overflow.
fn eigen_of_sizes<T: Num>(sizes: &[f64]) {
    let s = stream();
    let mut blas = Blas::new(&s).unwrap();
    let r = Mat::random::<T>(70, 70, 9);
    let mut solve = |by: f64| {
        let a = r.clone().map(|i, j, _| r.at(i.max(j), i.min(j)) * by);
        let mut v = Gpu::<T>::new(&s, &a);
        let values = s.read(&eigenvectors(&mut blas, v.view()).unwrap()).unwrap();
        let v = v.read(&s);
        let error = v
            .t()
            .times(&v)
            .map(|r, c, x| if r == c { x - 1.0 } else { x })
            .largest();
        assert!(
            error <= 200.0 * <T as Num>::EPS,
            "{by}: not orthogonal: {error}"
        );
        values.into_iter().map(|x| x.get() / by).collect::<Vec<_>>()
    };
    let right = solve(1.0);
    for &by in sizes {
        for (x, y) in solve(by).iter().zip(&right) {
            assert!((x - y).abs() <= 1e3 * <T as Num>::EPS, "{by}: {x}, not {y}");
        }
    }
}

#[test]
fn eigenvalues_of_any_size() {
    eigen_of_sizes::<f32>(&[1e-30, 1e-21, 1e-18, 1e18, 1e25, 1e35]);
    eigen_of_sizes::<f64>(&[1e-280, 1e-200, 1e-155, 1e155, 1e200, 1e280]);
}

#[test]
fn least_squares_notices_dependent_columns() {
    fn check<T: Num>() {
        let s = stream();
        let mut blas = Blas::new(&s).unwrap();
        for (m, n) in [(3, 2), (40, 40), (60, 20), (500, 120)] {
            let r = Mat::random::<T>(m, n, 5);
            let twice = n / 2;
            let cases = [
                (1, r.clone().map(|_, _, _| 3.0)),
                (
                    1,
                    r.clone().map(|i, j, _| r.at(i, 0) * (1.0 + j as f64 / 7.0)),
                ),
                (
                    twice,
                    r.clone()
                        .map(|i, j, x| if j == twice { r.at(i, 0) / 3.0 } else { x }),
                ),
            ];
            for (i, (column, a)) in cases.into_iter().enumerate() {
                let mut ga = Gpu::<T>::new(&s, &a);
                let mut b = Gpu::<T>::new(&s, &Mat::random::<T>(m, 1, 6));
                let got = least_squares(&mut blas, ga.view(), b.view());
                assert_eq!(got, Err(Error::Singular { column }), "{m}x{n} case {i}");
            }
        }
    }
    check::<f32>();
    check::<f64>();
}

fn conditions<T: Num>() {
    let s = stream();
    let mut blas = Blas::new(&s).unwrap();
    for n in [1, 2, 7, 64, 150, 333] {
        for lost in [0.0, 1.0, 3.0, 5.0, 8.0, 12.0] {
            let right = 10f64.powf(if n == 1 { 0.0 } else { lost });
            if right * <T as Num>::EPS > 0.02 {
                continue;
            }
            for (name, size) in [
                ("one small", 1.0),
                ("falling", 1.0),
                ("tiny", 1e-20),
                ("huge", 1e20),
            ] {
                let value = |i: usize| match name {
                    "one small" if i + 1 < n => 1.0,
                    "one small" => 1.0 / right,
                    _ => right.powf(-(i as f64) / (n.max(2) - 1) as f64),
                };
                let values: Vec<f64> = (0..n).map(|i| value(i) * size).collect();
                let a = with_values::<T>(n, n, &values);
                let check = |what: &str, got: f64| {
                    let part = got / right;
                    assert!(
                        (0.4..=1.1).contains(&part),
                        "{what} {name} {n}: {got:e}, not {right:e}"
                    );
                };
                let mut ga = Gpu::<T>::new(&s, &a);
                let lu = Lu::new(&mut blas, ga.view()).unwrap();
                check("lu", lu.condition(&mut blas).unwrap());
                // q * values * qᵀ, for the `q` of a reflection.
                let v = Mat::random::<f64>(n, 1, 3).x;
                let l: f64 = v.iter().map(|x| x * x).sum();
                let zero = Mat {
                    rows: n,
                    cols: n,
                    x: vec![0.0; n * n],
                };
                let q =
                    zero.map(|r, c, _| (if r == c { 1.0 } else { 0.0 }) - 2.0 * v[r] * v[c] / l);
                let a = q.clone().map(|_, c, x| x * values[c]).times(&q.t());
                let mut ga = Gpu::<T>::new(&s, &a);
                let cholesky = Cholesky::new(&mut blas, ga.view()).unwrap();
                check("cholesky", cholesky.condition(&mut blas).unwrap());
            }
        }
    }
}

#[test]
fn condition_numbers() {
    conditions::<f32>();
    conditions::<f64>();
    // Its last row is the sum of the others, which rounding errors hide.
    let s = stream();
    let mut blas = Blas::new(&s).unwrap();
    let r = Mat::random::<f64>(50, 50, 5);
    let sum = |c: usize| (0..49).map(|r_| r.at(r_, c)).sum::<f64>();
    let a = r.clone().map(|i, c, x| if i == 49 { sum(c) } else { x });
    let mut ga = Gpu::<f64>::new(&s, &a);
    let lu = Lu::new(&mut blas, ga.view()).unwrap();
    assert!(lu.condition(&mut blas).unwrap() > 1e14);
    let mut empty = Buffer::<f64>::zeroed(&s, 0).unwrap();
    let lu = Lu::new(&mut blas, MatMut::new(&mut empty, 0, 0).unwrap()).unwrap();
    assert_eq!(lu.condition(&mut blas).unwrap(), 1.0);
}

/// The sizes at which the factorization is put together from blocks.
#[test]
fn cholesky_finds_where_it_fails() {
    let s = stream();
    let mut blas = Blas::new(&s).unwrap();
    for (n, bad) in [
        (64, 63),
        (65, 64),
        (200, 0),
        (200, 100),
        (200, 199),
        (333, 130),
    ] {
        let diagonal = |i: usize, bad: usize| match i % (n + 1) {
            0 if i / n == bad => -1.0,
            0 => 2.0,
            _ => 0.0,
        };
        let one: Vec<f64> = (0..n * n).map(|i| diagonal(i, bad)).collect();
        let mut a = Buffer::from_slice(&s, &one).unwrap();
        let r = Cholesky::new(&mut blas, MatMut::new(&mut a, n, n).unwrap()).map(drop);
        assert_eq!(r, Err(Error::NotPositiveDefinite { size: bad + 1 }), "{n}");

        // Only the second of three.
        let all = (0..3).flat_map(|m| (0..n * n).map(move |i| (m, i)));
        let all = all.map(|(m, i)| diagonal(i, if m == 1 { bad } else { n }));
        let mut a = Buffer::from_slice(&s, &all.collect::<Vec<f64>>()).unwrap();
        let a = BatchMut::new(&mut a, n, n, 3).unwrap();
        assert_eq!(CholeskyBatch::new(&mut blas, a).unwrap().failed(), [1]);
    }
}

/// rocSOLVER's own factorization of large matrices goes wrong when several streams use the
/// GPU, in up to 6 % of calls.
#[test]
fn cholesky_is_right_on_a_busy_gpu() {
    let work = |seed: u32| {
        let s = stream();
        let mut blas = Blas::new(&s).unwrap();
        for (n, count, runs) in [(600, 1, 60), (200, 20, 40)] {
            let m = Mat::random::<f64>(n, n, seed);
            // Symmetric, with a strong diagonal.
            let t = m.t();
            let sum = m.x.iter().zip(&t.x).map(|(a, b)| a + b);
            let one = Mat {
                x: sum.collect(),
                ..m
            };
            let one = one.map(|r, c, x| if r == c { 3.0 * n as f64 } else { x });
            let all = one.x.repeat(count);
            let mut first = None;
            for run in 0..runs {
                let mut a = Buffer::from_slice(&s, &all).unwrap();
                if count == 1 {
                    Cholesky::new(&mut blas, MatMut::new(&mut a, n, n).unwrap()).unwrap();
                } else {
                    let a = BatchMut::new(&mut a, n, n, count).unwrap();
                    let batch = CholeskyBatch::new(&mut blas, a).unwrap();
                    assert!(batch.failed().is_empty(), "{n} x{count} run {run}");
                }
                let got = s.read(&a).unwrap();
                let first = first.get_or_insert_with(|| got.clone());
                assert!(*first == got, "{n} x{count} run {run}: another result");
            }
        }
    };
    std::thread::scope(|threads| {
        for seed in 1..=4 {
            threads.spawn(move || work(seed));
        }
    });
}

/// rocSOLVER's own LU skips some pivots, and then takes matrices like these for singular.
fn lu_finds_every_pivot<T: Num>() {
    let s = stream();
    let mut blas = Blas::new(&s).unwrap();
    for n in [5, 32, 50, 64, 65, 100, 200, 300] {
        let mut all = Vec::new();
        for seed in 0..12 {
            // A triangle with few elements, and its rows in another order.
            let keys = Mat::random::<f64>(n, 1, 100 + seed);
            let mut order: Vec<usize> = (0..n).collect();
            order.sort_by(|&a, &b| keys.at(a, 0).total_cmp(&keys.at(b, 0)));
            let few = Mat::random::<f32>(n, n, 200 + seed);
            let (density, largest) = (0.05 * (seed % 4) as f64, few.largest());
            let a = few.map(|r, c, x| match order[r] {
                row if row == c => 1.0,
                row if row < c && x.abs() > (1.0 - density) * largest => 0.5,
                _ => 0.0,
            });
            all.push(a);
        }
        for (seed, a) in all.iter().enumerate() {
            let mut on_gpu = Gpu::<T>::new(&s, a);
            let lu = Lu::new(&mut blas, on_gpu.view());
            assert!(lu.is_ok(), "{n}, seed {seed}: {:?}", lu.err());
        }
        let mut batch = GpuBatch::<T>::new(&s, &all);
        let lu = LuBatch::new(&mut blas, batch.view()).unwrap();
        assert!(lu.failed().is_empty(), "{n}: {:?} failed", lu.failed());

        // With the best pivots, no factor is larger than 1.
        let full: Vec<Mat> = (0..4).map(|i| Mat::random::<T>(n, n, 300 + i)).collect();
        let mut batch = GpuBatch::<T>::new(&s, &full);
        LuBatch::new(&mut blas, batch.view()).unwrap();
        let mut single = Gpu::<T>::new(&s, &full[0]);
        Lu::new(&mut blas, single.view()).unwrap();
        for f in batch.read(&s).into_iter().chain([single.read(&s)]) {
            let lower = f.map(|r, c, x| if r > c { x } else { 0.0 });
            assert!(lower.largest() < 1.0 + 1e-5, "{n}: {}", lower.largest());
        }
    }
}

#[test]
fn lu_finds_every_pivot_f32() {
    lu_finds_every_pivot::<f32>();
}

#[test]
fn lu_finds_every_pivot_f64() {
    lu_finds_every_pivot::<f64>();
}

/// Large enough for each kind of panel, with sizes far from 1.
fn lu_of_large<T: Num>(by: &[f64]) {
    let s = stream();
    let mut blas = Blas::new(&s).unwrap();
    for (i, (n, count)) in [(257, 3), (513, 3), (700, 2), (1100, 1)]
        .into_iter()
        .enumerate()
    {
        for &by in by {
            let what = format!("{n} x{count}, by {by:e}");
            let seeds = 10 * i as u32..;
            let a: Vec<Mat> = seeds
                .take(count)
                .map(|i| Mat::random::<T>(n, n, i))
                .collect();
            let a: Vec<Mat> = a.into_iter().map(|a| a.map(|_, _, x| x * by)).collect();
            let b: Vec<Mat> = (0..count as u32)
                .map(|i| Mat::random::<T>(n, 2, 50 + i))
                .collect();
            let scaled: Vec<Mat> = b.iter().map(|b| b.clone().map(|_, _, x| x * by)).collect();
            let (mut ga, mut gb) = (GpuBatch::<T>::new(&s, &a), GpuBatch::<T>::new(&s, &scaled));
            let lu = LuBatch::new(&mut blas, ga.view()).unwrap();
            assert!(lu.failed().is_empty(), "{what}");
            lu.solve(&mut blas, gb.view()).unwrap();
            for ((a, x), b) in a.iter().zip(gb.read(&s)).zip(&b) {
                solves::<T>(&what, &a.clone().map(|_, _, x| x / by), &x, b);
            }
            let factors = ga.read(&s);
            // One alone gives the same as in a batch.
            let mut one = Gpu::<T>::new(&s, &a[0]);
            Lu::new(&mut blas, one.view()).unwrap();
            let far = one.read(&s).minus(&factors[0]).largest() / by;
            assert!(far < 1e4 * T::EPS * n as f64, "{what}: {far:e}");
        }
    }
}

#[test]
fn lu_of_large_f32() {
    // Below about 1e-34, what is subtracted along the way is too small for `f32`.
    lu_of_large::<f32>(&[1.0, 1e-30, 1e34]);
}

#[test]
fn lu_of_large_f64() {
    lu_of_large::<f64>(&[1.0, 1e-305, 1e300]);
}

#[test]
fn lu_reports_large_singular_matrices() {
    let s = stream();
    let mut blas = Blas::new(&s).unwrap();
    for (n, column) in [
        (65, 64),
        (300, 0),
        (300, 290),
        (700, 0),
        (700, 31),
        (700, 32),
        (700, 699),
    ] {
        let good = Mat::random::<f64>(n, n, 1);
        let bad = good.clone().map(|_, c, x| {
            if c >= column && c < column + 40 {
                0.0
            } else {
                x
            }
        });
        let mut one = Gpu::<f64>::new(&s, &bad);
        let error = Lu::new(&mut blas, one.view()).map(drop);
        assert_eq!(error, Err(Error::Singular { column }), "{n}");
        let mut all = GpuBatch::<f64>::new(&s, &[good.clone(), bad, good.clone()]);
        assert_eq!(LuBatch::new(&mut blas, all.view()).unwrap().failed(), [1]);
        let factors = all.read(&s);
        assert!(factors[0].minus(&factors[2]).largest() == 0.0, "{n}");
        // NaN is not an error, but must not do any harm.
        let mut one = Gpu::<f64>::new(&s, &good.map(|_, _, _| f64::NAN));
        let _ = Lu::new(&mut blas, one.view());
        one.read(&s);
    }
}

#[test]
fn lu_is_right_on_a_busy_gpu() {
    let work = |seed: u32| {
        let s = stream();
        let mut blas = Blas::new(&s).unwrap();
        for (n, count, runs) in [(600, 1, 40), (200, 20, 40), (60, 50, 40)] {
            let one = Mat::random::<f64>(n, n, seed);
            let all: Vec<Mat> = (0..count).map(|_| one.clone()).collect();
            let mut first = None;
            for run in 0..runs {
                let mut a = GpuBatch::<f64>::new(&s, &all);
                assert!(
                    LuBatch::new(&mut blas, a.view())
                        .unwrap()
                        .failed()
                        .is_empty()
                );
                let got: Vec<f64> = a.read(&s).into_iter().flat_map(|m| m.x).collect();
                let first = first.get_or_insert_with(|| got.clone());
                assert!(*first == got, "{n} x{count} run {run}: another result");
            }
        }
    };
    std::thread::scope(|threads| {
        for seed in 1..=4 {
            threads.spawn(move || work(seed));
        }
    });
}

/// One right-hand side, for matrices whose elements are far from 1.
fn lu_of_one_system<T: Num>(scales: &[f64]) {
    let s = stream();
    let mut blas = Blas::new(&s).unwrap();
    for n in [1, 60, 256, 257, 513, 900] {
        let (a, b) = (Mat::random::<T>(n, n, 3), Mat::random::<T>(n, 1, 4));
        for &by in scales {
            let what = format!("{n} by {by:e}");
            let mut ga = Gpu::<T>::new(&s, &a.clone().map(|_, _, x| x * by));
            let lu = Lu::new(&mut blas, ga.view()).unwrap();
            let gb = b.clone().map(|_, _, x| x * by);
            let mut x = Gpu::<T>::new(&s, &gb);
            lu.solve(&mut blas, x.view()).unwrap();
            solves::<T>(&what, &a, &x.read(&s), &b);
            let mut x = Gpu::<T>::new(&s, &gb);
            lu.solve_transposed(&mut blas, x.view()).unwrap();
            solves::<T>(&what, &a.t(), &x.read(&s), &b);
            // A batch of one.
            let mut ga = GpuBatch::<T>::new(&s, &[a.clone().map(|_, _, x| x * by)]);
            let mut x = GpuBatch::<T>::new(&s, &[gb]);
            let lu = LuBatch::new(&mut blas, ga.view()).unwrap();
            assert!(lu.failed().is_empty(), "{what}");
            lu.solve(&mut blas, x.view()).unwrap();
            solves::<T>(&what, &a, &x.read(&s)[0], &b);
        }
    }
}

#[test]
fn lu_of_one_system_f32() {
    lu_of_one_system::<f32>(&[1.0, 1e-28, 1e30]);
}

#[test]
fn lu_of_one_system_f64() {
    lu_of_one_system::<f64>(&[1.0, 1e-290, 1e290]);
}
