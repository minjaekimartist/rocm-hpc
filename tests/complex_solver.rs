//! `solver` with complex numbers, checked on the CPU by what defines the results. Needs a
//! discrete AMD GPU. Run with `cargo test --features rocsolver`.
#![cfg(feature = "rocsolver")]

use hpc::{
    Buffer, Device, Error, Stream,
    blas::{BatchMut, Blas, Complex, MatMut, MatRef},
    solver::{
        Cholesky, CholeskyBatch, Field, Lu, LuBatch, Svd, eigenvalues, eigenvectors, least_squares,
        singular_values,
    },
};

type C = Complex<f64>;

trait Num: Field {
    const EPS: f64;
    fn new(x: C) -> Self;
    fn get(self) -> C;
    fn real(x: Self::Real) -> f64;
}
impl Num for Complex<f32> {
    const EPS: f64 = f32::EPSILON as f64;
    fn new(x: C) -> Self {
        Complex::new(x.re as f32, x.im as f32)
    }
    fn get(self) -> C {
        C::new(self.re.into(), self.im.into())
    }
    fn real(x: f32) -> f64 {
        x.into()
    }
}
impl Num for C {
    const EPS: f64 = f64::EPSILON;
    fn new(x: C) -> Self {
        x
    }
    fn get(self) -> C {
        self
    }
    fn real(x: f64) -> f64 {
        x
    }
}

fn stream() -> Stream {
    Stream::new(Device::first_discrete().unwrap()).unwrap()
}

/// A matrix on the CPU, column by column.
#[derive(Clone)]
struct Mat {
    rows: usize,
    cols: usize,
    x: Vec<C>,
}

impl Mat {
    fn new(rows: usize, cols: usize, f: impl Fn(usize, usize) -> C) -> Mat {
        let x = (0..rows * cols).map(|i| f(i % rows, i / rows)).collect();
        Mat { rows, cols, x }
    }
    /// Repeatable values, with both parts in -1..1.
    fn random(rows: usize, cols: usize, seed: u32) -> Mat {
        let mut state = seed * 7919 + 1;
        let mut next = || {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            f64::from(state >> 8) / f64::from(1 << 23) - 1.0
        };
        let x = (0..rows * cols).map(|_| C::new(next(), next())).collect();
        Mat { rows, cols, x }
    }
    /// Equal to its conjugate transpose.
    fn hermitian(n: usize, seed: u32) -> Mat {
        let m = Mat::random(n, n, seed);
        Mat::new(n, n, |r, c| m.at(r, c) + m.at(c, r).conj())
    }
    fn at(&self, r: usize, c: usize) -> C {
        self.x[r + c * self.rows]
    }
    fn t(&self) -> Mat {
        Mat::new(self.cols, self.rows, |r, c| self.at(c, r))
    }
    fn h(&self) -> Mat {
        Mat::new(self.cols, self.rows, |r, c| self.at(c, r).conj())
    }
    fn times(&self, other: &Mat) -> Mat {
        assert_eq!(self.cols, other.rows);
        let mut out = Mat::new(self.rows, other.cols, |_, _| C::ZERO);
        for (c, to) in out.x.chunks_mut(self.rows).enumerate() {
            for (k, from) in self.x.chunks(self.rows).enumerate() {
                let by = other.at(k, c);
                to.iter_mut().zip(from).for_each(|(t, f)| *t += f * by);
            }
        }
        out
    }
    fn map(&self, f: impl Fn(usize, usize, C) -> C) -> Mat {
        Mat::new(self.rows, self.cols, |r, c| f(r, c, self.at(r, c)))
    }
    /// As `T` holds it.
    fn rounded<T: Num>(&self) -> Mat {
        self.map(|_, _, x| T::new(x).get())
    }
    fn minus(&self, other: &Mat) -> Mat {
        assert_eq!((self.rows, self.cols), (other.rows, other.cols));
        self.map(|r, c, x| x - other.at(r, c))
    }
    fn largest(&self) -> f64 {
        self.x.iter().fold(0.0, |m, x| {
            assert!(x.is_finite());
            m.max(x.norm())
        })
    }
    /// How far the columns are from length 1 and right angles.
    fn turned(&self) -> f64 {
        let one = self.h().times(self);
        one.map(|r, c, x| if r == c { x - 1.0 } else { x })
            .largest()
    }
    fn to_gpu<T: Num>(&self, s: &Stream) -> Buffer<T> {
        let x: Vec<T> = self.x.iter().map(|&x| T::new(x)).collect();
        Buffer::from_slice(s, &x).unwrap()
    }
    fn from_gpu<T: Num>(s: &Stream, rows: usize, cols: usize, x: &Buffer<T>) -> Mat {
        let x: Vec<C> = s.read(x).unwrap().into_iter().map(T::get).collect();
        assert_eq!(x.len(), rows * cols);
        Mat { rows, cols, x }
    }
}

fn view<T>(b: &mut Buffer<T>, rows: usize, cols: usize) -> MatMut<'_, T> {
    MatMut::new(b, rows, cols).unwrap()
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
const SIZES: [usize; 5] = [1, 2, 7, 64, 190];

fn positive<T: Num>(n: usize, seed: u32) -> Mat {
    let m = Mat::random(n, n, seed);
    let a = m.times(&m.h());
    a.map(|r, c, x| match r.cmp(&c) {
        std::cmp::Ordering::Equal => C::new(x.re + 1.0, 0.0),
        // Exactly Hermitian.
        std::cmp::Ordering::Less => a.at(c, r).conj(),
        std::cmp::Ordering::Greater => x,
    })
    .rounded::<T>()
}

/// What a routine must not use: above the diagonal, and the imaginary part of that.
fn hidden(a: &Mat) -> Mat {
    a.map(|r, c, x| match r.cmp(&c) {
        std::cmp::Ordering::Less => C::new(55.0, -55.0),
        std::cmp::Ordering::Equal => C::new(x.re, 9.0),
        std::cmp::Ordering::Greater => x,
    })
}

fn systems<T: Num>() {
    let s = stream();
    let mut blas = Blas::new(&s).unwrap();
    for n in SIZES {
        let b = Mat::random(n, 3, 2).rounded::<T>();
        let a = Mat::random(n, n, 1).rounded::<T>();
        let mut ga = a.to_gpu::<T>(&s);
        let lu = Lu::new(&mut blas, view(&mut ga, n, n)).unwrap();
        for (op, a) in [("", a.clone()), ("t", a.t()), ("h", a.h())] {
            let mut x = b.to_gpu::<T>(&s);
            let to = view(&mut x, n, 3);
            match op {
                "" => lu.solve(&mut blas, to),
                "t" => lu.solve_transposed(&mut blas, to),
                _ => lu.solve_conjugate_transposed(&mut blas, to),
            }
            .unwrap();
            let x = Mat::from_gpu(&s, n, 3, &x);
            solves::<T>(&format!("lu {n} {op}"), &a, &x, &b);
        }
        let a = positive::<T>(n, 4);
        let mut ga = hidden(&a).to_gpu::<T>(&s);
        let cholesky = Cholesky::new(&mut blas, view(&mut ga, n, n)).unwrap();
        let mut x = b.to_gpu::<T>(&s);
        cholesky.solve(&mut blas, view(&mut x, n, 3)).unwrap();
        let x = Mat::from_gpu(&s, n, 3, &x);
        solves::<T>(&format!("cholesky {n}"), &a, &x, &b);
    }
}

fn batches<T: Num>() {
    let s = stream();
    let mut blas = Blas::new(&s).unwrap();
    let count = 9;
    for n in [1, 4, 33, 100] {
        let b: Vec<Mat> = (0..count)
            .map(|i| Mat::random(n, 2, 50 + i).rounded::<T>())
            .collect();
        let join = |all: &[Mat]| {
            let x: Vec<T> = all.iter().flat_map(|m| &m.x).map(|&x| T::new(x)).collect();
            Buffer::from_slice(&s, &x).unwrap()
        };
        let check = |what: &str, a: &[Mat], x: &Buffer<T>, bad: usize| {
            let x: Vec<C> = s.read(x).unwrap().into_iter().map(T::get).collect();
            for (i, x) in x.chunks(n * 2).enumerate().filter(|&(i, _)| i != bad) {
                let x = Mat {
                    rows: n,
                    cols: 2,
                    x: x.to_vec(),
                };
                solves::<T>(&format!("{what} {n} {i}"), &a[i], &x, &b[i]);
            }
        };
        fn of<T>(b: &mut Buffer<T>, n: usize) -> BatchMut<'_, T> {
            BatchMut::new(b, n, 2, 9).unwrap()
        }
        let mut a: Vec<Mat> = (0..count)
            .map(|i| Mat::random(n, n, 1 + i).rounded::<T>())
            .collect();
        a[5] = a[5].map(|_, _, _| C::ZERO);
        let mut ga = join(&a);
        let all = BatchMut::new(&mut ga, n, n, count as usize).unwrap();
        let lu = LuBatch::new(&mut blas, all).unwrap();
        assert_eq!(lu.failed(), [5]);
        let mut x = join(&b);
        lu.solve(&mut blas, of(&mut x, n)).unwrap();
        check("lu", &a, &x, 5);
        let mut x = join(&b);
        lu.solve_transposed(&mut blas, of(&mut x, n)).unwrap();
        check("lu t", &a.iter().map(Mat::t).collect::<Vec<_>>(), &x, 5);
        let mut x = join(&b);
        lu.solve_conjugate_transposed(&mut blas, of(&mut x, n))
            .unwrap();
        check("lu h", &a.iter().map(Mat::h).collect::<Vec<_>>(), &x, 5);

        let mut a: Vec<Mat> = (0..count).map(|i| positive::<T>(n, 1 + i)).collect();
        a[2] = a[2].map(|_, _, x| -x);
        let mut ga = join(&a.iter().map(hidden).collect::<Vec<_>>());
        let all = BatchMut::new(&mut ga, n, n, count as usize).unwrap();
        let cholesky = CholeskyBatch::new(&mut blas, all).unwrap();
        assert_eq!(cholesky.failed(), [2]);
        let mut x = join(&b);
        cholesky.solve(&mut blas, of(&mut x, n)).unwrap();
        check("cholesky", &a, &x, 2);
    }
}

/// `a` has to be Hermitian. Returns the values.
#[track_caller]
fn check_eigen<T: Num>(s: &Stream, blas: &mut Blas, what: &str, a: &Mat) -> Vec<f64> {
    let n = a.rows;
    let a = a.rounded::<T>();
    let size = a.largest();
    let hide = |r, c, x: C| if r < c { C::new(size, size) } else { x };
    let lower = a.map(hide);
    let mut v = lower.to_gpu::<T>(s);
    let values = eigenvectors(blas, view(&mut v, n, n)).unwrap();
    let values: Vec<f64> = s.read(&values).unwrap().into_iter().map(T::real).collect();
    assert!(values.is_sorted(), "{what}");
    let v = Mat::from_gpu(s, n, n, &v);
    assert!(v.x.iter().all(|x| x.is_finite()), "{what}: not finite");
    let turned = v.turned();
    assert!(
        turned <= 20.0 * T::EPS * n as f64,
        "{what}: not orthogonal, {turned}"
    );
    let by = if size > 0.0 { 1.0 / size } else { 1.0 }; // squares must not overflow here
    let left = a.map(|_, _, x| x * by).times(&v);
    let error = left.minus(&v.map(|_, c, x| x * values[c] * by)).largest();
    assert!(error <= 20.0 * T::EPS * n as f64, "{what}: off by {error}");
    let mut only = lower.to_gpu::<T>(s);
    let same = eigenvalues(blas, view(&mut only, n, n)).unwrap();
    for (x, y) in s.read(&same).unwrap().into_iter().zip(&values) {
        let error = (T::real(x) - y).abs() * by;
        assert!(error <= 20.0 * T::EPS * n as f64, "{what}: {error}");
    }
    values
}

fn eigen<T: Num>() {
    let s = stream();
    let mut blas = Blas::new(&s).unwrap();
    for n in SIZES {
        let a = Mat::hermitian(n, 3);
        check_eigen::<T>(&s, &mut blas, &format!("random {n}"), &a);
    }
    // Those that rocSOLVER gets wrong by itself in `f32`.
    let phase = |r: usize, c: usize| C::from_polar(1.0, 0.7 * (r as f64 - c as f64));
    for n in [3, 40, 65, 130] {
        let r = Mat::random(n, 3, 8);
        let falling = Mat::hermitian(n, 5).map(|r, c, x| x * 0.6f64.powi((r + c) as i32));
        let cases = [
            ("zero", Mat::new(n, n, |_, _| C::ZERO)),
            ("equal", Mat::new(n, n, |_, _| C::new(1.0, 0.0))),
            (
                "identity",
                Mat::new(n, n, |r, c| C::new(if r == c { 1.0 } else { 0.0 }, 0.0)),
            ),
            (
                "diagonal",
                Mat::new(n, n, |r, c| {
                    C::new(if r == c { r as f64 - 9.5 } else { 0.0 }, 0.0)
                }),
            ),
            (
                "pairs",
                Mat::new(n, n, |r, c| {
                    if r + c + 1 == n && r != c {
                        C::i() * (r as f64 - c as f64).signum()
                    } else {
                        C::ZERO
                    }
                }),
            ),
            (
                "one element",
                Mat::new(n, n, |r, c| C::new(if r + c == 0 { 1.0 } else { 0.0 }, 0.0)),
            ),
            ("phases", Mat::new(n, n, phase)),
            (
                "rank 3",
                Mat::new(n, n, |i, j| {
                    (0..3).map(|k| r.at(i, k) * r.at(j, k).conj()).sum()
                }),
            ),
            ("falling", falling),
            (
                "link",
                Mat::hermitian(n, 6).map(|r, c, x| if r.abs_diff(c) > 1 { x * 1e-22 } else { x }),
            ),
        ];
        for (name, a) in cases {
            let values = check_eigen::<T>(&s, &mut blas, &format!("{name} {n}"), &a);
            if name == "phases" {
                assert!((values[n - 1] / n as f64 - 1.0).abs() < 100.0 * T::EPS);
            }
        }
    }
    // The spin of an electron along y.
    let y = Mat {
        rows: 2,
        cols: 2,
        x: vec![C::ZERO, C::i(), -C::i(), C::ZERO],
    };
    let values = check_eigen::<T>(&s, &mut blas, "spin", &y);
    assert!((values[0] + 1.0).abs() < 4.0 * T::EPS && (values[1] - 1.0).abs() < 4.0 * T::EPS);
}

fn eigen_of_sizes<T: Num>(sizes: &[f64]) {
    let s = stream();
    let mut blas = Blas::new(&s).unwrap();
    for by in sizes {
        let a = Mat::hermitian(70, 3).map(|_, _, x| x * by);
        check_eigen::<T>(&s, &mut blas, &format!("size {by}"), &a);
    }
}

fn least<T: Num>(sizes: &[f64]) {
    let s = stream();
    let mut blas = Blas::new(&s).unwrap();
    for (m, n) in [(1, 1), (5, 2), (64, 64), (200, 30), (300, 150)] {
        let base = Mat::random(m, n, 1);
        let mut cases = vec![base.clone(), base.map(|_, c, x| x * sizes[c % sizes.len()])];
        cases.extend(sizes.iter().map(|by| base.map(|_, _, x| x * by)));
        // Nothing below the diagonal, or only near it.
        cases.push(base.map(|r, c, _| C::new(if r == c { 1.0 + c as f64 } else { 0.0 }, 0.0)));
        cases.push(base.map(|r, c, x| {
            if r == c {
                C::new(2.0, 1.0)
            } else if r < c {
                x / n as f64
            } else {
                C::ZERO
            }
        }));
        cases.push(base.map(|r, c, x| if r / 7 == c / 7 { x } else { C::ZERO }));
        for (i, a) in cases.into_iter().enumerate() {
            let what = format!("{m}x{n} case {i}");
            let a = a.rounded::<T>();
            let b = Mat::random(m, 2, 2).rounded::<T>();
            let (mut ga, mut gb) = (a.to_gpu::<T>(&s), b.to_gpu::<T>(&s));
            least_squares(&mut blas, view(&mut ga, m, n), view(&mut gb, m, 2)).unwrap();
            let all = Mat::from_gpu(&s, m, 2, &gb);
            // With columns of length 1, so that no error hides behind others.
            let length = |c: usize| {
                a.x[c * m..][..m]
                    .iter()
                    .fold(0.0, |l: f64, x| l.hypot(x.norm()))
            };
            let even = a.map(|_, c, x| x / length(c));
            let y = Mat::new(n, 2, |r, c| all.at(r, c) * length(r));
            let left = b.minus(&even.times(&y));
            let limit = 20.0 * T::EPS * m as f64 * (1.0 + y.largest());
            let error = even.h().times(&left).largest();
            assert!(error <= limit, "{what}: off by {error}");
            for c in (0..2).filter(|_| m > n) {
                let squares =
                    |x: &Mat, from: usize| (from..m).map(|r| x.at(r, c).norm_sqr()).sum::<f64>();
                let (e, got) = (squares(&left, 0), squares(&all, n));
                assert!((e - got).abs() <= 10.0 * limit, "{what}: {got}, not {e}");
            }
        }
        // A multiple of the first column, by a complex number.
        if n > 1 {
            let by = C::new(0.3, -1.1);
            let a = base.map(|r, c, x| if c == n / 2 { base.at(r, 0) * by } else { x });
            let (mut ga, mut gb) = (a.to_gpu::<T>(&s), Mat::random(m, 2, 2).to_gpu::<T>(&s));
            let r = least_squares(&mut blas, view(&mut ga, m, n), view(&mut gb, m, 2));
            assert_eq!(r, Err(Error::Singular { column: n / 2 }), "{m}x{n}");
        }
    }
}

/// A matrix with these singular values.
fn with_values(rows: usize, cols: usize, values: &[f64]) -> Mat {
    // Reflections are unitary.
    let reflect = |m: Mat, seed: u32| {
        let v = Mat::random(m.rows, 1, seed);
        let l: f64 = v.x.iter().map(|x| x.norm_sqr()).sum();
        let part = v.h().times(&m);
        m.map(|r, c, x| x - v.at(r, 0) * part.at(0, c) * 2.0 / l)
    };
    let at = |r: usize, c: usize| C::new(if r == c { values[r] } else { 0.0 }, 0.0);
    let m = reflect(Mat::new(rows, cols, at), 3);
    reflect(m.h(), 4).h()
}

#[track_caller]
fn check_svd<T: Num>(s: &Stream, blas: &mut Blas, what: &str, a: &Mat) -> Vec<f64> {
    let (m, n, k) = (a.rows, a.cols, a.rows.min(a.cols));
    let a = a.rounded::<T>();
    let limit = 20.0 * T::EPS * m.max(n) as f64;
    let mut first = None;
    // The same matrix, as it is and by way of each kind of view.
    for view in ["", "t", "h"] {
        let what = format!("{what} {m}x{n} {view}");
        let ga = match view {
            "" => a.to_gpu::<T>(s),
            "t" => a.t().to_gpu::<T>(s),
            _ => a.h().to_gpu::<T>(s),
        };
        let va = match view {
            "" => MatRef::new(&ga, m, n).unwrap(),
            "t" => MatRef::new(&ga, n, m).unwrap().t(),
            _ => MatRef::new(&ga, n, m).unwrap().h(),
        };
        let svd = Svd::new(blas, va).unwrap();
        let values: Vec<f64> = svd.values.iter().map(|&x| T::real(x)).collect();
        assert!(values.iter().rev().is_sorted() && values.iter().all(|x| *x >= 0.0));
        let (u, v) = (
            Mat::from_gpu(s, m, k, &svd.u),
            Mat::from_gpu(s, n, k, &svd.v),
        );
        assert!(
            u.turned() <= limit && v.turned() <= limit,
            "{what}: {} {}",
            u.turned(),
            v.turned()
        );
        let size = if values[0] > 0.0 { values[0] } else { 1.0 };
        let rebuilt = u.map(|_, c, x| x * values[c] / size).times(&v.h());
        let error = rebuilt.minus(&a.map(|_, _, x| x / size)).largest();
        assert!(error <= limit, "{what}: off by {error}");
        let only = singular_values(blas, va).unwrap();
        let first = first.get_or_insert_with(|| values.clone());
        for ((x, y), z) in only.iter().zip(&values).zip(first) {
            assert!(
                (T::real(*x) - y).abs() <= limit * size && (y - *z).abs() <= limit * size,
                "{what}"
            );
        }
    }
    first.unwrap()
}

fn svd<T: Num>() {
    let s = stream();
    let mut blas = Blas::new(&s).unwrap();
    for (m, n) in [(1, 1), (2, 2), (60, 60), (150, 40), (40, 150), (1, 9)] {
        check_svd::<T>(&s, &mut blas, "random", &Mat::random(m, n, 1));
        check_svd::<T>(&s, &mut blas, "zero", &Mat::new(m, n, |_, _| C::ZERO));
        check_svd::<T>(
            &s,
            &mut blas,
            "equal",
            &Mat::new(m, n, |_, _| C::new(1.0, 1.0)),
        );
        for by in [1e-30, 1e30] {
            check_svd::<T>(
                &s,
                &mut blas,
                "size",
                &Mat::random(m, n, 1).map(|_, _, x| x * by),
            );
        }
        let e: Vec<f64> = (0..m.min(n)).map(|i| 3.0 * 0.7f64.powi(i as i32)).collect();
        let got = check_svd::<T>(&s, &mut blas, "falling", &with_values(m, n, &e));
        for (got, e) in got.iter().zip(&e) {
            assert!(
                (got - e).abs() <= 60.0 * T::EPS * m.max(n) as f64,
                "{got}, not {e}"
            );
        }
    }
    // The shortest solution, with two dependent columns.
    let (m, n) = (50, 20);
    let r = Mat::random(m, n, 7);
    let a = r
        .map(|i, c, x| if c == 9 { r.at(i, 2) * C::i() } else { x })
        .rounded::<T>();
    let b = Mat::random(m, 2, 8).rounded::<T>();
    let (ga, gb) = (a.to_gpu::<T>(&s), b.to_gpu::<T>(&s));
    let svd = Svd::new(&mut blas, MatRef::new(&ga, m, n).unwrap()).unwrap();
    assert_eq!(svd.rank(1e-5), n - 1);
    let mut gx = Buffer::<T>::zeroed(&s, n * 2).unwrap();
    let b_view = MatRef::new(&gb, m, 2).unwrap();
    svd.solve(&mut blas, 1e-5, b_view, view(&mut gx, n, 2))
        .unwrap();
    let x = Mat::from_gpu(&s, n, 2, &gx);
    let error = a.h().times(&a.times(&x).minus(&b)).largest();
    assert!(error <= 1e3 * T::EPS * m as f64, "off by {error}");
    for c in 0..2 {
        // Column 9 is i times column 2, so the shortest solution has this.
        assert!((x.at(9, c) + x.at(2, c) * C::i()).norm() <= 1e3 * T::EPS);
    }
}

fn conditions<T: Num>() {
    let s = stream();
    let mut blas = Blas::new(&s).unwrap();
    for n in [2, 64, 150] {
        for right in [1.0, 1e3, 1e5, 1e8, 1e12] {
            if right * T::EPS > 0.02 {
                continue;
            }
            for size in [1.0, 1e-20, 1e20] {
                let value = |i: usize| right.powf(-(i as f64) / (n - 1) as f64) * size;
                let values: Vec<f64> = (0..n).map(value).collect();
                let check = |what: &str, got: f64| {
                    let part = got / right;
                    assert!(
                        (0.4..=1.1).contains(&part),
                        "{what} {n} {size}: {got:e}, not {right:e}"
                    );
                };
                let mut ga = with_values(n, n, &values).to_gpu::<T>(&s);
                let lu = Lu::new(&mut blas, view(&mut ga, n, n)).unwrap();
                check("lu", lu.condition(&mut blas).unwrap());
                let half: Vec<f64> = values.iter().map(|x| x.sqrt()).collect();
                let half = with_values(n, n, &half);
                let mut ga = half.times(&half.h()).to_gpu::<T>(&s);
                let cholesky = Cholesky::new(&mut blas, view(&mut ga, n, n)).unwrap();
                check("cholesky", cholesky.condition(&mut blas).unwrap());
            }
        }
    }
}

/// rocSOLVER's own LU skips some pivots, and then takes matrices like these for singular.
fn lu_finds_every_pivot<T: Num>() {
    let s = stream();
    let mut blas = Blas::new(&s).unwrap();
    for n in [32, 64, 65, 200] {
        for seed in 0..12 {
            // One element in each row and column.
            let keys = Mat::random(n, 1, 100 + seed);
            let mut order: Vec<usize> = (0..n).collect();
            order.sort_by(|&a, &b| keys.at(a, 0).re.total_cmp(&keys.at(b, 0).re));
            let a = Mat::new(n, n, |r, c| {
                let x = if order[c] == r { (n - c) as f64 } else { 0.0 };
                C::new(0.0, x)
            });
            let b = Mat::random(n, 2, seed);
            let (mut ga, mut gb) = (a.to_gpu::<T>(&s), b.to_gpu::<T>(&s));
            let lu = Lu::new(&mut blas, view(&mut ga, n, n))
                .unwrap_or_else(|e| panic!("{n}, seed {seed}: {e}"));
            lu.solve(&mut blas, view(&mut gb, n, 2)).unwrap();
            let x = Mat::from_gpu(&s, n, 2, &gb);
            solves::<T>("lu", &a, &x, &b);
        }
    }
}

/// Large enough for each kind of panel.
fn large<T: Num>() {
    let s = stream();
    let mut blas = Blas::new(&s).unwrap();
    for n in [257, 520, 700] {
        let (a, b) = (Mat::random(n, n, 7), Mat::random(n, 2, 8));
        let (mut ga, mut gb) = (a.to_gpu::<T>(&s), b.to_gpu::<T>(&s));
        let lu = Lu::new(&mut blas, view(&mut ga, n, n)).unwrap();
        lu.solve(&mut blas, view(&mut gb, n, 2)).unwrap();
        solves::<T>("lu", &a, &Mat::from_gpu(&s, n, 2, &gb), &b);
        // One system, with small elements.
        let by = 1e-28;
        let (a, b) = (a.map(|_, _, x| x * by), Mat::random(n, 1, 9));
        let mut ga = a.to_gpu::<T>(&s);
        let lu = Lu::new(&mut blas, view(&mut ga, n, n)).unwrap();
        for op in ["", "t", "h"] {
            let mut x = b.map(|_, _, x| x * by).to_gpu::<T>(&s);
            let to = view(&mut x, n, 1);
            let (a, r) = match op {
                "" => (a.clone(), lu.solve(&mut blas, to)),
                "t" => (a.t(), lu.solve_transposed(&mut blas, to)),
                _ => (a.h(), lu.solve_conjugate_transposed(&mut blas, to)),
            };
            r.unwrap();
            let a = a.map(|_, _, x| x / by);
            solves::<T>(&format!("one {op}"), &a, &Mat::from_gpu(&s, n, 1, &x), &b);
        }
    }
}

macro_rules! both {
    ($($name:ident: $f:ident($($single:expr)?; $($double:expr)?);)*) => {$(
        mod $name {
            use super::Complex;
            #[test]
            fn single() { super::$f::<Complex<f32>>($($single)?) }
            #[test]
            fn double() { super::$f::<Complex<f64>>($($double)?) }
        }
    )*};
}
both! {
    linear_systems: systems(;);
    many_systems: batches(;);
    pivots: lu_finds_every_pivot(;);
    large_systems: large(;);
    hermitian_eigen: eigen(;);
    eigen_sizes: eigen_of_sizes(&[1e-30, 1e-21, 1e18, 1e25]; &[1e-280, 1e-200, 1e155, 1e200, 1e280]);
    least_squares_fit: least(&[1.0, 1e-18, 1e-21, 1e-24, 1e19]; &[1.0, 1e-150, 1e-160, 1e155]);
    singular: svd(;);
    condition_numbers: conditions(;);
}

#[test]
fn problems_are_errors() {
    let s = stream();
    let mut blas = Blas::new(&s).unwrap();
    // The second column is i times the first.
    let a = [C::new(1.0, 0.0), C::new(0.0, 2.0)];
    let mut a = Buffer::from_slice(&s, &[a[0], a[1], a[0] * C::i(), a[1] * C::i()]).unwrap();
    let r = Lu::new(&mut blas, view(&mut a, 2, 2)).map(drop);
    assert_eq!(r, Err(Error::Singular { column: 1 }));
    // Eigenvalues 3 and -1.
    let (one, two) = (C::new(1.0, 0.0), C::new(0.0, 2.0));
    let mut a = Buffer::from_slice(&s, &[one, two, -two, one]).unwrap();
    let r = Cholesky::new(&mut blas, view(&mut a, 2, 2)).map(drop);
    assert_eq!(r, Err(Error::NotPositiveDefinite { size: 2 }));
    let nan = Buffer::from_slice(&s, &[C::new(0.0, f64::NAN)]).unwrap();
    let r = singular_values(&mut blas, MatRef::new(&nan, 1, 1).unwrap());
    assert_eq!(r, Err(Error::NoConvergence));
}
