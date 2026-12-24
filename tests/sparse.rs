//! Sparse products and solutions against the CPU, in `f64`. Needs a discrete AMD GPU.
//! Run with `cargo test --features hipsparse`.
#![cfg(feature = "hipsparse")]

use hpc::{
    Buffer, Device, Error, Pool, Stream,
    blas::Blas,
    sparse::{Real, Solved, Sparse, conjugate_gradient},
};

trait Num: Real + PartialEq + std::fmt::Debug {
    const EPS: f64;
    fn of(x: f64) -> Self;
    fn f64(self) -> f64;
}
impl Num for f32 {
    const EPS: f64 = f32::EPSILON as f64;
    fn of(x: f64) -> Self {
        x as f32
    }
    fn f64(self) -> f64 {
        self.into()
    }
}
impl Num for f64 {
    const EPS: f64 = f64::EPSILON;
    fn of(x: f64) -> Self {
        x
    }
    fn f64(self) -> f64 {
        self
    }
}

fn stream() -> Stream {
    Stream::new(Device::first_discrete().unwrap()).unwrap()
}

/// Repeatable numbers.
struct Random(u32);
impl Random {
    fn below(&mut self, n: usize) -> usize {
        self.0 = self.0.wrapping_mul(1664525).wrapping_add(1013904223);
        ((u64::from(self.0) * n as u64) >> 32) as usize
    }
    /// In -1..1, as `T` holds it.
    fn value<T: Num>(&mut self) -> T {
        T::of(self.below(1 << 24) as f64 / f64::from(1 << 23) - 1.0)
    }
    fn vector<T: Num>(&mut self, n: usize) -> Vec<T> {
        (0..n).map(|_| self.value()).collect()
    }
}

type Triplets<T> = Vec<(usize, usize, T)>;

/// `y`, and the sum of all absolute values that went into each element, which limits the
/// rounding error.
fn expected<T: Num>(a: &Triplets<T>, t: bool, f: [f64; 2], x: &[T], y: &[T]) -> Vec<[f64; 2]> {
    let start = |y: &T| {
        let y = if f[1] == 0.0 { 0.0 } else { f[1] * y.f64() };
        [y, y.abs()]
    };
    let mut y: Vec<_> = y.iter().map(start).collect();
    for &(r, c, v) in a {
        let (r, c) = if t { (c, r) } else { (r, c) };
        let v = f[0] * v.f64() * x[c].f64();
        y[r] = [y[r][0] + v, y[r][1] + v.abs()];
    }
    y
}

fn products<T: Num>() {
    let s = stream();
    let mut random = Random(5);
    // Rows, columns, elements, and how many of these are in one row.
    for (rows, cols, len, long) in [
        (1, 1, 1, 0),
        (1, 1, 0, 0),
        (3, 5, 4, 0),
        (5, 3, 40, 0), // the same places several times
        (1, 1000, 300, 0),
        (1000, 1, 300, 0),
        (300, 200, 5000, 0),
        (1000, 1000, 100, 0), // mostly empty rows
        (2000, 30000, 60000, 20000),
        (50000, 40000, 400000, 0),
    ] {
        let mut a: Triplets<T> = (0..len)
            .map(|_| (random.below(rows), random.below(cols), random.value()))
            .collect();
        a.iter_mut().take(long).for_each(|e| e.0 = rows / 2);
        let mut m = Sparse::from_triplets(&s, rows, cols, &a).unwrap();
        assert_eq!(m.shape(), (rows, cols));
        assert!(m.len() <= len && m.is_empty() == (len == 0));
        // Both directions in turns, because each has its own preparation.
        for (i, f) in [[1.0, 0.0], [1.0, 1.0], [-0.5, 2.0], [0.0, 3.0]]
            .into_iter()
            .enumerate()
        {
            for t in [false, true] {
                let (n, k) = if t { (cols, rows) } else { (rows, cols) };
                let x = random.vector::<T>(k);
                let mut y = random.vector::<T>(n);
                if f[1] == 0.0 {
                    y.fill(T::of(f64::NAN)); // must not matter
                }
                let gx = Buffer::from_slice(&s, &x).unwrap();
                let mut gy = Buffer::from_slice(&s, &y).unwrap();
                let [alpha, beta] = f.map(T::of);
                if t {
                    m.multiply_transposed(alpha, &gx, beta, &mut gy).unwrap();
                } else {
                    m.multiply(alpha, &gx, beta, &mut gy).unwrap();
                }
                let got = s.read(&gy).unwrap();
                for (j, (g, [e, size])) in got.iter().zip(expected(&a, t, f, &x, &y)).enumerate() {
                    let error = (g.f64() - e).abs();
                    let what = format!("{rows}x{cols}, case {i}, transposed {t}, [{j}]");
                    assert!(
                        error <= 30.0 * <T as Num>::EPS * size,
                        "{what}: {g:?}, not {e}"
                    );
                }
                assert!(s.read(&gx).unwrap() == x);
            }
        }
    }
}

#[test]
fn products_f32() {
    products::<f32>();
}

#[test]
fn products_f64() {
    products::<f64>();
}

/// The heat equation on a cube with `n` points in each direction, where the material
/// conducts very differently from place to place if `rough`.
fn heat<T: Num>(n: usize, rough: bool) -> Triplets<T> {
    let mut random = Random(9);
    let mut a = Vec::new();
    let mut inside = vec![0.0; n * n * n];
    for i in 0..n * n * n {
        for (step, at) in [(1, i % n), (n, i / n % n), (n * n, i / n / n)] {
            let flow = if rough {
                [1.0, 1000.0][random.below(2)]
            } else {
                1.0
            };
            if at + 1 < n {
                a.extend([(i, i + step, T::of(-flow)), (i + step, i, T::of(-flow))]);
                inside[i + step] += flow;
            } else {
                inside[i] += flow; // to the outside
            }
            inside[i] += flow;
        }
    }
    a.extend(inside.iter().enumerate().map(|(i, &v)| (i, i, T::of(v))));
    a
}

/// The residual, computed on the CPU.
fn residual<T: Num>(a: &Triplets<T>, x: &[T], b: &[T]) -> f64 {
    let r = expected(a, false, [-1.0, 1.0], x, b);
    let norm = |v: &mut dyn Iterator<Item = f64>| v.map(|v| v * v).sum::<f64>().sqrt();
    norm(&mut r.iter().map(|r| r[0])) / norm(&mut b.iter().map(|b| b.f64()))
}

fn solves<T: Num>(tolerance: f64) {
    let s = stream();
    let mut blas = Blas::new(&s).unwrap();
    for (n, rough) in [(1, false), (2, false), (12, false), (12, true), (30, true)] {
        let a = heat::<T>(n, rough);
        let size = n * n * n;
        let mut m = Sparse::from_triplets(&s, size, size, &a).unwrap();
        let b = Random(3).vector::<T>(size);
        let gb = Buffer::from_slice(&s, &b).unwrap();
        let mut x = Buffer::zeroed(&s, size).unwrap();
        let end = conjugate_gradient(&mut blas, &mut m, &gb, &mut x, tolerance, 2000).unwrap();
        assert!(
            end.converged && end.residual <= tolerance,
            "{n} {rough}: {end:?}"
        );
        let real = residual(&a, &s.read(&x).unwrap(), &b);
        assert!(real <= tolerance * 1.1, "{n} {rough}: {end:?}, but {real}");
        assert!(s.read(&gb).unwrap() == b);

        // Starting from the solution takes no steps, and leaves it as it is.
        let before = s.read(&x).unwrap();
        let again = conjugate_gradient(&mut blas, &mut m, &gb, &mut x, tolerance, 2000).unwrap();
        assert_eq!((again.steps, again.converged), (0, true));
        assert!(s.read(&x).unwrap() == before);
    }
}

#[test]
fn solves_f32() {
    solves::<f32>(1e-4);
}

#[test]
fn solves_f64() {
    solves::<f64>(1e-10);
}

#[test]
fn stops_when_it_has_to() {
    let s = stream();
    let mut blas = Blas::new(&s).unwrap();
    let n = 20 * 20 * 20;
    let a = heat::<f32>(20, true);
    let mut m = Sparse::from_triplets(&s, n, n, &a).unwrap();
    let b = Random(3).vector::<f32>(n);
    let gb = Buffer::from_slice(&s, &b).unwrap();

    // Impossible for f32, and noticed long before the last step.
    let mut x = Buffer::zeroed(&s, n).unwrap();
    let end = conjugate_gradient(&mut blas, &mut m, &gb, &mut x, 0.0, 20_000).unwrap();
    assert!(!end.converged && end.steps < 10_000, "{end:?}");
    assert!(end.residual < 1e-3, "{end:?}");
    let real = residual(&a, &s.read(&x).unwrap(), &b);
    assert!(
        (real / end.residual - 1.0).abs() < 0.5,
        "{end:?}, but {real}"
    );

    // Too few steps.
    let mut x = Buffer::zeroed(&s, n).unwrap();
    let end = conjugate_gradient(&mut blas, &mut m, &gb, &mut x, 1e-4, 3).unwrap();
    assert_eq!((end.converged, end.steps), (false, 3));
    let mut x = Buffer::zeroed(&s, n).unwrap();
    let end = conjugate_gradient(&mut blas, &mut m, &gb, &mut x, 1e-4, 0).unwrap();
    let nothing = Solved {
        converged: false,
        steps: 0,
        residual: 1.0,
    };
    assert_eq!(end, nothing);

    // Zeros need no steps, whatever the first guess.
    let mut x = gb;
    let zeros = Buffer::zeroed(&s, n).unwrap();
    let end = conjugate_gradient(&mut blas, &mut m, &zeros, &mut x, 0.0, 9).unwrap();
    assert_eq!((end.converged, end.steps, end.residual), (true, 0, 0.0));
    assert!(s.read(&x).unwrap().iter().all(|&x| x == 0.0));

    // NaN does not look like a solution.
    let b = Buffer::from_slice(&s, &vec![f32::NAN; n]).unwrap();
    let end = conjugate_gradient(&mut blas, &mut m, &b, &mut x, 1e-4, 9).unwrap();
    assert!(!end.converged && end.residual.is_nan());
}

/// Everything is queued without waiting, on memory of a pool, and the matrix and vectors
/// are dropped while the GPU may still use them.
#[test]
fn queued_work_survives_drops() {
    let s = stream();
    let pool = Pool::new(&s);
    let a = heat::<f64>(40, true);
    let n = 40 * 40 * 40;
    let x = Random(1).vector::<f64>(n);
    let (mut y, zeros) = (Buffer::zeroed(&s, n).unwrap(), vec![0.0; n]);
    let e = expected(&a, false, [1.0, 0.0], &x, &zeros);
    for _ in 0..10 {
        let mut m = Sparse::from_triplets(&s, n, n, &a).unwrap();
        let gx = Buffer::from_slice(&s, &x).unwrap();
        let mut px = pool.zeroed(n).unwrap();
        s.copy(&gx, &mut px).unwrap();
        m.multiply(1.0, &px, 0.0, &mut y).unwrap();
        drop((m, px, gx));
        for (y, [e, size]) in s.read(&y).unwrap().iter().zip(&e) {
            assert!((y - e).abs() <= 1e-14 * size);
        }
    }
}

#[test]
fn misuse_is_an_error() {
    #[track_caller]
    fn invalid<T>(r: hpc::Result<T>, part: &str) {
        match r.map(drop) {
            Err(Error::InvalidSystem(why)) => assert!(why.contains(part), "{why}"),
            r => panic!("expected an error about {part:?}, got {r:?}"),
        }
    }
    let s = stream();
    let triplets = |rows, cols, a: &[(usize, usize, f64)]| Sparse::from_triplets(&s, rows, cols, a);
    invalid(triplets(0, 3, &[]), "0x3");
    invalid(triplets(2, 3, &[(2, 0, 1.0)]), "(2, 0)");
    invalid(triplets(2, 3, &[(0, 3, 1.0)]), "(0, 3)");
    let huge = triplets(1, 1 << 31, &[]).map(drop);
    assert_eq!(huge, Err(Error::SizeOverflow));

    let csr = |offsets: &[i32], columns: &[i32]| {
        Sparse::from_csr(&s, 3, offsets, columns, &vec![1.0; columns.len()])
    };
    invalid(csr(&[], &[]), "0x3");
    invalid(csr(&[1, 2], &[0, 1]), "offsets");
    invalid(csr(&[0, 1], &[0, 1]), "offsets");
    invalid(csr(&[0, 2, 1, 2], &[0, 1]), "offsets");
    invalid(csr(&[0, 1, 2], &[0, 3]), "row 1");
    invalid(csr(&[0, 1, 2], &[-1, 0]), "row 0");
    invalid(csr(&[0, 2], &[1, 1]), "row 0");
    invalid(csr(&[0, 2], &[2, 1]), "row 0");
    invalid(
        Sparse::from_csr(&s, 3, &[0, 1], &[0], &[1.0f32; 2]),
        "2 values",
    );
    let mut m = csr(&[0, 2, 2], &[0, 2]).unwrap();
    assert_eq!((m.shape(), m.len()), ((2, 3), 2));

    let mut two = Buffer::from_slice(&s, &[0.0; 2]).unwrap();
    let mut three = Buffer::from_slice(&s, &[1.0, 2.0, 4.0]).unwrap();
    invalid(
        m.multiply(1.0, &two, 0.0, &mut three),
        "3 elements in `x`, not 2",
    );
    invalid(m.multiply_transposed(1.0, &two, 0.0, &mut m2(&s)), "`y`");
    m.multiply(1.0, &three, 0.0, &mut two).unwrap();
    assert_eq!(s.read(&two).unwrap(), [5.0, 0.0]);

    let mut blas = Blas::new(&s).unwrap();
    let b = Buffer::from_slice(&s, &[1.0, 1.0]).unwrap();
    let mut solve = |m: &mut Sparse<f64>, tolerance| {
        conjugate_gradient(&mut blas, m, &b, &mut two, tolerance, 10)
    };
    invalid(solve(&mut m, 0.1), "square");
    // A negative and a missing element on the diagonal, and one that only shows later.
    let mut bad = triplets(2, 2, &[(0, 0, 1.0), (1, 1, -1.0)]).unwrap();
    invalid(solve(&mut bad, 0.1), "positive definite");
    let mut bad = triplets(2, 2, &[(0, 0, 1.0)]).unwrap();
    invalid(solve(&mut bad, 0.1), "positive definite");
    let off = [(0, 0, 1.0), (1, 1, 1.0), (0, 1, -3.0), (1, 0, -3.0)];
    let mut bad = triplets(2, 2, &off).unwrap();
    for _ in 0..2 {
        invalid(solve(&mut bad, 0.1), "positive definite");
    }
    let mut good = triplets(2, 2, &[(0, 0, 1.0), (1, 1, 4.0)]).unwrap();
    invalid(solve(&mut good, -1.0), "tolerance");
    invalid(solve(&mut good, f64::NAN), "tolerance");
    assert!(solve(&mut good, 1e-12).unwrap().converged);
    assert_eq!(s.read(&two).unwrap(), [1.0, 0.25]);
    let other = stream();
    let mut blas = Blas::new(&other).unwrap();
    invalid(
        conjugate_gradient(&mut blas, &mut good, &b, &mut two, 0.1, 9),
        "same stream",
    );
}

fn m2(s: &Stream) -> Buffer<f64> {
    Buffer::zeroed(s, 2).unwrap()
}
