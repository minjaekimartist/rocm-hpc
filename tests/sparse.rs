//! Sparse products and solutions against the CPU, in `f64`. Needs a discrete AMD GPU.
//! Run with `cargo test --features hipsparse`.
#![cfg(feature = "hipsparse")]

use hpc::{
    Buffer, Device, Error, Pool, Stream,
    sparse::{Order, Real, Solved, Sparse, bicgstab, conjugate_gradient, gmres},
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
    for (n, rough) in [(1, false), (2, false), (12, false), (12, true), (30, true)] {
        let a = heat::<T>(n, rough);
        let size = n * n * n;
        let mut m = Sparse::from_triplets(&s, size, size, &a).unwrap();
        let b = Random(3).vector::<T>(size);
        let gb = Buffer::from_slice(&s, &b).unwrap();
        let mut x = Buffer::zeroed(&s, size).unwrap();
        let end = conjugate_gradient(&mut m, &gb, &mut x, tolerance, 2000).unwrap();
        assert!(
            end.converged && end.residual <= tolerance,
            "{n} {rough}: {end:?}"
        );
        let real = residual(&a, &s.read(&x).unwrap(), &b);
        assert!(real <= tolerance * 1.1, "{n} {rough}: {end:?}, but {real}");
        assert!(s.read(&gb).unwrap() == b);

        // Starting from the solution takes no steps, and leaves it as it is.
        let before = s.read(&x).unwrap();
        let again = conjugate_gradient(&mut m, &gb, &mut x, tolerance, 2000).unwrap();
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
    let n = 20 * 20 * 20;
    let a = heat::<f32>(20, true);
    let mut m = Sparse::from_triplets(&s, n, n, &a).unwrap();
    let b = Random(3).vector::<f32>(n);
    let gb = Buffer::from_slice(&s, &b).unwrap();

    // Impossible for f32, and noticed long before the last step.
    let mut x = Buffer::zeroed(&s, n).unwrap();
    let end = conjugate_gradient(&mut m, &gb, &mut x, 0.0, 20_000).unwrap();
    assert!(!end.converged && end.steps < 10_000, "{end:?}");
    assert!(end.residual < 1e-3, "{end:?}");
    let real = residual(&a, &s.read(&x).unwrap(), &b);
    assert!(
        (real / end.residual - 1.0).abs() < 0.5,
        "{end:?}, but {real}"
    );

    // Too few steps.
    let mut x = Buffer::zeroed(&s, n).unwrap();
    let end = conjugate_gradient(&mut m, &gb, &mut x, 1e-4, 3).unwrap();
    assert_eq!((end.converged, end.steps), (false, 3));
    let mut x = Buffer::zeroed(&s, n).unwrap();
    let end = conjugate_gradient(&mut m, &gb, &mut x, 1e-4, 0).unwrap();
    let nothing = Solved {
        converged: false,
        steps: 0,
        residual: 1.0,
    };
    assert_eq!(end, nothing);

    // Zeros need no steps, whatever the first guess.
    let mut x = gb;
    let zeros = Buffer::zeroed(&s, n).unwrap();
    let end = conjugate_gradient(&mut m, &zeros, &mut x, 0.0, 9).unwrap();
    assert_eq!((end.converged, end.steps, end.residual), (true, 0, 0.0));
    assert!(s.read(&x).unwrap().iter().all(|&x| x == 0.0));

    // NaN does not look like a solution.
    let b = Buffer::from_slice(&s, &vec![f32::NAN; n]).unwrap();
    let end = conjugate_gradient(&mut m, &b, &mut x, 1e-4, 9).unwrap();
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

    let b = Buffer::from_slice(&s, &[1.0, 1.0]).unwrap();
    let mut solve =
        |m: &mut Sparse<f64>, tolerance| conjugate_gradient(m, &b, &mut two, tolerance, 10);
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
}

fn m2(s: &Stream) -> Buffer<f64> {
    Buffer::zeroed(s, 2).unwrap()
}

/// Something that is carried along by a flow, and spreads out by `spread`: not symmetric.
/// The signs of some rows are flipped, so the diagonal has both.
fn flow<T: Num>(n: usize, spread: f64) -> Triplets<T> {
    let mut a = Vec::new();
    for i in 0..n * n * n {
        let sign = if i % 7 == 3 { -1.0 } else { 1.0 };
        let mut inside = 0.0;
        for (speed, step, at) in [
            (1.0, 1, i % n),
            (0.5, n, i / n % n),
            (0.2, n * n, i / n / n),
        ] {
            inside += 2.0 * spread + speed;
            if at > 0 {
                a.push((i, i - step, T::of(-sign * (spread + speed))));
            }
            if at + 1 < n {
                a.push((i, i + step, T::of(-sign * spread)));
            }
        }
        a.push((i, i, T::of(sign * inside)));
    }
    a
}

fn solves_flow<T: Num>(tolerance: f64) {
    let s = stream();
    for (n, spread) in [
        (1, 1.0),
        (2, 1.0),
        (12, 0.0),
        (12, 0.1),
        (30, 0.01),
        (30, 10.0),
    ] {
        let a = flow::<T>(n, spread);
        let size = n * n * n;
        let mut m = Sparse::from_triplets(&s, size, size, &a).unwrap();
        let b = Random(3).vector::<T>(size);
        let gb = Buffer::from_slice(&s, &b).unwrap();
        let mut x = Buffer::zeroed(&s, size).unwrap();
        let end = bicgstab(&mut m, &gb, &mut x, tolerance, 1000).unwrap();
        assert!(
            end.converged && end.residual <= tolerance,
            "{n} {spread}: {end:?}"
        );
        let real = residual(&a, &s.read(&x).unwrap(), &b);
        assert!(real <= tolerance * 1.1, "{n} {spread}: {end:?}, but {real}");
        assert!(s.read(&gb).unwrap() == b);

        let before = s.read(&x).unwrap();
        let again = bicgstab(&mut m, &gb, &mut x, tolerance, 1000).unwrap();
        assert_eq!((again.steps, again.converged), (0, true));
        assert!(s.read(&x).unwrap() == before);
    }
}

#[test]
fn solves_flow_f32() {
    solves_flow::<f32>(1e-5);
}

#[test]
fn solves_flow_f64() {
    solves_flow::<f64>(1e-11);
}

/// Both solvers find the same solution where both work.
#[test]
fn solvers_agree() {
    let s = stream();
    let n = 15 * 15 * 15;
    let mut m = Sparse::from_triplets(&s, n, n, &heat::<f64>(15, true)).unwrap();
    let b = Buffer::from_slice(&s, &Random(3).vector::<f64>(n)).unwrap();
    let mut x = [(); 2].map(|_| Buffer::zeroed(&s, n).unwrap());
    assert!(
        conjugate_gradient(&mut m, &b, &mut x[0], 1e-12, 2000)
            .unwrap()
            .converged
    );
    assert!(
        bicgstab(&mut m, &b, &mut x[1], 1e-12, 2000)
            .unwrap()
            .converged
    );
    let [x, y] = x.map(|x| s.read(&x).unwrap());
    let most = x.iter().fold(0.0f64, |m, x| m.max(x.abs()));
    assert!(x.iter().zip(&y).all(|(x, y)| (x - y).abs() < 1e-7 * most));
}

/// Whatever happens, the result is never worse than the first guess, and the residual is
/// the real one.
#[test]
fn hard_systems_do_no_harm() {
    let s = stream();
    let mut random = Random(11);
    let mut solved = 0;
    for case in 0..60 {
        let n = [1, 2, 5, 40, 300][case % 5];
        // No large diagonal, and it may be missing.
        let len = random.below(6 * n) + n;
        let mut a: Triplets<f64> = (0..len)
            .map(|_| (random.below(n), random.below(n), random.value()))
            .collect();
        if case % 2 == 0 {
            a.extend((0..n).map(|i| (i, i, 2.0)));
        }
        let mut m = Sparse::from_triplets(&s, n, n, &a).unwrap();
        let (b, start) = (random.vector::<f64>(n), random.vector::<f64>(n));
        let gb = Buffer::from_slice(&s, &b).unwrap();
        for steps in [0, 1, 7, 400] {
            let mut x = Buffer::from_slice(&s, &start).unwrap();
            let end = bicgstab(&mut m, &gb, &mut x, 1e-8, steps).unwrap();
            assert!(end.steps <= steps);
            assert_eq!(end.converged, end.residual <= 1e-8);
            let [real, first] = [&s.read(&x).unwrap(), &start].map(|x| residual(&a, x, &b));
            assert!(
                real <= first * (1.0 + 1e-12),
                "{case}: {real}, from {first}"
            );
            assert!(
                (real - end.residual).abs() <= 1e-9 * real + 1e-12,
                "{case}: {end:?}, {real}"
            );
            solved += usize::from(end.converged);
        }
    }
    assert!(solved >= 20, "{solved}");
}

#[test]
fn bicgstab_stops_when_it_has_to() {
    let s = stream();
    let solve = |a: &[(usize, usize, f64)], b: &[f64], x: &[f64], tolerance| {
        let mut m = Sparse::from_triplets(&s, 2, 2, a).unwrap();
        let b = Buffer::from_slice(&s, b).unwrap();
        let mut x = Buffer::from_slice(&s, x).unwrap();
        let end = bicgstab(&mut m, &b, &mut x, tolerance, 100).unwrap();
        (end, s.read(&x).unwrap())
    };
    // A quarter turn, for which the method can not even start.
    let turn = [(0, 1, 1.0), (1, 0, -1.0)];
    let (end, x) = solve(&turn, &[1.0, 2.0], &[0.5, 0.5], 1e-9);
    assert_eq!((end.converged, end.steps), (false, 0));
    assert_eq!(x, [0.5, 0.5]);
    // No solution at all.
    let (end, x) = solve(&[(0, 0, 1.0)], &[1.0, 1.0], &[0.0; 2], 1e-9);
    assert!(
        !end.converged && end.residual <= 1.0 && x[0].is_finite(),
        "{end:?}"
    );
    // Exact after half a step.
    let (end, x) = solve(&[(0, 0, 4.0), (1, 1, -2.0)], &[1.0, 1.0], &[0.0; 2], 0.0);
    assert_eq!((end.converged, end.steps, x), (true, 1, vec![0.25, -0.5]));
    let (end, x) = solve(&turn, &[0.0; 2], &[f64::NAN, 1.0], 0.0);
    assert_eq!((end.converged, x), (true, vec![0.0; 2]));
    let (end, _) = solve(&turn, &[f64::NAN, 0.0], &[0.0; 2], 0.5);
    assert!(!end.converged && end.residual.is_nan());

    // Impossible for f32, and noticed early.
    let n = 20 * 20 * 20;
    let mut m = Sparse::from_triplets(&s, n, n, &flow::<f32>(20, 1.0)).unwrap();
    let b = Buffer::from_slice(&s, &Random(3).vector::<f32>(n)).unwrap();
    let mut x = Buffer::zeroed(&s, n).unwrap();
    let end = bicgstab(&mut m, &b, &mut x, 0.0, 20_000).unwrap();
    assert!(
        !end.converged && end.steps < 2000 && end.residual < 1e-5,
        "{end:?}"
    );

    let mut wide = Sparse::from_triplets(&s, 2, n, &[(0, 0, 1.0f32)]).unwrap();
    let error = bicgstab(&mut wide, &b, &mut x, 0.1, 9).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("bicgstab: needs a square matrix"),
        "{error}"
    );
}

const ORDERS: [Order; 2] = [Order::Original, Order::Colored];

/// The order in which the factors have the rows, computed in the simplest way.
fn rows_in(order: Order, a: &[Vec<f64>]) -> Vec<usize> {
    let n = a.len();
    let mut color = vec![0; n];
    if order == Order::Colored {
        for r in 0..n {
            let near = |o: &usize| a[r][*o] != 0.0 || a[*o][r] != 0.0;
            let used: Vec<usize> = (0..r).filter(near).map(|o| color[o]).collect();
            color[r] = (0..).find(|c| !used.contains(c)).unwrap();
        }
    }
    let mut rows: Vec<usize> = (0..n).collect();
    rows.sort_by_key(|&r| color[r]);
    rows
}

/// `x` after one step of BiCGSTAB from 0 with incomplete LU, on the CPU.
fn one_step(a: &[Vec<f64>], rows: &[usize], b: &[f64]) -> Vec<f64> {
    let n = a.len();
    let mut f: Vec<Vec<f64>> = rows
        .iter()
        .map(|&r| rows.iter().map(|&c| a[r][c]).collect())
        .collect();
    for i in 1..n {
        for k in 0..i {
            if f[i][k] != 0.0 {
                f[i][k] /= f[k][k];
                for j in k + 1..n {
                    if f[i][j] != 0.0 {
                        f[i][j] -= f[i][k] * f[k][j];
                    }
                }
            }
        }
    }
    let helper = |r: &[f64]| {
        let mut w: Vec<f64> = rows.iter().map(|&i| r[i]).collect();
        for i in 0..n {
            w[i] -= (0..i).map(|j| f[i][j] * w[j]).sum::<f64>();
        }
        for i in (0..n).rev() {
            w[i] = (w[i] - (i + 1..n).map(|j| f[i][j] * w[j]).sum::<f64>()) / f[i][i];
        }
        let mut z = vec![0.0; n];
        rows.iter().zip(w).for_each(|(&i, w)| z[i] = w);
        z
    };
    let dot = |x: &[f64], y: &[f64]| x.iter().zip(y).map(|(x, y)| x * y).sum::<f64>();
    let times = |x: &[f64]| a.iter().map(|row| dot(row, x)).collect::<Vec<f64>>();
    let y = helper(b);
    let v = times(&y);
    let alpha = dot(b, b) / dot(b, &v);
    let r: Vec<f64> = b.iter().zip(&v).map(|(b, v)| b - alpha * v).collect();
    let z = helper(&r);
    let t = times(&z);
    // Complete factors can leave nothing to do.
    let tt = dot(&t, &t);
    let omega = if tt == 0.0 { 0.0 } else { dot(&t, &r) / tt };
    y.iter()
        .zip(&z)
        .map(|(y, z)| alpha * y + omega * z)
        .collect()
}

#[test]
fn incomplete_lu_is_right() {
    let s = stream();
    let mut random = Random(21);
    for (n, per_row) in [(1, 1), (2, 1), (30, 3), (300, 2), (300, 10), (64, 64)] {
        let mut a: Triplets<f64> = (0..n * per_row)
            .map(|_| (random.below(n), random.below(n), random.value()))
            .collect();
        a.extend((0..n).map(|i| (i, i, 3.0 + per_row as f64)));
        let mut dense = vec![vec![0.0; n]; n];
        a.iter().for_each(|&(r, c, v)| dense[r][c] += v);
        let mut m = Sparse::from_triplets(&s, n, n, &a).unwrap();
        let b = random.vector::<f64>(n);
        let gb = Buffer::from_slice(&s, &b).unwrap();
        for order in ORDERS {
            m.incomplete_lu(order).unwrap();
            let mut x = Buffer::zeroed(&s, n).unwrap();
            let end = bicgstab(&mut m, &gb, &mut x, 0.0, 1).unwrap();
            assert!(end.steps == 1 && end.residual < 0.5, "{end:?}");
            let e = one_step(&dense, &rows_in(order, &dense), &b);
            for (i, (g, e)) in s.read(&x).unwrap().iter().zip(e).enumerate() {
                assert!(
                    (g - e).abs() < 1e-12,
                    "{n}, {per_row}, {order:?} [{i}]: {g}, not {e}"
                );
            }
        }
    }
}

/// If the factors have room for everything, there is nothing left to do after a step.
#[test]
fn complete_lu_needs_one_step() {
    let s = stream();
    let mut random = Random(4);
    let n = 90;
    let full = |r: usize, c: usize| {
        (
            r,
            c,
            if r == c {
                50.0
            } else {
                ((r * 7 + c * 3) % 5) as f64
            },
        )
    };
    let full: Triplets<f64> = (0..n * n).map(|i| full(i / n, i % n)).collect();
    let long = 5000usize;
    let chain = (0..long).flat_map(|i| {
        [
            (i, i, 4.0),
            (i, (i + 1) % long, 1.0),
            ((i + 1) % long, i, -2.0),
        ]
    });
    let chain: Triplets<f64> = chain.filter(|e| e.0.abs_diff(e.1) < 2).collect();
    let lower: Triplets<f64> = (0..long)
        .flat_map(|i| [(i, i, 2.0), (i, i / 2, 0.5), (i, i / 3, -1.0)])
        .collect();
    let upper: Triplets<f64> = lower.iter().map(|&(r, c, v)| (c, r, v)).collect();
    // The last row and column are full, too long for the usual way to store them.
    let last = 60_000 - 1;
    let arrow: Triplets<f64> = (0..last)
        .flat_map(|i| [(i, i, 4.0), (i, last, 1e-3), (last, i, -2e-3)])
        .chain([(last, last, 9.0)])
        .collect();
    let original = &ORDERS[..1];
    let cases = [
        (n, full, &ORDERS[..]),
        (long, chain, original),
        (long, lower, original),
        (long, upper, original),
        (last + 1, arrow, &ORDERS[..]),
    ];
    for (case, (n, a, orders)) in cases.into_iter().enumerate() {
        let mut m = Sparse::from_triplets(&s, n, n, &a).unwrap();
        let b = Buffer::from_slice(&s, &random.vector::<f64>(n)).unwrap();
        for &order in orders {
            m.incomplete_lu(order).unwrap();
            let mut x = Buffer::zeroed(&s, n).unwrap();
            let end = bicgstab(&mut m, &b, &mut x, 1e-12, 9).unwrap();
            assert!(
                end.converged && end.steps == 1,
                "{case}, {order:?}: {end:?}"
            );
        }
    }
}

fn solves_with_lu<T: Num>(tolerance: f64) {
    let s = stream();
    let (n, size) = (24, 24 * 24 * 24);
    let b = Random(3).vector::<T>(size);
    let gb = Buffer::from_slice(&s, &b).unwrap();
    type Solver<T> =
        fn(&mut Sparse<'_, T>, &Buffer<T>, &mut Buffer<T>, f64, usize) -> hpc::Result<Solved>;
    let cases: [(Triplets<T>, Solver<T>); 4] = [
        (heat(n, false), conjugate_gradient),
        (heat(n, true), conjugate_gradient),
        (flow(n, 0.1), bicgstab),
        (heat(n, true), bicgstab),
    ];
    for (case, (a, solver)) in cases.into_iter().enumerate() {
        let mut m = Sparse::from_triplets(&s, size, size, &a).unwrap();
        let run = |m: &mut Sparse<'_, T>| {
            let mut x = Buffer::zeroed(&s, size).unwrap();
            let end = solver(m, &gb, &mut x, tolerance, 1000).unwrap();
            assert!(end.converged, "{case}: {end:?}");
            let real = residual(&a, &s.read(&x).unwrap(), &b);
            assert!(real <= tolerance * 1.1, "{case}: {end:?}, but {real}");
            end.steps
        };
        let without = run(&mut m);
        for order in ORDERS {
            m.incomplete_lu(order).unwrap();
            let steps = run(&mut m);
            assert!(
                steps * 4 < without * 3,
                "{case}, {order:?}: {steps} and {without}"
            );
        }
    }
}

#[test]
fn solves_with_lu_f32() {
    solves_with_lu::<f32>(1e-4);
}

#[test]
fn solves_with_lu_f64() {
    solves_with_lu::<f64>(1e-10);
}

#[test]
fn incomplete_lu_can_fail() {
    let s = stream();
    let b = Buffer::from_slice(&s, &[2.0, 3.0]).unwrap();
    for order in ORDERS {
        let fails = |a: &[(usize, usize, f64)], cols, part: &str| {
            let mut m = Sparse::from_triplets(&s, 2, cols, a).unwrap();
            match m.incomplete_lu(order) {
                Err(Error::InvalidSystem(why)) => assert!(why.contains(part), "{why}"),
                r => panic!("expected an error about {part:?}, got {r:?}"),
            }
            m
        };
        fails(&[(0, 0, 1.0)], 3, "2x3");
        fails(
            &[(0, 0, 1.0), (1, 0, 1.0)],
            2,
            "element 1 of the diagonal is not stored",
        );
        fails(
            &[(0, 0, 1.0), (0, 1, 1.0), (1, 0, 1.0), (1, 1, 1.0)],
            2,
            "element 1 of the diagonal becomes 0",
        );
        // The solvers still work.
        let mut m = fails(
            &[(0, 0, 0.0), (0, 1, 1.0), (1, 0, 1.0), (1, 1, 1.0)],
            2,
            "becomes 0",
        );
        let mut x = Buffer::zeroed(&s, 2).unwrap();
        assert!(bicgstab(&mut m, &b, &mut x, 1e-9, 20).unwrap().converged);
        let x = s.read(&x).unwrap();
        assert!(
            (x[0] - 1.0).abs() < 1e-8 && (x[1] - 2.0).abs() < 1e-8,
            "{x:?}"
        );
    }
}

type Solver<T> =
    fn(&mut Sparse<'_, T>, &Buffer<T>, &mut Buffer<T>, f64, usize) -> hpc::Result<Solved>;

/// `flow` with a positive diagonal, which multigrid needs.
fn upright_flow<T: Num>(n: usize) -> Triplets<T> {
    let sign = |r| if r % 7 == 3 { -1.0 } else { 1.0 };
    let all = flow::<T>(n, 1.0).into_iter();
    all.map(|(r, c, v)| (r, c, T::of(sign(r) * v.f64())))
        .collect()
}

fn solves_with_multigrid<T: Num>(tolerance: f64) {
    let s = stream();
    type System<T> = fn(usize) -> Triplets<T>;
    // The most steps to take, for all sizes.
    let cases: [(System<T>, Solver<T>, usize); 4] = [
        (|n| heat(n, false), conjugate_gradient, 28),
        (|n| heat(n, true), conjugate_gradient, 45),
        (|n| heat(n, true), bicgstab, 28),
        (upright_flow, bicgstab, 28),
    ];
    for (case, (system, solver, most)) in cases.into_iter().enumerate() {
        for n in [3, 12, 24, 40] {
            let (a, size) = (system(n), n * n * n);
            let mut m = Sparse::from_triplets(&s, size, size, &a).unwrap();
            let b = Random(3).vector::<T>(size);
            let gb = Buffer::from_slice(&s, &b).unwrap();
            m.incomplete_lu(Order::Colored).unwrap(); // gets replaced
            m.multigrid().unwrap();
            let mut x = Buffer::zeroed(&s, size).unwrap();
            let end = solver(&mut m, &gb, &mut x, tolerance, 200).unwrap();
            assert!(end.converged && end.steps <= most, "{case}, {n}: {end:?}");
            let real = residual(&a, &s.read(&x).unwrap(), &b);
            assert!(real <= tolerance * 1.1, "{case}, {n}: {end:?}, but {real}");
        }
    }
}

#[test]
fn solves_with_multigrid_f32() {
    solves_with_multigrid::<f32>(1e-4);
}

#[test]
fn solves_with_multigrid_f64() {
    solves_with_multigrid::<f64>(1e-10);
}

/// Systems without a grid, and with parts that multigrid has to leave alone.
#[test]
fn multigrid_takes_any_shape() {
    let s = stream();
    let mut random = Random(8);
    let n = 20_000;
    // A network, where each node has links to some others, most of them nearby. One of them
    // is linked to many.
    let mut network: Triplets<f64> = Vec::new();
    for i in 1..n {
        for far in [i.min(50), i.min(50), i] {
            let j = if i % 40 == 0 {
                0
            } else {
                i - 1 - random.below(far)
            };
            if i != j {
                let v = 1.5 + random.value::<f64>();
                network.extend([(i, i, v), (j, j, v), (i, j, -v), (j, i, -v)]);
            }
        }
    }
    network.extend((0..n).map(|i| (i, i, 1e-3)));
    let diagonal: Triplets<f64> = (0..n).map(|i| (i, i, 1.0 + (i % 7) as f64)).collect();
    // Some rows are only linked to others by very little.
    let mut apart = heat::<f64>(20, false);
    apart.extend((8000..n).flat_map(|i| [(i, i, 3.0), (i, i - 8000, -1e-9), (i - 8000, i, -1e-9)]));
    let one = vec![(0, 0, 4.0)];
    let cases = [(n, network), (n, diagonal), (n, apart), (1, one)];
    for (case, (n, a)) in cases.into_iter().enumerate() {
        let b = random.vector::<f64>(n);
        // Extreme values must not matter, although multigrid uses `f32`.
        for (of_a, of_b) in [(1.0, 1.0), (1e-90, 1e60), (1e70, 1e-80)] {
            let a: Triplets<f64> = a.iter().map(|&(r, c, v)| (r, c, v * of_a)).collect();
            let b: Vec<f64> = b.iter().map(|v| v * of_b).collect();
            let mut m = Sparse::from_triplets(&s, n, n, &a).unwrap();
            m.multigrid().unwrap();
            let gb = Buffer::from_slice(&s, &b).unwrap();
            for solver in [conjugate_gradient, bicgstab] as [Solver<f64>; 2] {
                let mut x = Buffer::zeroed(&s, n).unwrap();
                let end = solver(&mut m, &gb, &mut x, 1e-9, 60).unwrap();
                assert!(end.converged, "{case}, {of_a:e}, {of_b:e}: {end:?}");
            }
        }
    }
}

#[test]
fn multigrid_can_fail() {
    let s = stream();
    let fails = |cols, a: &[(usize, usize, f64)], part: &str| {
        let mut m = Sparse::from_triplets(&s, 2, cols, a).unwrap();
        match m.multigrid() {
            Err(Error::InvalidSystem(why)) => assert!(why.contains(part), "{why}"),
            r => panic!("expected an error about {part:?}, got {r:?}"),
        }
    };
    fails(3, &[(0, 0, 1.0)], "2x3");
    fails(2, &[(0, 0, 1.0), (1, 1, -1.0)], "positive");
    fails(2, &[(0, 0, 1.0), (0, 1, 1.0)], "positive");
    fails(2, &[(0, 0, 1.0), (1, 1, 1.0), (0, 1, f64::NAN)], "finite");

    // Only positive for some directions, which the solver has to notice.
    let mut m = Sparse::from_triplets(
        &s,
        2,
        2,
        &[(0, 0, 1.0), (0, 1, 3.0), (1, 0, 3.0), (1, 1, 1.0)],
    )
    .unwrap();
    m.multigrid().unwrap();
    let b = Buffer::from_slice(&s, &[1.0, -1.0]).unwrap();
    let mut x = Buffer::zeroed(&s, 2).unwrap();
    let end = conjugate_gradient(&mut m, &b, &mut x, 1e-9, 50);
    assert!(
        !matches!(end, Ok(Solved { converged: true, residual, .. }) if residual > 1e-9),
        "{end:?}"
    );
}

/// The arrays for `from_csr`, for elements at different places.
fn csr<T: Num>(rows: usize, a: &Triplets<T>) -> (Vec<i32>, Vec<i32>, Vec<T>) {
    let mut a = a.clone();
    a.sort_by_key(|e| (e.0, e.1));
    let mut offsets = vec![0; rows + 1];
    a.iter().for_each(|e| offsets[e.0 + 1] += 1);
    (0..rows).for_each(|r| offsets[r + 1] += offsets[r]);
    let columns = a.iter().map(|e| e.1 as i32).collect();
    (offsets, columns, a.iter().map(|e| e.2).collect())
}

/// After new values, everything has to be exactly like for a new matrix.
fn new_values<T: Num>() {
    let s = stream();
    let mut random = Random(77);
    for (rows, cols, per_row) in [(1, 1, 1), (40, 70, 3), (900, 900, 5), (3000, 20, 2)] {
        let mut a: Triplets<T> = (0..rows)
            .flat_map(|r| (0..per_row).map(move |k| (r, (r * 13 + k * k * 7) % cols)))
            .map(|(r, c)| (r, c, T::of(1.0)))
            .collect();
        a.sort_by_key(|e| (e.0, e.1));
        a.dedup_by_key(|e| (e.0, e.1));
        let (offsets, columns, old) = csr(rows, &a);
        let mut m = Sparse::from_csr(&s, cols, &offsets, &columns, &old).unwrap();
        let x = Buffer::from_slice(&s, &random.vector::<T>(cols)).unwrap();
        let y = Buffer::from_slice(&s, &random.vector::<T>(rows)).unwrap();
        let products = |m: &mut Sparse<'_, T>| {
            let mut ax = Buffer::zeroed(&s, rows).unwrap();
            m.multiply(T::of(1.0), &x, T::of(0.0), &mut ax).unwrap();
            let mut ay = Buffer::zeroed(&s, cols).unwrap();
            m.multiply_transposed(T::of(1.0), &y, T::of(0.0), &mut ay)
                .unwrap();
            (s.read(&ax).unwrap(), s.read(&ay).unwrap())
        };
        products(&mut m); // so that there is something to keep
        for way in 0..3 {
            let values = random.vector::<T>(old.len());
            let mut new = Sparse::from_csr(&s, cols, &offsets, &columns, &values).unwrap();
            match way {
                0 => m.set_values(&values).unwrap(),
                1 => {
                    let values = Buffer::from_slice(&s, &values).unwrap();
                    m.set_values_from(&values).unwrap();
                }
                _ => {
                    // In two parts for each place, backwards.
                    let half = |v: &T| T::of(v.f64() / 2.0);
                    let halves = a.iter().zip(&values).map(|(e, v)| (e.0, e.1, half(v)));
                    let halves: Triplets<T> = halves.clone().chain(halves).rev().collect();
                    m.set_triplets(&halves).unwrap();
                }
            }
            let (got, expected) = (products(&mut m), products(&mut new));
            assert_eq!(got.0, expected.0, "{rows}x{cols}, {way}");
            for (g, e) in got.1.iter().zip(&expected.1) {
                // The order of additions can differ for the transpose.
                let error = (g.f64() - e.f64()).abs();
                assert!(error < 1e4 * <T as Num>::EPS, "{rows}x{cols}, {way}");
            }
        }
    }
}

#[test]
fn new_values_f32() {
    new_values::<f32>();
}

#[test]
fn new_values_f64() {
    new_values::<f64>();
}

#[test]
fn refreshing_works() {
    let s = stream();
    let (n, size) = (20, 20 * 20 * 20);
    let b = Random(3).vector::<f64>(size);
    let gb = Buffer::from_slice(&s, &b).unwrap();
    let run = |m: &mut Sparse<'_, f64>, solver: Solver<f64>| {
        let mut x = Buffer::zeroed(&s, size).unwrap();
        let end = solver(m, &gb, &mut x, 1e-10, 500).unwrap();
        assert!(end.converged, "{end:?}");
        (end.steps, s.read(&x).unwrap())
    };
    type Setup = fn(&mut Sparse<'_, f64>) -> hpc::Result<()>;
    let setups: [(&str, Setup); 4] = [
        ("diagonal", |_| Ok(())),
        ("original", |m| m.incomplete_lu(Order::Original)),
        ("colored", |m| m.incomplete_lu(Order::Colored)),
        ("multigrid", |m| m.multigrid()),
    ];
    // The same places each, with other values.
    let pairs: [(_, _, Solver<f64>); 2] = [
        (heat(n, false), heat(n, true), conjugate_gradient),
        (upright_flow(n), heat(n, true), bicgstab),
    ];
    for (case, (old, new, solver)) in pairs.into_iter().enumerate() {
        let ((offsets, columns, old), new) = (csr(size, &old), csr(size, &new).2);
        for (name, setup) in setups {
            let mut fresh = Sparse::from_csr(&s, size, &offsets, &columns, &new).unwrap();
            setup(&mut fresh).unwrap();
            let expected = run(&mut fresh, solver);
            let mut m = Sparse::from_csr(&s, size, &offsets, &columns, &old).unwrap();
            setup(&mut m).unwrap();
            let before = run(&mut m, solver);
            for round in 0..2 {
                m.set_values(&new).unwrap();
                m.refresh().unwrap();
                let got = run(&mut m, solver); // converges in any case
                if name == "multigrid" {
                    // This keeps something from the old values, which are very different
                    // here, so only a new setup is as good. See below for smaller changes.
                    m.multigrid().unwrap();
                    assert!(run(&mut m, solver) == expected, "{case}, {round}");
                    m.set_values(&old).unwrap();
                    m.multigrid().unwrap();
                } else {
                    assert!(
                        got == expected,
                        "{case}, {name}, {round}: {}, {}",
                        got.0,
                        expected.0
                    );
                }
                m.set_values(&old).unwrap();
                m.refresh().unwrap();
                let back = run(&mut m, solver);
                if name == "multigrid" {
                    // The setup is on the CPU and refreshing on the GPU, which round differently.
                    let apart = back.1.iter().zip(&before.1).map(|(a, b)| (a - b).abs());
                    let apart = apart.fold(0.0, f64::max);
                    assert!(
                        back.0.abs_diff(before.0) <= 1 && apart < 1e-7,
                        "{case}, {round}: {} steps instead of {}, {apart:e}",
                        back.0,
                        before.0
                    );
                } else {
                    assert!(back == before, "{case}, {name}, {round}: back again");
                }
            }
            // Up to 3 times the old values, different from place to place.
            let mixed: Vec<f64> = old.iter().zip(&new).map(|(o, n)| o + 0.002 * n).collect();
            m.set_values(&mixed).unwrap();
            m.refresh().unwrap();
            let refreshed = run(&mut m, solver).0;
            setup(&mut m).unwrap();
            let again = run(&mut m, solver).0;
            assert!(
                refreshed <= again + again / 4,
                "{case}, {name}: {refreshed}, {again}"
            );
            m.set_values(&old).unwrap();
            m.refresh().unwrap();
            // It also has to work without refreshing, if little changes.
            let near: Vec<f64> = old.iter().map(|v| v * 1.01).collect();
            m.set_values(&near).unwrap();
            assert!(run(&mut m, solver).0 <= before.0 + 2, "{case}, {name}");
        }
    }
}

#[test]
fn new_values_can_be_wrong() {
    let s = stream();
    let good = [2.0, -1.0, -1.0, 2.0];
    let mut m = Sparse::from_csr(&s, 2, &[0, 2, 4], &[0, 1, 0, 1], &good).unwrap();
    let mut thin = Sparse::from_triplets(&s, 2, 2, &[(0, 0, 1.0), (1, 1, 1.0)]).unwrap();
    let fails = |r: hpc::Result<()>, part: &str| match r {
        Err(Error::InvalidSystem(why)) => assert!(why.contains(part), "{why}"),
        r => panic!("expected an error about {part:?}, got {r:?}"),
    };
    fails(m.set_values(&[1.0; 3]), "4 elements");
    fails(m.set_values_from(&m2(&s)), "4 elements");
    fails(thin.set_triplets(&[(0, 0, 5.0), (0, 1, 1.0)]), "(0, 1)");
    fails(thin.set_triplets(&[(2, 0, 5.0)]), "(2, 0)");

    let b = Buffer::from_slice(&s, &[0.0, 3.0]).unwrap();
    let solve = |m: &mut Sparse<'_, f64>, solver: Solver<f64>| {
        let mut x = m2(&s);
        solver(m, &b, &mut x, 1e-9, 20).map(|end| (end.converged, s.read(&x).unwrap()))
    };
    let right = |m: &mut Sparse<'_, f64>| {
        let (converged, x) = solve(m, conjugate_gradient).unwrap();
        assert!(
            converged && (x[0] - 1.0).abs() < 1e-8 && (x[1] - 2.0).abs() < 1e-8,
            "{x:?}"
        );
    };
    right(&mut m); // nothing changed
    let negative = good.map(|v| -v);
    m.multigrid().unwrap();
    m.set_values(&negative).unwrap();
    fails(
        solve(&mut m, conjugate_gradient).map(|_| ()),
        "positive definite",
    );
    m.refresh().unwrap();
    assert!(solve(&mut m, bicgstab).unwrap().0);
    m.set_values(&[2.0, -1.0, -1.0, -2.0]).unwrap();
    fails(m.refresh(), "positive");
    m.refresh().unwrap(); // nothing is left to refresh
    assert!(solve(&mut m, bicgstab).unwrap().0);
    m.set_values(&good).unwrap();
    right(&mut m);
    m.multigrid().unwrap();
    m.set_values(&[2.0, -1.0, -1.0, f64::INFINITY]).unwrap();
    fails(m.refresh(), "finite");
    for order in ORDERS {
        m.set_values(&good).unwrap();
        m.incomplete_lu(order).unwrap();
        m.set_values(&[1.0; 4]).unwrap();
        fails(m.refresh(), "becomes 0");
        m.set_values(&good).unwrap();
        right(&mut m);
    }
}

fn gmres_solves_flow<T: Num>(tolerance: f64) {
    let s = stream();
    for (n, spread) in [
        (1, 1.0),
        (2, 1.0),
        (12, 0.0),
        (12, 0.1),
        (30, 0.01),
        (30, 10.0),
    ] {
        let a = flow::<T>(n, spread);
        let size = n * n * n;
        let mut m = Sparse::from_triplets(&s, size, size, &a).unwrap();
        let b = Random(3).vector::<T>(size);
        let gb = Buffer::from_slice(&s, &b).unwrap();
        for (restart, order) in [
            (50, None),
            (7, Some(Order::Colored)),
            (50, Some(Order::Original)),
        ] {
            if let Some(order) = order {
                m.incomplete_lu(order).unwrap();
            }
            let mut x = Buffer::zeroed(&s, size).unwrap();
            let end = gmres(&mut m, &gb, &mut x, tolerance, 1000, restart).unwrap();
            let real = residual(&a, &s.read(&x).unwrap(), &b);
            assert!(
                end.converged && real <= tolerance * 1.1,
                "{n} {spread} {restart} {order:?}: {end:?}, {real}"
            );
        }
    }
}

#[test]
fn gmres_solves_flow_f32() {
    gmres_solves_flow::<f32>(1e-5);
}

#[test]
fn gmres_solves_flow_f64() {
    gmres_solves_flow::<f64>(1e-11);
}

#[test]
fn gmres_works_with_multigrid() {
    let s = stream();
    let (n, size) = (30, 30 * 30 * 30);
    let a = heat::<f64>(n, true);
    let mut m = Sparse::from_triplets(&s, size, size, &a).unwrap();
    let b = Random(3).vector::<f64>(size);
    let gb = Buffer::from_slice(&s, &b).unwrap();
    m.multigrid().unwrap();
    let mut x = Buffer::zeroed(&s, size).unwrap();
    let end = gmres(&mut m, &gb, &mut x, 1e-11, 200, 30).unwrap();
    let real = residual(&a, &s.read(&x).unwrap(), &b);
    assert!(
        end.converged && end.steps < 60 && real < 1.1e-11,
        "{end:?}, {real}"
    );
}

/// The systems of `hard_systems_do_no_harm`. Without starting again, more steps are never worse,
/// and as many steps as unknowns are enough if there is a solution.
#[test]
fn gmres_solves_hard_systems() {
    let s = stream();
    let mut random = Random(11);
    let mut solved = [0; 2];
    for case in 0..60 {
        let n = [1, 2, 5, 40, 300][case % 5];
        let len = random.below(6 * n) + n;
        let mut a: Triplets<f64> = (0..len)
            .map(|_| (random.below(n), random.below(n), random.value()))
            .collect();
        if case % 2 == 0 {
            a.extend((0..n).map(|i| (i, i, 2.0)));
        }
        let mut m = Sparse::from_triplets(&s, n, n, &a).unwrap();
        let (b, start) = (random.vector::<f64>(n), random.vector::<f64>(n));
        let gb = Buffer::from_slice(&s, &b).unwrap();
        let mut before = residual(&a, &start, &b);
        for steps in [0, 1, 7, 50, 400] {
            let mut x = Buffer::from_slice(&s, &start).unwrap();
            let end = gmres(&mut m, &gb, &mut x, 1e-8, steps, n).unwrap();
            let real = residual(&a, &s.read(&x).unwrap(), &b);
            assert!(end.steps <= steps && end.converged == (end.residual <= 1e-8));
            assert!(
                (real - end.residual).abs() <= 1e-9 * real + 1e-11,
                "{case}: {end:?}, {real}"
            );
            assert!(
                real <= before * (1.0 + 1e-9) || end.converged,
                "{case}: {real}, {before}"
            );
            before = real;
            if steps == 400 {
                let mut x = Buffer::from_slice(&s, &start).unwrap();
                let other = bicgstab(&mut m, &gb, &mut x, 1e-8, steps).unwrap();
                assert!(
                    end.converged || !other.converged,
                    "{case}: {end:?}, {other:?}"
                );
                solved[0] += usize::from(end.converged);
                solved[1] += usize::from(other.converged);
            }
        }
    }
    println!("solved: {solved:?}");
    assert!(solved[0] > solved[1], "{solved:?}");
}

#[test]
fn gmres_stops_when_it_has_to() {
    let s = stream();
    let solve = |a: &[(usize, usize, f64)], b: &[f64], tolerance| {
        let mut m = Sparse::from_triplets(&s, 2, 2, a).unwrap();
        let b = Buffer::from_slice(&s, b).unwrap();
        let mut x = Buffer::zeroed(&s, 2).unwrap();
        let end = gmres(&mut m, &b, &mut x, tolerance, 100, 30).unwrap();
        (end, s.read(&x).unwrap())
    };
    // A quarter turn, for which `bicgstab` can not even start.
    let (end, x) = solve(&[(0, 1, 1.0), (1, 0, -1.0)], &[1.0, 2.0], 1e-12);
    assert!(end.converged && end.steps == 2, "{end:?}");
    assert!(
        (x[0] + 2.0).abs() < 1e-12 && (x[1] - 1.0).abs() < 1e-12,
        "{x:?}"
    );
    // No solution at all.
    let (end, x) = solve(&[(0, 0, 1.0)], &[1.0, 1.0], 1e-9);
    assert!(
        !end.converged && (end.residual - 0.5f64.sqrt()).abs() < 1e-9,
        "{end:?}, {x:?}"
    );
    // Nothing to gain.
    let (end, x) = solve(&[(0, 0, 1.0)], &[0.0, 1.0], 1e-9);
    assert!(
        !end.converged && end.residual == 1.0 && x == [0.0; 2],
        "{end:?}, {x:?}"
    );
    // Not a number.
    let (end, x) = solve(&[(0, 0, f64::NAN), (1, 1, 1.0)], &[1.0, 1.0], 1e-9);
    assert!(!end.converged, "{end:?}, {x:?}");
    let mut m = Sparse::from_triplets(&s, 2, 2, &[(0, 0, 1.0)]).unwrap();
    let (b, mut x) = (m2(&s), m2(&s));
    assert!(matches!(
        gmres(&mut m, &b, &mut x, 0.1, 9, 0),
        Err(Error::InvalidSystem(_))
    ));
}

/// Opposite signs across a small diagonal, where `bicgstab` fails.
#[test]
fn gmres_solves_what_bicgstab_can_not() {
    let s = stream();
    let (m, n) = (100, 100 * 100);
    let mut random = Random(5);
    let mut a: Triplets<f64> = Vec::new();
    for i in 0..n {
        a.push((i, i, 0.1));
        for (near, other) in [(i % m + 1 < m, i + 1), (i + m < n, i + m)] {
            if near {
                let v = 1.0 + 0.5 * random.value::<f64>();
                a.extend([(i, other, v), (other, i, -v)]);
            }
        }
    }
    let mut matrix = Sparse::from_triplets(&s, n, n, &a).unwrap();
    let b = random.vector::<f64>(n);
    let gb = Buffer::from_slice(&s, &b).unwrap();
    let mut x = Buffer::zeroed(&s, n).unwrap();
    let end = bicgstab(&mut matrix, &gb, &mut x, 1e-8, 2000).unwrap();
    assert!(!end.converged, "{end:?}");
    let mut x = Buffer::zeroed(&s, n).unwrap();
    let end = gmres(&mut matrix, &gb, &mut x, 1e-8, 2000, 30).unwrap();
    let real = residual(&a, &s.read(&x).unwrap(), &b);
    assert!(end.converged && real < 1.1e-8, "{end:?}, {real}");
}

/// Turning all signs around must not change anything.
#[test]
fn multigrid_takes_negative_matrices() {
    let s = stream();
    let (n, size) = (20, 20 * 20 * 20);
    let b = Buffer::from_slice(&s, &Random(3).vector::<f64>(size)).unwrap();
    for a in [heat::<f64>(n, true), upright_flow(n)] {
        let negated: Triplets<f64> = a.iter().map(|&(r, c, v)| (r, c, -v)).collect();
        let mut m = Sparse::from_triplets(&s, size, size, &a).unwrap();
        m.multigrid().unwrap();
        let run = |m: &mut Sparse<'_, f64>| {
            let mut x = Buffer::zeroed(&s, size).unwrap();
            let end = bicgstab(m, &b, &mut x, 1e-10, 100).unwrap();
            assert!(end.converged, "{end:?}");
            end.steps
        };
        let right = run(&mut m);
        let mut new = Sparse::from_triplets(&s, size, size, &negated).unwrap();
        new.multigrid().unwrap();
        assert!(run(&mut new).abs_diff(right) <= 1);
        // Also when the sign changes later.
        for a in [&negated, &a, &negated] {
            m.set_triplets(a).unwrap();
            m.refresh().unwrap();
            assert!(run(&mut m).abs_diff(right) <= 1);
        }
        let mut x = Buffer::zeroed(&s, size).unwrap();
        let end = gmres(&mut m, &b, &mut x, 1e-10, 100, 50).unwrap();
        assert!(end.converged, "{end:?}");
        assert!(conjugate_gradient(&mut m, &b, &mut x, 1e-10, 100).is_err());
    }
}
