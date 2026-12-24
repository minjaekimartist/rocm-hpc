//! The lowest eigenvalues of sparse matrices, against known ones and the dense solver. Needs a
//! discrete AMD GPU. Run with `cargo test --features hipsparse,rocsolver`.
#![cfg(all(feature = "hipsparse", feature = "rocsolver"))]

use hpc::{
    Buffer, Device, Error, Stream,
    blas::{Blas, Float, MatMut},
    solver,
    sparse::{Complex, Field, Order, Sparse, lowest_eigenvectors},
};
use std::f64::consts::PI;

type C = Complex<f64>;
type Triplets = Vec<(usize, usize, C)>;

trait Num: Field + solver::Field + Float<Real: Field + Into<f64>> {
    const EPS: f64;
    fn of(x: C) -> Self;
    fn c(self) -> C;
}
macro_rules! num {
    ($t:ty, $eps:expr, |$x:ident| $of:expr, |$y:ident| $c:expr) => {
        impl Num for $t {
            const EPS: f64 = $eps as f64;
            fn of($x: C) -> Self {
                $of
            }
            fn c(self) -> C {
                let $y = self;
                $c
            }
        }
    };
}
num!(f32, f32::EPSILON, |x| x.re as f32, |x| C::new(
    x.into(),
    0.0
));
num!(f64, f64::EPSILON, |x| x.re, |x| C::new(x, 0.0));
num!(
    Complex<f32>,
    f32::EPSILON,
    |x| Complex::new(x.re as f32, x.im as f32),
    |x| C::new(x.re.into(), x.im.into())
);
num!(C, f64::EPSILON, |x| x, |x| x);

fn stream() -> Stream {
    Stream::new(Device::first_discrete().unwrap()).unwrap()
}

/// Repeatable numbers in 0..1.
struct Random(u64);
impl Random {
    fn next(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 32) as f64 / (1u64 << 32) as f64
    }
}

/// -Δu on a grid of n x m points, with a magnetic field if `turn` is not 0.
fn grid(n: usize, m: usize, turn: f64) -> Triplets {
    let mut a = Vec::new();
    for i in 0..n * m {
        a.push((i, i, C::new(4.0, 0.0)));
        let phase = C::from_polar(1.0, turn * (i / n) as f64);
        if i % n + 1 < n {
            a.push((i, i + 1, -phase));
            a.push((i + 1, i, -phase.conj()));
        }
        if i / n + 1 < m {
            a.push((i, i + n, -C::ONE));
            a.push((i + n, i, -C::ONE));
        }
    }
    a
}

/// The eigenvalues of `grid` without a field.
fn grid_values(n: usize, m: usize) -> Vec<f64> {
    let wave = |i: usize, n: usize| 2.0 - 2.0 * (PI * (i + 1) as f64 / (n + 1) as f64).cos();
    let mut all: Vec<f64> = (0..n * m)
        .map(|i| wave(i % n, n) + wave(i / n, m))
        .collect();
    all.sort_by(f64::total_cmp);
    all
}

#[derive(Debug, Clone, Copy)]
enum With {
    Diagonal,
    Lu,
    Multigrid,
}

/// Finds the lowest eigenvalues, and compares everything with `expected` and the CPU. Returns
/// the number of steps.
fn check<T: Num>(
    what: &str,
    n: usize,
    a: &Triplets,
    with: With,
    tolerance: f64,
    expected: &[f64],
) -> usize {
    let s = stream();
    let mut blas = Blas::new(&s).unwrap();
    let elements: Vec<_> = a.iter().map(|&(r, c, v)| (r, c, T::of(v))).collect();
    let mut m = Sparse::from_triplets(&s, n, n, &elements).unwrap();
    match with {
        With::Diagonal => {}
        With::Lu => m.incomplete_lu(Order::Colored).unwrap(),
        With::Multigrid => m.multigrid().unwrap(),
    }
    let count = expected.len();
    let end = lowest_eigenvectors(&mut blas, &mut m, count, tolerance, 600).unwrap();
    let what = format!("{what} {with:?} n={n} count={count} steps={}", end.steps);
    assert!(
        end.converged,
        "{what}: {:?} {:?}",
        end.values, end.residuals
    );
    let mut rows = vec![0.0; n];
    a.iter().for_each(|&(r, _, v)| rows[r] += v.norm());
    let size = rows.iter().copied().fold(0.0, f64::max);
    let v: Vec<C> = s
        .read(&end.vectors)
        .unwrap()
        .iter()
        .map(|v| v.c())
        .collect();
    let v: Vec<&[C]> = v.chunks(n).collect();
    let dot = |x: &[C], y: &[C]| x.iter().zip(y).map(|(x, y)| x.conj() * y).sum::<C>();
    let rounding = 40.0 * <T as Num>::EPS * size;
    for j in 0..count {
        let value = end.values[j];
        let mut r: Vec<C> = v[j].iter().map(|v| -value * v).collect();
        a.iter()
            .for_each(|&(i, k, e)| r[i] += T::of(e).c() * v[j][k]);
        let real = dot(&r, &r).re.sqrt();
        let allowed = (tolerance * value.abs()).max(rounding);
        assert!(
            real <= 1.1 * allowed + rounding,
            "{what} [{j}]: residual {real}"
        );
        assert!(
            (real - end.residuals[j]).abs() <= rounding,
            "{what} [{j}]: {real}, not {}",
            end.residuals[j]
        );
        let off = (value - expected[j]).abs();
        assert!(
            off <= allowed + rounding,
            "{what} [{j}]: {value}, not {}",
            expected[j]
        );
        for i in 0..=j {
            let e = dot(v[i], v[j]) - if i == j { C::ONE } else { C::ZERO };
            assert!(
                e.norm() <= 100.0 * <T as Num>::EPS,
                "{what} [{i}, {j}]: {e}"
            );
        }
    }
    println!("{what}");
    end.steps
}

/// From the dense solver.
fn dense<T: Num>(n: usize, a: &Triplets) -> Vec<f64> {
    let s = stream();
    let mut blas = Blas::new(&s).unwrap();
    let mut full = vec![C::ZERO; n * n];
    a.iter().for_each(|&(r, c, v)| full[r + c * n] += v);
    let full: Vec<T> = full.iter().map(|&v| T::of(v)).collect();
    let mut full = Buffer::from_slice(&s, &full).unwrap();
    let values = solver::eigenvalues(&mut blas, MatMut::new(&mut full, n, n).unwrap()).unwrap();
    s.read(&values)
        .unwrap()
        .into_iter()
        .map(Into::into)
        .collect()
}

/// A Hermitian matrix with a few elements in each row, and eigenvalues on both sides of 0.
fn random(n: usize) -> Triplets {
    let mut r = Random(n as u64);
    let mut a = Vec::new();
    for i in 0..n {
        a.push((i, i, C::new(4.0 * r.next() - 2.0, 0.0)));
        for _ in 0..3 {
            let j = (r.next() * n as f64) as usize;
            if j != i {
                let v = C::new(r.next() - 0.5, r.next() - 0.5);
                a.push((i, j, v));
                a.push((j, i, v.conj()));
            }
        }
    }
    a
}

fn finds<T: Num>(tolerance: f64) {
    // Squares have the same eigenvalues several times.
    for (n, m) in [(40, 40), (70, 31)] {
        let (a, expected) = (grid(n, m, 0.0), grid_values(n, m));
        for with in [With::Diagonal, With::Lu, With::Multigrid] {
            for count in [1, 6, 15] {
                check::<T>("grid", n * m, &a, with, tolerance, &expected[..count]);
            }
        }
    }
}

#[test]
fn finds_f32() {
    finds::<f32>(1e-3);
}

#[test]
fn finds_f64() {
    finds::<f64>(1e-9);
}

#[test]
fn finds_c32() {
    finds::<Complex<f32>>(1e-3);
}

#[test]
fn finds_c64() {
    finds::<C>(1e-9);
    // Levels of a particle in a magnetic field are close together.
    let a = grid(25, 24, 0.1);
    let expected = dense::<C>(600, &a);
    for with in [With::Diagonal, With::Lu, With::Multigrid] {
        check::<C>("magnet", 600, &a, with, 1e-9, &expected[..8]);
    }
}

#[test]
fn takes_any_symmetric_matrix() {
    for n in [1, 2, 3, 5, 9, 14, 30, 300] {
        let a = random(n);
        let real: Triplets = a.iter().map(|&(r, c, v)| (r, c, v.re.into())).collect();
        let (values, reals) = (dense::<C>(n, &a), dense::<f64>(n, &real));
        for count in [1, 2, 5, 9, 30] {
            if count <= n {
                check::<C>("random", n, &a, With::Diagonal, 1e-8, &values[..count]);
                check::<f64>("random", n, &real, With::Diagonal, 1e-8, &reals[..count]);
            }
        }
    }
    // Nothing at all, the identity, and only a diagonal.
    let n = 200;
    check::<f64>("zero", n, &vec![], With::Diagonal, 1e-8, &[0.0; 5]);
    let one = (0..n).map(|i| (i, i, C::ONE)).collect();
    check::<f64>("one", n, &one, With::Diagonal, 1e-8, &[1.0; 5]);
    let rising = (0..n)
        .map(|i| (i, i, C::new(i as f64 - 3.0, 0.0)))
        .collect();
    check::<f64>(
        "rising",
        n,
        &rising,
        With::Diagonal,
        1e-8,
        &[-3.0, -2.0, -1.0, 0.0, 1.0],
    );
}

/// Squares of these are too small or too large for `f32`.
#[test]
fn extreme_sizes() {
    let expected = grid_values(20, 21);
    for size in [1e-25, 1e25] {
        let a: Triplets = grid(20, 21, 0.0)
            .iter()
            .map(|&(r, c, v)| (r, c, v * size))
            .collect();
        let expected: Vec<f64> = expected[..5].iter().map(|v| v * size).collect();
        for with in [With::Diagonal, With::Lu] {
            check::<f32>("small", 420, &a, with, 1e-3, &expected);
            check::<Complex<f32>>("small", 420, &a, with, 1e-3, &expected);
        }
    }
}

#[test]
fn multigrid_keeps_steps_low() {
    let steps = [50, 200].map(|n| {
        let expected = &grid_values(n, n)[..5];
        check::<f64>(
            "fine",
            n * n,
            &grid(n, n, 0.0),
            With::Multigrid,
            1e-7,
            expected,
        )
    });
    assert!(steps[1] <= 25, "{steps:?}");
}

#[test]
fn says_when_it_stops_early() {
    let s = stream();
    let mut blas = Blas::new(&s).unwrap();
    let a: Vec<_> = grid(60, 60, 0.0)
        .iter()
        .map(|&(r, c, v)| (r, c, v.re))
        .collect();
    let mut a = Sparse::from_triplets(&s, 3600, 3600, &a).unwrap();
    let end = lowest_eigenvectors(&mut blas, &mut a, 3, 1e-10, 4).unwrap();
    assert!(!end.converged && end.steps == 4);
    // Never below the real ones.
    let real = grid_values(60, 60);
    assert!((0..3).all(|i| end.values[i] >= real[i] && end.residuals[i] > 0.0));
}

#[test]
fn misuse_is_an_error() {
    let (s, other) = (stream(), stream());
    let mut blas = Blas::new(&s).unwrap();
    let mut wrong = |a: &mut Sparse<f64>, count, tolerance| {
        let end = lowest_eigenvectors(&mut blas, a, count, tolerance, 10);
        assert!(matches!(end, Err(Error::InvalidSystem(_))), "{end:?}");
    };
    let one = [(0, 0, 1.0), (1, 1, 1.0)];
    let mut a = Sparse::from_triplets(&s, 2, 2, &one).unwrap();
    wrong(&mut a, 0, 1e-3);
    wrong(&mut a, 3, 1e-3);
    wrong(&mut a, 1, f64::NAN);
    wrong(&mut a, 1, -1.0);
    a.set_values(&[1.0, f64::NAN]).unwrap();
    wrong(&mut a, 1, 1e-3);
    wrong(&mut Sparse::from_triplets(&s, 2, 3, &one).unwrap(), 1, 1e-3);
    wrong(
        &mut Sparse::from_triplets(&other, 2, 2, &one).unwrap(),
        1,
        1e-3,
    );
}
