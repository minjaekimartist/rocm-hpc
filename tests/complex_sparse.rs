//! Sparse products and solutions with complex numbers, against the CPU. Needs a discrete AMD
//! GPU. Run with `cargo test --features hipsparse`.
#![cfg(feature = "hipsparse")]

use hpc::{
    Buffer, Device, Error, Stream,
    sparse::{Complex, Field, Order, Sparse, bicgstab, conjugate_gradient, gmres},
};
use std::f64::consts::PI;

type C = Complex<f64>;

trait Num: Field + std::fmt::Debug {
    const EPS: f64;
    fn of(x: C) -> Self;
    fn c(self) -> C;
}
impl Num for Complex<f32> {
    const EPS: f64 = f32::EPSILON as f64;
    fn of(x: C) -> Self {
        Complex::new(x.re as f32, x.im as f32)
    }
    fn c(self) -> C {
        C::new(self.re.into(), self.im.into())
    }
}
impl Num for C {
    const EPS: f64 = f64::EPSILON;
    fn of(x: C) -> Self {
        x
    }
    fn c(self) -> C {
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
    /// In -1..1.
    fn real(&mut self) -> f64 {
        self.below(1 << 24) as f64 / f64::from(1 << 23) - 1.0
    }
    fn value<T: Num>(&mut self) -> T {
        T::of(C::new(self.real(), self.real()))
    }
    fn vector<T: Num>(&mut self, n: usize) -> Vec<T> {
        (0..n).map(|_| self.value()).collect()
    }
}

type Triplets = Vec<(usize, usize, C)>;

fn sparse<'s, T: Num>(s: &'s Stream, n: usize, a: &Triplets) -> Sparse<'s, T> {
    let a: Vec<_> = a.iter().map(|&(r, c, v)| (r, c, T::of(v))).collect();
    Sparse::from_triplets(s, n, n, &a).unwrap()
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Op {
    Plain,
    Transposed,
    Conjugated,
}

fn products<T: Num>() {
    let s = stream();
    let mut random = Random(5);
    // Rows, columns, elements, and how many of these are in one row.
    for (rows, cols, len, long) in [
        (1, 1, 1, 0),
        (3, 5, 4, 0),
        (5, 3, 40, 0), // the same places several times
        (1, 1000, 300, 0),
        (1000, 1, 300, 0),
        (1000, 1000, 100, 0), // mostly empty rows
        (2000, 30000, 60000, 20000),
        (50000, 40000, 400000, 0),
    ] {
        let mut a: Vec<(usize, usize, T)> = (0..len)
            .map(|_| (random.below(rows), random.below(cols), random.value()))
            .collect();
        a.iter_mut().take(long).for_each(|e| e.0 = rows / 2);
        let mut m = Sparse::from_triplets(&s, rows, cols, &a).unwrap();
        let (zero, one, i) = (C::ZERO, C::ONE, C::I);
        for [alpha, beta] in [
            [one, zero],
            [one, one],
            [i * 0.5, C::new(2.0, -1.0)],
            [zero, i],
        ] {
            for op in [Op::Plain, Op::Transposed, Op::Conjugated] {
                let (n, k) = match op {
                    Op::Plain => (rows, cols),
                    _ => (cols, rows),
                };
                let x = random.vector::<T>(k);
                let mut y = random.vector::<T>(n);
                if beta == zero {
                    y.fill(T::of(C::new(0.0, f64::NAN))); // must not matter
                }
                let gx = Buffer::from_slice(&s, &x).unwrap();
                let mut gy = Buffer::from_slice(&s, &y).unwrap();
                let (al, be) = (T::of(alpha), T::of(beta));
                match op {
                    Op::Plain => m.multiply(al, &gx, be, &mut gy),
                    Op::Transposed => m.multiply_transposed(al, &gx, be, &mut gy),
                    Op::Conjugated => m.multiply_conjugate_transposed(al, &gx, be, &mut gy),
                }
                .unwrap();
                // With the sum of all sizes, which limits the rounding error.
                let start = |y: &T| match beta == zero {
                    true => (zero, 0.0),
                    false => (beta * y.c(), (beta * y.c()).norm()),
                };
                let mut expected: Vec<_> = y.iter().map(start).collect();
                for &(r, c, v) in &a {
                    let (r, c, v) = match op {
                        Op::Plain => (r, c, v.c()),
                        Op::Transposed => (c, r, v.c()),
                        Op::Conjugated => (c, r, v.c().conj()),
                    };
                    let v = alpha * v * x[c].c();
                    expected[r].0 += v;
                    expected[r].1 += v.norm();
                }
                for (j, (got, (e, size))) in s.read(&gy).unwrap().iter().zip(expected).enumerate() {
                    assert!(
                        (got.c() - e).norm() <= 40.0 * <T as Num>::EPS * size,
                        "{rows}x{cols}, {alpha} {beta} {op:?} [{j}]: {got:?}, not {e}"
                    );
                }
            }
        }
    }
}

#[test]
fn products_c32() {
    products::<Complex<f32>>();
}

#[test]
fn products_c64() {
    products::<C>();
}

/// The equation -Δu + shift * u on a grid of n x n points, where each step to the right
/// changes the phase by `turn` for each row, as in a magnetic field, and `flow` makes it
/// lopsided.
fn grid(n: usize, turn: f64, shift: C, flow: f64) -> Triplets {
    let mut a = Vec::new();
    for i in 0..n * n {
        let (x, y) = (i % n, i / n);
        a.push((i, i, 4.0 + flow + shift));
        let phase = C::from_polar(1.0, turn * y as f64);
        if x + 1 < n {
            a.push((i, i + 1, -phase));
            a.push((i + 1, i, -(1.0 + flow) * phase.conj()));
        }
        if y + 1 < n {
            a.push((i, i + n, -C::ONE));
            a.push((i + n, i, -C::ONE));
        }
    }
    a
}

/// The length of `b - a * x`, relative to that of `b`.
fn residual<T: Num>(a: &Triplets, x: &[T], b: &[T]) -> f64 {
    let mut r: Vec<C> = b.iter().map(|b| b.c()).collect();
    let length = |v: &[C]| v.iter().map(|v| v.norm_sqr()).sum::<f64>().sqrt();
    let size = length(&r);
    for &(row, c, v) in a {
        // As the GPU has it.
        r[row] -= T::of(v).c() * x[c].c();
    }
    length(&r) / size
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum With {
    Diagonal,
    Lu(Order),
    Multigrid,
}

/// The number of steps with each preconditioner.
fn solves<T: Num>(
    what: &str,
    n: usize,
    a: &Triplets,
    tolerance: f64,
    hermitian: bool,
) -> [usize; 4] {
    let s = stream();
    let mut m = sparse::<T>(&s, n, a);
    let b = Random(3).vector::<T>(n);
    let gb = Buffer::from_slice(&s, &b).unwrap();
    [
        With::Diagonal,
        With::Lu(Order::Original),
        With::Lu(Order::Colored),
        With::Multigrid,
    ]
    .map(|with| {
        match with {
            With::Diagonal => {}
            With::Lu(order) => m.incomplete_lu(order).unwrap(),
            With::Multigrid => m.multigrid().unwrap(),
        }
        let mut x = Buffer::zeroed(&s, n).unwrap();
        let end = match hermitian {
            true => conjugate_gradient(&mut m, &gb, &mut x, tolerance, 3000),
            false => bicgstab(&mut m, &gb, &mut x, tolerance, 3000),
        }
        .unwrap();
        let real = residual(a, &s.read(&x).unwrap(), &b);
        assert!(end.converged, "{what} {with:?}: {end:?}");
        assert!(real <= tolerance * 1.1, "{what} {with:?}: {real} {end:?}");
        end.steps
    })
}

fn solves_all<T: Num>(tolerance: f64) {
    let n = 60;
    let magnet = grid(n, 2.0 * PI / 40.0, C::ZERO, 0.0);
    let [plain, lu, colored, grids] = solves::<T>("magnet", n * n, &magnet, tolerance, true);
    assert!(lu < plain && colored < plain, "{plain} {lu} {colored}");
    let _ = grids; // see `multigrid`
    // Also with the solver for everything.
    solves::<T>("magnet, bicgstab", n * n, &magnet, tolerance, false);
    let damped = grid(n, 0.0, C::new(0.0, 0.3), 0.0);
    solves::<T>("damped", n * n, &damped, tolerance, false);
    let flow = grid(n, 0.1, C::new(0.0, -0.2), 3.0);
    let [plain, lu, ..] = solves::<T>("flow", n * n, &flow, tolerance, false);
    assert!(lu < plain, "{plain} {lu}");
}

#[test]
fn solves_c32() {
    solves_all::<Complex<f32>>(1e-4);
}

#[test]
fn solves_c64() {
    solves_all::<C>(1e-10);
}

#[test]
fn multigrid() {
    // Heat that comes and goes: the steps hardly grow with the size.
    for n in [50, 200] {
        let a = grid(n, 0.0, C::new(0.0, 0.01), 0.0);
        let [plain, .., grids] = solves::<C>("waves", n * n, &a, 1e-8, false);
        assert!(grids <= 25 && plain > 3 * grids, "{n}: {plain} {grids}");
    }
}

/// All of both factors is stored, so there is nothing left to do after one step.
#[test]
fn complete_lu_needs_one_step() {
    let s = stream();
    let n = 40;
    let mut random = Random(11);
    let mut a = Vec::new();
    for r in 0..n {
        for c in 0..n {
            let v: C = random.value();
            a.push((r, c, if r == c { v + C::new(0.0, 30.0) } else { v }));
        }
    }
    let b = random.vector::<C>(n);
    let gb = Buffer::from_slice(&s, &b).unwrap();
    for order in [Order::Original, Order::Colored] {
        let mut m = sparse::<C>(&s, n, &a);
        m.incomplete_lu(order).unwrap();
        let mut x = Buffer::zeroed(&s, n).unwrap();
        let end = bicgstab(&mut m, &gb, &mut x, 1e-12, 1).unwrap();
        assert!(end.converged, "{order:?}: {end:?}");
        assert!(residual(&a, &s.read(&x).unwrap(), &b) < 2e-12);
    }
}

/// New values give the same as a new matrix.
#[test]
fn new_values() {
    let s = stream();
    let n = 30;
    let (old, new) = (
        grid(n, 0.1, C::new(0.0, 0.1), 0.0),
        grid(n, 0.3, C::new(0.5, -0.4), 1.0),
    );
    let b = Buffer::from_slice(&s, &Random(3).vector::<C>(n * n)).unwrap();
    for with in [
        With::Diagonal,
        With::Lu(Order::Original),
        With::Lu(Order::Colored),
        With::Multigrid,
    ] {
        let prepare = |m: &mut Sparse<C>| match with {
            With::Diagonal => {}
            With::Lu(order) => m.incomplete_lu(order).unwrap(),
            With::Multigrid => m.multigrid().unwrap(),
        };
        let mut changed = sparse::<C>(&s, n * n, &old);
        prepare(&mut changed);
        changed.set_triplets(&new).unwrap();
        changed.refresh().unwrap();
        let mut made = sparse::<C>(&s, n * n, &new);
        prepare(&mut made);
        let ends = [&mut changed, &mut made].map(|m| {
            let mut x = Buffer::zeroed(&s, n * n).unwrap();
            let end = bicgstab(m, &b, &mut x, 1e-10, 500).unwrap();
            assert!(end.converged, "{with:?}: {end:?}");
            end.steps
        });
        assert!(ends[0].abs_diff(ends[1]) <= 4, "{with:?}: {ends:?}");
    }
}

/// Squares of these are too small or too large for `f32`.
#[test]
fn extreme_sizes() {
    let s = stream();
    let n = 20;
    for size in [1e-25, 1e25] {
        let a = grid(n, 0.2, C::new(0.0, 0.5), 0.5);
        let a: Triplets = a.iter().map(|&(r, c, v)| (r, c, v * size)).collect();
        for lu in [false, true] {
            let mut m = sparse::<Complex<f32>>(&s, n * n, &a);
            if lu {
                m.incomplete_lu(Order::Original).unwrap();
            }
            // Twice, because the GPU inverts the diagonal of new values.
            for _ in 0..2 {
                let b = Random(3).vector::<Complex<f32>>(n * n);
                let b: Vec<_> = b.iter().map(|b| b * size as f32).collect();
                let gb = Buffer::from_slice(&s, &b).unwrap();
                let mut x = Buffer::zeroed(&s, n * n).unwrap();
                let end = bicgstab(&mut m, &gb, &mut x, 1e-4, 200).unwrap();
                assert!(end.converged, "{size} {lu}: {end:?}");
                assert!(residual(&a, &s.read(&x).unwrap(), &b) < 1.1e-4);
                let new: Vec<_> = a.iter().map(|&(r, c, v)| (r, c, Num::of(v))).collect();
                m.set_triplets(&new).unwrap();
            }
        }
    }
}

/// Many of these do not suit the method, so it may fail, but has to say so.
#[test]
fn hard_systems_do_no_harm() {
    let s = stream();
    let mut random = Random(21);
    for case in 0..40 {
        let n = 1 + random.below(60);
        let mut a: Triplets = (0..n * 4)
            .map(|_| (random.below(n), random.below(n), random.value()))
            .collect();
        let size = [0.0, 1.0, 5.0][case % 3];
        a.extend((0..n).map(|i| (i, i, random.value::<C>() * size)));
        let mut m = sparse::<C>(&s, n, &a);
        if case % 2 == 1 {
            // Not always possible.
            let _ = m.incomplete_lu(Order::Colored);
        }
        let (b, first) = (random.vector::<C>(n), random.vector::<C>(n));
        let gb = Buffer::from_slice(&s, &b).unwrap();
        let mut x = Buffer::from_slice(&s, &first).unwrap();
        let end = bicgstab(&mut m, &gb, &mut x, 1e-10, 200).unwrap();
        let x = s.read(&x).unwrap();
        let real = residual(&a, &x, &b);
        // Large values in `x` limit how exactly anyone can compute that.
        let sizes = a.iter().map(|&(_, c, v)| (v * x[c]).norm()).sum::<f64>();
        let rounding =
            10.0 * f64::EPSILON * (1.0 + sizes / b.iter().map(|b| b.norm()).sum::<f64>());
        println!(
            "{case}: off by {:.1e}, rounding {rounding:.1e}",
            (real - end.residual).abs()
        );
        assert!(
            real <= residual(&a, &first, &b) + rounding,
            "{case}: {end:?}"
        );
        assert!(
            (real - end.residual).abs() <= rounding,
            "{case}: {real} {end:?}"
        );
        assert_eq!(end.converged, end.residual <= 1e-10);
    }
}

#[test]
fn unsuitable_systems_are_errors() {
    let s = stream();
    let b = Buffer::from_slice(&s, &[C::ONE; 2]).unwrap();
    let mut x = Buffer::zeroed(&s, 2).unwrap();
    let mut solve = |a: &Triplets| {
        let mut m = sparse::<C>(&s, 2, a);
        let end = conjugate_gradient(&mut m, &b, &mut x, 1e-9, 10).map(|_| ());
        (end, m.multigrid())
    };
    // The real part of the diagonal has to be positive.
    for d in [C::I, -C::ONE, C::new(-1.0, 5.0)] {
        let (end, multigrid) = solve(&vec![(0, 0, C::ONE), (1, 1, d)]);
        assert!(matches!(end, Err(Error::InvalidSystem(_))), "{d}: {end:?}");
        assert!(matches!(multigrid, Err(Error::InvalidSystem(_))), "{d}");
    }
    // Hermitian, but with the eigenvalues -1 and 3.
    let (end, _) = solve(&vec![
        (0, 0, C::ONE),
        (1, 1, C::ONE),
        (0, 1, C::I * 2.0),
        (1, 0, C::I * -2.0),
    ]);
    // `b` could be spread over both, so either it notices or it solves it.
    assert!(
        matches!(end, Ok(()) | Err(Error::InvalidSystem(_))),
        "{end:?}"
    );
    let (_, multigrid) = solve(&vec![(0, 0, C::ONE), (1, 1, C::new(1.0, f64::NAN))]);
    assert!(matches!(multigrid, Err(Error::InvalidSystem(_))));
}

#[test]
fn refreshing_multigrid_finds_bad_values() {
    let s = stream();
    let good = [
        C::new(2.0, 1.0),
        C::new(-1.0, 0.0),
        C::new(-1.0, 0.0),
        C::new(2.0, 0.0),
    ];
    let mut m = Sparse::from_csr(&s, 2, &[0, 2, 4], &[0, 1, 0, 1], &good).unwrap();
    for (at, bad) in [
        (0, C::new(2.0, f64::NAN)),
        (3, C::new(2.0, f64::INFINITY)),
        (1, C::new(-1.0, f64::NAN)),
        (2, C::new(f64::NEG_INFINITY, 0.0)),
    ] {
        for refreshed in [false, true] {
            m.set_values(&good).unwrap();
            m.multigrid().unwrap();
            if refreshed {
                m.refresh().unwrap();
            }
            let mut values = good;
            values[at] = bad;
            m.set_values(&values).unwrap();
            let end = m.refresh();
            assert!(matches!(end, Err(Error::InvalidSystem(_))), "{at}: {end:?}");
        }
    }
}

fn gmres_solves<T: Num>(tolerance: f64) {
    let s = stream();
    let n = 60;
    let damped = grid(n, 0.0, C::new(0.0, 0.3), 0.0);
    let flow = grid(n, 0.1, C::new(0.0, -0.2), 3.0);
    for (what, a) in [("damped", damped), ("flow", flow)] {
        let mut m = sparse::<T>(&s, n * n, &a);
        let b = Random(3).vector::<T>(n * n);
        let gb = Buffer::from_slice(&s, &b).unwrap();
        for with in [With::Diagonal, With::Lu(Order::Colored), With::Multigrid] {
            match with {
                With::Diagonal => {}
                With::Lu(order) => m.incomplete_lu(order).unwrap(),
                With::Multigrid => m.multigrid().unwrap(),
            }
            let mut x = Buffer::zeroed(&s, n * n).unwrap();
            let end = gmres(&mut m, &gb, &mut x, tolerance, 2000, 60).unwrap();
            let real = residual(&a, &s.read(&x).unwrap(), &b);
            assert!(
                end.converged && real <= tolerance * 1.1,
                "{what} {with:?}: {end:?}, {real}"
            );
        }
    }
}

#[test]
fn gmres_solves_c32() {
    gmres_solves::<Complex<f32>>(1e-4);
}

#[test]
fn gmres_solves_c64() {
    gmres_solves::<C>(1e-10);
}

fn files_keep_everything<T: Num>() {
    let s = stream();
    let mut random = Random(8);
    let a: Triplets = (0..500)
        .map(|_| {
            (
                random.below(70),
                random.below(70),
                random.value::<C>() * 1e-7,
            )
        })
        .collect();
    let mut a = sparse::<T>(&s, 70, &a);
    let path =
        std::env::temp_dir().join(format!("hpc-{}-{}.mtx", std::process::id(), size_of::<T>()));
    a.write_matrix_market(&path).unwrap();
    let mut b = Sparse::<T>::read_matrix_market(&s, &path).unwrap();
    std::fs::remove_file(&path).unwrap();
    assert_eq!((a.shape(), a.len()), (b.shape(), b.len()));
    let x = Buffer::from_slice(&s, &random.vector::<T>(70)).unwrap();
    let [y, z] = [&mut a, &mut b].map(|m| {
        let mut y = Buffer::zeroed(&s, 70).unwrap();
        m.multiply(T::of(C::ONE), &x, T::of(C::ZERO), &mut y)
            .unwrap();
        s.read(&y).unwrap()
    });
    assert!(y == z);
    let missing = Sparse::<T>::read_matrix_market(&s, &path).unwrap_err();
    assert!(matches!(missing, Error::MatrixFile(_)), "{missing}");
}

#[test]
fn files_keep_everything_in_all_types() {
    files_keep_everything::<Complex<f32>>();
    files_keep_everything::<C>();
}

fn dense_matrices_are_the_same<T: Num>() {
    let s = stream();
    let mut random = Random(4);
    for (rows, cols) in [(1, 1), (300, 7), (5, 900)] {
        let a: Vec<(usize, usize, T)> = (0..rows + cols)
            .map(|i| (i % rows, i * 3 % cols, T::of(random.value::<C>())))
            .collect();
        let m = Sparse::from_triplets(&s, rows, cols, &a).unwrap();
        let found = s.read(&m.to_dense().unwrap()).unwrap();
        let mut right = vec![C::ZERO; rows * cols];
        a.iter().for_each(|&(r, c, v)| right[c * rows + r] += v.c());
        let close = |(a, b): (&T, &C)| (a.c() - b).norm() < 1e-6;
        assert!(found.len() == right.len() && found.iter().zip(&right).all(close));
    }
}

#[test]
fn dense_matrices_are_the_same_in_all_types() {
    dense_matrices_are_the_same::<Complex<f32>>();
    dense_matrices_are_the_same::<C>();
}
