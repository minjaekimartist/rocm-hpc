//! `blas` with complex numbers against plain CPU loops. Needs a discrete AMD GPU.
//! Run with `cargo test --features rocblas`.
#![cfg(feature = "rocblas")]

use hpc::{
    Buffer, Device, Error, Stream,
    blas::{
        BatchMut, BatchRef, Blas, Complex, Float, MatMut, MatRef, Side, Triangle, VecMut, VecRef,
    },
};

type C = Complex<f64>;

trait Num: Float {
    const EPS: f64;
    fn new(x: C) -> Self;
    fn get(self) -> C;
    fn real(x: Self::Real) -> f64;
}
impl Num for Complex<f32> {
    const EPS: f64 = 1e-5;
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
    const EPS: f64 = 1e-13;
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

/// Repeatable values, with both parts in -1..1.
fn data<T: Num>(n: usize, seed: u32) -> Vec<T> {
    let mut state = seed * 7919 + 1;
    let mut next = || {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        f64::from(state >> 8) / f64::from(1 << 23) - 1.0
    };
    (0..n).map(|_| T::new(C::new(next(), next()))).collect()
}

fn wide<T: Num>(v: &[T]) -> Vec<C> {
    v.iter().map(|x| x.get()).collect()
}

/// Checks everything, also what should not have changed.
#[track_caller]
fn close<T: Num>(what: &str, got: &[T], expected: &[C], scale: f64) {
    assert_eq!(got.len(), expected.len());
    for (i, (g, e)) in got.iter().zip(expected).enumerate() {
        let error = (g.get() - e).norm();
        assert!(
            error <= T::EPS * scale,
            "{what} [{i}]: {}, not {e}",
            g.get()
        );
    }
}

/// What to do with a matrix.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Op {
    None,
    T,
    H,
}
const OPS: [Op; 3] = [Op::None, Op::T, Op::H];

impl Op {
    /// The size as stored, of a matrix that is used as `rows` x `cols`.
    fn stored(self, rows: usize, cols: usize) -> (usize, usize) {
        if self == Op::None {
            (rows, cols)
        } else {
            (cols, rows)
        }
    }
    fn on<T: Num>(self, a: MatRef<'_, T>) -> MatRef<'_, T> {
        match self {
            Op::None => a,
            Op::T => a.t(),
            Op::H => a.h(),
        }
    }
    fn on_all<T: Num>(self, a: BatchRef<'_, T>) -> BatchRef<'_, T> {
        match self {
            Op::None => a,
            Op::T => a.t(),
            Op::H => a.h(),
        }
    }
    /// An element of the matrix that results.
    fn at<T: Num>(self, a: &[T], ld: usize, row: usize, col: usize) -> C {
        match self {
            Op::None => a[row + col * ld].get(),
            Op::T => a[col + row * ld].get(),
            Op::H => a[col + row * ld].get().conj(),
        }
    }
}

fn products<T: Num>() {
    let s = stream();
    let mut blas = Blas::new(&s).unwrap();
    let alpha = C::new(1.5, -0.5);
    // The last one is computed in pieces.
    for (m, n, k) in [(1, 1, 1), (5, 3, 4), (64, 33, 70), (3, 2, 5003)] {
        for (op_a, op_b) in OPS.iter().flat_map(|a| OPS.map(|b| (*a, b))) {
            for (count, beta) in [(1, C::new(0.0, 0.0)), (1, C::new(-1.0, 2.0)), (4, C::i())] {
                let what = format!("{m}x{n}x{k} {op_a:?} {op_b:?} {count} {beta}");
                let ((ar, ac), (br, bc)) = (op_a.stored(m, k), op_b.stored(k, n));
                let (lda, ldb, ldc, off) = (ar + 3, br + 1, m + 2, 5);
                let (sa, sb, sc) = (lda * ac + 7, ldb * bc + 1, ldc * n + 4);
                let a = data::<T>(off + sa * count, 1);
                let b = data::<T>(off + sb * count, 2);
                let mut c = data::<T>(off + sc * count, 3);
                let mut e = wide(&c);
                for i in 0..count {
                    let (a, b) = (&a[off + i * sa..], &b[off + i * sb..]);
                    for (col, row) in (0..n).flat_map(|c| (0..m).map(move |r| (c, r))) {
                        let one = |l| op_a.at(a, lda, row, l) * op_b.at(b, ldb, l, col);
                        let at = off + i * sc + row + col * ldc;
                        e[at] = alpha * (0..k).map(one).sum::<C>() + beta * e[at];
                        if beta == C::ZERO {
                            c[at] = T::new(C::new(f64::NAN, 0.0)); // must not matter
                        }
                    }
                }
                let ga = Buffer::from_slice(&s, &a).unwrap();
                let gb = Buffer::from_slice(&s, &b).unwrap();
                let mut gc = Buffer::from_slice(&s, &c).unwrap();
                let (alpha, beta) = (T::new(alpha), T::new(beta));
                if count == 1 {
                    let va = op_a.on(MatRef::with_layout(&ga, off, ar, ac, lda).unwrap());
                    let vb = op_b.on(MatRef::with_layout(&gb, off, br, bc, ldb).unwrap());
                    let vc = MatMut::with_layout(&mut gc, off, m, n, ldc).unwrap();
                    blas.gemm(alpha, va, vb, beta, vc).unwrap();
                } else {
                    let va = BatchRef::with_layout(&ga, off, ar, ac, lda, sa, count).unwrap();
                    let vb = BatchRef::with_layout(&gb, off, br, bc, ldb, sb, count).unwrap();
                    let vc = BatchMut::with_layout(&mut gc, off, m, n, ldc, sc, count).unwrap();
                    blas.gemm_batched(alpha, op_a.on_all(va), op_b.on_all(vb), beta, vc)
                        .unwrap();
                }
                // Long sums collect more rounding errors.
                close(&what, &s.read(&gc).unwrap(), &e, 20.0 + k as f64 / 50.0);
            }
        }
    }
}

fn vectors<T: Num>() {
    let s = stream();
    let mut blas = Blas::new(&s).unwrap();
    for (n, dx, dy, off) in [
        (0, 1, 1, 0),
        (1, 1, 1, 0),
        (777, 5, 3, 2),
        (100_001, 1, 2, 1),
    ] {
        let x = data::<T>(off + n * dx + 4, 1);
        let y = data::<T>(off + n * dy + 4, 2);
        let gx = Buffer::from_slice(&s, &x).unwrap();
        let mut gy = Buffer::from_slice(&s, &y).unwrap();
        let what = format!("{n} {dx} {dy}");
        let (at_x, at_y) = (|i: usize| off + i * dx, |i: usize| off + i * dy);
        let pairs = || (0..n).map(|i| (x[at_x(i)].get(), y[at_y(i)].get()));
        let vx = VecRef::with_layout(&gx, off, n, dx).unwrap();
        let vy = VecRef::with_layout(&gy, off, n, dy).unwrap();
        let scale = 2.0 + 2.0 * (n as f64).sqrt();

        let e = pairs().map(|(x, y)| x * y).sum::<C>();
        close(
            &format!("dot {what}"),
            &[blas.dot(vx, vy).unwrap()],
            &[e],
            scale,
        );
        let e = pairs().map(|(x, y)| x.conj() * y).sum::<C>();
        close(
            &format!("dotc {what}"),
            &[blas.dotc(vx, vy).unwrap()],
            &[e],
            scale,
        );
        let e = pairs().map(|(x, _)| x.norm_sqr()).sum::<f64>().sqrt();
        let got = T::real(blas.nrm2(vx).unwrap());
        assert!(
            (got - e).abs() <= T::EPS * scale,
            "nrm2 {what}: {got}, not {e}"
        );

        let (by, factor) = (C::new(-2.5, 1.0), C::new(0.25, -0.75));
        let mut e = wide(&y);
        for i in 0..n {
            e[at_y(i)] += by * x[at_x(i)].get();
        }
        let vy = VecMut::with_layout(&mut gy, off, n, dy).unwrap();
        blas.axpy(T::new(by), vx, vy).unwrap();
        close(&format!("axpy {what}"), &s.read(&gy).unwrap(), &e, 4.0);
        for i in 0..n {
            e[at_y(i)] *= factor;
        }
        let vy = VecMut::with_layout(&mut gy, off, n, dy).unwrap();
        blas.scal(T::new(factor), vy).unwrap();
        close(&format!("scal {what}"), &s.read(&gy).unwrap(), &e, 4.0);
    }
}

fn matrix_vector<T: Num>() {
    let s = stream();
    let mut blas = Blas::new(&s).unwrap();
    let alpha = C::new(0.5, 1.5);
    for (rows, cols) in [(1, 1), (5, 3), (70, 200), (300, 41), (4, 0)] {
        for op in OPS {
            for beta in [C::new(0.0, 0.0), C::new(-0.5, 1.0)] {
                let (ld, off, dx, dy) = (rows + 3, 2, 2, 3);
                let (m, n) = op.stored(rows, cols);
                let a = data::<T>(off + ld * cols, 3);
                let x = data::<T>(1 + n * dx, 4);
                let mut y = data::<T>(1 + m * dy, 5);
                let mut e = wide(&y);
                for i in 0..m {
                    let one = |j: usize| op.at(&a[off..], ld, i, j) * x[1 + j * dx].get();
                    let at = 1 + i * dy;
                    e[at] = alpha * (0..n).map(one).sum::<C>() + beta * e[at];
                    if beta == C::ZERO {
                        y[at] = T::new(C::new(0.0, f64::NAN)); // must not matter
                    }
                }
                let ga = Buffer::from_slice(&s, &a).unwrap();
                let gx = Buffer::from_slice(&s, &x).unwrap();
                let mut gy = Buffer::from_slice(&s, &y).unwrap();
                let va = op.on(MatRef::with_layout(&ga, off, rows, cols, ld).unwrap());
                let vx = VecRef::with_layout(&gx, 1, n, dx).unwrap();
                let vy = VecMut::with_layout(&mut gy, 1, m, dy).unwrap();
                blas.gemv(T::new(alpha), va, vx, T::new(beta), vy).unwrap();
                let what = format!("{rows}x{cols} {op:?} {beta}");
                close(&what, &s.read(&gy).unwrap(), &e, 40.0);
            }
        }
    }
}

/// Puts the solution back into the system, whose other triangle is NaN.
fn triangular<T: Num>() {
    let s = stream();
    let mut blas = Blas::new(&s).unwrap();
    let alpha = C::new(-1.0, 2.0);
    let sizes = [(1, 1), (50, 7), (150, 20)];
    let triangles = [
        Triangle::Lower,
        Triangle::Upper,
        Triangle::UnitLower,
        Triangle::UnitUpper,
    ];
    for ((n, others), triangle) in sizes.iter().flat_map(|s| triangles.map(|t| (*s, t))) {
        let lower = matches!(triangle, Triangle::Lower | Triangle::UnitLower);
        let unit = matches!(triangle, Triangle::UnitLower | Triangle::UnitUpper);
        let mut a = data::<T>(n * n, 6);
        let mut full = vec![T::new(C::ZERO); n * n];
        for (col, row) in (0..n).flat_map(|c| (0..n).map(move |r| (c, r))) {
            let (v, f) = (&mut a[row + col * n], &mut full[row + col * n]);
            if row == col && !unit {
                *v = T::new(v.get() + C::new(2.0, 2.0));
                *f = *v;
            } else if row != col && (row > col) == lower {
                // Small, or solutions grow without limit.
                *v = T::new(v.get() / n as f64);
                *f = *v;
            } else {
                *v = T::new(C::new(f64::NAN, f64::NAN));
                *f = T::new(C::new(if row == col { 1.0 } else { 0.0 }, 0.0));
            }
        }
        let ga = Buffer::from_slice(&s, &a).unwrap();
        for (side, op) in [Side::Left, Side::Right]
            .iter()
            .flat_map(|s| OPS.map(|o| (*s, o)))
        {
            let what = format!("{n} {others} {triangle:?} {side:?} {op:?}");
            let (rows, cols) = match side {
                Side::Left => (n, others),
                Side::Right => (others, n),
            };
            let b = data::<T>(rows * cols, 7);
            let mut gb = Buffer::from_slice(&s, &b).unwrap();
            let va = op.on(MatRef::new(&ga, n, n).unwrap());
            let vb = MatMut::new(&mut gb, rows, cols).unwrap();
            blas.trsm(side, triangle, T::new(alpha), va, vb).unwrap();
            let x = s.read(&gb).unwrap();
            let at = |row: usize, col: usize| x[row + col * rows].get();
            let mut left = Vec::new();
            for (col, row) in (0..cols).flat_map(|c| (0..rows).map(move |r| (c, r))) {
                let sum: C = match side {
                    Side::Left => (0..n).map(|k| op.at(&full, n, row, k) * at(k, col)).sum(),
                    Side::Right => (0..n).map(|k| at(row, k) * op.at(&full, n, k, col)).sum(),
                };
                left.push(T::new(sum));
            }
            let e: Vec<C> = b.iter().map(|b| alpha * b.get()).collect();
            close(&what, &left, &e, 20.0);
        }
    }
}

/// One system with a large matrix, whose elements are far from 1.
fn one_system<T: Num>(scales: &[f64]) {
    let s = stream();
    let mut blas = Blas::new(&s).unwrap();
    for n in [256, 257, 512, 700, 1100] {
        // Small next to the diagonal, or solutions would grow without limit.
        let small = 1.0 / (n as f64).sqrt();
        let a: Vec<C> = wide(&data::<T>(n * n, 1));
        let a = |r: usize, c: usize| a[r + c * n] * small + if r == c { 2.0 } else { 0.0 };
        let b = wide(&data::<T>(n, 2));
        let triangles = [
            Triangle::Lower,
            Triangle::UnitLower,
            Triangle::Upper,
            Triangle::UnitUpper,
        ];
        for (triangle, op) in triangles
            .into_iter()
            .flat_map(|t| ["", "t", "h"].map(|op| (t, op)))
        {
            let unit = matches!(triangle, Triangle::UnitLower | Triangle::UnitUpper);
            let lower = matches!(triangle, Triangle::Lower | Triangle::UnitLower);
            for &by in scales {
                // With ones on the diagonal, the others must stay small.
                let by = if unit { 1.0 } else { by };
                let stored = |r: usize, c: usize| match r.cmp(&c) {
                    std::cmp::Ordering::Equal if unit => C::new(f64::NAN, 0.0),
                    std::cmp::Ordering::Less if lower => C::new(f64::NAN, 0.0),
                    std::cmp::Ordering::Greater if !lower => C::new(f64::NAN, 0.0),
                    _ => a(r, c) * by,
                };
                let ga: Vec<T> = (0..n * n).map(|i| T::new(stored(i % n, i / n))).collect();
                let ga = Buffer::from_slice(&s, &ga).unwrap();
                let gb: Vec<T> = b.iter().map(|&x| T::new(x * by)).collect();
                let mut gb = Buffer::from_slice(&s, &gb).unwrap();
                let va = MatRef::new(&ga, n, n).unwrap();
                let va = match op {
                    "t" => va.t(),
                    "h" => va.h(),
                    _ => va,
                };
                let vb = MatMut::new(&mut gb, n, 1).unwrap();
                blas.trsm(Side::Left, triangle, T::new(C::new(-2.0, 1.0)), va, vb)
                    .unwrap();
                let x = wide(&s.read(&gb).unwrap());
                let mut left = vec![C::ZERO; n];
                for (r, c) in (0..n).flat_map(|c| (0..n).map(move |r| (r, c))) {
                    let used = if lower { r > c } else { r < c };
                    let e = match () {
                        _ if r == c && unit => C::ONE,
                        _ if r == c || used => a(r, c),
                        _ => continue,
                    };
                    match op {
                        "t" => left[c] += e * x[r],
                        "h" => left[c] += e.conj() * x[r],
                        _ => left[r] += e * x[c],
                    }
                }
                for (left, b) in left.iter().zip(&b) {
                    let error = (left - b * C::new(-2.0, 1.0)).norm();
                    assert!(
                        error < 100.0 * T::EPS,
                        "{n} {triangle:?} {op} by {by:e}: {error:e}"
                    );
                }
            }
        }
    }
}

#[test]
fn one_system_single() {
    one_system::<Complex<f32>>(&[1.0, 1e-28, 1e30]);
}

#[test]
fn one_system_double() {
    one_system::<C>(&[1.0, 1e-290, 1e290]);
}

macro_rules! both {
    ($($name:ident: $f:ident;)*) => {$(
        mod $name {
            use super::Complex;
            #[test]
            fn single() { super::$f::<Complex<f32>>() }
            #[test]
            fn double() { super::$f::<Complex<f64>>() }
        }
    )*};
}
both! {
    gemm: products;
    vector: vectors;
    gemv: matrix_vector;
    trsm: triangular;
}

#[test]
fn conjugating() {
    let s = stream();
    let mut blas = Blas::new(&s).unwrap();
    let a = Buffer::from_slice(&s, &[C::i(), C::new(2.0, 0.0)]).unwrap();
    let mut y = Buffer::<C>::zeroed(&s, 4).unwrap();
    let one = C::new(1.0, 0.0);
    let m = MatRef::new(&a, 2, 1).unwrap();
    // Twice is as if never.
    blas.gemm(
        one,
        m.h().h(),
        m.h(),
        C::ZERO,
        MatMut::new(&mut y, 2, 2).unwrap(),
    )
    .unwrap();
    let e = [(1.0, 0.0), (0.0, -2.0), (0.0, 2.0), (4.0, 0.0)].map(|(r, i)| C::new(r, i));
    assert_eq!(s.read(&y).unwrap(), e);
    // Conjugated, but not transposed.
    let only = m.t().h();
    assert_eq!(only.shape(), (2, 1));
    let r = blas.gemm(one, only, m.t(), one, MatMut::new(&mut y, 2, 2).unwrap());
    assert_eq!(r, Err(Error::OnlyConjugated));
    let x = VecRef::with_layout(&a, 0, 1, 1).unwrap();
    let vy = VecMut::with_layout(&mut y, 0, 2, 1).unwrap();
    assert_eq!(blas.gemv(one, only, x, one, vy), Err(Error::OnlyConjugated));
    let only = MatRef::new(&a, 1, 1).unwrap().h().t();
    let b = MatMut::new(&mut y, 1, 1).unwrap();
    let r = blas.trsm(Side::Left, Triangle::Lower, one, only, b);
    assert_eq!(r, Err(Error::OnlyConjugated));
    assert_eq!(s.read(&y).unwrap(), e);
    // Real numbers have nothing to conjugate.
    let a = Buffer::from_slice(&s, &[1.0f32, 2.0]).unwrap();
    let mut y = Buffer::<f32>::zeroed(&s, 4).unwrap();
    let m = MatRef::new(&a, 2, 1).unwrap();
    blas.gemm(
        1.0,
        m.t().h(),
        m.h(),
        0.0,
        MatMut::new(&mut y, 2, 2).unwrap(),
    )
    .unwrap();
    assert_eq!(s.read(&y).unwrap(), [1.0, 2.0, 2.0, 4.0]);
}

/// Tuned products give the same results, and are found again in a file. Transposed and
/// conjugated ones must not be mixed up.
#[test]
fn tuning() {
    let s = stream();
    let path = std::env::temp_dir().join(format!("hpc-complex-{}.txt", std::process::id()));
    let n = 96;
    let a = data::<C>(n * n, 1);
    let ga = Buffer::from_slice(&s, &a).unwrap();
    let mut gc = Buffer::<C>::zeroed(&s, n * n).unwrap();
    // Both factors need all 16 bytes, and the sign bit.
    let (alpha, beta) = (C::new(0.5, -1.25), C::new(-0.0, -0.0));
    let mut before = Vec::new();
    for round in 0..2 {
        let mut blas = Blas::new(&s).unwrap();
        assert_eq!(blas.load_tuning(&path).unwrap(), round == 1);
        for (i, op) in [Op::T, Op::H].into_iter().enumerate() {
            let (va, vb) = (
                MatRef::new(&ga, n, n).unwrap(),
                MatRef::new(&ga, n, n).unwrap(),
            );
            let vc = MatMut::new(&mut gc, n, n).unwrap();
            let t = blas.tune(alpha, op.on(va), vb, beta, vc).unwrap();
            if round == 0 {
                before.push(t);
            } else {
                assert_eq!(t, before[i]);
            }
            let vc = MatMut::new(&mut gc, n, n).unwrap();
            blas.gemm(alpha, op.on(va), vb, beta, vc).unwrap();
            let one = |r, c| (0..n).map(|k| op.at(&a, n, r, k) * a[k + c * n]).sum::<C>();
            let e: Vec<C> = (0..n * n).map(|i| alpha * one(i % n, i / n)).collect();
            close(&format!("{round} {op:?}"), &s.read(&gc).unwrap(), &e, 40.0);
        }
        blas.save_tuning(&path).unwrap();
    }
    std::fs::remove_file(&path).unwrap();
}
