//! Vector and triangular operations against plain CPU loops. Needs a discrete AMD GPU.
//! Run with `cargo test --features rocblas`.
#![cfg(feature = "rocblas")]

use hpc::{
    Buffer, Device, Error, Stream,
    blas::{Blas, Float, MatMut, MatRef, Side, Triangle, VecMut, VecRef},
};

trait Num: Float<Real = Self> {
    const EPS: f64;
    fn new(x: f64) -> Self;
    fn get(self) -> f64;
}
impl Num for f32 {
    const EPS: f64 = 1e-5;
    fn new(x: f64) -> Self {
        x as f32
    }
    fn get(self) -> f64 {
        self.into()
    }
}
impl Num for f64 {
    const EPS: f64 = 1e-13;
    fn new(x: f64) -> Self {
        x
    }
    fn get(self) -> f64 {
        self
    }
}

fn stream() -> Stream {
    Stream::new(Device::first_discrete().unwrap()).unwrap()
}

/// Repeatable values in -1..1.
fn data<T: Num>(n: usize, seed: u32) -> Vec<T> {
    let mut state = seed * 7919 + 1;
    let mut next = || {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        T::new(f64::from(state >> 8) / f64::from(1 << 23) - 1.0)
    };
    (0..n).map(|_| next()).collect()
}

/// Checks everything, also what should not have changed.
#[track_caller]
fn close<T: Num>(what: &str, got: &[T], expected: &[f64], scale: f64) {
    assert_eq!(got.len(), expected.len());
    for (i, (g, e)) in got.iter().zip(expected).enumerate() {
        let error = (g.get() - e).abs();
        assert!(
            error <= T::EPS * scale,
            "{what} [{i}]: {}, not {e}",
            g.get()
        );
    }
}

fn wide<T: Num>(v: &[T]) -> Vec<f64> {
    v.iter().map(|x| x.get()).collect()
}

/// A sum without the rounding errors that a simple loop adds up (Neumaier's method).
fn exact_sum(values: impl Iterator<Item = f64>) -> f64 {
    let (mut sum, mut lost) = (0.0f64, 0.0);
    for v in values {
        let next = sum + v;
        lost += if sum.abs() >= v.abs() {
            (sum - next) + v
        } else {
            (v - next) + sum
        };
        sum = next;
    }
    sum + lost
}

fn vectors<T: Num>() {
    let s = stream();
    let mut blas = Blas::new(&s).unwrap();
    for (n, dx, dy, off) in [
        (0, 1, 1, 0),
        (1, 1, 1, 0),
        (1000, 1, 1, 3),
        (777, 5, 3, 2),
        (300_001, 1, 2, 1),
    ] {
        let x = data::<T>(off + n * dx + 4, 1);
        let y = data::<T>(off + n * dy + 4, 2);
        let gx = Buffer::from_slice(&s, &x).unwrap();
        let mut gy = Buffer::from_slice(&s, &y).unwrap();
        let what = format!("{n} {dx} {dy}");
        let vx = VecRef::with_layout(&gx, off, n, dx).unwrap();
        let (at_x, at_y) = (|i: usize| off + i * dx, |i: usize| off + i * dy);

        let dot = exact_sum((0..n).map(|i| x[at_x(i)].get() * y[at_y(i)].get()));
        let vy = VecRef::with_layout(&gy, off, n, dy).unwrap();
        let got = blas.dot(vx, vy).unwrap();
        let scale = 1.0 + (n as f64).sqrt();
        close(&format!("dot {what}"), &[got], &[dot], scale);
        let norm = exact_sum((0..n).map(|i| x[at_x(i)].get().powi(2)));
        let got = blas.nrm2(vx).unwrap();
        close(&format!("nrm2 {what}"), &[got], &[norm.sqrt()], scale);

        let mut e = wide(&y);
        for i in 0..n {
            e[at_y(i)] += -2.5 * x[at_x(i)].get();
        }
        let vy = VecMut::with_layout(&mut gy, off, n, dy).unwrap();
        blas.axpy(T::new(-2.5), vx, vy).unwrap();
        close(&format!("axpy {what}"), &s.read(&gy).unwrap(), &e, 4.0);
        for i in 0..n {
            e[at_y(i)] *= 0.75;
        }
        let vy = VecMut::with_layout(&mut gy, off, n, dy).unwrap();
        blas.scal(T::new(0.75), vy).unwrap();
        close(&format!("scal {what}"), &s.read(&gy).unwrap(), &e, 4.0);
    }
    // Whole buffers, and one vector twice.
    let mut x = Buffer::from_slice(&s, &[3.0, 4.0].map(T::new)).unwrap();
    assert_eq!(blas.nrm2(&x).unwrap().get(), 5.0);
    assert_eq!(blas.dot(&x, &x).unwrap().get(), 25.0);
    let y = Buffer::from_slice(&s, &[1.0, 1.0].map(T::new)).unwrap();
    blas.axpy(T::new(2.0), &y, &mut x).unwrap();
    blas.scal(T::new(3.0), &mut x).unwrap();
    assert_eq!(wide(&s.read(&x).unwrap()), [15.0, 18.0]);
}

fn matrix_vector<T: Num>() {
    let s = stream();
    let mut blas = Blas::new(&s).unwrap();
    for (rows, cols) in [(1, 1), (5, 3), (70, 200), (300, 41), (0, 4), (4, 0)] {
        for transposed in [false, true] {
            for beta in [0.0, 1.0, -0.5] {
                let (ld, off, dx, dy) = (rows + 3, 2, 2, 3);
                let a = data::<T>(off + ld * cols, 3);
                let (m, n) = if transposed {
                    (cols, rows)
                } else {
                    (rows, cols)
                };
                let x = data::<T>(1 + n * dx, 4);
                let mut y = data::<T>(1 + m * dy, 5);
                let mut e = wide(&y);
                for i in 0..m {
                    let one = |j: usize| {
                        let at = if transposed { j + i * ld } else { i + j * ld };
                        a[off + at].get() * x[1 + j * dx].get()
                    };
                    let old = if beta == 0.0 {
                        0.0
                    } else {
                        beta * e[1 + i * dy]
                    };
                    e[1 + i * dy] = 1.5 * (0..n).map(one).sum::<f64>() + old;
                    if beta == 0.0 {
                        y[1 + i * dy] = T::new(f64::NAN); // must not matter
                    }
                }
                let ga = Buffer::from_slice(&s, &a).unwrap();
                let gx = Buffer::from_slice(&s, &x).unwrap();
                let mut gy = Buffer::from_slice(&s, &y).unwrap();
                let va = MatRef::with_layout(&ga, off, rows, cols, ld).unwrap();
                let va = if transposed { va.t() } else { va };
                let vx = VecRef::with_layout(&gx, 1, n, dx).unwrap();
                let vy = VecMut::with_layout(&mut gy, 1, m, dy).unwrap();
                blas.gemv(T::new(1.5), va, vx, T::new(beta), vy).unwrap();
                let what = format!("{rows}x{cols} {transposed} {beta}");
                close(&what, &s.read(&gy).unwrap(), &e, 20.0);
            }
        }
    }
}

/// Puts the solution back into the system, whose other triangle is NaN.
fn triangular<T: Num>() {
    let s = stream();
    let mut blas = Blas::new(&s).unwrap();
    // rocBLAS works in blocks of 128.
    for (n, others) in [
        (1, 1),
        (2, 3),
        (50, 7),
        (127, 1),
        (128, 40),
        (300, 129),
        (0, 3),
        (3, 0),
    ] {
        for triangle in [
            Triangle::Lower,
            Triangle::Upper,
            Triangle::UnitLower,
            Triangle::UnitUpper,
        ] {
            for (side, transposed) in [
                (Side::Left, false),
                (Side::Left, true),
                (Side::Right, false),
                (Side::Right, true),
            ] {
                let what = format!("{n} {others} {triangle:?} {side:?} {transposed}");
                let lower = matches!(triangle, Triangle::Lower | Triangle::UnitLower);
                let unit = matches!(triangle, Triangle::UnitLower | Triangle::UnitUpper);
                let ld = n + 2;
                let mut a = data::<T>(ld * n + 1, 6);
                let mut full = vec![0.0; n * n]; // as used, without transposing
                for (col, row) in (0..n).flat_map(|c| (0..ld).map(move |r| (c, r))) {
                    let v = &mut a[1 + row + col * ld];
                    let used = if lower { row > col } else { row < col } && row < n;
                    if row == col && !unit {
                        *v = T::new(2.0 + v.get());
                        full[row + col * n] = v.get();
                    } else if used {
                        // Small, or solutions grow without limit.
                        *v = T::new(v.get() / n as f64);
                        full[row + col * n] = v.get();
                    } else {
                        *v = T::new(f64::NAN);
                        if row == col {
                            full[row + col * n] = 1.0;
                        }
                    }
                }
                let (rows, cols) = match side {
                    Side::Left => (n, others),
                    Side::Right => (others, n),
                };
                let ldb = rows + 1;
                let b = data::<T>(ldb * cols + 2, 7);
                let ga = Buffer::from_slice(&s, &a).unwrap();
                let mut gb = Buffer::from_slice(&s, &b).unwrap();
                let va = MatRef::with_layout(&ga, 1, n, n, ld).unwrap();
                let va = if transposed { va.t() } else { va };
                let vb = MatMut::with_layout(&mut gb, 2, rows, cols, ldb).unwrap();
                blas.trsm(side, triangle, T::new(-2.0), va, vb).unwrap();
                let x = s.read(&gb).unwrap();
                let element = |i: usize, j: usize| {
                    if transposed {
                        full[j + i * n]
                    } else {
                        full[i + j * n]
                    }
                };
                let at = |row: usize, col: usize| x[2 + row + col * ldb].get();
                let mut left = wide(&x); // stays the same outside of the matrix
                let mut e = wide(&b);
                for (col, row) in (0..cols).flat_map(|c| (0..rows).map(move |r| (c, r))) {
                    let i = 2 + row + col * ldb;
                    left[i] = match side {
                        Side::Left => (0..n).map(|k| element(row, k) * at(k, col)).sum(),
                        Side::Right => (0..n).map(|k| at(row, k) * element(k, col)).sum(),
                    };
                    e[i] *= -2.0;
                }
                let left: Vec<T> = left.into_iter().map(T::new).collect();
                close(&what, &left, &e, 10.0);
            }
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
        let a: Vec<f64> = wide(&data::<T>(n * n, 1));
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
            .flat_map(|t| ["", "t"].map(|op| (t, op)))
        {
            let unit = matches!(triangle, Triangle::UnitLower | Triangle::UnitUpper);
            let lower = matches!(triangle, Triangle::Lower | Triangle::UnitLower);
            for &by in scales {
                // With ones on the diagonal, the others must stay small.
                let by = if unit { 1.0 } else { by };
                let stored = |r: usize, c: usize| match r.cmp(&c) {
                    std::cmp::Ordering::Equal if unit => f64::NAN,
                    std::cmp::Ordering::Less if lower => f64::NAN,
                    std::cmp::Ordering::Greater if !lower => f64::NAN,
                    _ => a(r, c) * by,
                };
                let ga: Vec<T> = (0..n * n).map(|i| T::new(stored(i % n, i / n))).collect();
                let ga = Buffer::from_slice(&s, &ga).unwrap();
                let gb: Vec<T> = b.iter().map(|&x| T::new(x * by)).collect();
                let mut gb = Buffer::from_slice(&s, &gb).unwrap();
                let va = MatRef::new(&ga, n, n).unwrap();
                let va = if op == "t" { va.t() } else { va };
                let vb = MatMut::new(&mut gb, n, 1).unwrap();
                blas.trsm(Side::Left, triangle, T::new(-2.0), va, vb)
                    .unwrap();
                let x = wide(&s.read(&gb).unwrap());
                let mut left = vec![0.0; n];
                for (r, c) in (0..n).flat_map(|c| (0..n).map(move |r| (r, c))) {
                    let used = if lower { r > c } else { r < c };
                    let e = match () {
                        _ if r == c && unit => 1.0,
                        _ if r == c || used => a(r, c),
                        _ => continue,
                    };
                    let (to, from) = if op == "t" { (c, r) } else { (r, c) };
                    left[to] += e * x[from];
                }
                for (left, b) in left.iter().zip(&b) {
                    let error = (left - b * -2.0).abs();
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
fn one_system_f32() {
    one_system::<f32>(&[1.0, 1e-28, 1e30]);
}

#[test]
fn one_system_f64() {
    one_system::<f64>(&[1.0, 1e-290, 1e290]);
}

macro_rules! both {
    ($($name:ident: $f:ident;)*) => {$(
        mod $name {
            #[test]
            fn single() { super::$f::<f32>() }
            #[test]
            fn double() { super::$f::<f64>() }
        }
    )*};
}
both! {
    vector: vectors;
    gemv: matrix_vector;
    trsm: triangular;
}

#[test]
fn nan_and_large_values() {
    let s = stream();
    let mut blas = Blas::new(&s).unwrap();
    let x = Buffer::from_slice(&s, &[1.0, f64::NAN, 2.0]).unwrap();
    assert!(blas.nrm2(&x).unwrap().is_nan() && blas.dot(&x, &x).unwrap().is_nan());
    let zero = Buffer::from_slice(&s, &[0.0f64, 0.0]).unwrap();
    let a = MatRef::new(&zero, 1, 1).unwrap();
    let mut b = Buffer::from_slice(&s, &[1.0f64]).unwrap();
    let x = MatMut::new(&mut b, 1, 1).unwrap();
    blas.trsm(Side::Left, Triangle::Lower, 1.0, a, x).unwrap();
    assert!(!s.read(&b).unwrap()[0].is_finite());
    // Squares have to fit, as documented.
    let x = Buffer::from_slice(&s, &[1e150f64; 4]).unwrap();
    assert!((blas.nrm2(&x).unwrap() / 2e150 - 1.0).abs() < 1e-14);
}

#[test]
fn misuse_is_an_error() {
    let s = stream();
    let mut blas = Blas::new(&s).unwrap();
    let x = Buffer::<f32>::zeroed(&s, 6).unwrap();
    let mut y = Buffer::<f32>::zeroed(&s, 5).unwrap();
    let wrong = |r| matches!(r, Err(Error::LengthMismatch { .. }));
    assert!(wrong(blas.axpy(1.0, &x, &mut y)));
    assert!(wrong(blas.dot(&x, &y).map(|_| ())));
    let shape = |r| matches!(r, Err(Error::ShapeMismatch { .. }));
    let a = MatRef::new(&x, 2, 3).unwrap();
    assert!(shape(blas.gemv(1.0, a, &x, 0.0, &mut y)));
    let b = MatMut::new(&mut y, 2, 2).unwrap();
    assert!(shape(blas.trsm(Side::Left, Triangle::Lower, 1.0, a, b)));
    let a = MatRef::new(&x, 2, 2).unwrap();
    let b = MatMut::new(&mut y, 2, 1).unwrap();
    assert!(shape(blas.trsm(Side::Right, Triangle::Lower, 1.0, a, b)));
    // The last element is at offset + (len - 1) * step.
    assert!(VecRef::with_layout(&x, 1, 3, 2).is_ok());
    for (offset, len, step) in [
        (2, 3, 2),
        (0, 7, 1),
        (0, 2, 0),
        (0, 2, usize::MAX),
        (7, 0, 1),
    ] {
        let r = VecRef::with_layout(&x, offset, len, step);
        assert!(
            matches!(r, Err(Error::InvalidMatrix { .. })),
            "{offset} {len} {step}"
        );
    }
}
