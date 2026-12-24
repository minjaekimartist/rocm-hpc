//! Checks eigenvalues of non-symmetric matrices against known ones. Needs a discrete AMD GPU.
//! Run with `cargo test --features rocsolver`.
#![cfg(feature = "rocsolver")]

use hpc::{
    Buffer, Device, Error, Stream,
    blas::{Blas, Complex, MatMut},
    solver::{Field, eigenvalues, general_eigenvalues},
};

type C = Complex<f64>;

fn stream() -> Stream {
    Stream::new(Device::first_discrete().unwrap()).unwrap()
}

trait Num: Field + PartialEq + std::fmt::Debug {
    const EPS: f64;
    const REAL: bool;
    fn new(x: C) -> Self;
    fn wide(x: Complex<Self::Real>) -> C;
}
macro_rules! num {
    ($($r:ty),*) => {$(
        impl Num for $r {
            const EPS: f64 = <$r>::EPSILON as f64;
            const REAL: bool = true;
            fn new(x: C) -> Self { x.re as $r }
            fn wide(x: Complex<$r>) -> C { C::new(x.re.into(), x.im.into()) }
        }
        impl Num for Complex<$r> {
            const EPS: f64 = <$r>::EPSILON as f64;
            const REAL: bool = false;
            fn new(x: C) -> Self { Complex::new(x.re as $r, x.im as $r) }
            fn wide(x: Complex<$r>) -> C { C::new(x.re.into(), x.im.into()) }
        }
    )*};
}
num!(f32, f64);

/// Repeatable values in -1..1.
fn numbers(seed: u32) -> impl FnMut() -> f64 {
    let mut state = seed * 7919 + 1;
    move || {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        f64::from(state >> 8) / f64::from(1 << 23) - 1.0
    }
}

/// Column by column.
fn solve<T: Num>(blas: &mut Blas<'_>, a: &[C]) -> hpc::Result<Vec<C>> {
    let n = a.len().isqrt();
    let a: Vec<T> = a.iter().map(|&x| T::new(x)).collect();
    let mut a = Buffer::from_slice(blas.stream(), &a)?;
    let values = general_eigenvalues(blas, MatMut::new(&mut a, n, n)?)?;
    assert_eq!(values.len(), n);
    let values: Vec<C> = values.into_iter().map(T::wide).collect();
    if T::REAL {
        // Pairs are next to each other.
        let mut rest = values.iter();
        while let Some(x) = rest.next() {
            if x.im != 0.0 {
                assert_eq!(Some(&x.conj()), rest.next());
                assert!(x.im > 0.0);
            }
        }
    }
    Ok(values)
}

/// Each of the found ones has to be close to another of the expected ones.
fn assert_same(found: &[C], expected: &[C], limit: f64, what: &str) {
    assert_eq!(found.len(), expected.len());
    let mut open = expected.to_vec();
    for x in found {
        let distance = |y: &C| (x - y).norm();
        let best = (0..open.len())
            .min_by(|&i, &j| distance(&open[i]).total_cmp(&distance(&open[j])))
            .unwrap();
        let error = distance(&open.swap_remove(best));
        assert!(
            error <= limit,
            "{what}: {x} is off by {error:e}, limit {limit:e}"
        );
    }
}

/// A matrix with known eigenvalues: triangular except for 2x2 blocks, and then mirrored a few times,
/// which keeps them.
fn known<T: Num>(n: usize, seed: u32) -> (Vec<C>, Vec<C>) {
    let mut next = numbers(seed);
    let mut number = || C::new(next(), if T::REAL { 0.0 } else { next() });
    let mut a = vec![C::default(); n * n];
    for column in 0..n {
        for row in 0..column {
            a[row + column * n] = number() / n as f64;
        }
    }
    let (mut values, mut k) = (Vec::new(), 0);
    while k < n {
        let x = number();
        a[k + k * n] = x;
        if T::REAL && k % 3 == 0 && k + 1 < n {
            let y = number().re.abs() + 0.1;
            a[k + 1 + (k + 1) * n] = x;
            a[k + 1 + k * n] = C::new(-y, 0.0);
            a[k + (k + 1) * n] = C::new(y, 0.0);
            values.extend([C::new(x.re, y), C::new(x.re, -y)]);
            k += 2;
        } else {
            values.push(x);
            k += 1;
        }
    }
    for _ in 0..3 {
        let v: Vec<C> = (0..n).map(|_| number()).collect();
        let two = 2.0 / v.iter().map(C::norm_sqr).sum::<f64>();
        for column in a.chunks_exact_mut(n.max(1)) {
            let s: C = v.iter().zip(&*column).map(|(v, x)| v.conj() * x).sum();
            for (x, v) in column.iter_mut().zip(&v) {
                *x -= v * s * two;
            }
        }
        let mut sums = vec![C::default(); n];
        for (column, v) in a.chunks_exact(n.max(1)).zip(&v) {
            for (sum, x) in sums.iter_mut().zip(column) {
                *sum += x * v;
            }
        }
        for (column, v) in a.chunks_exact_mut(n.max(1)).zip(&v) {
            for (x, sum) in column.iter_mut().zip(&sums) {
                *x -= sum * v.conj() * two;
            }
        }
    }
    (a, values)
}

/// Those with up to 300 rows only use the CPU.
fn finds_known_values<T: Num>() {
    let stream = stream();
    let mut blas = Blas::new(&stream).unwrap();
    for n in [0, 1, 2, 3, 4, 7, 20, 61, 150, 300, 301, 333, 512, 750] {
        let (a, values) = known::<T>(n, n as u32 + 1);
        let found = solve::<T>(&mut blas, &a).unwrap();
        let limit = 300.0 * (n as f64).sqrt() * T::EPS;
        assert_same(&found, &values, limit, &format!("size {n}"));
    }
}
#[test]
fn finds_known_values_f32() {
    finds_known_values::<f32>();
}
#[test]
fn finds_known_values_f64() {
    finds_known_values::<f64>();
}
#[test]
fn finds_known_values_c32() {
    finds_known_values::<Complex<f32>>();
}
#[test]
fn finds_known_values_c64() {
    finds_known_values::<Complex<f64>>();
}

/// The usual shifts never change these.
fn reorders<T: Num>() {
    let stream = stream();
    let mut blas = Blas::new(&stream).unwrap();
    for n in [2, 3, 4, 50, 128, 400] {
        let mut a = vec![C::default(); n * n];
        for k in 0..n {
            a[(k + 1) % n + k * n] = C::new(1.0, 0.0);
        }
        let turn = std::f64::consts::TAU / n as f64;
        let values: Vec<C> = (0..n)
            .map(|k| C::from_polar(1.0, turn * k as f64))
            .collect();
        let found = solve::<T>(&mut blas, &a).unwrap();
        assert_same(
            &found,
            &values,
            5.0 * n as f64 * T::EPS,
            &format!("size {n}"),
        );
    }
}
#[test]
fn reorders_real() {
    reorders::<f32>();
    reorders::<f64>();
}
#[test]
fn reorders_complex() {
    reorders::<Complex<f32>>();
    reorders::<Complex<f64>>();
}

/// Sizes that are far from 1, and rows and columns of very different ones.
fn scales<T: Num>(far: f64) {
    let stream = stream();
    let mut blas = Blas::new(&stream).unwrap();
    for n in [5, 100, 310] {
        let (a, values) = known::<T>(n, 5);
        let limit = 300.0 * (n as f64).sqrt() * T::EPS;
        for scale in [far, 1.0 / far] {
            let scaled: Vec<C> = a.iter().map(|x| x * scale).collect();
            let found = solve::<T>(&mut blas, &scaled).unwrap();
            let found: Vec<C> = found.iter().map(|x| x / scale).collect();
            assert_same(
                &found,
                &values,
                limit,
                &format!("size {n}, scale {scale:e}"),
            );
        }
        // Powers of two, so that the values stay exactly the same.
        let power = |i: usize| ((i * 7 % 21) as f64 - 10.0).exp2();
        let uneven = a.iter().enumerate();
        let uneven: Vec<C> = uneven
            .map(|(i, x)| x * power(i / n) / power(i % n))
            .collect();
        let found = solve::<T>(&mut blas, &uneven).unwrap();
        assert_same(&found, &values, 4.0 * limit, &format!("size {n}, uneven"));
    }
}
#[test]
fn scales_single() {
    scales::<f32>(1e30);
    scales::<Complex<f32>>(1e30);
}
#[test]
fn scales_double() {
    scales::<f64>(1e290);
    scales::<Complex<f64>>(1e290);
}

#[test]
fn special_matrices() {
    let stream = stream();
    let mut blas = Blas::new(&stream).unwrap();
    for n in [1, 6, 90, 320] {
        let one = C::new(1.0, 0.0);
        let zero = vec![C::default(); n * n];
        assert_eq!(
            solve::<f64>(&mut blas, &zero).unwrap(),
            vec![C::default(); n]
        );
        let mut a = zero.clone();
        for k in 0..n {
            a[k + k * n] = one * 3.0;
        }
        assert_eq!(solve::<f32>(&mut blas, &a).unwrap(), vec![one * 3.0; n]);
        // Triangular: the diagonal.
        let mut next = numbers(3);
        for (i, x) in a.iter_mut().enumerate() {
            *x = one * if i % n <= i / n { next() } else { 0.0 };
        }
        let diagonal: Vec<C> = (0..n).map(|k| a[k + k * n]).collect();
        let found = solve::<f64>(&mut blas, &a).unwrap();
        assert_same(&found, &diagonal, 1e-15, "triangular");
        // Rank 1: one value, and all others are 0.
        let ones = vec![one; n * n];
        let mut values = vec![C::default(); n];
        values[0] = one * n as f64;
        let found = solve::<f64>(&mut blas, &ones).unwrap();
        assert_same(&found, &values, 1e-12 * n as f64, "ones");
    }
}

#[test]
fn agrees_with_the_symmetric_version() {
    let stream = stream();
    let mut blas = Blas::new(&stream).unwrap();
    for n in [40, 350] {
        let mut next = numbers(8);
        let mut a = vec![C::default(); n * n];
        for i in 0..n {
            for j in 0..=i {
                let x = C::new(next(), if i == j { 0.0 } else { next() });
                (a[i + j * n], a[j + i * n]) = (x, x.conj());
            }
        }
        let found = solve::<C>(&mut blas, &a).unwrap();
        let mut b = Buffer::from_slice(&stream, &a).unwrap();
        let values = eigenvalues(&mut blas, MatMut::new(&mut b, n, n).unwrap()).unwrap();
        let values = stream.read(&values).unwrap();
        let values: Vec<C> = values.into_iter().map(|x| C::new(x, 0.0)).collect();
        assert_same(&found, &values, 1e-13 * n as f64, "Hermitian");
    }
}

#[test]
fn leaves_the_rest_alone() {
    let stream = stream();
    let mut blas = Blas::new(&stream).unwrap();
    for n in [30, 330] {
        let (a, values) = known::<f64>(n, 4);
        let ld = n + 5;
        let mut all = vec![7.0; ld * (n + 1)];
        for (to, from) in all.chunks_exact_mut(ld).zip(a.chunks_exact(n)) {
            for (to, from) in to.iter_mut().zip(from) {
                *to = from.re;
            }
        }
        let mut b = Buffer::from_slice(&stream, &all).unwrap();
        let part = MatMut::with_layout(&mut b, 0, n, n, ld).unwrap();
        let found = general_eigenvalues(&mut blas, part).unwrap();
        assert_same(&found, &values, 1e-12, "part");
        let after = stream.read(&b).unwrap();
        for (i, x) in after.into_iter().enumerate() {
            assert!((i % ld < n && i / ld < n) || x == 7.0, "changed {i}");
        }
    }
}

#[test]
fn reports_problems() {
    let stream = stream();
    let mut blas = Blas::new(&stream).unwrap();
    let mut a = Buffer::from_slice(&stream, &[1.0f64; 6]).unwrap();
    let wide = general_eigenvalues(&mut blas, MatMut::new(&mut a, 2, 3).unwrap());
    assert!(matches!(wide, Err(Error::InvalidSystem(_))));
    for n in [3, 310] {
        for bad in [f64::NAN, f64::INFINITY] {
            for at in [1, n + 1] {
                let mut a = vec![C::new(1.0, 0.0); n * n];
                a[at].re = bad;
                let found = solve::<f64>(&mut blas, &a);
                assert!(matches!(found, Err(Error::NoConvergence)), "{n} {bad} {at}");
            }
        }
    }
}
