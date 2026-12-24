//! Products of two sparse matrices and transposes, against the CPU. Needs a discrete AMD GPU.
//! Run with `cargo test --features hipsparse`.
#![cfg(feature = "hipsparse")]

use hpc::{
    Buffer, Device, Error, Stream,
    sparse::{Complex, Field, Order, Sparse, conjugate_gradient},
};
use std::collections::BTreeMap;

type C = Complex<f64>;

trait Num: Field + std::fmt::Debug {
    const ROUNDING: f64;
    fn of(x: C) -> Self;
    fn c(self) -> C;
}
macro_rules! num {
    ($($r:ty),*) => {$(
        impl Num for $r {
            const ROUNDING: f64 = <$r>::EPSILON as f64;
            fn of(x: C) -> Self {
                x.re as $r
            }
            fn c(self) -> C {
                C::new(self.into(), 0.0)
            }
        }
        impl Num for Complex<$r> {
            const ROUNDING: f64 = <$r>::EPSILON as f64;
            fn of(x: C) -> Self {
                Complex::new(x.re as $r, x.im as $r)
            }
            fn c(self) -> C {
                C::new(self.re.into(), self.im.into())
            }
        }
    )*};
}
num!(f32, f64);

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
    fn real(&mut self) -> f64 {
        self.below(1 << 24) as f64 / f64::from(1 << 23) - 1.0
    }
}

/// Elements by row and column, as they are stored.
type Elements = BTreeMap<(usize, usize), C>;

fn upload<'s, T: Num>(s: &'s Stream, [rows, cols]: [usize; 2], a: &Elements) -> Sparse<'s, T> {
    let a: Vec<_> = a.iter().map(|(&(r, c), &v)| (r, c, T::of(v))).collect();
    Sparse::from_triplets(s, rows, cols, &a).unwrap()
}

/// `len` places, of which `long` are in one row and as many in one column.
fn random<T: Num>(
    random: &mut Random,
    [rows, cols]: [usize; 2],
    len: usize,
    long: usize,
) -> Elements {
    (0..len)
        .map(|i| {
            let r = if i < long {
                rows / 2
            } else {
                random.below(rows)
            };
            let c = if (long..2 * long).contains(&i) {
                cols / 2
            } else {
                random.below(cols)
            };
            ((r, c), T::of(C::new(random.real(), random.real())).c())
        })
        .collect()
}

/// The product, and the sum of the sizes of what was added up for each element.
fn multiply(a: &Elements, b: &Elements) -> BTreeMap<(usize, usize), (C, f64)> {
    let mut rows: BTreeMap<usize, Vec<(usize, C)>> = BTreeMap::new();
    for (&(r, c), &v) in b {
        rows.entry(r).or_default().push((c, v));
    }
    let mut sums = BTreeMap::new();
    for (&(r, k), &x) in a {
        for &(c, y) in rows.get(&k).into_iter().flatten() {
            let sum = sums.entry((r, c)).or_insert((C::ZERO, 0.0));
            sum.0 += x * y;
            sum.1 += (x * y).norm();
        }
    }
    sums
}

/// Compares products with a few vectors, because the arrays are not public. The number of stored
/// elements has to be exactly right.
fn assert_same<T: Num>(
    s: &Stream,
    m: &mut Sparse<'_, T>,
    expected: &BTreeMap<(usize, usize), (C, f64)>,
    what: &str,
) {
    assert_eq!(m.len(), expected.len(), "{what}");
    let (rows, cols) = m.shape();
    let mut random = Random(77);
    for turned in [false, true] {
        let (n, k) = if turned { (cols, rows) } else { (rows, cols) };
        let x: Vec<C> = (0..k)
            .map(|_| T::of(C::new(random.real(), random.real())).c())
            .collect();
        let gx: Vec<T> = x.iter().map(|&x| T::of(x)).collect();
        let gx = Buffer::from_slice(s, &gx).unwrap();
        let mut y = Buffer::zeroed(s, n).unwrap();
        let (one, zero) = (T::of(C::ONE), T::of(C::ZERO));
        match turned {
            true => m.multiply_transposed(one, &gx, zero, &mut y).unwrap(),
            false => m.multiply(one, &gx, zero, &mut y).unwrap(),
        }
        let mut right = vec![(C::ZERO, 0.0); n];
        for (&(r, c), &(v, size)) in expected {
            let (to, from) = if turned { (c, r) } else { (r, c) };
            right[to].0 += v * x[from];
            right[to].1 += size;
        }
        for (i, (y, (right, size))) in s.read(&y).unwrap().into_iter().zip(right).enumerate() {
            let error = (y.c() - right).norm();
            // Errors of sums are in this range, and nothing is lost where only a few are added.
            assert!(
                error <= 100.0 * T::ROUNDING * size,
                "{what}, {turned}, {i}: {error:e} of {size}"
            );
        }
    }
}

/// Without sums, for each element.
fn exact(a: &Elements) -> BTreeMap<(usize, usize), (C, f64)> {
    a.iter().map(|(&at, &v)| (at, (v, v.norm()))).collect()
}

fn products<T: Num>() {
    let s = stream();
    let mut r = Random(11);
    for (rows, inner, cols, len, long) in [
        (1, 1, 1, 1, 0),
        (3, 5, 4, 7, 0),
        (1, 300, 1, 200, 0),
        (300, 1, 300, 200, 0),
        (200, 200, 200, 0, 0),
        (1000, 1000, 1000, 90, 0),
        (700, 500, 900, 9000, 0),
        (3000, 2000, 4000, 20000, 1500),
        (300, 300, 300, 30000, 0), // the result is full
        (2, 70000, 70000, 100000, 0),
        (60000, 50000, 60000, 200000, 0),
    ] {
        let what = format!("{rows}x{inner}x{cols}, {len}");
        let a = random::<T>(&mut r, [rows, inner], len, long);
        let b = random::<T>(&mut r, [inner, cols], len, long);
        let ga = upload::<T>(&s, [rows, inner], &a);
        let gb = upload::<T>(&s, [inner, cols], &b);
        let mut product = ga.product(&gb).unwrap();
        assert_eq!(product.shape(), (rows, cols));
        assert_same(&s, &mut product, &multiply(&a, &b), &what);

        let turned = a.iter().map(|(&(r, c), &v)| ((c, r), v)).collect();
        assert_same(&s, &mut ga.transposed().unwrap(), &exact(&turned), &what);
        let turned = turned.into_iter().map(|(at, v)| (at, v.conj())).collect();
        assert_same(
            &s,
            &mut ga.conjugate_transposed().unwrap(),
            &exact(&turned),
            &what,
        );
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
#[test]
fn products_c32() {
    products::<Complex<f32>>();
}
#[test]
fn products_c64() {
    products::<C>();
}

/// New values for what `products` tests, with zeros and numbers of other sizes among them.
fn updates<T: Num>() {
    let s = stream();
    let mut r = Random(5);
    for (rows, inner, cols, len, long) in [
        (1, 1, 1, 1, 0),
        (300, 1, 300, 200, 0),
        (200, 200, 200, 0, 0),
        (700, 500, 900, 9000, 0),
        (3000, 2000, 4000, 20000, 1500),
        (300, 300, 300, 30000, 0),
        (2, 70000, 70000, 100000, 0),
    ] {
        let mut a = random::<T>(&mut r, [rows, inner], len, long);
        let mut b = random::<T>(&mut r, [inner, cols], len, long);
        let mut ga = upload::<T>(&s, [rows, inner], &a);
        let mut gb = upload::<T>(&s, [inner, cols], &b);
        let mut product = ga.product(&gb).unwrap();
        let mut plain = ga.transposed().unwrap();
        let mut conjugate = ga.conjugate_transposed().unwrap();
        for step in 0..3 {
            let what = format!("{rows}x{inner}x{cols}, {len}, step {step}");
            for (m, gm) in [(&mut a, &mut ga), (&mut b, &mut gb)] {
                for v in m.values_mut() {
                    let new = C::new(r.real(), r.real()) * [0.0, 1.0, 100.0][r.below(3)];
                    *v = T::of(new).c();
                }
                let values: Vec<T> = m.values().map(|&v| T::of(v)).collect();
                let values = Buffer::from_slice(&s, &values).unwrap();
                gm.set_values_from(&values).unwrap();
            }
            product.set_product(&ga, &gb).unwrap();
            assert_same(&s, &mut product, &multiply(&a, &b), &what);
            plain.set_transposed(&ga).unwrap();
            conjugate.set_transposed(&ga).unwrap();
            let turned = a.iter().map(|(&(r, c), &v)| ((c, r), v)).collect();
            assert_same(&s, &mut plain, &exact(&turned), &what);
            let turned = turned.into_iter().map(|(at, v)| (at, v.conj())).collect();
            assert_same(&s, &mut conjugate, &exact(&turned), &what);
        }
    }
}
#[test]
fn updates_f32() {
    updates::<f32>();
}
#[test]
fn updates_f64() {
    updates::<f64>();
}
#[test]
fn updates_c32() {
    updates::<Complex<f32>>();
}
#[test]
fn updates_c64() {
    updates::<C>();
}

/// The solvers must see new values too, also through chains of products and other streams.
#[test]
fn solves_with_updates() {
    let (s, other) = (stream(), stream());
    let n = 500;
    let elements = |step: usize| -> Vec<(usize, usize, f64)> {
        let d = move |i: usize| 1.0 + ((i * (step + 1)) % 7) as f64;
        let own = (0..n).map(move |i| (i, i, d(i)));
        own.chain((1..n).map(|i| (i, i - 1, -0.5))).collect()
    };
    let mut a = Sparse::from_triplets(&other, n, n, &elements(0)).unwrap();
    let mut t = a.transposed().unwrap();
    let mut square = {
        // On the other stream than the factors.
        let one: Vec<_> = (0..n).map(|i| (i, i, 1.0)).collect();
        let one = Sparse::from_triplets(&s, n, n, &one).unwrap();
        let mut left = one.product(&t).unwrap();
        left.set_product(&one, &t).unwrap();
        left.product(&a).unwrap()
    };
    // `left` is gone, so this can only be updated from what it was made of.
    assert!(square.set_product(&t, &a).is_err());
    square = t.product(&a).unwrap();
    square.multigrid().unwrap();
    for step in 1..4 {
        a.set_triplets(&elements(step)).unwrap();
        t.set_transposed(&a).unwrap();
        square.set_product(&t, &a).unwrap();
        if step == 2 {
            square.refresh().unwrap();
        }
        let truth: Vec<f64> = (0..n).map(|i| (i as f64 * 0.1).sin()).collect();
        let x = Buffer::from_slice(&other, &truth).unwrap();
        let (mut y, mut b) = (
            Buffer::zeroed(&other, n).unwrap(),
            Buffer::zeroed(&other, n).unwrap(),
        );
        a.multiply(1.0, &x, 0.0, &mut y).unwrap();
        t.multiply(1.0, &y, 0.0, &mut b).unwrap();
        let mut x = Buffer::zeroed(&other, n).unwrap();
        let end = conjugate_gradient(&mut square, &b, &mut x, 1e-12, 5000).unwrap();
        assert!(end.converged, "{step}: {end:?}");
        for (x, y) in other.read(&x).unwrap().iter().zip(&truth) {
            assert!((x - y).abs() < 1e-8, "{step}: {x} instead of {y}");
        }
    }
}

/// With the right diagonal, the solver needs a single step for a diagonal matrix.
#[test]
fn updates_the_diagonal() {
    let s = stream();
    let n = 1000;
    let mut a = Sparse::from_triplets(
        &s,
        n,
        n,
        &(0..n).map(|i| (i, i, 1.0f64)).collect::<Vec<_>>(),
    )
    .unwrap();
    let mut t = a.transposed().unwrap();
    let mut square = t.product(&a).unwrap();
    let new: Vec<f64> = (0..n).map(|i| 1.0 + i as f64).collect();
    a.set_values(&new).unwrap();
    t.set_transposed(&a).unwrap();
    square.set_product(&t, &a).unwrap();
    let b = Buffer::from_slice(&s, &vec![1.0; n]).unwrap();
    for m in [&mut t, &mut square] {
        let mut x = Buffer::zeroed(&s, n).unwrap();
        let end = conjugate_gradient(m, &b, &mut x, 1e-10, 100).unwrap();
        assert!(end.converged && end.steps == 1, "{end:?}");
    }
}

/// The factors can go while the GPU still computes.
#[test]
fn outlives_its_factors() {
    let s = stream();
    let n = 300_000;
    let elements: Vec<_> = (0..n)
        .flat_map(|i| [(i, i, 2.0f64), (i, (i + 9) % n, 1.0)])
        .collect();
    let mut a = Sparse::from_triplets(&s, n, n, &elements).unwrap();
    let mut square = a.product(&a).unwrap();
    square.set_product(&a, &a).unwrap();
    a.set_values(&vec![1.0; 2 * n]).unwrap();
    square.set_product(&a, &a).unwrap();
    drop(a);
    let _reused = Buffer::from_slice(&s, &vec![f64::NAN; 2 * n]).unwrap();
    let x = Buffer::from_slice(&s, &vec![1.0; n]).unwrap();
    let mut y = Buffer::zeroed(&s, n).unwrap();
    square.multiply(1.0, &x, 0.0, &mut y).unwrap();
    assert_eq!(s.read(&y).unwrap(), vec![4.0; n]);
}

/// rocSPARSE would trust that the elements are at the same places.
#[test]
fn updates_only_from_the_same_matrices() {
    let s = stream();
    let new = || Sparse::from_triplets(&s, 2, 2, &[(0, 0, 1.0f32), (1, 0, 2.0)]).unwrap();
    let (a, b) = (new(), new());
    let mut product = a.product(&b).unwrap();
    let mut turned = a.transposed().unwrap();
    product.set_product(&a, &b).unwrap();
    turned.set_transposed(&a).unwrap();
    for result in [
        product.set_product(&b, &a),
        product.set_product(&a, &a),
        product.set_transposed(&a),
        turned.set_transposed(&b),
        turned.set_product(&a, &b),
        new().set_product(&a, &b),
        new().set_transposed(&a),
    ] {
        assert!(matches!(result, Err(Error::InvalidSystem(_))));
    }
}

/// The results are full members: they have a diagonal, and columns in the right order.
#[test]
fn solves_with_products() {
    let s = stream();
    // Differences between neighbors on a line, and one more row so that it has full rank.
    let n = 2000;
    let mut elements: Vec<(usize, usize, f64)> =
        (0..n).map(|i| (i, i, 1.0 + (i % 7) as f64)).collect();
    elements.extend((1..n).map(|i| (i, i - 1, -1.0)));
    elements.extend((0..n).map(|i| (n, i, 0.01)));
    let a = Sparse::from_triplets(&s, n + 1, n, &elements).unwrap();
    let mut normal = a.transposed().unwrap().product(&a).unwrap();
    let truth: Vec<f64> = (0..n).map(|i| (i as f64 * 0.1).sin()).collect();
    let truth = Buffer::from_slice(&s, &truth).unwrap();
    let mut b = Buffer::zeroed(&s, n).unwrap();
    normal.multiply(1.0, &truth, 0.0, &mut b).unwrap();
    for how in 0..3 {
        match how {
            0 => {}
            1 => normal.incomplete_lu(Order::Original).unwrap(),
            _ => normal.multigrid().unwrap(),
        }
        let mut x = Buffer::zeroed(&s, n).unwrap();
        let end = conjugate_gradient(&mut normal, &b, &mut x, 1e-12, 5000).unwrap();
        assert!(end.converged, "{how}: {end:?}");
        for (x, y) in s.read(&x).unwrap().iter().zip(s.read(&truth).unwrap()) {
            assert!((x - y).abs() < 1e-8, "{how}: {x} instead of {y}");
        }
    }
}

/// Values can change, and matrices can come from another stream.
#[test]
fn uses_the_latest_values() {
    let (s, other) = (stream(), stream());
    let one = [(0, 0, 1.0f64), (1, 1, 1.0)];
    let a = Sparse::from_triplets(&s, 2, 2, &one).unwrap();
    let mut b = Sparse::from_triplets(&other, 2, 2, &one).unwrap();
    b.set_values(&[3.0, 5.0]).unwrap();
    let mut c = a.product(&b).unwrap();
    let mut y = Buffer::zeroed(&s, 2).unwrap();
    let x = Buffer::from_slice(&s, &[1.0, 1.0]).unwrap();
    c.multiply(1.0, &x, 0.0, &mut y).unwrap();
    assert_eq!(s.read(&y).unwrap(), [3.0, 5.0]);
    c.set_values(&[1.0, 2.0]).unwrap();
    c.multiply(1.0, &x, 0.0, &mut y).unwrap();
    assert_eq!(s.read(&y).unwrap(), [1.0, 2.0]);
}

#[test]
fn reports_problems() {
    let s = stream();
    let a = Sparse::from_triplets(&s, 2, 3, &[(0, 0, 1.0f32)]).unwrap();
    assert!(matches!(a.product(&a), Err(Error::InvalidSystem(_))));
    // A column times a row is full, with more elements than fit: about 2.5 and 4.4 billion.
    for n in [50_000, 66_000] {
        let column: Vec<_> = (0..n).map(|i| (i, 0, 1.0f32)).collect();
        let column = Sparse::from_triplets(&s, n, 1, &column).unwrap();
        let row = column.transposed().unwrap();
        assert!(
            matches!(column.product(&row), Err(Error::SizeOverflow)),
            "{n}"
        );
        assert_eq!(row.product(&column).unwrap().len(), 1);
    }
}

/// 8 billion products, which is more than 32 bits can count, but only for 4 million elements.
#[test]
fn adds_up_many_products() {
    let s = stream();
    let n = 2000;
    let offsets: Vec<i32> = (0..=n).map(|r| r * n).collect();
    let columns: Vec<i32> = (0..n * n).map(|i| i % n).collect();
    let values = vec![1.0f64; columns.len()];
    let a = Sparse::from_csr(&s, n as usize, &offsets, &columns, &values).unwrap();
    let mut square = a.product(&a).unwrap();
    assert_eq!(square.len(), 4_000_000);
    let x = Buffer::from_slice(&s, &vec![1.0; n as usize]).unwrap();
    let mut y = Buffer::zeroed(&s, n as usize).unwrap();
    square.multiply(1.0, &x, 0.0, &mut y).unwrap();
    assert_eq!(s.read(&y).unwrap(), vec![4e6; n as usize]);
}
