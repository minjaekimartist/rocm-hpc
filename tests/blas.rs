//! Needs a discrete AMD GPU. Run with `cargo test --features rocblas`.
#![cfg(feature = "rocblas")]

use hpc::{
    Buffer, Device, Error, Stream,
    blas::{BatchMut, BatchRef, Blas, MatMut, MatRef, Scalar, bf16, f16},
};

fn stream() -> Stream {
    Stream::new(Device::first_discrete().unwrap()).unwrap()
}

/// Small integers, so that results are exact and can be compared with `==`.
/// `T` only has to convert to and from `f32` for that.
trait Num: Scalar<Factor: From<f32>> + PartialEq {
    fn new(x: f32) -> Self;
    fn get(self) -> f32;
}
macro_rules! num {
    ($($t:ty: $new:expr, $get:expr;)*) => {$(
        impl Num for $t {
            fn new(x: f32) -> Self { $new(x) }
            fn get(self) -> f32 { $get(self) }
        }
    )*};
}
num! {
    f32: |x| x, |x| x;
    f64: f64::from, |x| x as f32;
    f16: f16::from_f32, f16::to_f32;
    bf16: bf16::from_f32, bf16::to_f32;
}

fn ints<T: Num>(n: usize, seed: usize, max: usize) -> Vec<T> {
    (0..n)
        .map(|i| T::new(((i * 7919 + i / 13 + seed * 31) % (2 * max + 1)) as f32 - max as f32))
        .collect()
}

/// Batches of submatrices of larger buffers, for every transpose, against a CPU
/// loop. With `shared`, `b` is one matrix used for the whole batch.
fn check<T: Num>(
    s: &Stream,
    (m, n, k): (usize, usize, usize),
    count: usize,
    shared: bool,
    max: usize,
) {
    let mut blas = Blas::new(s).unwrap();
    let (alpha, beta) = (2.0f32, -3.0f32);
    for (ta, tb) in [(false, false), (true, false), (false, true), (true, true)] {
        let (ar, ac) = if ta { (k, m) } else { (m, k) };
        let (br, bc) = if tb { (n, k) } else { (k, n) };
        let (lda, ldb, ldc, off) = (ar + 3, br + 1, m + 2, 5);
        let (sa, sb, sc) = (
            lda * ac + 7,
            if shared { 0 } else { ldb * bc + 1 },
            ldc * n + 4,
        );
        let a = ints::<T>(off + sa * count, 1, max);
        let b = ints::<T>(off + ldb * bc + sb * count, 2, max);
        let mut c = ints::<T>(off + sc * count, 3, max);
        let (ga, gb) = (
            Buffer::from_slice(s, &a).unwrap(),
            Buffer::from_slice(s, &b).unwrap(),
        );
        let mut gc = Buffer::from_slice(s, &c).unwrap();

        let mut va = BatchRef::with_layout(&ga, off, ar, ac, lda, sa, count).unwrap();
        let mut vb = if shared {
            MatRef::with_layout(&gb, off, br, bc, ldb)
                .unwrap()
                .repeat(count)
        } else {
            BatchRef::with_layout(&gb, off, br, bc, ldb, sb, count).unwrap()
        };
        if ta {
            va = va.t()
        }
        if tb {
            vb = vb.t()
        }
        if count == 1 {
            let va = MatRef::with_layout(&ga, off, ar, ac, lda).unwrap();
            let vb = MatRef::with_layout(&gb, off, br, bc, ldb).unwrap();
            let vc = MatMut::with_layout(&mut gc, off, m, n, ldc).unwrap();
            let (va, vb) = (if ta { va.t() } else { va }, if tb { vb.t() } else { vb });
            blas.gemm(alpha.into(), va, vb, beta.into(), vc).unwrap();
        } else {
            let vc = BatchMut::with_layout(&mut gc, off, m, n, ldc, sc, count).unwrap();
            blas.gemm_batched(alpha.into(), va, vb, beta.into(), vc)
                .unwrap();
        }

        for i in 0..count {
            let (a, b) = (&a[off + i * sa..], &b[off + i * sb..]);
            for col in 0..n {
                for row in 0..m {
                    let mut sum = 0.0;
                    for l in 0..k {
                        let x = a[if ta { l + row * lda } else { row + l * lda }];
                        let y = b[if tb { col + l * ldb } else { l + col * ldb }];
                        sum += x.get() * y.get();
                    }
                    let e = &mut c[off + i * sc + row + col * ldc];
                    *e = T::new(alpha * sum + beta * e.get());
                }
            }
        }
        // Compares the padding too: gemm must not write outside `c`.
        assert!(
            s.read(&gc).unwrap() == c,
            "{} {m}x{n}x{k} batch {count} shared {shared} {ta} {tb}",
            std::any::type_name::<T>()
        );
    }
}

/// `max` keeps the final results exactly representable in `T`.
fn check_all<T: Num>(max: usize) {
    let s = stream();
    for size in [(1, 1, 1), (5, 3, 4), (64, 64, 64), (129, 67, 100)] {
        check::<T>(&s, size, 1, false, max);
    }
    for size in [(1, 1, 1), (4, 4, 4), (17, 9, 31), (64, 48, 32)] {
        check::<T>(&s, size, 6, false, max);
        check::<T>(&s, size, 6, true, max);
    }
}

#[test]
fn gemm_f32() {
    check_all::<f32>(8);
}

#[test]
fn gemm_f64() {
    check_all::<f64>(8);
}

#[test]
fn gemm_f16() {
    check_all::<f16>(2); // |result| <= 2 * 100 * 4 + 6 < 2048
}

#[test]
fn gemm_bf16() {
    // bf16 holds every integer up to 256, and |result| <= 2 * 100 + 3.
    check_all::<bf16>(1);
}

/// Adding up 8192 ones stalls at 2048 in f16 and at 256 in bf16, unless the sum
/// is kept in f32.
#[test]
fn half_precision_accumulates_in_f32() {
    fn sum<T: Num>(tune: bool) -> f32 {
        let s = stream();
        let mut blas = Blas::new(&s).unwrap();
        let ones = Buffer::from_slice(&s, &[T::new(1.0); 8192]).unwrap();
        let mut c = Buffer::<T>::zeroed(&s, 1).unwrap();
        let v = MatRef::new(&ones, 8192, 1).unwrap();
        let (one, zero) = (1.0.into(), 0.0.into());
        if tune {
            let out = MatMut::new(&mut c, 1, 1).unwrap();
            blas.tune(one, v.t(), v, zero, out).unwrap();
        }
        let out = MatMut::new(&mut c, 1, 1).unwrap();
        blas.gemm(one, v.t(), v, zero, out).unwrap();
        s.read(&c).unwrap()[0].get()
    }
    for tune in [false, true] {
        assert_eq!((sum::<f16>(tune), sum::<bf16>(tune)), (8192.0, 8192.0));
    }
}

#[test]
fn batch_misuse_is_an_error() {
    let s = stream();
    let mut blas = Blas::new(&s).unwrap();
    let a = Buffer::<f32>::zeroed(&s, 24).unwrap();
    let mut c = Buffer::<f32>::zeroed(&s, 24).unwrap();
    let invalid = |e: Option<Error>| matches!(e, Some(Error::InvalidBatch { .. }));
    assert!(BatchRef::new(&a, 2, 3, 4).is_ok());
    assert!(invalid(BatchRef::new(&a, 2, 3, 5).err()));
    assert!(invalid(BatchRef::with_layout(&a, 1, 2, 3, 2, 6, 4).err()));
    assert!(invalid(
        BatchRef::with_layout(&a, 0, 2, 3, 2, usize::MAX, 3).err()
    ));
    assert!(BatchRef::with_layout(&a, 0, 2, 3, 2, 1, 4).is_ok()); // inputs may overlap
    assert!(invalid(
        BatchMut::with_layout(&mut c, 0, 2, 3, 2, 5, 4).err()
    )); // outputs not
    assert!(invalid(
        BatchMut::with_layout(&mut c, 0, 2, 3, 2, 0, 2).err()
    ));

    let v = BatchRef::new(&a, 2, 2, 3).unwrap();
    let e = blas.gemm_batched(1.0, v, v, 0.0, BatchMut::new(&mut c, 2, 2, 4).unwrap());
    assert_eq!(e, Err(Error::BatchMismatch { a: 3, b: 3, c: 4 }));

    let none = BatchRef::new(&a, 2, 2, 0).unwrap();
    blas.gemm_batched(
        1.0,
        none,
        none,
        0.0,
        BatchMut::new(&mut c, 2, 2, 0).unwrap(),
    )
    .unwrap();
}

#[test]
fn zero_beta_ignores_nan_and_empty_sizes_work() {
    let s = stream();
    let mut blas = Blas::new(&s).unwrap();
    let a = Buffer::from_slice(&s, &[2.0f32]).unwrap();
    let mut c = Buffer::from_slice(&s, &[f32::NAN]).unwrap();
    let one = MatRef::new(&a, 1, 1).unwrap();
    blas.gemm(1.0, one, one, 0.0, MatMut::new(&mut c, 1, 1).unwrap())
        .unwrap();
    assert_eq!(s.read(&c).unwrap(), [4.0]);

    // An empty inner dimension leaves beta * c.
    let none = Buffer::<f32>::zeroed(&s, 0).unwrap();
    let (l, r) = (
        MatRef::new(&none, 1, 0).unwrap(),
        MatRef::new(&none, 0, 1).unwrap(),
    );
    blas.gemm(1.0, l, r, 0.5, MatMut::new(&mut c, 1, 1).unwrap())
        .unwrap();
    assert_eq!(s.read(&c).unwrap(), [2.0]);

    let mut empty = Buffer::<f32>::zeroed(&s, 0).unwrap();
    blas.gemm(1.0, r, l, 0.0, MatMut::new(&mut empty, 0, 0).unwrap())
        .unwrap();
}

/// Everything is dropped while a large product is still running.
#[test]
fn drops_wait_for_running_gemm() {
    let s = stream();
    let n = 4096;
    let mut c = Buffer::<f32>::zeroed(&s, n * n).unwrap();
    {
        let a = Buffer::from_slice(&s, &vec![1.0f32; n * n]).unwrap();
        let mut blas = Blas::new(&s).unwrap();
        let v = MatRef::new(&a, n, n).unwrap();
        for _ in 0..4 {
            blas.gemm(1.0, v, v, 1.0, MatMut::new(&mut c, n, n).unwrap())
                .unwrap();
        }
    }
    assert!(s.read(&c).unwrap().iter().all(|&x| x == 4.0 * n as f32));
}

/// Tuned products must still be exact, also with other buffers, and only products
/// that are the same may use the kernel.
fn tunes<T: Num>(max: usize) {
    let s = stream();
    let mut blas = Blas::new(&s).unwrap();
    let (m, n, k) = (36, 3, 100);
    let mut product = |ld: usize, alpha: f32, beta: f32, seed: usize, tune: bool| {
        let (a, b) = (
            ints::<T>(ld * m, seed, max),
            ints::<T>(k * n, seed + 1, max),
        );
        let mut c = ints::<T>(m * n, seed + 2, max);
        let ga = Buffer::from_slice(&s, &a).unwrap();
        let gb = Buffer::from_slice(&s, &b).unwrap();
        let mut gc = Buffer::from_slice(&s, &c).unwrap();
        let va = MatRef::with_layout(&ga, 0, k, m, ld).unwrap().t();
        let vb = MatRef::new(&gb, k, n).unwrap();
        let vc = MatMut::new(&mut gc, m, n).unwrap();
        if tune {
            let t = blas.tune(alpha.into(), va, vb, beta.into(), vc).unwrap();
            assert!(t.after <= t.before && !t.after.is_zero(), "{t:?}");
            return;
        }
        blas.gemm(alpha.into(), va, vb, beta.into(), vc).unwrap();
        for (i, c) in c.iter_mut().enumerate() {
            let (row, col) = (i % m, i / m);
            let sum = |l: usize| a[l + row * ld].get() * b[l + col * k].get();
            *c = T::new(alpha * (0..k).map(sum).sum::<f32>() + beta * c.get());
        }
        assert!(s.read(&gc).unwrap() == c, "{ld} {alpha} {beta} {seed}");
    };
    product(k, 1.0, 1.0, 1, true);
    for seed in 2..5 {
        product(k, 1.0, 1.0, seed, false);
        product(k + 4, 1.0, 1.0, seed, false);
        product(k, 2.0, 1.0, seed, false);
        product(k, 1.0, 0.0, seed, false);
    }
    product(k, 1.0, 0.0, 1, true);
    product(k, 1.0, 0.0, 6, false);
}

/// These are computed in pieces, which do not all have the same length here.
fn long<T: Num>(max: usize) {
    let s = stream();
    for size in [
        (1, 1, 4096),
        (1, 1, 100_003),
        (5, 3, 70_001),
        (1, 9, 4500),
        (40, 1, 9000),
        (33, 60, 20_011),
    ] {
        check::<T>(&s, size, 1, false, max);
    }
}

#[test]
fn long_f32() {
    long::<f32>(4);
}

#[test]
fn long_f64() {
    long::<f64>(8);
}

/// Growing the memory for the pieces must not disturb queued products.
#[test]
fn long_products_in_a_row() {
    let s = stream();
    let mut blas = Blas::new(&s).unwrap();
    let k = 50_000;
    let a = Buffer::from_slice(&s, &vec![1.0f64; k * 64]).unwrap();
    let sizes = [1, 7, 64, 3, 30];
    let mut results = sizes.map(|m| Buffer::from_slice(&s, &vec![f64::NAN; m * m]).unwrap());
    for (&m, c) in sizes.iter().zip(&mut results) {
        let v = MatRef::new(&a, k, m).unwrap();
        blas.gemm(2.0, v.t(), v, 0.0, MatMut::new(c, m, m).unwrap())
            .unwrap();
    }
    drop(blas);
    for c in &results {
        assert!(s.read(c).unwrap().iter().all(|&v| v == 2.0 * k as f64));
    }
}

/// Tuning compares with the pieces, and has to stay right.
#[test]
fn long_products_can_be_tuned() {
    let s = stream();
    let mut blas = Blas::new(&s).unwrap();
    let a = Buffer::from_slice(&s, &ints::<f32>(8192 * 2, 1, 4)).unwrap();
    let mut c = Buffer::<f32>::zeroed(&s, 4).unwrap();
    let v = MatRef::new(&a, 8192, 2).unwrap();
    let mut product = |blas: &mut Blas| {
        blas.gemm(1.0, v.t(), v, 0.0, MatMut::new(&mut c, 2, 2).unwrap())
            .unwrap();
        s.read(&c).unwrap()
    };
    let before = product(&mut blas);
    let mut other = Buffer::<f32>::zeroed(&s, 4).unwrap();
    let t = blas
        .tune(1.0, v.t(), v, 0.0, MatMut::new(&mut other, 2, 2).unwrap())
        .unwrap();
    assert!(t.after <= t.before && !t.after.is_zero(), "{t:?}");
    assert_eq!(product(&mut blas), before);
}

#[test]
fn tuned_f32() {
    tunes::<f32>(8);
}

#[test]
fn tuned_f64() {
    tunes::<f64>(8);
}

#[test]
fn tuned_f16() {
    tunes::<f16>(2);
}

#[test]
fn tuned_bf16() {
    tunes::<bf16>(1);
}

#[test]
fn tuning_can_be_saved() {
    let s = stream();
    let a = Buffer::from_slice(&s, &ints::<f32>(576 * 1536, 1, 8)).unwrap();
    let mut c = Buffer::<f32>::zeroed(&s, 576).unwrap();
    let mut tune = |blas: &mut Blas, k: usize, beta: f32| {
        let w = MatRef::new(&a, k, 576).unwrap().t();
        let x = MatRef::new(&a, k, 1).unwrap();
        let c = MatMut::new(&mut c, 576, 1).unwrap();
        blas.tune(1.0, w, x, beta, c).unwrap()
    };
    let path = std::env::temp_dir().join(format!("hpc-test-tuning-{}", std::process::id()));
    let mut first = Blas::new(&s).unwrap();
    assert_eq!(first.load_tuning(&path), Ok(false)); // no file
    let results = [tune(&mut first, 1536, 0.0), tune(&mut first, 100, 1.0)];
    first.save_tuning(&path).unwrap();
    let text = std::fs::read_to_string(&path).unwrap();

    // Exactly the same times, so it did not measure again.
    let mut second = Blas::new(&s).unwrap();
    assert_eq!(second.load_tuning(&path), Ok(true));
    let again = [tune(&mut second, 1536, 0.0), tune(&mut second, 100, 1.0)];
    assert_eq!(again, results);
    second.save_tuning(&path).unwrap();
    assert_eq!(std::fs::read_to_string(&path).unwrap(), text);

    // With kernels that do not exist, it does.
    let mut lines: Vec<String> = text.lines().map(String::from).collect();
    assert_eq!(lines.len(), 5);
    for line in &mut lines[3..] {
        let mut words: Vec<&str> = line.split(' ').collect();
        words[11] = "12345";
        words[12] = "1";
        *line = words.join(" ");
    }
    std::fs::write(&path, lines.join("\n")).unwrap();
    let mut third = Blas::new(&s).unwrap();
    assert_eq!(third.load_tuning(&path), Ok(true));
    assert!(tune(&mut third, 1536, 0.0).before.as_nanos() > 1);

    // Files for something else, and broken ones.
    std::fs::write(&path, text.replace("rocBLAS ", "rocBLAS 1")).unwrap();
    assert_eq!(third.load_tuning(&path), Ok(false));
    for broken in [
        "",
        "x",
        &text.replace(" 1536 ", " x "),
        &format!("{text}1 2\n"),
    ] {
        std::fs::write(&path, broken).unwrap();
        assert!(
            matches!(third.load_tuning(&path), Err(Error::Tuning(_))),
            "{broken}"
        );
    }
    std::fs::remove_file(&path).unwrap();
    assert!(matches!(
        first.save_tuning(path.join("x")),
        Err(Error::Tuning(_))
    ));
}

#[test]
fn misuse_is_an_error() {
    let s = stream();
    let mut blas = Blas::new(&s).unwrap();
    let a = Buffer::<f32>::zeroed(&s, 6).unwrap();
    let mut c = Buffer::<f32>::zeroed(&s, 4).unwrap();
    let bad = |r: hpc::Result<MatRef<f32>>| matches!(r, Err(Error::InvalidMatrix { .. }));
    assert!(bad(MatRef::new(&a, 7, 1)));
    assert!(bad(MatRef::with_layout(&a, 1, 2, 3, 2))); // one element too far
    assert!(bad(MatRef::with_layout(&a, 0, 3, 2, 2))); // columns overlap
    assert!(bad(MatRef::with_layout(&a, 7, 0, 0, 1)));
    assert!(bad(MatRef::with_layout(&a, 0, 1, usize::MAX, usize::MAX)));
    assert!(MatRef::with_layout(&a, 1, 2, 2, 3).is_ok()); // ends exactly at 6

    let v = MatRef::new(&a, 2, 3).unwrap();
    let e = blas
        .gemm(1.0, v, v, 0.0, MatMut::new(&mut c, 2, 2).unwrap())
        .unwrap_err();
    assert_eq!(e.to_string(), "cannot multiply 2x3 by 2x3 into 2x2");
    blas.gemm(1.0, v, v.t(), 0.0, MatMut::new(&mut c, 2, 2).unwrap())
        .unwrap();
    let e = blas.tune(1.0, v, v, 0.0, MatMut::new(&mut c, 2, 2).unwrap());
    assert!(matches!(e, Err(Error::ShapeMismatch { .. })));
    let empty = MatRef::new(&a, 0, 2).unwrap();
    let t = blas.tune(
        1.0,
        empty.t(),
        empty,
        1.0,
        MatMut::new(&mut c, 2, 2).unwrap(),
    );
    assert!(t.unwrap().after.is_zero());

    let Some(other) = Device::all()
        .unwrap()
        .into_iter()
        .find(|&d| d != s.device())
    else {
        eprintln!("skipped device check: only one GPU");
        return;
    };
    // SAFETY: never read.
    let far = unsafe { Buffer::<f32>::uninit(other, 6) }.unwrap();
    let far = MatRef::new(&far, 2, 3).unwrap();
    let e = blas.gemm(1.0, v, far.t(), 0.0, MatMut::new(&mut c, 2, 2).unwrap());
    assert_eq!(
        e,
        Err(Error::DeviceMismatch {
            stream: s.device(),
            other
        })
    );
}
