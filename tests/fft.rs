//! Fourier transforms against their definition, computed on the CPU in `f64`. Needs a
//! discrete AMD GPU. Run with `cargo test --features hipfft`.
#![cfg(feature = "hipfft")]

use hpc::{
    Buffer, Device, Error, Pool, Stream,
    fft::{Complex, Fft, Real, RealFft},
};

type C = Complex<f64>;

trait Num: Real + PartialEq + std::fmt::Debug {
    const EPS: f64;
    fn new(x: f64) -> Self;
    fn get(self) -> f64;
}
impl Num for f32 {
    const EPS: f64 = f32::EPSILON as f64;
    fn new(x: f64) -> Self {
        x as f32
    }
    fn get(self) -> f64 {
        self.into()
    }
}
impl Num for f64 {
    const EPS: f64 = f64::EPSILON;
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

/// Repeatable values in -1..1, as `T` holds them.
fn random<T: Num>(n: usize, seed: u32) -> Vec<f64> {
    let mut state = seed * 7919 + 1;
    let mut next = || {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        T::new(f64::from(state >> 8) / f64::from(1 << 23) - 1.0).get()
    };
    (0..n).map(|_| next()).collect()
}

/// The definition, one dimension after another.
fn forward(x: &[C], shape: &[usize]) -> Vec<C> {
    let mut x = x.to_vec();
    for d in 0..shape.len() {
        let (n, step) = (shape[d], shape[d + 1..].iter().product::<usize>());
        let turn = |i: usize| C::from_polar(1.0, -std::f64::consts::TAU * i as f64 / n as f64);
        let turns: Vec<C> = (0..n).map(turn).collect();
        let from = x.clone();
        for (i, x) in x.iter_mut().enumerate() {
            let k = i / step % n;
            let start = i - k * step;
            *x = (0..n)
                .map(|j| from[start + j * step] * turns[j * k % n])
                .sum();
        }
    }
    x
}

const OUTSIDE: f64 = 77.0;
const EXTRA: usize = 9;

/// With some elements after the end, which have to stay as they are.
fn upload<T: Num>(s: &Stream, x: &[f64]) -> Buffer<T> {
    let extra = [OUTSIDE; EXTRA];
    let all: Vec<T> = x.iter().chain(&extra).map(|&x| T::new(x)).collect();
    Buffer::from_slice(s, &all).unwrap()
}
fn upload_complex<T: Num>(s: &Stream, x: &[C]) -> Buffer<Complex<T>> {
    let extra = [C::new(OUTSIDE, 0.0); EXTRA];
    let all = x.iter().chain(&extra);
    let all: Vec<_> = all
        .map(|c| Complex::new(T::new(c.re), T::new(c.im)))
        .collect();
    Buffer::from_slice(s, &all).unwrap()
}

#[track_caller]
fn read<T: Num>(s: &Stream, x: &Buffer<T>) -> Vec<C> {
    let mut x: Vec<C> = s.read(x).unwrap().iter().map(|x| x.get().into()).collect();
    let extra = x.split_off(x.len() - EXTRA);
    assert!(extra.iter().all(|x| x.re == OUTSIDE), "wrote past the end");
    x
}
#[track_caller]
fn read_complex<T: Num>(s: &Stream, x: &Buffer<Complex<T>>) -> Vec<C> {
    let x = s.read(x).unwrap();
    let mut x: Vec<C> = x.iter().map(|c| C::new(c.re.get(), c.im.get())).collect();
    let extra = x.split_off(x.len() - EXTRA);
    assert!(extra.iter().all(|x| x.re == OUTSIDE), "wrote past the end");
    x
}

/// `scale` is how large the results can be.
#[track_caller]
fn near<T: Num>(what: &str, got: &[C], expected: &[C], scale: f64) {
    assert_eq!(got.len(), expected.len());
    for (i, (g, e)) in got.iter().zip(expected).enumerate() {
        let error = (g - e).norm();
        assert!(error <= 20.0 * T::EPS * scale, "{what} [{i}]: {g}, not {e}");
    }
}

const SHAPES: [&[usize]; 16] = [
    &[1],
    &[2],
    &[7],
    &[16],
    &[60],
    &[101],
    &[1000],
    &[1021], // needs another method
    &[1, 6],
    &[5, 8],
    &[16, 9],
    &[33, 64],
    &[64, 128],
    &[3, 4, 5],
    &[8, 6, 10],
    &[16, 32, 16],
];

fn complex<T: Num>() {
    let s = stream();
    for (shape, batch) in SHAPES
        .into_iter()
        .flat_map(|shape| [(shape, 1), (shape, 3)])
    {
        let one: usize = shape.iter().product();
        let n = one * batch;
        let what = format!("{batch} of {shape:?}");
        let parts = random::<T>(2 * n, 1);
        let x: Vec<C> = parts.chunks(2).map(|c| C::new(c[0], c[1])).collect();
        let y: Vec<C> = x.chunks(one).flat_map(|x| forward(x, shape)).collect();
        let large = (one as f64).sqrt() * 4.0;

        let mut fft = Fft::<T>::new(&s, shape, batch).unwrap();
        assert_eq!(fft.len(), n);
        let gx = upload_complex::<T>(&s, &x);
        let mut gy = upload_complex::<T>(&s, &vec![C::ZERO; n]);
        fft.forward(&gx, &mut gy).unwrap();
        near::<T>(&what, &read_complex(&s, &gy), &y, large);
        assert_eq!(read_complex(&s, &gx), x, "{what}: changed its input");

        let before = read_complex(&s, &gy);
        let mut back = upload_complex::<T>(&s, &vec![C::ZERO; n]);
        fft.backward(&gy, &mut back).unwrap();
        near::<T>(&what, &read_complex(&s, &back), &x, 4.0);
        assert_eq!(read_complex(&s, &gy), before, "{what}: changed its input");

        fft.forward_in_place(&mut back).unwrap();
        near::<T>(&what, &read_complex(&s, &back), &y, 2.0 * large);
        fft.backward_in_place(&mut back).unwrap();
        near::<T>(&what, &read_complex(&s, &back), &x, 8.0);
    }
}

fn real<T: Num>() {
    let s = stream();
    for (shape, batch) in SHAPES
        .into_iter()
        .flat_map(|shape| [(shape, 1), (shape, 3)])
    {
        let one: usize = shape.iter().product();
        let last = shape[shape.len() - 1];
        let what = format!("{batch} of {shape:?}, real");
        let x = random::<T>(one * batch, 1);
        let all: Vec<C> = x.iter().map(|&x| x.into()).collect();
        let y = all.chunks(one).flat_map(|x| forward(x, shape));
        let half = y.enumerate().filter(|(i, _)| i % last <= last / 2);
        let half: Vec<C> = half.map(|(_, y)| y).collect();

        let mut fft = RealFft::<T>::new(&s, shape, batch).unwrap();
        assert_eq!((fft.real_len(), fft.complex_len()), (x.len(), half.len()));
        let gx = upload::<T>(&s, &x);
        let mut gy = upload_complex::<T>(&s, &vec![C::ZERO; half.len()]);
        fft.forward(&gx, &mut gy).unwrap();
        let large = (one as f64).sqrt() * 4.0;
        near::<T>(&what, &read_complex(&s, &gy), &half, large);
        assert_eq!(read(&s, &gx), all, "{what}: changed its input");

        let mut back = upload::<T>(&s, &vec![0.0; x.len()]);
        fft.backward(&mut gy, &mut back).unwrap();
        near::<T>(&what, &read(&s, &back), &all, 4.0);
        read_complex(&s, &gy); // nothing after the end has changed
    }
}

#[test]
fn complex_f32() {
    complex::<f32>();
}

#[test]
fn complex_f64() {
    complex::<f64>();
}

#[test]
fn real_f32() {
    real::<f32>();
}

#[test]
fn real_f64() {
    real::<f64>();
}

/// Too large to compute from the definition, but one wave has one frequency.
#[test]
fn finds_a_wave_in_a_long_signal() {
    let s = stream();
    for n in [1 << 20, 1 << 23, 3 * 5 * 7 * 11 * 13 * 17, 1_000_003] {
        let mut fft = RealFft::<f64>::new(&s, &[n], 1).unwrap();
        let turn = |i: usize| (i * 12345 % n) as f64 / n as f64 * std::f64::consts::TAU;
        let x: Vec<f64> = (0..n).map(|i| turn(i).cos()).collect();
        let gx = Buffer::from_slice(&s, &x).unwrap();
        let mut y = Buffer::zeroed(&s, fft.complex_len()).unwrap();
        fft.forward(&gx, &mut y).unwrap();
        for (k, c) in s.read(&y).unwrap().into_iter().enumerate() {
            let e = if k == 12345 { 0.5 } else { 0.0 };
            assert!((c / n as f64 - e).norm() < 1e-13, "{n} [{k}]: {c}");
        }
        let mut back = Buffer::zeroed(&s, n).unwrap();
        fft.backward(&mut y, &mut back).unwrap();
        let back = s.read(&back).unwrap();
        assert!(back.iter().zip(&x).all(|(a, b)| (a - b).abs() < 1e-13));
    }
}

/// Everything is queued without waiting, on memory of a pool, and the transform and
/// buffers are dropped while the GPU may still use them.
#[test]
fn queued_work_survives_drops() {
    let s = stream();
    let pool = Pool::new(&s);
    let n = 1 << 18;
    let x: Vec<Complex<f32>> = random::<f32>(2 * n, 1)
        .chunks(2)
        .map(|c| Complex::new(c[0] as f32, c[1] as f32))
        .collect();
    let mut result = Buffer::zeroed(&s, n).unwrap();
    for _ in 0..10 {
        let gx = Buffer::from_slice(&s, &x).unwrap();
        let mut fft = Fft::<f32>::new(&s, &[512, 512], 1).unwrap();
        let mut y = pool.zeroed(n).unwrap();
        fft.forward(&gx, &mut y).unwrap();
        fft.backward(&y, &mut result).unwrap();
        drop((gx, y, fft));
        for (a, b) in s.read(&result).unwrap().iter().zip(&x) {
            assert!((a - b).norm() < 1e-5);
        }
    }
}

#[test]
fn misuse_is_an_error() {
    fn invalid<T>(r: hpc::Result<T>, part: &str) {
        match r.map(drop) {
            Err(Error::InvalidTransform(why)) => assert!(why.contains(part), "{why}"),
            r => panic!("expected an error about {part:?}, got {r:?}"),
        }
    }
    let s = stream();
    invalid(Fft::<f32>::new(&s, &[], 1), "1 of []");
    invalid(Fft::<f32>::new(&s, &[2, 2, 2, 2], 1), "[2, 2, 2, 2]");
    invalid(Fft::<f32>::new(&s, &[4, 0], 1), "[4, 0]");
    invalid(RealFft::<f64>::new(&s, &[4], 0), "0 of [4]");
    let huge = Fft::<f64>::new(&s, &[1 << 30, 1 << 30], 1).map(drop);
    assert_eq!(huge, Err(Error::SizeOverflow));

    let mut fft = RealFft::<f32>::new(&s, &[4, 6], 2).unwrap();
    assert_eq!((fft.real_len(), fft.complex_len()), (48, 32));
    let (mut real, mut few_real) = (
        Buffer::<f32>::zeroed(&s, 48).unwrap(),
        Buffer::<f32>::zeroed(&s, 47).unwrap(),
    );
    let (mut complex, mut few) = (
        Buffer::zeroed(&s, 32).unwrap(),
        Buffer::zeroed(&s, 31).unwrap(),
    );
    invalid(fft.forward(&few_real, &mut complex), "input");
    invalid(fft.forward(&real, &mut few), "output");
    invalid(
        fft.backward(&mut few, &mut real),
        "needs 32 elements, not 31",
    );
    invalid(
        fft.backward(&mut complex, &mut few_real),
        "needs 48 elements, not 47",
    );
    fft.forward(&real, &mut complex).unwrap();
}
