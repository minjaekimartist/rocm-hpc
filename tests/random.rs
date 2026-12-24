//! Checks the statistics of random numbers. Needs a discrete AMD GPU.
//! Run with `cargo test --features hiprand`.
#![cfg(feature = "hiprand")]

use hpc::{
    Buffer, Device, Error, Pool, Stream,
    random::{Random, Real},
};

const N: usize = 1_000_000;

fn stream() -> Stream {
    Stream::new(Device::first_discrete().unwrap()).unwrap()
}

fn real<T: Real + Into<f64>>(
    s: &Stream,
    n: usize,
    fill: impl FnOnce(&mut Buffer<T>) -> hpc::Result<()>,
) -> Vec<f64> {
    let mut b = Buffer::zeroed(s, n).unwrap();
    fill(&mut b).unwrap();
    s.read(&b).unwrap().into_iter().map(Into::into).collect()
}

/// Checks that all of these are from a distribution, given the probability of being at
/// most `x`, and that neighbors have nothing to do with each other. By chance, that goes
/// wrong less than once in a million times, and always gives the same result for a seed.
fn check(what: &str, values: &[f64], below: impl Fn(f64) -> f64) {
    let n = values.len() as f64;
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let far = sorted.iter().enumerate().map(|(i, &x)| {
        let p = below(x);
        (p - i as f64 / n).abs().max((p - (i + 1) as f64 / n).abs())
    });
    let far = far.fold(0.0, f64::max) * n.sqrt();
    assert!(far < 2.7, "{what}: not the right distribution, {far}");
    for lag in [1, 2, 3, 4, 7, 64, 1000, 1024] {
        let pairs = values.iter().zip(&values[lag..]);
        let sum: f64 = pairs
            .map(|(&a, &b)| (below(a) - 0.5) * (below(b) - 0.5))
            .sum();
        let sigmas = sum * 12.0 / (n - lag as f64).sqrt();
        assert!(
            sigmas.abs() < 5.5,
            "{what}: related at a distance of {lag}, {sigmas}"
        );
    }
}

/// The probability of a normal number below `x`, by adding up the bell curve.
fn normal_below() -> impl Fn(f64) -> f64 {
    const STEP: f64 = 1e-3;
    let curve = |x: f64| (-x * x / 2.0).exp() / std::f64::consts::TAU.sqrt();
    let mut sums = vec![0.0];
    for i in 0..16000 {
        let x = -8.0 + (i as f64 + 0.5) * STEP;
        sums.push(sums[i] + curve(x) * STEP);
    }
    move |x| {
        let at = ((x + 8.0) / STEP).clamp(0.0, 15999.0);
        let i = at as usize;
        sums[i] + (sums[i + 1] - sums[i]) * (at - i as f64)
    }
}

fn distributions<T: Real + Into<f64>>(of: fn(f64) -> T) {
    let s = stream();
    let mut random = Random::new(&s, 1).unwrap();
    let below = normal_below();
    // Several calls in a row, since each goes on from the last one.
    let mut all = Vec::new();
    for n in [N, 1, 7, 100_001] {
        let u = real::<T>(&s, n, |b| random.uniform(b));
        assert!(u.iter().all(|&u| u > 0.0 && u <= 1.0));
        all.extend(u);
    }
    check("uniform", &all, |x| x);
    let mut all = Vec::new();
    for n in [N, 1, 7, 100_001] {
        all.extend(real::<T>(&s, n, |b| random.normal(of(3.0), of(0.5), b)));
    }
    check("normal", &all, |x| below((x - 3.0) / 0.5));
    let same = real::<T>(&s, 99, |b| random.normal(of(-2.0), of(0.0), b));
    assert_eq!(same, [-2.0; 99]);
}

#[test]
fn distributions_f32() {
    distributions::<f32>(|x| x as f32);
}

#[test]
fn distributions_f64() {
    distributions::<f64>(|x| x);
}

#[test]
fn integers_have_random_bits() {
    let s = stream();
    let mut b = Buffer::zeroed(&s, N + 1).unwrap();
    Random::new(&s, 5).unwrap().integers(&mut b).unwrap();
    let all = s.read(&b).unwrap();
    for bit in 0..32 {
        let ones = all.iter().filter(|&v| v >> bit & 1 == 1).count() as f64;
        let sigmas = (ones - N as f64 / 2.0) / (N as f64 / 4.0).sqrt();
        assert!(sigmas.abs() < 5.5, "bit {bit}: {sigmas}");
    }
    let all: Vec<f64> = all
        .iter()
        .map(|&v| (f64::from(v) + 0.5) / 2f64.powi(32))
        .collect();
    check("integers", &all, |x| x);
}

#[test]
fn poisson_counts() {
    let s = stream();
    let mut random = Random::new(&s, 9).unwrap();
    // Small and large means use different methods.
    for mean in [0.01, 1.0, 12.5, 300.0, 5000.0, 1e6] {
        let mut b = Buffer::zeroed(&s, N + 1).unwrap();
        random.poisson(mean, &mut b).unwrap();
        let all = s.read(&b).unwrap();
        let n = all.len() as f64;
        let average = all.iter().map(|&v| f64::from(v)).sum::<f64>() / n;
        let square = |v: &u32| (f64::from(*v) - mean).powi(2);
        let variance = all.iter().map(square).sum::<f64>() / n;
        // Both are equal to the mean, up to chance.
        let [a, v] = [(mean / n).sqrt(), ((2.0 * mean * mean + mean) / n).sqrt()];
        assert!((average - mean).abs() < 5.5 * a, "{mean}: {average}");
        assert!((variance - mean).abs() < 5.5 * v, "{mean}: {variance}");
        if mean <= 12.5 {
            let mut p = (-mean).exp();
            for k in 0..20u32 {
                let count = all.iter().filter(|&&v| v == k).count() as f64;
                let error = (count - n * p).abs();
                assert!(
                    error < 6.0 * (n * p).sqrt() + 6.0,
                    "{mean}, {k}: {count}, {}",
                    n * p
                );
                p *= mean / f64::from(k + 1);
            }
        }
    }
}

#[test]
fn seeds_decide() {
    let s = stream();
    let numbers = |seed: u64| {
        let mut random = Random::new(&s, seed).unwrap();
        let first = real::<f32>(&s, 1001, |b| random.uniform(b));
        [first, real::<f32>(&s, 1001, |b| random.uniform(b))]
    };
    let seeds = [0, 1, 2, 1 << 32, u64::MAX];
    let mut all: Vec<Vec<f64>> = Vec::new();
    for seed in seeds {
        assert_eq!(numbers(seed), numbers(seed), "{seed}");
        all.extend(numbers(seed));
    }
    for (i, a) in all.iter().enumerate() {
        for b in &all[..i] {
            let same = a.iter().zip(b).filter(|(a, b)| a == b).count();
            assert!(same < 5, "{i}: {same} are the same");
        }
    }
}

#[test]
fn misuse_is_an_error() {
    let s = stream();
    let mut random = Random::new(&s, 0).unwrap();
    let mut b = Buffer::<f32>::zeroed(&s, 10).unwrap();
    let mut counts = Buffer::<u32>::zeroed(&s, 10).unwrap();
    let wrong = |r| assert!(matches!(r, Err(Error::InvalidDistribution(_))), "{r:?}");
    for (mean, deviation) in [
        (0.0, -1.0),
        (f32::NAN, 1.0),
        (0.0, f32::NAN),
        (f32::INFINITY, 1.0),
    ] {
        wrong(random.normal(mean, deviation, &mut b));
    }
    for mean in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        wrong(random.poisson(mean, &mut counts));
    }
    assert_eq!(s.read(&b).unwrap(), [0.0; 10]);
    let mut empty = Buffer::<f64>::zeroed(&s, 0).unwrap();
    random.uniform(&mut empty).unwrap();
    random.normal(0.0, 1.0, &mut empty).unwrap();
    // Dropping everything at once with work in the queue, and memory from a pool.
    let pool = Pool::new(&s);
    let mut large = pool.zeroed::<f64>(20_000_000).unwrap();
    random.normal(0.0, 1.0, &mut large).unwrap();
    drop((random, large));
    s.synchronize().unwrap();
}
