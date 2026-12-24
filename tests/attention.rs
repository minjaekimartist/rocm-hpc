//! Attention against plain CPU loops. Needs a discrete AMD GPU.
#![cfg(all(feature = "rocblas", feature = "miopen"))]

use hpc::{
    Buffer, Device, Error, Stream,
    blas::{Blas, Scalar},
    nn::{
        Attention, AttentionState, Element, HeadNorm, KvCache, Mask, Nn, RotaryScaling, TensorMut,
        TensorRef, bf16, f16,
    },
};

trait Num: Element + Scalar<Factor = f32> {
    /// Allowed error for values around 1.
    const EPS: f64;
    fn new(x: f64) -> Self;
    fn get(self) -> f64;
}
macro_rules! num {
    ($($t:ty, $eps:expr, $new:expr;)*) => {$(
        impl Num for $t {
            const EPS: f64 = $eps;
            fn new(x: f64) -> Self {
                $new(x)
            }
            fn get(self) -> f64 {
                self.into()
            }
        }
    )*};
}
num! {
    f32, 1e-5, |x| x as f32;
    f16, 6e-3, f16::from_f64;
    bf16, 4e-2, bf16::from_f64;
}

const HEADS: usize = 4;
const WIDTH: usize = 16;
/// More than most cases use, to see that unused room does no harm.
const BATCH: usize = 4;
const TOKENS: usize = 9;

#[derive(Debug, Clone, Copy)]
struct Kind {
    /// Base of rotary positions.
    base: Option<f64>,
    scaling: Option<RotaryScaling>,
    kv_heads: usize,
}

impl Kind {
    fn all() -> [Kind; 5] {
        let new = |base, scaling, kv_heads| Kind {
            base,
            scaling,
            kv_heads,
        };
        // With this base, the two pairs of a head make 3.2 and 0.7 turns in 20 tokens.
        // So the first stays the same, and the second becomes a mix or slower.
        let base = Some(20.0);
        let scaling = |low_freq_factor| RotaryScaling {
            factor: 4.0,
            low_freq_factor,
            high_freq_factor: 2.0,
            original_context: 20,
        };
        [
            new(None, None, HEADS),
            new(base, None, HEADS),
            new(None, None, 2),
            new(base, Some(scaling(0.5)), 2),
            new(base, Some(scaling(1.0)), 1),
        ]
    }

    /// Features of the query, key and value of a token.
    fn features(&self) -> usize {
        WIDTH + 2 * self.kv_heads * WIDTH / HEADS
    }
}

fn stream() -> Stream {
    Stream::new(Device::first_discrete().unwrap()).unwrap()
}

/// Repeatable values in -1.5..1.5, as `T` holds them.
fn data<T: Num>(n: usize, seed: u32) -> Vec<f64> {
    let mut state = seed * 7919 + 1;
    let mut next = || {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        T::new((f64::from(state >> 16) / 32768.0 - 1.0) * 1.5).get()
    };
    (0..n).map(|_| next()).collect()
}

fn upload<T: Num>(s: &Stream, x: &[f64]) -> Buffer<T> {
    Buffer::from_slice(s, &x.iter().map(|&x| T::new(x)).collect::<Vec<_>>()).unwrap()
}

/// Turns pairs of features as complex numbers.
fn rotate(x: &[f64], position: usize, kind: Kind) -> Vec<f64> {
    let Some(base) = kind.base else {
        return x.to_vec();
    };
    let pair = |(i, p): (usize, &[f64])| {
        let mut speed = 1.0 / base.powf(2.0 * i as f64 / x.len() as f64);
        if let Some(scaling) = kind.scaling {
            let [factor, low, high] = [
                scaling.factor,
                scaling.low_freq_factor,
                scaling.high_freq_factor,
            ]
            .map(f64::from);
            let turns = scaling.original_context as f64 * speed / std::f64::consts::TAU;
            if turns <= low {
                speed /= factor;
            } else if turns < high {
                let part = (turns - low) / (high - low);
                speed = part * speed + (1.0 - part) * speed / factor;
            }
        }
        let angle = position as f64 * speed;
        let (sin, cos) = angle.sin_cos();
        [p[0] * cos - p[1] * sin, p[0] * sin + p[1] * cos]
    };
    x.chunks(2).enumerate().flat_map(pair).collect()
}

/// The definition, for `qkv` of shape `[texts, tokens, kind.features()]`. With a causal
/// mask, tokens see only the last `TOKENS`.
fn attention(qkv: &[f64], tokens: usize, mask: Mask, kind: Kind) -> Vec<f64> {
    let size = WIDTH / HEADS;
    let mut y = vec![0.0; qkv.len() / kind.features() * WIDTH];
    for (text, y) in y.chunks_mut(tokens * WIDTH).enumerate() {
        let row = |token: usize, part: usize, head: usize| {
            let head = match part {
                0 => head,
                _ => HEADS + (part - 1) * kind.kv_heads + head * kind.kv_heads / HEADS,
            };
            let start = (text * tokens + token) * kind.features() + head * size;
            &qkv[start..start + size]
        };
        for (head, t) in (0..HEADS).flat_map(|h| (0..tokens).map(move |t| (h, t))) {
            let seen = match mask {
                Mask::Causal => (t + 1).saturating_sub(TOKENS)..t + 1,
                Mask::None => 0..tokens,
            };
            let query = rotate(row(t, 0, head), t, kind);
            let fit = |other| {
                let key = rotate(row(other, 1, head), other, kind);
                let dot: f64 = query.iter().zip(key).map(|(q, k)| q * k).sum();
                (dot / (size as f64).sqrt()).exp()
            };
            let fits: Vec<f64> = seen.clone().map(fit).collect();
            let sum: f64 = fits.iter().sum();
            for (other, fit) in seen.zip(&fits) {
                for (i, v) in row(other, 2, head).iter().enumerate() {
                    y[t * WIDTH + head * size + i] += fit / sum * v;
                }
            }
        }
    }
    y
}

/// Compares the start of `got`, and checks that the rest is untouched.
#[track_caller]
fn verify<T: Num>(s: &Stream, what: &str, got: &Buffer<T>, expected: &[f64], eps: f64) {
    let got = s.read(got).unwrap();
    for (i, (g, e)) in got.iter().zip(expected).enumerate() {
        let error = (g.get() - e).abs();
        assert!(
            error <= eps * e.abs().max(1.0),
            "{what} {} [{i}]: got {}, expected {e}",
            std::any::type_name::<T>(),
            g.get()
        );
    }
    assert!(got.len() > expected.len());
    assert!(
        got[expected.len()..].iter().all(|g| g.get() == 123.0),
        "{what}: wrote past the end"
    );
}

/// Room for `n` elements and some that have to stay as they are.
fn room<T: Num>(s: &Stream, n: usize) -> Buffer<T> {
    upload(s, &vec![123.0; n + 50])
}

fn new_attention<T: Num>(s: &Stream, kind: Kind, step: usize) -> Attention<T> {
    let a = Attention::with_step(s, HEADS, [BATCH, TOKENS, WIDTH], step).unwrap();
    let a = a.with_kv_heads(kind.kv_heads).unwrap();
    match (kind.base, kind.scaling) {
        (Some(base), Some(scaling)) => a.with_scaled_rotary(base as f32, scaling).unwrap(),
        (Some(base), None) => a.with_rotary(base as f32).unwrap(),
        _ => a,
    }
}

fn forward_and_backward<T: Num>() {
    Kind::all().into_iter().for_each(training_with::<T>);
}

fn training_with<T: Num>(kind: Kind) {
    let s = stream();
    let (mut nn, mut blas) = (Nn::new(&s).unwrap(), Blas::new(&s).unwrap());
    let mut a = new_attention::<T>(&s, kind, TOKENS);
    let mut state = AttentionState::new(&s, &a).unwrap();
    // The large one first, so that the others find something left behind.
    let mut cases = vec![(BATCH, TOKENS, Mask::None), (BATCH, TOKENS, Mask::Causal)];
    cases.extend([
        (2, 5, Mask::Causal),
        (3, 7, Mask::None),
        (1, 1, Mask::Causal),
    ]);
    for (texts, tokens, mask) in cases {
        let what = format!("{texts} texts of {tokens} tokens, {mask:?}, {kind:?}");
        let (n, features) = (texts * tokens * WIDTH, kind.features());
        let inputs = texts * tokens * features;
        let (qkv, dy) = (data::<T>(inputs, 1), data::<T>(n, 2));
        let (from, to) = ([texts, tokens, features], [texts, tokens, WIDTH]);
        let (gx, gdy) = (upload::<T>(&s, &qkv), upload::<T>(&s, &dy));
        let (mut y, mut dx) = (room::<T>(&s, n), room::<T>(&s, inputs));
        a.forward(
            &mut nn,
            &mut blas,
            mask,
            TensorRef::new(&gx, &from).unwrap(),
            TensorMut::new(&mut y, &to).unwrap(),
            &mut state,
        )
        .unwrap();
        verify(
            &s,
            &what,
            &y,
            &attention(&qkv, tokens, mask, kind),
            2.0 * T::EPS,
        );

        a.backward(
            &mut nn,
            &mut blas,
            TensorRef::new(&gdy, &to).unwrap(),
            &state,
            TensorMut::new(&mut dx, &from).unwrap(),
        )
        .unwrap();
        let mut moved = qkv.clone();
        let slope = |i: usize| {
            let mut loss = |h: f64| {
                moved[i] = qkv[i] + h;
                let y = attention(&moved, tokens, mask, kind);
                moved[i] = qkv[i];
                y.iter().zip(&dy).map(|(y, d)| y * d).sum::<f64>()
            };
            (loss(1e-5) - loss(-1e-5)) / 2e-5
        };
        let expected: Vec<f64> = (0..inputs).map(slope).collect();
        assert!(expected.iter().any(|d| d.abs() > 0.1));
        verify(
            &s,
            &format!("{what}, gradient"),
            &dx,
            &expected,
            6.0 * T::EPS,
        );
    }
}

/// The norm of queries and keys, and its gradients.
fn normalizing<T: Num>() {
    let s = stream();
    let mut nn = Nn::new(&s).unwrap();
    let size = WIDTH / HEADS;
    for kv_heads in [HEADS, 2, 1] {
        let kind = Kind {
            base: None,
            scaling: None,
            kv_heads,
        };
        let a = new_attention::<T>(&s, kind, TOKENS);
        let features = kind.features();
        for (texts, tokens) in [(1, 1), (2, 3), (BATCH, TOKENS)] {
            let what = format!("norm of {texts}x{tokens} with {kv_heads}");
            // The inputs and the two scales, one after another.
            let n = texts * tokens * features;
            let mut all = data::<T>(n, 1);
            all.extend([data::<T>(size, 2), data::<T>(size, 3)].concat());
            let norm = |all: &[f64]| -> Vec<f64> {
                let (x, scales) = all.split_at(n);
                let row = |(i, x): (usize, &[f64])| {
                    let scale = match i % (features / size) {
                        head if head < HEADS => &scales[..size],
                        head if head < HEADS + kv_heads => &scales[size..],
                        _ => return x.to_vec(),
                    };
                    let mean = x.iter().map(|x| x * x).sum::<f64>() / size as f64;
                    let y = x.iter().zip(scale);
                    y.map(|(x, s)| x * s / (mean + 1e-2).sqrt()).collect()
                };
                x.chunks(size).enumerate().flat_map(row).collect()
            };
            let by = 1.0 / ((texts * tokens) as f64).sqrt();
            let dy = data::<T>(n, 4).into_iter().map(|d| T::new(d * by).get());
            let dy: Vec<f64> = dy.collect();

            let shape = [texts, tokens, features];
            let (gx, gdy) = (upload::<T>(&s, &all[..n]), upload::<T>(&s, &dy));
            let q = upload::<T>(&s, &all[n..n + size]);
            let k = upload::<T>(&s, &all[n + size..]);
            let params = HeadNorm {
                query: TensorRef::new(&q, &[size]).unwrap(),
                key: TensorRef::new(&k, &[size]).unwrap(),
                epsilon: 1e-2,
            };
            let x = TensorRef::new(&gx, &shape).unwrap();
            let mut y = room::<T>(&s, n);
            let to = TensorMut::new(&mut y, &shape).unwrap();
            a.normalize(&mut nn, params, x, to).unwrap();
            verify(&s, &what, &y, &norm(&all), 3.0 * T::EPS);

            let mut dx = room::<T>(&s, n);
            let (mut dq, mut dk) = (room::<T>(&s, size), room::<T>(&s, size));
            a.normalize_backward(
                &mut nn,
                params,
                TensorRef::new(&gdy, &shape).unwrap(),
                x,
                TensorMut::new(&mut dx, &shape).unwrap(),
                TensorMut::new(&mut dq, &[size]).unwrap(),
                TensorMut::new(&mut dk, &[size]).unwrap(),
            )
            .unwrap();
            let mut moved = all.clone();
            let slope = |i: usize| {
                let mut loss = |h: f64| {
                    moved[i] = all[i] + h;
                    let y = norm(&moved);
                    moved[i] = all[i];
                    y.iter().zip(&dy).map(|(y, d)| y * d).sum::<f64>()
                };
                (loss(1e-5) - loss(-1e-5)) / 2e-5
            };
            let expected: Vec<f64> = (0..all.len()).map(slope).collect();
            let eps = 6.0 * T::EPS;
            verify(&s, &format!("{what}, dx"), &dx, &expected[..n], eps);
            verify(
                &s,
                &format!("{what}, dquery"),
                &dq,
                &expected[n..n + size],
                eps,
            );
            verify(
                &s,
                &format!("{what}, dkey"),
                &dk,
                &expected[n + size..],
                eps,
            );
        }
    }
}

#[test]
fn normalizing_f32() {
    normalizing::<f32>();
}

#[test]
fn normalizing_f16() {
    normalizing::<f16>();
}

#[test]
fn normalizing_bf16() {
    normalizing::<bf16>();
}

/// Texts grow by different numbers of tokens, end, and make room for others. Each
/// has to give the same as when computed alone and at once.
fn extending<T: Num>() {
    for kind in Kind::all() {
        extending_with::<T>(kind, TOKENS);
    }
    // The same in pieces, which needs less memory.
    let [first, .., last] = Kind::all();
    extending_with::<T>(first, 4);
    extending_with::<T>(last, 1);
}

fn extending_with<T: Num>(kind: Kind, step: usize) {
    let s = stream();
    let (mut nn, mut blas) = (Nn::new(&s).unwrap(), Blas::new(&s).unwrap());
    let features = kind.features();
    let mut a = new_attention::<T>(&s, kind, step);
    // Layers get different input, so that mixing them up shows.
    let mut cache = KvCache::new(&s, &a, 2).unwrap();
    assert_eq!((cache.lens(), cache.capacity()), (&[0; BATCH][..], TOKENS));
    // For each layer, the input of each text so far.
    let mut inputs = [vec![Vec::<f64>::new(); BATCH], vec![Vec::new(); BATCH]];
    let mut steps: Vec<(&[usize], &[usize])> = vec![
        // Texts to clear, and the new tokens of each.
        (&[], &[1, 1, 1, 1]),
        (&[], &[1, 1, 1, 1]),
        (&[], &[3, 0, 1, 7]),  // the last is full
        (&[3], &[1, 1, 1, 0]), // and rests
        (&[], &[1]),           // only the first
        (&[1], &[0, 5, 1, 2]), // others start next to longer ones
        (&[], &[0, 1]),
        (&[0, 1, 2, 3], &[9, 2]),
        (&[0], &[1, 1, 4]),
        (&[], &[8, 6, 5, 9]),
        (&[0, 1, 2, 3], &[4, 4, 4]),
    ];
    if kind.base.is_some() {
        // Texts of length 4, 4, 4 and 0 go on, until none of the tokens they had when
        // they became full is left.
        steps.push((&[], &[1, 1, 5, 1]));
        steps.extend([(&[][..], &[1, 1, 1, 1][..]); 17]);
        // One starts next to full ones, with several tokens.
        steps.extend([(&[1][..], &[1, 6, 0, 1][..]), (&[], &[1, 3, 1, 1])]);
        steps.extend([(&[][..], &[0, 1, 1][..]); 3]);
    }
    let mut pieces: Vec<(&[usize], Vec<usize>)> = Vec::new();
    for (mut clear, new) in steps {
        let mut left = new.to_vec();
        while left.iter().any(|&n| n > 0) {
            let piece: Vec<usize> = left.iter().map(|&n| n.min(step)).collect();
            left.iter_mut().zip(&piece).for_each(|(n, p)| *n -= p);
            pieces.push((std::mem::take(&mut clear), piece));
        }
    }
    for (i, (clear, new)) in pieces.into_iter().enumerate() {
        for &text in clear {
            cache.clear(text);
            inputs.iter_mut().for_each(|texts| texts[text].clear());
        }
        cache.advance(&mut nn, &new).unwrap();
        let most = *new.iter().max().unwrap();
        for (layer, texts) in inputs.iter_mut().enumerate() {
            // NaN where there is no token.
            let mut x = vec![f64::NAN; new.len() * most * features];
            let mut expected = vec![0.0; new.len() * most * WIDTH];
            for (t, &n) in new.iter().enumerate() {
                let tokens = data::<T>(n * features, (100 * i + 10 * t + layer) as u32);
                x[t * most * features..][..tokens.len()].copy_from_slice(&tokens);
                let text = &mut texts[t];
                text.extend(tokens);
                let len = text.len() / (features);
                assert_eq!(cache.lens()[t], len);
                if n > 0 {
                    let y = attention(text, len, Mask::Causal, kind);
                    expected[t * most * WIDTH..][..n * WIDTH]
                        .copy_from_slice(&y[(len - n) * WIDTH..]);
                }
            }
            let x = upload::<T>(&s, &x);
            let mut y = room::<T>(&s, expected.len());
            a.extend(
                &mut nn,
                &mut blas,
                layer,
                TensorRef::new(&x, &[new.len(), most, features]).unwrap(),
                TensorMut::new(&mut y, &[new.len(), most, WIDTH]).unwrap(),
                &mut cache,
            )
            .unwrap();
            verify(
                &s,
                &format!("step {i}, layer {layer}, {kind:?}"),
                &y,
                &expected,
                2.0 * T::EPS,
            );
        }
    }
}

/// One text full of NaN must not spoil its neighbors or the next in its place.
fn broken_texts<T: Num>() {
    for kv_heads in [HEADS, 2] {
        broken_text_with::<T>(Kind {
            base: None,
            scaling: None,
            kv_heads,
        });
    }
}

fn broken_text_with<T: Num>(kind: Kind) {
    let s = stream();
    let (mut nn, mut blas) = (Nn::new(&s).unwrap(), Blas::new(&s).unwrap());
    let mut a = new_attention::<T>(&s, kind, TOKENS);
    let mut cache = KvCache::new(&s, &a, 1).unwrap();
    let (features, n) = (kind.features(), 2 * WIDTH);
    let mut run = |cache: &mut KvCache<T>, x: &[f64], new: &[usize]| {
        cache.advance(&mut nn, new).unwrap();
        let most = *new.iter().max().unwrap();
        let x = upload::<T>(&s, x);
        let mut y = Buffer::<T>::zeroed(&s, new.len() * most * WIDTH).unwrap();
        a.extend(
            &mut nn,
            &mut blas,
            0,
            TensorRef::new(&x, &[new.len(), most, features]).unwrap(),
            TensorMut::new(&mut y, &[new.len(), most, WIDTH]).unwrap(),
            cache,
        )
        .unwrap();
        s.read(&y).unwrap()
    };
    let near = |a: &[T], b: &[f64]| {
        let mut pairs = a.iter().zip(b);
        a.len() == b.len() && pairs.all(|(a, b)| (a.get() - b).abs() < 3.0 * T::EPS)
    };
    let long = data::<T>(8 * features, 1);
    let mut x = long.clone();
    x.extend(vec![f64::NAN; 8 * features]);
    let y = run(&mut cache, &x, &[8, 8]);
    let expected = attention(&long, 8, Mask::Causal, kind);
    assert!(near(&y[..8 * WIDTH], &expected));
    assert!(y[8 * WIDTH..].iter().all(|y| y.get().is_nan()));

    // The first goes on, so that the second has many masked tokens.
    cache.clear(1);
    let (one, short) = (data::<T>(features, 2), data::<T>(2 * features, 3));
    let mut x = one.clone();
    x.extend(vec![0.0; features]);
    x.extend(&short);
    let y = run(&mut cache, &x, &[1, 2]);
    let whole = attention(&[long, one].concat(), 9, Mask::Causal, kind);
    assert!(near(&y[..WIDTH], &whole[8 * WIDTH..]));
    assert!(near(&y[n..], &attention(&short, 2, Mask::Causal, kind)));
}

macro_rules! each_type {
    ($($name:ident: $test:ident;)*) => {$(
        mod $name {
            use super::*;
            #[test]
            fn in_f32() {
                $test::<f32>();
            }
            #[test]
            fn in_f16() {
                $test::<f16>();
            }
            #[test]
            fn in_bf16() {
                $test::<bf16>();
            }
        }
    )*};
}
each_type! {
    training: forward_and_backward;
    cache: extending;
    broken: broken_texts;
}

/// Texts lose their last tokens and go on in another way.
fn shortening<T: Num>() {
    for kind in Kind::all() {
        let s = stream();
        let (mut nn, mut blas) = (Nn::new(&s).unwrap(), Blas::new(&s).unwrap());
        let mut a = new_attention::<T>(&s, kind, TOKENS);
        let mut cache = KvCache::new(&s, &a, 1).unwrap();
        let features = kind.features();
        let mut texts = vec![Vec::<f64>::new(); 3];
        // What to keep of each text, and the new tokens.
        let steps = [
            ([0, 0, 0], [3, 8, 5]),
            ([9, 9, 9], [5, 0, 3]), // all NaN
            ([3, 8, 9], [0, 1, 1]), // the first is shorter, but rests
            ([9, 9, 5], [1, 0, 0]), // and goes on with one token
            ([9, 1, 9], [2, 4, 4]), // another as well, next to a full one
            ([5, 0, 8], [1, 3, 1]),
        ];
        for (step, (keep, new)) in steps.into_iter().enumerate() {
            let most = *new.iter().max().unwrap();
            let mut x = vec![f64::NAN; 3 * most * features];
            let mut expected = Vec::new();
            for (t, text) in texts.iter_mut().enumerate() {
                cache.truncate(t, keep[t]).unwrap();
                text.truncate(keep[t] * features);
                let mut tokens = data::<T>(new[t] * features, (10 * step + t) as u32);
                if step == 1 {
                    // Later they are masked, but NaN times 0 is NaN.
                    tokens.fill(f64::NAN);
                }
                x[t * most * features..][..tokens.len()].copy_from_slice(&tokens);
                text.extend(tokens);
                let len = text.len() / features;
                let first = len - new[t];
                let y = attention(text, len, Mask::Causal, kind);
                expected.push(y[first * WIDTH..].to_vec());
            }
            cache.advance(&mut nn, &new).unwrap();
            let lens = texts.iter().map(|text| text.len() / features);
            assert!(lens.eq(cache.lens()[..3].iter().copied()));
            let x = upload::<T>(&s, &x);
            let mut y = Buffer::<T>::zeroed(&s, 3 * most * WIDTH).unwrap();
            a.extend(
                &mut nn,
                &mut blas,
                0,
                TensorRef::new(&x, &[3, most, features]).unwrap(),
                TensorMut::new(&mut y, &[3, most, WIDTH]).unwrap(),
                &mut cache,
            )
            .unwrap();
            let y = s.read(&y).unwrap();
            for (t, expected) in expected.iter().enumerate() {
                for (i, (y, e)) in y[t * most * WIDTH..].iter().zip(expected).enumerate() {
                    let near = (y.get() - e).abs() <= 3.0 * T::EPS * e.abs().max(1.0);
                    assert!(
                        near || y.get().is_nan() && e.is_nan(),
                        "step {step}, text {t} [{i}], {kind:?}: got {}, expected {e}",
                        y.get()
                    );
                }
            }
        }
    }
}

#[test]
fn shortening_f32() {
    shortening::<f32>();
}

#[test]
fn shortening_f16() {
    shortening::<f16>();
}

#[test]
fn shortening_bf16() {
    shortening::<bf16>();
}

#[test]
fn only_whole_texts_can_be_shortened() {
    let s = stream();
    let (mut nn, mut blas) = (Nn::new(&s).unwrap(), Blas::new(&s).unwrap());
    let mut a = Attention::<f32>::new(&s, 2, [1, 4, 8]).unwrap();
    a = a.with_rotary(100.0).unwrap();
    let mut cache = KvCache::new(&s, &a, 1).unwrap();
    let x = Buffer::<f32>::zeroed(&s, 4 * 24).unwrap();
    let mut y = Buffer::<f32>::zeroed(&s, 4 * 8).unwrap();
    let mut grow = |cache: &mut KvCache<f32>, n: usize| {
        cache.advance(&mut nn, &[n]).unwrap();
        let during = cache.truncate(0, 1);
        let x = TensorRef::new(&x, &[1, n, 24]).unwrap();
        let y = TensorMut::new(&mut y, &[1, n, 8]).unwrap();
        a.extend(&mut nn, &mut blas, 0, x, y, cache).unwrap();
        during
    };
    let fails = |r: hpc::Result<()>, part: &str| match r {
        Err(Error::InvalidLayer(why)) => assert!(why.contains(part), "{why}"),
        r => panic!("expected an error about {part:?}, got {r:?}"),
    };
    fails(grow(&mut cache, 4), "last step");
    cache.truncate(0, 7).unwrap();
    assert_eq!(cache.lens(), [4]);
    fails(grow(&mut cache, 1), "last step");
    fails(cache.truncate(0, 3), "lost its first");
    assert_eq!(cache.lens(), [5]);
    cache.truncate(0, 0).unwrap();
    assert_eq!(cache.lens(), [0]);
    let _ = grow(&mut cache, 4);
}

#[test]
fn misuse_is_an_error() {
    #[track_caller]
    fn invalid(r: hpc::Result<()>, part: &str) {
        match r {
            Err(Error::InvalidLayer(why)) => assert!(why.contains(part), "{why}"),
            r => panic!("expected an error about {part:?}, got {r:?}"),
        }
    }
    let s = stream();
    let (mut nn, mut blas) = (Nn::new(&s).unwrap(), Blas::new(&s).unwrap());
    let new = |heads, sizes| Attention::<f32>::new(&s, heads, sizes).map(drop);
    invalid(new(5, [1, 1, 12]), "5 heads");
    invalid(new(0, [1, 1, 12]), "0 heads");
    invalid(new(3, [1, 0, 12]), "0 tokens");
    assert!(matches!(new(1, [1, 1 << 16, 1]), Err(Error::SizeOverflow)));

    let mut a = Attention::<f32>::new(&s, 3, [2, 4, 12]).unwrap();
    let other = Attention::<f32>::new(&s, 2, [2, 4, 12]).unwrap();
    let mut state = AttentionState::new(&s, &a).unwrap();
    let mut cache = KvCache::new(&s, &a, 2).unwrap();
    let x = Buffer::<f32>::zeroed(&s, 1000).unwrap();
    let mut out = Buffer::<f32>::zeroed(&s, 1000).unwrap();
    let x = |shape: &[usize]| TensorRef::new(&x, shape).unwrap();
    macro_rules! y {
        ($($n:expr),*) => { TensorMut::new(&mut out, &[$($n),*]).unwrap() };
    }
    let causal = Mask::Causal;
    let (nn, blas) = (&mut nn, &mut blas);

    let r = a.backward(nn, blas, x(&[1, 4, 12]), &state, y!(1, 4, 36));
    invalid(r, "last forward pass");
    let r = a.forward(nn, blas, causal, x(&[3, 4, 36]), y!(3, 4, 12), &mut state);
    invalid(r, "expected up to");
    let r = a.forward(nn, blas, causal, x(&[2, 5, 36]), y!(2, 5, 12), &mut state);
    invalid(r, "expected up to");
    let r = a.forward(nn, blas, causal, x(&[2, 4, 12]), y!(2, 4, 12), &mut state);
    invalid(r, "expected up to");
    let r = a.forward(nn, blas, causal, x(&[8, 36]), y!(8, 12), &mut state);
    invalid(r, "3 dimensions");
    let r = a.forward(nn, blas, causal, x(&[2, 4, 36]), y!(2, 3, 12), &mut state);
    invalid(r, "y has shape");
    let mut wrong = AttentionState::new(&s, &other).unwrap();
    let r = a.forward(nn, blas, causal, x(&[2, 4, 36]), y!(2, 4, 12), &mut wrong);
    invalid(r, "other sizes");
    let mut wrong = KvCache::new(&s, &other, 1).unwrap();
    wrong.advance(nn, &[4, 4]).unwrap();
    let r = a.extend(nn, blas, 0, x(&[2, 4, 36]), y!(2, 4, 12), &mut wrong);
    invalid(r, "other sizes");

    a.forward(nn, blas, causal, x(&[2, 3, 36]), y!(2, 3, 12), &mut state)
        .unwrap();
    let r = a.backward(nn, blas, x(&[2, 4, 12]), &state, y!(2, 4, 36));
    invalid(r, "last forward pass");

    invalid(cache.advance(nn, &[1, 1, 1]), "3 texts");
    invalid(cache.advance(nn, &[0, 0]), "no new tokens");
    invalid(cache.advance(nn, &[]), "no new tokens");
    invalid(cache.advance(nn, &[1, 5]), "in text 1");
    let r = a.extend(nn, blas, 0, x(&[2, 3, 36]), y!(2, 3, 12), &mut cache);
    invalid(r, "advance first");
    cache.advance(nn, &[3, 1]).unwrap();
    let r = a.extend(nn, blas, 2, x(&[2, 3, 36]), y!(2, 3, 12), &mut cache);
    invalid(r, "layer 2 of a cache for 2");
    let r = a.extend(nn, blas, 0, x(&[2, 1, 36]), y!(2, 1, 12), &mut cache);
    invalid(r, "but the step for 2 and 3");
    a.extend(nn, blas, 0, x(&[2, 3, 36]), y!(2, 3, 12), &mut cache)
        .unwrap();
    let r = a.extend(nn, blas, 0, x(&[2, 3, 36]), y!(2, 3, 12), &mut cache);
    invalid(r, "advance first");
    invalid(cache.advance(nn, &[1, 1]), "layer 1 has not");
    a.extend(nn, blas, 1, x(&[2, 3, 36]), y!(2, 3, 12), &mut cache)
        .unwrap();
    invalid(cache.advance(nn, &[2, 1]), "in text 0");
    assert_eq!(cache.lens(), [3, 1]);
    cache.advance(nn, &[1, 3]).unwrap();
    cache.clear_all(); // also gives up the step
    cache.advance(nn, &[4, 4]).unwrap();

    let new = |heads, base| {
        let a = Attention::<f32>::new(&s, heads, [2, 4, 12]).unwrap();
        a.with_rotary(base)
    };
    invalid(new(4, 1e4).map(drop), "not 3 and");
    invalid(new(3, 0.0).map(drop), "and 0");
    invalid(new(3, f32::NAN).map(drop), "NaN");
    let rotary = new(3, 1e4).unwrap();
    let mut wrong = AttentionState::new(&s, &rotary).unwrap();
    let r = a.forward(nn, blas, causal, x(&[2, 4, 36]), y!(2, 4, 12), &mut wrong);
    invalid(r, "other sizes");
    let mut sliding = KvCache::new(&s, &rotary, 0).unwrap();
    sliding.advance(nn, &[3, 4]).unwrap();
    invalid(sliding.advance(nn, &[2, 1]), "one at a time");
    sliding.advance(nn, &[1, 1]).unwrap();
    assert_eq!(sliding.lens(), [4, 5]);
    invalid(sliding.advance(nn, &[1, 2]), "in text 1");

    let stepped = |step| Attention::<f32>::with_step(&s, 3, [2, 4, 12], step);
    invalid(stepped(0).map(drop), "cannot compute 0 of 4");
    invalid(stepped(5).map(drop), "cannot compute 5 of 4");
    let mut two = stepped(2).unwrap();
    let mut short = AttentionState::new(&s, &two).unwrap();
    let r = two.forward(nn, blas, causal, x(&[2, 3, 36]), y!(2, 3, 12), &mut short);
    invalid(r, "expected up to [2, 2, 36]");
    two.forward(nn, blas, causal, x(&[2, 2, 36]), y!(2, 2, 12), &mut short)
        .unwrap();
    let mut kept = KvCache::new(&s, &two, 0).unwrap();
    invalid(kept.advance(nn, &[2, 3]), "3 new tokens in text 1");
    kept.advance(nn, &[2, 2]).unwrap();
    kept.advance(nn, &[2, 1]).unwrap();
    assert_eq!((kept.lens(), kept.capacity()), (&[4, 3][..], 4));
    // Far more than what fits at once.
    Attention::<f32>::with_step(&s, 1, [1, 1 << 16, 1], 8).unwrap();

    let scaled = |factor, low_freq_factor, high_freq_factor, original_context| {
        let scaling = RotaryScaling {
            factor,
            low_freq_factor,
            high_freq_factor,
            original_context,
        };
        let a = Attention::<f32>::new(&s, 3, [2, 4, 12]).unwrap();
        a.with_scaled_rotary(1e4, scaling)
    };
    for (factor, low, high, context) in [
        (0.5, 1.0, 4.0, 8192),
        (f32::NAN, 1.0, 4.0, 8192),
        (8.0, 0.0, 4.0, 8192),
        (8.0, 4.0, 4.0, 8192),
        (8.0, 1.0, f32::INFINITY, 8192),
        (8.0, 1.0, 4.0, 0),
    ] {
        invalid(
            scaled(factor, low, high, context).map(drop),
            "scaling needs",
        );
    }
    let mut wrong = AttentionState::new(&s, &scaled(8.0, 1.0, 4.0, 8192).unwrap()).unwrap();
    let r = a.forward(nn, blas, causal, x(&[2, 4, 36]), y!(2, 4, 12), &mut wrong);
    invalid(r, "other sizes");

    let shared = |heads| Attention::<f32>::new(&s, 4, [2, 4, 16])?.with_kv_heads(heads);
    invalid(shared(0).map(drop), "share 0");
    invalid(shared(3).map(drop), "share 3");
    invalid(shared(8).map(drop), "share 8");
    let mut two = shared(2).unwrap();
    let mut wrong = AttentionState::new(&s, &shared(4).unwrap()).unwrap();
    let r = two.forward(nn, blas, causal, x(&[2, 4, 32]), y!(2, 4, 16), &mut wrong);
    invalid(r, "other sizes");
    let mut fits = AttentionState::new(&s, &two).unwrap();
    let r = two.forward(nn, blas, causal, x(&[2, 4, 48]), y!(2, 4, 16), &mut fits);
    invalid(r, "expected up to [2, 4, 32]");
    two.forward(nn, blas, causal, x(&[2, 4, 32]), y!(2, 4, 16), &mut fits)
        .unwrap();

    // Heads of 4 features, of which the queries have 4 and the others 2.
    let scales = Buffer::<f32>::zeroed(&s, 8).unwrap();
    let mut norm = |q, k, epsilon, from, to| {
        let norm = HeadNorm {
            query: TensorRef::new(&scales, &[q]).unwrap(),
            key: TensorRef::new(&scales, &[k]).unwrap(),
            epsilon,
        };
        let y = y!(2, 4, to);
        two.normalize(nn, norm, x(&[2, 4, from]), y)
    };
    norm(4, 4, 1e-6, 32, 32).unwrap();
    invalid(norm(8, 4, 1e-6, 32, 32), "query");
    invalid(norm(4, 8, 1e-6, 32, 32), "key");
    invalid(norm(4, 4, 0.0, 32, 32), "epsilon");
    invalid(norm(4, 4, 1e-6, 16, 16), "qkv");
    invalid(norm(4, 4, 1e-6, 32, 16), "y");

    let elsewhere = stream();
    let mut blas = Blas::new(&elsewhere).unwrap();
    let r = a.forward(
        nn,
        &mut blas,
        causal,
        x(&[2, 4, 36]),
        y!(2, 4, 12),
        &mut state,
    );
    invalid(r, "same stream");
}
