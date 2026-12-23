//! Attention against plain CPU loops. Needs a discrete AMD GPU.
#![cfg(all(feature = "rocblas", feature = "miopen"))]

use hpc::{
    Buffer, Device, Error, Stream,
    blas::{Blas, Scalar},
    nn::{Attention, AttentionState, Element, KvCache, Mask, Nn, TensorMut, TensorRef, bf16, f16},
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

const HEADS: usize = 3;
const WIDTH: usize = 12;
/// More than most cases use, to see that unused room does no harm.
const BATCH: usize = 4;
const TOKENS: usize = 9;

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

/// The definition, for `qkv` of shape `[texts, tokens, 3 * WIDTH]`.
fn attention(qkv: &[f64], tokens: usize, mask: Mask) -> Vec<f64> {
    let size = WIDTH / HEADS;
    let mut y = vec![0.0; qkv.len() / 3];
    for (text, y) in y.chunks_mut(tokens * WIDTH).enumerate() {
        let row = |token: usize, part: usize, head: usize| {
            let start = ((text * tokens + token) * 3 + part) * WIDTH + head * size;
            &qkv[start..start + size]
        };
        for (head, t) in (0..HEADS).flat_map(|h| (0..tokens).map(move |t| (h, t))) {
            let seen = if mask == Mask::Causal { t + 1 } else { tokens };
            let fit = |other| {
                let pairs = row(t, 0, head).iter().zip(row(other, 1, head));
                let dot: f64 = pairs.map(|(q, k)| q * k).sum();
                (dot / (size as f64).sqrt()).exp()
            };
            let fits: Vec<f64> = (0..seen).map(fit).collect();
            let sum: f64 = fits.iter().sum();
            for (other, fit) in fits.iter().enumerate() {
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

fn forward_and_backward<T: Num>() {
    let s = stream();
    let (mut nn, mut blas) = (Nn::new(&s).unwrap(), Blas::new(&s).unwrap());
    let mut a = Attention::<T>::new(&s, HEADS, [BATCH, TOKENS, WIDTH]).unwrap();
    let mut state = AttentionState::new(&s, &a).unwrap();
    // The large one first, so that the others find something left behind.
    let mut cases = vec![(BATCH, TOKENS, Mask::None), (BATCH, TOKENS, Mask::Causal)];
    cases.extend([
        (2, 5, Mask::Causal),
        (3, 7, Mask::None),
        (1, 1, Mask::Causal),
    ]);
    for (texts, tokens, mask) in cases {
        let what = format!("{texts} texts of {tokens} tokens, {mask:?}");
        let n = texts * tokens * WIDTH;
        let (qkv, dy) = (data::<T>(3 * n, 1), data::<T>(n, 2));
        let (inputs, outputs) = ([texts, tokens, 3 * WIDTH], [texts, tokens, WIDTH]);
        let (gx, gdy) = (upload::<T>(&s, &qkv), upload::<T>(&s, &dy));
        let (mut y, mut dx) = (room::<T>(&s, n), room::<T>(&s, 3 * n));
        a.forward(
            &mut nn,
            &mut blas,
            mask,
            TensorRef::new(&gx, &inputs).unwrap(),
            TensorMut::new(&mut y, &outputs).unwrap(),
            &mut state,
        )
        .unwrap();
        verify(&s, &what, &y, &attention(&qkv, tokens, mask), 2.0 * T::EPS);

        a.backward(
            &mut nn,
            &mut blas,
            TensorRef::new(&gdy, &outputs).unwrap(),
            &state,
            TensorMut::new(&mut dx, &inputs).unwrap(),
        )
        .unwrap();
        let mut moved = qkv.clone();
        let slope = |i: usize| {
            let mut loss = |h: f64| {
                moved[i] = qkv[i] + h;
                let y = attention(&moved, tokens, mask);
                moved[i] = qkv[i];
                y.iter().zip(&dy).map(|(y, d)| y * d).sum::<f64>()
            };
            (loss(1e-5) - loss(-1e-5)) / 2e-5
        };
        let expected: Vec<f64> = (0..3 * n).map(slope).collect();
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

/// Adds tokens in pieces, and compares with whole texts.
fn extending<T: Num>() {
    let s = stream();
    let (mut nn, mut blas) = (Nn::new(&s).unwrap(), Blas::new(&s).unwrap());
    let mut a = Attention::<T>::new(&s, HEADS, [BATCH, TOKENS, WIDTH]).unwrap();
    let mut cache = KvCache::new(&s, &a).unwrap();
    assert_eq!((cache.len(), cache.capacity()), (0, TOKENS));
    for (texts, pieces) in [
        (BATCH, &[1; TOKENS][..]),
        (1, &[4, 1, 1, 3]),
        (3, &[2, 5]),
        (2, &[TOKENS]),
    ] {
        cache.clear();
        assert!(cache.is_empty());
        let tokens: usize = pieces.iter().sum();
        let qkv = data::<T>(texts * tokens * 3 * WIDTH, texts as u32);
        let expected = attention(&qkv, tokens, Mask::Causal);
        // The rows from `start` on in each text.
        let part = |x: &[f64], features: usize, start: usize, len: usize| -> Vec<f64> {
            x.chunks(tokens * features)
                .flat_map(|text| text[start * features..(start + len) * features].to_vec())
                .collect()
        };
        let mut start = 0;
        for &len in pieces {
            let x = upload::<T>(&s, &part(&qkv, 3 * WIDTH, start, len));
            let mut y = room::<T>(&s, texts * len * WIDTH);
            a.extend(
                &mut nn,
                &mut blas,
                TensorRef::new(&x, &[texts, len, 3 * WIDTH]).unwrap(),
                TensorMut::new(&mut y, &[texts, len, WIDTH]).unwrap(),
                &mut cache,
            )
            .unwrap();
            let what = format!("{texts} texts, {len} tokens after {start}");
            verify(
                &s,
                &what,
                &y,
                &part(&expected, WIDTH, start, len),
                2.0 * T::EPS,
            );
            start += len;
            assert_eq!(cache.len(), start);
        }
    }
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
    let mut cache = KvCache::new(&s, &a).unwrap();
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
    let mut wrong = KvCache::new(&s, &other).unwrap();
    let r = a.extend(nn, blas, x(&[2, 4, 36]), y!(2, 4, 12), &mut wrong);
    invalid(r, "other sizes");

    a.forward(nn, blas, causal, x(&[2, 3, 36]), y!(2, 3, 12), &mut state)
        .unwrap();
    let r = a.backward(nn, blas, x(&[2, 4, 12]), &state, y!(2, 4, 36));
    invalid(r, "last forward pass");

    a.extend(nn, blas, x(&[2, 3, 36]), y!(2, 3, 12), &mut cache)
        .unwrap();
    let r = a.extend(nn, blas, x(&[1, 1, 36]), y!(1, 1, 12), &mut cache);
    invalid(r, "holds 2 texts");
    let r = a.extend(nn, blas, x(&[2, 2, 36]), y!(2, 2, 12), &mut cache);
    invalid(r, "no room");
    assert_eq!(cache.len(), 3);
    a.extend(nn, blas, x(&[2, 1, 36]), y!(2, 1, 12), &mut cache)
        .unwrap();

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
