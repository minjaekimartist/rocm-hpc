//! MIOpen layers against plain CPU loops. Needs a discrete AMD GPU.
#![cfg(feature = "miopen")]

use hpc::{
    Buffer, Device, Error, Pool, Stream,
    nn::{
        Activation, BatchNorm, Conv2d, Element, FullElement, Nn, Pool2d, Pooling, TensorMut,
        TensorRef, bf16, f16,
    },
};

fn stream() -> Stream {
    Stream::new(Device::first_discrete().unwrap()).unwrap()
}

trait Num: Element {
    /// Allowed error, relative to values around 1.
    const EPS: f64;
    fn new(x: f64) -> Self;
    fn get(self) -> f64;
}
impl Num for f32 {
    const EPS: f64 = 2e-5;
    fn new(x: f64) -> Self {
        x as f32
    }
    fn get(self) -> f64 {
        self.into()
    }
}
impl Num for f16 {
    const EPS: f64 = 6e-3;
    fn new(x: f64) -> Self {
        f16::from_f64(x)
    }
    fn get(self) -> f64 {
        self.into()
    }
}
impl Num for bf16 {
    const EPS: f64 = 3e-2;
    fn new(x: f64) -> Self {
        bf16::from_f64(x)
    }
    fn get(self) -> f64 {
        self.into()
    }
}

/// Repeatable values in -2..2.
fn data<T: Num>(n: usize, seed: usize) -> Vec<T> {
    let mut state = seed as u32 * 7919 + 1;
    (0..n)
        .map(|_| {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            T::new(f64::from(state >> 16) / 16384.0 - 2.0)
        })
        .collect()
}

/// Runs a layer that writes `expected.len()` elements, plus guard elements that
/// it must leave alone, and compares.
#[track_caller]
fn compare<T: Num>(
    s: &Stream,
    what: &str,
    expected: &[f64],
    layer: impl FnOnce(&mut Buffer<T>) -> hpc::Result<()>,
) {
    let what = format!("{what} {}", std::any::type_name::<T>());
    let guard = T::new(123.0);
    let mut y = Buffer::from_slice(s, &vec![guard; expected.len() + 64]).unwrap();
    layer(&mut y).unwrap_or_else(|e| panic!("{what}: {e}"));
    let y = s.read(&y).unwrap();
    for (i, (y, &e)) in y.iter().zip(expected).enumerate() {
        let error = (y.get() - e).abs();
        assert!(
            error <= T::EPS * e.abs().max(1.0),
            "{what} [{i}]: got {}, expected {e}",
            y.get()
        );
    }
    assert!(
        y[expected.len()..].iter().all(|g| g.get() == 123.0),
        "{what}: wrote past the end"
    );
}

fn conv<T: Num>(nn: &mut Nn, c: Conv2d, x: [usize; 4], w: [usize; 4], with_bias: bool) {
    let s = nn.stream();
    let [n, ci, h, wd] = x;
    let [co, cg, fh, fw] = w;
    let out = |i: usize, size: usize, f: usize| {
        (size + 2 * c.padding[i] - c.dilation[i] * (f - 1) - 1) / c.stride[i] + 1
    };
    let (oh, ow) = (out(0, h, fh), out(1, wd, fw));
    let (dx, dw) = (
        data::<T>(n * ci * h * wd, 1),
        data::<T>(co * cg * fh * fw, 2),
    );
    // Keeps results near 1, so that errors are easy to judge.
    let dw: Vec<T> = dw
        .iter()
        .map(|v| T::new(v.get() / ((cg * fh * fw) as f64).sqrt()))
        .collect();
    let db = data::<T>(co, 3);
    let mut e = Vec::new();
    for b in 0..n {
        for o in 0..co {
            for (y, x) in (0..oh).flat_map(|y| (0..ow).map(move |x| (y, x))) {
                let mut sum = if with_bias { db[o].get() } else { 0.0 };
                for i in 0..cg {
                    let ch = o / (co / c.groups) * cg + i;
                    for (fy, fx) in (0..fh).flat_map(|y| (0..fw).map(move |x| (y, x))) {
                        let iy = y * c.stride[0] + fy * c.dilation[0];
                        let ix = x * c.stride[1] + fx * c.dilation[1];
                        let (Some(iy), Some(ix)) =
                            (iy.checked_sub(c.padding[0]), ix.checked_sub(c.padding[1]))
                        else {
                            continue;
                        };
                        if iy < h && ix < wd {
                            sum += dx[((b * ci + ch) * h + iy) * wd + ix].get()
                                * dw[((o * cg + i) * fh + fy) * fw + fx].get();
                        }
                    }
                }
                e.push(sum);
            }
        }
    }
    let (gx, gw) = (
        Buffer::from_slice(s, &dx).unwrap(),
        Buffer::from_slice(s, &dw).unwrap(),
    );
    let gb = Buffer::from_slice(s, &db).unwrap();
    // Twice: the second call takes the remembered algorithm.
    for _ in 0..2 {
        compare::<T>(s, &format!("{c:?} {x:?} {w:?}"), &e, |y| {
            nn.conv2d(
                &c,
                TensorRef::new(&gx, &x)?,
                TensorRef::new(&gw, &w)?,
                with_bias.then(|| TensorRef::new(&gb, &[co])).transpose()?,
                TensorMut::new(y, &[n, co, oh, ow])?,
            )
        });
    }
}

fn convs<T: Num>() {
    let s = stream();
    let mut nn = Nn::new(&s).unwrap();
    let d = Conv2d::default();
    conv::<T>(&mut nn, d, [2, 8, 9, 11], [16, 8, 1, 1], false);
    conv::<T>(
        &mut nn,
        Conv2d {
            padding: [1, 1],
            ..d
        },
        [2, 16, 14, 14],
        [32, 16, 3, 3],
        true,
    );
    conv::<T>(
        &mut nn,
        Conv2d {
            padding: [3, 3],
            stride: [2, 2],
            ..d
        },
        [2, 3, 32, 32],
        [8, 3, 7, 7],
        true,
    );
    conv::<T>(
        &mut nn,
        Conv2d {
            padding: [2, 0],
            stride: [1, 2],
            ..d
        },
        [1, 5, 12, 9],
        [7, 5, 5, 3],
        false,
    );
}

#[test]
fn conv2d_f32() {
    convs::<f32>();
    let s = stream();
    let mut nn = Nn::new(&s).unwrap();
    let d = Conv2d::default();
    conv::<f32>(
        &mut nn,
        Conv2d {
            dilation: [2, 2],
            padding: [2, 2],
            ..d
        },
        [2, 8, 16, 16],
        [8, 8, 3, 3],
        false,
    );
    conv::<f32>(
        &mut nn,
        Conv2d {
            groups: 4,
            padding: [1, 1],
            ..d
        },
        [2, 16, 10, 10],
        [8, 4, 3, 3],
        true,
    );
    conv::<f32>(
        &mut nn,
        Conv2d {
            groups: 16,
            padding: [1, 1],
            ..d
        },
        [2, 16, 10, 10],
        [16, 1, 3, 3],
        false,
    );
}

#[test]
fn conv2d_f16() {
    convs::<f16>();
}

#[test]
fn conv2d_bf16() {
    convs::<bf16>();
}

fn pools<T: Num + FullElement>() {
    let s = stream();
    let mut nn = Nn::new(&s).unwrap();
    let [n, c, h, w] = [2, 5, 13, 16];
    let x = data::<T>(n * c * h * w, 1);
    let gx = Buffer::from_slice(&s, &x).unwrap();
    for kind in [Pooling::Max, Pooling::Average, Pooling::AverageWithPadding] {
        for (window, stride, padding) in [
            ([2, 2], [2, 2], [0, 0]),
            ([3, 3], [2, 2], [1, 1]),
            ([3, 2], [1, 3], [1, 0]),
            ([13, 16], [1, 1], [0, 0]),
        ] {
            let out = |i: usize, size: usize| (size + 2 * padding[i] - window[i]) / stride[i] + 1;
            let (oh, ow) = (out(0, h), out(1, w));
            let mut e = Vec::new();
            for image in x.chunks(h * w) {
                for (y, x) in (0..oh).flat_map(|y| (0..ow).map(move |x| (y, x))) {
                    let mut seen = Vec::new();
                    for (fy, fx) in (0..window[0]).flat_map(|y| (0..window[1]).map(move |x| (y, x)))
                    {
                        let iy = (y * stride[0] + fy).wrapping_sub(padding[0]);
                        let ix = (x * stride[1] + fx).wrapping_sub(padding[1]);
                        if iy < h && ix < w {
                            seen.push(image[iy * w + ix].get());
                        }
                    }
                    let sum: f64 = seen.iter().sum();
                    e.push(match kind {
                        Pooling::Max => seen.iter().copied().fold(f64::MIN, f64::max),
                        Pooling::Average => sum / seen.len() as f64,
                        Pooling::AverageWithPadding => sum / (window[0] * window[1]) as f64,
                    });
                }
            }
            let pool = Pool2d {
                kind,
                window,
                stride,
                padding,
            };
            compare::<T>(&s, &format!("{pool:?}"), &e, |y| {
                nn.pool2d(
                    &pool,
                    TensorRef::new(&gx, &[n, c, h, w])?,
                    TensorMut::new(y, &[n, c, oh, ow])?,
                )
            });
        }
    }
}

type Function = fn(f64) -> f64;

/// By its Taylor series, which is accurate for the values used here.
fn normal_cdf(x: f64) -> f64 {
    let (mut term, mut sum) = (x, x);
    for k in 1..200 {
        term *= x * x / f64::from(2 * k + 1);
        sum += term;
    }
    0.5 + sum * (-x * x / 2.0).exp() / (2.0 * std::f64::consts::PI).sqrt()
}

/// Large values must not overflow, NaN must not disappear, and GELU must keep
/// its small negative tail.
#[test]
fn activation_extremes() {
    let s = stream();
    let mut nn = Nn::new(&s).unwrap();
    let x = [-1000.0f32, -6.0, -0.0, 1000.0, f32::NAN];
    let gx = Buffer::from_slice(&s, &x).unwrap();
    let mut run = |f| {
        let mut y = Buffer::<f32>::zeroed(&s, 5).unwrap();
        let (from, to) = (TensorRef::new(&gx, &[5]), TensorMut::new(&mut y, &[5]));
        nn.activation(f, from.unwrap(), to.unwrap()).unwrap();
        s.read(&y).unwrap()
    };
    let relu6 = Activation::Clamp {
        low: 0.0,
        high: 6.0,
    };
    use Activation::{Gelu, GeluTanh, Relu, Silu, Softplus};
    for f in [Gelu, GeluTanh, Silu, Relu, Softplus] {
        let y = run(f);
        assert_eq!((y[0], y[3]), (0.0, 1000.0), "{f:?}");
    }
    let tail = run(Gelu)[1];
    assert!((tail / -5.919_526e-9 - 1.0).abs() < 1e-4, "{tail:e}"); // -6 * P(-6)
    for f in [Gelu, GeluTanh, Silu, Relu, Softplus, relu6] {
        assert!(run(f)[4].is_nan(), "{f:?}");
    }
}

/// Every bf16 value survives a round trip, and rounding matches the CPU's.
#[test]
fn bf16_rounding() {
    let s = stream();
    let mut nn = Nn::new(&s).unwrap();
    let all: Vec<bf16> = (0..=u16::MAX).map(bf16::from_bits).collect();
    let gx = Buffer::from_slice(&s, &all).unwrap();
    let mut gy = Buffer::<bf16>::zeroed(&s, all.len()).unwrap();
    for slope in [1.0f32, 1.001_953_1, 0.996_093_75] {
        let (from, to) = (
            TensorRef::new(&gx, &[1 << 16]),
            TensorMut::new(&mut gy, &[1 << 16]),
        );
        nn.activation(Activation::LeakyRelu { slope }, from.unwrap(), to.unwrap())
            .unwrap();
        for (x, y) in all.iter().zip(s.read(&gy).unwrap()) {
            let x32 = x.to_f32();
            let e = bf16::from_f32(if x32 < 0.0 { slope * x32 } else { x32 });
            assert!(
                y == e || (y.is_nan() && e.is_nan()),
                "{slope} * {x:e}: {y:e}, expected {e:e}"
            );
        }
    }
}

fn activations<T: Num>() {
    let s = stream();
    let mut nn = Nn::new(&s).unwrap();
    let x = data::<T>(3 * 7 * 5, 1);
    let gx = Buffer::from_slice(&s, &x).unwrap();
    let all: [(Activation, Function); 11] = [
        (Activation::Relu, |x| x.max(0.0)),
        (Activation::LeakyRelu { slope: 0.1 }, |x| {
            if x > 0.0 { x } else { 0.1 * x }
        }),
        (Activation::Elu { alpha: 1.5 }, |x| {
            if x > 0.0 { x } else { 1.5 * x.exp_m1() }
        }),
        (Activation::Sigmoid, |x| 1.0 / (1.0 + (-x).exp())),
        (Activation::Tanh, f64::tanh),
        (Activation::Softplus, |x| x.exp().ln_1p()),
        (Activation::Abs, f64::abs),
        (
            Activation::Clamp {
                low: -0.5,
                high: 1.5,
            },
            |x| x.clamp(-0.5, 1.5),
        ),
        (Activation::Gelu, |x| x * normal_cdf(x)),
        (Activation::GeluTanh, |x| {
            let t = (2.0 / std::f64::consts::PI).sqrt() * (x + 0.044715 * x.powi(3));
            x * 0.5 * (1.0 + t.tanh())
        }),
        (Activation::Silu, |x| x / (1.0 + (-x).exp())),
    ];
    for (a, f) in all {
        let e: Vec<f64> = x.iter().map(|x| f(x.get())).collect();
        // An odd length, as 16-bit elements are handled in pairs.
        for shape in [&[3, 7, 5][..], &[105], &[3, 7, 5, 1, 1]] {
            compare::<T>(&s, &format!("{a:?} {shape:?}"), &e, |y| {
                nn.activation(a, TensorRef::new(&gx, shape)?, TensorMut::new(y, shape)?)
            });
        }
    }
}

fn softmaxes<T: Num + FullElement>() {
    let s = stream();
    let mut nn = Nn::new(&s).unwrap();
    for shape in [&[4, 10][..], &[3, 6, 5, 2], &[2, 1000]] {
        let (n, c) = (shape[0], shape[1]);
        let rest: usize = shape[2..].iter().product();
        // Large scores overflow a naive exp().
        let x: Vec<T> = data::<T>(n * c * rest, 1)
            .iter()
            .map(|v| T::new(v.get() * 50.0))
            .collect();
        let mut e = vec![0.0; x.len()];
        for (b, r) in (0..n).flat_map(|b| (0..rest).map(move |r| (b, r))) {
            let at = |i: usize| (b * c + i) * rest + r;
            let max = (0..c).map(|i| x[at(i)].get()).fold(f64::MIN, f64::max);
            let sum: f64 = (0..c).map(|i| (x[at(i)].get() - max).exp()).sum();
            (0..c).for_each(|i| e[at(i)] = x[at(i)].get() - max - sum.ln());
        }
        let gx = Buffer::from_slice(&s, &x).unwrap();
        compare::<T>(&s, &format!("log_softmax {shape:?}"), &e, |y| {
            nn.log_softmax(TensorRef::new(&gx, shape)?, TensorMut::new(y, shape)?)
        });
        e.iter_mut().for_each(|e| *e = e.exp());
        compare::<T>(&s, &format!("softmax {shape:?}"), &e, |y| {
            nn.softmax(TensorRef::new(&gx, shape)?, TensorMut::new(y, shape)?)
        });
    }
}

fn batch_norms<T: Num>() {
    let s = stream();
    let mut nn = Nn::new(&s).unwrap();
    for shape in [[3, 8, 6, 7], [4, 5, 1, 1]] {
        let [_, c, h, w] = shape;
        let x = data::<T>(shape.iter().product(), 1);
        let p: [Vec<f32>; 4] = [2, 3, 4, 5].map(|seed| data(c, seed));
        let p = [
            p[0].clone(),
            p[1].clone(),
            p[2].clone(),
            p[3].iter().map(|v| v.abs() + 0.5).collect(),
        ];
        let g = p.each_ref().map(|p| Buffer::from_slice(&s, p).unwrap());
        let e: Vec<f64> = x
            .iter()
            .enumerate()
            .map(|(i, x)| {
                let [scale, bias, mean, var] = p.each_ref().map(|p| f64::from(p[i / (h * w) % c]));
                scale * (x.get() - mean) / (var + 1e-3).sqrt() + bias
            })
            .collect();
        let gx = Buffer::from_slice(&s, &x).unwrap();
        let norm = BatchNorm {
            scale: &g[0],
            bias: &g[1],
            mean: &g[2],
            variance: &g[3],
            epsilon: 1e-3,
        };
        compare::<T>(&s, &format!("batch_norm {shape:?}"), &e, |y| {
            nn.batch_norm(
                &norm,
                TensorRef::new(&gx, &shape)?,
                TensorMut::new(y, &shape)?,
            )
        });
    }
}

/// `chunk` elements share a mean, and `param` picks each one's scale and bias.
fn normalized<T: Num>(
    x: &[T],
    chunk: usize,
    scale: &[T],
    bias: &[T],
    param: impl Fn(usize) -> usize,
) -> Vec<f64> {
    let mut e = Vec::new();
    for part in x.chunks(chunk) {
        let mean = part.iter().map(|v| v.get()).sum::<f64>() / chunk as f64;
        let var = part.iter().map(|v| (v.get() - mean).powi(2)).sum::<f64>() / chunk as f64;
        for v in part {
            let p = param(e.len());
            e.push(scale[p].get() * (v.get() - mean) / (var + 1e-3).sqrt() + bias[p].get());
        }
    }
    e
}

fn layer_norms<T: Num>() {
    let s = stream();
    let mut nn = Nn::new(&s).unwrap();
    for (shape, inner) in [
        (&[2, 5, 64][..], &[64][..]),
        (&[6, 10], &[10]),
        (&[2, 3, 4, 5], &[4, 5]),
    ] {
        let features = inner.iter().product();
        let x = data::<T>(shape.iter().product(), 1);
        let (scale, bias) = (data::<T>(features, 2), data::<T>(features, 3));
        let e = normalized(&x, features, &scale, &bias, |i| i % features);
        let [gx, gs, gb] = [&x, &scale, &bias].map(|v| Buffer::from_slice(&s, v).unwrap());
        compare::<T>(&s, &format!("layer_norm {shape:?}"), &e, |y| {
            let (scale, bias) = (TensorRef::new(&gs, inner)?, TensorRef::new(&gb, inner)?);
            nn.layer_norm(
                scale,
                bias,
                1e-3,
                TensorRef::new(&gx, shape)?,
                TensorMut::new(y, shape)?,
            )
        });
    }
}

fn group_norms<T: Num + FullElement>() {
    let s = stream();
    let mut nn = Nn::new(&s).unwrap();
    for (shape, groups) in [
        (&[2, 64, 5, 6][..], 32),
        (&[3, 128, 10], 32),
        (&[2, 120, 3, 4, 2], 40),
    ] {
        let (c, rest) = (shape[1], shape[2..].iter().product::<usize>());
        let x = data::<T>(shape.iter().product(), 1);
        let (scale, bias) = (data::<T>(c, 2), data::<T>(c, 3));
        let e = normalized(&x, c / groups * rest, &scale, &bias, |i| i / rest % c);
        let [gx, gs, gb] = [&x, &scale, &bias].map(|v| Buffer::from_slice(&s, v).unwrap());
        compare::<T>(&s, &format!("group_norm {shape:?} {groups}"), &e, |y| {
            let (scale, bias) = (TensorRef::new(&gs, &[c])?, TensorRef::new(&gb, &[c])?);
            nn.group_norm(
                groups,
                scale,
                bias,
                1e-3,
                TensorRef::new(&gx, shape)?,
                TensorMut::new(y, shape)?,
            )
        });
    }
}

macro_rules! each_type {
    ($($test:ident: $f:ident $($t:ident)*;)*) => {$(
        mod $test {
            $(#[test]
            fn $t() {
                super::$f::<super::types::$t>()
            })*
        }
    )*};
}
#[allow(non_camel_case_types)]
mod types {
    pub use hpc::nn::{bf16, f16};
    pub type f32 = ::core::primitive::f32;
}
each_type! {
    pool2d: pools f32 f16;
    activation: activations f32 f16 bf16;
    softmax: softmaxes f32 f16;
    batch_norm: batch_norms f32 f16 bf16;
    layer_norm: layer_norms f32 f16 bf16;
    group_norm: group_norms f32 f16;
}

/// 16-bit pairs that are not aligned to 32 bits.
#[test]
fn activation_at_odd_offsets() {
    let s = stream();
    let mut nn = Nn::new(&s).unwrap();
    let x = data::<f16>(1001, 1);
    let gx = Buffer::from_slice(&s, &x).unwrap();
    for (from, to) in [(1, 0), (0, 1), (1, 1), (3, 7)] {
        let n = 990;
        let mut y = Buffer::<f16>::zeroed(&s, 1001).unwrap();
        let src = TensorRef::with_offset(&gx, from, &[n]).unwrap();
        let dst = TensorMut::with_offset(&mut y, to, &[n]).unwrap();
        nn.activation(Activation::Abs, src, dst).unwrap();
        let mut e = vec![f16::ZERO; 1001];
        (0..n).for_each(|i| e[to + i] = f16::from_f32(x[from + i].to_f32().abs()));
        assert!(s.read(&y).unwrap() == e, "{from} {to}");
    }
}

/// Layers run in order, on pooled memory, and everything may be dropped early.
#[test]
fn layers_in_sequence() {
    let s = stream();
    let pool = Pool::new(&s);
    let shape = [4, 8, 32, 32];
    let len = shape.iter().product();
    let mut y = Buffer::<f32>::zeroed(&s, len).unwrap();
    {
        let mut nn = Nn::new(&s).unwrap();
        let x = Buffer::from_slice(&s, &vec![-1.0f32; len]).unwrap();
        // Every filter copies its own channel and negates it.
        let mut w = vec![0.0f32; 64];
        (0..8).for_each(|i| w[i * 9] = -1.0);
        let w = Buffer::from_slice(&s, &w).unwrap();
        let b = Buffer::from_slice(&s, &[0.0f32, 1.0, 2.0, 3.0, -4.0, 5.0, 6.0, 7.0]).unwrap();
        let mut t = pool.zeroed::<f32>(len).unwrap();
        nn.conv2d(
            &Conv2d::default(),
            TensorRef::new(&x, &shape).unwrap(),
            TensorRef::new(&w, &[8, 8, 1, 1]).unwrap(),
            Some(TensorRef::new(&b, &[8]).unwrap()),
            TensorMut::new(&mut t, &shape).unwrap(),
        )
        .unwrap();
        let (t, y) = (
            TensorRef::new(&t, &shape).unwrap(),
            TensorMut::new(&mut y, &shape).unwrap(),
        );
        nn.activation(Activation::Relu, t, y).unwrap();
    }
    let y = s.read(&y).unwrap();
    for (i, y) in y.iter().enumerate() {
        let e = [1.0, 2.0, 3.0, 4.0, 0.0, 6.0, 7.0, 8.0][i / 1024 % 8];
        assert_eq!(*y, e, "{i}");
    }
}

#[test]
fn misuse_is_an_error() {
    let s = stream();
    let mut nn = Nn::new(&s).unwrap();
    let a = Buffer::<f32>::zeroed(&s, 256).unwrap();
    let mut b = Buffer::<f32>::zeroed(&s, 256).unwrap();
    for bad in [&[][..], &[0], &[257], &[2, usize::MAX], &[1; 6]] {
        assert!(
            matches!(TensorRef::new(&a, bad), Err(Error::InvalidTensor { .. })),
            "{bad:?}"
        );
    }
    assert!(TensorRef::with_offset(&a, 1, &[256]).is_err());
    assert!(TensorRef::with_offset(&a, usize::MAX, &[2]).is_err());

    fn invalid(r: hpc::Result<()>) {
        assert!(matches!(r, Err(Error::InvalidLayer(_))), "{r:?}");
    }
    let t = |shape: &[usize]| TensorRef::new(&a, shape).unwrap();
    let d = Conv2d::default();
    let (x, w) = (t(&[1, 4, 8, 8]), t(&[2, 4, 3, 3]));
    macro_rules! y { ($($n:expr),*) => { TensorMut::new(&mut b, &[$($n),*]).unwrap() }; }
    invalid(nn.conv2d(&d, x, w, None, y![1, 2, 8, 8]));
    invalid(nn.conv2d(&d, x, w, Some(t(&[3])), y![1, 2, 6, 6]));
    invalid(nn.conv2d(&d, x, t(&[2, 3, 3, 3]), None, y![1, 2, 6, 6]));
    invalid(nn.conv2d(&d, x, t(&[1, 4, 9, 3]), None, y![1, 1, 1, 6]));
    invalid(nn.conv2d(&Conv2d { groups: 0, ..d }, x, w, None, y![1, 2, 6, 6]));
    invalid(nn.conv2d(
        &Conv2d {
            stride: [0, 1],
            ..d
        },
        x,
        w,
        None,
        y![1, 2, 6, 6],
    ));
    invalid(nn.conv2d(
        &Conv2d {
            padding: [usize::MAX, 1],
            ..d
        },
        x,
        w,
        None,
        y![1, 2, 6, 6],
    ));
    let p = Pool2d {
        kind: Pooling::Max,
        window: [2, 2],
        stride: [2, 2],
        padding: [2, 0],
    };
    invalid(nn.pool2d(&p, x, y![1, 4, 6, 4]));
    invalid(nn.activation(Activation::Relu, x, y![1, 4, 64]));
    invalid(nn.softmax(t(&[4]), y![4]));
    invalid(nn.layer_norm(t(&[4]), t(&[4]), 1e-5, t(&[2, 5]), y![2, 5]));
    invalid(nn.layer_norm(t(&[5]), t(&[5]), 0.0, t(&[2, 5]), y![2, 5]));
    invalid(nn.group_norm(3, t(&[4]), t(&[4]), 1e-5, x, y![1, 4, 8, 8]));
    let norm = BatchNorm {
        scale: &a,
        bias: &a,
        mean: &a,
        variance: &a,
        epsilon: 1e-5,
    };
    invalid(nn.batch_norm(&norm, x, y![1, 4, 8, 8]));

    let few = nn.group_norm(2, t(&[4]), t(&[4]), 1e-5, x, y![1, 4, 8, 8]);
    assert!(matches!(few, Err(Error::Miopen { .. })), "{few:?}");
    let upside_down = Activation::Clamp {
        low: 1.0,
        high: 0.0,
    };
    invalid(nn.activation(upside_down, x, y![1, 4, 8, 8]));

    if let Some(other) = Device::all()
        .unwrap()
        .into_iter()
        .find(|&d| d != s.device())
    {
        // SAFETY: never read.
        let far = unsafe { Buffer::<f32>::uninit(other, 4) }.unwrap();
        let e = nn.activation(Activation::Relu, TensorRef::new(&far, &[4]).unwrap(), y![4]);
        assert_eq!(
            e,
            Err(Error::DeviceMismatch {
                stream: s.device(),
                other
            })
        );
    } else {
        eprintln!("skipped device check: only one GPU");
    }
}

/// Backward passes. Nonlinear layers are checked against numerical derivatives
/// of independent `f64` versions.
mod backward {
    use super::*;
    use hpc::nn::{
        self, Adam, BatchNormTrain, Checkpoint, ConvGrads, GradMut, IGNORE, Init, Mask, NormGrads,
        Param, Sgd, TensorFile,
    };

    /// The gradient of `sum(dy * f(x))` with respect to `x`.
    fn numeric(x: &[f64], dy: &[f64], f: impl Fn(&[f64]) -> Vec<f64>) -> Vec<f64> {
        let h = 1e-6;
        let loss = |x: &[f64]| -> f64 { f(x).iter().zip(dy).map(|(y, d)| y * d).sum() };
        (0..x.len())
            .map(|i| {
                let mut x = x.to_vec();
                x[i] += h;
                let up = loss(&x);
                x[i] -= 2.0 * h;
                (up - loss(&x)) / (2.0 * h)
            })
            .collect()
    }

    fn f64s<T: Num>(x: &[T]) -> Vec<f64> {
        x.iter().map(|v| v.get()).collect()
    }

    fn scaled<T: Num>(n: usize, seed: usize, by: f64) -> Vec<T> {
        data::<T>(n, seed)
            .iter()
            .map(|v| T::new(v.get() * by))
            .collect()
    }

    /// Room for a gradient, plus guard elements.
    fn room<T: Num>(s: &Stream, n: usize) -> Buffer<T> {
        Buffer::from_slice(s, &vec![T::new(123.0); n + 64]).unwrap()
    }

    #[track_caller]
    fn verify<T: Num>(s: &Stream, what: &str, got: &Buffer<T>, expected: &[f64], eps: f64) {
        let got = s.read(got).unwrap();
        for (i, (g, &e)) in got.iter().zip(expected).enumerate() {
            let error = (g.get() - e).abs();
            assert!(
                error <= eps * e.abs().max(1.0),
                "{what} [{i}]: got {}, expected {e}",
                g.get()
            );
        }
        let rest = &got[expected.len()..];
        assert!(
            rest.len() == 64 && rest.iter().all(|g| g.get() == 123.0),
            "{what}: wrote past the end"
        );
    }

    fn conv_grads<T: Num>(nn: &mut Nn, c: Conv2d, x: [usize; 4], w: [usize; 4]) {
        let s = nn.stream();
        let ([n, ci, h, wd], [co, cg, fh, fw]) = (x, w);
        let out = |i: usize, size: usize, f: usize| {
            (size + 2 * c.padding[i] - c.dilation[i] * (f - 1) - 1) / c.stride[i] + 1
        };
        let (oh, ow) = (out(0, h, fh), out(1, wd, fw));
        let ys = [n, co, oh, ow];
        let len = |s: &[usize]| s.iter().product::<usize>();
        let vx = data::<T>(len(&x), 1);
        let vw = scaled::<T>(len(&w), 2, 1.0 / ((co * fh * fw) as f64).sqrt());
        let vy = scaled::<T>(len(&ys), 3, 1.0 / ((n * oh * ow) as f64).sqrt());
        let (mut ex, mut ew, mut eb) = (vec![0.0; vx.len()], vec![0.0; vw.len()], vec![0.0; co]);
        for (i, dy) in vy.iter().enumerate() {
            let (b, o, y, x) = (i / (co * oh * ow), i / (oh * ow) % co, i / ow % oh, i % ow);
            eb[o] += dy.get();
            for j in 0..cg * fh * fw {
                let (k, fy, fx) = (j / (fh * fw), j / fw % fh, j % fw);
                let iy = (y * c.stride[0] + fy * c.dilation[0]).wrapping_sub(c.padding[0]);
                let ix = (x * c.stride[1] + fx * c.dilation[1]).wrapping_sub(c.padding[1]);
                if iy < h && ix < wd {
                    let xi = ((b * ci + o / (co / c.groups) * cg + k) * h + iy) * wd + ix;
                    let wi = o * cg * fh * fw + j;
                    ex[xi] += dy.get() * vw[wi].get();
                    ew[wi] += dy.get() * vx[xi].get();
                }
            }
        }
        let [gx, gw, gy] = [&vx, &vw, &vy].map(|v| Buffer::from_slice(s, v).unwrap());
        let what = format!("{c:?} {x:?} {w:?} {}", std::any::type_name::<T>());
        for _ in 0..2 {
            let (mut dx, mut dw, mut db) = (
                room::<T>(s, ex.len()),
                room::<T>(s, ew.len()),
                room::<T>(s, co),
            );
            nn.conv2d_backward(
                &c,
                TensorRef::new(&gy, &ys).unwrap(),
                TensorRef::new(&gx, &x).unwrap(),
                TensorRef::new(&gw, &w).unwrap(),
                ConvGrads {
                    x: Some(TensorMut::new(&mut dx, &x).unwrap()),
                    w: Some(TensorMut::new(&mut dw, &w).unwrap()),
                    bias: Some(TensorMut::new(&mut db, &[co]).unwrap()),
                },
            )
            .unwrap_or_else(|e| panic!("{what}: {e}"));
            verify(s, &format!("dx {what}"), &dx, &ex, T::EPS);
            verify(s, &format!("dw {what}"), &dw, &ew, T::EPS);
            verify(s, &format!("db {what}"), &db, &eb, T::EPS);
        }
    }

    fn convs<T: Num>() {
        let s = stream();
        let mut nn = Nn::new(&s).unwrap();
        let d = Conv2d::default();
        conv_grads::<T>(&mut nn, d, [2, 8, 9, 11], [16, 8, 1, 1]);
        conv_grads::<T>(
            &mut nn,
            Conv2d {
                padding: [1, 1],
                ..d
            },
            [2, 16, 14, 14],
            [32, 16, 3, 3],
        );
        conv_grads::<T>(
            &mut nn,
            Conv2d {
                padding: [3, 3],
                stride: [2, 2],
                ..d
            },
            [2, 3, 32, 32],
            [8, 3, 7, 7],
        );
        conv_grads::<T>(
            &mut nn,
            Conv2d {
                padding: [2, 0],
                stride: [1, 2],
                ..d
            },
            [1, 5, 12, 10],
            [7, 5, 5, 3],
        );
    }

    #[test]
    fn conv2d_dilated_and_grouped() {
        let s = stream();
        let mut nn = Nn::new(&s).unwrap();
        let d = Conv2d {
            padding: [1, 1],
            ..Default::default()
        };
        conv_grads::<f32>(
            &mut nn,
            Conv2d {
                dilation: [2, 2],
                padding: [2, 2],
                ..d
            },
            [2, 8, 16, 16],
            [8, 8, 3, 3],
        );
        conv_grads::<f32>(
            &mut nn,
            Conv2d { groups: 4, ..d },
            [2, 16, 10, 10],
            [8, 4, 3, 3],
        );
        conv_grads::<f32>(
            &mut nn,
            Conv2d { groups: 16, ..d },
            [2, 16, 10, 10],
            [16, 1, 3, 3],
        );
    }

    fn all_activations() -> [(Activation, Function); 11] {
        [
            (Activation::Relu, |x| x.max(0.0)),
            (Activation::LeakyRelu { slope: 0.1 }, |x| {
                if x > 0.0 { x } else { 0.1 * x }
            }),
            (Activation::Elu { alpha: 1.5 }, |x| {
                if x > 0.0 { x } else { 1.5 * x.exp_m1() }
            }),
            (Activation::Sigmoid, |x| 1.0 / (1.0 + (-x).exp())),
            (Activation::Tanh, f64::tanh),
            (Activation::Softplus, |x| x.exp().ln_1p()),
            (Activation::Abs, f64::abs),
            (
                Activation::Clamp {
                    low: -0.6,
                    high: 1.45,
                },
                |x| x.clamp(-0.6, 1.45),
            ),
            (Activation::Gelu, |x| x * normal_cdf(x)),
            (Activation::GeluTanh, |x| {
                let t = (2.0 / std::f64::consts::PI).sqrt() * (x + 0.044715 * x.powi(3));
                x * 0.5 * (1.0 + t.tanh())
            }),
            (Activation::Silu, |x| x / (1.0 + (-x).exp())),
        ]
    }

    fn activations<T: Num>() {
        let s = stream();
        let mut nn = Nn::new(&s).unwrap();
        let shape = [5, 81]; // odd, as 16-bit elements are handled in pairs
        // Away from the kinks at 0. The clamp limits are not exact in any type.
        let x: Vec<T> = data::<T>(405, 1)
            .iter()
            .map(|v| {
                if v.get().abs() < 0.01 {
                    T::new(3.0)
                } else {
                    *v
                }
            })
            .collect();
        let dy = data::<T>(405, 2);
        let (gx, gy) = (
            Buffer::from_slice(&s, &x).unwrap(),
            Buffer::from_slice(&s, &dy).unwrap(),
        );
        for (a, f) in all_activations() {
            let e: Vec<f64> = x
                .iter()
                .zip(&dy)
                .map(|(x, d)| numeric(&[x.get()], &[d.get()], |x| vec![f(x[0])])[0])
                .collect();
            let mut dx = room::<T>(&s, 405);
            let (y, x) = (
                TensorRef::new(&gy, &shape).unwrap(),
                TensorRef::new(&gx, &shape).unwrap(),
            );
            nn.activation_backward(a, y, x, TensorMut::new(&mut dx, &shape).unwrap())
                .unwrap();
            verify(&s, &format!("{a:?}"), &dx, &e, T::EPS);
        }
    }

    #[test]
    fn activation_kinks_and_extremes() {
        use Activation::*;
        let s = stream();
        let mut nn = Nn::new(&s).unwrap();
        let mut run = |f, x: &[f32]| {
            let (gx, ones) = (
                Buffer::from_slice(&s, x).unwrap(),
                Buffer::from_slice(&s, &vec![1.0f32; x.len()]).unwrap(),
            );
            let mut dx = Buffer::zeroed(&s, x.len()).unwrap();
            let shape = [x.len()];
            let (y, x) = (
                TensorRef::new(&ones, &shape).unwrap(),
                TensorRef::new(&gx, &shape).unwrap(),
            );
            nn.activation_backward(f, y, x, TensorMut::new(&mut dx, &shape).unwrap())
                .unwrap();
            s.read(&dx).unwrap()
        };
        assert_eq!(run(Relu, &[0.0]), [0.0]);
        assert_eq!(run(Abs, &[0.0]), [0.0]);
        assert_eq!(run(LeakyRelu { slope: 0.25 }, &[0.0]), [0.25]);
        assert_eq!(
            run(
                Clamp {
                    low: 0.0,
                    high: 6.0
                },
                &[-1.0, 0.0, 6.0, 7.0]
            ),
            [0.0, 1.0, 1.0, 0.0]
        );
        for f in [Relu, Elu { alpha: 1.0 }, Softplus, Gelu, GeluTanh, Silu] {
            assert_eq!(
                run(f, &[-1e3, 1e3, -1e19, 1e19]),
                [0.0, 1.0, 0.0, 1.0],
                "{f:?}"
            );
        }
        for f in [Sigmoid, Tanh] {
            assert_eq!(run(f, &[-1e3, 1e3]), [0.0, 0.0], "{f:?}");
        }
    }

    fn pools<T: Num>() {
        let s = stream();
        let mut nn = Nn::new(&s).unwrap();
        let shape @ [n, c, h, w] = [2, 5, 13, 16];
        let x = data::<T>(n * c * h * w, 1); // bf16 has many equal values
        let gx = Buffer::from_slice(&s, &x).unwrap();
        for kind in [Pooling::Max, Pooling::Average, Pooling::AverageWithPadding] {
            for (window, stride, padding) in [
                ([2, 2], [2, 2], [0, 0]),
                ([3, 3], [2, 2], [1, 1]),
                ([3, 2], [1, 3], [1, 0]),
                ([2, 3], [4, 5], [0, 2]),
                ([13, 16], [1, 1], [0, 0]),
            ] {
                let pool = Pool2d {
                    kind,
                    window,
                    stride,
                    padding,
                };
                let out =
                    |i: usize, size: usize| (size + 2 * padding[i] - window[i]) / stride[i] + 1;
                let (oh, ow) = (out(0, h), out(1, w));
                let dy = data::<T>(n * c * oh * ow, 2);
                let mut e = vec![0.0; x.len()];
                for (i, dy) in dy.iter().enumerate() {
                    let (image, y0, x0) = (
                        i / (oh * ow) * h * w,
                        i / ow % oh * stride[0],
                        i % ow * stride[1],
                    );
                    let inside: Vec<usize> = (0..window[0] * window[1])
                        .map(|j| {
                            (
                                (y0 + j / window[1]).wrapping_sub(padding[0]),
                                (x0 + j % window[1]).wrapping_sub(padding[1]),
                            )
                        })
                        .filter(|&(y, x)| y < h && x < w)
                        .map(|(y, x)| image + y * w + x)
                        .collect();
                    match kind {
                        Pooling::Max => {
                            let first = inside
                                .iter()
                                .copied()
                                .reduce(|a, b| if x[b].get() > x[a].get() { b } else { a });
                            e[first.unwrap()] += dy.get();
                        }
                        Pooling::Average => inside
                            .iter()
                            .for_each(|&i| e[i] += dy.get() / inside.len() as f64),
                        Pooling::AverageWithPadding => {
                            inside
                                .iter()
                                .for_each(|&i| e[i] += dy.get() / (window[0] * window[1]) as f64);
                        }
                    }
                }
                let gy = Buffer::from_slice(&s, &dy).unwrap();
                let mut dx = room::<T>(&s, x.len());
                nn.pool2d_backward(
                    &pool,
                    TensorRef::new(&gy, &[n, c, oh, ow]).unwrap(),
                    TensorRef::new(&gx, &shape).unwrap(),
                    TensorMut::new(&mut dx, &shape).unwrap(),
                )
                .unwrap();
                verify(&s, &format!("{pool:?}"), &dx, &e, T::EPS);
            }
        }
    }

    fn softmaxes<T: Num + FullElement>() {
        let s = stream();
        let mut nn = Nn::new(&s).unwrap();
        for shape in [&[4, 10][..], &[3, 6, 5, 2]] {
            let (n, c, rest) = (shape[0], shape[1], shape[2..].iter().product::<usize>());
            let len = n * c * rest;
            let log_softmax = |x: &[f64]| {
                let mut y = vec![0.0; len];
                for (b, r) in (0..n).flat_map(|b| (0..rest).map(move |r| (b, r))) {
                    let at = |i: usize| (b * c + i) * rest + r;
                    let sum: f64 = (0..c).map(|i| x[at(i)].exp()).sum();
                    (0..c).for_each(|i| y[at(i)] = x[at(i)] - sum.ln());
                }
                y
            };
            let softmax = |x: &[f64]| log_softmax(x).iter().map(|y| y.exp()).collect::<Vec<_>>();
            let (x, dy) = (f64s(&data::<T>(len, 1)), data::<T>(len, 2));
            let gy = Buffer::from_slice(&s, &dy).unwrap();
            for log in [false, true] {
                let y = if log { log_softmax(&x) } else { softmax(&x) };
                let e = if log {
                    numeric(&x, &f64s(&dy), log_softmax)
                } else {
                    numeric(&x, &f64s(&dy), softmax)
                };
                let y = Buffer::from_slice(&s, &y.iter().map(|&y| T::new(y)).collect::<Vec<_>>())
                    .unwrap();
                let mut dx = room::<T>(&s, len);
                let (from, y) = (
                    TensorRef::new(&gy, shape).unwrap(),
                    TensorRef::new(&y, shape).unwrap(),
                );
                let to = TensorMut::new(&mut dx, shape).unwrap();
                if log {
                    nn.log_softmax_backward(from, y, to)
                } else {
                    nn.softmax_backward(from, y, to)
                }
                .unwrap();
                verify(
                    &s,
                    &format!("softmax log {log} {shape:?}"),
                    &dx,
                    &e,
                    2.0 * T::EPS,
                );
            }
        }
    }

    /// Normalizes elements with the same `row(i)` together, and scales element `i`
    /// by parameter `param(i)`.
    fn normalize(
        x: &[f64],
        scale: &[f64],
        bias: &[f64],
        row: impl Fn(usize) -> usize,
        param: impl Fn(usize) -> usize,
    ) -> Vec<f64> {
        let mut stats = vec![(0.0, 0.0, 0.0); x.len()];
        x.iter().enumerate().for_each(|(i, x)| {
            stats[row(i)].0 += 1.0;
            stats[row(i)].1 += x;
        });
        x.iter().enumerate().for_each(|(i, x)| {
            let s = &mut stats[row(i)];
            s.2 += (x - s.1 / s.0).powi(2);
        });
        let y = |(i, x): (usize, &f64)| {
            let (n, sum, squares) = stats[row(i)];
            scale[param(i)] * (x - sum / n) / (squares / n + 1e-3).sqrt() + bias[param(i)]
        };
        x.iter().enumerate().map(y).collect()
    }

    /// Expected gradients for x, scale and bias.
    fn norm_grads(
        x: &[f64],
        scale: &[f64],
        dy: &[f64],
        row: impl Fn(usize) -> usize,
        param: impl Fn(usize) -> usize,
    ) -> [Vec<f64>; 3] {
        let bias = vec![0.0; scale.len()];
        [
            numeric(x, dy, |x| normalize(x, scale, &bias, &row, &param)),
            numeric(scale, dy, |scale| normalize(x, scale, &bias, &row, &param)),
            numeric(&bias, dy, |bias| normalize(x, scale, bias, &row, &param)),
        ]
    }

    fn layer_norms<T: Num>() {
        let s = stream();
        let mut nn = Nn::new(&s).unwrap();
        for (shape, inner) in [
            (&[2, 5, 24][..], &[24][..]),
            (&[40, 7], &[7]),
            (&[2, 3, 4, 5], &[4, 5]),
            (&[1, 300], &[300]),
            (&[6, 1], &[1]),
        ] {
            let (len, features) = (
                shape.iter().product::<usize>(),
                inner.iter().product::<usize>(),
            );
            let (x, scale) = (data::<T>(len, 1), data::<T>(features, 2));
            let dy = scaled::<T>(len, 3, 1.0 / ((len / features) as f64).sqrt());
            let [ex, es, eb] = norm_grads(
                &f64s(&x),
                &f64s(&scale),
                &f64s(&dy),
                |i| i / features,
                |i| i % features,
            );
            let [gx, gs, gy] = [&x, &scale, &dy].map(|v| Buffer::from_slice(&s, v).unwrap());
            let (mut dx, mut ds, mut db) = (
                room::<T>(&s, len),
                room::<T>(&s, features),
                room::<T>(&s, features),
            );
            nn.layer_norm_backward(
                TensorRef::new(&gs, inner).unwrap(),
                1e-3,
                TensorRef::new(&gy, shape).unwrap(),
                TensorRef::new(&gx, shape).unwrap(),
                NormGrads {
                    x: TensorMut::new(&mut dx, shape).unwrap(),
                    scale: TensorMut::new(&mut ds, inner).unwrap(),
                    bias: TensorMut::new(&mut db, inner).unwrap(),
                },
            )
            .unwrap();
            let what = format!("layer_norm {shape:?}");
            verify(&s, &format!("{what} dx"), &dx, &ex, T::EPS);
            verify(&s, &format!("{what} dscale"), &ds, &es, T::EPS);
            verify(&s, &format!("{what} dbias"), &db, &eb, T::EPS);
        }
    }

    /// Forward as well, which only the gradients would not check for a wrong scale.
    fn rms_norms<T: Num>() {
        let s = stream();
        let mut nn = Nn::new(&s).unwrap();
        for (shape, inner) in [
            (&[2, 5, 24][..], &[24][..]),
            (&[40, 7], &[7]),
            (&[2, 3, 4, 5], &[4, 5]),
            (&[1, 300], &[300]),
            (&[6, 1], &[1]),
        ] {
            let (len, features) = (
                shape.iter().product::<usize>(),
                inner.iter().product::<usize>(),
            );
            let norm = |x: &[f64], scale: &[f64]| -> Vec<f64> {
                let row = |x: &[f64]| {
                    let mean = x.iter().map(|x| x * x).sum::<f64>() / features as f64;
                    let y = x
                        .iter()
                        .zip(scale)
                        .map(|(x, s)| x * s / (mean + 1e-3).sqrt());
                    y.collect::<Vec<_>>()
                };
                x.chunks(features).flat_map(row).collect()
            };
            // Not around 0, so that subtracting a mean would show.
            let x: Vec<T> = data::<T>(len, 1)
                .iter()
                .map(|x| T::new(x.get() + 0.5))
                .collect();
            let scale = data::<T>(features, 2);
            let dy = scaled::<T>(len, 3, 1.0 / ((len / features) as f64).sqrt());
            let [ex, es, ey] = [&x, &scale, &dy].map(|v| f64s(v));
            let [gx, gs, gy] = [&x, &scale, &dy].map(|v| Buffer::from_slice(&s, v).unwrap());
            let mut y = room::<T>(&s, len);
            nn.rms_norm(
                TensorRef::new(&gs, inner).unwrap(),
                1e-3,
                TensorRef::new(&gx, shape).unwrap(),
                TensorMut::new(&mut y, shape).unwrap(),
            )
            .unwrap();
            let what = format!("rms_norm {shape:?}");
            verify(&s, &what, &y, &norm(&ex, &es), 2.0 * T::EPS);

            let (mut dx, mut ds) = (room::<T>(&s, len), room::<T>(&s, features));
            nn.rms_norm_backward(
                TensorRef::new(&gs, inner).unwrap(),
                1e-3,
                TensorRef::new(&gy, shape).unwrap(),
                TensorRef::new(&gx, shape).unwrap(),
                TensorMut::new(&mut dx, shape).unwrap(),
                TensorMut::new(&mut ds, inner).unwrap(),
            )
            .unwrap();
            let for_x = numeric(&ex, &ey, |x| norm(x, &es));
            let for_scale = numeric(&es, &ey, |s| norm(&ex, s));
            verify(&s, &format!("{what} dx"), &dx, &for_x, 2.0 * T::EPS);
            verify(&s, &format!("{what} dscale"), &ds, &for_scale, 2.0 * T::EPS);
        }
    }

    fn products<T: Num>() {
        let s = stream();
        let mut nn = Nn::new(&s).unwrap();
        for n in [1, 7, 1000] {
            let (a, b) = (data::<T>(n, 1), data::<T>(n, 2));
            let x = Buffer::from_slice(&s, &a).unwrap();
            let mut y = room::<T>(&s, n);
            let mut all = s.read(&y).unwrap();
            all[..n].copy_from_slice(&b);
            s.write(&all, &mut y).unwrap();
            nn.mul(
                TensorRef::new(&x, &[n]).unwrap(),
                TensorMut::new(&mut y, &[n]).unwrap(),
            )
            .unwrap();
            let e: Vec<f64> = a.iter().zip(&b).map(|(a, b)| a.get() * b.get()).collect();
            verify(&s, &format!("mul {n}"), &y, &e, T::EPS);
        }
    }

    fn group_norms<T: Num>() {
        let s = stream();
        let mut nn = Nn::new(&s).unwrap();
        for (shape, groups) in [
            (&[2, 8, 3, 4][..], 4),
            (&[3, 6, 10], 1),
            (&[2, 6, 2, 3, 2], 6),
            (&[1, 64, 2, 2], 32),
        ] {
            let (c, len) = (shape[1], shape.iter().product::<usize>());
            let size: usize = shape[2..].iter().product();
            let (x, scale) = (data::<T>(len, 1), data::<T>(c, 2));
            let dy = scaled::<T>(len, 3, 1.0 / ((len / c) as f64).sqrt());
            let [ex, es, eb] = norm_grads(
                &f64s(&x),
                &f64s(&scale),
                &f64s(&dy),
                |i| i / (c / groups * size),
                |i| i / size % c,
            );
            let [gx, gs, gy] = [&x, &scale, &dy].map(|v| Buffer::from_slice(&s, v).unwrap());
            let (mut dx, mut ds, mut db) = (room::<T>(&s, len), room::<T>(&s, c), room::<T>(&s, c));
            nn.group_norm_backward(
                groups,
                TensorRef::new(&gs, &[c]).unwrap(),
                1e-3,
                TensorRef::new(&gy, shape).unwrap(),
                TensorRef::new(&gx, shape).unwrap(),
                NormGrads {
                    x: TensorMut::new(&mut dx, shape).unwrap(),
                    scale: TensorMut::new(&mut ds, &[c]).unwrap(),
                    bias: TensorMut::new(&mut db, &[c]).unwrap(),
                },
            )
            .unwrap();
            let what = format!("group_norm {shape:?} {groups}");
            verify(&s, &format!("{what} dx"), &dx, &ex, T::EPS);
            verify(&s, &format!("{what} dscale"), &ds, &es, T::EPS);
            verify(&s, &format!("{what} dbias"), &db, &eb, T::EPS);
        }
    }

    fn batch_norms<T: Num>() {
        let s = stream();
        let mut nn = Nn::new(&s).unwrap();
        for shape in [[3, 8, 4, 5], [16, 5, 1, 1]] {
            let [n, c, h, w] = shape;
            let (len, size, per) = (n * c * h * w, h * w, (n * h * w) as f64);
            let x = data::<T>(len, 1);
            let [scale, bias, mean, var] = [2, 3, 4, 5].map(|seed| data::<f32>(c, seed));
            let dy = scaled::<T>(len, 6, 1.0 / per.sqrt());
            let channel = |i: usize| i / size % c;
            let what = format!("batch_norm {shape:?} {}", std::any::type_name::<T>());

            let (gx, gy) = (
                Buffer::from_slice(&s, &x).unwrap(),
                Buffer::from_slice(&s, &dy).unwrap(),
            );
            let [gs, gb, mut gm, mut gv] =
                [&scale, &bias, &mean, &var].map(|v| Buffer::from_slice(&s, v).unwrap());
            let mut y = room::<T>(&s, len);
            let norm = BatchNormTrain {
                scale: &gs,
                bias: &gb,
                mean: &mut gm,
                variance: &mut gv,
                epsilon: 1e-3,
                momentum: 0.2,
            };
            nn.batch_norm_train(
                norm,
                TensorRef::new(&gx, &shape).unwrap(),
                TensorMut::new(&mut y, &shape).unwrap(),
            )
            .unwrap_or_else(|e| panic!("{what}: {e}"));
            verify(
                &s,
                &what,
                &y,
                &normalize(&f64s(&x), &f64s(&scale), &f64s(&bias), channel, channel),
                T::EPS,
            );
            for ch in 0..c {
                let of: Vec<f64> = (0..len)
                    .filter(|&i| channel(i) == ch)
                    .map(|i| x[i].get())
                    .collect();
                let m = of.iter().sum::<f64>() / per;
                let v = of.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (per - 1.0);
                let em = 0.8 * f64::from(mean[ch]) + 0.2 * m;
                let ev = 0.8 * f64::from(var[ch]) + 0.2 * v;
                let (m, v) = (s.read(&gm).unwrap()[ch], s.read(&gv).unwrap()[ch]);
                assert!(
                    (f64::from(m) - em).abs() < T::EPS,
                    "{what}: running mean {m}, expected {em}"
                );
                assert!(
                    (f64::from(v) - ev).abs() < T::EPS,
                    "{what}: running variance {v}, expected {ev}"
                );
            }

            let [ex, es, eb] = norm_grads(&f64s(&x), &f64s(&scale), &f64s(&dy), channel, channel);
            let (mut dx, mut ds, mut db) =
                (room::<T>(&s, len), room::<f32>(&s, c), room::<f32>(&s, c));
            nn.batch_norm_backward(
                &gs,
                1e-3,
                TensorRef::new(&gy, &shape).unwrap(),
                TensorRef::new(&gx, &shape).unwrap(),
                NormGrads {
                    x: TensorMut::new(&mut dx, &shape).unwrap(),
                    scale: TensorMut::new(&mut ds, &[c]).unwrap(),
                    bias: TensorMut::new(&mut db, &[c]).unwrap(),
                },
            )
            .unwrap_or_else(|e| panic!("{what}: {e}"));
            verify(&s, &format!("{what} dx"), &dx, &ex, T::EPS);
            verify(&s, &format!("{what} dscale"), &ds, &es, T::EPS);
            verify(&s, &format!("{what} dbias"), &db, &eb, T::EPS);
        }
    }

    each_type! {
        conv2d: convs f32 f16 bf16;
        activation: activations f32 f16 bf16;
        pool2d: pools f32 f16 bf16;
        softmax: softmaxes f32 f16;
        batch_norm: batch_norms f32 f16 bf16;
        rms_norm: rms_norms f32 f16 bf16;
        mul: products f32 f16 bf16;
        layer_norm: layer_norms f32 f16 bf16;
        group_norm: group_norms f32 f16 bf16;
    }

    fn cross_entropies<T: Num>() {
        let s = stream();
        let mut nn = Nn::new(&s).unwrap();
        for (rows, classes, by) in [
            (6, 5, 1.0),
            (300, 3, 1.0),
            (4, 700, 1.0),
            (5, 1, 1.0),
            (8, 9, 60.0),
        ] {
            let x = scaled::<T>(rows * classes, 1, by); // up to 120, where exp overflows f32
            let targets: Vec<u32> = (0..rows)
                .map(|r| {
                    if r % 4 == 1 {
                        IGNORE
                    } else {
                        (r * 7 % classes) as u32
                    }
                })
                .collect();
            let count = targets.iter().filter(|&&t| t != IGNORE).count() as f64;
            let (mut e, mut loss) = (vec![0.0; x.len()], 0.0);
            for (r, &t) in targets.iter().enumerate().filter(|(_, t)| **t != IGNORE) {
                let row = f64s(&x[r * classes..][..classes]);
                let sum: f64 = row.iter().map(|x| x.exp()).sum();
                loss += (sum.ln() - row[t as usize]) / count;
                for (c, x) in row.iter().enumerate() {
                    e[r * classes + c] =
                        8.0 / count * (x.exp() / sum - f64::from(u8::from(c == t as usize)));
                }
            }
            let (gx, gt) = (
                Buffer::from_slice(&s, &x).unwrap(),
                Buffer::from_slice(&s, &targets).unwrap(),
            );
            let (mut gl, mut dx) = (room::<f32>(&s, 1), room::<T>(&s, x.len()));
            let shape = [rows, classes];
            for with_grad in [true, false] {
                let grad = with_grad.then(|| TensorMut::new(&mut dx, &shape).unwrap());
                let (x, t) = (
                    TensorRef::new(&gx, &shape).unwrap(),
                    TensorRef::new(&gt, &[rows]).unwrap(),
                );
                nn.cross_entropy(x, t, 8.0, TensorMut::new(&mut gl, &[1]).unwrap(), grad)
                    .unwrap();
                let what = format!("cross_entropy {shape:?} {by}");
                verify(&s, &what, &gl, &[loss], 1e-5);
                verify(&s, &format!("{what} gradient"), &dx, &e, T::EPS);
            }
        }
    }

    #[test]
    fn cross_entropy_of_unusual_targets() {
        let s = stream();
        let mut nn = Nn::new(&s).unwrap();
        let x = Buffer::from_slice(&s, &[1.0f32, 2.0, 3.0, 4.0]).unwrap();
        let mut run = |targets: [u32; 2]| {
            let t = Buffer::from_slice(&s, &targets).unwrap();
            let (mut loss, mut dx) = (
                Buffer::<f32>::zeroed(&s, 1).unwrap(),
                Buffer::<f32>::zeroed(&s, 4).unwrap(),
            );
            let (x, t) = (
                TensorRef::new(&x, &[2, 2]).unwrap(),
                TensorRef::new(&t, &[2]).unwrap(),
            );
            let grad = TensorMut::new(&mut dx, &[2, 2]).unwrap();
            nn.cross_entropy(
                x,
                t,
                1.0,
                TensorMut::new(&mut loss, &[1]).unwrap(),
                Some(grad),
            )
            .unwrap();
            (s.read(&loss).unwrap()[0], s.read(&dx).unwrap())
        };
        assert_eq!(run([IGNORE, IGNORE]), (0.0, vec![0.0; 4]));
        let (loss, _) = run([0, 2]); // there are only two classes
        assert!(loss.is_nan());
    }

    /// Several steps against the update rules in `f64`.
    fn optimizers<T: Num>() {
        let s = stream();
        let mut nn = Nn::new(&s).unwrap();
        let n = 1001;
        let start = data::<f32>(n, 1);
        let steps: Vec<Vec<T>> = (0..6).map(|i| data(n, 10 + i)).collect();
        let sgd = |momentum, weight_decay| Sgd {
            learning_rate: 0.05,
            momentum,
            weight_decay,
            grad_scale: 4.0,
        };
        let adam = |weight_decay| Adam {
            learning_rate: 0.01,
            weight_decay,
            grad_scale: 4.0,
            ..Default::default()
        };
        // On the same parameter, to test that switching starts afresh.
        let mut param = Param::<T>::new(&s, &start).unwrap();
        let mut p: Vec<f64> = f64s(&start);
        // SGD or not, momentum, weight decay.
        let cases = [
            (true, 0.0, 0.0),
            (true, 0.9, 0.0),
            (false, 0.0, 0.0),
            (true, 0.9, 0.1),
            (false, 0.0, 0.1),
        ];
        for (case, (is_sgd, momentum, decay)) in cases.into_iter().enumerate() {
            let (sgd, adam) = (sgd(momentum, decay), adam(decay));
            let (mut m, mut v) = (vec![0.0; n], vec![0.0; n]);
            for (k, grad) in steps.iter().enumerate() {
                let g = Buffer::from_slice(&s, grad).unwrap();
                if is_sgd {
                    nn.sgd(&sgd, &mut param, &g)
                } else {
                    nn.adam(&adam, &mut param, &g)
                }
                .unwrap();
                for i in 0..n {
                    let g = grad[i].get() / 4.0;
                    if is_sgd {
                        m[i] =
                            f64::from(sgd.momentum) * m[i] + g + f64::from(sgd.weight_decay) * p[i];
                        p[i] -= 0.05 * m[i];
                    } else {
                        let t = k as i32 + 1;
                        p[i] *= 1.0 - 0.01 * f64::from(adam.weight_decay);
                        m[i] = 0.9 * m[i] + 0.1 * g;
                        v[i] = 0.999 * v[i] + 0.001 * g * g;
                        p[i] -= 0.01 * (m[i] / (1.0 - 0.9f64.powi(t)))
                            / ((v[i] / (1.0 - 0.999f64.powi(t))).sqrt() + 1e-8);
                    }
                }
            }
            let exact = param.read(&s).unwrap();
            for (i, (got, e)) in exact.iter().zip(&p).enumerate() {
                assert!(
                    (f64::from(*got) - e).abs() < 1e-5,
                    "case {case} [{i}]: got {got}, expected {e}"
                );
            }
            let rounded: Vec<T> = exact.iter().map(|&v| T::new(v.into())).collect();
            assert_eq!(
                f64s(&s.read(param.value()).unwrap()),
                f64s(&rounded),
                "case {case}"
            );
        }
    }

    /// Each step is far too small to change a half-precision 1.
    #[test]
    fn small_updates_add_up_in_half_precision() {
        fn run<T: Num>() -> f64 {
            let s = stream();
            let mut nn = Nn::new(&s).unwrap();
            let mut p = Param::<T>::new(&s, &[1.0]).unwrap();
            let g = Buffer::from_slice(&s, &[T::new(1.0)]).unwrap();
            for _ in 0..1000 {
                nn.sgd(
                    &Sgd {
                        learning_rate: 1e-4,
                        ..Default::default()
                    },
                    &mut p,
                    &g,
                )
                .unwrap();
            }
            s.read(p.value()).unwrap()[0].get()
        }
        assert!((run::<f16>() - 0.9).abs() < 1e-3);
        assert!((run::<bf16>() - 0.9).abs() < 4e-3);
    }

    each_type! {
        cross_entropy: cross_entropies f32 f16 bf16;
        optimizer: optimizers f32 f16 bf16;
        training: trains_a_classifier f32 f16 bf16;
    }

    /// Trains a small network to tell four patterns apart, entirely on the GPU,
    /// then uses it for inference on new ones.
    fn trains_a_classifier<T: Num>() {
        // Only f16 has too little range to do without.
        let grad_scale = if T::new(1e-20).get() == 0.0 {
            1024.0
        } else {
            1.0
        };
        let sgd = Sgd {
            learning_rate: 0.1,
            momentum: 0.9,
            weight_decay: 1e-4,
            grad_scale,
        };
        let adam = Adam {
            learning_rate: 0.01,
            weight_decay: 0.01,
            grad_scale,
            ..Default::default()
        };
        train::<T>(
            grad_scale,
            &mut |nn, p, g| nn.sgd(&sgd, p, g),
            &mut |nn, p, g| nn.sgd(&sgd, p, g),
        );
        train::<T>(
            grad_scale,
            &mut |nn, p, g| nn.adam(&adam, p, g),
            &mut |nn, p, g| nn.adam(&adam, p, g),
        );
    }

    type Step<'a, T> = &'a mut dyn FnMut(&mut Nn, &mut Param<T>, &Buffer<T>) -> hpc::Result<()>;

    fn train<T: Num>(grad_scale: f32, step: Step<T>, step_f32: Step<f32>) {
        const N: usize = 32;
        let s = stream();
        let mut nn = Nn::new(&s).unwrap();
        // Horizontal, vertical or diagonal stripes, or a checkerboard, plus noise.
        let class: Vec<u32> = (0..N as u32).map(|i| i % 4).collect();
        let batch = |seed: usize| -> Buffer<T> {
            let noise = data::<f32>(N * 64, seed);
            let shift = data::<f32>(N, seed + 1000);
            let x = (0..N * 64).map(|i| {
                let (y, x, by) = (i / 8 % 8, i % 8, usize::from(shift[i / 64] > 0.0));
                let on = match class[i / 64] {
                    0 => (y + by) % 2,
                    1 => (x + by) % 2,
                    2 => (y + x + by) / 2 % 2,
                    _ => (y + x + by) % 2,
                };
                T::new(on as f64 - 0.5 + 0.2 * f64::from(noise[i]))
            });
            Buffer::from_slice(&s, &x.collect::<Vec<_>>()).unwrap()
        };
        let conv = Conv2d {
            padding: [1, 1],
            ..Default::default()
        };
        let full = Conv2d::default();
        let relu = Activation::Relu;
        let (xs, w1s, hs, w2s, ys) = (
            [N, 1, 8, 8],
            [8, 1, 3, 3],
            [N, 8, 8, 8],
            [4, 8, 8, 8],
            [N, 4, 1, 1],
        );
        let zeros = |n: usize| Buffer::<T>::zeroed(&s, n).unwrap();
        let mut w1 = Param::<T>::random(&mut nn, Init::he(9), 50, 72).unwrap();
        let mut scale = Param::<f32>::new(&s, &[1.0; 8]).unwrap();
        let mut shift = Param::<f32>::new(&s, &[0.0; 8]).unwrap();
        let [mut mean, mut variance] =
            [0.0f32, 1.0].map(|v| Buffer::from_slice(&s, &[v; 8]).unwrap());
        let mut w2 = Param::<T>::random(&mut nn, Init::xavier(512, 4), 51, 2048).unwrap();
        let mut b2 = Param::<T>::new(&s, &[0.0; 4]).unwrap();
        let [mut a, mut b, mut c, mut da, mut dbn, mut dc] = [(); 6].map(|()| zeros(N * 512));
        let (mut out, mut dout) = (zeros(N * 4), zeros(N * 4));
        let (mut g1, mut g2, mut gb2) = (zeros(72), zeros(2048), zeros(4));
        let [mut gs, mut gb] = [(); 2].map(|()| Buffer::<f32>::zeroed(&s, 8).unwrap());
        let targets = Buffer::from_slice(&s, &class).unwrap();
        let mut loss = Buffer::<f32>::zeroed(&s, 1).unwrap();
        macro_rules! r {
            ($b:expr, $s:expr) => {
                TensorRef::new($b, &$s).unwrap()
            };
        }
        macro_rules! m {
            ($b:expr, $s:expr) => {
                TensorMut::new(&mut $b, &$s).unwrap()
            };
        }
        let mut losses = Vec::new();
        for i in 0..50 {
            let x = batch(i);
            nn.conv2d(&conv, r!(&x, xs), r!(w1.value(), w1s), None, m!(a, hs))
                .unwrap();
            let norm = BatchNormTrain {
                scale: scale.value(),
                bias: shift.value(),
                mean: &mut mean,
                variance: &mut variance,
                epsilon: 1e-5,
                momentum: 0.1,
            };
            nn.batch_norm_train(norm, r!(&a, hs), m!(b, hs)).unwrap();
            nn.activation(relu, r!(&b, hs), m!(c, hs)).unwrap();
            nn.conv2d(
                &full,
                r!(&c, hs),
                r!(w2.value(), w2s),
                Some(r!(b2.value(), [4])),
                m!(out, ys),
            )
            .unwrap();
            nn.cross_entropy(
                r!(&out, [N, 4]),
                r!(&targets, [N]),
                grad_scale,
                m!(loss, [1]),
                Some(m!(dout, [N, 4])),
            )
            .unwrap();

            let grads = ConvGrads {
                x: Some(m!(dc, hs)),
                w: Some(m!(g2, w2s)),
                bias: Some(m!(gb2, [4])),
            };
            nn.conv2d_backward(&full, r!(&dout, ys), r!(&c, hs), r!(w2.value(), w2s), grads)
                .unwrap();
            nn.activation_backward(relu, r!(&dc, hs), r!(&b, hs), m!(dbn, hs))
                .unwrap();
            let grads = NormGrads {
                x: m!(da, hs),
                scale: m!(gs, [8]),
                bias: m!(gb, [8]),
            };
            nn.batch_norm_backward(scale.value(), 1e-5, r!(&dbn, hs), r!(&a, hs), grads)
                .unwrap();
            let grads = ConvGrads {
                w: Some(m!(g1, w1s)),
                ..Default::default()
            };
            nn.conv2d_backward(&conv, r!(&da, hs), r!(&x, xs), r!(w1.value(), w1s), grads)
                .unwrap();

            for (p, g) in [(&mut w1, &g1), (&mut w2, &g2), (&mut b2, &gb2)] {
                step(&mut nn, p, g).unwrap();
            }
            step_f32(&mut nn, &mut scale, &gs).unwrap();
            step_f32(&mut nn, &mut shift, &gb).unwrap();
            losses.push(s.read(&loss).unwrap()[0]);
        }
        let (first, last) = (losses[0], losses[49]);
        assert!(
            first > 1.0 && last < 0.05,
            "loss went from {first} to {last}: {losses:?}"
        );

        let x = batch(5000);
        nn.conv2d(&conv, r!(&x, xs), r!(w1.value(), w1s), None, m!(a, hs))
            .unwrap();
        let norm = BatchNorm {
            scale: scale.value(),
            bias: shift.value(),
            mean: &mean,
            variance: &variance,
            epsilon: 1e-5,
        };
        nn.batch_norm(&norm, r!(&a, hs), m!(b, hs)).unwrap();
        nn.activation(relu, r!(&b, hs), m!(c, hs)).unwrap();
        nn.conv2d(
            &full,
            r!(&c, hs),
            r!(w2.value(), w2s),
            Some(r!(b2.value(), [4])),
            m!(out, ys),
        )
        .unwrap();
        let y = f64s(&s.read(&out).unwrap());
        let right = |i: &usize| (0..4).all(|k| y[i * 4 + k] <= y[i * 4 + i % 4]);
        assert_eq!((0..N).filter(right).count(), N);
    }

    fn embeddings<T: Num>() {
        let s = stream();
        let mut nn = Nn::new(&s).unwrap();
        for (entries, features, shape) in
            [(7, 5, &[3, 40][..]), (300, 64, &[90]), (1, 1, &[2, 2, 2])]
        {
            let n: usize = shape.iter().product();
            // Many repeats. Some entries are never used, and one ID is invalid.
            let ids: Vec<u32> = (0..n)
                .map(|i| {
                    if i == 1 {
                        entries as u32
                    } else {
                        (i * i % entries) as u32
                    }
                })
                .collect();
            let table = data::<T>(entries * features, 1);
            let dy = scaled::<T>(n * features, 2, 0.1);
            let mut e = vec![0.0; table.len()];
            for (i, dy) in dy.iter().enumerate().filter(|(i, _)| i / features != 1) {
                e[ids[i / features] as usize * features + i % features] += dy.get();
            }
            let (gt, gi, gy) = (
                Buffer::from_slice(&s, &table).unwrap(),
                Buffer::from_slice(&s, &ids).unwrap(),
                Buffer::from_slice(&s, &dy).unwrap(),
            );
            let full = [shape, &[features]].concat();
            let i = TensorRef::new(&gi, shape).unwrap();
            let (mut y, mut dt) = (room::<T>(&s, n * features), room::<T>(&s, table.len()));
            nn.embedding(
                TensorRef::new(&gt, &[entries, features]).unwrap(),
                i,
                TensorMut::new(&mut y, &full).unwrap(),
            )
            .unwrap();
            nn.embedding_backward(
                i,
                TensorRef::new(&gy, &full).unwrap(),
                TensorMut::new(&mut dt, &[entries, features]).unwrap(),
            )
            .unwrap();
            verify(
                &s,
                &format!("embedding gradient {entries} {features}"),
                &dt,
                &e,
                T::EPS,
            );
            let y = f64s(&s.read(&y).unwrap());
            for (r, &id) in ids.iter().enumerate() {
                let row = &y[r * features..][..features];
                if r == 1 {
                    assert!(row.iter().all(|v| v.is_nan()));
                } else {
                    assert_eq!(row, f64s(&table[id as usize * features..][..features]));
                }
            }
            assert!(y[n * features..].iter().all(|&v| v == 123.0));
        }
    }

    fn attention_softmaxes<T: Num>() {
        let s = stream();
        let mut nn = Nn::new(&s).unwrap();
        let cases = [
            (&[2, 3, 9, 9][..], Mask::Causal),
            (&[2, 9, 9], Mask::None),
            (&[4, 17], Mask::None),
            (&[1, 1], Mask::Causal),
            (&[300, 300], Mask::Causal),
            (&[2, 3, 4, 9], Mask::Causal), // the last 4 of 9 tokens
            (&[2, 1, 5], Mask::Causal),
        ];
        for (shape, mask) in cases {
            let len = shape.iter().product::<usize>();
            let (queries, keys) = (shape[shape.len() - 2], shape[shape.len() - 1]);
            let softmax = |x: &[f64]| -> Vec<f64> {
                let row = |(r, x): (usize, &[f64])| {
                    let used = if mask == Mask::Causal {
                        keys - queries + r % queries + 1
                    } else {
                        keys
                    };
                    let sum: f64 = x[..used].iter().map(|x| x.exp()).sum();
                    x.iter()
                        .enumerate()
                        .map(|(i, x)| if i < used { x.exp() / sum } else { 0.0 })
                        .collect::<Vec<_>>()
                };
                x.chunks(keys).enumerate().flat_map(row).collect()
            };
            let (x, dy) = (data::<T>(len, 1), data::<T>(len, 2));
            let y = softmax(&f64s(&x));
            let (gx, gy) = (
                Buffer::from_slice(&s, &x).unwrap(),
                Buffer::from_slice(&s, &dy).unwrap(),
            );
            let (mut out, mut dx) = (room::<T>(&s, len), room::<T>(&s, len));
            nn.attention_softmax(
                mask,
                TensorRef::new(&gx, shape).unwrap(),
                TensorMut::new(&mut out, shape).unwrap(),
            )
            .unwrap();
            verify(
                &s,
                &format!("attention_softmax {shape:?}"),
                &out,
                &y,
                T::EPS,
            );
            // The formula, which small cases compare with numerical derivatives.
            let e: Vec<f64> = y
                .chunks(keys)
                .zip(dy.chunks(keys))
                .flat_map(|(y, dy)| {
                    let mean: f64 = y.iter().zip(dy).map(|(y, d)| y * d.get()).sum();
                    y.iter()
                        .zip(dy)
                        .map(move |(y, d)| y * (d.get() - mean))
                        .collect::<Vec<_>>()
                })
                .collect();
            if len < 1000 {
                let n = numeric(&f64s(&x), &f64s(&dy), softmax);
                assert!(n.iter().zip(&e).all(|(a, b)| (a - b).abs() < 1e-6));
            }
            nn.attention_softmax_backward(
                TensorRef::new(&gy, shape).unwrap(),
                TensorRef::new(&out, shape).unwrap(),
                TensorMut::new(&mut dx, shape).unwrap(),
            )
            .unwrap();
            verify(
                &s,
                &format!("attention_softmax gradient {shape:?}"),
                &dx,
                &e,
                2.0 * T::EPS,
            );
        }
        // Where exp overflows.
        let x = Buffer::from_slice(&s, &[T::new(500.0), T::new(500.0), T::new(-500.0)]).unwrap();
        let mut y = room::<T>(&s, 3);
        nn.attention_softmax(
            Mask::None,
            TensorRef::new(&x, &[1, 3]).unwrap(),
            TensorMut::new(&mut y, &[1, 3]).unwrap(),
        )
        .unwrap();
        verify(&s, "large scores", &y, &[0.5, 0.5, 0.0], T::EPS);
    }

    fn adds<T: Num>() {
        let s = stream();
        let mut nn = Nn::new(&s).unwrap();
        let (a, mut b) = (data::<T>(405, 1), data::<T>(405, 2));
        let e: Vec<f64> = a.iter().zip(&b).map(|(a, b)| a.get() + b.get()).collect();
        b.extend([T::new(123.0); 64]);
        let (a, mut b) = (
            Buffer::from_slice(&s, &a).unwrap(),
            Buffer::from_slice(&s, &b).unwrap(),
        );
        nn.add(
            TensorRef::new(&a, &[5, 81]).unwrap(),
            TensorMut::new(&mut b, &[5, 81]).unwrap(),
        )
        .unwrap();
        verify(&s, "add", &b, &e, T::EPS);
    }

    each_type! {
        add: adds f32 f16 bf16;
        attention_softmax: attention_softmaxes f32 f16 bf16;
        embedding: embeddings f32 f16 bf16;
    }

    #[test]
    fn sequence_misuse_is_an_error() {
        let s = stream();
        let mut nn = Nn::new(&s).unwrap();
        fn invalid(r: hpc::Result<()>) {
            assert!(matches!(r, Err(Error::InvalidLayer(_))), "{r:?}");
        }
        let (a, ids) = (
            Buffer::<f32>::zeroed(&s, 64).unwrap(),
            Buffer::<u32>::zeroed(&s, 8).unwrap(),
        );
        let mut b = Buffer::<f32>::zeroed(&s, 64).unwrap();
        let t = |shape: &[usize]| TensorRef::new(&a, shape).unwrap();
        let ids = TensorRef::new(&ids, &[2, 4]).unwrap();
        macro_rules! m { ($($n:expr),*) => { TensorMut::new(&mut b, &[$($n),*]).unwrap() }; }
        invalid(nn.add(t(&[2, 4]), m!(8)));
        invalid(nn.embedding(t(&[4, 2, 1]), ids, m!(2, 4, 2)));
        invalid(nn.embedding(t(&[4, 2]), ids, m!(8, 2)));
        invalid(nn.embedding(t(&[4, 2]), ids, m!(2, 4, 3)));
        invalid(nn.embedding_backward(ids, t(&[2, 4, 3]), m!(4, 2)));
        invalid(nn.attention_softmax(Mask::Causal, t(&[4, 2]), m!(4, 2)));
        invalid(nn.attention_softmax(Mask::None, t(&[8]), m!(8)));
        invalid(nn.attention_softmax(Mask::None, t(&[2, 4]), m!(4, 2)));
        invalid(nn.attention_softmax_backward(t(&[2, 4]), t(&[2, 2]), m!(2, 2)));
    }

    fn clips<T: Num>() {
        let s = stream();
        let mut nn = Nn::new(&s).unwrap();
        // Around the size of a block, and more than all blocks take at once.
        let start: Vec<Vec<T>> = [1, 3, 255, 513, 600_001]
            .into_iter()
            .enumerate()
            .map(|(i, n)| data(n, i))
            .collect();
        let start_f32 = data::<f32>(1000, 9); // another type along with them
        let scale = 4.0;
        let squares = |v: Vec<f64>| v.iter().map(|x| x * x).sum::<f64>();
        let sum = start.iter().map(|v| squares(f64s(v))).sum::<f64>() + squares(f64s(&start_f32));
        let expected = sum.sqrt() / scale;
        for (max, bad) in [
            (0.3 * expected, None),
            (1.1 * expected, None),
            (f64::INFINITY, None),
            (1.0, Some(f64::INFINITY)),
            (1.0, Some(f64::NAN)),
        ] {
            let mut start = start.clone();
            if let Some(bad) = bad {
                start[4][300_000] = T::new(bad);
            }
            let mut grads: Vec<_> = start
                .iter()
                .map(|v| Buffer::from_slice(&s, v).unwrap())
                .collect();
            let mut other = Buffer::from_slice(&s, &start_f32).unwrap();
            let mut norm = Buffer::<f32>::zeroed(&s, 1).unwrap();
            let all = grads
                .iter_mut()
                .map(GradMut::from)
                .chain([(&mut other).into()]);
            let out = TensorMut::new(&mut norm, &[1]).unwrap();
            nn.clip_grads(max as f32, scale as f32, all, out).unwrap();
            let norm = f64::from(s.read(&norm).unwrap()[0]);
            let factor = match bad {
                None => {
                    assert!(
                        (norm / expected - 1.0).abs() < 1e-5,
                        "{norm}, expected {expected}"
                    );
                    (max / expected).min(1.0)
                }
                Some(_) => {
                    assert!(!norm.is_finite(), "{norm}");
                    0.0
                }
            };
            let check = |got: Vec<f64>, start: Vec<f64>, eps: f64| {
                for (i, (got, start)) in got.iter().zip(&start).enumerate() {
                    let e = if factor == 0.0 { 0.0 } else { start * factor };
                    // Exactly the same if there is nothing to clip.
                    let room = if factor < 1.0 { eps * e.abs() } else { 0.0 };
                    assert!((got - e).abs() <= room, "[{i}]: got {got}, expected {e}");
                }
            };
            for (g, start) in grads.iter().zip(&start) {
                check(f64s(&s.read(g).unwrap()), f64s(start), T::EPS);
            }
            check(f64s(&s.read(&other).unwrap()), f64s(&start_f32), 1e-5);
        }
    }

    each_type! {
        clip_grads: clips f32 f16 bf16;
    }

    /// A file that is deleted at the end.
    struct Temp(std::path::PathBuf);
    impl Temp {
        fn new(name: &str) -> Self {
            let name = name.replace("::", "-");
            let name = format!("hpc-test-{}-{name}.safetensors", std::process::id());
            Temp(std::env::temp_dir().join(name))
        }
    }
    impl Drop for Temp {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    /// Training must go on exactly as if it had not been interrupted.
    fn resumes<T: Num>() {
        let s = stream();
        let mut nn = Nn::new(&s).unwrap();
        let start = data::<f32>(1001, 1);
        let new = || [(); 3].map(|()| Param::<T>::new(&s, &start).unwrap());
        let mut step = |params: &mut [Param<T>; 3], i: usize| {
            let g = Buffer::from_slice(&s, &data::<T>(1001, 20 + i)).unwrap();
            let momentum = Sgd {
                momentum: 0.9,
                ..Default::default()
            };
            let [a, b, c] = params;
            nn.sgd(&Sgd::default(), a, &g).unwrap();
            nn.sgd(&momentum, b, &g).unwrap();
            nn.adam(&Adam::default(), c, &g).unwrap();
        };
        let mut params = new();
        (0..3).for_each(|i| step(&mut params, i));
        let mut saved = Checkpoint::new();
        for (i, p) in params.iter().enumerate() {
            saved.save_param(&s, &format!("p{i}"), p).unwrap();
        }
        saved.insert("mean", vec![0.1, f32::MIN_POSITIVE]).unwrap();
        saved.set("step", 3);
        saved.set("text", "a \"b\"\n가");
        let file = Temp::new(std::any::type_name::<T>());
        saved.write(&file.0).unwrap();
        saved.write(&file.0).unwrap(); // replaces it

        let loaded = Checkpoint::read(&file.0).unwrap();
        assert_eq!(loaded, saved);
        assert_eq!(loaded.values("mean").unwrap(), [0.1, f32::MIN_POSITIVE]);
        assert_eq!(loaded.get::<usize>("step").unwrap(), 3);
        assert_eq!(loaded.get::<String>("text").unwrap(), "a \"b\"\n가");
        let mut resumed = new();
        let mut full = Param::<f32>::new(&s, &start).unwrap();
        for (i, p) in resumed.iter_mut().enumerate() {
            loaded.load_param(&s, &format!("p{i}"), p).unwrap();
            // The layers see the same rounded values.
            assert_eq!(
                f64s(&s.read(p.value()).unwrap()),
                f64s(&s.read(params[i].value()).unwrap())
            );
            loaded.load_param(&s, &format!("p{i}"), &mut full).unwrap();
            assert_eq!(full.read(&s).unwrap(), params[i].read(&s).unwrap());
        }
        for i in 3..6 {
            step(&mut params, i);
            step(&mut resumed, i);
        }
        for (a, b) in params.iter().zip(&resumed) {
            assert_eq!(a.read(&s).unwrap(), b.read(&s).unwrap());
        }
    }

    each_type! {
        resume: resumes f32 f16 bf16;
    }

    /// In bulk, this uses other instructions than for single values.
    #[test]
    fn converts_like_single_values() {
        // Every half precision number, in a length that is not a multiple of 8.
        let bits = || (0..=u16::MAX).chain(0..3);
        let same = |a: &[f32], b: &[f32]| {
            let equal =
                |(a, b): (&f32, &f32)| a.to_bits() == b.to_bits() || a.is_nan() && b.is_nan();
            a.len() == b.len() && a.iter().zip(b).all(equal)
        };
        let half: Vec<f16> = bits().map(f16::from_bits).collect();
        let brain: Vec<bf16> = bits().map(bf16::from_bits).collect();
        let half_wide: Vec<f32> = half.iter().map(|x| x.to_f32()).collect();
        let brain_wide: Vec<f32> = brain.iter().map(|x| x.to_f32()).collect();
        assert!(same(&nn::to_f32(half), &half_wide));
        assert!(same(&nn::to_f32(brain), &brain_wide));
        assert!(same(&nn::to_f32(half_wide.clone()), &half_wide));

        // Back, with values between two others, and exactly in the middle.
        let mut values = [half_wide, brain_wide].concat();
        let near = |x: &f32| [x.to_bits() ^ 0x1000, x.to_bits() ^ 0x8000, x.to_bits() ^ 1];
        let more: Vec<f32> = values.iter().flat_map(near).map(f32::from_bits).collect();
        values.extend(more);
        let rounded: Vec<f32> = values.iter().map(|&x| f16::from_f32(x).to_f32()).collect();
        assert!(same(&nn::to_f32(nn::from_f32::<f16>(&values)), &rounded));
        let rounded: Vec<f32> = values.iter().map(|&x| bf16::from_f32(x).to_f32()).collect();
        assert!(same(&nn::to_f32(nn::from_f32::<bf16>(&values)), &rounded));
        assert!(same(&nn::from_f32::<f32>(&values), &values));
    }

    /// As other tools write them: with shapes, and in half precision.
    #[test]
    fn reads_files_of_other_tools() {
        let header = concat!(
            r#"{"a":{"dtype":"BF16","shape":[2,3],"data_offsets":[0,12]},"#,
            r#""b":{"dtype":"F16","shape":[2],"data_offsets":[12,16]},"#,
            r#""c":{"dtype":"F32","shape":[1,1],"data_offsets":[16,20]}}"#
        );
        let a = [1.0, -2.0, 0.5, 3.0, 1e30, -0.0].map(bf16::from_f32);
        let b = [0.25, -65504.0].map(f16::from_f32);
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend(header.bytes());
        bytes.extend(a.iter().flat_map(|x| x.to_le_bytes()));
        bytes.extend(b.iter().flat_map(|x| x.to_le_bytes()));
        bytes.extend(7.5f32.to_le_bytes());
        let file = Temp::new("other-tools");
        std::fs::write(&file.0, bytes).unwrap();
        let mut c = Checkpoint::read(&file.0).unwrap();
        assert_eq!(c.values("a").unwrap(), a.map(bf16::to_f32));
        assert_eq!(c.values("b").unwrap(), [0.25, -65504.0]);
        assert_eq!(c.values("c").unwrap(), [7.5]);
        assert_eq!(c.shape("a").unwrap(), [2, 3]);
        assert_eq!(c.shape("b").unwrap(), [2]);
        assert_eq!(c.shape("c").unwrap(), [1, 1]);
        assert!(c.shape("d").is_err());

        // One at a time, in any type.
        let one = TensorFile::open(&file.0).unwrap();
        assert_eq!(one.names(), ["a", "b", "c"]);
        assert_eq!(one.shape("a").unwrap(), [2, 3]);
        assert_eq!(one.read::<bf16>("a").unwrap(), a);
        assert_eq!(one.read::<f32>("a").unwrap(), a.map(bf16::to_f32));
        let rounded = a.map(|x| f16::from_f32(x.to_f32())); // 1e30 is infinite
        assert_eq!(one.read::<f16>("a").unwrap(), rounded);
        assert_eq!(one.read::<f16>("b").unwrap(), b);
        assert_eq!(one.read::<bf16>("c").unwrap(), [bf16::from_f32(7.5)]);
        assert!(one.shape("d").is_err() && one.read::<f32>("d").is_err());
        // They keep their shapes.
        c.insert("d", vec![1.0; 4]).unwrap();
        assert_eq!(c.shape("d").unwrap(), [4]);
        // More than what is converted at once.
        let long: Vec<f32> = (0..200_001).map(|i| i as f32 * 0.37 - 3e4).collect();
        c.insert("long", long.clone()).unwrap();
        c.write(&file.0).unwrap();
        assert_eq!(Checkpoint::read(&file.0).unwrap(), c);
        let one = TensorFile::open(&file.0).unwrap();
        assert_eq!(one.read::<f32>("long").unwrap(), long);
        let rounded: Vec<f16> = long.iter().map(|&x| f16::from_f32(x)).collect();
        assert_eq!(one.read::<f16>("long").unwrap(), rounded);

        // Whole numbers are not weights.
        let header = r#"{"n":{"dtype":"I32","shape":[1],"data_offsets":[0,4]}}"#;
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend(header.bytes().chain([1, 0, 0, 0]));
        std::fs::write(&file.0, &bytes).unwrap();
        assert!(TensorFile::open(&file.0).unwrap().read::<f32>("n").is_err());
        assert!(Checkpoint::read(&file.0).is_err());
        // A length that no file has.
        bytes[..8].fill(0xff);
        std::fs::write(&file.0, &bytes).unwrap();
        assert!(TensorFile::open(&file.0).is_err());
    }

    #[test]
    fn checkpoint_misuse_is_an_error() {
        fn fails<R: std::fmt::Debug>(r: hpc::Result<R>) {
            assert!(matches!(r, Err(Error::Checkpoint(_))), "{r:?}");
        }
        let s = stream();
        let mut p = Param::<bf16>::new(&s, &[1.0; 4]).unwrap();
        let mut c = Checkpoint::new();
        c.insert("short", vec![2.0; 3]).unwrap();
        // State that does not fit the values.
        c.insert("odd", vec![2.0; 4]).unwrap();
        c.insert("odd/sgd.velocity", vec![2.0; 3]).unwrap();
        c.set("text", "x");
        fails(c.insert("short", vec![]));
        fails(c.insert("__metadata__", vec![]));
        fails(c.values("other"));
        fails(c.get::<String>("other"));
        fails(c.get::<usize>("text"));
        for name in ["short", "odd", "other"] {
            fails(c.load_param(&s, name, &mut p));
        }
        assert_eq!(p.read(&s).unwrap(), [1.0; 4]);

        let file = Temp::new("misuse");
        fails(Checkpoint::read(&file.0));
        c.write(&file.0).unwrap();
        let bytes = std::fs::read(&file.0).unwrap();
        // A write that fails leaves the old file.
        let partial = std::path::PathBuf::from(format!("{}.partial", file.0.display()));
        std::fs::create_dir(&partial).unwrap();
        fails(Checkpoint::new().write(&file.0));
        std::fs::remove_dir(&partial).unwrap();
        assert_eq!(Checkpoint::read(&file.0).unwrap(), c);
        for len in [0, 7, 20, bytes.len() - 1] {
            std::fs::write(&file.0, &bytes[..len]).unwrap();
            fails(Checkpoint::read(&file.0));
        }
    }

    #[test]
    fn training_misuse_is_an_error() {
        let s = stream();
        let mut nn = Nn::new(&s).unwrap();
        fn invalid(r: hpc::Result<()>) {
            assert!(matches!(r, Err(Error::InvalidLayer(_))), "{r:?}");
        }
        assert!(matches!(
            Param::<f32>::new(&s, &[]),
            Err(Error::InvalidTensor { .. })
        ));
        let mut p = Param::<f32>::new(&s, &[1.0; 4]).unwrap();
        let (g, short) = (
            Buffer::<f32>::zeroed(&s, 4).unwrap(),
            Buffer::<f32>::zeroed(&s, 3).unwrap(),
        );
        let (sgd, adam) = (Sgd::default(), Adam::default());
        invalid(nn.sgd(&sgd, &mut p, &short));
        invalid(nn.adam(&adam, &mut p, &short));
        invalid(nn.sgd(
            &Sgd {
                learning_rate: f32::NAN,
                ..sgd
            },
            &mut p,
            &g,
        ));
        invalid(nn.sgd(
            &Sgd {
                momentum: 1.0,
                ..sgd
            },
            &mut p,
            &g,
        ));
        invalid(nn.sgd(
            &Sgd {
                grad_scale: 0.0,
                ..sgd
            },
            &mut p,
            &g,
        ));
        invalid(nn.adam(
            &Adam {
                betas: [0.9, 1.0],
                ..adam
            },
            &mut p,
            &g,
        ));
        invalid(nn.adam(
            &Adam {
                epsilon: 0.0,
                ..adam
            },
            &mut p,
            &g,
        ));
        invalid(nn.adam(
            &Adam {
                weight_decay: -1.0,
                ..adam
            },
            &mut p,
            &g,
        ));
        assert_eq!(p.read(&s).unwrap(), [1.0; 4]);

        let (mut a, mut norm) = (
            Buffer::<f32>::zeroed(&s, 4).unwrap(),
            Buffer::<f32>::zeroed(&s, 2).unwrap(),
        );
        for (max, scale, len) in [
            (0.0, 1.0, 1),
            (-1.0, 1.0, 1),
            (f32::NAN, 1.0, 1),
            (1.0, 0.0, 1),
            (1.0, 1.0, 2),
        ] {
            let norm = TensorMut::new(&mut norm, &[len]).unwrap();
            invalid(nn.clip_grads(max, scale, [&mut a], norm));
        }
        let none: [&mut Buffer<f32>; 0] = [];
        invalid(nn.clip_grads(1.0, 1.0, none, TensorMut::new(&mut norm, &[1]).unwrap()));

        let targets = Buffer::<u32>::zeroed(&s, 4).unwrap();
        let mut loss = Buffer::<f32>::zeroed(&s, 2).unwrap();
        let mut run = |x: &[usize], t: usize, l: usize, scale| {
            let (x, t) = (
                TensorRef::new(&g, x).unwrap(),
                TensorRef::new(&targets, &[t]).unwrap(),
            );
            nn.cross_entropy(x, t, scale, TensorMut::new(&mut loss, &[l]).unwrap(), None)
        };
        run(&[2, 2], 2, 1, 1.0).unwrap();
        invalid(run(&[4], 4, 1, 1.0));
        invalid(run(&[2, 2], 3, 1, 1.0));
        invalid(run(&[2, 2], 2, 2, 1.0));
        invalid(run(&[2, 2], 2, 1, -1.0));
    }

    #[test]
    fn misuse_is_an_error() {
        let s = stream();
        let mut nn = Nn::new(&s).unwrap();
        let a = Buffer::<f32>::zeroed(&s, 256).unwrap();
        let [mut b, mut c, mut d] = [(); 3].map(|()| Buffer::<f32>::zeroed(&s, 256).unwrap());
        fn invalid(r: hpc::Result<()>) {
            assert!(matches!(r, Err(Error::InvalidLayer(_))), "{r:?}");
        }
        let t = |shape: &[usize]| TensorRef::new(&a, shape).unwrap();
        macro_rules! m { ($b:ident, $($n:expr),*) => { TensorMut::new(&mut $b, &[$($n),*]).unwrap() }; }
        let conv = Conv2d::default();
        let (x, w, y) = (t(&[1, 4, 8, 8]), t(&[2, 4, 3, 3]), t(&[1, 2, 6, 6]));
        let g = ConvGrads {
            x: Some(m!(b, 1, 4, 8, 7)),
            ..Default::default()
        };
        invalid(nn.conv2d_backward(&conv, y, x, w, g));
        let g = ConvGrads {
            w: Some(m!(b, 2, 4, 3, 1)),
            ..Default::default()
        };
        invalid(nn.conv2d_backward(&conv, y, x, w, g));
        let g = ConvGrads {
            bias: Some(m!(b, 1)),
            ..Default::default()
        };
        invalid(nn.conv2d_backward(&conv, y, x, w, g));
        invalid(nn.conv2d_backward(&conv, x, x, w, ConvGrads::default()));
        nn.conv2d_backward(&conv, y, x, w, ConvGrads::default())
            .unwrap(); // nothing to do

        invalid(nn.activation_backward(Activation::Relu, y, x, m!(b, 1, 4, 8, 8)));
        invalid(nn.activation_backward(Activation::Relu, x, x, m!(b, 1, 4, 8, 7)));
        let pool = Pool2d {
            kind: Pooling::Max,
            window: [2, 2],
            stride: [2, 2],
            padding: [0, 0],
        };
        invalid(nn.pool2d_backward(&pool, x, x, m!(b, 1, 4, 8, 8)));
        invalid(nn.pool2d_backward(&pool, t(&[1, 4, 4, 4]), x, m!(b, 1, 4, 4, 4)));
        invalid(nn.softmax_backward(x, y, m!(b, 1, 2, 6, 6)));

        macro_rules! grads {
            ($p:expr) => {
                NormGrads {
                    x: m!(b, 1, 4, 8, 8),
                    scale: m!(c, $p),
                    bias: m!(d, $p),
                }
            };
        }
        invalid(nn.layer_norm_backward(t(&[8]), 1e-5, x, x, grads!(4)));
        invalid(nn.layer_norm_backward(t(&[8]), 0.0, x, x, grads!(8)));
        {
            let (mut a, mut b) = (room::<f32>(&s, 256), room::<f32>(&s, 8));
            let small = &[4, 2][..];
            macro_rules! rms {
                ($scale:expr, $eps:expr, $dx:expr, $ds:expr) => {{
                    let y = TensorMut::new(&mut a, $dx).unwrap();
                    invalid(nn.rms_norm_backward(
                        t($scale),
                        $eps,
                        x,
                        x,
                        y,
                        TensorMut::new(&mut b, $ds).unwrap(),
                    ));
                }};
            }
            let dims = x.shape();
            rms!(&[8], 0.0, dims, &[8]);
            rms!(&[8], 1e-5, small, &[8]);
            rms!(&[8], 1e-5, dims, &[4]);
            rms!(&[3], 1e-5, dims, &[3]);
            let y = TensorMut::new(&mut a, small).unwrap();
            invalid(nn.rms_norm(t(&[8]), 1e-5, x, y));
            let y = TensorMut::new(&mut a, dims).unwrap();
            invalid(nn.rms_norm(t(&[8]), -1.0, x, y));
            let y = TensorMut::new(&mut a, small).unwrap();
            invalid(nn.mul(x, y));
        }
        invalid(nn.group_norm_backward(2, t(&[4]), 1e-5, y, x, grads!(4)));
        invalid(nn.group_norm_backward(3, t(&[4]), 1e-5, x, x, grads!(4)));
        invalid(nn.batch_norm_backward(&a, 1e-5, x, x, grads!(4)));

        let four = Buffer::from_slice(&s, &[1.0f32; 4]).unwrap();
        let [mut mean, mut variance] =
            [(); 2].map(|()| Buffer::from_slice(&s, &[1.0f32; 4]).unwrap());
        for (momentum, shape) in [
            (1.5, [1, 4, 8, 8]),
            (f32::NAN, [1, 4, 8, 8]),
            (0.1, [1, 4, 1, 1]),
        ] {
            let norm = BatchNormTrain {
                scale: &four,
                bias: &four,
                mean: &mut mean,
                variance: &mut variance,
                epsilon: 1e-5,
                momentum,
            };
            invalid(nn.batch_norm_train(norm, t(&shape), TensorMut::new(&mut b, &shape).unwrap()));
        }
    }
}

mod random {
    use super::*;
    use hpc::nn::{Init, Param};

    /// The generator of the kernels, as published.
    fn philox(seed: u64, counter: [u32; 4]) -> [u32; 4] {
        let [mut a, mut b, mut c, mut d] = counter;
        let (mut k, mut l) = (seed as u32, (seed >> 32) as u32);
        for _ in 0..10 {
            let p = 0xD2511F53 * u64::from(a);
            let q = 0xCD9E8D57 * u64::from(c);
            [a, b, c, d] = [
                (q >> 32) as u32 ^ b ^ k,
                q as u32,
                (p >> 32) as u32 ^ d ^ l,
                p as u32,
            ];
            k = k.wrapping_add(0x9E3779B9);
            l = l.wrapping_add(0xBB67AE85);
        }
        [a, b, c, d]
    }

    fn numbers(seed: u64, what: u32, n: usize) -> Vec<u32> {
        let four = |i: usize| philox(seed, [i as u32, 0, 0, what]);
        let all = (0..n.div_ceil(4)).flat_map(four);
        all.take(n).collect()
    }

    #[test]
    fn philox_is_the_published_one() {
        // From the authors' own tests.
        let zeros = [0x6627e8d5, 0xe169c58d, 0xbc57ac4c, 0x9b00dbd8];
        assert_eq!(philox(0, [0; 4]), zeros);
        let ones = [0x408f276d, 0x41c83b0e, 0xa20bc7c6, 0x6d5451fd];
        assert_eq!(philox(u64::MAX, [u32::MAX; 4]), ones);
    }

    fn dropouts<T: Num>() {
        let s = stream();
        let mut nn = Nn::new(&s).unwrap();
        for (n, rate, seed) in [
            (1, 0.5, 3),
            (4, 0.5, 4),
            (1023, 0.1, 5),
            (4097, 0.9, u64::MAX),
            (100_002, 0.25, 6 << 32),
            (1000, 0.0, 7),
        ] {
            let x = data::<T>(n, 8);
            let limit = f64::from(rate) * 2f64.powi(32);
            let keep = |r: &u32| f64::from(*r) >= limit.floor();
            let kept: Vec<bool> = numbers(seed, 0, n).iter().map(keep).collect();
            let e: Vec<f64> = kept
                .iter()
                .zip(&x)
                .map(|(&keep, x)| {
                    if keep {
                        x.get() / (1.0 - f64::from(rate))
                    } else {
                        0.0
                    }
                })
                .collect();
            let b = Buffer::from_slice(&s, &x).unwrap();
            compare(&s, &format!("dropout {n} {rate}"), &e, |y| {
                nn.dropout(
                    rate,
                    seed,
                    TensorRef::new(&b, &[n])?,
                    TensorMut::new(y, &[n])?,
                )
            });
            if n > 100_000 {
                let count = kept.iter().filter(|k| !**k).count() as f64;
                let (p, n) = (f64::from(rate), n as f64);
                let sigmas = (count - n * p) / (n * p * (1.0 - p)).sqrt();
                assert!(sigmas.abs() < 5.0, "{sigmas}");
            }
        }
        // Part of a buffer, with an odd offset.
        let x = data::<T>(20, 9);
        let b = Buffer::from_slice(&s, &x).unwrap();
        let e: Vec<f64> = x[3..].iter().map(|x| x.get()).collect();
        compare(&s, "dropout with an offset", &e, |y| {
            nn.dropout(
                0.0,
                1,
                TensorRef::with_offset(&b, 3, &[17])?,
                TensorMut::new(y, &[17])?,
            )
        });
    }

    fn weights<T: Num>() {
        let s = stream();
        let mut nn = Nn::new(&s).unwrap();
        const N: usize = 200_001;
        for (init, below) in [
            (
                Init::he(50),
                Box::new(|x: f64| normal_cdf(x / 0.2)) as Box<dyn Fn(f64) -> f64>,
            ),
            (Init::xavier(100, 50), Box::new(|x: f64| x / 0.4 + 0.5)),
        ] {
            let param = Param::<T>::random(&mut nn, init, 11, N).unwrap();
            let all = param.read(&s).unwrap();
            // What layers see is the same, rounded.
            let value = s.read(param.value()).unwrap();
            let rounded = hpc::nn::from_f32::<T>(&all);
            let same = |(a, b): (&T, &T)| a.get() == b.get();
            assert!(value.iter().zip(&rounded).all(same));

            let mut sorted: Vec<f64> = all.iter().map(|&x| x.into()).collect();
            let first = sorted[..4].to_vec();
            sorted.sort_by(f64::total_cmp);
            let far = sorted.iter().enumerate();
            let far = far.map(|(i, &x)| (below(x) - (i as f64 + 0.5) / N as f64).abs());
            let far = far.fold(0.0, f64::max) * (N as f64).sqrt();
            assert!(far < 2.7, "{init:?}: {far}");
            if let Init::Uniform { limit } = init {
                assert!(all.iter().all(|x| x.abs() <= limit), "{init:?}");
                for (r, x) in numbers(11, 1, 4).into_iter().zip(first) {
                    let e = (f64::from(r) / 2f64.powi(31) - 1.0) * f64::from(limit);
                    assert!((x - e).abs() < 1e-6, "{x}, not {e}");
                }
            }
            for lag in [1, 2, 3, 4, 256, 1024] {
                let pairs = all.iter().zip(&all[lag..]);
                let centered = |x: f32| below(x.into()) - 0.5;
                let sum: f64 = pairs.map(|(&a, &b)| centered(a) * centered(b)).sum();
                let sigmas = sum * 12.0 / (N as f64).sqrt();
                assert!(
                    sigmas.abs() < 5.0,
                    "{init:?} at a distance of {lag}: {sigmas}"
                );
            }
            let mut same = |seed| {
                let other = Param::<T>::random(&mut nn, init, seed, N).unwrap();
                let other = other.read(&s).unwrap();
                other.iter().zip(&all).filter(|(a, b)| a == b).count()
            };
            assert_eq!(same(11), N);
            assert!(same(12) < 100);
        }
    }

    each_type! {
        dropout: dropouts f32 f16 bf16;
        starting_weights: weights f32 f16 bf16;
    }

    #[test]
    fn misuse_is_an_error() {
        let s = stream();
        let mut nn = Nn::new(&s).unwrap();
        let (x, mut y) = (
            Buffer::zeroed(&s, 6).unwrap(),
            Buffer::<f32>::zeroed(&s, 6).unwrap(),
        );
        let x = TensorRef::new(&x, &[6]).unwrap();
        #[track_caller]
        fn invalid<R>(r: hpc::Result<R>) {
            assert!(matches!(r, Err(Error::InvalidLayer(_))));
        }
        for rate in [-0.1, 1.0, f32::NAN, f32::INFINITY] {
            invalid(nn.dropout(rate, 1, x, TensorMut::new(&mut y, &[6]).unwrap()));
        }
        invalid(nn.dropout(0.5, 1, x, TensorMut::new(&mut y, &[2, 3]).unwrap()));
        invalid(Param::<f16>::random(&mut nn, Init::he(0), 1, 4));
        let init = Init::Uniform { limit: -1.0 };
        invalid(Param::<f16>::random(&mut nn, init, 1, 4));
    }
}
