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

fn convs<T: Num>(bias: bool) {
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
        bias,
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
        bias,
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
    convs::<f32>(true);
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
    convs::<f16>(true);
}

#[test]
fn conv2d_bf16() {
    convs::<bf16>(false);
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

fn activations<T: Num + FullElement>() {
    let s = stream();
    let mut nn = Nn::new(&s).unwrap();
    let x = data::<T>(3 * 7 * 5, 1);
    let gx = Buffer::from_slice(&s, &x).unwrap();
    let all: [(Activation, Function); 8] = [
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
        (Activation::ClippedRelu { max: 1.5 }, |x| x.clamp(0.0, 1.5)),
    ];
    for (a, f) in all {
        let e: Vec<f64> = x.iter().map(|x| f(x.get())).collect();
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
    activation: activations f32 f16;
    softmax: softmaxes f32 f16;
    batch_norm: batch_norms f32 f16 bf16;
    layer_norm: layer_norms f32 f16 bf16;
    group_norm: group_norms f32 f16;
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
    let h = Buffer::<bf16>::zeroed(&s, 16).unwrap();
    let mut out = Buffer::<bf16>::zeroed(&s, 16).unwrap();
    let (one, bias) = (
        TensorRef::new(&h, &[1, 1, 1, 1]).unwrap(),
        TensorRef::new(&h, &[1]).unwrap(),
    );
    let to = TensorMut::new(&mut out, &[1, 1, 1, 1]).unwrap();
    invalid(nn.conv2d(&d, one, one, Some(bias), to));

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
