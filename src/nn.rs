//! Neural network layers through MIOpen.
//!
//! Each layer has a forward pass and, for training, a backward pass that computes
//! gradients. There are also a loss and optimizers. Tensors are packed and in
//! row-major order, so images are `[batch, channels, height, width]`. They hold
//! `f32` or the half-precision types [`f16`](struct@f16) and [`bf16`].

use crate::{
    Buffer, Grid, Kernel, Module, Stream,
    buffer::Memory,
    error::{Error, Result, check_miopen as check},
    sys::miopen as mi,
};
use bytemuck::Pod;
pub use half::{bf16, f16};
use std::{collections::HashMap, ffi::c_void, marker::PhantomData, ptr::null_mut};

#[cfg(feature = "rocblas")]
mod attention;
mod backward;
mod checkpoint;
mod random;
mod sequence;
mod tensor_file;
mod train;
#[cfg(feature = "rocblas")]
pub use attention::{Attention, AttentionState, HeadNorm, KvCache, RotaryScaling};
pub use backward::{BatchNormTrain, ConvGrads, NormGrads};
pub use checkpoint::Checkpoint;
pub use random::Init;
pub use sequence::Mask;
pub use tensor_file::TensorFile;
pub use train::{Adam, GradMut, IGNORE, Param, Sgd};

/// Tensor element types: `f32`, [`f16`](struct@f16) and [`bf16`].
pub trait Element: Pod + sealed::Sealed {}
impl Element for f32 {}
impl Element for f16 {}
impl Element for bf16 {}

/// The element types every layer supports: `f32` and [`f16`](struct@f16).
///
/// MIOpen has only some layers for [`bf16`]. Those take any [`Element`].
pub trait FullElement: Element {}
impl FullElement for f32 {}
impl FullElement for f16 {}

/// How many values to convert at once. Few enough to stay in the cache of the CPU.
const PIECE: usize = 4096;

/// Converts values that were read from the GPU to full precision. Returns `f32` values
/// as they are.
///
/// For [`f16`](struct@f16) this is much faster than converting one at a time, because
/// it uses the vector instructions of the CPU.
pub fn to_f32<T: Element>(values: Vec<T>) -> Vec<f32> {
    if T::TYPE == <f32 as sealed::Sealed>::TYPE {
        return bytemuck::cast_vec(values);
    }
    let mut all = Vec::with_capacity(values.len());
    let mut wide = [0.0; PIECE];
    for piece in values.chunks(PIECE) {
        let wide = &mut wide[..piece.len()];
        T::widen(piece, wide);
        all.extend_from_slice(wide);
    }
    all
}

/// Rounds each value to the nearest one of another type, for example for a
/// [`Buffer`]. Fast in the same way as [`to_f32`].
pub fn from_f32<T: Element>(values: &[f32]) -> Vec<T> {
    let mut all = Vec::with_capacity(values.len());
    let mut rounded = [T::zeroed(); PIECE];
    for piece in values.chunks(PIECE) {
        let rounded = &mut rounded[..piece.len()];
        T::round(piece, rounded);
        all.extend_from_slice(rounded);
    }
    all
}

mod sealed {
    use super::{bf16, f16, mi::miopenDataType_t};
    use half::slice::HalfFloatSliceExt;
    pub trait Sealed: Sized {
        const TYPE: miopenDataType_t;
        /// To the nearest values of this type. Both have the same length.
        fn round(from: &[f32], to: &mut [Self]);
        fn widen(from: &[Self], to: &mut [f32]);
    }
    impl Sealed for f32 {
        const TYPE: miopenDataType_t = miopenDataType_t::miopenFloat;
        fn round(from: &[f32], to: &mut [Self]) {
            to.copy_from_slice(from);
        }
        fn widen(from: &[Self], to: &mut [f32]) {
            to.copy_from_slice(from);
        }
    }
    impl Sealed for f16 {
        const TYPE: miopenDataType_t = miopenDataType_t::miopenHalf;
        fn round(from: &[f32], to: &mut [Self]) {
            to.convert_from_f32_slice(from);
        }
        fn widen(from: &[Self], to: &mut [f32]) {
            from.convert_to_f32_slice(to);
        }
    }
    impl Sealed for bf16 {
        const TYPE: miopenDataType_t = miopenDataType_t::miopenBFloat16;
        fn round(from: &[f32], to: &mut [Self]) {
            to.convert_from_f32_slice(from);
        }
        fn widen(from: &[Self], to: &mut [f32]) {
            from.convert_to_f32_slice(to);
        }
    }
}

/// A read-only tensor stored in a [`Buffer`].
#[derive(Debug, Clone, Copy)]
pub struct TensorRef<'a, T> {
    ptr: *const T,
    memory: &'a Memory,
    shape: Shape,
    _buffer: PhantomData<&'a Buffer<T>>,
}

/// A writable tensor stored in a [`Buffer`].
#[derive(Debug)]
pub struct TensorMut<'a, T> {
    ptr: *mut T,
    memory: &'a Memory,
    shape: Shape,
    _buffer: PhantomData<&'a mut Buffer<T>>,
}

impl<'a, T> TensorRef<'a, T> {
    /// Views the start of `buffer` as a tensor of 1 to 5 dimensions, none of
    /// them zero.
    pub fn new(buffer: &'a Buffer<T>, shape: &[usize]) -> Result<Self> {
        Self::with_offset(buffer, 0, shape)
    }

    /// Like [`new`](Self::new), starting `offset` elements into the buffer.
    pub fn with_offset(buffer: &'a Buffer<T>, offset: usize, shape: &[usize]) -> Result<Self> {
        let shape = Shape::new(shape, offset, buffer.len())?;
        Ok(TensorRef {
            ptr: buffer.raw().wrapping_add(offset),
            memory: buffer.memory(),
            shape,
            _buffer: PhantomData,
        })
    }

    pub fn shape(&self) -> &[usize] {
        self.shape.dims()
    }
}

impl<'a, T> TensorMut<'a, T> {
    /// See [`TensorRef::new`].
    pub fn new(buffer: &'a mut Buffer<T>, shape: &[usize]) -> Result<Self> {
        Self::with_offset(buffer, 0, shape)
    }

    /// See [`TensorRef::with_offset`].
    pub fn with_offset(buffer: &'a mut Buffer<T>, offset: usize, shape: &[usize]) -> Result<Self> {
        let shape = Shape::new(shape, offset, buffer.len())?;
        Ok(TensorMut {
            ptr: buffer.raw().wrapping_add(offset),
            memory: buffer.memory(),
            shape,
            _buffer: PhantomData,
        })
    }

    pub fn shape(&self) -> &[usize] {
        self.shape.dims()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct Shape {
    dims: [usize; 5],
    rank: usize,
}

impl Shape {
    fn new(shape: &[usize], offset: usize, len: usize) -> Result<Self> {
        // MIOpen computes many sizes and indices as 32-bit integers.
        let count = shape
            .iter()
            .try_fold(1usize, |n, &d| n.checked_mul(d))
            .filter(|&n| n > 0 && i32::try_from(n).is_ok());
        let end = count.and_then(|n| n.checked_add(offset));
        if !(1..=5).contains(&shape.len()) || end.is_none_or(|end| end > len) {
            return Err(Error::InvalidTensor {
                shape: shape.to_vec(),
                offset,
                len,
            });
        }
        let mut dims = [1; 5];
        dims[..shape.len()].copy_from_slice(shape);
        Ok(Shape {
            dims,
            rank: shape.len(),
        })
    }

    fn dims(&self) -> &[usize] {
        &self.dims[..self.rank]
    }

    /// Number of elements.
    fn count(&self) -> usize {
        self.dims.iter().product()
    }

    /// The same elements in four dimensions, keeping the first two.
    fn flat4(&self) -> [usize; 4] {
        let [a, b, c, d, e] = self.dims;
        [a, b, c * d * e, 1]
    }
}

/// Settings for [`Nn::conv2d`]. Pairs are `[height, width]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Conv2d {
    pub stride: [usize; 2],
    pub padding: [usize; 2],
    pub dilation: [usize; 2],
    /// Splits the channels into independent groups. Set it to the number of
    /// input channels for a depthwise convolution.
    pub groups: usize,
}

impl Default for Conv2d {
    /// Stride 1, no padding, no dilation, one group.
    fn default() -> Self {
        Conv2d {
            stride: [1; 2],
            padding: [0; 2],
            dilation: [1; 2],
            groups: 1,
        }
    }
}

/// How [`Nn::pool2d`] combines the elements of a window.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Pooling {
    Max,
    /// The average of the elements in the input, leaving out padding.
    Average,
    /// The average over the whole window, counting padding as zeros.
    AverageWithPadding,
}

/// Settings for [`Nn::pool2d`]. Pairs are `[height, width]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Pool2d {
    pub kind: Pooling,
    pub window: [usize; 2],
    pub stride: [usize; 2],
    /// Must be smaller than the window.
    pub padding: [usize; 2],
}

impl Pool2d {
    /// The output shape, if the settings are valid.
    fn output(&self, x: &[usize]) -> Result<[usize; 4]> {
        let [n, c, h, w] = rank4("pool2d x", x)?;
        let size = |i: usize, size| {
            // Otherwise a window could lie entirely in the padding.
            (self.padding[i] < self.window[i])
                .then(|| window(size, self.window[i], self.stride[i], self.padding[i], 1))?
        };
        match (size(0, h), size(1, w)) {
            (Some(oh), Some(ow)) => Ok([n, c, oh, ow]),
            _ => invalid(format!("pool2d: {self:?} does not work for {x:?}")),
        }
    }
}

/// Functions for [`Nn::activation`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Activation {
    /// `max(0, x)`
    Relu,
    /// `x` if positive, otherwise `slope * x`
    LeakyRelu {
        slope: f32,
    },
    /// `x` if positive, otherwise `alpha * (exp(x) - 1)`
    Elu {
        alpha: f32,
    },
    /// `1 / (1 + exp(-x))`
    Sigmoid,
    Tanh,
    /// `ln(1 + exp(x))`
    Softplus,
    Abs,
    /// `min(max(low, x), high)`. From 0 to 6 this is ReLU6.
    Clamp {
        low: f32,
        high: f32,
    },
    /// `x * P(x)`, with `P` the cumulative normal distribution. PyTorch's
    /// default GELU.
    Gelu,
    /// The approximation of [`Gelu`](Self::Gelu) with `tanh` that GPT-2 and some
    /// other models were trained with.
    GeluTanh,
    /// `x * sigmoid(x)`, also called Swish.
    Silu,
}

impl Activation {
    fn check(self) -> Result<()> {
        match self {
            Activation::Clamp { low, high } if low > high || low.is_nan() || high.is_nan() => {
                invalid(format!("activation: cannot clamp from {low} to {high}"))
            }
            _ => Ok(()),
        }
    }

    /// The function's number in `nn.hip`, and its parameters.
    fn code(self) -> (i32, f32, f32) {
        match self {
            Activation::Relu => (0, 0.0, 0.0),
            Activation::LeakyRelu { slope } => (1, slope, 0.0),
            Activation::Elu { alpha } => (2, alpha, 0.0),
            Activation::Sigmoid => (3, 0.0, 0.0),
            Activation::Tanh => (4, 0.0, 0.0),
            Activation::Softplus => (5, 0.0, 0.0),
            Activation::Abs => (6, 0.0, 0.0),
            Activation::Clamp { low, high } => (7, low, high),
            Activation::Gelu => (8, 0.0, 0.0),
            Activation::GeluTanh => (9, 0.0, 0.0),
            Activation::Silu => (10, 0.0, 0.0),
        }
    }
}

/// Learned values for [`Nn::batch_norm`], one per channel.
#[derive(Debug, Clone, Copy)]
pub struct BatchNorm<'a> {
    pub scale: &'a Buffer<f32>,
    pub bias: &'a Buffer<f32>,
    pub mean: &'a Buffer<f32>,
    pub variance: &'a Buffer<f32>,
    /// Added to the variance. Must be positive.
    pub epsilon: f32,
}

/// Runs MIOpen layers on one [`Stream`].
///
/// Every layer is queued and returns without waiting for the GPU. But the first
/// call with a new combination of settings, shapes and types compiles its kernel,
/// which can take seconds. Activations compile only once per type. MIOpen keeps compiled kernels on disk for the next
/// run.
///
/// Create one per stream and keep it: it remembers the kernels, and the memory
/// convolutions need.
///
/// ```no_run
/// # use hpc::{*, nn::*};
/// # fn f(stream: &Stream, image: &Buffer<f32>, weights: &Buffer<f32>) -> Result<()> {
/// let mut nn = Nn::new(stream)?;
/// let shape = [8, 64, 112, 112];
/// let mut a = Buffer::zeroed(stream, shape.iter().product())?;
/// let mut b = Buffer::zeroed(stream, a.len())?;
/// nn.conv2d(
///     &Conv2d { stride: [2, 2], padding: [3, 3], ..Default::default() },
///     TensorRef::new(image, &[8, 3, 224, 224])?,
///     TensorRef::new(weights, &[64, 3, 7, 7])?,
///     None,
///     TensorMut::new(&mut a, &shape)?,
/// )?;
/// nn.activation(
///     Activation::Relu,
///     TensorRef::new(&a, &shape)?,
///     TensorMut::new(&mut b, &shape)?,
/// )?;
/// # Ok(())
/// # }
/// ```
#[derive(Debug)]
pub struct Nn<'s> {
    raw: mi::miopenHandle_t,
    stream: &'s Stream,
    /// The best algorithm for each convolution seen so far.
    convs: HashMap<ConvKey, Found>,
    /// See `exact_weights_solution`: ID and workspace size.
    exact: HashMap<ConvKey, Option<(u64, usize)>>,
    /// Shared by all convolutions, as the stream runs them one by one.
    workspace: Option<Buffer<u8>>,
    /// Our own kernels, for each element type used so far.
    kernels: HashMap<u32, Kernels>,
}

/// From `nn.hip`: what MIOpen lacks, or does not support for every type.
#[derive(Debug, Clone)]
struct Kernels {
    activation: Kernel,
    activation_backward: Kernel,
    add_bias: Kernel,
    channel_grads: Kernel,
    feature_grads: Kernel,
    norm_backward: Kernel,
    pool_backward: Kernel,
    adam: Kernel,
    count_targets: Kernel,
    cross_entropy: Kernel,
    mean_loss: Kernel,
    clip_factor: Kernel,
    scale_grad: Kernel,
    square_sums: Kernel,
    sgd: Kernel,
    add: Kernel,
    mul: Kernel,
    dropout: Kernel,
    random_weights: Kernel,
    rms_norm: Kernel,
    #[cfg_attr(not(feature = "rocblas"), allow(dead_code))]
    head_norm: Kernel,
    #[cfg_attr(not(feature = "rocblas"), allow(dead_code))]
    head_norm_backward: Kernel,
    attention_softmax: Kernel,
    attention_softmax_backward: Kernel,
    clear_sums: Kernel,
    embedding: Kernel,
    embedding_sums: Kernel,
    #[cfg(feature = "rocblas")]
    join_heads: Kernel,
    #[cfg(feature = "rocblas")]
    split_heads: Kernel,
    #[cfg(feature = "rocblas")]
    clear_unused: Kernel,
    #[cfg(feature = "rocblas")]
    softmax_per_text: Kernel,
    store_sums: Kernel,
}

#[derive(Debug, PartialEq, Eq, Hash)]
struct ConvKey {
    pass: Pass,
    ty: u32,
    conv: Conv2d,
    x: Shape,
    w: Shape,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Pass {
    Forward,
    Data,
    Weights,
}

#[derive(Debug, Clone, Copy)]
struct Found {
    /// A value of MIOpen's enum for the pass.
    algorithm: u32,
    workspace: usize,
}

/// A checked convolution, described for MIOpen.
struct ConvSetup {
    ty: u32,
    conv: Conv2d,
    shapes: [Shape; 2],
    desc: Conv,
    x: Tensor,
    w: Tensor,
    y: Tensor,
    /// The shape of `y`.
    out: [usize; 4],
}

impl ConvSetup {
    fn new<T: Element>(conv: &Conv2d, x: Shape, w: Shape) -> Result<Self> {
        let [n, inputs, height, width] = rank4("conv2d x", x.dims())?;
        let [outputs, per_group, fh, fw] = rank4("conv2d w", w.dims())?;
        let g = conv.groups;
        if g == 0 || inputs % g != 0 || outputs % g != 0 || inputs / g != per_group {
            return invalid(format!(
                "conv2d: {inputs} inputs and {outputs} outputs in {g} groups do not match \
                 filters of shape {:?}",
                w.dims()
            ));
        }
        let Conv2d {
            stride,
            padding,
            dilation,
            ..
        } = *conv;
        let size =
            |i: usize, size, filter| window(size, filter, stride[i], padding[i], dilation[i]);
        let (Some(oh), Some(ow)) = (size(0, height, fh), size(1, width, fw)) else {
            return invalid(format!(
                "conv2d: {conv:?} does not work for input {:?} and filters {:?}",
                x.dims(),
                w.dims()
            ));
        };
        let out = [n, outputs, oh, ow];
        let desc = Conv::new()?;
        let [s, p, d] = [stride, padding, dilation].map(|p| p.map(|v| v as i32));
        let mode = mi::miopenConvolutionMode_t::miopenConvolution;
        // SAFETY: the descriptor is alive. `window` made sure the casts fit.
        unsafe {
            check(
                "miopenInitConvolutionDescriptor",
                mi::miopenInitConvolutionDescriptor(
                    desc.0, mode, p[0], p[1], s[0], s[1], d[0], d[1],
                ),
            )?;
            check(
                "miopenSetConvolutionGroupCount",
                mi::miopenSetConvolutionGroupCount(desc.0, g as i32),
            )?;
        }
        Ok(ConvSetup {
            ty: T::TYPE.0,
            conv: *conv,
            shapes: [x, w],
            desc,
            x: Tensor::new::<T>(x.dims())?,
            w: Tensor::new::<T>(w.dims())?,
            y: Tensor::new::<T>(&out)?,
            out,
        })
    }

    fn key(&self, pass: Pass) -> ConvKey {
        ConvKey {
            pass,
            ty: self.ty,
            conv: self.conv,
            x: self.shapes[0],
            w: self.shapes[1],
        }
    }
}

// SAFETY: a handle may move between threads, but not be used by two at once,
// so there is no `Sync` and every layer takes `&mut self`.
unsafe impl Send for Nn<'_> {}

/// `alpha` and `beta` of MIOpen's `y = alpha * layer(x) + beta * y`. It allows
/// no other values, and reads them without checking for null.
const ONE: f32 = 1.0;
const ZERO: f32 = 0.0;

fn scalar(x: &f32) -> *const c_void {
    (&raw const *x).cast()
}

impl<'s> Nn<'s> {
    pub fn new(stream: &'s Stream) -> Result<Self> {
        let mut raw = null_mut();
        // SAFETY: `raw` is a valid destination, and the stream belongs to the
        // current device and outlives the handle.
        stream.device().with_current(|| {
            check("miopenCreateWithStream", unsafe {
                mi::miopenCreateWithStream(&mut raw, stream.as_raw())
            })
        })?;
        Ok(Nn {
            raw,
            stream,
            convs: HashMap::new(),
            exact: HashMap::new(),
            workspace: None,
            kernels: HashMap::new(),
        })
    }

    pub fn stream(&self) -> &'s Stream {
        self.stream
    }

    /// The MIOpen handle, for use with [`sys`](crate::sys). Do not destroy it
    /// or change its stream.
    pub fn as_raw(&mut self) -> mi::miopenHandle_t {
        self.raw
    }

    /// Convolves images `x` with the filters `w`, then adds `bias` to each
    /// output channel. As usual for neural networks, filters are not flipped.
    ///
    /// | | Shape |
    /// |---|---|
    /// | `x` | `[batch, inputs, height, width]` |
    /// | `w` | `[outputs, inputs / groups, filter height, filter width]` |
    /// | `bias` | `[outputs]` |
    /// | `y` | `[batch, outputs, out height, out width]` |
    ///
    /// Each output size is
    /// `(size + 2 * padding - dilation * (filter - 1) - 1) / stride + 1`,
    /// rounded down.
    ///
    /// The first call for each combination of settings and shapes also searches
    /// for the fastest algorithm.
    pub fn conv2d<T: Element>(
        &mut self,
        conv: &Conv2d,
        x: TensorRef<'_, T>,
        w: TensorRef<'_, T>,
        bias: Option<TensorRef<'_, T>>,
        y: TensorMut<'_, T>,
    ) -> Result<()> {
        let c = ConvSetup::new::<T>(conv, x.shape, w.shape)?;
        let [n, outputs, oh, ow] = c.out;
        same("conv2d y", y.shape(), &c.out)?;
        if let Some(b) = &bias {
            same("conv2d bias", b.shape(), &[outputs])?;
            self.uses(&[b.memory])?;
        }
        self.uses(&[x.memory, w.memory, y.memory])?;

        let (tx, tw, ty, desc) = (c.x.0, c.w.0, c.y.0, c.desc.0);
        let (px, pw, py) = (x.ptr.cast(), w.ptr.cast(), y.ptr.cast());
        // SAFETY, for all MIOpen calls below: the tensors match their descriptors
        // and each other, are on this device, and `y` is borrowed mutably so it
        // overlaps no input. Dropping any buffer early is fine.
        let (algorithm, work, bytes) = self.algorithm(
            c.key(Pass::Forward),
            |h, bytes| unsafe {
                mi::miopenConvolutionForwardGetWorkSpaceSize(h, tw, tx, desc, ty, bytes)
            },
            |h, count, best, work, bytes| unsafe {
                mi::miopenFindConvolutionForwardAlgorithm(
                    h, tx, px, tw, pw, desc, ty, py, 1, count, best, work, bytes, false,
                )
            },
            |best| unsafe { best.fwd_algo.0 },
        )?;
        self.call("miopenConvolutionForward", |h| unsafe {
            mi::miopenConvolutionForward(
                h,
                scalar(&ONE),
                tx,
                px,
                tw,
                pw,
                desc,
                mi::miopenConvFwdAlgorithm_t(algorithm),
                scalar(&ZERO),
                ty,
                py,
                work,
                bytes,
            )
        })?;
        let Some(b) = bias else { return Ok(()) };
        let kernel = self.kernels::<T>()?.add_bias;
        let size = oh * ow;
        let count = n * outputs * size;
        // SAFETY: the arguments match the kernel in `nn.hip`, which stays within
        // `count` elements of `y` and `outputs` of `b`. Both were checked above.
        unsafe {
            self.stream.launch(
                &kernel,
                elementwise::<T>(count),
                (
                    y.ptr as u64,
                    b.ptr as u64,
                    count as u32,
                    outputs as u32,
                    size as u32,
                ),
            )
        }
    }

    /// The fastest algorithm for a convolution, with the workspace it needs.
    ///
    /// The first time this calls `size` for the workspace that `search` needs.
    /// The search may run some algorithms, and so write to the output.
    fn algorithm(
        &mut self,
        key: ConvKey,
        size: impl FnOnce(mi::miopenHandle_t, *mut usize) -> mi::miopenStatus_t,
        search: impl FnOnce(
            mi::miopenHandle_t,
            *mut i32,
            *mut mi::miopenConvAlgoPerf_t,
            *mut c_void,
            usize,
        ) -> mi::miopenStatus_t,
        pick: impl FnOnce(mi::miopenConvAlgoPerf_t__bindgen_ty_1) -> u32,
    ) -> Result<(u32, *mut c_void, usize)> {
        let found = match self.convs.get(&key) {
            Some(&found) => found,
            None => {
                let (mut bytes, mut count) = (0, 0);
                self.call("miopenConvolution*GetWorkSpaceSize", |h| {
                    size(h, &mut bytes)
                })?;
                let work = self.workspace(bytes)?;
                // SAFETY: plain data for which zeros are valid.
                let mut best: mi::miopenConvAlgoPerf_t = unsafe { std::mem::zeroed() };
                let name = "miopenFindConvolution*Algorithm";
                self.call(name, |h| search(h, &mut count, &mut best, work, bytes))?;
                if count < 1 {
                    return Err(Error::Miopen {
                        call: name,
                        code: mi::miopenStatus_t::miopenStatusNotImplemented,
                    });
                }
                let found = Found {
                    algorithm: pick(best.__bindgen_anon_1),
                    workspace: best.memory,
                };
                self.convs.insert(key, found);
                found
            }
        };
        let work = self.workspace(found.workspace)?;
        Ok((found.algorithm, work, found.workspace))
    }

    /// At least `bytes` of scratch memory, null for none.
    fn workspace(&mut self, bytes: usize) -> Result<*mut c_void> {
        if bytes == 0 {
            return Ok(null_mut());
        }
        if self.workspace.as_ref().is_none_or(|w| w.len() < bytes) {
            // Free the old one first. That waits for its users.
            self.workspace = None;
            // SAFETY: only used as scratch memory, never read by us.
            self.workspace = Some(unsafe { Buffer::uninit(self.stream.device(), bytes)? });
        }
        Ok(self
            .workspace
            .as_ref()
            .map_or(null_mut(), |w| w.raw().cast()))
    }

    /// Slides a window over images `x` of shape
    /// `[batch, channels, height, width]`, reducing each window to one element.
    ///
    /// Each output size is `(size + 2 * padding - window) / stride + 1`, rounded
    /// down.
    pub fn pool2d<T: FullElement>(
        &mut self,
        pool: &Pool2d,
        x: TensorRef<'_, T>,
        y: TensorMut<'_, T>,
    ) -> Result<()> {
        same("pool2d y", y.shape(), &pool.output(x.shape())?)?;
        self.uses(&[x.memory, y.memory])?;
        let mode = match pool.kind {
            Pooling::Max => mi::miopenPoolingMode_t::miopenPoolingMax,
            Pooling::Average => mi::miopenPoolingMode_t::miopenPoolingAverage,
            Pooling::AverageWithPadding => mi::miopenPoolingMode_t::miopenPoolingAverageInclusive,
        };
        let (dx, dy) = (Tensor::new::<T>(x.shape())?, Tensor::new::<T>(y.shape())?);
        let desc = PoolDesc::new()?;
        let [[wh, ww], [ph, pw], [sh, sw]] =
            [pool.window, pool.padding, pool.stride].map(|p| p.map(|v| v as i32));
        // SAFETY: the descriptor is alive. `window` made sure the casts fit.
        check("miopenSet2dPoolingDescriptor", unsafe {
            mi::miopenSet2dPoolingDescriptor(desc.0, mode, wh, ww, ph, pw, sh, sw)
        })?;
        self.call("miopenPoolingForward", |h| {
            // SAFETY: as in `conv2d`. Only training needs a workspace.
            unsafe {
                mi::miopenPoolingForward(
                    h,
                    desc.0,
                    scalar(&ONE),
                    dx.0,
                    x.ptr.cast(),
                    scalar(&ZERO),
                    dy.0,
                    y.ptr.cast(),
                    false,
                    null_mut(),
                    0,
                )
            }
        })
    }

    /// Applies a function to every element. `x` and `y` have the same shape.
    pub fn activation<T: Element>(
        &mut self,
        function: Activation,
        x: TensorRef<'_, T>,
        y: TensorMut<'_, T>,
    ) -> Result<()> {
        same("activation y", y.shape(), x.shape())?;
        function.check()?;
        self.uses(&[x.memory, y.memory])?;
        let kernel = self.kernels::<T>()?.activation;
        let count = x.shape.count();
        let (code, a, b) = function.code();
        // SAFETY: the arguments match the kernel in `nn.hip`, which stays within
        // `count` elements of both tensors.
        unsafe {
            self.stream.launch(
                &kernel,
                elementwise::<T>(count),
                (y.ptr as u64, x.ptr as u64, count as u32, code, a, b),
            )
        }
    }

    /// Compiles our kernels on first use.
    fn kernels<T: Element>(&mut self) -> Result<Kernels> {
        if let Some(kernels) = self.kernels.get(&T::TYPE.0) {
            return Ok(kernels.clone());
        }
        let ty = match T::TYPE {
            mi::miopenDataType_t::miopenFloat => "-DTYPE=0",
            mi::miopenDataType_t::miopenHalf => "-DTYPE=1",
            _ => "-DTYPE=2",
        };
        let per = format!("-DPER={}", per_thread::<T>());
        // Allows atomics that need memory which is not shared with the host or
        // another GPU. The only ones are in our workspace.
        let options = ["-O3", "-munsafe-fp-atomics", ty, &per];
        let (device, source) = (self.stream.device(), include_str!("nn.hip"));
        let module = match crate::cache_dir() {
            Some(dir) => Module::compile_cached(device, source, &options, dir)?,
            None => Module::compile(device, source, &options)?,
        };
        let kernels = Kernels {
            activation: module.kernel("activation")?,
            activation_backward: module.kernel("activation_backward")?,
            add_bias: module.kernel("add_bias")?,
            channel_grads: module.kernel("channel_grads")?,
            feature_grads: module.kernel("feature_grads")?,
            norm_backward: module.kernel("norm_backward")?,
            pool_backward: module.kernel("pool_backward")?,
            adam: module.kernel("adam")?,
            count_targets: module.kernel("count_targets")?,
            cross_entropy: module.kernel("cross_entropy")?,
            mean_loss: module.kernel("mean_loss")?,
            clip_factor: module.kernel("clip_factor")?,
            scale_grad: module.kernel("scale_grad")?,
            square_sums: module.kernel("square_sums")?,
            sgd: module.kernel("sgd")?,
            add: module.kernel("add")?,
            mul: module.kernel("mul")?,
            dropout: module.kernel("dropout")?,
            random_weights: module.kernel("random_weights")?,
            rms_norm: module.kernel("rms_norm")?,
            head_norm: module.kernel("head_norm")?,
            head_norm_backward: module.kernel("head_norm_backward")?,
            attention_softmax: module.kernel("attention_softmax")?,
            attention_softmax_backward: module.kernel("attention_softmax_backward")?,
            clear_sums: module.kernel("clear_sums")?,
            embedding: module.kernel("embedding")?,
            embedding_sums: module.kernel("embedding_sums")?,
            #[cfg(feature = "rocblas")]
            join_heads: module.kernel("join_heads")?,
            #[cfg(feature = "rocblas")]
            split_heads: module.kernel("split_heads")?,
            #[cfg(feature = "rocblas")]
            clear_unused: module.kernel("clear_unused")?,
            #[cfg(feature = "rocblas")]
            softmax_per_text: module.kernel("softmax_per_text")?,
            store_sums: module.kernel("store_sums")?,
        };
        self.kernels.insert(T::TYPE.0, kernels.clone());
        Ok(kernels)
    }

    /// Turns scores into probabilities that add up to 1 over dimension 1, such
    /// as the classes in `[batch, classes]`.
    ///
    /// To use the last dimension of `[batch, tokens, classes]` instead, pass the
    /// shape `[batch * tokens, classes]`.
    pub fn softmax<T: FullElement>(
        &mut self,
        x: TensorRef<'_, T>,
        y: TensorMut<'_, T>,
    ) -> Result<()> {
        let accurate = mi::miopenSoftmaxAlgorithm_t::MIOPEN_SOFTMAX_ACCURATE;
        self.any_softmax(x, y, accurate)
    }

    /// The natural logarithm of [`softmax`](Self::softmax), but more accurate.
    pub fn log_softmax<T: FullElement>(
        &mut self,
        x: TensorRef<'_, T>,
        y: TensorMut<'_, T>,
    ) -> Result<()> {
        self.any_softmax(x, y, mi::miopenSoftmaxAlgorithm_t::MIOPEN_SOFTMAX_LOG)
    }

    fn any_softmax<T: FullElement>(
        &mut self,
        x: TensorRef<'_, T>,
        y: TensorMut<'_, T>,
        algorithm: mi::miopenSoftmaxAlgorithm_t,
    ) -> Result<()> {
        if x.shape().len() < 2 {
            return invalid("softmax: x needs at least 2 dimensions".into());
        }
        same("softmax y", y.shape(), x.shape())?;
        self.uses(&[x.memory, y.memory])?;
        let d = Tensor::new::<T>(&x.shape.flat4())?;
        self.call("miopenSoftmaxForward_V2", |h| {
            // SAFETY: as in `conv2d`.
            unsafe {
                mi::miopenSoftmaxForward_V2(
                    h,
                    scalar(&ONE),
                    d.0,
                    x.ptr.cast(),
                    scalar(&ZERO),
                    d.0,
                    y.ptr.cast(),
                    algorithm,
                    mi::miopenSoftmaxMode_t::MIOPEN_SOFTMAX_MODE_CHANNEL,
                )
            }
        })
    }

    /// Normalizes each channel of images `[batch, channels, height, width]` with
    /// the mean and variance from training:
    /// `y = scale * (x - mean) / sqrt(variance + epsilon) + bias`.
    ///
    /// The parameters are `f32` for every element type.
    pub fn batch_norm<T: Element>(
        &mut self,
        norm: &BatchNorm<'_>,
        x: TensorRef<'_, T>,
        y: TensorMut<'_, T>,
    ) -> Result<()> {
        let [_, channels, ..] = rank4("batch_norm x", x.shape())?;
        same("batch_norm y", y.shape(), x.shape())?;
        positive("batch_norm", norm.epsilon)?;
        for p in [norm.scale, norm.bias, norm.mean, norm.variance] {
            same("batch_norm parameter", &[p.len()], &[channels])?;
            p.memory().use_on(self.stream)?;
        }
        self.uses(&[x.memory, y.memory])?;
        let d = Tensor::new::<T>(x.shape())?;
        let dp = Tensor::new::<f32>(&[1, channels, 1, 1])?;
        self.call("miopenBatchNormalizationForwardInference", |h| {
            // SAFETY: as in `conv2d`. The parameters are only read, although
            // MIOpen takes them as mutable.
            unsafe {
                mi::miopenBatchNormalizationForwardInference(
                    h,
                    mi::miopenBatchNormMode_t::miopenBNSpatial,
                    scalar(&ONE).cast_mut(),
                    scalar(&ZERO).cast_mut(),
                    d.0,
                    x.ptr.cast(),
                    d.0,
                    y.ptr.cast(),
                    dp.0,
                    norm.scale.raw().cast(),
                    norm.bias.raw().cast(),
                    norm.mean.raw().cast(),
                    norm.variance.raw().cast(),
                    norm.epsilon.into(),
                )
            }
        })
    }

    /// Normalizes over the last dimensions of `x`, as in transformers:
    /// `y = scale * (x - mean) / sqrt(variance + epsilon) + bias`.
    ///
    /// `scale` and `bias` have the shape of the dimensions to normalize over. For
    /// `x` of shape `[batch, tokens, features]` that is usually `[features]`.
    pub fn layer_norm<T: Element>(
        &mut self,
        scale: TensorRef<'_, T>,
        bias: TensorRef<'_, T>,
        epsilon: f32,
        x: TensorRef<'_, T>,
        y: TensorMut<'_, T>,
    ) -> Result<()> {
        let (dims, inner) = (x.shape(), scale.shape());
        let (rows, features) = layer_norm_sizes(inner, dims)?;
        same("layer_norm bias", bias.shape(), inner)?;
        same("layer_norm y", y.shape(), dims)?;
        positive("layer_norm", epsilon)?;
        self.uses(&[scale.memory, bias.memory, x.memory, y.memory])?;
        // Only the total sizes matter, and not every rank is supported.
        let d = Tensor::new::<T>(&[rows, 1, 1, features])?;
        let dp = Tensor::new::<T>(&[features])?;
        let ds = Tensor::new::<T>(&[rows, 1, 1, 1])?;
        self.call("miopenLayerNormForward", |h| {
            // SAFETY: as in `conv2d`. The mean and deviation are optional
            // outputs.
            unsafe {
                mi::miopenLayerNormForward(
                    h,
                    mi::miopenNormMode_t::MIOPEN_WEIGHT_BIAS,
                    d.0,
                    x.ptr.cast(),
                    dp.0,
                    scale.ptr.cast(),
                    dp.0,
                    bias.ptr.cast(),
                    epsilon,
                    3,
                    d.0,
                    y.ptr.cast(),
                    ds.0,
                    null_mut(),
                    ds.0,
                    null_mut(),
                )
            }
        })
    }

    /// Splits the channels of `[batch, channels, ...]` into `groups` and
    /// normalizes each group of each batch element:
    /// `y = scale * (x - mean) / sqrt(variance + epsilon) + bias`.
    ///
    /// `scale` and `bias` have the shape `[channels]`.
    ///
    /// MIOpen may not support few groups: in ROCm 7.1 fewer than 32 are an
    /// [`Error::Miopen`].
    pub fn group_norm<T: FullElement>(
        &mut self,
        groups: usize,
        scale: TensorRef<'_, T>,
        bias: TensorRef<'_, T>,
        epsilon: f32,
        x: TensorRef<'_, T>,
        y: TensorMut<'_, T>,
    ) -> Result<()> {
        let [n, channels, _] = group_norm_sizes(groups, x.shape())?;
        same("group_norm scale", scale.shape(), &[channels])?;
        same("group_norm bias", bias.shape(), &[channels])?;
        same("group_norm y", y.shape(), x.shape())?;
        positive("group_norm", epsilon)?;
        self.uses(&[scale.memory, bias.memory, x.memory, y.memory])?;
        let d = Tensor::new::<T>(&x.shape.flat4())?;
        let dp = Tensor::new::<T>(&[channels])?;
        let ds = Tensor::new::<T>(&[n, groups])?;
        self.call("miopenGroupNormForward", |h| {
            // SAFETY: as in `layer_norm`.
            unsafe {
                mi::miopenGroupNormForward(
                    h,
                    mi::miopenNormMode_t::MIOPEN_WEIGHT_BIAS,
                    d.0,
                    x.ptr.cast(),
                    dp.0,
                    scale.ptr.cast(),
                    dp.0,
                    bias.ptr.cast(),
                    groups as u64,
                    epsilon,
                    d.0,
                    y.ptr.cast(),
                    ds.0,
                    null_mut(),
                    ds.0,
                    null_mut(),
                )
            }
        })
    }

    fn uses(&self, all: &[&Memory]) -> Result<()> {
        all.iter().try_for_each(|m| m.use_on(self.stream))
    }

    fn call(
        &mut self,
        name: &'static str,
        f: impl FnOnce(mi::miopenHandle_t) -> mi::miopenStatus_t,
    ) -> Result<()> {
        self.stream
            .device()
            .with_current(|| check(name, f(self.raw)))
    }
}

impl Drop for Nn<'_> {
    fn drop(&mut self) {
        // The handle owns kernels that may still be running.
        let _ = self.stream.synchronize();
        let _ = self.call("miopenDestroy", |h| {
            // SAFETY: created by miopenCreateWithStream and destroyed once.
            unsafe { mi::miopenDestroy(h) }
        });
    }
}

/// Number of window positions, or `None` if there are none, a setting is zero,
/// or a value is too large for MIOpen's 32-bit integers.
fn window(
    size: usize,
    window: usize,
    stride: usize,
    padding: usize,
    dilation: usize,
) -> Option<usize> {
    let max = 1 << 24;
    if stride == 0 || dilation == 0 || window == 0 {
        return None;
    }
    if [size, window, stride, padding, dilation]
        .iter()
        .any(|&v| v > max)
    {
        return None;
    }
    let reach = dilation as u64 * (window as u64 - 1) + 1;
    let free = (size as u64 + 2 * padding as u64).checked_sub(reach)?;
    Some(free as usize / stride + 1)
}

/// Elements per thread in `nn.hip`. Two 16-bit ones fit in a register, which is
/// faster than one. More than fills a register is slower.
const fn per_thread<T>() -> usize {
    if size_of::<T>() == 2 { 2 } else { 1 }
}

/// A grid for `count` elements. `Shape` made sure that they fit.
fn elementwise<T>(count: usize) -> Grid {
    Grid::covering(count.div_ceil(per_thread::<T>()) as u32, 256)
}

fn invalid<R>(reason: String) -> Result<R> {
    Err(Error::InvalidLayer(reason))
}

fn rank4(what: &str, shape: &[usize]) -> Result<[usize; 4]> {
    shape
        .try_into()
        .or_else(|_| invalid(format!("{what} must have 4 dimensions, not {shape:?}")))
}

fn same(what: &str, got: &[usize], expected: &[usize]) -> Result<()> {
    if got == expected {
        return Ok(());
    }
    invalid(format!("{what} has shape {got:?}, expected {expected:?}"))
}

/// The number of rows to normalize and their length.
fn layer_norm_sizes(inner: &[usize], x: &[usize]) -> Result<(usize, usize)> {
    if inner.len() >= x.len() || !x.ends_with(inner) {
        return invalid(format!(
            "layer_norm: scale {inner:?} does not match the last dimensions of x {x:?}"
        ));
    }
    let features = inner.iter().product();
    Ok((x.iter().product::<usize>() / features, features))
}

/// The batch size, channels and elements per channel.
fn group_norm_sizes(groups: usize, x: &[usize]) -> Result<[usize; 3]> {
    let &[n, channels, _, ..] = x else {
        return invalid("group_norm: x needs at least 3 dimensions".into());
    };
    if groups == 0 || channels % groups != 0 {
        return invalid(format!(
            "group_norm: {channels} channels in {groups} groups"
        ));
    }
    Ok([n, channels, x[2..].iter().product()])
}

fn positive(what: &str, epsilon: f32) -> Result<()> {
    if epsilon > 0.0 && epsilon.is_finite() {
        return Ok(());
    }
    invalid(format!("{what}: epsilon must be positive, not {epsilon}"))
}

macro_rules! descriptor {
    ($name:ident, $raw:ident, $create:ident, $destroy:ident) => {
        struct $name(mi::$raw);
        impl $name {
            fn new() -> Result<Self> {
                let mut raw = null_mut();
                // SAFETY: `raw` is a valid destination.
                check(stringify!($create), unsafe { mi::$create(&mut raw) })?;
                Ok($name(raw))
            }
        }
        impl Drop for $name {
            fn drop(&mut self) {
                // SAFETY: created above, destroyed once. MIOpen copies what it
                // needs from descriptors during each call.
                unsafe { mi::$destroy(self.0) };
            }
        }
    };
}
descriptor!(
    Conv,
    miopenConvolutionDescriptor_t,
    miopenCreateConvolutionDescriptor,
    miopenDestroyConvolutionDescriptor
);
descriptor!(
    PoolDesc,
    miopenPoolingDescriptor_t,
    miopenCreatePoolingDescriptor,
    miopenDestroyPoolingDescriptor
);
descriptor!(
    TensorDesc,
    miopenTensorDescriptor_t,
    miopenCreateTensorDescriptor,
    miopenDestroyTensorDescriptor
);

struct Tensor(mi::miopenTensorDescriptor_t, #[allow(dead_code)] TensorDesc);

impl Tensor {
    /// Describes a packed row-major tensor.
    fn new<T: Element>(dims: &[usize]) -> Result<Self> {
        let desc = TensorDesc::new()?;
        let mut strides = [1; 5];
        for i in (0..dims.len() - 1).rev() {
            strides[i] = strides[i + 1] * dims[i + 1];
        }
        // SAFETY: both arrays have `dims.len()` entries and are copied.
        check("miopenSetTensorDescriptorV2", unsafe {
            mi::miopenSetTensorDescriptorV2(
                desc.0,
                T::TYPE,
                dims.len() as i32,
                dims.as_ptr(),
                strides.as_ptr(),
            )
        })?;
        Ok(Tensor(desc.0, desc))
    }
}
