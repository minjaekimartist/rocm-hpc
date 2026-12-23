//! Neural network layers through MIOpen.
//!
//! These are the forward passes, for inference. Tensors are packed and in
//! row-major order, so images are `[batch, channels, height, width]`. They hold
//! `f32` or the half-precision types [`f16`](struct@f16) and [`bf16`].

use crate::{
    Buffer, Stream,
    buffer::Memory,
    error::{Error, Result, check_miopen as check},
    sys::miopen as mi,
};
use bytemuck::Pod;
pub use half::{bf16, f16};
use sealed::Sealed;
use std::{collections::HashMap, ffi::c_void, marker::PhantomData, ptr::null_mut};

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

mod sealed {
    use super::{bf16, f16, mi::miopenDataType_t};
    pub trait Sealed {
        const TYPE: miopenDataType_t;
    }
    impl Sealed for f32 {
        const TYPE: miopenDataType_t = miopenDataType_t::miopenFloat;
    }
    impl Sealed for f16 {
        const TYPE: miopenDataType_t = miopenDataType_t::miopenHalf;
    }
    impl Sealed for bf16 {
        const TYPE: miopenDataType_t = miopenDataType_t::miopenBFloat16;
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
    /// `min(max(0, x), max)`. With a `max` of 6 this is ReLU6.
    ClippedRelu {
        max: f32,
    },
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
/// which can take seconds. MIOpen keeps compiled kernels on disk for the next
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
    /// Shared by all convolutions, as the stream runs them one by one.
    workspace: Option<Buffer<u8>>,
}

#[derive(Debug, PartialEq, Eq, Hash)]
struct ConvKey {
    ty: u32,
    conv: Conv2d,
    x: Shape,
    w: Shape,
}

#[derive(Debug, Clone, Copy)]
struct Found {
    algorithm: mi::miopenConvFwdAlgorithm_t,
    workspace: usize,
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
            workspace: None,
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
    ///
    /// MIOpen cannot add a bias to [`bf16`] tensors, so that is an error.
    pub fn conv2d<T: Element>(
        &mut self,
        conv: &Conv2d,
        x: TensorRef<'_, T>,
        w: TensorRef<'_, T>,
        bias: Option<TensorRef<'_, T>>,
        y: TensorMut<'_, T>,
    ) -> Result<()> {
        let [n, inputs, h, wd] = rank4("conv2d x", x.shape())?;
        let [outputs, per_group, fh, fw] = rank4("conv2d w", w.shape())?;
        let g = conv.groups;
        if g == 0 || inputs % g != 0 || outputs % g != 0 || inputs / g != per_group {
            return invalid(format!(
                "conv2d: {inputs} inputs and {outputs} outputs in {g} groups do not match \
                 filters of shape {:?}",
                w.shape()
            ));
        }
        let size = |i: usize, size, filter| {
            window(
                size,
                filter,
                conv.stride[i],
                conv.padding[i],
                conv.dilation[i],
            )
        };
        let (Some(oh), Some(ow)) = (size(0, h, fh), size(1, wd, fw)) else {
            return invalid(format!(
                "conv2d: {conv:?} does not work for input {:?} and filters {:?}",
                x.shape(),
                w.shape()
            ));
        };
        same("conv2d y", y.shape(), &[n, outputs, oh, ow])?;
        if let Some(b) = &bias {
            same("conv2d bias", b.shape(), &[outputs])?;
            if T::TYPE == bf16::TYPE {
                return invalid("conv2d: MIOpen does not support a bias for bf16".into());
            }
            b.memory.use_on(self.stream)?;
        }
        self.uses(&[x.memory, w.memory, y.memory])?;

        let (dx, dw, dy) = (
            Tensor::new::<T>(x.shape())?,
            Tensor::new::<T>(w.shape())?,
            Tensor::new::<T>(y.shape())?,
        );
        let desc = Conv::new()?;
        let [[sh, sw], [ph, pw], [dh, dw_]] =
            [conv.stride, conv.padding, conv.dilation].map(|p| p.map(|v| v as i32));
        // SAFETY: the descriptor is alive. `window` made sure the casts fit.
        unsafe {
            check(
                "miopenInitConvolutionDescriptor",
                mi::miopenInitConvolutionDescriptor(
                    desc.0,
                    mi::miopenConvolutionMode_t::miopenConvolution,
                    ph,
                    pw,
                    sh,
                    sw,
                    dh,
                    dw_,
                ),
            )?;
            check(
                "miopenSetConvolutionGroupCount",
                mi::miopenSetConvolutionGroupCount(desc.0, g as i32),
            )?;
        }

        let key = ConvKey {
            ty: T::TYPE.0,
            conv: *conv,
            x: x.shape,
            w: w.shape,
        };
        let found = match self.convs.get(&key) {
            Some(&found) => found,
            None => {
                let found = self.find(&desc, (&dx, x.ptr), (&dw, w.ptr), (&dy, y.ptr))?;
                self.convs.insert(key, found);
                found
            }
        };
        let workspace = self.workspace(found.workspace)?;
        self.call("miopenConvolutionForward", |h| {
            // SAFETY: the tensors match their descriptors and each other, are on
            // this device, and `y` is borrowed mutably so it overlaps no input.
            // Dropping any buffer early is fine.
            unsafe {
                mi::miopenConvolutionForward(
                    h,
                    scalar(&ONE),
                    dx.0,
                    x.ptr.cast(),
                    dw.0,
                    w.ptr.cast(),
                    desc.0,
                    found.algorithm,
                    scalar(&ZERO),
                    dy.0,
                    y.ptr.cast(),
                    workspace,
                    found.workspace,
                )
            }
        })?;
        let Some(b) = bias else { return Ok(()) };
        let db = Tensor::new::<T>(&[1, outputs, 1, 1])?;
        self.call("miopenConvolutionForwardBias", |h| {
            // SAFETY: as above, with one bias per output channel.
            unsafe {
                mi::miopenConvolutionForwardBias(
                    h,
                    scalar(&ONE),
                    db.0,
                    b.ptr.cast(),
                    scalar(&ZERO),
                    dy.0,
                    y.ptr.cast(),
                )
            }
        })
    }

    /// Finds the fastest algorithm, which may run some of them and write to `y`.
    fn find<T>(
        &mut self,
        desc: &Conv,
        (dx, x): (&Tensor, *const T),
        (dw, w): (&Tensor, *const T),
        (dy, y): (&Tensor, *mut T),
    ) -> Result<Found> {
        let mut bytes = 0;
        self.call("miopenConvolutionForwardGetWorkSpaceSize", |h| {
            // SAFETY: the descriptors are complete and `bytes` is valid.
            unsafe {
                mi::miopenConvolutionForwardGetWorkSpaceSize(
                    h, dw.0, dx.0, desc.0, dy.0, &mut bytes,
                )
            }
        })?;
        let workspace = self.workspace(bytes)?;
        let mut count = 0;
        // SAFETY: plain data for which zeros are valid.
        let mut best: mi::miopenConvAlgoPerf_t = unsafe { std::mem::zeroed() };
        self.call("miopenFindConvolutionForwardAlgorithm", |h| {
            // SAFETY: as for the convolution itself, and there is room for the
            // one result we ask for.
            unsafe {
                mi::miopenFindConvolutionForwardAlgorithm(
                    h,
                    dx.0,
                    x.cast(),
                    dw.0,
                    w.cast(),
                    desc.0,
                    dy.0,
                    y.cast(),
                    1,
                    &mut count,
                    &mut best,
                    workspace,
                    bytes,
                    false,
                )
            }
        })?;
        if count < 1 {
            return Err(Error::Miopen {
                call: "miopenFindConvolutionForwardAlgorithm",
                code: mi::miopenStatus_t::miopenStatusNotImplemented,
            });
        }
        Ok(Found {
            // SAFETY: the field that a forward search fills in.
            algorithm: unsafe { best.__bindgen_anon_1.fwd_algo },
            workspace: best.memory,
        })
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
        let [n, c, h, w] = rank4("pool2d x", x.shape())?;
        let size = |i: usize, size| {
            // Otherwise a window could lie entirely in the padding.
            (pool.padding[i] < pool.window[i])
                .then(|| window(size, pool.window[i], pool.stride[i], pool.padding[i], 1))?
        };
        let (Some(oh), Some(ow)) = (size(0, h), size(1, w)) else {
            return invalid(format!(
                "pool2d: {pool:?} does not work for {:?}",
                x.shape()
            ));
        };
        same("pool2d y", y.shape(), &[n, c, oh, ow])?;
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
    pub fn activation<T: FullElement>(
        &mut self,
        function: Activation,
        x: TensorRef<'_, T>,
        y: TensorMut<'_, T>,
    ) -> Result<()> {
        use mi::miopenActivationMode_t as M;
        same("activation y", y.shape(), x.shape())?;
        self.uses(&[x.memory, y.memory])?;
        let (mode, a, b) = match function {
            Activation::Relu => (M::miopenActivationRELU, 0.0, 0.0),
            Activation::LeakyRelu { slope } => (M::miopenActivationLEAKYRELU, slope, 0.0),
            Activation::Elu { alpha } => (M::miopenActivationELU, alpha, 0.0),
            Activation::Sigmoid => (M::miopenActivationLOGISTIC, 0.0, 0.0),
            Activation::Tanh => (M::miopenActivationTANH, 1.0, 1.0),
            Activation::Softplus => (M::miopenActivationSOFTRELU, 0.0, 0.0),
            Activation::Abs => (M::miopenActivationABS, 0.0, 0.0),
            Activation::ClippedRelu { max } => (M::miopenActivationCLIPPEDRELU, max, 0.0),
        };
        let d = Tensor::new::<T>(&x.shape.flat4())?;
        let desc = ActivDesc::new()?;
        // SAFETY: the descriptor is alive.
        check("miopenSetActivationDescriptor", unsafe {
            mi::miopenSetActivationDescriptor(desc.0, mode, a.into(), b, 0.0)
        })?;
        self.call("miopenActivationForward", |h| {
            // SAFETY: as in `conv2d`.
            unsafe {
                mi::miopenActivationForward(
                    h,
                    desc.0,
                    scalar(&ONE),
                    d.0,
                    x.ptr.cast(),
                    scalar(&ZERO),
                    d.0,
                    y.ptr.cast(),
                )
            }
        })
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
        if inner.len() >= dims.len() || !dims.ends_with(inner) {
            return invalid(format!(
                "layer_norm: scale {inner:?} does not match the last dimensions of x {dims:?}"
            ));
        }
        same("layer_norm bias", bias.shape(), inner)?;
        same("layer_norm y", y.shape(), dims)?;
        positive("layer_norm", epsilon)?;
        self.uses(&[scale.memory, bias.memory, x.memory, y.memory])?;
        // Only the total sizes matter, and not every rank is supported.
        let features: usize = inner.iter().product();
        let rows = dims.iter().product::<usize>() / features;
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
        let &[n, channels, _, ..] = x.shape() else {
            return invalid("group_norm: x needs at least 3 dimensions".into());
        };
        if groups == 0 || channels % groups != 0 {
            return invalid(format!(
                "group_norm: {channels} channels in {groups} groups"
            ));
        }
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
    ActivDesc,
    miopenActivationDescriptor_t,
    miopenCreateActivationDescriptor,
    miopenDestroyActivationDescriptor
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
