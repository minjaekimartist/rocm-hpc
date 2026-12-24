//! Backward passes, for training.

use super::*;

/// Where [`Nn::conv2d_backward`] writes its gradients. Leave out what you do not
/// need, such as `x` for the first layer.
#[derive(Debug)]
pub struct ConvGrads<'a, T> {
    /// Same shape as `x`.
    pub x: Option<TensorMut<'a, T>>,
    /// Same shape as `w`.
    pub w: Option<TensorMut<'a, T>>,
    /// `[outputs]`
    pub bias: Option<TensorMut<'a, T>>,
}

impl<T> Default for ConvGrads<'_, T> {
    fn default() -> Self {
        ConvGrads {
            x: None,
            w: None,
            bias: None,
        }
    }
}

/// Where the backward passes of the normalizations write their gradients. `P` is
/// the type of the parameters.
#[derive(Debug)]
pub struct NormGrads<'a, T, P = T> {
    /// Same shape as `x`.
    pub x: TensorMut<'a, T>,
    /// Same shape as `scale`.
    pub scale: TensorMut<'a, P>,
    /// Same shape as `scale`.
    pub bias: TensorMut<'a, P>,
}

/// Parameters for [`Nn::batch_norm_train`], one value per channel.
#[derive(Debug)]
pub struct BatchNormTrain<'a> {
    pub scale: &'a Buffer<f32>,
    pub bias: &'a Buffer<f32>,
    /// Running mean, updated for later use in [`Nn::batch_norm`].
    pub mean: &'a mut Buffer<f32>,
    /// Running variance, updated likewise.
    pub variance: &'a mut Buffer<f32>,
    /// Added to the variance. Must be positive.
    pub epsilon: f32,
    /// How much this batch counts in the running values, from 0 to 1. PyTorch's
    /// default is 0.1.
    pub momentum: f32,
}

/// # Backward passes
///
/// Each takes `dy`, the gradient of the loss with respect to the layer's output,
/// and the input `x` of the forward pass, and writes the gradients with respect
/// to the inputs and parameters. They replace what was there before, so to
/// accumulate gradients, add them up yourself.
impl Nn<'_> {
    /// Gradients of [`conv2d`](Self::conv2d). The bias itself is not needed.
    pub fn conv2d_backward<T: Element>(
        &mut self,
        conv: &Conv2d,
        dy: TensorRef<'_, T>,
        x: TensorRef<'_, T>,
        w: TensorRef<'_, T>,
        grads: ConvGrads<'_, T>,
    ) -> Result<()> {
        let c = ConvSetup::new::<T>(conv, x.shape, w.shape)?;
        same("conv2d_backward dy", dy.shape(), &c.out)?;
        self.uses(&[dy.memory, x.memory, w.memory])?;
        if let Some(dx) = &grads.x {
            same("conv2d_backward x gradient", dx.shape(), x.shape())?;
            self.uses(&[dx.memory])?;
        }
        if let Some(dw) = &grads.w {
            same("conv2d_backward w gradient", dw.shape(), w.shape())?;
            self.uses(&[dw.memory])?;
        }
        let [n, outputs, oh, ow] = c.out;
        if let Some(db) = &grads.bias {
            same("conv2d_backward bias gradient", db.shape(), &[outputs])?;
            self.uses(&[db.memory])?;
        }

        let (tx, tw, ty, desc) = (c.x.0, c.w.0, c.y.0, c.desc.0);
        let (px, pw, py) = (x.ptr.cast(), w.ptr.cast(), dy.ptr.cast());
        // SAFETY, for all MIOpen calls below: as in `conv2d`.
        if let Some(dx) = grads.x {
            let out = dx.ptr.cast();
            let (algorithm, work, bytes) = self.algorithm(
                c.key(Pass::Data),
                |h, bytes| unsafe {
                    mi::miopenConvolutionBackwardDataGetWorkSpaceSize(h, ty, tw, desc, tx, bytes)
                },
                |h, count, best, work, bytes| unsafe {
                    mi::miopenFindConvolutionBackwardDataAlgorithm(
                        h, ty, py, tw, pw, desc, tx, out, 1, count, best, work, bytes, false,
                    )
                },
                |best| unsafe { best.bwd_data_algo.0 },
            )?;
            self.call("miopenConvolutionBackwardData", |h| unsafe {
                mi::miopenConvolutionBackwardData(
                    h,
                    scalar(&ONE),
                    ty,
                    py,
                    tw,
                    pw,
                    desc,
                    mi::miopenConvBwdDataAlgorithm_t(algorithm),
                    scalar(&ZERO),
                    tx,
                    out,
                    work,
                    bytes,
                )
            })?;
        }
        if let Some(dw) = grads.w {
            let out = dw.ptr.cast();
            let exact = if T::TYPE == mi::miopenDataType_t::miopenBFloat16 {
                self.exact_weights_solution(&c)?
            } else {
                None
            };
            if let Some((id, bytes)) = exact {
                let work = self.workspace(bytes)?;
                self.call("miopenConvolutionBackwardWeightsImmediate", |h| unsafe {
                    mi::miopenConvolutionBackwardWeightsImmediate(
                        h, ty, py, tx, px, desc, tw, out, work, bytes, id,
                    )
                })?;
            } else {
                let (algorithm, work, bytes) = self.algorithm(
                    c.key(Pass::Weights),
                    |h, bytes| unsafe {
                        mi::miopenConvolutionBackwardWeightsGetWorkSpaceSize(
                            h, ty, tx, desc, tw, bytes,
                        )
                    },
                    |h, count, best, work, bytes| unsafe {
                        mi::miopenFindConvolutionBackwardWeightsAlgorithm(
                            h, ty, py, tx, px, desc, tw, out, 1, count, best, work, bytes, false,
                        )
                    },
                    |best| unsafe { best.bwd_weights_algo.0 },
                )?;
                self.call("miopenConvolutionBackwardWeights", |h| unsafe {
                    mi::miopenConvolutionBackwardWeights(
                        h,
                        scalar(&ONE),
                        ty,
                        py,
                        tx,
                        px,
                        desc,
                        mi::miopenConvBwdWeightsAlgorithm_t(algorithm),
                        scalar(&ZERO),
                        tw,
                        out,
                        work,
                        bytes,
                    )
                })?;
            }
        }
        if let Some(db) = grads.bias {
            self.channel_grads(None, &db, dy.ptr, n, outputs, oh * ow)?;
        }
        Ok(())
    }

    /// The fastest way to compute weight gradients without Winograd, if there is
    /// one.
    ///
    /// MIOpen prefers Winograd for many bf16 convolutions, but in ROCm 7.1 that
    /// gives weight gradients an error of 3 to 6%. A regular search returns only
    /// the fastest algorithm, or takes seconds per shape on every start. This
    /// goes by MIOpen's estimates instead.
    fn exact_weights_solution(&mut self, c: &ConvSetup) -> Result<Option<(u64, usize)>> {
        let key = c.key(Pass::Weights);
        if let Some(&known) = self.exact.get(&key) {
            return Ok(known);
        }
        // SAFETY: plain data for which zeros are valid.
        let mut all: [mi::miopenConvSolution_t; 64] = unsafe { std::mem::zeroed() };
        let mut count = 0;
        self.call("miopenConvolutionBackwardWeightsGetSolution", |h| {
            // SAFETY: the descriptors are complete, and `all` has the given size.
            unsafe {
                mi::miopenConvolutionBackwardWeightsGetSolution(
                    h,
                    c.y.0,
                    c.x.0,
                    c.desc.0,
                    c.w.0,
                    all.len(),
                    &mut count,
                    all.as_mut_ptr(),
                )
            }
        })?;
        let winograd = mi::miopenConvAlgorithm_t::miopenConvolutionAlgoWinograd;
        let found = all[..count.min(all.len())]
            .iter()
            .find(|s| s.algorithm != winograd)
            .map(|s| (s.solution_id, s.workspace_size));
        self.exact.insert(key, found);
        Ok(found)
    }

    /// Gradient of [`activation`](Self::activation). All shapes are the same.
    ///
    /// At a kink it matches PyTorch, so the slope of ReLU at 0 is 0.
    pub fn activation_backward<T: Element>(
        &mut self,
        function: Activation,
        dy: TensorRef<'_, T>,
        x: TensorRef<'_, T>,
        dx: TensorMut<'_, T>,
    ) -> Result<()> {
        function.check()?;
        same("activation_backward dy", dy.shape(), x.shape())?;
        same("activation_backward dx", dx.shape(), x.shape())?;
        self.uses(&[dy.memory, x.memory, dx.memory])?;
        let kernel = self.kernels::<T>()?.activation_backward;
        let count = x.shape.count();
        let (code, a, b) = function.code();
        // SAFETY: the arguments match the kernel in `nn.hip`, which stays within
        // `count` elements of each tensor.
        unsafe {
            self.stream.launch(
                &kernel,
                elementwise::<T>(count),
                (
                    dx.ptr as u64,
                    dy.ptr as u64,
                    x.ptr as u64,
                    count as u32,
                    code,
                    a,
                    b,
                ),
            )
        }
    }

    /// Gradient of [`pool2d`](Self::pool2d). `dx` has the shape of `x`.
    ///
    /// If a window has several equal maxima, the first gets the gradient. Max
    /// pooling finds the maxima again, which is slow for large windows that
    /// overlap a lot.
    pub fn pool2d_backward<T: Element>(
        &mut self,
        pool: &Pool2d,
        dy: TensorRef<'_, T>,
        x: TensorRef<'_, T>,
        dx: TensorMut<'_, T>,
    ) -> Result<()> {
        let out = pool.output(x.shape())?;
        same("pool2d_backward dy", dy.shape(), &out)?;
        same("pool2d_backward dx", dx.shape(), x.shape())?;
        self.uses(&[dy.memory, x.memory, dx.memory])?;
        let [_, _, h, w] = rank4("pool2d_backward x", x.shape())?;
        let kind = match pool.kind {
            Pooling::Max => 0,
            Pooling::Average => 1,
            Pooling::AverageWithPadding => 2,
        };
        let kernel = self.kernels::<T>()?.pool_backward;
        let count = x.shape.count() as u32;
        // Lossless: `Pool2d::output` made sure of it.
        let i = |v: usize| v as i32;
        // SAFETY: the arguments match the kernel in `nn.hip`. It writes `count`
        // elements, and clips windows to the images.
        unsafe {
            self.stream.launch(
                &kernel,
                Grid::covering(count, 256),
                (
                    dx.ptr as u64,
                    dy.ptr as u64,
                    x.ptr as u64,
                    count,
                    kind,
                    i(h),
                    i(w),
                    i(out[2]),
                    i(out[3]),
                    i(pool.window[0]),
                    i(pool.window[1]),
                    i(pool.stride[0]),
                    i(pool.stride[1]),
                    i(pool.padding[0]),
                    i(pool.padding[1]),
                ),
            )
        }
    }

    /// Gradient of [`softmax`](Self::softmax). Unlike the others it takes the
    /// output `y` of the forward pass, not its input.
    ///
    /// To train a classifier, [`log_softmax`](Self::log_softmax) is more
    /// accurate.
    pub fn softmax_backward<T: FullElement>(
        &mut self,
        dy: TensorRef<'_, T>,
        y: TensorRef<'_, T>,
        dx: TensorMut<'_, T>,
    ) -> Result<()> {
        let accurate = mi::miopenSoftmaxAlgorithm_t::MIOPEN_SOFTMAX_ACCURATE;
        self.any_softmax_backward(dy, y, dx, accurate)
    }

    /// Gradient of [`log_softmax`](Self::log_softmax), from its output `y`.
    ///
    /// For the usual cross-entropy loss, averaged over a batch, `dy` is
    /// `-1 / batch` at the correct class of each element and 0 elsewhere.
    pub fn log_softmax_backward<T: FullElement>(
        &mut self,
        dy: TensorRef<'_, T>,
        y: TensorRef<'_, T>,
        dx: TensorMut<'_, T>,
    ) -> Result<()> {
        let log = mi::miopenSoftmaxAlgorithm_t::MIOPEN_SOFTMAX_LOG;
        self.any_softmax_backward(dy, y, dx, log)
    }

    fn any_softmax_backward<T: FullElement>(
        &mut self,
        dy: TensorRef<'_, T>,
        y: TensorRef<'_, T>,
        dx: TensorMut<'_, T>,
        algorithm: mi::miopenSoftmaxAlgorithm_t,
    ) -> Result<()> {
        if y.shape().len() < 2 {
            return invalid("softmax_backward: y needs at least 2 dimensions".into());
        }
        same("softmax_backward dy", dy.shape(), y.shape())?;
        same("softmax_backward dx", dx.shape(), y.shape())?;
        self.uses(&[dy.memory, y.memory, dx.memory])?;
        let d = Tensor::new::<T>(&y.shape.flat4())?;
        self.call("miopenSoftmaxBackward_V2", |h| {
            // SAFETY: as in `conv2d`.
            unsafe {
                mi::miopenSoftmaxBackward_V2(
                    h,
                    scalar(&ONE),
                    d.0,
                    y.ptr.cast(),
                    d.0,
                    dy.ptr.cast(),
                    scalar(&ZERO),
                    d.0,
                    dx.ptr.cast(),
                    algorithm,
                    mi::miopenSoftmaxMode_t::MIOPEN_SOFTMAX_MODE_CHANNEL,
                )
            }
        })
    }

    /// [`batch_norm`](Self::batch_norm) for training: normalizes with the mean
    /// and variance of this batch, and updates the running ones.
    ///
    /// As in PyTorch, the running variance is the unbiased one. So each channel
    /// needs at least two elements.
    pub fn batch_norm_train<T: Element>(
        &mut self,
        norm: BatchNormTrain<'_>,
        x: TensorRef<'_, T>,
        y: TensorMut<'_, T>,
    ) -> Result<()> {
        let channels = batch_norm_channels(x.shape())?;
        same("batch_norm_train y", y.shape(), x.shape())?;
        positive("batch_norm_train", norm.epsilon)?;
        if !(0.0..=1.0).contains(&norm.momentum) {
            return invalid(format!(
                "batch_norm_train: momentum must be from 0 to 1, not {}",
                norm.momentum
            ));
        }
        for p in [norm.scale, norm.bias, &*norm.mean, &*norm.variance] {
            same("batch_norm_train parameter", &[p.len()], &[channels])?;
            p.memory().use_on(self.stream)?;
        }
        self.uses(&[x.memory, y.memory])?;
        let d = Tensor::new::<T>(x.shape())?;
        let dp = Tensor::new::<f32>(&[1, channels, 1, 1])?;
        self.call("miopenBatchNormalizationForwardTraining", |h| {
            // SAFETY: as in `batch_norm`. The last two outputs are optional.
            unsafe {
                mi::miopenBatchNormalizationForwardTraining(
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
                    norm.momentum.into(),
                    norm.mean.raw().cast(),
                    norm.variance.raw().cast(),
                    norm.epsilon.into(),
                    null_mut(),
                    null_mut(),
                )
            }
        })
    }

    /// Gradients of [`batch_norm_train`](Self::batch_norm_train), not of
    /// [`batch_norm`](Self::batch_norm). Use the same `epsilon`.
    pub fn batch_norm_backward<T: Element>(
        &mut self,
        scale: &Buffer<f32>,
        epsilon: f32,
        dy: TensorRef<'_, T>,
        x: TensorRef<'_, T>,
        grads: NormGrads<'_, T, f32>,
    ) -> Result<()> {
        let channels = batch_norm_channels(x.shape())?;
        same("batch_norm_backward dy", dy.shape(), x.shape())?;
        same("batch_norm_backward scale", &[scale.len()], &[channels])?;
        grads.check("batch_norm_backward", x.shape(), &[channels])?;
        positive("batch_norm_backward", epsilon)?;
        self.uses(&[scale.memory(), dy.memory, x.memory])?;
        self.uses(&grads.memory())?;
        let d = Tensor::new::<T>(x.shape())?;
        let dp = Tensor::new::<f32>(&[1, channels, 1, 1])?;
        self.call("miopenBatchNormalizationBackward", |h| {
            // SAFETY: as in `batch_norm`. Without a saved mean and variance,
            // MIOpen computes them again.
            unsafe {
                mi::miopenBatchNormalizationBackward(
                    h,
                    mi::miopenBatchNormMode_t::miopenBNSpatial,
                    scalar(&ONE),
                    scalar(&ZERO),
                    scalar(&ONE),
                    scalar(&ZERO),
                    d.0,
                    x.ptr.cast(),
                    d.0,
                    dy.ptr.cast(),
                    d.0,
                    grads.x.ptr.cast(),
                    dp.0,
                    scale.raw().cast(),
                    grads.scale.ptr.cast(),
                    grads.bias.ptr.cast(),
                    epsilon.into(),
                    null_mut(),
                    null_mut(),
                )
            }
        })
    }

    /// Gradients of [`layer_norm`](Self::layer_norm). Use the same `epsilon`.
    pub fn layer_norm_backward<T: Element>(
        &mut self,
        scale: TensorRef<'_, T>,
        epsilon: f32,
        dy: TensorRef<'_, T>,
        x: TensorRef<'_, T>,
        grads: NormGrads<'_, T>,
    ) -> Result<()> {
        let (rows, features) = layer_norm_sizes(scale.shape(), x.shape())?;
        same("layer_norm_backward dy", dy.shape(), x.shape())?;
        grads.check("layer_norm_backward", x.shape(), scale.shape())?;
        positive("layer_norm_backward", epsilon)?;
        self.uses(&[scale.memory, dy.memory, x.memory])?;
        self.uses(&grads.memory())?;
        let one_group = [rows, features, 1, features, 1];
        let (dy, x) = (dy.ptr, x.ptr);
        let stats = self.norm_backward(scale.ptr, epsilon, dy, x, &grads.x, one_group, true)?;
        self.feature_grads(
            &grads.scale,
            Some(&grads.bias),
            dy,
            x,
            stats,
            [rows, features],
            [1, 0, 1],
        )
    }

    /// Gradients of [`rms_norm`](Self::rms_norm), for `x` and `scale`. Use the same
    /// `epsilon`.
    pub fn rms_norm_backward<T: Element>(
        &mut self,
        scale: TensorRef<'_, T>,
        epsilon: f32,
        dy: TensorRef<'_, T>,
        x: TensorRef<'_, T>,
        dx: TensorMut<'_, T>,
        dscale: TensorMut<'_, T>,
    ) -> Result<()> {
        let (rows, features) = layer_norm_sizes(scale.shape(), x.shape())?;
        same("rms_norm_backward dy", dy.shape(), x.shape())?;
        same("rms_norm_backward dx", dx.shape(), x.shape())?;
        same("rms_norm_backward dscale", dscale.shape(), scale.shape())?;
        positive("rms_norm_backward", epsilon)?;
        self.uses(&[scale.memory, dy.memory, x.memory, dx.memory, dscale.memory])?;
        let one_group = [rows, features, 1, features, 1];
        let (dy, x) = (dy.ptr, x.ptr);
        let stats = self.norm_backward(scale.ptr, epsilon, dy, x, &dx, one_group, false)?;
        self.feature_grads(&dscale, None, dy, x, stats, [rows, features], [1, 0, 1])
    }

    /// Sums `dy` of shape `[rows, features]` for each feature into `bias`, if given,
    /// and `dy` times the normalized `x` into `scale`. The caller must have checked
    /// all shapes.
    ///
    /// Of each `every` rows, only uses `count`, starting with `first`. `rows` is how
    /// many that are in total.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn feature_grads<T: Element>(
        &mut self,
        scale: &TensorMut<'_, T>,
        bias: Option<&TensorMut<'_, T>>,
        dy: *const T,
        x: *const T,
        stats: *mut c_void,
        [rows, features]: [usize; 2],
        [every, first, count]: [usize; 3],
    ) -> Result<()> {
        let kernel = self.kernels::<T>()?.feature_grads;
        // SAFETY: the arguments match the kernel in `nn.hip`. It reads
        // `rows * features` elements of `dy` and `x` and two of `stats` per row,
        // and writes `features` gradients each.
        unsafe {
            self.stream.launch(
                &kernel,
                Grid::new(features.div_ceil(16) as u32, 256),
                (
                    scale.ptr as u64,
                    bias.map_or(0, |b| b.ptr as u64),
                    dy as u64,
                    x as u64,
                    stats as u64,
                    rows as u32,
                    features as u32,
                    every as u32,
                    first as u32,
                    count as u32,
                ),
            )
        }
    }

    /// Gradients of [`group_norm`](Self::group_norm). Use the same `epsilon`.
    /// Works for any number of groups.
    pub fn group_norm_backward<T: Element>(
        &mut self,
        groups: usize,
        scale: TensorRef<'_, T>,
        epsilon: f32,
        dy: TensorRef<'_, T>,
        x: TensorRef<'_, T>,
        grads: NormGrads<'_, T>,
    ) -> Result<()> {
        let [n, channels, size] = group_norm_sizes(groups, x.shape())?;
        same("group_norm_backward scale", scale.shape(), &[channels])?;
        same("group_norm_backward dy", dy.shape(), x.shape())?;
        grads.check("group_norm_backward", x.shape(), &[channels])?;
        positive("group_norm_backward", epsilon)?;
        self.uses(&[scale.memory, dy.memory, x.memory])?;
        self.uses(&grads.memory())?;
        let per_group = channels / groups;
        let sizes = [n * groups, per_group * size, groups, per_group, size];
        let stats = self.norm_backward(scale.ptr, epsilon, dy.ptr, x.ptr, &grads.x, sizes, true)?;
        let for_scale = Some((&grads.scale, x.ptr, stats, per_group));
        self.channel_grads(for_scale, &grads.bias, dy.ptr, n, channels, size)
    }

    /// Writes the gradient for `x`, and returns the mean and `1 / deviation` of
    /// each row. The caller must have checked all shapes.
    ///
    /// Elements that share a mean form a row. Row `r` uses the parameters from
    /// `r % groups * per_row`, each for `size` elements. If not `centered`, the mean
    /// is taken to be 0.
    #[allow(clippy::too_many_arguments)]
    fn norm_backward<T: Element>(
        &mut self,
        scale: *const T,
        epsilon: f32,
        dy: *const T,
        x: *const T,
        dx: &TensorMut<'_, T>,
        [rows, len, groups, per_row, size]: [usize; 5],
        centered: bool,
    ) -> Result<*mut c_void> {
        let kernel = self.kernels::<T>()?.norm_backward;
        let stats = self.workspace(rows * 2 * size_of::<f32>())?;
        // The kernel needs a power of two.
        let threads = len.next_power_of_two().min(256) as u32;
        // SAFETY: the arguments match the kernel in `nn.hip`. It stays within
        // `rows * len` elements of the tensors, `groups * per_row` of `scale` and
        // two per row of `stats`.
        unsafe {
            self.stream.launch(
                &kernel,
                Grid::new(rows as u32, threads),
                (
                    dx.ptr as u64,
                    stats as u64,
                    dy as u64,
                    x as u64,
                    scale as u64,
                    len as u32,
                    groups as u32,
                    per_row as u32,
                    size as u32,
                    epsilon,
                    u32::from(centered),
                ),
            )?;
        }
        Ok(stats)
    }

    /// Sums `dy` of shape `[n, channels, size]` for each channel into `bias`, and
    /// if given, `dy` times the normalized `x` into `scale`. The caller must have
    /// checked all shapes.
    fn channel_grads<T: Element>(
        &mut self,
        scale: Option<(&TensorMut<'_, T>, *const T, *mut c_void, usize)>,
        bias: &TensorMut<'_, T>,
        dy: *const T,
        n: usize,
        channels: usize,
        size: usize,
    ) -> Result<()> {
        let kernel = self.kernels::<T>()?.channel_grads;
        let (scale, x, stats, per_row) = scale
            .map_or((0, 0, 0, 1), |(scale, x, stats, per_row)| {
                (scale.ptr as u64, x as u64, stats as u64, per_row)
            });
        // SAFETY: the arguments match the kernel in `nn.hip`. It stays within the
        // given shape and `channels` gradients, and skips `scale`, `x` and
        // `stats` if `scale` is null.
        unsafe {
            self.stream.launch(
                &kernel,
                Grid::new(channels as u32, 256),
                (
                    scale,
                    bias.ptr as u64,
                    dy as u64,
                    x,
                    stats,
                    n as u32,
                    channels as u32,
                    size as u32,
                    per_row as u32,
                ),
            )
        }
    }
}

impl<T, P> NormGrads<'_, T, P> {
    fn check(&self, layer: &str, x: &[usize], scale: &[usize]) -> Result<()> {
        same(&format!("{layer} x gradient"), self.x.shape(), x)?;
        same(
            &format!("{layer} scale gradient"),
            self.scale.shape(),
            scale,
        )?;
        same(&format!("{layer} bias gradient"), self.bias.shape(), scale)
    }

    fn memory(&self) -> [&Memory; 3] {
        [self.x.memory, self.scale.memory, self.bias.memory]
    }
}

fn batch_norm_channels(x: &[usize]) -> Result<usize> {
    let [n, channels, h, w] = rank4("batch_norm x", x)?;
    if n * h * w < 2 {
        return invalid(format!(
            "batch_norm: training needs at least 2 elements per channel, not shape {x:?}"
        ));
    }
    Ok(channels)
}
