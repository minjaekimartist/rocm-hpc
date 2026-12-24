//! Loss and optimizers.

use super::*;
use sealed::Sealed;

/// Marks an element that [`Nn::cross_entropy`] leaves out, such as padding.
pub const IGNORE: u32 = u32::MAX;

/// A trainable parameter, with what its optimizer has to remember.
///
/// For the half-precision types it also keeps an `f32` copy that receives the
/// updates. Otherwise, small ones would be lost to rounding.
#[derive(Debug)]
pub struct Param<T> {
    value: Buffer<T>,
    /// Not for `f32`, where `value` is already exact.
    exact: Option<Buffer<f32>>,
    pub(super) state: State,
}

#[derive(Debug)]
pub(super) enum State {
    None,
    Sgd {
        velocity: Buffer<f32>,
    },
    Adam {
        mean: Buffer<f32>,
        square: Buffer<f32>,
        steps: i32,
    },
}

impl<T: Element> Param<T> {
    /// Copies the initial values to the GPU.
    pub fn new(stream: &Stream, values: &[f32]) -> Result<Self> {
        Shape::new(&[values.len()], 0, values.len())?;
        let exact = (T::TYPE != f32::TYPE).then(|| Buffer::from_slice(stream, values));
        Ok(Param {
            value: Buffer::from_slice(stream, &from_f32::<T>(values))?,
            exact: exact.transpose()?,
            state: State::None,
        })
    }

    /// Random starting values, computed on the GPU. The same seed gives the same ones, so
    /// use another one for each parameter.
    ///
    /// ```no_run
    /// # use hpc::{*, nn::*};
    /// # fn f(nn: &mut Nn) -> Result<()> {
    /// // For a matrix with 256 inputs and 512 outputs.
    /// let w = Param::<bf16>::random(nn, Init::he(256), 1, 256 * 512)?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn random(nn: &mut Nn<'_>, init: Init, seed: u64, len: usize) -> Result<Self> {
        Shape::new(&[len], 0, len)?;
        let (normal, size) = init.parts()?;
        let kernel = nn.kernels::<T>()?.random_weights;
        let exact = (T::TYPE != f32::TYPE).then(|| Buffer::zeroed(nn.stream, len));
        let param = Param {
            value: Buffer::zeroed(nn.stream, len)?,
            exact: exact.transpose()?,
            state: State::None,
        };
        let value = param.value.raw() as u64;
        let args = (value, param.exact(), seed, normal, size, len as u32);
        // SAFETY: the arguments match the kernel in `nn.hip`, which stays within `len`
        // elements of each buffer.
        unsafe { nn.stream.launch(&kernel, random::fours(len), args)? };
        Ok(param)
    }

    /// The current values, to use in layers.
    pub fn value(&self) -> &Buffer<T> {
        &self.value
    }

    /// Copies the current values to the host in full precision. Blocks until done.
    ///
    /// To continue training later, use a [`Checkpoint`], which also has the state
    /// of the optimizer.
    pub fn read(&self, stream: &Stream) -> Result<Vec<f32>> {
        match &self.exact {
            Some(exact) => stream.read(exact),
            None => Ok(to_f32(stream.read(&self.value)?)),
        }
    }

    /// Address of the `f32` copy, or 0.
    fn exact(&self) -> u64 {
        address(self.exact.as_ref())
    }
}

fn address<T>(buffer: Option<&Buffer<T>>) -> u64 {
    buffer.map_or(0, |b| b.raw() as u64)
}

/// A gradient of any type, for [`Nn::clip_grads`].
///
/// ```no_run
/// # use hpc::{*, nn::*};
/// # fn f(a: &mut Buffer<f16>, b: &mut Buffer<f32>) {
/// let grads = [GradMut::from(a), GradMut::from(b)];
/// # }
/// ```
pub struct GradMut<'a> {
    ptr: u64,
    len: usize,
    /// Threads needed to change it.
    threads: usize,
    memory: &'a Memory,
    kernels: fn(&mut Nn<'_>) -> Result<Kernels>,
}

impl<'a, T: Element> From<&'a mut Buffer<T>> for GradMut<'a> {
    fn from(grad: &'a mut Buffer<T>) -> Self {
        GradMut {
            ptr: grad.raw() as u64,
            len: grad.len(),
            threads: grad.len().div_ceil(per_thread::<T>()),
            memory: grad.memory(),
            kernels: |nn| nn.kernels::<T>(),
        }
    }
}

/// Settings for [`Nn::sgd`]: stochastic gradient descent, as in PyTorch.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sgd {
    pub learning_rate: f32,
    /// 0 for none. Often 0.9.
    pub momentum: f32,
    /// Added to the gradient, times the parameter.
    pub weight_decay: f32,
    /// What the gradients were multiplied by, see [`Nn::cross_entropy`].
    pub grad_scale: f32,
}

impl Default for Sgd {
    /// PyTorch's defaults: a learning rate of 0.001 and nothing else.
    fn default() -> Self {
        Sgd {
            learning_rate: 1e-3,
            momentum: 0.0,
            weight_decay: 0.0,
            grad_scale: 1.0,
        }
    }
}

/// Settings for [`Nn::adam`]: AdamW, as in PyTorch. Without weight decay it is
/// the same as Adam.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Adam {
    pub learning_rate: f32,
    /// How slowly the averages of the gradient and of its square change.
    pub betas: [f32; 2],
    pub epsilon: f32,
    /// Shrinks parameters by this times the learning rate in each step.
    pub weight_decay: f32,
    /// What the gradients were multiplied by, see [`Nn::cross_entropy`].
    pub grad_scale: f32,
}

impl Default for Adam {
    /// PyTorch's defaults for Adam, so without weight decay.
    fn default() -> Self {
        Adam {
            learning_rate: 1e-3,
            betas: [0.9, 0.999],
            epsilon: 1e-8,
            weight_decay: 0.0,
            grad_scale: 1.0,
        }
    }
}

/// # Loss and optimizers
///
/// Like layers, these are queued and return without waiting for the GPU.
///
/// ```no_run
/// # use hpc::{*, nn::*};
/// # fn f(s: &Stream, nn: &mut Nn, logits: &Buffer<f32>, classes: &[u32], dw: &Buffer<f32>) -> Result<()> {
/// let mut w = Param::<f32>::new(s, &[0.1; 640])?;
/// let mut loss = Buffer::zeroed(s, 1)?;
/// let mut dy = Buffer::<f32>::zeroed(s, 32 * 10)?;
/// let targets = Buffer::from_slice(s, classes)?;
/// // ... forward passes using `w.value()` ...
/// nn.cross_entropy(
///     TensorRef::new(logits, &[32, 10])?,
///     TensorRef::new(&targets, &[32])?,
///     1.0,
///     TensorMut::new(&mut loss, &[1])?,
///     Some(TensorMut::new(&mut dy, &[32, 10])?),
/// )?;
/// // ... backward passes, from `dy` to `dw` ...
/// nn.adam(&Adam::default(), &mut w, dw)?;
/// println!("loss {}", s.read(&loss)?[0]); // this waits, so not every step
/// # Ok(())
/// # }
/// ```
impl Nn<'_> {
    /// The usual loss for classifiers and language models: the mean of
    /// `-log(softmax(logits))` at the correct classes.
    ///
    /// | | Shape |
    /// |---|---|
    /// | `logits` | `[batch, classes]`, straight from the last layer |
    /// | `targets` | `[batch]`, the correct class of each element or [`IGNORE`] |
    /// | `loss` | `[1]` |
    /// | `grad` | `[batch, classes]`, the gradient for `logits` |
    ///
    /// The mean leaves out ignored elements, and is 0 if there are no others. A
    /// target that is not a class makes the loss NaN.
    ///
    /// `grad` is multiplied by `grad_scale`, but `loss` is not. Use 1 for `f32`
    /// and [`bf16`]. In [`f16`](struct@f16) small gradients round to zero, so use
    /// something like 1024, and the same value in the optimizer. If gradients
    /// become infinite, it is too large.
    pub fn cross_entropy<T: Element>(
        &mut self,
        logits: TensorRef<'_, T>,
        targets: TensorRef<'_, u32>,
        grad_scale: f32,
        loss: TensorMut<'_, f32>,
        grad: Option<TensorMut<'_, T>>,
    ) -> Result<()> {
        let &[rows, classes] = logits.shape() else {
            return invalid(format!(
                "cross_entropy: logits must have 2 dimensions, not {:?}",
                logits.shape()
            ));
        };
        same("cross_entropy targets", targets.shape(), &[rows])?;
        same("cross_entropy loss", loss.shape(), &[1])?;
        scale_is_valid("cross_entropy", grad_scale)?;
        if let Some(grad) = &grad {
            same("cross_entropy gradient", grad.shape(), logits.shape())?;
            self.uses(&[grad.memory])?;
        }
        self.uses(&[logits.memory, targets.memory, loss.memory])?;
        let kernels = self.kernels::<T>()?;
        // One loss per row, then the number of rows that count.
        let losses = self.workspace((rows + 1) * size_of::<f32>())? as u64;
        let (n, targets) = (rows as u32, targets.ptr as u64);
        // The kernel needs a power of two.
        let threads = classes.next_power_of_two().min(256) as u32;
        // SAFETY: the arguments match the kernels in `nn.hip`. They stay within
        // `rows` targets, `rows + 1` losses, one `loss`, and `rows * classes`
        // elements of `logits` and, unless it is null, `grad`. They check targets
        // before using them as an index.
        unsafe {
            self.stream.launch(
                &kernels.count_targets,
                Grid::new(1, 256),
                (losses, targets, n),
            )?;
            self.stream.launch(
                &kernels.cross_entropy,
                Grid::new(n, threads),
                (
                    losses,
                    grad.map_or(0, |g| g.ptr as u64),
                    logits.ptr as u64,
                    targets,
                    n,
                    classes as u32,
                    grad_scale,
                ),
            )?;
            self.stream.launch(
                &kernels.mean_loss,
                Grid::new(1, 256),
                (loss.ptr as u64, losses, n),
            )
        }
    }

    /// Limits the length of all gradients together to `max_norm`, by making them
    /// smaller by the same factor. This keeps a single bad batch from ruining the
    /// weights. Call it after the backward passes and before the optimizer.
    ///
    /// `norm`, of shape `[1]`, receives the length before that. To only measure
    /// it, let `max_norm` be infinite. Both are for the gradients without
    /// `grad_scale`, which is what they were multiplied by, see
    /// [`cross_entropy`](Self::cross_entropy).
    ///
    /// If the length is infinite or NaN, all gradients become zero, so that the
    /// weights survive. If `norm` shows this repeatedly in [`f16`](struct@f16),
    /// use a smaller `grad_scale`.
    ///
    /// ```no_run
    /// # use hpc::{*, nn::*};
    /// # fn f(nn: &mut Nn, dw: &mut Buffer<bf16>, db: &mut Buffer<bf16>, norm: &mut Buffer<f32>) -> Result<()> {
    /// nn.clip_grads(1.0, 1.0, [dw, db], TensorMut::new(norm, &[1])?)?;
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// For gradients of different types, use [`GradMut`].
    pub fn clip_grads<'a, G: Into<GradMut<'a>>>(
        &mut self,
        max_norm: f32,
        grad_scale: f32,
        grads: impl IntoIterator<Item = G>,
        norm: TensorMut<'_, f32>,
    ) -> Result<()> {
        if max_norm.is_nan() || max_norm <= 0.0 {
            return invalid(format!(
                "clip_grads: the largest norm must be positive, not {max_norm}"
            ));
        }
        scale_is_valid("clip_grads", grad_scale)?;
        same("clip_grads norm", norm.shape(), &[1])?;
        self.uses(&[norm.memory])?;
        let grads: Vec<GradMut> = grads.into_iter().map(Into::into).collect();
        // Each block adds up part of a gradient. More than run at once don't help.
        let mut total = 0;
        let mut parts = Vec::new();
        for grad in &grads {
            Shape::new(&[grad.len], 0, grad.len)?;
            self.uses(&[grad.memory])?;
            let blocks = grad.threads.div_ceil(256).min(512) as u32;
            parts.push(((grad.kernels)(self)?, blocks, total));
            total += blocks;
        }
        let Some((first, ..)) = parts.first() else {
            return invalid("clip_grads: there are no gradients".into());
        };
        // One sum per block, then the factor.
        let sums = self.workspace((total as usize + 1) * size_of::<f32>())? as u64;
        // SAFETY: the arguments match the kernels in `nn.hip`. They stay within the
        // `len` elements of each gradient, `total + 1` sums and one `norm`.
        unsafe {
            for (grad, (kernels, blocks, start)) in grads.iter().zip(&parts) {
                self.stream.launch(
                    &kernels.square_sums,
                    Grid::new(*blocks, 256),
                    (sums, *start, grad.ptr, grad.len as u32),
                )?;
            }
            self.stream.launch(
                &first.clip_factor,
                Grid::new(1, 256),
                (norm.ptr as u64, sums, total, max_norm, 1.0 / grad_scale),
            )?;
            for (grad, (kernels, ..)) in grads.iter().zip(&parts) {
                self.stream.launch(
                    &kernels.scale_grad,
                    Grid::covering(grad.threads as u32, 256),
                    (grad.ptr, sums, total, grad.len as u32),
                )?;
            }
        }
        Ok(())
    }

    /// Updates `param` with stochastic gradient descent.
    ///
    /// The first step with another optimizer forgets the momentum.
    pub fn sgd<T: Element>(
        &mut self,
        sgd: &Sgd,
        param: &mut Param<T>,
        grad: &Buffer<T>,
    ) -> Result<()> {
        at_least_zero("sgd: learning rate", sgd.learning_rate)?;
        at_least_zero("sgd: weight decay", sgd.weight_decay)?;
        below_one("sgd: momentum", sgd.momentum)?;
        scale_is_valid("sgd", sgd.grad_scale)?;
        let n = self.check_param(param, grad)?;
        if sgd.momentum == 0.0 {
            param.state = State::None;
        } else if !matches!(param.state, State::Sgd { .. }) {
            param.state = State::Sgd {
                velocity: Buffer::zeroed(self.stream, param.value.len())?,
            };
        }
        let velocity = match &param.state {
            State::Sgd { velocity } => velocity.raw() as u64,
            _ => 0,
        };
        let kernel = self.kernels::<T>()?.sgd;
        // SAFETY: the arguments match the kernel in `nn.hip`. All buffers have `n`
        // elements, and it skips those that are null.
        unsafe {
            self.stream.launch(
                &kernel,
                Grid::covering(n, 256),
                (
                    param.value.raw() as u64,
                    param.exact(),
                    velocity,
                    grad.raw() as u64,
                    n,
                    sgd.learning_rate,
                    sgd.momentum,
                    sgd.weight_decay,
                    1.0 / sgd.grad_scale,
                ),
            )
        }
    }

    /// Updates `param` with Adam, or AdamW if there is weight decay.
    ///
    /// The first step with another optimizer forgets the averages.
    pub fn adam<T: Element>(
        &mut self,
        adam: &Adam,
        param: &mut Param<T>,
        grad: &Buffer<T>,
    ) -> Result<()> {
        at_least_zero("adam: learning rate", adam.learning_rate)?;
        at_least_zero("adam: weight decay", adam.weight_decay)?;
        below_one("adam: beta", adam.betas[0])?;
        below_one("adam: beta", adam.betas[1])?;
        positive("adam", adam.epsilon)?;
        scale_is_valid("adam", adam.grad_scale)?;
        let n = self.check_param(param, grad)?;
        if !matches!(param.state, State::Adam { .. }) {
            param.state = State::Adam {
                mean: Buffer::zeroed(self.stream, param.value.len())?,
                square: Buffer::zeroed(self.stream, param.value.len())?,
                steps: 0,
            };
        }
        let kernel = self.kernels::<T>()?.adam;
        let exact = param.exact();
        let State::Adam {
            mean,
            square,
            steps,
        } = &mut param.state
        else {
            unreachable!("set above");
        };
        let step = steps.saturating_add(1);
        // In f64, as 1 - beta^step is small at first.
        let [c1, c2] = adam.betas.map(|b| 1.0 - f64::from(b).powi(step));
        // SAFETY: the arguments match the kernel in `nn.hip`. All buffers have `n`
        // elements, and it skips `exact` if it is null.
        unsafe {
            self.stream.launch(
                &kernel,
                Grid::covering(n, 256),
                (
                    param.value.raw() as u64,
                    exact,
                    mean.raw() as u64,
                    square.raw() as u64,
                    grad.raw() as u64,
                    n,
                    (f64::from(adam.learning_rate) / c1) as f32,
                    adam.betas[0],
                    adam.betas[1],
                    (1.0 / c2.sqrt()) as f32,
                    adam.epsilon,
                    adam.learning_rate * adam.weight_decay,
                    1.0 / adam.grad_scale,
                ),
            )?;
        }
        *steps = step;
        Ok(())
    }

    fn check_param<T: Element>(&self, param: &Param<T>, grad: &Buffer<T>) -> Result<u32> {
        same("gradient", &[grad.len()], &[param.value.len()])?;
        self.uses(&[grad.memory(), param.value.memory()])?;
        // Lossless: `Param::new` made sure of it.
        Ok(param.value.len() as u32)
    }
}

fn at_least_zero(what: &str, v: f32) -> Result<()> {
    if v >= 0.0 && v.is_finite() {
        return Ok(());
    }
    invalid(format!("{what} must be at least 0, not {v}"))
}

fn below_one(what: &str, v: f32) -> Result<()> {
    if (0.0..1.0).contains(&v) {
        return Ok(());
    }
    invalid(format!("{what} must be at least 0 and below 1, not {v}"))
}

fn scale_is_valid(what: &str, v: f32) -> Result<()> {
    // Its inverse must be finite too.
    if v.is_normal() && v > 0.0 && (1.0 / v).is_normal() {
        return Ok(());
    }
    invalid(format!(
        "{what}: the gradient scale must be positive, not {v}"
    ))
}
