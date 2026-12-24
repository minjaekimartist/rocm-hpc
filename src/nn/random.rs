//! Dropout and random starting weights.
//!
//! Both take a seed and compute their random numbers in our own kernels, with the
//! Philox 4x32-10 generator. So nothing has to be stored for the backward pass, and
//! the numbers do not depend on the version of ROCm.

use super::*;

/// How to choose the starting weights for [`Param::random`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Init {
    /// From the normal distribution, around 0.
    Normal { deviation: f32 },
    /// Between `-limit` and `limit`, all equally likely.
    Uniform { limit: f32 },
}

impl Init {
    /// For layers followed by ReLU, GELU, SiLU or similar (He or Kaiming
    /// initialization). Keeps the size of the values the same from layer to layer.
    ///
    /// `inputs` is the number of values that each output is computed from. For a matrix
    /// that is the number of input features, and for convolution weights
    /// `[outputs, inputs, height, width]` the product of the last three.
    pub fn he(inputs: usize) -> Self {
        Init::Normal {
            deviation: (2.0 / inputs as f64).sqrt() as f32,
        }
    }

    /// For layers followed by tanh, sigmoid, softmax or nothing (Xavier or Glorot
    /// initialization). A compromise between keeping the size of the values and that of
    /// the gradients.
    ///
    /// `inputs` is as for [`he`](Self::he), and `outputs` the number of outputs that
    /// each input takes part in.
    pub fn xavier(inputs: usize, outputs: usize) -> Self {
        Init::Uniform {
            limit: (6.0 / (inputs as f64 + outputs as f64)).sqrt() as f32,
        }
    }

    /// Whether it is normal, and the size.
    pub(super) fn parts(self) -> Result<(u32, f32)> {
        let (normal, size) = match self {
            Init::Normal { deviation } => (1, deviation),
            Init::Uniform { limit } => (0, limit),
        };
        if !size.is_finite() || size < 0.0 {
            return invalid(format!("there are no starting weights like {self:?}"));
        }
        Ok((normal, size))
    }
}

/// A grid for threads that handle 4 elements each, as many as one round of the generator
/// has random numbers for.
pub(super) fn fours(count: usize) -> Grid {
    Grid::covering(count.div_ceil(4) as u32, 256)
}

impl Nn<'_> {
    /// Dropout: sets a random part of the elements to 0, and divides the others by
    /// `1 - rate`, so that sums stay the same on average. `rate` is the probability of
    /// becoming 0, from 0 up to but not including 1.
    ///
    /// Only use it for training. It keeps a network from relying on single values, and so
    /// from learning its training data by heart.
    ///
    /// The seed decides which elements become 0. **Use another one for each layer and
    /// each step.** Any will do, also consecutive numbers.
    ///
    /// For the backward pass, call this again with the **same rate and seed**, the
    /// gradient of `y` as `x`, and the gradient of `x` as `y`:
    ///
    /// ```no_run
    /// # use hpc::{*, nn::*};
    /// # fn f(nn: &mut Nn, x: TensorRef<f32>, y: TensorMut<f32>, dy: TensorRef<f32>,
    /// #     dx: TensorMut<f32>, step: u64) -> Result<()> {
    /// let seed = 10 * step + 3; // for layer 3 of up to 10
    /// nn.dropout(0.1, seed, x, y)?;
    /// // ...
    /// nn.dropout(0.1, seed, dy, dx)?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn dropout<T: Element>(
        &mut self,
        rate: f32,
        seed: u64,
        x: TensorRef<'_, T>,
        y: TensorMut<'_, T>,
    ) -> Result<()> {
        if !(0.0..1.0).contains(&rate) {
            return invalid(format!(
                "dropout: the rate has to be from 0 up to but not including 1, not {rate}"
            ));
        }
        same("dropout y", y.shape(), x.shape())?;
        self.uses(&[x.memory, y.memory])?;
        let kernel = self.kernels::<T>()?.dropout;
        let count = x.shape.count();
        // Random numbers below this mean 0.
        let limit = (f64::from(rate) * 2f64.powi(32)) as u32;
        let args = (
            y.ptr as u64,
            x.ptr as u64,
            seed,
            limit,
            1.0 / (1.0 - rate),
            count as u32,
        );
        // SAFETY: the arguments match the kernel in `nn.hip`, which stays within `count`
        // elements of each tensor.
        unsafe { self.stream.launch(&kernel, fours(count), args) }
    }
}
