//! Random numbers through hipRAND.
//!
//! ```no_run
//! # use hpc::{*, random::*};
//! # fn main() -> Result<()> {
//! # let stream = Stream::new(Device::first_discrete()?)?;
//! let mut random = Random::new(&stream, 42)?;
//! let mut noise = Buffer::<f32>::zeroed(&stream, 1_000_000)?;
//! random.normal(0.0, 1.0, &mut noise)?;
//! # Ok(())
//! # }
//! ```
//!
//! The numbers come from the Philox 4x32-10 generator. They are good for simulations and
//! machine learning, but **not for secrets** such as keys or passwords.

use crate::{
    Buffer, Stream,
    error::{Error, Result, check_rand},
    sys::hiprand as hr,
};
use bytemuck::Pod;
use std::ptr::null_mut;

/// Types of random numbers with a fraction: `f32` and `f64`.
pub trait Real: Pod + sealed::Number {}
impl Real for f32 {}
impl Real for f64 {}

/// Fills buffers with random numbers. Each call goes on where the last one ended.
///
/// The same seed and the same calls give the same numbers. That may change with another
/// version of ROCm. Use a different seed for each `Random` in a program, or they all give
/// the same numbers.
///
/// All calls are queued on the stream, and return without waiting for the numbers.
#[derive(Debug)]
pub struct Random<'s> {
    stream: &'s Stream,
    generator: hr::hiprandGenerator_t,
}

// SAFETY: the generator may move between threads, but not be used by two at once, so there
// is no `Sync` and every use takes `&mut self`.
unsafe impl Send for Random<'_> {}

impl<'s> Random<'s> {
    pub fn new(stream: &'s Stream, seed: u64) -> Result<Self> {
        let mut random = Random {
            stream,
            generator: null_mut(),
        };
        stream.device().with_current(|| {
            // SAFETY: a valid destination, and then a valid generator and stream. If a later
            // call fails, `drop` destroys the generator.
            unsafe {
                let kind = hr::hiprandRngType::HIPRAND_RNG_PSEUDO_PHILOX4_32_10;
                let code = hr::hiprandCreateGenerator(&mut random.generator, kind);
                check_rand("hiprandCreateGenerator", code)?;
                let code = hr::hiprandSetStream(random.generator, stream.as_raw());
                check_rand("hiprandSetStream", code)?;
                let code = hr::hiprandSetPseudoRandomGeneratorSeed(random.generator, seed);
                check_rand("hiprandSetPseudoRandomGeneratorSeed", code)
            }
        })?;
        Ok(random)
    }

    /// Numbers between 0 and 1, all equally likely. **These can be 1, but not 0**, so
    /// `ln(x)` is safe, but `(x * n) as usize` can be `n`.
    pub fn uniform<T: Real>(&mut self, to: &mut Buffer<T>) -> Result<()> {
        // SAFETY: guaranteed by `fill`.
        self.fill("hiprandGenerateUniform", to, |g, to, n| unsafe {
            T::uniform(g, to, n)
        })
    }

    /// Numbers from the normal distribution (the bell curve).
    pub fn normal<T: Real>(&mut self, mean: T, deviation: T, to: &mut Buffer<T>) -> Result<()> {
        let (m, d) = (mean.get(), deviation.get());
        if !m.is_finite() || !d.is_finite() || d < 0.0 {
            return Err(Error::InvalidDistribution(format!(
                "there is no normal distribution with a mean of {m} and a deviation of {d}"
            )));
        }
        // SAFETY: guaranteed by `fill`.
        self.fill("hiprandGenerateNormal", to, |g, to, n| unsafe {
            T::normal(g, to, n, mean, deviation)
        })
    }

    /// How often something happens that happens `mean` times on average, independently of
    /// each other (the Poisson distribution).
    ///
    /// A `mean` other than in the last call takes some preparation.
    pub fn poisson(&mut self, mean: f64, to: &mut Buffer<u32>) -> Result<()> {
        // More would not always fit in the results.
        if mean.is_nan() || mean <= 0.0 || mean > 1e9 {
            return Err(Error::InvalidDistribution(format!(
                "the mean of a Poisson distribution has to be above 0 and at most 1e9, not {mean}"
            )));
        }
        // SAFETY: guaranteed by `fill`.
        self.fill("hiprandGeneratePoisson", to, |g, to, n| unsafe {
            hr::hiprandGeneratePoisson(g, to, n, mean)
        })
    }

    /// All values of `u32`, equally likely.
    pub fn integers(&mut self, to: &mut Buffer<u32>) -> Result<()> {
        // SAFETY: guaranteed by `fill`.
        self.fill("hiprandGenerate", to, |g, to, n| unsafe {
            hr::hiprandGenerate(g, to, n)
        })
    }

    /// Calls `run` with the generator, and memory for that many elements which may be
    /// written on the stream.
    fn fill<T: Pod>(
        &mut self,
        call: &'static str,
        to: &mut Buffer<T>,
        run: impl FnOnce(hr::hiprandGenerator_t, *mut T, usize) -> hr::hiprandStatus_t,
    ) -> Result<()> {
        to.memory().use_on(self.stream)?;
        if to.is_empty() {
            return Ok(());
        }
        let device = self.stream.device();
        device.with_current(|| check_rand(call, run(self.generator, to.raw(), to.len())))
    }
}

impl Drop for Random<'_> {
    fn drop(&mut self) {
        if self.generator.is_null() {
            return;
        }
        // Queued work may still use its memory.
        let _ = self.stream.synchronize();
        let _ = self.stream.device().with_current(|| {
            // SAFETY: created by hiprandCreateGenerator and destroyed once.
            check_rand("hiprandDestroyGenerator", unsafe {
                hr::hiprandDestroyGenerator(self.generator)
            })
        });
    }
}

mod sealed {
    use super::hr;

    #[allow(clippy::missing_safety_doc)]
    pub trait Number: Copy {
        fn get(self) -> f64;
        /// # Safety
        /// As for hipRAND.
        unsafe fn uniform(
            g: hr::hiprandGenerator_t,
            to: *mut Self,
            n: usize,
        ) -> hr::hiprandStatus_t;
        /// # Safety
        /// As for hipRAND.
        unsafe fn normal(
            g: hr::hiprandGenerator_t,
            to: *mut Self,
            n: usize,
            mean: Self,
            deviation: Self,
        ) -> hr::hiprandStatus_t;
    }

    macro_rules! number {
        ($t:ty, $uniform:ident, $normal:ident) => {
            // SAFETY of both calls: guaranteed by the caller.
            impl Number for $t {
                fn get(self) -> f64 {
                    self.into()
                }
                unsafe fn uniform(
                    g: hr::hiprandGenerator_t,
                    to: *mut Self,
                    n: usize,
                ) -> hr::hiprandStatus_t {
                    unsafe { hr::$uniform(g, to, n) }
                }
                unsafe fn normal(
                    g: hr::hiprandGenerator_t,
                    to: *mut Self,
                    n: usize,
                    mean: Self,
                    deviation: Self,
                ) -> hr::hiprandStatus_t {
                    unsafe { hr::$normal(g, to, n, mean, deviation) }
                }
            }
        };
    }
    number!(f32, hiprandGenerateUniform, hiprandGenerateNormal);
    number!(
        f64,
        hiprandGenerateUniformDouble,
        hiprandGenerateNormalDouble
    );
}
