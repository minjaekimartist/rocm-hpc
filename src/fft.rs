//! Fourier transforms through hipFFT, in one to three dimensions.
//!
//! [`Fft`] is for complex numbers, and [`RealFft`] for real ones, which takes about half
//! the memory and usually less time. Both work in `f32` and `f64`.
//!
//! `forward` computes the usual sum with `exp(-2πi jk / n)`. `backward` undoes it,
//! including the division by the number of elements, as in NumPy.
//!
//! ```no_run
//! # use hpc::{*, fft::*};
//! # fn main() -> Result<()> {
//! # let stream = Stream::new(Device::first_discrete()?)?;
//! // One signal of 4 real numbers.
//! let mut fft = RealFft::<f32>::new(&stream, &[4], 1)?;
//! let x = Buffer::from_slice(&stream, &[1.0f32, 0.0, -1.0, 0.0])?;
//! let mut y = Buffer::zeroed(&stream, fft.complex_len())?;
//! fft.forward(&x, &mut y)?;
//! assert_eq!(stream.read(&y)?.map_re(), [0.0, 2.0, 0.0]); // only frequency 1
//! # Ok(())
//! # }
//! # trait MapRe { fn map_re(self) -> Vec<f32>; }
//! # impl MapRe for Vec<Complex<f32>> {
//! #     fn map_re(self) -> Vec<f32> { self.into_iter().map(|c| c.re).collect() }
//! # }
//! ```
//!
//! The last dimension is the one whose elements are next to each other. For a matrix of
//! the `blas` module, which is stored column by column, that means
//! `&[columns, rows]`. A batch has several transforms directly after one another.
//!
//! Creating a transform compiles kernels, which can take a second. To keep them on disk,
//! set the environment variable `ROCFFT_RTC_CACHE_PATH` to the name of a file in an
//! existing directory before the program starts. Then that takes some milliseconds from
//! the second run on.
//!
//! In your own kernels, a buffer of [`Complex<f32>`](Complex) is a `float2*`, and one of
//! `Complex<f64>` a `double2*`.

use crate::{
    Buffer, Stream,
    error::{Error, Result, check_fft},
    sys::hipfft as hf,
};
use bytemuck::Pod;
pub use num_complex::Complex;
use std::{marker::PhantomData, ptr::null_mut};

/// Transforms complex numbers. Create one for each size and keep it, because that is
/// slow and it owns GPU memory.
#[derive(Debug)]
pub struct Fft<'s, T> {
    plans: Plans<'s>,
    len: usize,
    _type: PhantomData<T>,
}

impl<'s, T: Real> Fft<'s, T> {
    /// For `batch` transforms with the given size in each of 1 to 3 dimensions.
    ///
    /// Any size works. Products of small primes, such as powers of 2, are the fastest.
    pub fn new(stream: &'s Stream, shape: &[usize], batch: usize) -> Result<Self> {
        let [len, _] = lens(shape, batch)?;
        Ok(Fft {
            plans: Plans::new(stream, shape, batch, [T::COMPLEX; 2])?,
            len,
            _type: PhantomData,
        })
    }

    /// The number of elements of the whole batch. Buffers need at least that many, and
    /// others stay as they are.
    #[allow(clippy::len_without_is_empty)] // never empty
    pub fn len(&self) -> usize {
        self.len
    }

    /// Queues the transform of `x` into `y`, and returns without waiting for it.
    pub fn forward(&mut self, x: &Buffer<Complex<T>>, y: &mut Buffer<Complex<T>>) -> Result<()> {
        self.run(FORWARD, x, y)
    }

    /// Queues the opposite of [`forward`](Self::forward).
    pub fn backward(&mut self, x: &Buffer<Complex<T>>, y: &mut Buffer<Complex<T>>) -> Result<()> {
        self.run(BACKWARD, x, y)
    }

    /// Like [`forward`](Self::forward), but replaces `x` by the result.
    pub fn forward_in_place(&mut self, x: &mut Buffer<Complex<T>>) -> Result<()> {
        self.run(FORWARD, x, x)
    }

    /// Like [`backward`](Self::backward), but replaces `x` by the result.
    pub fn backward_in_place(&mut self, x: &mut Buffer<Complex<T>>) -> Result<()> {
        self.run(BACKWARD, x, x)
    }

    /// The caller has `y` mutably, and `x` is another buffer or the same one.
    fn run(&mut self, way: usize, x: &Buffer<Complex<T>>, y: &Buffer<Complex<T>>) -> Result<()> {
        self.plans.run(way, x, self.len, y, self.len, |plan| {
            // SAFETY: both have as many elements as the plan needs and are on its
            // device.
            unsafe { T::complex(plan, x.raw(), y.raw(), SIGN[way]) }
        })
    }
}

/// Transforms real numbers into complex ones and back. Create one for each size and
/// keep it, because that is slow and it owns GPU memory.
///
/// The result only has the first `n / 2 + 1` elements of the last dimension, because the
/// others are the complex conjugates of these.
#[derive(Debug)]
pub struct RealFft<'s, T> {
    plans: Plans<'s>,
    /// Of the real and the complex buffer.
    lens: [usize; 2],
    _type: PhantomData<T>,
}

impl<'s, T: Real> RealFft<'s, T> {
    /// For `batch` transforms with the given size in each of 1 to 3 dimensions. These are
    /// the sizes for the real numbers. See also [`Fft::new`].
    pub fn new(stream: &'s Stream, shape: &[usize], batch: usize) -> Result<Self> {
        let lens = lens(shape, batch)?;
        Ok(RealFft {
            plans: Plans::new(stream, shape, batch, [T::TO_COMPLEX, T::TO_REAL])?,
            lens,
            _type: PhantomData,
        })
    }

    /// The number of real elements of the whole batch. Buffers need at least that many,
    /// and others stay as they are.
    pub fn real_len(&self) -> usize {
        self.lens[0]
    }

    /// The same for the complex elements.
    pub fn complex_len(&self) -> usize {
        self.lens[1]
    }

    /// Queues the transform of `x` into `y`, and returns without waiting for it.
    pub fn forward(&mut self, x: &Buffer<T>, y: &mut Buffer<Complex<T>>) -> Result<()> {
        let [real, complex] = self.lens;
        self.plans.run(FORWARD, x, real, y, complex, |plan| {
            // SAFETY: both have as many elements as the plan needs and are on its
            // device. They have different types, so they are not the same.
            unsafe { T::to_complex(plan, x.raw(), y.raw()) }
        })
    }

    /// Queues the opposite of [`forward`](Self::forward). This can leave **meaningless
    /// values in `x`**, so copy it first if you still need it.
    ///
    /// For results of `forward`, some elements are always real, such as the first. If they
    /// are not in `x`, no real numbers belong to it, and the result is not defined.
    pub fn backward(&mut self, x: &mut Buffer<Complex<T>>, y: &mut Buffer<T>) -> Result<()> {
        let [real, complex] = self.lens;
        self.plans.run(BACKWARD, x, complex, y, real, |plan| {
            // SAFETY: as in `forward`, and `x` may be overwritten.
            unsafe { T::to_real(plan, x.raw(), y.raw()) }
        })
    }
}

const FORWARD: usize = 0;
const BACKWARD: usize = 1;
const SIGN: [i32; 2] = [hf::HIPFFT_FORWARD, hf::HIPFFT_BACKWARD as i32];

/// A plan for each direction. They share their workspace, since work on one stream runs
/// in order.
#[derive(Debug)]
struct Plans<'s> {
    stream: &'s Stream,
    raw: [hf::hipfftHandle; 2],
    /// Freed after the plans, see `drop`.
    _work: Option<Buffer<u8>>,
}

// SAFETY: a plan may move between threads, but not be used by two at once, so there is no
// `Sync` and every transform takes `&mut self`.
unsafe impl Send for Plans<'_> {}

impl<'s> Plans<'s> {
    /// `shape` and `batch` must have passed `lens`.
    fn new(
        stream: &'s Stream,
        shape: &[usize],
        batch: usize,
        types: [hf::hipfftType; 2],
    ) -> Result<Self> {
        let mut plans = Plans {
            stream,
            raw: [null_mut(); 2],
            _work: None,
        };
        let count: usize = shape.iter().product();
        let mut sizes = shape.iter().map(|&n| n as i64).collect::<Vec<_>>();
        let mut work = 0;
        stream.device().with_current(|| {
            for (way, ty) in types.into_iter().enumerate() {
                // SAFETY: valid destinations, and `sizes` has one element per dimension.
                // Without `embed`, transforms are stored without gaps. A plan that
                // fails is destroyed by `drop`.
                unsafe {
                    check_fft("hipfftCreate", hf::hipfftCreate(&mut plans.raw[way]))?;
                    let plan = plans.raw[way];
                    check_fft(
                        "hipfftSetAutoAllocation",
                        hf::hipfftSetAutoAllocation(plan, 0),
                    )?;
                    if way == BACKWARD {
                        let code = hf::hipfftExtPlanScaleFactor(plan, 1.0 / count as f64);
                        check_fft("hipfftExtPlanScaleFactor", code)?;
                    }
                    let (rank, sizes, null) = (sizes.len() as i32, sizes.as_mut_ptr(), null_mut());
                    let mut needed = 0;
                    let code = hf::hipfftMakePlanMany64(
                        plan,
                        rank,
                        sizes,
                        null,
                        1,
                        0,
                        null,
                        1,
                        0,
                        ty,
                        batch as i64,
                        &mut needed,
                    );
                    check_fft("hipfftMakePlanMany64", code)?;
                    check_fft(
                        "hipfftSetStream",
                        hf::hipfftSetStream(plan, stream.as_raw()),
                    )?;
                    work = work.max(needed);
                }
            }
            Ok::<_, Error>(())
        })?;
        if work > 0 {
            // SAFETY: only hipFFT uses it, and does not expect anything in it.
            let mut buffer = unsafe { Buffer::<u8>::uninit(stream.device(), work)? };
            for plan in plans.raw {
                let to = buffer.as_mut_ptr().cast();
                // SAFETY: large enough for both plans, and lives longer than they do.
                stream.device().with_current(|| {
                    check_fft("hipfftSetWorkArea", unsafe {
                        hf::hipfftSetWorkArea(plan, to)
                    })
                })?;
            }
            plans._work = Some(buffer);
        }
        Ok(plans)
    }

    /// Checks the buffers and calls `f` with the plan for this direction.
    fn run<X, Y>(
        &mut self,
        way: usize,
        x: &Buffer<X>,
        x_len: usize,
        y: &Buffer<Y>,
        y_len: usize,
        f: impl FnOnce(hf::hipfftHandle) -> hf::hipfftResult,
    ) -> Result<()> {
        for (what, len, needed) in [("input", x.len(), x_len), ("output", y.len(), y_len)] {
            if len < needed {
                return Err(Error::InvalidTransform(format!(
                    "the {what} of the Fourier transform needs {needed} elements, not {len}"
                )));
            }
        }
        x.memory().use_on(self.stream)?;
        y.memory().use_on(self.stream)?;
        let plan = self.raw[way];
        let device = self.stream.device();
        device.with_current(|| check_fft("hipfftExec", f(plan)))
    }
}

impl Drop for Plans<'_> {
    fn drop(&mut self) {
        // Queued transforms may still use the tables of the plans.
        let _ = self.stream.synchronize();
        let _ = self.stream.device().with_current(|| {
            for plan in self.raw.into_iter().filter(|plan| !plan.is_null()) {
                // SAFETY: created by hipfftCreate and destroyed once.
                check_fft("hipfftDestroy", unsafe { hf::hipfftDestroy(plan) })?;
            }
            Ok::<_, Error>(())
        });
    }
}

/// The number of elements of a whole batch, and those that are left of it for the result
/// of a real transform.
fn lens(shape: &[usize], batch: usize) -> Result<[usize; 2]> {
    if !(1..=3).contains(&shape.len()) || shape.contains(&0) || batch == 0 {
        return Err(Error::InvalidTransform(format!(
            "a Fourier transform needs 1 to 3 dimensions and no sizes of 0, not {batch} of \
             {shape:?}"
        )));
    }
    let (last, others) = shape.split_last().expect("checked above");
    // With room for 16 bytes each, so that no size in bytes can overflow.
    let total = |last: usize| {
        let mut sizes = others.iter().chain([&batch, &16]);
        let bytes = sizes.try_fold(last, |n, &d| n.checked_mul(d))?;
        (bytes <= isize::MAX as usize).then_some(bytes / 16)
    };
    let (real, complex) = (total(*last), total(last / 2 + 1));
    real.zip(complex)
        .map(|(real, complex)| [real, complex])
        .ok_or(Error::SizeOverflow)
}

/// Element types of transforms: `f32` and `f64`.
pub trait Real: Pod + sealed::Transform {}
impl Real for f32 {}
impl Real for f64 {}

mod sealed {
    use super::{Complex, hf};
    use hf::{hipfftHandle as Plan, hipfftResult as Code, hipfftType as Type};

    /// # Safety
    /// As for the hipFFT functions.
    #[allow(clippy::missing_safety_doc)]
    pub trait Transform: Sized {
        const COMPLEX: Type;
        const TO_COMPLEX: Type;
        const TO_REAL: Type;
        unsafe fn complex(
            plan: Plan,
            x: *mut Complex<Self>,
            y: *mut Complex<Self>,
            sign: i32,
        ) -> Code;
        unsafe fn to_complex(plan: Plan, x: *mut Self, y: *mut Complex<Self>) -> Code;
        unsafe fn to_real(plan: Plan, x: *mut Complex<Self>, y: *mut Self) -> Code;
    }

    macro_rules! transform {
        ($t:ty, $c:ident $cf:ident, $f:ident $ff:ident, $b:ident $bf:ident) => {
            // SAFETY of all calls: guaranteed by the caller. `Complex` has the same layout
            // as the types of HIP, and device memory is aligned for all of them.
            impl Transform for $t {
                const COMPLEX: Type = Type::$c;
                const TO_COMPLEX: Type = Type::$f;
                const TO_REAL: Type = Type::$b;
                unsafe fn complex(
                    plan: Plan,
                    x: *mut Complex<Self>,
                    y: *mut Complex<Self>,
                    sign: i32,
                ) -> Code {
                    unsafe { hf::$cf(plan, x.cast(), y.cast(), sign) }
                }
                unsafe fn to_complex(plan: Plan, x: *mut Self, y: *mut Complex<Self>) -> Code {
                    unsafe { hf::$ff(plan, x, y.cast()) }
                }
                unsafe fn to_real(plan: Plan, x: *mut Complex<Self>, y: *mut Self) -> Code {
                    unsafe { hf::$bf(plan, x.cast(), y) }
                }
            }
        };
    }
    transform!(f32, HIPFFT_C2C hipfftExecC2C, HIPFFT_R2C hipfftExecR2C, HIPFFT_C2R hipfftExecC2R);
    transform!(f64, HIPFFT_Z2Z hipfftExecZ2Z, HIPFFT_D2Z hipfftExecD2Z, HIPFFT_Z2D hipfftExecZ2D);
}
