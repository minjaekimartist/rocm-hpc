//! Safe Rust access to AMD GPUs through HIP.
//!
//! ```no_run
//! use hpc::{Buffer, Device, Stream};
//!
//! # fn main() -> hpc::Result<()> {
//! let device = Device::first_discrete()?;
//! let stream = Stream::new(device)?;
//! let a = Buffer::from_slice(&stream, &[1.0f32, 2.0, 3.0])?;
//! let mut b = Buffer::zeroed(&stream, a.len())?;
//! stream.copy(&a, &mut b)?;
//! assert_eq!(stream.read(&b)?, [1.0, 2.0, 3.0]);
//! # Ok(())
//! # }
//! ```
//!
//! To run your own code on the GPU, see [`Module::compile`] and
//! [`Stream::launch`].
//!
//! To load data while the GPU computes, see [`Stream::upload`] and [`Event`].
//!
//! To create buffers in a hot loop, use a [`Pool`].
//!
//! With the `rocblas` feature, the `blas` module multiplies matrices. With
//! `rocsolver`, the `solver` module solves linear systems and finds eigenvalues. With
//! `hipfft`, the `fft` module computes Fourier transforms. With
//! `hipsparse`, the `sparse` module works with sparse matrices. With `hiprand`, the
//! `random` module makes random numbers. With
//! the `miopen` feature, the `nn` module runs neural network layers.
//!
//! For anything not wrapped yet, use [`sys`] with [`Stream::as_raw`] and
//! [`Buffer::as_ptr`].

#[cfg(feature = "rocblas")]
pub mod blas;
mod buffer;
mod cache;
mod device;
mod error;
mod event;
#[cfg(feature = "hipfft")]
pub mod fft;
mod host;
mod kernel;
#[cfg(feature = "miopen")]
pub mod nn;
mod pool;
#[cfg(feature = "hiprand")]
pub mod random;
#[cfg(feature = "rocsolver")]
pub mod solver;
#[cfg(feature = "hipsparse")]
pub mod sparse;
mod stream;

pub use buffer::Buffer;
pub use bytemuck::Pod;
pub use cache::cache_dir;
pub use device::{Device, DeviceInfo};
pub use error::{Error, Result};
pub use event::Event;
pub use host::{HostBuffer, Transfer};
pub use kernel::{Arg, Args, Grid, Kernel, Module};
pub use pool::{Pool, PoolStats};
/// The raw bindings this crate is built on.
pub use rocm_sys as sys;
pub use stream::Stream;

/// Runs the code in the README as tests.
#[cfg(all(doctest, feature = "rocblas", feature = "miopen"))]
#[doc = include_str!("../README.md")]
struct Readme;
