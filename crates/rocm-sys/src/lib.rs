//! Raw, unsafe bindings to AMD's HIP libraries, MIOpen and related ROCm libraries.
//!
//! Each module sits behind the feature of the same name; `full` enables all
//! but `amdsmi`, which can crash at exit when combined with `rccl`.
//! Modules re-export the HIP types they use, so `hipStream_t` is one type
//! everywhere. C enums are newtypes with associated constants, for example
//! `hipError_t::hipSuccess`, so unknown values from newer libraries are sound.
//!
//! `hipsolver` declares its own copies of a few hipBLAS/hipSPARSE types, as its
//! header does; their values match, but Rust sees distinct types.
//!
//! The files in `src/bindings` are generated. Do not edit them; run
//! `cargo run -p rocm-bindgen` instead.

#![allow(non_camel_case_types, non_snake_case, non_upper_case_globals)]
#![allow(clippy::all, rustdoc::all)]

/// HIP runtime (`libamdhip64`).
#[cfg(feature = "hip")]
#[path = "bindings/hip.rs"]
pub mod hip;

/// Runtime compilation of HIP C++ (`libhiprtc`).
#[cfg(feature = "hiprtc")]
#[path = "bindings/hiprtc.rs"]
pub mod hiprtc;

/// BLAS (`libhipblas`).
#[cfg(feature = "hipblas")]
#[path = "bindings/hipblas.rs"]
pub mod hipblas;

/// GEMM with fused epilogues (`libhipblaslt`).
#[cfg(feature = "hipblaslt")]
#[path = "bindings/hipblaslt.rs"]
pub mod hipblaslt;

/// FFT, including the `Xt` API (`libhipfft`).
#[cfg(feature = "hipfft")]
#[path = "bindings/hipfft.rs"]
pub mod hipfft;

/// Random numbers (`libhiprand`).
#[cfg(feature = "hiprand")]
#[path = "bindings/hiprand.rs"]
pub mod hiprand;

/// Dense and sparse solvers (`libhipsolver`).
#[cfg(feature = "hipsolver")]
#[path = "bindings/hipsolver.rs"]
pub mod hipsolver;

/// Sparse BLAS (`libhipsparse`).
#[cfg(feature = "hipsparse")]
#[path = "bindings/hipsparse.rs"]
pub mod hipsparse;

/// Structured-sparsity GEMM (`libhipsparselt`).
#[cfg(feature = "hipsparselt")]
#[path = "bindings/hipsparselt.rs"]
pub mod hipsparselt;

/// Tensor contractions (`libhiptensor`). A C++ API, bound through mangled names.
#[cfg(feature = "hiptensor")]
#[path = "bindings/hiptensor.rs"]
pub mod hiptensor;

/// Deep-learning primitives (`libMIOpen`).
#[cfg(feature = "miopen")]
#[path = "bindings/miopen.rs"]
pub mod miopen;

/// Multi-GPU collectives (`librccl`, NCCL-compatible names).
#[cfg(feature = "rccl")]
#[path = "bindings/rccl.rs"]
pub mod rccl;

/// Native BLAS behind hipBLAS (`librocblas`).
#[cfg(feature = "rocblas")]
#[path = "bindings/rocblas.rs"]
pub mod rocblas;

/// Native LAPACK behind hipSOLVER (`librocsolver`).
#[cfg(feature = "rocsolver")]
#[path = "bindings/rocsolver.rs"]
pub mod rocsolver;

/// Native library behind hipSPARSE (`librocsparse`).
#[cfg(feature = "rocsparse")]
#[path = "bindings/rocsparse.rs"]
pub mod rocsparse;

/// Code object manager (`libamd_comgr`).
#[cfg(feature = "comgr")]
#[path = "bindings/comgr.rs"]
pub mod comgr;

/// Profiler markers (`librocprofiler-sdk-roctx`).
#[cfg(feature = "roctx")]
#[path = "bindings/roctx.rs"]
pub mod roctx;

/// Device monitoring (`libamd_smi`).
#[cfg(feature = "amdsmi")]
#[path = "bindings/amdsmi.rs"]
pub mod amdsmi;
