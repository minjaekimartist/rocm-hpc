use crate::{
    Device, Grid,
    sys::{hip, hiprtc},
};
use std::{
    borrow::Cow,
    ffi::{CStr, c_char},
    fmt,
};

pub type Result<T> = std::result::Result<T, Error>;

#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum Error {
    /// A HIP call failed.
    Hip {
        call: &'static str,
        code: hip::hipError_t,
    },
    /// A hipRTC call failed for a reason other than the source code.
    Hiprtc {
        call: &'static str,
        code: hiprtc::hiprtcResult,
    },
    /// A rocBLAS call failed.
    #[cfg(feature = "rocblas")]
    Rocblas {
        call: &'static str,
        code: crate::sys::rocblas::rocblas_status,
    },
    /// A MIOpen call failed. MIOpen prints the details to stderr.
    #[cfg(feature = "miopen")]
    Miopen {
        call: &'static str,
        code: crate::sys::miopen::miopenStatus_t,
    },
    /// A hipFFT call failed.
    #[cfg(feature = "hipfft")]
    Hipfft {
        call: &'static str,
        code: crate::sys::hipfft::hipfftResult,
    },
    /// A hipRAND call failed.
    #[cfg(feature = "hiprand")]
    Hiprand {
        call: &'static str,
        code: crate::sys::hiprand::hiprandStatus_t,
    },
    /// A hipSPARSE call failed.
    #[cfg(feature = "hipsparse")]
    Hipsparse {
        call: &'static str,
        code: crate::sys::hipsparse::hipsparseStatus_t,
    },
    #[cfg(feature = "hipsparse")]
    Rocsparse {
        call: &'static str,
        code: crate::sys::rocsparse::rocsparse_status,
    },
    /// A tensor does not fit in its buffer, is empty, has more than 5 dimensions,
    /// or has more than `i32::MAX` elements.
    InvalidTensor {
        shape: Vec<usize>,
        offset: usize,
        len: usize,
    },
    /// The settings or shapes given to a neural network layer do not work
    /// together. Says why.
    InvalidLayer(String),
    /// A checkpoint could not be read or written, or does not contain what was
    /// asked for. Says why.
    Checkpoint(String),
    /// A file with results of `Blas::tune` could not be read or written.
    Tuning(String),
    /// A complex matrix is conjugated but not transposed, which happens with both `t` and
    /// `h`. rocBLAS cannot do that.
    OnlyConjugated,
    /// A matrix does not fit in its buffer, or `ld` is less than `rows`.
    InvalidMatrix {
        rows: usize,
        cols: usize,
        ld: usize,
        offset: usize,
        len: usize,
    },
    /// A batch does not fit in its buffer, or its outputs overlap.
    InvalidBatch {
        count: usize,
        stride: usize,
        offset: usize,
        len: usize,
    },
    /// The inputs and output of a batched product differ in batch size.
    BatchMismatch { a: usize, b: usize, c: usize },
    /// The (rows, columns) of a matrix product do not agree.
    ShapeMismatch {
        a: (usize, usize),
        b: (usize, usize),
        c: (usize, usize),
    },
    /// There are no random numbers with these properties. Says why.
    InvalidDistribution(String),
    /// The sizes or buffers given to a Fourier transform do not work. Says why.
    InvalidTransform(String),
    /// The matrix or vectors given to a solver or a sparse product do not work. Says why.
    InvalidSystem(String),
    /// A file with a sparse matrix could not be read or written. Says why.
    MatrixFile(String),
    /// A system has no unique solution. This column is the first that is a combination
    /// of those before it.
    Singular { column: usize },
    /// A matrix is not positive definite. The part with the first `size` rows and
    /// columns is the smallest that is not.
    NotPositiveDefinite { size: usize },
    /// The search for eigenvalues or singular values did not succeed.
    NoConvergence,
    /// The kernel source does not compile.
    Compile { log: String },
    /// The module has no kernel of this name.
    KernelNotFound(String),
    /// A grid dimension is zero, or has 2³² or more threads.
    InvalidGrid(Grid),
    /// A string passed to HIP contains a NUL character.
    InteriorNul,
    /// No GPU matched the request.
    NoDevice,
    /// Source and destination of a copy have different lengths.
    LengthMismatch { src: usize, dst: usize },
    /// A buffer or kernel lives on a different device than the stream using it,
    /// or two events that are compared do.
    DeviceMismatch { stream: Device, other: Device },
    /// The requested buffer is larger than the address space.
    SizeOverflow,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Hip { call, code } => {
                // SAFETY: HIP returns a static string, also for unknown codes.
                let msg = unsafe { text(hip::hipGetErrorString(*code)) };
                write!(f, "{call} failed: {msg} (code {})", code.0)
            }
            Error::Hiprtc { call, code } => {
                // SAFETY: hipRTC returns a static string, also for unknown codes.
                let msg = unsafe { text(hiprtc::hiprtcGetErrorString(*code)) };
                write!(f, "{call} failed: {msg} (code {})", code.0)
            }
            #[cfg(feature = "miopen")]
            Error::Miopen { call, code } => {
                use crate::sys::miopen::miopenStatus_t as S;
                let msg = match *code {
                    S::miopenStatusBadParm | S::miopenStatusInvalidValue => "invalid value",
                    S::miopenStatusAllocFailed => "out of memory",
                    S::miopenStatusInternalError => "internal error",
                    S::miopenStatusNotImplemented | S::miopenStatusUnsupportedOp => "not supported",
                    _ => "error",
                };
                write!(f, "{call}: {msg} (status {})", code.0)
            }
            #[cfg(feature = "hipsparse")]
            Error::Hipsparse { call, code } => {
                use crate::sys::hipsparse::hipsparseStatus_t as S;
                let msg = match *code {
                    S::HIPSPARSE_STATUS_ALLOC_FAILED => "out of memory",
                    S::HIPSPARSE_STATUS_INVALID_VALUE => "invalid value",
                    S::HIPSPARSE_STATUS_INTERNAL_ERROR => "internal error",
                    S::HIPSPARSE_STATUS_NOT_SUPPORTED => "not supported",
                    _ => "error",
                };
                write!(f, "{call} failed: {msg} (status {})", code.0)
            }
            #[cfg(feature = "hipsparse")]
            Error::Rocsparse { call, code } => {
                use crate::sys::rocsparse::rocsparse_status as S;
                let msg = match *code {
                    S::rocsparse_status_memory_error => "out of memory",
                    S::rocsparse_status_invalid_size => "invalid size",
                    S::rocsparse_status_invalid_value => "invalid value",
                    S::rocsparse_status_internal_error => "internal error",
                    S::rocsparse_status_not_implemented => "not supported",
                    _ => "error",
                };
                write!(f, "{call} failed: {msg} (status {})", code.0)
            }
            #[cfg(feature = "hiprand")]
            Error::Hiprand { call, code } => {
                use crate::sys::hiprand::hiprandStatus as S;
                let msg = match *code {
                    S::HIPRAND_STATUS_ALLOCATION_FAILED => "out of memory",
                    S::HIPRAND_STATUS_LAUNCH_FAILURE => "could not launch the kernel",
                    S::HIPRAND_STATUS_INTERNAL_ERROR => "internal error",
                    S::HIPRAND_STATUS_NOT_IMPLEMENTED => "not supported",
                    _ => "error",
                };
                write!(f, "{call} failed: {msg} (code {})", code.0)
            }
            #[cfg(feature = "hipfft")]
            Error::Hipfft { call, code } => {
                use crate::sys::hipfft::hipfftResult as S;
                let msg = match *code {
                    S::HIPFFT_ALLOC_FAILED | S::HIPFFT_NO_WORKSPACE => "out of memory",
                    S::HIPFFT_INVALID_VALUE | S::HIPFFT_INVALID_SIZE => "invalid value",
                    S::HIPFFT_INTERNAL_ERROR => "internal error",
                    S::HIPFFT_NOT_IMPLEMENTED | S::HIPFFT_NOT_SUPPORTED => "not supported",
                    _ => "error",
                };
                write!(f, "{call} failed: {msg} (code {})", code.0)
            }
            Error::InvalidTensor { shape, offset, len } => write!(
                f,
                "tensor of shape {shape:?} at offset {offset} is not valid for a buffer of {len} \
                 elements"
            ),
            Error::InvalidLayer(reason) | Error::Checkpoint(reason) | Error::MatrixFile(reason) => {
                f.write_str(reason)
            }
            Error::Tuning(reason) => f.write_str(reason),
            #[cfg(feature = "rocblas")]
            Error::Rocblas { call, code } => {
                use crate::sys::rocblas::rocblas_status as S;
                let msg = match *code {
                    S::rocblas_status_not_implemented => "not implemented",
                    S::rocblas_status_memory_error => "out of memory",
                    S::rocblas_status_internal_error => "internal error",
                    S::rocblas_status_arch_mismatch => "GPU not supported",
                    S::rocblas_status_excluded_from_build => "excluded from this rocBLAS build",
                    _ => "error",
                };
                write!(f, "{call} failed: {msg} (code {})", code.0)
            }
            Error::OnlyConjugated => write!(
                f,
                "a matrix cannot be conjugated without being transposed (both `t` and `h`)"
            ),
            Error::InvalidMatrix {
                rows,
                cols,
                ld,
                offset,
                len,
            } => write!(
                f,
                "{rows}x{cols} matrix with ld {ld} at offset {offset} \
                 does not fit in a buffer of {len} elements"
            ),
            Error::InvalidBatch {
                count,
                stride,
                offset,
                len,
            } => write!(
                f,
                "batch of {count} matrices with stride {stride} at offset {offset} \
                 overlaps itself or does not fit in a buffer of {len} elements"
            ),
            Error::BatchMismatch { a, b, c } => {
                write!(f, "batch sizes differ: {a} and {b} inputs, {c} outputs")
            }
            Error::ShapeMismatch { a, b, c } => write!(
                f,
                "cannot multiply {}x{} by {}x{} into {}x{}",
                a.0, a.1, b.0, b.1, c.0, c.1
            ),
            Error::InvalidSystem(reason)
            | Error::InvalidTransform(reason)
            | Error::InvalidDistribution(reason) => f.write_str(reason),
            Error::Singular { column } => write!(
                f,
                "the matrix is singular: column {column} depends on those before it"
            ),
            Error::NotPositiveDefinite { size } => write!(
                f,
                "the matrix is not positive definite, already in its first {size} rows and columns"
            ),
            Error::NoConvergence => {
                f.write_str("the eigenvalues or singular values did not converge")
            }
            Error::Compile { log } => write!(f, "kernel does not compile:\n{log}"),
            Error::KernelNotFound(name) => write!(
                f,
                "no kernel named `{name}`; is it declared `extern \"C\" __global__`?"
            ),
            Error::InvalidGrid(grid) => write!(f, "invalid grid: {grid}"),
            Error::InteriorNul => f.write_str("string contains a NUL character"),
            Error::NoDevice => f.write_str("no matching AMD GPU found"),
            Error::LengthMismatch { src, dst } => {
                write!(f, "copy source has {src} elements, destination has {dst}")
            }
            Error::DeviceMismatch { stream, other } => write!(
                f,
                "expected everything on device {}, but something is on device {}",
                stream.ordinal(),
                other.ordinal()
            ),
            Error::SizeOverflow => f.write_str("buffer size overflows"),
        }
    }
}

impl std::error::Error for Error {}

pub(crate) fn check(call: &'static str, code: hip::hipError_t) -> Result<()> {
    if code == hip::hipError_t::hipSuccess {
        Ok(())
    } else {
        Err(Error::Hip { call, code })
    }
}

pub(crate) fn check_rtc(call: &'static str, code: hiprtc::hiprtcResult) -> Result<()> {
    if code == hiprtc::hiprtcResult::HIPRTC_SUCCESS {
        Ok(())
    } else {
        Err(Error::Hiprtc { call, code })
    }
}

#[cfg(feature = "rocblas")]
pub(crate) fn check_blas(
    call: &'static str,
    code: crate::sys::rocblas::rocblas_status,
) -> Result<()> {
    use crate::sys::rocblas::rocblas_status as S;
    match code {
        // Perf-degraded means correct results from a slower path.
        S::rocblas_status_success | S::rocblas_status_perf_degraded => Ok(()),
        _ => Err(Error::Rocblas { call, code }),
    }
}

#[cfg(feature = "hipsparse")]
pub(crate) fn check_sparse(
    call: &'static str,
    code: crate::sys::hipsparse::hipsparseStatus_t,
) -> Result<()> {
    match code {
        crate::sys::hipsparse::hipsparseStatus_t::HIPSPARSE_STATUS_SUCCESS => Ok(()),
        _ => Err(Error::Hipsparse { call, code }),
    }
}

#[cfg(feature = "hipsparse")]
pub(crate) fn check_rocsparse(
    call: &'static str,
    code: crate::sys::rocsparse::rocsparse_status,
) -> Result<()> {
    match code {
        crate::sys::rocsparse::rocsparse_status::rocsparse_status_success => Ok(()),
        _ => Err(Error::Rocsparse { call, code }),
    }
}

#[cfg(feature = "hipfft")]
pub(crate) fn check_fft(call: &'static str, code: crate::sys::hipfft::hipfftResult) -> Result<()> {
    match code {
        crate::sys::hipfft::hipfftResult::HIPFFT_SUCCESS => Ok(()),
        _ => Err(Error::Hipfft { call, code }),
    }
}

#[cfg(feature = "hiprand")]
pub(crate) fn check_rand(
    call: &'static str,
    code: crate::sys::hiprand::hiprandStatus_t,
) -> Result<()> {
    match code {
        crate::sys::hiprand::hiprandStatus::HIPRAND_STATUS_SUCCESS => Ok(()),
        _ => Err(Error::Hiprand { call, code }),
    }
}

#[cfg(feature = "miopen")]
pub(crate) fn check_miopen(
    call: &'static str,
    code: crate::sys::miopen::miopenStatus_t,
) -> Result<()> {
    match code {
        crate::sys::miopen::miopenStatus_t::miopenStatusSuccess => Ok(()),
        _ => Err(Error::Miopen { call, code }),
    }
}

/// # Safety
/// `p` must be null or a static NUL-terminated string.
unsafe fn text(p: *const c_char) -> Cow<'static, str> {
    if p.is_null() {
        return "unknown error".into();
    }
    // SAFETY: guaranteed by the caller.
    unsafe { CStr::from_ptr(p) }.to_string_lossy()
}
