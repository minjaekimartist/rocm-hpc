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

/// # Safety
/// `p` must be null or a static NUL-terminated string.
unsafe fn text(p: *const c_char) -> Cow<'static, str> {
    if p.is_null() {
        return "unknown error".into();
    }
    // SAFETY: guaranteed by the caller.
    unsafe { CStr::from_ptr(p) }.to_string_lossy()
}
