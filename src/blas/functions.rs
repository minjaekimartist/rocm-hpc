//! Calling the variants of a routine for each element type.

use super::{Complex, rb};

/// Arguments as rocBLAS declares them. Its complex types have the same layout as ours.
pub trait Argument {
    type Raw;
    fn raw(self) -> Self::Raw;
}

macro_rules! arguments {
    ($($t:ty => $raw:ty: $convert:expr;)*) => {$(
        impl Argument for $t {
            type Raw = $raw;
            fn raw(self) -> $raw {
                $convert(self)
            }
        }
    )*};
}
arguments! {
    i64 => i64: |x| x;
    rb::rocblas_operation => rb::rocblas_operation: |x| x;
    rb::rocblas_side => rb::rocblas_side: |x| x;
    rb::rocblas_fill => rb::rocblas_fill: |x| x;
    rb::rocblas_diagonal => rb::rocblas_diagonal: |x| x;
    *mut f32 => *mut f32: |x| x;
    *mut f64 => *mut f64: |x| x;
    *const Complex<f32> => *const rb::rocblas_float_complex: <*const _>::cast;
    *const Complex<f64> => *const rb::rocblas_double_complex: <*const _>::cast;
    *mut Complex<f32> => *mut rb::rocblas_float_complex: <*mut _>::cast;
    *mut Complex<f64> => *mut rb::rocblas_double_complex: <*mut _>::cast;
}
#[cfg(feature = "rocsolver")]
arguments! {
    i32 => i32: |x| x;
    *const i32 => *const i32: |x| x;
    *const f32 => *const f32: |x| x;
    *const f64 => *const f64: |x| x;
    *mut i32 => *mut i32: |x| x;
    *mut i64 => *mut i64: |x| x;
    crate::sys::rocsolver::rocblas_evect => crate::sys::rocsolver::rocblas_evect: |x| x;
}

/// Declares a trait with functions that exist for `f32`, `f64`, and complex numbers of
/// them, and implements it.
macro_rules! functions {
    ($trait:ident: $($name:ident($($arg:ident: $ty:ty),*)
        = $single:path, $double:path, $complex:path, $double_complex:path;)*) => {
        /// The same arguments as in rocBLAS and rocSOLVER.
        ///
        /// # Safety
        /// As for those functions.
        #[allow(clippy::missing_safety_doc, clippy::too_many_arguments)]
        pub trait $trait: Sized {
            $(unsafe fn $name(
                h: $crate::sys::rocblas::rocblas_handle,
                $($arg: $ty),*
            ) -> $crate::sys::rocblas::rocblas_status
            where
                Self: $crate::blas::Float;)*
        }
        $crate::blas::functions::functions!(
            @real $trait for f32: $($name($($arg: $ty),*) = $single;)*
        );
        $crate::blas::functions::functions!(
            @real $trait for f64: $($name($($arg: $ty),*) = $double;)*
        );
        $crate::blas::functions::functions!(
            @complex $trait for $crate::blas::Complex<f32>:
            $($name($($arg: $ty),*) = $complex;)*
        );
        $crate::blas::functions::functions!(
            @complex $trait for $crate::blas::Complex<f64>:
            $($name($($arg: $ty),*) = $double_complex;)*
        );
    };
    (@real $trait:ident for $t:ty: $($name:ident($($arg:ident: $ty:ty),*) = $f:path;)*) => {
        impl $trait for $t {
            $(unsafe fn $name(
                h: $crate::sys::rocblas::rocblas_handle,
                $($arg: $ty),*
            ) -> $crate::sys::rocblas::rocblas_status {
                // SAFETY: guaranteed by the caller.
                unsafe { $f(h, $($arg),*) }
            })*
        }
    };
    (@complex $trait:ident for $t:ty: $($name:ident($($arg:ident: $ty:ty),*) = $f:path;)*) => {
        impl $trait for $t {
            $(unsafe fn $name(
                h: $crate::sys::rocblas::rocblas_handle,
                $($arg: $ty),*
            ) -> $crate::sys::rocblas::rocblas_status {
                use $crate::blas::functions::Argument;
                // SAFETY: guaranteed by the caller.
                unsafe { $f(h, $($arg.raw()),*) }
            })*
        }
    };
}
pub(crate) use functions;
