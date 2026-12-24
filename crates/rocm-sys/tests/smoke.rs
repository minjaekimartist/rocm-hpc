//! Calls into every library of `full` on a real GPU.
//! Run with `cargo test -p rocm-hpc-sys --features full`.
#![cfg(feature = "full")]

use rocm_sys::hip::*;
use rocm_sys::*;
use std::{
    ffi::{CStr, c_void},
    mem::size_of_val,
    ptr::null_mut,
};

/// Selects the first discrete GPU: an integrated one may lack library kernels.
fn setup() -> hipDeviceProp_t {
    unsafe {
        let mut n = 0;
        assert_eq!(hipGetDeviceCount(&mut n), hipError_t::hipSuccess);
        for i in 0..n {
            let mut p = hipDeviceProp_t::default();
            assert_eq!(hipGetDeviceProperties(&mut p, i), hipError_t::hipSuccess);
            if p.integrated == 0 {
                assert_eq!(hipSetDevice(i), hipError_t::hipSuccess);
                return p;
            }
        }
        panic!("no discrete AMD GPU among {n} devices");
    }
}

struct Buf<T>(*mut T, usize);
impl<T: Copy + Default> Buf<T> {
    fn new(data: &[T]) -> Self {
        unsafe {
            let mut p: *mut c_void = null_mut();
            assert_eq!(hipMalloc(&mut p, size_of_val(data)), hipError_t::hipSuccess);
            let e = hipMemcpy(
                p,
                data.as_ptr().cast(),
                size_of_val(data),
                hipMemcpyKind::hipMemcpyHostToDevice,
            );
            assert_eq!(e, hipError_t::hipSuccess);
            Buf(p.cast(), data.len())
        }
    }
    fn read(&self) -> Vec<T> {
        let mut v = vec![T::default(); self.1];
        unsafe {
            assert_eq!(hipDeviceSynchronize(), hipError_t::hipSuccess);
            let e = hipMemcpy(
                v.as_mut_ptr().cast(),
                self.0.cast(),
                size_of_val(&v[..]),
                hipMemcpyKind::hipMemcpyDeviceToHost,
            );
            assert_eq!(e, hipError_t::hipSuccess);
        }
        v
    }
}
impl<T> Drop for Buf<T> {
    fn drop(&mut self) {
        unsafe { hipFree(self.0.cast()) };
    }
}

#[test]
fn hip_properties_and_memcpy() {
    let p = setup();
    // Fields late in the struct catch layout mistakes.
    let arch = unsafe { CStr::from_ptr(p.gcnArchName.as_ptr()) }
        .to_str()
        .unwrap();
    assert!(arch.starts_with("gfx"), "{arch}");
    assert!(p.totalGlobalMem > 1 << 30);
    assert_eq!(Buf::new(&[1u32, 2, 3]).read(), [1, 2, 3]);
}

#[test]
fn hiprtc_kernel() {
    use hiprtc::*;
    let p = setup();
    let x = Buf::new(&[1.0f32, 2.0, 3.0, 4.0]);
    unsafe {
        let src = c"extern \"C\" __global__ void axpb(float* x, float a) { int i = threadIdx.x; x[i] = a * x[i] + 1; }";
        let mut prog = null_mut();
        assert_eq!(
            hiprtcCreateProgram(
                &mut prog,
                src.as_ptr(),
                c"k".as_ptr(),
                0,
                null_mut(),
                null_mut()
            ),
            hiprtcResult::HIPRTC_SUCCESS
        );
        let arch = CStr::from_ptr(p.gcnArchName.as_ptr()).to_str().unwrap();
        let opt = std::ffi::CString::new(format!("--offload-arch={arch}")).unwrap();
        let mut opts = [opt.as_ptr()];
        assert_eq!(
            hiprtcCompileProgram(prog, 1, opts.as_mut_ptr()),
            hiprtcResult::HIPRTC_SUCCESS
        );
        let mut n = 0;
        assert_eq!(
            hiprtcGetCodeSize(prog, &mut n),
            hiprtcResult::HIPRTC_SUCCESS
        );
        let mut code = vec![0u8; n];
        assert_eq!(
            hiprtcGetCode(prog, code.as_mut_ptr().cast()),
            hiprtcResult::HIPRTC_SUCCESS
        );
        hiprtcDestroyProgram(&mut prog);

        let (mut m, mut f) = (null_mut(), null_mut());
        assert_eq!(
            hipModuleLoadData(&mut m, code.as_ptr().cast()),
            hipError_t::hipSuccess
        );
        assert_eq!(
            hipModuleGetFunction(&mut f, m, c"axpb".as_ptr()),
            hipError_t::hipSuccess
        );
        let (mut ptr, mut a) = (x.0, 2.0f32);
        let mut args: [*mut c_void; 2] = [(&raw mut ptr).cast(), (&raw mut a).cast()];
        let e = hipModuleLaunchKernel(
            f,
            1,
            1,
            1,
            4,
            1,
            1,
            0,
            null_mut(),
            args.as_mut_ptr(),
            null_mut(),
        );
        assert_eq!(e, hipError_t::hipSuccess);
        assert_eq!(x.read(), [3.0, 5.0, 7.0, 9.0]);
        hipModuleUnload(m);
    }
}

#[test]
fn hipblas_sgemm() {
    use hipblas::*;
    setup();
    // Column-major [1 3; 2 4] * [5 7; 6 8].
    let (a, b, c) = (
        Buf::new(&[1.0f32, 2.0, 3.0, 4.0]),
        Buf::new(&[5.0f32, 6.0, 7.0, 8.0]),
        Buf::new(&[0.0f32; 4]),
    );
    unsafe {
        let mut h = null_mut();
        assert_eq!(
            hipblasCreate(&mut h),
            hipblasStatus_t::HIPBLAS_STATUS_SUCCESS
        );
        let n = hipblasOperation_t::HIPBLAS_OP_N;
        let s = hipblasSgemm(h, n, n, 2, 2, 2, &1.0, a.0, 2, b.0, 2, &0.0, c.0, 2);
        assert_eq!(s, hipblasStatus_t::HIPBLAS_STATUS_SUCCESS);
        assert_eq!(c.read(), [23.0, 34.0, 31.0, 46.0]);
        hipblasDestroy(h);
    }
}

#[test]
fn hipfft_impulse() {
    use hipfft::*;
    setup();
    let mut v = [float2::default(); 8];
    v[0].x = 1.0;
    let x = Buf::new(&v);
    unsafe {
        let mut plan: hipfftHandle = std::mem::zeroed();
        assert_eq!(
            hipfftPlan1d(&mut plan, 8, hipfftType::HIPFFT_C2C, 1),
            hipfftResult::HIPFFT_SUCCESS
        );
        assert_eq!(
            hipfftExecC2C(plan, x.0.cast(), x.0.cast(), HIPFFT_FORWARD),
            hipfftResult::HIPFFT_SUCCESS
        );
        assert!(x.read().iter().all(|c| c.x == 1.0 && c.y == 0.0));
        hipfftDestroy(plan);
    }
}

#[test]
fn hiprand_uniform_and_by_value_half() {
    use hiprand::*;
    setup();
    let (u, n) = (
        Buf::new(&[-1.0f32; 1024]),
        Buf::new(&[half::default(); 1024]),
    );
    unsafe {
        let mut g = null_mut();
        assert_eq!(
            hiprandCreateGenerator(&mut g, hiprandRngType::HIPRAND_RNG_PSEUDO_PHILOX4_32_10),
            hiprandStatus::HIPRAND_STATUS_SUCCESS
        );
        assert_eq!(
            hiprandGenerateUniform(g, u.0, 1024),
            hiprandStatus::HIPRAND_STATUS_SUCCESS
        );
        assert!(u.read().iter().all(|v| (0.0..=1.0).contains(v)));
        // mean 1.0, stddev 0.0: every sample is exactly 1.0 only if both args arrive intact.
        let s = hiprandGenerateNormalHalf(g, n.0, 1024, half { bits: 0x3C00 }, half { bits: 0 });
        assert_eq!(s, hiprandStatus::HIPRAND_STATUS_SUCCESS);
        assert!(n.read().iter().all(|h| h.bits == 0x3C00));
        hiprandDestroyGenerator(g);
    }
}

#[test]
fn hipsolver_cholesky() {
    use hipsolver::*;
    setup();
    let (a, info) = (Buf::new(&[4.0f32, 2.0, 2.0, 5.0]), Buf::new(&[-1i32]));
    unsafe {
        let ok = hipsolverStatus_t::HIPSOLVER_STATUS_SUCCESS;
        let mut h = null_mut();
        assert_eq!(hipsolverCreate(&mut h), ok);
        let lower = hipsolverFillMode_t::HIPBLAS_FILL_MODE_LOWER;
        let mut lwork = 0;
        assert_eq!(
            hipsolverSpotrf_bufferSize(h, lower, 2, a.0, 2, &mut lwork),
            ok
        );
        let work = Buf::new(&vec![0.0f32; lwork.max(1) as usize]);
        assert_eq!(
            hipsolverSpotrf(h, lower, 2, a.0, 2, work.0, lwork, info.0),
            ok
        );
        assert_eq!(info.read(), [0]);
        let l = a.read();
        assert!(
            (l[0] - 2.0).abs() < 1e-5 && (l[1] - 1.0).abs() < 1e-5 && (l[3] - 2.0).abs() < 1e-5,
            "{l:?}"
        );
        hipsolverDestroy(h);
    }
}

#[test]
fn miopen_relu() {
    use miopen::*;
    setup();
    let (x, y) = (Buf::new(&[-1.0f32, 2.0, -3.0, 4.0]), Buf::new(&[9.0f32; 4]));
    unsafe {
        let ok = miopenStatus_t::miopenStatusSuccess;
        let (mut h, mut t, mut act) = (null_mut(), null_mut(), null_mut());
        assert_eq!(miopenCreate(&mut h), ok);
        assert_eq!(miopenCreateTensorDescriptor(&mut t), ok);
        assert_eq!(
            miopenSet4dTensorDescriptor(t, miopenDataType_t::miopenFloat, 1, 1, 2, 2),
            ok
        );
        assert_eq!(miopenCreateActivationDescriptor(&mut act), ok);
        assert_eq!(
            miopenSetActivationDescriptor(
                act,
                miopenActivationMode_t::miopenActivationRELU,
                0.0,
                0.0,
                0.0
            ),
            ok
        );
        // Not optional: MIOpen dereferences both without a null check.
        let (alpha, beta) = (1.0f32, 0.0f32);
        assert_eq!(
            miopenActivationForward(
                h,
                act,
                (&raw const alpha).cast(),
                t,
                x.0.cast(),
                (&raw const beta).cast(),
                t,
                y.0.cast()
            ),
            ok
        );
        assert_eq!(y.read(), [0.0, 2.0, 0.0, 4.0]);
        miopenDestroyActivationDescriptor(act);
        miopenDestroyTensorDescriptor(t);
        miopenDestroy(h);
    }
}

#[test]
fn rccl_single_rank_allreduce() {
    use rccl::*;
    setup();
    let (x, y) = (Buf::new(&[1.0f32, 2.0]), Buf::new(&[0.0f32; 2]));
    unsafe {
        let ok = ncclResult_t::ncclSuccess;
        let mut id = ncclUniqueId::default();
        assert_eq!(ncclGetUniqueId(&mut id), ok);
        let mut comm = null_mut();
        assert_eq!(ncclCommInitRank(&mut comm, 1, id, 0), ok);
        let mut s = null_mut();
        assert_eq!(hipStreamCreate(&mut s), hipError_t::hipSuccess);
        assert_eq!(
            ncclAllReduce(
                x.0.cast(),
                y.0.cast(),
                2,
                ncclDataType_t::ncclFloat,
                ncclRedOp_t::ncclSum,
                comm,
                s
            ),
            ok
        );
        assert_eq!(hipStreamSynchronize(s), hipError_t::hipSuccess);
        assert_eq!(y.read(), [1.0, 2.0]);
        ncclCommDestroy(comm);
        hipStreamDestroy(s);
    }
}

#[test]
fn rocblas_dot_and_rocsolver_version() {
    use rocblas::*;
    setup();
    let x = Buf::new(&[1.0f32, 2.0, 3.0]);
    unsafe {
        let ok = rocblas_status::rocblas_status_success;
        let mut h = null_mut();
        assert_eq!(rocblas_create_handle(&mut h), ok);
        let mut r = 0.0;
        assert_eq!(rocblas_sdot(h, 3, x.0, 1, x.0, 1, &mut r), ok);
        assert_eq!(r, 14.0);
        rocblas_destroy_handle(h);
        let mut buf = [0; 64];
        assert_eq!(
            rocsolver::rocsolver_get_version_string(buf.as_mut_ptr(), 64),
            ok
        );
        assert_ne!(buf[0], 0);
    }
}

/// Handle creation is enough to show these link and initialise.
#[test]
fn remaining_libraries_initialise() {
    setup();
    unsafe {
        let mut h = null_mut();
        assert_eq!(
            hipsparse::hipsparseCreate(&mut h),
            hipsparse::hipsparseStatus_t::HIPSPARSE_STATUS_SUCCESS
        );
        hipsparse::hipsparseDestroy(h);

        let mut h = null_mut();
        assert_eq!(
            rocsparse::rocsparse_create_handle(&mut h),
            rocsparse::rocsparse_status::rocsparse_status_success
        );
        rocsparse::rocsparse_destroy_handle(h);

        let mut h = null_mut();
        assert_eq!(
            hiptensor::hiptensorCreate(&mut h),
            hiptensor::hiptensorStatus_t::HIPTENSOR_STATUS_SUCCESS
        );
        hiptensor::hiptensorDestroy(h);

        let mut h = null_mut();
        assert_eq!(
            hipblaslt::hipblasLtCreate(&mut h),
            hipblas::hipblasStatus_t::HIPBLAS_STATUS_SUCCESS
        );
        hipblaslt::hipblasLtDestroy(h);

        // An opaque 11 kB struct owned by the caller, not a pointer.
        let mut h = Box::new(hipsparselt::hipsparseLtHandle_t::default());
        assert_eq!(
            hipsparselt::hipsparseLtInit(&mut *h),
            hipsparse::hipsparseStatus_t::HIPSPARSE_STATUS_SUCCESS
        );
        hipsparselt::hipsparseLtDestroy(&*h);

        let (mut major, mut minor) = (0, 0);
        comgr::amd_comgr_get_version(&mut major, &mut minor);
        assert!(major >= 2);

        roctx::roctxRangePushA(c"smoke".as_ptr());
        roctx::roctxRangePop();
    }
}
