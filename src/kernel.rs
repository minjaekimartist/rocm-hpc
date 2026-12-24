use crate::{
    Buffer, Device, Stream,
    cache::Entry,
    error::{Error, Result, check, check_rtc},
    sys::{hip, hiprtc},
};
use bytemuck::Pod;
use std::{
    ffi::{CStr, CString, c_void},
    fmt,
    path::Path,
    ptr::{null, null_mut},
    sync::Arc,
};

/// GPU code loaded on one device.
///
/// Kernels keep their module loaded, so it can be dropped once you have them.
#[derive(Debug, Clone)]
pub struct Module(Arc<Loaded>);

#[derive(Debug)]
struct Loaded {
    raw: hip::hipModule_t,
    device: Device,
}

// SAFETY: HIP modules are not tied to a thread, and only read after loading.
unsafe impl Send for Loaded {}
unsafe impl Sync for Loaded {}

impl Module {
    /// Compiles HIP C++ for `device` and loads it.
    ///
    /// Declare kernels `extern "C" __global__ void name(...)`, so that they can
    /// be found by name. `options` are passed to the compiler, e.g. `-O3` or
    /// `-DN=4`; the target architecture is added for you.
    ///
    /// Compiling is slow. Do it once and keep the kernels. To also not repeat it when
    /// the program runs again, use [`compile_cached`](Self::compile_cached).
    pub fn compile(device: Device, source: &str, options: &[&str]) -> Result<Self> {
        let code = compile(device, source, options)?;
        // SAFETY: hipRTC produced this code object for this device.
        unsafe { Self::load(device, &code) }
    }

    /// Like [`compile`](Self::compile), but keeps the result in a file in `dir`, and
    /// uses that the next time.
    ///
    /// Compiles again if the source, the options, the version of HIP or the type of GPU
    /// is another. **Changes in files that the source includes are not noticed**, except
    /// for those that come with HIP.
    ///
    /// Creates `dir` if needed. If files cannot be read or written, this only compiles.
    /// Old files are never deleted, but you can do so at any time.
    ///
    /// The code in the files runs on the GPU, so only use a directory that nobody else
    /// can write to, such as a new one in [`cache_dir`](crate::cache_dir).
    pub fn compile_cached(
        device: Device,
        source: &str,
        options: &[&str],
        dir: impl AsRef<Path>,
    ) -> Result<Self> {
        let entry = Entry::new(dir.as_ref(), device, source, options)?;
        if let Some(code) = entry.read() {
            // SAFETY: the file is complete, and we wrote it with code that hipRTC
            // produced for this type of GPU.
            if let Ok(module) = unsafe { Self::load(device, &code) } {
                return Ok(module);
            }
        }
        let code = compile(device, source, options)?;
        // SAFETY: as in `compile`.
        let module = unsafe { Self::load(device, &code) }?;
        let _ = entry.write(&code); // only makes the next time slower
        Ok(module)
    }

    /// Loads a code object compiled ahead of time, for example with
    /// `amdclang++ --offload-device-only`.
    ///
    /// # Safety
    /// `code` must be a complete, well-formed code object or fat binary. HIP is
    /// not told its length and trusts the sizes stored inside.
    pub unsafe fn load(device: Device, code: &[u8]) -> Result<Self> {
        let mut raw = null_mut();
        // SAFETY: guaranteed by the caller.
        device.with_current(|| {
            check("hipModuleLoadData", unsafe {
                hip::hipModuleLoadData(&mut raw, code.as_ptr().cast())
            })
        })?;
        Ok(Module(Arc::new(Loaded { raw, device })))
    }

    /// Looks up a kernel by name.
    pub fn kernel(&self, name: &str) -> Result<Kernel> {
        let c_name = CString::new(name).map_err(|_| Error::InteriorNul)?;
        let mut raw = null_mut();
        // SAFETY: the module is loaded and the name is NUL-terminated.
        let code = unsafe { hip::hipModuleGetFunction(&mut raw, self.0.raw, c_name.as_ptr()) };
        if code == hip::hipError_t::hipErrorNotFound {
            return Err(Error::KernelNotFound(name.into()));
        }
        check("hipModuleGetFunction", code)?;
        Ok(Kernel {
            raw,
            module: self.clone(),
        })
    }

    pub fn device(&self) -> Device {
        self.0.device
    }
}

impl Drop for Loaded {
    fn drop(&mut self) {
        // HIP does not promise that unloading waits for running kernels.
        let _ = self.device.with_current(|| {
            // SAFETY: loaded by hipModuleLoadData and unloaded once.
            unsafe {
                let _ = hip::hipDeviceSynchronize();
                check("hipModuleUnload", hip::hipModuleUnload(self.raw))
            }
        });
    }
}

/// A function that runs on the GPU. See [`Stream::launch`].
#[derive(Debug, Clone)]
pub struct Kernel {
    raw: hip::hipFunction_t,
    module: Module,
}

// SAFETY: the handle is immutable and kept valid by `module`.
unsafe impl Send for Kernel {}
unsafe impl Sync for Kernel {}

impl Kernel {
    pub fn device(&self) -> Device {
        self.module.device()
    }

    /// The HIP handle, for use with [`sys`](crate::sys).
    pub fn as_raw(&self) -> hip::hipFunction_t {
        self.raw
    }
}

/// How many threads to launch: `blocks` × `block_size` in each of x, y, z.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Grid {
    pub blocks: [u32; 3],
    pub block_size: [u32; 3],
}

impl Grid {
    /// A one-dimensional grid.
    pub fn new(blocks: u32, block_size: u32) -> Self {
        Grid {
            blocks: [blocks, 1, 1],
            block_size: [block_size, 1, 1],
        }
    }

    /// The smallest one-dimensional grid with at least `threads` threads.
    ///
    /// It rounds up to whole blocks, so the kernel must still check its index
    /// against the real length.
    ///
    /// # Panics
    /// If `block_size` is 0.
    pub fn covering(threads: u32, block_size: u32) -> Self {
        Grid::new(threads.div_ceil(block_size), block_size)
    }

    fn check(&self) -> Result<()> {
        let ok = self
            .blocks
            .iter()
            .zip(self.block_size)
            .all(|(&b, s)| b > 0 && s > 0 && b.checked_mul(s).is_some());
        if ok {
            Ok(())
        } else {
            Err(Error::InvalidGrid(*self))
        }
    }
}

impl Stream {
    /// Queues a kernel and returns without waiting for it.
    ///
    /// `args` is a tuple matching the kernel's parameters: `&Buffer<T>` for
    /// `const T*`, `&mut Buffer<T>` for `T*`, and plain values for the rest.
    ///
    /// ```no_run
    /// # use hpc::*;
    /// # fn main() -> Result<()> {
    /// # let stream = Stream::new(Device::first_discrete()?)?;
    /// let module = Module::compile(stream.device(), r#"
    ///     extern "C" __global__ void scale(float* x, float a, unsigned n) {
    ///         unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    ///         if (i < n) x[i] *= a;
    ///     }
    /// "#, &["-O3"])?;
    /// let scale = module.kernel("scale")?;
    ///
    /// let mut x = Buffer::from_slice(&stream, &[1.0f32; 1000])?;
    /// // SAFETY: the arguments match the kernel, which stays within `n`.
    /// unsafe { stream.launch(&scale, Grid::covering(1000, 256), (&mut x, 2.0f32, 1000u32))? };
    /// assert_eq!(stream.read(&x)?, [2.0; 1000]);
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// # Safety
    /// Nothing about the kernel is checked. You must ensure that:
    /// - `args` has the number and exact types of the kernel's parameters. Mind
    ///   literals: `2.0` is an `f64` in Rust, so write `2.0f32` for `float`.
    /// - the kernel stays inside its buffers and does not write to those passed
    ///   as `&Buffer`.
    /// - no other stream uses the same buffers at the same time in a way that
    ///   conflicts.
    ///
    /// A kernel that accesses invalid memory usually aborts the whole process.
    pub unsafe fn launch<A: Args>(&self, kernel: &Kernel, grid: Grid, args: A) -> Result<()> {
        self.on_device(kernel.device())?;
        grid.check()?;
        let mut params = Vec::new();
        args.for_each(&mut |arg| {
            arg.use_on(self)?;
            params.push(arg.param().cast_mut());
            Ok(())
        })?;
        let ([gx, gy, gz], [bx, by, bz]) = (grid.blocks, grid.block_size);
        // SAFETY: the arguments match by contract, and HIP copies them before
        // returning. Dropping buffers or the module early is fine.
        check("hipModuleLaunchKernel", unsafe {
            hip::hipModuleLaunchKernel(
                kernel.raw,
                gx,
                gy,
                gz,
                bx,
                by,
                bz,
                0,
                self.as_raw(),
                params.as_mut_ptr(),
                null_mut(),
            )
        })
    }
}

/// A single kernel argument. Implemented for buffer references and [`Pod`] values.
///
/// # Safety
/// `param` must point to the bytes the kernel receives, valid while `self` is.
pub unsafe trait Arg {
    #[doc(hidden)]
    fn param(&self) -> *const c_void;
    /// Called before the kernel is launched on `stream`.
    #[doc(hidden)]
    fn use_on(&self, _stream: &Stream) -> Result<()> {
        Ok(())
    }
}

// SAFETY: the value itself is the argument.
unsafe impl<T: Pod> Arg for T {
    fn param(&self) -> *const c_void {
        (&raw const *self).cast()
    }
}

// SAFETY: the argument is the device address stored in the buffer.
unsafe impl<T> Arg for &Buffer<T> {
    fn param(&self) -> *const c_void {
        self.address_of_ptr()
    }
    fn use_on(&self, stream: &Stream) -> Result<()> {
        self.memory().use_on(stream)
    }
}

// SAFETY: as above.
unsafe impl<T> Arg for &mut Buffer<T> {
    fn param(&self) -> *const c_void {
        self.address_of_ptr()
    }
    fn use_on(&self, stream: &Stream) -> Result<()> {
        self.memory().use_on(stream)
    }
}

/// Kernel arguments: a tuple of up to 16 [`Arg`]s.
pub trait Args {
    #[doc(hidden)]
    fn for_each(&self, f: &mut dyn FnMut(&dyn Arg) -> Result<()>) -> Result<()>;
}

macro_rules! impl_args {
    ($($name:ident)*) => {
        impl<$($name: Arg),*> Args for ($($name,)*) {
            #[allow(non_snake_case, unused_variables)]
            fn for_each(&self, f: &mut dyn FnMut(&dyn Arg) -> Result<()>) -> Result<()> {
                let ($($name,)*) = self;
                $(f($name)?;)*
                Ok(())
            }
        }
    };
}

macro_rules! impl_args_up_to {
    () => { impl_args!(); };
    ($first:ident $($rest:ident)*) => {
        impl_args!($first $($rest)*);
        impl_args_up_to!($($rest)*);
    };
}

impl_args_up_to!(A B C D E F G H I J K L M N O P);

/// Destroys the hipRTC program on every return path.
struct Program(hiprtc::hiprtcProgram);

impl Drop for Program {
    fn drop(&mut self) {
        // SAFETY: created by hiprtcCreateProgram and destroyed once.
        unsafe { hiprtc::hiprtcDestroyProgram(&mut self.0) };
    }
}

fn compile(device: Device, source: &str, options: &[&str]) -> Result<Vec<u8>> {
    let c = |s: &str| CString::new(s).map_err(|_| Error::InteriorNul);
    let source = c(source)?;
    let mut options = options.iter().map(|o| c(o)).collect::<Result<Vec<_>>>()?;
    options.push(c(&format!("--offload-arch={}", device.info()?.arch))?);
    let option_ptrs: Vec<_> = options.iter().map(|o| o.as_ptr()).collect();

    // SAFETY: all strings are NUL-terminated and outlive the calls; output
    // buffers have the size hipRTC asked for.
    unsafe {
        let mut raw = null_mut();
        check_rtc(
            "hiprtcCreateProgram",
            hiprtc::hiprtcCreateProgram(
                &mut raw,
                source.as_ptr(),
                c"kernel.hip".as_ptr(),
                0,
                null(),
                null(),
            ),
        )?;
        let program = Program(raw);

        let code =
            hiprtc::hiprtcCompileProgram(program.0, option_ptrs.len() as i32, option_ptrs.as_ptr());
        if code == hiprtc::hiprtcResult::HIPRTC_ERROR_COMPILATION {
            return Err(Error::Compile { log: log(&program) });
        }
        check_rtc("hiprtcCompileProgram", code)?;

        let mut size = 0;
        check_rtc(
            "hiprtcGetCodeSize",
            hiprtc::hiprtcGetCodeSize(program.0, &mut size),
        )?;
        let mut binary = vec![0u8; size];
        check_rtc(
            "hiprtcGetCode",
            hiprtc::hiprtcGetCode(program.0, binary.as_mut_ptr().cast()),
        )?;
        Ok(binary)
    }
}

fn log(program: &Program) -> String {
    let mut size = 0;
    // SAFETY: the program is alive. One spare byte keeps the text terminated.
    unsafe {
        hiprtc::hiprtcGetProgramLogSize(program.0, &mut size);
        let mut text = vec![0u8; size + 1];
        if size > 0 {
            hiprtc::hiprtcGetProgramLog(program.0, text.as_mut_ptr().cast());
        }
        CStr::from_bytes_until_nul(&text)
            .map(|s| s.to_string_lossy().trim_end().to_owned())
            .unwrap_or_default()
    }
}

impl fmt::Display for Grid {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{:?} blocks of {:?} threads",
            self.blocks, self.block_size
        )
    }
}
