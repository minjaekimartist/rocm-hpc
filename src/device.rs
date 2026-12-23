use crate::{
    error::{Error, Result, check},
    sys::hip,
};
use std::ffi::CStr;

/// A GPU known to exist. Cheap to copy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Device(i32);

#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct DeviceInfo {
    /// Marketing name, e.g. `AMD Instinct MI100`.
    pub name: String,
    /// Target ID for compilers, e.g. `gfx908:sramecc+:xnack-`.
    pub arch: String,
    /// Device memory in bytes.
    pub total_memory: usize,
    /// Whether this GPU is part of the CPU package.
    pub integrated: bool,
}

impl Device {
    pub fn new(ordinal: usize) -> Result<Self> {
        let n = count()?;
        i32::try_from(ordinal)
            .ok()
            .filter(|&i| i < n)
            .map(Device)
            .ok_or(Error::NoDevice)
    }

    /// Every GPU HIP can see, integrated ones included.
    pub fn all() -> Result<Vec<Self>> {
        Ok((0..count()?).map(Device).collect())
    }

    /// The first GPU that is not integrated into the CPU.
    pub fn first_discrete() -> Result<Self> {
        for d in Self::all()? {
            if !d.info()?.integrated {
                return Ok(d);
            }
        }
        Err(Error::NoDevice)
    }

    pub fn ordinal(self) -> usize {
        self.0 as usize
    }

    pub fn info(self) -> Result<DeviceInfo> {
        let mut p = Box::new(hip::hipDeviceProp_t::default());
        // SAFETY: `p` is a valid destination; HIP NUL-terminates the strings.
        unsafe {
            check(
                "hipGetDeviceProperties",
                hip::hipGetDeviceProperties(&mut *p, self.0),
            )?;
            let text = |s: &[_]| CStr::from_ptr(s.as_ptr()).to_string_lossy().into_owned();
            Ok(DeviceInfo {
                name: text(&p.name),
                arch: text(&p.gcnArchName),
                total_memory: p.totalGlobalMem,
                integrated: p.integrated != 0,
            })
        }
    }

    /// Runs `f` with this device current, then restores the thread's previous
    /// device so that code using HIP directly is not affected.
    pub(crate) fn with_current<R>(self, f: impl FnOnce() -> Result<R>) -> Result<R> {
        let mut previous = 0;
        // SAFETY: plain calls on thread-local state.
        unsafe {
            check("hipGetDevice", hip::hipGetDevice(&mut previous))?;
            check("hipSetDevice", hip::hipSetDevice(self.0))?;
        }
        let result = f();
        // SAFETY: as above. `previous` was current, so it is valid.
        let restored = unsafe { hip::hipSetDevice(previous) };
        let value = result?;
        check("hipSetDevice", restored)?;
        Ok(value)
    }
}

fn count() -> Result<i32> {
    let mut n = 0;
    // SAFETY: `n` is a valid destination.
    match unsafe { hip::hipGetDeviceCount(&mut n) } {
        hip::hipError_t::hipErrorNoDevice => Ok(0),
        code => check("hipGetDeviceCount", code).map(|()| n),
    }
}
