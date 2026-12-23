use crate::{
    Device, Stream,
    error::{Error, Result},
    pool::{Lease, free_device, malloc},
};
use bytemuck::Pod;
use std::{ffi::c_void, fmt, marker::PhantomData};

/// `len` elements of `T` in the memory of one GPU, freed on drop.
///
/// Dropping a buffer blocks until its device is idle, because the GPU may still
/// be using it. In hot loops, reuse buffers or get them from a [`Pool`](crate::Pool).
pub struct Buffer<T> {
    ptr: *mut T,
    len: usize,
    memory: Memory,
    _owns: PhantomData<T>,
}

/// Where a buffer's memory lives and how to give it back.
#[derive(Debug)]
pub(crate) struct Memory {
    device: Device,
    /// `None` if it goes straight back to HIP.
    lease: Option<Lease>,
}

impl Memory {
    pub(crate) fn pooled(device: Device, lease: Lease) -> Self {
        Memory {
            device,
            lease: Some(lease),
        }
    }

    /// Must succeed before `stream` uses this memory.
    pub(crate) fn use_on(&self, stream: &Stream) -> Result<()> {
        stream.on_device(self.device)?;
        self.lease.as_ref().map_or(Ok(()), |l| l.use_on(stream))
    }
}

// SAFETY: the pointer is only an owned device address; the host never
// dereferences it, and HIP calls may come from any thread.
unsafe impl<T: Send> Send for Buffer<T> {}
unsafe impl<T: Sync> Sync for Buffer<T> {}

impl<T: Pod> Buffer<T> {
    /// Allocates on the stream's device and fills with zero bytes.
    pub fn zeroed(stream: &Stream, len: usize) -> Result<Self> {
        // SAFETY: fully initialised below before it is returned.
        let mut buf = unsafe { Self::uninit(stream.device(), len)? };
        stream.fill_zero(&mut buf)?;
        // So that every other stream sees the zeros too.
        stream.synchronize()?;
        Ok(buf)
    }

    /// Allocates on the stream's device and copies `data` into it.
    pub fn from_slice(stream: &Stream, data: &[T]) -> Result<Self> {
        // SAFETY: fully initialised below before it is returned.
        let mut buf = unsafe { Self::uninit(stream.device(), data.len())? };
        stream.write(data, &mut buf)?;
        Ok(buf)
    }

    /// Allocates without initialising.
    ///
    /// # Safety
    /// Every element must be written before it is read, by host or GPU.
    pub unsafe fn uninit(device: Device, len: usize) -> Result<Self> {
        let ptr = malloc(device, Self::bytes_for(len)?)?;
        let memory = Memory {
            device,
            lease: None,
        };
        Ok(Self::from_parts(ptr.cast(), len, memory))
    }

    pub(crate) fn bytes_for(len: usize) -> Result<usize> {
        len.checked_mul(size_of::<T>())
            .filter(|&b| b <= isize::MAX as usize)
            .ok_or(Error::SizeOverflow)
    }

    /// `ptr` must have room for `len` elements and belong to `memory`.
    pub(crate) fn from_parts(ptr: *mut T, len: usize, memory: Memory) -> Self {
        Buffer {
            ptr,
            len,
            memory,
            _owns: PhantomData,
        }
    }
}

impl<T> Buffer<T> {
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn size_bytes(&self) -> usize {
        self.len * size_of::<T>()
    }

    pub fn device(&self) -> Device {
        self.memory.device
    }

    /// Device address, for use with [`sys`](crate::sys). Null if the buffer has
    /// no bytes. Not dereferenceable on the host.
    ///
    /// For a buffer from a [`Pool`](crate::Pool), the first call waits for the
    /// pool's stream, since the address could be used on any other.
    pub fn as_ptr(&self) -> *const T {
        self.expose();
        self.ptr
    }

    fn expose(&self) {
        if let Some(lease) = &self.memory.lease {
            // Fails only if the device is broken; later calls will report it.
            let _ = lease.share();
        }
    }

    /// The address for our own use, after [`Memory::use_on`].
    pub(crate) fn raw(&self) -> *mut T {
        self.ptr
    }

    pub(crate) fn memory(&self) -> &Memory {
        &self.memory
    }

    /// Where the device address is stored, as HIP wants for kernel arguments.
    pub(crate) fn address_of_ptr(&self) -> *const c_void {
        (&raw const self.ptr).cast()
    }

    /// Mutable form of [`as_ptr`](Self::as_ptr).
    pub fn as_mut_ptr(&mut self) -> *mut T {
        self.expose();
        self.ptr
    }
}

impl<T> Drop for Buffer<T> {
    fn drop(&mut self) {
        if self.ptr.is_null() {
            return;
        }
        // SAFETY: we own the memory and give it back once. Pending work is
        // safe: `free_device` waits for it, and it can only be on this device
        // because of `Memory::use_on`. A pool keeps the memory allocated.
        unsafe {
            match &mut self.memory.lease {
                Some(lease) => lease.release(self.ptr.cast()),
                None => free_device(self.ptr.cast()),
            }
        }
    }
}

impl<T> fmt::Debug for Buffer<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Buffer")
            .field("type", &std::any::type_name::<T>())
            .field("len", &self.len)
            .field("device", &self.memory.device)
            .field("pooled", &self.memory.lease.is_some())
            .finish()
    }
}
