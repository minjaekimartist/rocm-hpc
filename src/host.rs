use crate::{
    Buffer, Event, Stream,
    error::{Result, check},
    stream::same_len,
    sys::hip,
};
use bytemuck::Pod;
use std::{
    fmt,
    mem::ManuallyDrop,
    ops::{Deref, DerefMut},
    ptr::{NonNull, null_mut},
};

/// Host memory the GPU can copy from and to directly ("pinned").
///
/// Use it like a slice. Copies that run in the background need it, see
/// [`Stream::upload`] and [`Stream::download`].
///
/// Allocating it is slow and it can never be swapped out, so keep a few and
/// reuse them. It works with every GPU in the system.
pub struct HostBuffer<T> {
    ptr: NonNull<T>,
    len: usize,
}

// SAFETY: it owns its elements, like a `Box<[T]>`.
unsafe impl<T: Send> Send for HostBuffer<T> {}
unsafe impl<T: Sync> Sync for HostBuffer<T> {}

impl<T: Pod> HostBuffer<T> {
    /// Allocates and fills with zero bytes.
    pub fn zeroed(len: usize) -> Result<Self> {
        let buf = Self::alloc(len)?;
        // SAFETY: room for `len` elements, and zero bytes are a valid `T: Pod`.
        unsafe { buf.ptr.write_bytes(0, len) };
        Ok(buf)
    }

    /// Allocates and copies `data` into it.
    pub fn from_slice(data: &[T]) -> Result<Self> {
        let buf = Self::alloc(data.len())?;
        // SAFETY: a new allocation with room for all of `data`.
        unsafe {
            buf.ptr
                .copy_from_nonoverlapping(NonNull::from(data).cast(), data.len())
        };
        Ok(buf)
    }

    /// The elements are uninitialised, so callers must fill them first.
    fn alloc(len: usize) -> Result<Self> {
        let bytes = Buffer::<T>::bytes_for(len)?;
        // What HIP guarantees: it allocates whole pages.
        const { assert!(align_of::<T>() <= 4096) };
        let mut raw = null_mut();
        // SAFETY: `raw` is a valid destination.
        check("hipHostMalloc", unsafe {
            hip::hipHostMalloc(&mut raw, bytes, hip::hipHostMallocPortable)
        })?;
        Ok(HostBuffer {
            // Null for 0 bytes.
            ptr: NonNull::new(raw.cast()).unwrap_or(NonNull::dangling()),
            len,
        })
    }
}

impl<T> Deref for HostBuffer<T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        // SAFETY: `len` initialised elements that we own. While the GPU uses
        // them, the buffer is inside a `Transfer` and cannot be reached.
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }
}

impl<T> DerefMut for HostBuffer<T> {
    fn deref_mut(&mut self) -> &mut [T] {
        // SAFETY: as above, and borrowed mutably.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }
}

impl<T> Drop for HostBuffer<T> {
    fn drop(&mut self) {
        if size_of_val::<[T]>(self) == 0 {
            return;
        }
        // SAFETY: from hipHostMalloc and freed once.
        let code = unsafe { hip::hipHostFree(self.ptr.as_ptr().cast()) };
        debug_assert!(
            code == hip::hipError_t::hipSuccess || std::thread::panicking(),
            "hipHostFree failed: {code:?}"
        );
    }
}

impl<T: fmt::Debug> fmt::Debug for HostBuffer<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(&**self, f)
    }
}

/// A copy running in the background. It holds the [`HostBuffer`] until done.
///
/// Dropping it waits for the copy.
#[must_use = "dropping a transfer blocks until it is done"]
pub struct Transfer<T> {
    host: ManuallyDrop<HostBuffer<T>>,
    event: ManuallyDrop<Event>,
}

impl<T> Transfer<T> {
    /// Blocks until the copy is done and returns the host buffer.
    pub fn wait(self) -> Result<HostBuffer<T>> {
        let mut this = ManuallyDrop::new(self);
        let done = this.event.synchronize();
        // SAFETY: `this` is never used or dropped again.
        let (host, _event) = unsafe {
            (
                ManuallyDrop::take(&mut this.host),
                ManuallyDrop::take(&mut this.event),
            )
        };
        match done {
            Ok(()) => Ok(host),
            Err(e) => {
                // The GPU might still use the memory, so never free it.
                std::mem::forget(host);
                Err(e)
            }
        }
    }

    /// Whether the copy is done. Does not block.
    pub fn is_done(&self) -> Result<bool> {
        self.event.is_done()
    }

    /// Reached when the copy is done, for [`Stream::wait_for`].
    pub fn event(&self) -> &Event {
        &self.event
    }
}

impl<T> Drop for Transfer<T> {
    fn drop(&mut self) {
        let done = self.event.synchronize();
        // SAFETY: neither field is used again.
        unsafe {
            ManuallyDrop::drop(&mut self.event);
            // Otherwise leak it: the GPU might still use the memory.
            if done.is_ok() {
                ManuallyDrop::drop(&mut self.host);
            }
        }
    }
}

impl<T> fmt::Debug for Transfer<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // Not the contents: the GPU may be writing them.
        f.debug_struct("Transfer")
            .field("len", &self.host.len)
            .field("event", &self.event)
            .finish()
    }
}

impl Stream {
    /// Queues a copy from host to GPU and returns without waiting for it.
    ///
    /// Use a second stream to load the next input while the GPU works on the
    /// current one:
    ///
    /// ```no_run
    /// # use hpc::*;
    /// # fn f(load: &Stream, compute: &Stream, host: HostBuffer<f32>, input: &mut Buffer<f32>) -> Result<()> {
    /// let upload = load.upload(host, input)?;
    /// compute.wait_for(upload.event())?;
    /// // ... queue kernels reading `input` on `compute` ...
    /// let host = upload.wait()?; // ready to be filled again
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// On an error the host buffer is dropped.
    pub fn upload<T: Pod>(&self, src: HostBuffer<T>, dst: &mut Buffer<T>) -> Result<Transfer<T>> {
        dst.memory().use_on(self)?;
        same_len(src.len(), dst.len())?;
        let (to, from) = (dst.raw().cast(), src.ptr.as_ptr().cast_const().cast());
        // SAFETY: both sides hold `size_bytes` bytes, and dropping `dst` early
        // is fine.
        unsafe {
            self.transfer(src, |bytes| {
                hip::hipMemcpyAsync(
                    to,
                    from,
                    bytes,
                    hip::hipMemcpyKind::hipMemcpyHostToDevice,
                    self.as_raw(),
                )
            })
        }
    }

    /// Queues a copy from GPU to host and returns without waiting for it.
    ///
    /// [`Transfer::wait`] returns `dst` with the data. On an error it is
    /// dropped.
    pub fn download<T: Pod>(&self, src: &Buffer<T>, dst: HostBuffer<T>) -> Result<Transfer<T>> {
        src.memory().use_on(self)?;
        same_len(src.len(), dst.len())?;
        let (to, from) = (dst.ptr.as_ptr().cast(), src.raw().cast_const().cast());
        // SAFETY: as in `upload`; any bytes are a valid `T: Pod`.
        unsafe {
            self.transfer(dst, |bytes| {
                hip::hipMemcpyAsync(
                    to,
                    from,
                    bytes,
                    hip::hipMemcpyKind::hipMemcpyDeviceToHost,
                    self.as_raw(),
                )
            })
        }
    }

    /// # Safety
    /// `copy` may only use `host` and memory that outlives the work it queues on
    /// this stream.
    unsafe fn transfer<T>(
        &self,
        host: HostBuffer<T>,
        copy: impl FnOnce(usize) -> hip::hipError_t,
    ) -> Result<Transfer<T>> {
        let event = Event::new(self.device())?;
        let bytes = size_of_val::<[T]>(&host);
        // From here on `host` may be in use, so it must not simply be dropped.
        let host = ManuallyDrop::new(host);
        let queued = if bytes == 0 {
            Ok(())
        } else {
            check("hipMemcpyAsync", copy(bytes))
        };
        match queued.and_then(|()| event.record_on(self)) {
            Ok(()) => Ok(Transfer {
                host,
                event: ManuallyDrop::new(event),
            }),
            Err(e) => {
                if self.synchronize().is_ok() {
                    drop(ManuallyDrop::into_inner(host));
                }
                Err(e)
            }
        }
    }
}
