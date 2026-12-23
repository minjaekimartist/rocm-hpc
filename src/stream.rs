use crate::{
    Buffer, Device,
    error::{Error, Result, check},
    sys::hip,
};
use bytemuck::Pod;
use std::{ptr::null_mut, sync::Arc};

/// An in-order queue of work on one GPU.
///
/// Work on one stream runs in the order it was submitted. There is no ordering
/// between streams: before another stream uses the results, make it
/// [`wait_for`](Stream::wait_for) an [`Event`](crate::Event) of this one, or call
/// [`synchronize`](Stream::synchronize).
#[derive(Debug)]
pub struct Stream(Arc<Inner>);

#[derive(Debug)]
struct Inner {
    raw: hip::hipStream_t,
    device: Device,
}

// SAFETY: HIP streams are not tied to a thread, and the runtime locks
// internally when several threads submit to one stream.
unsafe impl Send for Inner {}
unsafe impl Sync for Inner {}

impl Stream {
    pub fn new(device: Device) -> Result<Self> {
        let mut raw = null_mut();
        // SAFETY: `raw` is a valid destination.
        device
            .with_current(|| check("hipStreamCreate", unsafe { hip::hipStreamCreate(&mut raw) }))?;
        Ok(Stream(Arc::new(Inner { raw, device })))
    }

    pub fn device(&self) -> Device {
        self.0.device
    }

    /// Blocks until all work submitted so far has finished.
    pub fn synchronize(&self) -> Result<()> {
        // SAFETY: the stream is alive.
        check("hipStreamSynchronize", unsafe {
            hip::hipStreamSynchronize(self.0.raw)
        })
    }

    /// Whether all work submitted so far has finished. Does not block.
    pub fn is_idle(&self) -> Result<bool> {
        // SAFETY: the stream is alive.
        match unsafe { hip::hipStreamQuery(self.0.raw) } {
            hip::hipError_t::hipErrorNotReady => Ok(false),
            code => check("hipStreamQuery", code).map(|()| true),
        }
    }

    /// Copies host memory to the GPU. Blocks until done, unlike
    /// [`upload`](Stream::upload).
    pub fn write<T: Pod>(&self, src: &[T], dst: &mut Buffer<T>) -> Result<()> {
        self.accepts(dst)?;
        same_len(src.len(), dst.len())?;
        // SAFETY: both sides hold `size_bytes` bytes, and `src` stays borrowed
        // until the copy has finished.
        unsafe {
            self.copy_blocking(
                dst.raw().cast(),
                src.as_ptr().cast(),
                dst.size_bytes(),
                hip::hipMemcpyKind::hipMemcpyHostToDevice,
            )
        }
    }

    /// Copies GPU memory into `dst`. Blocks until done, unlike
    /// [`download`](Stream::download).
    pub fn read_into<T: Pod>(&self, src: &Buffer<T>, dst: &mut [T]) -> Result<()> {
        self.accepts(src)?;
        same_len(src.len(), dst.len())?;
        // SAFETY: as in `write`; any bytes are a valid `T: Pod`.
        unsafe {
            self.copy_blocking(
                dst.as_mut_ptr().cast(),
                src.raw().cast(),
                src.size_bytes(),
                hip::hipMemcpyKind::hipMemcpyDeviceToHost,
            )
        }
    }

    /// Copies GPU memory into a new `Vec`. Blocks until done.
    pub fn read<T: Pod>(&self, src: &Buffer<T>) -> Result<Vec<T>> {
        let mut out = vec![T::zeroed(); src.len()];
        self.read_into(src, &mut out)?;
        Ok(out)
    }

    /// Queues a copy between two buffers on this stream's device and returns
    /// without waiting for it.
    pub fn copy<T: Pod>(&self, src: &Buffer<T>, dst: &mut Buffer<T>) -> Result<()> {
        self.accepts(src)?;
        self.accepts(dst)?;
        same_len(src.len(), dst.len())?;
        if src.size_bytes() == 0 {
            return Ok(());
        }
        // SAFETY: lengths match and the buffers cannot alias. Dropping either
        // one early is fine, see `Buffer::drop`.
        check("hipMemcpyAsync", unsafe {
            hip::hipMemcpyAsync(
                dst.raw().cast(),
                src.raw().cast(),
                src.size_bytes(),
                hip::hipMemcpyKind::hipMemcpyDeviceToDevice,
                self.0.raw,
            )
        })
    }

    /// The HIP handle, for use with [`sys`](crate::sys). Do not destroy it.
    pub fn as_raw(&self) -> hip::hipStream_t {
        self.0.raw
    }

    /// Queues filling the buffer with zero bytes.
    pub(crate) fn fill_zero<T: Pod>(&self, buffer: &mut Buffer<T>) -> Result<()> {
        self.accepts(buffer)?;
        if buffer.size_bytes() == 0 {
            return Ok(());
        }
        // SAFETY: the buffer is exactly `size_bytes` long.
        check("hipMemsetAsync", unsafe {
            hip::hipMemsetAsync(buffer.raw().cast(), 0, buffer.size_bytes(), self.0.raw)
        })
    }

    /// Another owner of the same stream, which lives until all are dropped.
    pub(crate) fn share(&self) -> Stream {
        Stream(self.0.clone())
    }

    pub(crate) fn is_same(&self, other: &Stream) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }

    fn accepts<T>(&self, buffer: &Buffer<T>) -> Result<()> {
        buffer.memory().use_on(self)
    }

    pub(crate) fn on_device(&self, other: Device) -> Result<()> {
        if other == self.0.device {
            Ok(())
        } else {
            Err(Error::DeviceMismatch {
                stream: self.0.device,
                other,
            })
        }
    }

    /// # Safety
    /// `dst` and `src` must be valid for `bytes` bytes and match `kind`.
    unsafe fn copy_blocking(
        &self,
        dst: *mut std::ffi::c_void,
        src: *const std::ffi::c_void,
        bytes: usize,
        kind: hip::hipMemcpyKind,
    ) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        // SAFETY: guaranteed by the caller.
        let copied = unsafe { hip::hipMemcpyWithStream(dst, src, bytes, kind, self.0.raw) };
        // HIP does not promise that the call above blocks. Wait even if it
        // failed, so the host memory is never in use after we return.
        let waited = self.synchronize();
        check("hipMemcpyWithStream", copied)?;
        waited
    }
}

impl Drop for Inner {
    fn drop(&mut self) {
        // HIP may destroy a stream with work in flight, which `Buffer::drop`
        // could then no longer wait for.
        // SAFETY: created by hipStreamCreate and destroyed once.
        let code = unsafe {
            hip::hipStreamSynchronize(self.raw);
            hip::hipStreamDestroy(self.raw)
        };
        debug_assert!(
            code == hip::hipError_t::hipSuccess || std::thread::panicking(),
            "hipStreamDestroy failed: {code:?}"
        );
    }
}

pub(crate) fn same_len(src: usize, dst: usize) -> Result<()> {
    if src == dst {
        Ok(())
    } else {
        Err(Error::LengthMismatch { src, dst })
    }
}
