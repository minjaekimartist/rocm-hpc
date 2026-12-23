use crate::{
    Buffer, Device, Stream,
    buffer::Memory,
    error::{Error, Result, check},
    sys::hip,
};
use bytemuck::Pod;
use std::{
    collections::BTreeMap,
    ffi::c_void,
    ptr::null_mut,
    sync::{
        Arc, Mutex, MutexGuard, PoisonError,
        atomic::{AtomicBool, Ordering},
    },
};

/// Recycles GPU memory, so that creating and dropping buffers is cheap.
///
/// Dropping a plain [`Buffer`] waits for the whole device. Dropping one from a
/// pool returns its memory to the pool at once, without waiting. That is safe
/// because the memory is next used on the same stream, after all earlier work.
///
/// Create one pool per stream, and use its buffers on that stream. Using one on
/// another stream works, but costs a wait for the pool's stream at first use
/// and a wait for the device when it is dropped.
///
/// ```no_run
/// # use hpc::*;
/// # fn main() -> Result<()> {
/// # let stream = Stream::new(Device::first_discrete()?)?;
/// let pool = Pool::new(&stream);
/// let input = pool.from_slice(&[1.0f32; 1000])?;
/// for _ in 0..100 {
///     let mut scratch = pool.zeroed::<f32>(1000)?; // allocates only once
///     stream.copy(&input, &mut scratch)?;
/// }
/// # Ok(())
/// # }
/// ```
///
/// Memory goes back to the GPU on [`trim`](Pool::trim), or once the pool and
/// all its buffers are gone. If the GPU runs out of memory, the pool gives up
/// its unused memory and tries again.
#[derive(Debug, Clone)]
pub struct Pool(Arc<Shared>);

/// Memory held by a [`Pool`], in bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub struct PoolStats {
    /// Used by live buffers, including rounding.
    pub in_use: usize,
    /// Unused and ready to be recycled.
    pub cached: usize,
}

#[derive(Debug)]
struct Shared {
    stream: Stream,
    state: Mutex<State>,
}

#[derive(Debug, Default)]
struct State {
    /// Unused blocks by size. Work using them may still be queued on `stream`.
    free: BTreeMap<usize, Vec<Block>>,
    stats: PoolStats,
}

/// A device address from hipMalloc.
#[derive(Debug, Clone, Copy)]
struct Block(*mut c_void);

// SAFETY: only an address, which the host never dereferences.
unsafe impl Send for Block {}

impl Pool {
    /// Creates an empty pool. It keeps the stream alive.
    pub fn new(stream: &Stream) -> Self {
        Pool(Arc::new(Shared {
            stream: stream.share(),
            state: Mutex::default(),
        }))
    }

    /// The device this pool allocates on.
    pub fn device(&self) -> Device {
        self.0.stream.device()
    }

    /// A buffer of zero bytes. Does not wait: the fill is queued on the stream.
    pub fn zeroed<T: Pod>(&self, len: usize) -> Result<Buffer<T>> {
        // SAFETY: filled below. Other streams wait for this one at first use.
        let mut buf = unsafe { self.uninit(len)? };
        self.0.stream.fill_zero(&mut buf)?;
        Ok(buf)
    }

    /// A buffer holding a copy of `data`. Blocks until copied.
    pub fn from_slice<T: Pod>(&self, data: &[T]) -> Result<Buffer<T>> {
        // SAFETY: fully initialised below.
        let mut buf = unsafe { self.uninit(data.len())? };
        self.0.stream.write(data, &mut buf)?;
        Ok(buf)
    }

    /// A buffer with arbitrary contents, often left over from an earlier one.
    ///
    /// # Safety
    /// Every element must be written before it is read, by host or GPU.
    pub unsafe fn uninit<T: Pod>(&self, len: usize) -> Result<Buffer<T>> {
        let bytes = Buffer::<T>::bytes_for(len)?;
        if bytes == 0 {
            // SAFETY: there is nothing to initialise.
            return unsafe { Buffer::uninit(self.device(), len) };
        }
        let size = size_class(bytes).ok_or(Error::SizeOverflow)?;
        let ptr = self.0.take(size)?;
        let lease = Lease {
            pool: self.0.clone(),
            size,
            shared: AtomicBool::new(false),
        };
        Ok(Buffer::from_parts(
            ptr.cast(),
            len,
            Memory::pooled(self.device(), lease),
        ))
    }

    /// Returns all unused memory to the GPU. Waits for the device.
    pub fn trim(&self) {
        self.0.trim();
    }

    pub fn stats(&self) -> PoolStats {
        self.0.lock().stats
    }
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, State> {
        // No code panics halfway through an update, so poison is harmless.
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn take(&self, size: usize) -> Result<*mut c_void> {
        {
            let mut state = self.lock();
            // Most recently freed first: it is the likeliest to be in cache.
            if let Some(block) = state.free.get_mut(&size).and_then(Vec::pop) {
                state.stats.cached -= size;
                state.stats.in_use += size;
                return Ok(block.0);
            }
        }
        // Not under the lock: this is slow.
        let ptr = match malloc(self.stream.device(), size) {
            Err(Error::Hip { code, .. }) if code == hip::hipError_t::hipErrorOutOfMemory => {
                self.trim();
                malloc(self.stream.device(), size)?
            }
            other => other?,
        };
        self.lock().stats.in_use += size;
        Ok(ptr)
    }

    fn trim(&self) {
        let free = {
            let mut state = self.lock();
            state.stats.cached = 0;
            std::mem::take(&mut state.free)
        };
        for block in free.into_values().flatten() {
            // SAFETY: from hipMalloc, and no longer in the pool or a buffer.
            unsafe { free_device(block.0) };
        }
    }
}

impl Drop for Shared {
    fn drop(&mut self) {
        // Buffers hold the pool, so by now every block has been returned.
        self.trim();
    }
}

/// A buffer's claim on a block of a pool.
#[derive(Debug)]
pub(crate) struct Lease {
    pool: Arc<Shared>,
    size: usize,
    /// Whether anything but the pool's stream may have used the block.
    shared: AtomicBool,
}

impl Lease {
    /// Must be called before `stream` uses the block.
    pub(crate) fn use_on(&self, stream: &Stream) -> Result<()> {
        if stream.is_same(&self.pool.stream) {
            Ok(())
        } else {
            self.share()
        }
    }

    /// Makes the block safe to use outside the pool's stream.
    pub(crate) fn share(&self) -> Result<()> {
        if !self.shared.load(Ordering::Acquire) {
            // The block's previous owner may still have work queued there. The
            // flag is set only afterwards, so concurrent callers wait as well.
            self.pool.stream.synchronize()?;
            self.shared.store(true, Ordering::Release);
        }
        Ok(())
    }

    /// Gives the block back.
    ///
    /// # Safety
    /// `ptr` must be the block this lease was made for, not used again.
    pub(crate) unsafe fn release(&mut self, ptr: *mut c_void) {
        // Another stream may still be using the block, and the next owner would
        // not wait for it.
        let idle = !*self.shared.get_mut()
            || self
                .pool
                .stream
                .device()
                .with_current(|| {
                    // SAFETY: plain call on the current device.
                    check("hipDeviceSynchronize", unsafe {
                        hip::hipDeviceSynchronize()
                    })
                })
                .is_ok();
        let mut state = self.pool.lock();
        state.stats.in_use -= self.size;
        // If the wait failed the device is broken. Leak rather than recycle.
        if idle {
            state.stats.cached += self.size;
            state.free.entry(self.size).or_default().push(Block(ptr));
        }
    }
}

/// Rounds up to one of eight steps per power of two, so that similar sizes share
/// blocks and at most an eighth is wasted. At least 256 bytes.
fn size_class(bytes: usize) -> Option<usize> {
    let bytes = bytes.max(256);
    let step = 1usize << (bytes.ilog2() - 3);
    bytes.checked_next_multiple_of(step)
}

/// Allocates device memory. For 0 bytes, HIP succeeds and returns null.
pub(crate) fn malloc(device: Device, bytes: usize) -> Result<*mut c_void> {
    let mut ptr = null_mut();
    // SAFETY: `ptr` is a valid destination.
    device.with_current(|| check("hipMalloc", unsafe { hip::hipMalloc(&mut ptr, bytes) }))?;
    Ok(ptr)
}

/// Waits for the memory's device, then frees it.
///
/// # Safety
/// `ptr` must come from [`malloc`] and not be used or freed again. Work already
/// queued is fine: HIP documents an implicit hipDeviceSynchronize.
pub(crate) unsafe fn free_device(ptr: *mut c_void) {
    // SAFETY: guaranteed by the caller.
    let code = unsafe { hip::hipFree(ptr) };
    debug_assert!(
        code == hip::hipError_t::hipSuccess || std::thread::panicking(),
        "hipFree failed: {code:?}"
    );
}

#[cfg(test)]
mod tests {
    use super::size_class;

    #[test]
    fn size_classes() {
        assert_eq!(size_class(1), Some(256));
        assert_eq!(size_class(256), Some(256));
        assert_eq!(size_class(257), Some(288));
        assert_eq!(size_class(1 << 20), Some(1 << 20));
        assert_eq!(size_class(usize::MAX), None);
        for n in (256..100_000).chain((1 << 30)..(1 << 30) + 1000) {
            let c = size_class(n).unwrap();
            assert!(c >= n && c - n <= n / 8, "{n} -> {c}");
            assert_eq!(size_class(c), Some(c)); // stable
        }
    }
}
