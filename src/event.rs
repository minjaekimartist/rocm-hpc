use crate::{
    Device, Stream,
    error::{Error, Result, check},
    sys::hip,
};
use std::{ptr::null_mut, time::Duration};

/// A marker in a [`Stream`], reached once all work queued before it is done.
///
/// Events order work between streams without blocking the host, and measure how
/// long the GPU takes.
///
/// ```no_run
/// # use hpc::*;
/// # fn f(load: &Stream, compute: &Stream) -> Result<()> {
/// let start = load.record()?;
/// // ... queue work on `load` ...
/// let loaded = load.record()?;
///
/// compute.wait_for(&loaded)?;
/// // Work queued on `compute` from here on starts after `loaded`.
///
/// loaded.synchronize()?;
/// println!("loading took {:?}", loaded.duration_since(&start)?);
/// # Ok(())
/// # }
/// ```
#[derive(Debug)]
pub struct Event {
    raw: hip::hipEvent_t,
    device: Device,
}

// SAFETY: HIP events are not tied to a thread, and ours are recorded once,
// before anyone else can see them.
unsafe impl Send for Event {}
unsafe impl Sync for Event {}

impl Event {
    /// An event that has yet to be recorded.
    pub(crate) fn new(device: Device) -> Result<Self> {
        let mut raw = null_mut();
        // SAFETY: `raw` is a valid destination.
        device
            .with_current(|| check("hipEventCreate", unsafe { hip::hipEventCreate(&mut raw) }))?;
        Ok(Event { raw, device })
    }

    pub(crate) fn record_on(&self, stream: &Stream) -> Result<()> {
        // SAFETY: both handles are alive and on the same device.
        check("hipEventRecord", unsafe {
            hip::hipEventRecord(self.raw, stream.as_raw())
        })
    }

    pub fn device(&self) -> Device {
        self.device
    }

    /// Whether the event has been reached. Does not block.
    pub fn is_done(&self) -> Result<bool> {
        // SAFETY: the event is alive.
        match unsafe { hip::hipEventQuery(self.raw) } {
            hip::hipError_t::hipErrorNotReady => Ok(false),
            code => check("hipEventQuery", code).map(|()| true),
        }
    }

    /// Blocks until the event has been reached.
    pub fn synchronize(&self) -> Result<()> {
        // SAFETY: the event is alive.
        check("hipEventSynchronize", unsafe {
            hip::hipEventSynchronize(self.raw)
        })
    }

    /// GPU time from `earlier` to this event, accurate to about a microsecond.
    /// Zero if `earlier` was in fact reached later.
    ///
    /// Both events must be on the same device and done, otherwise this is an
    /// error.
    pub fn duration_since(&self, earlier: &Event) -> Result<Duration> {
        if self.device != earlier.device {
            return Err(Error::DeviceMismatch {
                stream: self.device,
                other: earlier.device,
            });
        }
        let mut ms = 0.0f32;
        // SAFETY: both events are alive.
        check("hipEventElapsedTime", unsafe {
            hip::hipEventElapsedTime(&mut ms, earlier.raw, self.raw)
        })?;
        Ok(Duration::try_from_secs_f64(f64::from(ms) / 1e3).unwrap_or_default())
    }

    /// The HIP handle, for use with [`sys`](crate::sys). Do not destroy it.
    pub fn as_raw(&self) -> hip::hipEvent_t {
        self.raw
    }
}

impl Drop for Event {
    fn drop(&mut self) {
        // SAFETY: created by hipEventCreate and destroyed once. HIP keeps what
        // it needs of an event that has not been reached yet.
        let code = unsafe { hip::hipEventDestroy(self.raw) };
        debug_assert!(
            code == hip::hipError_t::hipSuccess || std::thread::panicking(),
            "hipEventDestroy failed: {code:?}"
        );
    }
}

impl Stream {
    /// Queues an event that marks this point in the stream.
    pub fn record(&self) -> Result<Event> {
        let event = Event::new(self.device())?;
        event.record_on(self)?;
        Ok(event)
    }

    /// Makes work queued from now on wait for `event`, which may belong to any
    /// stream. Does not block the host.
    pub fn wait_for(&self, event: &Event) -> Result<()> {
        // SAFETY: both handles are alive.
        check("hipStreamWaitEvent", unsafe {
            hip::hipStreamWaitEvent(self.as_raw(), event.raw, hip::hipEventWaitDefault)
        })
    }
}
