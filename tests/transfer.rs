//! Events, pinned memory and background copies. Needs a discrete AMD GPU.

use hpc::{Buffer, Device, Error, Grid, HostBuffer, Kernel, Module, Pool, Stream};
use std::{
    sync::{Mutex, MutexGuard, PoisonError},
    time::{Duration, Instant},
};

/// Runs these tests one at a time. HIP maps streams onto a few hardware queues,
/// so with many streams alive, two may run in order and hide a race.
fn alone() -> MutexGuard<'static, ()> {
    static GPU: Mutex<()> = Mutex::new(());
    GPU.lock().unwrap_or_else(PoisonError::into_inner)
}

fn stream() -> Stream {
    Stream::new(Device::first_discrete().unwrap()).unwrap()
}

/// Writes `value` to all 64 elements, after tens of milliseconds.
fn slow_fill(s: &Stream, b: &mut Buffer<u32>, value: u32) {
    static KERNEL: Mutex<Option<Kernel>> = Mutex::new(None);
    let src = r#"
    extern "C" __global__ void fill(unsigned* out, unsigned value, int spins) {
        unsigned v = value;
        for (int i = 0; i < spins; i++) v = v * 1664525u + 1013904223u;
        out[threadIdx.x] = (v == 0xdeadbeef) ? 0 : value;
    }"#;
    let mut kernel = KERNEL.lock().unwrap();
    let kernel = kernel.get_or_insert_with(|| {
        Module::compile(s.device(), src, &["-O3"])
            .unwrap()
            .kernel("fill")
            .unwrap()
    });
    unsafe { s.launch(kernel, Grid::new(1, 64), (b, value, 20_000_000i32)) }.unwrap();
}

#[test]
fn event_orders_two_streams() {
    let _alone = alone();
    let (first, second) = (stream(), stream());
    let mut a = Buffer::<u32>::zeroed(&first, 64).unwrap();
    let mut b = Buffer::<u32>::zeroed(&first, 64).unwrap();
    slow_fill(&first, &mut a, 5);
    let event = first.record().unwrap();
    second.wait_for(&event).unwrap();
    second.copy(&a, &mut b).unwrap();
    assert!(!event.is_done().unwrap(), "nothing so far may block");
    drop(event); // the wait must survive this
    assert_eq!(second.read(&b).unwrap(), [5; 64]);
}

#[test]
fn event_outlives_its_stream_and_measures_time() {
    let _alone = alone();
    let s = stream();
    let mut a = Buffer::<u32>::zeroed(&s, 64).unwrap();
    let start = s.record().unwrap();
    slow_fill(&s, &mut a, 1);
    let end = s.record().unwrap();
    assert!(end.duration_since(&start).is_err(), "not reached yet");
    end.synchronize().unwrap();
    assert!(end.is_done().unwrap());
    drop(s);
    let t = end.duration_since(&start).unwrap();
    assert!(
        t > Duration::from_millis(5) && t < Duration::from_secs(5),
        "{t:?}"
    );
    assert_eq!(start.duration_since(&end).unwrap(), Duration::ZERO);
}

#[test]
fn upload_and_download_run_in_the_background() {
    let _alone = alone();
    let s = stream();
    let mut gate = Buffer::<u32>::zeroed(&s, 64).unwrap();
    let data: Vec<u32> = (0..1 << 20).collect();
    let mut a = Buffer::<u32>::zeroed(&s, data.len()).unwrap();
    let source = HostBuffer::from_slice(&data).unwrap();
    let target = HostBuffer::<u32>::zeroed(data.len()).unwrap();
    slow_fill(&s, &mut gate, 1); // holds up everything after it
    let up = s.upload(source, &mut a).unwrap();
    let down = s.download(&a, target).unwrap();
    assert!(
        !up.is_done().unwrap() && !down.is_done().unwrap(),
        "must not block"
    );
    drop(a); // waits for both copies
    assert!(down.wait().unwrap()[..] == data[..]);
    assert!(up.wait().unwrap()[..] == data[..]);
}

/// Dropped transfers must wait before they free host memory.
#[test]
fn dropped_transfer_completes() {
    let _alone = alone();
    let s = stream();
    let mut gate = Buffer::<u32>::zeroed(&s, 64).unwrap();
    let mut a = Buffer::<u32>::zeroed(&s, 1 << 20).unwrap();
    slow_fill(&s, &mut gate, 1);
    let up = s
        .upload(HostBuffer::from_slice(&vec![9; 1 << 20]).unwrap(), &mut a)
        .unwrap();
    let start = Instant::now();
    drop(up);
    assert!(
        start.elapsed() > Duration::from_millis(5),
        "must wait for the kernel and the copy"
    );
    assert!(s.read(&a).unwrap().iter().all(|&x| x == 9));
}

/// The pattern this is for: load on one stream, compute on another.
#[test]
fn double_buffered_loading() {
    let _alone = alone();
    let (load, compute) = (stream(), stream());
    let n = 1 << 20;
    let src = r#"
    extern "C" __global__ void add(unsigned* sum, const unsigned* x, unsigned n) {
        unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i < n) sum[i] += x[i];
    }"#;
    let add = Module::compile(load.device(), src, &["-O3"])
        .unwrap()
        .kernel("add")
        .unwrap();
    let mut sum = Buffer::<u32>::zeroed(&compute, n).unwrap();
    let mut slots: Vec<_> = (0..2)
        .map(|_| {
            let host = HostBuffer::<u32>::zeroed(n).unwrap();
            (Some(host), Buffer::<u32>::zeroed(&load, n).unwrap(), None)
        })
        .collect();
    for step in 0..20u32 {
        let (host, input, used) = &mut slots[step as usize % 2];
        let mut h = host.take().unwrap();
        for (i, x) in h.iter_mut().enumerate() {
            *x = step * i as u32;
        }
        if let Some(used) = used.take() {
            load.wait_for(&used).unwrap(); // the kernel reading this slot
        }
        let up = load.upload(h, input).unwrap();
        compute.wait_for(up.event()).unwrap();
        unsafe {
            compute.launch(
                &add,
                Grid::covering(n as u32, 256),
                (&mut sum, &*input, n as u32),
            )
        }
        .unwrap();
        *used = Some(compute.record().unwrap());
        *host = Some(up.wait().unwrap());
    }
    let sum = compute.read(&sum).unwrap();
    assert!(
        sum.iter()
            .enumerate()
            .all(|(i, &s)| s == 190u32.wrapping_mul(i as u32))
    );
}

#[test]
fn works_with_a_pool() {
    let _alone = alone();
    let (s, other) = (stream(), stream());
    let pool = Pool::new(&s);
    for (i, on) in [&s, &other, &s, &other].into_iter().enumerate() {
        let host = HostBuffer::from_slice(&[i as u32; 1000]).unwrap();
        let mut b = pool.zeroed::<u32>(1000).unwrap();
        let up = on.upload(host, &mut b).unwrap();
        let down = on.download(&b, HostBuffer::zeroed(1000).unwrap()).unwrap();
        drop((b, up));
        assert!(down.wait().unwrap().iter().all(|&x| x == i as u32));
    }
}

#[test]
fn host_buffer_basics_and_misuse() {
    let _alone = alone();
    let s = stream();
    let mut h = HostBuffer::from_slice(&[1.5f64, 2.5]).unwrap();
    h[1] = 7.0;
    assert_eq!(format!("{h:?}"), "[1.5, 7.0]");
    let mut b = Buffer::from_slice(&s, &h).unwrap(); // works as a plain slice
    s.read_into(&b, &mut h).unwrap();
    assert_eq!(h[..], [1.5, 7.0]);

    let short = HostBuffer::<f64>::zeroed(1).unwrap();
    assert_eq!(
        s.upload(short, &mut b).unwrap_err(),
        Error::LengthMismatch { src: 1, dst: 2 }
    );
    assert!(HostBuffer::<u64>::zeroed(usize::MAX).is_err());

    let empty = HostBuffer::<u8>::zeroed(0).unwrap();
    assert!(empty.is_empty());
    let mut none = Buffer::<u8>::zeroed(&s, 0).unwrap();
    assert!(
        s.upload(empty, &mut none)
            .unwrap()
            .wait()
            .unwrap()
            .is_empty()
    );

    if let Some(other) = Device::all()
        .unwrap()
        .into_iter()
        .find(|&d| d != s.device())
    {
        // SAFETY: never read.
        let mut far = unsafe { Buffer::<f64>::uninit(other, 2) }.unwrap();
        let e = s.upload(h, &mut far).unwrap_err();
        assert_eq!(
            e,
            Error::DeviceMismatch {
                stream: s.device(),
                other
            }
        );
    } else {
        eprintln!("skipped device check: only one GPU");
    }
}
