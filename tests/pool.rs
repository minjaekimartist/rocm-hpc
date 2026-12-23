//! Needs a discrete AMD GPU.

use hpc::{Buffer, Device, Grid, Kernel, Module, Pool, Stream};
use std::sync::{Mutex, MutexGuard, PoisonError};

/// Runs these tests one at a time. HIP maps streams onto a few hardware queues,
/// so with many streams alive, two may run in order and hide a race.
fn alone() -> MutexGuard<'static, ()> {
    static GPU: Mutex<()> = Mutex::new(());
    GPU.lock().unwrap_or_else(PoisonError::into_inner)
}

fn stream() -> Stream {
    Stream::new(Device::first_discrete().unwrap()).unwrap()
}

/// Writes `value` to all 64 elements, after about 50 ms if `slow`.
fn fill_kernel(d: Device) -> Kernel {
    let src = r#"
    extern "C" __global__ void fill(unsigned* out, unsigned value, int spins) {
        unsigned v = value;
        for (int i = 0; i < spins; i++) v = v * 1664525u + 1013904223u;
        out[threadIdx.x] = (v == 0xdeadbeef && spins) ? 0 : value;
    }"#;
    Module::compile(d, src, &["-O3"])
        .unwrap()
        .kernel("fill")
        .unwrap()
}

fn fill(s: &Stream, k: &Kernel, b: &mut Buffer<u32>, value: u32, slow: bool) {
    let spins = if slow { 20_000_000 } else { 0 };
    unsafe { s.launch(k, Grid::new(1, 64), (b, value, spins)) }.unwrap();
}

#[test]
fn recycles_without_waiting() {
    let _alone = alone();
    let s = stream();
    let k = fill_kernel(s.device());
    let pool = Pool::new(&s);
    let mut a = pool.zeroed::<u32>(64).unwrap();
    fill(&s, &k, &mut a, 1, true);
    drop(a);
    let mut b = pool.zeroed::<u32>(60).unwrap(); // same size class
    assert!(!s.is_idle().unwrap(), "neither drop nor zeroed may wait");
    assert_eq!(pool.stats().in_use, 256);
    assert_eq!(pool.stats().cached, 0, "the block should be reused");
    // The old kernel must not overwrite the new buffer.
    assert_eq!(s.read(&b).unwrap(), [0; 60]);
    s.write(&[7; 60], &mut b).unwrap();
    assert_eq!(s.read(&b).unwrap(), [7; 60]);
}

/// Recycled memory first used on a different stream: the previous owner's work
/// on the pool's stream has to finish first.
#[test]
fn new_owner_on_another_stream() {
    let _alone = alone();
    let (s, other) = (stream(), stream());
    let k = fill_kernel(s.device());
    let pool = Pool::new(&s);
    let mut a = pool.zeroed::<u32>(64).unwrap();
    fill(&s, &k, &mut a, 1, true);
    drop(a);
    let mut b = unsafe { pool.uninit::<u32>(64) }.unwrap();
    fill(&other, &k, &mut b, 2, false);
    other.synchronize().unwrap();
    s.synchronize().unwrap();
    assert_eq!(s.read(&b).unwrap(), [2; 64]);
}

/// The reverse: the previous owner was used on a different stream.
#[test]
fn old_owner_on_another_stream() {
    let _alone = alone();
    let (s, other) = (stream(), stream());
    let k = fill_kernel(s.device());
    let pool = Pool::new(&s);
    let mut a = pool.zeroed::<u32>(64).unwrap();
    fill(&other, &k, &mut a, 1, true);
    drop(a);
    let mut b = pool.zeroed::<u32>(64).unwrap();
    fill(&s, &k, &mut b, 2, false);
    s.synchronize().unwrap();
    other.synchronize().unwrap();
    assert_eq!(s.read(&b).unwrap(), [2; 64]);
}

#[test]
fn outlives_stream_and_pool() {
    let _alone = alone();
    let (s, reader) = (stream(), stream());
    let k = fill_kernel(s.device());
    let pool = Pool::new(&s);
    let mut a = pool.zeroed::<u32>(64).unwrap();
    fill(&s, &k, &mut a, 3, true);
    drop(pool);
    drop(s);
    assert_eq!(reader.read(&a).unwrap(), [3; 64]);
}

#[test]
fn stats_trim_and_edge_sizes() {
    let _alone = alone();
    let s = stream();
    let pool = Pool::new(&s);
    let empty = pool.zeroed::<f64>(0).unwrap();
    assert!(empty.is_empty() && pool.stats() == Default::default());
    assert!(pool.zeroed::<u64>(usize::MAX).is_err());
    assert!(pool.zeroed::<u8>(isize::MAX as usize).is_err());
    assert_eq!(
        pool.stats(),
        Default::default(),
        "failures must not be counted"
    );

    let a = pool.from_slice(&[1u8; 1000]).unwrap();
    let b = pool.from_slice(&[2u8; 1000]).unwrap();
    assert_eq!((pool.stats().in_use, pool.stats().cached), (2048, 0));
    drop(a);
    assert_eq!((pool.stats().in_use, pool.stats().cached), (1024, 1024));
    pool.trim();
    assert_eq!((pool.stats().in_use, pool.stats().cached), (1024, 0));
    assert_eq!(s.read(&b).unwrap(), [2; 1000]);
}

/// Fills most of the GPU with cached blocks of one size, then asks for another.
#[test]
fn out_of_memory_releases_the_cache() {
    let _alone = alone();
    let s = stream();
    let pool = Pool::new(&s);
    let total = s.device().info().unwrap().total_memory;
    let part = |n| unsafe { pool.uninit::<u8>(total / 10 * n) };
    let Ok(first) = part(6) else {
        eprintln!("skipped: GPU memory is in use by something else");
        return;
    };
    drop(first);
    assert!(pool.stats().cached > total / 2);
    let second = part(7).unwrap();
    assert_eq!(pool.stats().cached, 0);
    drop(second);
}

/// Many threads and two streams, checking every buffer for foreign writes.
#[test]
fn stress() {
    let _alone = alone();
    let (s, other) = (stream(), stream());
    let pool = Pool::new(&s);
    std::thread::scope(|t| {
        for id in 0..8u32 {
            let (s, other, pool) = (&s, &other, &pool);
            t.spawn(move || {
                for i in 0..150u32 {
                    let len = 1 + (id * 977 + i * 131) as usize % 5000;
                    let value = id << 16 | i;
                    let on = if (id + i) % 5 == 0 { other } else { s };
                    let a = pool.from_slice(&vec![value; len]).unwrap();
                    let mut b = pool.zeroed(len).unwrap();
                    on.copy(&a, &mut b).unwrap();
                    drop(a);
                    assert!(on.read(&b).unwrap().iter().all(|&x| x == value));
                }
            });
        }
    });
    assert_eq!(pool.stats().in_use, 0);
}
