//! Needs a discrete AMD GPU.

use hpc::{Buffer, Device, Error, Stream, sys::hip};

fn stream() -> Stream {
    Stream::new(Device::first_discrete().unwrap()).unwrap()
}

#[test]
fn device_info() {
    let info = Device::first_discrete().unwrap().info().unwrap();
    assert!(info.arch.starts_with("gfx"), "{info:?}");
    assert!(!info.name.is_empty() && info.total_memory > 0 && !info.integrated);
    assert_eq!(Device::new(usize::MAX), Err(Error::NoDevice));
    assert_eq!(
        Device::new(Device::all().unwrap().len()),
        Err(Error::NoDevice)
    );
}

#[test]
fn round_trip_and_queued_copy() {
    let s = stream();
    let data: Vec<u32> = (0..1 << 22).collect();
    let a = Buffer::from_slice(&s, &data).unwrap();
    let mut b = Buffer::zeroed(&s, a.len()).unwrap();
    assert!(s.read(&b).unwrap().iter().all(|&x| x == 0));
    s.copy(&a, &mut b).unwrap();
    drop(a); // must wait for the queued copy
    assert_eq!(s.read(&b).unwrap(), data);
    assert!(s.is_idle().unwrap());
}

#[test]
fn stream_dropped_before_its_work_is_read() {
    let (s, reader) = (stream(), stream());
    let data = vec![7u8; 64 << 20];
    let a = Buffer::from_slice(&s, &data).unwrap();
    let mut b = Buffer::zeroed(&s, a.len()).unwrap();
    s.copy(&a, &mut b).unwrap();
    drop(s);
    assert!(reader.read(&b).unwrap() == data);
}

#[test]
fn empty_buffers() {
    let s = stream();
    let a = Buffer::<f64>::from_slice(&s, &[]).unwrap();
    let mut b = Buffer::zeroed(&s, 0).unwrap();
    s.copy(&a, &mut b).unwrap();
    assert!(b.is_empty() && s.read(&b).unwrap().is_empty());
}

#[test]
fn misuse_is_an_error() {
    let s = stream();
    let mut b = Buffer::<f32>::zeroed(&s, 4).unwrap();
    assert_eq!(
        s.write(&[1.0], &mut b),
        Err(Error::LengthMismatch { src: 1, dst: 4 })
    );
    assert_eq!(
        s.read_into(&b, &mut [0.0; 5]),
        Err(Error::LengthMismatch { src: 4, dst: 5 })
    );
    assert_eq!(
        Buffer::<u64>::zeroed(&s, usize::MAX).unwrap_err(),
        Error::SizeOverflow
    );
    // 4 TiB: a real out-of-memory from HIP, with a readable message.
    let e = Buffer::<u8>::zeroed(&s, 1 << 42).unwrap_err();
    assert!(
        matches!(
            e,
            Error::Hip {
                call: "hipMalloc",
                code: hip::hipError_t::hipErrorOutOfMemory
            }
        ),
        "{e}"
    );
    assert!(e.to_string().contains("memory"), "{e}");
}

#[test]
fn buffers_stay_on_their_device() {
    let s = stream();
    // Only meaningful with a second GPU; an integrated one is enough.
    let Some(other) = Device::all()
        .unwrap()
        .into_iter()
        .find(|&d| d != s.device())
    else {
        eprintln!("skipped: only one GPU");
        return;
    };
    // SAFETY: never read.
    let mut b = unsafe { Buffer::<u8>::uninit(other, 16) }.unwrap();
    assert_eq!(
        s.write(&[0; 16], &mut b),
        Err(Error::DeviceMismatch {
            stream: s.device(),
            other
        })
    );
}

#[test]
fn current_device_is_restored() {
    let last = Device::all().unwrap().len() as i32 - 1;
    let mut now = -1;
    unsafe {
        assert_eq!(hip::hipSetDevice(last), hip::hipError_t::hipSuccess);
        drop(Buffer::from_slice(&stream(), &[1u8]).unwrap());
        assert_eq!(hip::hipGetDevice(&mut now), hip::hipError_t::hipSuccess);
    }
    assert_eq!(now, last);
}

#[test]
fn shared_across_threads() {
    let s = stream();
    std::thread::scope(|t| {
        for i in 0..8u32 {
            let s = &s;
            t.spawn(move || {
                for _ in 0..20 {
                    let b = Buffer::from_slice(s, &vec![i; 10_000]).unwrap();
                    assert!(s.read(&b).unwrap().iter().all(|&x| x == i));
                }
            });
        }
    });
}
