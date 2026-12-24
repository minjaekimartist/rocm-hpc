// ANCHOR: all
use hpc::{Buffer, Device, Stream};

fn main() -> hpc::Result<()> {
    // ANCHOR: device
    let device = Device::first_discrete()?;
    println!("{:?}", device.info()?);
    let stream = Stream::new(device)?;
    // ANCHOR_END: device

    // ANCHOR: copy
    let a = Buffer::from_slice(&stream, &[1.0f32, 2.0, 3.0])?;
    let mut b = Buffer::zeroed(&stream, a.len())?;
    stream.copy(&a, &mut b)?;
    let result = stream.read(&b)?;
    // ANCHOR_END: copy

    println!("{result:?}");
    assert_eq!(result, [1.0, 2.0, 3.0]);
    Ok(())
}
// ANCHOR_END: all
