use hpc::blas::{Blas, MatMut, MatRef};
use hpc::{Buffer, Device, Stream};

fn main() -> hpc::Result<()> {
    let stream = Stream::new(Device::first_discrete()?)?;
    let mut blas = Blas::new(&stream)?;

    // ANCHOR: small
    // [1 3]   [5]   [1*5 + 3*6]
    // [2 4] * [6] = [2*5 + 4*6]
    let a = Buffer::from_slice(&stream, &[1.0f64, 2.0, 3.0, 4.0])?;
    let b = Buffer::from_slice(&stream, &[5.0f64, 6.0])?;
    let mut c = Buffer::zeroed(&stream, 2)?;
    blas.gemm(
        1.0,
        MatRef::new(&a, 2, 2)?,
        MatRef::new(&b, 2, 1)?,
        0.0,
        MatMut::new(&mut c, 2, 1)?,
    )?;
    assert_eq!(stream.read(&c)?, [23.0, 34.0]);
    // ANCHOR_END: small

    // ANCHOR: speed
    let n = 8192;
    let a = Buffer::from_slice(&stream, &vec![0.5f32; n * n])?;
    let mut c = Buffer::zeroed(&stream, n * n)?;
    let mut time = std::time::Duration::ZERO;
    for _ in 0..3 {
        let start = stream.record()?;
        let a = MatRef::new(&a, n, n)?;
        blas.gemm(1.0, a, a.t(), 0.0, MatMut::new(&mut c, n, n)?)?;
        let end = stream.record()?;
        end.synchronize()?;
        time = end.duration_since(&start)?; // of the last one
    }
    let operations = 2.0 * (n as f64).powi(3);
    // ANCHOR_END: speed
    let tflops = operations / time.as_secs_f64() / 1e12;
    println!("{time:?}, {tflops:.1} TFLOPS");
    assert_eq!(stream.read(&c)?[0], 0.25 * n as f32);
    Ok(())
}
