use hpc::{Buffer, Device, Grid, Module, Stream};
use std::time::Instant;

const SOURCE: &str = r#"
extern "C" __global__ void triad(double* a, const double* b, const double* c, double s, unsigned n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) a[i] = b[i] + s * c[i];
}
"#;

fn main() -> hpc::Result<()> {
    let stream = Stream::new(Device::first_discrete()?)?;
    let module = Module::compile(stream.device(), SOURCE, &["-O3"])?;
    let triad = module.kernel("triad")?;

    let n = 1 << 26;
    let b = Buffer::from_slice(&stream, &vec![1.0f64; n])?;
    let c = Buffer::from_slice(&stream, &vec![2.0f64; n])?;
    let mut a = Buffer::<f64>::zeroed(&stream, n)?;
    let mut run = |times: usize| -> hpc::Result<()> {
        for _ in 0..times {
            let grid = Grid::covering(n as u32, 256);
            // SAFETY: the arguments match, and all three buffers have `n` elements.
            unsafe { stream.launch(&triad, grid, (&mut a, &b, &c, 3.0f64, n as u32))? };
        }
        Ok(())
    };
    // ANCHOR: measure
    run(1)?; // the first launch is slower
    stream.synchronize()?;

    let clock = Instant::now();
    let start = stream.record()?;
    run(20)?;
    let queued = clock.elapsed();
    let end = stream.record()?;
    end.synchronize()?;
    let time = end.duration_since(&start)? / 20;
    // ANCHOR_END: measure

    let bytes = (3 * n * size_of::<f64>()) as f64;
    println!("queuing took {queued:?}, one triad {time:?}");
    println!("{:.0} GB/s", bytes / time.as_secs_f64() / 1e9);
    assert!(stream.read(&a)?.iter().all(|&a| a == 7.0));
    Ok(())
}
