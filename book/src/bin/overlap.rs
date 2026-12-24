use hpc::{Buffer, Device, Grid, HostBuffer, Kernel, Module, Stream, Transfer};
use std::time::{Duration, Instant};

const SOURCE: &str = r#"
// Something that takes a while for each element.
extern "C" __global__ void work(float* sum, const float* x, unsigned n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = x[i];
    for (int k = 0; k < 2000; k++) v = v * 0.999f + 0.001f;
    sum[i] += v;
}
"#;
const N: usize = 1 << 24;
const ROUNDS: usize = 50;

// ANCHOR: simple
fn one_after_another(
    compute: &Stream,
    work: &Kernel,
    sum: &mut Buffer<f32>,
) -> hpc::Result<Duration> {
    let data = vec![1.0f32; N];
    let mut input = Buffer::<f32>::zeroed(compute, N)?;
    let clock = Instant::now();
    for _ in 0..ROUNDS {
        compute.write(&data, &mut input)?;
        let grid = Grid::covering(N as u32, 256);
        // SAFETY: the arguments match, and both buffers have `N` elements.
        unsafe { compute.launch(work, grid, (&mut *sum, &input, N as u32))? };
    }
    compute.synchronize()?;
    Ok(clock.elapsed())
}
// ANCHOR_END: simple

// ANCHOR: overlap
fn at_the_same_time(
    compute: &Stream,
    work: &Kernel,
    sum: &mut Buffer<f32>,
) -> hpc::Result<Duration> {
    let load = Stream::new(compute.device())?;
    // One is computed with while the other is filled.
    let mut inputs = [
        Buffer::<f32>::zeroed(&load, N)?,
        Buffer::<f32>::zeroed(&load, N)?,
    ];
    let data = vec![1.0f32; N];
    let mut hosts = vec![
        HostBuffer::from_slice(&data)?,
        HostBuffer::from_slice(&data)?,
    ];
    let mut computed = [compute.record()?, compute.record()?];
    let mut uploads: Vec<Transfer<f32>> = Vec::new();

    let clock = Instant::now();
    for round in 0..ROUNDS {
        let i = round % 2;
        // The pinned memory is free again when its last upload is done.
        let host = match hosts.pop() {
            Some(host) => host,
            None => uploads.remove(0).wait()?,
        };
        load.wait_for(&computed[i])?; // nobody reads this input anymore
        let upload = load.upload(host, &mut inputs[i])?;
        compute.wait_for(upload.event())?; // the data has arrived
        uploads.push(upload);

        let grid = Grid::covering(N as u32, 256);
        // SAFETY: as above.
        unsafe { compute.launch(work, grid, (&mut *sum, &inputs[i], N as u32))? };
        computed[i] = compute.record()?;
    }
    compute.synchronize()?;
    Ok(clock.elapsed())
}
// ANCHOR_END: overlap

fn main() -> hpc::Result<()> {
    let compute = Stream::new(Device::first_discrete()?)?;
    let module = Module::compile(compute.device(), SOURCE, &["-O3"])?;
    let work = module.kernel("work")?;
    let mut sum = Buffer::<f32>::zeroed(&compute, N)?;

    let simple = one_after_another(&compute, &work, &mut sum)?;
    println!("one after another: {simple:?}");
    let overlapped = at_the_same_time(&compute, &work, &mut sum)?;
    println!("at the same time:  {overlapped:?}");

    let right = 2.0 * ROUNDS as f32;
    assert!(compute.read(&sum)?.iter().all(|s| (s - right).abs() < 0.01));
    Ok(())
}
