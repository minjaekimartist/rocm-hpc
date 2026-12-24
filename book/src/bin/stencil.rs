use hpc::{Buffer, Device, Grid, Module, Stream};

// ANCHOR: source
const SOURCE: &str = r#"
extern "C" __global__ void step(float* to, const float* from, float c, unsigned n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * n) return;
    unsigned x = i % n, y = i / n;
    // The edge keeps its temperature.
    if (x == 0 || y == 0 || x == n - 1 || y == n - 1) {
        to[i] = from[i];
        return;
    }
    float around = from[i - 1] + from[i + 1] + from[i - n] + from[i + n];
    to[i] = from[i] + c * (around - 4 * from[i]);
}
"#;
// ANCHOR_END: source

fn main() -> hpc::Result<()> {
    let stream = Stream::new(Device::first_discrete()?)?;
    let module = Module::compile(stream.device(), SOURCE, &["-O3"])?;
    let step = module.kernel("step")?;

    // ANCHOR: steps
    // The left edge is hot, and everything else is cold.
    let n = 64;
    let start: Vec<f32> = (0..n * n)
        .map(|i| if i % n == 0 { 100.0 } else { 0.0 })
        .collect();
    let mut now = Buffer::from_slice(&stream, &start)?;
    let mut next = Buffer::<f32>::zeroed(&stream, n * n)?;

    let grid = Grid::covering((n * n) as u32, 256);
    for _ in 0..10_000 {
        // SAFETY: the arguments match, and both buffers have `n * n` elements.
        unsafe { stream.launch(&step, grid, (&mut next, &now, 0.2f32, n as u32))? };
        std::mem::swap(&mut now, &mut next);
    }
    // ANCHOR_END: steps

    let plate = stream.read(&now)?;
    let row = &plate[n / 2 * n..][..n];
    for x in [0, 8, 16, 32, 48, 63] {
        println!("{x:3}: {:6.2} degrees", row[x]);
    }
    // Averaged over the four sides that could be hot, the middle has a quarter of the heat.
    let middle: f32 = [31, 32].iter().map(|x| row[*x]).sum::<f32>() / 2.0;
    assert!((middle - 25.0).abs() < 0.5);
    Ok(())
}
