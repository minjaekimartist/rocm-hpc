use hpc::{Buffer, Device, Grid, Module, Stream};

// ANCHOR: source
const SOURCE: &str = r#"
extern "C" __global__ void saxpy(float* y, const float* x, float a, unsigned n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = a * x[i] + y[i];
}
"#;
// ANCHOR_END: source

fn main() -> hpc::Result<()> {
    let stream = Stream::new(Device::first_discrete()?)?;

    // ANCHOR: compile
    let module = Module::compile(stream.device(), SOURCE, &["-O3"])?;
    let saxpy = module.kernel("saxpy")?;
    // ANCHOR_END: compile

    // ANCHOR: launch
    let n = 1_000_000;
    let x: Vec<f32> = (0..n).map(|i| i as f32).collect();
    let x = Buffer::from_slice(&stream, &x)?;
    let mut y = Buffer::from_slice(&stream, &vec![1.0f32; n])?;

    let grid = Grid::covering(n as u32, 256);
    // SAFETY: the arguments match the kernel, which only touches the first `n` elements.
    unsafe { stream.launch(&saxpy, grid, (&mut y, &x, 2.0f32, n as u32))? };
    // ANCHOR_END: launch

    let y = stream.read(&y)?;
    println!("{:?} ... {}", &y[..4], y[n - 1]);
    assert!(
        y.iter()
            .enumerate()
            .all(|(i, &y)| y == 2.0 * i as f32 + 1.0)
    );
    Ok(())
}
