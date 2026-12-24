use std::f64::consts::FRAC_PI_4;

use hpc::blas::Blas;
use hpc::random::Random;
use hpc::{Buffer, Device, Grid, Module, Stream};

// ANCHOR: source
const SOURCE: &str = r#"
// 1 for each point inside of the circle, and 0 for the others.
extern "C" __global__ void inside(double* hit, const float* x, const float* y, unsigned n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) hit[i] = x[i] * x[i] + y[i] * y[i] < 1;
}
"#;
// ANCHOR_END: source

fn main() -> hpc::Result<()> {
    let stream = Stream::new(Device::first_discrete()?)?;
    let inside = Module::compile(stream.device(), SOURCE, &["-O3"])?.kernel("inside")?;
    let mut blas = Blas::new(&stream)?;

    // ANCHOR: count
    let n = 50_000_000;
    let mut random = Random::new(&stream, 42)?;
    let mut x = Buffer::<f32>::zeroed(&stream, n)?;
    let mut y = Buffer::<f32>::zeroed(&stream, n)?;
    let mut hit = Buffer::<f64>::zeroed(&stream, n)?;
    let (mut hits, mut points) = (0.0, 0.0);
    for round in 1..=20 {
        random.uniform(&mut x)?;
        random.uniform(&mut y)?;
        // SAFETY: the arguments match, and all buffers have `n` elements.
        unsafe {
            stream.launch(
                &inside,
                Grid::covering(n as u32, 256),
                (&mut hit, &x, &y, n as u32),
            )?
        };
        hits += blas.dot(&hit, &hit)?; // 1 * 1 for each hit
        points += n as f64;
        if [1, 5, 20].contains(&round) {
            let pi = 4.0 * hits / points;
            let error = 4.0 * (FRAC_PI_4 * (1.0 - FRAC_PI_4) / points).sqrt();
            println!("{:4.0} million points: {pi:.6} ± {error:.6}", points / 1e6);
        }
    }
    // ANCHOR_END: count
    assert!((4.0 * hits / points - std::f64::consts::PI).abs() < 3e-4);
    Ok(())
}
