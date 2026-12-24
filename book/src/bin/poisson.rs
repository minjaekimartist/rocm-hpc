use hpc::sparse::{Sparse, conjugate_gradient};
use hpc::{Buffer, Device, Stream};
use std::time::Instant;

// ANCHOR: matrix
/// Each cell of an `n` by `n` plate is joined to its neighbors. The edge is kept at 0.
fn plate(n: usize) -> Vec<(usize, usize, f64)> {
    let mut elements = Vec::with_capacity(5 * n * n);
    for y in 0..n {
        for x in 0..n {
            let i = y * n + x;
            elements.push((i, i, 4.0));
            if x > 0 {
                elements.push((i, i - 1, -1.0));
            }
            if x < n - 1 {
                elements.push((i, i + 1, -1.0));
            }
            if y > 0 {
                elements.push((i, i - n, -1.0));
            }
            if y < n - 1 {
                elements.push((i, i + n, -1.0));
            }
        }
    }
    elements
}
// ANCHOR_END: matrix

fn main() -> hpc::Result<()> {
    let stream = Stream::new(Device::first_discrete()?)?;
    for n in [250, 500, 1000] {
        // ANCHOR: solve
        let size = n * n;
        let mut a = Sparse::from_triplets(&stream, size, size, &plate(n))?;
        let b = Buffer::from_slice(&stream, &vec![1.0f64; size])?; // heated everywhere
        let mut x = Buffer::zeroed(&stream, size)?;
        let clock = Instant::now();
        let plain = conjugate_gradient(&mut a, &b, &mut x, 1e-8, 10_000)?;
        let plain_time = clock.elapsed();
        assert!(plain.converged);

        a.multigrid()?;
        let mut x = Buffer::zeroed(&stream, size)?;
        let clock = Instant::now();
        let better = conjugate_gradient(&mut a, &b, &mut x, 1e-8, 10_000)?;
        assert!(better.converged);
        // ANCHOR_END: solve
        println!(
            "{size:8} cells: {:5} steps in {plain_time:.0?}, with multigrid {:3} in {:.0?}",
            plain.steps,
            better.steps,
            clock.elapsed()
        );
        // Known from the exact solution: the middle has 0.07367 times the square of the width.
        let middle = stream.read(&x)?[n / 2 * n + n / 2] / ((n + 1) * (n + 1)) as f64;
        assert!((middle - 0.07367).abs() < 1e-4, "{middle}");
    }
    Ok(())
}
