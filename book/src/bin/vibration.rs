use hpc::blas::{Blas, MatMut};
use hpc::solver::eigenvectors;
use hpc::{Buffer, Device, Stream};
use std::f64::consts::PI;

fn main() -> hpc::Result<()> {
    let stream = Stream::new(Device::first_discrete()?)?;
    let mut blas = Blas::new(&stream)?;

    // ANCHOR: matrix
    // Equal weights in a row, joined by equal springs. Both ends are fixed.
    let n = 500;
    let mut a = vec![0.0f64; n * n];
    for i in 0..n {
        a[i * n + i] = 2.0;
        if i > 0 {
            a[i * n + i - 1] = -1.0;
            a[(i - 1) * n + i] = -1.0;
        }
    }
    let mut a = Buffer::from_slice(&stream, &a)?;
    let values = eigenvectors(&mut blas, MatMut::new(&mut a, n, n)?)?;
    // ANCHOR_END: matrix

    // ANCHOR: result
    let values = stream.read(&values)?;
    for (k, value) in values.iter().take(3).enumerate() {
        let exact = 2.0 * (PI * (k + 1) as f64 / (2.0 * (n + 1) as f64)).sin();
        println!("frequency {:.9}, exactly {exact:.9}", value.sqrt());
        assert!((value.sqrt() - exact).abs() < 1e-9);
    }
    // Column 0 of `a` is now the slowest vibration: a single arc.
    let shape = &stream.read(&a)?[..n];
    // ANCHOR_END: result
    let middle = shape[n / 2];
    assert!(
        shape
            .iter()
            .all(|s| s * middle > 0.0 && s.abs() <= middle.abs() + 1e-9)
    );
    Ok(())
}
