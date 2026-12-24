use hpc::blas::{Blas, MatMut, MatRef};
use hpc::solver::{Lu, least_squares};
use hpc::{Buffer, Device, Stream};

fn main() -> hpc::Result<()> {
    let stream = Stream::new(Device::first_discrete()?)?;
    let mut blas = Blas::new(&stream)?;

    // ANCHOR: lu
    // A matrix with a large diagonal, and numbers that look random elsewhere.
    let n = 2000;
    let element = |i: usize| {
        if i.is_multiple_of(n + 1) {
            50.0
        } else {
            (i as f64 * 12.9898).sin()
        }
    };
    let a: Vec<f64> = (0..n * n).map(element).collect();
    let a = Buffer::from_slice(&stream, &a)?;
    let b = Buffer::from_slice(&stream, &vec![1.0f64; n])?;

    // Both are overwritten, so these are copies.
    let mut factors = Buffer::zeroed(&stream, n * n)?;
    let mut x = Buffer::zeroed(&stream, n)?;
    stream.copy(&a, &mut factors)?;
    stream.copy(&b, &mut x)?;

    let lu = Lu::new(&mut blas, MatMut::new(&mut factors, n, n)?)?;
    lu.solve(&mut blas, MatMut::new(&mut x, n, 1)?)?;
    // ANCHOR_END: lu

    // ANCHOR: check
    let mut rest = Buffer::zeroed(&stream, n)?;
    stream.copy(&b, &mut rest)?;
    blas.gemv(-1.0, MatRef::new(&a, n, n)?, &x, 1.0, &mut rest)?; // b - a * x
    let error = blas.nrm2(&rest)? / blas.nrm2(&b)?;
    println!(
        "error {error:.1e}, condition {:.0}",
        lu.condition(&mut blas)?
    );
    // ANCHOR_END: check
    assert!(error < 1e-12);

    // ANCHOR: fit
    // Measurements of 3 + 2t - 0.5t², with some noise.
    let m = 200;
    let t: Vec<f64> = (0..m).map(|i| i as f64 * 0.02).collect();
    let noise = |i: usize| 0.01 * (i as f64 * 78.233).sin();
    let measured: Vec<f64> = (0..m)
        .map(|i| 3.0 + 2.0 * t[i] - 0.5 * t[i] * t[i] + noise(i))
        .collect();
    // One column for each of 1, t and t².
    let columns: Vec<f64> = (0..3)
        .flat_map(|p| t.iter().map(move |t| t.powi(p)))
        .collect();
    let mut a = Buffer::from_slice(&stream, &columns)?;
    let mut b = Buffer::from_slice(&stream, &measured)?;
    least_squares(
        &mut blas,
        MatMut::new(&mut a, m, 3)?,
        MatMut::new(&mut b, m, 1)?,
    )?;
    let found = &stream.read(&b)?[..3];
    // ANCHOR_END: fit
    println!("{found:.3?}");
    assert!(
        found
            .iter()
            .zip([3.0, 2.0, -0.5])
            .all(|(a, b)| (a - b).abs() < 0.01)
    );
    Ok(())
}
