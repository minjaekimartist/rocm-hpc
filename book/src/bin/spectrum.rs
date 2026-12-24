use hpc::fft::RealFft;
use hpc::random::Random;
use hpc::{Buffer, Device, Stream};
use std::f32::consts::TAU;

fn main() -> hpc::Result<()> {
    let stream = Stream::new(Device::first_discrete()?)?;

    // ANCHOR: signal
    // One second of two quiet tones, with 8192 samples, in much louder noise.
    let n = 8192;
    let mut noise = Buffer::<f32>::zeroed(&stream, n)?;
    Random::new(&stream, 1)?.normal(0.0, 1.0, &mut noise)?;
    let mut signal = stream.read(&noise)?;
    for (i, s) in signal.iter_mut().enumerate() {
        let t = i as f32 / n as f32;
        *s += 0.3 * (TAU * 440.0 * t).sin() + 0.2 * (TAU * 1000.0 * t).sin();
    }
    // ANCHOR_END: signal

    // ANCHOR: transform
    let mut fft = RealFft::<f32>::new(&stream, &[n], 1)?;
    let x = Buffer::from_slice(&stream, &signal)?;
    let mut y = Buffer::zeroed(&stream, fft.complex_len())?;
    fft.forward(&x, &mut y)?;

    let spectrum = stream.read(&y)?;
    let mut loudest: Vec<usize> = (0..spectrum.len()).collect();
    loudest.sort_by(|&a, &b| spectrum[b].norm().total_cmp(&spectrum[a].norm()));
    for &frequency in &loudest[..3] {
        let strength = 2.0 * spectrum[frequency].norm() / n as f32;
        println!("{frequency:5} Hz with strength {strength:.2}");
    }
    // ANCHOR_END: transform
    assert_eq!(loudest[..2], [440, 1000]);
    Ok(())
}
