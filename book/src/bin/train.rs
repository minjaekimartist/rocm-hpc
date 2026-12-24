use hpc::blas::{Blas, MatMut, MatRef};
use hpc::nn::{Activation, Adam, Init, Nn, Param, TensorMut, TensorRef};
use hpc::{Buffer, Device, Stream};

const INPUTS: usize = 3;
const HIDDEN: usize = 128;
const CLASSES: usize = 3;

// ANCHOR: data
/// Points on three spiral arms. The network has to tell which arm each belongs to.
fn spirals(count: usize) -> (Vec<f32>, Vec<u32>) {
    let (mut points, mut arms) = (Vec::new(), Vec::new());
    for i in 0..count {
        let arm = i % CLASSES;
        let radius = (i / CLASSES) as f32 / (count / CLASSES) as f32;
        let wobble = 0.15 * (i as f32 * 12.9898).sin();
        let angle = 4.0 * radius + arm as f32 * std::f32::consts::TAU / 3.0 + wobble;
        // The third input is always 1, so that each neuron can have an offset.
        points.extend([radius * angle.cos(), radius * angle.sin(), 1.0]);
        arms.push(arm as u32);
    }
    (points, arms)
}
// ANCHOR_END: data

fn main() -> hpc::Result<()> {
    let stream = Stream::new(Device::first_discrete()?)?;
    let (mut nn, mut blas) = (Nn::new(&stream)?, Blas::new(&stream)?);

    // ANCHOR: setup
    let n = 1500;
    let (points, arms) = spirals(n);
    let x = Buffer::from_slice(&stream, &points)?;
    let targets = Buffer::from_slice(&stream, &arms)?;

    let mut w1 = Param::<f32>::random(&mut nn, Init::he(INPUTS), 1, HIDDEN * INPUTS)?;
    let mut w2 = Param::<f32>::random(&mut nn, Init::xavier(HIDDEN, CLASSES), 2, CLASSES * HIDDEN)?;

    let zeros = |len| Buffer::<f32>::zeroed(&stream, len);
    let (mut sums, mut hidden, mut scores) =
        (zeros(n * HIDDEN)?, zeros(n * HIDDEN)?, zeros(n * CLASSES)?);
    let (mut dsums, mut dhidden, mut dscores) =
        (zeros(n * HIDDEN)?, zeros(n * HIDDEN)?, zeros(n * CLASSES)?);
    let (mut dw1, mut dw2, mut loss) =
        (zeros(HIDDEN * INPUTS)?, zeros(CLASSES * HIDDEN)?, zeros(1)?);
    let adam = Adam {
        learning_rate: 0.01,
        ..Adam::default()
    };
    // ANCHOR_END: setup

    let mut last = f32::INFINITY;
    for step in 0..=1000 {
        // ANCHOR: forward
        // For `blas`, each column is one point.
        let points = MatRef::new(&x, INPUTS, n)?;
        let weights = MatRef::new(w1.value(), HIDDEN, INPUTS)?;
        blas.gemm(
            1.0,
            weights,
            points,
            0.0,
            MatMut::new(&mut sums, HIDDEN, n)?,
        )?;
        // For `nn`, the same memory has one row for each point.
        nn.activation(
            Activation::Relu,
            TensorRef::new(&sums, &[n, HIDDEN])?,
            TensorMut::new(&mut hidden, &[n, HIDDEN])?,
        )?;
        let weights = MatRef::new(w2.value(), CLASSES, HIDDEN)?;
        let input = MatRef::new(&hidden, HIDDEN, n)?;
        blas.gemm(
            1.0,
            weights,
            input,
            0.0,
            MatMut::new(&mut scores, CLASSES, n)?,
        )?;
        nn.cross_entropy(
            TensorRef::new(&scores, &[n, CLASSES])?,
            TensorRef::new(&targets, &[n])?,
            1.0,
            TensorMut::new(&mut loss, &[1])?,
            Some(TensorMut::new(&mut dscores, &[n, CLASSES])?),
        )?;
        // ANCHOR_END: forward

        // ANCHOR: backward
        let d = MatRef::new(&dscores, CLASSES, n)?;
        blas.gemm(
            1.0,
            d,
            input.t(),
            0.0,
            MatMut::new(&mut dw2, CLASSES, HIDDEN)?,
        )?;
        blas.gemm(
            1.0,
            weights.t(),
            d,
            0.0,
            MatMut::new(&mut dhidden, HIDDEN, n)?,
        )?;
        nn.activation_backward(
            Activation::Relu,
            TensorRef::new(&dhidden, &[n, HIDDEN])?,
            TensorRef::new(&sums, &[n, HIDDEN])?,
            TensorMut::new(&mut dsums, &[n, HIDDEN])?,
        )?;
        let d = MatRef::new(&dsums, HIDDEN, n)?;
        blas.gemm(
            1.0,
            d,
            points.t(),
            0.0,
            MatMut::new(&mut dw1, HIDDEN, INPUTS)?,
        )?;

        nn.adam(&adam, &mut w1, &dw1)?;
        nn.adam(&adam, &mut w2, &dw2)?;
        // ANCHOR_END: backward

        if step % 250 == 0 {
            last = stream.read(&loss)?[0];
            println!("step {step:4}: loss {last:.4}");
        }
    }

    // ANCHOR: test
    let scores = stream.read(&scores)?;
    let best = |s: &[f32]| (0..CLASSES).max_by(|&a, &b| s[a].total_cmp(&s[b]));
    let right = scores
        .chunks(CLASSES)
        .zip(&arms)
        .filter(|(s, arm)| best(s) == Some(**arm as usize))
        .count();
    println!("{:.1} % right", 100.0 * right as f64 / n as f64);
    // ANCHOR_END: test
    assert!(last < 0.1 && right as f64 > 0.97 * n as f64);
    Ok(())
}
