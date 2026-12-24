# rocm-hpc

Rust library for computing on AMD GPUs, for HPC and machine learning. It has safe types
for GPU memory and streams, runs your own kernels, and covers dense and sparse linear
algebra, Fourier transforms, random numbers and neural networks, mostly through AMD's
libraries.

```rust
use hpc::{Buffer, Device, Grid, Module, Stream};

fn main() -> hpc::Result<()> {
    let device = Device::first_discrete()?;
    let stream = Stream::new(device)?;

    let module = Module::compile(device, r#"
        extern "C" __global__ void scale(float* x, float a, unsigned n) {
            unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i < n) x[i] *= a;
        }
    "#, &["-O3"])?;
    let scale = module.kernel("scale")?;

    let mut x = Buffer::from_slice(&stream, &[1.0f32; 1000])?;
    // SAFETY: the arguments match the kernel, which stays within `n`.
    unsafe { stream.launch(&scale, Grid::covering(1000, 256), (&mut x, 2.0f32, 1000u32))? };
    assert_eq!(stream.read(&x)?, [2.0; 1000]);
    Ok(())
}
```

**New to GPU computing?** There is a book that starts from the basics, in
[English](https://minjaekimartist.github.io/rocm-hpc/en/) and
[Korean (한국어)](https://minjaekimartist.github.io/rocm-hpc/ko/).

## Requirements

- Linux with [ROCm](https://rocm.docs.amd.com) 7.1. The build warns about other
  versions. If ROCm is not in `/opt/rocm`, set `ROCM_PATH`.
- An AMD GPU that ROCm supports. **So far, everything has only been run on an Instinct
  MI100.** The library's own kernels also compile for the MI200, MI300 and MI350 series
  and for Radeon RX 6000 to 9000, and nothing in them depends on how many threads a GPU
  runs in lockstep. AMD's libraries do not support all of these equally well.
- Rust 1.88 or newer. The examples and tests use other crates that need at least 1.90.

In `Cargo.toml`, with the [features](#what-is-in-it) you need:

```toml
[dependencies]
rocm-hpc = { version = "0.1", features = ["rocblas", "miopen"] }
```

In code, the crate is called `hpc`.

## What is in it

| Feature | Module | Contents |
|---|---|---|
| always | `hpc` | Devices, buffers, streams, events, a memory pool, pinned host memory with background copies, kernels compiled at runtime |
| `rocblas` | `hpc::blas` | Matrix products in `f64`, `f32`, `f16`, `bf16` and complex numbers, also batched, and a search for the fastest kernel; dot products, norms, sums, matrix-vector products and triangular systems in `f64`, `f32` and complex numbers |
| `rocsolver` | `hpc::solver` | Linear systems, also many small ones at once, least squares, condition numbers, eigenvalues and eigenvectors (also of non-symmetric matrices) and singular values (SVD) in `f64`, `f32` and complex numbers. Includes `rocblas` |
| `hipfft` | `hpc::fft` | Fourier transforms of complex and real numbers in 1 to 3 dimensions, also batched, in `f64` and `f32` |
| `hipsparse` | `hpc::sparse` | Products of sparse matrices with vectors and with each other, transposes, and solvers for symmetric (conjugate gradients) and other systems (BiCGSTAB and GMRES), optionally with multigrid or incomplete LU; reads and writes Matrix Market files; converts to dense matrices; values can change in place, also those of products and transposes, in `f64`, `f32` and complex numbers. With `rocsolver`, also the lowest eigenvalues of large matrices |
| `hiprand` | `hpc::random` | Uniform, normal and Poisson random numbers, in `f64`, `f32` or `u32` |
| `miopen` | `hpc::nn` | Convolution, pooling, normalization, activations, softmax, embeddings, dropout, with gradients; random starting weights, cross-entropy, SGD, Adam, gradient clipping; checkpoints and safetensors files |
| both | `hpc::nn` | Attention with rotary positions, shared key and value heads, and a cache for writing text |

All of ROCm's functions are also available without safe wrappers: `hpc::sys` has those of
the enabled features, and [`crates/rocm-sys`](crates/rocm-sys) (`rocm-hpc-sys` on crates.io) has 17 libraries, including
hipTensor and RCCL.

To read the full documentation:

```bash
cargo doc --all-features --no-deps --open
```

### Matrix products

Matrices are stored **column by column**.

```rust
use hpc::{Buffer, Device, Stream, blas::{Blas, MatMut, MatRef}};

fn main() -> hpc::Result<()> {
    let stream = Stream::new(Device::first_discrete()?)?;
    let mut blas = Blas::new(&stream)?;

    let a = Buffer::from_slice(&stream, &[1.0f32, 2.0, 3.0, 4.0])?; // [1 3; 2 4]
    let b = Buffer::from_slice(&stream, &[5.0f32, 6.0, 7.0, 8.0])?; // [5 7; 6 8]
    let mut c = Buffer::zeroed(&stream, 4)?;
    let (a, b) = (MatRef::new(&a, 2, 2)?, MatRef::new(&b, 2, 2)?);
    blas.gemm(1.0, a, b, 0.0, MatMut::new(&mut c, 2, 2)?)?;
    assert_eq!(stream.read(&c)?, [23.0, 34.0, 31.0, 46.0]);
    Ok(())
}
```

### Linear systems

`solver` works on the same matrices, and overwrites them:

```rust
use hpc::{Buffer, Device, Stream, blas::{Blas, MatMut}, solver::Lu};

fn main() -> hpc::Result<()> {
    let stream = Stream::new(Device::first_discrete()?)?;
    let mut blas = Blas::new(&stream)?;

    let mut a = Buffer::from_slice(&stream, &[2.0f64, 1.0, 1.0, 3.0])?; // [2 1; 1 3]
    let mut b = Buffer::from_slice(&stream, &[4.0f64, 7.0])?;
    let lu = Lu::new(&mut blas, MatMut::new(&mut a, 2, 2)?)?;
    lu.solve(&mut blas, MatMut::new(&mut b, 2, 1)?)?;
    let x = stream.read(&b)?;
    assert!((x[0] - 1.0).abs() < 1e-12 && (x[1] - 2.0).abs() < 1e-12);
    Ok(())
}
```

### Sparse matrices

These only store the elements that are not zero, so systems can have millions of unknowns.
They are solved step by step, up to the error you ask for:

```rust
use hpc::{Buffer, Device, Stream, sparse::{Sparse, conjugate_gradient}};

fn main() -> hpc::Result<()> {
    let stream = Stream::new(Device::first_discrete()?)?;

    // Heat in a rod: each point is connected to its neighbors.
    let n = 1000;
    let mut elements = Vec::new();
    for i in 0..n {
        elements.push((i, i, 2.0f64));
        if i > 0 {
            elements.push((i, i - 1, -1.0));
            elements.push((i - 1, i, -1.0));
        }
    }
    let mut a = Sparse::from_triplets(&stream, n, n, &elements)?;
    a.multigrid()?; // optional
    let b = Buffer::from_slice(&stream, &vec![1.0; n])?;
    let mut x = Buffer::zeroed(&stream, n)?;
    let end = conjugate_gradient(&mut a, &b, &mut x, 1e-8, 100)?;
    assert!(end.converged);
    Ok(())
}
```

Which solver to use:

| Matrix | Solver |
|---|---|
| Symmetric positive definite, such as heat, diffusion or stiffness | `conjugate_gradient` |
| Any other square one, such as flow | `bicgstab`, and `gmres` if that fails |
| Small, or nothing else works | `to_dense`, and then `solver::Lu` |

What to prepare the matrix with, if the solver takes too many steps:

| | Good for | Not for |
|---|---|---|
| `multigrid` | Heat, diffusion, pressure, electric fields | Diagonals with both signs |
| `incomplete_lu` | Strong flow | More than about 30 elements in each row |

Both take time to set up, so for a single easy system, neither may be faster. Always check
`converged`.

### Neural networks

Tensors are stored **row by row**, images as `[batch, channels, height, width]`.

```rust
use hpc::{Buffer, Device, Stream, nn::{Activation, Nn, TensorMut, TensorRef}};

fn main() -> hpc::Result<()> {
    let stream = Stream::new(Device::first_discrete()?)?;
    let mut nn = Nn::new(&stream)?;

    let x = Buffer::from_slice(&stream, &[-1.0f32, 0.0, 1.0, 2.0])?;
    let mut y = Buffer::zeroed(&stream, 4)?;
    let (x, out) = (TensorRef::new(&x, &[2, 2])?, TensorMut::new(&mut y, &[2, 2])?);
    nn.activation(Activation::Relu, x, out)?;
    assert_eq!(stream.read(&y)?, [0.0, 0.0, 1.0, 2.0]);
    Ok(())
}
```

## Good to know

- **Calls return before the GPU is done.** Work on one stream runs in order. `read` and
  `synchronize` wait for it.
- **Streams do not wait for each other.** If one uses the results of another, call
  `Stream::wait_for` with an `Event`. Forgetting it gives wrong data, not an error.
- **Buffers and other objects can be dropped at any time**, also while the GPU uses them.
  Dropping a plain `Buffer` waits for the GPU, so take buffers from a `Pool` in hot loops.
- **Only launching your own kernels is `unsafe`** among the everyday functions, because
  Rust cannot check them. Wrong sizes or shapes elsewhere return an `Error`.
- **Mistakes in ROCm 7.1 are avoided** where we found them, such as wrong Cholesky factors on
  a busy GPU. This only helps if you use the safe modules, not `hpc::sys`. The details are in
  [`bugs`](bugs).
- **The first call is slow.** rocBLAS and MIOpen load or compile kernels then. MIOpen
  keeps them on disk, and so do `nn` and `sparse`, in `~/.cache/hpc`. `HPC_CACHE_DIR`
  sets another directory, or turns this off if it is empty. For `fft`, set
  `ROCFFT_RTC_CACHE_PATH` to the name of a file, or every program start compiles again.

## Examples

[`transformer`](examples/transformer.rs) trains a small GPT on this crate's source code in
some seconds, and then writes text with it:

```bash
cargo run --release --features rocblas,miopen --example transformer
```

[`llama`](examples/llama.rs) runs published models of the Llama, Qwen2 and Qwen3 families. This
downloads one of 270 MB and continues a sentence:

```bash
mkdir -p models/SmolLM2-135M && (cd models/SmolLM2-135M && curl -fL --remote-name-all https://huggingface.co/HuggingFaceTB/SmolLM2-135M/resolve/main/{config.json,tokenizer.json,model.safetensors})
```

```bash
cargo run --release --features rocblas,miopen --example llama -- models/SmolLM2-135M "Water boils at"
```

The top of the file explains how to chat, and how to make it faster with `--tune`.

[`heat`](examples/heat.rs) simulates how heat spreads through a plate of silicon and glass
with a million cells, and draws it to `target/heat.bmp`. The conductivity changes with the
temperature, so there is a new sparse system to solve in every time step:

```bash
cargo run --release --features hipsparse --example heat
```

## Speed

Measured on one MI100, for products of two 8192×8192 matrices:

| Type | TFLOPS |
|---|---|
| `f16` | 158 |
| `bf16` | 79 |
| `f32` | 43 |
| `f64` | 9.2 |

Other operations, on the same card:

| Operation | Time |
|---|---|
| LU factorization, 8192×8192, `f64` | 221 ms |
| Eigenvectors of a symmetric matrix, 4096×4096, `f64` | 592 ms |
| Fourier transform, 512×512×512, `Complex<f32>`, in place | 12 ms |
| Sparse matrix times vector, 3D grid with 8 million unknowns, `f64` | 0.9 ms |
| Solving that system to an error of 1e-8 with multigrid | 116 ms |
| Setting up multigrid for it, once for each matrix | 1,571 ms |

## The book

[The book](https://minjaekimartist.github.io/rocm-hpc/) teaches how to compute on a GPU with
this library, from the first program to simulations and neural networks. Its programs are in
`book/src/bin`, and `cargo test -p rocm-hpc-book` runs them all.

After changing it, build it with [mdBook](https://rust-lang.github.io/mdBook/), and open
`book/build/en/index.html`. GitHub puts it online after each push to `master`.

```bash
mdbook build book/en && mdbook build book/ko
```

## Development

The tests need a GPU:

```bash
cargo test --all-features
```

`cargo test --test portable` needs no GPU. It compiles the library's kernels for other types
of GPU, and runs them on the CPU to find missing synchronization.

GitHub runs that one for every push, and checks formatting, compiler warnings and the
documentation. It has no GPU, so **run the other tests yourself**.

`cargo test --all-features` also runs the code in this file. Tests with published models are skipped if those are
not in `models/`.

The bindings in `crates/rocm-sys/src/bindings` are generated. For another version of ROCm,
generate them again and rerun the tests:

```bash
cargo run -p rocm-bindgen
```

## License

Licensed under either of the [Apache License 2.0](LICENSE-APACHE) or the
[MIT license](LICENSE-MIT), as you prefer.

The bindings in `crates/rocm-sys` are generated from ROCm's headers, see
[their licenses](crates/rocm-sys/THIRD-PARTY.md). Some of the
[test data](tests/data/README.md) comes from published models.

Unless you explicitly state otherwise, any contribution intentionally submitted for
inclusion in the work by you, as defined in the Apache-2.0 license, shall be dual licensed
as above, without any additional terms or conditions.
