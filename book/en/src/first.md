# Your first program

Create a project, and add the crate:

```bash
cargo new hello-gpu
cd hello-gpu
cargo add rocm-hpc
```

On crates.io it is called `rocm-hpc`, but in code it is `hpc`. If ROCm is not in `/opt/rocm`, set
the variable `ROCM_PATH` to its directory.

Put this into `src/main.rs`, and start it with `cargo run`:

```rust
{{#include ../../src/bin/first.rs:all}}
```

On our card, it prints:

```text
DeviceInfo { name: "AMD Instinct MI100", arch: "gfx908:sramecc+:xnack-", total_memory: 34342961152, integrated: false }
[1.0, 2.0, 3.0]
```

## What happens here

```rust
{{#include ../../src/bin/first.rs:device}}
```

A `Device` is a GPU. Many processors have a small one built in, and `first_discrete` skips those.

A `Stream` is a queue of work for the GPU. Nearly everything in this book goes through one.

```rust
{{#include ../../src/bin/first.rs:copy}}
```

A `Buffer` is memory on the GPU. **Your program cannot look into it directly**, because the GPU has
its own memory. So data takes three steps, and you will see them in every chapter:

1. `from_slice` copies it from your program to the GPU.
2. The GPU works with it. Here, it only copies it to another buffer.
3. `read` copies the result back.

Memory on the GPU is freed when its `Buffer` goes out of scope, like that of a `Vec`.

Every step can fail, for example if the GPU has too little memory. That is why there is a `?`
behind each, and why `main` returns `hpc::Result`.

## Features

The rest of the library is split into parts that you turn on when you need them:

```bash
cargo add rocm-hpc --features rocsolver,hipfft
```

| Feature | Module | For |
|---|---|---|
| `rocblas` | `hpc::blas` | Products of matrices and vectors |
| `rocsolver` | `hpc::solver` | Linear systems and eigenvalues, includes `rocblas` |
| `hipsparse` | `hpc::sparse` | Matrices that are mostly zeros |
| `hipfft` | `hpc::fft` | Fourier transforms |
| `hiprand` | `hpc::random` | Random numbers |
| `miopen` | `hpc::nn` | Neural networks |

## Try it

- Print all GPUs of your computer with `Device::all()`.
- Create a buffer that is larger than the memory of your GPU, and look at the error.
