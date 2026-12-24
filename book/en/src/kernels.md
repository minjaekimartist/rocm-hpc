# Your own kernels

The library has kernels for most common tasks, but sooner or later you need your own. They are
written in HIP, AMD's version of C++ for GPUs, as text in your Rust program:

```rust
{{#include ../../src/bin/kernel.rs:source}}
```

This computes `y = a * x + y` for long arrays (program: `kernel`). The words to know:

- `extern "C" __global__ void` stands in front of each kernel, so that it can be found by its name.
- `float* y` is a buffer that the kernel writes, and `const float* x` one that it only reads.
- `blockIdx`, `blockDim` and `threadIdx` say which thread this is. The first line turns them into
  one number `i`, from 0 up. You will write this line often.
- `if (i < n)` is important. The number of threads is always a multiple of the block size, so some
  threads at the end have nothing to do.

## Compile

```rust
{{#include ../../src/bin/kernel.rs:compile}}
```

This happens while your program runs, so the kernel fits the GPU that is there. If the code has a
mistake, you get an error with the message of the compiler.

It takes a moment, so do it once at the start and keep the `Kernel`. `Module::compile_cached` also
keeps the result on disk for the next start.

## Launch

```rust
{{#include ../../src/bin/kernel.rs:launch}}
```

`Grid::covering(n, 256)` is the number of blocks of 256 threads that is enough for `n` elements.

The arguments are a tuple, in the order of the kernel's parameters:

| In the kernel | In Rust |
|---|---|
| `float*` | `&mut Buffer<f32>` |
| `const float*` | `&Buffer<f32>` |
| `float`, `double` | `2.0f32`, `2.0f64` |
| `unsigned`, `int` | `n as u32`, `n as i32` |

## Why it is `unsafe`

Rust cannot look into the kernel. With `unsafe`, you promise what it cannot check:

- The arguments have the right number and types. A plain `2.0` is an `f64` in Rust, and wrong for a
  `float`.
- The kernel stays inside its buffers, and does not write to those passed with `&`.
- No other stream uses the buffers at the same time in a way that conflicts.

If a kernel leaves its memory, usually your whole program is aborted. Write the reason why a launch
is right as a comment next to it, as we do here. Launching kernels is nearly the only thing in the
library that needs `unsafe`.

## Two threads, one element

All threads run at the same time, and in any order. So **never let two threads write the same
element**, and do not read what another one writes in the same launch. This looks harmless, but is
wrong:

```cpp
sum[0] += x[i];   // thousands of threads change the same number
```

Many additions get lost, and the result differs each time. For sums, use `Blas::dot`, or an atomic
operation such as `atomicAdd(&sum[0], x[i])`, which is right but slow if all threads do it.

## Try it

- Write a kernel that computes `y = sqrt(x)`.
- Remove `if (i < n)`, and choose an `n` that is not a multiple of 256. What could happen? Why does
  it perhaps seem to work?
