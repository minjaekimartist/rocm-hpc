# How a GPU computes

A processor (CPU) has a few cores that are each very quick. A GPU has thousands of simple ones. It
does not finish one task sooner, but it does a huge number of them at the same time.

That works for problems that consist of **many equal and independent parts**: every cell of a
simulation, every pixel, every element of a matrix. This is called *data parallelism*, and it is
the one idea that all of GPU computing rests on.

## Threads, blocks and grids

The function that runs on the GPU is called a *kernel*. You launch it with a number of *threads*,
and each runs the same code on its own piece of data. If an array has a million elements, you use a
million threads. That would be absurd on a CPU, but it is normal here.

Threads come in groups:

- A **block** is a group of up to 1024 threads that run close together, and can exchange data
  quickly. We always use 256 in this book.
- The **grid** is all blocks of one launch. They run in any order, so one must not wait for
  another.

```text
grid:    [ block 0       ] [ block 1         ] [ block 2         ] ...
threads: 0 1 2 ... 254 255 256 257 ... 510 511 512 513 ...
```

Inside a block, the hardware runs 64 threads in lockstep, or 32 on most Radeon cards. If some of
them take one side of an `if` and some the other, the group goes through both. Short conditions do
no harm, but avoid long branches that only a few threads need.

## Memory is often the limit

To calculate, the GPU first has to load the numbers. For simple operations, that takes longer than
the calculation itself. A classic test for it is the *triad*, `a = b + s * c`, for long arrays:

```rust
{{#include ../../src/bin/triad.rs:measure}}
```

The complete program is `triad`. On our MI100, it prints:

```text
queuing took 27.913µs, one triad 1.612162ms
999 GB/s
```

The card can calculate about 11 trillion times a second in `f64`. The triad needs two
calculations per element, but moves 24 bytes for them. So the memory allows only about 0.08
trillion calculations a second, less than one hundredth of what the card could do.

From this follow two rules that explain most of the speeds in this book:

- **Simple operations on long arrays are limited by memory.** Doing two of them in one kernel is
  much better than two kernels, because the data is loaded only once.
- **Products of large matrices are limited by calculation**, because each number that was loaded is
  used many times. That is why GPUs, and neural networks on them, love matrix products.

## Launching is not waiting

Look at the first line of the output. Queuing 20 triads took 28 *micro*seconds, although computing
them took 32 *milli*seconds. The GPU works on its own, while your program goes on. The
[chapter on streams](streams.md) shows how to use that.

It also means that you cannot measure a kernel with a clock around the launch. That is what the two
events are for: they mark points in the stream, and the time between them is what the GPU needed.

## When a GPU does not help

- **Small problems.** A launch and reading a result take some ten microseconds. A CPU has added up
  thousands of numbers by then.
- **Steps that depend on each other**, where each needs the result of the one before.
- **Data that travels all the time.** The connection to the GPU is some 40 times slower than the
  GPU's own memory. Copy the data once, do as much as possible there, and only read the result.

## Try it

- Run `triad` with `f32` instead of `f64`, in the kernel and in Rust. Do the GB/s change? Does the
  time?
- Make `n` smaller, step by step. From where on do the GB/s fall, and why?
