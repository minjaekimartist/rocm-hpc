# Introduction

[한국어로 읽기](../ko/index.html)

A modern GPU can do trillions of calculations in a second. This book shows how to use an AMD
GPU for simulations, linear algebra and machine learning, from Rust, with the
[`rocm-hpc`](https://crates.io/crates/rocm-hpc) crate.

It is for people who know some Rust. You do not need to know anything about GPUs. Where a
chapter uses mathematics, it says in plain words what the result means.

## What you need

- Linux with [ROCm](https://rocm.docs.amd.com) 7.1, which is AMD's software for computing on GPUs
- An AMD GPU that ROCm supports
- Rust 1.88 or newer

> The library, and all programs in this book, have only been run on an Instinct MI100. All times
> and speeds in the book come from that card. Others should give the same results at different
> speeds. If yours does not, please
> [open an issue](https://github.com/minjaekimartist/rocm-hpc/issues).

## How to read it

Read the four chapters on the basics in order. After that, each chapter stands mostly on its
own, so go where your interest is.

Every program in the book is complete, and is in the repository. Get it with

```bash
git clone https://github.com/minjaekimartist/rocm-hpc
cd rocm-hpc
```

and run any of them by its name, which the chapters give:

```bash
cargo run --release -p rocm-hpc-book --bin first
```

This book explains ideas, and does not list every function. For that, see the
[reference documentation](https://docs.rs/rocm-hpc).
