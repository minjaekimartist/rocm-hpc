# Making it fast

Your program gives the right results, but takes too long. Go through this list from top to bottom,
because the first points usually gain the most.

## 1. Measure first

Use `--release`. Without it, the Rust part can be many times slower.

Then find out *where* the time goes. Measure on the GPU with events, as in the
[chapter on GPUs](gpu.md):

```rust
let start = stream.record()?;
// ... what you want to measure ...
let end = stream.record()?;
end.synchronize()?;
println!("{:?}", end.duration_since(&start)?);
```

Do it several times, and ignore the first. The first call often compiles or loads kernels.

## 2. Wait less

If the GPU is idle in between, the CPU keeps it waiting. The usual reasons:

- A `read` in every step, only to print something. Do it every hundredth time.
- Buffers that are created and dropped in the loop. Create them before it, or use a `Pool`.
- `dot` and `nrm2` in the loop, which wait for their result.

## 3. Copy less

Keep the data on the GPU. If it has to come from outside all the time, load it
[while the GPU computes](streams.md).

## 4. Do more at once

- Many small matrix products, systems or transforms belong into one batched call. For systems with 32
  unknowns, `LuBatch` solves 10,000 in about a millisecond. One at a time takes seconds.
- Two simple kernels that go through the same data are better as one.

## 5. Choose the right method

A better method beats any fine-tuning. In the [chapter on sparse matrices](sparse.md), multigrid is
20 times as fast as the plain solver on the same card, once it is set up.

## 6. Use smaller numbers

`f32` instead of `f64` halves the memory traffic, and makes matrix products more than 4 times as fast.
Check that the results are still good enough. For neural networks, try `bf16`.

## 7. Fine-tune

- `Blas::tune` tries all kernels that rocBLAS has for a product. For some sizes, another one is
  several times as fast. It takes seconds, so save the result with `save_tuning`.
- `Module::compile_cached` keeps your compiled kernels on disk, so that the program starts faster.
- Watch the temperature with `rocm-smi`. A hot card slows itself down. In our tests, that cost up to
  half of the speed.

## How fast could it be?

Compare with what the card can do at best. For simple operations, count the bytes that they read and
write, and divide by the GB/s that `triad` measured. For matrix products, use the TFLOPS of `matmul`.
If you are close to that, stop. If you are at a tenth of it, keep looking.
