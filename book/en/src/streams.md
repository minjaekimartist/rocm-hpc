# Memory and streams

## A queue of work

Most calls put work into the stream and return at once. The work runs **in the order in which you
queued it**, so a kernel can use the result of the one before without any waiting on your side.

Your program only waits where it has to:

| Waits for the GPU | Returns at once |
|---|---|
| `read`, `write`, `from_slice` | `launch`, `copy` |
| `synchronize` | `upload`, `download` |
| Dropping a `Buffer` | Most functions of `blas`, `fft`, `sparse` and `nn` |

Dropping a buffer waits because the GPU may still be using it. For the same reason it is always
safe. In a loop, though, you should not create and drop buffers. Create them before it, or use a
`Pool`:

```rust
let pool = Pool::new(&stream);
for _ in 0..100 {
    let mut scratch = pool.zeroed::<f32>(1000)?; // allocates only once
    // ...
}
```

A pool keeps the memory of dropped buffers and hands it out again, without waiting.

## Doing two things at once

A stream does one thing after another. A second one can work *at the same time*. The most
useful case is loading data while the GPU computes:

```text
one stream    | load 1 | compute 1 | load 2 | compute 2 | load 3 | compute 3 |

two streams   | load 1 | load 2    | load 3    |
                       | compute 1 | compute 2 | compute 3 |
```

The program `overlap` does both. This is the simple way:

```rust
{{#include ../../src/bin/overlap.rs:simple}}
```

And this is the one with two streams:

```rust
{{#include ../../src/bin/overlap.rs:overlap}}
```

It takes 297 ms instead of 443. There are three new things in it:

- **`HostBuffer`** is memory of your computer that the GPU can access directly (*pinned* memory).
  Copies from it run in the background. Creating it is slow, so use it again and again.
- **`upload`** takes the `HostBuffer` away and returns a `Transfer`, so that you cannot change the
  data while it is being copied. `wait` gives it back.
- **`wait_for`** makes one stream wait for an event of another. Your program does not wait.

> **Streams know nothing of each other.** If you forget a `wait_for`, there is no error. The kernel
> computes with data that has not arrived yet, sometimes. In the example there are two: the
> kernel waits for the data, and the next upload waits until the kernel has finished reading.

If you do not need the speed, use one stream. Most programs in this book do.

## Try it

- Make the kernel of `overlap` do more or less work. When do two streams gain the most, and when
  nothing?
- Measure how long it takes to create a `HostBuffer` for 64 MB.
