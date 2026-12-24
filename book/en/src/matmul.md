# Matrix products

No operation fits a GPU better than the product of two large matrices. Many problems are therefore
rewritten until they consist mostly of such products. Neural networks are the best-known example.

The module `hpc::blas` has them. It needs the feature `rocblas`.

## How matrices are stored

```rust
{{#include ../../src/bin/matmul.rs:small}}
```

Matrices are stored **column by column**: `[1, 2, 3, 4]` is the matrix with the *columns* 1, 2 and
3, 4. If results look scrambled, first check this.

A `Buffer` only knows its length. `MatRef::new(&a, 2, 2)` looks at it as a matrix with 2 rows and 2
columns, to read it, and `MatMut` to write it. Neither copies anything.

`gemm` computes `c = alpha * a * b + beta * c`. With 1 and 0, as here, that is just the product.
`beta = 1` adds it to what `c` had before.

- `a.t()` uses the transpose, without moving any data.
- `with_layout` looks at a part of a larger matrix.
- `gemm_batched` computes many small products in one call, which is much faster than one at a time.

## How fast is it?

```rust
{{#include ../../src/bin/matmul.rs:speed}}
```

A product of two `n` by `n` matrices needs about `2n³` calculations: `n` multiplications and `n`
additions for each of the `n²` results. The program is `matmul`:

```text
25.732676ms, 42.7 TFLOPS
```

*TFLOPS* are trillions of calculations a second. The MI100 is so fast here because it has special
units for matrix products.

## Which type of number?

| Type | Digits | TFLOPS on the MI100 | For |
|---|---|---|---|
| `f64` | 16 | 9 | Simulations, unless you know that less is enough |
| `f32` | 7 | 43 | Most other things |
| `bf16` | 2 to 3 | 79 | Neural networks |
| `f16` | 3 to 4 | 158 | Neural networks, but only up to 65,504 |

The small types need less memory, too. All products also work with complex numbers of `f32` and
`f64`.

## Try it

- Multiply two matrices with 100 rows and columns, and compute the TFLOPS. Why are there so many
  fewer?
- `blas` also has operations for vectors: `axpy`, `dot`, `nrm2` and `gemv`. Compute the length of a
  vector with a million elements.
