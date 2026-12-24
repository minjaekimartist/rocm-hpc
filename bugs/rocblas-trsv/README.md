# rocblas_trsv gives infinite or wrong results for matrices with small or large elements

**Reported to AMD** as ROCm/rocm-libraries#18422.

**Affected:** `rocblas_<t>trsv`, and `rocblas_<t>trsm` with the triangle on the left and one column, from n = 321
on. Found with ROCm 7.1.0. The same lines are in 7.0.0, 7.2.4, the `therock-7.13` and `therock-10.2` tags, and in
`develop` on 2026-12-24 (e8ae9ecedf). We only ran 7.1.0.

**Effect:** if elements of the diagonal are below about 1e-19 in `float` or 1e-154 in `double`, the result is
infinite. If they are above about 1e19 or 1e154, it is finite but wrong. The status is `rocblas_status_success`.
The solution itself can be of ordinary size, and smaller systems or `trsm` with two columns get it right.

## How to reproduce

`trsv_range.cpp` needs only HIP and rocBLAS. It solves `(s * A) * x = s * b` for a well conditioned `A`, where `s`
is a power of two, so `x` should not depend on it.

```bash
/opt/rocm/bin/hipcc -O2 -std=c++17 trsv_range.cpp -o trsv_range -lrocblas
./trsv_range
```

Largest relative error of `x` in `double`, not transposed. `trsm` with one column gives the same as `trsv`:

| | s = 1 | s = 2^-500 | s = 2^-540 | s = 2^500 | s = 2^540 |
|---|---|---|---|---|---|
| lower, n = 383 | 2.1e-15 | 2.1e-15 | 2.1e-15 | 2.1e-15 | 2.1e-15 |
| lower, n = 384 | 1.4e-15 | 1.4e-15 | inf | 1.4e-15 | 1.4e-02 |
| upper, n = 320 | 1.5e-15 | 1.5e-15 | 1.5e-15 | 1.5e-15 | 1.5e-15 |
| upper, n = 321 | 6.7e-16 | 6.7e-16 | inf | 6.7e-16 | 3.3e-02 |
| upper, n = 1000 | 3.1e-15 | 3.1e-15 | inf | 3.1e-15 | 1.7e-02 |
| upper, n = 1000, `trsm` with 2 columns | 3.1e-15 | 3.1e-15 | 3.1e-15 | 3.1e-15 | 3.1e-15 |

`float` does the same between 2^-60 and 2^-70. For large numbers, the error there grows step by step: 3.1e-05 at
2^70 and 1.7e-02 at 2^90, for the upper triangle with n = 1000.

## Cause

In `projects/rocblas/library/src/blas2/rocblas_trsv_kernels.cpp` (`.hpp` in newer versions), the kernel inverts
the diagonal blocks after the first five (`INV_AFTER`). For blocks of 2x2, `rocblas_trsv_invert` does this, where
the diagonal already has the inverse elements:

```cpp
A[1] = A[1] * (A[0] * A[LDA + 1]);
```

`A[0] * A[LDA + 1]` is the product of two inverses. For elements of size `s`, it has size 1 / s², which overflows
or becomes 0 long before the result does, which has size 1 / s. In the second case, elements of the inverse are
lost, and the result is wrong without a sign of it. `rocblas_trsv_invert_upper` has the same for `A[LDA]`.

This matches the sizes: with blocks of 64, forward substitution first inverts a block at n = 384, because it does
not invert an incomplete last one. Backward substitution starts with that one, and inverts from n = 321 on.

## Fix

Multiply from left to right, so that sizes cancel out:

```diff
-            A[1] = A[1] * (A[0] * A[LDA + 1]);
+            A[1] = (A[1] * A[0]) * A[LDA + 1];
```

```diff
-            A[LDA] = A[LDA] * (A[0] * A[LDA + 1]);
+            A[LDA] = (A[LDA] * A[0]) * A[LDA + 1];
```

To test this, we compiled the inversion functions from the 7.1.0 source into a small kernel, with and without it.
Wrong inverses, of 200 blocks of 64x64, compared with the ones for s = 1:

| `double` | s = 2^-1000 | s = 2^-540 | s = 2^-500 | s = 2^500 | s = 2^540 | s = 2^1000 |
|---|---|---|---|---|---|---|
| As in 7.1.0 | 200 | 200 | 0 | 0 | 200 | 200 |
| With the fix | 0 | 0 | 0 | 0 | 0 | 0 |

This was the same for lower and upper triangles, transposed or not. In `float`, the fix also left none wrong, for
2^-110 to 2^110. We did not build all of rocBLAS with it. If elements next to the diagonal are much larger than
those on it, their products can still overflow.

## System

- AMD Instinct MI100 (gfx908:sramecc+:xnack-)
- ROCm 7.1.0, with rocBLAS 5.1.0 and HIP 7.1.25424
- Ubuntu 24.04, Linux 6.8.0-142, amdgpu 6.16.6

## Until it is fixed

Scale the matrix so that its diagonal is near 1, or solve with blocks of up to 320 rows (160 in double complex,
where blocks have 32 rows), and use `gemv` for the rest.
