# rocsolver_getrf reports matrices as singular that are not

**Reported to AMD** as ROCm/rocm-libraries#18421.

**Affected:** `rocsolver_<t>getrf` and its batched versions, when they use `getf2_panel_kernel`. Found with
ROCm 7.1.0. The code is the same in 7.0.0, 7.2.4, the `therock-7.13` and `therock-10.2` tags, and in `develop`
on 2026-12-24 (e8ae9ecedf). We only ran 7.1.0.

**Effect:** the kernel does not always pick the largest pivot. For matrices with many zeros, it can pick a
zero and report the matrix as singular (`info > 0`). For others, elements of L are larger than 1, so results
can be less accurate. It is repeatable, and needs no other work on the GPU.

## How to reproduce

`getrf_pivots.cpp` needs only HIP, rocBLAS and rocSOLVER. It factors permutation matrices, which are never
singular.

```bash
/opt/rocm/bin/hipcc -O2 -std=c++17 getrf_pivots.cpp -o getrf_pivots -lrocsolver -lrocblas
./getrf_pivots
```

Matrices reported as singular, of 100:

| n | `rocsolver_dgetrf` | `rocsolver_dgetrf_64` |
|---|---|---|
| 16 | 0 | 0 |
| 32 | 14 | 0 |
| 50 | 11 | 0 |
| 64 | 22 | 0 |
| 100 | 49 | 0 |
| 200 | 83 | 0 |
| 400 | 88 | 0 |

The 64-bit version does not use this kernel. ROCm/rocm-libraries#15967 would change that, so it would then give
wrong pivots too.

## Cause

In `projects/rocsolver/library/src/specialized/roclapack_getf2_specialized_kernels.hpp`, each thread keeps the
size of its element in `val1`, and a copy in `sval[tx]` for the others. When rows are exchanged, thread `k + 1`
computes the new element of row `pivot_idx`:

```cpp
if(tx == k + 1)
{
    x[pivot_idx] = valtmp;
    val1 = aabs<S>(valtmp);
    sval[pivot_idx] = val1;
}
```

Thread `pivot_idx` skips its own update in this step, so its `val1` is still the size of the old pivot. The
next search compares with that:

```cpp
if((val1 < val2) || (val1 == val2 && idx1 > idx2))
```

The old value is often larger, so the thread ignores better candidates, and passes on its own small one.

## Fix

Read the value again before each search:

```diff
         // find pivot (maximum in column)
         __syncthreads();
+        if(ty == 0)
+            val1 = sval[tx];
         for(I i = bdx / 2; i > 0; i /= 2)
```

To test this, we compiled the kernel from the 7.1.0 source with and without it, for 300 matrices each:

| n | Permutations reported as singular | With the fix | Largest element of L, random matrices | With the fix |
|---|---|---|---|---|
| 32 | 65 | 0 | 1.473 | 1.000 |
| 64 | 65 | 0 | 1.366 | 1.000 |
| 128 | 77 | 0 | 1.344 | 1.000 |
| 256 | 88 | 0 | 1.370 | 1.000 |

## Also in this file: a missing barrier up to 7.2.4

In `getf2_small_kernel`, the thread with the pivot row overwrites `common` while threads of other wavefronts
may still be searching it. This was fixed later ("synchronize across waves before overwriting common"), and is
in `therock-7.13`, but not in 7.2.4. It matters for more than 64 rows. We never saw it go wrong by itself.
With threads after the first 64 delayed by a short loop, 1,000 of 1,000 results for 100 rows and 32 columns
changed, and none with the barrier. Could 7.2 get that fix too?

## System

- AMD Instinct MI100 (gfx908:sramecc+:xnack-)
- ROCm 7.1.0, with rocSOLVER 3.31.0, rocBLAS 5.1.0 and HIP 7.1.25424
- Ubuntu 24.04, Linux 6.8.0-142, amdgpu 6.16.6

## Until it is fixed

Use the functions with 64-bit sizes, such as `rocsolver_dgetrf_64`.
