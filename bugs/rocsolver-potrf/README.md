# rocsolver_potrf gives wrong factors when several streams use the GPU

**Affected:** `rocsolver_<t>potrf` and its batched versions, for matrices of more than 65 rows. Found with
ROCm 7.1.0. The code is the same in all releases from 7.0.0 to 7.2.4, and in the `therock` tags up to 7.12.
From 7.13 on, the function has been replaced by one without this problem.

**Already known to AMD:** ROCm/TheRock#9292 describes the same problem. We added these results there. ROCm/rocm-libraries#17754 would fix it in 7.2.

**Effect:** wrong factors, usually with `info = 0`, so nothing shows that they are wrong.

## Cause

A barrier is missing in `potf2_simple`, in
`projects/rocsolver/library/src/specialized/roclapack_potf2_specialized_kernels.hpp`. All threads read the
diagonal element, and thread 0 then replaces it by its square root:

```cpp
auto const akk = std::real(A[kk]);     // every thread reads
...
auto const lkk = std::sqrt(akk);
if(tid == 0)
{
    A[kk] = lkk;                       // thread 0 writes, without a barrier in between
}
__syncthreads();
```

A wavefront that arrives late reads the square root and takes the root again. It then divides its part of
the column by the wrong number. Only wavefronts after the first can be late, and these have the elements
from 65 rows below the diagonal on. This matches the wrong results: the first wrong element is always at
row = column + 65, and it is the input divided by `sqrt(sqrt(akk))`.

It hardly ever happens when nothing else uses the GPU, because all wavefronts then start together.

The branch for upper triangles has the same problem.

## Fix

One more barrier before the write, in both branches:

```diff
+            __syncthreads();
             auto const lkk = std::sqrt(akk);
             if(tid == 0)
             {
                 A[kk] = lkk;
             }
```

To test this, we compiled the function from the 7.1.0 source into a small kernel for lower triangles, and
delayed all wavefronts but the first by a short loop before the read:

| n | As in 7.1.0 | With the barrier |
|---|---|---|
| 64 | 0 of 2,008 wrong | 0 of 2,037 wrong |
| 100 | 1,306 of 1,306 wrong | 0 of 1,301 wrong |
| 127 | 1,027 of 1,027 wrong | 0 of 1,020 wrong |

Could this be fixed in 7.2 too, or listed as a known issue there?

## How to reproduce

`potrf_race.cpp` needs only HIP, rocBLAS and rocSOLVER. Each thread has its own stream, handle and memory,
and factors one matrix again and again. The program checks the results on the CPU.

```bash
/opt/rocm/bin/hipcc -O2 -std=c++17 potrf_race.cpp -o potrf_race -lrocsolver -lrocblas -pthread
./potrf_race
```

Results on our system, for 10 seconds each:

| Command | Wrong | With `info = 0` |
|---|---|---|
| `./potrf_race 4 600` (4 threads, n = 600) | 520 of 8,673 calls | all 520 |
| `./potrf_race 4 200 10 50` (4 threads, n = 200, batches of 50) | 407 of 4,054 calls | all 407 |
| `./potrf_race 1 600` (1 thread) | 0 of 2,922 calls | |
| `GPU_MAX_HW_QUEUES=1 ./potrf_race 4 600` | 0 of 3,394 calls | |

Another process on the same GPU has the same effect as another thread.

## System

- AMD Instinct MI100 (gfx908:sramecc+:xnack-)
- ROCm 7.1.0, with rocSOLVER 3.31.0, rocBLAS 5.1.0 and HIP 7.1.25424
- Ubuntu 24.04, Linux 6.8.0-142, amdgpu 6.16.6

## Until it is fixed

Use `potrf` only for blocks of up to 64 rows, and combine them with `trsm` and `syrk`.
