# rocsparse_spgemm reports success if the result has too many elements, and then writes out of bounds

**Reported to AMD** as ROCm/rocm-libraries#18426.

**Affected:** `rocsparse_spgemm` for CSR matrices with 32-bit row offsets, if the result has more than 2^31 - 1
elements, and `hipsparseSpGEMM` through it. Found with ROCm 7.1.0. The code is the same in 7.0.0, 7.2.4, the
`therock-7.13` and `therock-10.2` tags, and in `develop` on 2026-12-24 (e8ae9ecedf). We only ran 7.1.0.

**Effect:** the nnz stage returns `rocsparse_status_success` with a wrong number of elements, which can be negative,
or positive and much too small. In the second case, a caller allocates that much, and the compute stage writes outside
of it. The GPU reports a page fault, and HIP calls return `hipErrorIllegalAddress` from then on.

The documentation says that such products are "currently not supported", and to use 64-bit offsets instead. That
works. This report is about the missing error: the size of the result is not known before the nnz stage, so a caller can
not easily tell in advance, and the stage that finds out does not say so.

## How to reproduce

`spgemm_overflow.cpp` needs only HIP and rocSPARSE. It multiplies a full column by a full row with `n` elements each, so
the result has exactly n * n.

```bash
/opt/rocm/bin/hipcc -O2 -std=c++17 spgemm_overflow.cpp -o spgemm_overflow -lrocsparse
./spgemm_overflow 50000            # only counts, which is harmless
./spgemm_overflow 66000 compute    # causes a page fault on the GPU
./spgemm_overflow 66000 count 64   # with 64-bit row offsets
```

| n | Row offsets | Status of the nnz stage | Elements reported | Right |
|---|---|---|---|---|
| 46340 | 32 bits | success | 2147395600 | 2147395600 |
| 46341 | 32 bits | success | -2147479015 | 2147488281 |
| 50000 | 32 bits | success | -1794967296 | 2500000000 |
| 66000 | 32 bits | success | 61032704 | 4356000000 |
| 66000 | 64 bits | success | 4356000000 | 4356000000 |

The compute stage for n = 66000, with room for the 61032704 elements that were reported, in 3 of 3 runs:

```
compute stage, with room for 61032704 elements
  returns rocsparse_status_success, then the device reports: hipErrorIllegalAddress
```

`hipsparseSpGEMM_compute` behaves alike. For n = 50000 it asks for a buffer of 18446744052169944320 bytes, which is a
negative size. For n = 66000 it asks for 732392704 bytes, and faults with a buffer of that size.

## Cause

At the end of `csrgemm_nnz_calc` in `projects/rocsparse/library/src/extra/rocsparse_csrgemm_nnz_calc.cpp`,
`csr_row_ptr_C` has the number of elements of each row. An exclusive scan turns these into offsets, adding them up in
their own type `I`:

```cpp
RETURN_IF_ROCSPARSE_ERROR(rocsparse::primitives::exclusive_scan(handle,
                                                                csr_row_ptr_C,
                                                                csr_row_ptr_C,
                                                                static_cast<I>(descr_C->base),
                                                                m + 1,
                                                                rocprim_size,
                                                                rocprim_buffer));
```

For `I = int32_t`, the sum wraps around. The last offset then becomes `nnz_C`, and nothing checks either of them.

## Possible fix

Add up the row counts in 64 bits before the scan, and return an error if the sum plus the index base does not fit into
`I`. `rocsparse::primitives::find_sum` can do that, but is only instantiated for equal types so far, so it needs
`INSTANTIATE(int32_t, int64_t)`, and `csrgemm_buffer_size` has to allow for its buffer.

We ran the same `rocprim::reduce` on its own, with `int32_t` input and `rocprim::plus<int64_t>`. It gave the right sum
for all sizes above, and was above `INT32_MAX` from n = 46341 on. We did not build rocSPARSE with this change.

None of the status codes fits exactly. `rocsparse_status_type_mismatch` or `rocsparse_status_invalid_size` may come
closest, with a message that suggests 64-bit offsets.

## System

- AMD Instinct MI100 (gfx908:sramecc+:xnack-)
- ROCm 7.1.0, with rocSPARSE 4.1.0, hipSPARSE 4.1.0 and HIP 7.1.25424
- Ubuntu 24.04, Linux 6.8.0-142, amdgpu 6.16.6

## Until it is fixed

Use 64-bit row offsets. Or check the offsets after the nnz stage, and do not go on if one of them is negative: a row
has at most 2^31 - 1 elements, so the first sum that is too large always becomes negative. Looking only at the number
of elements is not enough. With hipSPARSE, `hipsparseSpGEMM_compute` faults before the offsets can be checked, so the
size has to be limited before it, for example by the sum over all rows of A of the lengths of the rows of B they use.
