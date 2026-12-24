# rocm-hpc-sys

Bindings to the C functions of 17 ROCm libraries for AMD GPUs, among them HIP, rocBLAS,
rocSOLVER, hipFFT, hipSPARSE, MIOpen and RCCL. In code, the crate is called `rocm_sys`.

They are generated from the headers of ROCm 7.1, and checked in, so building does not need
Clang. Each feature adds a module and links one library. By default, that is only `hip`.
`full` has all except `amdsmi`, which conflicts with `rccl`.

ROCm has to be in `/opt/rocm`, or where `ROCM_PATH` says.

For safe functions, use [`rocm-hpc`](https://crates.io/crates/rocm-hpc), which builds on this.

Licensed under the Apache License 2.0 or the MIT license, as you prefer. `THIRD-PARTY.md` has the
licenses of ROCm's libraries.
