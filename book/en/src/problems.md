# When something goes wrong

## It does not build

**"ROCm not found"**: the library looks in `/opt/rocm`. If ROCm is elsewhere, set `ROCM_PATH`.

**"bindings are for ROCm 7.1, found ..."**: this is a warning. The library may work with that version,
but we have not tested it.

**The linker does not find a library, such as `-lMIOpen`**: that part of ROCm is not installed. Install
it, or remove the feature.

## It finds no GPU

Run `rocminfo`. If it does not show your GPU either, the problem is in the installation of ROCm. Often,
your user is not in the groups `render` and `video`.

## The program is aborted

Nearly always, a kernel has left its memory. Look at the launches, which are marked `unsafe`:

- Does the kernel check `i < n`?
- Are all arguments there, in the right order and with the right type? `2.0` is an `f64`.
- Are the buffers as long as the kernel thinks?

## The results are wrong

**Different each time**: two threads write the same element, or a `wait_for` between two streams is
missing.

**Rows and columns are mixed up**: `blas`, `solver` and `to_dense` store matrices column by column, `nn`
row by row.

**NaN or infinity**: often a division by zero, or a time step that is too long. In `f16`, everything
above 65,504 is infinite.

**A little off**: an `f32` has only 7 digits. Compute it in `f64` to compare.

**The input has changed**: `solver` overwrites its matrices, and `RealFft::backward` its input.

## An iterative solver does not converge

1. Is the solver right for the matrix? `conjugate_gradient` needs a symmetric one with positive
   eigenvalues.
2. Try `multigrid` or `incomplete_lu`.
3. Try `gmres`.
4. If the system is small, use `to_dense` and `Lu`, and look at `condition`. If that is above about
   `1e14`, the problem lies in the system itself.

## Mistakes in ROCm

AMD's libraries have mistakes, too. We found some in ROCm 7.1, such as wrong results of a
Cholesky factorization while something else uses the GPU. The safe modules avoid the ones that we
know. If you call ROCm directly through `hpc::sys`, look at the
[list](https://github.com/minjaekimartist/rocm-hpc/tree/master/bugs) first.

## Asking for help

[Open an issue](https://github.com/minjaekimartist/rocm-hpc/issues) with the smallest program that
shows the problem, the complete error message, your GPU and the version of ROCm.
