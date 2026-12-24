# Glossary

| Term | Meaning |
|---|---|
| Batch | Many equal tasks in one call |
| Block | A group of threads that run close together. AMD also says *workgroup* |
| Buffer | A piece of memory on the GPU |
| Condition number | How much a matrix magnifies small errors |
| Converge | To get closer to the solution with every step |
| Eigenvector | A direction that a matrix only stretches. The factor is the eigenvalue |
| Event | A marker in a stream, for waiting and measuring |
| FLOPS | Calculations with decimal numbers per second. TFLOPS are trillions |
| Gradient | How the result changes when each input changes a little |
| Grid | All threads of one launch |
| HIP | AMD's language for kernels, and its functions to control a GPU |
| Kernel | A function that runs on the GPU |
| Multigrid | A method that solves a problem on coarser grids as well |
| Pinned memory | Memory of the computer that the GPU can access directly |
| Preconditioner | Something that helps a solver to need fewer steps, such as multigrid |
| ROCm | All of AMD's software for computing on GPUs |
| Sparse matrix | A matrix that is mostly zeros, which are not stored |
| Stencil | A rule by which each cell gets its new value from its neighbors |
| Stream | A queue of work for the GPU |
| Synchronize | To wait until earlier work is done |
| Tensor | An array with any number of dimensions |
| Thread | One of the many runs of a kernel in a launch |
