# Sparse matrices

In a simulation with a million cells, each cell affects every other one in the end, but directly only
its neighbors. The matrix of such a system has a million rows, with about 5 numbers in each. The
other 999,995 are zero. Stored completely, it would need 8,000 GB. Without the zeros, 60 MB are
enough.

Such matrices are called *sparse*, and are in the module `hpc::sparse`, with the feature
`hipsparse`.

## A heated plate

A plate is heated evenly everywhere, and kept at 0 degrees at the edge. We want the temperature at
the end, without simulating how it gets there. In that final state, each cell loses as much heat to
its neighbors as it receives, which is one equation for each cell:

```rust
{{#include ../../src/bin/poisson.rs:matrix}}
```

Each entry is a row, a column and a value. The order does not matter.

## Solving step by step

For a system of this size, `Lu` would need far too much memory. Instead, we start with a guess and
improve it step by step, until the error is small enough:

```rust
{{#include ../../src/bin/poisson.rs:solve}}
```

`x` is the first guess, and then the solution. `1e-8` is the error that we accept, relative to `b`,
and `10_000` the most steps it may take. **Always check `converged`.** If it is false, `x` is not a
solution.

The program is `poisson`:

```text
   62500 cells:   459 steps in 30ms, with multigrid  18 in 6ms
  250000 cells:   919 steps in 81ms, with multigrid  21 in 8ms
 1000000 cells:  1853 steps in 431ms, with multigrid  22 in 20ms
```

## Why multigrid helps so much

In each step, a cell only learns from its neighbors. News from the edge of the plate needs as many
steps to reach the middle as there are cells between them. That is why the number of steps doubles
when the plate has twice as many cells in each direction.

*Multigrid* also solves the problem on coarser and coarser grids, where the way is short. The number
of steps then hardly grows. `a.multigrid()` builds these grids from the matrix alone. That takes some
time, but only once for each matrix.

## Which solver?

| Your matrix | Solver |
|---|---|
| Symmetric, with positive eigenvalues: heat, diffusion, elasticity | `conjugate_gradient` |
| Any other square one, such as flowing water | `bicgstab`, and `gmres` if that fails |
| Up to about 10,000 rows, and nothing else works | `to_dense`, and then `solver::Lu` |

If it takes too many steps, help it with one of these:

| | Good for | Not for |
|---|---|---|
| `multigrid` | Heat, diffusion, pressure, electric fields | Diagonals with both signs |
| `incomplete_lu` | Strong flow | More than about 30 elements in each row |

For a single easy system, neither may pay off, because of the time to set them up. Measure it.

## When the values change

In many simulations, the values of the matrix change in every time step, but not where they are.
`set_values` then replaces them without building the matrix again, and `refresh` brings multigrid
up to date, which is much faster than a new `multigrid`.

You can also load matrices from files, with `read_matrix_market`. Thousands of real ones are in the
[SuiteSparse collection](https://sparse.tamu.edu).

## Try it

- Use the last solution as the first guess for a slightly different `b`. How many steps does that
  save?
- Solve the same system with `bicgstab`. It is made for harder problems. What does that cost here?
