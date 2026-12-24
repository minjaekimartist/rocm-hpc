# Linear systems and vibrations

The module `hpc::solver` answers three questions about matrices. It needs the feature `rocsolver`.

## Which x gives this result?

Circuits, bridges and economic models lead to systems of equations, `a * x = b`: we know the matrix
`a` and the result `b`, and look for `x`. Here is one with 2000 unknowns:

```rust
{{#include ../../src/bin/linear.rs:lu}}
```

`Lu::new` does the hard work. It splits the matrix into two triangular ones, for which solving is
easy. You can then call `solve` for many different `b`, and each takes much less time.

**The functions of this module overwrite what you give them**, to save memory. If you still need
the matrix, copy it first, as here.

If the matrix is symmetric and has only positive eigenvalues, `Cholesky` takes less time. For
thousands of small systems, use `LuBatch`.

### Check the answer

Put `x` back into the equation. What remains of `b - a * x` should be tiny:

```rust
{{#include ../../src/bin/linear.rs:check}}
```

```text
error 8.6e-16, condition 341
```

An error around `1e-16` is as good as `f64` gets. The *condition number* says how much the matrix
magnifies small errors in `b`. At 341 you lose up to 3 of about 16 digits, which is harmless. At
`1e16`, nothing in the solution can be trusted, however small the remaining error is.

## Which curve fits best?

With more equations than unknowns, there is usually no exact solution. We then look for the `x`
that comes closest. This is how a curve is fitted to measurements:

```rust
{{#include ../../src/bin/linear.rs:fit}}
```

```text
[3.000, 2.000, -0.500]
```

The noise is gone, and the numbers behind the measurements are back. If your columns could depend on
each other, use `Svd`, which also handles that.

Both parts are in the program `linear`.

## How does it swing?

A string, a bridge or a molecule can vibrate in certain ways, each with its own frequency.
Mathematically, those are the *eigenvectors* of a matrix, and the frequencies follow from its
*eigenvalues*.

Take 500 equal weights in a row, joined by springs. Each is pulled by its two neighbors:

```rust
{{#include ../../src/bin/vibration.rs:matrix}}
```

`eigenvectors` returns the eigenvalues, from small to large, and replaces the matrix by the vectors,
one in each column:

```rust
{{#include ../../src/bin/vibration.rs:result}}
```

```text
frequency 0.006270634, exactly 0.006270634
frequency 0.012541206, exactly 0.012541206
frequency 0.018811655, exactly 0.018811655
```

The frequencies are nearly 1 to 2 to 3, as for the string of a guitar. The program is `vibration`.

This works for symmetric matrices. For others, there is `general_eigenvectors`. If the matrix is very
large and mostly zeros, as this one is, see `lowest_eigenvectors` in `hpc::sparse`.

## Try it

- Make one of the 500 weights much heavier, by dividing its row and column by a number. What happens
  to the shapes?
- Fit a straight line instead of a curve to the measurements. How large is the error now?
