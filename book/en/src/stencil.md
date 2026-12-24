# Heat in a plate

Now we simulate something. The left edge of a cold metal plate is kept at 100 degrees, and the other
edges at 0. How does the heat spread?

## From physics to a rule

We divide the plate into small cells, and time into small steps. Heat flows from warm to cold, so in
each step a cell gets closer to the average of its four neighbors:

```text
new = old + c * (left + right + above + below - 4 * old)
```

The number `c` says how well the material conducts heat, and how long a step is. A rule like this,
where each cell needs its neighbors, is called a *stencil*. Weather, sound and flowing water are
simulated in the same way, with other rules.

```rust
{{#include ../../src/bin/stencil.rs:source}}
```

Each cell has its own thread. The plate is stored row by row, so the cell above is `n` elements
earlier.

## Two buffers

A cell must see the *old* values of its neighbors, but all threads run at the same time, and in any
order. So one buffer is only read, and the new values go into another. After each step, they swap
their roles:

```rust
{{#include ../../src/bin/stencil.rs:steps}}
```

`swap` only exchanges the two names, and copies nothing on the GPU. The loop queues 10,000 steps,
and never waits.

The program is `stencil`. It prints the middle row of the plate at the end:

```text
  0: 100.00 degrees
  8:  75.04 degrees
 16:  53.43 degrees
 32:  24.34 degrees
 48:   9.00 degrees
 63:   0.00 degrees
```

Is that right? There is a nice way to check it. If all four edges were hot, the whole plate would
get 100 degrees. By symmetry, each edge contributes the same to the middle, so one hot edge gives
25. Our plate has no cell exactly in the middle. The two next to it have 25 degrees on average.

**Always look for such a check.** A simulation with a mistake also produces nice pictures.

## The limits of small steps

With `c` above 0.25, the temperatures start to swing, and then explode. A step must not be so long
that heat would jump over cells.

That becomes a problem with finer grids. With twice as many cells in each direction, there are 4
times as many cells, and you also need 4 times as many steps. That is 16 times the work.

The way out is to compute a long step as a *system of equations*, in which all cells affect each
other at once. The [chapter on sparse matrices](sparse.md) solves such systems. The example
[`heat`](https://github.com/minjaekimartist/rocm-hpc/blob/master/examples/heat.rs) in the repository
does a whole simulation like that, with a million cells:

```bash
cargo run --release --features hipsparse --example heat
```

## Try it

- Set `c` to 0.26. After how many steps do you see that something is wrong?
- Put a cold spot into the plate: cells in the middle that always stay at 0.
