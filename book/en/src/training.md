# Training a small network

A neural network is a function with many adjustable numbers, the *weights*. Training means to change
them a little, again and again, until the function gives the right answers. We do that by hand here,
to see what really happens.

## The task

Three spiral arms are wound around each other. Given a point, the network has to say which arm it
belongs to:

```rust
{{#include ../../src/bin/train.rs:data}}
```

No straight line can separate the arms, so this needs more than simple statistics.

## The network

```text
point (3) -> matrix w1 -> 128 sums -> ReLU -> matrix w2 -> 3 scores
```

*ReLU* replaces negative numbers by 0. Without such a bend between the matrices, two matrices could
do no more than a single one.

```rust
{{#include ../../src/bin/train.rs:setup}}
```

A `Param` holds weights, and what the optimizer remembers about them. They start at random, because
equal ones would all learn the same. `Init::he` is the usual size in front of ReLU, and
`Init::xavier` elsewhere.

## Forward

```rust
{{#include ../../src/bin/train.rs:forward}}
```

One detail deserves attention. `blas` stores matrices column by column, and `nn` stores tensors row
by row. So the same memory is a matrix with 128 rows and `n` columns for one, and a tensor with `n`
rows and 128 columns for the other. **Swap the two sizes, and no data has to move.**

`cross_entropy` compares the scores with the right answers. The *loss* is a single number that says
how wrong the network is.

## Backward

Now we need to know for each weight: does the loss grow or shrink if it gets larger? These numbers
are the *gradient*. We compute them from the end to the start. Each step undoes one of the forward
pass:

```rust
{{#include ../../src/bin/train.rs:backward}}
```

Then `adam` changes each weight a little in the direction that reduces the loss. All this repeats 1000
times:

```text
step    0: loss 1.7793
step  250: loss 0.0676
step  500: loss 0.0330
step  750: loss 0.0226
step 1000: loss 0.0175
99.9 % right
```

The program is `train`. It needs the features `rocblas` and `miopen`.

> The program tests the network with the points it was trained on. That is fine to show that it learns,
> but says nothing about new points. In real projects, keep some data apart for the test.

## Larger networks

The module `hpc::nn` also has convolutions, pooling, normalization, dropout, embeddings and attention.
Each has a function for the forward pass, and one ending in `_backward`. `Checkpoint` saves training
to a file.

**Nothing is computed automatically.** You write the backward pass yourself, in contrast to PyTorch.
That is more work, but you see and control everything. To find mistakes in it, change one weight by a
tiny amount, and compare how the loss changes with the gradient.

## Try it

- Make new points with another wobble, and count how many the trained network gets right.
- Remove the ReLU. How good can the network get now?
