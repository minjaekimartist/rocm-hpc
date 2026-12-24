# Random numbers

Some questions are hard to calculate, but easy to try out. You throw the dice very often, and count.
This is called the *Monte Carlo method*. It is used for finance, radiation and particle physics,
and suits a GPU perfectly, because each attempt is independent.

## Measuring π by throwing darts

Throw darts at a square, at random. A quarter of a circle in it covers π/4 of the area. So the part
of the darts that hit it, times 4, is about π.

```rust
{{#include ../../src/bin/pi.rs:source}}
```

```rust
{{#include ../../src/bin/pi.rs:count}}
```

```text
  50 million points: 3.141444 ± 0.000232
 250 million points: 3.141525 ± 0.000104
1000 million points: 3.141536 ± 0.000052
```

The number after `±` is the typical error. π is 3.141593, so the first two results are within it,
and the last is just outside. That is normal: about one in three is.

**For one more digit, you need 100 times as many attempts.** That holds for every Monte Carlo
calculation, and is why they need so much computing power. There are better ways to compute π. The
method pays off where there is no formula, or with very many unknowns.

The module is `hpc::random`, with the feature `hiprand`. The program is `pi`, and also needs
`rocblas` to add up the hits.

## Random, but repeatable

`Random::new(&stream, 42)` starts with the *seed* 42. The same seed always gives the same numbers,
so you can repeat an experiment exactly. For two independent series, use two different seeds, or
one `Random` twice, as here for `x` and `y`.

| Function | Gives |
|---|---|
| `uniform` | Numbers between 0 and 1. They can be 1, but never 0 |
| `normal` | The bell curve, for noise and measuring errors |
| `poisson` | How often something rare happens |
| `integers` | Any `u32` |

They are not for passwords or keys, because they can be predicted.

## Try it

- Estimate the volume of a ball, with a third buffer `z`.
- Why does the kernel write `double`, and not `float`? Hint: `dot` adds up 50 million ones, and the
  [chapter on matrix products](matmul.md) says how many digits a `float` has.
