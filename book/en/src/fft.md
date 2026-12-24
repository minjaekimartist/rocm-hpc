# Fourier transforms

Every signal is a sum of waves. The Fourier transform finds out which ones, and how strong each of
them is. It is used for sound, images, radio and for solving equations.

## Finding tones in noise

We mix two quiet tones into noise that is several times louder:

```rust
{{#include ../../src/bin/spectrum.rs:signal}}
```

You could not hear the tones, or see them in a plot. After the transform, they stand out clearly:

```rust
{{#include ../../src/bin/spectrum.rs:transform}}
```

```text
  440 Hz with strength 0.30
 1000 Hz with strength 0.20
 1620 Hz with strength 0.07
```

Both tones are there, with the right strength. The third entry is the loudest part of the noise. The
noise is spread over all frequencies, while each tone is concentrated in one.

The module is `hpc::fft`, with the feature `hipfft`, and the program is `spectrum`.

## Reading the result

- `RealFft` turns `n` real numbers into `n / 2 + 1` complex ones. Element `k` belongs to the wave
  that fits `k` times into the signal. Our signal lasts one second, so `k` is the frequency in Hz.
- The size (`norm`) of a complex number says how strong the wave is, and its angle where it starts.
- `Fft` is for signals that are complex themselves.
- `backward` turns a spectrum into the signal again. Unlike in some other libraries, the result has
  the right size, and you do not have to divide it by `n`.

## More than one

The first argument after the stream is the shape: `&[512, 512]` is for images, and three numbers are
for volumes. The last argument is how many signals to transform in one call. Many together are much
faster than one at a time.

Creating an `Fft` compiles kernels, and is slow. Create it once, and use it again and again. Lengths
that are products of small primes, such as powers of 2, are the fastest.

## Try it

- Remove everything above 1500 Hz from the spectrum, and use `backward`. `backward` can overwrite
  its input, so copy that first if you still need it.
- How quiet can the tones get before you no longer find them?
