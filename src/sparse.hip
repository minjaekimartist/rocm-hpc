// The vector part of the solvers in `sparse.rs`. The element type is REAL, or complex numbers
// of it with COMPLEX.
//
// The host queues many of them without looking at the results, so after the
// end, the rest must not change anything.
//
// Vectors are split into one part of `per_block` elements for each block. Sums are computed
// in double: per block into `sums`, which has three for each, and then by the `finish_`
// kernels, which are a single block. A complex sum takes two of the three.
//
// Products of vectors conjugate the first one.

#ifdef COMPLEX

template <typename R> struct Number {
    R re, im;
    Number() = default;
    __device__ Number(R re, R im) : re(re), im(im) {}
    template <typename Q> __device__ Number(Number<Q> x) : re(x.re), im(x.im) {}
};
typedef Number<REAL> T;
typedef Number<double> Wide;

#define OPERATOR template <typename R> __device__ Number<R> operator
OPERATOR+(Number<R> a, Number<R> b) { return {a.re + b.re, a.im + b.im}; }
OPERATOR-(Number<R> a, Number<R> b) { return {a.re - b.re, a.im - b.im}; }
OPERATOR*(Number<R> a, Number<R> b) { return {a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re}; }
OPERATOR*(R a, Number<R> b) { return {a * b.re, a * b.im}; }
OPERATOR/(Number<R> a, R b) { return {a.re / b, a.im / b}; }
// Without squares, which could overflow.
OPERATOR/(Number<R> a, Number<R> b) {
    if (fabs(b.re) >= fabs(b.im)) {
        R q = b.im / b.re, d = b.re + b.im * q;
        return {(a.re + a.im * q) / d, (a.im - a.re * q) / d};
    }
    R q = b.re / b.im, d = b.re * q + b.im;
    return {(a.re * q + a.im) / d, (a.im * q - a.re) / d};
}
template <typename R> __device__ void operator+=(Number<R>& a, Number<R> b) { a = a + b; }
template <typename R> __device__ void operator-=(Number<R>& a, Number<R> b) { a = a - b; }

__device__ Wide dot(T a, T b) {
    return {(double)a.re * b.re + (double)a.im * b.im, (double)a.re * b.im - (double)a.im * b.re};
}
__device__ double real_dot(T a, T b) { return (double)a.re * b.re + (double)a.im * b.im; }
__device__ double real(Wide a) { return a.re; }
__device__ Wide wide(double a) { return {a, 0}; }
__device__ bool is_zero(Wide a) { return a.re == 0 && a.im == 0; }
__device__ bool is_finite(Wide a) { return isfinite(a.re) && isfinite(a.im); }
__device__ T one_over(T a) { return T(Wide(1, 0) / Wide(a)); }
// The real or the imaginary part.
__device__ REAL& part_of(T& a, unsigned part) { return part == 0 ? a.re : a.im; }
__device__ REAL part_of(const T& a, unsigned part) { return part == 0 ? a.re : a.im; }

#else

typedef REAL T;
typedef double Wide;

__device__ Wide dot(T a, T b) { return (double)a * b; }
__device__ double real_dot(T a, T b) { return (double)a * b; }
__device__ double real(Wide a) { return a; }
__device__ Wide wide(double a) { return a; }
__device__ bool is_zero(Wide a) { return a == 0; }
__device__ bool is_finite(Wide a) { return isfinite(a); }
__device__ T one_over(T a) { return (T)1 / a; }
__device__ T& part_of(T& a, unsigned) { return a; }
__device__ T part_of(const T& a, unsigned) { return a; }

#endif

struct State {
    double pq;     // p * q, where q is the matrix times p
    double rr;     // r * r
    double enough; // stop when `rr` is at most this
    double end;    // 0 while running, or one of the reasons below
    double steps;
    Wide rz;       // r * z, where z is r times `scale`
    Wide alpha, beta;
    Wide omega; // only for BiCGSTAB
};
#define SMALL_ENOUGH 1
#define INDEFINITE 2
#define UNDERFLOW 3
#define BREAKDOWN 4

#define FOR_MY_ELEMENTS(i)                                                                    \
    for (unsigned i = blockIdx.x * per_block + threadIdx.x,                                   \
                  stop = min(n, (blockIdx.x + 1) * per_block);                                \
         i < stop; i += blockDim.x)

// The sum of `v` over all threads of a block, whose size is a power of two.
__device__ double block_sum(double* shared, double v) {
    unsigned t = threadIdx.x;
    shared[t] = v;
    __syncthreads();
    for (unsigned half = blockDim.x / 2; half > 0; half /= 2) {
        if (t < half) shared[t] += shared[t + half];
        __syncthreads();
    }
    v = shared[0];
    __syncthreads();
    return v;
}

__device__ void store_sum(double* sums, unsigned which, double v) {
    __shared__ double shared[256];
    v = block_sum(shared, v);
    if (threadIdx.x == 0) sums[3 * blockIdx.x + which] = v;
}

#ifdef COMPLEX
__device__ void store_sum(double* sums, unsigned which, Wide v) {
    store_sum(sums, which, v.re);
    store_sum(sums, which + 1, v.im);
}
#endif

__device__ double total(const double* sums, unsigned which, unsigned blocks) {
    __shared__ double shared[256];
    double v = 0;
    for (unsigned b = threadIdx.x; b < blocks; b += blockDim.x) v += sums[3 * b + which];
    return block_sum(shared, v);
}

// One that was stored as `Wide`.
__device__ Wide wide_total(const double* sums, unsigned which, unsigned blocks) {
#ifdef COMPLEX
    double re = total(sums, which, blocks);
    return {re, total(sums, which + 1, blocks)};
#else
    return total(sums, which, blocks);
#endif
}

extern "C" __global__ void squares(double* sums, const T* r, unsigned n, unsigned per_block) {
    double rr = 0;
    FOR_MY_ELEMENTS(i) rr += real_dot(r[i], r[i]);
    store_sum(sums, 0, rr);
}

extern "C" __global__ void finish_squares(State* s, const double* sums, unsigned blocks) {
    double rr = total(sums, 0, blocks);
    if (threadIdx.x == 0) s->rr = rr;
}

// Conjugate gradients, where all of these numbers are real. Each step runs `curvature`, `finish_curvature`, `advance`,
// `finish_advance` and `direction`.

// p = z
extern "C" __global__ void start(double* sums, T* p, const T* r, const T* scale, unsigned n, unsigned per_block) {
    double rz = 0;
    FOR_MY_ELEMENTS(i) {
        T z = r[i] * scale[i];
        p[i] = z;
        rz += real_dot(r[i], z);
    }
    store_sum(sums, 0, rz);
}

extern "C" __global__ void finish_start(State* s, const double* sums, unsigned blocks, double enough) {
    double rz = total(sums, 0, blocks);
    if (threadIdx.x != 0) return;
    s->rz = wide(rz);
    s->enough = enough;
    s->end = 0;
}

extern "C" __global__ void curvature(double* sums, const T* p, const T* q, unsigned n, unsigned per_block) {
    Wide pq = {};
    FOR_MY_ELEMENTS(i) pq += dot(p[i], q[i]);
    store_sum(sums, 0, pq);
}

extern "C" __global__ void finish_curvature(State* s, const double* sums, unsigned blocks) {
    double pq = total(sums, 0, blocks);
    if (threadIdx.x != 0 || s->end != 0) return;
    s->pq = pq;
    if (!(pq >= 0)) {
        s->end = INDEFINITE; // or NaN
    } else if (pq == 0 || is_zero(s->rz)) {
        s->end = UNDERFLOW;
    } else {
        s->alpha = s->rz / pq;
        s->steps += 1;
    }
}

// x += alpha * p, r -= alpha * q
extern "C" __global__ void advance(const State* s, double* sums, T* x, T* r, const T* p, const T* q, const T* scale,
                                   unsigned n, unsigned per_block) {
    if (s->end != 0) return;
    REAL alpha = real(s->alpha);
    double rr = 0, rz = 0;
    FOR_MY_ELEMENTS(i) {
        x[i] += alpha * p[i];
        T v = r[i] - alpha * q[i];
        r[i] = v;
        rr += real_dot(v, v);
        rz += real_dot(v, v * scale[i]);
    }
    store_sum(sums, 0, rr);
    store_sum(sums, 1, rz);
}

extern "C" __global__ void finish_advance(State* s, const double* sums, unsigned blocks) {
    double rr = total(sums, 0, blocks), rz = total(sums, 1, blocks);
    if (threadIdx.x != 0 || s->end != 0) return;
    s->rr = rr;
    s->beta = wide(rz / real(s->rz));
    s->rz = wide(rz);
    if (rr <= s->enough) s->end = SMALL_ENOUGH;
}

// p = z + beta * p
extern "C" __global__ void direction(const State* s, T* p, const T* r, const T* scale, unsigned n, unsigned per_block) {
    if (s->end != 0) return;
    REAL beta = real(s->beta);
    FOR_MY_ELEMENTS(i) p[i] = r[i] * scale[i] + beta * p[i];
}

// BiCGSTAB. Here `y` is p times `scale`, `v` is the matrix times y, `z` is r times `scale`,
// `t` is the matrix times z, and `rz` in the state is r0 * r. Each step runs `curvature`
// with r0 and v, `finish_alpha`, `half_step`, `stabilize`, `finish_stabilize`, `full_step`,
// `finish_full_step` and `turn`.

// r0 = r, p = r
extern "C" __global__ void bi_start(double* sums, T* r0, T* p, T* y, const T* r, const T* scale, unsigned n,
                                    unsigned per_block) {
    double rr = 0;
    FOR_MY_ELEMENTS(i) {
        T v = r[i];
        r0[i] = p[i] = v;
        y[i] = v * scale[i];
        rr += real_dot(v, v);
    }
    store_sum(sums, 0, rr);
}

extern "C" __global__ void finish_alpha(State* s, const double* sums, unsigned blocks) {
    Wide r0v = wide_total(sums, 0, blocks);
    if (threadIdx.x != 0 || s->end != 0) return;
    Wide alpha = s->rz / r0v;
    if (is_zero(r0v) || !is_finite(alpha)) {
        s->end = BREAKDOWN;
    } else {
        s->alpha = alpha;
    }
}

// r -= alpha * v
extern "C" __global__ void half_step(const State* s, T* r, T* z, const T* v, const T* scale, unsigned n,
                                     unsigned per_block) {
    if (s->end != 0) return;
    T alpha = s->alpha;
    FOR_MY_ELEMENTS(i) {
        T w = r[i] - alpha * v[i];
        r[i] = w;
        z[i] = w * scale[i];
    }
}

extern "C" __global__ void stabilize(double* sums, const T* r, const T* t, unsigned n, unsigned per_block) {
    Wide tr = {};
    double tt = 0;
    FOR_MY_ELEMENTS(i) {
        tr += dot(t[i], r[i]);
        tt += real_dot(t[i], t[i]);
    }
    store_sum(sums, 0, tr);
    store_sum(sums, 2, tt);
}

extern "C" __global__ void finish_stabilize(State* s, const double* sums, unsigned blocks) {
    Wide tr = wide_total(sums, 0, blocks);
    double tt = total(sums, 2, blocks);
    if (threadIdx.x != 0 || s->end != 0) return;
    // With `r` = 0, the first half of the step was enough.
    s->omega = tt == 0 ? wide(0) : tr / tt;
}

// x += alpha * y + omega * z, r -= omega * t
extern "C" __global__ void full_step(const State* s, double* sums, T* x, T* r, const T* r0, const T* y, const T* z,
                                     const T* t, unsigned n, unsigned per_block) {
    if (s->end != 0) return;
    T alpha = s->alpha, omega = s->omega;
    double rr = 0;
    Wide r0r = {};
    FOR_MY_ELEMENTS(i) {
        x[i] += alpha * y[i] + omega * z[i];
        T w = r[i] - omega * t[i];
        r[i] = w;
        rr += real_dot(w, w);
        r0r += dot(r0[i], w);
    }
    store_sum(sums, 0, rr);
    store_sum(sums, 1, r0r);
}

extern "C" __global__ void finish_full_step(State* s, const double* sums, unsigned blocks) {
    double rr = total(sums, 0, blocks);
    Wide r0r = wide_total(sums, 1, blocks);
    if (threadIdx.x != 0 || s->end != 0) return;
    s->steps += 1;
    s->rr = rr;
    s->beta = r0r / s->rz * (s->alpha / s->omega);
    s->rz = r0r;
    if (rr <= s->enough) {
        s->end = SMALL_ENOUGH;
    } else if (is_zero(r0r) || is_zero(s->omega) || !is_finite(s->beta) || !isfinite(rr)) {
        s->end = BREAKDOWN;
    }
}

// p = r + beta * (p - omega * v)
extern "C" __global__ void turn(const State* s, T* p, T* y, const T* r, const T* v, const T* scale, unsigned n,
                                unsigned per_block) {
    if (s->end != 0) return;
    T beta = s->beta, omega = s->omega;
    FOR_MY_ELEMENTS(i) {
        T w = r[i] + beta * (p[i] - omega * v[i]);
        p[i] = w;
        y[i] = w * scale[i];
    }
}

// Incomplete LU. The rows of the factors are in another order, where `rows` has the original
// numbers. Each factor only has the elements outside of the diagonal. Element k of row i is
// at `starts[i] + k * stride`, for k less than `lengths[i]`. With a stride of 64, the threads
// that run together read neighboring elements, which is much faster than row by row.
// Each launch is for `count` rows that do not depend on each other.

// Solves L * w = r.
extern "C" __global__ void lower(T* w, const T* r, const int* rows, const unsigned* starts, const int* lengths,
                                 const int* columns, const T* values, unsigned stride, unsigned first,
                                 unsigned count) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    i += first;
    T v = r[rows[i]];
    size_t k = starts[i];
    for (int left = lengths[i]; left > 0; left--, k += stride) v -= values[k] * w[columns[k]];
    w[i] = v;
}

// Solves U * z = w, and also leaves z in w, in the order of the factors. `inverse` is one
// divided by the diagonal of U.
extern "C" __global__ void upper(T* z, T* w, const int* rows, const T* inverse, const unsigned* starts,
                                 const int* lengths, const int* columns, const T* values, unsigned stride,
                                 unsigned first, unsigned count) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    i += first;
    T v = w[i];
    size_t k = starts[i];
    for (int left = lengths[i]; left > 0; left--, k += stride) v -= values[k] * w[columns[k]];
    v = v * inverse[i];
    w[i] = v;
    z[rows[i]] = v;
}

// Conjugate gradients with it have these in place of `finish_advance` and `direction`. In
// between, z is computed from r, and `curvature` runs with both.

extern "C" __global__ void finish_residual(State* s, const double* sums, unsigned blocks) {
    double rr = total(sums, 0, blocks);
    if (threadIdx.x != 0 || s->end != 0) return;
    s->rr = rr;
    if (rr <= s->enough) s->end = SMALL_ENOUGH;
}

extern "C" __global__ void finish_beta(State* s, const double* sums, unsigned blocks) {
    double rz = total(sums, 0, blocks);
    if (threadIdx.x != 0 || s->end != 0) return;
    s->beta = wide(rz / real(s->rz));
    s->rz = wide(rz);
    if (!(rz > 0)) s->end = BREAKDOWN; // the factors are not positive definite
}

// p = z + beta * p
extern "C" __global__ void direction_lu(const State* s, T* p, const T* z, unsigned n, unsigned per_block) {
    if (s->end != 0) return;
    REAL beta = real(s->beta);
    FOR_MY_ELEMENTS(i) p[i] = z[i] + beta * p[i];
}

// Multigrid, all in float, which is enough to improve a solution and twice as fast. The
// matrices are stored like the factors above, with rows in their original order. They are
// real, so for complex vectors, this runs for the real and then for the imaginary part.

#define MATRIX const unsigned *starts, const int *lengths, const int *columns, const float *values, unsigned stride
#define MY_ROW(i)                                                                             \
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;                                       \
    if (i >= n) return

__device__ float row_times(MATRIX, unsigned i, const float* x) {
    float v = 0;
    size_t k = starts[i];
    for (int left = lengths[i]; left > 0; left--, k += stride) v += values[k] * x[columns[k]];
    return v;
}

// b = r * factor, which avoids extreme values
extern "C" __global__ void enter(float* b, const T* r, double factor, unsigned part, unsigned n) {
    MY_ROW(i);
    b[i] = part_of(r[i], part) * factor;
}

extern "C" __global__ void leave(T* z, const float* x, unsigned part, unsigned n) {
    MY_ROW(i);
    part_of(z[i], part) = x[i];
}

// Smoothing, starting from 0.
extern "C" __global__ void first_smooth(float* x, const float* b, const float* weights, unsigned n) {
    MY_ROW(i);
    x[i] = weights[i] * b[i];
}

// y = x + weights * (b - A * x)
extern "C" __global__ void smooth(float* y, const float* x, const float* b, const float* weights, MATRIX, unsigned n) {
    MY_ROW(i);
    y[i] = x[i] + weights[i] * (b[i] - row_times(starts, lengths, columns, values, stride, i, x));
}

// y = b - A * x
extern "C" __global__ void remaining(float* y, const float* x, const float* b, MATRIX, unsigned n) {
    MY_ROW(i);
    y[i] = b[i] - row_times(starts, lengths, columns, values, stride, i, x);
}

// y = A * x
extern "C" __global__ void times(float* y, const float* x, MATRIX, unsigned n) {
    MY_ROW(i);
    y[i] = row_times(starts, lengths, columns, values, stride, i, x);
}

// y += A * x
extern "C" __global__ void add_times(float* y, const float* x, MATRIX, unsigned n) {
    MY_ROW(i);
    y[i] += row_times(starts, lengths, columns, values, stride, i, x);
}

// After new values.

// `at` has the place of each diagonal element, or -1. Sets `bad[0]` if the real part
// of one is not positive, and `bad[1]` if one is not negative.
extern "C" __global__ void invert_diagonal(T* scale, int* bad, const int* at, const T* values, unsigned n) {
    MY_ROW(i);
    T d = {};
    if (at[i] >= 0) d = values[at[i]];
    scale[i] = is_zero(d) ? T(wide(1)) : one_over(d);
    if (!(real(d) > 0)) bad[0] = 1;
    if (!(real(d) < 0)) bad[1] = 1;
}

extern "C" __global__ void gather(T* to, const T* from, const int* source, double factor, unsigned n) {
    MY_ROW(i);
    to[i] = (REAL)factor * from[source[i]];
}

// Takes the factors apart, which come as one matrix, stored row by row. They are those of the
// matrix times `factor`.
extern "C" __global__ void split(T* inverse, T* lower, T* upper, const T* values, const int* offsets,
                                 const int* diagonal, double factor, const unsigned* lower_starts, unsigned lower_stride,
                                 const unsigned* upper_starts, unsigned upper_stride, unsigned n) {
    MY_ROW(i);
    int d = diagonal[i];
    inverse[i] = (REAL)factor * one_over(values[d]);
    REAL undo = 1 / factor;
    size_t to = lower_starts[i];
    for (int k = offsets[i]; k < d; k++, to += lower_stride) lower[to] = values[k];
    to = upper_starts[i];
    for (int k = d + 1, end = offsets[i + 1]; k < end; k++, to += upper_stride) upper[to] = undo * values[k];
}

// GMRES. The basis has vectors one after another. Each step takes a new vector `w`, removes what the
// basis already has of it, twice, and adds the rest to the basis. This runs `project`,
// `finish_project` and `subtract`, all of them again, `finish_length` and `next_vector`. If nothing
// is left, the next vectors are 0, and the host ignores them.

#ifdef COMPLEX
__device__ Wide block_sum(double* shared, Wide v) {
    double re = block_sum(shared, v.re);
    return {re, block_sum(shared, v.im)};
}
#endif

// p = r * factor, which has length 1
extern "C" __global__ void first_vector(T* basis, T* p, T* z, const T* r, const T* scale, double factor, unsigned n,
                                        unsigned per_block) {
    FOR_MY_ELEMENTS(i) {
        T v = factor * Wide(r[i]);
        basis[i] = p[i] = v;
        z[i] = v * scale[i];
    }
}

// The products of w with the first vectors.
extern "C" __global__ void project(Wide* sums, const T* basis, const T* w, unsigned count, unsigned blocks, unsigned n,
                                   unsigned per_block) {
    __shared__ double shared[256];
    // Several at once, to read `w` less often.
    for (unsigned first = 0; first < count; first += 4) {
        unsigned some = min(4u, count - first);
        Wide sum[4] = {};
        FOR_MY_ELEMENTS(i) {
            for (unsigned k = 0; k < some; k++) sum[k] += dot(basis[(size_t)(first + k) * n + i], w[i]);
        }
        for (unsigned k = 0; k < some; k++) {
            Wide v = block_sum(shared, sum[k]);
            if (threadIdx.x == 0) sums[(first + k) * blocks + blockIdx.x] = v;
        }
    }
}

// One block for each vector.
extern "C" __global__ void finish_project(Wide* columns, Wide* factors, const Wide* sums, unsigned at, unsigned blocks,
                                          unsigned again) {
    __shared__ double shared[256];
    unsigned k = blockIdx.x;
    Wide v = {};
    for (unsigned b = threadIdx.x; b < blocks; b += blockDim.x) v += sums[k * blocks + b];
    v = block_sum(shared, v);
    if (threadIdx.x != 0) return;
    factors[k] = v;
    columns[at + k] = again ? columns[at + k] + v : v;
}

// w -= basis * factors
extern "C" __global__ void subtract(double* sums, T* w, const T* basis, const Wide* factors, unsigned count, unsigned n,
                                    unsigned per_block) {
    double ww = 0;
    FOR_MY_ELEMENTS(i) {
        Wide v = w[i];
        for (unsigned k = 0; k < count; k++) v -= factors[k] * Wide(basis[(size_t)k * n + i]);
        T rest = v;
        w[i] = rest;
        ww += real_dot(rest, rest);
    }
    store_sum(sums, 0, ww);
}

extern "C" __global__ void finish_length(Wide* columns, const double* sums, unsigned at, unsigned blocks) {
    double ww = total(sums, 0, blocks);
    if (threadIdx.x == 0) columns[at] = wide(sqrt(ww));
}

extern "C" __global__ void next_vector(T* basis, T* p, T* z, const T* w, const T* scale, const Wide* columns,
                                       unsigned at, unsigned count, unsigned n, unsigned per_block) {
    double factor = 1 / real(columns[at]);
    if (!isfinite(factor)) factor = 0;
    FOR_MY_ELEMENTS(i) {
        T v = factor * Wide(w[i]);
        basis[(size_t)count * n + i] = p[i] = v;
        z[i] = v * scale[i];
    }
}

// p = basis * factors
extern "C" __global__ void combine(T* p, T* z, const T* basis, const Wide* factors, const T* scale, unsigned count,
                                   unsigned n, unsigned per_block) {
    FOR_MY_ELEMENTS(i) {
        Wide sum = {};
        for (unsigned k = 0; k < count; k++) sum += factors[k] * Wide(basis[(size_t)k * n + i]);
        T v = sum;
        p[i] = v;
        z[i] = v * scale[i];
    }
}

extern "C" __global__ void improve(T* x, const T* z, double factor, unsigned n, unsigned per_block) {
    FOR_MY_ELEMENTS(i) x[i] = Wide(x[i]) + factor * Wide(z[i]);
}

// For eigenvalues, where some buffers hold several vectors. `at` is where one starts.

extern "C" __global__ void move_vector(T* to, size_t to_at, const T* from, size_t from_at, unsigned n) {
    MY_ROW(i);
    to[to_at + i] = from[from_at + i];
}

// Copies a vector divided by its length, where `rr` in the state is the square of that.
extern "C" __global__ void put_unit(T* to, size_t at, const T* from, const State* s, unsigned n) {
    MY_ROW(i);
    double factor = 1 / sqrt(s->rr);
    to[at + i] = isfinite(factor) ? T(factor * Wide(from[i])) : T(wide(0));
}

// A number in -1..1 that looks random, for each `i`.
__device__ double hash(unsigned long long i) {
    i = (i + 1) * 0x9e3779b97f4a7c15ull;
    i = (i ^ (i >> 30)) * 0xbf58476d1ce4e5b9ull;
    i = (i ^ (i >> 27)) * 0x94d049bb133111ebull;
    return (double)(long long)(i ^ (i >> 31)) / 9223372036854775808.0;
}

extern "C" __global__ void noise(T* to, size_t at, size_t seed, unsigned n) {
    MY_ROW(i);
    for (unsigned part = 0; part < sizeof(T) / sizeof(REAL); part++)
        part_of(to[at + i], part) = hash(2 * (seed + i) + part);
}

// For products of two sparse matrices. Where the diagonal is in the values, or -1. Columns ascend.
extern "C" __global__ void find_diagonal(int* diagonal, const int* offsets, const int* columns, unsigned n) {
    MY_ROW(i);
    int from = offsets[i], to = offsets[i + 1];
    while (from < to) {
        int middle = from + (to - from) / 2;
        if (columns[middle] < (int)i) from = middle + 1;
        else to = middle;
    }
    diagonal[i] = from < offsets[i + 1] && columns[from] == (int)i ? from : -1;
}

// At most how many elements the product of two matrices has in the rows of each block.
extern "C" __global__ void most_elements(double* sums, const int* offsets, const int* columns, const int* others,
                                         unsigned cols, unsigned n, unsigned per_block) {
    double sum = 0;
    FOR_MY_ELEMENTS(i) {
        long long row = 0;
        for (int k = offsets[i]; k < offsets[i + 1]; k++) row += others[columns[k] + 1] - others[columns[k]];
        sum += row < cols ? row : cols;
    }
    store_sum(sums, 0, sum);
}

// Puts the elements into a dense matrix, which is stored column by column.
extern "C" __global__ void spread(T* to, const int* offsets, const int* columns, const T* values, unsigned n) {
    MY_ROW(i);
    for (int k = offsets[i]; k < offsets[i + 1]; k++) to[(size_t)columns[k] * n + i] = values[k];
}

extern "C" __global__ void conjugate(T* values, unsigned n) {
    MY_ROW(i);
#ifdef COMPLEX
    values[i].im = -values[i].im;
#endif
}

// New values for multigrid, which uses real numbers.

// Infinite where the element is not finite.
extern "C" __global__ void real_parts(double* to, const T* from, unsigned n) {
    MY_ROW(i);
    to[i] = is_finite(from[i]) ? real(from[i]) : __builtin_inf();
}

// Moves the diagonal, whose places are `at`, away from 0 by the sizes of its imaginary parts. `sign` is that of its real
// parts.
extern "C" __global__ void add_damping(double* to, const int* at, const T* from, double sign, unsigned n) {
    MY_ROW(i);
#ifdef COMPLEX
    // Keeps what `real_parts` made of others.
    if (is_finite(from[at[i]])) to[at[i]] += sign * fabs((double)from[at[i]].im);
#endif
}

// The largest size of the elements of each block. Those of infinite ones are the largest.
extern "C" __global__ void largest(unsigned long long* to, const double* values, unsigned n, unsigned per_block) {
    double most = 0;
    FOR_MY_ELEMENTS(i) most = max(most, fabs(values[i]));
    // As integers, positive numbers have the same order.
    unsigned long long bits;
    __builtin_memcpy(&bits, &most, sizeof(bits));
    atomicMax(to + blockIdx.x, bits);
}

extern "C" __global__ void divide(double* values, double by, unsigned n) {
    MY_ROW(i);
    values[i] /= by;
}

// See `weights` in `multigrid.rs`.
extern "C" __global__ void row_weights(float* weights, int* bad, const double* values, const int* offsets, unsigned n) {
    MY_ROW(i);
    double sum = 0;
    for (int k = offsets[i]; k < offsets[i + 1]; k++) sum += fabs(values[k]);
    double weight = sum > 0 ? 4.0 / 3.0 / sum : 0;
    if (!isfinite(sum) || !isfinite(weight)) *bad = 1;
    weights[i] = weight;
}

// Moves elements that are stored row by row to the places that the solvers read.
extern "C" __global__ void arrange(float* values, int* columns, const unsigned* starts, unsigned stride,
                                   const double* from, const int* from_columns, const int* offsets, unsigned n) {
    MY_ROW(i);
    size_t to = starts[i];
    for (int k = offsets[i]; k < offsets[i + 1]; k++, to += stride) {
        values[to] = from[k];
        columns[to] = from_columns[k];
    }
}
