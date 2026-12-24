// The vector part of the solvers in `sparse.rs`. REAL is the element type.
//
// The host queues many of them without looking at the results, so after the
// end, the rest must not change anything.
//
// Vectors are split into one part of `per_block` elements for each block. Sums are computed
// in double: per block into `sums`, which has two for each, and then by the `finish_`
// kernels, which are a single block.

typedef REAL T;

struct State {
    double rz;     // r * z, where z is r times `scale`
    double pq;     // p * q, where q is the matrix times p
    double rr;     // r * r
    double enough; // stop when `rr` is at most this
    double alpha, beta;
    double end;    // 0 while running, or one of the reasons below
    double steps;
    double omega; // only for BiCGSTAB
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
    if (threadIdx.x == 0) sums[2 * blockIdx.x + which] = v;
}

__device__ double total(const double* sums, unsigned which, unsigned blocks) {
    __shared__ double shared[256];
    double v = 0;
    for (unsigned b = threadIdx.x; b < blocks; b += blockDim.x) v += sums[2 * b + which];
    return block_sum(shared, v);
}

extern "C" __global__ void squares(double* sums, const T* r, unsigned n, unsigned per_block) {
    double rr = 0;
    FOR_MY_ELEMENTS(i) rr += (double)r[i] * r[i];
    store_sum(sums, 0, rr);
}

extern "C" __global__ void finish_squares(State* s, const double* sums, unsigned blocks) {
    double rr = total(sums, 0, blocks);
    if (threadIdx.x == 0) s->rr = rr;
}

// Conjugate gradients. Each step runs `curvature`, `finish_curvature`, `advance`,
// `finish_advance` and `direction`.

// p = z
extern "C" __global__ void start(double* sums, T* p, const T* r, const T* scale, unsigned n, unsigned per_block) {
    double rz = 0;
    FOR_MY_ELEMENTS(i) {
        T z = r[i] * scale[i];
        p[i] = z;
        rz += (double)r[i] * z;
    }
    store_sum(sums, 0, rz);
}

extern "C" __global__ void finish_start(State* s, const double* sums, unsigned blocks, double enough) {
    double rz = total(sums, 0, blocks);
    if (threadIdx.x != 0) return;
    s->rz = rz;
    s->enough = enough;
    s->end = 0;
}

extern "C" __global__ void curvature(double* sums, const T* p, const T* q, unsigned n, unsigned per_block) {
    double pq = 0;
    FOR_MY_ELEMENTS(i) pq += (double)p[i] * q[i];
    store_sum(sums, 0, pq);
}

extern "C" __global__ void finish_curvature(State* s, const double* sums, unsigned blocks) {
    double pq = total(sums, 0, blocks);
    if (threadIdx.x != 0 || s->end != 0) return;
    s->pq = pq;
    if (!(pq >= 0)) {
        s->end = INDEFINITE; // or NaN
    } else if (pq == 0 || s->rz == 0) {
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
    T alpha = s->alpha;
    double rr = 0, rz = 0;
    FOR_MY_ELEMENTS(i) {
        x[i] += alpha * p[i];
        T v = r[i] - alpha * q[i];
        r[i] = v;
        rr += (double)v * v;
        rz += (double)v * (v * scale[i]);
    }
    store_sum(sums, 0, rr);
    store_sum(sums, 1, rz);
}

extern "C" __global__ void finish_advance(State* s, const double* sums, unsigned blocks) {
    double rr = total(sums, 0, blocks), rz = total(sums, 1, blocks);
    if (threadIdx.x != 0 || s->end != 0) return;
    s->rr = rr;
    s->beta = rz / s->rz;
    s->rz = rz;
    if (rr <= s->enough) s->end = SMALL_ENOUGH;
}

// p = z + beta * p
extern "C" __global__ void direction(const State* s, T* p, const T* r, const T* scale, unsigned n, unsigned per_block) {
    if (s->end != 0) return;
    T beta = s->beta;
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
        rr += (double)v * v;
    }
    store_sum(sums, 0, rr);
}

extern "C" __global__ void finish_alpha(State* s, const double* sums, unsigned blocks) {
    double r0v = total(sums, 0, blocks);
    if (threadIdx.x != 0 || s->end != 0) return;
    double alpha = s->rz / r0v;
    if (r0v == 0 || !isfinite(alpha)) {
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
    double tr = 0, tt = 0;
    FOR_MY_ELEMENTS(i) {
        tr += (double)t[i] * r[i];
        tt += (double)t[i] * t[i];
    }
    store_sum(sums, 0, tr);
    store_sum(sums, 1, tt);
}

extern "C" __global__ void finish_stabilize(State* s, const double* sums, unsigned blocks) {
    double tr = total(sums, 0, blocks), tt = total(sums, 1, blocks);
    if (threadIdx.x != 0 || s->end != 0) return;
    // With `r` = 0, the first half of the step was enough.
    s->omega = tt == 0 ? 0 : tr / tt;
}

// x += alpha * y + omega * z, r -= omega * t
extern "C" __global__ void full_step(const State* s, double* sums, T* x, T* r, const T* r0, const T* y, const T* z,
                                     const T* t, unsigned n, unsigned per_block) {
    if (s->end != 0) return;
    T alpha = s->alpha, omega = s->omega;
    double rr = 0, r0r = 0;
    FOR_MY_ELEMENTS(i) {
        x[i] += alpha * y[i] + omega * z[i];
        T w = r[i] - omega * t[i];
        r[i] = w;
        rr += (double)w * w;
        r0r += (double)r0[i] * w;
    }
    store_sum(sums, 0, rr);
    store_sum(sums, 1, r0r);
}

extern "C" __global__ void finish_full_step(State* s, const double* sums, unsigned blocks) {
    double rr = total(sums, 0, blocks), r0r = total(sums, 1, blocks);
    if (threadIdx.x != 0 || s->end != 0) return;
    s->steps += 1;
    s->rr = rr;
    s->beta = r0r / s->rz * (s->alpha / s->omega);
    s->rz = r0r;
    if (rr <= s->enough) {
        s->end = SMALL_ENOUGH;
    } else if (r0r == 0 || s->omega == 0 || !isfinite(s->beta) || !isfinite(rr)) {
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
    v *= inverse[i];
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
    s->beta = rz / s->rz;
    s->rz = rz;
    if (!(rz > 0)) s->end = BREAKDOWN; // the factors are not positive definite
}

// p = z + beta * p
extern "C" __global__ void direction_lu(const State* s, T* p, const T* z, unsigned n, unsigned per_block) {
    if (s->end != 0) return;
    T beta = s->beta;
    FOR_MY_ELEMENTS(i) p[i] = z[i] + beta * p[i];
}

// Multigrid, all in float, which is enough to improve a solution and twice as fast. The
// matrices are stored like the factors above, with rows in their original order.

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
extern "C" __global__ void enter(float* b, const T* r, double factor, unsigned n) {
    MY_ROW(i);
    b[i] = r[i] * factor;
}

extern "C" __global__ void leave(T* z, const float* x, unsigned n) {
    MY_ROW(i);
    z[i] = x[i];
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

// `at` has the place of each diagonal element, or -1. Sets `bad` if one is not positive.
extern "C" __global__ void invert_diagonal(T* scale, int* bad, const int* at, const T* values, unsigned n) {
    MY_ROW(i);
    T d = at[i] < 0 ? (T)0 : values[at[i]];
    scale[i] = d == 0 ? (T)1 : (T)1 / d;
    if (!(d > 0)) *bad = 1;
}

extern "C" __global__ void gather(T* to, const T* from, const int* source, unsigned n) {
    MY_ROW(i);
    to[i] = from[source[i]];
}

// Takes the factors apart, which come as one matrix, stored row by row.
extern "C" __global__ void split(T* inverse, T* lower, T* upper, const T* values, const int* offsets,
                                 const int* diagonal, const unsigned* lower_starts, unsigned lower_stride,
                                 const unsigned* upper_starts, unsigned upper_stride, unsigned n) {
    MY_ROW(i);
    int d = diagonal[i];
    inverse[i] = (T)1 / values[d];
    size_t to = lower_starts[i];
    for (int k = offsets[i]; k < d; k++, to += lower_stride) lower[to] = values[k];
    to = upper_starts[i];
    for (int k = d + 1, end = offsets[i + 1]; k < end; k++, to += upper_stride) upper[to] = values[k];
}
