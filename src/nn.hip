// Compiled at run time by nn.rs, once per element type, with TYPE set to 0 for
// float, 1 for half and 2 for bfloat16.
// Each thread handles PER elements.

#if TYPE == 0
typedef float T;
__device__ float load(T x) { return x; }
__device__ T store(float x) { return x; }
#elif TYPE == 1
typedef _Float16 T;
__device__ float load(T x) { return x; }
__device__ T store(float x) { return (T)x; }
#else
typedef unsigned short T;
__device__ float load(T x) { return __uint_as_float((unsigned)x << 16); }
__device__ T store(float x) {
    if (x != x) return 0x7fc0;
    unsigned u = __float_as_uint(x);
    return (u + 0x7fff + ((u >> 16) & 1)) >> 16; // to nearest, ties to even
}
#endif

// The numbers match `Activation::code`.
__device__ float apply(int f, float x, float a, float b) {
    switch (f) {
    case 0: return x < 0 ? 0 : x;
    case 1: return x < 0 ? a * x : x;
    case 2: return x < 0 ? a * expm1f(x) : x;
    case 3: return 1 / (1 + expf(-x));
    case 4: return tanhf(x);
    case 5: return fmaxf(x, 0) + log1pf(expf(-fabsf(x)));
    case 6: return fabsf(x);
    case 7: return x < a ? a : x > b ? b : x;
    // erfc instead of 1 + erf keeps small results for negative x accurate.
    case 8: return x * 0.5f * erfcf(x * -0.70710678f);
    case 9: return x * 0.5f * (1 + tanhf(0.79788456f * (x + 0.044715f * x * x * x)));
    default: return x / (1 + expf(-x));
    }
}

// 1 - sigmoid(x) is sigmoid(-x), without the rounding error.
__device__ float sigmoid(float x) { return 1 / (1 + expf(-x)); }

// The derivative of `apply`. At kinks it matches PyTorch.
__device__ float slope(int f, float x, float a, float b) {
    switch (f) {
    case 0: return x <= 0 ? 0 : 1;
    case 1: return x <= 0 ? a : 1;
    case 2: return x <= 0 ? a * expf(x) : 1;
    case 3: return sigmoid(x) * sigmoid(-x);
    case 4: { float c = coshf(x); return 1 / (c * c); }
    case 5: return sigmoid(x);
    case 6: return x > 0 ? 1 : x < 0 ? -1 : 0;
    case 7: return x < a || x > b ? 0 : 1;
    case 8: return 0.5f * erfcf(x * -0.70710678f) + x * 0.39894228f * expf(-0.5f * x * x);
    case 9: {
        if (fabsf(x) > 10) return x > 0; // where x * x could overflow
        float t = tanhf(0.79788456f * (x + 0.044715f * x * x * x));
        return 0.5f * (1 + t + x * (1 - t * t) * 0.79788456f * (1 + 0.134145f * x * x));
    }
    default: return sigmoid(x) * (1 + x * sigmoid(-x));
    }
}

// Sets y[i] = f(i, x[i], z[i]) for this thread's elements below `n`, which is less
// than 2^31. Whole groups are copied at once, so that two 16-bit elements take
// one 32-bit load and store.
template <typename F>
__device__ void map(T* y, const T* x, const T* z, unsigned n, F f) {
    unsigned i = (blockIdx.x * blockDim.x + threadIdx.x) * PER;
    if (i + PER <= n) {
        T u[PER], v[PER];
        __builtin_memcpy(u, x + i, sizeof u);
        __builtin_memcpy(v, z + i, sizeof v);
        for (unsigned k = 0; k < PER; k++) u[k] = store(f(i + k, load(u[k]), load(v[k])));
        __builtin_memcpy(y + i, u, sizeof u);
    } else {
        for (; i < n; i++) y[i] = store(f(i, load(x[i]), load(z[i])));
    }
}

extern "C" __global__ void activation(T* y, const T* x, unsigned n, int f, float a, float b) {
    map(y, x, x, n, [=] __device__(unsigned, float x, float) { return apply(f, x, a, b); });
}

// Adds one value per channel to [batch, channels, size].
extern "C" __global__ void add_bias(T* y, const T* bias, unsigned n, unsigned channels, unsigned size) {
    map(y, y, y, n, [=] __device__(unsigned i, float y, float) { return y + load(bias[i / size % channels]); });
}

extern "C" __global__ void activation_backward(T* dx, const T* dy, const T* x, unsigned n, int f, float a, float b) {
    map(dx, dy, x, n, [=] __device__(unsigned, float dy, float x) { return dy * slope(f, x, a, b); });
}

// One thread per element of x. Adds up what it gets from each window it is in.
// kind: 0 for max, 1 for the average without padding, 2 with padding.
extern "C" __global__ void pool_backward(T* dx, const T* dy, const T* x, unsigned n, int kind,
                                         int h, int w, int oh, int ow, int wh, int ww,
                                         int sh, int sw, int ph, int pw) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int ix = i % w, iy = i / w % h;
    unsigned image = i / w / h;
    x += (size_t)image * h * w;
    dy += (size_t)image * oh * ow;
    float me = load(x[iy * w + ix]), sum = 0;
    // The first and last windows that contain this element.
    int y0 = max(0, iy + ph - wh + sh) / sh, y1 = min(oh - 1, (iy + ph) / sh);
    int x0 = max(0, ix + pw - ww + sw) / sw, x1 = min(ow - 1, (ix + pw) / sw);
    for (int oy = y0; oy <= y1; oy++) {
        for (int ox = x0; ox <= x1; ox++) {
            int top = max(0, oy * sh - ph), bottom = min(h, oy * sh - ph + wh);
            int left = max(0, ox * sw - pw), right = min(w, ox * sw - pw + ww);
            float share = 1;
            if (kind == 0) {
                for (int r = top; r < bottom && share != 0; r++) {
                    for (int c = left; c < right; c++) {
                        float other = load(x[r * w + c]);
                        bool earlier = r < iy || (r == iy && c < ix);
                        if (other > me || (other == me && earlier)) { share = 0; break; }
                    }
                }
            } else {
                share = 1.0f / (kind == 1 ? (bottom - top) * (right - left) : wh * ww);
            }
            if (share != 0) sum += share * load(dy[oy * ow + ox]);
        }
    }
    dx[i] = store(sum);
}

// The sum of `v` over all threads of a block, whose size is a power of two.
__device__ float block_sum(float* shared, float v) {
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

// The largest of `len` elements, found by the whole block.
__device__ float row_max(float* shared, const T* x, unsigned len) {
    unsigned t = threadIdx.x;
    float top = -__builtin_inff();
    for (unsigned i = t; i < len; i += blockDim.x) top = fmaxf(top, load(x[i]));
    shared[t] = top;
    __syncthreads();
    for (unsigned half = blockDim.x / 2; half > 0; half /= 2) {
        if (t < half) shared[t] = fmaxf(shared[t], shared[t + half]);
        __syncthreads();
    }
    top = shared[0];
    __syncthreads();
    return top;
}

// One block per row of `len` elements that share a mean. See `norm_backward` in
// backward.rs. With z = (x - mean) * r and g = dy * scale, the gradient is
// r * (g - mean(g) - z * mean(g * z)). RMS norm is not `centered`, so both means
// other than the last are 0.
__device__ void norm_row_backward(float* shared, T* dx, float* stats, const T* dy, const T* x,
                                  const T* scale, unsigned len, unsigned groups, unsigned per_row,
                                  unsigned size, float epsilon, unsigned centered) {
    unsigned row = blockIdx.x, t = threadIdx.x, step = blockDim.x;
    dx += (size_t)row * len;
    dy += (size_t)row * len;
    x += (size_t)row * len;
    scale += row % groups * per_row;

    float a = 0, b = 0;
    for (unsigned i = t; i < len; i += step) a += load(x[i]);
    float mean = centered ? block_sum(shared, a) / len : 0;
    a = 0;
    for (unsigned i = t; i < len; i += step) {
        float d = load(x[i]) - mean;
        a += d * d;
    }
    float r = 1 / sqrtf(block_sum(shared, a) / len + epsilon);
    if (t == 0) {
        stats[2 * row] = mean;
        stats[2 * row + 1] = r;
    }
    a = 0;
    for (unsigned i = t; i < len; i += step) {
        float g = load(dy[i]) * load(scale[i / size]);
        a += g;
        b += g * (load(x[i]) - mean) * r;
    }
    float mean_g = centered ? block_sum(shared, a) / len : 0, mean_gz = block_sum(shared, b) / len;
    for (unsigned i = t; i < len; i += step) {
        float g = load(dy[i]) * load(scale[i / size]);
        dx[i] = store(r * (g - mean_g - (load(x[i]) - mean) * r * mean_gz));
    }
}

// Parameter gradients for tensors of shape [n, channels, size]. One block per
// channel. `dscale` may be null.
extern "C" __global__ void channel_grads(T* dscale, T* dbias, const T* dy, const T* x, const float* stats,
                                         unsigned n, unsigned channels, unsigned size, unsigned per_row) {
    __shared__ float shared[256];
    unsigned c = blockIdx.x, groups = channels / per_row;
    float a = 0, b = 0;
    for (unsigned k = threadIdx.x; k < n * size; k += blockDim.x) {
        unsigned batch = k / size, i = (batch * channels + c) * size + k % size;
        float g = load(dy[i]);
        b += g;
        if (dscale) {
            const float* s = stats + 2 * (size_t)(batch * groups + c / per_row);
            a += g * (load(x[i]) - s[0]) * s[1];
        }
    }
    b = block_sum(shared, b);
    a = block_sum(shared, a);
    if (threadIdx.x == 0) {
        dbias[c] = store(b);
        if (dscale) dscale[c] = store(a);
    }
}

extern "C" __global__ void norm_backward(T* dx, float* stats, const T* dy, const T* x, const T* scale,
                                         unsigned len, unsigned groups, unsigned per_row, unsigned size,
                                         float epsilon, unsigned centered) {
    __shared__ float shared[256];
    norm_row_backward(shared, dx, stats, dy, x, scale, len, groups, per_row, size, epsilon, centered);
}

// Parameter gradients for tensors of shape [rows, features]. A block of 256 takes
// 16 neighbouring features, which share cache lines, times 16 parts of the rows.
// `dbias` can be null. Of each `every` rows, only the `count` from `first` on use the
// parameters. `rows` is the number of those.
extern "C" __global__ void feature_grads(T* dscale, T* dbias, const T* dy, const T* x, const float* stats,
                                         unsigned rows, unsigned features, unsigned every, unsigned first,
                                         unsigned count) {
    __shared__ float as[256], bs[256];
    unsigned t = threadIdx.x, f = blockIdx.x * 16 + t % 16;
    float a = 0, b = 0;
    if (f < features) {
        for (unsigned n = t / 16; n < rows; n += 16) {
            unsigned r = n / count * every + first + n % count;
            size_t i = (size_t)r * features + f;
            float g = load(dy[i]);
            b += g;
            a += g * (load(x[i]) - stats[2 * (size_t)r]) * stats[2 * (size_t)r + 1];
        }
    }
    as[t] = a;
    bs[t] = b;
    __syncthreads();
    if (t < 16 && f < features) {
        for (unsigned k = t + 16; k < 256; k += 16) {
            a += as[k];
            b += bs[k];
        }
        dscale[f] = store(a);
        if (dbias) dbias[f] = store(b);
    }
}

// One block per row of `len` elements.
__device__ void rms_norm_row(float* shared, T* y, const T* x, const T* scale, unsigned len, float epsilon) {
    unsigned t = threadIdx.x, step = blockDim.x;
    x += (size_t)blockIdx.x * len;
    y += (size_t)blockIdx.x * len;
    float sum = 0;
    for (unsigned i = t; i < len; i += step) sum += load(x[i]) * load(x[i]);
    float r = 1 / sqrtf(block_sum(shared, sum) / len + epsilon);
    for (unsigned i = t; i < len; i += step) y[i] = store(load(x[i]) * r * load(scale[i]));
}

extern "C" __global__ void rms_norm(T* y, const T* x, const T* scale, unsigned len, float epsilon) {
    __shared__ float shared[256];
    rms_norm_row(shared, y, x, scale, len, epsilon);
}

// Each token has `heads` rows of `len` features for queries, and `kv_heads` each for
// keys and values. The scale for the row of this block, or null for values.
__device__ const T* head_scale(const T* q, const T* k, unsigned heads, unsigned kv_heads) {
    unsigned head = blockIdx.x % (heads + 2 * kv_heads);
    return head < heads ? q : head < heads + kv_heads ? k : nullptr;
}

// RMS norm for queries and keys. Values are copied.
extern "C" __global__ void head_norm(T* y, const T* x, const T* q, const T* k, unsigned len,
                                     unsigned heads, unsigned kv_heads, float epsilon) {
    __shared__ float shared[256];
    if (const T* scale = head_scale(q, k, heads, kv_heads)) {
        rms_norm_row(shared, y, x, scale, len, epsilon);
        return;
    }
    size_t row = (size_t)blockIdx.x * len;
    for (unsigned i = threadIdx.x; i < len; i += blockDim.x) y[row + i] = x[row + i];
}

extern "C" __global__ void head_norm_backward(T* dx, float* stats, const T* dy, const T* x, const T* q,
                                              const T* k, unsigned len, unsigned heads,
                                              unsigned kv_heads, float epsilon) {
    __shared__ float shared[256];
    if (const T* scale = head_scale(q, k, heads, kv_heads)) {
        norm_row_backward(shared, dx, stats, dy, x, scale, len, 1, len, 1, epsilon, 0);
        return;
    }
    size_t row = (size_t)blockIdx.x * len;
    for (unsigned i = threadIdx.x; i < len; i += blockDim.x) dx[row + i] = dy[row + i];
}

// The mean loss in three steps. `losses` has one value per row, then the number
// of rows that are not ignored.
#define IGNORE 0xffffffffu

extern "C" __global__ void count_targets(float* losses, const unsigned* targets, unsigned rows) {
    __shared__ float shared[256];
    float count = 0;
    for (unsigned r = threadIdx.x; r < rows; r += blockDim.x) count += targets[r] != IGNORE;
    count = block_sum(shared, count);
    if (threadIdx.x == 0) losses[rows] = count;
}

// One block per row. `grad` may be null.
extern "C" __global__ void cross_entropy(float* losses, T* grad, const T* logits, const unsigned* targets,
                                         unsigned rows, unsigned classes, float grad_scale) {
    __shared__ float shared[256];
    unsigned row = blockIdx.x, t = threadIdx.x, step = blockDim.x, target = targets[row];
    logits += (size_t)row * classes;
    if (grad) grad += (size_t)row * classes;
    if (target == IGNORE) {
        if (t == 0) losses[row] = 0;
        if (grad) for (unsigned i = t; i < classes; i += step) grad[i] = store(0);
        return;
    }
    // Relative to the largest one, so that exp cannot overflow.
    float top = row_max(shared, logits, classes);
    float sum = 0;
    for (unsigned i = t; i < classes; i += step) sum += expf(load(logits[i]) - top);
    sum = block_sum(shared, sum);
    if (target >= classes) sum = __builtin_nanf("");
    if (t == 0) losses[row] = target < classes ? logf(sum) - (load(logits[target]) - top) : __builtin_nanf("");
    if (grad) {
        float scale = grad_scale / losses[rows];
        for (unsigned i = t; i < classes; i += step) {
            grad[i] = store(scale * (expf(load(logits[i]) - top) / sum - (i == target)));
        }
    }
}

extern "C" __global__ void mean_loss(float* loss, const float* losses, unsigned rows) {
    __shared__ float shared[256];
    float sum = 0;
    for (unsigned r = threadIdx.x; r < rows; r += blockDim.x) sum += losses[r];
    sum = block_sum(shared, sum);
    if (threadIdx.x == 0) *loss = sum / fmaxf(losses[rows], 1);
}

// Each block adds up the squares of every gridDim.x-th group of elements.
extern "C" __global__ void square_sums(float* sums, unsigned start, const T* grad, unsigned n) {
    __shared__ float shared[256];
    float sum = 0;
    for (unsigned i = (blockIdx.x * blockDim.x + threadIdx.x) * PER; i < n; i += gridDim.x * blockDim.x * PER) {
        T g[PER] = {};
        if (i + PER <= n) __builtin_memcpy(g, grad + i, sizeof g);
        else for (unsigned k = 0; i + k < n; k++) g[k] = grad[i + k];
        for (unsigned k = 0; k < PER; k++) sum += load(g[k]) * load(g[k]);
    }
    sum = block_sum(shared, sum);
    if (threadIdx.x == 0) sums[start + blockIdx.x] = sum;
}

// Puts the factor for all gradients behind the sums. It is 0 if they overflowed.
extern "C" __global__ void clip_factor(float* norm, float* sums, unsigned total, float max_norm, float unscale) {
    __shared__ float shared[256];
    float sum = 0;
    for (unsigned i = threadIdx.x; i < total; i += blockDim.x) sum += sums[i];
    sum = block_sum(shared, sum);
    if (threadIdx.x != 0) return;
    float length = sqrtf(sum) * unscale;
    *norm = length;
    sums[total] = isfinite(length) ? fminf(1, max_norm / (length + 1e-6f)) : 0; // as in PyTorch
}

extern "C" __global__ void scale_grad(T* grad, const float* sums, unsigned total, unsigned n) {
    float factor = sums[total];
    if (factor == 1) return;
    // Not 0 * g, which is NaN if g is infinite.
    map(grad, grad, grad, n, [=] __device__(unsigned, float g, float) { return factor == 0 ? 0 : g * factor; });
}

// Optimizers, one thread per element. If `exact` is not null, it holds the
// parameters in full precision, and `value` gets a rounded copy.
extern "C" __global__ void sgd(T* value, float* exact, float* velocity, const T* grad, unsigned n,
                               float rate, float momentum, float decay, float unscale) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float p = exact ? exact[i] : load(value[i]);
    float g = load(grad[i]) * unscale + decay * p;
    if (velocity) velocity[i] = g += momentum * velocity[i];
    p -= rate * g;
    if (exact) exact[i] = p;
    value[i] = store(p);
}

// `rate` and `root` include the corrections for the first steps.
extern "C" __global__ void adam(T* value, float* exact, float* mean, float* square, const T* grad,
                                unsigned n, float rate, float beta1, float beta2, float root,
                                float epsilon, float decay, float unscale) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float p = exact ? exact[i] : load(value[i]);
    float g = load(grad[i]) * unscale;
    float m = mean[i] = beta1 * mean[i] + (1 - beta1) * g;
    float v = square[i] = beta2 * square[i] + (1 - beta2) * g * g;
    p -= decay * p;
    p -= rate * m / (sqrtf(v) * root + epsilon);
    if (exact) exact[i] = p;
    value[i] = store(p);
}

// For transformers, see sequence.rs.
extern "C" __global__ void add(T* y, const T* x, unsigned n) {
    map(y, x, y, n, [=] __device__(unsigned, float x, float y) { return x + y; });
}

// Softmax over the first `used` of `len` elements. The others become 0. `y` can be
// `x`.
__device__ void masked_softmax(float* shared, T* y, const T* x, unsigned len, unsigned used) {
    unsigned t = threadIdx.x, step = blockDim.x;
    float top = row_max(shared, x, used), sum = 0;
    for (unsigned i = t; i < used; i += step) sum += expf(load(x[i]) - top);
    sum = block_sum(shared, sum);
    for (unsigned i = t; i < len; i += step) y[i] = store(i < used ? expf(load(x[i]) - top) / sum : 0);
}

extern "C" __global__ void mul(T* y, const T* x, unsigned n) {
    map(y, x, y, n, [=] __device__(unsigned, float x, float y) { return x * y; });
}

// One block per row. If `causal` is not 0, it is the number of rows in each matrix.
// The last of them uses all `len` elements, and each one before it one less.
extern "C" __global__ void attention_softmax(T* y, const T* x, unsigned len, unsigned causal) {
    __shared__ float shared[256];
    unsigned row = blockIdx.x, used = causal ? len - causal + row % causal + 1 : len;
    masked_softmax(shared, y + (size_t)row * len, x + (size_t)row * len, len, used);
}

// What a cache does in this step for one text, which has one for each head.
struct Step {
    unsigned place, count;
};

// Row r of a text uses the elements before the step and r + 1 more, or all if the
// text is full. Rows that the text does not have become 0.
extern "C" __global__ void softmax_per_text(T* x, unsigned len, unsigned rows, unsigned heads,
                                            const Step* steps) {
    __shared__ float shared[256];
    Step step = steps[blockIdx.x / (rows * heads)];
    unsigned row = blockIdx.x % rows;
    x += (size_t)blockIdx.x * len;
    unsigned used = step.place + row + 1;
    masked_softmax(shared, x, x, len, row >= step.count ? 0 : used < len ? used : len);
}

// Clears the rows after the kept tokens of each text that grows. x has the shape
// `[texts * heads, tokens, size]`.
extern "C" __global__ void clear_unused(T* x, unsigned n, unsigned heads, unsigned tokens, unsigned size,
                                        const Step* steps) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    unsigned row = i / size;
    Step step = steps[row / tokens / heads];
    if (row % tokens >= step.place && step.count > 0) x[i] = store(0);
}

// Masked elements have y = 0, and so get a gradient of 0. `dx` can be `dy`.
extern "C" __global__ void attention_softmax_backward(T* dx, const T* dy, const T* y, unsigned len) {
    __shared__ float shared[256];
    unsigned row = blockIdx.x, t = threadIdx.x, step = blockDim.x;
    dx += (size_t)row * len;
    dy += (size_t)row * len;
    y += (size_t)row * len;
    float mean = 0;
    for (unsigned i = t; i < len; i += step) mean += load(y[i]) * load(dy[i]);
    mean = block_sum(shared, mean);
    for (unsigned i = t; i < len; i += step) dx[i] = store(load(y[i]) * (load(dy[i]) - mean));
}

// Element i of `[texts, tokens, features]`, for the two kernels below. The features
// are `heads` times `size` for the first part, then `shared` times for each other.
struct HeadIndex {
    unsigned part, text, matrix, token, feature;
    __device__ HeadIndex(unsigned i, unsigned parts, unsigned tokens, unsigned heads, unsigned shared,
                         unsigned size) {
        unsigned row = heads + (parts - 1) * shared, head = i / size % row, all = i / size / row;
        feature = i % size;
        token = all % tokens;
        text = all / tokens;
        part = head < heads ? 0 : 1 + (head - heads) / shared;
        matrix = part ? text * shared + (head - heads) % shared : text * heads + head;
    }
};

// Rotary positions, or none if `base` is 0. See `RotaryScaling` for the others,
// which change nothing if `factor` is 1.
struct Rotary {
    float base, factor, low, high, context;

    // The angle between neighboring positions for a pair of features.
    __device__ float speed(unsigned pair, unsigned size) const {
        float speed = powf(base, -(float)(2 * pair) / size);
        if (factor == 1) return speed;
        float turns = context * speed * 0.15915494f; // within the original context
        float keep = (turns - low) / (high - low);
        keep = keep < 0 ? 0 : keep > 1 ? 1 : keep;
        return speed * (keep + (1 - keep) / factor);
    }
};

// Turns each pair of features by an angle that grows with the position, and slower
// for later pairs. The product of a query and a key then depends on how far apart
// they are. `other` is the other element of the pair.
__device__ float rotate(float x, float other, unsigned feature, unsigned size, double position,
                        Rotary rotary) {
    // In double, as the angle loses its fraction in float for late positions.
    double turns = position * rotary.speed(feature / 2, size) * 0.15915494309189535;
    float angle = (float)(turns - floor(turns)) * 6.2831853f;
    return feature % 2 ? x * cosf(angle) + other * sinf(angle) : x * cosf(angle) - other * sinf(angle);
}

// Turns each part into `[texts * heads, tokens, size]`, with `shared` in place of
// `heads` for all but the first. All but the first have
// room for `room` tokens. With `steps`, texts start at their place there, and
// tokens they do not have are left out. A full text goes on in place of its oldest
// token. The first two parts get the rotary positions.
extern "C" __global__ void split_heads(T* a, T* b, T* c, const T* x, unsigned n, unsigned parts,
                                       unsigned tokens, unsigned heads, unsigned shared,
                                       unsigned size, unsigned room, const Step* steps, Rotary rotary) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    HeadIndex at(i, parts, tokens, heads, shared, size);
    T* y = at.part == 0 ? a : at.part == 1 ? b : c;
    unsigned rows = tokens, row = at.token, position = at.token;
    if (steps) position += steps[at.text].place;
    if (at.part) {
        rows = room;
        if (steps) {
            if (at.token >= steps[at.text].count) return;
            row = position % room;
        }
    }
    T value = x[i];
    // `size` is even, so the pair is next to each other here as well.
    if (rotary.base != 0 && at.part < 2) value = store(rotate(load(value), load(x[i ^ 1]), at.feature, size, position, rotary));
    y[((size_t)at.matrix * rows + row) * size + at.feature] = value;
}

// The opposite. It turns the first two parts back, which is also what
// their gradients need.
extern "C" __global__ void join_heads(T* y, const T* a, const T* b, const T* c, unsigned n,
                                      unsigned parts, unsigned tokens, unsigned heads,
                                      unsigned shared, unsigned size, Rotary rotary) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    HeadIndex at(i, parts, tokens, heads, shared, size);
    const T* x = at.part == 0 ? a : at.part == 1 ? b : c;
    x += ((size_t)at.matrix * tokens + at.token) * size;
    T value = x[at.feature];
    if (rotary.base != 0 && at.part < 2) value = store(rotate(load(value), load(x[at.feature ^ 1]), at.feature, size, -(double)at.token, rotary));
    y[i] = value;
}

extern "C" __global__ void embedding(T* y, const T* table, const unsigned* ids, unsigned n,
                                     unsigned entries, unsigned features) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    unsigned id = ids[i / features];
    y[i] = id < entries ? table[(size_t)id * features + i % features] : store(__builtin_nanf(""));
}

extern "C" __global__ void clear_sums(float* sums, unsigned n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) sums[i] = 0;
}

extern "C" __global__ void embedding_sums(float* sums, const T* dy, const unsigned* ids, unsigned n,
                                          unsigned entries, unsigned features) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    unsigned id = ids[i / features];
    // The hardware's atomic add, thanks to `-munsafe-fp-atomics`. Without that it
    // is a loop that tries again until no other thread interferes, which is slow
    // for IDs that are frequent.
    if (id < entries) atomicAdd(&sums[(size_t)id * features + i % features], load(dy[i]));
}

extern "C" __global__ void store_sums(T* y, const float* sums, unsigned n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = store(sums[i]);
}

// The Philox 4x32-10 generator: 4 random numbers for each counter and seed. `use` keeps
// dropout and starting weights with the same seed apart.
__device__ void philox(unsigned* out, unsigned long long seed, unsigned counter, unsigned use) {
    unsigned a = counter, b = 0, c = 0, d = use, k = (unsigned)seed, l = (unsigned)(seed >> 32);
    for (int i = 0; i < 10; i++) {
        unsigned long long p = 0xD2511F53ull * a, q = 0xCD9E8D57ull * c;
        a = (unsigned)(q >> 32) ^ b ^ k;
        c = (unsigned)(p >> 32) ^ d ^ l;
        b = (unsigned)q;
        d = (unsigned)p;
        k += 0x9E3779B9;
        l += 0xBB67AE85;
    }
    out[0] = a; out[1] = b; out[2] = c; out[3] = d;
}

// Each thread handles 4 elements.
extern "C" __global__ void dropout(T* y, const T* x, unsigned long long seed, unsigned limit, float scale,
                                   unsigned n) {
    unsigned at = blockIdx.x * blockDim.x + threadIdx.x, i = 4 * at, r[4];
    if (i >= n) return;
    philox(r, seed, at, 0);
    if (i + 4 <= n) {
        T u[4];
        __builtin_memcpy(u, x + i, sizeof u);
        for (int k = 0; k < 4; k++) u[k] = store(r[k] < limit ? 0 : load(u[k]) * scale);
        __builtin_memcpy(y + i, u, sizeof u);
    } else {
        for (int k = 0; i + k < n; k++) y[i + k] = store(r[k] < limit ? 0 : load(x[i + k]) * scale);
    }
}

// Starting weights, also in full precision if `exact` is not null.
extern "C" __global__ void random_weights(T* value, float* exact, unsigned long long seed, unsigned normal,
                                          float size, unsigned n) {
    unsigned at = blockIdx.x * blockDim.x + threadIdx.x, i = 4 * at, r[4];
    if (i >= n) return;
    philox(r, seed, at, 1);
    float v[4];
    for (int k = 0; k < 4; k += 2) {
        if (normal) { // Box-Muller: two numbers from two
            float radius = size * sqrtf(-2 * logf(r[k] * 0x1p-32f + 0x1p-33f));
            float turn = r[k + 1] * 0x1p-31f;
            v[k] = radius * cospif(turn);
            v[k + 1] = radius * sinpif(turn);
        } else {
            for (int j = k; j < k + 2; j++) v[j] = size * (((r[j] >> 9) + 0.5f) * 0x1p-22f - 1);
        }
    }
    for (int k = 0; k < 4 && i + k < n; k++) {
        value[i + k] = store(v[k]);
        if (exact) exact[i + k] = v[k];
    }
}
