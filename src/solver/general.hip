// The parts of `general.rs` that rocBLAS does not have. The element type is REAL, or complex
// numbers of it with COMPLEX. Matrices are column by column.

typedef long long Long;

struct C {
    REAL re, im;
    C() = default;
    __device__ C(REAL re, REAL im = 0) : re(re), im(im) {}
};
__device__ C operator+(C a, C b) { return {a.re + b.re, a.im + b.im}; }
__device__ C operator-(C a, C b) { return {a.re - b.re, a.im - b.im}; }
__device__ C operator-(C a) { return {-a.re, -a.im}; }
__device__ C operator*(C a, C b) { return {a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re}; }
__device__ C times(C a, REAL b) { return {a.re * b, a.im * b}; }
__device__ C conj(C a) { return {a.re, -a.im}; }
__device__ double size_of(C a) { return fabs((double)a.re) + fabs((double)a.im); }

#ifdef COMPLEX
typedef C T;
#else
typedef REAL T;
__device__ T conj(T a) { return a; }
__device__ double size_of(T a) { return fabs((double)a); }
#endif

// Copies `m` rows and `n` columns. One of the two can be memory of the CPU.
extern "C" __global__ void copy(const T* a, int lda, T* b, int ldb, int m, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= m) return;
    for (int j = blockIdx.y * 4; j < n && j < (int)blockIdx.y * 4 + 4; j++)
        b[i + (Long)j * ldb] = a[i + (Long)j * lda];
}

// The diagonal, and the elements above and below it: three for each row.
extern "C" __global__ void band(const T* a, int lda, int n, T* out) {
    const Long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[3 * i] = a[i + i * lda];
    out[3 * i + 1] = i + 1 < n ? a[i + (i + 1) * lda] : T(0);
    out[3 * i + 2] = i + 1 < n ? a[i + 1 + i * lda] : T(0);
}

// The sums of the sizes for tiles of 64 x 64 elements, without the diagonal. First come those of
// the rows for each column of tiles, then those of the columns for each row of tiles.
extern "C" __global__ void tile_sums(const T* a, int lda, int n, int tiles, double* sums) {
    __shared__ double sizes[64][64];
    const int t = threadIdx.x, row = blockIdx.x * 64 + t, first = blockIdx.y * 64;
    // Such that sums of the largest numbers do not overflow.
    const double down = 0x1p-60;
    double sum = 0;
    for (int j = 0; j < 64; j++) {
        const int column = first + j;
        const bool inside = row < n && column < n && row != column;
        const double size = inside ? size_of(a[row + (Long)column * lda]) * down : 0;
        sizes[j][t] = size;
        sum += size;
    }
    if (row < n) sums[(Long)blockIdx.y * n + row] = sum;
    __syncthreads();
    sum = 0;
    for (int i = 0; i < 64; i++) sum += sizes[t][i];
    if (first + t < n) sums[(Long)(tiles + blockIdx.x) * n + first + t] = sum;
}

// Adds these up: for all rows, and then for all columns.
extern "C" __global__ void add_tiles(const double* sums, int n, int tiles, double* out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 2 * n) return;
    const double* from = sums + (i < n ? i : (Long)tiles * n + i - n);
    double sum = 0;
    for (int k = 0; k < tiles; k++) sum += from[(Long)k * n];
    out[i] = sum;
}

// Multiplies column `j` by 2 to the power of `powers[j]`, divides row `i` in the same way, and
// multiplies all by 2 to the power of `all`.
extern "C" __global__ void rescale(T* a, int lda, int n, const int* powers, int all) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int mine = all - powers[i];
    for (int j = blockIdx.y * 16; j < n && j < (int)blockIdx.y * 16 + 16; j++) {
        T& x = a[i + (Long)j * lda];
#ifdef COMPLEX
        x = T(ldexp(x.re, mine + powers[j]), ldexp(x.im, mine + powers[j]));
#else
        x = ldexp(x, mine + powers[j]);
#endif
    }
}

// Reduction to Hessenberg form. The reflectors of a panel are 1 - v * t * v^H, with a column of `v`
// and a triangular `t` of WIDTH x WIDTH elements.

// Sets the diagonal to 1.
extern "C" __global__ void identity(T* a, int n) {
    const Long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) a[i + i * n] = T(1);
}

// Moves a new reflector from below the element `row` of `column` to `v`.
extern "C" __global__ void take_reflector(T* column, T* v, int row, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    v[i] = i < row ? T(0) : i == row ? T(1) : column[i];
    if (i > row) column[i] = T(0);
}

// `x = t^H * x`, for the first `k` rows.
extern "C" __global__ void times_t(const T* t, T* x, int k) {
    __shared__ T old[WIDTH];
    const int i = threadIdx.x;
    if (i < k) old[i] = x[i];
    __syncthreads();
    if (i >= k) return;
    T sum(0);
    for (int j = 0; j <= i; j++) sum = sum + conj(t[j + i * WIDTH]) * old[j];
    x[i] = sum;
}

// Adds column `k` to `t`, where `x` is `v^H` times the new reflector. Then prepares updating the
// next column with all of them: `x = t * conj(row)`, for its row of `v`.
extern "C" __global__ void add_to_t(T* t, T* x, const T* tau, int k, const T* row, int ldv) {
    __shared__ T old[WIDTH];
    const int i = threadIdx.x;
    if (i < k) old[i] = x[i];
    __syncthreads();
    T sum(0);
    if (i < k)
        for (int j = i; j < k; j++) sum = sum + t[i + j * WIDTH] * old[j];
    const T last = i < k ? -(*tau * sum) : i == k ? *tau : T(0);
    __syncthreads();
    if (i < WIDTH) t[i + k * WIDTH] = last;
    if (i <= k) old[i] = conj(row[(Long)i * ldv]);
    __syncthreads();
    if (i > k) return;
    sum = last * old[k];
    for (int j = i; j < k; j++) sum = sum + t[i + j * WIDTH] * old[j];
    x[i] = sum;
}

// Eigenvectors of a triangular matrix. If it is real, it has 2x2 blocks for pairs of complex values.
// Then the first of the two columns has the real part of the vector for the first value, and the
// other one the imaginary part.

__device__ REAL measure(C a) { return fabs(a.re) + fabs(a.im); }

// Without squares, which could overflow.
__device__ C divide(C a, C b) {
    if (fabs(b.re) >= fabs(b.im)) {
        const REAL q = b.im / b.re, d = b.re + b.im * q;
        return {(a.re + a.im * q) / d, (a.im - a.re * q) / d};
    }
    const REAL q = b.re / b.im, d = b.re * q + b.im;
    return {(a.re * q + a.im) / d, (a.im * q - a.re) / d};
}

// Solves for the `m` <= BLOCK rows from `first` on of the vectors for all values from there on, one
// for each block of threads. `t` starts at row and column `first`, and `x` and `values` at column
// `first`. What the rows below contribute is already in `x`.
//
// Elements can grow with each row, without a limit. So they are scaled when they get too large, and
// the whole vector with them.
extern "C" __global__ void solve_vectors(const T* t, int ldt, int m, T* x, int n, int first,
                                         const C* values) {
    __shared__ C shared[2];
    __shared__ REAL largest[BLOCK];
    const REAL limit = sizeof(REAL) == 8 ? (REAL)0x1p+100 : (REAL)0x1p+30;
    const REAL epsilon = sizeof(REAL) == 8 ? (REAL)0x1p-52 : (REAL)0x1p-23;
    const REAL tiny = sizeof(REAL) == 8 ? (REAL)0x1p-960 : (REAL)0x1p-90;
    const int row = threadIdx.x, column = blockIdx.x;
    const C value = values[column];
#ifdef COMPLEX
    const bool pair = false;
#else
    const bool pair = value.im != 0;
    if (value.im < 0) return; // Is done with the one before.
#endif
    T* const x0 = x + (Long)column * n;
    const auto at = [&](int i, int j) { return C(t[i + (Long)j * ldt]); };
    const REAL least = fmax(epsilon * measure(value), tiny);
    C mine(0);
    int k = m - 1;
    if (column < m) {
        // The vector starts in this block.
        C one(1), two(0);
        if (pair) {
            // Of the first row: (a - value) * one + b * two = 0. The second is a multiple.
            const C a = at(column, column) - value, b = at(column, column + 1);
            const REAL down = 1 / fmax(measure(a), measure(b));
            one = times(b, down);
            two = times(-a, down);
        }
        if (row < column) {
            mine = -(at(row, column) * one);
            if (pair) mine = mine - at(row, column + 1) * two;
        }
        if (row == column) mine = one;
        if (pair && row == column + 1) mine = two;
        k = column - 1;
    } else if (row < m) {
#ifdef COMPLEX
        mine = x0[first + row];
#else
        mine = C(x0[first + row], pair ? x0[first + row + n] : 0);
#endif
    }
    REAL all = 1;
    while (k >= 0) {
#ifdef COMPLEX
        const bool block = false;
#else
        const bool block = values[k].im < 0;
#endif
        const int top = block ? k - 1 : k;
        if (row == k) shared[1] = mine;
        if (row == top) shared[0] = mine;
        __syncthreads();
        // All threads compute the same, so there is less to wait for.
        C x1 = shared[0], x2 = shared[1];
        REAL scale = 1;
        if (block) {
            C a = at(top, top) - value, b = at(top, k), c = at(k, top), d = at(k, k) - value;
            const REAL norm = fmax(fmax(measure(a), measure(b)), fmax(measure(c), measure(d)));
            const REAL down = 1 / fmax(norm, tiny);
            a = times(a, down), b = times(b, down), c = times(c, down), d = times(d, down);
            C det = a * d - b * c;
            // About the size of the smallest value that the block divides by.
            REAL size = measure(det) * norm;
            if (!(size >= least)) {
                a = d = C(1), b = c = C(0), det = C(least / fmax(norm, tiny));
                size = least;
            }
            const REAL right = fmax(measure(x1), measure(x2));
            if (right > size * limit) scale = size * limit / right;
            x1 = times(times(x1, scale), down), x2 = times(times(x2, scale), down);
            const C y1 = divide(d * x1 - b * x2, det), y2 = divide(a * x2 - c * x1, det);
            x1 = y1, x2 = y2;
        } else {
            C d = at(k, k) - value;
            if (!(measure(d) >= least)) d = C(least);
            const REAL right = measure(x1);
            if (right > measure(d) * limit) scale = measure(d) * limit / right;
            x1 = x2 = divide(times(x1, scale), d);
        }
        all *= scale;
        mine = times(mine, scale);
        if (row < top) {
            mine = mine - at(row, top) * x1;
            if (block) mine = mine - at(row, k) * x2;
        }
        if (row == top) mine = x1;
        else if (row == k) mine = x2;
        k = top - 1;
        __syncthreads();
    }
    // Leave some room for the next rows.
    if (row < BLOCK) largest[row] = row < m ? measure(mine) : 0;
    __syncthreads();
    REAL most = 0;
    for (int i = 0; i < BLOCK; i++) most = fmax(most, largest[i]);
    if (most > limit / 1024) {
        mine = times(mine, 1 / most);
        all /= most;
    }
    if (row < m) {
#ifdef COMPLEX
        x0[first + row] = mine;
#else
        x0[first + row] = mine.re;
        if (pair) x0[first + row + n] = mine.im;
#endif
    }
    if (all == 1) return;
    for (int i = row; i < n; i += BLOCK) {
        if (i >= first && i < first + m) continue;
#ifdef COMPLEX
        x0[i] = times(x0[i], all);
#else
        x0[i] *= all;
        if (pair) x0[i + n] *= all;
#endif
    }
}

// Multiplies row `i` of the vectors by 2 to the power of `powers[i]`, and brings all to length 1.
extern "C" __global__ void finish_vectors(const T* x, int ldx, int n, const int* powers,
                                          const C* values, C* out) {
    __shared__ double part[256];
    const int thread = threadIdx.x, column = blockIdx.x;
    const T* x0 = x + (Long)column * ldx;
#ifndef COMPLEX
    double sign = 1;
    const REAL im = values[column].im;
    if (im < 0) x0 -= ldx, sign = -1;
#endif
    const auto at = [&](int i, double& a, double& b) {
#ifdef COMPLEX
        a = x0[i].re, b = x0[i].im;
#else
        a = x0[i], b = im != 0 ? sign * x0[i + (Long)ldx] : 0;
#endif
        a = ldexp(a, powers[i]), b = ldexp(b, powers[i]);
    };
    double most = 0, a, b;
    for (int i = thread; i < n; i += 256) {
        at(i, a, b);
        most = fmax(most, fmax(fabs(a), fabs(b)));
    }
    part[thread] = most;
    __syncthreads();
    for (int i = 0; i < 256; i++) most = fmax(most, part[i]);
    __syncthreads();
    const double down = 1 / most;
    double sum = 0;
    for (int i = thread; i < n; i += 256) {
        at(i, a, b);
        a *= down, b *= down;
        sum += a * a + b * b;
    }
    part[thread] = sum;
    __syncthreads();
    sum = 0;
    for (int i = 0; i < 256; i++) sum += part[i];
    const double length = 1 / sqrt(sum);
    for (int i = thread; i < n; i += 256) {
        at(i, a, b);
        out[i + (Long)column * n] = C(a * down * length, b * down * length);
    }
}
