// The parts of `general.rs` that rocBLAS does not have. The element type is REAL, or complex
// numbers of it with COMPLEX. Matrices are column by column.

typedef long long Long;

#ifdef COMPLEX
struct T {
    REAL re, im;
    T() = default;
    __device__ T(REAL re, REAL im = 0) : re(re), im(im) {}
};
__device__ T operator+(T a, T b) { return {a.re + b.re, a.im + b.im}; }
__device__ T operator-(T a) { return {-a.re, -a.im}; }
__device__ T operator*(T a, T b) { return {a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re}; }
__device__ T times(T a, REAL b) { return {a.re * b, a.im * b}; }
__device__ T conj(T a) { return {a.re, -a.im}; }
__device__ double size_of(T a) { return fabs((double)a.re) + fabs((double)a.im); }
#else
typedef REAL T;
__device__ T times(T a, REAL b) { return a * b; }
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
