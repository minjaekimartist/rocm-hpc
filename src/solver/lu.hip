// The parts of `lu.rs` that rocBLAS does not have. The element type is REAL, or complex numbers
// of it with COMPLEX.
//
// Matrices are column by column. For a batch, `stride` leads from one matrix to the next, and
// `pivot_stride` from the pivots of one to those of the next. Pivots count from 1, like in
// LAPACK, from the start of the whole matrix. `offset` is the row where the part `a` starts.

typedef long long Long;

#ifdef COMPLEX
struct T {
    REAL re, im;
    T() = default;
    __device__ T(REAL re, REAL im) : re(re), im(im) {}
};
__device__ T operator-(T a, T b) { return {a.re - b.re, a.im - b.im}; }
__device__ T operator*(T a, T b) { return {a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re}; }
__device__ T operator*(T a, REAL b) { return {a.re * b, a.im * b}; }
// The usual measure for pivots. It is within a factor of 1.5 of the absolute value.
__device__ REAL size_of(T a) { return fabs(a.re) + fabs(a.im); }
// Without squares, which could overflow.
__device__ T one_over(T a) {
    if (fabs(a.re) >= fabs(a.im)) {
        REAL q = a.im / a.re, d = a.re + a.im * q;
        return {1 / d, -q / d};
    }
    REAL q = a.re / a.im, d = a.re * q + a.im;
    return {q / d, -1 / d};
}
#else
typedef REAL T;
__device__ REAL size_of(T a) { return fabs(a); }
__device__ T one_over(T a) { return 1 / a; }
#endif

// Divides by a pivot. The inverse of the smallest numbers would overflow, so these are scaled.
struct Divide {
    T inverse;
    REAL scale;
    __device__ explicit Divide(T pivot) {
        const REAL small = sizeof(REAL) == 8 ? (REAL)0x1p-1000 : (REAL)0x1p-120;
        const REAL large = sizeof(REAL) == 8 ? (REAL)0x1p+100 : (REAL)0x1p+30;
        scale = size_of(pivot) < small ? large : 1;
        inverse = one_over(pivot * scale);
    }
    __device__ T operator()(T a) const { return a * scale * inverse; }
};

// How a panel exchanges rows, in one go: row `k` of the panel comes from `from`. If that is
// below the panel's pivots, it gets what was in `fill`, or else that is -1. These are rows of the
// whole matrix. `width` is how many belong together, and only for the first of them.
struct Move {
    int from, fill, width;
};

// Sets `extreme` if an element of the diagonal of `a` is so far from 1 that a product of two could be
// out of range.
extern "C" __global__ void check_diagonal(const T* a, int ld, int n, int* extreme) {
    const Long i = (Long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const REAL large = sizeof(REAL) == 8 ? (REAL)0x1p+500 : (REAL)0x1p+50;
    const REAL size = size_of(a[i + i * ld]);
    if (!(size < large && size > 1 / large)) *extreme = 1;
}

// The threads that search for a pivot.
#define SEARCHERS 32

// The row with the largest size that the searchers found. All threads get the same. Returns
// `otherwise` if there is none, because of NaN.
__device__ int largest(const REAL* sizes, const int* rows, int otherwise, REAL& size) {
    int at = otherwise;
    size = -1;
#pragma unroll
    for (int i = 0; i < SEARCHERS; i++) {
        const REAL s = sizes[i];
        const int row = rows[i];
        const bool larger = s > size;
        size = larger ? s : size;
        at = larger ? row : at;
    }
    return at;
}

// The part of a searcher: every SEARCHERS-th of MOST sizes from `thread` on.
template <int MOST>
__device__ int search(const REAL* sizes, int thread, REAL& size) {
    int at = -1;
    size = -1;
#pragma unroll
    for (int i = 0; i < MOST / SEARCHERS; i++) {
        const REAL s = sizes[thread + i * SEARCHERS];
        const bool larger = s > size;
        size = larger ? s : size;
        at = larger ? thread + i * SEARCHERS : at;
    }
    return at;
}

// Factors a panel with `m` rows, one for each thread, and `n` <= WIDTH columns. There is one block
// for each matrix.
//
// Code that is only executed once is slow, because the GPU has to load it. So the columns move
// through `x`, and the loop over them has the same code for each: `x[0]` is the current column,
// and the finished ones come in at the end. Loads have no conditions, because the GPU would
// otherwise wait for one before it starts the next.
template <int MOST_ROWS>
__device__ void panel(T* a, int ld, Long stride, int m, int n, int* pivots, int pivot_stride,
                      int* info, int offset, Move* moves) {
    __shared__ REAL sizes[MOST_ROWS];
    __shared__ REAL best_size[SEARCHERS];
    __shared__ int best_row[SEARCHERS];
    __shared__ T pivot[WIDTH];
    const int thread = threadIdx.x, matrix = blockIdx.x;
    a += matrix * stride;
    pivots += (Long)matrix * pivot_stride;
    moves += (Long)matrix * pivot_stride;

    // Rows stay in their threads. Exchanging two only changes where they belong.
    int row = thread;
    T x[WIDTH];
#pragma unroll
    for (int j = 0; j < WIDTH; j++) {
        const T loaded = a[thread + (Long)(j < n ? j : 0) * ld];
        x[j] = j < n ? loaded : T();
    }
    for (int i = thread + m; i < MOST_ROWS; i += m) sizes[i] = -1;
    if (m < SEARCHERS)
        for (int i = thread + m; i < SEARCHERS; i += m) best_size[i] = -1;
    int failed = 0;
#pragma nounroll
    for (int k = 0; k < n; k++) {
        sizes[row] = row < k ? -1 : size_of(x[0]);
        __syncthreads();
        if (thread < SEARCHERS) {
            REAL size;
            best_row[thread] = search<MOST_ROWS>(sizes, thread, size);
            best_size[thread] = size;
        }
        __syncthreads();
        REAL size;
        const int at = largest(best_size, best_row, k, size);
        // All threads are done with `pivot` since the last barrier.
        if (row == at) {
#pragma unroll
            for (int j = 0; j < WIDTH; j++) pivot[j] = j < WIDTH - k ? x[j] : T();
            pivots[k] = offset + at + 1;
            row = k;
        } else if (row == k) {
            row = at;
        }
        __syncthreads();
        if (size == 0 && failed == 0) failed = offset + k + 1;
        T l = x[0];
        if (row > k && size != 0) {
            l = Divide(pivot[0])(l);
#pragma unroll
            for (int j = 1; j < WIDTH; j++) x[j] = x[j] - l * pivot[j];
        }
#pragma unroll
        for (int j = 1; j < WIDTH; j++) x[j - 1] = x[j];
        x[WIDTH - 1] = l;
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < WIDTH; i++) {
        const int j = (i + n) % WIDTH;
        if (j < n) a[row + (Long)j * ld] = x[i];
    }
    if (thread == 0 && failed != 0 && info[matrix] == 0) info[matrix] = failed;
    // Which row came to each place.
    int* source = (int*)sizes;
    source[row] = thread;
    __syncthreads();
    if (thread < n) {
        const int from = source[thread];
        moves[thread] = {offset + from, from < n ? -1 : offset + source[from], n};
    }
}

extern "C" __global__ __launch_bounds__(256) void short_panel(
    T* a, int ld, Long stride, int m, int n, int* pivots, int pivot_stride, int* info, int offset,
    Move* moves) {
    panel<256>(a, ld, stride, m, n, pivots, pivot_stride, info, offset, moves);
}

extern "C" __global__ __launch_bounds__(512) void medium_panel(
    T* a, int ld, Long stride, int m, int n, int* pivots, int pivot_stride, int* info, int offset,
    Move* moves) {
    panel<512>(a, ld, stride, m, n, pivots, pivot_stride, info, offset, moves);
}

// Panels with more rows take a kernel for each column, and one at the end. Each finds the largest
// element of its column in each block, and the next one starts with the largest of these. Rows
// stay where they are until `tall_finish`, so blocks never write what others read.

struct Found {
    REAL size;
    int row;
};

// Blocks of ROWS threads, in x for the rows, and in y for the matrices. Finishes column `k` - 1,
// and searches column `k`, if there is one. `found` has `n` + 1 parts, with an element for each
// block of each matrix. `chosen` has the rows with pivots, WIDTH for each matrix, and `open` is 0
// for each of these rows, `all_rows` for each matrix.
extern "C" __global__ __launch_bounds__(ROWS) void tall_step(
    T* a, int ld, Long stride, int m, int n, int k, Found* found, int* chosen, int* open,
    int all_rows, int* info, int offset) {
    __shared__ REAL sizes[ROWS];
    __shared__ REAL best_size[SEARCHERS];
    __shared__ int best_row[SEARCHERS];
    __shared__ T pivot[WIDTH];
    const int thread = threadIdx.x, matrix = blockIdx.y, blocks = gridDim.x;
    const int row = blockIdx.x * ROWS + thread;
    const Long all = (Long)blocks * gridDim.y;
    const bool inside = row < m;
    a += matrix * stride;
    chosen += matrix * WIDTH;
    open += (Long)matrix * all_rows;
    REAL size = -1;
    if (k == 0) {
        if (inside) {
            size = size_of(a[row]);
            open[row] = 1;
        }
    } else {
        // `x[0]` is column `k` - 1. As in `panel`, loads have no conditions.
        const int columns = n - k + 1;
        a += (Long)(k - 1) * ld;
        const Found* last = found + (k - 1) * all + (Long)matrix * blocks;
        T x[WIDTH];
        const T* from = a + (inside ? row : 0);
#pragma unroll
        for (int j = 0; j < WIDTH; j++) {
            x[j] = *from;
            from += j + 1 < columns ? ld : 0;
        }
        const bool was_open = open[inside ? row : 0] && inside;
        Found best = last[thread < blocks ? thread : 0];
        if (thread < SEARCHERS) {
            if (thread >= blocks) best.size = -1;
#pragma nounroll
            for (int i = thread + SEARCHERS; i < blocks; i += SEARCHERS)
                if (last[i].size > best.size) best = last[i];
            best_size[thread] = best.size;
            best_row[thread] = best.row;
        }
        __syncthreads();
        REAL pivot_size;
        int at = largest(best_size, best_row, -1, pivot_size);
        // All are NaN, so any open row is as good. One of the first `k` is. They are all in the
        // first block, which sees them before it closes one. Others may not, and use any.
        for (int i = 0; i < k && at < 0; i++)
            if (open[i]) at = i;
        if (at < 0) at = 0;
        if (thread < WIDTH) {
            const T value = a[at + (Long)(thread < columns ? thread : 0) * ld];
            pivot[thread] = thread < columns ? value : T();
        }
        __syncthreads();
        if (thread == 0 && blockIdx.x == 0) {
            chosen[k - 1] = at;
            if (pivot_size == 0 && info[matrix] == 0) info[matrix] = offset + k;
        }
        if (row == at) open[row] = 0;
        if (was_open && row != at) {
            if (pivot_size != 0) {
                const T l = Divide(pivot[0])(x[0]);
                T* to = a + row;
                *to = l;
#pragma unroll
                for (int j = 1; j < WIDTH; j++) {
                    x[j] = x[j] - l * pivot[j];
                    if (j >= columns) break;
                    to += ld;
                    *to = x[j];
                }
            }
            size = size_of(x[1]);
        }
    }
    if (k >= n) return;
    sizes[thread] = size;
    __syncthreads();
    if (thread < SEARCHERS) {
        REAL size;
        const int at = search<ROWS>(sizes, thread, size);
        best_row[thread] = at < 0 ? -1 : blockIdx.x * ROWS + at;
        best_size[thread] = size;
    }
    __syncthreads();
    if (thread == 0) {
        Found best;
        best.row = largest(best_size, best_row, -1, best.size);
        found[k * all + (Long)matrix * blocks + blockIdx.x] = best;
    }
}

// Works out the pivots and moves from the chosen rows. One block of 64 threads for each matrix.
extern "C" __global__ __launch_bounds__(64) void tall_finish(
    int n, const int* chosen, int* pivots, int pivot_stride, int offset, Move* moves) {
    __shared__ int place, old, now, unknown;
    const int thread = threadIdx.x, matrix = blockIdx.x;
    chosen += matrix * WIDTH;
    pivots += (Long)matrix * pivot_stride;
    moves += (Long)matrix * pivot_stride;
    // The first `n` threads are for the places of the pivots, and others for the rows that these
    // were in. `source` is the row that is now in that place.
    int at = thread < n ? thread : -1, source = at;
#pragma nounroll
    for (int k = 0; k < n; k++) {
        const int row = chosen[k];
        if (thread == 0) unknown = 1;
        __syncthreads();
        if (source == row) {
            place = at;
            unknown = 0;
        }
        __syncthreads();
        if (unknown && thread == n + k) {
            at = source = row;
            place = row;
        }
        __syncthreads();
        if (thread == k) old = source;
        if (at == place) now = source;
        __syncthreads();
        if (at == place) source = old;
        if (thread == k) {
            source = now;
            pivots[k] = offset + place + 1;
        }
        __syncthreads();
    }
    __shared__ int places[64], sources[64];
    places[thread] = at;
    sources[thread] = source;
    __syncthreads();
    if (thread < n) {
        int fill = -1;
        if (source >= n)
            for (int i = n; i < 2 * n; i++)
                if (places[i] == source) fill = offset + sources[i];
        moves[thread] = {offset + source, fill, n};
    }
}

// Moves the rows of the `columns` columns of `b` like for the `n` pivots from `offset` on, which
// can be from several panels. With `l`, there is only one, and it then solves l * x = b for the
// rows with pivots, where `l` has ones on the diagonal. Without `moves`, it only does that.
//
// Blocks of 64 threads, in x for the columns, and in y for the matrices. Only `per_block` of the
// threads have a column. With few of them, more of the GPU works on it, and rows are scattered over
// so much memory that this is what limits it. `b` starts at row 0, and
// `l` at the first pivot.
extern "C" __global__ __launch_bounds__(64) void exchange(
    T* b, int ld, Long stride, int columns, int n, const Move* moves, int pivot_stride, int offset,
    const T* l, int per_block) {
    __shared__ int from[WIDTH], fill[WIDTH];
    // Each column starts at the diagonal, and has zeros at the end.
    __shared__ T factor[WIDTH * WIDTH];
    const int thread = threadIdx.x, matrix = blockIdx.y;
    const int column = blockIdx.x * per_block + thread;
    const bool inside = thread < per_block && column < columns;
    b += matrix * stride + (Long)column * ld;
    if (l) {
        l += matrix * stride;
        T loaded[WIDTH * WIDTH / 64];
#pragma unroll
        for (int i = 0; i < WIDTH * WIDTH / 64; i++) {
            const int at = thread + i * 64, c = at / WIDTH, r = at % WIDTH + c;
            loaded[i] = l[(r < n ? r : 0) + (Long)(c < n ? c : 0) * ld];
        }
#pragma unroll
        for (int i = 0; i < WIDTH * WIDTH / 64; i++) {
            const int at = thread + i * 64, c = at / WIDTH, r = at % WIDTH + c;
            factor[at] = r > c && r < n ? loaded[i] : T();
        }
    }
    T x[WIDTH];
    if (moves) {
        moves += (Long)matrix * pivot_stride + offset;
#pragma nounroll
        for (int first = 0; first < n;) {
            const int width = moves[first].width;
            // Beyond the panel, any row that exists will do.
            if (thread < WIDTH) {
                from[thread] = thread < width ? moves[first + thread].from : offset;
                fill[thread] = thread < width ? moves[first + thread].fill : -1;
            }
            __syncthreads();
            if (inside) {
                T y[WIDTH];
#pragma unroll
                for (int i = 0; i < WIDTH; i++) x[i] = b[from[i]];
#pragma unroll
                for (int i = 0; i < WIDTH; i++) y[i] = b[fill[i] < 0 ? offset : fill[i]];
#pragma unroll
                for (int i = 0; i < WIDTH; i++) {
                    if (i >= width) x[i] = T();
                    if (fill[i] >= 0) b[from[i]] = y[i];
                }
                if (!l) {
#pragma unroll
                    for (int i = 0; i < WIDTH; i++)
                        if (i < width) b[offset + first + i] = x[i];
                }
            }
            first += width;
            __syncthreads();
        }
    } else if (inside) {
#pragma unroll
        for (int i = 0; i < WIDTH; i++) {
            const T loaded = b[offset + (i < n ? i : 0)];
            x[i] = i < n ? loaded : T();
        }
    }
    if (!l) return;
    __syncthreads();
    if (!inside) return;
    // As in `panel`, the elements move through `x`.
#pragma nounroll
    for (int k = 0; k < n; k++) {
        const T now = x[0];
#pragma unroll
        for (int i = 1; i < WIDTH; i++)
            x[i - 1] = x[i] - factor[i + k * WIDTH] * now;
        x[WIDTH - 1] = now;
    }
#pragma unroll
    for (int i = 0; i < WIDTH; i++) {
        const int r = (i + n) % WIDTH;
        if (r < n) b[offset + r] = x[i];
    }
}
