// Shows that rocsolver_dpotrf can give wrong factors when several streams use the GPU.
//
// Each thread has its own HIP stream, rocblas_handle and memory, and factors the same matrix
// again and again. The input is uploaded anew each time. The program checks the factor on the
// CPU: the largest element of |A - L * L^T|, relative to the largest element of A.
//
// Build: /opt/rocm/bin/hipcc -O2 -std=c++17 potrf_race.cpp -o potrf_race -lrocsolver -lrocblas -pthread
// Run:   ./potrf_race [threads=4] [n=600] [seconds=10] [batch=1]
//
// Exits with 1 if any result was wrong.

#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>
#include <rocsolver/rocsolver.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <random>
#include <thread>
#include <vector>

#define CHECK(call)                                                          \
    do {                                                                     \
        if (int code = int(call)) {                                          \
            std::fprintf(stderr, "%s:%d: %s = %d\n", __FILE__, __LINE__, #call, code); \
            std::exit(2);                                                    \
        }                                                                    \
    } while (0)

std::mutex output;

struct Count {
    long runs = 0, wrong = 0, silent = 0;
};

// The largest |A - L * L^T| in the lower triangle, relative to the largest |A|, and where the
// first column with a clear error is.
double error_of(const double* a, const double* l, int n, int* bad_row, int* bad_col) {
    std::vector<double> column(n);
    double worst = 0, largest = 0;
    *bad_row = *bad_col = -1;
    for (int j = 0; j < n; j++) {
        std::fill(column.begin(), column.end(), 0.0);
        for (int k = 0; k <= j; k++)
            for (int i = j; i < n; i++) column[i] += l[i + size_t(k) * n] * l[j + size_t(k) * n];
        for (int i = j; i < n; i++) largest = std::max(largest, std::abs(a[i + size_t(j) * n]));
        for (int i = j; i < n; i++) {
            double e = std::abs(column[i] - a[i + size_t(j) * n]);
            if (std::isnan(e)) e = INFINITY;
            worst = std::max(worst, e);
            if (*bad_col < 0 && !(e <= 1e-10 * n)) *bad_row = i, *bad_col = j;
        }
    }
    return worst / largest;
}

void work(int id, int n, int batch, double seconds, Count* count) {
    // Symmetric, with a strong diagonal, so positive definite and well conditioned.
    const size_t size = size_t(n) * n;
    std::vector<double> a(size * batch), l(size * batch);
    std::vector<rocblas_int> info(batch);
    std::mt19937_64 random(id + 1);
    std::uniform_real_distribution<double> number(-1, 1);
    for (int b = 0; b < batch; b++)
        for (int j = 0; j < n; j++)
            for (int i = j; i < n; i++)
                a[b * size + i + size_t(j) * n] = a[b * size + j + size_t(i) * n] =
                    i == j ? 3.0 * n : number(random);

    hipStream_t stream;
    rocblas_handle handle;
    double* da;
    rocblas_int* di;
    CHECK(hipSetDevice(0));
    CHECK(hipStreamCreate(&stream));
    CHECK(rocblas_create_handle(&handle));
    CHECK(rocblas_set_stream(handle, stream));
    CHECK(hipMalloc(&da, a.size() * sizeof(double)));
    CHECK(hipMalloc(&di, batch * sizeof(rocblas_int)));

    std::vector<double> right;
    const auto start = std::chrono::steady_clock::now();
    while (std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() < seconds) {
        CHECK(hipMemcpyWithStream(da, a.data(), a.size() * sizeof(double), hipMemcpyHostToDevice, stream));
        CHECK(hipStreamSynchronize(stream));
        if (batch == 1)
            CHECK(rocsolver_dpotrf(handle, rocblas_fill_lower, n, da, n, di));
        else
            CHECK(rocsolver_dpotrf_strided_batched(handle, rocblas_fill_lower, n, da, n, size, di, batch));
        CHECK(hipStreamSynchronize(stream));
        CHECK(hipMemcpyWithStream(l.data(), da, l.size() * sizeof(double), hipMemcpyDeviceToHost, stream));
        CHECK(hipMemcpyWithStream(info.data(), di, batch * sizeof(rocblas_int), hipMemcpyDeviceToHost, stream));
        CHECK(hipStreamSynchronize(stream));
        count->runs++;

        // The full check is slow, so skip it for results that are the same as a right one.
        if (!right.empty() && std::memcmp(right.data(), l.data(), l.size() * sizeof(double)) == 0) continue;
        bool wrong = false, reported = false;
        for (int b = 0; b < batch; b++) {
            int row, col;
            const double e = error_of(&a[b * size], &l[b * size], n, &row, &col);
            if (e <= 1e-12 && info[b] == 0) continue;
            wrong = true;
            reported |= info[b] != 0;
            std::lock_guard<std::mutex> lock(output);
            if (count->wrong < 3)
                std::printf("thread %d run %ld matrix %d: error %.1e, info %d, first wrong element (%d, %d)\n",
                            id, count->runs, b, e, info[b], row, col);
        }
        if (wrong) {
            count->wrong++;
            count->silent += !reported;
        } else {
            right = l;
        }
    }
    CHECK(hipFree(da));
    CHECK(hipFree(di));
    CHECK(rocblas_destroy_handle(handle));
    CHECK(hipStreamDestroy(stream));
}

int main(int argc, char** argv) {
    const auto number = [&](int i, int other) { return argc > i ? std::atoi(argv[i]) : other; };
    const int threads = number(1, 4), n = number(2, 600), seconds = number(3, 10), batch = number(4, 1);
    if (threads < 1 || n < 1 || seconds < 1 || batch < 1) {
        std::fprintf(stderr, "usage: potrf_race [threads] [n] [seconds] [batch]\n");
        return 2;
    }
    hipDeviceProp_t device;
    CHECK(hipGetDeviceProperties(&device, 0));
    char version[64] = "?";
    rocsolver_get_version_string(version, sizeof version);
    std::printf("%s (%s), rocSOLVER %s: %d threads, n = %d, batch = %d\n", device.name,
                device.gcnArchName, version, threads, n, batch);

    std::vector<Count> counts(threads);
    std::vector<std::thread> all;
    for (int i = 0; i < threads; i++) all.emplace_back(work, i, n, batch, seconds, &counts[i]);
    for (auto& t : all) t.join();
    Count sum;
    for (const auto& c : counts) sum.runs += c.runs, sum.wrong += c.wrong, sum.silent += c.silent;
    std::printf("%ld of %ld calls gave wrong factors, %ld of them with info = 0\n", sum.wrong, sum.runs, sum.silent);
    return sum.wrong != 0;
}
