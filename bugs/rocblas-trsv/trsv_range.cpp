// Shows that rocblas_<t>trsv, and rocblas_<t>trsm with one column, give infinite or wrong results
// if the elements of the matrix are far from 1, although the solution is easy to represent.
//
// It solves (s * A) * x = s * b for different s. These are powers of two, so x should not depend
// on s at all. The solution for s = 1 is checked with a substitution on the CPU.
//
//   hipcc -O2 -std=c++17 trsv_range.cpp -o trsv_range -lrocblas
//   ./trsv_range

#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

static void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "%s failed\n", what);
        std::exit(2);
    }
}

static rocblas_status trsv(rocblas_handle h, rocblas_fill fill, int n, const float* a, float* x) {
    return rocblas_strsv(h, fill, rocblas_operation_none, rocblas_diagonal_non_unit, n, a, n, x, 1);
}
static rocblas_status trsv(rocblas_handle h, rocblas_fill fill, int n, const double* a, double* x) {
    return rocblas_dtrsv(h, fill, rocblas_operation_none, rocblas_diagonal_non_unit, n, a, n, x, 1);
}
static rocblas_status trsm(rocblas_handle h, rocblas_fill fill, int n, int columns, const float* a,
                           float* x) {
    const float one = 1;
    return rocblas_strsm(h, rocblas_side_left, fill, rocblas_operation_none,
                         rocblas_diagonal_non_unit, n, columns, &one, a, n, x, n);
}
static rocblas_status trsm(rocblas_handle h, rocblas_fill fill, int n, int columns, const double* a,
                           double* x) {
    const double one = 1;
    return rocblas_dtrsm(h, rocblas_side_left, fill, rocblas_operation_none,
                         rocblas_diagonal_non_unit, n, columns, &one, a, n, x, n);
}

// Solves with `columns` equal right-hand sides, or with trsv for 0. Returns the first solution.
template <typename T>
std::vector<T> solve(rocblas_handle h, bool lower, int n, int columns, std::vector<T> a,
                     const std::vector<T>& b, T scale) {
    std::vector<T> x;
    for (int c = 0; c < std::max(columns, 1); c++)
        for (T v : b) x.push_back(v * scale);
    for (T& v : a) v *= scale;
    T *da, *dx;
    check(hipMalloc(&da, a.size() * sizeof(T)) == hipSuccess, "hipMalloc");
    check(hipMalloc(&dx, x.size() * sizeof(T)) == hipSuccess, "hipMalloc");
    check(hipMemcpy(da, a.data(), a.size() * sizeof(T), hipMemcpyHostToDevice) == hipSuccess,
          "hipMemcpy");
    check(hipMemcpy(dx, x.data(), x.size() * sizeof(T), hipMemcpyHostToDevice) == hipSuccess,
          "hipMemcpy");
    const rocblas_fill fill = lower ? rocblas_fill_lower : rocblas_fill_upper;
    const rocblas_status status =
        columns ? trsm(h, fill, n, columns, da, dx) : trsv(h, fill, n, da, dx);
    check(status == rocblas_status_success, "rocblas");
    hipStream_t stream;
    rocblas_get_stream(h, &stream);
    check(hipStreamSynchronize(stream) == hipSuccess, "hipStreamSynchronize");
    x.resize(n);
    check(hipMemcpy(x.data(), dx, n * sizeof(T), hipMemcpyDeviceToHost) == hipSuccess, "hipMemcpy");
    check(hipFree(da) == hipSuccess && hipFree(dx) == hipSuccess, "hipFree");
    return x;
}

template <typename T>
bool run(rocblas_handle h, const char* name, std::vector<int> exponents) {
    std::printf("\n%s: largest relative error of x, for s =\n%25s", name, "");
    for (int e : exponents) std::printf("    2^%-5d", e);
    std::printf("\n");
    bool any = false;
    for (bool lower : {true, false})
        for (int n : {320, 321, 383, 384, 1000}) {
            // Well conditioned: small numbers next to a diagonal between 1 and 2.
            std::mt19937 random(1);
            std::uniform_real_distribution<double> uniform(-1, 1);
            std::vector<T> a(size_t(n) * n), b(n);
            for (int c = 0; c < n; c++)
                for (int r = 0; r < n; r++)
                    a[r + size_t(c) * n] = T(r == c ? 1.5 + uniform(random) / 2
                                                    : uniform(random) / std::sqrt(n));
            for (T& v : b) v = T(uniform(random));
            std::vector<double> x(b.begin(), b.end());
            for (int i = 0; i < n; i++) {
                const int c = lower ? i : n - 1 - i;
                x[c] /= a[c + size_t(c) * n];
                for (int r = lower ? c + 1 : 0; r < (lower ? n : c); r++)
                    x[r] -= a[r + size_t(c) * n] * x[c];
            }
            double largest = 0;
            for (double v : x) largest = std::max(largest, std::fabs(v));
            for (int columns : {0, 1, 2}) {
                std::printf("%s n = %-4d %s", lower ? "lower" : "upper", n,
                            columns == 0 ? "trsv       " : columns == 1 ? "trsm, 1 col" : "trsm, 2 col");
                for (int e : exponents) {
                    const auto got = solve<T>(h, lower, n, columns, a, b, T(std::ldexp(1.0, e)));
                    double error = 0;
                    for (int i = 0; i < n; i++) {
                        const double d = std::fabs(got[i] - x[i]) / largest;
                        error = d <= error ? error : std::isfinite(d) ? d : INFINITY;
                    }
                    std::printf(" %9.1e", error);
                    any |= error > 1e-3;
                }
                std::printf("\n");
            }
        }
    return any;
}

int main() {
    char version[64] = "";
    rocblas_get_version_string(version, sizeof version);
    hipDeviceProp_t device;
    check(hipGetDeviceProperties(&device, 0) == hipSuccess, "hipGetDeviceProperties");
    std::printf("%s (%s), rocBLAS %s\n", device.name, device.gcnArchName, version);
    rocblas_handle handle;
    check(rocblas_create_handle(&handle) == rocblas_status_success, "rocblas_create_handle");
    bool any = run<float>(handle, "float", {0, -60, -70, -90, 60, 70, 90});
    any |= run<double>(handle, "double", {0, -500, -540, -900, 500, 540, 900});
    rocblas_destroy_handle(handle);
    return any;
}
