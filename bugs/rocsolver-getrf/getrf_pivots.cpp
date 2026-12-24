// Shows that rocsolver_dgetrf can take matrices for singular that are not.
//
// Each matrix has a single 1 in each row and column, so LU only has to exchange rows. The program
// does one thing at a time, so this is not about timing.
//
//   hipcc -O2 -std=c++17 getrf_pivots.cpp -o getrf_pivots -lrocsolver -lrocblas
//   ./getrf_pivots [matrices of each size]

#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>
#include <rocsolver/rocsolver.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <vector>

static void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "%s failed\n", what);
        std::exit(2);
    }
}

int main(int argc, char** argv) {
    const int count = argc > 1 ? std::atoi(argv[1]) : 100;
    char version[64] = "";
    rocsolver_get_version_string(version, sizeof version);
    hipDeviceProp_t device;
    check(hipGetDeviceProperties(&device, 0) == hipSuccess, "hipGetDeviceProperties");
    std::printf("%s (%s), rocSOLVER %s\n", device.name, device.gcnArchName, version);
    std::printf("Matrices reported as singular, of %d. None of them is.\n\n", count);
    std::printf("   n   rocsolver_dgetrf   rocsolver_dgetrf_64\n");

    rocblas_handle handle;
    check(rocblas_create_handle(&handle) == rocblas_status_success, "rocblas_create_handle");
    std::mt19937 random(1);
    bool any = false;
    for (int n : {16, 32, 50, 64, 100, 200, 400}) {
        const size_t bytes = size_t(n) * n * sizeof(double);
        double* a;
        int64_t *pivots, *info; // also large enough for the 32-bit version
        check(hipMalloc(&a, bytes) == hipSuccess, "hipMalloc");
        check(hipMalloc(&pivots, n * sizeof(int64_t)) == hipSuccess, "hipMalloc");
        check(hipMalloc(&info, sizeof(int64_t)) == hipSuccess, "hipMalloc");
        int singular[2] = {0, 0};
        for (int i = 0; i < count; i++) {
            std::vector<int> row(n);
            std::iota(row.begin(), row.end(), 0);
            std::shuffle(row.begin(), row.end(), random);
            std::vector<double> matrix(size_t(n) * n, 0.0);
            for (int j = 0; j < n; j++)
                matrix[row[j] + size_t(j) * n] = 1.0;
            for (int wide : {0, 1}) {
                check(hipMemcpy(a, matrix.data(), bytes, hipMemcpyHostToDevice) == hipSuccess,
                      "hipMemcpy");
                const rocblas_status status =
                    wide ? rocsolver_dgetrf_64(handle, n, n, a, n, pivots, info)
                         : rocsolver_dgetrf(handle, n, n, a, n, reinterpret_cast<int*>(pivots),
                                            reinterpret_cast<int*>(info));
                check(status == rocblas_status_success, "getrf");
                hipStream_t stream;
                rocblas_get_stream(handle, &stream);
                check(hipStreamSynchronize(stream) == hipSuccess, "hipStreamSynchronize");
                int64_t result = 0;
                check(hipMemcpy(&result, info, wide ? sizeof(int64_t) : sizeof(int),
                                hipMemcpyDeviceToHost) == hipSuccess, "hipMemcpy");
                singular[wide] += result != 0;
            }
        }
        std::printf("%4d   %16d   %19d\n", n, singular[0], singular[1]);
        any |= singular[0] || singular[1];
        check(hipFree(a) == hipSuccess, "hipFree");
        check(hipFree(pivots) == hipSuccess, "hipFree");
        check(hipFree(info) == hipSuccess, "hipFree");
    }
    rocblas_destroy_handle(handle);
    return any;
}
