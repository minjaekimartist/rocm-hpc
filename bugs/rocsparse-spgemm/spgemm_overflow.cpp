// Shows that rocsparse_spgemm reports success with a wrong number of elements if the result has more
// of them than its row offsets can count, and what the compute stage does then.
//
// It multiplies a full column with n elements by a full row with n elements, so the result has
// exactly n * n elements. All values are 1.
//
//   hipcc -O2 -std=c++17 spgemm_overflow.cpp -o spgemm_overflow -lrocsparse
//   ./spgemm_overflow 50000            only counts, which is harmless
//   ./spgemm_overflow 66000 compute    also computes, which can write to memory it does not own
//   ./spgemm_overflow 66000 count 64   counts with 64-bit row offsets

#include <hip/hip_runtime.h>
#include <rocsparse/rocsparse.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <string>
#include <vector>

static void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("%s failed\n", what);
        std::exit(2);
    }
}

template <typename T>
static T* upload(const std::vector<T>& data) {
    T* to;
    check(hipMalloc(&to, data.size() * sizeof(T)) == hipSuccess, "hipMalloc");
    check(hipMemcpy(to, data.data(), data.size() * sizeof(T), hipMemcpyHostToDevice) == hipSuccess,
          "hipMemcpy");
    return to;
}

// `I` is the type of row offsets.
template <typename I>
static int run(int n, bool compute) {
    const rocsparse_indextype offset_type =
        sizeof(I) == 8 ? rocsparse_indextype_i64 : rocsparse_indextype_i32;
    std::vector<I> count(n + 1);
    std::iota(count.begin(), count.end(), I(0));
    std::vector<int32_t> all(n);
    std::iota(all.begin(), all.end(), 0);

    const auto describe = [&](rocsparse_spmat_descr* to, int64_t rows, int64_t cols, int64_t nnz,
                              void* offsets, void* columns, void* values) {
        check(rocsparse_create_csr_descr(to, rows, cols, nnz, offsets, columns, values, offset_type,
                                         rocsparse_indextype_i32, rocsparse_index_base_zero,
                                         rocsparse_datatype_f32_r) == rocsparse_status_success,
              "rocsparse_create_csr_descr");
    };
    float* ones = upload(std::vector<float>(n, 1.0f));
    I* offsets = upload(std::vector<I>(n + 1, 0));
    rocsparse_spmat_descr a, b, c, d;
    describe(&a, n, 1, n, upload(count), upload(std::vector<int32_t>(n, 0)), ones);
    describe(&b, 1, n, n, upload(std::vector<I>{0, I(n)}), upload(all), ones);
    describe(&c, n, n, 0, offsets, nullptr, nullptr);
    describe(&d, 0, 0, 0, nullptr, nullptr, nullptr);

    rocsparse_handle handle;
    check(rocsparse_create_handle(&handle) == rocsparse_status_success, "rocsparse_create_handle");
    const float one = 1;
    size_t size = 0;
    void* work = nullptr;
    const auto stage = [&](rocsparse_spgemm_stage which) {
        const rocsparse_status status = rocsparse_spgemm(
            handle, rocsparse_operation_none, rocsparse_operation_none, &one, a, b, nullptr, d, c,
            rocsparse_datatype_f32_r, rocsparse_spgemm_alg_default, which, &size, work);
        const hipError_t error = hipDeviceSynchronize();
        std::printf("  returns %s, then the device reports: %s\n", rocsparse_get_status_name(status),
                    hipGetErrorName(error));
        return status == rocsparse_status_success && error == hipSuccess;
    };

    std::printf("buffer size stage\n");
    if (!stage(rocsparse_spgemm_stage_buffer_size)) return 1;
    check(hipMalloc(&work, std::max<size_t>(size, 16)) == hipSuccess, "hipMalloc");

    std::printf("nnz stage\n");
    if (!stage(rocsparse_spgemm_stage_nnz)) return 1;
    int64_t rows, cols, nnz;
    check(rocsparse_spmat_get_size(c, &rows, &cols, &nnz) == rocsparse_status_success,
          "rocsparse_spmat_get_size");
    std::vector<I> result(n + 1);
    check(hipMemcpy(result.data(), offsets, result.size() * sizeof(I), hipMemcpyDeviceToHost) ==
              hipSuccess,
          "hipMemcpy");
    const auto bad = std::is_sorted_until(result.begin(), result.end());
    const int64_t right = int64_t(n) * n;
    std::printf("  elements: %lld, but should be %lld (%s)\n", (long long)nnz, (long long)right,
                nnz == right ? "right" : "WRONG");
    if (bad != result.end())
        std::printf("  the offsets descend at row %lld, from %lld to %lld\n",
                    (long long)(bad - result.begin()), (long long)bad[-1], (long long)*bad);
    if (!compute) return nnz != right;
    if (nnz < 0) {
        std::printf("no compute stage, because a negative number can not be allocated\n");
        return 1;
    }

    int32_t* columns;
    float* values;
    check(hipMalloc(&columns, nnz * sizeof(int32_t)) == hipSuccess, "hipMalloc");
    check(hipMalloc(&values, nnz * sizeof(float)) == hipSuccess, "hipMalloc");
    check(rocsparse_csr_set_pointers(c, offsets, columns, values) == rocsparse_status_success,
          "rocsparse_csr_set_pointers");
    std::printf("compute stage, with room for %lld elements\n", (long long)nnz);
    return !stage(rocsparse_spgemm_stage_compute) || nnz != right;
}

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    const int n = argc > 1 ? std::atoi(argv[1]) : 50000;
    const bool compute = argc > 2 && std::string(argv[2]) == "compute";
    const bool wide = argc > 3 && std::string(argv[3]) == "64";
    check(n > 0, "reading n");

    // Not on graphics that are built into the CPU, because a fault can disturb the display.
    int devices = 0;
    check(hipGetDeviceCount(&devices) == hipSuccess, "hipGetDeviceCount");
    hipDeviceProp_t device;
    int use = 0;
    for (; use < devices; use++) {
        check(hipGetDeviceProperties(&device, use) == hipSuccess, "hipGetDeviceProperties");
        if (!device.integrated) break;
    }
    check(use < devices, "finding a discrete GPU");
    check(hipSetDevice(use) == hipSuccess, "hipSetDevice");
    std::printf("%s (%s), n = %d, %d-bit row offsets\n", device.name, device.gcnArchName, n,
                wide ? 64 : 32);
    return wide ? run<int64_t>(n, compute) : run<int32_t>(n, compute);
}
