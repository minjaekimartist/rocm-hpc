// Runs GPU kernels on the CPU, with a thread for each of theirs, so that ThreadSanitizer can find
// missing synchronization. See `../portable.rs`.
#pragma once
#include <barrier>
#include <thread>
#include <vector>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <algorithm>
#include <atomic>
#define __global__
#define __device__
#define __launch_bounds__(x)
#define __shared__ static
struct Dim { unsigned x, y, z; };
thread_local Dim threadIdx, blockIdx; Dim blockDim, gridDim; std::barrier<>* bar;
#define __syncthreads() bar->arrive_and_wait()
using std::min; using std::max; using std::isfinite; using std::isnan;
inline unsigned min(unsigned a, unsigned b) { return a < b ? a : b; }
inline float __uint_as_float(unsigned u) { float f; memcpy(&f,&u,4); return f; }
inline unsigned __float_as_uint(float u) { unsigned f; memcpy(&f,&u,4); return f; }
inline float cospif(float x){return cosf(x*3.14159265f);} inline float sinpif(float x){return sinf(x*3.14159265f);}
inline void atomicMax(unsigned long long* p, unsigned long long v){ std::atomic_ref<unsigned long long> a(*p); auto old = a.load(); while (old < v && !a.compare_exchange_weak(old, v)) {} }
inline void atomicAdd(float* p, float v){ std::atomic_ref<float>(*p).fetch_add(v); }
// Blocks one after the other: their static memory would be shared otherwise.
void launch(Dim grid, unsigned size, std::function<void()> f) {
    gridDim = grid; blockDim = {size,1,1}; std::barrier<> b(size); bar = &b;
    std::vector<std::thread> t;
    for (unsigned i = 0; i < size; i++) t.emplace_back([&, i] {
        threadIdx = {i,0,0};
        for (unsigned y = 0; y < grid.y; y++) for (unsigned x = 0; x < grid.x; x++) { blockIdx = {x,y,0}; f(); b.arrive_and_wait(); }
    });
    for (auto& x : t) x.join();
}
unsigned long long st = 1; double rnd() { st = st * 6364136223846793005ull + 1442695040888963407ull; return (double)(st >> 11) / (1ull << 52) - 1; }
template <class V> void fill(V* p, size_t n) { for (size_t i = 0; i < n * sizeof(V) / sizeof(REAL); i++) ((REAL*)p)[i] = rnd(); }
int bad = 0;
void check(bool ok, const char* what) {
    if (ok) return;
    printf("wrong result: %s\n", what);
    bad = 1;
}
