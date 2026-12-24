#include "shim.h"
#define WIDTH 32
#define BLOCK 64
#include "general.hip"
int main() {
    int n = 130; std::vector<T> a(n * n); fill(a.data(), a.size());
    std::vector<double> sums(2 * 3 * 192);
    launch({3,3,1}, 64, [&]{ tile_sums(a.data(), n, n, 3, sums.data()); });
    std::vector<T> t(32*32), x(32), tau(1), row(32); fill(x.data(), 32); fill(tau.data(), 1); fill(row.data(), 32);
    for (int k = 0; k < 32; k++) { launch({1,1,1}, 32, [&]{ times_t(t.data(), x.data(), k); }); launch({1,1,1}, 32, [&]{ add_to_t(t.data(), x.data(), tau.data(), k, row.data(), 1); }); }
    // Triangular, with some 2x2 blocks if real
    std::vector<C> v(n); for (int j = 0; j < n; j++) for (int i = j + 1; i < n; i++) a[i + j * n] = T(0);
#ifdef COMPLEX
    for (int i = 0; i < n; i++) v[i] = a[i + i * n];
#else
    for (int i = 0; i < n; i++) { v[i] = C(a[i + i * n]); if (i % 3 == 1 && i + 1 < n) { a[i+1+(i+1)*n] = a[i+i*n]; a[i+(i+1)*n] = 0.5; a[i+1+i*n] = -0.5; v[i].im = 0.5; v[i+1] = C(a[i+i*n], -0.5); i++; } }
#endif
    std::vector<T> q(n * n);
    for (int end = n; end > 0;) { int first = end > 64 ? end - 64 : 0; if (v[first].im < 0 && sizeof(T) == sizeof(REAL)) first++;
        launch({(unsigned)(n - first),1,1}, 64, [&]{ solve_vectors(&a[first + first * n], n, end - first, &q[first * n], n, first, &v[first]); });
        for (int j = first; j < n; j++) for (int i = 0; i < first; i++) for (int k = first; k < end; k++) q[i + j * n] = q[i + j * n] - a[i + k * n] * q[k + j * n];
        end = first; }
    std::vector<int> pw(n); std::vector<C> out(n * n);
    launch({(unsigned)n,1,1}, 256, [&]{ finish_vectors(q.data(), n, n, pw.data(), v.data(), out.data()); });
    double worst = 0; for (int j = 0; j < n; j++) for (int i = 0; i < n; i++) { C s = -(v[j] * out[i + j * n]); for (int k = 0; k < n; k++) s = s + C(a[i + k * n]) * out[k + j * n]; worst = fmax(worst, size_of(s)); }
    check(worst < 1e-11, "vectors");
    return bad;
}
