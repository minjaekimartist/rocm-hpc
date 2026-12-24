#include "shim.h"
#include "sparse.hip"
int main() {
    unsigned n = 5000; std::vector<T> r(n); fill(r.data(), n); std::vector<double> s(12);
    launch({4,1,1}, 256, [&]{ squares(s.data(), r.data(), n, 1280); });
    double all = 0, tot = 0; for (auto& x : r) all += real_dot(x, x);
    launch({1,1,1}, 256, [&]{ double v = total(s.data(), 0, 4); if (threadIdx.x == 0) tot = v; });
    check(fabs(tot - all) < 1e-3 * all, "sum");
    launch({1,1,1}, 256, [&]{ wide_total(s.data(), 0, 4); });
    // Six vectors, the sums of which come from four blocks each.
    std::vector<T> basis(6 * n); fill(basis.data(), 6 * n); std::vector<Wide> sums(24), columns(6), factors(6);
    launch({4,1,1}, 256, [&]{ project(sums.data(), basis.data(), r.data(), 6, 4, n, 1280); });
    launch({6,1,1}, 256, [&]{ finish_project(columns.data(), factors.data(), sums.data(), 0, 4, 0); });
    for (unsigned k = 0; k < 6; k++) {
        Wide right = {}; for (unsigned i = 0; i < n; i++) right += dot(basis[k * n + i], r[i]);
        check(fabs(real(columns[k] - right)) < 1e-3 * all, "project");
    }
    launch({4,1,1}, 256, [&]{ subtract(s.data(), r.data(), basis.data(), factors.data(), 6, n, 1280); });
    return bad;
}
