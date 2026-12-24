#include "shim.h"
#include "sparse.hip"
int main() {
    unsigned n = 5000; std::vector<T> r(n); fill(r.data(), n); std::vector<double> s(12);
    launch({4,1,1}, 256, [&]{ squares(s.data(), r.data(), n, 1280); });
    double all = 0, tot = 0; for (auto& x : r) all += real_dot(x, x);
    launch({1,1,1}, 256, [&]{ double v = total(s.data(), 0, 4); if (threadIdx.x == 0) tot = v; });
    check(fabs(tot - all) < 1e-3 * all, "sum");
    launch({1,1,1}, 256, [&]{ wide_total(s.data(), 0, 4); });
    return bad;
}
