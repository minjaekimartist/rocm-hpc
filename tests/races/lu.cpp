#include "shim.h"
#define WIDTH 32
#define ROWS 64
#include "lu.hip"
int main() {
    for (int m : {40, 100, 256}) { int n = 32, ld = m + 3; std::vector<T> a(2 * ld * n); fill(a.data(), a.size());
        std::vector<int> p(64), info(2); std::vector<Move> mv(64);
        launch({2,1,1}, m, [&]{ short_panel(a.data(), ld, ld * n, m, n, p.data(), 32, info.data(), 0, mv.data()); });
        double most = 0; for (int j = 0; j < n; j++) for (int i = j + 1; i < m; i++) most = fmax(most, size_of(a[i + j * ld]));
        check(most <= 2.01 && most > 0.3 && !info[0], "panel"); }
    { int m = 300, n = 32, blocks = 5; std::vector<T> a(m * 64); fill(a.data(), a.size());
      std::vector<Found> f(blocks * (n + 1)); std::vector<int> ch(32), open(m), info(1), p(32); std::vector<Move> mv(32);
      for (int k = 0; k <= n; k++) launch({(unsigned)blocks,1,1}, 64, [&]{ tall_step(a.data(), m, 0, m, n, k, f.data(), ch.data(), open.data(), m, info.data(), 0); });
      launch({1,1,1}, 64, [&]{ tall_finish(n, ch.data(), p.data(), 32, 0, mv.data()); });
      check(!info[0], "tall");
      launch({1,1,1}, 64, [&]{ exchange(a.data(), m, 0, 32, n, mv.data(), 32, 0, nullptr, 64); });
      launch({1,1,1}, 64, [&]{ exchange(a.data() + 32 * m, m, 0, 32, n, mv.data(), 32, 0, a.data(), 64); });
      double most = 0; for (int j = 0; j < n; j++) for (int i = j + 1; i < m; i++) most = fmax(most, size_of(a[i + j * m]));
      check(most <= 2.01, "exchange"); }
   
    return bad;
}
