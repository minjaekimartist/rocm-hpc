typedef float REAL;
#include "shim.h"
#define TYPE 0
#define PER 1
#include "nn.hip"
int main() {
    unsigned rows = 3, len = 600; std::vector<float> x(rows * len), y(x), dy(x), s(len, 1), st(2 * rows), l(rows + 1), q(len, 1); fill(x.data(), x.size()); fill(dy.data(), dy.size());
    std::vector<unsigned> t{5, 700000, 7}; t[1] = 9; Step steps[3] = {{10, 2}, {0, 1}, {500, 3}};
    auto go = [&](unsigned b, auto f) { launch({b,1,1}, 256, f); };
    go(rows, [&]{ rms_norm(y.data(), x.data(), s.data(), len, 1e-5f); });
    go(rows, [&]{ norm_backward(y.data(), st.data(), dy.data(), x.data(), s.data(), len, 1, len, 1, 1e-5f, 1); });
    go(rows, [&]{ head_norm(y.data(), x.data(), q.data(), q.data(), len, 1, 1, 1e-5f); });
    go(rows, [&]{ head_norm_backward(y.data(), st.data(), dy.data(), x.data(), q.data(), q.data(), len, 1, 1, 1e-5f); });
    go(3, [&]{ channel_grads(y.data(), y.data() + 9, dy.data(), x.data(), st.data(), 1, 3, 600, 3); });
    go(len / 16 + 1, [&]{ feature_grads(y.data(), y.data() + len, dy.data(), x.data(), st.data(), rows, len, 3, 0, 3); });
    go(1, [&]{ count_targets(l.data(), t.data(), rows); });
    go(rows, [&]{ cross_entropy(l.data(), y.data(), x.data(), t.data(), rows, len, 1); });
    float loss = 0; go(1, [&]{ mean_loss(&loss, l.data(), rows); }); check(loss > 5 && loss < 8, "loss");
    go(2, [&]{ square_sums(l.data(), 0, x.data(), rows * len); }); go(1, [&]{ clip_factor(&loss, l.data(), 2, 1, 1); });
    auto z = x; go(rows, [&]{ attention_softmax(z.data(), z.data(), len, 3); });
    double sum = 0; for (unsigned i = 0; i < len; i++) sum += z[i]; check(fabs(sum - 1) < 1e-4, "softmax");
    go(rows, [&]{ attention_softmax_backward(dy.data(), dy.data(), z.data(), len); });
    z = x; go(3, [&]{ softmax_per_text(z.data(), len, 1, 1, steps); });
   
    return bad;
}
