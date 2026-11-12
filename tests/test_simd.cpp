#include "linear_system/common/trisolve.h"

#include <cmath>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <vector>

void check(double actual, double expected) {
    if (!std::isfinite(actual) ||
        std::abs(actual - expected) > 1e-11 * std::max(1.0, std::abs(expected)))
        throw std::runtime_error("SIMD result differs from scalar reference");
}

int main() {
    for (size_t n = 0; n <= 41; ++n) {
        for (size_t stride : {size_t(1), size_t(3), size_t(7)}) {
            std::vector< double > a(n * stride + 1), b(a.size());
            for (size_t i = 0; i < a.size(); ++i) {
                a[i] = 0.125 * static_cast< double >(i + 1);
                b[i] = std::sin(static_cast< double >(i));
            }
            double expected = 0;
            for (size_t i = 0; i < n; ++i)
                expected += a[i * stride] * b[i * stride];
            check(ldlt::simd_strided_dot(a.data(), b.data(), n, stride), expected);
        }
        std::vector< int32_t > indices(n);
        std::vector< double > src(n), out(n, -5), expected(n, -5);
        for (size_t i = 0; i < n; ++i) {
            src[i] = 0.25 * static_cast< double >(i + 1);
            indices[i] = static_cast< int32_t >(n - 1 - i);
        }
        ldlt::simd_gather_permute(src.data(), indices.data(), out.data(), n);
        for (size_t i = 0; i < n; ++i)
            check(out[i], src[indices[i]]);
        std::fill(out.begin(), out.end(), -5);
        for (size_t i = 0; i < n; ++i) {
            if (i % 5 == 1)
                indices[i] = -1;
            if (indices[i] >= 0)
                expected[indices[i]] = src[i];
        }
        ldlt::simd_scatter_masked(out.data(), src.data(), indices.data(), n);
        for (size_t i = 0; i < n; ++i)
            check(out[i], expected[i]);
        std::fill(out.begin(), out.end(), 3.0);
        expected = out;
        for (size_t i = 0; i < n; ++i)
            if (indices[i] >= 0)
                expected[indices[i]] -= 0.75 * src[i];
        ldlt::simd_sparse_macc(out.data(), indices.data(), src.data(), n, 0.75);
        for (size_t i = 0; i < n; ++i)
            check(out[i], expected[i]);
    }
    // Long and short triangular columns exercise vector widths and tails.
    for (int n = 1; n < 42; ++n) {
        std::vector< int > lp(n + 1), li;
        std::vector< double > lx, forward(n, 1), backward(n, 1);
        for (int j = 0; j < n; ++j) {
            for (int i = j + 1; i < n; ++i) {
                const double v = 0.01 * (i + j + 1);
                li.push_back(i);
                lx.push_back(v);
                forward[i] += v;
                backward[j] += v;
            }
            lp[j + 1] = static_cast< int >(li.size());
        }
        linsys::lsolve_unit(n, lp.data(), li.data(), lx.data(), forward.data());
        linsys::ltsolve_unit(n, lp.data(), li.data(), lx.data(), backward.data());
        for (int i = 0; i < n; ++i) {
            check(forward[i], 1);
            check(backward[i], 1);
        }
    }
    std::cout << "SIMD kernel tests passed\n";
}
