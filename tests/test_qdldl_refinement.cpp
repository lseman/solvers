#include <cmath>
#include <cstdlib>
#include <iostream>
#include "linear_system/qdldl/qdldl.h"

template < class T >
long double independent_residual(const linsys::SparseCSC< T, int >& A, const std::vector< T >& x,
                                 const std::vector< T >& b) {
    std::vector< long double > dense(A.n * A.n, 0);
    for (int j = 0; j < A.n; ++j)
        for (int p = A.Ap[j]; p < A.Ap[j + 1]; ++p)
            dense[A.Ai[p] * A.n + j] = dense[j * A.n + A.Ai[p]] = A.Ax[p];
    long double norm = 0;
    for (int i = 0; i < A.n; ++i) {
        long double r = b[i];
        for (int j = 0; j < A.n; ++j)
            r -= dense[i * A.n + j] * x[j];
        norm = std::max(norm, std::abs(r));
    }
    return norm;
}

template < class T > void check(int n, bool ordered) {
    linsys::SparseCSC< T, int > A;
    A.n = n;
    A.Ap.push_back(0);
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i <= j; ++i) {
            A.Ai.push_back(i);
            A.Ax.push_back(T(1) / T(i + j + 1));
        }
        A.Ap.push_back(static_cast< int >(A.Ai.size()));
    }
    std::vector< int > permutation(n);
    for (int i = 0; i < n; ++i)
        permutation[i] = (i + 1) % n;
    auto ord = qdldl23::Ordering< int >::from_perm(permutation);
    auto permuted = ordered ? qdldl23::permute_symmetric_upper(A, ord) : A;
    auto symbolic = qdldl23::analyze_fast(permuted);
    auto F = qdldl23::refactorize(permuted, symbolic);
    std::vector< T > b(n, T(1)), x = b;
    if (ordered)
        qdldl23::solve_with_ordering(F, ord, x.data());
    else
        qdldl23::solve(F, x.data());
    auto before = independent_residual(A, x, b);
    qdldl23::refine(A, F, x.data(), b.data(), 10, ordered ? &ord : nullptr);
    auto after = independent_residual(A, x, b);
    // Independent dense summation and sparse summation can differ in their
    // final wide-precision rounding, but not by a working-precision residual.
    const auto rounding = 64 * std::numeric_limits< long double >::epsilon();
    if (!std::isfinite(after) || after > before + rounding) {
        std::cerr << "Refinement worsened residual: " << before << " -> " << after << '\n';
        std::exit(EXIT_FAILURE);
    }
    // Starting from a deliberately inaccurate iterate must produce a correction.
    x.assign(n, T(0));
    before = independent_residual(A, x, b);
    qdldl23::refine(A, F, x.data(), b.data(), 2, ordered ? &ord : nullptr);
    after = independent_residual(A, x, b);
    if (!(after < before * 0.01L))
        std::exit(EXIT_FAILURE);
}

int main() {
    for (int n : {3, 4, 5, 6, 7, 8})
        for (bool ordered : {false, true}) {
            check< float >(n, ordered);
            check< double >(n, ordered);
        }
}
