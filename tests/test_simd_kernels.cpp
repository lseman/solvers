#include <cmath>
#include <cstdlib>
#include <vector>
#include "linear_system/common/trisolve.h"

void require(bool ok) {
    if (!ok)
        std::exit(EXIT_FAILURE);
}
template < class Scalar > void checkBackwardOverflow() {
    for (int count : {1, 2, 8, 9, 17}) {
        std::vector< int32_t > lp(count + 2, count), li(count);
        std::vector< Scalar > lx(count, Scalar(0)), x(count + 1, Scalar(1.5e308));
        lp[0] = 0;
        lx[0] = Scalar(1.5);
        for (int i = 0; i < count; ++i)
            li[i] = i + 1;
        linsys::ltsolve_unit(count + 1, lp.data(), li.data(), lx.data(), x.data());
        require(std::isfinite(x[0]));
        require(std::abs(x[0] / Scalar(1e308) + Scalar(.75)) < Scalar(1e-14));
        // Opposite-sign terms cancel after a partial sum exceeds the range.
        if (count < 2)
            continue;
        std::fill(x.begin(), x.end(), Scalar(1e308));
        x[0] = Scalar(-1e308);
        lx[1] = Scalar(-1.5);
        linsys::ltsolve_unit(count + 1, lp.data(), li.data(), lx.data(), x.data());
        require(std::isfinite(x[0]));
        require(std::abs(x[0] / Scalar(1e308) + Scalar(1)) < Scalar(1e-14));
    }
}

void checkForwardOverflow() {
    for (int count : {1, 2, 4, 8, 9, 17}) {
        for (double sign : {-1., 1.}) {
            std::vector< int32_t > lp(count + 2, count), li(count);
            std::vector< double > lx(count, 1.5), x(count + 1, sign * 1.5e308);
            lp[0] = 0;
            for (int i = 0; i < count; ++i)
                li[i] = i + 1;
            linsys::lsolve_unit(count + 1, lp.data(), li.data(), lx.data(), x.data());
            for (int i = 1; i <= count; ++i) {
                require(std::isfinite(x[i]));
                require(std::abs(x[i] / 1e308 + sign * .75) < 1e-14);
            }
        }
    }
}

template < class Scalar, class Index > void checkTypedTriangularSolves() {
    const Scalar large = std::numeric_limits< Scalar >::max() * Scalar(.875);
    const Scalar tolerance = 16 * std::numeric_limits< Scalar >::epsilon();
    for (Scalar sign : {Scalar(-1), Scalar(1)}) {
        const Index lp[] = {0, 1, 1};
        const Index li[] = {1};
        const Scalar lx[] = {Scalar(1.5)};
        Scalar x[] = {sign * large, sign * large};
        linsys::lsolve_unit(Index(2), lp, li, lx, x);
        require(std::isfinite(x[1]));
        require(std::abs(x[1] / large + sign * Scalar(.5)) < tolerance);
        x[0] = x[1] = sign * large;
        linsys::ltsolve_unit(Index(2), lp, li, lx, x);
        require(std::isfinite(x[0]));
        require(std::abs(x[0] / large + sign * Scalar(.5)) < tolerance);
    }
    // An ordinary 3x3 solve with an independently planted solution.
    const Index lp[] = {0, 2, 3, 3};
    const Index li[] = {1, 2, 2};
    const Scalar lx[] = {Scalar(.25), Scalar(-.5), Scalar(.75)};
    Scalar rhs[] = {Scalar(1), Scalar(2.25), Scalar(4)};
    linsys::lsolve_unit(Index(3), lp, li, lx, rhs);
    for (int i = 0; i < 3; ++i)
        require(std::abs(rhs[i] - Scalar(i + 1)) < tolerance);
    Scalar transposed_rhs[] = {Scalar(0), Scalar(4.25), Scalar(3)};
    linsys::ltsolve_unit(Index(3), lp, li, lx, transposed_rhs);
    for (int i = 0; i < 3; ++i)
        require(std::abs(transposed_rhs[i] - Scalar(i + 1)) < tolerance);
}

int main() {
    checkTypedTriangularSolves< float, int32_t >();
    checkTypedTriangularSolves< float, int64_t >();
    checkTypedTriangularSolves< double, int32_t >();
    checkTypedTriangularSolves< double, int64_t >();
    checkBackwardOverflow< double >();
    checkForwardOverflow();
    for (int n = 0; n < 40; ++n) {
        std::vector< double > a(200), b(200);
        for (int i = 0; i < 200; ++i) {
            a[i] = .25 * i - 3.;
            b[i] = .5 * i + 1.;
        }
        for (size_t stride : {size_t(1), size_t(3), size_t(5)}) {
            double expected = 0;
            for (int i = 0; i < n; ++i)
                expected += a[i * stride] * b[i * stride];
            require(std::abs(ldlt::simd_strided_dot(a.data(), b.data(), n, stride) - expected) <
                    1e-10);
        }
        std::vector< int32_t > indices(n);
        std::vector< double > out(200, -1.);
        for (int i = 0; i < n; ++i)
            indices[i] = n - 1 - i;
        ldlt::simd_gather_permute(a.data(), indices.data(), out.data(), n);
        for (int i = 0; i < n; ++i)
            require(out[i] == a[indices[i]]);
        if (n > 2)
            indices[2] = -1;
        std::fill(out.begin(), out.end(), -1.);
        ldlt::simd_scatter_masked(out.data(), a.data(), indices.data(), n);
        for (int i = 0; i < n; ++i)
            if (indices[i] >= 0)
                require(out[indices[i]] == a[i]);
        std::vector< double > values(n), targets(n), reference(n);
        std::vector< int32_t > rows(n);
        for (int i = 0; i < n; ++i) {
            values[i] = .25 * i - 2.;
            targets[i] = reference[i] = .5 * i + 1.;
            rows[i] = i;
        }
        if (n > 2)
            rows[2] = -1;
        for (int i = 0; i < n; ++i)
            if (rows[i] >= 0)
                reference[rows[i]] -= 1.5 * values[i];
        ldlt::simd_sparse_macc(targets.data(), rows.data(), values.data(), n, 1.5);
        require(targets == reference);
        reference = targets;
        for (int i = 0; i < n; ++i)
            reference[i] -= .5 * values[i];
        ldlt::simd_dense_axpy(targets.data(), .5, values.data(), n);
        require(targets == reference);
        for (int i = 0; i < n; ++i)
            reference[i] *= values[i];
        ldlt::simd_scale_array(targets.data(), values.data(), n);
        require(targets == reference);
        // A single long column exercises every vector lane plus scalar tails.
        std::vector< int32_t > lp(n + 2, n), li(n);
        std::vector< double > lx(n), x(n + 1, 1.);
        lp[0] = 0;
        double sum = 0.;
        for (int i = 0; i < n; ++i) {
            li[i] = i + 1;
            lx[i] = .125 * (i + 1);
            sum += lx[i];
        }
        x[0] = sum + 2.;
        linsys::ltsolve_unit(n + 1, lp.data(), li.data(), lx.data(), x.data());
        require(x[0] == 2.);
    }
}
