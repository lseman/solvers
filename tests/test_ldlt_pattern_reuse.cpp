#include <cstdlib>
#include <iostream>
#include "linear_system/eigen_interop/ldlt_eigen_interop.h"
#include "linear_system/eigen_interop/supernodal_eigen_interop.h"

template < class Solver, class Convert > void check(Solver& solver, Convert convert, int n) {
    Eigen::MatrixXd A = 4 * Eigen::MatrixXd::Identity(n, n);
    const Eigen::VectorXd expected = Eigen::VectorXd::LinSpaced(n, -1., 2.);
    for (int update = 0; update < 6; ++update) {
        A.setZero();
        A.diagonal().array() = 4. + 0.1 * update;
        for (int i = 0; i + 1 < n; ++i) {
            if (update == 0 || update == 5) {
                if (i % 2)
                    continue; // disconnected two-column blocks
            }
            A(i, i + 1) = A(i + 1, i) = update == 2 ? .4 : .8;
        }
        if (update == 3 || update == 4) {
            for (int i = 0; i < n; ++i)
                for (int j = 0; j < i - 1; ++j)
                    A(i, j) = A(j, i) = .01;
        }
        Eigen::SparseMatrix< double > sparse = A.sparseView();
        // Change storage orientation as well as graph structure.
        if (update == 4)
            sparse = Eigen::SparseMatrix< double >(sparse.triangularView< Eigen::Upper >());
        auto csc = convert(sparse);
        if (update == 0)
            solver.compute(csc);
        else
            solver.factorizeMatrix(csc);
        Eigen::VectorXd rhs = A * expected;
        auto solution = solver.solve(std::vector< double >(rhs.data(), rhs.data() + n));
        Eigen::Map< const Eigen::VectorXd > x(solution.data(), n);
        const double residual = (A * x - rhs).norm() / rhs.norm();
        if (!solver.isFactorized() || !std::isfinite(residual) || residual > 1e-12 ||
            (x - expected).lpNorm< Eigen::Infinity >() > 1e-11) {
            std::cerr << "Pattern reuse failed: n=" << n << " update=" << update
                      << " residual=" << residual << '\n';
            std::exit(EXIT_FAILURE);
        }
    }
}
int main() {
    for (int n : {4, 41}) {
        ldlt::SimplicialLDLT< double, int > simplicial;
        check(simplicial, [](const auto& a) { return ldlt::fromEigenSparse< double, int >(a); }, n);
        for (bool frontal : {false, true}) {
            supernodal::SupernodalLDLT< double, int > solver;
            solver.setSupernodalFactorization(frontal);
            check(solver, [](const auto& a) { return supernodal::eigen_to_csc(a); }, n);
        }
    }
}
