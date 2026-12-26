#include <cmath>
#include <cstdlib>
#include <iostream>
#include "linear_system/eigen_interop/supernodal_eigen_interop.h"

int main() {
    // Tall fronts should use simplicial elimination automatically, while
    // dense blocks with short update tails should retain the supernodal path.
    // Check policy overrides and residuals, not machine-dependent timings.
    for (bool banded : {false, true}) {
        constexpr int n = 240;
        Eigen::MatrixXd matrix = Eigen::MatrixXd::Zero(n, n);
        for (int j = 0; j < n; ++j) {
            for (int i = j + 1; i < n; ++i) {
                if ((banded && i - j <= 40) ||
                    (!banded && (i / 24 == j / 24 || i == n - 1))) {
                    matrix(i, j) = matrix(j, i) = -0.01;
                    matrix(i, i) += 0.01;
                    matrix(j, j) += 0.01;
                }
            }
            matrix(j, j) += 1.;
        }
        Eigen::SparseMatrix<double> sparse = matrix.sparseView();
        auto csc = supernodal::eigen_to_csc<double, int>(sparse);
        using Solver = supernodal::SupernodalLDLT<double, int>;
        Solver automatic;
        automatic.compute(csc);
        if (automatic.isSupernodal() == banded) {
            std::cerr << "Unexpected automatic backend for banded=" << banded << '\n';
            return EXIT_FAILURE;
        }
        for (auto policy : {Solver::BackendPolicy::Automatic,
                            Solver::BackendPolicy::ForceSimplicial,
                            Solver::BackendPolicy::ForceSupernodal}) {
            Solver solver;
            solver.setBackendPolicy(policy);
            solver.compute(csc);
            if ((policy == Solver::BackendPolicy::ForceSupernodal && !solver.isSupernodal()) ||
                (policy == Solver::BackendPolicy::ForceSimplicial && solver.isSupernodal()))
                return EXIT_FAILURE;
            Eigen::VectorXd rhs = Eigen::VectorXd::LinSpaced(n, 0.5, 1.5);
            auto x = supernodal::solveEigen(solver, rhs);
            if ((sparse * x - rhs).norm() / rhs.norm() > 1e-12)
                return EXIT_FAILURE;

            // Reuse the symbolic structure after changing the diagonal.
            // This also exercises rectangular fronts with reused workspaces.
            auto changed = sparse;
            changed.diagonal().array() += 0.5;
            solver.refactorizeSamePattern(supernodal::eigen_to_csc<double, int>(changed));
            const auto updated = supernodal::solveEigen(solver, rhs);
            if (!updated.allFinite() || (changed * updated - rhs).norm() / rhs.norm() > 1e-12)
                return EXIT_FAILURE;
        }
    }
    int frontal_cases = 0;
    double worst_residual = 0.0, worst_reconstruction = 0.0;
    for (int n : {12, 21, 50}) {
        for (int pattern : {0, 1, 2, 3}) {
            for (bool indefinite : {false, true}) {
                Eigen::MatrixXd A = Eigen::MatrixXd::Zero(n, n);
                for (int i = 0; i < n; ++i) {
                    A(i, i) = (indefinite && i % 2 ? -1.0 : 1.0) * (n + 2 + 0.1 * i);
                    for (int j = 0; j < i; ++j) {
                        if (pattern == 1 || (pattern == 0 && i - j <= 2) ||
                            (pattern == 2 && j == 0) ||
                            (pattern == 3 && (17 * i + 13 * j) % 7 == 0))
                            A(i, j) = A(j, i) = 0.2 + 0.01 * ((i + 3 * j) % 11);
                    }
                }
                Eigen::VectorXd expected = Eigen::VectorXd::LinSpaced(n, -1., 2.);
                Eigen::VectorXd b = A * expected;
                for (int storage : {0, 1, 2}) {
                    Eigen::MatrixXd stored = A;
                    if (storage == 1)
                        stored.triangularView< Eigen::StrictlyLower >().setZero();
                    if (storage == 2)
                        stored.triangularView< Eigen::StrictlyUpper >().setZero();
                    Eigen::SparseMatrix< double > sparse = stored.sparseView();
                    for (bool frontal : {false, true}) {
                        supernodal::SupernodalLDLT< double, int > solver;
                        solver.setSupernodalFactorization(frontal);
                        supernodal::computeEigen(solver, sparse);
                        if (frontal && solver.isSupernodal())
                            ++frontal_cases;
                        Eigen::VectorXd x = supernodal::solveEigen(solver, b);
                        const double residual = (A * x - b).norm() / b.norm();
                        const auto& f = solver.factors();
                        Eigen::MatrixXd L = Eigen::MatrixXd::Identity(n, n);
                        for (int j = 0; j < n; ++j)
                            for (int p = f.Lp[j]; p < f.Lp[j + 1]; ++p)
                                L(f.Li[p], j) = f.Lx[p];
                        Eigen::VectorXd D = Eigen::Map< const Eigen::VectorXd >(f.D.data(), n);
                        Eigen::MatrixXd permuted(n, n);
                        for (int i = 0; i < n; ++i)
                            for (int j = 0; j < n; ++j)
                                permuted(i, j) = A(solver.permutation().iperm[i], solver.permutation().iperm[j]);
                        const double reconstruction =
                            (L * D.asDiagonal() * L.transpose() - permuted).norm() / A.norm();
                        worst_residual = std::max(worst_residual, residual);
                        worst_reconstruction = std::max(worst_reconstruction, reconstruction);
                        if (!std::isfinite(residual) || residual > 1e-12 ||
                            !std::isfinite(reconstruction) || reconstruction > 1e-12) {
                            std::cerr << "n=" << n << " pattern=" << pattern
                                      << " indefinite=" << indefinite << " storage=" << storage
                                      << " frontal=" << frontal << " residual=" << residual
                                      << " reconstruction=" << reconstruction << '\n';
                            return EXIT_FAILURE;
                        }
                    }
                }
            }
        }
    }
    if (!frontal_cases)
        return EXIT_FAILURE;
    std::cout << "Frontal cases: " << frontal_cases << "; worst solve residual: " << worst_residual
              << "; worst reconstruction: " << worst_reconstruction << '\n';
}
