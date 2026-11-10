#include <cmath>
#include <cstdlib>
#include <iostream>
#include "linear_system/eigen_interop/supernodal_eigen_interop.h"

int main() {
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
