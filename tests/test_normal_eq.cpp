#include <iostream>
#include "ipm/normal_eq_ldlt.h"

int main() {
    Eigen::MatrixXd dense(4, 6);
    dense << 1, 0, 2, 0, 0, 1, 0, 3, 1, 0, 0, 0, 1, 0, 0, 4, 0, 0, 0, 1, 0, 0, 2, 1;
    Eigen::SparseMatrix< double > a = dense.sparseView();
    ipm::NormalEqLDLT solver;
    solver.analyzePattern(a);
    std::vector< double > theta(6), regP(6, 0.01), regD(4, 0.02), rhsD(6), rhsP(4);
    std::iota(rhsD.begin(), rhsD.end(), 1.0);
    std::iota(rhsP.begin(), rhsP.end(), -2.0);
    for (int iteration = 0; iteration < 5; ++iteration) {
        for (int j = 0; j < 6; ++j)
            theta[j] = 0.5 + j + iteration;
        solver.factorize(theta, regP, regD);
        auto [dx, dy] = solver.solve(rhsD, rhsP);
        Eigen::Map< const Eigen::VectorXd > x(dx.data(), dx.size()), y(dy.data(), dy.size());
        Eigen::Map< const Eigen::VectorXd > rd(rhsD.data(), rhsD.size()),
            rp(rhsP.data(), rhsP.size());
        Eigen::VectorXd d(6);
        for (int j = 0; j < 6; ++j)
            d[j] = theta[j] + regP[j];
        if ((-(d.asDiagonal() * x) + dense.transpose() * y - rd).norm() > 1e-9 ||
            (dense * x + 0.02 * y - rp).norm() > 1e-9)
            throw std::runtime_error("normal-equation augmented residual too large");
    }
    std::cout << "normal-equation reuse tests passed\n";
}
