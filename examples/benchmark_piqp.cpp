// Seeded planted-optimum QPs. Reports n, median solve seconds (7 repeats),
// iterations, status, and maximum solution error. Setup is excluded from timing.
// Compile from the repository root; see examples/README.md.
#include <algorithm>
#include <chrono>
#include <iostream>
#include <random>
#include "qp/piqp.h"
int main() {
    for (int n : {60, 120, 240}) {
        const int m = 2 * n, p = n / 10;
        std::mt19937 rng(2026);
        std::normal_distribution< double > normal;
        auto matrix = [&](int r, int c) {
            Eigen::MatrixXd a(r, c);
            for (int j = 0; j < c; ++j)
                for (int i = 0; i < r; ++i)
                    a(i, j) = normal(rng);
            return a;
        };
        Eigen::MatrixXd M = matrix(n, n), P = M.transpose() * M + Eigen::MatrixXd::Identity(n, n),
                        A = matrix(p, n), G = matrix(m, n);
        Eigen::VectorXd target = matrix(n, 1), y = matrix(p, 1), z = Eigen::VectorXd::Zero(m),
                        slack = Eigen::VectorXd::Ones(m);
        z.head(m / 3).setOnes();
        slack.head(m / 3).setZero();
        Eigen::VectorXd q = -P * target - A.transpose() * y - G.transpose() * z, b = A * target,
                        h = G * target + slack;
        piqp::PIQPSettings settings;
        settings.eps_abs = settings.eps_rel = 1e-8;
        std::vector< double > times;
        piqp::PIQPResult result;
        for (int repeat = 0; repeat < 7; ++repeat) {
            piqp::piqp_solver solver(settings);
            solver.setup(P.sparseView(), q, piqp::SparseMatrix(A.sparseView()), b,
                         piqp::SparseMatrix(G.sparseView()), h);
            const auto start = std::chrono::steady_clock::now();
            result = solver.solve();
            times.push_back(
                std::chrono::duration< double >(std::chrono::steady_clock::now() - start).count());
        }
        std::sort(times.begin(), times.end());
        std::cout << n << "," << times[3] << "," << result.iterations << "," << result.status << ","
                  << (result.x - target).lpNorm< Eigen::Infinity >() << "\n";
        const double stationarity =
            (P * result.x + q + A.transpose() * result.y + G.transpose() * result.z)
                .lpNorm< Eigen::Infinity >();
        const double equality = (A * result.x - b).lpNorm< Eigen::Infinity >();
        const double inequality = (G * result.x - h).maxCoeff();
        if (result.status != "solved" || !result.x.allFinite() ||
            (result.x - target).lpNorm< Eigen::Infinity >() > 1e-5 || stationarity > 1e-5 ||
            equality > 1e-5 || inequality > 1e-5)
            return 1;
    }
}
