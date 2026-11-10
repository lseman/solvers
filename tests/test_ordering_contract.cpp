#include <cstdlib>
#include "linear_system/common/ordering.h"
#include "linear_system/eigen_interop/schur_frontal_eigen_interop.h"

int main() {
    constexpr int n = 36;
    CSR graph;
    graph.n = n;
    graph.indptr = {0};
    std::vector< std::pair< int32_t, int32_t > > edges;
    Eigen::MatrixXd A = Eigen::MatrixXd::Zero(n, n);
    for (int i = 0; i < n; ++i) {
        A(i, i) = 5.;
        for (int j = 0; j < n; ++j)
            if (i != j &&
                (std::abs(i - j) == 1 || (std::abs(i - j) == 6 && std::min(i, j) % 3 == 0))) {
                graph.indices.push_back(j);
                edges.emplace_back(i, j);
                A(i, j) = -.25;
            }
        graph.indptr.push_back(graph.indices.size());
    }
    AMDReorderingArray amd;
    auto native = amd.amd_order(graph, true);
    auto wrapped = linsys::amd_ordering(n, edges);
    for (int position = 0; position < n; ++position)
        if (wrapped[native[position]] != position)
            return EXIT_FAILURE;
    Eigen::VectorXd expected = Eigen::VectorXd::LinSpaced(n, -1., 2.);
    Eigen::VectorXd rhs = A * expected;
    for (int triangle : {0, 1, 2}) {
        Eigen::MatrixXd stored = A;
        if (triangle == 1)
            stored.triangularView< Eigen::StrictlyLower >().setZero();
        if (triangle == 2)
            stored.triangularView< Eigen::StrictlyUpper >().setZero();
        Eigen::SparseMatrix< double > sparse = stored.sparseView();
        auto factors = schur_frontal::factor_frontal(sparse);
        auto result =
            schur_frontal::solve(factors, std::vector< double >(rhs.data(), rhs.data() + n));
        Eigen::Map< const Eigen::VectorXd > x(result.data(), n);
        if ((A * x - rhs).lpNorm< Eigen::Infinity >() > 1e-11)
            return EXIT_FAILURE;
    }
}
