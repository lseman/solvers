#include <cstdlib>
#include <set>
#include <tuple>
#include "linear_system/common/ordering.h"
#include "linear_system/eigen_interop/schur_frontal_eigen_interop.h"

// Check every pivot against explicit clique formation on a grid with a hub.
// The graph has distinct neighborhoods, so all group weights are one.
static bool checkMinimumDegree() {
    constexpr int side = 8, hub = side * side, n = hub + 1;
    std::vector< std::set< int > > rows(n);
    auto connect = [&](int i, int j) {
        rows[i].insert(j);
        rows[j].insert(i);
    };
    for (int i = 0; i < hub; ++i) {
        connect(i, hub);
        if (i % side)
            connect(i, i - 1);
        if (i >= side)
            connect(i, i - side);
    }
    CSR graph;
    graph.n = n;
    graph.indptr = {0};
    std::vector< size_t > initial;
    for (const auto& row : rows) {
        initial.push_back(row.size());
        graph.indices.insert(graph.indices.end(), row.begin(), row.end());
        graph.indptr.push_back(static_cast< int >(graph.indices.size()));
    }
    AMDReorderingArray amd(true, 0); // Disable dense postponement for the reference.
    std::set< int > remaining;
    for (int i = 0; i < n; ++i)
        remaining.insert(i);
    auto key = [&](int i) { return std::tuple(rows[i].size(), initial[i], i); };
    for (int pivot : amd.amd_order(graph)) {
        if (!remaining.erase(pivot))
            return false;
        for (int i : remaining)
            if (key(i) < key(pivot))
                return false;
        for (int i : rows[pivot]) {
            rows[i].erase(pivot);
            for (int j : rows[pivot])
                if (i != j)
                    rows[i].insert(j);
        }
    }
    return remaining.empty();
}

// Duplicate and one-sided edges must produce two weighted twin groups.
// Removing {0,1} lowers the degree of 2 from four to two. Breaking that
// tie by initial degree then chooses {3,4} before 5 and finally 2.
static bool checkGroupedNeighbors() {
    CSR graph;
    graph.n = 6;
    graph.indptr = {0, 2, 3, 5, 6, 7, 7};
    graph.indices = {2, 2, 2, 4, 3, 5, 5};
    AMDReorderingArray amd(true, 0);
    const auto [order, stats] = amd.compute_fill_reducing_permutation(graph);
    return stats.coalesced_variables == 2 &&
           order == std::vector< i32 >{0, 1, 3, 4, 5, 2};
}

int main() {
    if (!checkMinimumDegree() || !checkGroupedNeighbors())
        return EXIT_FAILURE;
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
