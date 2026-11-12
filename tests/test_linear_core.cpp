#include "linear_system/eigen_interop/ldlt_bk_eigen_interop.h"
#include "linear_system/eigen_interop/supernodal_eigen_interop.h"
#include "linear_system/ldlt/ldlt.h"
#include "linear_system/ldlt/ldlt_bk.h"

#include <atomic>
#include <cstdlib>
#include <iostream>
#include <new>
#include <thread>
#include "linear_system/qdldl/qdldl.h"

namespace {
std::atomic< size_t > allocations{0};
void require(bool condition, const char* message) {
    if (!condition)
        throw std::runtime_error(message);
}
template < typename Fn > void rejects(Fn&& fn) {
    bool caught = false;
    try {
        fn();
    } catch (const std::exception&) {
        caught = true;
    }
    require(caught, "expected rejection");
}
using CSC = linsys::SparseCSC< double, int >;

CSC encode(const Eigen::MatrixXd& a, int triangle, bool duplicates = false) {
    CSC out;
    out.n = static_cast< int >(a.rows());
    out.Ap.push_back(0);
    for (int j = 0; j < out.n; ++j) {
        // Unsorted columns and duplicates are intentional.
        for (int i = out.n - 1; i >= 0; --i) {
            if ((triangle < 0 && i > j) || (triangle > 0 && i < j) || a(i, j) == 0)
                continue;
            out.Ai.push_back(i);
            out.Ax.push_back(duplicates ? a(i, j) * 0.25 : a(i, j));
            if (duplicates) {
                out.Ai.push_back(i);
                out.Ax.push_back(a(i, j) * 0.75);
            }
        }
        out.Ap.push_back(static_cast< int >(out.Ai.size()));
    }
    return out;
}
void residual(const Eigen::MatrixXd& a, const std::vector< double >& x,
              const std::vector< double >& b) {
    const Eigen::Map< const Eigen::VectorXd > xv(x.data(), x.size()), bv(b.data(), b.size());
    require((a * xv - bv).norm() / std::max(1.0, bv.norm()) < 1e-10, "solve residual too large");
}
} // namespace
void* operator new(std::size_t n) {
    allocations.fetch_add(1, std::memory_order_relaxed);
    if (auto* p = std::malloc(n ? n : 1))
        return p;
    throw std::bad_alloc();
}
void* operator new[](std::size_t n) {
    return ::operator new(n);
}
void operator delete(void* p) noexcept {
    std::free(p);
}
void operator delete[](void* p) noexcept {
    std::free(p);
}
void operator delete(void* p, std::size_t) noexcept {
    std::free(p);
}
void operator delete[](void* p, std::size_t) noexcept {
    std::free(p);
}

int main() {
    for (int n : {2, 13, 31, 67}) {
        Eigen::MatrixXd a = Eigen::MatrixXd::Zero(n, n);
        a.diagonal().array() = 8;
        for (int j = 0; j < n; ++j) {
            for (int i = j + 1; i < n; ++i)
                if ((i * 7 + j * 3) % 11 < 2)
                    a(i, j) = a(j, i) = 0.1 * ((i + j) % 5 + 1);
        }
        std::vector< double > rhs(n), out(n), workspace(n);
        std::iota(rhs.begin(), rhs.end(), 1.0);
        for (int triangle : {-1, 0, 1}) {
            auto csc = encode(a, triangle, true);
            ldlt::SimplicialLDLT<> solver;
            solver.compute(csc);
            residual(a, solver.solve(rhs), rhs);
            const auto* indices = solver.factors().Li.data();
            const auto* values = solver.factors().Lx.data();
            const auto before = allocations.load();
            solver.refactorizeSamePattern(csc);
            solver.solveInto(rhs, out, workspace);
            require(allocations.load() == before, "repeated numeric factorization/solve allocated");
            require(indices == solver.factors().Li.data() && values == solver.factors().Lx.data(),
                    "factor layout moved");
            residual(a, out, rhs);
            auto in_place = rhs;
            solver.solveInto(in_place, in_place, workspace);
            residual(a, in_place, rhs);
            for (double& v : csc.Ax)
                v *= 1.25;
            solver.refactorizeSamePattern(csc);
            residual(a * 1.25, solver.solve(rhs), rhs);
            // Same symmetric pattern encoded in a different triangle/layout.
            solver.refactorizeSamePattern(encode(a, -triangle));
            residual(a, solver.solve(rhs), rhs);
            ldlt::BunchKaufmanLDLT pivoted(encode(a, triangle, true));
            residual(a, pivoted.solve(rhs), rhs);
        }
    }
    const double tiny = std::numeric_limits< double >::denorm_min();
    linsys::PreparedSymmetricCSC< double, int > tinyPrepared;
    tinyPrepared.prepare(CSC(2, {0, 2, 4}, {0, 1, 0, 1}, {1, tiny, tiny, 1}));
    require(tinyPrepared.matrix().Ax[1] == tiny, "mirrored midpoint lost subnormal value");

    Eigen::MatrixXd cancellation(3, 3);
    cancellation << 4, 1, 1, 1, 4, 0.25, 1, 0.25, 4;
    auto csc = encode(cancellation, -1);
    ldlt::SimplicialLDLT<> solver(csc);
    const auto structure = solver.factors().Li;
    cancellation(1, 2) = cancellation(2, 1) = 0.5;
    solver.refactorizeSamePattern(encode(cancellation, -1));
    require(structure == solver.factors().Li, "cancellation changed structural fill");
    residual(cancellation, solver.solve({1, 2, 3}), {1, 2, 3});

    auto malformed = csc;
    malformed.Ap[1] = -1;
    rejects([&] { linsys::finalize_upper_inplace(malformed); });
    rejects([&] { solver.factorizeMatrix(malformed); });
    rejects([&] { solver.solve({1, 2, 3}); });
    malformed = csc;
    malformed.Ai[0] = 99;
    rejects([&] { solver.refactorizeSamePattern(malformed); });
    auto asymmetric = encode(cancellation, 0);
    asymmetric.Ax[0] += 1;
    rejects([&] { solver.compute(asymmetric); });
    auto nonfinite = csc;
    nonfinite.Ax[0] = std::numeric_limits< double >::quiet_NaN();
    rejects([&] { solver.compute(nonfinite); });
    solver.setRegularization(0);
    CSC singular(2, {0, 1, 2}, {0, 1}, {1, 0});
    solver.compute(singular);
    require(!solver.isFactorized(), "singular factorization reported success");
    rejects([&] { solver.solve({1, 1}); });
    CSC diagonal(2, {0, 1, 2}, {0, 1}, {2, 4});
    solver.compute(diagonal);
    require(solver.solve({2, 4}) == std::vector< double >({1, 1}), "recovery failed");

    linsys::SparseCSC< float, int64_t > generic(2, {0, 1, 3}, {0, 0, 1}, {2, 1, 2});
    ldlt::SimplicialLDLT< float, int64_t > genericSolver(generic);
    const auto gx = genericSolver.solve({3, 3});
    require(std::abs(gx[0] - 1) < 1e-5 && std::abs(gx[1] - 1) < 1e-5, "generic solve failed");

    // QDLDL shares triangular kernels but retains its own diagonal factors.
    auto qdMatrix = encode(cancellation, -1);
    linsys::finalize_upper_inplace(qdMatrix);
    const auto qf = qdldl23::factorize(qdMatrix);
    std::vector< double > qx{1, 2, 3};
    qdldl23::solve(qf, qx.data());
    residual(cancellation, qx, {1, 2, 3});

    // A shared read-only supernodal factor uses one scratch workspace per caller.
    using Super = supernodal::SupernodalLDLT<>;
    Eigen::MatrixXd dense = Eigen::MatrixXd::Constant(16, 16, 0.05);
    dense.diagonal().array() = 4;
    Super shared;
    shared.setBackendPolicy(Super::BackendPolicy::ForceSupernodal);
    shared.setPivotPolicy(Super::PivotPolicy::IntranodalBunchKaufman);
    shared.compute(encode(dense, -1));
    std::vector< double > rhs(16, 1.0);
    std::vector< std::thread > threads;
    for (int t = 0; t < 4; ++t) {
        threads.emplace_back([&] {
            Super::SolveWorkspace scratch;
            for (int repeat = 0; repeat < 20; ++repeat) {
                residual(dense, shared.solve(rhs, scratch), rhs);
                auto multiple = shared.solveMultiple(rhs, 1, scratch);
                residual(dense, multiple, rhs);
            }
        });
    }
    for (auto& thread : threads)
        thread.join();

    Eigen::SparseMatrix< double > uncompressed(4, 4);
    uncompressed.reserve(Eigen::VectorXi::Constant(4, 4));
    uncompressed.insert(0, 0) = 3;
    uncompressed.insert(3, 1) = 2;
    uncompressed.insert(2, 2) = 5;
    uncompressed.insert(3, 3) = 7;
    require(!uncompressed.isCompressed(), "test matrix must have storage gaps");
    auto converted = ldlt::fromEigenSparse< double, int >(uncompressed);
    require(converted.Ai == std::vector< int >({0, 3, 2, 3}) &&
                converted.Ax == std::vector< double >({3, 2, 5, 7}),
            "uncompressed Eigen conversion corrupted storage");
    Eigen::SparseMatrix< double > rectangular(2, 3);
    rejects([&] { ldlt::fromEigenSparse< double, int >(rectangular); });
    std::cout << "linear core tests passed\n";
}
