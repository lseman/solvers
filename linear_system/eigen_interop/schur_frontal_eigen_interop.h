// schur_frontal_eigen_interop.h
// Interop layer between Eigen and Schur-frontal standalone LDLT.
//
// Provides conversions and templated wrapper for using Eigen sparse matrices
// with the standalone Schur-frontal algorithm.

#pragma once

#ifndef SCHUR_FRONTAL_EIGEN_INTEROP_H
#define SCHUR_FRONTAL_EIGEN_INTEROP_H

// GCC 16 <cstring> bug fix: <string.h> must precede all other includes.
#include <string.h>

#include <Eigen/Core>
#include <Eigen/Sparse>
#include "../common/ordering.h"
#include "../ldlt/ldlt.h"
#include "../ldlt/schur_frontal_ldlt.h"
#include "sparse_csc_eigen.h"

namespace schur_frontal {

// Convert Eigen::SparseMatrix to standalone CSC
template < typename Scalar, typename StorageIndex >
inline SparseCSC< Scalar, int32_t >
eigen_to_csc(const Eigen::SparseMatrix< Scalar, Eigen::ColMajor, StorageIndex >& A) {
    return linsys::from_eigen_sparse< Scalar, int32_t >(A);
}

// Convert standalone CSC to Eigen::SparseMatrix
template < typename Scalar >
inline Eigen::SparseMatrix< Scalar, Eigen::ColMajor, int32_t >
csc_to_eigen(const SparseCSC< Scalar, int32_t >& csc) {
    Eigen::SparseMatrix< Scalar, Eigen::ColMajor, int32_t > A(csc.n, csc.n);

    std::vector< Eigen::Triplet< Scalar, int32_t > > trips;
    trips.reserve(csc.nnz());

    for (int32_t j = 0; j < csc.n; ++j) {
        for (int32_t p = csc.Ap[static_cast< size_t >(j)]; p < csc.Ap[static_cast< size_t >(j + 1)];
             ++p) {
            int32_t i = csc.Ai[static_cast< size_t >(p)];
            Scalar v = csc.Ax[static_cast< size_t >(p)];
            trips.emplace_back(i, j, v);
        }
    }

    A.setFromTriplets(trips.begin(), trips.end());
    return A;
}

inline std::shared_ptr< const linsys::SymbolicLDLT >
analyze_frontal(
    const Eigen::SparseMatrix< double, Eigen::ColMajor, int32_t >& A) {
    if (A.rows() != A.cols())
        throw std::invalid_argument("Matrix must be square");
    auto compressed = A;
    compressed.makeCompressed();
    return linsys::SymbolicLDLTBuilder::analyzeSimplicial(
        eigen_to_csc(compressed));
}

// Numerical frontal factorization using a reusable common symbolic analysis.
inline FrontalLDLT factor_frontal(
    const Eigen::SparseMatrix< double, Eigen::ColMajor, int32_t >& A,
    std::shared_ptr< const linsys::SymbolicLDLT > symbolic,
    Real pivot_tolerance = 1e-14) {
    if (A.rows() != A.cols())
        throw std::invalid_argument("Matrix must be square");
    if (!symbolic || symbolic->backend() !=
                         linsys::SymbolicLDLT::Backend::Simplicial)
        throw std::invalid_argument(
            "schur_frontal: incompatible symbolic backend");
    auto compressed = A;
    compressed.makeCompressed();
    const auto csc = eigen_to_csc(compressed);
    if (csc.n != symbolic->size() ||
        linsys::symmetric_pattern_hash(csc) != symbolic->patternHash())
        throw std::invalid_argument("schur_frontal: symbolic pattern mismatch");

    FrontalLDLT result;
    Int n = static_cast< Int >(A.rows());
    result.symbolic = std::move(symbolic);
    result.pivot_tolerance = pivot_tolerance;

    if (n == 0) {
        result.factorized = true;
        result.L.n = 0;
        result.L.Ap.assign(1, 0);
        return result;
    }

    // This legacy entry point uses simplicial elimination. Keep its factor
    // representation while sharing storage contracts and numeric kernels.
    ldlt::SimplicialLDLT< Real, Int > solver;
    solver.setRegularization(pivot_tolerance);
    solver.factorizeWithSymbolic(csc, result.symbolic);
    if (!solver.isFactorized())
        throw std::runtime_error("schur_frontal: numeric factorization failed");
    const auto& factors = solver.factors();
    result.diag = factors.D;
    result.L.n = n;
    result.L.Ap = factors.Lp;
    result.L.Ai = factors.Li;
    result.L.Ax = factors.Lx;

    result.factorized = true;
    return result;
}

// Backward-compatible analyze-and-factor entry point.
inline FrontalLDLT factor_frontal(
    const Eigen::SparseMatrix< double, Eigen::ColMajor, int32_t >& A,
    Real pivot_tolerance = 1e-14) {
    return factor_frontal(A, analyze_frontal(A), pivot_tolerance);
}

} // namespace schur_frontal

#endif // SCHUR_FRONTAL_EIGEN_INTEROP_H
