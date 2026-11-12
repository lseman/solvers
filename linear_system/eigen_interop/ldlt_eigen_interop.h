#ifndef LDLT_EIGEN_INTEROP_H
#define LDLT_EIGEN_INTEROP_H

// Optional Eigen interoperability for ldlt.h.
// Include this header ONLY if Eigen is available. ldlt.h core itself is Eigen-free.
// Usage: #include <ldlt_eigen_interop.h>  (requires Eigen headers already included)

#include <Eigen/Dense>
#include <Eigen/Sparse>
#include "../ldlt/ldlt.h"
#include "sparse_csc_eigen.h"

namespace ldlt {

template < typename Scalar, typename Index >
Eigen::VectorXd solveEigen(const SimplicialLDLT< Scalar, Index >& ldlt_solver,
                           const Eigen::VectorXd& b) {
    std::vector< Scalar > bv(static_cast< size_t >(b.size()));
    for (int i = 0; i < b.size(); ++i)
        bv[static_cast< size_t >(i)] = b[i];
    auto x = ldlt_solver.solve(bv);
    Eigen::VectorXd result(b.size());
    for (int i = 0; i < b.size(); ++i)
        result[i] = x[static_cast< size_t >(i)];
    return result;
}

template < typename Scalar, typename Index, typename StorageIndex >
SparseCSC< Scalar, Index >
fromEigenSparse(const Eigen::SparseMatrix< Scalar, Eigen::ColMajor, StorageIndex >& mat) {
    return linsys::from_eigen_sparse< Scalar, Index >(mat);
}

template < typename Scalar, typename Index >
SparseCSC< Scalar, Index > fromDense(const Eigen::Matrix< Scalar, -1, -1 >& mat) {
    Eigen::SparseMatrix< Scalar > sparse = mat.sparseView(0.0, 0.0);
    return fromEigenSparse< Scalar, Index >(sparse);
}

} // namespace ldlt

#endif // LDLT_EIGEN_INTEROP_H
