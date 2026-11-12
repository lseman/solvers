#ifndef LDLT_BK_EIGEN_INTEROP_H
#define LDLT_BK_EIGEN_INTEROP_H

// Eigen interop for Bunch-Kaufman LDL^T
// Include this only if Eigen headers are available

#include <Eigen/Dense>
#include <Eigen/Sparse>
#include "../ldlt/ldlt_bk.h"
#include "ldlt_eigen_interop.h"
#include "sparse_csc_eigen.h"

namespace ldlt {

// Convert Eigen::SparseMatrix to standalone CSC
template < typename Scalar, typename StorageIndex >
inline SparseCSC< Scalar, int32_t >
eigen_to_csc(const Eigen::SparseMatrix< Scalar, Eigen::ColMajor, StorageIndex >& A) {
    return linsys::from_eigen_sparse< Scalar, int32_t >(A);
}

} // namespace ldlt

#endif // LDLT_BK_EIGEN_INTEROP_H
