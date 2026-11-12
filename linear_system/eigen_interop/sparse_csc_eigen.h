#pragma once

#include <Eigen/SparseCore>
#include "../common/sparse_csc.h"

namespace linsys {

/// Copy compressed column-major storage in linear time. Uncompressed Eigen
/// matrices may have gaps, so compress a temporary before copying their arrays.
template < typename Scalar, std::signed_integral Index, typename StorageIndex >
SparseCSC< Scalar, Index >
from_eigen_sparse(const Eigen::SparseMatrix< Scalar, Eigen::ColMajor, StorageIndex >& a) {
    if (a.rows() != a.cols())
        throw std::invalid_argument("linsys: matrix must be square");
    if (static_cast< uint64_t >(a.rows()) >
            static_cast< uint64_t >(std::numeric_limits< Index >::max()) ||
        static_cast< uint64_t >(a.nonZeros()) >
            static_cast< uint64_t >(std::numeric_limits< Index >::max()))
        throw std::overflow_error("linsys: Eigen matrix exceeds index capacity");
    if (!a.isCompressed()) {
        auto compressed = a;
        compressed.makeCompressed();
        return from_eigen_sparse< Scalar, Index >(compressed);
    }
    SparseCSC< Scalar, Index > result;
    result.n = static_cast< Index >(a.rows());
    result.Ap.assign(static_cast< size_t >(result.n) + 1, 0);
    if (a.outerIndexPtr())
        std::copy_n(a.outerIndexPtr(), result.Ap.size(), result.Ap.begin());
    if (a.nonZeros() != 0) {
        result.Ai.assign(a.innerIndexPtr(), a.innerIndexPtr() + a.nonZeros());
        result.Ax.assign(a.valuePtr(), a.valuePtr() + a.nonZeros());
    }
    validate_csc(result);
    return result;
}

} // namespace linsys
