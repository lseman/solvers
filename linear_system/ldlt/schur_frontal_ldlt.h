// schur_frontal_ldlt_standalone.h
// Eigen-free Schur-complement frontal LDL^T factorization.
//
// Core algorithm extracted from schur_frontal_ldlt.h, decoupled from Eigen.
// Uses simple vector-based dense matrices and CSC sparse format.

#pragma once

#ifndef SCHUR_FRONTAL_LDLT_STANDALONE_H
#define SCHUR_FRONTAL_LDLT_STANDALONE_H

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

#include "../common/dense_matrix.h"
#include "../common/sparse_csc.h"
#include "../common/symbolic_ldlt.h"
#include "../common/trisolve.h"

namespace schur_frontal {

using Int = int32_t;
using Real = double;

// Shared types from linsys::
using linsys::DenseMatrix;
using linsys::SparseCSC;

struct FrontalNode {
    Int col_start = 0;
    Int col_end = 0;

    std::vector< Int > pivots;
    std::vector< Int > updates;
    std::vector< Int > row_idx;
    std::unordered_map< Int, Int > local;

    Int npiv = 0;
    Int nupd = 0;
    Int fsize = 0;

    Int parent = -1;
    std::vector< Int > children;
    bool is_root = false;

    DenseMatrix< Real > F;
    DenseMatrix< Real > schur;
};

struct FrontalLDLT {
    std::shared_ptr< const linsys::SymbolicLDLT > symbolic;
    bool factorized = false;
    Real pivot_tolerance = 1e-14;

    std::vector< FrontalNode > fronts;
    std::vector< Real > diag;

    SparseCSC< Real, Int > L;
};

namespace detail {

inline bool contains_sorted(const std::vector< Int >& xs, Int v) {
    return std::binary_search(xs.begin(), xs.end(), v);
}

inline void sort_unique(std::vector< Int >& xs) {
    std::sort(xs.begin(), xs.end());
    xs.erase(std::unique(xs.begin(), xs.end()), xs.end());
}

inline void build_local_map(FrontalNode& front) {
    front.row_idx.clear();
    front.row_idx.reserve(front.pivots.size() + front.updates.size());
    front.row_idx.insert(front.row_idx.end(), front.pivots.begin(), front.pivots.end());
    front.row_idx.insert(front.row_idx.end(), front.updates.begin(), front.updates.end());

    front.npiv = static_cast< Int >(front.pivots.size());
    front.nupd = static_cast< Int >(front.updates.size());
    front.fsize = static_cast< Int >(front.row_idx.size());

    front.local.clear();
    front.local.reserve(static_cast< size_t >(front.fsize) * 2u + 1u);
    for (Int i = 0; i < front.fsize; ++i) {
        front.local.emplace(front.row_idx[static_cast< size_t >(i)], i);
    }
}

inline Int
find_front_containing_column(const std::vector< std::pair< Int, Int > >& supernode_ranges,
                             Int col) {
    for (Int f = 0; f < static_cast< Int >(supernode_ranges.size()); ++f) {
        if (supernode_ranges[static_cast< size_t >(f)].first <= col &&
            col <= supernode_ranges[static_cast< size_t >(f)].second) {
            return f;
        }
    }
    return -1;
}

inline std::vector< Int >
make_col2sn(Int n, const std::vector< std::pair< Int, Int > >& supernode_ranges) {
    std::vector< Int > col2sn(static_cast< size_t >(n), -1);
    for (Int f = 0; f < static_cast< Int >(supernode_ranges.size()); ++f) {
        const Int a = supernode_ranges[static_cast< size_t >(f)].first;
        const Int b = supernode_ranges[static_cast< size_t >(f)].second;
        if (a < 0 || b < a || b >= n) {
            throw std::invalid_argument("invalid supernode range");
        }
        for (Int j = a; j <= b; ++j) {
            if (col2sn[static_cast< size_t >(j)] != -1) {
                throw std::invalid_argument("overlapping supernode ranges");
            }
            col2sn[static_cast< size_t >(j)] = f;
        }
    }
    for (Int j = 0; j < n; ++j) {
        if (col2sn[static_cast< size_t >(j)] == -1) {
            throw std::invalid_argument("supernode ranges do not cover all columns");
        }
    }
    return col2sn;
}

inline void add_symmetric_entry(DenseMatrix< Real >& F, Int a, Int b, Real v) {
    F(a, b) += v;
    if (a != b)
        F(b, a) += v;
}

} // namespace detail

inline std::vector< std::pair< Int, Int > > singleton_supernodes(Int n) {
    std::vector< std::pair< Int, Int > > ranges;
    ranges.reserve(static_cast< size_t >(n));
    for (Int j = 0; j < n; ++j)
        ranges.emplace_back(j, j);
    return ranges;
}

/// Solve A x = b using a factorized FrontalLDLT (P A P^T = L D L^T).
inline std::vector< Real > solve(const FrontalLDLT& ldlt, const std::vector< Real >& b) {
    if (!ldlt.factorized || !ldlt.symbolic)
        throw std::runtime_error("schur_frontal::solve: missing symbolic analysis");
    const Int n = ldlt.symbolic->size();
    if (static_cast< Int >(b.size()) != n)
        throw std::invalid_argument("schur_frontal::solve: rhs size mismatch");

    std::vector< Real > x(static_cast< size_t >(n));

    // Permute: x[new] = b[iperm[new]] = b[old]
    const auto& iperm = ldlt.symbolic->inversePermutation();
    if (!iperm.empty()) {
        for (Int i = 0; i < n; ++i)
            x[static_cast< size_t >(i)] =
                b[static_cast< size_t >(iperm[static_cast< size_t >(i)])];
    } else {
        x = b;
    }

    // Forward solve: L x = x (unit lower triangular, strict lower in CSC)
    linsys::lsolve_unit(n, ldlt.L.Ap.data(), ldlt.L.Ai.data(), ldlt.L.Ax.data(), x.data());

    // Diagonal solve: D^{-1} x
    for (Int k = 0; k < n; ++k)
        x[static_cast< size_t >(k)] /= ldlt.diag[static_cast< size_t >(k)];

    // Backward solve: L^T x = x
    linsys::ltsolve_unit(n, ldlt.L.Ap.data(), ldlt.L.Ai.data(), ldlt.L.Ax.data(), x.data());

    // Un-permute: result[old] = x[perm[old]]
    std::vector< Real > result(static_cast< size_t >(n));
    const auto& perm = ldlt.symbolic->permutation();
    if (!perm.empty()) {
        for (Int i = 0; i < n; ++i)
            result[static_cast< size_t >(i)] =
                x[static_cast< size_t >(perm[static_cast< size_t >(i)])];
    } else {
        result = std::move(x);
    }

    return result;
}

} // namespace schur_frontal

#endif // SCHUR_FRONTAL_LDLT_STANDALONE_H
