#pragma once
#include <Eigen/Sparse>
#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace solvers::linear {
// Full stored matrix, including both triangles for a symmetric system.
// The relative error remains usable when an absolute residual exceeds double.
inline long double linear_backward_error(const Eigen::SparseMatrix< double >& matrix,
                                         const Eigen::VectorXd& rhs,
                                         const Eigen::VectorXd& point,
                                         Eigen::VectorXd& residual) {
    if (matrix.rows()!=rhs.size() || matrix.cols()!=point.size() ||
        !rhs.allFinite() || !point.allFinite())
        return std::numeric_limits< long double >::infinity();
    std::vector< long double > values(rhs.size()), magnitude(rhs.size());
    for (int i=0;i<rhs.size();++i) { values[i]=rhs[i]; magnitude[i]=std::abs(values[i]); }
    for (int j=0;j<matrix.outerSize();++j)
        for (Eigen::SparseMatrix< double >::InnerIterator it(matrix,j);it;++it) {
            const long double term=static_cast< long double >(it.value())*point[j];
            values[it.row()]-=term; magnitude[it.row()]+=std::abs(term);
        }
    residual.resize(rhs.size());
    long double error=0.;
    for (int i=0;i<rhs.size();++i) {
        if (!std::isfinite(values[i]) || !std::isfinite(magnitude[i]))
            return std::numeric_limits< long double >::infinity();
        residual[i]=static_cast< double >(values[i]);
        const long double ratio=magnitude[i]==0. ? (values[i]==0. ? 0.L :
            std::numeric_limits< long double >::infinity()) : std::abs(values[i])/magnitude[i];
        error=std::max(error,ratio);
    }
    return error;
}

template <typename Solve>
inline long double refine_linear_solution(const Eigen::SparseMatrix< double >& matrix,
                                          const Eigen::VectorXd& rhs, Eigen::VectorXd& point,
                                          Solve&& solve, double tolerance, int steps=2) {
    Eigen::VectorXd residual,next;
    long double error=linear_backward_error(matrix,rhs,point,residual);
    for (int step=0;step<steps && std::isfinite(error) && error>tolerance;++step) {
        if (!residual.allFinite()) break;
        const Eigen::VectorXd correction=solve(residual);
        if (correction.size()!=point.size() || !correction.allFinite()) break;
        Eigen::VectorXd candidate=point+correction;
        if (!candidate.allFinite()) break;
        const long double improved=linear_backward_error(matrix,rhs,candidate,next);
        if (!(improved<error)) break;
        point.swap(candidate); residual.swap(next); error=improved;
    }
    return error;
}
} // namespace solvers::linear
