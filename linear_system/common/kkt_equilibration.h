#pragma once

#include <Eigen/Sparse>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace solvers::linear {

struct SymmetricEquilibration {
    Eigen::SparseMatrix<double> matrix;
    std::vector<int> exponents;
};

// One symmetric infinity-norm equilibration sweep: M = D*A*D, with
// D[i] = 2^exponents[i]. Powers of two preserve coefficients exactly unless
// the result becomes subnormal or overflows; require reversibility and use
// the original matrix if any stored coefficient cannot be preserved.
inline SymmetricEquilibration equilibrate_symmetric(const Eigen::SparseMatrix<double>& matrix) {
    if (matrix.rows()!=matrix.cols())
        throw std::invalid_argument("Linear solve: equilibration requires a square matrix");
    SymmetricEquilibration result{matrix,std::vector<int>(matrix.rows(),0)};
    std::vector<double> peak(matrix.rows(),0.);
    for (int col=0;col<matrix.outerSize();++col)
        for (Eigen::SparseMatrix<double>::InnerIterator it(matrix,col);it;++it) {
            if (!std::isfinite(it.value()))
                throw std::invalid_argument("Linear solve: equilibration requires finite coefficients");
            peak[it.row()]=std::max(peak[it.row()],std::abs(it.value()));
        }
    for (int row=0;row<matrix.rows();++row)
        if (peak[row]>0.) result.exponents[row]=-static_cast<int>(std::floor(std::ilogb(peak[row])/2.));
    for (int col=0;col<result.matrix.outerSize();++col)
        for (Eigen::SparseMatrix<double>::InnerIterator it(result.matrix,col);it;++it) {
            const int exponent=result.exponents[it.row()]+result.exponents[col];
            const double scaled=std::scalbn(it.value(),exponent);
            if (!std::isfinite(scaled) || std::scalbn(scaled,-exponent)!=it.value()) {
                result.matrix=matrix;
                std::fill(result.exponents.begin(),result.exponents.end(),0);
                return result;
            }
            it.valueRef()=scaled;
        }
    return result;
}

// Solve A*x=b through D*A*D. A common power-of-two RHS shift avoids overflow
// in D*b, then is undone together with the solution mapping. Reject loss of
// RHS information; callers still validate the answer against the original A.
template <typename Solve>
inline Eigen::VectorXd solve_equilibrated(const std::vector<int>& exponents,
                                         const Eigen::VectorXd& rhs, Solve&& solve) {
    if (exponents.size()!=static_cast<size_t>(rhs.size()))
        throw std::invalid_argument("Linear solve: equilibrated rhs size mismatch");
    auto invalid=[&]() -> Eigen::VectorXd {
        return Eigen::VectorXd::Constant(rhs.size(),std::numeric_limits<double>::quiet_NaN());
    };
    if (!rhs.allFinite()) return invalid();
    int largest=std::numeric_limits<int>::min();
    for (int i=0;i<rhs.size();++i)
        if (rhs[i]!=0.) largest=std::max(largest,std::ilogb(std::abs(rhs[i]))+exponents[i]);
    const int shift=largest>1022 ? 1022-largest : 0;
    Eigen::VectorXd scaled(rhs.size());
    for (int i=0;i<rhs.size();++i) {
        const int exponent=exponents[i]+shift;
        scaled[i]=std::scalbn(rhs[i],exponent);
        if (!std::isfinite(scaled[i]) || std::scalbn(scaled[i],-exponent)!=rhs[i]) return invalid();
    }
    Eigen::VectorXd point=solve(scaled);
    if (point.size()!=rhs.size() || !point.allFinite()) return invalid();
    for (int i=0;i<point.size();++i) point[i]=std::scalbn(point[i],exponents[i]-shift);
    return point;
}

} // namespace solvers::linear
