#pragma once

#include <Eigen/Sparse>
#include <cmath>
#include <functional>
#include <unordered_map>
#include <vector>
#include "exact_product_sum.h"

namespace ipm_presolve {

// Detect incompatible intervals imposed by exactly proportional original
// rows. Hashes propose matches; exact cross products prove proportionality
// and compare normalized RHS values without division or overflow. The ray
// uses original pivot coefficients, preserving exact nullspace cancellation.
// Inputs have already been validated by the caller.
inline Eigen::VectorXd parallel_row_certificate(const Eigen::SparseMatrix<double>& A,
                                                const Eigen::VectorXd& b,
                                                const Eigen::VectorXd& sense) {
    if (A.rows()<2) return {};
    const Eigen::SparseMatrix<double,Eigen::RowMajor> rows=A;
    using Iterator=Eigen::SparseMatrix<double,Eigen::RowMajor>::InnerIterator;
    struct Interval { int representative,lower=-1,upper=-1; };
    std::unordered_map<size_t,std::vector<Interval>> buckets;
    std::vector<double> pivots(A.rows(),0.);
    auto advance=[](Iterator& it) { while (it && it.value()==0.) ++it; };
    auto proportional=[&](int left_row,int right_row) {
        Iterator left(rows,left_row),right(rows,right_row);
        advance(left); advance(right);
        while (left && right) {
            if (left.col()!=right.col()) return false;
            detail::ExactProductSum difference;
            difference.add_product(left.value(),pivots[right_row]);
            difference.add_product(-right.value(),pivots[left_row]);
            if (!difference.is_zero()) return false;
            ++left; ++right; advance(left); advance(right);
        }
        return !left && !right;
    };
    auto compare_rhs=[&](int left,int right) {
        detail::ExactProductSum difference;
        difference.add_product(b[left],pivots[right]);
        difference.add_product(-b[right],pivots[left]);
        const int sign=difference.sign().value();
        return std::signbit(pivots[left])==std::signbit(pivots[right]) ? sign : -sign;
    };
    for (int row=0;row<A.rows();++row) {
        Iterator first(rows,row); advance(first);
        if (!first) continue; // Empty rows belong to row-activity presolve.
        pivots[row]=first.value();
        size_t hash=0;
        auto mix=[&](size_t value) { hash^=value+size_t(0x9e3779b9)+(hash<<6)+(hash>>2); };
        for (Iterator it(rows,row);it;++it)
            if (it.value()!=0.) {
                mix(std::hash<int>{}(it.col()));
                // Hash a bounded mantissa quotient and a separate exponent.
                // Direct division can overflow/underflow, collapsing unrelated
                // rows into one bucket and making matching quadratic.
                int coefficient_exponent,pivot_exponent,quotient_exponent;
                const double coefficient=std::frexp(it.value(),&coefficient_exponent);
                const double pivot=std::frexp(pivots[row],&pivot_exponent);
                const double quotient=std::frexp(coefficient/pivot,&quotient_exponent);
                mix(std::hash<double>{}(quotient));
                mix(std::hash<int>{}(coefficient_exponent-pivot_exponent+quotient_exponent));
            }
        auto& candidates=buckets[hash];
        Interval* interval=nullptr;
        for (auto& candidate:candidates)
            if (proportional(row,candidate.representative)) { interval=&candidate; break; }
        if (!interval) {
            candidates.push_back({row});
            interval=&candidates.back();
        }
        const bool equality=sense[row]==1.;
        const bool lower=equality || ((sense[row]==-1.)==(pivots[row]>0.));
        const bool upper=equality || !lower;
        if (lower && (interval->lower<0 || compare_rhs(row,interval->lower)>0)) interval->lower=row;
        if (upper && (interval->upper<0 || compare_rhs(row,interval->upper)<0)) interval->upper=row;
        if (interval->lower>=0 && interval->upper>=0 && compare_rhs(interval->lower,interval->upper)>0) {
            const int lo=interval->lower,hi=interval->upper;
            Eigen::VectorXd ray=Eigen::VectorXd::Zero(A.rows());
            ray[lo]=std::copysign(std::abs(pivots[hi]),pivots[lo]);
            ray[hi]=-std::copysign(std::abs(pivots[lo]),pivots[hi]);
            return ray;
        }
    }
    return {};
}

} // namespace ipm_presolve
