// Controlled sparse quasi-definite workload for BK Schur-update performance.
#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include "linear_system/eigen_interop/ldlt_bk_eigen_interop.h"

int main(int argc, char** argv) {
    const int rows = argc > 1 ? std::stoi(argv[1]) : 256;
    const int repeats = argc > 2 ? std::stoi(argv[2]) : 3;
    const bool dense = argc > 3 && std::string(argv[3]) == "dense";
    if (rows < 3 || rows > 1000 || repeats < 1 || repeats > 100)
        throw std::invalid_argument("require 3..1000 constraint rows and 1..100 repeats");
    const int columns = 4*rows, size = columns+rows;
    std::vector< Eigen::Triplet< double > > entries;
    if (dense) {
        std::mt19937_64 random(size);
        for (int j = 0; j < size; ++j)
            for (int i = 0; i <= j; ++i) {
                double value = (static_cast< int >(random()%2047)-1023)*0x1p-10;
                if (value == 0.) value=0x1p-10;
                if (i == j) value += i%2 ? 5. : -5.;
                entries.emplace_back(i,j,value);
                if (i != j) entries.emplace_back(j,i,value);
            }
    } else {
      for (int j = 0; j < columns; ++j) {
        entries.emplace_back(j,j,-(1e-3+1e-8));
        for (int offset = 0; offset < 3; ++offset) {
            const int row = (j/4+offset)%rows;
            const double value = offset == 0 ? 1. : offset == 1 ? -.5 : .25;
            entries.emplace_back(j,columns+row,value);
            entries.emplace_back(columns+row,j,value);
        }
      }
      for (int i = 0; i < rows; ++i) entries.emplace_back(columns+i,columns+i,1e-8);
    }
    Eigen::SparseMatrix< double > matrix(size,size);
    matrix.setFromTriplets(entries.begin(),entries.end());
    const auto csc = ldlt::eigen_to_csc(matrix);
    Eigen::VectorXd expected = Eigen::VectorXd::Ones(size);
    expected.tail(rows).setConstant(.5);
    const Eigen::VectorXd rhs = matrix*expected;
    const std::vector< double > b(rhs.data(),rhs.data()+size);
    std::vector< double > times;
    long double worst_error = 0.;
    size_t factor_nonzeros = 0, pairs = 0;
    uint64_t dense_pair_updates = 0, supported_pair_updates = 0;
    uint64_t factor_hash = 1469598103934665603ULL, solution_hash = factor_hash;
    for (int trial = -1; trial < repeats; ++trial) {
        ldlt::BunchKaufmanLDLT solver;
        const auto start = std::chrono::steady_clock::now();
        solver.compute(csc);
        const double milliseconds = std::chrono::duration< double,std::milli >(
            std::chrono::steady_clock::now()-start).count();
        const auto x = solver.solve(b);
        const auto& f = solver.factors();
        if (f.num_zero != 0 || f.num_neg+f.num_pos != size ||
            (!dense && (f.num_neg != columns || f.num_pos != rows)))
            throw std::runtime_error("incorrect inertia");
        std::vector< long double > residual(size), denominator(size);
        for (int i = 0; i < size; ++i) { residual[i]=b[i]; denominator[i]=std::abs(b[i]); }
        for (int j = 0; j < size; ++j)
            for (Eigen::SparseMatrix< double >::InnerIterator it(matrix,j); it; ++it) {
                const long double product = static_cast< long double >(it.value())*x[j];
                residual[it.row()]-=product; denominator[it.row()]+=std::abs(product);
            }
        for (int i = 0; i < size; ++i)
            worst_error=std::max(worst_error,std::abs(residual[i])/denominator[i]);
        if (!(worst_error < 1e-12)) throw std::runtime_error("backward error exceeds gate");
        if (trial >= 0) times.push_back(milliseconds);
        if (trial == repeats-1) {
            auto mix = [](uint64_t& hash, uint64_t value) { hash=(hash^value)*1099511628211ULL; };
            for (const auto* values : {&f.D,&f.Lx})
                for (double value : *values) mix(factor_hash,std::bit_cast< uint64_t >(value));
            for (const auto* values : {&f.perm,&f.Lp,&f.Li,&f.block_info})
                for (int value : *values) mix(factor_hash,value);
            for (double value : x) mix(solution_hash,std::bit_cast< uint64_t >(value));
            factor_nonzeros=f.Lx.size();
            for (int k = 0; k < size; ++k) {
                if (f.block_info[k] != 2) continue;
                ++pairs;
                const uint64_t trailing=size-k-2;
                dense_pair_updates+=trailing*(trailing+1)/2;
                std::vector< int > support;
                for (int col : {k,k+1})
                    for (int p = f.Lp[col]; p < f.Lp[col+1]; ++p) support.push_back(f.Li[p]);
                std::sort(support.begin(),support.end());
                support.erase(std::unique(support.begin(),support.end()),support.end());
                const uint64_t count=support.size();
                supported_pair_updates+=count*(count+1)/2;
            }
        }
    }
    auto sorted=times; std::sort(sorted.begin(),sorted.end());
    const double median=(sorted[(sorted.size()-1)/2]+sorted[sorted.size()/2])*.5;
    std::cout << "{\"pattern\":\"" << (dense ? "dense" : "banded_kkt")
              << "\",\"constraints\":" << (dense ? 0 : rows) << ",\"size\":" << size
              << ",\"matrix_nonzeros\":" << matrix.nonZeros()
              << ",\"factor_nonzeros\":" << factor_nonzeros << ",\"two_by_two_pivots\":" << pairs
              << ",\"dense_pair_updates\":" << dense_pair_updates
              << ",\"supported_pair_updates\":" << supported_pair_updates
              << ",\"dense_workspace_bytes\":" << uint64_t(size)*size*sizeof(double)
              << ",\"factor_hash\":\"" << factor_hash << "\",\"solution_hash\":\"" << solution_hash << "\""
              << ",\"worst_backward_error\":" << double(worst_error)
              << ",\"median_factor_ms\":" << median << ",\"factor_ms\":[";
    for (size_t i = 0; i < times.size(); ++i) std::cout << (i ? "," : "") << times[i];
    std::cout << "]}\n";
}
