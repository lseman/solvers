/*
 * @file sparse_solver.h
 * @brief Hybrid sparse linear solver for IPM KKT systems.
 *
 * Provides SparseSolver wrapper with four primary factorization methods:
 * - CustomSimplicialLDLT (LDLT): Standard sparse LDL^T (sorted-vector optimized)
 * - SupernodalLDLT (SUPERNOODAL): Dense BLAS kernels on supernodes + sparse fallback
 * - FrontalLDLT (FRONTAL): Schur-complement frontal method
 * - QDLDLT (QD_LDLT): Bunch-Kaufman pivoting with iterative refinement
 *
 * Validate solves against the full stored KKT matrix. If the primary factor
 * fails or exceeds the componentwise backward-error gate, use pivoted Eigen
 * SparseLU after reversible power-of-two symmetric equilibration. Residuals
 * and refinement always target the original matrix. Symbolic analysis is
 * reused only for identical compressed patterns. Fallback counters identify
 * this hybrid behavior.
 */

#pragma once

#include <Eigen/Dense>
#include <Eigen/Sparse>
#include <Eigen/SparseCholesky>
#include <Eigen/SparseLU>
#include <memory>
#include <cstdint>
#include <numeric>
#include <iostream>

#include "../ipm/qd_ldlt.h"
#include "../ipm/hipo_ldlt.h"
#include "../ipm/normal_eq_ldlt.h"
#include "linear_solve_quality.h"
#include "kkt_equilibration.h"
#include "../linear_system/eigen_interop/ldlt_eigen_interop.h"
#include "../linear_system/eigen_interop/schur_frontal_eigen_interop.h"
#include "../linear_system/eigen_interop/supernodal_eigen_interop.h"

/**
 * @class SparseSolver
 * @brief Hybrid sparse linear solver supporting LDLT and frontal factorization.
 */
class SparseSolver {
  public:
    int n = 0;
    int m = 0;
    Eigen::VectorXd theta;
    Eigen::VectorXd regP;
    Eigen::VectorXd regD;
    Eigen::SparseMatrix< double > A;
    Eigen::SparseMatrix< double > S;
    Eigen::SparseMatrix< double > AD;
    Eigen::SparseMatrix< double > D;
    bool firstFactorization = true;
    bool useQDLDLT = false;
    bool useInternalAugmentedSolver = false;

    enum SolverType {
        LDLT,
        SUPERNOODAL,
        FRONTAL,
        HIPO_LDLT,
        NORMAL_EQ,
        AUTO,
        QD_LDLT,
    };

    SparseSolver(SolverType type = LDLT) : solverType(type), useQDLDLT(type == QD_LDLT) {
        useInternalAugmentedSolver = (type == HIPO_LDLT || type == AUTO);
        switch (type) {
        case LDLT:
            solver = new CustomLDLTWrapper();
            break;
        case SUPERNOODAL:
            solver = new SupernodalLDLTWrapper();
            break;
        case FRONTAL:
            solver = new FrontalLDLTWrapper();
            break;
        case QD_LDLT: {
            auto* w = new QDLDLTWrapper();
            w->parent = this;
            solver = w;
            break;
        }
        case HIPO_LDLT: {
            auto* w = new HiPOLDLTWrapper();
            w->parent = this;
            solver = w;
            break;
        }
        case NORMAL_EQ: {
            auto* w = new NormalEqWrapper();
            w->parent = this;
            solver = w;
            break;
        }
        case AUTO: {
            auto* w = new AutoWrapper();
            w->parent = this;
            solver = w;
            break;
        }
        default:
            throw std::invalid_argument("IPM: invalid linear solver type");
        }
    }

    ~SparseSolver() {
        delete solver;
    }

    void factorizeMatrix(const Eigen::SparseMatrix< double, Eigen::ColMajor, int >& matrix) {
        if (&matrix!=&S) S=matrix;
        S.makeCompressed();
        fallback_active_=false; solve_failed_=false; factored_=false;
        solver->factorizeMatrix(S);
        factored_=solver->info()==0 || factorFallback();
    }

    void reset() {
        solver->reset();
        fallback_.reset(); fallback_outer_.clear(); fallback_inner_.clear();
        fallback_exponents_.clear();
        fallback_active_=false; solve_failed_=false; factored_=false;
        resetStatistics();
    }

    void resetStatistics() { fallback_factorizations_=fallback_solves_=0; max_linear_error_=0.; }
    uint64_t fallbackFactorizations() const { return fallback_factorizations_; }
    uint64_t fallbackSolves() const { return fallback_solves_; }
    double maxLinearError() const { return max_linear_error_; }

    int info() {
        return factored_ && !solve_failed_ ? 0 : 1;
    }

    Eigen::VectorXd solve(const Eigen::VectorXd& rhs) {
        if (rhs.size()!=S.rows()) throw std::invalid_argument("IPM: linear rhs size mismatch");
        if (!factored_ || !rhs.allFinite()) return failedSolve(rhs.size());
        solve_failed_=false;
        Eigen::VectorXd point,residual;
        long double error=std::numeric_limits< long double >::infinity();
        if (!fallback_active_) {
            try { point=solver->solve(rhs); } catch (...) { point=invalidSolution(rhs.size()); }
            error=ipm::linear_backward_error(S,rhs,point,residual);
            if (error<=linear_tolerance_) {
                max_linear_error_=std::max(max_linear_error_,static_cast<double>(error));
                return point;
            }
            if (!factorFallback()) return failedSolve(rhs.size());
        }
        auto solve_lu=[&](const Eigen::VectorXd& value) -> Eigen::VectorXd {
            return ipm::solve_equilibrated(fallback_exponents_,value,
                [&](const Eigen::VectorXd& scaled) -> Eigen::VectorXd {
                    ++fallback_solves_;
                    return fallback_->solve(scaled);
                });
        };
        try {
            point=solve_lu(rhs);
            error=ipm::refine_linear_solution(S,rhs,point,solve_lu,
                8.*std::numeric_limits<double>::epsilon());
        } catch (...) { return failedSolve(rhs.size()); }
        if (!(error<=linear_tolerance_)) return failedSolve(rhs.size());
        max_linear_error_=std::max(max_linear_error_,static_cast<double>(error));
        return point;
    }

    // Query active solver type
    SolverType activeSolverType() const {
        return solverType;
    }
    std::string solverName() const {
        switch (solverType) {
        case LDLT:
            return "CustomSimplicialLDLT";
        case SUPERNOODAL:
            return "SupernodalLDLT";
        case FRONTAL:
            return "FrontalLDLT";
        case HIPO_LDLT:
            return "HiPOLDLT (multifrontal BK+iterative refinement)";
        case NORMAL_EQ:
            return "NormalEqLDLT (A Theta^-1 A^T)";
        case AUTO:
            return "Auto (augmented vs normal-eq by fill estimate)";
        case QD_LDLT:
            return "QDLDLT (BK+iterative refinement)";
        }
        return "unknown";
    }

    /** Switch active solver type. Call before factorize. */
    void setSolverType(SolverType type) {
        SparseSolver replacement(type);
        std::swap(solver,replacement.solver);
        solverType = type;
        useQDLDLT = (type == QD_LDLT);
        useInternalAugmentedSolver = (type == HIPO_LDLT || type == AUTO);
        if (type == HIPO_LDLT) static_cast<HiPOLDLTWrapper*>(solver)->parent=this;
        if (type == NORMAL_EQ) static_cast<NormalEqWrapper*>(solver)->parent=this;
        if (type == AUTO) static_cast<AutoWrapper*>(solver)->parent=this;
        if (useQDLDLT) static_cast<QDLDLTWrapper*>(solver)->parent=this;
        reset();
    }

  private:
    using PivotedLU=Eigen::SparseLU<Eigen::SparseMatrix<double>,Eigen::COLAMDOrdering<int>>;
    std::unique_ptr<PivotedLU> fallback_;
    std::vector<int> fallback_outer_,fallback_inner_;
    std::vector<int> fallback_exponents_;
    bool fallback_active_=false, solve_failed_=false, factored_=false;
    uint64_t fallback_factorizations_=0,fallback_solves_=0;
    double max_linear_error_=0.;
    static constexpr double linear_tolerance_=1e-10;

    static Eigen::VectorXd invalidSolution(Eigen::Index size) {
        return Eigen::VectorXd::Constant(size,std::numeric_limits<double>::quiet_NaN());
    }
    Eigen::VectorXd failedSolve(Eigen::Index size) {
        solve_failed_=true;
        return invalidSolution(size);
    }
    bool factorFallback() {
        if (S.rows()!=S.cols() || S.rows()==0 || S.nonZeros()==0) return false;
        for (int p=0;p<S.nonZeros();++p) if (!std::isfinite(S.valuePtr()[p])) return false;
        try {
            auto equilibrated=ipm::equilibrate_symmetric(S);
            const bool same=fallback_ && fallback_outer_.size()==static_cast<size_t>(S.cols()+1) &&
                fallback_inner_.size()==static_cast<size_t>(S.nonZeros()) &&
                std::equal(fallback_outer_.begin(),fallback_outer_.end(),S.outerIndexPtr()) &&
                std::equal(fallback_inner_.begin(),fallback_inner_.end(),S.innerIndexPtr());
            if (!same) {
                fallback_=std::make_unique<PivotedLU>();
                fallback_->analyzePattern(S);
                fallback_outer_.assign(S.outerIndexPtr(),S.outerIndexPtr()+S.cols()+1);
                fallback_inner_.assign(S.innerIndexPtr(),S.innerIndexPtr()+S.nonZeros());
            }
            fallback_->factorize(equilibrated.matrix);
            fallback_exponents_=std::move(equilibrated.exponents);
            if (fallback_->info()!=Eigen::Success) { fallback_.reset(); return false; }
            fallback_active_=true;
            ++fallback_factorizations_;
            return true;
        } catch (...) { fallback_.reset(); return false; }
    }
    SolverType solverType;

    struct SolverBase {
        virtual void
        factorizeMatrix(const Eigen::SparseMatrix< double, Eigen::ColMajor, int >& matrix) = 0;
        virtual Eigen::VectorXd solve(const Eigen::VectorXd& rhs) = 0;
        virtual ~SolverBase() = default;
        virtual void reset() = 0;
        virtual int info() = 0;
    };

    struct SupernodalLDLTWrapper : public SolverBase {
        supernodal::SupernodalLDLT< double, int > ldlt;
        int info_code = 0;

        void factorizeMatrix(
            const Eigen::SparseMatrix< double, Eigen::ColMajor, int >& matrix) override {
            try {
                supernodal::factorizeEigen(ldlt, matrix);
                info_code = ldlt.info();
            } catch (...) {
                info_code = 1;
            }
        }

        Eigen::VectorXd solve(const Eigen::VectorXd& rhs) override {
            if (info_code != 0 || rhs.size() != static_cast< int >(ldlt.size()))
                return invalidSolution(rhs.size());
            try {
                return supernodal::solveEigen(ldlt, rhs);
            } catch (...) {
                return invalidSolution(rhs.size());
            }
        }

        void reset() override {
            ldlt.reset();
        }

        int info() override {
            return info_code;
        }
    };

    struct CustomLDLTWrapper : public SolverBase {
        ldlt::SimplicialLDLT< double, int > ldlt;
        int info_code = 0;

        void factorizeMatrix(
            const Eigen::SparseMatrix< double, Eigen::ColMajor, int >& matrix) override {
            try {
                auto csc = ldlt::fromEigenSparse< double, int >(matrix);
                ldlt.factorizeMatrix(csc);
                info_code = ldlt.info();
            } catch (...) {
                info_code = 1;
            }
        }

        Eigen::VectorXd solve(const Eigen::VectorXd& rhs) override {
            if (info_code != 0 || rhs.size() != static_cast< int >(ldlt.size()))
                return invalidSolution(rhs.size());
            try {
                return ldlt::solveEigen< double, int >(ldlt, rhs);
            } catch (...) {
                return invalidSolution(rhs.size());
            }
        }

        void reset() override {
            ldlt = ldlt::SimplicialLDLT< double, int >();
            info_code = 0;
        }

        int info() override {
            return info_code;
        }
    };

    struct FrontalLDLTWrapper : public SolverBase {
        schur_frontal::FrontalLDLT ldlt;
        int info_code = 0;

        void factorizeMatrix(
            const Eigen::SparseMatrix< double, Eigen::ColMajor, int >& matrix) override {
            try {
                ldlt = schur_frontal::factor_frontal(matrix);
                info_code = ldlt.factorized ? 0 : 1;
            } catch (...) {
                info_code = 1;
            }
        }

        Eigen::VectorXd solve(const Eigen::VectorXd& rhs) override {
            if (!ldlt.factorized || !ldlt.symbolic || rhs.size() != ldlt.symbolic->size())
                return invalidSolution(rhs.size());
            std::vector< double > rhs_std(rhs.data(), rhs.data() + rhs.size());
            auto sol = schur_frontal::solve(ldlt, rhs_std);
            return Eigen::Map< Eigen::VectorXd >(sol.data(), static_cast< int >(sol.size()));
        }

        void reset() override {
            ldlt.fronts.clear();
            ldlt.factorized = false;
        }

        int info() override {
            return info_code;
        }
    };

    template < typename Solver > struct SolverWrapper : public SolverBase {
        Solver solver;
        void factorizeMatrix(
            const Eigen::SparseMatrix< double, Eigen::ColMajor, int >& matrix) override {
            solver.factorizeMatrix(matrix);
        }
        Eigen::VectorXd solve(const Eigen::VectorXd& rhs) override {
            return solver.solve(rhs);
        }
        void reset() override {
            solver.reset();
        }
        int info() override {
            return solver.info();
        }
    };

    /** Extract A block from augmented system S. S = [-(Θ⁻¹+R_p) Aᵀ; A R_d].
     *  A block is rows n..n+m-1, cols 0..n-1. */
    Eigen::SparseMatrix< double, Eigen::ColMajor, int > extractA() const {
        Eigen::SparseMatrix< double, Eigen::ColMajor, int > A_out(m, n);
        std::vector< Eigen::Triplet< double > > triplets;
        triplets.reserve(static_cast< size_t >(m) * 5);
        if (S.rows() != n + m || S.cols() != n + m) {
            // S is not the augmented system — return empty
            std::cerr << "[QDLDLT] S size mismatch: " << S.rows() << "x" << S.cols() << " expected "
                      << (n + m) << "x" << n << std::endl;
            return A_out;
        }
        for (int j = 0; j < n; ++j) {
            for (Eigen::SparseMatrix< double, Eigen::ColMajor, int >::InnerIterator it(S, j); it;
                 ++it) {
                int row = it.row() - n;
                if (row >= 0 && row < m) {
                    triplets.emplace_back(row, j, it.value());
                }
            }
        }
        A_out.setFromTriplets(triplets.begin(), triplets.end());
        return A_out;
    }

    friend struct QDLDLTWrapper;

    /** QDLDLT wrapper: builds augmented system from A + theta/regP/regD
     *  with BK pivoting + iterative refinement. */
    struct QDLDLTWrapper : public SolverBase {
        SparseSolver* parent = nullptr;
        ipm::QDLDLT qd;
        int info_code = 0;

        void
        factorizeMatrix(const Eigen::SparseMatrix< double, Eigen::ColMajor, int >& /*S*/) override {
            try {
                Eigen::SparseMatrix< double, Eigen::ColMajor, int > A_copy(parent->extractA());
                qd.analyzePattern(A_copy);

                std::vector< ipm::QDReal > theta_v(parent->theta.data(),
                                                   parent->theta.data() + parent->n);
                std::vector< ipm::QDReal > regP_v(parent->regP.data(),
                                                  parent->regP.data() + parent->n);
                std::vector< ipm::QDReal > regD_v(parent->regD.data(),
                                                  parent->regD.data() + parent->m);
                qd.factorize(theta_v, regP_v, regD_v);
                info_code = 0;
            } catch (...) {
                info_code = 1;
            }
        }

        Eigen::VectorXd solve(const Eigen::VectorXd& rhs) override {
            try {
                std::vector< ipm::QDReal > rhs_v(rhs.data(), rhs.data() + rhs.size());
                const std::vector< ipm::QDReal > theta_v(parent->theta.data(),
                                                        parent->theta.data() + parent->n);
                const std::vector< ipm::QDReal > regP_v(parent->regP.data(),
                                                       parent->regP.data() + parent->n);
                const std::vector< ipm::QDReal > regD_v(parent->regD.data(),
                                                       parent->regD.data() + parent->m);
                auto result = qd.solveWithRefinement(rhs_v, theta_v, regP_v, regD_v).first;
                Eigen::VectorXd out(static_cast< int >(result.size()));
                for (int i = 0; i < static_cast< int >(result.size()); ++i) {
                    out[i] = result[static_cast< size_t >(i)];
                }
                return out;
            } catch (...) {
                return invalidSolution(rhs.size());
            }
        }

        void reset() override {
            qd = ipm::QDLDLT();
            info_code = 0;
            // parent stays valid — points to SparseSolver::ls member
        }

        int info() override {
            return info_code;
        }
    };

    struct HiPOLDLTWrapper : public SolverBase {
        SparseSolver* parent = nullptr;
        ipm::HiPOLDLT hipo;
        int info_code = 0;

        void
        factorizeMatrix(const Eigen::SparseMatrix< double, Eigen::ColMajor, int >& /*S*/) override {
            try {
                Eigen::SparseMatrix< double, Eigen::ColMajor, int > A_copy(parent->extractA());
                hipo.analyzePattern(A_copy);

                std::vector< ipm::HReal > theta_v(parent->theta.data(),
                                                  parent->theta.data() + parent->n);
                std::vector< ipm::HReal > regP_v(parent->regP.data(),
                                                 parent->regP.data() + parent->n);
                std::vector< ipm::HReal > regD_v(parent->regD.data(),
                                                 parent->regD.data() + parent->m);
                hipo.factorize(theta_v, regP_v, regD_v);
                info_code = 0;
            } catch (...) {
                info_code = 1;
            }
        }

        Eigen::VectorXd solve(const Eigen::VectorXd& rhs) override {
            try {
                std::vector< ipm::HReal > rhs_v(rhs.data(), rhs.data() + rhs.size());
                std::vector< ipm::HReal > theta_v(parent->theta.data(),
                                                  parent->theta.data() + parent->n);
                std::vector< ipm::HReal > regP_v(parent->regP.data(),
                                                 parent->regP.data() + parent->n);
                std::vector< ipm::HReal > regD_v(parent->regD.data(),
                                                 parent->regD.data() + parent->m);
                auto [result, refinement_iters] =
                    hipo.solveWithRefinement(rhs_v, theta_v, regP_v, regD_v);
                (void) refinement_iters;
                Eigen::VectorXd out(static_cast< int >(result.size()));
                for (int i = 0; i < static_cast< int >(result.size()); ++i) {
                    out[i] = result[static_cast< size_t >(i)];
                }
                return out;
            } catch (...) {
                return invalidSolution(rhs.size());
            }
        }

        void reset() override {
            hipo = ipm::HiPOLDLT();
            info_code = 0;
            // parent stays valid — points to SparseSolver::ls member
        }

        int info() override {
            return info_code;
        }
    };

    /** Normal-equations wrapper: solves (A Theta^-1 A^T + R_d) dy = ... and
     *  recovers dx, bypassing the augmented system entirely. */
    struct NormalEqWrapper : public SolverBase {
        SparseSolver* parent = nullptr;
        ipm::NormalEqLDLT ne;
        int info_code = 0;
        int last_n = -1;

        void
        factorizeMatrix(const Eigen::SparseMatrix< double, Eigen::ColMajor, int >& /*S*/) override {
            try {
                Eigen::SparseMatrix< double, Eigen::ColMajor, int > A_copy(parent->extractA());
                if (parent->n != last_n) {
                    ne.analyzePattern(A_copy);
                    last_n = parent->n;
                }

                std::vector< ipm::NEReal > theta_v(parent->theta.data(),
                                                   parent->theta.data() + parent->n);
                std::vector< ipm::NEReal > regP_v(parent->regP.data(),
                                                  parent->regP.data() + parent->n);
                std::vector< ipm::NEReal > regD_v(parent->regD.data(),
                                                  parent->regD.data() + parent->m);
                ne.factorize(theta_v, regP_v, regD_v);
                info_code = 0;
            } catch (...) {
                info_code = 1;
            }
        }

        /** rhs is the stacked augmented-system RHS: [xi_d (n); xi_p (m)]. */
        Eigen::VectorXd solve(const Eigen::VectorXd& rhs) override {
            try {
                const int n = ne.n();
                const int m = ne.m();
                std::vector< ipm::NEReal > xi_d(rhs.data(), rhs.data() + n);
                std::vector< ipm::NEReal > xi_p(rhs.data() + n, rhs.data() + n + m);
                auto [dx, dy] = ne.solve(xi_d, xi_p);

                Eigen::VectorXd out(n + m);
                for (int i = 0; i < n; ++i)
                    out[i] = dx[static_cast< size_t >(i)];
                for (int i = 0; i < m; ++i)
                    out[n + i] = dy[static_cast< size_t >(i)];
                return out;
            } catch (...) {
                return invalidSolution(rhs.size());
            }
        }

        void reset() override {
            ne = ipm::NormalEqLDLT();
            info_code = 0;
            last_n = -1;
        }

        int info() override {
            return info_code;
        }
    };

    /** Picks between the augmented-system (HiPOLDLT) and normal-equations
     *  paths once per analyzePattern, using a structural fill estimate —
     *  the sparsity pattern (and hence the right choice) is invariant
     *  across IPM iterations, so this only runs when n/m change. */
    struct AutoWrapper : public SolverBase {
        SparseSolver* parent = nullptr;
        HiPOLDLTWrapper aug;
        NormalEqWrapper ne;
        bool use_normal_eq = false;
        int last_n = -1;
        int info_code = 0;

        void
        factorizeMatrix(const Eigen::SparseMatrix< double, Eigen::ColMajor, int >& S) override {
            if (parent->n != last_n) {
                Eigen::SparseMatrix< double, Eigen::ColMajor, int > A_copy(parent->extractA());
                auto est = ipm::estimate_fill(A_copy);
                use_normal_eq = est.normal_eq_nnz < est.augmented_nnz;
                last_n = parent->n;
            }
            aug.parent = parent;
            ne.parent = parent;
            if (use_normal_eq) {
                ne.factorizeMatrix(S);
                info_code = ne.info_code;
            } else {
                aug.factorizeMatrix(S);
                info_code = aug.info_code;
            }
        }

        Eigen::VectorXd solve(const Eigen::VectorXd& rhs) override {
            return use_normal_eq ? ne.solve(rhs) : aug.solve(rhs);
        }

        void reset() override {
            aug.reset();
            ne.reset();
            use_normal_eq = false;
            last_n = -1;
            info_code = 0;
        }

        int info() override {
            return info_code;
        }
    };

    SolverBase* solver=nullptr;
};
