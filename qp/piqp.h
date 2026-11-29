/// piqp.h — Proximal Interior-Point Quadratic Program (PIQP) Solver
///
/// Interior-point method for convex QPs with robustness enhancements
/// via proximal-center updates. Suitable for small-to-medium-scale problems.
///
/// Problem form:
///   minimize  ½ x'Px + q'x
///   s.t.      Ax = b  (equality constraints)
///             Gx ≤ h  (inequality constraints)
///
/// Features:
///   - Predictor-corrector step with centrality correction (sigma)
///   - Proximal-center updates for improved robustness
///   - Fraction-to-boundary rule with margin (tau ≈ 0.995)
///   - Pattern-reuse LLT factorizations (Ψ = P + ρI + (1/δ)AᵀM⁻¹A + GᵀWG)
///   - Equilibrated pivoted augmented Newton solve if reduced factorization fails
///   - Warm-start support for iterative SQP loops
///   - Adaptive penalty scaling (rho, delta)
///
/// Note: Assumes sparse P, A, G. Constraint proximal terms use row metrics;
/// general variable/cost scaling must be applied by the user.

#pragma once
#include "qp/common/problem.h"

#include <Eigen/Dense>
#include <Eigen/Sparse>
#include <Eigen/SparseLU>
#include "../linear_system/common/linear_solve_quality.h"
#include "../linear_system/common/kkt_equilibration.h"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <iostream>
#include <limits>
#include <optional>
#include <stdexcept>
#include <vector>
#include <cstdint>
#include <utility>

namespace piqp {

using Vector = Eigen::VectorXd;
using SparseMatrix = Eigen::SparseMatrix<double, Eigen::ColMajor, int>;

/// Configuration for PIQP interior-point solver.
struct PIQPSettings {
    double eps_abs = 1e-6;  /// absolute tolerance
    double eps_rel = 1e-6;  /// relative tolerance (scaled by problem magnitude)
    int max_iter = 300;  /// max iterations

    /// Proximal method parameters (Algorithm 2 in Schwan et al. 2023)
    double rho_init = 1e-2;  /// initial x-proximal penalty
    double delta_init = 1e-1;  /// initial constraint-proximal penalty
    // Larger floors can retain proximal bias after complementarity closes on
    // ill-conditioned LPs. Keep the defaults at the diagonal regularization
    // scale; callers can still request larger floors explicitly.
    double rho_floor = 1e-12;  /// min rho (prevent over-shrinking)
    double delta_floor = 1e-12;  /// min delta

    /// Step acceptance
    double tau = 0.995;  /// fraction-to-boundary margin

    /// Numeric stability and logging
    double reg_eps = 1e-12;  /// regularization on Ψ diagonal
    bool verbose = false;  /// print iteration summary

    /// Slack/multiplier lower bound
    double min_slack = 1e-16;  /// positivity floor in row-normalized slack/dual units

    // Constraint proximal terms use row metrics; general Ruiz/cost scaling
    // is not implemented internally (unlike OSQP).
    // Scaling must be applied to P,q,A,b,G,h before calling setup().
    // These fields are kept for API compatibility only.
    bool scale = false;
    int ruiz_iters = 4;
    double scale_eps = 1e-3;
    bool cost_scaling = false;
};

struct PIQPResiduals {
    double eq_inf = 0.0;
    double ineq_inf = 0.0;
    double stat_inf = 0.0;
    double gap = 0.0;
};

/// Solution and iteration statistics.
struct PIQPResult {
    std::string status;  /// "solved", "max_iter", "numerical_error"
    int iterations = 0;
    Vector x;  /// primal solution
    Vector s;  /// slack variables (s ≥ 0)
    Vector y;  /// equality multipliers
    Vector z;  /// inequality multipliers (μ ≥ 0)

    double obj_val = 0.0;  /// ½xᵀPx + qᵀx
    PIQPResiduals residuals;  /// constraint violation, stationarity, duality gap
    std::uint64_t augmented_factorizations = 0, augmented_solves = 0; // successful LU factors / triangular solves
    double max_augmented_backward_error = 0.; // maximum accepted componentwise error against the unscaled KKT
};

/// Interior-point solver for convex QPs (sparse matrices only).
class piqp_solver {
   public:
    explicit piqp_solver(const PIQPSettings& settings = PIQPSettings{})
        : settings_(settings) {
        validateSettings_(settings_);
    }

    /// Configure problem: minimize ½xᵀPx + qᵀx s.t. Ax=b, Gx≤h.
    /// Constraint blocks may be omitted; each supplied matrix requires its RHS.
    /// Pattern analyzed at setup time.
    piqp_solver& setup(const SparseMatrix& P, const Vector& q,
                      const std::optional<SparseMatrix>& A = std::nullopt,
                      const std::optional<Vector>& b = std::nullopt,
                      const std::optional<SparseMatrix>& G = std::nullopt,
                      const std::optional<Vector>& h = std::nullopt) {
        validateProblem(P, q, A ? &*A : nullptr, b ? &*b : nullptr,
                        G ? &*G : nullptr, h ? &*h : nullptr);
        n_ = static_cast<int>(q.size());
        P_ = P;  // assumed symmetric; Ψ uses lower triangle via LLT
        q_ = q;

        if (A && b) {
            A_ = *A;
            b_ = *b;
            p_ = static_cast<int>(A_.rows());
        } else {
            A_.resize(0, n_);
            A_.data().squeeze();
            b_.resize(0);
            p_ = 0;
        }

        if (G && h) {
            G_ = *G;
            h_ = *h;
            m_ = static_cast<int>(G_.rows());
        } else {
            G_.resize(0, n_);
            G_.data().squeeze();
            h_.resize(0);
            m_ = 0;
        }

        cacheInequalityMetric_();

        // Parameters
        delta_ = settings_.delta_init;
        rho_ = settings_.rho_init;

        // Iterates
        x_.setZero(n_);
        if (p_ > 0)
            y_.setZero(p_);
        else
            y_.resize(0);
        if (m_ > 0) {
            s_ = inequality_scale_;
            z_ = inequality_scale_.cwiseInverse();
        } else {
            s_.resize(0);
            z_.resize(0);
        }

        // Prox centers
        xi_ = x_;
        if (p_ > 0)
            lambda_ = y_;
        else
            lambda_.resize(0);
        if (m_ > 0)
            nu_ = z_;
        else
            nu_.resize(0);

        cacheEqualityGram_();

        // Prepare Ψ pattern once (pattern = P ∪ AᵀA ∪ GᵀG ∪ I)
        buildPsiPattern_();

        return *this;
    }

    /// Run the predictor-corrector interior-point algorithm.
    /// Returns PIQPResult with solution, status, and residuals.
    PIQPResult solve() {
        augmented_factorizations_=augmented_solves_=0;
        max_augmented_backward_error_=0.;
        std::string status = "max_iter";
        int iters = settings_.max_iter;

        auto [p_prev, d_prev] = measuresPkDk();
        double sz_prev = (m_ > 0) ? s_.dot(z_) : 0.0;

        // Reused temporaries
        Vector rx_aff(n_), ry_aff((p_ > 0) ? p_ : 0), rz_aff((m_ > 0) ? m_ : 0),
            rs_aff((m_ > 0) ? m_ : 0);
        Vector dx_aff(n_), dy_aff((p_ > 0) ? p_ : 0), dz_aff((m_ > 0) ? m_ : 0),
            ds_aff((m_ > 0) ? m_ : 0);
        Vector dx_cor(n_), dy_cor((p_ > 0) ? p_ : 0), dz_cor((m_ > 0) ? m_ : 0),
            ds_cor((m_ > 0) ? m_ : 0);
        Vector Ax((p_ > 0) ? p_ : 0), Gx((m_ > 0) ? m_ : 0);
        Vector lambda_weights((m_ > 0) ? m_ : 0);
        Vector ones_m;
        if (m_ > 0)
            ones_m = Vector::Ones(m_);
        else
            ones_m.resize(0);
        Vector s_a((m_ > 0) ? m_ : 0), z_a((m_ > 0) ? m_ : 0);

        for (iter_ = 0; iter_ < settings_.max_iter; ++iter_) {
            const double inv_delta = (p_ > 0) ? (1.0 / delta_) : 0.0;

            // Reduced weights W = diag( (s./z + δ)^{-1} )
            if (m_ > 0) lambda_weights = buildReducedWeights(s_, z_);

            // Cache Ax, Gx
            if (p_ > 0) Ax.noalias() = A_ * x_;
            if (m_ > 0) Gx.noalias() = G_ * x_;

            // -------- Affine RHS --------
            rx_aff.noalias() = -(P_ * x_ + q_ + rho_ * (x_ - xi_));
            if (p_ > 0) rx_aff.noalias() -= A_.transpose() * y_;
            if (m_ > 0) rx_aff.noalias() -= G_.transpose() * z_;

            if (p_ > 0)
                ry_aff = -(Ax + delta_ * equality_metric_.cwiseProduct(lambda_ - y_) - b_);
            else
                ry_aff.resize(0);

            if (m_ > 0) {
                rz_aff = -(Gx + delta_ * inequality_metric_.cwiseProduct(nu_ - z_) - h_ + s_);
                rs_aff = -(s_.cwiseProduct(z_));
            } else {
                rz_aff.resize(0);
                rs_aff.resize(0);
            }

            // The predictor and corrector differ only in their RHS. Assemble
            // and factorize the reduced matrix once for both directions.
            if (!factorizePsiNewton_(lambda_weights, inv_delta)) {
                status = "numerical_error";
                iters = iter_;
                break;
            }
            solvePsiNewton_(rx_aff, ry_aff, rz_aff, rs_aff, lambda_weights,
                            inv_delta, dx_aff, dy_aff, dz_aff, ds_aff);

            if (!dx_aff.allFinite() || !dy_aff.allFinite() ||
                !dz_aff.allFinite() || !ds_aff.allFinite()) {
                status = "numerical_error";
                iters = iter_;
                break;
            }

            // Fraction-to-boundary & sigma
            const double alpha_aff = fractionToBoundary(s_, ds_aff, z_, dz_aff);
            const double mu = (m_ > 0) ? (s_.dot(z_) / std::max(1, m_)) : 0.0;
            double sigma = 0.0;
            if (m_ > 0) {
                s_a.noalias() = s_ + alpha_aff * ds_aff;
                z_a.noalias() = z_ + alpha_aff * dz_aff;
                const double num = s_a.dot(z_a);
                const double den = std::max(1e-30, s_.dot(z_));
                const double eta = num / den;
                sigma = std::max(0.0, std::min(1.0, std::pow(eta, 3)));
            }

            // -------- Corrector RHS (only rs changes) --------
            Vector rs_cor((m_ > 0) ? m_ : 0);
            if (m_ > 0) {
                rs_cor.noalias() = -(s_.cwiseProduct(z_)) -
                                   ds_aff.cwiseProduct(dz_aff) +
                                   sigma * mu * ones_m;
            } else {
                rs_cor.resize(0);
            }

            // Without inequalities the corrector RHS is identical.
            if (m_ == 0) {
                dx_cor = dx_aff;
                dy_cor = dy_aff;
                dz_cor = dz_aff;
                ds_cor = ds_aff;
            } else {
                solvePsiNewton_(rx_aff, ry_aff, rz_aff, rs_cor, lambda_weights,
                                inv_delta, dx_cor, dy_cor, dz_cor, ds_cor);
            }

            if (!dx_cor.allFinite() || !dy_cor.allFinite() ||
                !dz_cor.allFinite() || !ds_cor.allFinite()) {
                status = "numerical_error";
                iters = iter_;
                break;
            }

            // -------- Take step (separate primal and dual steps per PIQP) --------
            // Calculate step in the non-negative orthant for s and z separately
            double alpha_s = 1.0, alpha_z = 1.0;
            if (m_ > 0) {
                for (int i = 0; i < m_; ++i) {
                    if (ds_cor(i) < 0) alpha_s = std::min(alpha_s, -s_(i) / ds_cor(i));
                    if (dz_cor(i) < 0) alpha_z = std::min(alpha_z, -z_(i) / dz_cor(i));
                }
            }
            // avoid getting to close to the boundary
            const double primal_step = alpha_s * settings_.tau;
            const double dual_step = alpha_z * settings_.tau;

            // Validate all candidate iterates before committing any component.
            if (!(x_ + primal_step * dx_cor).allFinite() ||
                !(y_ + dual_step * dy_cor).allFinite() ||
                !(s_ + primal_step * ds_cor).allFinite() ||
                !(z_ + dual_step * dz_cor).allFinite()) {
                status = "numerical_error";
                iters = iter_;
                break;
            }

            x_ += primal_step * dx_cor;
            if (p_ > 0) y_ += dual_step * dy_cor;
            if (m_ > 0) {
                s_ += primal_step * ds_cor;
                z_ += dual_step * dz_cor;
                s_ = s_.cwiseMax(settings_.min_slack * inequality_scale_);
                z_ = z_.cwiseMax(settings_.min_slack * inequality_scale_.cwiseInverse());
            }

            // An unrepresentable gap cannot certify convergence.
            if (!std::isfinite(dualityGap())) {
                status = "numerical_error";
                iters = iter_ + 1;
                break;
            }

            // Termination
            if (checkTermination()) {
                status = "solved";
                iters = iter_ + 1;
                break;
            }

            // Algorithm 2 updates
            auto [p_new, d_new] = measuresPkDk();
            const double sz_new = (m_ > 0) ? s_.dot(z_) : sz_prev;
            // Equality-only problems have no complementarity signal. Reduce
            // their proximal penalties geometrically instead of retaining the
            // initial regularization indefinitely (which stalls small rows).
            // Only a decrease in complementarity represents progress. An
            // increase can be arbitrarily large during infeasible-start steps;
            // taking its absolute relative change makes the penalty factors
            // negative and prematurely collapses both penalties to their floors.
            const double reduction =
                (sz_prev>0. && sz_new>=0. && sz_new<sz_prev) ? 1.-sz_new/sz_prev : 0.;
            // A geometric reduction also removes proximal bias when
            // complementarity stalls or grows after a problem update. The
            // progress signal can accelerate this reduction, never reverse it
            // or make its factor negative.
            const double r = (m_ == 0) ? 0.5 : std::max(0.5, reduction);

            // Without inequalities there is no complementarity reduction to
            // drive the penalty updates. Take a proximal-point step by moving
            // both centers; otherwise a transient increase in stationarity
            // can freeze xi at its initial value and leave a rho*x bias.
            // Once a residual is already below the absolute stopping
            // tolerance, roundoff need not provide another 5% decrease.
            // Keep moving its proximal center so complementarity can close.
            if (m_ == 0 || p_new <= std::max(0.95 * p_prev, settings_.eps_abs)) {
                if (p_ > 0) lambda_ = y_;
                if (m_ > 0) nu_ = z_;
                delta_ = (1.0 - r) * delta_;
            } else {
                delta_ = (1.0 - r / 3.0) * delta_;
            }

            if (m_ == 0 || d_new <= std::max(0.95 * d_prev, settings_.eps_abs)) {
                xi_ = x_;
                rho_ = (1.0 - r) * rho_;
            } else {
                rho_ = (1.0 - r / 3.0) * rho_;
            }

            delta_ = std::max(delta_, settings_.delta_floor);
            rho_ = std::max(rho_, settings_.rho_floor);

            p_prev = p_new;
            d_prev = d_new;
            sz_prev = sz_new;

            if (settings_.verbose) {
                std::cout << "[PIQP] it " << iter_ << "  rho=" << rho_
                          << "  delta=" << delta_ << std::endl;
            }
        }

        // Objective
        double obj_val = 0.0;
        if (n_ > 0) {
            Vector Px = P_ * x_;
            obj_val = 0.5 * x_.dot(Px) + q_.dot(x_);
        }

        // Residuals for report
        auto [r_eq_final, r_ineq_final] = primalBlock();
        Vector r_stat_final = dualStationarity();

        PIQPResult R;
        R.status = status;
        R.iterations = iters;
        R.x = x_;
        R.s = s_;
        R.y = y_;
        R.z = z_;
        R.obj_val = obj_val;
        R.residuals.eq_inf =
            (p_ > 0) ? r_eq_final.lpNorm<Eigen::Infinity>() : 0.0;
        R.residuals.ineq_inf =
            (m_ > 0) ? r_ineq_final.lpNorm<Eigen::Infinity>() : 0.0;
        R.residuals.stat_inf = r_stat_final.lpNorm<Eigen::Infinity>();
        R.residuals.gap = std::abs(dualityGap());
        R.augmented_factorizations=augmented_factorizations_;
        R.augmented_solves=augmented_solves_;
        R.max_augmented_backward_error=max_augmented_backward_error_;

        if (!std::isfinite(R.obj_val) || !std::isfinite(R.residuals.eq_inf) ||
            !std::isfinite(R.residuals.ineq_inf) || !std::isfinite(R.residuals.stat_inf) ||
            !std::isfinite(R.residuals.gap))
            R.status = "numerical_error";
        status_ = R.status;
        return R;
    }

    /// Query solution state and settings.
    const PIQPSettings& getSettings() const { return settings_; }
    const Vector& getX() const { return x_; }
    const Vector& getS() const { return s_; }
    const Vector& getY() const { return y_; }
    const Vector& getZ() const { return z_; }
    int getIterations() const { return iter_; }
    const std::string& getStatus() const { return status_; }

   public:
    /// Warm-start the solver with initial iterates (x, y, z, s).
    /// std::nullopt leaves the corresponding variable in place.
    /// Set copy_to_prox_centers=true to sync prox centers (xi, lambda, nu).
    piqp_solver& warm_start(const std::optional<Vector>& x = std::nullopt,
                           const std::optional<Vector>& y = std::nullopt,
                           const std::optional<Vector>& z = std::nullopt,
                           const std::optional<Vector>& s = std::nullopt,
                           bool copy_to_prox_centers = true) {
        validateWarmVector_(x, n_);
        validateWarmVector_(y, p_);
        validateWarmVector_(z, m_);
        validateWarmVector_(s, m_);
        if (x) {
            x_ = *x;
        }
        if (p_ > 0 && y) {
            y_ = *y;
        }
        if (m_ > 0 && z) {
            z_ = z->cwiseMax(settings_.min_slack * inequality_scale_.cwiseInverse());
        }
        if (m_ > 0 && s) {
            s_ = s->cwiseMax(settings_.min_slack * inequality_scale_);
        }
        if (copy_to_prox_centers) {
            xi_ = x_;
            if (p_ > 0) lambda_ = y_;
            if (m_ > 0) nu_ = z_;
        }
        return *this;
    }

    // Explicit prox-center warm start (does not touch x,y,z,s)
    piqp_solver& set_prox_centers(const std::optional<Vector>& xi,
                                 const std::optional<Vector>& lambda,
                                 const std::optional<Vector>& nu) {
        validateWarmVector_(xi, n_);
        validateWarmVector_(lambda, p_);
        validateWarmVector_(nu, m_);
        if (xi) {
            xi_ = *xi;
        }
        if (p_ > 0 && lambda) {
            lambda_ = *lambda;
        }
        if (m_ > 0 && nu) {
            nu_ = nu->cwiseMax(settings_.min_slack * inequality_scale_.cwiseInverse());
        }
        return *this;
    }

    // Convenience: prime next solve with the solver's current iterates.
    // (also primes prox centers unless also_prox=false)
    piqp_solver& use_last_as_warm_start(bool also_prox = true) {
        if (also_prox) {
            xi_ = x_;
            if (p_ > 0) lambda_ = y_;
            if (m_ > 0) nu_ = z_;
        }
        return *this;
    }

    // Quick knobs to reset proximal penalties before a new solve
    piqp_solver& set_prox_params(double rho, double delta) {
        if (!std::isfinite(rho) || !std::isfinite(delta) || rho < 0. || delta < 0.)
            throw std::invalid_argument("PIQP: proximal penalties must be finite and nonnegative");
        rho_ = std::max(rho, settings_.rho_floor);
        delta_ = std::max(delta, settings_.delta_floor);
        return *this;
    }

    // ---- Numeric update for SQP loops (pattern-stable fast path) ----
    // Update values of P,q,A,b,G,h. same_pattern=true attempts symbolic reuse
    // after verifying matrix structure; a structural change rebuilds Ψ.
    // same_pattern=false forces symbolic analysis even if the pattern matches.
    piqp_solver& update_values(
        const SparseMatrix& P, const Vector& q,
        const std::optional<SparseMatrix>& A = std::nullopt,
        const std::optional<Vector>& b = std::nullopt,
        const std::optional<SparseMatrix>& G = std::nullopt,
        const std::optional<Vector>& h = std::nullopt,
        bool same_pattern = true) {
        if (q.size() != n_)
            throw std::invalid_argument("PIQP: update cannot change the number of variables");
        validateProblem(P, q, A ? &*A : &A_, b ? &*b : &b_,
                        G ? &*G : &G_, h ? &*h : &h_);
        const bool rebuild_pattern = !same_pattern || !sameSparsity(P_, P) ||
            (A && !sameSparsity(A_, *A)) || (G && !sameSparsity(G_, *G));
        P_ = P;
        q_ = q;

        if (A) {
            assert(A->cols() == n_);
            A_ = *A;
            p_ = int(A_.rows());
        }
        if (b) {
            b_ = *b;
        }
        if (G) {
            assert(G->cols() == n_);
            G_ = *G;
            m_ = int(G_.rows());
        }
        if (h) {
            h_ = *h;
        }

        // A RHS/cost/Hessian-only update leaves the equality metric valid.
        if (A) cacheEqualityGram_();
        if (G) cacheInequalityMetric_();

        if (rebuild_pattern) {
            psi_symbolic_done_ = false;
            buildPsiPattern_();
        }

        // Ensure sizes of iterates & prox centers remain consistent
        resize_iterates_if_needed_();
        // Retain the primal-dual warm start, but restart the proximal schedule
        // for the new problem. Inheriting floor-level penalties and stale
        // centers can leave a nonzero regularization bias that never improves.
        rho_ = settings_.rho_init;
        delta_ = settings_.delta_init;
        xi_ = x_;
        lambda_ = y_;
        nu_ = z_;

        return *this;
    }

   private:
    // InnerIterator covers both compressed and uncompressed Eigen storage.
    static bool sameSparsity(const SparseMatrix& left, const SparseMatrix& right) {
        if (left.rows() != right.rows() || left.cols() != right.cols() ||
            left.nonZeros() != right.nonZeros()) return false;
        for (int j = 0; j < left.outerSize(); ++j) {
            SparseMatrix::InnerIterator a(left, j), b(right, j);
            for (; a && b; ++a, ++b)
                if (a.row() != b.row()) return false;
            if (a || b) return false;
        }
        return true;
    }

    static void validateSettings_(const PIQPSettings& s) {
        auto nonnegative = [](double value) { return std::isfinite(value) && value >= 0.; };
        auto positive = [](double value) { return std::isfinite(value) && value > 0.; };
        if (!nonnegative(s.eps_abs) || !nonnegative(s.eps_rel) || s.max_iter < 0)
            throw std::invalid_argument("PIQP: tolerances must be finite and nonnegative; max_iter must be nonnegative");
        if (!nonnegative(s.rho_init) || !nonnegative(s.rho_floor) || s.rho_floor > s.rho_init ||
            !positive(s.delta_init) || !positive(s.delta_floor) || s.delta_floor > s.delta_init ||
            !std::isfinite(1. / s.delta_floor))
            throw std::invalid_argument("PIQP: invalid proximal penalty settings");
        if (!std::isfinite(s.tau) || s.tau <= 0. || s.tau >= 1.)
            throw std::invalid_argument("PIQP: tau must be finite and strictly between zero and one");
        if (!nonnegative(s.reg_eps) || !positive(s.min_slack))
            throw std::invalid_argument("PIQP: regularization must be finite and nonnegative; min_slack must be finite and positive");
    }

    static void validateWarmVector_(const std::optional<Vector>& value, int size) {
        if (value && (value->size() != size || !value->allFinite()))
            throw std::invalid_argument("PIQP: warm-start vector must have matching size and finite entries");
    }

    static void validateProblem(const SparseMatrix& P, const Vector& q,
                                const SparseMatrix* A, const Vector* b,
                                const SparseMatrix* G, const Vector* h) {
        if (P.rows() != q.size() || P.cols() != q.size())
            throw std::invalid_argument("PIQP: P dimensions must match q");
        if (bool(A) != bool(b) || bool(G) != bool(h))
            throw std::invalid_argument("PIQP: constraint matrices and RHS vectors must be supplied together");
        if ((A && (A->cols() != q.size() || A->rows() != b->size())) ||
            (G && (G->cols() != q.size() || G->rows() != h->size())))
            throw std::invalid_argument("PIQP: constraint dimensions do not match");
        if (!q.allFinite() || (b && !b->allFinite()) || (h && !h->allFinite()))
            throw std::invalid_argument("PIQP: vectors must be finite");
        for (const SparseMatrix* matrix : {&P, A, G}) {
            if (!matrix) continue;
            for (int j = 0; j < matrix->outerSize(); ++j)
                for (SparseMatrix::InnerIterator it(*matrix, j); it; ++it)
                    if (!std::isfinite(it.value()))
                        throw std::invalid_argument("PIQP: matrix entries must be finite");
        }
    }

    void resize_iterates_if_needed_() {
        if (int(x_.size()) != n_) x_.setZero(n_);
        if (p_ > 0) {
            if (int(y_.size()) != p_) y_.setZero(p_);
            if (int(lambda_.size()) != p_) lambda_.setZero(p_);
        } else {
            y_.resize(0);
            lambda_.resize(0);
        }
        if (m_ > 0) {
            if (int(s_.size()) != m_) s_ = inequality_scale_;
            if (int(z_.size()) != m_) z_ = inequality_scale_.cwiseInverse();
            s_ = s_.cwiseMax(settings_.min_slack * inequality_scale_);
            z_ = z_.cwiseMax(settings_.min_slack * inequality_scale_.cwiseInverse());
            if (int(nu_.size()) != m_) nu_ = z_;
        } else {
            s_.resize(0);
            z_.resize(0);
            nu_.resize(0);
        }
        if (int(xi_.size()) != n_) xi_ = x_;
    }

    // ---------- data ----------
    PIQPSettings settings_;

    // problem data (sparse only)
    SparseMatrix P_, A_, G_;
    Vector q_, b_, h_;
    int n_ = 0, p_ = 0, m_ = 0;

    // precomputed
    SparseMatrix AtA_;  // Aᵀ M^{-1} A, with row metric M
    Vector equality_metric_, equality_inv_metric_;
    Vector inequality_scale_, inequality_metric_;

    // iterates
    Vector x_, s_, y_, z_;
    Vector xi_, lambda_, nu_;
    double delta_ = 0.0, rho_ = 0.0;

    // stats
    int iter_ = 0;
    std::string status_ = "unknown";

    // ---------- Ψ factorization with analyzePattern ----------
    bool psi_symbolic_done_ = false;
    Eigen::SimplicialLLT<SparseMatrix, Eigen::Lower> chol_;
    SparseMatrix psi_pattern_;  // pattern-only matrix (no numerical values)
    SparseMatrix augmented_matrix_;
    Eigen::SparseLU<SparseMatrix> augmented_lu_;
    std::vector<int> augmented_exponents_;
    bool augmented_active_=false, augmented_symbolic_done_=false;
    std::uint64_t augmented_factorizations_=0,augmented_solves_=0;
    double max_augmented_backward_error_=0.;

    void buildPsiPattern_() {
        augmented_active_=augmented_symbolic_done_=false;
        // Pattern = P ∪ AᵀA ∪ GᵀG ∪ I
        SparseMatrix I(n_, n_);
        I.setIdentity();

        SparseMatrix GtG;
        if (m_ > 0) {
            GtG = G_.transpose() * G_;
            GtG.makeCompressed();
        } else {
            GtG.resize(0, 0);
            GtG.data().squeeze();
        }

        psi_pattern_.resize(n_, n_);
        psi_pattern_.setZero();
        // Use triplets to form union of patterns
        std::vector<Eigen::Triplet<double, int>> T;
        T.reserve(P_.nonZeros() + AtA_.nonZeros() + GtG.nonZeros() + n_);

        // helper to append pattern (values = 1.0)
        auto push_pattern = [&](const SparseMatrix& M) {
            for (int k = 0; k < M.outerSize(); ++k) {
                for (SparseMatrix::InnerIterator it(M, k); it; ++it) {
                    T.emplace_back(it.row(), it.col(), 1.0);
                }
            }
        };
        if (P_.rows() == n_) push_pattern(P_);
        if (AtA_.rows() == n_) push_pattern(AtA_);
        if (GtG.rows() == n_) push_pattern(GtG);
        push_pattern(I);

        psi_pattern_.setFromTriplets(T.begin(), T.end());
        psi_pattern_.makeCompressed();

        // Run analyzePattern once on this pattern
        chol_.analyzePattern(psi_pattern_.selfadjointView<Eigen::Lower>());
        psi_symbolic_done_ = true;
    }

    // Assemble and factor numeric Ψ once per predictor-corrector iteration.
    // A diagonal dual-proximal metric makes the equality Newton equations
    // invariant to row units: M_ii = ||A_i||_inf^2. Original data, duals and
    // stopping residuals retain their public units. Zero rows use unit weight.
    void cacheEqualityGram_() {
        Vector row_scale = Vector::Zero(p_);
        for (int j = 0; j < A_.outerSize(); ++j)
            for (SparseMatrix::InnerIterator it(A_, j); it; ++it)
                row_scale[it.row()] = std::max(row_scale[it.row()], std::abs(it.value()));
        equality_metric_.resize(p_);
        equality_inv_metric_.resize(p_);
        for (int i = 0; i < p_; ++i) {
            const double scale = row_scale[i] == 0. ? 1. :
                std::clamp(row_scale[i], 1e-75, 1e75); // keep squared weights representable
            row_scale[i] = scale;
            equality_metric_[i] = scale * scale;
            equality_inv_metric_[i] = (1. / scale) / scale;
        }
        if (p_ == 0) {
            AtA_.resize(0, 0);
            AtA_.data().squeeze();
            return;
        }
        SparseMatrix normalized = A_;
        for (int j = 0; j < normalized.outerSize(); ++j)
            for (SparseMatrix::InnerIterator it(normalized, j); it; ++it)
                it.valueRef() /= row_scale[it.row()];
        AtA_ = normalized.transpose() * normalized;
        AtA_.makeCompressed();
    }

    void cacheInequalityMetric_() {
        inequality_scale_ = Vector::Zero(m_);
        for (int j = 0; j < G_.outerSize(); ++j)
            for (SparseMatrix::InnerIterator it(G_, j); it; ++it)
                inequality_scale_[it.row()] = std::max(inequality_scale_[it.row()], std::abs(it.value()));
        for (int i = 0; i < m_; ++i)
            inequality_scale_[i] = inequality_scale_[i] == 0. ? 1. :
                std::clamp(inequality_scale_[i], 1e-75, 1e75);
        inequality_metric_ = inequality_scale_.cwiseProduct(inequality_scale_);
    }

    bool factorizePsiNewton_(const Vector& lambda_weights, double inv_delta) {
        augmented_active_=false;
        // ---- assemble Ψ numerically (pattern fixed) ----
        SparseMatrix Psi(n_, n_);
        Psi = P_;

        // + rho I + reg I
        {
            SparseMatrix I(n_, n_);
            I.setIdentity();
            if (rho_ != 0.0) Psi += rho_ * I;
            if (settings_.reg_eps != 0.0) Psi += settings_.reg_eps * I;
        }

        // + (1/δ) AᵀM⁻¹A
        if (p_ > 0 && inv_delta > 0.0) {
            Psi += inv_delta * AtA_;
        }

        // + Gᵀ W G (W diagonal from lambda_weights)
        if (m_ > 0 && lambda_weights.size() == m_) {
            // Compute sqrt once per row; apply to G and form Gᵀ W G = (sqrt(W)*G)ᵀ*(sqrt(W)*G)
            Vector sqrt_w = lambda_weights.cwiseSqrt();
            SparseMatrix B = G_;
            for (int k = 0; k < B.outerSize(); ++k) {
                for (SparseMatrix::InnerIterator it(B, k); it; ++it)
                    it.valueRef() *= sqrt_w(it.row());
            }
            Psi += B.transpose() * B;
        }

        Psi.makeCompressed();
        for (int j = 0; j < Psi.outerSize(); ++j)
            for (SparseMatrix::InnerIterator it(Psi, j); it; ++it)
                if (!std::isfinite(it.value())) return factorizeAugmented_();

        // ---- factorize with reused symbolic structure ----
        if (!psi_symbolic_done_) {
            chol_.analyzePattern(Psi.selfadjointView<Eigen::Lower>());
            psi_symbolic_done_ = true;
        }
        chol_.factorize(Psi.selfadjointView<Eigen::Lower>());
        return chol_.info() == Eigen::Success || factorizeAugmented_();
    }

    // Avoid squaring the constraint conditioning if forming/factoring the
    // reduced normal matrix fails. The same regularized Newton equations are
    // factored directly, without changing any proximal penalty or RHS.
    bool factorizeAugmented_() {
        // Preserve the positive regularized Hessian-block requirement. LU
        // alone could otherwise accept a failed Cholesky step caused by
        // negative curvature (for example an unconstrained concave QP).
        SparseMatrix hessian=P_;
        for (int i=0;i<n_;++i) hessian.coeffRef(i,i)+=rho_+settings_.reg_eps;
        for (int j=0;j<hessian.outerSize();++j)
            for (SparseMatrix::InnerIterator it(hessian,j);it;++it)
                if (!std::isfinite(it.value())) return false;
        Eigen::SimplicialLLT<SparseMatrix,Eigen::Lower> hessian_check;
        hessian_check.compute(solvers::linear::equilibrate_symmetric(hessian).matrix);
        if (hessian_check.info()!=Eigen::Success) return false;
        std::vector<Eigen::Triplet<double>> entries;
        entries.reserve(hessian.nonZeros()+2*(A_.nonZeros()+G_.nonZeros())+p_+m_);
        for (int col=0;col<hessian.outerSize();++col)
            for (SparseMatrix::InnerIterator it(hessian,col);it;++it)
                entries.emplace_back(it.row(),it.col(),it.value());
        auto add_constraints=[&](const SparseMatrix& block,int offset) {
            for (int col=0;col<block.outerSize();++col)
                for (SparseMatrix::InnerIterator it(block,col);it;++it) {
                    entries.emplace_back(offset+it.row(),it.col(),it.value());
                    entries.emplace_back(it.col(),offset+it.row(),it.value());
                }
        };
        add_constraints(A_,n_);
        add_constraints(G_,n_+p_);
        for (int i=0;i<p_;++i) entries.emplace_back(n_+i,n_+i,-delta_*equality_metric_[i]);
        for (int i=0;i<m_;++i)
            entries.emplace_back(n_+p_+i,n_+p_+i,-(s_[i]/z_[i]+delta_*inequality_metric_[i]));
        SparseMatrix next(n_+p_+m_,n_+p_+m_);
        next.setFromTriplets(entries.begin(),entries.end());
        next.makeCompressed();
        for (int j=0;j<next.outerSize();++j)
            for (SparseMatrix::InnerIterator it(next,j);it;++it)
                if (!std::isfinite(it.value())) return false;
        const bool same=augmented_symbolic_done_ && sameSparsity(augmented_matrix_,next);
        augmented_matrix_=std::move(next);
        auto balanced=solvers::linear::equilibrate_symmetric(augmented_matrix_);
        if (!same) {
            augmented_lu_.analyzePattern(balanced.matrix);
            augmented_symbolic_done_=true;
        }
        augmented_lu_.factorize(balanced.matrix);
        if (augmented_lu_.info()!=Eigen::Success) return false;
        augmented_exponents_=std::move(balanced.exponents);
        augmented_active_=true;
        ++augmented_factorizations_;
        return true;
    }

    Vector solveAugmented_(const Vector& rhs) {
        auto solve=[&](const Vector& value) -> Vector {
            return solvers::linear::solve_equilibrated(augmented_exponents_,value,
                [&](const Vector& scaled) -> Vector { ++augmented_solves_; return augmented_lu_.solve(scaled); });
        };
        Vector point=solve(rhs);
        const long double error=solvers::linear::refine_linear_solution(augmented_matrix_,rhs,point,solve,
            8.*std::numeric_limits<double>::epsilon());
        if (!(error<=1e-10L)) return Vector::Constant(rhs.size(),std::numeric_limits<double>::quiet_NaN());
        max_augmented_backward_error_=std::max(max_augmented_backward_error_,static_cast<double>(error));
        return point;
    }

    // Solve a new RHS using the current iteration's numeric factorization.
    void solvePsiNewton_(const Vector& rx, const Vector& ry, const Vector& rz,
                         const Vector& rs, const Vector& lambda_weights,
                         double inv_delta, Vector& dx, Vector& dy, Vector& dz,
                         Vector& ds) {
        if (augmented_active_) {
            Vector rhs(n_+p_+m_);
            rhs.head(n_)=rx;
            rhs.segment(n_,p_)=ry;
            rhs.tail(m_)=rz-rs.cwiseQuotient(z_);
            const Vector point=solveAugmented_(rhs);
            dx=point.head(n_);
            dy=point.segment(n_,p_);
            dz=point.tail(m_);
            ds=rs.cwiseQuotient(z_)-s_.cwiseQuotient(z_).cwiseProduct(dz);
            return;
        }
        // ---- build RHS: rx + (1/δ)AᵀM⁻¹ ry + Gᵀ (W (rz - rs./z)) ----
        Vector rhs = rx;
        if (p_ > 0 && inv_delta > 0.0)
            rhs.noalias() += inv_delta * (A_.transpose() * equality_inv_metric_.cwiseProduct(ry));
        if (m_ > 0) {
            Vector rbar = rz - rs.cwiseQuotient(z_);
            rhs.noalias() +=
                G_.transpose() * (lambda_weights.cwiseProduct(rbar));
        }

        // ---- solve Ψ dx = rhs ----
        dx = chol_.solve(rhs);

        // ---- recover dy, dz, ds ----
        if (p_ > 0)
            dy = inv_delta * equality_inv_metric_.cwiseProduct(A_ * dx - ry);
        else
            dy.resize(0);

        if (m_ > 0) {
            Vector rbar = rz - rs.cwiseQuotient(z_);
            dz = lambda_weights.cwiseProduct(G_ * dx - rbar);
            ds = rs.cwiseQuotient(z_) - s_.cwiseQuotient(z_).cwiseProduct(dz);
        } else {
            dz.resize(0);
            ds.resize(0);
        }
    }

    // Core pieces used by termination and reporting
    std::pair<Vector, Vector> primalBlock(const Vector* x = nullptr,
                                          const Vector* s = nullptr) const {
        const Vector& xu = x ? *x : x_;
        const Vector& su = s ? *s : s_;
        Vector r_eq((p_ > 0) ? p_ : 0), r_in((m_ > 0) ? m_ : 0);
        if (p_ > 0)
            r_eq = A_ * xu - b_;
        else
            r_eq.resize(0);
        if (m_ > 0)
            r_in = G_ * xu - h_ + su;
        else
            r_in.resize(0);
        return {r_eq, r_in};
    }

    Vector dualStationarity(const Vector* x = nullptr,
                            const Vector* y = nullptr,
                            const Vector* z = nullptr) const {
        const Vector& xu = x ? *x : x_;
        Vector r_stat = P_ * xu + q_;
        if (p_ > 0) {
            const Vector& yu = y ? *y : y_;
            r_stat.noalias() += A_.transpose() * yu;
        }
        if (m_ > 0) {
            const Vector& zu = z ? *z : z_;
            r_stat.noalias() += G_.transpose() * zu;
        }
        return r_stat;
    }

    std::pair<double, double> measuresPkDk(const Vector* x = nullptr,
                                           const Vector* y = nullptr,
                                           const Vector* z = nullptr,
                                           const Vector* s = nullptr) const {
        auto [r_eq, r_in] = primalBlock(x, s);
        Vector r_stat = dualStationarity(x, y, z);
        double p_k = 0.0;
        if (r_eq.size() > 0)
            p_k = std::max(p_k, r_eq.lpNorm<Eigen::Infinity>());
        if (r_in.size() > 0)
            p_k = std::max(p_k, r_in.lpNorm<Eigen::Infinity>());
        double d_k =
            (r_stat.size() > 0) ? r_stat.lpNorm<Eigen::Infinity>() : 0.0;
        return {p_k, d_k};
    }

    double dualityGap(const Vector* x = nullptr, const Vector* y = nullptr,
                      const Vector* z = nullptr) const {
        const Vector& xu = x ? *x : x_;
        const Vector& yu = y ? *y : y_;
        const Vector& zu = z ? *z : z_;
        double t1 = (n_ > 0) ? xu.dot(P_ * xu) : 0.0;
        double t2 = (n_ > 0) ? q_.dot(xu) : 0.0;
        double t3 = (p_ > 0) ? b_.dot(yu) : 0.0;
        double t4 = (m_ > 0) ? h_.dot(zu) : 0.0;
        return t1 + t2 + t3 + t4;
    }

    bool checkTermination() {
        auto [r_eq, r_in] = primalBlock();
        Vector r_stat = dualStationarity();

        // primal
        double lhs_pri = 0.0;
        if (p_ > 0) lhs_pri = std::max(lhs_pri, r_eq.lpNorm<Eigen::Infinity>());
        if (m_ > 0) lhs_pri = std::max(lhs_pri, r_in.lpNorm<Eigen::Infinity>());

        Vector Ax((p_ > 0) ? p_ : 0), Gx((m_ > 0) ? m_ : 0);
        if (p_ > 0) Ax = A_ * x_;
        if (m_ > 0) Gx = G_ * x_;

        double scale_pri = 1.0;
        if (p_ > 0) {
            scale_pri = std::max(scale_pri, Ax.lpNorm<Eigen::Infinity>());
            scale_pri = std::max(scale_pri, b_.lpNorm<Eigen::Infinity>());
        }
        if (m_ > 0) {
            scale_pri = std::max(scale_pri, Gx.lpNorm<Eigen::Infinity>());
            scale_pri = std::max(scale_pri, h_.lpNorm<Eigen::Infinity>());
            scale_pri = std::max(scale_pri, s_.lpNorm<Eigen::Infinity>());
        }
        const double rhs_pri =
            settings_.eps_abs + settings_.eps_rel * scale_pri;

        // dual
        const double lhs_dual =
            (r_stat.size() > 0) ? r_stat.lpNorm<Eigen::Infinity>() : 0.0;

        double Aty_inf = 0.0, Gtz_inf = 0.0, Px_inf = 0.0, q_inf = 0.0;
        if (n_ > 0) {
            Vector Px = P_ * x_;
            Px_inf = Px.lpNorm<Eigen::Infinity>();
            q_inf = q_.lpNorm<Eigen::Infinity>();
        }
        if (p_ > 0) {
            Vector Aty = A_.transpose() * y_;
            Aty_inf = Aty.lpNorm<Eigen::Infinity>();
        }
        if (m_ > 0) {
            Vector Gtz = G_.transpose() * z_;
            Gtz_inf = Gtz.lpNorm<Eigen::Infinity>();
        }
        const double scale_dual =
            std::max({1.0, Px_inf, Aty_inf, Gtz_inf, q_inf});
        const double rhs_dual =
            settings_.eps_abs + settings_.eps_rel * scale_dual;

        // gap
        const double gap = std::abs(dualityGap());
        double scale_gap = 1e-30;
        if (n_ > 0) {
            Vector Px = P_ * x_;
            scale_gap = std::max(scale_gap, std::abs(x_.dot(Px)));
            scale_gap = std::max(scale_gap, std::abs(q_.dot(x_)));
        }
        if (p_ > 0) scale_gap = std::max(scale_gap, std::abs(b_.dot(y_)));
        if (m_ > 0) scale_gap = std::max(scale_gap, std::abs(h_.dot(z_)));
        const double rhs_gap =
            settings_.eps_abs + settings_.eps_rel * scale_gap;

        const bool ok =
            r_eq.allFinite() && r_in.allFinite() && r_stat.allFinite() &&
            std::isfinite(lhs_pri) && std::isfinite(rhs_pri) &&
            std::isfinite(lhs_dual) && std::isfinite(rhs_dual) &&
            std::isfinite(gap) && std::isfinite(rhs_gap) &&
            (lhs_pri <= rhs_pri) && (lhs_dual <= rhs_dual) && (gap <= rhs_gap);

        if (settings_.verbose) {
            std::cout << "[PIQP] it " << iter_ << "  pri " << lhs_pri << "/"
                      << rhs_pri << "  dual " << lhs_dual << "/" << rhs_dual
                      << "  gap " << gap << "/" << rhs_gap << std::endl;
        }
        return ok;
    }

    Vector buildReducedWeights(const Vector& s, const Vector& z) const {
        if (m_ == 0) return Vector(0);
        Vector w = s.cwiseQuotient(z);               // s ./ z
        return (w + delta_ * inequality_metric_).cwiseInverse();  // 1 ./ (s./z + δ M)
    }

    double fractionToBoundary(const Vector& s, const Vector& ds,
                              const Vector& z, const Vector& dz) const {
        if (m_ == 0) return 1.0;
        double alpha = 1.0;
        const double tau = settings_.tau;
        for (int i = 0; i < m_; ++i)
            if (ds(i) < 0.0) alpha = std::min(alpha, -tau * s(i) / ds(i));
        for (int i = 0; i < m_; ++i)
            if (dz(i) < 0.0) alpha = std::min(alpha, -tau * z(i) / dz(i));
        return std::max(0.0, std::min(1.0, alpha));
    }
};

// -------- Shared-interface adapter (qp_common::QPProblem/QPResult) --------
// piqp's native form is Ax = b, Gx <= h; expand l <= Cx <= u into
// G = [C_finite_u; -C_finite_l], h = [u_finite; -l_finite], dropping
// one-sided-infinite rows (piqp has no ±inf bound handling internally).
inline qp_common::QPResult solve_common(const qp_common::QPProblem& prob,
                                        PIQPSettings settings = PIQPSettings{}) {
    const int n = prob.n();
    const int n_in = prob.n_in();

    std::vector<int> upper_rows, lower_rows;
    upper_rows.reserve(n_in);
    lower_rows.reserve(n_in);
    for (int i = 0; i < n_in; ++i) {
        if (std::isfinite(prob.u[i])) upper_rows.push_back(i);
        if (std::isfinite(prob.l[i])) lower_rows.push_back(i);
    }

    const int m = int(upper_rows.size() + lower_rows.size());
    SparseMatrix G(m, n);
    Vector h(m);
    std::vector<Eigen::Triplet<double>> triplets;
    triplets.reserve(size_t(prob.C.nonZeros()) * 2);

    // Build row -> compressed-index maps.
    std::vector<int> upper_pos(n_in, -1), lower_pos(n_in, -1);
    for (size_t k = 0; k < upper_rows.size(); ++k) upper_pos[upper_rows[k]] = int(k);
    for (size_t k = 0; k < lower_rows.size(); ++k)
        lower_pos[lower_rows[k]] = int(upper_rows.size() + k);

    for (int k = 0; k < prob.C.outerSize(); ++k) {
        for (SparseMatrix::InnerIterator it(prob.C, k); it; ++it) {
            const int row = it.row();
            if (upper_pos[row] >= 0) triplets.emplace_back(upper_pos[row], it.col(), it.value());
            if (lower_pos[row] >= 0) triplets.emplace_back(lower_pos[row], it.col(), -it.value());
        }
    }
    G.setFromTriplets(triplets.begin(), triplets.end());
    G.makeCompressed();

    for (size_t k = 0; k < upper_rows.size(); ++k) h[int(k)] = prob.u[upper_rows[k]];
    for (size_t k = 0; k < lower_rows.size(); ++k)
        h[int(upper_rows.size() + k)] = -prob.l[lower_rows[k]];

    piqp_solver solver(settings);
    std::optional<SparseMatrix> A_opt = prob.n_eq() > 0 ? std::optional<SparseMatrix>(prob.A) : std::nullopt;
    std::optional<Vector> b_opt = prob.n_eq() > 0 ? std::optional<Vector>(prob.b) : std::nullopt;
    std::optional<SparseMatrix> G_opt = m > 0 ? std::optional<SparseMatrix>(G) : std::nullopt;
    std::optional<Vector> h_opt = m > 0 ? std::optional<Vector>(h) : std::nullopt;
    solver.setup(prob.P, prob.q, A_opt, b_opt, G_opt, h_opt);
    PIQPResult raw = solver.solve();

    qp_common::QPResult out;
    out.status = (raw.status == "solved") ? qp_common::QPStatus::Solved
                                          : qp_common::QPStatus::MaxIterReached;
    out.iters = raw.iterations;
    out.obj_val = raw.obj_val;
    out.x = raw.x;
    out.y = raw.y;

    // Recover z (n_in) from the split upper/lower multipliers: z_i = z_upper_i
    // - z_lower_i (z_upper/z_lower share sign convention with the box form).
    out.z = Vector::Zero(n_in);
    for (size_t k = 0; k < upper_rows.size(); ++k) out.z[upper_rows[k]] += raw.z[int(k)];
    for (size_t k = 0; k < lower_rows.size(); ++k)
        out.z[lower_rows[k]] -= raw.z[int(upper_rows.size() + k)];

    out.pri_res = std::max(raw.residuals.eq_inf, raw.residuals.ineq_inf);
    out.dua_res = raw.residuals.stat_inf;
    return out;
}

}  // namespace piqp
