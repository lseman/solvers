/// osqp.h — Operator Splitting QP Solver (OSQP-style, sparse first-order)
///
/// Fast first-order method for convex QPs via alternating direction method
/// of multipliers (ADMM). Suitable for large-scale sparse problems.
///
/// Problem form:
///   minimize  ½ x'Px + q'x
///   s.t.      l ≤ Ax ≤ u
///
/// Features:
///   - Fast normal-equations path with cached AᵀA
///   - Quasi-definite KKT path for dense constraints
///   - Modified Ruiz equilibration scaling
///   - Adaptive penalty (rho) updates
///   - Active-set polishing for solution refinement
///   - Infeasibility certificates
///
/// Based on: Stellato et al. (2020), OSQP: An Operator Splitting Solver...

#pragma once

#include "qp/common/problem.h"
#include "qp/ruiz.h"

#include <Eigen/Core>
#include <Eigen/SparseCholesky>
#include <Eigen/SparseCore>
#include <Eigen/SparseLU>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <optional>
#include <string>
#include <vector>

namespace sosqp {

using Scalar = double;
using Vec = Eigen::VectorXd;
using SpMat = Eigen::SparseMatrix<Scalar, Eigen::ColMajor, int>;
using Triplet = Eigen::Triplet<Scalar>;
using Residuals = solvers::ruiz::Residuals;
using Scaling = solvers::ruiz::Scaling;
using Termination = solvers::ruiz::Termination;
using solvers::ruiz::col_inf_norm;
using solvers::ruiz::compute_residuals_unscaled;
using solvers::ruiz::compute_thresholds_unscaled;
using solvers::ruiz::inf_norm;
using solvers::ruiz::map_solution_from_scaled;
using solvers::ruiz::row_inf_norm;
using solvers::ruiz::ruiz_equilibrate_modified;
using solvers::ruiz::scale_rows_inplace;

/// Wrapper around Eigen::SimplicialLDLT for division-free solves.
/// Caches L, P, invD to enable custom solve strategies (unused here;
/// kept for compatibility and future refinement variants).
struct LDLtDivFree {
    Eigen::SimplicialLDLT<SpMat> ldlt;
    Vec invD;  /// diag(D)⁻¹ for D-scaling
    Eigen::PermutationMatrix<Eigen::Dynamic, Eigen::Dynamic, int> P;  /// permutation P
    SpMat L;  /// unit lower factor
    bool factorized = false;

    void compute(const SpMat& M) {
        ldlt.compute(M);
        factorized = (ldlt.info() == Eigen::Success);
        if (!factorized) return;
        P = ldlt.permutationP();
        L = SpMat(ldlt.matrixL());
        Eigen::VectorXd D = ldlt.vectorD();
        invD = D.cwiseInverse();
    }

    // x = M^{-1} b (reuses Eigen's solve when not needed for corner cases)
    inline Vec solve(const Vec& b) const {
        if (!factorized) return Vec();
        return ldlt.solve(b);  // direct solve via Eigen; simpler & faster
    }

    // X = M^{-1} B  (apply to multiple RHS columns)
    template <typename DenseMat>
    inline DenseMat solveMat(const DenseMat& B) const {
        if (!factorized) return DenseMat();
        DenseMat out(B.rows(), B.cols());
        for (int j = 0; j < B.cols(); ++j)
            out.col(j) = ldlt.solve(B.col(j));
        return out;
    }
};

/// Quasi-definite KKT system solver via cached Schur complement.
/// Exploits structure: K = [H  Aᵀ] is quasi-definite (H > 0 on ker(A)).
///                         [A -rho⁻¹I]
/// Precomputes H⁻¹ and AHA = AH⁻¹Aᵀ; updates Schur S = AHA + diag(1/rho)
/// numerically when rho changes (no symbolic reanalysis).
class KKTQuasiDef {
   public:
    /// Build KKT system: factorize H, cache AH⁻¹Aᵀ, build initial Schur.
    /// Returns false if H or Schur factorization fails.
    bool build(const SpMat& P, const SpMat& A, const Vec& rho, Scalar sigma,
               Scalar diag_reg) {
        n_ = int(P.rows());
        m_ = int(A.rows());
        if (P.cols() != n_ || A.cols() != n_ || rho.size() != m_) return false;

        A_ = A;
        rho_base_ = rho;

        // Build and cache H = 0.5(P+P^T) + (sigma+diag_reg)I
        SpMat H = Scalar(0.5) * (P + SpMat(P.transpose()));
        SpMat I(n_, n_);
        I.setIdentity();
        H += (sigma + diag_reg) * I;

        // Cache H factorization (this won't change)
        H_.compute(H);
        if (!H_.factorized) return false;

        // Precompute and cache A H^{-1} A^T (the expensive part)
        if (!build_AHA_cache()) return false;

        // Build initial Schur complement with current rho
        return update_schur_complement(rho);
    }

    // Fast update when only rho changes (H stays constant; rebuild Schur only)
    bool update_rho(const Vec& new_rho) {
        if (new_rho.size() != m_) return false;
        rho_base_ = new_rho;
        return update_schur_complement(new_rho);
    }

    // Solve K [x; y] = [rhs1; rhs2]
    std::pair<Vec, Vec> solve(const Vec& rhs1, const Vec& rhs2) const {
        Vec t = H_.solve(rhs1);   // t = H^{-1} rhs1
        Vec At = A_times_vec(t);  // At = A t
        Vec rhs_y = At - rhs2;
        Vec y = S_.solve(rhs_y);
        Vec ATy = AT_times_vec(y);
        Vec x = H_.solve(rhs1 - ATy);
        return {x, y};
    }

   private:
    int n_{0}, m_{0};
    SpMat A_;
    Vec rho_base_;
    LDLtDivFree H_, S_;

    // Cached A H^{-1} A^T computation
    std::vector<std::vector<std::pair<int, Scalar>>>
        AHA_sparse_;  // sparse storage
    bool analyzed_ = false;

    bool build_AHA_cache() {
        // Build sparse A^T for efficient column access
        SpMat AT = A_.transpose();
        AT.makeCompressed();

        AHA_sparse_.resize(m_);

        // For each constraint i, compute row i of A H^{-1} A^T
        for (int i = 0; i < m_; ++i) {
            // Extract row i of A (column i of A^T)
            Vec ai = Vec::Zero(n_);
            for (SpMat::InnerIterator it(AT, i); it; ++it) {
                ai[it.row()] = it.value();
            }

            if (ai.norm() < 1e-15) continue;  // skip empty rows

            // Solve H * yi = ai
            Vec yi = H_.solve(ai);

            // Compute A * yi to get row i of A H^{-1} A^T
            Vec Ayi = A_times_vec(yi);

            // Store sparse entries for row i
            AHA_sparse_[i].clear();
            for (int j = 0; j < m_; ++j) {
                if (std::abs(Ayi[j]) > 1e-15) {
                    AHA_sparse_[i].emplace_back(j, Ayi[j]);
                }
            }
        }
        return true;
    }

    bool update_schur_complement(const Vec& rho) {
        // Build S = cached_AHA + diag(1/rho) using cached sparse structure
        std::vector<Triplet> S_triplets;
        S_triplets.reserve(m_ * 20);

        // Add cached A H^{-1} A^T entries
        for (int i = 0; i < m_; ++i) {
            for (const auto& entry : AHA_sparse_[i]) {
                int j = entry.first;
                Scalar val = entry.second;
                S_triplets.emplace_back(i, j, val);
            }

            // Add diagonal 1/rho[i] term
            Scalar diag_val = Scalar(1.0) / std::max(rho[i], Scalar(1e-30));
            S_triplets.emplace_back(i, i, diag_val);
        }

        SpMat S(m_, m_);
        S.setFromTriplets(S_triplets.begin(), S_triplets.end());
        S.makeCompressed();

        // Check if rho changed significantly - if so, force new symbolic
        // analysis
        static Vec prev_rho = rho;
        bool rho_changed_significantly = false;
        if (prev_rho.size() == rho.size()) {
            for (int i = 0; i < rho.size(); ++i) {
                if (std::abs(rho[i] / prev_rho[i] - 1.0) >
                    0.5) {  // 50% change threshold
                    rho_changed_significantly = true;
                    break;
                }
            }
        } else {
            rho_changed_significantly = true;
        }
        prev_rho = rho;

        if (rho_changed_significantly) {
            analyzed_ = false;  // Force new symbolic analysis
        }

        if (!analyzed_) {
            S_.ldlt.analyzePattern(S);
            analyzed_ = true;
        }

        S_.ldlt.factorize(S);
        if (S_.ldlt.info() != Eigen::Success) return false;

        // Update cached components
        S_.P = S_.ldlt.permutationP();
        S_.L = SpMat(S_.ldlt.matrixL());
        S_.invD = S_.ldlt.vectorD().cwiseInverse();
        S_.factorized = true;

        return true;
    }

    inline Vec A_times_vec(const Vec& v) const {
        Vec out = Vec::Zero(m_);
        for (int j = 0; j < A_.outerSize(); ++j) {
            const Scalar vj = v[j];
            if (std::abs(vj) < 1e-15) continue;
            for (SpMat::InnerIterator it(A_, j); it; ++it)
                out[it.row()] += it.value() * vj;
        }
        return out;
    }

    inline Vec AT_times_vec(const Vec& w) const {
        Vec out = Vec::Zero(n_);
        for (int j = 0; j < A_.outerSize(); ++j)
            for (SpMat::InnerIterator it(A_, j); it; ++it)
                out[j] += it.value() * w[it.row()];
        return out;
    }
};

// -------- create sqrt(rho) * A (scale rows) --------
inline SpMat create_scaled_A(const SpMat& A, const Vec& rho) {
    if (A.rows() == 0) return A;
    SpMat scaled = A;
    Vec sqrt_rho = rho.cwiseSqrt();
    scale_rows_inplace(scaled, sqrt_rho);
    scaled.makeCompressed();
    return scaled;
}
// ---------- Fast Normal-Equations cache with symbolic reuse ----------
struct NEFast {
    // M(w) = H + w * G
    SpMat H;           // constant while P, sigma, diag_reg unchanged
    SpMat G;           // A^T diag(rho0) A built once using the *base* rho
    Vec rho_base;
    SpMat M;           // working matrix = H + w * G
    LDLtDivFree ldlt;  // division-free LDLᵀ wrapper
    bool analyzed = false;
    int n = 0;

    // Build H and G once. rho_base is your current rho vector.
    bool build_once(const SpMat& P_sym, Scalar sigma, Scalar diag_reg,
                    const SpMat& A, const Vec& rho_base) {
        n = int(P_sym.rows());
        if (P_sym.cols() != n || A.cols() != n || rho_base.size() != A.rows())
            return false;

        // H = P_sym + (sigma + diag_reg) I
        H = P_sym;
        SpMat I(n, n);
        I.setIdentity();
        H += (sigma + diag_reg) * I;
        H.makeCompressed();

        // G = A^T diag(rho_base) A
        SpMat As = create_scaled_A(A, rho_base);  // scales rows by sqrt(rho)
        this->rho_base = rho_base;
        G = As.transpose() * As;
        G.makeCompressed();

        // Initial M = H + 1 * G (we'll treat "1" as the initial weight)
        M = H;
        M += G;
        M.makeCompressed();

        // One-time symbolic analysis; then numerical factorize
        ldlt.ldlt.analyzePattern(M);
        analyzed = true;

        // Numeric factorization
        ldlt.compute(M);
        return ldlt.factorized;
    }

    // Change weight w: M = H + w * G (numeric refactor only)
    bool refactor_with_weight(Scalar w) {
        if (!analyzed) return false;
        // Rebuild values: M = H + w*G (pattern doesn't change)
        M = H;
        if (w != Scalar(0)) M += w * G;
        M.makeCompressed();
        ldlt.ldlt.factorize(M);  // numeric-only refactor
        if (ldlt.ldlt.info() != Eigen::Success) return false;

        // refresh cached pieces for division-free solves
        ldlt.P = ldlt.ldlt.permutationP();
        ldlt.L = SpMat(ldlt.ldlt.matrixL());
        ldlt.invD = ldlt.ldlt.vectorD().cwiseInverse();
        ldlt.factorized = true;
        return true;
    }

    Vec solve(const Vec& rhs) const { return ldlt.solve(rhs); }

    // Clipping individual rho entries breaks the scalar-weight assumption.
    // Refresh G only in that case, while retaining symbolic factorization.
    bool refactor_with_rho(const SpMat& A, const Vec& rho) {
        Scalar weight = rho.size() ? rho[0] / rho_base[0] : 1.0;
        if (rho.size() &&
            !((rho - weight * rho_base).cwiseAbs().array() <=
              8 * std::numeric_limits<Scalar>::epsilon() * rho.array()).all()) {
            SpMat As = create_scaled_A(A, rho);
            G = As.transpose() * As;
            G.makeCompressed();
            rho_base = rho;
            weight = 1.0;
        }
        return refactor_with_weight(weight);
    }
};

/// Solver configuration and tuning parameters.
struct Settings {
    /// Algorithm hyperparameters (OSQP-style defaults)
    Scalar sigma = 1e-6;  /// x-regularization (stabilizes H)
    Scalar alpha = 1.6;   /// over-relaxation factor (1 < alpha < 2)
    Scalar rho0 = 1e-1;   /// initial penalty on inequalities

    // Back-compat with bindings (mirror fields)
    Scalar rho =
        1e-1;  // DEPRECATED: used only when rho0 retains its default

    Scalar rho_eq_scale = 1e3;  // multiplier for equality rows (l==u)
    bool adaptive_rho = true;

    // Termination (OSQP Sec. 3.4)
    Scalar eps_abs = 1e-3;
    Scalar eps_rel = 1e-3;

    // Infeasibility detection thresholds
    Scalar eps_pinf = 1e-4;
    Scalar eps_dinf = 1e-4;

    // Iterations / checks
    int max_iter = 4000;
    int check_every = 5;

    // Numerical tolerances
    Scalar diag_reg = 1e-12;  // tiny I added to SPD system
    Scalar eq_tol = 1e-9;     // equality detect |l-u| <= eq_tol
    bool verbose = false;

    // Polishing
    bool polish = true;
    Scalar polish_delta = 1e-6;
    int polish_refine_steps = 3;

    // Back-compat knobs (not critical internally)
    Scalar rho_min = 1e-6;
    Scalar rho_max = 1e6;
    Scalar explode_refactor = 1e3;

    Scalar max_refactor = 3;  // UNUSED internally; kept for API compatibility

    // --------- Ruiz scaling (optional; disabled by default) ---------
    bool enable_ruiz = true;     // enable modified Ruiz equilibration
    int ruiz_max_iter = 20;      // max iterations (few tens typical)
    Scalar ruiz_tol = 1e-3;      // convergence of per-iter deltas
    bool check_unscaled = true;  // check stopping on original problem

    Settings() = default;
};

/// Solution and termination result.
struct Result {
    std::string status = "max_iter_reached";  /// "solved", "primal_infeasible", "dual_infeasible", "max_iter_reached", "factorization_failed", "numerical_error"
    int iters = 0;  /// iterations taken
    Scalar obj_val = std::numeric_limits<Scalar>::quiet_NaN();  /// ½xᵀPx + qᵀx
    Vec x, z, y;  /// primal, slack, dual variables
    Residuals res;

    /// Infeasibility certificates (certificates of unboundedness/infeasibility)
    bool primal_infeasible = false;
    bool dual_infeasible = false;
    Vec y_cert, x_cert;  /// dy, dx direction certificates

    /// Optional polished solution (improved by active-set refinement)
    std::optional<Vec> x_polish;
};

// -------- build M = P + sigma*I + A^T diag(rho) A --------
inline SpMat build_M(const SpMat& P, const SpMat& A, const Vec& rho,
                     Scalar sigma, Scalar diag_reg) {
    const int n = static_cast<int>(P.rows());
    SpMat M = Scalar(0.5) * (P + SpMat(P.transpose()));

    // sigma*I + tiny regularization
    SpMat I(n, n);
    I.setIdentity();
    M += (sigma + diag_reg) * I;

    if (A.rows() > 0) {
        SpMat As = create_scaled_A(A, rho);
        M += As.transpose() * As;
    }
    M.makeCompressed();
    return M;
}

inline Termination compute_thresholds(const SpMat& P, const SpMat& A,
                                      const Vec& x, const Vec& z, const Vec& q,
                                      const Vec& y, const Settings& cfg) {
    Vec Ax, ATy, Pxq;
    if (A.rows() > 0) {
        Ax = A * x;
        ATy = A.transpose() * y;
    } else {
        Ax.resize(0);
        ATy = Vec::Zero(x.size());
    }
    Pxq = P * x + q;

    const Scalar eps_pri =
        cfg.eps_abs + cfg.eps_rel * std::max(inf_norm(Ax), inf_norm(z));
    const Scalar eps_dua =
        cfg.eps_abs + cfg.eps_rel * std::max(inf_norm(Pxq), inf_norm(ATy));
    return {eps_pri, eps_dua};
}

inline Residuals compute_residuals(const SpMat& P, const SpMat& A, const Vec& x,
                                   const Vec& z, const Vec& q, const Vec& y) {
    Vec r_p, ATy;
    if (A.rows() > 0) {
        r_p = A * x - z;
        ATy = A.transpose() * y;
    } else {
        r_p.resize(0);
        ATy = Vec::Zero(x.size());
    }
    Vec r_d = P * x + q + ATy;
    return {inf_norm(r_p), inf_norm(r_d)};
}

/// Main sparse OSQP solver via ADMM.
/// Handles general linear inequality constraints with optional scaling.
class sparse_osqp_solver {
   public:
    explicit sparse_osqp_solver(Settings s = Settings{}) : cfg_(s) {
        const Settings defaults;
        // Resolve the legacy alias once. A nondefault canonical setting wins
        // when both fields are supplied; legacy callers remain supported.
        if (s.rho0 == defaults.rho0 && s.rho != defaults.rho)
            cfg_.rho0 = s.rho;
        if (!std::isfinite(cfg_.rho0) || cfg_.rho0 <= 0 ||
            !std::isfinite(cfg_.rho_eq_scale) || cfg_.rho_eq_scale <= 0 ||
            !std::isfinite(cfg_.rho0 * cfg_.rho_eq_scale) ||
            !std::isfinite(cfg_.rho_min) || cfg_.rho_min <= 0 ||
            !std::isfinite(cfg_.rho_max) || cfg_.rho_max < cfg_.rho_min)
            throw std::invalid_argument("OSQP: rho penalties and limits must be finite, positive, and ordered");
        auto nonnegative = [](Scalar v) { return std::isfinite(v) && v >= 0; };
        if (!nonnegative(cfg_.sigma) || !nonnegative(cfg_.diag_reg) ||
            !std::isfinite(cfg_.sigma + cfg_.diag_reg) ||
            !std::isfinite(cfg_.alpha) || cfg_.alpha <= 0 || cfg_.alpha >= 2 ||
            !nonnegative(cfg_.eps_abs) || !nonnegative(cfg_.eps_rel) ||
            !nonnegative(cfg_.eps_pinf) || !nonnegative(cfg_.eps_dinf) ||
            !nonnegative(cfg_.eq_tol) || !nonnegative(cfg_.polish_delta) ||
            !nonnegative(cfg_.ruiz_tol) || cfg_.max_iter < 0 || cfg_.check_every <= 0 ||
            cfg_.polish_refine_steps < 0 || cfg_.ruiz_max_iter < 0)
            throw std::invalid_argument("OSQP: invalid numerical settings");
    }

    /// Solve the QP:
    ///   minimize  ½xᵀPx + qᵀx
    ///   s.t.      l ≤ Ax ≤ u
    /// Optional warm-start with x0, z0, y0. Returns Result with solution status.
    Result solve(const SpMat& P, const Vec& q, const SpMat& A, const Vec& l,
                 const Vec& u, const Vec* x0 = nullptr, const Vec* z0 = nullptr,
                 const Vec* y0 = nullptr) {
        const int n = static_cast<int>(P.rows());
        const int m = static_cast<int>(A.rows());

        // ---- Dimension checks
        if (P.cols() != n) throw std::invalid_argument("P must be square");
        if (q.size() != n) throw std::invalid_argument("q dimension mismatch");
        if (A.cols() != n) throw std::invalid_argument("A column dim mismatch");
        if (l.size() != m || u.size() != m)
            throw std::invalid_argument("l,u dim mismatch");
        if (!q.allFinite())
            throw std::invalid_argument("OSQP: objective must be finite");
        bool linear_objective = true;
        for (const SpMat* matrix : {&P, &A}) {
            for (int j = 0; j < matrix->outerSize(); ++j)
                for (SpMat::InnerIterator it(*matrix, j); it; ++it) {
                    if (!std::isfinite(it.value()))
                        throw std::invalid_argument("OSQP: matrix entries must be finite");
                    if (matrix == &P && it.value() != 0.) linear_objective = false;
                }
        }
        for (int i = 0; i < m; ++i) {
            if (std::isnan(l[i]) || std::isnan(u[i]) || l[i] > u[i] ||
                l[i] == std::numeric_limits<Scalar>::infinity() ||
                u[i] == -std::numeric_limits<Scalar>::infinity())
                throw std::invalid_argument("OSQP: invalid constraint bounds");
        }
        if ((x0 && (x0->size() != n || !x0->allFinite())) ||
            (z0 && (z0->size() != m || !z0->allFinite())) ||
            (y0 && (y0->size() != m || !y0->allFinite())))
            throw std::invalid_argument("OSQP: invalid warm start dimensions or values");

        // With no variables the only attainable row value is exactly zero.
        // Decide this directly rather than applying iterative tolerances to an
        // analytically known contradiction, however small its magnitude.
        if (n == 0) {
            Result out;
            out.status = "solved";
            out.obj_val = 0.;
            out.x = Vec::Zero(0);
            out.z = project_box(Vec::Zero(m), l, u);
            out.y = Vec::Zero(m);
            out.res.pri_inf = inf_norm(out.z);
            for (int i = 0; i < m; ++i) {
                if (l[i] > 0. || u[i] < 0.) {
                    out.status = "primal_infeasible";
                    out.primal_infeasible = true;
                    out.y_cert = Vec::Zero(m);
                    out.y_cert[i] = l[i] > 0. ? -1. : 1.;
                    break;
                }
            }
            return out;
        }

        Scalar certificate_curvature_norm = 0.;
        for (int j = 0; j < P.outerSize(); ++j)
            for (SpMat::InnerIterator it(P, j); it; ++it)
                certificate_curvature_norm = std::max(certificate_curvature_norm, std::abs(it.value()));

        // Certificate normalization in row-normalized constraint units.
        // Under A_i <- t_i A_i, a dual ray maps as y_i <- y_i/t_i;
        // ||diag(||A_i||_inf) y|| therefore preserves certificate accuracy.
        Vec certificate_row_norm = Vec::Zero(m);
        for (int j = 0; j < A.outerSize(); ++j)
            for (SpMat::InnerIterator it(A, j); it; ++it)
                certificate_row_norm[it.row()] = std::max(
                    certificate_row_norm[it.row()], std::abs(it.value()));
        for (int i = 0; i < m; ++i)
            if (certificate_row_norm[i] == 0.) certificate_row_norm[i] = 1.;

        // ---- Prepare (possibly scaled) problem
        SpMat P_use = P, A_use = A;
        Vec q_use = q, l_use = l, u_use = u;

        Settings cfg = cfg_;

        // Inspect every row and column before skipping equilibration. A small
        // sample misses badly scaled coefficients later in sparse matrices.
        // Use norms rather than individual entries: small off-diagonals alone
        // do not make a balanced problem need scaling.
        Scaling S;
        S.reset(n, m);
        if (cfg.enable_ruiz) {
            Scalar smallest = std::numeric_limits<Scalar>::infinity();
            Scalar largest = 0.;
            auto consider = [&](Scalar norm) {
                if (norm > 0.) {
                    smallest = std::min(smallest, norm);
                    largest = std::max(largest, norm);
                }
            };
            for (int j = 0; j < n; ++j) {
                consider(col_inf_norm(P, j));
                consider(col_inf_norm(A, j));
            }
            const Vec row_norms = solvers::ruiz::row_inf_norms(A);
            for (int i = 0; i < m; ++i) consider(row_norms[i]);
            consider(inf_norm(q));
            if (largest > 10. || smallest < 0.1 || largest > 10. * smallest) {
                ruiz_equilibrate_modified(P, q, A, l, u, cfg.ruiz_max_iter,
                                          cfg.ruiz_tol, P_use, q_use, A_use,
                                          l_use, u_use, S);
            }
        }

        // ---- Initialize scaled iterates (bar-variables)
        Vec xbar = (x0 && x0->size() == n) ? *x0 : Vec::Zero(n);
        Vec zbar, ybar;

        if (S.enabled) {
            if (xbar.size()) xbar = xbar.cwiseQuotient(S.Dx);  // x̄0 = D^{-1} x0
        }
        if (z0 && z0->size() == m) {
            zbar = *z0;
            if (S.enabled) zbar = S.Ez.cwiseProduct(zbar);  // z̄0 = E z0
            zbar = project_box(zbar, l_use, u_use);
        } else {
            if (m > 0)
                zbar = project_box(A_use * xbar, l_use, u_use);
            else
                zbar.resize(0);
        }
        if (y0 && y0->size() == m) {
            ybar = *y0;
            if (S.enabled)
                ybar = (S.c) * ybar.cwiseQuotient(S.Ez);  // ȳ0 = c E^{-1} y0
        } else {
            ybar = (m ? Vec::Zero(m) : Vec());
        }

        // ---- Output holder (final values will be ORIGINAL-space)
        Result out;
        out.status = "max_iter_reached";
        out.iters = 0;

        auto map_finalize_and_return =
            [&](const std::string& status) -> Result {
            Vec x_ret = xbar, z_ret = zbar, y_ret = ybar;
            map_solution_from_scaled(S, x_ret, z_ret, y_ret);
            out.x = x_ret;
            out.z = z_ret;
            out.y = y_ret;
            out.status = status;
            return finalize(out, P, A, q);
        };

        // ---- Per-row rho (equality rows boosted) computed in *scaled* bounds
        Vec rho = Vec::Constant(m, cfg.rho0);
        if (m > 0) {
            for (int i = 0; i < m; ++i) {
                const bool finite_l = std::isfinite(l_use[i]);
                const bool finite_u = std::isfinite(u_use[i]);
                if (finite_l && finite_u &&
                    std::abs(l_use[i] - u_use[i]) <= cfg.eq_tol) {
                    rho[i] = cfg.rho0 * cfg.rho_eq_scale;
                }
            }
        }


        // ---- Choose linear system path (heuristic: KKT better for dense constraints)
        const bool use_kkt = (m > 0) && (n > 100 || m > 100) &&
                             (Scalar(A_use.nonZeros()) / (n * m) > 0.1);

        // Builders / factorizations
        int refactor_count = 0;

        // ---------- Normal-Equations fast cache ----------
        NEFast NEF;

        // Precompute symmetric P once (for H)
        SpMat P_sym = Scalar(0.5) * (P_use + SpMat(P_use.transpose()));

        auto build_nefast = [&](int refc) -> bool {
            Scalar bump = std::pow(10.0, refc);
            return NEF.build_once(P_sym, cfg.sigma, cfg.diag_reg * bump, A_use,
                                  rho);
        };

        // ---------- Optional KKT path ----------
        KKTQuasiDef KKT;
        auto build_kkt = [&](int refc) -> bool {
            Scalar bump = std::pow(10.0, refc);
            return KKT.build(P_use, A_use, rho, cfg.sigma, cfg.diag_reg * bump);
        };

        if (use_kkt) {
            // Full rebuild of KKT when rho changes
            refactor_count = 0;
            while (!build_kkt(refactor_count)) {
                if (cfg.verbose)
                    std::cerr << "[sOSQP] KKT rebuild failed; "
                                 "increase diag_reg\n";
                if (++refactor_count > cfg.max_refactor)
                    return map_finalize_and_return("factorization_failed");
            }
        } else {
            while (!build_nefast(refactor_count)) {
                if (cfg.verbose)
                    std::cerr << "[sOSQP] NE build failed; increase diag_reg\n";
                if (++refactor_count > cfg.max_refactor)
                    return map_finalize_and_return("factorization_failed");
            }
        }

        // ---- Main loop variables (scaled space)
        Vec x_prev = xbar, z_prev2 = zbar, y_prev = ybar;
        bool primal_inf_flag = false, dual_inf_flag = false;
        Vec dy_cert, dx_cert;

        // Geometric spacing bounds the number of speculative factorizations.
        long long next_polish = 100;
        // LP iterates can oscillate along flat faces. Give a penalty change
        // time to settle before rebalancing, independently of stopping checks.
        const int rho_interval = linear_objective ? 50 : cfg.check_every;
        long long next_rho_check = 0;

        constexpr Scalar kRhoFloor = 1e-30;

        for (int k = 0; k < cfg.max_iter; ++k) {
            // ===== OSQP ADMM steps: compute x_tilde_rhs and z_tilde_rhs
            Vec x_tilde_rhs = cfg.sigma * xbar - q_use;
            Vec rho_inv = rho.cwiseInverse();
            Vec z_tilde_rhs = zbar - rho_inv.cwiseProduct(ybar);

            if (!x_tilde_rhs.allFinite() || !z_tilde_rhs.allFinite()) {
                out.iters = k;
                return map_finalize_and_return("numerical_error");
            }

            // ===== Solve KKT or NE for [x_tilde; z_tilde]
            Vec x_tilde, z_tilde;
            if (use_kkt) {
                auto xz_tilde = KKT.solve(x_tilde_rhs, z_tilde_rhs);
                x_tilde = xz_tilde.first;
                // The second KKT unknown is the multiplier nu, whereas the
                // ADMM projection needs A*x_tilde = rhs_z + rho^{-1}*nu.
                z_tilde = z_tilde_rhs + rho_inv.cwiseProduct(xz_tilde.second);
            } else {
                Vec rhs = cfg.sigma * xbar - q_use;
                if (m > 0)
                    rhs += A_use.transpose() * (rho.cwiseProduct(zbar) - ybar);
                x_tilde = NEF.solve(rhs);
                // Iterative refinement (1 step) if residual is large
                Vec r_lin = rhs - NEF.M * x_tilde;
                if (r_lin.lpNorm<Eigen::Infinity>() > 1e-10 * rhs.lpNorm<Eigen::Infinity>()) {
                    Vec dx_corr = NEF.solve(r_lin);
                    x_tilde += dx_corr;
                }
                z_tilde = A_use * x_tilde;
            }

            if (!x_tilde.allFinite() || !z_tilde.allFinite()) {
                out.iters = k;
                return map_finalize_and_return("numerical_error");
            }

            // ===== Over-relaxation and (z,y) updates (scaled) - standard OSQP ADMM steps
            // Update x: x = alpha * x_tilde + (1 - alpha) * x_prev
            Vec x_new = cfg.alpha * x_tilde + (1.0 - cfg.alpha) * xbar;

            // Update z: z = alpha * z_tilde + (1 - alpha) * z_prev + rho_inv * y, then project onto [l, u]
            Vec z_new;
            if (m > 0) {
                z_new = cfg.alpha * z_tilde + (1.0 - cfg.alpha) * zbar + rho_inv.cwiseProduct(ybar);
                z_new = project_box(z_new, l_use, u_use);
            } else {
                z_new = Vec::Zero(0);
            }

            // Update y: delta_y = alpha * z_tilde + (1 - alpha) * z_prev - z;  y = y + rho * delta_y
            Vec y_new;
            if (m > 0) {
                Vec delta_y = cfg.alpha * z_tilde + (1.0 - cfg.alpha) * zbar - z_new;
                y_new = ybar + rho.cwiseProduct(delta_y);
            } else {
                y_new = Vec::Zero(0);
            }

            // Commit only finite candidate iterates; preserve the previous
            // finite state when any part of the step overflows.
            if (!x_new.allFinite() || !z_new.allFinite() || !y_new.allFinite()) {
                out.iters = k;
                return map_finalize_and_return("numerical_error");
            }
            xbar.swap(x_new);
            zbar.swap(z_new);
            ybar.swap(y_new);

            // ===== Check termination / certificates / adaptive rho
            const bool do_check =
                ((k % cfg.check_every) == 0) || (k == cfg.max_iter - 1);
            if (!do_check) continue;

            Residuals r;
            Termination t;
            if (S.enabled && cfg.check_unscaled) {
                r = compute_residuals_unscaled(P_use, A_use, xbar, zbar, q_use,
                                               ybar, S);
                t = compute_thresholds_unscaled(P_use, A_use, xbar, zbar, q_use,
                                                ybar, S, cfg.eps_abs,
                                                cfg.eps_rel);
            } else {
                r = compute_residuals(P_use, A_use, xbar, zbar, q_use, ybar);
                t = compute_thresholds(P_use, A_use, xbar, zbar, q_use, ybar,
                                       cfg);
            }

            if (!std::isfinite(r.pri_inf) || !std::isfinite(r.dua_inf) ||
                !std::isfinite(t.eps_pri) || !std::isfinite(t.eps_dua)) {
                out.iters = k + 1;
                return map_finalize_and_return("numerical_error");
            }

            if (cfg.verbose) {
                std::cerr << "[sOSQP] it " << (k + 1) << "  r_pri " << r.pri_inf
                          << " (eps " << t.eps_pri << ")"
                          << "  r_dual " << r.dua_inf << " (eps " << t.eps_dua
                          << ")\n";
            }

            if (r.pri_inf <= t.eps_pri && r.dua_inf <= t.eps_dua) {
                // Map back and finalize as SOLVED
                Vec x_ret = xbar, z_ret = zbar, y_ret = ybar;
                map_solution_from_scaled(S, x_ret, z_ret, y_ret);
                out.status = "solved";
                out.iters = k + 1;
                out.x = x_ret;
                out.z = z_ret;
                out.y = y_ret;
                out.res = compute_residuals(P, A, out.x, out.z, q, out.y);
                out.obj_val = 0.5 * out.x.dot(P * out.x) + q.dot(out.x);
                if (cfg.polish) try_polish(out, P, q, A, l, u);
                out.primal_infeasible = primal_inf_flag;
                out.dual_infeasible = dual_inf_flag;
                out.y_cert = dy_cert;
                out.x_cert = dx_cert;
                return finalize(out, P, A, q);
            }

            // ---- Infeasibility certificates (ORIGINAL space)
            Vec dx_bar = xbar - x_prev;
            Vec dz_bar = zbar - z_prev2;
            Vec dy_bar = ybar - y_prev;

            Vec dx_orig = dx_bar;
            Vec dy_orig = dy_bar;
            if (S.enabled) {
                dx_orig = S.Dx.cwiseProduct(dx_bar);
                dy_orig = (1.0 / S.c) * S.Ez.cwiseProduct(dy_bar);
            }

            x_prev = xbar;
            z_prev2 = zbar;
            y_prev = ybar;

            if (m > 0) {
                Vec ATdy = A.transpose() * dy_orig;
                const Scalar dy_norm =
                    std::max<Scalar>(1e-30, inf_norm(certificate_row_norm.cwiseProduct(dy_orig)));
                bool pinf1 = (inf_norm(ATdy) <= cfg.eps_pinf * dy_norm);
                Scalar s2 = 0.0;
                bool finite_support = true;
                for (int i = 0; i < m; ++i) {
                    Scalar ui = std::isfinite(u[i]) ? u[i] : 0.0;
                    Scalar li = std::isfinite(l[i]) ? l[i] : 0.0;
                    const Scalar pos = std::max(dy_orig[i], 0.0);
                    const Scalar neg = std::min(dy_orig[i], 0.0);
                    if ((!std::isfinite(u[i]) && pos > 0.0) ||
                        (!std::isfinite(l[i]) && neg < 0.0)) {
                        finite_support = false;
                    }
                    s2 += ui * pos + li * neg;
                }
                bool pinf2 = finite_support && (s2 < -cfg.eps_pinf * dy_norm);
                if (pinf1 && pinf2) {
                    primal_inf_flag = true;
                    dy_cert = dy_orig;
                }
            }

            {
                const Scalar dx_norm =
                    std::max<Scalar>(1e-30, inf_norm(dx_orig));
                Vec Pdx = P * dx_orig;
                // Test null curvature relative to the Hessian magnitude. An
                // absolute threshold can classify a positive but small P as zero.
                bool dinf1 = (static_cast<long double>(inf_norm(Pdx)) <=
                    cfg.eps_dinf * static_cast<long double>(certificate_curvature_norm) * dx_norm);
                bool dinf2 = (q.dot(dx_orig) < -cfg.eps_dinf * dx_norm);

                bool dinf3 = true;
                if (m > 0) {
                    Vec Adx = A * dx_orig;
                    for (int i = 0; i < m; ++i) {
                        const long double margin = cfg.eps_dinf *
                            static_cast<long double>(certificate_row_norm[i]) * dx_norm;
                        if (std::isfinite(l[i]) && std::isfinite(u[i])) {
                            if (std::fabs(Adx[i]) > margin) {
                                dinf3 = false;
                                break;
                            }
                        } else if (std::isfinite(l[i])) {  // only lower bound
                            if (Adx[i] < -margin) {
                                dinf3 = false;
                                break;
                            }
                        } else if (std::isfinite(u[i])) {  // only upper bound
                            if (Adx[i] > margin) {
                                dinf3 = false;
                                break;
                            }
                        }
                    }
                }
                if (dinf1 && dinf2 && dinf3) {
                    dual_inf_flag = true;
                    dx_cert = dx_orig;
                }
            }

            if (primal_inf_flag || dual_inf_flag) {
                Vec x_ret = xbar, z_ret = zbar, y_ret = ybar;
                map_solution_from_scaled(S, x_ret, z_ret, y_ret);
                out.status =
                    primal_inf_flag ? "primal_infeasible" : "dual_infeasible";
                out.iters = k + 1;
                out.x = x_ret;
                out.z = z_ret;
                out.y = y_ret;
                out.res = compute_residuals(P, A, out.x, out.z, q, out.y);
                out.obj_val = 0.5 * out.x.dot(P * out.x) + q.dot(out.x);
                out.primal_infeasible = primal_inf_flag;
                out.dual_infeasible = dual_inf_flag;
                out.y_cert = dy_cert;
                out.x_cert = dx_cert;
                return out;
            }

            // ADMM can identify the optimal face well before residual convergence.
            // Work on an original-space copy so a rejected solve cannot alter ADMM.
            if (cfg.polish && m > 0 && k + 1 >= next_polish && k + 1 < cfg.max_iter) {
                next_polish *= 2;
                Result trial;
                trial.x = xbar;
                trial.z = zbar;
                trial.y = ybar;
                map_solution_from_scaled(S, trial.x, trial.z, trial.y);
                trial.res = compute_residuals(P, A, trial.x, trial.z, q, trial.y);
                try_polish(trial, P, q, A, l, u, !linear_objective);
                if (trial.x_polish) {
                    trial.status = "solved";
                    trial.iters = k + 1;
                    return finalize(trial, P, A, q);
                }
            }

            // ---- Adaptive rho (global rescale). Cheap refactor with NEFast.
            if (cfg.adaptive_rho && m > 0 && k >= next_rho_check) {
                next_rho_check = static_cast<long long>(k) + rho_interval;
                Scalar npri = 0.0, ndua = 0.0;

                if (S.enabled && cfg.check_unscaled) {
                    Vec x_tmp = xbar, z_tmp = zbar, y_tmp = ybar;
                    map_solution_from_scaled(S, x_tmp, z_tmp, y_tmp);
                    const Scalar denom_pri = std::max<Scalar>(
                        1e-30, std::max(inf_norm(A * x_tmp), inf_norm(z_tmp)));
                    Vec Pxq = P * x_tmp + q;
                    const Scalar denom_dua = std::max<Scalar>(
                        1e-30, std::max(inf_norm(Pxq),
                                        inf_norm(A.transpose() * y_tmp)));
                    npri = r.pri_inf / denom_pri;
                    ndua = r.dua_inf / denom_dua;
                } else {
                    const Scalar denom_pri = std::max<Scalar>(
                        1e-30,
                        std::max(inf_norm(A_use * xbar), inf_norm(zbar)));
                    Vec Pxq = P_use * xbar + q_use;
                    const Scalar denom_dua = std::max<Scalar>(
                        1e-30, std::max(inf_norm(Pxq),
                                        inf_norm(A_use.transpose() * ybar)));
                    npri = r.pri_inf / denom_pri;
                    ndua = r.dua_inf / denom_dua;
                }

                if (ndua > 0) {
                    const Scalar ratio = std::sqrt(npri / ndua);
                    if (ratio >= 5.0 || ratio <= 0.2) {
                        const Scalar scale =
                            std::clamp(ratio, Scalar(0.2), Scalar(5.0));

                        // Update algorithmic rho vector
                        rho *= scale;
                        rho = rho.cwiseMax(cfg.rho_min).cwiseMin(cfg.rho_max);

                        if (use_kkt) {
                            // Full rebuild of KKT when rho changes
                            refactor_count = 0;
                            if (!KKT.update_rho(rho)) {
                                refactor_count = 0;
                                while (!build_kkt(refactor_count)) {
                                    if (cfg.verbose)
                                        std::cerr << "[sOSQP] KKT restore "
                                                     "rebuild failed; "
                                                     "bump diag_reg\n";
                                    if (++refactor_count > cfg.max_refactor)
                                        return map_finalize_and_return(
                                            "factorization_failed");
                                }
                            }
                        } else {
                            // Preserve symbolic analysis; refresh G if clipping
                            // made the rho update nonproportional.

                            refactor_count = 0;
                            while (!NEF.refactor_with_rho(A_use, rho)) {
                                if (cfg.verbose)
                                    std::cerr << "[sOSQP] NE refactor failed; "
                                                 "increasing regularization\n";
                                if (++refactor_count > cfg.max_refactor)
                                    return map_finalize_and_return(
                                        "factorization_failed");

                                // Rebuild once with higher regularization,
                                // using CURRENT rho as the new base
                                if (!NEF.build_once(
                                        P_sym, cfg.sigma,
                                        cfg.diag_reg *
                                            std::pow(10.0, refactor_count),
                                        A_use, rho)) {
                                    continue;  // try larger bump
                                }
                                break;
                            }
                        }
                    }
                }
            }
        }

        // ---- Max iters reached: map back and finalize
        out.iters = cfg.max_iter;
        map_finalize_and_return("max_iter_reached");
        // ADMM can identify the correct active set before its residuals meet
        // the stopping tolerances. A final active-set solve may still recover
        // an accurate solution within the same ADMM budget. try_polish accepts
        // only a finite primal-dual pair meeting the original KKT thresholds.
        if (cfg.polish && cfg.max_iter>0 && out.status=="max_iter_reached") {
            try_polish(out,P,q,A,l,u);
            if (out.x_polish) out.status="solved";
        }
        return finalize(out,P,A,q);
    }

   private:
    Settings cfg_;

    Result& finalize(Result& out, const SpMat& P, const SpMat& A,
                     const Vec& q) const {
        out.res = compute_residuals(P, A, out.x, out.z, q, out.y);
        out.obj_val = 0.5 * out.x.dot(P * out.x) + q.dot(out.x);
        if (!std::isfinite(out.obj_val) || !std::isfinite(out.res.pri_inf) ||
            !std::isfinite(out.res.dua_inf)) out.status = "numerical_error";
        return out;
    }

    // -------- Polishing: reduced KKT with active-set detection + refinement
    void try_polish(Result& out, const SpMat& P, const Vec& q, const SpMat& A,
                    const Vec& l, const Vec& u, bool retry_missed_bounds = false) const {
        const int n = int(P.rows());
        const int m = int(A.rows());
        if (m == 0) return;
        if (out.x.size() != n || out.z.size() != m || out.y.size() != m) return;

        // ---- Active set selection
        // Activity requires proximity to a bound. Tiny dual roundoff on an
        // interior row must not turn it into an equality in the polishing
        // system. When both bounds are near, use the dual sign; exact equality
        // rows are always active, including when their multiplier is zero.
        const Scalar tau_act = 1e-6;  // proximity tolerance to bounds
        std::vector<int> L, U;
        L.reserve(m);
        U.reserve(m);

        for (int i = 0; i < m; ++i) {
            const bool hasL = std::isfinite(l[i]);
            const bool hasU = std::isfinite(u[i]);

            const bool nearL = hasL && (out.z[i] - l[i] <= tau_act);
            const bool nearU = hasU && (u[i] - out.z[i] <= tau_act);

            if (out.y[i] < 0 && nearL) {
                L.push_back(i);
            } else if (out.y[i] > 0 && nearU) {
                U.push_back(i);
            } else {
                if (hasL && hasU && l[i] == u[i])
                    L.push_back(i);
                else if (nearL && !nearU)
                    L.push_back(i);
                else if (nearU && !nearL)
                    U.push_back(i);
                // if neither, leave inactive
            }
        }

        if (L.empty() && U.empty()) return;  // nothing to polish

        // Correct a few misclassified constraints on speculative solves only.
        // Each retry is centered on the unchanged ADMM iterate.
        // Without curvature the reduced solution can be arbitrary along a
        // nullspace, so its violated bounds are unreliable working-set guesses.
        const int attempts = retry_missed_bounds ? 4 : 1;
        for (int i = 0; i < attempts; ++i)
            if (!polish_face(out, P, q, A, l, u, L, U)) break;
    }

    // Return true only when the working set changed and warrants another solve.
    bool polish_face(Result& out, const SpMat& P, const Vec& q, const SpMat& A,
                     const Vec& l, const Vec& u, std::vector<int>& Ls,
                     std::vector<int>& Us) const {
        const int n = int(P.rows());
        const int m = int(A.rows());
        // ---- Helper: take selected rows from A (keeps sparse structure)
        auto take_rows = [&](const SpMat& Mx,
                             const std::vector<int>& idx) -> SpMat {
            if (idx.empty()) return SpMat(0, Mx.cols());
            const auto& sorted = idx;
            SpMat R(int(sorted.size()), Mx.cols());
            std::vector<Triplet> T;
            T.reserve(size_t(Mx.nonZeros()) * 1u);  // rough upper bound
            for (int k = 0; k < Mx.outerSize(); ++k) {
                for (SpMat::InnerIterator it(Mx, k); it; ++it) {
                    int r = it.row();
                    auto itp =
                        std::lower_bound(sorted.begin(), sorted.end(), r);
                    if (itp != sorted.end() && *itp == r) {
                        int rr = int(itp - sorted.begin());
                        T.emplace_back(rr, it.col(), it.value());
                    }
                }
            }
            R.setFromTriplets(T.begin(), T.end());
            R.makeCompressed();
            return R;
        };

        // ---- Build reduced KKT
        std::sort(Ls.begin(), Ls.end());
        std::sort(Us.begin(), Us.end());
        SpMat AL = take_rows(A, Ls);
        SpMat AU = take_rows(A, Us);

        // Normalize active rows before regularizing the polishing KKT.
        // Otherwise delta can overwhelm small constraint coefficients and
        // refinement barely corrects the active-bound residual.
        auto normalize_rows = [](SpMat& block) {
            Vec norms = solvers::ruiz::row_inf_norms(block);
            for (int i = 0; i < norms.size(); ++i)
                if (norms[i] == 0.) norms[i] = 1.;
            for (int j = 0; j < block.outerSize(); ++j)
                for (SpMat::InnerIterator it(block, j); it; ++it)
                    it.valueRef() /= norms[it.row()];
            return norms;
        };
        const Vec lower_norms = normalize_rows(AL);
        const Vec upper_norms = normalize_rows(AU);

        // Symmetrize P and add small delta on x-block
        SpMat Pp = Scalar(0.5) * (P + SpMat(P.transpose()));
        SpMat I_n(n, n);
        I_n.setIdentity();
        const Scalar delta = cfg_.polish_delta;
        Pp += delta * I_n;

        // Assemble:
        // [  Pp      AL^T     AU^T ] [x]   [ -q ]
        // [  AL     -delta I   0   ] [λL]  [  l_L ]
        // [  AU       0      -delta I] [λU] [  u_U ]
        const int nL = int(Ls.size());
        const int nU = int(Us.size());
        const int nK = n + nL + nU;

        std::vector<Triplet> T;
        T.reserve(size_t(Pp.nonZeros()) + size_t(AL.nonZeros()) * 2 +
                  size_t(AU.nonZeros()) * 2 + size_t(nL + nU));

        // Top-left: Pp
        for (int k = 0; k < Pp.outerSize(); ++k)
            for (SpMat::InnerIterator it(Pp, k); it; ++it)
                T.emplace_back(it.row(), it.col(), it.value());

        // Top-right: A_L^T at (0, n), A_U^T at (0, n+nL)
        auto add_block_AT = [&](const SpMat& B, int row_off, int col_off) {
            for (int k = 0; k < B.outerSize(); ++k)
                for (SpMat::InnerIterator it(B, k); it; ++it)
                    T.emplace_back(row_off + it.col(), col_off + it.row(),
                                   it.value());  // B^T
        };
        const int offL = n;
        const int offU = n + nL;
        add_block_AT(AL, 0, offL);
        add_block_AT(AU, 0, offU);

        // Middle-left: A_L at (n,0) and -delta*I at (n,n)
        for (int k = 0; k < AL.outerSize(); ++k)
            for (SpMat::InnerIterator it(AL, k); it; ++it)
                T.emplace_back(offL + it.row(), it.col(), it.value());
        for (int i = 0; i < nL; ++i) T.emplace_back(offL + i, offL + i, -delta);

        // Bottom-left: A_U at (n+nL,0) and -delta*I at (n+nL, n+nL)
        for (int k = 0; k < AU.outerSize(); ++k)
            for (SpMat::InnerIterator it(AU, k); it; ++it)
                T.emplace_back(offU + it.row(), it.col(), it.value());
        for (int i = 0; i < nU; ++i) T.emplace_back(offU + i, offU + i, -delta);

        SpMat KKT(nK, nK);
        KKT.setFromTriplets(T.begin(), T.end());
        KKT.makeCompressed();

        // RHS
        Vec rhs(nK);
        rhs.setZero();
        rhs.head(n) = -q;
        for (int i = 0; i < nL; ++i) rhs[offL + i] = l[Ls[i]] / lower_norms[i];
        for (int i = 0; i < nU; ++i) rhs[offU + i] = u[Us[i]] / upper_norms[i];

        // ---- Factor & solve (SparseLU is robust for quasi-definite with small
        // -delta)
        Eigen::SparseLU<SpMat> slu;
        slu.analyzePattern(KKT);
        slu.factorize(KKT);
        if (slu.info() != Eigen::Success) return false;

        // Center regularization on the ADMM iterate. A rank-deficient active
        // system has unconstrained directions; centering at zero can move an
        // otherwise accurate iterate across inactive bounds on degenerate LPs.
        Vec centered_rhs = rhs;
        centered_rhs.head(n) += delta * out.x;
        for (int i = 0; i < nL; ++i)
            centered_rhs[offL + i] -= delta * out.y[Ls[i]] * lower_norms[i];
        for (int i = 0; i < nU; ++i)
            centered_rhs[offU + i] -= delta * out.y[Us[i]] * upper_norms[i];
        Vec sol = slu.solve(centered_rhs);
        if (slu.info() != Eigen::Success || !sol.allFinite()) return false;

        // Factor the regularized system, but refine against the original
        // KKT equations so delta does not bias the polished solution.
        auto original_residual = [&](const Vec& point) -> Vec {
            Vec r = rhs - KKT * point;
            r.head(n) += delta * point.head(n);
            r.tail(nL + nU) -= delta * point.tail(nL + nU);
            return r;
        };
        Vec residual = original_residual(sol);
        for (int t = 0; t < cfg_.polish_refine_steps; ++t) {
            if (!residual.allFinite()) return false;
            const Scalar before = inf_norm(residual);
            if (before <= 1e-12) break;
            Vec correction = slu.solve(residual);
            if (slu.info() != Eigen::Success || !correction.allFinite()) break;
            Vec candidate = sol + correction;
            Vec next = original_residual(candidate);
            if (!candidate.allFinite() || !next.allFinite() || inf_norm(next) >= before) break;
            sol.swap(candidate);
            residual.swap(next);
        }

        Vec xhat = sol.head(n);
        const Vec ax = A * xhat;
        if (!ax.allFinite()) return false;
        const Vec zhat = project_box(ax, l, u);
        const Scalar eps = cfg_.eps_abs + cfg_.eps_rel *
            std::max(inf_norm(ax), inf_norm(zhat));
        Vec yhat = Vec::Zero(m);
        // Redundant active rows can give zero multipliers either sign at
        // roundoff. Remove only that noise in the normalized KKT coordinates;
        // the final primal/dual residual checks still validate the result.
        const Scalar dual_roundoff = 32 * std::numeric_limits<Scalar>::epsilon() *
                                    std::max(Scalar(1), inf_norm(sol.tail(nL + nU)));
        for (int i = 0; i < nL; ++i) {
            const int row = Ls[i];
            if (l[row] != u[row] && sol[offL + i] > 0) {
                if (sol[offL + i] > dual_roundoff) return false;
                sol[offL + i] = 0.;
            }
            yhat[row] = sol[offL + i] / lower_norms[i];
        }
        for (int i = 0; i < nU; ++i) {
            const int row = Us[i];
            if (l[row] != u[row] && sol[offU + i] < 0) {
                if (-sol[offU + i] > dual_roundoff) return false;
                sol[offU + i] = 0.;
            }
            yhat[row] = sol[offU + i] / upper_norms[i];
        }
        Eigen::Index row;
        if ((ax - zhat).cwiseAbs().maxCoeff(&row) > eps) {
            if (std::binary_search(Ls.begin(), Ls.end(), row) ||
                std::binary_search(Us.begin(), Us.end(), row)) return false;
            (ax[row] < zhat[row] ? Ls : Us).push_back(int(row));
            return true;
        }
        // Projection alone cannot detect a multiplier on an interior row.
        for (int i : Ls)
            if (std::abs(ax[i] - l[i]) > eps) return false;
        for (int i : Us)
            if (std::abs(ax[i] - u[i]) > eps) return false;

        const Residuals r_pol = compute_residuals(P, A, xhat, zhat, q, yhat);
        const Termination t_pol = compute_thresholds(P, A, xhat, zhat, q, yhat, cfg_);
        const Scalar obj_pol = 0.5 * xhat.dot(P * xhat) + q.dot(xhat);
        const Scalar roundoff = 32 * std::numeric_limits<Scalar>::epsilon();
        const Scalar primal_floor = roundoff * (1 + inf_norm(zhat));
        const Scalar dual_floor = roundoff * (1 + inf_norm(q) + inf_norm(P * xhat));
        if (std::isfinite(obj_pol) &&
            r_pol.pri_inf <= t_pol.eps_pri && r_pol.dua_inf <= t_pol.eps_dua &&
            r_pol.pri_inf <= std::max(out.res.pri_inf, primal_floor) &&
            r_pol.dua_inf <= std::max(out.res.dua_inf, dual_floor)) {
            // Keep all returned fields on the same accepted primal-dual pair.
            out.x = xhat;
            out.z = zhat;
            out.y = yhat;
            out.res = r_pol;
            out.obj_val = obj_pol;
            out.x_polish = xhat;
        }
        return false;
    }

    // -------- box projection --------
    static Vec project_box(const Vec& v, const Vec& l, const Vec& u) {
        if (v.size() == 0) return v;
        Vec out = v;
        for (int i = 0; i < out.size(); ++i) {
            if (std::isfinite(l[i])) out[i] = std::max(out[i], l[i]);
            if (std::isfinite(u[i])) out[i] = std::min(out[i], u[i]);
        }
        return out;
    }
};

// -------- Shared-interface adapter (qp_common::QPProblem/QPResult) --------
// osqp's native form is l <= Ax <= u; fold Ax=b in as rows with l=u=b.
inline qp_common::QPResult solve_common(const qp_common::QPProblem& prob,
                                        Settings settings = Settings{}) {
    const int n = prob.n();
    const int n_eq = prob.n_eq();
    const int n_in = prob.n_in();

    SpMat A_full(n_eq + n_in, n);
    Vec l_full(n_eq + n_in), u_full(n_eq + n_in);

    std::vector<Triplet> triplets;
    triplets.reserve(size_t(prob.A.nonZeros()) + size_t(prob.C.nonZeros()));
    for (int k = 0; k < prob.A.outerSize(); ++k)
        for (SpMat::InnerIterator it(prob.A, k); it; ++it)
            triplets.emplace_back(it.row(), it.col(), it.value());
    for (int k = 0; k < prob.C.outerSize(); ++k)
        for (SpMat::InnerIterator it(prob.C, k); it; ++it)
            triplets.emplace_back(n_eq + it.row(), it.col(), it.value());
    A_full.setFromTriplets(triplets.begin(), triplets.end());
    A_full.makeCompressed();

    l_full.head(n_eq) = prob.b;
    u_full.head(n_eq) = prob.b;
    l_full.tail(n_in) = prob.l;
    u_full.tail(n_in) = prob.u;

    sparse_osqp_solver solver(settings);
    Result raw = solver.solve(prob.P, prob.q, A_full, l_full, u_full);

    qp_common::QPResult out;
    if (raw.status == "solved") out.status = qp_common::QPStatus::Solved;
    else if (raw.status == "primal_infeasible") out.status = qp_common::QPStatus::PrimalInfeasible;
    else if (raw.status == "dual_infeasible") out.status = qp_common::QPStatus::DualInfeasible;
    else if (raw.status == "factorization_failed") out.status = qp_common::QPStatus::FactorizationFailed;
    else out.status = qp_common::QPStatus::MaxIterReached;

    out.iters = raw.iters;
    out.obj_val = raw.obj_val;
    out.x = raw.x;
    out.y = raw.y.head(n_eq);
    out.z = raw.y.tail(n_in);
    out.pri_res = raw.res.pri_inf;
    out.dua_res = raw.res.dua_inf;
    return out;
}

}  // namespace sosqp
