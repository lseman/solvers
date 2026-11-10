/*
 * @file ip_solver.cpp
 * @brief Implements ip_solver functionality for the BALDES solver.
 *
 * This file implements the ip_solver logic used by the BALDES solver.
 *
 */

// #include "Definitions.h"

#define EIGEN_INITIALIZE_MATRICES_BY_ZERO

#include <omp.h>

#include <algorithm>
#include <array>
#include <Eigen/Dense>
#include <Eigen/Sparse>
#include <limits>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

#include "ipm/ip_solver.h"
#include "ipm/row_activity.h"
#include "ipm/standard_form.h"
#include "ipm/separable_columns.h"
#include "ipm/singleton_solution.h"
#include "ipm/primal_validation.h"
#include "ipm/primal_refinement.h"
#include "ipm/recession_certificate.h"
#include "ipm/infeasibility_certificate.h"
#include "ipm/parallel_rows.h"
#include "ipm/complementarity_gap.h"
#include "ipm/regularization_schedule.h"
#include "ipm/homogeneous_scalars.h"

/**
 * @brief Converts a dense vector to a sparse diagonal matrix.
 *
 * This function takes a dense vector and converts it into a sparse diagonal
 * matrix. The resulting sparse matrix has non-zero values only on its diagonal,
 * where the values are taken from the input vector.
 */
Eigen::SparseMatrix< double > ip_solver::convertToSparseDiagonal(const Eigen::VectorXd& vec) {
    Eigen::SparseMatrix< double > mat(vec.size(), vec.size());
    mat = vec.asDiagonal();
    return mat;
}

/**
 * @brief Converts the given linear programming problem to its standard form.
 *
 * This function transforms the input linear programming problem defined by the
 * matrices and vectors A, b, c, lb, ub, and sense into its standard form. The
 * standard form is characterized by having all variables non-negative and all
 * constraints as equalities.
 *
 */
void ip_solver::convert_to_standard_form(const Eigen::SparseMatrix< double >& A,
                                        const Eigen::VectorXd& b, const Eigen::VectorXd& c,
                                        const Eigen::VectorXd& lb, const Eigen::VectorXd& ub,
                                        const Eigen::VectorXd& sense,
                                        Eigen::SparseMatrix< double >& As, Eigen::VectorXd& bs,
                                        Eigen::VectorXd& cs) {
    auto form = ipm_presolve::make_standard_form(A, b, c, lb, ub, sense, false);
    As = std::move(form.A);
    bs = std::move(form.b);
    cs = std::move(form.c);
}

/**
 * @brief Updates the residuals for the interior point method solver.
 *
 * This function calculates and updates the primal residual (rp), upper bound
 * residual (ru), dual residual (rd), and gap residual (rg) along with their
 * norms.
 *
 */
void ip_solver::update_residuals(Residuals& res, const Eigen::VectorXd& x,
                                const Eigen::VectorXd& lambda, const Eigen::VectorXd& s,
                                const Eigen::VectorXd& v, const Eigen::VectorXd& w,
                                const Eigen::SparseMatrix< double >& A, const Eigen::VectorXd& b,
                                const Eigen::VectorXd& c, const Eigen::VectorXd& ubv,
                                const Eigen::VectorXi& ubi, double tau, double kappa) {
    // Pre-compute tau-scaled vectors to avoid repeated multiplications
    const Eigen::VectorXd tau_b = tau * b;
    const Eigen::VectorXd tau_c = tau * c;

    // Calculate primal residual (rp)
    res.rp.noalias() = tau_b - A * x;
    res.rpn = res.rp.norm();

    // Update residual for upper bounds (ru)
    res.ru = -v; // Direct assignment for better performance

    // Use raw pointers for faster access in the loop
    double* ru_data = res.ru.data();
    const double* ubv_data = ubv.data();
    const double* x_data = x.data();
    const int* ubi_data = ubi.data();
    const int ubi_size = ubi.size();

    // Parallelize the loop for updating ru
    for (int i = 0; i < ubi_size; ++i) {
        const int idx = ubi_data[i];
        ru_data[i] += tau * ubv_data[i] - x_data[idx];
    }

    // Calculate dual residual (rd)
    res.rd.noalias() = tau_c - A.transpose() * lambda - s;

    // Update rd with w values
    double* rd_data = res.rd.data();
    const double* w_data = w.data();

    // Parallelize the loop for updating rd
    for (int i = 0; i < ubi_size; ++i) {
        const int idx = ubi_data[i];
        rd_data[idx] += w_data[i];
    }

    // Calculate gap residual (rg) using dot products
    res.rg = ipm::homogeneous_gap(c,x,b,lambda,ubv,w,kappa);
    res.rgn = std::abs(res.rg);
}

/**
 * @brief Solves the augmented system for the given right-hand side vectors.
 *
 * This function solves the augmented system using either the augmented approach
 * or the regularized approach based on the preprocessor directive `AUGMENTED`.
 *
 */
void ip_solver::solve_augmented_system(Eigen::VectorXd& dx, Eigen::VectorXd& dy, SparseSolver& ls,
                                      const Eigen::VectorXd& xi_p, const Eigen::VectorXd& xi_d) {
    // Set-up right-hand side with preserved order
    Eigen::VectorXd xi(xi_d.size() + xi_p.size());
    xi << xi_d, xi_p;

    // Solve augmented system
    Eigen::VectorXd d = ls.solve(xi);
    // Recover dx, dy in original order
    dx = d.head(xi_d.size()); // Gets the first n elements
    dy = d.tail(xi_p.size()); // Gets the last m elements
}

void ip_solver::solve_augsys(Eigen::VectorXd& delta_x, Eigen::VectorXd& delta_y,
                            Eigen::VectorXd& delta_z, SparseSolver& ls,
                            const Eigen::VectorXd& theta_vw, const Eigen::VectorXi& ubi,
                            const Eigen::VectorXd& xi_p, const Eigen::VectorXd& xi_d,
                            const Eigen::VectorXd& xi_u) {
    // Static allocation for frequently used vectors
    static Eigen::VectorXd xi_d_mod;
    if (xi_d_mod.size() != xi_d.size()) {
        xi_d_mod.resize(xi_d.size());
    }

    // Use direct memory copy instead of assignment
    std::memcpy(xi_d_mod.data(), xi_d.data(), xi_d.size() * sizeof(double));

    // Get raw pointers for faster access
    double* xi_d_data = xi_d_mod.data();
    const double* theta_vw_data = theta_vw.data();
    const double* xi_u_data = xi_u.data();
    const int* ubi_data = ubi.data();
    const int ubi_size = ubi.size();

    for (int i = 0; i < ubi_size; ++i) {
        const int idx = ubi_data[i];
        xi_d_data[idx] -= xi_u_data[i] * theta_vw_data[i];
    }

    // Solve augmented system with optimized xi_d_mod
    solve_augmented_system(delta_x, delta_y, ls, xi_p, xi_d_mod);

    // Update delta_z efficiently
    delta_z.resize(ubi_size);
    double* delta_z_data = delta_z.data();
    const double* delta_x_data = delta_x.data();

    for (int i = 0; i < ubi_size; ++i) {
        const int idx = ubi_data[i];
        delta_z_data[i] = (delta_x_data[idx] - xi_u_data[i]) * theta_vw_data[i];
    }
}
/**
 * @brief Solves the Newton system for the interior point method.
 *
 * This function updates the provided solution vectors (Delta_x, Delta_lambda,
 * Delta_w, Delta_s, Delta_v) and scalars (Delta_tau, Delta_kappa) by solving
 * the augmented system using the provided sparse solver.
 *
 */
/**
 * @brief Solves the Newton system for the interior point method.
 *
 * This version eliminates redundant computations, improves clarity,
 * reduces temporary allocations, and fixes scoping issues from the original.
 */
void ip_solver::solve_newton_system(
    Eigen::VectorXd& Delta_x, Eigen::VectorXd& Delta_lambda, Eigen::VectorXd& Delta_w,
    Eigen::VectorXd& Delta_s, Eigen::VectorXd& Delta_v, double& Delta_tau, double& Delta_kappa,
    SparseSolver& ls, const Eigen::VectorXd& theta_vw, const Eigen::VectorXd& b,
    const Eigen::VectorXd& c, const Eigen::VectorXi& ubi, const Eigen::VectorXd& ubv,
    const Eigen::VectorXd& delta_x, // from affine step
    const Eigen::VectorXd& delta_y, const Eigen::VectorXd& delta_z, double delta_0,
    const Eigen::VectorXd& iter_x, const Eigen::VectorXd& iter_lambda,
    const Eigen::VectorXd& iter_w, const Eigen::VectorXd& iter_s, const Eigen::VectorXd& iter_v,
    double iter_tau, double iter_kappa, const Eigen::VectorXd& xi_p, const Eigen::VectorXd& xi_u,
    const Eigen::VectorXd& xi_d, double xi_g, const Eigen::VectorXd& xi_xs,
    const Eigen::VectorXd& xi_vw, double xi_tau_kappa) {
    const double inv_tau = 1.0 / iter_tau;
    const double inv_kappa = 1.0 / iter_kappa;

    // Precompute modified right-hand sides (avoid redundant array expressions)
    Eigen::VectorXd xi_d_mod = xi_d.array() - (xi_xs.array() / iter_x.array());
    Eigen::VectorXd xi_u_mod = xi_u.array() - (xi_vw.array() / iter_w.array());

    // Solve the augmented system with modified RHS
    solve_augsys(Delta_x, Delta_lambda, Delta_w, ls, theta_vw, ubi, xi_p, xi_d_mod, xi_u_mod);

    Delta_tau = ipm::homogeneous_tau_direction(c,Delta_x,b,Delta_lambda,ubv,Delta_w,
                                              xi_g,xi_tau_kappa,inv_tau,delta_0);

    Delta_kappa = (xi_tau_kappa - iter_kappa * Delta_tau) * inv_tau;

    // Final updates using vectorized operations
    Delta_x.array() += Delta_tau * delta_x.array();
    Delta_lambda.array() += Delta_tau * delta_y.array();
    Delta_w.array() += Delta_tau * delta_z.array(); // Note: delta_z, not delta_w

    // Compute Delta_s and Delta_v (complementarity residuals)
    Delta_s = (xi_xs.array() - iter_s.array() * Delta_x.array()) / iter_x.array();
    Delta_v = (xi_vw.array() - iter_v.array() * Delta_w.array()) / iter_w.array();
}

/**
 * @brief Computes the maximum step size (alpha) for a single direction vector.
 *
 * This function calculates the maximum allowable step size (alpha) such that
 * the updated vector (v + alpha * dv) remains non-negative. It iterates through
 * each element of the input vectors `v` and `dv`, and for each negative element
 * in `dv`, it computes a potential alpha value. The minimum of these potential
 * alpha values is returned as the result.
 *
 */
double ip_solver::max_alpha_single(const Eigen::VectorXd& v, const Eigen::VectorXd& dv) {
    double alpha = std::numeric_limits< double >::infinity();

    // Get direct access to data
    const double* v_data = v.data();
    const double* dv_data = dv.data();
    const Eigen::Index size = v.size();

    // Process in chunks for better cache utilization
    constexpr Eigen::Index CHUNK_SIZE = 4;
    Eigen::Index i = 0;

    // Process main chunks
    for (; i + CHUNK_SIZE <= size; i += CHUNK_SIZE) {
        if (dv_data[i] < 0)
            alpha = std::min(alpha, -v_data[i] / dv_data[i]);
        if (dv_data[i + 1] < 0)
            alpha = std::min(alpha, -v_data[i + 1] / dv_data[i + 1]);
        if (dv_data[i + 2] < 0)
            alpha = std::min(alpha, -v_data[i + 2] / dv_data[i + 2]);
        if (dv_data[i + 3] < 0)
            alpha = std::min(alpha, -v_data[i + 3] / dv_data[i + 3]);
    }

    // Handle remaining elements
    for (; i < size; ++i) {
        if (dv_data[i] < 0) {
            alpha = std::min(alpha, -v_data[i] / dv_data[i]);
        }
    }

    return alpha;
}
/**
 * @brief Computes the maximum step size (alpha) that can be taken along the
 * direction of the search vectors.
 *
 * This function calculates the maximum allowable step size (alpha) that can be
 * taken along the direction of the search vectors (dx, dv, ds, dw) without
 * violating certain constraints. It considers the current values of the
 * variables (x, v, s, w) and their respective search directions. Additionally,
 * it takes into account the step sizes for tau and kappa.
 *
 */
double ip_solver::max_alpha(const Eigen::VectorXd& x, const Eigen::VectorXd& dx,
                           const Eigen::VectorXd& v, const Eigen::VectorXd& dv,
                           const Eigen::VectorXd& s, const Eigen::VectorXd& ds,
                           const Eigen::VectorXd& w, const Eigen::VectorXd& dw, double tau,
                           double dtau, double kappa, double dkappa) {
    // Limit to a full Newton step as well as the first positivity boundary.
    double alpha = (dtau < 0) ? std::min(1.0, -tau / dtau) : 1.0;

    // Check kappa condition and update alpha if needed
    if (dkappa < 0) {
        double alpha_kappa = -kappa / dkappa;
        if (alpha_kappa < alpha) {
            alpha = alpha_kappa;
        }
    }

    // Efficiently compute and update minimum alpha for each vector pair
    double potential_alpha = max_alpha_single(x, dx);
    if (potential_alpha < alpha)
        alpha = potential_alpha;

    potential_alpha = max_alpha_single(v, dv);
    if (potential_alpha < alpha)
        alpha = potential_alpha;

    potential_alpha = max_alpha_single(s, ds);
    if (potential_alpha < alpha)
        alpha = potential_alpha;

    potential_alpha = max_alpha_single(w, dw);
    if (potential_alpha < alpha)
        alpha = potential_alpha;

    return alpha;
}

/**
 * @brief Runs the optimization process on the given model data.
 *
 * This function performs an optimization using an interior point method (IPM)
 * on the provided model data. It converts the model data to a standard form,
 * initializes necessary variables, and iteratively solves the optimization
 * problem until convergence or the maximum number of iterations is reached.
 *
 */
void ip_solver::solve(const Eigen::SparseMatrix< double >& A, const Eigen::VectorXd& b,
                     const Eigen::VectorXd& c, const Eigen::VectorXd& lb, const Eigen::VectorXd& ub,
                     const Eigen::VectorXd& sense, double tol) {
    OptimizationData data;
    data.As = A;
    data.As.makeCompressed();
    data.bs = b;
    data.cs = c;
    data.lo = lb;
    data.hi = ub;
    data.sense = sense;
    run_optimization(data, tol);
}

void ip_solver::run_optimization(const OptimizationData& data, const double tol) {
    status_ = "not_solved";
    iterations_ = 0;
    ls.resetStatistics();
    objVal = std::numeric_limits<double>::quiet_NaN();
    primal_vals.clear();
    dual_vals.clear();
    unbounded_ray_.clear();
    infeasibility_certificate_.clear();
    if(max_iter < 0 || !std::isfinite(tol) || tol <= 0.)
        throw std::invalid_argument("ipm: max_iter must be nonnegative and tolerance finite and positive");

    const Eigen::SparseMatrix< double >& As = data.As;
    const Eigen::VectorXd& bs = data.bs;
    const Eigen::VectorXd& cs = data.cs;
    const Eigen::VectorXd& lo = data.lo;
    const Eigen::VectorXd& hi = data.hi;
    const Eigen::VectorXd& sense = data.sense;

    if(As.rows()!=bs.size() || As.cols()!=cs.size() || lo.size()!=cs.size() ||
       hi.size()!=cs.size() || sense.size()!=As.rows())
        throw std::invalid_argument("ipm: inconsistent problem dimensions");
    if(!bs.allFinite() || !cs.allFinite() || !sense.allFinite())
        throw std::invalid_argument("ipm: objective, RHS and senses must be finite");
    for(int i=0;i<sense.size();++i)
        if(sense[i]!=-1. && sense[i]!=0. && sense[i]!=1.)
            throw std::invalid_argument("ipm: numeric senses must be -1, 0, or 1");
    for(int j=0;j<lo.size();++j)
        if(std::isnan(lo[j]) || std::isnan(hi[j]) || lo[j]>hi[j] ||
           lo[j]==infty || hi[j]==-infty)
            throw std::invalid_argument("ipm: invalid variable bounds");
    std::vector<unsigned char> column_used(As.cols(), 0);
    for(int j=0;j<As.outerSize();++j)
        for(Eigen::SparseMatrix<double>::InnerIterator it(As,j);it;++it) {
            if(!std::isfinite(it.value())) throw std::invalid_argument("ipm: matrix entries must be finite");
            if(it.value()!=0.) column_used[j]=1;
        }

    const auto contradiction=ipm_presolve::row_bound_contradiction(As,bs,lo,hi,sense);
    Eigen::VectorXd parallel_certificate;
    if (contradiction.row<0) parallel_certificate=ipm_presolve::parallel_row_certificate(As,bs,sense);
    if(contradiction.row>=0 || (parallel_certificate.size()!=0 &&
       ipm_presolve::verify_box_certificate(As,bs,lo,hi,sense,parallel_certificate))) {
        status_="primal_infeasible";
        infeasibility_certificate_.assign(bs.size(),0.);
        if (contradiction.row>=0)
            infeasibility_certificate_[contradiction.row]=contradiction.multiplier;
        else
            infeasibility_certificate_.assign(parallel_certificate.data(),
                                              parallel_certificate.data()+parallel_certificate.size());
        dual_vals.assign(bs.size(),0.);
        primal_vals.resize(cs.size());
        ipm_presolve::detail::ExactProductSum objective;
        for(int j=0;j<cs.size();++j) {
            primal_vals[j]=std::max(lo[j],std::min(0.,hi[j]));
            objective.add_product(cs[j], primal_vals[j]);
        }
        objVal=objective.rounded();
        return;
    }

    // An isolated cost-bearing variable proves dual infeasibility directly,
    // even when its nonzero cost is far below the iteration tolerance.
    bool all_determined = true;
    for (int j = 0; j < As.cols(); ++j) {
        if (column_used[j]) {
            if (lo[j] != hi[j]) all_determined = false;
            continue;
        }
        const auto decision = ipm_presolve::separable_column(cs[j], lo[j], hi[j]);
        if (decision.recession == 0.) continue;
        status_ = "dual_infeasible";
        unbounded_ray_.assign(cs.size(), 0.);
        unbounded_ray_[j] = decision.recession;
        dual_vals.assign(bs.size(), 0.);
        primal_vals.resize(cs.size());
        ipm_presolve::detail::ExactProductSum objective;
        for (int k = 0; k < cs.size(); ++k) {
            primal_vals[k] = std::max(lo[k], std::min(0., hi[k]));
            objective.add_product(cs[k], primal_vals[k]);
        }
        objVal = objective.rounded();
        return;
    }

    // If every used column is fixed, all remaining variables are separable.
    // Row presolve has proved feasibility of the determined row activities.
    if (all_determined) {
        primal_vals.resize(cs.size());
        dual_vals.assign(bs.size(), 0.);
        ipm_presolve::detail::ExactProductSum objective;
        for (int j = 0; j < cs.size(); ++j) {
            primal_vals[j] = column_used[j] ? lo[j] :
                            ipm_presolve::separable_column(cs[j], lo[j], hi[j]).value;
            objective.add_product(cs[j], primal_vals[j]);
        }
        objVal = objective.rounded();
        status_ = std::isfinite(objVal) ? "solved" : "numerical_error";
        return;
    }
    if (const auto singleton = ipm_presolve::exact_singleton_solution(
            As, bs, cs, lo, hi, sense, column_used, tol)) {
        primal_vals.assign(singleton->point.data(), singleton->point.data() + singleton->point.size());
        dual_vals.assign(singleton->dual.data(), singleton->dual.data() + singleton->dual.size());
        ipm_presolve::detail::ExactProductSum objective;
        for (int j = 0; j < cs.size(); ++j) objective.add_product(cs[j], singleton->point[j]);
        objVal = objective.rounded();
        status_ = std::isfinite(objVal) ? "solved" : "numerical_error";
        return;
    }
    status_ = "max_iter";

    auto form = ipm_presolve::make_standard_form(As, bs, cs, lo, hi, sense);
    auto& A = form.A;
    auto& b = form.b;
    auto& c = form.c;
    const auto& row_divisor = form.row_divisor;

    // A positive objective rescaling preserves the minimizer. Normalize even
    // tiny costs so absolute stopping tolerances cannot erase their ordering.
    double cost_divisor = c.size() ? c.lpNorm<Eigen::Infinity>() : 0.;
    if (cost_divisor == 0.) cost_divisor = 1.;
    for (int j = 0; j < c.size(); ++j)
        if (c[j] != 0. && c[j] / cost_divisor == 0.) {
            cost_divisor = 1.;
            break;
        }
    c /= cost_divisor;

    const int n = A.cols();
    const int m = A.rows();

    // Initialize primal/dual variables
    Eigen::VectorXd x = Eigen::VectorXd::Ones(n);
    Eigen::VectorXd lambda = Eigen::VectorXd::Zero(m);
    Eigen::VectorXd s = Eigen::VectorXd::Ones(n);
    warm_start = false;
    n_slacks_old = n_slacks;

    const auto& ubi = form.upper_indices;
    const auto& ubv = form.upper_values;

    // Initialize additional vectors
    Eigen::VectorXd v = Eigen::VectorXd::Ones(ubv.size());
    Eigen::VectorXd w = Eigen::VectorXd::Ones(ubv.size());
    double tau = 1.0, kappa = 1.0;
    Eigen::VectorXd regP = Eigen::VectorXd::Ones(n);
    Eigen::VectorXd regD = Eigen::VectorXd::Ones(m);
    double regG = 1.0;

    ls.reset();
    start_linear_solver(ls, A);

    const int nc = A.rows();
    const int nv = A.cols();
    const int nu = ubi.size();
    const double b_norm = b.lpNorm< Eigen::Infinity >();
    const double ubv_norm = ubv.lpNorm< Eigen::Infinity >();
    const double c_norm = c.lpNorm< Eigen::Infinity >();

    // Preallocate vectors (reuse storage in each iteration)
    Eigen::VectorXd delta_x = Eigen::VectorXd::Zero(nv);
    Eigen::VectorXd delta_y = Eigen::VectorXd::Zero(nc);
    Eigen::VectorXd delta_z = Eigen::VectorXd::Zero(nu);
    Residuals res;

    ipm::RegularizationSchedule regularization;
    double r_min = regularization.floor();
    int ncor = 0;
    double _p, _d, _g, mu;
    double alpha, alpha_c, alpha_;
    double beta, gamma, damping, oneMinusAlpha;
    double mu_l, mu_u, taukappa, t0;
    Eigen::VectorXd theta_vw, theta_xs;
    Eigen::VectorXd Delta_x = Eigen::VectorXd::Zero(x.size());
    Eigen::VectorXd Delta_lambda = Eigen::VectorXd::Zero(lambda.size());
    Eigen::VectorXd Delta_w = Eigen::VectorXd::Zero(w.size());
    Eigen::VectorXd Delta_s = Eigen::VectorXd::Zero(s.size());
    Eigen::VectorXd Delta_v = Eigen::VectorXd::Zero(v.size());
    double Delta_tau = 0.0, Delta_kappa = 0.0;
    Eigen::VectorXd Delta_x_c = Eigen::VectorXd::Zero(x.size());
    Eigen::VectorXd Delta_lambda_c = Eigen::VectorXd::Zero(lambda.size());
    Eigen::VectorXd Delta_w_c = Eigen::VectorXd::Zero(w.size());
    Eigen::VectorXd Delta_s_c = Eigen::VectorXd::Zero(s.size());
    Eigen::VectorXd Delta_v_c = Eigen::VectorXd::Zero(v.size());
    double Delta_tau_c = 0.0, Delta_kappa_c = 0.0;
    const Eigen::VectorXd zero_rp = Eigen::VectorXd::Zero(nc);
    const Eigen::VectorXd zero_ru = Eigen::VectorXd::Zero(nu);
    const Eigen::VectorXd zero_rd = Eigen::VectorXd::Zero(nv);
    Eigen::VectorXd xs, vw, t_xs, t_vw;
    double delta_0, bl_dot_lambda;
    bool saved_interior_solution_bool = false;

    // Adaptive tolerance parameters
    double adaptive_tol = 1e-9;

    auto certify_infeasible = [&]() {
        if(!lambda.allFinite() || lambda.size()<form.original_rows.size()) return false;
        Eigen::VectorXd candidate = Eigen::VectorXd::Zero(bs.size());
        // The positive global objective scale cancels in a normalized ray.
        long double candidate_norm = 0.;
        for (int i = 0; i < form.original_rows.size(); ++i)
            candidate_norm = std::max(candidate_norm,
                std::abs(static_cast<long double>(lambda[i]) / row_divisor[i]));
        if (candidate_norm == 0. || !std::isfinite(candidate_norm)) return false;
        for (int i = 0; i < form.original_rows.size(); ++i)
            candidate[form.original_rows[i]] = static_cast<double>((static_cast<long double>(lambda[i]) /
                                               row_divisor[i]) / candidate_norm);
        for(int i=0;i<candidate.size();++i) {
            if(sense[i]==-1.) candidate[i]=std::max(candidate[i],0.);
            if(sense[i]==0.) candidate[i]=std::min(candidate[i],0.);
        }
        const double norm=candidate.size()?candidate.lpNorm<Eigen::Infinity>():0.;
        if(norm==0.) return false;
        candidate/=norm;
        candidate=ipm_presolve::recover_box_certificate(As,bs,lo,hi,sense,candidate);
        if(candidate.size()==0) return false;
        infeasibility_certificate_.assign(candidate.data(),candidate.data()+candidate.size());
        status_="primal_infeasible";
        return true;
    };

    auto certify_recession = [&]() {
        Eigen::Matrix<long double, Eigen::Dynamic, 1> wide =
            Eigen::Matrix<long double, Eigen::Dynamic, 1>::Zero(cs.size());
        for (int j = 0; j < cs.size(); ++j) {
            if (form.positive[j] < 0 || (std::isfinite(lo[j]) && std::isfinite(hi[j]))) continue;
            const int column = form.positive[j];
            wide[j] = static_cast<long double>(x[column]) * form.column_scale[column];
            if (form.negative[j] >= 0)
                wide[j] -= static_cast<long double>(x[form.negative[j]]) * form.column_scale[form.negative[j]];
            else if (!std::isfinite(lo[j])) wide[j] = -wide[j];
        }
        if (!wide.allFinite()) return false;
        const long double norm = wide.size() ? wide.lpNorm<Eigen::Infinity>() : 0.;
        if (norm == 0.) return false;
        Eigen::VectorXd candidate = (wide / norm).cast<double>();
        candidate = ipm_presolve::recover_recession_certificate(As, cs, lo, hi, sense, candidate);
        if (candidate.size() == 0) return false;
        unbounded_ray_.assign(candidate.data(), candidate.data() + candidate.size());
        status_ = "dual_infeasible";
        return true;
    };

    auto finite_direction = [](const Eigen::VectorXd& dx, const Eigen::VectorXd& dy,
                               const Eigen::VectorXd& dw, const Eigen::VectorXd& ds,
                               const Eigen::VectorXd& dv, double dt, double dk) {
        return dx.allFinite() && dy.allFinite() && dw.allFinite() && ds.allFinite() &&
               dv.allFinite() && std::isfinite(dt) && std::isfinite(dk);
    };
    auto positive_finite = [](const Eigen::VectorXd& values) {
        return values.allFinite() && (values.array() > 0.).all();
    };

    auto recover_primal = [&]() {
        Eigen::VectorXd original_x(As.cols());
        for (int j = 0; j < lo.size(); ++j) {
            const int column = form.positive[j];
            if (column < 0) {
                original_x[j] = form.anchor[j];
                continue;
            }
            const long double scaled_x = static_cast<long double>(x[column]) * form.column_scale[column];
            if (form.negative[j] >= 0)
                original_x[j] = static_cast<double>((scaled_x -
                    static_cast<long double>(x[form.negative[j]]) * form.column_scale[form.negative[j]]) / tau);
            else if (std::isfinite(lo[j]))
                original_x[j] = static_cast<double>(lo[j] + scaled_x / tau);
            else
                original_x[j] = static_cast<double>(hi[j] - scaled_x / tau);
        }
        return original_x;
    };
    std::optional<Eigen::SparseMatrix<double, Eigen::RowMajor>> original_rows;
    std::optional<Eigen::VectorXd> refined_primal;

    // Main optimization loop
    for (int k = 0; k < max_iter; ++k) {
        iterations_ = k;
        ncor = 0;
        beta = 0.1;

        // Zero out temporary vectors (reuse allocated memory)
        delta_x.setZero();
        delta_y.setZero();
        delta_z.setZero();
        Delta_x.setZero();
        Delta_lambda.setZero();
        Delta_w.setZero();
        Delta_s.setZero();
        Delta_v.setZero();
        Delta_tau = 0.0;
        Delta_kappa = 0.0;

        // Update residuals and compute centrality measure
        update_residuals(res, x, lambda, s, v, w, A, b, c, ubv, ubi, tau, kappa);
        // Every complementarity pair contributes to the centrality mean,
        // including the slack/multiplier pairs for finite upper bounds.
        mu = (tau * kappa + x.dot(s) + v.dot(w)) / (n + nu + 1.0);

        // Compute norms for convergence criteria (using Eigen’s vectorized norm
        // computations)
        const double rp_norm = res.rp.lpNorm< Eigen::Infinity >();
        const double ru_norm = res.ru.lpNorm< Eigen::Infinity >();
        const double rd_norm = res.rd.lpNorm< Eigen::Infinity >();
        // Combined residual computations
        bl_dot_lambda = ipm::homogeneous_dual_objective(b,lambda,ubv,w);
        _p = std::max(rp_norm / (tau * (1.0 + b_norm)), ru_norm / (tau * (1.0 + ubv_norm)));
        _d = rd_norm / (tau * (1.0 + c_norm));
        _g = std::abs(ipm::homogeneous_gap(c,x,b,lambda,ubv,w)) /
             (tau + std::abs(bl_dot_lambda));
        // The signed objective gap can hide complementarity behind cancelling
        // primal/dual residual terms. Require the nonnegative gap as well.
        _g = std::max(_g, ipm::relative_complementarity_gap(x, s, v, w, tau, bl_dot_lambda));

        // Save interior solution if conditions are met
        // if (!saved_interior_solution_bool &&
        //     (_d <= adaptive_tol && _g <= adaptive_tol * 2)) {
        //     save_interior_solution(x, lambda, w, s, v, tau, kappa);
        //     saved_interior_solution_bool = true;
        //     warm_start = true;
        // }
        if (!std::isfinite(_p) || !std::isfinite(_d) || !std::isfinite(_g) || !std::isfinite(mu)) {
            status_ = "numerical_error";
            break;
        }
        bool recovery_failed = false;
        if (_p <= tol && _d <= std::min(adaptive_tol, tol) && _g <= tol) {
            if (!original_rows) original_rows.emplace(As);
            const Eigen::VectorXd candidate = recover_primal();
            if (ipm_presolve::original_primal_feasible(*original_rows, bs, lo, hi, sense,
                                                       candidate, tol)) {
                status_ = "solved";
                break;
            }
            refined_primal = ipm_presolve::refine_primal(*original_rows, bs, cs, lo, hi,
                                                        sense, candidate, tol);
            if (refined_primal) {
                status_ = "solved";
                break;
            }
            recovery_failed = true;
        }
        // adaptive_tol = std::max(min_tol, adaptive_tol * scale_factor);

        if(k>0 && k%5==0 && (certify_infeasible() || certify_recession())) break;

        // Preserve stabilizing regularization while the residuals improve.
        // A fixed floor can otherwise dominate late Newton equations forever.
        const std::array< double, 4 > merit{_p, _d, _g, recovery_failed ? 1. : 0.};
        const std::array< double, 4 > required{tol, std::min(adaptive_tol, tol), tol, 0.};
        r_min = regularization.observe(merit, required);

        // Compute scaling factors
        theta_vw = w.cwiseQuotient(v);
        theta_xs = s.cwiseQuotient(x);
        for (int i = 0; i < ubi.size(); ++i) {
            theta_xs[ubi[i]] += theta_vw[i];
        }

        if (!positive_finite(theta_xs) || !positive_finite(theta_vw)) {
            status_ = "numerical_error";
            break;
        }

        // A failed affine or corrector solve must restart the complete
        // direction with one consistent regularized matrix and interior point.
        auto compute_direction = [&]() -> bool {
            ncor = 0;
            // Solve the augmented system
            solve_augsys(delta_x, delta_y, delta_z, ls, theta_vw, ubi, b, c, ubv);
            delta_0 = ipm::homogeneous_schur_energy(x,s,regP,regD,delta_x,delta_y,
                                                   theta_vw,ubi,ubv,regG,kappa,tau);

            if (!delta_x.allFinite() || !delta_y.allFinite() || !delta_z.allFinite() ||
                !std::isfinite(delta_0) || delta_0 == 0.) {
                return false;
            }

            // First Newton solve
            solve_newton_system(Delta_x, Delta_lambda, Delta_w, Delta_s, Delta_v, Delta_tau,
                                Delta_kappa, ls, theta_vw, b, c, ubi, ubv, delta_x, delta_y, delta_z,
                                delta_0, x, lambda, w, s, v, tau, kappa, res.rp, res.ru, res.rd, res.rg,
                                -x.cwiseProduct(s), -v.cwiseProduct(w), -tau * kappa);

            if (!finite_direction(Delta_x, Delta_lambda, Delta_w, Delta_s, Delta_v,
                                  Delta_tau, Delta_kappa)) {
                return false;
            }

            alpha = max_alpha(x, Delta_x, v, Delta_v, s, Delta_s, w, Delta_w, tau, Delta_tau, kappa,
                              Delta_kappa);
            oneMinusAlpha = 1.0 - alpha;
            gamma = std::max(oneMinusAlpha * oneMinusAlpha * std::min(beta, oneMinusAlpha), 0.1);
            damping = 1.0 - gamma;

            // Second (damped) Newton solve
            solve_newton_system(
                Delta_x, Delta_lambda, Delta_w, Delta_s, Delta_v, Delta_tau, Delta_kappa, ls, theta_vw,
                b, c, ubi, ubv, delta_x, delta_y, delta_z, delta_0, x, lambda, w, s, v, tau, kappa,
                damping * res.rp, damping * res.ru, damping * res.rd, damping * res.rg,
                (-x.cwiseProduct(s)).array() + (gamma * mu) - Delta_x.cwiseProduct(Delta_s).array(),
                (-v.cwiseProduct(w)).array() + (gamma * mu) - Delta_v.cwiseProduct(Delta_w).array(),
                (-tau * kappa) + (gamma * mu) - Delta_tau * Delta_kappa);

            if (!finite_direction(Delta_x, Delta_lambda, Delta_w, Delta_s, Delta_v,
                                  Delta_tau, Delta_kappa)) {
                return false;
            }

            alpha = max_alpha(x, Delta_x, v, Delta_v, s, Delta_s, w, Delta_w, tau, Delta_tau, kappa,
                              Delta_kappa);

            // High-order correction steps
            while (ncor <= 2 && alpha < 0.9995) {
                ncor++;
                alpha_ = std::min(1.0, 2.0 * alpha);
                mu_l = beta * mu * gamma;
                mu_u = gamma * mu / beta;

                xs = x + alpha_ * Delta_x;
                xs.array() *= (s + alpha_ * Delta_s).array();
                vw = v + alpha_ * Delta_v;
                vw.array() *= (w + alpha_ * Delta_w).array();

                t_xs =
                    (xs.array() < mu_l)
                        .select(mu_l - xs.array(), (xs.array() > mu_u).select(mu_u - xs.array(), 0.0));
                t_vw =
                    (vw.array() < mu_l)
                        .select(mu_l - vw.array(), (vw.array() > mu_u).select(mu_u - vw.array(), 0.0));

                taukappa = (tau + alpha_ * Delta_tau) * (kappa + alpha_ * Delta_kappa);
                t0 = std::clamp(taukappa, mu_l, mu_u) - taukappa;
                const double sum_correction = (t_xs.sum() + t_vw.sum() + t0) / (nv + nu + 1);
                t_xs.array() -= sum_correction;
                t_vw.array() -= sum_correction;
                t0 -= sum_correction;

                // Solve for a correction with zero linear residuals. The clipped
                // product minus the trial product is the desired change, so its
                // sign matches the complementarity right-hand side.
                // solve_newton_system overwrites its outputs; add this correction
                // to the existing direction before comparing candidate steps.
                solve_newton_system(Delta_x_c, Delta_lambda_c, Delta_w_c, Delta_s_c, Delta_v_c,
                                    Delta_tau_c, Delta_kappa_c, ls, theta_vw, b, c, ubi, ubv, delta_x,
                                    delta_y, delta_z, delta_0, x, lambda, w, s, v, tau, kappa, zero_rp,
                                    zero_ru, zero_rd, 0, t_xs, t_vw, t0);
                Delta_x_c += Delta_x;
                Delta_lambda_c += Delta_lambda;
                Delta_w_c += Delta_w;
                Delta_s_c += Delta_s;
                Delta_v_c += Delta_v;
                Delta_tau_c += Delta_tau;
                Delta_kappa_c += Delta_kappa;

                // Corrections are optional: keep the valid predictor/corrector
                // direction if a higher-order solve breaks down.
                if (!finite_direction(Delta_x_c, Delta_lambda_c, Delta_w_c, Delta_s_c, Delta_v_c,
                                      Delta_tau_c, Delta_kappa_c))
                    break;

                alpha_c = max_alpha(x, Delta_x_c, v, Delta_v_c, s, Delta_s_c, w, Delta_w_c, tau,
                                    Delta_tau_c, kappa, Delta_kappa_c);
                if (alpha_c > alpha) {
                    Delta_x = Delta_x_c;
                    Delta_lambda = Delta_lambda_c;
                    Delta_w = Delta_w_c;
                    Delta_s = Delta_s_c;
                    Delta_v = Delta_v_c;
                    Delta_tau = Delta_tau_c;
                    Delta_kappa = Delta_kappa_c;
                    alpha = alpha_c;
                }
                if (alpha_c < 1.1 * alpha_)
                    break;
            }
            return std::isfinite(alpha) && alpha > 0. && alpha <= 1.;
        };
        bool direction_ready = false;
        for (int attempt = 0; attempt < 8; ++attempt) {
            regP = (regP / 10.0).cwiseMax(r_min);
            regD = (regD / 10.0).cwiseMax(r_min);
            regG = std::max(r_min, regG / 10.0);
            if (!regP.allFinite() || !regD.allFinite() || !std::isfinite(regG)) break;
            if (update_linear_solver(ls, theta_xs, regP, regD) == 0 && compute_direction()) {
                direction_ready = true;
                break;
            }
            regP *= 100.0;
            regD *= 100.0;
            regG *= 100.0;
        }
        if (!direction_ready) { status_ = "numerical_error"; break; }

        // Final update step (with slight back-off)
        alpha *= 0.9995;
        if (!std::isfinite(alpha) || alpha <= 0. || alpha > 1.) {
            status_ = "numerical_error";
            break;
        }
        // Reuse correction storage to stage the entire update. A failed
        // direction must not contaminate the last valid interior iterate.
        Delta_x_c = x + alpha * Delta_x;
        Delta_lambda_c = lambda + alpha * Delta_lambda;
        Delta_s_c = s + alpha * Delta_s;
        Delta_v_c = v + alpha * Delta_v;
        Delta_w_c = w + alpha * Delta_w;
        Delta_tau_c = tau + alpha * Delta_tau;
        Delta_kappa_c = kappa + alpha * Delta_kappa;
        if (!positive_finite(Delta_x_c) || !Delta_lambda_c.allFinite() ||
            !positive_finite(Delta_s_c) || !positive_finite(Delta_v_c) ||
            !positive_finite(Delta_w_c) || !std::isfinite(Delta_tau_c) ||
            Delta_tau_c <= 0. || !std::isfinite(Delta_kappa_c) || Delta_kappa_c <= 0.) {
            status_ = "numerical_error";
            break;
        }
        x.swap(Delta_x_c);
        lambda.swap(Delta_lambda_c);
        s.swap(Delta_s_c);
        v.swap(Delta_v_c);
        w.swap(Delta_w_c);
        tau = Delta_tau_c;
        kappa = Delta_kappa_c;
        iterations_ = k + 1;
    }

    if(status_!="solved" && status_!="primal_infeasible" && status_!="dual_infeasible") {
        if (!certify_infeasible()) certify_recession();
    }
    if(status_=="primal_infeasible" || status_=="dual_infeasible") {
        primal_vals.resize(cs.size());dual_vals.assign(bs.size(),0.);
        ipm_presolve::detail::ExactProductSum objective;
        for(int j=0;j<cs.size();++j) {
            primal_vals[j]=std::max(lo[j],std::min(0.,hi[j]));
            objective.add_product(cs[j], primal_vals[j]);
        }
        objVal=objective.rounded();
        return;
    }

    // Final solution recovery
    const Eigen::VectorXd original_x = refined_primal ? std::move(*refined_primal) : recover_primal();

    ipm_presolve::detail::ExactProductSum recovered_objective;
    for (int j = 0; j < cs.size(); ++j)
        recovered_objective.add_product(cs[j], original_x[j]);
    objVal = recovered_objective.rounded();
    Eigen::VectorXd original_dual = Eigen::VectorXd::Zero(bs.size());
    for (int i = 0; i < form.original_rows.size(); ++i)
        original_dual[form.original_rows[i]] = static_cast<double>((static_cast<long double>(lambda[i]) / tau) *
                                               cost_divisor / row_divisor[i]);
    dual_vals.assign(original_dual.data(), original_dual.data() + original_dual.size());
    primal_vals.assign(original_x.data(), original_x.data() + original_x.size());
    if(!original_x.allFinite() || !original_dual.allFinite() || !std::isfinite(objVal))
        status_="numerical_error";
}

#ifdef GUROBI
OptimizationData ip_solver::extractOptimizationComponents(GRBModel& model) {
    OptimizationData data;
    int numConstrs = model.get(GRB_IntAttr_NumConstrs);
    int numVars = model.get(GRB_IntAttr_NumVars);

    std::vector< Eigen::Triplet< double > > triplets;
    data.bs.resize(numConstrs);
    data.cs.resize(numVars);
    data.lo.resize(numVars);
    data.hi.resize(numVars);
    data.sense.resize(numConstrs);

    // Extract the objective function
    GRBVar* vars = model.getVars();
    for (int j = 0; j < numVars; ++j) {
        data.cs(j) = vars[j].get(GRB_DoubleAttr_Obj);
        data.lo(j) = vars[j].get(GRB_DoubleAttr_LB);

        if (vars[j].get(GRB_DoubleAttr_UB) == GRB_INFINITY) {
            data.hi(j) = std::numeric_limits< double >::infinity();
        } else {
            data.hi(j) = vars[j].get(GRB_DoubleAttr_UB);
        }
    }

    // Extract constraint coefficients and senses
    for (int i = 0; i < numConstrs; ++i) {
        GRBConstr constr = model.getConstr(i);
        GRBLinExpr expr = model.getRow(constr);
        data.bs(i) = constr.get(GRB_DoubleAttr_RHS);

        //
        data.sense(i) = (constr.get(GRB_CharAttr_Sense) == '=') ? 1 : 0;
        for (int j = 0; j < expr.size(); ++j) {
            // if constr.get(GRB_CharAttr_Sense) > flip the sign
            double coef;
            if (constr.get(GRB_CharAttr_Sense) == '>') {
                coef = -expr.getCoeff(j);
                data.bs(i) = -data.bs(i);
            } else {
                coef = expr.getCoeff(j);
            }
            GRBVar var = expr.getVar(j);
            if (coef != 0.0) {
                triplets.push_back(Eigen::Triplet< double >(i, var.index(), coef));
            }
        }
    }

    // Build the sparse matrix As
    data.As.resize(numConstrs, numVars);
    data.As.setFromTriplets(triplets.begin(), triplets.end());

    // save the model to a file, in the matricial form
    data.As.makeCompressed();

    return data;
}
#endif

OptimizationData ip_solver::convertToOptimizationData(const ModelData& modelData) {
    OptimizationData optData;

    optData.As = modelData.A_sparse.toEigenSparseMatrix();

    optData.bs = Eigen::VectorXd::Map(modelData.b.data(), modelData.b.size());
    optData.cs = Eigen::VectorXd::Map(modelData.c.data(), modelData.c.size());
    optData.lo = Eigen::VectorXd::Map(modelData.lb.data(), modelData.lb.size());
    optData.hi = Eigen::VectorXd::Map(modelData.ub.data(), modelData.ub.size());

    optData.sense.resize(modelData.sense.size());
    for (size_t i = 0; i < modelData.sense.size(); ++i) {
        if (modelData.sense[i] == '<') {
            optData.sense[i] = 0.0;
        } else if (modelData.sense[i] == '=') {
            optData.sense[i] = 1.0;
        } else if (modelData.sense[i] == '>') {
            optData.sense[i] = 0.0;
            optData.bs[i] = -optData.bs[i];
            optData.As.row(i) *= -1;
        }
    }

    return optData;
}

int ip_solver::update_linear_solver(SparseSolver& ls, const Eigen::VectorXd& theta,
                                   const Eigen::VectorXd& regP, const Eigen::VectorXd& regD) {
    // Update internal data
    ls.theta = theta;
    ls.regP = regP;
    ls.regD = regD;

    // Keep the full target matrix current for independent solve validation.
    {
        for (int i = 0; i < ls.n; ++i) {
            ls.S.coeffRef(i, i) = -theta[i] - regP[i];
        }
        for (int i = 0; i < ls.m; ++i) {
            ls.S.coeffRef(ls.n + i, ls.n + i) = regD[i];
        }
    }

    // Refactorize
    ls.factorizeMatrix(ls.S);

    return ls.info();
}

/**
 * Starts the linear solver by initializing the necessary data structures and
 * performing factorization.
 *
 */
void ip_solver::start_linear_solver(SparseSolver& ls, const Eigen::SparseMatrix< double >& A) {
    ls.A = A;
    ls.m = A.rows();
    ls.n = A.cols();
    // print ls.A size

    ls.theta = Eigen::VectorXd::Ones(ls.n);
    ls.regP = Eigen::VectorXd::Ones(ls.n);
    ls.regD = Eigen::VectorXd::Ones(ls.m);

    Eigen::SparseMatrix< double > topRight = ls.A.transpose();
    Eigen::SparseMatrix< double > bottomLeft = ls.A;
    Eigen::SparseMatrix< double > topLeft = convertToSparseDiagonal(-ls.theta - ls.regP);
    Eigen::SparseMatrix< double > bottomRight = convertToSparseDiagonal(ls.regD);

    // S_ is known, reserve space for it
    Eigen::SparseMatrix< double > S_(ls.n + ls.m, ls.n + ls.m);

    // Reserving space for tripletList
    int estimated_nonzeros = topLeft.nonZeros() + 2 * topRight.nonZeros() + bottomRight.nonZeros();
    std::vector< Eigen::Triplet< double > > tripletList;
    tripletList.reserve(estimated_nonzeros);

    // Insert topLeft, topRight, bottomLeft, bottomRight matrices
    auto insertBlock = [&](const Eigen::SparseMatrix< double >& block, int startRow, int startCol) {
        for (int k = 0; k < block.outerSize(); ++k) {
            for (Eigen::SparseMatrix< double >::InnerIterator it(block, k); it; ++it) {
                tripletList.emplace_back(it.row() + startRow, it.col() + startCol, it.value());
            }
        }
    };

    insertBlock(topLeft, 0, 0);
    insertBlock(topRight, 0, ls.n);
    insertBlock(bottomLeft, ls.n, 0);
    insertBlock(bottomRight, ls.n, ls.n);

    // Finally, set the values from the triplets
    S_.setFromTriplets(tripletList.begin(), tripletList.end());
    // S_.makeCompressed();

    ls.S = S_;
    // Factorize
    ls.factorizeMatrix(ls.S);
    // Log which solver is active
    std::cerr << "[IPM] Solver: " << ls.solverName() << std::endl;
}

Eigen::SparseMatrix< double > ModelData::SparseMatrix::toEigenSparseMatrix() const {
    Eigen::SparseMatrix< double > mat(num_rows, num_cols);
    std::vector< Eigen::Triplet< double > > triplets;
    triplets.reserve(values.size());
    for (int i = 0; i < num_rows; ++i) {
        for (int j = rowPtrs[i]; j < rowPtrs[i + 1]; ++j) {
            triplets.emplace_back(i, colIndices[j], values[j]);
        }
    }
    mat.setFromTriplets(triplets.begin(), triplets.end());
    return mat;
}
