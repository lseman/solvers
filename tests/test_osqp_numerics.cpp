#include <cstdlib>
#include <iostream>
#include "qp/osqp.h"

int main() {
    sosqp::SpMat P(2, 2), A(2, 2);
    P.setIdentity();
    A.insert(0, 0) = 1.0;
    A.insert(1, 0) = 2.0;
    A.insert(1, 1) = 3.0;
    sosqp::Vec base(2), rho(2), rhs(2);
    base << 0.1, 100.0;
    // A global reduction with a floor clips only the first component.
    rho << 0.01, 0.1;
    rhs << 2.0, -3.0;
    sosqp::NEFast cache;
    if (!cache.build_once(P, 1e-6, 1e-12, A, base) || !cache.refactor_with_rho(A, rho))
        return EXIT_FAILURE;
    sosqp::Vec x = cache.solve(rhs);
    sosqp::Vec residual =
        P * x + (1e-6 + 1e-12) * x + A.transpose() * rho.cwiseProduct(A * x) - rhs;
    if (residual.lpNorm< Eigen::Infinity >() > 1e-12 * rhs.lpNorm< Eigen::Infinity >()) {
        std::cerr << "Normal equations do not match clipped rho\n";
        return EXIT_FAILURE;
    }
    // A following proportional update must use the refreshed cache base.
    rho *= 2.0;
    if (!cache.refactor_with_rho(A, rho))
        return EXIT_FAILURE;
    x = cache.solve(rhs);
    residual = P * x + (1e-6 + 1e-12) * x + A.transpose() * rho.cwiseProduct(A * x) - rhs;
    if (residual.lpNorm< Eigen::Infinity >() > 1e-12 * rhs.lpNorm< Eigen::Infinity >()) {
        std::cerr << "Normal equations lost rho after cache refresh\n";
        return EXIT_FAILURE;
    }
    sosqp::sparse_osqp_solver solver;
    sosqp::Vec cost = sosqp::Vec::Zero(2), lower = sosqp::Vec::Constant(2, -1.0);
    sosqp::Vec upper = sosqp::Vec::Ones(2);
    for (int slot = 0; slot < 3; ++slot) {
        for (bool bad_size : {false, true}) {
            sosqp::Vec warm = sosqp::Vec::Zero(bad_size ? 1 : 2);
            if (!bad_size)
                warm[0] = std::numeric_limits< double >::quiet_NaN();
            bool rejected = false;
            try {
                solver.solve(P, cost, A, lower, upper, slot == 0 ? &warm : nullptr,
                             slot == 1 ? &warm : nullptr, slot == 2 ? &warm : nullptr);
            } catch (const std::invalid_argument&) {
                rejected = true;
            }
            if (!rejected) {
                std::cerr << "Invalid warm start was silently ignored\n";
                return EXIT_FAILURE;
            }
        }
    }
    // Invalid calls must not poison reuse of the solver's configuration.
    auto result = solver.solve(P, cost, A, lower, upper);
    if (result.status != "solved" || result.x.lpNorm< Eigen::Infinity >() > 1e-12)
        return EXIT_FAILURE;

    // A final active-set solve may meet the original KKT tolerances even when
    // ADMM exhausts its budget. Disabled polishing and zero budgets stay inert.
    sosqp::Settings settings;
    settings.enable_ruiz=settings.polish=false;
    settings.max_iter=5;
    settings.eps_abs=1e-16; settings.eps_rel=1e-8;
    sosqp::SpMat flat(1,1), tiny_row(1,1);
    tiny_row.insert(0,0)=1e-6;
    sosqp::Vec c(1),lo(1),hi(1);
    c<<-1.; lo<<-std::numeric_limits<double>::infinity(); hi<<1e-6;
    auto plain=sosqp::sparse_osqp_solver(settings).solve(flat,c,tiny_row,lo,hi);
    if (plain.status!="max_iter_reached" || plain.x_polish) return EXIT_FAILURE;
    settings.polish=true;
    auto polished=sosqp::sparse_osqp_solver(settings).solve(flat,c,tiny_row,lo,hi);
    if (polished.status!="solved" || polished.iters!=5 || !polished.x_polish ||
        std::abs(polished.x[0]-1.)>1e-8 || polished.res.pri_inf>1e-16 || polished.res.dua_inf>1e-8)
        return EXIT_FAILURE;
    settings.max_iter=0;
    auto zero=sosqp::sparse_osqp_solver(settings).solve(flat,c,tiny_row,lo,hi);
    if (zero.status!="max_iter_reached" || zero.iters!=0 || zero.x_polish) return EXIT_FAILURE;

    // A flat direction of the active KKT system must retain the feasible ADMM
    // point rather than jump toward zero through an inactive bound.
    sosqp::SpMat flat2(2, 2), identity(2, 2);
    identity.setIdentity();
    sosqp::Vec objective(2), lb(2), ub(2), initial_x(2), initial_y(2);
    objective << -1., 0.;
    lb << -std::numeric_limits<double>::infinity(), 2.;
    ub << 1., 3.;
    initial_x << 1., 2.5;
    initial_y << 1., 0.;
    settings.max_iter = 10;
    auto degenerate = sosqp::sparse_osqp_solver(settings).solve(
        flat2, objective, identity, lb, ub, &initial_x, nullptr, &initial_y);
    if (degenerate.status != "solved" || !degenerate.x_polish ||
        std::abs(degenerate.x[0] - 1.) > 1e-10 ||
        std::abs(degenerate.x[1] - 2.5) > 1e-10 ||
        degenerate.res.pri_inf > 1e-12 || degenerate.res.dua_inf > 1e-10) {
        std::cerr << "Polishing lost a feasible nullspace component\n";
        return EXIT_FAILURE;
    }
}
