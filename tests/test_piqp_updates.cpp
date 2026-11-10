#include <cstdlib>
#include <iostream>
#include "qp/piqp.h"

void checkAugmentedFallback() {
    piqp::PIQPSettings settings;
    settings.eps_abs=settings.eps_rel=1e-11;
    settings.rho_init=settings.rho_floor=1e-16;
    settings.delta_init=settings.delta_floor=1e-12;
    settings.reg_eps=0.;
    piqp::SparseMatrix P(2,2),A(1,2);
    A.insert(0,0)=1.; A.insert(0,1)=1.;
    piqp::Vector q=piqp::Vector::Zero(2),b(1);
    b<<1.;
    piqp::piqp_solver solver(settings);
    solver.setup(P,q,A,b);
    for (double target:{1.,2.}) {
        b[0]=target;
        solver.update_values(P,q,A,b);
        const auto result=solver.solve();
        if (result.status!="solved" || std::abs(result.x.sum()-target)>1e-10 ||
            result.augmented_factorizations==0 || result.augmented_factorizations>result.iterations ||
            result.augmented_solves<result.augmented_factorizations ||
            result.max_augmented_backward_error>1e-10) std::exit(EXIT_FAILURE);
    }
    // Changing the row structure invalidates the augmented symbolic cache.
    A.resize(2,2); A.setZero();
    A.insert(0,0)=1.; A.insert(0,1)=1.;
    A.insert(1,0)=-2.; A.insert(1,1)=-2.;
    b.resize(2); b<<3.,-6.;
    solver.update_values(P,q,A,b);
    const auto changed=solver.solve();
    if (changed.status!="solved" || (A*changed.x-b).lpNorm<Eigen::Infinity>()>1e-10 ||
        changed.augmented_factorizations==0) std::exit(EXIT_FAILURE);

    // A failed SPD step caused by negative curvature must not be rescued by LU.
    P.resize(2,2); P.insert(0,0)=1.; P.insert(1,1)=1.;
    P.insert(0,1)=2.; P.insert(1,0)=2.;
    piqp::piqp_solver invalid(settings);
    const auto rejected=invalid.setup(P,q).solve();
    if (rejected.status!="numerical_error" || !rejected.x.allFinite() ||
        rejected.augmented_factorizations!=0) std::exit(EXIT_FAILURE);
}

void check(const piqp::PIQPResult& result, double x, double objective) {
    if (result.status != "solved" || std::abs(result.x[0] - x) > 1e-8 ||
        std::abs(result.obj_val - objective) > 1e-8) {
        std::cerr << result.status << " x=" << result.x.transpose()
                  << " objective=" << result.obj_val << '\n';
        std::exit(EXIT_FAILURE);
    }
}

void checkEqualityMetricUpdates() {
    piqp::PIQPSettings settings;
    settings.eps_abs = settings.eps_rel = 1e-10;
    piqp::piqp_solver solver(settings);
    piqp::SparseMatrix P(1, 1), A(3, 1);
    P.insert(0, 0) = 1.;
    A.insert(0, 0) = 1.;
    A.insert(1, 0) = -2.;
    piqp::Vector q = piqp::Vector::Zero(1), b = piqp::Vector::Zero(3);
    bool first = true;
    for (double scale : {1., 1e-9, 1e9, 1e-6, 1e6}) {
        const double expected = first ? 1. : 2.;
        A.coeffRef(0, 0) = scale;
        A.coeffRef(1, 0) = -2. * scale;
        b << scale * expected, -2. * scale * expected, 0.;
        if (first)
            solver.setup(P, q, A, b);
        else
            solver.update_values(P, q, A, b);
        check(solver.solve(), expected, .5 * expected * expected);
        first = false;
    }
}

void checkInequalityMetricUpdates() {
    piqp::PIQPSettings settings;
    settings.eps_abs = settings.eps_rel = 1e-10;
    piqp::piqp_solver solver(settings);
    piqp::SparseMatrix P(1, 1), G(1, 1);
    P.insert(0, 0) = 1.;
    G.insert(0, 0) = -1.;
    piqp::Vector q = piqp::Vector::Zero(1), h(1);
    bool first = true;
    for (double scale : {1., 1e-9, 1e9, 1e-6, 1e6}) {
        const double expected = first ? 1. : 2.;
        G.coeffRef(0, 0) = -scale;
        h[0] = -scale * expected;
        if (first)
            solver.setup(P, q, std::nullopt, std::nullopt, G, h);
        else
            solver.update_values(P, q, std::nullopt, std::nullopt, G, h);
        check(solver.solve(), expected, .5 * expected * expected);
        first = false;
    }
}

void checkWarmStartValidation() {
    piqp::PIQPSettings settings;
    settings.eps_abs = settings.eps_rel = 1e-10;
    piqp::SparseMatrix P(1, 1), A(1, 1), G(1, 1);
    P.insert(0, 0) = 1.;
    A.insert(0, 0) = 1.;
    G.insert(0, 0) = -1.;
    piqp::Vector q = piqp::Vector::Zero(1), b = piqp::Vector::Ones(1);
    piqp::Vector h = piqp::Vector::Zero(1);
    for (int failure = 0; failure < 8; ++failure) {
        piqp::piqp_solver solver(settings);
        solver.setup(P, q, A, b, G, h);
        const auto x = solver.getX(), y = solver.getY(), z = solver.getZ(), slack = solver.getS();
        piqp::Vector valid = piqp::Vector::Constant(1, 7.);
        piqp::Vector bad = piqp::Vector::Zero(failure < 4 ? 2 : 1);
        if (failure >= 4)
            bad[0] = std::numeric_limits< double >::quiet_NaN();
        bool rejected = false;
        try {
            switch (failure % 4) {
            case 0:
                solver.warm_start(bad);
                break;
            case 1:
                solver.warm_start(valid, bad);
                break;
            case 2:
                solver.warm_start(valid, valid, bad);
                break;
            case 3:
                solver.warm_start(valid, valid, valid, bad);
                break;
            }
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        if (!rejected || solver.getX() != x || solver.getY() != y || solver.getZ() != z ||
            solver.getS() != slack)
            std::exit(EXIT_FAILURE);
        for (int component = 0; component < 3; ++component) {
            rejected = false;
            try {
                if (component == 0)
                    solver.set_prox_centers(bad, valid, valid);
                if (component == 1)
                    solver.set_prox_centers(valid, bad, valid);
                if (component == 2)
                    solver.set_prox_centers(valid, valid, bad);
            } catch (const std::invalid_argument&) {
                rejected = true;
            }
            if (!rejected)
                std::exit(EXIT_FAILURE);
        }
        check(solver.solve(), 1., .5);
    }
    piqp::piqp_solver solver(settings);
    solver.setup(P, q);
    bool rejected = false;
    try {
        solver.warm_start(std::nullopt, b);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    if (!rejected)
        std::exit(EXIT_FAILURE);
    for (double bad : {-1., std::numeric_limits< double >::infinity(),
                       std::numeric_limits< double >::quiet_NaN()}) {
        for (bool first : {false, true}) {
            rejected = false;
            try {
                solver.set_prox_params(first ? bad : .1, first ? .1 : bad);
            } catch (const std::invalid_argument&) {
                rejected = true;
            }
            if (!rejected)
                std::exit(EXIT_FAILURE);
        }
    }
}

int main() {
    checkAugmentedFallback();
    checkWarmStartValidation();
    checkEqualityMetricUpdates();
    checkInequalityMetricUpdates();
    piqp::PIQPSettings settings;
    settings.eps_abs = settings.eps_rel = 1e-10;
    piqp::SparseMatrix P(1, 1), A(1, 1);
    P.insert(0, 0) = 1;
    A.insert(0, 0) = 1;
    piqp::Vector q(1), b(1);
    q << -1;
    piqp::piqp_solver solver(settings);
    solver.setup(P, q);
    check(solver.solve(), 1, -.5);
    P.coeffRef(0, 0) = 2;
    q << -4;
    solver.update_values(P, q);
    check(solver.solve(), 2, -4);

    b << 1;
    solver.setup(P, q, A, b);
    check(solver.solve(), 1, -3);
    b << 3;
    // A RHS-only update retains the existing constraint matrix.
    solver.update_values(P, q, std::nullopt, b);
    check(solver.solve(), 3, -3);
    bool rejected = false;
    try {
        solver.update_values(P, q, std::nullopt, piqp::Vector::Ones(2));
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    if (!rejected)
        return EXIT_FAILURE;
    check(solver.solve(), 3, -3);
    rejected = false;
    try {
        solver.setup(P, q, A); // missing RHS must not erase the old problem
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    if (!rejected)
        return EXIT_FAILURE;
    check(solver.solve(), 3, -3);

    auto check_vector = [](const piqp::PIQPResult& r, const piqp::Vector& expected) {
        if (r.status != "solved" || (r.x - expected).lpNorm< Eigen::Infinity >() > 1e-7) {
            std::cerr << "Pattern update failed: " << r.status << " " << r.x.transpose()
                      << " stat=" << r.residuals.stat_inf << " gap=" << r.residuals.gap << '\n';
            std::exit(EXIT_FAILURE);
        }
    };
    piqp::SparseMatrix H(2, 2);
    H.setIdentity();
    H *= 2;
    piqp::Vector cost(2), expected(2);
    cost << -2, -4;
    solver.setup(H, cost);
    check_vector(solver.solve(), (piqp::Vector(2) << 1, 2).finished());
    // Uncompressed insertion must trigger fresh symbolic analysis by default.
    H.coeffRef(0, 1) = 1;
    H.coeffRef(1, 0) = 1;
    solver.update_values(H, cost);
    check_vector(solver.solve(), (piqp::Vector(2) << 0, 2).finished());
    H = piqp::SparseMatrix(H.diagonal().asDiagonal());
    solver.update_values(H, cost);
    check_vector(solver.solve(), (piqp::Vector(2) << 1, 2).finished());

    H.setIdentity();
    cost.setZero();
    piqp::SparseMatrix row(1, 2);
    row.insert(0, 0) = 1;
    b << 1;
    solver.setup(H, cost, row, b);
    check_vector(solver.solve(), (piqp::Vector(2) << 1, 0).finished());
    row.coeffRef(0, 1) = 1;
    solver.update_values(H, cost, row);
    check_vector(solver.solve(), (piqp::Vector(2) << .5, .5).finished());
    row.resize(2, 2);
    row.insert(0, 0) = 1;
    row.insert(0, 1) = 1;
    row.insert(1, 0) = 1;
    row.insert(1, 1) = -1;
    piqp::Vector two_rhs(2);
    two_rhs << 1, .5;
    solver.update_values(H, cost, row, two_rhs);
    check_vector(solver.solve(), (piqp::Vector(2) << .75, .25).finished());

    row.resize(1, 2);
    row.insert(0, 0) = 1;
    b << -1;
    solver.setup(H, cost, std::nullopt, std::nullopt, row, b);
    check_vector(solver.solve(), (piqp::Vector(2) << -1, 0).finished());
    row.coeffRef(0, 1) = 1;
    solver.update_values(H, cost, std::nullopt, std::nullopt, row);
    check_vector(solver.solve(), (piqp::Vector(2) << -.5, -.5).finished());
    solver.update_values(H, cost, std::nullopt, std::nullopt, std::nullopt, std::nullopt, false);
    check_vector(solver.solve(), (piqp::Vector(2) << -.5, -.5).finished());
    cost << -1, 0;
    solver.update_values(H, cost);
    check_vector(solver.solve(), (piqp::Vector(2) << 0, -1).finished());
    row.resize(2, 2);
    row.insert(0, 0) = 1;
    row.insert(0, 1) = 1;
    row.insert(1, 0) = -1;
    two_rhs << -1, -.25;
    solver.update_values(H, cost, std::nullopt, std::nullopt, row, two_rhs);
    check_vector(solver.solve(), (piqp::Vector(2) << .25, -1.25).finished());
}
