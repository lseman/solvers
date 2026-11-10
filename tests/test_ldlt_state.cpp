#include <cstdlib>
#include <iostream>
#include "linear_system/ldlt/ldlt.h"
#include "linear_system/ldlt/ldlt_bk.h"
#include "linear_system/ldlt/supernodal_ldlt.h"

template < class Solver > void check() {
    using Matrix = typename Solver::MatrixType;
    Matrix identity;
    identity.n = 2;
    identity.Ap = {0, 1, 2};
    identity.Ai = {0, 1};
    identity.Ax = {1., 1.};
    Solver solver;
    solver.setRegularization(1e-4);
    if constexpr (requires { solver.setSupernodalFactorization(true); })
        solver.setSupernodalFactorization(true);
    solver.compute(identity);
    solver.compute(Matrix{});
    if (!solver.isFactorized() || !solver.factors().factorized || solver.size() != 0 ||
        !solver.solve({}).empty())
        std::exit(EXIT_FAILURE);
    if constexpr (requires { solver.supernodeRanges(); })
        if (!solver.supernodeRanges().empty())
            std::exit(EXIT_FAILURE);
    if constexpr (requires { solver.supernodalFactorization(); })
        if (!solver.supernodalFactorization())
            std::exit(EXIT_FAILURE);
    auto zero = identity;
    zero.Ax = {0., 0.};
    solver.compute(zero);
    auto x = solver.solve({1e-4, 1e-4});
    if (std::abs(x[0] - 1.) > 1e-12 || std::abs(x[1] - 1.) > 1e-12)
        std::exit(EXIT_FAILURE);
    for (int failure = 0; failure < 6; ++failure) {
        for (bool numeric_refactor : {false, true}) {
            solver.compute(identity);
            Matrix bad = identity;
            if (failure == 0)
                bad.Ap = {0, 3, 2};
            if (failure == 1)
                bad.Ap = {1, 1, 2};
            if (failure == 2)
                bad.Ai[0] = 2;
            if (failure == 3)
                bad.Ax.pop_back();
            if (failure == 4)
                bad.Ax[0] = std::numeric_limits< double >::quiet_NaN();
            if (failure == 5)
                bad.n = -1;
            bool rejected = false;
            try {
                if (numeric_refactor)
                    solver.factorizeMatrix(bad);
                else
                    solver.compute(bad);
            } catch (const std::invalid_argument&) {
                rejected = true;
            }
            if (!rejected || solver.isFactorized() || solver.factors().factorized)
                std::exit(EXIT_FAILURE);
            rejected = false;
            try {
                solver.solve({1., 1.});
            } catch (const std::runtime_error&) {
                rejected = true;
            }
            if (!rejected)
                std::exit(EXIT_FAILURE);
        }
    }
    solver.compute(identity);
    solver.reset();
    if (solver.isFactorized() || solver.factors().factorized || solver.size() != 0 ||
        solver.factors().n != 0)
        std::exit(EXIT_FAILURE);
    solver.compute(identity);
    solver.setRegularization(0);
    solver.factorizeMatrix(zero);
    if (solver.isFactorized() || solver.factors().factorized)
        std::exit(EXIT_FAILURE);
    if constexpr (requires { solver.setSupernodalFactorization(true); })
        solver.setSupernodalFactorization(true);
    auto singular = identity;
    singular.Ap = {0, 2, 4};
    singular.Ai = {0, 1, 0, 1};
    singular.Ax = {1., 1., 1., 1.};
    solver.compute(singular);
    if (solver.isFactorized() || solver.factors().factorized)
        std::exit(EXIT_FAILURE);
    solver.compute(identity);
    bool rejected_rhs = false;
    try {
        solver.solve({std::numeric_limits< double >::quiet_NaN(), 1.});
    } catch (const std::invalid_argument&) {
        rejected_rhs = true;
    }
    if (!rejected_rhs)
        std::exit(EXIT_FAILURE);
}
template < class Solver > void check_diagnostics() {
    using Matrix = typename Solver::MatrixType;
    Matrix A;
    A.n = 2;
    A.Ap = {0, 2, 4};
    A.Ai = {0, 1, 0, 1};
    A.Ax = {1., 1., 1., 1.};
    Solver solver;
    solver.setRegularization(1e-4);
    if constexpr (requires { solver.setSupernodalFactorization(true); })
        solver.setSupernodalFactorization(true);
    solver.compute(A);
    for (int repeat = 0; repeat < 3; ++repeat) {
        solver.factorizeMatrix(A);
        const auto& f = solver.factors();
        if (!solver.isFactorized() || f.perturbed_pivots != 1 || f.min_abs_pivot != 0 ||
            solver.numPerturbedPivots() != 1 || solver.minAbsPivot() != 0)
            std::exit(EXIT_FAILURE);
    }
    A.Ax = {3., 0., 0., 4.};
    solver.factorizeMatrix(A);
    if (solver.factors().perturbed_pivots != 0 || solver.minAbsPivot() != 3.)
        std::exit(EXIT_FAILURE);
}

void checkBKInput() {
    using Solver = ldlt::BunchKaufmanLDLT;
    Solver::MatrixType identity;
    identity.n = 2;
    identity.Ap = {0, 1, 2};
    identity.Ai = {0, 1};
    identity.Ax = {1., 1.};
    Solver solver;
    for (int failure = 0; failure < 8; ++failure) {
        solver.compute(identity);
        auto bad = identity;
        switch (failure) {
        case 0:
            bad.Ap = {0, 3, 2};
            break;
        case 1:
            bad.Ap = {1, 1, 2};
            break;
        case 2:
            bad.Ai[0] = 2;
            break;
        case 3:
            bad.Ax.pop_back();
            break;
        case 4:
            bad.n = -1;
            break;
        case 5:
            bad.Ap.clear();
            break;
        case 6:
            bad.Ai[0] = -1;
            break;
        case 7:
            bad.n = 0;
            break;
        }
        bool rejected = false;
        try {
            solver.compute(bad);
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        if (!rejected || solver.isFactorized())
            std::exit(EXIT_FAILURE);
        rejected = false;
        try {
            (void)solver.solve({1., 2.});
        } catch (const std::runtime_error&) {
            rejected = true;
        }
        if (!rejected)
            std::exit(EXIT_FAILURE);
        solver.compute(identity);
        if (solver.solve({1., 2.}) != std::vector< double >({1., 2.}))
            std::exit(EXIT_FAILURE);
    }
    solver.compute(Solver::MatrixType{});
    if (!solver.isFactorized() || solver.size() != 0 || !solver.solve({}).empty())
        std::exit(EXIT_FAILURE);
    Solver::MatrixType empty;
    empty.Ap = {0};
    solver.compute(empty);
    if (!solver.isFactorized() || !solver.solve({}).empty())
        std::exit(EXIT_FAILURE);
}

void checkBKDuplicates() {
    using Solver = ldlt::BunchKaufmanLDLT;
    for (int triangle = 0; triangle < 3; ++triangle) {
        Solver::MatrixType a;
        a.n = 2;
        a.Ap = {0};
        for (int j = 0; j < 2; ++j) {
            for (int i = 0; i < 2; ++i) {
                if ((triangle == 1 && i > j) || (triangle == 2 && i < j))
                    continue;
                const double value = i == j ? (i == 0 ? 4. : 3.) : 1.;
                // Duplicate coordinates, including the diagonal.
                a.Ai.insert(a.Ai.end(), {i, i});
                a.Ax.insert(a.Ax.end(), {.25 * value, .75 * value});
            }
            a.Ap.push_back(static_cast< int >(a.Ai.size()));
        }
        Solver solver;
        solver.compute(a);
        auto x = solver.solve({6., 7.});
        if (std::abs(4 * x[0] + x[1] - 6) > 1e-13 || std::abs(x[0] + 3 * x[1] - 7) > 1e-13)
            std::exit(EXIT_FAILURE);
    }
}

int main() {
    checkBKInput();
    checkBKDuplicates();
    check< ldlt::SimplicialLDLT< double, int > >();
    check< supernodal::SupernodalLDLT< double, int > >();
}
