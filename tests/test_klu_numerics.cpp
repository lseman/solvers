#include <cmath>
#include <cstdlib>
#include <limits>
#include "linear_system/klu/klu.h"

void checkPivotedSystems() {
    const double base[3][3] = {{0., 2., 1.}, {1., 0., 3.}, {4., 5., 6.}};
    const double expected[] = {1., -2., .5};
    for (double scale : {1e-200, 1., 1e200}) {
        klu::SparseCSC< int > a{3, {0, 3, 6, 9}, {0, 1, 2, 0, 1, 2, 0, 1, 2}, {}};
        for (int j = 0; j < 3; ++j)
            for (int i = 0; i < 3; ++i)
                a.Ax.push_back(scale * base[i][j]);
        klu::Solver solver;
        solver.setPivotTolerance(1.);
        solver.setRowScaling(0);
        auto f = solver.factorize(a, solver.analyze(a));
        if (f.Pnum == std::vector< int >({0, 1, 2}))
            std::exit(EXIT_FAILURE);
        std::vector< double > b(3, 0.), bt(3, 0.);
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) {
                b[i] += base[i][j] * expected[j];
                bt[i] += base[j][i] * expected[j];
            }
        for (int i = 0; i < 3; ++i) {
            b[i] *= scale;
            bt[i] *= scale;
        }
        auto x = solver.solve(f, b), xt = solver.tsolve(f, bt);
        for (int i = 0; i < 3; ++i)
            if (std::abs(x[i] - expected[i]) > 1e-12 || std::abs(xt[i] - expected[i]) > 1e-12)
                std::exit(EXIT_FAILURE);
        double L[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}, U[3][3] = {};
        for (int i = 0; i < 3; ++i) {
            for (int p = f.Lp[i]; p < f.Lp[i + 1]; ++p)
                L[i][f.Li[p]] = f.Lx[p];
            for (int p = f.Up[i]; p < f.Up[i + 1]; ++p)
                U[f.Ui[p]][i] = f.Ux[p] / scale;
        }
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) {
                double product = 0.;
                for (int k = 0; k < 3; ++k)
                    product += L[i][k] * U[k][j];
                if (std::abs(product - base[f.Pnum[i]][j]) > 1e-12)
                    std::exit(EXIT_FAILURE);
            }
    }
}

void checkInputValidation() {
    klu::SparseCSC< int > identity{2, {0, 1, 2}, {0, 1}, {1., 1.}};
    klu::Solver solver;
    const auto sym = solver.analyze(identity);
    for (int failure = 0; failure < 7; ++failure) {
        auto bad = identity;
        switch (failure) {
        case 0:
            bad.n = -1;
            break;
        case 1:
            bad.Ap = {0, 3, 2};
            break;
        case 2:
            bad.Ap = {1, 1, 2};
            break;
        case 3:
            bad.Ai[0] = 2;
            break;
        case 4:
            bad.Ax.pop_back();
            break;
        case 5:
            bad.Ax[0] = std::numeric_limits< double >::quiet_NaN();
            break;
        case 6:
            bad.Ap.clear();
            break;
        }
        for (bool numeric : {false, true}) {
            bool rejected = false;
            try {
                if (numeric)
                    (void)solver.factorize(bad, sym);
                else
                    (void)solver.analyze(bad);
            } catch (const std::invalid_argument&) {
                rejected = true;
            }
            if (!rejected)
                std::exit(EXIT_FAILURE);
        }
    }
    auto f = solver.factorize(identity, sym);
    bool rejected = false;
    try {
        (void)solver.solve(f, {1., std::numeric_limits< double >::infinity()});
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    if (!rejected)
        std::exit(EXIT_FAILURE);
    auto wrong = sym;
    wrong.n = 3;
    rejected = false;
    try {
        (void)solver.factorize(identity, wrong);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    if (!rejected)
        std::exit(EXIT_FAILURE);
    klu::SparseCSC< int > empty;
    auto zero = solver.factorize(empty, solver.analyze(empty));
    if (!solver.solve(zero, {}).empty())
        std::exit(EXIT_FAILURE);
}

void checkRowScaling() {
    const double base[3][3] = {{0, 2, 1}, {1, 0, 3}, {4, 5, 6}};
    const double scales[] = {1e-200, 1., 1e200}, expected[] = {1., -2., .5};
    for (int mode : {1, 2}) {
        klu::SparseCSC< int > a{3, {0, 3, 6, 9}, {0, 1, 2, 0, 1, 2, 0, 1, 2}, {}};
        std::vector< double > b(3, 0.), bt(3, 0.);
        for (int j = 0; j < 3; ++j)
            for (int i = 0; i < 3; ++i) {
                a.Ax.push_back(scales[i] * base[i][j]);
                b[i] += base[i][j] * expected[j];
                bt[j] += base[i][j] * expected[i];
            }
        for (int i = 0; i < 3; ++i)
            b[i] *= scales[i];
        klu::Solver solver;
        solver.setRowScaling(mode);
        auto f = solver.factorize(a, solver.analyze(a));
        auto x = solver.solve(f, b), xt = solver.tsolve(f, bt);
        for (int i = 0; i < 3; ++i)
            if (std::abs(x[i] - expected[i]) > 1e-12 ||
                std::abs(xt[i] * scales[i] - expected[i]) > 1e-12)
                std::exit(EXIT_FAILURE);
        double L[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}, U[3][3] = {};
        for (int i = 0; i < 3; ++i) {
            for (int p = f.Lp[i]; p < f.Lp[i + 1]; ++p)
                L[i][f.Li[p]] = f.Lx[p];
            for (int p = f.Up[i]; p < f.Up[i + 1]; ++p)
                U[f.Ui[p]][i] = f.Ux[p];
        }
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) {
                double product = 0.;
                for (int k = 0; k < 3; ++k)
                    product += L[i][k] * U[k][j];
                const int original = f.Pnum[i];
                const double normalized =
                    base[original][j] / (f.row_scale[original] / scales[original]);
                if (std::abs(product - normalized) > 1e-12)
                    std::exit(EXIT_FAILURE);
            }
    }
}

// Place each adaptive supernode width across the 64-bit pending-word boundary.
// Swap two rows to force numerical pivoting. In the last column the second
// U entry cancels exactly, while the third is already queued in the next word.
void checkSupernodeUpdate(int width, int tail) {
    constexpr int first = 62;
    const int n = first + width + tail;
    for (bool broken_pattern : {false, true}) {
        klu::SparseCSC<int> a{n, {0}, {}, {}};
        std::vector<double> expected(n), b(n), bt(n);
        for (int i = 0; i < n; ++i) expected[i] = 1. + i / 32.;
        for (int j = 0; j < n; ++j) {
            for (int i = 0; i < n; ++i) {
                const int row = i == first ? first + 2 : (i == first + 2 ? first : i);
                double v = i == j ? 1. : 0.;
                if (j >= first && j < first + width && i > j)
                    v = broken_pattern && j == first + 1 && i == n - 2 ? 0. : 0.125;
                if (j == n - 1 && i >= first && i < first + width)
                    v = i == first ? 1. : (i == first + 1 ? 0.125 : -0.25);
                // Reach a packed column without reaching its panel head.
                if (j == n - 2 && i == first + 2) v = 0.25;
                if (v == 0.) continue;
                a.Ai.push_back(row);
                a.Ax.push_back(v);
                b[row] += v * expected[j];
                bt[j] += v * expected[row];
            }
            a.Ap.push_back(static_cast<int>(a.Ai.size()));
        }
        klu::Solver solver;
        solver.setRowScaling(0);
        solver.setPivotTolerance(1.);
        auto sym = solver.analyze(a);
        for (int j = 0; j < n; ++j) sym.Q[j] = j;
        const auto factors = solver.factorize(a, sym);
        const auto x = solver.solve(factors, b);
        const auto xt = solver.tsolve(factors, bt);
        for (int i = 0; i < n; ++i)
            if (!(std::abs(x[i] - expected[i]) < 1e-12 &&
                  std::abs(xt[i] - expected[i]) < 1e-12))
                std::exit(EXIT_FAILURE);
    }
}

void checkSparsePivoting() {
    constexpr int n = 24;
    klu::SparseCSC< int > a;
    a.n = n;
    a.Ap = {0};
    std::vector< double > unit(n * n, 0.), expected(n), scales(n), b(n, 0.), bt(n, 0.);
    for (int i = 0; i < n; ++i) {
        expected[i] = .1 * i - 1.;
        scales[i] = std::pow(10., -100. + 200. * i / (n - 1));
    }
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < n; ++i) {
            double value = i == (j + 1) % n ? 2. : ((17 * i + 13 * j) % 23 == 0 ? .05 : 0.);
            unit[i * n + j] = value;
            if (value != 0.) {
                a.Ai.push_back(i);
                a.Ax.push_back(scales[i] * value);
            }
            b[i] += value * expected[j];
            bt[j] += value * expected[i];
        }
        a.Ap.push_back(static_cast< int >(a.Ai.size()));
    }
    for (int i = 0; i < n; ++i)
        b[i] *= scales[i];
    klu::Solver solver;
    auto f = solver.factorize(a, solver.analyze(a));
    auto x = solver.solve(f, b), xt = solver.tsolve(f, bt);
    std::vector< double > L(n * n, 0.), U(n * n, 0.);
    for (int i = 0; i < n; ++i) {
        if (std::abs(x[i] - expected[i]) > 1e-10 ||
            std::abs(xt[i] * scales[i] - expected[i]) > 1e-10)
            std::exit(EXIT_FAILURE);
        L[i * n + i] = 1.;
        for (int p = f.Lp[i]; p < f.Lp[i + 1]; ++p)
            L[i * n + f.Li[p]] = f.Lx[p];
        for (int p = f.Up[i]; p < f.Up[i + 1]; ++p)
            U[f.Ui[p] * n + i] = f.Ux[p];
    }
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) {
            double product = 0.;
            for (int k = 0; k < n; ++k)
                product += L[i * n + k] * U[k * n + j];
            int original = f.Pnum[i];
            double target =
                unit[original * n + f.Qnum[j]] / (f.row_scale[original] / scales[original]);
            if (std::abs(product - target) > 1e-10)
                std::exit(EXIT_FAILURE);
        }
}

void checkBlockTriangularAnalysis() {
    constexpr int n = 6;
    const double base[n][n] = {{4, 1, .2, 0, 0, 0},  {2, 3, 0, 0, 0, 0},  {0, 0, 4, .2, 0, 0},
                               {0, 0, 0, 3, .3, .1}, {0, 0, .1, 0, 2, 0}, {0, 0, 0, 0, 0, 2}};
    const int scramble[] = {4, 1, 5, 0, 3, 2};
    klu::SparseCSC< int > a;
    a.n = n;
    a.Ap = {0};
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < n; ++i)
            if (base[scramble[i]][scramble[j]] != 0.) {
                a.Ai.push_back(i);
                a.Ax.push_back(base[scramble[i]][scramble[j]]);
            }
        a.Ap.push_back(static_cast< int >(a.Ai.size()));
    }
    klu::Solver solver;
    auto sym = solver.analyze(a);
    if (sym.nblocks != 3 || sym.R != std::vector< int >({0, 2, 5, 6}))
        std::exit(EXIT_FAILURE);
    std::vector< int > block(n);
    for (int k = 0; k < sym.nblocks; ++k)
        for (int p = sym.R[k]; p < sym.R[k + 1]; ++p)
            block[sym.Q[p]] = k;
    for (int j = 0; j < n; ++j)
        for (int p = a.Ap[j]; p < a.Ap[j + 1]; ++p)
            if (block[a.Ai[p]] > block[j])
                std::exit(EXIT_FAILURE);
    // A long directed chain must not consume one C++ stack frame per node.
    klu::SparseCSC< int > chain;
    chain.n = 10000;
    chain.Ap = {0};
    for (int j = 0; j < chain.n; ++j) {
        if (j > 0) {
            chain.Ai.push_back(j - 1);
            chain.Ax.push_back(.5);
        }
        chain.Ai.push_back(j);
        chain.Ax.push_back(2.);
        chain.Ap.push_back(static_cast< int >(chain.Ai.size()));
    }
    auto chain_sym = solver.analyze(chain);
    if (chain_sym.nblocks != chain.n || chain_sym.R.size() != static_cast< size_t >(chain.n + 1))
        std::exit(EXIT_FAILURE);
    auto f = solver.factorize(chain, chain_sym);
    std::vector< double > rhs(chain.n, 2.5);
    rhs.back() = 2.;
    auto x = solver.solve(f, rhs);
    for (double value : x)
        if (std::abs(value - 1.) > 1e-12)
            std::exit(EXIT_FAILURE);
}

int main() {
    checkBlockTriangularAnalysis();
    checkSparsePivoting();
    checkSupernodeUpdate(4, 20);
    checkSupernodeUpdate(8, 53);
    checkSupernodeUpdate(16, 135);
    checkRowScaling();
    checkInputValidation();
    checkPivotedSystems();
    klu::SparseCSC< int > a{3,
                            {0, 3, 6, 9},
                            {0, 1, 2, 0, 1, 2, 0, 1, 2},
                            {4, 2, 1, 1, 5, 3, 2, -1, 6}};
    klu::Solver solver;
    auto factors = solver.factorize(a, solver.analyze(a));
    const std::vector< double > expected = {1., -2., .5};
    const auto forward = solver.solveRefined(a, factors, {3., -8.5, -2.});
    const auto transpose = solver.solveRefined(a, factors, {.5, -7.5, 7.}, 2, true);
    for (int i = 0; i < 3; ++i)
        if (std::abs(forward[i] - expected[i]) > 1e-13 ||
            std::abs(transpose[i] - expected[i]) > 1e-13)
            return EXIT_FAILURE;
    for (auto rhs : {std::vector< double >{1.},
                     std::vector< double >{1., 2., std::numeric_limits< double >::infinity()}}) {
        bool rejected = false;
        try {
            (void)solver.tsolve(factors, rhs);
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        if (!rejected)
            return EXIT_FAILURE;
    }
    klu::SparseCSC< int > empty{0, {0}, {}, {}};
    auto zero = solver.factorize(empty, solver.analyze(empty));
    if (!solver.tsolve(zero, {}).empty())
        return EXIT_FAILURE;
}
