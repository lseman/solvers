// Build with linear_system/klu/klu_impl.cpp; measure repeated solves only.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include "linear_system/klu/klu.h"

int main() {
    constexpr int repeats = 20;
    for (int n : {100, 200, 400}) {
        klu::SparseCSC< int > a;
        a.n = n;
        a.Ap = {0};
        std::vector< double > expected(n), rhs(n, 0.);
        for (int i = 0; i < n; ++i)
            expected[i] = .25 + .001 * i;
        for (int j = 0; j < n; ++j) {
            for (int i = 0; i < n; ++i) {
                const double value =
                    i == j ? n + 1. : ((17 * i + 13 * j) % 7 == 0 ? .1 + .01 * ((i + j) % 5) : 0.);
                if (value == 0.)
                    continue;
                a.Ai.push_back(i);
                a.Ax.push_back(value);
                rhs[i] += value * expected[j];
            }
            a.Ap.push_back(static_cast< int >(a.Ai.size()));
        }
        klu::Solver solver;
        auto factors = solver.factorize(a, solver.analyze(a));
        std::vector< double > samples;
        double worst_error = 0.;
        for (int sample = 0; sample < 3; ++sample) {
            const auto start = std::chrono::steady_clock::now();
            std::vector< double > x;
            for (int i = 0; i < repeats; ++i)
                x = solver.solve(factors, rhs);
            const double seconds =
                std::chrono::duration< double >(std::chrono::steady_clock::now() - start).count() /
                repeats;
            samples.push_back(seconds);
            for (int i = 0; i < n; ++i)
                worst_error = std::max(worst_error, std::abs(x[i] - expected[i]));
        }
        if (!std::isfinite(worst_error) || worst_error > 1e-10)
            return 1;
        std::sort(samples.begin(), samples.end());
        std::cout << "{\"n\":" << n << ",\"median_solve_sec\":" << samples[1]
                  << ",\"max_solution_error\":" << worst_error << "}\n";
    }
}
