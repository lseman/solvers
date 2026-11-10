#include "pdlp/pdlp.h"
#ifdef TEST_PDLP_CUDA
#include "pdlp/pdlp_cuda.h"
#endif

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>

using namespace solvers::pdlp;

void require(bool condition, const char* message) {
    if (!condition) {
        std::cerr << message << '\n';
        std::exit(EXIT_FAILURE);
    }
}

using SolveFunction = Result (*)(const Vec&, const SpMatCsc&, const Vec&, const SpMatCsc&,
                                  const Vec&, const Vec&, const Vec&, const Settings&);

void run_tests(SolveFunction solve) {
    const double inf = std::numeric_limits<double>::infinity();
    SpMatCsc empty(0, 1);
    Vec c = Vec::Constant(1, -1.0);
    Vec lower = Vec::Zero(1);
    Vec upper = Vec::Constant(1, inf);
    const Vec rhs(0);

    // min -x, x >= 0: the infinite upper bound must yield an unbounded ray.
    auto unbounded = solve(c, empty, rhs, empty, rhs, lower, upper, Settings{});
    require(unbounded.status == "dual_infeasible", "Infinite upper bound lost: expected unbounded LP");
    require(unbounded.ray.size() == 1 && unbounded.ray(0) > 0.0 &&
                c.dot(unbounded.ray) < 0.0, "Invalid unboundedness certificate");

    c(0) = 1.0;
    lower(0) = -inf;
    upper(0) = 0.0;
    auto lower_unbounded = solve(c, empty, rhs, empty, rhs, lower, upper, Settings{});
    require(lower_unbounded.status == "dual_infeasible", "Infinite lower bound lost: expected unbounded LP");
    require(lower_unbounded.ray.size() == 1 && lower_unbounded.ray(0) < 0.0 &&
                c.dot(lower_unbounded.ray) < 0.0, "Invalid negative unboundedness ray");

    // min x subject to x >= 1, with a free variable: objective is exactly 1.
    // Both infinite bounds contribute zero to the dual objective, not inf * 0.
    SpMatCsc G(1, 1);
    G.insert(0, 0) = 1.0;
    Vec h = Vec::Ones(1);
    upper(0) = inf;
    Settings settings;
    settings.eps_tol = 1e-7;
    auto bounded = solve(c, G, h, empty, rhs, lower, upper, settings);
    require(bounded.status == "optimal", "Free-variable constrained LP failed to converge");
    require(std::isfinite(bounded.dual_obj) && std::isfinite(bounded.primal_obj),
            "Infinite bounds contaminated objectives");
    require(std::abs(bounded.x(0) - 1.0) < 1e-6 &&
                std::abs(bounded.primal_obj - 1.0) < 1e-6 &&
                std::abs(bounded.dual_obj - 1.0) < 1e-6,
            "Incorrect primal or dual solution for analytic LP");
    // min -x with a redundant row x >= 0 and a finite upper bound.
    // A nonzero feasible iterate is not a recession direction of [0, 2].
    c(0) = -1.0;
    h(0) = 0.0;
    lower(0) = 0.0;
    upper(0) = 2.0;
    auto boxed = solve(c, G, h, empty, rhs, lower, upper, settings);
    require(boxed.status == "optimal", "Bounded LP falsely declared dual infeasible");
    require(std::abs(boxed.x(0) - 2.0) < 1e-6 &&
                std::abs(boxed.primal_obj + 2.0) < 1e-6,
            "Incorrect boxed LP optimum");

    // Objective rescaling must not weaken the normalized ray residual test.
    c(0) = -1e12;
    auto scaled_boxed = solve(c, G, h, empty, rhs, lower, upper, settings);
    require(scaled_boxed.status == "optimal", "Large objective caused false unboundedness");
    require(std::abs(scaled_boxed.x(0) - 2.0) < 1e-6,
            "Incorrect scaled boxed LP optimum");

    // A feasible equality with a large RHS is not an infeasibility certificate.
    c(0) = 1.0;
    Vec large_rhs = Vec::Constant(1, 1e10);
    lower(0) = -inf;
    upper(0) = inf;
    auto large_equality = solve(c, empty, rhs, G, large_rhs, lower, upper, settings);
    require(large_equality.status == "optimal", "Large RHS caused false infeasibility");
    require(std::abs(large_equality.x(0) / large_rhs(0) - 1.0) < 1e-6,
            "Incorrect scaled equality solution");

    // Mirror the case to exercise the finite lower bound condition.
    G.coeffRef(0, 0) = -1.0;
    c(0) = 1.0;
    lower(0) = -2.0;
    upper(0) = inf;
    auto lower_boxed = solve(c, G, h, empty, rhs, lower, upper, settings);
    require(lower_boxed.status == "optimal", "Finite lower bound omitted from ray check");
    require(std::abs(lower_boxed.x(0) + 2.0) < 1e-6,
            "Incorrect lower bounded LP optimum");

    // Genuine recession direction remains detectable with a redundant row.
    G.coeffRef(0, 0) = 1.0;
    c(0) = -1.0;
    lower(0) = 0.0;
    auto row_unbounded = solve(c, G, h, empty, rhs, lower, upper, settings);
    require(row_unbounded.status == "dual_infeasible" && row_unbounded.ray(0) > 0.0,
            "Valid recession direction rejected");
    // Infeasibility can be caused by a row and a variable bound, without
    // any nonzero row multiplier satisfying K^T y = 0.
    c(0) = 0.0;
    G.coeffRef(0, 0) = 1.0;
    h(0) = 3.0;
    lower(0) = -inf;
    upper(0) = 2.0;
    auto upper_conflict = solve(c, G, h, empty, rhs, lower, upper, settings);
    require(upper_conflict.status == "primal_infeasible", "Row/upper-bound infeasibility missed");
    require(upper_conflict.ray.size() == 1 && upper_conflict.ray(0) > 0.0 &&
                h.dot(upper_conflict.ray) - upper(0) * upper_conflict.ray(0) > 0.0,
            "Invalid upper-bound Farkas certificate");

    G.coeffRef(0, 0) = -1.0;
    lower(0) = -2.0;
    upper(0) = inf;
    auto lower_conflict = solve(c, G, h, empty, rhs, lower, upper, settings);
    require(lower_conflict.status == "primal_infeasible", "Row/lower-bound infeasibility missed");
    require(lower_conflict.ray.size() == 1 && lower_conflict.ray(0) > 0.0 &&
                h.dot(lower_conflict.ray) + lower(0) * lower_conflict.ray(0) > 0.0,
            "Invalid lower-bound Farkas certificate");

    // The same row with a compatible finite bound must remain feasible.
    lower(0) = -4.0;
    auto compatible = solve(c, G, h, empty, rhs, lower, upper, settings);
    require(compatible.status == "optimal" && compatible.x(0) <= -3.0 + 1e-6 &&
                compatible.x(0) >= -4.0 - 1e-6,
            "Compatible row/bound combination falsely declared infeasible");

    // Fixed variables also contribute their support to equality certificates.
    lower(0) = 2.0;
    upper(0) = 2.0;
    G.coeffRef(0, 0) = 1.0;
    auto fixed_conflict = solve(c, empty, rhs, G, h, lower, upper, settings);
    require(fixed_conflict.status == "primal_infeasible" && fixed_conflict.ray.size() == 1,
            "Fixed-variable/equality infeasibility missed");
    require(h.dot(fixed_conflict.ray) - 2.0 * fixed_conflict.ray(0) > 0.0,
            "Invalid fixed-variable Farkas certificate");

    // Contradictory equalities: x = 0 and x = scale. Check the returned
    // certificate independently rather than relying on the reported status.
    SpMatCsc contradictory(2, 1);
    contradictory.insert(0, 0) = 1.0;
    contradictory.insert(1, 0) = 1.0;
    c(0) = 0.0;
    lower(0) = -inf;
    upper(0) = inf;
    for (double scale : {1e-6, 1.0, 1e6}) {
        Vec inconsistent_rhs(2);
        inconsistent_rhs << 0.0, scale;
        auto infeasible = solve(c, empty, rhs, contradictory, inconsistent_rhs,
                                lower, upper, settings);
        require(infeasible.status == "primal_infeasible", "Genuine infeasibility was missed");
        require(infeasible.ray.size() == 2, "Missing Farkas certificate");
        const double residual = (contradictory.transpose() * infeasible.ray).lpNorm<Eigen::Infinity>();
        const double improvement = inconsistent_rhs.dot(infeasible.ray);
        require(improvement > 0.0 && residual < settings.eps_primal_infeasible &&
                    residual / improvement < settings.eps_primal_infeasible,
                "Invalid Farkas certificate for contradictory equalities");
    }
    std::cout << "PDLP numerical regressions passed\n";
}

int main() {
    // At a genuine lower bound, a negative reduced cost cannot be canceled.
    // A narrow interval must not be treated as a singleton just because its
    // width is below the termination tolerance.
    Vec at_lower = Vec::Zero(1), gradient = Vec::Constant(1, -1.0);
    Vec lower = Vec::Zero(1), upper = Vec::Constant(1, 1e-10);
    require(detail::lambda_for_box(at_lower, gradient, lower, upper, 1e-8)(0) == 0.0,
            "Narrow nonfixed interval incorrectly treated as fixed");
    upper(0) = 0.0;
    require(detail::lambda_for_box(at_lower, gradient, lower, upper, 1e-8)(0) == -1.0,
            "Fixed variable lost negative bound multiplier");
    // Validation belongs to the native API as well as Python bindings.
    SpMatCsc empty(0, 1);
    Vec rhs(0), cost = Vec::Ones(1), invalid_lower = Vec::Constant(1, 2.0);
    Vec valid_upper = Vec::Ones(1);
    bool rejected = false;
    try {
        solvers::pdlp::solve(cost, empty, rhs, empty, rhs, invalid_lower, valid_upper);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    require(rejected, "Native API accepted reversed bounds");
    cost(0) = std::numeric_limits<double>::quiet_NaN();
    rejected = false;
    try {
        solvers::pdlp::solve(cost, empty, rhs, empty, rhs, Vec::Zero(1), valid_upper);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    require(rejected, "Native API accepted nonfinite objective");
    run_tests(solvers::pdlp::solve);
#ifdef TEST_PDLP_CUDA
    if (!cuda_available()) {
        std::cerr << "CUDA device unavailable\n";
        return 77;
    }
    run_tests(solve_cuda);
#endif
}
