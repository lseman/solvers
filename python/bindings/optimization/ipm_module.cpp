// Standalone IPM solver Python bindings (solvers submodule).
// Exposes IPMSolver, IPMSolution, and convenience wrappers
// Can be built independently for use in other projects

#include <nanobind/eigen/dense.h>
#include <nanobind/eigen/sparse.h>
#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <cctype>
#include <Eigen/Dense>
#include <Eigen/Sparse>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "ipm/ip_solver.h"
#include "ipm/sparse_solver.h"

namespace nb = nanobind;

namespace {

struct IPMSolution {
    std::vector< double > primals;
    std::vector< double > duals;
    double objective = std::numeric_limits< double >::quiet_NaN();
    std::string status;
    int iterations = 0;
    std::vector<double> x_cert, y_cert;
    uint64_t linear_fallbacks = 0, linear_fallback_solves = 0;
    double max_linear_error = 0.;
};

Eigen::VectorXd default_sense(int rows) {
    return Eigen::VectorXd::Ones(rows);
}

Eigen::VectorXd numeric_sense(const Eigen::VectorXd& raw, int rows) {
    if (raw.size() != rows) {
        throw std::invalid_argument("ipm: sense length must match the number of rows in A");
    }
    return raw;
}

Eigen::VectorXd parse_sense(nb::object sense, int rows) {
    if (sense.is_none()) {
        return default_sense(rows);
    }
    if (nb::isinstance< nb::list >(sense) || nb::isinstance< nb::tuple >(sense)) {
        std::vector< std::string > tokens = nb::cast< std::vector< std::string > >(sense);
        if (static_cast< int >(tokens.size()) != rows) {
            throw std::invalid_argument("ipm: sense length must match the number of rows in A");
        }
        Eigen::VectorXd sense_vec = Eigen::VectorXd::Zero(rows);
        for (int i = 0; i < rows; ++i) {
            if (tokens[i] == "=" || tokens[i] == "==") {
                sense_vec(i) = 1.0;
            } else if (tokens[i] == ">=" || tokens[i] == ">") {
                sense_vec(i) = -1.0;
            } else if (tokens[i] != "<=" && tokens[i] != "<") {
                throw std::invalid_argument("ipm: unknown constraint sense");
            }
        }
        return sense_vec;
    }
    return numeric_sense(nb::cast< Eigen::VectorXd >(sense), rows);
}

IPMSolution solve_ipm(const Eigen::SparseMatrix< double >& A, const Eigen::VectorXd& b,
                      const Eigen::VectorXd& c, const Eigen::VectorXd& lb,
                      const Eigen::VectorXd& ub, nb::object sense, double tol) {
    if (A.cols() != c.size() || A.rows() != b.size() || c.size() != lb.size() ||
        c.size() != ub.size()) {
        throw std::invalid_argument(
            "ipm: dimension mismatch — A.cols != c.size or A.rows != b.size or c.size != "
            "lb.size or c.size != ub.size");
    }

    Eigen::VectorXd parsed_sense = parse_sense(std::move(sense), A.rows());

    ip_solver solver;
    solver.solve(A, b, c, lb, ub, parsed_sense, tol);

    return IPMSolution{solver.getPrimals(), solver.getDuals(), solver.getObjective(),
                       solver.getStatus(), solver.getIterations(), solver.getUnboundednessRay(),
                       solver.getPrimalInfeasibilityCertificate(),
                       solver.getLinearFallbacks(), solver.getLinearFallbackSolves(),
                       solver.getMaxLinearError()};
}

IPMSolution solve_ipm_dense(const Eigen::MatrixXd& A, const Eigen::VectorXd& b,
                            const Eigen::VectorXd& c, const Eigen::VectorXd& lb,
                            const Eigen::VectorXd& ub, nb::object sense, double tol) {
    return solve_ipm(A.sparseView(), b, c, lb, ub, std::move(sense), tol);
}

} // namespace

NB_MODULE(ipm_solver, m) {
    m.doc() = "simplinho IPM solver bindings (standalone, reusable across projects)";

    nb::enum_< SparseSolver::SolverType >(m, "SolverType")
        .value("LDLT", SparseSolver::SolverType::LDLT)
        .value("SUPERNOODAL", SparseSolver::SolverType::SUPERNOODAL)
        .value("FRONTAL", SparseSolver::SolverType::FRONTAL)
        .value("HIPO_LDLT", SparseSolver::SolverType::HIPO_LDLT)
        .value("NORMAL_EQ", SparseSolver::SolverType::NORMAL_EQ)
        .value("QD_LDLT", SparseSolver::SolverType::QD_LDLT)
        .value("AUTO", SparseSolver::SolverType::AUTO)
        .export_values();

    nb::class_< IPMSolution >(m, "IPMSolution")
        .def_prop_ro("x", [](const IPMSolution& self) { return self.primals; })
        .def_prop_ro("primals", [](const IPMSolution& self) { return self.primals; })
        .def_prop_ro("duals", [](const IPMSolution& self) { return self.duals; })
        .def_prop_ro("status", [](const IPMSolution& self) { return self.status; })
        .def_ro("linear_fallbacks", &IPMSolution::linear_fallbacks)
        .def_ro("linear_fallback_solves", &IPMSolution::linear_fallback_solves)
        .def_ro("max_linear_error", &IPMSolution::max_linear_error)
        .def_prop_ro("iterations", [](const IPMSolution& self) { return self.iterations; })
        .def_prop_ro("x_cert", [](const IPMSolution& self) { return self.x_cert; })
        .def_prop_ro("y_cert", [](const IPMSolution& self) { return self.y_cert; })
        .def_prop_ro("obj", [](const IPMSolution& self) { return self.objective; })
        .def_prop_ro("objective", [](const IPMSolution& self) { return self.objective; });

    nb::class_< ip_solver >(m, "ip_solver")
        .def(nb::init<>())
        .def_rw("max_iter", &ip_solver::max_iter)
        .def(
            "set_solver_type",
            [](ip_solver& self, SparseSolver::SolverType type) { self.ls.setSolverType(type); },
            nb::arg("type"),
            "Set the sparse linear solver type (LDLT/SUPERNOODAL/FRONTAL). Call before solve().")
        .def(
            "get_solver_type", [](const ip_solver& self) { return self.ls.activeSolverType(); },
            "Return the currently active solver type.")
        .def(
            "solve",
            [](ip_solver& self, const Eigen::MatrixXd& A, const Eigen::VectorXd& b,
               const Eigen::VectorXd& c, const Eigen::VectorXd& lb, const Eigen::VectorXd& ub,
               nb::object sense, double tol) {
                Eigen::SparseMatrix< double > sparse_A = A.sparseView();
                Eigen::VectorXd parsed_sense = parse_sense(std::move(sense), A.rows());
                self.solve(sparse_A, b, c, lb, ub, parsed_sense, tol);
                return IPMSolution{self.getPrimals(), self.getDuals(), self.getObjective(),
                                   self.getStatus(), self.getIterations(), self.getUnboundednessRay(),
                                   self.getPrimalInfeasibilityCertificate(),
                       self.getLinearFallbacks(), self.getLinearFallbackSolves(),
                       self.getMaxLinearError()};
            },
            nb::arg("A"), nb::arg("b"), nb::arg("c"), nb::arg("lb"), nb::arg("ub"),
            nb::arg("sense") = nb::none(), nb::arg("tol") = 1e-8,
            "Solve min c^T x subject to A x =/<=/>= b and lb <= x <= ub (dense).")
        .def(
            "solve",
            [](ip_solver& self, const Eigen::SparseMatrix< double >& A, const Eigen::VectorXd& b,
               const Eigen::VectorXd& c, const Eigen::VectorXd& lb, const Eigen::VectorXd& ub,
               nb::object sense, double tol) {
                Eigen::VectorXd parsed_sense = parse_sense(std::move(sense), A.rows());
                self.solve(A, b, c, lb, ub, parsed_sense, tol);
                return IPMSolution{self.getPrimals(), self.getDuals(), self.getObjective(),
                                   self.getStatus(), self.getIterations(), self.getUnboundednessRay(),
                                   self.getPrimalInfeasibilityCertificate(),
                       self.getLinearFallbacks(), self.getLinearFallbackSolves(),
                       self.getMaxLinearError()};
            },
            nb::arg("A"), nb::arg("b"), nb::arg("c"), nb::arg("lb"), nb::arg("ub"),
            nb::arg("sense") = nb::none(), nb::arg("tol") = 1e-8,
            "Solve min c^T x subject to A x =/<=/>= b and lb <= x <= ub (sparse).");

    m.def("solve_ipm", &solve_ipm_dense, nb::arg("A"), nb::arg("b"), nb::arg("c"), nb::arg("lb"),
          nb::arg("ub"), nb::arg("sense") = nb::none(), nb::arg("tol") = 1e-8,
          "Convenience wrapper for ip_solver.solve using a dense matrix.");
    m.def("solve_ipm", &solve_ipm, nb::arg("A"), nb::arg("b"), nb::arg("c"), nb::arg("lb"),
          nb::arg("ub"), nb::arg("sense") = nb::none(), nb::arg("tol") = 1e-8,
          "Convenience wrapper for ip_solver.solve using a sparse matrix.");
}
