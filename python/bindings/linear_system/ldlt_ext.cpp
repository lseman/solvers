// Python bindings for the simplicial LDLT solver.
#include "linear_system/eigen_interop/ldlt_eigen_interop.h"
#include "linear_system/eigen_interop/supernodal_eigen_interop.h"

#include <Eigen/Dense>
#include <Eigen/Sparse>
#include <nanobind/eigen/dense.h>
#include <nanobind/eigen/sparse.h>
#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>
#include <nanobind/stl/pair.h>

namespace nb = nanobind;

using namespace ldlt;

namespace {

using SpMat = Eigen::SparseMatrix<double>;

SpMat denseToSparse(const Eigen::Ref<const Eigen::MatrixXd> &matrix) {
  return matrix.sparseView(0.0, 0.0);
}

nb::dict diagnostics(const SimplicialLDLT<> &solver) {
  const auto &f = solver.factors();
  nb::dict out;
  out["info"] = static_cast<int>(f.info_val);
  out["factorized"] = f.factorized;
  out["size"] = solver.size();
  out["nonzeros_l"] = f.Li.size();
  out["perturbed_pivots"] = f.perturbed_pivots;
  out["min_abs_pivot"] = f.min_abs_pivot;
  return out;
}

class LDLTSolver {
public:
  LDLTSolver() = default;

  LDLTSolver(const SpMat &matrix) { computeSparse(matrix); }

  LDLTSolver(const Eigen::Ref<const Eigen::MatrixXd> &matrix) {
    computeDense(matrix);
  }

  LDLTSolver &computeSparse(const SpMat &matrix) {
    solver_.clearFactorization();
    if (matrix.rows() != matrix.cols())
      throw std::invalid_argument("ldlt: matrix must be square");
    for (int j = 0; j < matrix.outerSize(); ++j)
      for (SpMat::InnerIterator it(matrix, j); it; ++it)
        if (!std::isfinite(it.value()))
          throw std::invalid_argument("ldlt: matrix entries must be finite");
    SparseCSC<> csc = ldlt::fromEigenSparse<double, int>(matrix);
    solver_.compute(csc);
    return *this;
  }

  LDLTSolver &computeDense(const Eigen::Ref<const Eigen::MatrixXd> &matrix) {
    solver_.clearFactorization();
    if (!matrix.allFinite())
      throw std::invalid_argument("ldlt: matrix entries must be finite");
    return computeSparse(denseToSparse(matrix));
  }

  // Alias: compute() auto-detects dense and factorizes
  LDLTSolver &compute(const Eigen::Ref<const Eigen::MatrixXd> &matrix) {
    return computeDense(matrix);
  }

  Eigen::VectorXd solve(const Eigen::Ref<const Eigen::VectorXd> &rhs) const {
    return ldlt::solveEigen<double, int>(solver_, rhs);
  }

  nb::dict info() const { return diagnostics(solver_); }

  int rows() const { return static_cast<int>(solver_.size()); }

  void setRegularization(double eps) { solver_.setRegularization(eps); }

private:
  SimplicialLDLT<> solver_;
};

class SupernodalSolver {
public:
  SupernodalSolver &computeSparse(const SpMat &matrix) {
    solver_.clearFactorization();
    if (matrix.rows() != matrix.cols())
      throw std::invalid_argument("supernodal: matrix must be square");
    for (int j = 0; j < matrix.outerSize(); ++j)
      for (SpMat::InnerIterator it(matrix, j); it; ++it)
        if (!std::isfinite(it.value()))
          throw std::invalid_argument("supernodal: matrix entries must be finite");
    SpMat compressed = matrix;
    compressed.makeCompressed();
    solver_.compute(supernodal::eigen_to_csc(compressed));
    return *this;
  }

  SupernodalSolver &computeDense(const Eigen::Ref<const Eigen::MatrixXd> &matrix) {
    solver_.clearFactorization();
    if (!matrix.allFinite())
      throw std::invalid_argument("supernodal: matrix entries must be finite");
    return computeSparse(denseToSparse(matrix));
  }

  Eigen::VectorXd solve(const Eigen::Ref<const Eigen::VectorXd> &rhs) const {
    if (!rhs.allFinite()) throw std::invalid_argument("supernodal: rhs must be finite");
    return supernodal::solveEigen(solver_, rhs);
  }

  nb::dict info() const {
    const auto &f = solver_.factors();
    nb::dict out;
    out["info"] = static_cast<int>(f.info_val);
    out["factorized"] = f.factorized;
    out["size"] = solver_.size();
    out["nonzeros_l"] = f.Li.size();
    out["perturbed_pivots"] = f.perturbed_pivots;
    out["min_abs_pivot"] = f.min_abs_pivot;
    out["supernodes"] = solver_.supernodeRanges().size();
    out["frontal_enabled"] = solver_.supernodalFactorization();
    return out;
  }

  auto supernodeRanges() const { return solver_.supernodeRanges(); }
  void setFrontal(bool enabled) { solver_.setSupernodalFactorization(enabled); }
  void setRegularization(double eps) {
    if (!std::isfinite(eps) || eps < 0)
      throw std::invalid_argument("supernodal: regularization must be finite and nonnegative");
    solver_.setRegularization(eps);
  }

private:
  supernodal::SupernodalLDLT<double, int> solver_;
};

nb::dict solveSparse(const SpMat &matrix,
                     const Eigen::Ref<const Eigen::VectorXd> &rhs) {
  LDLTSolver solver(matrix);
  Eigen::VectorXd x = solver.solve(rhs);

  nb::dict out = solver.info();
  out["x"] = x;
  return out;
}

nb::dict solveDense(const Eigen::Ref<const Eigen::MatrixXd> &matrix,
                    const Eigen::Ref<const Eigen::VectorXd> &rhs) {
  LDLTSolver solver(matrix);
  Eigen::VectorXd x = solver.solve(rhs);

  nb::dict out = solver.info();
  out["x"] = x;
  return out;
}

} // namespace

nb::dict solve_generic(nb::object A_obj, const Eigen::Ref<const Eigen::VectorXd> &rhs) {
  // Try scipy.sparse: has .toarray() method
  try {
    auto toarray = A_obj.attr("toarray");
    Eigen::MatrixXd A_dense = nb::cast<Eigen::MatrixXd>(toarray());
    return solveDense(A_dense, rhs);
  } catch (...) {
    // Fall back: assume it's already castable (Eigen matrix)
    try {
      Eigen::MatrixXd A_dense = nb::cast<Eigen::MatrixXd>(A_obj);
      return solveDense(A_dense, rhs);
    } catch (...) {
      nb::dict err;
      err["x"] = nb::list();
      err["error"] = "Could not convert matrix to dense or sparse format";
      return err;
    }
  }
}

NB_MODULE(ldlt, m) {
  m.doc() = "Simplicial and supernodal sparse LDLT solvers";

  nb::class_<LDLTSolver>(m, "LDLTSolver")
      .def(nb::init<>())
      .def(nb::init<const SpMat &>(), nb::arg("A"))
      .def(nb::init<const Eigen::Ref<const Eigen::MatrixXd> &>(), nb::arg("A"))
      .def("compute_sparse", &LDLTSolver::computeSparse, nb::arg("A"),
           nb::rv_policy::reference_internal)
      .def("compute_dense", &LDLTSolver::computeDense, nb::arg("A"),
           nb::rv_policy::reference_internal)
      .def("compute", &LDLTSolver::compute, nb::arg("A"),
           nb::rv_policy::reference_internal)
      .def("solve", &LDLTSolver::solve, nb::arg("b"))
      .def("info", &LDLTSolver::info)
      .def_prop_ro("rows", &LDLTSolver::rows)
      .def("set_regularization", &LDLTSolver::setRegularization, nb::arg("eps"));

  nb::class_<SupernodalSolver>(m, "SupernodalLDLT")
      .def(nb::init<>())
      .def("compute_sparse", &SupernodalSolver::computeSparse, nb::arg("A"),
           nb::rv_policy::reference_internal)
      .def("compute_dense", &SupernodalSolver::computeDense, nb::arg("A"),
           nb::rv_policy::reference_internal)
      .def("solve", &SupernodalSolver::solve, nb::arg("b"))
      .def("info", &SupernodalSolver::info)
      .def("supernode_ranges", &SupernodalSolver::supernodeRanges)
      .def("set_regularization", &SupernodalSolver::setRegularization, nb::arg("eps"))
      .def("set_supernodal_factorization", &SupernodalSolver::setFrontal, nb::arg("enabled"));

  m.def("solve", &solveSparse, nb::arg("A"), nb::arg("b"),
        "Solve Ax=b from a sparse symmetric matrix.");
  m.def("solve", &solveDense, nb::arg("A"), nb::arg("b"),
        "Solve Ax=b from a dense symmetric matrix.");
  m.def("solve", &solve_generic, nb::arg("A"), nb::arg("b"),
        "Solve Ax=b (accepts dense, sparse Eigen, or scipy.sparse matrices).");
}
