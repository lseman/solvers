// Python bindings for the KLU linear-system solver.
#include "linear_system/klu/klu.h"

#include <nanobind/eigen/dense.h>
#include <nanobind/eigen/sparse.h>
#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>
#include <optional>

namespace nb = nanobind;

namespace {

using DenseMatrix = Eigen::Matrix< double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor >;

// Convert dense matrix to CSC format (column-major)
klu::SparseCSC<int>
dense_to_csc(const Eigen::Ref< const DenseMatrix >& A) {
    if (A.rows() != A.cols()) {
        throw std::invalid_argument("A must be square");
    }

    const int n = static_cast< int >(A.rows());
    std::vector< int > Ap(static_cast< size_t >(n) + 1, 0);
    std::vector< int > Ai;
    std::vector< double > Ax;

    // Convert to CSC format (column-major)
    for (int j = 0; j < n; ++j) {
        Ap[static_cast< size_t >(j)] = static_cast< int >(Ai.size());
        for (int i = 0; i < n; ++i) {
            const double value = A(i, j);
            if (value != 0.0) {
                Ai.push_back(i);
                Ax.push_back(value);
            }
        }
    }
    Ap[static_cast< size_t >(n)] = static_cast< int >(Ai.size());

    return {n, std::move(Ap), std::move(Ai), std::move(Ax)};
}

nb::dict solve_csc(const klu::SparseCSC<int>& csc,
                   const Eigen::Ref<const Eigen::VectorXd>& b, bool transpose, int refine_steps) {
    if (b.size() != csc.n) throw std::invalid_argument("b dimension mismatch");
    if (refine_steps < 0) throw std::invalid_argument("KLU: refine_steps must be nonnegative");
    klu::Solver solver;
    auto sym = solver.analyze(csc);
    auto num = solver.factorize(csc, sym);

    std::vector< double > bv(b.data(), b.data() + b.size());
    auto x = solver.solveRefined(csc, num, bv, refine_steps, transpose);

    nb::dict out;
    // Copy into an owned vector: a Map over the local `x` would dangle once
    // this function returns.
    out["x"] = Eigen::VectorXd(
        Eigen::Map< const Eigen::VectorXd >(x.data(), static_cast< Eigen::Index >(x.size())));
    out["n"] = num.n;
    out["nblocks"] = num.nblocks;
    out["nnz_L"] = num.lnz;
    out["nnz_U"] = num.unz;
    out["factorized"] = true;
    return out;
}

nb::dict solve_dense(const Eigen::Ref<const DenseMatrix>& A,
                     const Eigen::Ref<const Eigen::VectorXd>& b, bool transpose, int refine_steps) {
    return solve_csc(dense_to_csc(A), b, transpose, refine_steps);
}

using SparseMatrix = Eigen::SparseMatrix<double>;
klu::SparseCSC<int> sparse_to_csc(const SparseMatrix& A) {
    if (A.rows() != A.cols()) throw std::invalid_argument("A must be square");
    klu::SparseCSC<int> csc;
    csc.n = static_cast<int>(A.rows());
    csc.Ap.reserve(csc.n + 1); csc.Ap.push_back(0);
    csc.Ai.reserve(A.nonZeros()); csc.Ax.reserve(A.nonZeros());
    for (int j = 0; j < A.outerSize(); ++j) {
        for (SparseMatrix::InnerIterator it(A, j); it; ++it) {
            csc.Ai.push_back(it.row()); csc.Ax.push_back(it.value());
        }
        csc.Ap.push_back(static_cast<int>(csc.Ai.size()));
    }
    return csc;
}

nb::dict solve_sparse(const SparseMatrix& A,
                      const Eigen::Ref<const Eigen::VectorXd>& b, bool transpose, int refine_steps) {
    return solve_csc(sparse_to_csc(A), b, transpose, refine_steps);
}

class PythonFactorization {
public:
    PythonFactorization(double tolerance, int scaling) {
        solver.setPivotTolerance(tolerance);
        solver.setRowScaling(scaling);
    }
    void invalidate() { numeric.reset(); }
    void compute(klu::SparseCSC<int> input) {
        invalidate();
        if(symbolic && input.n==matrix.n && input.Ap==matrix.Ap && input.Ai==matrix.Ai) {
            auto next=solver.factorize(input,*symbolic);
            matrix=std::move(input); numeric=std::move(next);
        } else {
            auto next_symbolic=solver.analyze(input);
            ++analyses;
            auto next_numeric=solver.factorize(input,next_symbolic);
            matrix=std::move(input);
            symbolic=std::move(next_symbolic); numeric=std::move(next_numeric);
        }
    }
    Eigen::VectorXd solve(const Eigen::Ref<const Eigen::VectorXd>& rhs,
                          bool transpose, int steps) const {
        if(!numeric) throw std::runtime_error("KLU: factorization not ready");
        std::vector<double> b(rhs.data(),rhs.data()+rhs.size());
        auto x=solver.solveRefined(matrix,*numeric,b,steps,transpose);
        Eigen::VectorXd result(x.size());
        std::copy(x.begin(),x.end(),result.data());
        return result;
    }
    nb::dict info() const {
        nb::dict out;
        out["factorized"]=numeric.has_value();
        out["n"]=numeric?numeric->n:0;
        out["nblocks"]=numeric?numeric->nblocks:0;
        out["nnz_L"]=numeric?numeric->lnz:0;
        out["nnz_U"]=numeric?numeric->unz:0;
        out["symbolic_analyses"]=analyses;
        return out;
    }
private:
    klu::Solver solver;
    klu::SparseCSC<int> matrix;
    std::optional<klu::SymbolicResult> symbolic;
    std::optional<klu::NumericResult> numeric;
    size_t analyses=0;
};

nb::dict solve_generic(nb::object A_obj, const Eigen::Ref< const Eigen::VectorXd >& rhs, bool transpose, int refine_steps) {
    // Dispatch by representation; solver failures must retain their cause.
    if (nb::hasattr(A_obj, "tocsc"))
        return solve_sparse(nb::cast<SparseMatrix>(A_obj.attr("tocsc")()), rhs, transpose, refine_steps);
    return solve_dense(nb::cast<DenseMatrix>(A_obj), rhs, transpose, refine_steps);
}

} // namespace

NB_MODULE(klu, m) {
    m.doc() = "KLU-style sparse LU solver from scratch (for circuit simulation matrices)";

    nb::class_< klu::Solver >(m, "Solver")
        .def(nb::init<>())
        .def("analyze", &klu::Solver::analyze, nb::arg("A"),
             nb::rv_policy::reference_internal)
        .def("factorize", &klu::Solver::factorize, nb::arg("A"), nb::arg("sym"),
             nb::rv_policy::reference_internal)
        .def("solve", &klu::Solver::solve, nb::arg("num"), nb::arg("b"))
        .def("tsolve", &klu::Solver::tsolve, nb::arg("num"), nb::arg("b"))
        .def("set_pivot_tolerance", &klu::Solver::setPivotTolerance, nb::arg("tol"))
        .def("set_row_scaling", &klu::Solver::setRowScaling, nb::arg("scale"));

    nb::class_<PythonFactorization>(m,"Factorization")
        .def(nb::init<double,int>(),nb::arg("pivot_tolerance")=.01,nb::arg("row_scaling")=2)
        .def("compute",[](PythonFactorization& self,const Eigen::Ref<const DenseMatrix>& A) {
            self.invalidate(); self.compute(dense_to_csc(A));
        },nb::arg("A"))
        .def("compute",[](PythonFactorization& self,const SparseMatrix& A) {
            self.invalidate(); self.compute(sparse_to_csc(A));
        },nb::arg("A"))
        .def("compute",[](PythonFactorization& self,nb::object A) {
            self.invalidate();
            if(nb::hasattr(A,"tocsc")) self.compute(sparse_to_csc(nb::cast<SparseMatrix>(A.attr("tocsc")())));
            else self.compute(dense_to_csc(nb::cast<DenseMatrix>(A)));
        },nb::arg("A"))
        .def("solve",&PythonFactorization::solve,nb::arg("b"),nb::arg("transpose")=false,
             nb::arg("refine_steps")=2)
        .def("info",&PythonFactorization::info);

    m.def("solve", &solve_dense, nb::arg("A"), nb::arg("b"), nb::arg("transpose") = false, nb::arg("refine_steps") = 2,
          "Solve Ax=b (or A.T x=b with transpose=True) from dense input.");
    m.def("solve", &solve_sparse, nb::arg("A"), nb::arg("b"), nb::arg("transpose") = false, nb::arg("refine_steps") = 2,
          "Solve Ax=b (or A.T x=b with transpose=True) from sparse CSC/CSR input.");
    m.def("solve", &solve_generic, nb::arg("A"), nb::arg("b"), nb::arg("transpose") = false, nb::arg("refine_steps") = 2,
          "Solve Ax=b or A.T x=b; accepts dense and scipy.sparse inputs.");
}
