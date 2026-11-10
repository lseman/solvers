"""Check model conversion and independent residual gates in the MPS benchmark."""
import importlib.util
import json
from pathlib import Path
import textwrap

import numpy as np
import pytest

pytest.importorskip("highspy")
pytest.importorskip("ipm_solver")
spec = importlib.util.spec_from_file_location(
    "ipm_mps_benchmark", Path(__file__).resolve().parents[2] / "examples/benchmark_ipm_mps.py")
benchmark = importlib.util.module_from_spec(spec)
spec.loader.exec_module(benchmark)


@pytest.fixture
def ranged_mps(tmp_path):
    path = tmp_path / "ranged.mps"
    path.write_text(textwrap.dedent('''\
        NAME RANGED
        OBJSENSE
          MAX
        ROWS
         N OBJ
         L BAND
         E FIX
        COLUMNS
            X OBJ 1 BAND 1
            X FIX 1
            Y OBJ 2 BAND 1
        RHS
            RHS1 BAND 3 FIX 1
            RHS1 OBJ -7
        RANGES
            RNG1 BAND 2
        BOUNDS
         LO BND1 X 0
         UP BND1 X 4
         LO BND1 Y 0
         UP BND1 Y 4
        ENDATA
    '''))
    return path


def test_mps_ranged_rows_maximization_and_offset(ranged_mps):
    problem = benchmark.load_problem(ranged_mps)
    assert problem["sign"] == -1. and problem["offset"] == 7.
    assert problem["senses"] == [">=", "<=", "="]
    np.testing.assert_array_equal(problem["rhs"], [1., 3., 1.])
    np.testing.assert_array_equal(problem["solve_matrix"].toarray(), [[1., 1.], [1., 1.], [1., 0.]])
    reference = problem["reference"]
    reference.run()
    assert reference.getObjectiveValue() == 12.
    solver = benchmark.ipm.ip_solver()
    result = solver.solve(problem["solve_matrix"], problem["rhs"],
                          problem["sign"] * problem["cost"], problem["lower"],
                          problem["upper"], problem["senses"], 1e-9)
    assert result.status == "solved"
    np.testing.assert_allclose(result.x, [1., 2.], atol=1e-7, rtol=0)
    assert -result.objective + problem["offset"] == pytest.approx(12., abs=1e-7)


def test_mps_integer_variables_rejected(ranged_mps):
    text = ranged_mps.read_text().replace(" LO BND1 X 0", " BV BND1 X").replace(" UP BND1 X 4\n", "")
    ranged_mps.write_text(text)
    with pytest.raises(ValueError, match="continuous linear"):
        benchmark.load_problem(ranged_mps)


def test_mps_benchmark_selects_requested_backend(ranged_mps, tmp_path, monkeypatch):
    report_path = tmp_path / "report.json"
    monkeypatch.setattr("sys.argv", ["benchmark_ipm_mps", str(ranged_mps), "--output",
                                   str(report_path), "--backends", "ldlt"])
    assert benchmark.main() == 0
    report = json.loads(report_path.read_text())
    assert report["backends"] == ["ldlt"]
    assert report["passed"] == report["total"] == 1
    assert report["records"][0]["backend"] == str(benchmark.ipm.SolverType.LDLT)


def test_mps_residual_gate_checks_each_finite_bound():
    absolute, relative = benchmark.bound_errors(np.array([2., -1., 3.]),
        np.array([-np.inf, 0., 2.]), np.array([1., np.inf, 2.]))
    assert absolute == 1. and relative == 1.
    assert benchmark.bound_errors(np.ones(2), np.full(2, -np.inf), np.full(2, np.inf)) == (0., 0.)


@pytest.mark.parametrize("status", ["infeasible", "unbounded"])
def test_mps_benchmark_checks_nonoptimal_certificates(tmp_path, monkeypatch, status):
    path, output = tmp_path / "proof.mps", tmp_path / "proof.json"
    if status == "infeasible":
        model = """NAME PROOF
ROWS
 N OBJ
 E A
 E B
COLUMNS
 X OBJ 0 A 1
 X B 3.141592653589793
RHS
 RHS1 A 0 B 1
BOUNDS
 FR BND X
ENDATA
"""
    else:
        model = """NAME PROOF
ROWS
 N OBJ
 E TIE
COLUMNS
 X OBJ -1 TIE 1
 Y TIE -1
RHS
 RHS1 TIE 0
ENDATA
"""
    path.write_text(model)
    monkeypatch.setattr("sys.argv", ["benchmark_ipm_mps", str(path), "--output", str(output),
                                   "--backends", "ldlt", "--max-iter", "100"])
    assert benchmark.main() == 0
    report = json.loads(output.read_text())
    assert report["passed"] == report["total"] == 1
    assert report["models"][0]["reference_status"].lower() == status
    assert report["models"][0]["reference_objective"] is None
    record = report["records"][0]
    assert record["certificate_verified"] is True
    assert record["objective"] is record["relative_objective_error"] is None
    problem = benchmark.load_problem(path)
    verify = (benchmark.verify_exact_box_certificate if status == "infeasible"
              else benchmark.verify_exact_recession_certificate)
    assert verify(problem, record["certificate"])
    assert not verify(problem, -np.array(record["certificate"]))
    assert not verify(problem, np.zeros_like(record["certificate"]))


def test_exact_certificate_checker_does_not_round_cancellation():
    from scipy.sparse import csc_matrix
    eps = 2.**-52
    problem = dict(solve_matrix=csc_matrix([[1.], [1. + eps]]),
                   rhs=np.array([1. - eps, 1.]), lower=np.array([-np.inf]),
                   upper=np.array([np.inf]), senses=["=", "="])
    ray = np.array([-(1. + eps), 1.])
    assert benchmark.verify_exact_box_certificate(problem, ray)
    problem["rhs"] = np.array([1., 1. + eps])
    assert not benchmark.verify_exact_box_certificate(problem, ray)
    problem["rhs"] = np.array([1. - eps, 1.])
    ray[0] = np.nextafter(ray[0], 0.)
    assert not benchmark.verify_exact_box_certificate(problem, ray)


def test_exact_certificate_checker_includes_bounds_and_row_signs():
    from scipy.sparse import csc_matrix
    problem = dict(solve_matrix=csc_matrix([[1., 1.]]), rhs=np.array([3.]),
                   lower=np.zeros(2), upper=np.ones(2), senses=[">="])
    assert benchmark.verify_exact_box_certificate(problem, [1.])
    assert not benchmark.verify_exact_box_certificate(problem, [-1.])
    assert not benchmark.verify_exact_box_certificate(problem, [np.nan])
    assert not benchmark.verify_exact_box_certificate(problem, [])
    problem["upper"][0] = np.inf
    assert not benchmark.verify_exact_box_certificate(problem, [1.])


@pytest.mark.parametrize("bad_value", [np.nan, np.inf, -np.inf])
def test_mps_nonfinite_activity_cannot_pass_gate(bad_value):
    errors = benchmark.bound_errors(np.array([bad_value]), np.zeros(1), np.ones(1))
    assert all(np.isinf(error) for error in errors)


@pytest.fixture(scope="module")
def israel_problem():
    problem = benchmark.load_problem(Path(__file__).parent / "data/israel.mps")
    reference = problem["reference"]
    reference.run()
    assert reference.getModelStatus() == benchmark.highspy.HighsModelStatus.kOptimal
    return problem, reference.getObjectiveValue()


@pytest.mark.parametrize("solver_type", [benchmark.ipm.SolverType.LDLT,
    benchmark.ipm.SolverType.SUPERNOODAL, benchmark.ipm.SolverType.FRONTAL,
    benchmark.ipm.SolverType.QD_LDLT])
def test_israel_stalled_regularization_and_gap_cancellation(israel_problem, solver_type):
    problem, optimum = israel_problem
    solver = benchmark.ipm.ip_solver()
    solver.set_solver_type(solver_type)
    solver.max_iter = 250
    result = solver.solve(problem["solve_matrix"], problem["rhs"], problem["cost"],
                          problem["lower"], problem["upper"], problem["senses"], 1e-9)
    assert result.status == "solved" and result.iterations < 250
    x = np.asarray(result.x)
    assert np.isfinite(x).all()
    _, row_error = benchmark.bound_errors(problem["matrix"] @ x,
                                         problem["row_lo"], problem["row_hi"])
    _, bound_error = benchmark.bound_errors(x, problem["lower"], problem["upper"])
    objective = float(np.sum(problem["cost"].astype(np.longdouble) * x.astype(np.longdouble))
                      + problem["offset"])
    assert row_error <= 1e-8 and bound_error <= 1e-8
    assert abs(objective - optimum) / (1. + abs(optimum)) <= 1e-8


@pytest.fixture(scope="module")
def etamacro_problem():
    problem = benchmark.load_problem(Path(__file__).parent / "data/etamacro.mps")
    reference = problem["reference"]
    reference.run()
    assert reference.getModelStatus() == benchmark.highspy.HighsModelStatus.kOptimal
    return problem, reference.getObjectiveValue()


@pytest.mark.parametrize("solver_type", [benchmark.ipm.SolverType.LDLT,
    benchmark.ipm.SolverType.SUPERNOODAL, benchmark.ipm.SolverType.FRONTAL,
    benchmark.ipm.SolverType.QD_LDLT])
@pytest.mark.parametrize("layout", ["csc", "csr", "dense"])
def test_etamacro_original_row_accuracy(etamacro_problem, solver_type, layout):
    problem, optimum = etamacro_problem
    matrix = problem["solve_matrix"]
    if layout == "csr": matrix = matrix.tocsr()
    if layout == "dense": matrix = matrix.toarray()
    solver = benchmark.ipm.ip_solver()
    solver.set_solver_type(solver_type)
    solver.max_iter = 125
    result = solver.solve(matrix, problem["rhs"], problem["cost"], problem["lower"],
                          problem["upper"], problem["senses"], 1e-9)
    assert result.status == "solved" and result.iterations < 125
    x = np.asarray(result.x)
    assert np.isfinite(x).all()
    _, row_error = benchmark.bound_errors(problem["matrix"] @ x,
                                         problem["row_lo"], problem["row_hi"])
    _, bound_error = benchmark.bound_errors(x, problem["lower"], problem["upper"])
    objective = float(np.sum(problem["cost"].astype(np.longdouble) * x.astype(np.longdouble))
                      + problem["offset"])
    assert row_error <= 1e-9 and bound_error <= 1e-9
    assert abs(objective - optimum) / (1. + abs(optimum)) <= 1e-7


@pytest.fixture(scope="module")
def shell_problem():
    problem = benchmark.load_problem(Path(__file__).parent / "data/shell.mps")
    reference = problem["reference"]
    reference.run()
    assert reference.getModelStatus() == benchmark.highspy.HighsModelStatus.kOptimal
    return problem, reference.getObjectiveValue()


@pytest.mark.parametrize("solver_type", [benchmark.ipm.SolverType.LDLT,
    benchmark.ipm.SolverType.SUPERNOODAL, benchmark.ipm.SolverType.FRONTAL])
@pytest.mark.parametrize("layout", ["csr", "dense"])
def test_shell_independent_residual_stagnation(shell_problem, solver_type, layout):
    problem, optimum = shell_problem
    matrix = problem["solve_matrix"]
    matrix = matrix.tocsr() if layout == "csr" else matrix.toarray()
    solver = benchmark.ipm.ip_solver()
    solver.set_solver_type(solver_type)
    solver.max_iter = 250
    result = solver.solve(matrix, problem["rhs"], problem["cost"], problem["lower"],
                          problem["upper"], problem["senses"], 1e-9)
    assert result.status == "solved" and result.iterations < 250
    x = np.asarray(result.x)
    assert np.isfinite(x).all()
    _, row_error = benchmark.bound_errors(problem["matrix"] @ x,
                                         problem["row_lo"], problem["row_hi"])
    _, bound_error = benchmark.bound_errors(x, problem["lower"], problem["upper"])
    objective = float(np.sum(problem["cost"].astype(np.longdouble) * x.astype(np.longdouble))
                      + problem["offset"])
    assert row_error <= 1e-8 and bound_error <= 1e-8
    assert abs(objective - optimum) / (1. + abs(optimum)) <= 1e-8


@pytest.fixture(scope="module")
def perold_problem():
    problem = benchmark.load_problem(Path(__file__).parent / "data/perold.mps")
    reference = problem["reference"]
    reference.run()
    assert reference.getModelStatus() == benchmark.highspy.HighsModelStatus.kOptimal
    return problem, reference.getObjectiveValue()


@pytest.mark.parametrize("solver_type", [benchmark.ipm.SolverType.LDLT,
    benchmark.ipm.SolverType.SUPERNOODAL, benchmark.ipm.SolverType.FRONTAL])
def test_perold_equilibrated_kkt_fallback(perold_problem, solver_type):
    problem, optimum = perold_problem
    solver = benchmark.ipm.ip_solver()
    solver.set_solver_type(solver_type)
    solver.max_iter = 250
    result = solver.solve(problem["solve_matrix"], problem["rhs"], problem["cost"],
                          problem["lower"], problem["upper"], problem["senses"], 1e-9)
    assert result.status == "solved" and result.iterations < 250
    assert result.linear_fallbacks >= 0
    assert result.linear_fallback_solves >= result.linear_fallbacks
    assert 0. <= result.max_linear_error <= 1e-10
    x = np.asarray(result.x)
    assert np.isfinite(x).all()
    _, row_error = benchmark.bound_errors(problem["matrix"] @ x,
                                         problem["row_lo"], problem["row_hi"])
    _, bound_error = benchmark.bound_errors(x, problem["lower"], problem["upper"])
    objective = float(np.sum(problem["cost"].astype(np.longdouble) * x.astype(np.longdouble))
                      + problem["offset"])
    assert row_error <= 1e-8 and bound_error <= 1e-8
    assert abs(objective - optimum) / (1. + abs(optimum)) <= 1e-8


@pytest.fixture(scope="module")
def refinery_problem():
    problem = benchmark.load_problem(Path(__file__).parent / "data/refinery.mps")
    reference = problem["reference"]
    reference.run()
    assert reference.getModelStatus() == benchmark.highspy.HighsModelStatus.kInfeasible
    return problem


@pytest.mark.parametrize("solver_type", [benchmark.ipm.SolverType.LDLT,
    benchmark.ipm.SolverType.SUPERNOODAL, benchmark.ipm.SolverType.FRONTAL,
    benchmark.ipm.SolverType.QD_LDLT])
def test_refinery_exact_original_data_certificate(refinery_problem, solver_type):
    problem = refinery_problem
    solver = benchmark.ipm.ip_solver()
    solver.set_solver_type(solver_type)
    solver.max_iter = 250
    result = solver.solve(problem["solve_matrix"], problem["rhs"], problem["cost"],
                          problem["lower"], problem["upper"], problem["senses"], 1e-9)
    assert result.status == "primal_infeasible" and result.iterations < 250
    assert benchmark.verify_exact_box_certificate(problem, result.y_cert)
    assert result.x_cert == []
