"""Public QP regression and independent original-data benchmark checks."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("highspy")
pytest.importorskip("piqp")
pytest.importorskip("osqp")
spec = importlib.util.spec_from_file_location(
    "qp_mps_benchmark", Path(__file__).resolve().parents[3] / "examples/benchmark_qp_mps.py")
benchmark = importlib.util.module_from_spec(spec)
spec.loader.exec_module(benchmark)


@pytest.fixture(params=[False, True])
def quadratic_mps(tmp_path, request):
    maximize = request.param
    sign = -1 if maximize else 1
    path = tmp_path / "ranged-quadratic.mps"
    path.write_text(f"""NAME QUADRATIC
OBJSENSE
 {'MAX' if maximize else 'MIN'}
ROWS
 N OBJ
 L BAND
 E FIX
COLUMNS
 X OBJ {-4*sign} BAND 1
 X FIX 1
 Y OBJ {-3*sign} BAND 1
RHS
 RHS1 BAND 3 FIX 1
 RHS1 OBJ -7
RANGES
 RNG1 BAND 2
BOUNDS
 LO BND X 0
 UP BND X 4
 LO BND Y 0
 UP BND Y 4
QSECTION OBJ
 X X {4*sign}
 X Y {sign}
 Y Y {2*sign}
ENDATA
""")
    return path


@pytest.mark.parametrize("backend", ["piqp", "osqp"])
def test_ranged_quadratic_conversion_and_maximization(quadratic_mps, backend):
    problem = benchmark.load_problem(quadratic_mps)
    sign = problem["sign"]
    np.testing.assert_array_equal(problem["P"].toarray(), sign*np.array([[4., 1.], [1., 2.]]))
    np.testing.assert_array_equal(problem["q"], sign*np.array([-4., -3.]))
    assert problem["offset"] == 7.
    problem["reference"].run()
    optimum = problem["reference"].getObjectiveValue()
    assert optimum == pytest.approx(7. - 3.*sign, abs=1e-10)
    result = dict(x=np.ones(2))
    # Only the equality for x=1 carries a multiplier.
    if backend == "piqp":
        result.update(y=np.zeros(problem["A"].shape[0]), z=np.zeros(problem["G"].shape[0]))
        result["y"][0] = -1.
    else:
        result["y"] = np.zeros(problem["C"].shape[0])
        result["y"][1] = -1.
    errors = benchmark.check_solution(problem, result, backend, optimum)
    assert errors["finite"]
    assert max(v for key, v in errors.items() if key.endswith("error")) < 1e-10
    # A row infeasibility must not be hidden by the benchmark conversion.
    result["x"][0] += .1
    assert benchmark.check_solution(problem, result, backend, optimum)["primal_error"] > .01


@pytest.mark.parametrize("backend", ["piqp", "osqp"])
def test_atwood0_original_data_accuracy(backend):
    problem = benchmark.load_problem(Path(__file__).parent / "data/atwood0.mps")
    reference = problem["reference"]
    reference.run()
    assert reference.getModelStatus() == benchmark.highspy.HighsModelStatus.kOptimal
    module = benchmark.importlib.import_module(backend)
    settings = module.PIQPSettings() if backend == "piqp" else module.Settings()
    settings.eps_abs = settings.eps_rel = 1e-8
    if backend == "piqp":
        settings.max_iter = 300
        result = module.solve(problem["P"], problem["q"], A=problem["A"], b=problem["b"],
                              G=problem["G"], h=problem["h"], settings=settings)
    else:
        settings.max_iter = 1000
        result = module.solve(problem["P"], problem["q"], problem["C"], problem["lower"],
                              problem["upper"], settings=settings)
        assert result["iters"] < settings.max_iter
        assert result["x_polish"] is not None
    assert result["status"] == "solved"
    errors = benchmark.check_solution(problem, result, backend, reference.getObjectiveValue())
    assert errors["finite"]
    assert max(v for key, v in errors.items() if key.endswith("error")) <= 1e-7


def test_qp_benchmark_serializes_failed_numerics():
    value = benchmark.json_safe(dict(objective=float("inf"), residuals=dict(dual=float("nan"))))
    assert json.loads(json.dumps(value, allow_nan=False)) == dict(objective=None, residuals=dict(dual=None))


@pytest.mark.parametrize("layout", ["csc", "dense"])
@pytest.mark.parametrize("model", ["afiro", "adlittle"])
def test_osqp_degenerate_polish_original_data_accuracy(layout, model):
    import osqp
    problem = benchmark.load_problem(Path(__file__).parent / "data" / f"{model}.mps")
    reference = problem["reference"]
    reference.run()
    assert reference.getModelStatus() == benchmark.highspy.HighsModelStatus.kOptimal
    settings = osqp.Settings()
    settings.eps_abs = settings.eps_rel = 1e-8
    settings.max_iter = 4000 if model == "adlittle" else 500
    P, C = problem["P"], problem["C"]
    if layout == "dense":
        P, C = P.toarray(), C.toarray()
    result = osqp.solve(P, problem["q"], C, problem["lower"], problem["upper"], settings=settings)
    assert result["status"] == "solved"
    assert result["iters"] < settings.max_iter
    assert result["x_polish"] is not None
    errors = benchmark.check_solution(problem, result, "osqp", reference.getObjectiveValue())
    assert errors["finite"]
    assert max(v for key, v in errors.items() if key.endswith("error")) <= 1e-7


@pytest.mark.parametrize("name", ["afiro", "adlittle", "israel", "perold"])
def test_piqp_zero_hessian_public_lp_accuracy(name):
    import piqp
    problem = benchmark.load_problem(Path(__file__).parent / "data" / f"{name}.mps")
    assert problem["P"].nnz == 0
    reference = problem["reference"]
    reference.run()
    assert reference.getModelStatus() == benchmark.highspy.HighsModelStatus.kOptimal
    settings = piqp.PIQPSettings()
    settings.eps_abs = settings.eps_rel = 1e-8
    settings.max_iter = 300
    result = piqp.solve(problem["P"], problem["q"], A=problem["A"], b=problem["b"],
                        G=problem["G"], h=problem["h"], settings=settings)
    assert result["status"] == "solved"
    errors = benchmark.check_solution(problem, result, "piqp", reference.getObjectiveValue())
    assert errors["finite"]
    assert max(v for key, v in errors.items() if key.endswith("error")) <= 1e-7


def test_qp_benchmark_rejects_wrong_dual_layout(quadratic_mps):
    problem = benchmark.load_problem(quadratic_mps)
    result = dict(x=np.ones(2), y=np.ones(3), z=np.ones(2))
    assert benchmark.check_solution(problem, result, "piqp", 4.) == dict(finite=False)


def test_qp_benchmark_cli_and_provenance(quadratic_mps, tmp_path, monkeypatch):
    output = tmp_path / "report.json"
    source = "https://example.test/ranged-quadratic.mps"
    monkeypatch.setattr("sys.argv", ["benchmark_qp_mps", str(quadratic_mps), "--backends", "osqp",
                                   "--source-url", f"{quadratic_mps.name}={source}", "--output", str(output)])
    assert benchmark.main() == 0
    report = json.loads(output.read_text())
    assert report["passed"] == report["total"] == 1
    assert report["settings"]["osqp_max_iter"] == 4000
    assert report["models"][0]["source_url"] == source
    assert report["records"][0]["backend"] == "osqp"


def test_qp_benchmark_reports_nonfinite_output(quadratic_mps, tmp_path, monkeypatch):
    import osqp
    output = tmp_path / "failed.json"
    def fail(P, q, C, lower, upper, **kwargs):
        return dict(status="numerical_error", iters=0, x=np.full(P.shape[0], np.nan),
                    y=np.zeros(C.shape[0]), residuals=dict(pri_inf=np.inf, dua_inf=np.nan))
    monkeypatch.setattr(osqp, "solve", fail)
    monkeypatch.setattr("sys.argv", ["benchmark_qp_mps", str(quadratic_mps), "--backends", "osqp",
                                   "--output", str(output)])
    assert benchmark.main() == 1
    report = json.loads(output.read_text())
    assert report["passed"] == 0 and report["total"] == 1
    assert report["records"][0]["finite"] is False
    assert report["records"][0]["reported_residuals"] == dict(pri_inf=None, dua_inf=None)


@pytest.mark.parametrize("model", ["afiro", "adlittle", "israel"])
@pytest.mark.parametrize("layout", ["csc", "csr", "dense"])
def test_piqp_public_linear_programs(model, layout):
    import piqp
    problem = benchmark.load_problem(Path(__file__).parent / "data" / f"{model}.mps")
    reference = problem["reference"]
    reference.run()
    assert reference.getModelStatus() == benchmark.highspy.HighsModelStatus.kOptimal
    def convert(matrix):
        if layout == "csr": return matrix.tocsr()
        if layout == "dense": return matrix.toarray()
        return matrix
    settings = piqp.PIQPSettings()
    settings.eps_abs=settings.eps_rel=1e-8
    settings.max_iter=300
    result = piqp.solve(convert(problem["P"]), problem["q"], A=convert(problem["A"]), b=problem["b"],
                        G=convert(problem["G"]), h=problem["h"], settings=settings)
    assert result["status"] == "solved" and result["iterations"] < 300
    errors = benchmark.check_solution(problem, result, "piqp", reference.getObjectiveValue())
    assert errors["finite"]
    assert max(v for key, v in errors.items() if key.endswith("error")) <= 1e-7
    assert result["max_augmented_backward_error"] <= 1e-10


def test_osqp_rejected_early_polish_preserves_admm():
    import osqp
    problem = benchmark.load_problem(Path(__file__).parent / "data/adlittle.mps")
    settings = osqp.Settings()
    settings.eps_abs = settings.eps_rel = 1e-8
    settings.max_iter = 250
    results = []
    for enabled in (False, True):
        settings.polish = enabled
        result = osqp.solve(problem["P"], problem["q"], problem["C"],
                            problem["lower"], problem["upper"], settings=settings)
        assert result["status"] == "max_iter_reached"
        assert result["x_polish"] is None
        results.append(result)
    for key in ("x", "y", "z"):
        np.testing.assert_array_equal(results[0][key], results[1][key])
