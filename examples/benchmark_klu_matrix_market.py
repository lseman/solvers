"""Benchmark LU and symmetric LDLT on real Matrix Market inputs."""
import argparse
import hashlib
import importlib
import json
import platform
import statistics
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy
import scipy.io as io
import scipy.sparse as sp
from scipy.sparse.linalg import splu

SOURCES = {
    f"{name}.mtx.gz": f"https://math.nist.gov/pub/MatrixMarket2/Harwell-Boeing/{group}/{name}.mtx.gz"
    for group, name in [
        ("smtape", "arc130"), ("psadmit", "1138_bus"), ("psadmit", "494_bus"),
        ("bcsstruc2", "bcsstk14"), ("sherman", "sherman3"), ("sherman", "sherman5"),
    ]
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("matrices", type=Path, nargs="+")
    parser.add_argument("--solver", choices=["klu", "simplicial", "supernodal", "frontal"], default="klu")
    parser.add_argument("--regularization", type=float, default=1e-12, help="LDLT pivot regularization")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--refine-steps", type=int, default=2, help="KLU refinement attempts; LDLT modes use direct solves")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.repeats < 1 or args.refine_steps < 0:
        parser.error("repeats must be positive and refinement steps nonnegative")
    if not np.isfinite(args.regularization) or args.regularization < 0:
        parser.error("regularization must be finite and nonnegative")
    module = importlib.import_module("klu" if args.solver == "klu" else "ldlt")
    cases = []
    for path in args.matrices:
        A = sp.csc_matrix(io.mmread(path, spmatrix=True))
        A.sum_duplicates()
        A.eliminate_zeros()
        if A.shape[0] != A.shape[1] or A.shape[0] == 0 or not np.isfinite(A.data).all():
            parser.error(f"expected a nonempty square real finite matrix: {path}")
        if np.iscomplexobj(A.data):
            parser.error(f"complex inputs are not supported: {path}")
        if args.solver != "klu":
            skew = A-A.T
            skew.eliminate_zeros()
            if skew.nnz:
                parser.error(f"LDLT backends require symmetric input: {path}")
        n = A.shape[0]
        rng = np.random.default_rng(args.seed)
        for rhs_name, expected in (("linspace", np.linspace(-1., 2., n)),
                                   ("random", rng.standard_normal(n))):
            for transpose in (False, True):
                operator = A.T.tocsc() if transpose else A
                rhs = operator @ expected
                # Both solvers factor the same A even for transposed solves.
                trans = "T" if transpose else "N"
                reference_samples = []
                samples = []
                worst_backward = worst_solution = worst_reference_difference = 0.
                for _ in range(args.repeats):
                    start = perf_counter()
                    reference = splu(A).solve(rhs, trans=trans)
                    reference_samples.append(perf_counter() - start)
                    start = perf_counter()
                    if args.solver == "klu":
                        result = module.solve(A, rhs, transpose=transpose, refine_steps=args.refine_steps)
                        x = result["x"]
                        factor_nnz = result["nnz_L"]+result["nnz_U"]
                        diagnostics = {"nblocks": result["nblocks"]}
                    else:
                        solver = module.LDLTSolver() if args.solver == "simplicial" else module.SupernodalLDLT()
                        solver.set_regularization(args.regularization)
                        if args.solver != "simplicial":
                            solver.set_supernodal_factorization(args.solver == "frontal")
                        solver.compute_sparse(A)
                        x = solver.solve(rhs)  # A.T == A was checked above.
                        diagnostics = solver.info()
                        if not diagnostics["factorized"]:
                            raise RuntimeError(f"factorization failed: {path}")
                        factor_nnz = diagnostics["nonzeros_l"]+n
                    samples.append(perf_counter()-start)
                    denominator = abs(rhs) + abs(operator) @ abs(x)
                    residual = abs(rhs-operator@x)
                    backward = np.max(np.divide(residual, denominator,
                                      out=np.zeros_like(residual), where=denominator>0))
                    solution_error = np.linalg.norm(x-expected, np.inf)/max(1.,np.linalg.norm(expected,np.inf))
                    reference_difference = np.linalg.norm(x-reference,np.inf)/max(1.,np.linalg.norm(reference,np.inf))
                    if not np.isfinite(x).all() or not np.isfinite(reference).all() or not np.isfinite(backward) or backward>1e-12:
                        raise RuntimeError(f"nonfinite result or backward-error gate failed: {path}")
                    worst_backward = max(worst_backward, float(backward))
                    worst_solution = max(worst_solution, float(solution_error))
                    worst_reference_difference = max(worst_reference_difference,float(reference_difference))
                cases.append({"file": str(path), "source_url": SOURCES.get(path.name),
                              "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                              "n": n, "nnz": A.nnz, "diagnostics": diagnostics,
                              "stored_factor_nnz": factor_nnz,
                              "rhs": rhs_name, "transpose": transpose, "samples_sec": samples,
                              "median_end_to_end_sec": statistics.median(samples),
                              "superlu_samples_sec": reference_samples,
                              "superlu_median_sec": statistics.median(reference_samples),
                              "max_componentwise_backward_error": worst_backward,
                              "max_relative_solution_error": worst_solution,
                              "max_relative_difference_from_scipy": worst_reference_difference})
    report = {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
              "platform": platform.platform(), "solver": args.solver,
              "extension": module.__file__, "seed": args.seed,
              "repeats": args.repeats, "refine_steps": args.refine_steps if args.solver=="klu" else 0,
              "pivot_regularization": args.regularization if args.solver!="klu" else None,
              "backward_error_gate": 1e-12, "cases": cases}
    serialized = json.dumps(report, indent=2, allow_nan=False)+"\n"
    if args.output:
        args.output.write_text(serialized)
    else:
        print(serialized, end="")


if __name__ == "__main__":
    main()
