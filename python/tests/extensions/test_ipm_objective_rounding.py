"""Independent rational oracle for final objective rounding of binary64 inputs."""
from fractions import Fraction
import itertools
import math
import struct

import numpy as np
import pytest

ipm = pytest.importorskip("ipm_solver")
TINY = float.fromhex("0x0.0000000000001p-1022")
LARGEST = float.fromhex("0x1.fffffffffffffp+1023")


def cases():
    explicit = [
        [(1e200, 1.), (1., 1.), (-1e200, 1.)],
        [(1e308, 1e308), (1e-300, 1.), (-1e308, 1e308)],
        [(1., 1.), (2.**-53, 1.)],
        [(np.nextafter(1., 2.), 1.), (2.**-53, 1.)],
        [(TINY, .5)], [(TINY, 1.5)], [(-TINY, .5)],
        [(2.**-1022, 1.), (-TINY, 1.), (TINY, .5)],
        [(LARGEST, 1.), (2.**970, 1.)],
        [(LARGEST, 1.), (2.**970, 1.), (-2.**900, 1.)],
        [(LARGEST, LARGEST)], [(-LARGEST, LARGEST)],
        [(0., -1.)], [(TINY, TINY)], [(-TINY, TINY)],
    ]
    for terms in explicit:
        yield terms
        yield [(-a, b) for a, b in terms]
    yield from itertools.permutations(explicit[0])
    rng = np.random.default_rng(718)

    def random_double():
        bits = ((int(rng.integers(0, 2)) << 63) |
                (int(rng.integers(0, 2047)) << 52) |
                int(rng.integers(0, 1 << 52)))
        return struct.unpack("!d", struct.pack("!Q", bits))[0]

    for _ in range(300):
        yield [(random_double(), random_double()) for _ in range(int(rng.integers(1, 33)))]
    for _ in range(200):
        a, b, c, d = [random_double() for _ in range(4)]
        terms = [(a, b), (-a, b), (c, d), (-c, d), (random_double(), random_double())]
        rng.shuffle(terms)
        yield terms


@pytest.mark.parametrize("terms", list(cases()))
def test_ipm_objective_matches_exact_rational_rounding(terms):
    exact = sum(Fraction(float(a)) * Fraction(float(b)) for a, b in terms)
    try:
        expected = float(exact)
    except OverflowError:
        expected = -math.inf if exact < 0 else math.inf
    cost = np.array([a for a, _ in terms])
    fixed = np.array([b for _, b in terms])
    result = ipm.solve_ipm(np.empty((0, len(terms))), np.empty(0), cost, fixed, fixed, [], 1e-9)
    assert result.objective.hex() == expected.hex()  # Includes signed zero and overflow.
    assert result.status == ("solved" if math.isfinite(expected) else "numerical_error")
    assert result.iterations == 0


@pytest.mark.parametrize("path", ["bound_only", "infeasible", "recession", "combined_infeasible"])
def test_ipm_exact_objective_on_analytic_and_certificate_paths(path):
    cost = np.array([1e200, 1., -1e200])
    lower = np.ones(3)
    upper = np.array([2., 2., 1.])
    matrix, rhs, senses = np.empty((0, 3)), np.empty(0), []
    expected_status = "solved"
    if path == "infeasible":
        matrix, rhs, senses = np.zeros((1, 3)), np.ones(1), ["="]
        expected_status = "primal_infeasible"
    elif path in ("recession", "combined_infeasible"):
        cost = np.append(cost, -1. if path == "recession" else 0.)
        lower = np.array([1., 1., 1., 0. if path == "recession" else -10.])
        upper = np.array([1., 1., 1., np.inf if path == "recession" else 10.])
        matrix = np.array([[0., 0., 0., 1.]])
        rhs, senses = np.ones(1), [">=" if path == "recession" else "="]
        expected_status = "dual_infeasible" if path == "recession" else "primal_infeasible"
        if path == "combined_infeasible":
            matrix = np.repeat(matrix, 2, axis=0)
            rhs, senses = np.array([1., 2.]), ["=", "="]
    result = ipm.solve_ipm(matrix, rhs, cost, lower, upper, senses, 1e-9)
    assert result.status == expected_status
    assert result.objective == 1.
