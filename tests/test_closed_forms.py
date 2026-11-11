"""The closed-form evaluators must agree with the general single-letter expressions
of Theorem 1 (and of the reference's Theorem 4) evaluated on the generic
linear-Gaussian engine, for random designs in every scenario."""
import itertools

import numpy as np
import pytest

from csd.scenarios import (Design, Setup, exponents_fast, exponents_generic,
                           reference_fast, reference_generic)

KEYS = ["c0", "SU", "Bt12", "D"]
LISTKEYS = ["A", "E", "c", "p", "Bt"]


def random_design(rng, scenario, feedback):
    def simplex(fb):
        if fb:
            x = rng.dirichlet([1.0, 1.0, 1.0])
            x = 0.05 + 0.85 * x
            x = x / x.sum()
            return x
        x = rng.dirichlet([1.0, 1.0])
        x = 0.05 + 0.9 * x
        x = x / x.sum()
        return np.array([x[0], 1e-9, x[1]])
    p1, p2 = simplex(feedback), simplex(feedback)
    act = rng.random(5) < 0.7
    prec = rng.uniform(0.1, 3.0, size=5) * act
    if scenario != "common":
        prec[0] = 0.0
    if not feedback:
        prec[1] = prec[2] = 0.0 if scenario != "common" else prec[1]
    return Design(a=(p1[0], p2[0]), g=(p1[1], p2[1]), b=(p1[2], p2[2]),
                  pi0=prec[0], pic=(prec[1], prec[2]), pip=(prec[3], prec[4]))


@pytest.mark.parametrize("scenario,feedback",
                         list(itertools.product(["common", "indep"], [True, False])))
def test_theorem1_closed_form_matches_general_expressions(scenario, feedback):
    rng = np.random.default_rng(12345)
    S = Setup(P1=5.0, P2=3.0, Q=1.0, N=1.0, NT=0.3, scenario=scenario, feedback=feedback)
    for _ in range(60):
        d = random_design(rng, scenario, feedback)
        f, g = exponents_fast(S, d), exponents_generic(S, d)
        for k in KEYS:
            assert f[k] == pytest.approx(g[k], abs=2e-6), (k, d, f[k], g[k])
        for k in LISTKEYS:
            for i in range(2):
                assert f[k][i] == pytest.approx(g[k][i], abs=2e-6), (k, i, d, f[k], g[k])


@pytest.mark.parametrize("scenario,feedback",
                         list(itertools.product(["common", "indep"], [True, False])))
def test_reference_closed_form_matches_general_expressions(scenario, feedback):
    rng = np.random.default_rng(7)
    S = Setup(P1=4.0, P2=6.0, Q=1.0, N=1.0, NT=0.3, scenario=scenario, feedback=feedback)
    for _ in range(60):
        d = random_design(rng, scenario, feedback)
        f, g = reference_fast(S, d), reference_generic(S, d)
        for k in ["B12", "B0", "D"]:
            assert f[k] == pytest.approx(g[k], abs=2e-6)
        for k in ["A", "p", "B"]:
            for i in range(2):
                assert f[k][i] == pytest.approx(g[k][i], abs=2e-6)
