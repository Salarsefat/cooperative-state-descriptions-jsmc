"""The (R1, R2) regions used by the optimizer must equal the exact projection of the
split-rate polytopes (computed here by linear programming), for random Gaussian designs.

Theorem 1:  0<=R'_k<=A_k-Delta_k, 0<=R''_k<=B_k, R''_1+R''_2<=B_12, R_1+R_2<=B_0.
Scheme of [R] (Proposition 1): the same with (a_k, e_k-p_k, e_12-p_1-p_2, e_0-p_1-p_2).
"""
import numpy as np
import pytest
from scipy.optimize import linprog

from csd.scenarios import (EPS, Design, Setup, exponents_fast, pentagon_new,
                           pentagon_reference, reference_fast)


def _lp_max(At, Bt, Bt12, S0, w):
    # variables R'_1, R'_2, R''_1, R''_2; maximise w1 R1 + w2 R2
    c = -np.array([w[0], w[1], w[0], w[1]], float)
    r = linprog(c, A_ub=[[0, 0, 1, 1], [1, 1, 1, 1]], b_ub=[Bt12, S0],
                bounds=[(0, At[0]), (0, At[1]), (0, Bt[0]), (0, Bt[1])], method="highs")
    assert r.status == 0
    return -r.fun


def _random_design(rng, scen, fb, private_only=False):
    s = [rng.dirichlet([1, 1, 1]) for _ in range(2)]
    if not fb:
        for z in s:
            z[1] = 0.0
            z /= z.sum()
    pr = lambda: float(rng.choice([0.0, rng.exponential(1.0)]))
    pi0 = pr() if (scen == "common" and not private_only) else 0.0
    pic = (pr(), pr()) if (fb and not private_only) else (0.0, 0.0)
    return Design(a=(s[0][0], s[1][0]), g=(s[0][1], s[1][1]), b=(s[0][2], s[1][2]),
                  pi0=pi0, pic=pic, pip=(pr(), pr()))


def _check(At, Bt, Bt12, S0, r1, r2, s):
    for k, rk in enumerate((r1, r2)):
        w = (1.0, 0.0) if k == 0 else (0.0, 1.0)
        assert min(rk, s) == pytest.approx(_lp_max(At, Bt, Bt12, S0, w), abs=1e-8)
    assert min(s, r1 + r2) == pytest.approx(_lp_max(At, Bt, Bt12, S0, (1.0, 1.0)), abs=1e-8)


@pytest.mark.parametrize("scen", ["common", "indep"])
@pytest.mark.parametrize("fb", [True, False])
def test_theorem1_region_is_exact_projection(scen, fb):
    rng = np.random.default_rng(7)
    S = Setup(scenario=scen, feedback=fb)
    n = 0
    for _ in range(400):
        d = _random_design(rng, scen, fb)
        e = exponents_fast(S, d)
        feas, r1, r2, s = pentagon_new(e, d)
        if not feas:
            continue
        At = [min(e["A"][k], e["A"][k] + e["E"][k] - e["c"][k]) if d.pic[k] > EPS else e["A"][k]
              for k in range(2)]
        _check(At, e["Bt"], e["Bt12"], e["SU"], r1, r2, s)
        n += 1
    assert n > 50


@pytest.mark.parametrize("fb", [True, False])
def test_reference_region_is_exact_projection(fb):
    rng = np.random.default_rng(8)
    S = Setup(scenario="common", feedback=fb)
    n = 0
    for _ in range(400):
        d = _random_design(rng, "common", fb, private_only=True)
        e = reference_fast(S, d)
        feas, r1, r2, s = pentagon_reference(e, bounds_only=False)
        if not feas:
            continue
        Bt = [e["B"][0] - e["p"][0], e["B"][1] - e["p"][1]]
        Bt12 = e["B12"] - e["p"][0] - e["p"][1]
        _check(e["A"], Bt, Bt12, e["B0"] - e["p"][0] - e["p"][1], r1, r2, s)
        n += 1
    assert n > 50


def test_ts_envelope():
    from csd.experiments import ts_envelope
    f = ts_envelope([(0.2, 0.0), (0.3, 1.0), (0.5, 1.2), (0.25, 0.1), (0.4, float("-inf"))])
    assert f(0.19) == float("-inf")
    assert f(0.2) == pytest.approx(0.0)
    assert f(0.25) == pytest.approx(0.5)          # chord (0.2,0)-(0.3,1) lies above the point 0.1
    assert f(0.3) == pytest.approx(1.0)
    assert f(0.4) == pytest.approx(1.1)
    assert f(0.6) == pytest.approx(1.2)           # non-decreasing beyond the last point


@pytest.mark.parametrize("scen", ["common", "indep"])
@pytest.mark.parametrize("fb", [True, False])
def test_private_only_design_dominates_reference(scen, fb):
    """Proposition 2(ii): for a private-description design, every quantity of Theorem 1
    is at least its counterpart in the region of Proposition 1 for the scheme of [R]."""
    rng = np.random.default_rng(11)
    S = Setup(scenario=scen, feedback=fb)
    n = 0
    for _ in range(300):
        d = _random_design(rng, scen, fb, private_only=True)
        e = exponents_fast(S, d)
        r = reference_fast(S, d)
        p = r["p"]
        tol = 1e-9
        assert e["D"] == pytest.approx(r["D"], abs=1e-9)
        for k in range(2):
            assert e["A"][k] == pytest.approx(r["A"][k], abs=1e-9)        # A_k - Delta_k = a_k
            assert e["Bt"][k] >= r["B"][k] - p[k] - tol                    # B_k >= e_k - p_k
        assert e["Bt12"] >= r["B12"] - p[0] - p[1] - tol                   # B_12 >= e_12 - p_1 - p_2
        assert e["SU"] >= r["B0"] - p[0] - p[1] - tol                      # B_0 >= e_0 - p_1 - p_2
        feas_r, r1, r2, s = pentagon_reference(r, bounds_only=False)
        if feas_r:
            feas_n, q1, q2, t = pentagon_new(e, d)
            assert feas_n and q1 >= r1 - tol and q2 >= r2 - tol and t >= s - tol
            n += 1
    assert n > 30
