"""Corollary 1 (closed form for identical SI-T) and basic sanity properties."""
from math import log2, sqrt

import numpy as np
import pytest

from csd.optimize import cqg, dmin_p2p, outer_sum
from csd.scenarios import Design, Setup, exponents_fast, pentagon_new


def corollary(S, D, a, g, b):
    Q, N, NT = S.Q, S.N, S.NT
    sT = Q * NT / (Q + NT)
    A = [0.5 * log2(1 + g[k] * (S.P1, S.P2)[k] / (b[k] * (S.P1, S.P2)[k] + sT + N))
         if S.feedback else 0.0 for k in range(2)]
    f = (N - D) / N ** 2
    r = [A[k] + 0.5 * log2(1 + b[k] * (S.P1, S.P2)[k] * f) for k in range(2)]
    rwz = 0.5 * max(0.0, log2(Q * Q * N * N / ((Q + N) * (D * Q * N + D * Q * NT + D * N * NT - Q * N * NT))))
    s = min(A[0] + A[1] + 0.5 * log2(1 + (b[0] * S.P1 + b[1] * S.P2) * f),
            0.5 * log2(1 + (S.P1 + S.P2 + 2 * sqrt(a[0] * a[1] * S.P1 * S.P2)) / (Q + N)) - rwz)
    return r[0], r[1], s


@pytest.mark.parametrize("fb", [True, False])
def test_corollary_matches_theorem(fb):
    rng = np.random.default_rng(3)
    S = Setup(P1=5.0, P2=3.0, scenario="common", feedback=fb)
    for _ in range(50):
        D = rng.uniform(dmin_p2p((sqrt(S.P1) + sqrt(S.P2)) ** 2, S.Q, S.N, S.NT) + 1e-3, 0.49)
        x = rng.dirichlet([1, 1, 1]) if fb else np.r_[rng.dirichlet([1, 1]), 0.0][[0, 2, 1]]
        y = rng.dirichlet([1, 1, 1]) if fb else np.r_[rng.dirichlet([1, 1]), 0.0][[0, 2, 1]]
        a, g, b = (x[0], y[0]), (x[1], y[1]), (x[2], y[2])
        # common description meeting D exactly
        req = 1 / D - 1 / S.Q - 1 / S.N
        pi0 = 1 / (1 / req - S.NT)
        d = Design(a=a, g=g, b=b, pi0=pi0)
        e = exponents_fast(S, d)
        assert e["D"] == pytest.approx(D, rel=1e-9)
        _, r1, r2, s = pentagon_new(e, d)
        c1, c2, cs = corollary(S, D, a, g, b)
        assert r1 == pytest.approx(c1, abs=1e-9)
        assert r2 == pytest.approx(c2, abs=1e-9)
        assert s == pytest.approx(cs, abs=1e-9)


def test_outer_bound_dominates_common_sum_constraint():
    """The common-layer sum bound B_0 never exceeds the full-cooperation bound."""
    rng = np.random.default_rng(5)
    for scen in ("common", "indep"):
        S = Setup(scenario=scen)
        for _ in range(200):
            D = rng.uniform(0.22, 0.5)
            req = max(1 / D - 1 / S.Q - 1 / S.N, 0)
            a = (rng.random(), rng.random())
            if scen == "common":
                pi0 = 1 / (1 / req - S.NT) if req > 0 else 0.0
                d = Design(a=a, g=(0, 0), b=(1 - a[0], 1 - a[1]), pi0=pi0)
            else:
                t = rng.random()
                r = [t * req, (1 - t) * req]
                if max(r) >= 1 / S.NT:
                    continue
                P = [0 if x <= 0 else 1 / (1 / x - S.NT) for x in r]
                d = Design(a=a, g=(0, 0), b=(1 - a[0], 1 - a[1]), pic=(0, 0), pip=tuple(P))
            e = exponents_fast(S, d)
            assert e["SU"] <= outer_sum(S, e["D"]) + 1e-9


def test_p2p_dmin_formula():
    # C_QG(D) is zero exactly at D_min
    for P in (1.0, 5.0, 20.0):
        dm = dmin_p2p(P, 1, 1, 0.3)
        assert cqg(dm, P, 1, 1, 0.3) == pytest.approx(0.0, abs=1e-9)
