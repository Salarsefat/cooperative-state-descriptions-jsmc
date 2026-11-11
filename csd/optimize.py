"""Optimisation of the Gaussian designs (support functions of the regions).

Every scheme is optimized over the *same* jointly Gaussian family of auxiliaries and with
the same optimizer, so that all schemes are evaluated under the same conditions.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import log2, sqrt

import numpy as np
from scipy.optimize import minimize

from .scenarios import (Design, Setup, exponents_fast, pentagon_new,
                        pentagon_reference, reference_fast)

# which description types each scheme may use: (common V0, cooperative C_k, private V_k)
SCHEMES = {
    "new":            dict(kind="new", V0=True, C=True, V=True),
    "new_common":     dict(kind="new", V0=True, C=False, V=True),
    "new_coop":       dict(kind="new", V0=False, C=True, V=True),
    # "Private-only": Theorem 1 with V0, C constant (description structure of [R], exponents of Theorem 1)
    "ref_exact":      dict(kind="new", V0=False, C=False, V=True),
    # "Ref": our reimplementation of the scheme of [R, Thm. 4] (exponents of [R], region of Proposition 1)
    "ref":            dict(kind="ref", bounds_only=False),
    # the four bounds of [R, eq. (50)] alone (diagnostic; not a scheme of the paper)
    "ref_bounds":     dict(kind="ref", bounds_only=True),
}


# ----------------------------------------------------------------- P2P / baselines
def cqg(D, P, Q, N, NT):
    """C-D function of the point-to-point quadratic-Gaussian case [ref., Prop. 2]."""
    dmin = (Q * Q * N * N + Q * N * NT * (P + Q + N)) / ((P + Q + N) * (Q * N + Q * NT + N * NT))
    if D < dmin - 1e-12:
        return -np.inf
    den = (Q + N) * (D * Q * N + D * Q * NT + D * N * NT - Q * N * NT)
    if den <= 0:
        return -np.inf
    return 0.5 * (log2(1 + P / (Q + N)) - max(0.0, log2(Q * Q * N * N / den)))


def dmin_p2p(P, Q, N, NT):
    return (Q * Q * N * N + Q * N * NT * (P + Q + N)) / ((P + Q + N) * (Q * N + Q * NT + N * NT))


def outer_sum(S: Setup, D):
    """Full-cooperation outer bound on R1+R2 [ref., Thm. 5 / eq. (55)]."""
    NTe = S.NT if S.scenario == "common" else S.NT / 2.0
    return cqg(D, (sqrt(S.P1) + sqrt(S.P2)) ** 2, S.Q, S.N, NTe)


def ts_support(S: Setup, D, mu, grid=400):
    """Time sharing with power AND distortion reallocation between the two phases."""
    best = (-np.inf, 0.0, 0.0)
    for lam in np.linspace(1e-3, 1 - 1e-3, grid):
        P1, P2 = S.P1 / lam, S.P2 / (1 - lam)
        d1 = dmin_p2p(P1, S.Q, S.N, S.NT)
        d2 = dmin_p2p(P2, S.Q, S.N, S.NT)
        hi = (D - (1 - lam) * d2) / lam
        if hi < d1:
            continue
        for Da in np.linspace(d1, hi, 60):
            Db = (D - lam * Da) / (1 - lam)
            r1 = lam * cqg(Da, P1, S.Q, S.N, S.NT)
            r2 = (1 - lam) * cqg(Db, P2, S.Q, S.N, S.NT)
            if not (np.isfinite(r1) and np.isfinite(r2)):
                continue
            v = mu * r1 + (1 - mu) * r2
            if v > best[0]:
                best = (v, r1, r2)
    return best


# ----------------------------------------------------------------- parametrisation
def _softplus(x):
    return np.log1p(np.exp(-abs(x))) + max(x, 0.0)


def _sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def n_params(S: Setup, scheme: str) -> int:
    return 6 + 6


def decode(x, S: Setup, scheme: str, Dt: float):
    """Map an unconstrained vector to a Design meeting E[d] <= Dt (or None)."""
    cfg = SCHEMES[scheme]
    x = np.clip(np.asarray(x, float), -30, 30)
    pw = []
    for k in range(2):
        z = x[3 * k:3 * k + 3].copy()
        if not S.feedback:
            z[1] = -60.0                      # no cooperative codeword without feedback
        e = np.exp(z - z.max())
        pw.append(e / e.sum())
    a = (pw[0][0], pw[1][0]); g = (pw[0][1], pw[1][1]); b = (pw[0][2], pw[1][2])
    useV0 = cfg.get("V0", False) and S.scenario == "common"
    useC = cfg.get("C", False) and S.feedback
    useV = cfg.get("V", True) or cfg["kind"] == "ref"
    if cfg["kind"] == "ref":
        useV0 = useC = False
    Q, N, NT = S.Q, S.N, S.NT
    req = 1.0 / Dt - 1.0 / Q - 1.0 / N            # information about S needed from descriptions
    if req <= 0:
        return Design(a=a, g=g, b=b)
    if S.scenario == "common":
        if req >= 1.0 / NT:
            return None
        tot_r = req + (0.999 / NT - req) * _sig(x[6] - 4.0)
        tot = 1.0 / (1.0 / tot_r - NT)            # total precision on S_T
        w = np.array([x[7] if useV0 else -60, x[8] if useC else -60, x[9] if useC else -60,
                      x[10] if useV else -60, x[11] if useV else -60])
        w = np.exp(w - w.max()); w /= w.sum()
        prec = tot * w
        return Design(a=a, g=g, b=b, pi0=prec[0], pic=(prec[1], prec[2]), pip=(prec[3], prec[4]))
    # independent sensors: split the information between the two sensors
    tot_r = req + (2 * 0.999 / NT - req) * _sig(x[6] - 4.0)
    t = _sig(x[7])
    r = [t * tot_r, (1 - t) * tot_r]
    Pk = []
    for k in range(2):
        if r[k] >= 1.0 / NT:
            return None
        Pk.append(0.0 if r[k] <= 1e-12 else 1.0 / (1.0 / r[k] - NT))
    sc = [_sig(x[8]), _sig(x[9])]
    if not useC:
        sc = [0.0, 0.0]
    if not useV:
        sc = [1.0, 1.0]
    pic = (sc[0] * Pk[0], sc[1] * Pk[1])
    pip = ((1 - sc[0]) * Pk[0], (1 - sc[1]) * Pk[1])
    return Design(a=a, g=g, b=b, pic=pic, pip=pip)


def evaluate(x, S: Setup, scheme: str, Dt: float):
    """Return (feasible, r1, r2, s, design)."""
    d = decode(x, S, scheme, Dt)
    if d is None:
        return False, -1.0, -1.0, -1.0, None
    cfg = SCHEMES[scheme]
    if cfg["kind"] == "ref":
        e = reference_fast(S, d)
        if e["D"] > Dt + 1e-9:
            return False, -1, -1, -1, d
        f, r1, r2, s = pentagon_reference(e, bounds_only=cfg["bounds_only"])
    else:
        e = exponents_fast(S, d)
        if e["D"] > Dt + 1e-9:
            return False, -1, -1, -1, d
        f, r1, r2, s = pentagon_new(e, d)
    return f, r1, r2, s, d


def _vertex(mu, r1, r2, s):
    if mu >= 0.5:
        R1 = max(0.0, min(r1, s)); R2 = max(0.0, min(r2, s - R1))
    else:
        R2 = max(0.0, min(r2, s)); R1 = max(0.0, min(r1, s - R2))
    return R1, R2


def _objective(x, S, scheme, Dt, mu):
    f, r1, r2, s, d = evaluate(x, S, scheme, Dt)
    if d is None:
        return 10.0
    if not f:
        # graded penalty: distance to feasibility (helps the search)
        if SCHEMES[scheme]["kind"] == "ref":
            e = reference_fast(S, d)
            viol = -min(0.0, e["B"][0] - e["p"][0], e["B"][1] - e["p"][1],
                        e["B12"] - e["p"][0] - e["p"][1], s, r1, r2)
        else:
            e = exponents_fast(S, d)
            viol = -min(0.0, *e["Bt"], e["Bt12"], s,
                        *[min(e["A"][k], e["A"][k] + e["E"][k] - e["c"][k])
                          if d.pic[k] > 1e-12 else 0.0 for k in range(2)])
        return 1.0 + viol
    R1, R2 = _vertex(mu, r1, r2, s)
    return -(mu * R1 + (1 - mu) * R2)


@dataclass
class Opt:
    value: float
    R1: float
    R2: float
    x: np.ndarray
    design: Design | None


def support(S: Setup, scheme: str, Dt: float, mu: float, starts=24, seed=0, x0s=(),
            maxiter=4000) -> Opt:
    rng = np.random.default_rng(seed)
    cands = [np.asarray(x0, float) for x0 in x0s]
    cands += [rng.normal(scale=2.0, size=12) for _ in range(starts)]
    # structured starts: all-private, all-common, cooperative
    base = np.zeros(12)
    for k in range(2):
        for prof in ([-5, -5, 2], [1, -5, 1], [1, 1, 0], [0, 2, -5]):
            z = base.copy(); z[0:3] = prof; z[3:6] = prof; cands.append(z)
    best = Opt(-np.inf, 0, 0, None, None)
    for x0 in cands:
        r = minimize(_objective, x0, args=(S, scheme, Dt, mu), method="Nelder-Mead",
                     options=dict(maxiter=maxiter, xatol=1e-7, fatol=1e-10, adaptive=True))
        if -r.fun > best.value:
            f, r1, r2, s, d = evaluate(r.x, S, scheme, Dt)
            if f:
                R1, R2 = _vertex(mu, r1, r2, s)
                best = Opt(-r.fun, R1, R2, r.x, d)
    if best.x is not None:   # polish
        r = minimize(_objective, best.x, args=(S, scheme, Dt, mu), method="Powell",
                     options=dict(maxiter=20000, xtol=1e-8, ftol=1e-12))
        if -r.fun > best.value + 1e-12:
            f, r1, r2, s, d = evaluate(r.x, S, scheme, Dt)
            if f:
                R1, R2 = _vertex(mu, r1, r2, s)
                best = Opt(-r.fun, R1, R2, r.x, d)
    return best


def feasibility_margin(S: Setup, scheme: str, Dt: float, starts=24, seed=0) -> float:
    """max over designs of the smallest constraint slack at R1=R2=0 (>=0 <=> Dt achievable)."""
    rng = np.random.default_rng(seed)

    def obj(x):
        d = decode(x, S, scheme, Dt)
        if d is None:
            return 10.0
        cfg = SCHEMES[scheme]
        if cfg["kind"] == "ref":
            e = reference_fast(S, d)
            if e["D"] > Dt + 1e-9:
                return 10.0
            sl = [e["B"][0] - e["p"][0], e["B"][1] - e["p"][1], e["B12"] - e["p"][0] - e["p"][1],
                  e["B0"] - e["p"][0] - e["p"][1]]
            if cfg["bounds_only"]:
                sl = [e["A"][0] + e["A"][1] + e["B12"] - e["p"][0] - e["p"][1],
                      e["B0"] - e["p"][0] - e["p"][1],
                      e["A"][0] + sl[0], e["A"][1] + sl[1]]
        else:
            e = exponents_fast(S, d)
            if e["D"] > Dt + 1e-9:
                return 10.0
            At = [min(e["A"][k], e["A"][k] + e["E"][k] - e["c"][k]) if d.pic[k] > 1e-12
                  else 0.0 for k in range(2)]
            sl = [*At, *e["Bt"], e["Bt12"], e["SU"]]
        return -min(sl)

    best = -np.inf
    cands = [rng.normal(scale=2.0, size=12) for _ in range(starts)]
    for prof in ([-5, -5, 2], [3, -5, -5], [1, 1, 0], [0, 2, -5]):
        z = np.zeros(12); z[0:3] = prof; z[3:6] = prof; cands.append(z)
    for x0 in cands:
        r = minimize(obj, x0, method="Nelder-Mead",
                     options=dict(maxiter=3000, xatol=1e-8, fatol=1e-11, adaptive=True))
        best = max(best, -r.fun)
    return best


def dmin_scheme(S: Setup, scheme: str, lo=None, hi=None, iters=30, **kw) -> float:
    """Smallest distortion with a non-empty region, by bisection on the margin."""
    lo = lo if lo is not None else 1e-3
    hi = hi if hi is not None else S.Q * S.N / (S.Q + S.N)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if feasibility_margin(S, scheme, mid, **kw) >= -1e-10:
            hi = mid
        else:
            lo = mid
    return hi
