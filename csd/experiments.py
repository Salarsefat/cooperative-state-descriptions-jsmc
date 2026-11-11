"""Sweeps used by the numerical and figure scripts (support functions, sum-rate curves)."""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .optimize import support, outer_sum, ts_support, dmin_scheme, dmin_p2p
from .scenarios import Design, Setup, reference_fast, pentagon_reference

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)


def _design_dict(d: Design | None):
    if d is None:
        return None
    return {k: (list(v) if isinstance(v, tuple) else float(v)) for k, v in asdict(d).items()}


def region_support(S: Setup, scheme: str, D: float, mus, starts=16, seed=0):
    """Support function h(mu) = max mu R1 + (1-mu) R2 and the maximising vertices."""
    out, x_prev = [], None
    for i, mu in enumerate(mus):
        x0s = [x_prev] if x_prev is not None else []
        o = support(S, scheme, D, float(mu), starts=starts, seed=seed + i, x0s=x0s)
        if o.x is not None:
            x_prev = o.x
        out.append(dict(mu=float(mu), value=float(o.value), R1=float(o.R1), R2=float(o.R2),
                        design=_design_dict(o.design)))
    return out


def ts_envelope(points):
    """Maximum sum rate versus D after time sharing between operating points.

    ``points`` are (D, sum-rate) pairs that are achievable at the same average powers
    (optimized Gaussian designs of one scheme, the TS configurations, (D_min, 0), ...).
    A time-sharing variable inside U mixes any two of them, averaging rates and
    distortions, and a point achievable at D_i is achievable at every D >= D_i.
    Returns f(D), the resulting upper concave, non-decreasing envelope (-inf if empty).
    """
    P = sorted((float(d), float(v)) for d, v in points
               if d is not None and v is not None and np.isfinite(d) and np.isfinite(v) and v >= 0)

    def f(D):
        best = -np.inf
        for di, vi in P:
            if di > D + 1e-12:
                break
            best = max(best, vi)
            for dj, vj in P:
                if dj > D:
                    lam = (dj - D) / (dj - di)
                    best = max(best, lam * vi + (1 - lam) * vj)
        return best

    return f


def mirror_point(p):
    """Mirror a support point when P1 = P2: h(mu) = h(1-mu) with the users swapped
    (rates and the per-user parts of the design)."""
    d = p.get("design")
    if d is not None:
        d = {k: (list(v)[::-1] if isinstance(v, (list, tuple)) else v) for k, v in d.items()}
    return dict(p, mu=1 - p["mu"], R1=p["R2"], R2=p["R1"], design=d)


def sumrate_curve(S: Setup, scheme: str, Ds, starts=16, seed=0):
    """Max R1+R2 at E[d] <= D (running maximum enforces monotonicity in D)."""
    out, x_prev, best_so_far = [], None, -np.inf
    for i, D in enumerate(Ds):
        x0s = [x_prev] if x_prev is not None else []
        o = support(S, scheme, float(D), 0.5, starts=starts, seed=seed + i, x0s=x0s)
        val = 2 * o.value if np.isfinite(o.value) else -np.inf
        if o.x is not None:
            x_prev = o.x
        best_so_far = max(best_so_far, val)
        out.append(dict(D=float(D), raw=float(val), sum=float(best_so_far),
                        design=_design_dict(o.design)))
    return out


def hull_from_support(points):
    """Polygon (R1,R2) of the region from the maximising vertices (+ axes)."""
    pts = [(p["R1"], p["R2"]) for p in points if np.isfinite(p["value"]) and p["value"] >= 0]
    if not pts:
        return []
    r1max = max(p[0] for p in pts)
    r2max = max(p[1] for p in pts)
    pts += [(0.0, 0.0), (r1max, 0.0), (0.0, r2max)]
    pts = np.array(pts)
    from scipy.spatial import ConvexHull
    try:
        h = ConvexHull(pts)
        poly = pts[h.vertices]
    except Exception:
        return pts.tolist()
    # order counter-clockwise starting from the R2 axis
    ang = np.arctan2(poly[:, 1] - 1e-9, poly[:, 0] - 1e-9)
    poly = poly[np.argsort(ang)]
    return poly.tolist()


def reference_choice61_hull(S: Setup, d2=26 / 15, grid=121):
    """Bounds of [R, eq. (50)] evaluated at the choice [R, eq. (61)] (W_k = X_k, d_k^2 = d2).

    This is our reproduction of the curve labelled "Proposed" in [R, Fig. 7]; [R] shows the
    curve graphically and reports no numerical values."""
    pts, margins = [], []
    for a1 in np.linspace(0, 1, grid):
        for a2 in np.linspace(0, 1, grid):
            d = Design(a=(a1, a2), g=(1 - a1, 1 - a2), b=(1e-12, 1e-12), pip=(1 / d2, 1 / d2))
            e = reference_fast(S, d)
            _, r1, r2, s = pentagon_reference(e, bounds_only=True)
            margins.append(min(e["B"][0] - e["p"][0], e["B"][1] - e["p"][1]))
            if s < 0 or r1 < 0 or r2 < 0:
                continue
            R1 = min(r1, s); pts.append((R1, max(0.0, min(r2, s - R1))))
            R2 = min(r2, s); pts.append((max(0.0, min(r1, s - R2)), R2))
    pts = np.array(pts + [(0, 0)])
    from scipy.spatial import ConvexHull
    h = ConvexHull(pts)
    poly = pts[h.vertices]
    ang = np.arctan2(poly[:, 1] - 1e-9, poly[:, 0] - 1e-9)
    D = reference_fast(S, Design(pip=(1 / d2, 1 / d2)))["D"]
    return poly[np.argsort(ang)].tolist(), float(max(margins)), float(D)


def save(name, obj):
    with open(RESULTS / f"{name}.json", "w") as f:
        json.dump(obj, f, indent=1)


def load(name):
    with open(RESULTS / f"{name}.json") as f:
        return json.load(f)
