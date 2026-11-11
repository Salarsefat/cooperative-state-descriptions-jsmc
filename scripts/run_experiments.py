"""Run every optimization used in the paper and store the results in results/*.json.

Usage:  python scripts/run_experiments.py [--quick] [--jobs J]
"""
from __future__ import annotations

import argparse
import sys
import time
from math import sqrt
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from csd.experiments import (hull_from_support, mirror_point, reference_choice61_hull,
                             region_support, save, sumrate_curve)
from csd.optimize import dmin_p2p, dmin_scheme, outer_sum, ts_support
from csd.scenarios import Setup

D_REGION = 0.35
MUS = np.round(np.linspace(0.5, 1.0, 11), 4)


def _region_job(args):
    scen, fb, scheme, D, starts = args
    S = Setup(scenario=scen, feedback=fb)
    t = time.time()
    pts = region_support(S, scheme, D, MUS, starts=starts)
    # mirror (P1 = P2): h(mu) = h(1-mu) with the users swapped
    mirrored = [mirror_point(p) for p in pts]
    allpts = pts + mirrored
    return (f"region_{scen}_{'fb' if fb else 'nf'}_{scheme}_D{D}",
            dict(points=allpts, hull=hull_from_support(allpts), seconds=time.time() - t))


def _curve_job(args):
    scen, fb, scheme, Ds, starts = args
    S = Setup(scenario=scen, feedback=fb)
    t = time.time()
    return (f"curve_{scen}_{'fb' if fb else 'nf'}_{scheme}",
            dict(points=sumrate_curve(S, scheme, Ds, starts=starts), seconds=time.time() - t))


def _dmin_job(args):
    scen, fb, scheme, starts = args
    S = Setup(scenario=scen, feedback=fb)
    t = time.time()
    v = dmin_scheme(S, scheme, lo=0.12, hi=0.5, iters=26, starts=starts)
    return (f"dmin_{scen}_{'fb' if fb else 'nf'}_{scheme}", dict(dmin=v, seconds=time.time() - t))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="fewer random starts / grid points")
    ap.add_argument("--jobs", type=int, default=2)
    a = ap.parse_args()
    st = 6 if a.quick else 16
    nD = 7 if a.quick else 15

    jobs_region = []
    for fb in (True, False):
        for sch in ("new", "ref_exact", "ref"):
            jobs_region.append(("common", fb, sch, D_REGION, st))
    for sch in ("new", "ref_exact", "ref"):
        jobs_region.append(("indep", True, sch, 0.30, st))

    Ds_common = np.round(np.linspace(0.22, 0.50, nD), 4)
    Ds_indep = np.round(np.linspace(0.20, 0.50, nD), 4)
    jobs_curve = []
    for fb in (True, False):
        for sch in ("new", "ref_exact", "ref"):
            jobs_curve.append(("common", fb, sch, Ds_common, st))
    for sch in ("new", "ref_exact", "ref"):
        jobs_curve.append(("indep", True, sch, Ds_indep, st))

    jobs_dmin = [(sc, fb, sch, max(6, st // 2)) for sc in ("common", "indep") for fb in (True, False)
                 for sch in ("new", "ref_exact", "ref")]

    with Pool(a.jobs) as pool:
        for name, res in pool.imap_unordered(_region_job, jobs_region):
            save(name, res); print(f"[done] {name} ({res['seconds']:.0f}s)", flush=True)
        for name, res in pool.imap_unordered(_curve_job, jobs_curve):
            save(name, res); print(f"[done] {name} ({res['seconds']:.0f}s)", flush=True)
        for name, res in pool.imap_unordered(_dmin_job, jobs_dmin):
            save(name, res); print(f"[done] {name}: {res['dmin']:.5f}", flush=True)

    # baselines that need no optimization
    base = {}
    for scen, Ds in (("common", Ds_common), ("indep", Ds_indep)):
        S = Setup(scenario=scen)
        base[f"outer_{scen}"] = [dict(D=float(D), sum=float(outer_sum(S, D))) for D in Ds]
        base[f"ts_{scen}"] = [dict(D=float(D), sum=float(2 * ts_support(S, D, 0.5)[0])) for D in Ds]
        NTe = S.NT if scen == "common" else S.NT / 2
        base[f"dmin_outer_{scen}"] = dmin_p2p((sqrt(S.P1) + sqrt(S.P2)) ** 2, S.Q, S.N, NTe)
        base[f"dmin_incoherent_{scen}"] = dmin_p2p(S.P1 + S.P2, S.Q, S.N, S.NT)
    for scen, D in (("common", D_REGION), ("indep", 0.30)):
        S = Setup(scenario=scen)
        mus = np.linspace(0, 1, 41)
        base[f"ts_region_{scen}_D{D}"] = [dict(mu=float(m), R1=r1, R2=r2)
                                           for m in mus for (_, r1, r2) in [ts_support(S, D, m)]]
        base[f"outer_region_{scen}_D{D}"] = float(outer_sum(S, D))
    hull61, margin61, D61 = reference_choice61_hull(Setup(scenario="common"))
    base["ref_choice61_hull"] = hull61
    base["ref_choice61_max_margin_Bk_minus_pk"] = margin61
    base["ref_choice61_distortion"] = D61
    save("baselines", base)
    print("[done] baselines; choice (61): max_k min(B_k - p_k) over grid =", margin61)


if __name__ == "__main__":
    main()
