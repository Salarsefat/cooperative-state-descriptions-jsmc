"""Dependence of the sum rates of CSD and Private-only on the transmit power (identical
SI-T) and on the sensor noise (independent sensors).  Writes results/sensitivity.json.

The scheme of [R] itself ("Ref") is not part of this sweep; its values are at most those of
Private-only (Proposition 2(ii) of the paper).

Usage: python scripts/run_sensitivity.py
"""
import sys
import time
from math import sqrt
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from csd.experiments import save
from csd.optimize import outer_sum, support
from csd.scenarios import Setup

P_GRID = (1.0, 2.0, 3.0, 5.0, 8.0, 12.0, 20.0)
NT_GRID = (0.05, 0.1, 0.2, 0.3, 0.4, 0.5)
D_P, D_NT = 0.35, 0.30

JOBS = [("P", P, fb, sch) for P in P_GRID for fb in (True, False) for sch in ("new", "ref_exact")]
JOBS += [("NT", nt, True, sch) for nt in NT_GRID for sch in ("new", "ref_exact")]


def job(a):
    kind, val, fb, sch = a
    t = time.time()
    if kind == "P":
        S = Setup(P1=val, P2=val, scenario="common", feedback=fb)
        D = D_P
    else:
        S = Setup(NT=val, scenario="indep", feedback=fb)
        D = D_NT
    o = support(S, sch, D, 0.5, starts=16, seed=11)
    return dict(kind=kind, value=val, feedback=fb, scheme=sch, D=D,
                sum=2 * o.value if o.value > -1 else float("nan"),
                outer=outer_sum(S, D), seconds=time.time() - t)


if __name__ == "__main__":
    with Pool(2) as p:
        res = p.map(job, JOBS)
    save("sensitivity", res)
    for r in res:
        print(r)
