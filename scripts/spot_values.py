"""Independent re-optimization of the headline numbers with more random starts and
different seeds (robustness check), plus the D=0.25 point for independent sensors.

Usage: python scripts/spot_values.py
"""
import sys
import time
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from csd.experiments import save
from csd.optimize import support
from csd.scenarios import Setup

JOBS = []
for D in (0.25, 0.30, 0.35):
    for sch in ("new", "ref_exact", "ref"):
        JOBS.append(("indep", True, sch, D, 0.5))
for sch in ("new", "ref_exact"):
    JOBS.append(("dmin", "indep", True, sch))
for fb in (True, False):
    for sch in ("new", "ref_exact", "ref", "ref_bounds"):
        JOBS.append(("common", fb, sch, 0.35, 0.5))
        JOBS.append(("common", fb, sch, 0.35, 1.0))


def job(args):
    if args[0] == "dmin":
        _, scen, fb, sch = args
        t = time.time()
        from csd.optimize import dmin_scheme
        v = dmin_scheme(Setup(scenario=scen, feedback=fb), sch, lo=0.12, hi=0.5, iters=30,
                        starts=24, seed=777)
        return dict(kind="dmin", scenario=scen, feedback=fb, scheme=sch, value=v,
                    seconds=time.time() - t)
    scen, fb, sch, D, mu = args
    t = time.time()
    o = support(Setup(scenario=scen, feedback=fb), sch, D, mu, starts=40, seed=4242)
    return dict(scenario=scen, feedback=fb, scheme=sch, D=D, mu=mu,
                value=o.value, R1=o.R1, R2=o.R2, seconds=time.time() - t)


if __name__ == "__main__":
    with Pool(2) as p:
        res = p.map(job, JOBS)
    save("spot_values", res)
    for r in res:
        print(r)
