"""Produce figures and a consistency report from results/*.json.
Run scripts/run_experiments.py and scripts/spot_values.py first.

Usage: python scripts/make_figures.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.spatial import ConvexHull

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
RES, FIG = ROOT / "results", ROOT / "figures"

from csd.experiments import ts_envelope  # noqa: E402
from csd.optimize import cqg, dmin_p2p, outer_sum, ts_support  # noqa: E402
from csd.scenarios import Setup  # noqa: E402
FIG.mkdir(exist_ok=True)

plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.linewidth": 0.6,
                     "lines.linewidth": 1.3, "legend.fontsize": 6.6, "legend.frameon": True,
                     "legend.framealpha": 0.9, "axes.grid": True, "grid.alpha": 0.25,
                     "pdf.fonttype": 42})
STY = {
    "outer": dict(color="#555555", ls="--", lw=1.1, label="Outer bound"),
    "new": dict(color="#c0392b", ls="-", lw=1.6, label="CSD (proposed)"),
    "ref_exact": dict(color="#1f5fa8", ls="-.", lw=1.3, label="Private-only"),
    "ref": dict(color="#2e9bd6", ls=":", lw=1.5, label="Baseline"),
    "ts": dict(color="#b08a00", ls=(0, (5, 1.5, 1, 1.5)), lw=1.1, label="TS"),
}


def load(name):
    with open(RES / f"{name}.json") as f:
        return json.load(f)


def poly(points):
    pts = np.array(points, float)
    return pts


def plot_region(ax, hull, key, label=None):
    """Draw the boundary of a region given as a polygon of (R1, R2) vertices that starts
    at the origin; the axes show R2 (horizontal) and R1 (vertical)."""
    P = np.array(hull, float)
    if len(P) == 0:
        return
    if np.allclose(P[0], 0.0):
        P = P[1:]                      # boundary only: from the R1-axis to the R2-axis intercept
    st = dict(STY[key])
    if label is not None:
        st["label"] = label
    ax.plot(P[:, 1], P[:, 0], **st)


def ts_hull(points):
    pts = [(p["R1"], p["R2"]) for p in points if np.isfinite(p["R1"]) and np.isfinite(p["R2"])]
    pts = np.array(pts + [(0, 0)])
    h = ConvexHull(pts)
    P = pts[h.vertices]
    ang = np.arctan2(P[:, 1] - 1e-9, P[:, 0] - 1e-9)
    return P[np.argsort(ang)].tolist()


def support_value(points, mu):
    return max(mu * p["R1"] + (1 - mu) * p["R2"] for p in points)


def main():
    base = load("baselines")
    rep = []
    S0 = Setup()
    try:
        spots = load("spot_values")
    except FileNotFoundError:
        spots = []
    spot = {(r["scenario"], r["feedback"], r["scheme"], r["D"], r["mu"]): r["value"]
            for r in spots if r.get("kind") != "dmin"}
    spot_dmin = {(r["scenario"], r["feedback"], r["scheme"]): r["value"]
                 for r in spots if r.get("kind") == "dmin"}

    def reg(scen, fb, key, D):
        return load(f"region_{scen}_{fb}_{key}_D{D}")["points"]

    # minimum distortions of the Gaussian designs (sweep and independent re-optimization)
    dmins_raw = {}
    for scen in ("common", "indep"):
        for fb in ("fb", "nf"):
            for key in ("new", "ref_exact", "ref"):
                try:
                    v = load(f"dmin_{scen}_{fb}_{key}")["dmin"]
                except FileNotFoundError:
                    v = float("nan")
                sd = spot_dmin.get((scen, fb == "fb", key))
                if sd is not None and np.isfinite(sd):
                    rep.append(f"[INFO] D_min {scen} {fb} {key}: sweep {v:.5f}, re-optimized {sd:.5f}")
                    v = min(v, sd)
                dmins_raw[(scen, fb, key)] = v
    # time sharing (TS) with power and distortion reallocation is contained in every scheme
    # (time-sharing variable inside U); its minimum distortion is D_min^QG(P1+P2)
    dmin_ts = dmin_p2p(S0.P1 + S0.P2, S0.Q, S0.N, S0.NT)
    dmins = {k: min(v, dmin_ts) for k, v in dmins_raw.items()}

    # sum rate versus D of each scheme, including time sharing (see csd.experiments.ts_envelope)
    ENV = {}
    for scen, fbs in (("common", ("fb", "nf")), ("indep", ("fb",))):
        ts_pts = [(p["D"], p["sum"]) for p in base[f"ts_{scen}"]] + [(dmin_ts, 0.0)]
        for fb in fbs:
            for key in ("new", "ref_exact", "ref"):
                pts = [(p["D"], p["raw"]) for p in load(f"curve_{scen}_{fb}_{key}")["points"]]
                pts += [(dmins_raw[(scen, fb, key)], 0.0)] + ts_pts
                if scen == "common":
                    pts.append((0.35, 2 * support_value(reg("common", fb, key, 0.35), 0.5)))
                    pts.append((0.35, 2 * spot.get(("common", fb == "fb", key, 0.35, 0.5), -np.inf)))
                else:
                    pts.append((0.30, 2 * support_value(reg("indep", fb, key, 0.3), 0.5)))
                    for D in (0.25, 0.30, 0.35):
                        pts.append((D, 2 * spot.get(("indep", fb == "fb", key, D, 0.5), -np.inf)))
                ENV[(scen, fb, key)] = ts_envelope(pts)

    # ---------------------------------------------------------------- Fig. 2
    fig, axs = plt.subplots(1, 2, figsize=(7.16, 2.25))
    for ax, fb in zip(axs, ("fb", "nf")):
        o = base["outer_region_common_D0.35"]
        ax.plot([0, o], [o, 0], **STY["outer"])
        for key in ("new", "ref_exact", "ref"):
            r = load(f"region_common_{fb}_{key}_D0.35")
            plot_region(ax, r["hull"], key)
        plot_region(ax, ts_hull(base["ts_region_common_D0.35"]), "ts")
        ax.set_xlim(0, 1.35); ax.set_ylim(0, 1.35)
        ax.set_xlabel(r"$R_2$ [bits/use]"); ax.set_ylabel(r"$R_1$ [bits/use]")
        ax.set_title(("(a) perfect feedback" if fb == "fb" else "(b) no feedback"), fontsize=8)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=6, fontsize=6.6, handlelength=2.2,
               columnspacing=1.1, handletextpad=0.5, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    fig.savefig(FIG / "region_common.pdf")
    fig.savefig(FIG / "region_common.png", dpi=200)
    plt.close(fig)

    # ---------------------------------------------------------------- Fig. 3
    fig, ax = plt.subplots(figsize=(3.45, 2.15))
    Do = np.linspace(base["dmin_outer_common"], 0.5, 300)
    ax.plot(Do, [outer_sum(Setup(scenario="common"), D) for D in Do], **STY["outer"])
    Dg = np.linspace(0.205, 0.5, 296)
    for key in ("new", "ref_exact", "ref"):
        for fb, alpha in (("fb", 1.0), ("nf", 0.55)):
            st = dict(STY[key]); st["alpha"] = alpha
            short = {"new": "CSD", "ref_exact": "Private-only", "ref": "Baseline"}[key]
            st["label"] = short + (" fb" if fb == "fb" else " no fb")
            if fb == "nf":
                st["lw"] = st.get("lw", 1.3) * 0.8
                st["marker"] = "o"; st["ms"] = 2.2; st["markevery"] = (5, 20)
            y = [ENV[("common", fb, key)](D) for D in Dg]
            ax.plot(Dg, [v if v > 1e-9 else np.nan for v in y], **st)
    ts = base["ts_common"]
    ax.plot([p["D"] for p in ts], [p["sum"] if np.isfinite(p["sum"]) else np.nan for p in ts], **STY["ts"])
    ax.plot([base["dmin_outer_common"]], [0], marker="v", color=STY["new"]["color"], ms=5, clip_on=False)
    ax.plot([dmin_ts], [0], marker="v", color=STY["ref_exact"]["color"], ms=5, clip_on=False)
    ax.set_xlabel(r"distortion $D$"); ax.set_ylabel(r"max $R_1+R_2$ [bits/use]")
    ax.set_xlim(0.21, 0.5); ax.set_ylim(0, 1.85)
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=6.0, handlelength=2.0,
               columnspacing=1.0, handletextpad=0.5, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.17, 1, 1))
    fig.savefig(FIG / "sumrate_common.pdf")
    fig.savefig(FIG / "sumrate_common.png", dpi=200)
    plt.close(fig)

    # ---------------------------------------------------------------- Fig. 4
    fig, axs = plt.subplots(1, 2, figsize=(3.5, 2.0))
    ax = axs[0]
    Do = np.linspace(base["dmin_outer_indep"], 0.5, 300)
    ax.plot(Do, [outer_sum(Setup(scenario="indep"), D) for D in Do], **STY["outer"])
    Dg4 = np.linspace(0.15, 0.5, 351)
    for key in ("new", "ref_exact", "ref"):
        y = [ENV[("indep", "fb", key)](D) for D in Dg4]
        ax.plot(Dg4, [v if v > 1e-9 else np.nan for v in y], **STY[key])
    ts = base["ts_indep"]
    ax.plot([p["D"] for p in ts], [p["sum"] if np.isfinite(p["sum"]) else np.nan for p in ts], **STY["ts"])
    ax.set_xlabel(r"$D$"); ax.set_ylabel(r"max $R_1+R_2$")
    ax.set_xlim(0.15, 0.5); ax.set_ylim(0, 1.7); ax.set_title("(a)", fontsize=7)
    ax.set_yticks([0, 0.5, 1.0, 1.5]); ax.set_xticks([0.2, 0.3, 0.4, 0.5])
    ax = axs[1]
    o = base["outer_region_indep_D0.3"]
    ax.plot([0, o], [o, 0], **STY["outer"])
    for key in ("new", "ref_exact", "ref"):
        r = load(f"region_indep_fb_{key}_D0.3")
        plot_region(ax, r["hull"], key)
    plot_region(ax, ts_hull(base["ts_region_indep_D0.3"]), "ts")
    ax.set_xlim(0, 1.25); ax.set_ylim(0, 1.25)
    ax.set_xlabel(r"$R_2$"); ax.set_ylabel(r"$R_1$"); ax.set_title(r"(b) $D=0.30$", fontsize=7)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=6.0, columnspacing=1.0,
               handletextpad=0.5, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.15, 1, 1))
    fig.savefig(FIG / "indep.pdf")
    fig.savefig(FIG / "indep.png", dpi=200)
    plt.close(fig)

    # ---------------------------------------------------------------- Fig. 5 (sensitivity)
    try:
        sens = load("sensitivity")
    except FileNotFoundError:
        sens = None
    if sens is not None:
        # time sharing is part of every scheme: take max(scheme, TS) at the same (P, N_T, D)
        _ts_cache = {}
        for r in sens:
            key_ts = (r["kind"], r["value"], r["D"])
            if key_ts not in _ts_cache:
                Sx = (Setup(P1=r["value"], P2=r["value"], scenario="common") if r["kind"] == "P"
                      else Setup(NT=r["value"], scenario="indep"))
                _ts_cache[key_ts] = 2 * ts_support(Sx, r["D"], 0.5)[0]
            r["ts"] = _ts_cache[key_ts]
            r["raw_sum"] = r["sum"]
            r["sum"] = max(r["sum"] if np.isfinite(r["sum"]) else -np.inf, r["ts"])
        fig, axs = plt.subplots(1, 2, figsize=(3.5, 1.9))
        ax = axs[0]
        Ps = sorted({r["value"] for r in sens if r["kind"] == "P"})
        for fb in (True, False):
            for key in ("new", "ref_exact"):
                ys = []
                for P in Ps:
                    rr = [r for r in sens if r["kind"] == "P" and r["value"] == P and r["feedback"] == fb
                          and r["scheme"] == key][0]
                    ys.append(max(rr["sum"], 0) / rr["outer"])
                st = dict(STY[key]); st["label"] = ("CSD" if key == "new" else "Private-only") + \
                    (" fb" if fb else " no fb")
                st["marker"] = "o" if fb else "s"; st["ms"] = 2.5
                if not fb:
                    st["alpha"] = 0.6
                ax.semilogx(Ps, ys, **st)
        ax.set_xlabel(r"$P_1=P_2$"); ax.set_ylabel(r"sum rate / outer bound")
        ax.set_ylim(0, 1.05)
        ax.set_title("(a) identical SI-T", fontsize=6.5)
        ax = axs[1]
        NTs = sorted({r["value"] for r in sens if r["kind"] == "NT"})
        for key, lab in (("new", "CSD"), ("ref_exact", "Private-only")):
            st = dict(STY[key]); st["label"] = lab
            ax.plot(NTs, [[r["sum"] for r in sens if r["kind"] == "NT" and r["value"] == nt
                           and r["scheme"] == key][0] for nt in NTs], marker="o", ms=2.5, **st)
        st = dict(STY["outer"]); st["label"] = "Outer bound"
        ax.plot(NTs, [[r["outer"] for r in sens if r["kind"] == "NT" and r["value"] == nt][0] for nt in NTs],
                **st)
        ax.set_xlabel(r"$N_T$"); ax.set_ylabel(r"max $R_1+R_2$")
        ax.set_title("(b) indep. sensors, fb", fontsize=6.5)
        ax.set_ylim(0, 1.45)
        h, l = axs[0].get_legend_handles_labels()
        h2, l2 = axs[1].get_legend_handles_labels()
        h.append(h2[-1]); l.append(l2[-1])          # outer bound of panel (b)
        fig.legend(h, l, loc="lower center", ncol=3, fontsize=6.0, handlelength=2.0,
                   columnspacing=1.0, bbox_to_anchor=(0.5, 0.0))
        fig.tight_layout(rect=(0, 0.18, 1, 1))
        fig.savefig(FIG / "sensitivity.pdf")
        fig.savefig(FIG / "sensitivity.png", dpi=200)
        plt.close(fig)
        for r in sens:
            if np.isfinite(r["sum"]) and np.isfinite(r["outer"]):
                rep.append(f"[{'OK' if r['sum'] <= r['outer'] + 1e-6 else 'FAIL'}] sensitivity outer>="
                           f"{r['scheme']} {r['kind']}={r['value']} fb={r['feedback']} "
                           f"({r['sum']:.4f} <= {r['outer']:.4f})")
        for kind in ("P", "NT"):
            for val in sorted({r["value"] for r in sens if r["kind"] == kind}):
                for fb in (True, False):
                    v = {r["scheme"]: r["sum"] for r in sens if r["kind"] == kind and r["value"] == val
                         and r["feedback"] == fb}
                    if len(v) == 2:
                        rep.append(f"[{'OK' if v['new'] >= v['ref_exact'] - 1e-4 else 'FAIL'}] sensitivity "
                                   f"CSD>=Private-only {kind}={val} fb={fb} ({v['new']:.4f} vs {v['ref_exact']:.4f})")

    # Corollary 2 check: no feedback, identical SI-T
    _cqg = cqg
    S0 = Setup(scenario="common", feedback=False)
    cnf = {k: {round(p["D"], 4): p["sum"] for p in load(f"curve_common_nf_{k}")["points"]}
           for k in ("new", "ref_exact")}
    for D in cnf["ref_exact"]:
        c_ref = _cqg(D, S0.P1 + S0.P2, S0.Q, S0.N, S0.NT)
        if np.isfinite(c_ref) and D < S0.Q * S0.N / (S0.Q + S0.N) - 1e-9:
            v = ENV[("common", "nf", "ref")](D)
            rep.append(f"[{'OK' if abs(v - c_ref) < 2e-3 else 'FAIL'}] Cor.2 Ref (with TS) nf sum "
                       f"== C_QG(D,P1+P2) D={D} ({v:.4f} vs {c_ref:.4f})")
    aa = np.linspace(0, 1, 401)
    for D, vref in cnf["ref_exact"].items():
        if D >= S0.Q * S0.N / (S0.Q + S0.N) - 1e-9:
            continue
        c_ref = _cqg(D, S0.P1 + S0.P2, S0.Q, S0.N, S0.NT)
        if np.isfinite(c_ref):
            rep.append(f"[{'OK' if abs(vref - c_ref) < 2e-3 else 'FAIL'}] Cor.2 Private-only nf sum == C_QG(D,P1+P2) "
                       f"D={D} ({vref:.4f} vs {c_ref:.4f})")
        rwz = 0.5 * max(0.0, np.log2(S0.Q**2 * S0.N**2 / ((S0.Q + S0.N) * (D*S0.Q*S0.N + D*S0.Q*S0.NT + D*S0.N*S0.NT - S0.Q*S0.N*S0.NT))))
        A1, A2 = np.meshgrid(aa, aa)
        F1 = 0.5 * np.log2(1 + (S0.P1 + S0.P2 + 2 * np.sqrt(A1 * A2 * S0.P1 * S0.P2)) / (S0.Q + S0.N)) - rwz
        F2 = 0.5 * np.log2(1 + ((1 - A1) * S0.P1 + (1 - A2) * S0.P2) * (S0.N - D) / S0.N**2)
        cf = float(np.max(np.minimum(F1, F2)))
        vn = cnf["new"][D]
        rep.append(f"[{'OK' if vn >= cf - 2e-3 else 'FAIL'}] Cor.2 CSD nf >= closed form D={D} ({vn:.4f} vs {cf:.4f})")
        if np.isfinite(c_ref):
            rep.append(f"[{'OK' if cf > c_ref else 'FAIL'}] Cor.2 strict D={D} ({cf:.4f} > {c_ref:.4f})")

    h61 = np.array(base["ref_choice61_hull"])
    ind = {(D, key): ENV[("indep", "fb", key)](D) for D in (0.25, 0.30, 0.35)
           for key in ("new", "ref_exact", "ref")}
    out_ind = {D: outer_sum(Setup(scenario="indep"), D) for D in (0.25, 0.30, 0.35)}

    # ---------------------------------------------------------------- checks
    def chk(name, ok, detail=""):
        rep.append(f"[{'OK' if ok else 'FAIL'}] {name} {detail}")

    for scen, fbs in (("common", ("fb", "nf")), ("indep", ("fb",))):
        outer = {round(p["D"], 6): p["sum"] for p in base[f"outer_{scen}"]}
        for fb in fbs:
            curves = {k: {round(p["D"], 6): p["sum"] for p in load(f"curve_{scen}_{fb}_{k}")["points"]}
                      for k in ("new", "ref_exact", "ref")}
            for D, v in curves["new"].items():
                o = outer[D]
                chk(f"outer>=CSD {scen} {fb} D={D}", (not np.isfinite(o) and v <= 0) or v <= o + 1e-6,
                    f"(CSD {v:.4f}, outer {o:.4f})")
                chk(f"CSD>=Private-only {scen} {fb} D={D}", v >= curves["ref_exact"][D] - 1e-4,
                    f"({v:.4f} vs {curves['ref_exact'][D]:.4f})")
                chk(f"Private-only>=Ref {scen} {fb} D={D}",
                    curves["ref_exact"][D] >= curves["ref"][D] - 1e-4,
                    f"({curves['ref_exact'][D]:.4f} vs {curves['ref'][D]:.4f})")
            D5 = max(curves["new"])
            chk(f"coincide at D={D5} {scen} {fb}",
                abs(curves["new"][D5] - curves["ref"][D5]) < 1e-3,
                f"({curves['new'][D5]:.4f}, {curves['ref_exact'][D5]:.4f}, {curves['ref'][D5]:.4f})")
    for scen, fbs in (("common", ("fb", "nf")), ("indep", ("fb",))):
        Sx = Setup(scenario=scen)
        for fb in fbs:
            okA = okB = okO = True
            for D in np.linspace(0.2, 0.5, 61):
                vn, ve, vc = (ENV[(scen, fb, k)](D) for k in ("new", "ref_exact", "ref"))
                o = outer_sum(Sx, D)
                okA &= vn >= ve - 1e-4 or ve == -np.inf
                okB &= ve >= vc - 1e-4 or vc == -np.inf
                okO &= (vn == -np.inf) or (np.isfinite(o) and vn <= o + 1e-6)
            chk(f"with TS: CSD>=Private-only on grid {scen} {fb}", okA)
            chk(f"with TS: Private-only>=Ref on grid {scen} {fb}", okB)
            chk(f"with TS: outer>=CSD on grid {scen} {fb}", okO)
    for scen, fb, D in (("common", "fb", 0.35), ("common", "nf", 0.35), ("indep", "fb", 0.3)):
        tsr = base[f"ts_region_{scen}_D{D}"]
        for key in ("new", "ref_exact", "ref"):
            pts = reg(scen, fb, key, D)
            ok = all(support_value(tsr, m) <= support_value(pts, m) + 1e-4 for m in np.linspace(0, 1, 21))
            chk(f"TS region inside {key} region {scen} {fb} D={D}", ok)
    chk("Dmin Ref (with TS) == D_min^QG(P1+P2) common",
        abs(dmins[("common", "fb", "ref")] - dmin_ts) < 1e-9, f"({dmins[('common','fb','ref')]:.5f})")
    chk("Dmin CSD common == outer", abs(dmins[("common", "fb", "new")] - base["dmin_outer_common"]) < 1e-4,
        f"({dmins[('common','fb','new')]:.5f} vs {base['dmin_outer_common']:.5f})")
    chk("Dmin Private-only common == incoherent", abs(dmins[("common", "fb", "ref_exact")] - base["dmin_incoherent_common"]) < 1e-4,
        f"({dmins[('common','fb','ref_exact')]:.5f} vs {base['dmin_incoherent_common']:.5f})")
    refpts = reg("common", "fb", "ref", 0.35)
    inside = all(m * x + (1 - m) * y <= support_value(refpts, m) + 1e-6
                 for (x, y) in h61 for m in np.linspace(0, 1, 101))
    chk("our reproduction of the curve of [R, Fig. 7] lies inside the optimized Ref region (fb, D=0.35)", inside)
    chk("Proposition 1: e_k < p_k under choice (61) of [R], max_k(e_k-p_k)<0", base["ref_choice61_max_margin_Bk_minus_pk"] < 0,
        f"({base['ref_choice61_max_margin_Bk_minus_pk']:.4f})")
    for D in (0.25, 0.30, 0.35):
        chk(f"indep outer>=CSD D={D}", ind[(D, "new")] <= out_ind[D] + 1e-6,
            f"(CSD {ind[(D,'new')]:.4f}, Private-only {ind[(D,'ref_exact')]:.4f}, Ref {ind[(D,'ref')]:.4f}, outer {out_ind[D]:.4f})")
    # robustness: spot values vs sweep values
    for fb, fbb in (("fb", True), ("nf", False)):
        for key in ("new", "ref_exact", "ref"):
            sw = 2 * support_value(reg("common", fb, key, 0.35), 0.5)
            sp = 2 * spot.get(("common", fbb, key, 0.35, 0.5), np.nan)
            chk(f"robustness common {fb} {key}", np.isnan(sp) or abs(sw - sp) < 2e-3,
                f"(sweep {sw:.4f}, re-opt {sp:.4f})")
    (RES / "consistency_report.txt").write_text("\n".join(rep) + "\n")
    print("\n".join(rep))


if __name__ == "__main__":
    main()
