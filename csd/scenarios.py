"""Gaussian evaluation of the achievable regions.

Two state-information structures are supported (both with the channel
Y = X1 + X2 + S + W, S ~ N(0,Q), W ~ N(0,N)):

* ``common``: S1 = S2 = S_T = S + W_T          (the example of the reference paper)
* ``indep`` : S_k = S + W_Tk, W_T1, W_T2 i.i.d. (two independent sensors)

Feedback is either perfect, Z1 = Z2 = Y, or absent.

A *design* fixes the Gaussian auxiliaries of the coding scheme:

  U ~ N(0,1),  W_k = sqrt(a_k P_k) U + sqrt(g_k P_k) T_k,  X_k = W_k + sqrt(b_k P_k) Q_k,
  V0  = S_T + E0                (common description,     precision pi0;   ``common`` only)
  C_k = S_k + E^c_k             (cooperative description, precision pic[k])
  V_k = S_k + E^p_k             (private description,     precision pip[k])

with a_k + g_k + b_k = 1 and all noises independent.  A precision of 0 means the
description is not used.

``exponents_fast`` evaluates every quantity of Theorem 1 in closed form;
``exponents_generic`` evaluates the *general* single-letter expressions of
Theorem 1 with the linear-Gaussian engine.  The test-suite checks that both agree.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from math import log2, sqrt

import numpy as np

from .gaussian import LinearGaussianModel

EPS = 1e-12


@dataclass(frozen=True)
class Setup:
    P1: float = 5.0
    P2: float = 5.0
    Q: float = 1.0
    N: float = 1.0
    NT: float = 0.3
    scenario: str = "common"      # "common" | "indep"
    feedback: bool = True


@dataclass
class Design:
    a: tuple = (0.0, 0.0)          # power on the common codeword U
    g: tuple = (0.0, 0.0)          # power on the cooperative codewords W_k
    b: tuple = (1.0, 1.0)          # power on the private layers
    pi0: float = 0.0               # common description precision
    pic: tuple = (0.0, 0.0)        # cooperative description precisions
    pip: tuple = (0.0, 0.0)        # private description precisions

    def P(self, k, S: Setup):
        return S.P1 if k == 0 else S.P2


def _h(x):
    return 0.5 * log2(x)


# --------------------------------------------------------------------------
#                        closed-form state posteriors
# --------------------------------------------------------------------------
class _CommonState:
    """All descriptions are noisy versions of S_T = S + W_T."""

    def __init__(self, S: Setup):
        self.S = S

    def var_ST(self, prec, with_y=False):
        S = self.S
        prior = (S.Q * S.N / (S.Q + S.N) + S.NT) if with_y else (S.Q + S.NT)
        return 1.0 / (1.0 / prior + prec)

    def var_S(self, prec, with_y=False):
        S = self.S
        J = 1.0 / S.Q + (1.0 / S.N if with_y else 0.0)
        if prec > EPS:
            J += 1.0 / (S.NT + 1.0 / prec)
        return 1.0 / J

    def I_desc(self, pi, prec_given, with_y=False):
        """I(V;S_T | descriptions with total precision prec_given [, S+W])."""
        if pi <= EPS:
            return 0.0
        return _h(1.0 + pi * self.var_ST(prec_given, with_y))


class _IndepState:
    """Descriptions of sensor k are noisy versions of S_k = S + W_Tk."""

    def __init__(self, S: Setup):
        self.S = S

    def _r(self, prec):           # information about S carried by one sensor's descriptions
        return 0.0 if prec <= EPS else 1.0 / (self.S.NT + 1.0 / prec)

    def var_S(self, prec1, prec2, with_y=False, extra=None):
        S = self.S
        J = 1.0 / S.Q + self._r(prec1) + self._r(prec2) + (1.0 / S.N if with_y else 0.0)
        if extra is not None:
            J += 1.0 / extra
        return 1.0 / J

    def var_Sk(self, k, prec_own, prec_other, with_y=False):
        """Var[S_k | own descriptions, other sensor's descriptions [, S+W]]."""
        S = self.S
        J = 1.0 / S.Q + self._r(prec_other) + (1.0 / S.N if with_y else 0.0)
        prior = 1.0 / J + S.NT
        return 1.0 / (1.0 / prior + prec_own)

    def I_desc(self, pi, prec_own, prec_other, with_y=False):
        if pi <= EPS:
            return 0.0
        return _h(1.0 + pi * self.var_Sk(0, prec_own, prec_other, with_y))

    def I_all_given_y(self, prec1, prec2):
        """I(all descriptions ; S1,S2 | S+W)."""
        S = self.S
        if prec1 <= EPS and prec2 <= EPS:
            return 0.0
        vA = S.Q * S.N / (S.Q + S.N)
        val = 0.0
        if prec1 > EPS and prec2 > EPS:
            a1, a2 = S.NT + 1 / prec1, S.NT + 1 / prec2
            det = a1 * a2 + vA * (a1 + a2)
            val = _h(det * prec1 * prec2)
        else:
            p = prec1 if prec1 > EPS else prec2
            val = _h((vA + S.NT + 1 / p) * p)
        return val


# --------------------------------------------------------------------------
#                       Theorem 1, closed form (fast)
# --------------------------------------------------------------------------
def exponents_fast(S: Setup, d: Design) -> dict:
    P = (S.P1, S.P2)
    a, g, b = d.a, d.g, d.b
    vSk = S.Q * S.NT / (S.Q + S.NT)                      # Var[S | S_kbar]
    A = [(_h(1 + g[k] * P[k] / (b[k] * P[k] + vSk + S.N)) if S.feedback else 0.0)
         for k in range(2)]
    I_X = _h(1 + (P[0] + P[1] + 2 * sqrt(max(a[0], 0) * P[0] * max(a[1], 0) * P[1]))
             / (S.Q + S.N))
    out = dict(A=A)
    if S.scenario == "common":
        st = _CommonState(S)
        pc, pp = d.pic, d.pip
        tot = d.pi0 + sum(pc) + sum(pp)
        c0 = _h(1 + d.pi0 * (S.Q + S.NT)) if d.pi0 > EPS else 0.0
        c = [st.I_desc(pc[k], d.pi0) for k in range(2)]
        p = [st.I_desc(pp[k], d.pi0 + pc[k]) for k in range(2)]
        E = list(c)                                        # partner knows S_T exactly
        base = d.pi0 + sum(pc)                             # V0 and C1,C2
        Bt = []
        for k in range(2):
            kb = 1 - k
            prec_kb = base + pp[kb]
            cap = _h(1 + b[k] * P[k] / (st.var_S(prec_kb) + S.N))
            Bt.append(cap - st.I_desc(pp[k], prec_kb, with_y=True))
        cap12 = _h(1 + (b[0] * P[0] + b[1] * P[1]) / (st.var_S(base) + S.N))
        wz12 = (_h(st.var_ST(base, True) / st.var_ST(base + sum(pp), True))
                if sum(pp) > EPS else 0.0)
        Bt12 = cap12 - wz12
        wz_all = _h(st.var_ST(0, True) / st.var_ST(tot, True)) if tot > EPS else 0.0
        SU = I_X - wz_all
        D = st.var_S(tot, with_y=True)
    else:
        st = _IndepState(S)
        pc, pp = d.pic, d.pip
        c0 = 0.0
        c = [(_h(1 + pc[k] * (S.Q + S.NT)) if pc[k] > EPS else 0.0) for k in range(2)]
        p = [(_h(1 + pp[k] / (1 / (S.Q + S.NT) + pc[k])) if pp[k] > EPS else 0.0)
             for k in range(2)]
        E = []
        for k in range(2):
            if pc[k] <= EPS or not S.feedback:
                E.append(0.0 if pc[k] <= EPS else
                         _h((S.Q + S.NT + 1 / pc[k]) /
                            (1 / (1 / S.Q + 1 / S.NT) + S.NT + 1 / pc[k])))
                continue
            vSO = 1.0 / (1 / S.Q + 1 / S.NT + 1 / (S.N + b[k] * P[k]))
            E.append(_h((S.Q + S.NT + 1 / pc[k]) / (vSO + S.NT + 1 / pc[k])))
        Bt = []
        for k in range(2):
            kb = 1 - k
            precs = [0.0, 0.0]
            precs[k] = pc[k]
            precs[kb] = pc[kb] + pp[kb]
            cap = _h(1 + b[k] * P[k] / (st.var_S(precs[0], precs[1]) + S.N))
            wz = 0.0
            if pp[k] > EPS:
                wz = _h(1 + pp[k] * st.var_Sk(k, pc[k], pc[kb] + pp[kb], with_y=True))
            Bt.append(cap - wz)
        cap12 = _h(1 + (b[0] * P[0] + b[1] * P[1]) / (st.var_S(pc[0], pc[1]) + S.N))
        wz1 = (_h(1 + pp[0] * st.var_Sk(0, pc[0], pc[1], with_y=True))
               if pp[0] > EPS else 0.0)
        wz2 = (_h(1 + pp[1] * st.var_Sk(1, pc[1], pc[0] + pp[0], with_y=True))
               if pp[1] > EPS else 0.0)
        Bt12 = cap12 - wz1 - wz2
        SU = I_X - st.I_all_given_y(pc[0] + pp[0], pc[1] + pp[1])
        D = st.var_S(pc[0] + pp[0], pc[1] + pp[1], with_y=True)
    out.update(E=E, c0=c0, c=c, p=p, Bt=Bt, Bt12=Bt12, SU=SU, D=D)
    return out


# --------------------------------------------------------------------------
#          Scheme of the reference [R] = Li et al., Thm. 4, with its own exponents
# --------------------------------------------------------------------------
def reference_fast(S: Setup, d: Design) -> dict:
    """Exponents of [R, eqs. (50), (52), (53)]: private descriptions only."""
    P = (S.P1, S.P2)
    a, g, b = d.a, d.g, d.b
    pp = d.pip
    vSk = S.Q * S.NT / (S.Q + S.NT)
    A = [(_h(1 + g[k] * P[k] / (b[k] * P[k] + vSk + S.N)) if S.feedback else 0.0)
         for k in range(2)]
    I_X = _h(1 + (P[0] + P[1] + 2 * sqrt(max(a[0], 0) * P[0] * max(a[1], 0) * P[1]))
             / (S.Q + S.N))
    if S.scenario == "common":
        st = _CommonState(S)
        vS = lambda prec: st.var_S(prec)
        vs_k = [vS(pp[1]), vS(pp[0])]          # Var[S | V_kbar]
        vs12 = vS(pp[0] + pp[1])
        p = [(_h(1 + pp[k] * (S.Q + S.NT)) if pp[k] > EPS else 0.0) for k in range(2)]
        D = st.var_S(pp[0] + pp[1], with_y=True)
    else:
        st = _IndepState(S)
        vs_k = [st.var_S(0.0, pp[1]), st.var_S(pp[0], 0.0)]
        vs12 = st.var_S(pp[0], pp[1])
        p = [(_h(1 + pp[k] * (S.Q + S.NT)) if pp[k] > EPS else 0.0) for k in range(2)]
        D = st.var_S(pp[0], pp[1], with_y=True)
    B = [_h(1 + b[k] * P[k] / (vs_k[k] + S.N)) + _h((vs_k[k] + S.N) / (vs12 + S.N))
         for k in range(2)]
    B12 = _h(1 + (b[0] * P[0] + b[1] * P[1]) / (S.Q + S.N)) + _h((S.Q + S.N) / (vs12 + S.N))
    B0 = I_X + _h((S.Q + S.N) / (vs12 + S.N))
    return dict(A=A, p=p, B=B, B12=B12, B0=B0, D=D)


# --------------------------------------------------------------------------
#                                  pentagons
# --------------------------------------------------------------------------
def pentagon_new(e: dict, d: Design, tol=1e-12):
    """Region of Theorem 1 for one design: (feasible, r1, r2, s)."""
    At = []
    for k in range(2):
        if d.pic[k] > EPS:
            At.append(min(e["A"][k], e["A"][k] + e["E"][k] - e["c"][k]))
        else:
            At.append(e["A"][k])
    Bt, Bt12 = e["Bt"], e["Bt12"]
    feas = (min(At) >= -tol and min(Bt) >= -tol and Bt12 >= -tol)
    # {0<=R''_k<Bt_k, R''_1+R''_2<Bt12} has singleton rank min(Bt_k, Bt12) (Bt12 can be < Bt_k)
    r1, r2 = At[0] + min(Bt[0], Bt12), At[1] + min(Bt[1], Bt12)
    # e["SU"] = I_U - c0 - c1 - c2 - p1 - p2 (description costs already subtracted)
    s = min(At[0] + At[1] + min(Bt12, Bt[0] + Bt[1]), e["SU"])
    feas = feas and s >= -tol
    return feas, r1, r2, s


def pentagon_reference(e: dict, bounds_only=False, tol=1e-12):
    """Region of [R, Thm. 4] for one design, with the exponents of [R]: (feasible, r1, r2, s).

    bounds_only=False : projection with non-negative split rates (Proposition 1 of the paper):
                        [R, eq. (50)] together with e_k >= p_k, e_12 >= p_1 + p_2 and
                        R_k < a_k + e_12 - p_1 - p_2.  This is the scheme labelled "Ref".
    bounds_only=True  : the four bounds of [R, eq. (50)] alone (used to reproduce the curve
                        plotted in [R, Fig. 7] and as a diagnostic)
    """
    A, p, B, B12, B0 = e["A"], e["p"], e["B"], e["B12"], e["B0"]
    Bt = [B[0] - p[0], B[1] - p[1]]
    Bt12 = B12 - p[0] - p[1]
    if bounds_only:
        r1, r2 = A[0] + Bt[0], A[1] + Bt[1]
    else:
        # R''_kbar >= 0 also gives R''_k < e12 - p1 - p2 (bound (15) of the paper)
        r1, r2 = A[0] + min(Bt[0], Bt12), A[1] + min(Bt[1], Bt12)
    if bounds_only:
        s = min(A[0] + A[1] + Bt12, B0 - p[0] - p[1])
        feas = True
    else:
        s = min(A[0] + A[1] + min(Bt12, Bt[0] + Bt[1]), B0 - p[0] - p[1])
        feas = min(Bt) >= -tol and Bt12 >= -tol
    feas = feas and s >= -tol and r1 >= -tol and r2 >= -tol
    return feas, r1, r2, s


# --------------------------------------------------------------------------
#             Theorem 1, general expressions on the generic engine
# --------------------------------------------------------------------------
def _build_model(S: Setup, d: Design):
    m = LinearGaussianModel()
    for n in ["s", "w", "u", "t1", "t2", "q1", "q2"]:
        m.basis(n)
    m.define("S", {"s": sqrt(S.Q)})
    if S.scenario == "common":
        m.basis("wT")
        m.define("ST", {"S": 1.0, "wT": sqrt(S.NT)})
        Sk = ["ST", "ST"]
    else:
        m.basis("wT1"); m.basis("wT2")
        m.define("S1", {"S": 1.0, "wT1": sqrt(S.NT)})
        m.define("S2", {"S": 1.0, "wT2": sqrt(S.NT)})
        Sk = ["S1", "S2"]
    P = (S.P1, S.P2)
    for k in range(2):
        a, g, b = (max(x, 1e-10) for x in (d.a[k], d.g[k], d.b[k]))
        m.define(f"W{k+1}", {"u": sqrt(a * P[k]), f"t{k+1}": sqrt(g * P[k])})
        m.define(f"X{k+1}", {f"W{k+1}": 1.0, f"q{k+1}": sqrt(b * P[k])})
    m.define("Y", {"X1": 1.0, "X2": 1.0, "S": 1.0, "w": sqrt(S.N)})
    act = {}
    if S.scenario == "common" and d.pi0 > EPS:
        m.basis("e0"); m.define("V0", {"ST": 1.0, "e0": 1 / sqrt(d.pi0)}); act["V0"] = True
    for k in range(2):
        if d.pic[k] > EPS:
            m.basis(f"ec{k+1}")
            m.define(f"C{k+1}", {Sk[k]: 1.0, f"ec{k+1}": 1 / sqrt(d.pic[k])})
            act[f"C{k+1}"] = True
        if d.pip[k] > EPS:
            m.basis(f"ep{k+1}")
            m.define(f"V{k+1}", {Sk[k]: 1.0, f"ep{k+1}": 1 / sqrt(d.pip[k])})
            act[f"V{k+1}"] = True
    return m, Sk, act


def exponents_generic(S: Setup, d: Design) -> dict:
    """Every exponent of Theorem 1 evaluated from its general definition."""
    m, Sk, act = _build_model(S, d)
    L = lambda *names: [n for n in names if (n in act or n[0] not in "VC")]
    Z = ["Y"] if S.feedback else []
    U, W = ["U_"], ["W1", "W2"]
    m.define("U_", {"u": 1.0})
    V0 = L("V0")
    C = L("C1", "C2")
    out = {}
    A, E, c, p, B = [], [], [], [], []
    for k in range(2):
        kb = 1 - k
        Wk, Wkb, Xk, Xkb = f"W{k+1}", f"W{kb+1}", f"X{k+1}", f"X{kb+1}"
        Ck, Ckb, Vk, Vkb = L(f"C{k+1}"), L(f"C{kb+1}"), L(f"V{k+1}"), L(f"V{kb+1}")
        A.append(m.mi([Wk], [Xkb, Sk[kb]] + Z, U + [Wkb]))
        E.append(m.mi(Ck, [Xkb, Sk[kb]] + Z, U + W + V0) if Ck else 0.0)
        c.append(m.mi(Ck, [Xk, Sk[k]] + Z, U + W + V0) if Ck else 0.0)
        p.append(m.mi(Vk, [Sk[k]] + Z, U + W + [Xk] + V0 + Ck) if Vk else 0.0)
        B.append(m.mi([Xk], V0 + C + [Xkb] + Vkb + ["Y"], U + W)
                 + (m.mi(Vk, Ckb + [Xkb] + Vkb + ["Y"], U + W + [Xk] + V0 + Ck) if Vk else 0.0))
    c0 = m.mi(V0, ["ST"], U + W) if V0 else 0.0
    V1, V2, C1, C2 = L("V1"), L("V2"), L("C1"), L("C2")
    B12 = (m.mi(["X1"], V0 + C + ["Y"], U + W)
           + m.mi(["X2"], V0 + C + ["Y", "X1"], U + W)
           + (m.mi(V1, C2 + ["Y", "X2"], U + W + ["X1"] + V0 + C1) if V1 else 0.0)
           + (m.mi(V2, C1 + ["Y", "X1"] + V1, U + W + ["X2"] + V0 + C2) if V2 else 0.0))
    allv = U + W + ["X1", "X2"] + V0 + C + V1 + V2
    gamma = ((m.mi(V0, ["X1", "X2"], U + W) if V0 else 0.0)
             + (m.mi(C, ["X1", "X2"], U + W + V0) if C else 0.0)
             + (m.mi(C1, C2, U + W + V0) if (C1 and C2) else 0.0)
             + (m.mi(V1, ["X2"] + C2, U + W + ["X1"] + V0 + C1) if V1 else 0.0)
             + (m.mi(V2, ["X1"] + C1 + V1, U + W + ["X2"] + V0 + C2) if V2 else 0.0))
    IU = m.mi(allv, ["Y"]) + gamma
    D = m.cond_var("S", ["Y", "X1", "X2"] + V0 + C + V1 + V2)
    Bt = [B[k] - p[k] for k in range(2)]
    Bt12 = B12 - p[0] - p[1]
    SU = IU - c0 - sum(c) - sum(p)
    out.update(A=A, E=E, c0=c0, c=c, p=p, Bt=Bt, Bt12=Bt12, SU=SU, D=D,
               B=B, B12=B12, IU=IU, Gamma=gamma)
    return out


def reference_generic(S: Setup, d: Design) -> dict:
    """Reference eq. (50) exponents, evaluated from their general definitions."""
    d2 = Design(a=d.a, g=d.g, b=d.b, pi0=0.0, pic=(0.0, 0.0), pip=d.pip)
    m, Sk, act = _build_model(S, d2)
    m.define("U_", {"u": 1.0})
    Z = ["Y"] if S.feedback else []
    L = lambda *names: [n for n in names if n in act]
    U, W = ["U_"], ["W1", "W2"]
    A, p, B = [], [], []
    for k in range(2):
        kb = 1 - k
        Wk, Wkb, Xk, Xkb = f"W{k+1}", f"W{kb+1}", f"X{k+1}", f"X{kb+1}"
        Vk, Vkb = L(f"V{k+1}"), L(f"V{kb+1}")
        A.append(m.mi([Wk], [Xkb, Sk[kb]] + Z, U + [Wkb]))
        p.append(m.mi(Vk, [Sk[k]] + Z, U + W + [Xk]) if Vk else 0.0)
        B.append(m.mi([Xk] + Vk, ["Y"], U + W + [Xkb] + Vkb))
    V = L("V1", "V2")
    B12 = m.mi(["X1", "X2"] + V, ["Y"], U + W)
    B0 = m.mi(U + W + ["X1", "X2"] + V, ["Y"])
    D = m.cond_var("S", ["Y", "X1", "X2"] + V)
    return dict(A=A, p=p, B=B, B12=B12, B0=B0, D=D)
