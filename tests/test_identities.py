"""Identities used in the paper (Theorem 1 in 'rate minus Wyner-Ziv cost' form),
verified on the generic engine with random designs:

  (i)   A~_k  = A_k - I(C_k ; X_k S_k Z_k | U W1 W2 V0 X_kb S_kb Z_kb)
  (ii)  B~_k  = I(X_k ; V0 C X_kb V_kb Y | U W) - I(V_k ; S_k Z_k | U W X1 X2 V0 C V_kb Y)
  (iii) B~_12 = I(X1 X2 ; V0 C Y | U W)        - I(V1 V2 ; S1 Z1 S2 Z2 | U W X1 X2 V0 C Y)
  (iv)  B_U - c0 - c1 - c2 - p1 - p2 = I(X1 X2 ; Y) - I(V0 C V ; S1 S2 | U W X1 X2 Y)
  (v)   B~_12 <= B~_1 + B~_2
"""
import itertools

import numpy as np
import pytest

from csd.scenarios import Setup, _build_model, exponents_generic
from tests.test_closed_forms import random_design


@pytest.mark.parametrize("scenario,feedback",
                         list(itertools.product(["common", "indep"], [True, False])))
def test_wyner_ziv_forms(scenario, feedback):
    rng = np.random.default_rng(99)
    S = Setup(P1=5.0, P2=2.0, Q=1.3, N=0.7, NT=0.4, scenario=scenario, feedback=feedback)
    for _ in range(40):
        d = random_design(rng, scenario, feedback)
        e = exponents_generic(S, d)
        m, Sk, act = _build_model(S, d)
        m.define("U_", {"u": 1.0})
        L = lambda *ns: [n for n in ns if n in act]
        Z = ["Y"] if feedback else []
        U, W = ["U_"], ["W1", "W2"]
        V0, C, V = L("V0"), L("C1", "C2"), L("V1", "V2")
        for k in range(2):
            kb = 1 - k
            Ck, Vk, Vkb = L(f"C{k+1}"), L(f"V{k+1}"), L(f"V{kb+1}")
            Xk, Xkb = f"X{k+1}", f"X{kb+1}"
            if Ck:
                wz = m.mi(Ck, [Xk, Sk[k]] + Z, U + W + V0 + [Xkb, Sk[kb]] + Z)
                At = min(e["A"][k], e["A"][k] + e["E"][k] - e["c"][k])
                assert At == pytest.approx(e["A"][k] - wz, abs=1e-5)
            Bt = m.mi([Xk], V0 + C + [Xkb] + Vkb + ["Y"], U + W)
            if Vk:
                Bt -= m.mi(Vk, [Sk[k]] + Z, U + W + ["X1", "X2"] + V0 + C + Vkb + ["Y"])
            assert e["Bt"][k] == pytest.approx(Bt, abs=1e-5)
        Bt12 = m.mi(["X1", "X2"], V0 + C + ["Y"], U + W)
        if V:
            Bt12 -= m.mi(V, list(dict.fromkeys(Sk)) + Z, U + W + ["X1", "X2"] + V0 + C + ["Y"])
        assert e["Bt12"] == pytest.approx(Bt12, abs=1e-5)
        SU = m.mi(["X1", "X2"], ["Y"])
        if V0 + C + V:
            SU -= m.mi(V0 + C + V, list(dict.fromkeys(Sk)), U + W + ["X1", "X2", "Y"])
        assert e["SU"] == pytest.approx(SU, abs=1e-5)
        assert e["Bt12"] <= e["Bt"][0] + e["Bt"][1] + 1e-9
