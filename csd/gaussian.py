"""Generic linear-Gaussian engine.

Every random variable is a linear combination of independent standard normal
basis components.  Mutual information terms are computed exactly from log-determinants
of covariance matrices.  This module is deliberately simple and slow; it is the
ground truth against which the fast closed-form evaluators in ``scenarios.py``
are tested (see ``tests/``).
"""
from __future__ import annotations

import numpy as np

LOG2 = np.log(2.0)


class LinearGaussianModel:
    def __init__(self) -> None:
        self._basis: list[str] = []
        self._rows: dict[str, dict[str, float]] = {}

    # ------------------------------------------------------------------ build
    def basis(self, name: str) -> str:
        """Create an independent N(0,1) component and an identical variable."""
        if name in self._basis:
            raise ValueError(f"basis {name} exists")
        self._basis.append(name)
        self._rows[name] = {name: 1.0}
        return name

    def define(self, name: str, terms: dict[str, float]) -> str:
        """Define ``name = sum(coef * var)`` over existing variables."""
        row: dict[str, float] = {}
        for var, coef in terms.items():
            for b, c in self._rows[var].items():
                row[b] = row.get(b, 0.0) + coef * c
        self._rows[name] = row
        return name

    # --------------------------------------------------------------- compute
    def _matrix(self, names) -> np.ndarray:
        idx = {b: i for i, b in enumerate(self._basis)}
        A = np.zeros((len(names), len(self._basis)))
        for r, n in enumerate(names):
            for b, c in self._rows[n].items():
                A[r, idx[b]] = c
        return A

    def cov(self, names) -> np.ndarray:
        A = self._matrix(list(names))
        return A @ A.T

    def _logdet(self, names) -> float:
        names = list(names)
        if not names:
            return 0.0
        sign, ld = np.linalg.slogdet(self.cov(names))
        if sign <= 0:
            raise np.linalg.LinAlgError(f"singular covariance for {names}")
        return ld

    def mi(self, A, B, C=()) -> float:
        """I(A;B|C) in bits for lists of variable names."""
        C = list(dict.fromkeys(C))
        A = [a for a in dict.fromkeys(A) if a not in C]
        B = [b for b in dict.fromkeys(B) if b not in C]
        if not A or not B:
            return 0.0
        if set(A) & set(B):
            raise ValueError("A and B overlap: infinite mutual information")
        val = (self._logdet(A + C) + self._logdet(B + C)
               - self._logdet(C) - self._logdet(A + B + C))
        return 0.5 * val / LOG2

    def cond_var(self, x: str, given) -> float:
        given = [g for g in dict.fromkeys(given) if g != x]
        S = self.cov([x] + given)
        if not given:
            return float(S[0, 0])
        Sxx, Sxg, Sgg = S[0, 0], S[0, 1:], S[1:, 1:]
        return float(Sxx - Sxg @ np.linalg.solve(Sgg, Sxg))
