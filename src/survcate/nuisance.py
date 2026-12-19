"""Nuisance models: propensity score, event-time survival and censoring survival."""

from __future__ import annotations

import warnings

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

__all__ = ["fit_propensity", "SurvivalModel"]


def fit_propensity(x: np.ndarray, w: np.ndarray, c: float = 1.0):
    """L2-penalised logistic regression for P(W=1 | X); returns a fitted predictor."""
    scaler = StandardScaler().fit(x)
    model = LogisticRegression(C=c, max_iter=2000).fit(scaler.transform(x), w)

    def predict(xnew: np.ndarray) -> np.ndarray:
        return model.predict_proba(scaler.transform(xnew))[:, 1]

    return predict


def _structured(time: np.ndarray, event: np.ndarray):
    from sksurv.util import Surv

    return Surv.from_arrays(event=np.asarray(event, bool), time=np.asarray(time, float))


class SurvivalModel:
    """Conditional survival P(T > t | x) from a Cox model (default) or a random survival forest.

    The design includes the treatment indicator and, for ``kind="cox"``, treatment-by-covariate
    interactions, so that arm-specific curves can be predicted by setting ``w``.
    """

    def __init__(self, kind: str = "cox", alpha: float = 1.0, interactions: bool = True,
                 n_estimators: int = 200, min_samples_leaf: int = 15, random_state: int = 0):
        if kind not in ("cox", "rsf"):
            raise ValueError("kind must be 'cox' or 'rsf'")
        self.kind = kind
        self.alpha = alpha
        self.interactions = interactions
        self.n_estimators = n_estimators
        self.min_samples_leaf = min_samples_leaf
        self.random_state = random_state

    def _design(self, x: np.ndarray, w: np.ndarray) -> np.ndarray:
        w = np.asarray(w, float)[:, None]
        if self.kind == "cox" and self.interactions:
            return np.hstack([x, w, x * w])
        return np.hstack([x, w])

    def fit(self, x: np.ndarray, w: np.ndarray, time: np.ndarray, event: np.ndarray):
        z = self._design(x, w)
        self.scaler_ = StandardScaler().fit(z)
        zs = self.scaler_.transform(z)
        y = _structured(time, event)
        if self.kind == "cox":
            from sksurv.linear_model import CoxPHSurvivalAnalysis

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                self.model_ = CoxPHSurvivalAnalysis(alpha=self.alpha, ties="breslow").fit(zs, y)
        else:
            from sksurv.ensemble import RandomSurvivalForest

            self.model_ = RandomSurvivalForest(
                n_estimators=self.n_estimators, min_samples_leaf=self.min_samples_leaf,
                max_features="sqrt", n_jobs=1, random_state=self.random_state,
            ).fit(zs, y)
        return self

    def predict_curves(self, x: np.ndarray, w: np.ndarray | float, grid: np.ndarray) -> np.ndarray:
        """Return S[i, j] = P(T > grid[j] | x_i, w_i)."""
        w = np.broadcast_to(np.asarray(w, float), (x.shape[0],))
        zs = self.scaler_.transform(self._design(x, w))
        if self.kind == "cox":
            h0 = self.model_.cum_baseline_hazard_
            base = h0(np.clip(grid, h0.x[0], h0.x[-1])) * (grid >= h0.x[0])
            risk = np.exp(self.model_.predict(zs))
            return np.exp(-np.outer(risk, base))
        fns = self.model_.predict_survival_function(zs, return_array=True)
        times = self.model_.unique_times_
        idx = np.searchsorted(times, grid, side="right") - 1
        out = np.ones((zs.shape[0], len(grid)))
        ok = idx >= 0
        out[:, ok] = fns[:, idx[ok]]
        return out
