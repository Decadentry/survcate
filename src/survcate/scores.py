"""Cross-fitted doubly robust (AIPW) scores for the RMST difference."""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
from sklearn.model_selection import StratifiedKFold

from .nuisance import SurvivalModel, fit_propensity
from .rmst import aipcw_transform, ipcw_transform, rmst_from_curves

__all__ = ["DRScores", "dr_rmst_scores", "make_grid"]


@dataclass
class DRScores:
    """Per-subject doubly robust scores and nuisance predictions."""

    gamma: np.ndarray  # AIPW score for the RMST difference (treated minus control)
    mu1: np.ndarray  # predicted RMST under treatment
    mu0: np.ndarray  # predicted RMST under control
    ehat: np.ndarray  # propensity
    ystar: np.ndarray  # censoring-unbiased transformed outcome
    tau: float

    @property
    def ate(self) -> float:
        return float(np.mean(self.gamma))

    @property
    def ate_se(self) -> float:
        return float(np.std(self.gamma, ddof=1) / np.sqrt(len(self.gamma)))

    def ate_ci(self, level: float = 0.95) -> tuple[float, float]:
        from scipy.stats import norm

        z = norm.ppf(0.5 + level / 2)
        return float(self.ate - z * self.ate_se), float(self.ate + z * self.ate_se)


def make_grid(time: np.ndarray, tau: float) -> np.ndarray:
    """All distinct observed times below ``tau`` plus ``tau`` itself."""
    t = np.unique(np.asarray(time, float))
    t = t[(t > 0) & (t < tau)]
    return np.concatenate([t, [tau]])


def dr_rmst_scores(
    x: np.ndarray,
    w: np.ndarray,
    time: np.ndarray,
    event: np.ndarray,
    tau: float,
    n_folds: int = 5,
    surv_kind: str = "cox",
    cens_kind: str = "cox",
    transform: str = "aipcw",
    e_clip: float = 0.025,
    g_floor: float = 0.01,
    seed: int = 0,
) -> DRScores:
    """Cross-fitted AIPW scores Gamma_i for theta(x) = E[min(T(1),tau) - min(T(0),tau) | x].

    Gamma = mu1 - mu0 + W/e (Y* - mu1) - (1-W)/(1-e) (Y* - mu0), where Y* is a censoring
    unbiased transform of min(T, tau) (``"aipcw"`` default or ``"ipcw"``). All nuisance models
    are fitted on the other folds (cross-fitting), so mean(Gamma) is the AIPW ATE estimate.
    """
    x = np.asarray(x, float)
    w_raw = np.asarray(w, float)
    ev_raw = np.asarray(event, float)
    time = np.asarray(time, float)
    n = len(time)
    if x.ndim != 2:
        raise ValueError("x must be a 2-D array (subjects x covariates)")
    if not (len(w_raw) == len(ev_raw) == n == x.shape[0]):
        raise ValueError("x, w, time and event must have the same length")
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(time))):
        raise ValueError("x and time must be finite (impute missing values first)")
    if np.any(time < 0):
        raise ValueError("times must be non-negative")
    if not np.all(np.isin(w_raw, [0, 1])):
        raise ValueError("w must be binary 0/1")
    if not np.all(np.isin(ev_raw, [0, 1])):
        raise ValueError("event must be binary 0/1 (1 = event, 0 = censored)")
    w = w_raw.astype(int)
    event = ev_raw.astype(int)
    if tau <= 0 or tau > time.max():
        raise ValueError("tau must be positive and not beyond the largest observed time")
    for arm in (0, 1):
        m = w == arm
        if m.sum() < 2 * n_folds:
            raise ValueError(f"too few subjects in arm {arm} for {n_folds}-fold cross-fitting")
        if np.sum(m & (event == 1) & (time <= tau)) < 2:
            raise ValueError(f"fewer than 2 events before tau in arm {arm}; effect not estimable")
    grid = make_grid(time, tau)
    strat = w * 2 + event
    folds = StratifiedKFold(n_folds, shuffle=True, random_state=seed).split(x, strat)
    mu1 = np.empty(n)
    mu0 = np.empty(n)
    ehat = np.empty(n)
    ystar = np.empty(n)
    g_low = np.zeros(n, bool)
    for tr, te in folds:
        prop = fit_propensity(x[tr], w[tr])
        ehat[te] = np.clip(prop(x[te]), e_clip, 1 - e_clip)
        sm = SurvivalModel(kind=surv_kind, random_state=seed).fit(x[tr], w[tr], time[tr], event[tr])
        s1 = sm.predict_curves(x[te], 1.0, grid)
        s0 = sm.predict_curves(x[te], 0.0, grid)
        mu1[te] = rmst_from_curves(s1, grid, tau)
        mu0[te] = rmst_from_curves(s0, grid, tau)
        cm = SurvivalModel(kind=cens_kind, random_state=seed).fit(
            x[tr], w[tr], time[tr], 1 - event[tr]
        )
        g_obs = cm.predict_curves(x[te], w[te], grid)
        g_low[te] = g_obs[:, -1] < g_floor
        s_obs = np.where(w[te][:, None] == 1, s1, s0)
        if transform == "aipcw":
            ystar[te] = aipcw_transform(time[te], event[te], s_obs, g_obs, grid, tau, g_floor)
        elif transform == "ipcw":
            ystar[te] = ipcw_transform(time[te], event[te], g_obs, grid, tau, g_floor)
        else:
            raise ValueError("transform must be 'aipcw' or 'ipcw'")
    if np.mean(g_low) > 0.05:
        warnings.warn(
            f"censoring survival G(tau|x) is below {g_floor} for {100 * np.mean(g_low):.0f}% of "
            "subjects; consider a shorter tau", stacklevel=2,
        )
    mu_w = np.where(w == 1, mu1, mu0)
    weight = np.where(w == 1, 1 / ehat, -1 / (1 - ehat))
    gamma = mu1 - mu0 + weight * (ystar - mu_w)
    return DRScores(gamma=gamma, mu1=mu1, mu0=mu0, ehat=ehat, ystar=ystar, tau=float(tau))
