"""Restricted mean survival time (RMST) helpers and censoring-unbiased transforms.

All survival curves are represented on a common, increasing time grid ``grid`` (shape ``(m,)``)
with values ``S[i, j] = P(T_i > grid[j] | x_i)`` (right-continuous step functions).
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "km_curve",
    "step_eval",
    "rmst_from_curves",
    "q_function",
    "aipcw_transform",
    "ipcw_transform",
]


def km_curve(time: np.ndarray, event: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Kaplan-Meier survival estimate evaluated (right-continuously) on ``grid``."""
    time = np.asarray(time, float)
    event = np.asarray(event, int)
    uniq = np.unique(time[event == 1])
    surv = 1.0
    vals = []
    for t in uniq:
        at_risk = np.sum(time >= t)
        d = np.sum((time == t) & (event == 1))
        surv *= 1.0 - d / at_risk if at_risk > 0 else 1.0
        vals.append(surv)
    vals = np.asarray(vals)
    idx = np.searchsorted(uniq, grid, side="right") - 1
    out = np.ones_like(grid, dtype=float)
    out[idx >= 0] = vals[idx[idx >= 0]]
    return out


def step_eval(
    curves: np.ndarray, grid: np.ndarray, t: np.ndarray, left: bool = False
) -> np.ndarray:
    """Evaluate row ``i`` of right-continuous step curves at time ``t[i]``.

    With ``left=True`` the left limit ``S(t-)`` is returned. Before ``grid[0]`` the value is 1.
    """
    curves = np.atleast_2d(curves)
    t = np.asarray(t, float)
    side = "left" if left else "right"
    idx = np.searchsorted(grid, t, side=side) - 1
    out = np.ones(len(t))
    ok = idx >= 0
    rows = np.arange(len(t))[ok]
    out[ok] = curves[rows, idx[ok]]
    return out


def _cum_integral(curves: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """A[:, j] = integral_0^{grid[j]} S(u) du for right-continuous steps (S=1 before grid[0])."""
    curves = np.atleast_2d(curves)
    widths = np.diff(np.concatenate([[0.0], grid]))
    # on [grid[j-1], grid[j]) the curve equals S(grid[j-1]); before grid[0] it equals 1
    prev = np.concatenate([np.ones((curves.shape[0], 1)), curves[:, :-1]], axis=1)
    return np.cumsum(prev * widths, axis=1)


def rmst_from_curves(curves: np.ndarray, grid: np.ndarray, tau: float) -> np.ndarray:
    """RMST up to ``tau`` for each row of ``curves`` (``tau`` must be the last grid point)."""
    if not np.isclose(grid[-1], tau):
        raise ValueError("the last grid point must equal tau")
    return _cum_integral(curves, grid)[:, -1]


def q_function(curves: np.ndarray, grid: np.ndarray, tau: float) -> np.ndarray:
    """Q[i, j] = E[min(T, tau) | T > grid[j], x_i] = grid[j] + int_{grid[j]}^tau S / S(grid[j])."""
    a = _cum_integral(curves, grid)
    total = a[:, -1:]
    s = np.clip(curves, 1e-12, None)
    tail = total - a  # integral from grid[j] to tau
    q = grid[None, :] + tail / s
    return np.minimum(q, tau)


def ipcw_transform(
    time: np.ndarray, event: np.ndarray, g_curves: np.ndarray, grid: np.ndarray, tau: float,
    g_floor: float = 0.01,
) -> np.ndarray:
    """Inverse-probability-of-censoring weighted transform of ``min(T, tau)``."""
    time = np.asarray(time, float)
    event = np.asarray(event, int)
    ytil = np.minimum(time, tau)
    delta = ((event == 1) | (time >= tau)).astype(float)
    g_left = np.clip(step_eval(g_curves, grid, ytil, left=True), g_floor, None)
    return delta * ytil / g_left


def aipcw_transform(
    time: np.ndarray,
    event: np.ndarray,
    s_curves: np.ndarray,
    g_curves: np.ndarray,
    grid: np.ndarray,
    tau: float,
    g_floor: float = 0.01,
) -> np.ndarray:
    """Augmented IPCW (censoring doubly robust) transform of ``min(T, tau)``.

    Y* = D Ytil / G(Ytil-) + (1 - D) Q(Ytil) / G(Ytil)
         - sum over grid points u at risk of Q(u) / G(u) dLambda_C(u)

    where ``D`` = 1 if the event was observed or follow-up reached ``tau``; ``S`` is the
    conditional survival of the event time and ``G`` that of the censoring time (both given
    covariates and treatment). With no censoring (G = 1) it reduces to ``min(T, tau)``.
    Its conditional mean equals the true RMST if either ``S`` or ``G`` is correct.
    """
    time = np.asarray(time, float)
    event = np.asarray(event, int)
    n = len(time)
    ytil = np.minimum(time, tau)
    delta = ((event == 1) | (time >= tau)).astype(float)
    g = np.clip(np.atleast_2d(g_curves), g_floor, None)
    q = q_function(s_curves, grid, tau)
    g_prev = np.concatenate([np.ones((n, 1)), g[:, :-1]], axis=1)
    dlam = np.clip(1.0 - g / g_prev, 0.0, 1.0)
    # at risk of censoring at grid[j]: censored subjects u <= Ytil, others u < Ytil
    at_risk = np.where(
        (delta == 1)[:, None], grid[None, :] < ytil[:, None], grid[None, :] <= ytil[:, None]
    )
    comp = np.sum(at_risk * q / g * dlam, axis=1)
    g_left = np.clip(step_eval(g, grid, ytil, left=True), g_floor, None)
    g_at = np.clip(step_eval(g, grid, ytil, left=False), g_floor, None)
    q_at = step_eval(q, grid, ytil, left=False)
    # Q at a censoring time before the first grid point: E[min(T,tau)] from time 0
    first = ytil < grid[0]
    if np.any(first):
        q_at[first] = rmst_from_curves(s_curves[first], grid, tau)
    return delta * ytil / g_left + (1 - delta) * q_at / g_at - comp
