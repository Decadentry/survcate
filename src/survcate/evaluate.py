"""Evaluation of CATE estimates with doubly robust scores.

Calibration by predicted-effect groups, rank-weighted average treatment effects (RATE: AUTOC,
Qini), best linear projection (BLP) and the calibration test of Chernozhukov et al.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

__all__ = [
    "group_calibration",
    "toc_curve",
    "rate",
    "ols_hc3",
    "blp",
    "calibration_test",
    "heterogeneity_signals",
]


def group_calibration(tau_hat: np.ndarray, gamma: np.ndarray, n_groups: int = 4) -> pd.DataFrame:
    """Mean DR score (estimated effect) within groups of predicted CATE (Q1 = lowest)."""
    tau_hat = np.asarray(tau_hat, float)
    gamma = np.asarray(gamma, float)
    if len(tau_hat) < 2 * n_groups:
        raise ValueError(f"need at least {2 * n_groups} subjects for {n_groups} groups")
    ranks = np.argsort(np.argsort(tau_hat, kind="stable"), kind="stable")
    grp = (ranks * n_groups) // len(tau_hat)
    rows = []
    for g in range(n_groups):
        m = grp == g
        est = gamma[m].mean()
        se = gamma[m].std(ddof=1) / np.sqrt(m.sum())
        rows.append({
            "group": f"Q{g + 1}", "n": int(m.sum()), "mean_pred": float(tau_hat[m].mean()),
            "estimate": float(est), "se": float(se),
            "lo": float(est - 1.96 * se), "hi": float(est + 1.96 * se),
        })
    return pd.DataFrame(rows)


def toc_curve(priority: np.ndarray, gamma: np.ndarray) -> np.ndarray:
    """TOC(q_k), k = 1..n: mean score among the top-k by priority minus the overall mean.

    Units with tied priorities share the mean score of their tie group (so constant priorities
    give TOC = 0), as in grf.
    """
    priority = np.asarray(priority, float)
    gamma = np.asarray(gamma, float)
    order = np.argsort(-priority, kind="stable")
    p_sorted = priority[order]
    g_sorted = gamma[order]
    _, start, counts = np.unique(-p_sorted, return_index=True, return_counts=True)
    if len(counts) < len(p_sorted):
        sums = np.add.reduceat(g_sorted, start)
        g_sorted = np.repeat(sums / counts, counts)
    cum = np.cumsum(g_sorted) / np.arange(1, len(gamma) + 1)
    return cum - gamma.mean()


def _rate_point(priority, gamma, target):
    toc = toc_curve(priority, gamma)
    n = len(toc)
    q = np.arange(1, n + 1) / n
    if target == "AUTOC":
        return float(toc.mean())
    if target == "QINI":
        return float(np.mean(q * toc))
    raise ValueError("target must be 'AUTOC' or 'QINI'")


def rate(
    priority: np.ndarray, gamma: np.ndarray, target: str = "AUTOC", n_boot: int = 200, seed: int = 0
) -> dict:
    """Rank-weighted average treatment effect with a bootstrap standard error.

    The priorities must not have been fitted on the scores they are evaluated with
    (use out-of-fold or held-out predictions).
    """
    rng = np.random.default_rng(seed)
    priority = np.asarray(priority, float)
    gamma = np.asarray(gamma, float)
    est = _rate_point(priority, gamma, target)
    n = len(gamma)
    boots = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        boots[b] = _rate_point(priority[idx], gamma[idx], target)
    se = float(boots.std(ddof=1))
    z = est / se if se > 0 else np.nan
    return {
        "target": target, "estimate": est, "se": se, "lo": est - 1.96 * se, "hi": est + 1.96 * se,
        "p_one_sided": float(norm.sf(z)) if np.isfinite(z) else np.nan,
    }


def ols_hc3(y: np.ndarray, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """OLS coefficients and HC3 robust standard errors."""
    z = np.asarray(z, float)
    y = np.asarray(y, float)
    xtx_inv = np.linalg.pinv(z.T @ z)
    beta = xtx_inv @ z.T @ y
    resid = y - z @ beta
    h = np.einsum("ij,jk,ik->i", z, xtx_inv, z)
    w = resid**2 / np.clip(1 - h, 1e-8, None) ** 2
    cov = xtx_inv @ (z.T * w) @ z @ xtx_inv
    return beta, np.sqrt(np.diag(cov))


def blp(gamma: np.ndarray, x: np.ndarray, names: list[str] | None = None) -> pd.DataFrame:
    """Best linear projection of the CATE on covariates: OLS of DR scores on (1, X), HC3 SEs."""
    x = np.asarray(x, float)
    names = names or [f"x{j}" for j in range(x.shape[1])]
    if len(names) != x.shape[1]:
        raise ValueError("names must have one entry per column of x")
    z = np.column_stack([np.ones(len(x)), x])
    beta, se = ols_hc3(gamma, z)
    p = 2 * norm.sf(np.abs(beta / se))
    return pd.DataFrame({
        "term": ["(intercept)"] + list(names), "estimate": beta, "se": se,
        "lo": beta - 1.96 * se, "hi": beta + 1.96 * se, "p": p,
    })


def calibration_test(tau_hat: np.ndarray, gamma: np.ndarray) -> dict:
    """DR-score analogue of grf ``test_calibration``.

    Regresses the scores on the mean prediction and the differential prediction.

    A ``differential`` coefficient near 1 means the predicted heterogeneity is well calibrated;
    its one-sided p-value tests for any detectable heterogeneity.
    """
    tau_hat = np.asarray(tau_hat, float)
    tbar = tau_hat.mean()
    z = np.column_stack([np.full(len(tau_hat), tbar), tau_hat - tbar])
    beta, se = ols_hc3(gamma, z)
    zz = beta / se
    return {
        "mean_coef": float(beta[0]), "mean_se": float(se[0]),
        "diff_coef": float(beta[1]), "diff_se": float(se[1]),
        "p_mean": float(norm.sf(zz[0])), "p_diff": float(norm.sf(zz[1])),
    }


def heterogeneity_signals(tau_hat, gamma, x, alpha: float = 0.05, n_boot: int = 200, seed: int = 0):
    """Binary 'heterogeneity found' signals of the kinds reported in applied papers."""
    cal = group_calibration(tau_hat, gamma, 4)
    q1, q4 = cal.iloc[0], cal.iloc[-1]
    r = rate(tau_hat, gamma, "AUTOC", n_boot=n_boot, seed=seed)
    b = blp(gamma, x)
    ct = calibration_test(tau_hat, gamma)
    return {
        "q1_est": float(q1.estimate), "q4_est": float(q4.estimate),
        "q1_harm_sig": bool(q1.hi < 0), "q4_benefit_sig": bool(q4.lo > 0),
        "q1_harm_q4_benefit_pointwise": bool(q1.estimate < 0 < q4.estimate),
        "q1_harm_and_q4_benefit_sig": bool(q1.hi < 0 and q4.lo > 0),
        "q4_minus_q1": float(q4.estimate - q1.estimate),
        "rate": r["estimate"], "rate_lo": r["lo"], "rate_sig": bool(r["lo"] > 0),
        "blp_any_sig": bool((b["p"].iloc[1:] < alpha).any()),
        "blp_n_sig": int((b["p"].iloc[1:] < alpha).sum()),
        "calib_diff": ct["diff_coef"], "calib_diff_sig": bool(ct["p_diff"] < alpha),
        "pred_sd": float(np.std(tau_hat)),
    }
