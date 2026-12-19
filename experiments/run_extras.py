"""Post hoc summaries (added after the pre-specified E1/E2 runs).

1. Oracle row: true CATE SD and the true mean effect in quartiles of the TRUE CATE
   (perfect ranking), per scenario, on the same simulated cohorts.
2. Like-for-like comparison with grf on the first 30 studies of each scenario.
3. Exact one-sided 95% upper bounds for 0% cells.
4. Design calibration under our assumptions: how often do estimates reach the size of those
   reported by Moharrami et al. (Q1 <= -1.47, Q4 >= +0.94 months; RATE >= 1.10)? Not like for
   like: the paper reports medians over 100 CV repetitions of per-split quartile estimates.
5. Null behaviour of out-of-fold priorities (mean Q4 - Q1 and RATE under no effect).
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from survcate import SCENARIOS, group_calibration, simulate_cohort  # noqa: E402


def exact_upper(k, n, level=0.95):
    from scipy.stats import beta

    return float(beta.ppf(level, k + 1, n - k)) if k < n else 1.0


def oracle(scenario, reps, kw):
    sds, q1, q4 = [], [], []
    for rep in range(reps):
        seed = 10_000 * (list(SCENARIOS).index(scenario) + 1) + rep
        c = simulate_cohort(scenario=scenario, tau=60.0, seed=seed, **kw)
        sds.append(c.theta.std())
        if c.theta.std() > 0:
            cal = group_calibration(c.theta, c.theta, 4)
            q1.append(cal.estimate.iloc[0])
            q4.append(cal.estimate.iloc[-1])
        else:
            q1.append(0.0)
            q4.append(0.0)
    return {"true_cate_sd": float(np.mean(sds)), "oracle_q1": float(np.mean(q1)),
            "oracle_q4": float(np.mean(q4))}


def summarise(path, kw):
    df = pd.read_csv(path)
    out = {}
    for sc, g in df.groupby("scenario", sort=False):
        n = len(g)
        e = {"n_reps": n, **oracle(sc, n, kw)}
        for col in ["oof_q1_harm_and_q4_benefit_sig", "oof_rate_sig", "oof_calib_diff_sig"]:
            k = int(g[col].astype(bool).sum())
            e[col] = {"k": k, "rate": k / n, "exact_upper95": exact_upper(k, n) if k == 0 else None}
        e["oof_blp_ge2_sig"] = float((g.oof_blp_n_sig >= 2).mean())
        e["per_covariate_blp_rate"] = float(g.oof_blp_n_sig.mean() / 20)
        e["oof_q4_minus_q1_mean"] = float(g.oof_q4_minus_q1.mean())
        e["oof_q4_minus_q1_se"] = float(g.oof_q4_minus_q1.std(ddof=1) / np.sqrt(n))
        e["oof_rate_mean"] = float(g.oof_rate.mean())
        e["oof_rate_se"] = float(g.oof_rate.std(ddof=1) / np.sqrt(n))
        e["design_calibration"] = {
            "q1_le_-1.47_and_q4_ge_0.94": float(((g.oof_q1_est <= -1.47) & (g.oof_q4_est >= 0.94)).mean()),
            "rate_ge_1.10": float((g.oof_rate >= 1.10).mean()),
        }
        if "grf_ate" in g and g.grf_ate.notna().any():
            gg = g.dropna(subset=["grf_ate"])
            m = len(gg)
            like = {"n": m}
            for ours, theirs in [("oof_rate_sig", "grf_rate_grf_sig"),
                                 ("oof_q1_harm_and_q4_benefit_sig", "grf_q1_harm_and_q4_benefit_sig"),
                                 ("oof_calib_diff_sig", "grf_calib_diff_sig"),
                                 ("oof_blp_any_sig", "grf_blp_any_sig")]:
                ko, kt = int(gg[ours].astype(bool).sum()), int(gg[theirs].astype(bool).sum())
                like[ours] = {"ours": ko / m, "grf": kt / m,
                              "grf_exact_upper95": exact_upper(kt, m) if kt == 0 else None}
            like["grf_q4_minus_q1_mean"] = float((gg.grf_q4_est - gg.grf_q1_est).mean())
            like["grf_q4_minus_q1_se"] = float((gg.grf_q4_est - gg.grf_q1_est).std(ddof=1) / np.sqrt(m))
            out_sc = like
            e["like_for_like_grf_first30"] = out_sc
        out[sc] = e
    return out


if __name__ == "__main__":
    res = {"reported_by_paper": {"q1_median": -1.47, "q4_median": 0.94, "rate": 1.10, "rate_lo": 0.04},
           "main": summarise(ROOT / "results/simulation_reps.csv", {})}
    early = ROOT / "results/simulation_early_reps.csv"
    if early.exists():
        res["early_events"] = summarise(early, {"log_lambda": -6.05, "weibull_k": 0.7})
    (ROOT / "results/extras.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=1))
