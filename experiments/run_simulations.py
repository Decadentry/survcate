"""E1/E2: how often does the RMST-CATE pipeline signal heterogeneity, and is it right?

For each scenario and replicate: simulate a cohort in the paper's design, compute cross-fitted
AIPW RMST scores (Cox nuisances), out-of-fold random-forest DR-learner CATEs (5-fold x 3
repeats), and record the signals reported in applied papers (quartile calibration, RATE, BLP,
calibration test) together with the truth. An in-sample variant shows optimism. For the first
``--grf-reps`` replicates the same signals are computed from grf::causal_survival_forest.

Usage: python experiments/run_simulations.py --reps 100 --grf-reps 30 --workers 2
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from survcate import (  # noqa: E402
    SCENARIOS,
    dr_rmst_scores,
    group_calibration,
    heterogeneity_signals,
    insample_cate,
    oof_cate,
    simulate_cohort,
)

TAU = 60.0
SIM_KW: dict = {}


def _truth_by_group(tau_hat, theta):
    cal = group_calibration(tau_hat, theta, 4)
    return float(cal.estimate.iloc[0]), float(cal.estimate.iloc[-1])


def run_one(args):
    scenario, rep, do_grf = args
    seed = 10_000 * (list(SCENARIOS).index(scenario) + 1) + rep
    c = simulate_cohort(scenario=scenario, tau=TAU, seed=seed, **SIM_KW)
    t0 = time.time()
    d = dr_rmst_scores(c.x, c.w, c.time, c.event, TAU, n_folds=5, seed=seed)
    lo, hi = d.ate_ci()
    true_ate = float(c.theta.mean())
    row = {
        "scenario": scenario, "rep": rep, "seed": seed, "n_events": int(c.event.sum()),
        "n_events_tau": int(((c.event == 1) & (c.time <= TAU)).sum()), "treated": float(c.w.mean()),
        "true_ate": true_ate, "ate": d.ate, "ate_se": d.ate_se,
        "ate_covered": bool(lo <= true_ate <= hi), "ate_sig": bool(lo > 0 or hi < 0),
    }
    th = oof_cate(c.x, d.gamma, "rf", n_folds=5, n_repeats=3, seed=seed)
    sig = heterogeneity_signals(th, d.gamma, c.x, n_boot=200, seed=seed)
    row.update({f"oof_{k}": v for k, v in sig.items()})
    q1t, q4t = _truth_by_group(th, c.theta)
    row["oof_true_q1"], row["oof_true_q4"] = q1t, q4t
    row["oof_corr_true"] = float(np.corrcoef(th, c.theta)[0, 1]) if c.theta.std() > 0 else np.nan
    ins = insample_cate(c.x, d.gamma, "rf", seed=seed)
    sig_in = heterogeneity_signals(ins, d.gamma, c.x, n_boot=200, seed=seed)
    row.update({f"ins_{k}": v for k, v in sig_in.items() if not k.startswith("blp")})
    row["time_s"] = time.time() - t0
    if do_grf:
        with tempfile.TemporaryDirectory() as tmp:
            csv = os.path.join(tmp, "d.csv")
            c.frame().to_csv(csv, index=False)
            pre = os.path.join(tmp, "g")
            subprocess.run(
                ["Rscript", str(ROOT / "experiments/r/grf_csf.R"), csv, pre, str(TAU), str(seed),
                 "2000"], check=True, capture_output=True,
            )
            unit = pd.read_csv(pre + "_unit.csv")
            summ = pd.read_csv(pre + "_summary.csv").iloc[0]
            blpg = pd.read_csv(pre + "_blp.csv")
        gp, gs = unit["pred"].to_numpy(), unit["score"].to_numpy()
        gsig = heterogeneity_signals(gp, gs, c.x, n_boot=200, seed=seed)
        row.update({f"grf_{k}": v for k, v in gsig.items() if not k.startswith("blp")})
        row["grf_ate"], row["grf_ate_se"] = float(summ.ate), float(summ.ate_se)
        row["grf_ate_covered"] = bool(abs(summ.ate - true_ate) <= 1.96 * summ.ate_se)
        row["grf_rate_grf"], row["grf_rate_grf_se"] = float(summ.rate), float(summ.rate_se)
        row["grf_rate_grf_sig"] = bool(summ.rate - 1.96 * summ.rate_se > 0)
        row["grf_blp_any_sig"] = bool((blpg["p"].iloc[1:] < 0.05).any())
        row["grf_blp_n_sig"] = int((blpg["p"].iloc[1:] < 0.05).sum())
        q1t, q4t = _truth_by_group(gp, c.theta)
        row["grf_true_q1"], row["grf_true_q4"] = q1t, q4t
        row["grf_corr_true"] = float(np.corrcoef(gp, c.theta)[0, 1]) if c.theta.std() > 0 else np.nan
        row["grf_corr_ours"] = float(np.corrcoef(gp, th)[0, 1])
        row["ate_ours_minus_grf"] = d.ate - float(summ.ate)
    return row


def mcse_prop(p, n):
    return float(np.sqrt(p * (1 - p) / n)) if n else np.nan


def summarise(df: pd.DataFrame) -> dict:
    out = {}
    flags = ["ate_covered", "ate_sig", "oof_q1_harm_q4_benefit_pointwise", "oof_q1_harm_sig",
             "oof_q4_benefit_sig", "oof_q1_harm_and_q4_benefit_sig", "oof_rate_sig",
             "oof_blp_any_sig", "oof_calib_diff_sig", "ins_q1_harm_q4_benefit_pointwise",
             "ins_q1_harm_and_q4_benefit_sig", "ins_rate_sig", "ins_calib_diff_sig",
             "grf_ate_covered", "grf_q1_harm_q4_benefit_pointwise", "grf_q1_harm_and_q4_benefit_sig",
             "grf_rate_sig", "grf_rate_grf_sig", "grf_blp_any_sig", "grf_calib_diff_sig"]
    means = ["true_ate", "ate", "ate_se", "n_events", "n_events_tau", "treated", "oof_q1_est",
             "oof_q4_est", "oof_true_q1", "oof_true_q4", "oof_corr_true", "oof_pred_sd",
             "oof_blp_n_sig", "ins_q1_est", "ins_q4_est", "ins_pred_sd", "grf_ate", "grf_ate_se",
             "grf_q1_est", "grf_q4_est", "grf_true_q1", "grf_true_q4", "grf_corr_true",
             "grf_corr_ours", "grf_pred_sd", "grf_blp_n_sig", "ate_ours_minus_grf", "time_s"]
    for sc, g in df.groupby("scenario", sort=False):
        s = {"n_reps": int(len(g))}
        for f in flags:
            if f in g and g[f].notna().any():
                v = g[f].dropna().astype(bool)
                s[f] = {"rate": float(v.mean()), "mcse": mcse_prop(v.mean(), len(v)), "n": int(len(v))}
        for m in means:
            if m in g and g[m].notna().any():
                v = g[m].dropna()
                s[m] = {"mean": float(v.mean()), "sd": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
                        "n": int(len(v))}
        if "grf_ate" in g and g["grf_ate"].notna().sum() > 2:
            h = g.dropna(subset=["grf_ate"])
            s["corr_ate_ours_grf"] = float(np.corrcoef(h["ate"], h["grf_ate"])[0, 1])
        out[sc] = s
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=100)
    ap.add_argument("--grf-reps", type=int, default=30)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--scenarios", nargs="*", default=list(SCENARIOS))
    ap.add_argument("--out", default="results/simulation")
    ap.add_argument("--log-lambda", type=float, default=None, help="event-time scale (sensitivity)")
    ap.add_argument("--weibull-k", type=float, default=None, help="event-time shape (sensitivity)")
    a = ap.parse_args()
    if a.log_lambda is not None:
        SIM_KW["log_lambda"] = a.log_lambda
    if a.weibull_k is not None:
        SIM_KW["weibull_k"] = a.weibull_k
    tasks = [(sc, r, r < a.grf_reps) for r in range(a.reps) for sc in a.scenarios]
    rows = []
    out_csv = ROOT / f"{a.out}_reps.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with Pool(a.workers, initializer=SIM_KW.update, initargs=(dict(SIM_KW),)) as pool:
        for i, row in enumerate(pool.imap_unordered(run_one, tasks), 1):
            rows.append(row)
            if i % 20 == 0 or i == len(tasks):
                pd.DataFrame(rows).sort_values(["scenario", "rep"]).to_csv(out_csv, index=False)
                print(f"{i}/{len(tasks)} done", flush=True)
    df = pd.DataFrame(rows)
    df["scenario"] = pd.Categorical(df["scenario"], a.scenarios, ordered=True)
    df = df.sort_values(["scenario", "rep"])
    df.to_csv(out_csv, index=False)
    summ = {"design": {"n": 2466, "tau": TAU, "reps": a.reps, "grf_reps": a.grf_reps,
                       "scenarios": {k: SCENARIOS[k] for k in a.scenarios},
                       "nuisance": "Cox (ridge alpha 1, treatment interactions), 5-fold cross-fit",
                       "cate": "random forest DR-learner, 5-fold x 3 repeats out-of-fold",
                       "grf": "causal_survival_forest RMST, 2000 trees, OOB predictions",
                       "event_time_overrides": dict(SIM_KW)},
            "summary": summarise(df)}
    (ROOT / f"{a.out}.json").write_text(json.dumps(summ, indent=2))
    print(json.dumps(summ["summary"], indent=1)[:3000])


if __name__ == "__main__":
    main()
