"""Figures from results files (results/simulation_reps.csv, results/gbsg2.json)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "docs/figures"
FIG.mkdir(parents=True, exist_ok=True)
LABEL = {"no_effect": "No effect", "homogeneous": "Constant\nhazard ratio",
         "hte_null_ate": "Heterogeneous,\nnear-null ATE", "hte_strong": "Stronger\nheterogeneity"}


def fig_signals():
    df = pd.read_csv(ROOT / "results/simulation_reps.csv")
    order = [s for s in LABEL if s in set(df.scenario)]
    sigs = [("oof_q1_harm_and_q4_benefit_sig", "Q1 harm & Q4 benefit (both CIs exclude 0)"),
            ("oof_rate_sig", "RATE (AUTOC) CI > 0"),
            ("oof_calib_diff_sig", "Calibration test, p < 0.05"),
            ("oof_blp_any_sig", "BLP: any of 20 covariates p < 0.05"),
            ("ins_rate_sig", "RATE, in-sample priorities (optimistic)")]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    width = 0.8 / len(sigs)
    colors = ["#0E7C7B", "#17BEBB", "#7FB8B0", "#D4A373", "#B5525C"]
    for k, (col, lab) in enumerate(sigs):
        vals = [df.loc[df.scenario == s, col].astype(bool).mean() for s in order]
        ns = [df.loc[df.scenario == s, col].notna().sum() for s in order]
        err = [1.96 * np.sqrt(v * (1 - v) / n) for v, n in zip(vals, ns, strict=True)]
        ax.bar(np.arange(len(order)) + (k - len(sigs) / 2 + 0.5) * width, vals, width,
               yerr=err, label=lab, color=colors[k], capsize=2)
    ax.axhline(0.05, color="grey", lw=0.8, ls="--")
    ax.set_xticks(np.arange(len(order)), [LABEL[s] for s in order])
    ax.set_ylabel("Share of simulated studies")
    ax.set_ylim(0, 1.32)
    ax.set_yticks(np.linspace(0, 1, 6))
    ax.legend(fontsize=7.5, frameon=False, loc="upper center", ncol=2)
    ax.set_title("How often does the RMST-CATE pipeline report heterogeneity? (n = 2,466)", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "signals_by_scenario.png", dpi=200)
    plt.close(fig)


def fig_gbsg2():
    r = json.loads((ROOT / "results/gbsg2.json").read_text())
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    for k, (key, lab, c) in enumerate([("main", "survcate (DR-learner)", "#0E7C7B"),
                                        ("grf", "grf causal survival forest", "#D4A373")]):
        q = pd.DataFrame(r[key]["quartiles"])
        x = np.arange(4) + (k - 0.5) * 0.3
        ax.errorbar(x, q.estimate, yerr=[q.estimate - q.lo, q.hi - q.estimate], fmt="o",
                    color=c, label=lab, capsize=3)
    ax.axhline(r["ate"]["cox_aipcw"]["estimate"], color="grey", lw=0.8, ls="--", label="AIPW ATE")
    ax.axhline(0, color="black", lw=0.5)
    ax.set_xticks(range(4), ["Q1", "Q2", "Q3", "Q4"])
    ax.set_xlabel("Quartile of predicted CATE (out-of-fold / out-of-bag)")
    ax.set_ylabel("Mean AIPW score (years of RMST, 5 y)")
    ax.legend(fontsize=7.5, frameon=False)
    ax.set_title("GBSG2, hormonal therapy: quartile calibration", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "gbsg2_calibration.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    fig_signals()
    fig_gbsg2()
    print("figures written to", FIG)
