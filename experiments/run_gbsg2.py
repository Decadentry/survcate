"""E3: public-data demonstration on GBSG2 (hormonal therapy vs none; RMST at 5 years).

GBSG2 treatment was not randomised in all centres, so this is an observational illustration of
the workflow, not a clinical finding. Reports: AIPW ATE (Cox and RSF nuisances, AIPCW and IPCW),
grf causal_survival_forest reference, out-of-fold quartile calibration, RATE, calibration test,
BLP, and seed sensitivity of the quartile conclusions (1 vs 5 repeats of 5-fold CV).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from survcate import (  # noqa: E402
    blp,
    calibration_test,
    dr_rmst_scores,
    group_calibration,
    oof_cate,
    rate,
)
from survcate.data import load_gbsg2_arrays  # noqa: E402

TAU = 5.0


def main():
    x, w, time, event, names = load_gbsg2_arrays()
    out = {"data": {"n": int(len(time)), "events": int(event.sum()), "treated": int(w.sum()),
                    "events_by_tau": int(((event == 1) & (time <= TAU)).sum()), "tau_years": TAU,
                    "covariates": names}}
    ate = {}
    for sk in ["cox", "rsf"]:
        for tr in ["aipcw", "ipcw"]:
            d = dr_rmst_scores(x, w, time, event, TAU, n_folds=5, surv_kind=sk, cens_kind=sk,
                               transform=tr, seed=0)
            lo, hi = d.ate_ci()
            ate[f"{sk}_{tr}"] = {"estimate": d.ate, "se": d.ate_se, "lo": lo, "hi": hi}
    out["ate"] = ate
    # main analysis: Cox nuisances, AIPCW, RF DR-learner 5-fold x 5 repeats
    d = dr_rmst_scores(x, w, time, event, TAU, n_folds=5, seed=0)
    th = oof_cate(x, d.gamma, "rf", n_folds=5, n_repeats=5, seed=0)
    out["main"] = {
        "quartiles": group_calibration(th, d.gamma, 4).to_dict(orient="records"),
        "rate_autoc": rate(th, d.gamma, "AUTOC", n_boot=500, seed=0),
        "rate_qini": rate(th, d.gamma, "QINI", n_boot=500, seed=0),
        "calibration_test": calibration_test(th, d.gamma),
        "blp": blp(d.gamma, x, names).to_dict(orient="records"),
        "pred_sd": float(th.std()),
    }
    # seed sensitivity: quartile Q1/Q4 estimates across 20 seeds of the whole pipeline
    sens = []
    for seed in range(20):
        ds = dr_rmst_scores(x, w, time, event, TAU, n_folds=5, seed=100 + seed)
        for reps in (1, 5):
            t = oof_cate(x, ds.gamma, "rf", n_folds=5, n_repeats=reps, seed=100 + seed)
            cal = group_calibration(t, ds.gamma, 4)
            r = rate(t, ds.gamma, "AUTOC", n_boot=200, seed=seed)
            sens.append({"seed": seed, "repeats": reps, "ate": ds.ate,
                         "q1": float(cal.estimate.iloc[0]), "q4": float(cal.estimate.iloc[-1]),
                         "q1_hi": float(cal.hi.iloc[0]), "q4_lo": float(cal.lo.iloc[-1]),
                         "rate": r["estimate"], "rate_lo": r["lo"]})
    sdf = pd.DataFrame(sens)
    sdf.to_csv(ROOT / "results/gbsg2_seed_sensitivity.csv", index=False)
    summ = {}
    for reps, g in sdf.groupby("repeats"):
        summ[f"repeats_{reps}"] = {
            "ate_range": [float(g.ate.min()), float(g.ate.max())],
            "q1_range": [float(g.q1.min()), float(g.q1.max())],
            "q4_range": [float(g.q4.min()), float(g.q4.max())],
            "q4_minus_q1_range": [float((g.q4 - g.q1).min()), float((g.q4 - g.q1).max())],
            "share_q1_harm_q4_benefit_pointwise": float(((g.q1 < 0) & (g.q4 > 0)).mean()),
            "share_rate_sig": float((g.rate_lo > 0).mean()),
            "rate_range": [float(g.rate.min()), float(g.rate.max())],
        }
    out["seed_sensitivity"] = summ
    # grf reference
    with tempfile.TemporaryDirectory() as tmp:
        df = pd.DataFrame(x, columns=names)
        df["treat"], df["time"], df["event"] = w, time, event
        csv = os.path.join(tmp, "g.csv")
        df.to_csv(csv, index=False)
        pre = os.path.join(tmp, "g")
        subprocess.run(["Rscript", str(ROOT / "experiments/r/grf_csf.R"), csv, pre, str(TAU), "1",
                        "4000"], check=True, capture_output=True)
        unit = pd.read_csv(pre + "_unit.csv")
        s = pd.read_csv(pre + "_summary.csv").iloc[0]
        b = pd.read_csv(pre + "_blp.csv")
    gp, gs = unit.pred.to_numpy(), unit.score.to_numpy()
    out["grf"] = {
        "ate": float(s.ate), "ate_se": float(s.ate_se),
        "rate_autoc_grf": float(s.rate), "rate_autoc_grf_se": float(s.rate_se),
        "quartiles": group_calibration(gp, gs, 4).to_dict(orient="records"),
        "calibration_test": calibration_test(gp, gs),
        "blp": b.to_dict(orient="records"),
        "corr_pred_with_ours": float(np.corrcoef(gp, th)[0, 1]),
        "corr_scores_with_ours": float(np.corrcoef(gs, d.gamma)[0, 1]),
    }
    (ROOT / "results/gbsg2.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({k: out[k] for k in ["data", "ate", "seed_sensitivity"]}, indent=1))
    print(json.dumps(out["main"]["quartiles"], indent=1))
    print(json.dumps({k: v for k, v in out["grf"].items() if k != "blp"}, indent=1))


if __name__ == "__main__":
    main()
