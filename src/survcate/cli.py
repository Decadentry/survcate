"""Command line interface: ``survcate analyze``, ``survcate simulate`` and ``survcate demo``."""

from __future__ import annotations

import argparse
import json
import math
import sys

import numpy as np
import pandas as pd

from . import __version__
from .cate import oof_cate
from .evaluate import blp, calibration_test, group_calibration, rate
from .scores import dr_rmst_scores

NOTE = "survcate is for research and education only; it is not a medical device."


def _clean(obj):
    """Replace NaN/inf by None so that the printed JSON is valid."""
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_clean(v) for v in obj]
    if isinstance(obj, float | np.floating) and not math.isfinite(float(obj)):
        return None
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    return obj


def _analyze_arrays(x, w, time, event, names, tau, folds, repeats, learner, seed, n_boot):
    d = dr_rmst_scores(x, w, time, event, tau, n_folds=folds, seed=seed)
    th = oof_cate(x, d.gamma, learner, n_folds=folds, n_repeats=repeats, seed=seed)
    lo, hi = d.ate_ci()
    return {
        "n": int(len(time)), "events": int(np.sum(event)), "treated": int(np.sum(w)), "tau": tau,
        "ate": {"estimate": d.ate, "se": d.ate_se, "lo": lo, "hi": hi},
        "quartiles": group_calibration(th, d.gamma, 4).to_dict(orient="records"),
        "rate_autoc": rate(th, d.gamma, "AUTOC", n_boot=n_boot, seed=seed),
        "calibration_test": calibration_test(th, d.gamma),
        "blp": blp(d.gamma, x, names).to_dict(orient="records"),
        "note": NOTE,
    }


def _cmd_analyze(a) -> int:
    try:
        df = pd.read_csv(a.csv)
    except (OSError, pd.errors.ParserError, pd.errors.EmptyDataError) as e:
        print(f"error: cannot read {a.csv}: {e}", file=sys.stderr)
        return 2
    missing = [c for c in (a.time, a.event, a.treat) if c not in df.columns]
    if missing:
        print(f"error: columns not found: {', '.join(missing)}", file=sys.stderr)
        return 2
    skip = {a.time, a.event, a.treat, "true_rmst_diff", *(a.exclude or [])}
    covs = a.covariates or [c for c in df.columns if c not in skip]
    if not a.covariates:
        print(f"note: using {len(covs)} covariates: {', '.join(covs)}", file=sys.stderr)
    bad = [c for c in covs if c not in df.columns]
    if bad:
        print(f"error: covariates not found: {', '.join(bad)}", file=sys.stderr)
        return 2
    sub = df[[a.time, a.event, a.treat] + covs].dropna()
    if len(sub) < len(df):
        print(f"note: dropped {len(df) - len(sub)} rows with missing values", file=sys.stderr)
    try:
        x = sub[covs].to_numpy(float)
    except ValueError:
        print("error: covariates must be numeric (encode categories first)", file=sys.stderr)
        return 2
    try:
        res = _analyze_arrays(
            x, sub[a.treat].to_numpy(int), sub[a.time].to_numpy(float),
            sub[a.event].to_numpy(int), covs, a.tau, a.folds, a.repeats, a.learner, a.seed,
            a.n_boot,
        )
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    print(json.dumps(_clean(res), indent=2))
    return 0


def _cmd_simulate(a) -> int:
    from .simulate import simulate_cohort

    c = simulate_cohort(n=a.n, scenario=a.scenario, tau=a.tau, seed=a.seed)
    df = c.frame()
    if a.with_truth:
        df["true_rmst_diff"] = c.theta
    try:
        df.to_csv(a.out, index=False)
    except OSError as e:
        print(f"error: cannot write {a.out}: {e}", file=sys.stderr)
        return 2
    n_ev, n_tr = int(df.event.sum()), int(df.treat.sum())
    print(f"wrote {a.out}: n={len(df)}, events={n_ev}, treated={n_tr}")
    return 0


def _cmd_demo(a) -> int:
    from .data import load_gbsg2_arrays

    x, w, time, event, names = load_gbsg2_arrays()
    try:
        res = _analyze_arrays(x, w, time, event, names, a.tau, 5, a.repeats, "rf", a.seed,
                              a.n_boot)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    res["data"] = "GBSG2 (hormonal therapy vs none; time in years)"
    print(json.dumps(_clean(res), indent=2))
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="survcate", description=__doc__ + " " + NOTE)
    p.add_argument("--version", action="version", version=f"survcate {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)
    an = sub.add_parser("analyze", help="DR RMST scores, out-of-fold CATE and evaluation for a CSV")
    an.add_argument("csv")
    an.add_argument("--time", required=True)
    an.add_argument("--event", required=True, help="1 = event, 0 = censored")
    an.add_argument("--treat", required=True, help="1 = treated, 0 = control")
    an.add_argument("--tau", type=float, required=True, help="RMST horizon (same unit as time)")
    an.add_argument("--covariates", nargs="*", help="default: all other columns")
    an.add_argument("--exclude", nargs="*", help="columns to leave out (e.g. an id column)")
    an.add_argument("--folds", type=int, default=5)
    an.add_argument("--repeats", type=int, default=3)
    an.add_argument("--learner", choices=["rf", "gbm", "linear"], default="rf")
    an.add_argument("--n-boot", type=int, default=200)
    an.add_argument("--seed", type=int, default=0)
    an.set_defaults(func=_cmd_analyze)
    si = sub.add_parser("simulate", help="write a synthetic cohort in the paper-like design")
    si.add_argument("--scenario", default="no_effect",
                    choices=["no_effect", "homogeneous", "hte_null_ate", "hte_strong"])
    si.add_argument("--n", type=int, default=2466)
    si.add_argument("--tau", type=float, default=60.0)
    si.add_argument("--seed", type=int, default=0)
    si.add_argument("--with-truth", action="store_true", help="add the true RMST difference")
    si.add_argument("--out", default="simulated_cohort.csv")
    si.set_defaults(func=_cmd_simulate)
    de = sub.add_parser("demo", help="analysis of the public GBSG2 data (hormonal therapy)")
    de.add_argument("--tau", type=float, default=5.0)
    de.add_argument("--repeats", type=int, default=5)
    de.add_argument("--n-boot", type=int, default=200)
    de.add_argument("--seed", type=int, default=0)
    de.set_defaults(func=_cmd_demo)
    a = p.parse_args(argv)
    if getattr(a, "folds", 5) < 2 or getattr(a, "repeats", 1) < 1:
        p.error("--folds must be >= 2 and --repeats >= 1")
    if getattr(a, "n_boot", 2) < 2:
        p.error("--n-boot must be >= 2")
    if a.cmd == "simulate" and (a.n < 50 or a.tau <= 0):
        p.error("--n must be >= 50 and --tau > 0")
    return a.func(a)


if __name__ == "__main__":
    raise SystemExit(main())
