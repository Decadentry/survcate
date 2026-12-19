"""Censoring summary for GBSG2 at the 5-year horizon (post hoc, explains IPCW instability)."""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from survcate.data import load_gbsg2_arrays  # noqa: E402
from survcate.rmst import km_curve  # noqa: E402

x, w, time, event, names = load_gbsg2_arrays()
tau = 5.0
g = km_curve(time, 1 - event, np.array([tau - 1e-9]))[0]
out = {"censoring_km_at_5y_left": float(g), "censored_before_5y": int(((event == 0) & (time < tau)).sum()),
       "followed_beyond_5y": int((time > tau).sum()), "max_time_years": float(time.max())}
(ROOT / "results/gbsg2_censoring.json").write_text(json.dumps(out, indent=2))
print(out)
