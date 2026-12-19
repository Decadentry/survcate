"""Public example data.

GBSG2 (German Breast Cancer Study Group 2; Schumacher et al. 1994) is loaded through the
scikit-survival loader (it ships with scikit-survival, originally from the R package TH.data).
It is not redistributed with survcate.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = ["load_gbsg2_arrays"]


def load_gbsg2_arrays():
    """Return (x, w, time_years, event, names) for GBSG2 with hormonal therapy as treatment."""
    from sksurv.datasets import load_gbsg2

    x, y = load_gbsg2()
    df = pd.DataFrame(x).copy()
    w = (df.pop("horTh").astype(str) == "yes").astype(int).to_numpy()
    df["menostat_post"] = (df.pop("menostat").astype(str) == "Post").astype(float)
    grade = df.pop("tgrade").astype(str)
    df["tgrade_II"] = (grade == "II").astype(float)
    df["tgrade_III"] = (grade == "III").astype(float)
    for col in ["pnodes", "progrec", "estrec"]:
        df[f"log1p_{col}"] = np.log1p(df.pop(col).astype(float))
    names = list(df.columns)
    time = np.asarray(y["time"], float) / 365.25
    event = np.asarray(y["cens"], int)
    return df.to_numpy(float), w, time, event, names
