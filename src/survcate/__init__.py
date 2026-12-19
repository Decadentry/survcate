"""survcate: honest evaluation of heterogeneous treatment effects on restricted mean survival time.

Research and education use only. Not a medical device.
"""

from .cate import insample_cate, oof_cate
from .evaluate import blp, calibration_test, group_calibration, heterogeneity_signals, rate
from .scores import DRScores, dr_rmst_scores
from .simulate import SCENARIOS, simulate_cohort, true_rmst_diff

__version__ = "1.0.0"

__all__ = [
    "DRScores", "dr_rmst_scores", "oof_cate", "insample_cate", "group_calibration", "rate", "blp",
    "calibration_test", "heterogeneity_signals", "simulate_cohort", "true_rmst_diff", "SCENARIOS",
]
