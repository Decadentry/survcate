"""CATE learners on doubly robust scores (DR-learner) with repeated out-of-fold prediction."""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

__all__ = ["make_learner", "oof_cate", "insample_cate"]


def make_learner(kind: str = "rf", seed: int = 0):
    """Second-stage regressor of the DR scores on covariates."""
    if kind == "rf":
        return RandomForestRegressor(
            n_estimators=200, min_samples_leaf=50, max_features=0.33, n_jobs=1, random_state=seed
        )
    if kind == "gbm":
        return GradientBoostingRegressor(
            n_estimators=150, max_depth=2, learning_rate=0.05, subsample=0.7, random_state=seed
        )
    if kind == "linear":
        return make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 4, 25)))
    raise ValueError("kind must be 'rf', 'gbm' or 'linear'")


def oof_cate(
    x: np.ndarray, gamma: np.ndarray, kind: str = "rf", n_folds: int = 5, n_repeats: int = 1,
    seed: int = 0,
) -> np.ndarray:
    """Out-of-fold CATE predictions, averaged over ``n_repeats`` random K-fold splits.

    Each subject's prediction comes only from models that never saw that subject's score.
    """
    x = np.asarray(x, float)
    gamma = np.asarray(gamma, float)
    preds = np.zeros((n_repeats, len(gamma)))
    for r in range(n_repeats):
        kf = KFold(n_folds, shuffle=True, random_state=seed + 1000 * r)
        for tr, te in kf.split(x):
            model = make_learner(kind, seed + r).fit(x[tr], gamma[tr])
            preds[r, te] = model.predict(x[te])
    return preds.mean(axis=0)


def insample_cate(x: np.ndarray, gamma: np.ndarray, kind: str = "rf", seed: int = 0) -> np.ndarray:
    """In-sample predictions (model fitted and evaluated on the same subjects).

    Provided only to show optimism: never use it for calibration or RATE.
    """
    return make_learner(kind, seed).fit(x, gamma).predict(x)
