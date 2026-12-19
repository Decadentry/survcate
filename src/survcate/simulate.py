"""Simulated cohorts in a design like a retrospective pre-radiotherapy extraction study.

Twenty covariates (seven named clinical-type variables and thirteen noise variables), confounded
treatment (about one third treated), a rare event (about 7% observed) with Weibull proportional
hazards, covariate-dependent competing censoring (death) and administrative censoring. The
treatment log hazard ratio ``beta(x)`` depends on the scenario. Everything is synthetic.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

__all__ = ["SCENARIOS", "SimCohort", "simulate_cohort", "true_rmst_diff"]

NAMED = ["age", "male", "ecog1plus", "perio_grade34", "dose", "smoker", "diabetes"]
NAMES = NAMED + [f"noise{j}" for j in range(1, 14)]

# log hazard ratio of treatment in the "benefit group" (ecog1plus or perio_grade34) and others
SCENARIOS = {
    "no_effect": (0.0, 0.0),
    "homogeneous": (-0.5, -0.5),
    "hte_null_ate": (-1.0, 0.6),
    "hte_strong": (-1.6, 0.85),
}

WEIBULL_K = 1.2
LOG_LAMBDA = -8.3  # tuned: ~7% observed events, n = 2,466
ADMIN_RANGE = (48.0, 156.0)  # months of potential follow-up
DEATH_LOG_RATE = -5.3


@dataclass
class SimCohort:
    x: np.ndarray
    w: np.ndarray
    time: np.ndarray
    event: np.ndarray
    theta: np.ndarray  # true RMST difference (treated minus control) at tau
    names: list[str]
    tau: float
    scenario: str

    def frame(self) -> pd.DataFrame:
        df = pd.DataFrame(self.x, columns=self.names)
        df["treat"] = self.w
        df["time"] = self.time
        df["event"] = self.event
        return df


def _covariates(n: int, rng: np.random.Generator) -> np.ndarray:
    age = rng.normal(62, 10, n)
    male = rng.binomial(1, 0.75, n)
    ecog = rng.binomial(1, 0.30, n)
    perio = rng.binomial(1, 0.25, n)
    dose = rng.normal(65, 5, n)
    smoker = rng.binomial(1, 0.40, n)
    diab = rng.binomial(1, 0.15, n)
    cont = rng.normal(0, 1, (n, 7))
    binr = rng.binomial(1, 0.3, (n, 6))
    return np.column_stack([age, male, ecog, perio, dose, smoker, diab, cont, binr]).astype(float)


def _linear_predictor(x: np.ndarray) -> np.ndarray:
    age, _, ecog, perio, dose, smoker, diab = (x[:, j] for j in range(7))
    return (0.6 * perio + 0.12 * (dose - 65) + 0.4 * smoker + 0.3 * diab + 0.3 * ecog
            - 0.01 * (age - 62) + 0.15 * x[:, 7])


def _beta(x: np.ndarray, scenario: str) -> np.ndarray:
    b_grp, b_other = SCENARIOS[scenario]
    grp = (x[:, 2] == 1) | (x[:, 3] == 1)
    return np.where(grp, b_grp, b_other)


def true_rmst_diff(
    x: np.ndarray, scenario: str, tau: float, n_grid: int = 400,
    log_lambda: float = LOG_LAMBDA, weibull_k: float = WEIBULL_K,
) -> np.ndarray:
    """Exact (numerically integrated) RMST(tau) difference treated minus control for each x.

    The estimand treats death as censoring (independent given x): it is the RMST of the event
    time in a world without the competing death process.
    """
    t = np.linspace(0, tau, n_grid + 1)
    eta = _linear_predictor(x)
    b = _beta(x, scenario)
    lam = np.exp(log_lambda)
    h = lam * t[None, :] ** weibull_k
    s0 = np.exp(-h * np.exp(eta)[:, None])
    s1 = np.exp(-h * np.exp(eta + b)[:, None])
    return np.trapezoid(s1 - s0, t, axis=1)


def simulate_cohort(
    n: int = 2466, scenario: str = "no_effect", tau: float = 60.0, seed: int = 0,
    log_lambda: float = LOG_LAMBDA, weibull_k: float = WEIBULL_K,
) -> SimCohort:
    """Draw one synthetic cohort; ``theta`` holds the true individual RMST differences.

    The ``homogeneous`` scenario has a constant hazard ratio; its RMST difference still varies
    with baseline risk.
    """
    if scenario not in SCENARIOS:
        raise ValueError(f"unknown scenario {scenario!r}; choose from {sorted(SCENARIOS)}")
    rng = np.random.default_rng(seed)
    x = _covariates(n, rng)
    logit = (-1.25 + 0.9 * x[:, 3] + 0.4 * x[:, 5] + 0.3 * x[:, 2] + 0.02 * (x[:, 0] - 62)
             + 0.04 * (x[:, 4] - 65) + 0.2 * x[:, 8])
    w = rng.binomial(1, 1 / (1 + np.exp(-logit)))
    eta = _linear_predictor(x) + w * _beta(x, scenario)
    u = rng.random(n)
    t_event = (-np.log(u) / (np.exp(log_lambda) * np.exp(eta))) ** (1 / weibull_k)
    death_rate = np.exp(DEATH_LOG_RATE + 0.04 * (x[:, 0] - 62) + 0.6 * x[:, 2] + 0.3 * x[:, 5])
    t_death = rng.exponential(1 / death_rate)
    t_admin = rng.uniform(*ADMIN_RANGE, n)
    cens = np.minimum(t_death, t_admin)
    time = np.minimum(t_event, cens)
    event = (t_event <= cens).astype(int)
    theta = true_rmst_diff(x, scenario, tau, log_lambda=log_lambda, weibull_k=weibull_k)
    return SimCohort(x=x, w=w, time=time, event=event, theta=theta, names=list(NAMES), tau=tau,
                     scenario=scenario)
