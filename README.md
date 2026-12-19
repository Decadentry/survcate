# survcate

[![tests](https://github.com/Decadentry/survcate/actions/workflows/tests.yml/badge.svg)](https://github.com/Decadentry/survcate/actions/workflows/tests.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25428999.svg)](https://doi.org/10.5281/zenodo.25428999)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
![Python 3.10-3.12](https://img.shields.io/badge/python-3.10--3.12-blue)

**Honest evaluation of heterogeneous treatment effects on restricted mean survival time (RMST).**
("Honest" here means out-of-fold evaluation, not grf's honest splitting.) survcate computes cross-fitted doubly robust (AIPW) scores for an RMST difference under
confounding and censoring, fits out-of-fold CATE models on them, and runs the checks that applied
papers report (calibration by predicted-effect quartile, rank-weighted average treatment effect,
best linear projection, calibration test). A simulator shows how often each check signals
heterogeneity in a given design when the truth is known. It was motivated by Moharrami et al.,
*Estimating the Individualized Effect of Tooth Extraction before Radiotherapy on
Osteoradionecrosis Using Causal Machine Learning*, *J Dent Res* 2026;105(12):1564-1573,
[doi:10.1177/00220345261424748](https://doi.org/10.1177/00220345261424748).

> **Research and education use only.** Not a medical device and not for treatment decisions.
> survcate is independent work; it is not affiliated with or endorsed by the authors of the source
> paper and does not use their (non-public) patient data. Nothing here re-analyses or judges their
> results; the simulations describe a design like theirs, with assumptions that are ours.

## Why
Moharrami et al. studied 2,466 adults with head and neck cancer (810 with at least one extraction
before radiotherapy; 183 developed osteoradionecrosis). With a causal survival forest targeting
RMST at 60 months, the average effect was null (-0.26 months, 95% CI -0.68 to 0.17), while
calibration against AIPW scores gave median RMST differences of -1.47 months in the lowest predicted
quartile and +0.94 in the highest; the RATE was 1.10 (95% CI 0.04 to 2.15), and a best linear
projection named ECOG status and periodontal grade as effect modifiers. Such a pipeline has many
data-driven steps and a rare outcome. survcate asks a design-level question: **in a cohort of this
size, how often does each heterogeneity signal appear when the effect is the same for everyone,
and how often does it appear when heterogeneity is real?** The simulated cohorts share the paper's
size, treated share and horizon; event timing, covariates and effects are our assumptions.

## What it does
- `dr_rmst_scores`: cross-fitted AIPW scores for the RMST difference. The outcome min(T, tau) is
  replaced by an augmented inverse-probability-of-censoring (AIPCW) transform that is unbiased if
  either the event or the censoring model is right (IPCW also available). Nuisances: logistic
  propensity; Cox (with treatment interactions) or random survival forest for event and censoring.
- `oof_cate`: DR-learner CATEs (random forest, boosting or ridge) predicted out of fold and
  averaged over repeated K-fold splits; `insample_cate` exists only to show optimism.
- `group_calibration` (mean AIPW score per predicted quartile), `rate` (AUTOC / Qini with
  bootstrap CI), `blp` (HC3 standard errors), `calibration_test` (grf-style),
  `heterogeneity_signals` (all of them in one record). The calibration test is a DR-score analogue
  of grf's `test_calibration`, not the same regression.
- `simulate_cohort`: synthetic cohorts (n 2,466, ~33% treated, ~180 events in total, 20 covariates,
  covariate-dependent censoring by death and end of follow-up) with the true individual RMST
  differences. The estimand treats death as censoring (independent given covariates).
- `experiments/r/grf_csf.R`: the same checks with one `grf::causal_survival_forest` and its
  out-of-bag predictions, as a reference implementation (not the paper's repeated-CV pipeline).
- CLI: `survcate analyze | simulate | demo`.

## Quickstart
```bash
pip install "survcate @ git+https://github.com/Decadentry/survcate@v1.0.0"
survcate simulate --scenario hte_null_ate --out cohort.csv --seed 1
survcate analyze cohort.csv --time time --event event --treat treat --tau 60 --repeats 3
survcate demo                                  # GBSG2, hormonal therapy, RMST at 5 years (5 repeats)
```
```python
from survcate import simulate_cohort, dr_rmst_scores, oof_cate, heterogeneity_signals
c = simulate_cohort(scenario="no_effect", seed=1)            # effect is zero for everyone
d = dr_rmst_scores(c.x, c.w, c.time, c.event, tau=60.0)
cate = oof_cate(c.x, d.gamma, "rf", n_folds=5, n_repeats=3)
print(d.ate, d.ate_ci(), heterogeneity_signals(cate, d.gamma, c.x))
```
Input rows need a time, an event indicator (1 = event, 0 = censored), a 0/1 treatment and numeric
covariates (encode categories and impute first). `tau` must not exceed the largest observed time.

## Results
All numbers below are read from `results/simulation.json`, `results/extras.json`,
`results/simulation_early.json`, `results/gbsg2.json` and `results/gbsg2_censoring.json`.

**Simulation (E1/E2).** 100 synthetic studies per scenario (n 2,466; 168-195 events in total, of
which 107-128 before 60 months; 32.7% treated). Our pipeline ran in all studies, grf in the first 30.
Rates are shares of studies (Monte Carlo SE in percentage points in brackets; for 0 of 100 the
exact one-sided 95% upper bound is 3.0%).

| | No effect | Constant hazard ratio* | Heterogeneous, near-null ATE | Stronger heterogeneity |
|---|---|---|---|---|
| True ATE (months) | 0 | +0.70 | +0.11 | -0.05 |
| True CATE SD (months) | 0 | 0.54 | 1.54 | 2.16 |
| Oracle Q1 / Q4 (quartiles of the TRUE CATE) | 0 / 0 | +0.24 / +1.42 | -1.62 / +2.09 | -2.60 / +2.65 |
| True effect in PREDICTED Q1 / Q4 | 0 / 0 | +0.63 / +0.93 | -0.24 / +0.58 | -0.84 / +0.84 |
| ATE 95% CI covers truth | 95% (2.2) | 98% (1.4) | 95% (2.2) | 93% (2.6) |
| Q1 below 0 and Q4 above 0 (point estimates) | 21% (4.1) | 10% (3.0) | 39% (4.9) | 52% (5.0) |
| Q1 harm and Q4 benefit, both CIs exclude 0 (harm = negative RMST difference) | 0% | 0% | 0% | 4% (2.0) |
| RATE (AUTOC) 95% CI above 0 | 4% (2.0) | 10% (3.0) | 13% (3.4) | 21% (4.1) |
| Calibration test p < 0.05 | 9% (2.9) | 9% (2.9) | 19% (3.9) | 21% (4.1) |
| BLP: at least one of 20 covariates p < 0.05 | 68% (4.7) | 64% (4.8) | 96% (2.0) | 100% |
| BLP: at least two covariates p < 0.05 | 26% | 28% | 75% | 96% |
| In-sample random forest priorities: RATE CI above 0 | 100% | 100% | 100% | 100% |
| Correlation of predicted with true CATE | - | 0.23 | 0.21 | 0.31 |

\* Constant log hazard ratio -0.5; the RMST difference still varies with baseline risk, so some
"heterogeneity" signals in this column are true detections.

- **Error rates with no effect.** ATE coverage (95%), quartile harm/benefit (0%) and RATE (4%,
  nominal one-sided 2.5%) were close to nominal. The calibration test was anti-conservative
  (9% against 5%). Out-of-fold priorities were biased downward under the null (mean Q4 minus Q1
  -0.29 months, SE 0.15; mean RATE -0.14, SE 0.06), which makes RATE conservative.
- **BLP multiplicity.** Each covariate was falsely "significant" in 5.1% of no-effect studies, as
  expected; with 20 uncorrected tests at least one modifier appeared in 68% (close to 1 - 0.95^20 =
  64%) and at least two in 26%. Correct for the number of covariates tested.
- **Power is limited by ranking, not only by effect size.** In the near-null-ATE scenario the
  oracle quartiles (-1.62 / +2.09 months) were wide, but the learner ranked patients poorly
  (correlation 0.21 with the true CATE; true effect in the predicted quartiles -0.24 / +0.58), and
  the RATE CI excluded zero in 13% of studies (21% with stronger heterogeneity).
- **In-sample evaluation.** Random-forest priorities evaluated on the scores they were fitted to
  gave Q1 -7.5 and Q4 +7.0 months with no effect at all; the quartile, RATE and calibration checks
  were significant in 100% of studies (the BLP does not use priorities). Out-of-fold prediction, as used by Moharrami et al., and grf's
  out-of-bag predictions avoid this.
- **Agreement with grf (same first 30 studies; differences within Monte Carlo error, SE about 8-9 points).** ATE estimates correlated 0.96-0.98 (ours on
  average 0.06-0.13 months higher) and CATE predictions about 0.76. With stronger heterogeneity:
  RATE CI above 0 in 30% (survcate) vs 33% (grf); both quartile CIs significant 10% vs 17%. With no
  effect, 0 of 30 for both RATE and quartile signals (exact 95% upper bound 9.5%).
- **Sensitivity: earlier events (post hoc).** With event times shifted earlier (Weibull shape
  0.7; 190-205 events in total, 151-164 before 60 months), the no-effect rates were unchanged
  (RATE 4%, calibration test 9%, BLP at least one 64%; 100 studies). Signals became more frequent
  with heterogeneity, which here was also larger on the RMST scale (true CATE SD 2.36 and 3.32
  months): RATE CI above 0 in 19% (near-null ATE) and 41% (stronger); both quartile CIs
  significant in 0% and 8%; correlation with the true CATE 0.27 and 0.43
  (`results/simulation_early.json`).

![signals](docs/figures/signals_by_scenario.png)

**Public data (E3, GBSG2).** 686 women with node-positive breast cancer (246 with hormonal therapy,
299 recurrences or deaths); RMST at 5 years; hormonal therapy was not randomised in all centres, so
this is an observational illustration. AIPW ATE +0.40 years (95% CI 0.13 to 0.68) with Cox
nuisances, +0.46 (0.18 to 0.74) with random survival forests; grf +0.44 (SE 0.13). The IPCW
transform was unstable (Cox +0.61, -0.38 to 1.60; forests +1.24, 0.13 to 2.36): the censoring
survival just before 5 years was 0.36, 280 women were censored before 5 years and 121 were followed
beyond. Quartile estimates did not rise with predicted benefit (Q1 +0.54, Q4 +0.19 years; RATE
-0.19, 95% CI -0.45 to 0.07; grf RATE -0.39, SE 0.13). This matches the direction of the downward
bias of out-of-fold priorities seen under the null in the simulation, although that bias was
smaller there; no conclusion about hormonal-therapy heterogeneity is drawn. No BLP coefficient reached p < 0.05, which at n = 686 reflects low power rather than
absence of modification. Over 20 seeds of the whole pipeline the Q4 minus Q1 difference ranged from
-0.97 to +0.18 years with one repeat of 5-fold CV and from -0.68 to -0.01 with five repeats.

![gbsg2](docs/figures/gbsg2_calibration.png)

## Comparison with the source paper
survcate is not a re-analysis: the ORN cohort is private. It follows the paper's estimand (RMST
difference at 60 months), out-of-fold prediction, quartile calibration with AIPW scores, RATE and
BLP. Differences:
- CATE learner: a DR-learner (random forest on AIPW scores), not a causal survival forest.
- Nuisance models: logistic propensity and Cox (or random survival forest) event and censoring
  models; grf uses forest-based nuisances.
- Scores come from one 5-fold cross-fit; the paper averaged out-of-fold scores and predictions per
  patient over 100 repetitions of 5-fold CV. We use 3 repetitions for the CATE.
- Quartiles: formed once on averaged predictions and summarised by their mean AIPW score; the paper
  formed quartiles within each split and reported medians (-1.47 / +0.94 months). Our numbers are
  therefore not like-for-like comparisons with theirs.
- RATE CI: pairs bootstrap with fixed priorities; grf uses a half-sample bootstrap.
- grf reference: one forest with out-of-bag predictions, not the paper's repeated-CV pipeline.
- Simulation: covariates, effect modifiers, linear dose (the paper reports a nonlinear dose
  association with the effect), event timing and censoring are our assumptions.

## Limitations
- One design family with Cox-type nuisances that are close to the data-generating model;
  misspecified nuisances, competing-risk estimands and time-varying confounding were not studied.
  The estimand treats death as independent censoring given covariates.
- 100 studies per scenario (30 for grf) give Monte Carlo SEs of 2-5 percentage points (up to 9 for
  grf). The sensitivity design with earlier events used 100 studies per scenario, three scenarios and no grf.
- Numbers here should not be read as estimates for the ORN cohort.
- GBSG2 is an observational illustration; no clinical conclusion is drawn.
- Cross-fitting uses different folds for nuisances and CATE, so a subject's outcome can reach other
  subjects' scores through the nuisance models (mild; a three-way split would remove it).

## Intended use
Planning and checking analyses of heterogeneous treatment effects on time-to-event outcomes:
simulate the design, see which signals are trustworthy at the planned size, and report out-of-fold
checks. Not for clinical decision-making.

## Reproduce
```bash
pip install -e ".[dev]"
python -m pytest -q
# grf reference (optional): apt-get install r-base-core r-base-dev; Rscript -e 'install.packages("grf")'
python experiments/run_simulations.py --reps 100 --grf-reps 30 --workers 2   # ~60 min on 2 cores
python experiments/run_simulations.py --reps 100 --grf-reps 0 --scenarios no_effect hte_null_ate hte_strong \
    --log-lambda -6.05 --weibull-k 0.7 --out results/simulation_early                # sensitivity, earlier events
python experiments/run_extras.py                                             # post hoc summaries
python experiments/gbsg2_censoring.py
python experiments/run_gbsg2.py                                              # ~3 min
python experiments/make_figures.py
```

## How to cite
Cite the software (version DOI [10.5281/zenodo.25428999](https://doi.org/10.5281/zenodo.25428999); all versions [10.5281/zenodo.25428998](https://doi.org/10.5281/zenodo.25428998); see `CITATION.cff`) and the source paper:
Moharrami M, Watson E, Singhal S, Huang SH, Yao C, Hosni A, Quinonez C, Glogauer M. Estimating the
Individualized Effect of Tooth Extraction before Radiotherapy on Osteoradionecrosis Using Causal
Machine Learning. *J Dent Res* 2026;105(12):1564-1573. doi:10.1177/00220345261424748.
Methods: Cui et al. (causal survival forests, JRSS-B 2023, doi:10.1093/jrsssb/qkac001); Yadlowsky
et al. (RATE, JASA 2024, doi:10.1080/01621459.2024.2393466); Kennedy (DR-learner, EJS 2023,
doi:10.1214/23-EJS2157). GBSG2: Schumacher et al., J Clin Oncol 1994, doi:10.1200/JCO.1994.12.10.2086.
A short technical note is in `docs/technical_note.pdf` and on Zenodo: [10.5281/zenodo.25429030](https://doi.org/10.5281/zenodo.25429030).

## Acknowledgements
Motivated by the study of Moharrami, Glogauer and colleagues (University of Toronto / Princess
Margaret Cancer Centre). Reference implementation: the grf R package (Athey, Tibshirani, Wager and
contributors). Survival models: scikit-survival (Pölsterl).

MIT licence, © 2026 Hossein Boustani Hezarani / Decadentry.
