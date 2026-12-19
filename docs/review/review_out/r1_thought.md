THOUGHT:
Reading from the method side. The estimand is clear (an RMST difference given X), and the pipeline is standard: AIPCW pseudo-outcome, then an AIPW score, then a DR-learner with out-of-fold prediction. Choosing the RMST gives a bounded, interpretable target.
- Doubly robust claim: "unbiased if either the event or the censoring model is right (checked in the unit tests)". A unit test cannot establish unbiasedness. At most it shows a small empirical bias in one design. This should be reworded, or the test design (n, reps, tolerance) should be stated.
- Notation: the augmentation term mixes a sum over u with dLambda_C(u). Readers cannot tell whether this is a discrete-time approximation on a grid, or which grid.
- The definition of Delta ("event or tau observed") is fine, but G(Y~-) for the horizon-censored case needs a word of explanation.
- The simulation's nuisance models are Cox with treatment interactions, and the data come from Weibull PH, so the models are essentially correct. Double robustness is never exercised under misspecification. This is acknowledged, but it is the main reason to use AIPCW.
- The calibration test rejects 9% under the null (MC SE about 2.9pp; the 95% interval roughly includes 5%, but this is borderline). The note just reports the number and does not discuss anti-conservativeness.
- The RATE CI from a pairs bootstrap with fixed priorities ignores the uncertainty in estimating the priorities. Given the downward bias under the null, it is conservative here, but this is not shown in general.
- GBSG2: the grf RATE was -0.39 (SE 0.13), about 3 SE below zero. This is attributed to the "downward bias of out-of-fold priorities", but the simulated bias was -0.14 months (about 0.01 years). That explanation is not supported by the magnitude.
- The "IPCW transform" in GBSG2 is never defined in Methods. Is it an option in the software?
- The in-sample claim in the abstract ("every check significant") is backed only by RATE (100%) and the Q1/Q4 means. The calibration test and BLP in-sample rates are not tabulated.
Overall: a useful, honest software note with clear operating-characteristic results. The technical claims need tightening. Borderline accept for a Zenodo note.
