THOUGHT:
Starting from the evidence. Table 1 is the core of the note: 4 scenarios x 100 studies.
- 100 studies gives MC SE up to 5pp. Power claims of 13% vs 21% are barely distinguishable (difference SE about 5.4pp).
- The grf comparison uses 30 studies only. "Similar rates" of 30% vs 33% and 10% vs 17% have SEs of about 8-9pp, so they are compatible with large differences. Paired analysis is needed (agreement per study).
- The text cites Fig. 1 for the grf/survcate ATE and CATE correlations, but Fig. 1 shows only survcate signal rates. This is a cross-reference error, or the figure is missing.
- The BLP 68% result is mostly arithmetic: 1-0.95^20 = 0.64. Presenting it as a finding is fine, but the obvious fix (Holm/BH or an omnibus test) is not evaluated, and the software note could report whether survcate offers it.
- The constant-HR scenario: the RATE 10% is labelled as a signal, but the true CATE SD is 0.54, so this is power, not a false positive. The figure groups it with the null visually.
- The post hoc earlier-event design is labelled as such. Good.
- Low correlation (0.21-0.31) between predicted and true CATE: a learner-tuning issue (min leaf 50, 200 trees) or an intrinsic one? There is no learner variation.
- The Q1/Q4 "harm and benefit" sign convention: which direction counts as benefit? Positive RMST difference = benefit, presumably. Should state it.
- There is no information on software runtime, test coverage, or supported Python versions, which a software note usually includes.
- The DOI placeholder XXXXXXX must be filled in.
Scores: a decent note. Its evidence is adequate for the main messages (the BLP multiplicity, in-sample optimism, low power), weaker for the grf equivalence claims.
