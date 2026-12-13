---
title: "Text vs cohort — amendment v3.56: a severe sealed test of the corrected account and of a two-parameter pilot repair"
type: plan amendment
created: 2026-12-13
status: pre-registered (this file, gss_v356.py and v356-frozen-params.json are committed before any model call and before any answer to these items is read)
---

**Why.** An adversarial review of the mathematical account (`review-math-adversarial.md`) showed that the v3.55 hypotheses H74, H75 and H77 are passed by any calibrated forecaster that knows less than the truth, or are identities, and asked for a test whose predictions differ between rival accounts, with items as well as people as the resampling unit, an out-of-block quantitative prediction, and a method contribution. This amendment registers that test.

**Rival accounts.** (A) *Over-confident, uninformed reader* (the corrected account of Sections 3.10–3.11): item levels calibrated but uninformed (calibration slope a_cal ≈ 1), person deviations over-dispersed (b < 1). (B) *Calibrated, less-informed reader*: b = 1 (Proposition 2, Bayesian boundary). (C) *Systematic compression* (the withdrawn reading): forecast levels a shrunk copy of the truth, so a_cal ≈ 1/a_fwd, about 1.7–3 given past a_fwd of 0.3–0.6.

**Data.** GSS 2021–22 cohort and 14 persona attributes as v3.51/v3.52. Twelve GSS items never named in the project's code (checked by token search over all scripts; availability checked by counting non-missing answers only): natenviy, natcrimy, natdrugy, nataidy, colmslm, pillok, suicide1, polescap, discaff, immcrime, religinf, marblk (wordings and codes in `gss_v356.py`). GSS 2024 people with complete persona, permuted with `default_rng(5656)`: the first 800 are the sealed test, the next 400 a disjoint pilot pool.

**Models and calls.** The nine models through Adaption, one call per person and model (1,200 people, 10,800 calls), v3.51 prompt and parser; gate as before. COH: v3.41/v3.51 persona logistic regression fitted on the cohort, at manifest time.

**Frozen out-of-block parameter.** ρ̄ = 0.7501, the mean pairwise correlation of the nine models' within-item person deviations on the opened v3.55 items (`v356-frozen-params.json`).

**Resampling.** Two-way bootstrap: 1,000 resamples of items and of test people jointly (`default_rng(5656)`), percentile 95 % intervals.

**Hypotheses** (T = models passing the gate):
- **H81** (A or B): b's upper bound < 1 for at least T − 2 models. Under B it should fail.
- **H82** (A or C): the median single-model calibration slope a_cal lies in [0.75, 1.33]. Under C it should exceed 1.33.
- **H83** (Corollary 3, quantitative, out of block): the ensemble's calibration slope is within ±0.10 of K̄ / (s̄² (ρ̄ + (1 − ρ̄)/T)), with K̄ the mean single-model covariance of deviations with the answers, s̄ the mean single-model standard deviation of deviations, ρ̄ frozen above.
- **H84** (method): a two-parameter repair learned on 50 pilot people — per-item level offset plus one shrinkage λ = b̂ of the person deviations, both estimated on the pilot — has lower test Brier than the level-only repair on the same pilot, paired person-bootstrap upper bound < 0, for at least T − 2 models (40 pilot draws, `default_rng(5657)`).
- **H85** (method against a rival on the same people): the two-parameter-repaired ensemble beats the persona logistic regression fitted on the same 50 pilot people (upper bound < 0).
- **H86** (shared item errors beyond a common slope): the median pairwise correlation across tested models of the level errors after removing each model's own linear fit on the observed level exceeds 0.5.

**Order.** This file, `gss_v356.py` and `v356-frozen-params.json` → commit → model calls → gate and manifest commit → one run → report all outcomes in the main paper and Appendix D. No language arm in this amendment (not run).
