---
title: "Text vs cohort — amendment v3.55: a sealed test of the conservative-noisy reader model on unread ANES 2024 items"
type: plan amendment
created: 2026-12-13
status: pre-registered (this file and anes_v355.py are committed before any model call and before any answer to these items is read)
---

**Why.** Post hoc analyses of eight sealed blocks (main paper Sections 3.10–3.11, Appendix E.0) suggested that language models read survey respondents as conservative, noisy readers: they under-weight the population base rate (population slope a < 1) and the individual evidence (weight β < 1 relative to a full-cohort regression), single models look over-confident about individuals because of noise (calibration slope b < 1), averaging removes the noise but not the compression, errors on items are shared across models, group differences are reproduced better than the overall level, and larger models compress less. These were found on opened data; this amendment tests them on items never read in this project.

**Data.** ANES 2024 (file of v3.41, same SHA-256), the same 800 sealed test people and 969 cohort people as v3.41 (split `default_rng(4141)`, persona of v3.41). Twelve pre-election items never read in this project (checked against every ANES variable named in the project's code): V241248 abortion 7-point self-placement (code 99 "haven't thought much" treated as missing), V241229 trust in the federal government, V241234 trust in other people, V241278x federal spending on highways, V241284x federal spending on the environment, V241285 approval of how colleges are run, V241290x DEI policies (7-point summary), V241366x government action on rising temperatures (7-point summary), V241369x paid parental leave (7-point summary), V241372x transgender bathroom use (7-point summary), V241375x ban on transgender girls in K-12 girls' sports (7-point summary), V241378x job-discrimination protection for gays and lesbians (4-point summary). Wording from the ANES 2024 codebook. Negative codes are missing.

**Models and calls.** The nine models of v3.53 through Adaption, one call per person and model with all twelve items (7,200 calls), temperature 0, JSON probabilities per option, up to three seeds for a valid parse. Gate as v3.53: no missing person, at most 5 % invalid; a model failing the gate is not tested and thresholds count tested models (T).

**Reference.** COH: the v3.41 persona logistic regression (`coh_fit`, penalty by 5-fold CV) fitted on the 969 cohort people for each item, read only after the manifest.

**Statistics** (`anes_v355.py`, function `stats`, `slopes`; as in Appendix E.0, Proposition 1): population slope a (least squares of the level errors μ_F − μ_Y on μ_Y over item-options, with intercept, a = 1 + slope); calibration slope b; evidence weight β = slope of the model's within-item deviation on COH's (pooled, person averages); boldness B = V(1 − b)²/J; compression C = (1 − a)² Σ(d − d̄)²/J; marginal slope (shares centred at uniform) and group slope (party × ideology cell means centred within item-option, cells with ≥ 15 test people). Confidence intervals: 1,000 bootstrap resamples of the 800 test people (`default_rng(5555)`), percentile 95 %. The ensemble is the mean of the tested models' probabilities.

**Hypotheses and decision rules** (all one run; all outcomes reported):
- **H74** population conservatism: a's bootstrap upper bound is below 1 for at least T − 1 of the T tested models.
- **H75** person conservatism: β's bootstrap upper bound is below 1 for at least T − 1 models.
- **H76** averaging removes noise: ensemble b ≥ median single-model b and ensemble B ≤ 0.5 × median single-model B.
- **H77** averaging keeps compression: ensemble C ≥ 0.8 × median single-model C.
- **H78** shared errors: median pairwise correlation across tested models of the item-option level errors μ_F − μ_Y exceeds 0.5.
- **H79** structure over level: for at least T − 2 models, group slope / COH's group slope exceeds marginal slope / COH's marginal slope.
- **H80** scale: in the four families (Qwen 397B vs 27B, GLM-5.2 vs 5.3-Flash, SEA-LION 397B vs Nemotron 120B, Gemma 31B vs 26B), the larger model has the larger a in at least (families tested − 1) families, with at least three families tested.

**Order.** This file and `anes_v355.py` → commit → model calls → gate and manifest commit → one run → report all outcomes, confirmed or refuted, in the main paper and Appendix D.
