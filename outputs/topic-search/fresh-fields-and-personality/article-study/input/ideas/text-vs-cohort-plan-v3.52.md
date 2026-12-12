---
title: "Text vs cohort — amendment v3.52: a sealed test of the level-corrected exchange rate"
type: plan-amendment
created: 2026-12-12
status: pre-registered; written before any model call and before any 2024 answer to these 12 items is read
version: v3.52
methodology: quantitative
---

# Amendment v3.52

**Why.** In v3.51 the registered ordering (partisan-gap N\* > individual N\* > marginal N\*) held for 9 of 9 models, but a post hoc re-analysis of the same data (`v351_reanalysis.py`), prompted by an adversarial review, showed that it reflects the models' level error: once each model's mean predicted distribution per item is reset to the answer distribution of the same N cohort people that the rival regression uses, its individual N\* rose to 184–1,202 and exceeded its gap N\* against a task-appropriate rival for all nine models. That reading was formed on opened data. This block tests it on items never read.

**Data.** As v3.51 (GSS 2021–22 cohort, 14 persona attributes, per-item non-missing answers), with 12 further GSS 2024 items never read in this project: helpnot, coneduc, contv, pornlaw, sexeduc, racdif1, racdif2, racdif3, racdif4, spkmslm, natcity, natenrgy (wordings and codes in `gss_v352.py`). Sealed test: 800 GSS 2024 people with complete persona, `default_rng(5353)`. Availability was checked by counting non-missing answers only.

**Models.** The nine open-weight models of v3.51 through Adaption, same settings and gate; ensemble9 descriptive.

**Analysis (fixed now, code `gss_v352.py run`).** Regression curve: persona logit (CV penalty) on N ∈ {20, 50, 100, 200, 400, 800, 1,600, 3,200} cohort people, 40 subsamples per size (`default_rng(5353)`), each fit scored separately. Level correction: shift a model's mean predicted distribution per item (over test people who answered) to the answer distribution of the same N subsample, clip at 10⁻⁶ and renormalise. Level-corrected individual N\* = the cohort size at which the regression on N people first has a lower mean Brier score than the model corrected with the same N people (log-linear interpolation; ≤ 20 and ≥ 3,200 censored). Gap N\* against the better of the logit and the raw Democrat-minus-Republican difference among the N people. Uncorrected individual N\* as in v3.51.

**Hypotheses (nine open-weight models).**
- **H63.** Level-corrected individual N\* exceeds gap N\* (best rival) for at least 7 of 9.
- **H64.** Level-corrected individual N\* is at least 100 for at least 7 of 9.
- **H65.** The level correction at least doubles individual N\* for at least 7 of 9.
- **H66 (inferential).** At N = 100, the model corrected with the level of the 100 people has a lower per-person Brier score than the regression on the same 100 people (averaged over the 40 subsamples), with the upper bound of the 95 % person-bootstrap interval (10,000 draws) below zero, for at least 7 of 9.

**Order.** This file and `gss_v352.py` → commit → model calls → gate and manifest commit → one run → report all outcomes.
