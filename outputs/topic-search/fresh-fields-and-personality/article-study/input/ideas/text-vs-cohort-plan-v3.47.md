---
title: "Text vs cohort — amendment v3.47: a second sealed test of the language-model correlation prior, on six unread GSS 2024 abortion items"
type: plan-amendment
created: 2026-12-12
status: pre-registered; written before any pair judgement and before any 2024 answer to these items is read
version: v3.47
methodology: quantitative
---

# Amendment v3.47

**Why.** The positive result of the paper — language-model item correlations used as a prior — has one sealed confirmation (H26, personality items) and one sealed failure (H30, GSS confidence in institutions, where partisan structure shifted). Reviewers asked for another sealed test. The paper's reading is that the prior helps where the correlation structure is stable and well known. The GSS abortion battery is such a block.

**Design.** Identical to v3.34 (`gss_prior.py`, reused verbatim through `gss_v347.py`): history items polviews, partyid, attend, god (2024 values of these were read as inputs before); targets abdefect, abnomore, abhlth, abpoor, abrape, absingle (1 = yes, 2 = no; never read for 2024). Cohort GSS 2021–22 with all ten items (1,161 people); sealed test GSS 2024 with all ten (651 people). Four models (Qwen3.5-397B, DeepSeek-V4-Flash, GLM-5.2, Gemma-4-31B) judge the correlation of each of the 45 item pairs (temperature 0); the prior is their mean, made positive semi-definite. At N ∈ {20, 50, 100} cohort people (200 subsamples each), the prior with κ chosen by cross-validation on {0.25, 0.5, 0.75, 1} is compared with the tuned ridge P4-CV, plus the descriptive rivals of v3.34.

**Hypothesis H56.** At N = 50 the language-model prior has lower MSE than P4-CV: confirmed if the 95 % upper bound of the median paired difference is below 0; refuted if the lower bound is above 0. Same rule as H26 and H30.

**Forecast.** H56 confirmed (structure of the abortion battery is stable and well documented).

**Order.** This file and `gss_v347.py` → commit → pair judgements → forecasts → manifest commit → one run → report.
