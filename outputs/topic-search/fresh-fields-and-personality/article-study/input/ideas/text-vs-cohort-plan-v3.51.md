---
title: "Text vs cohort — amendment v3.51: a sealed test that a model's exchange rate depends on the task"
type: plan-amendment
created: 2026-12-12
status: pre-registered; written before any model call and before any 2024 answer to these 12 items is read
version: v3.51
methodology: quantitative
---

# Amendment v3.51

**Why.** After the erratum of 2026-12-12 (exchange rates scored one regression fit at a time), an exploratory re-scoring of three opened surveys (`task_nstar.py`) found that a model's exchange rate N\* depends on what the synthetic answers are used for: the N\* for the Democrat-minus-Republican difference exceeded the N\* for individual prediction in 21 of 22 model-survey pairs, the N\* for the overall answer distribution was the lowest, and the ranking of models by individual N\* and by partisan-gap N\* agreed only weakly (Spearman 0.33–0.40). That pattern was found on opened data. This block tests it on items this project has never read.

**Data.** GSS cumulative file (as v3.33). Cohort: GSS 2021–22 with the 14 persona attributes (per-item non-missing answers). Sealed test: 800 GSS 2024 people with complete persona, drawn with `default_rng(5151)`; each item is scored on the test people who answered it. Twelve items never read in 2024 by this project: helppoor, helpsick, helpblk, eqwlth, affrmact, wrkwayup, confinan, conclerg, xmarsex, premarsx, spanking, letin1a (wordings and codes in `gss_v351.py`; codes outside the substantive options are missing). Item availability was checked by counting non-missing answers only. The loader refuses the 2024 answers until this block's manifest is committed.

**Models.** The nine open-weight models of v3.41/v3.44 through Adaption (temperature 0, no reasoning, probability per option, seeds 0/1/2 only to retry an unparseable answer); their mean (ensemble9). Gate: no missing call and ≤ 5 % invalid per model. No closed model (the ChatGPT website flagged automated use on 2026-12-12).

**Rival and curve.** COH, the persona logistic regression with a cross-validated penalty, fitted on the full cohort and on N ∈ {20, 50, 100, 200, 400, 800} cohort people (50 subsamples per size, `default_rng(5151)`); **each fit is scored separately and the task errors are averaged over fits**.

**Tasks.** individual = mean per-person Brier score over items; marginal = mean over items of the total variation distance between the mean predicted and the observed answer distribution in the test sample; gap = mean over items of the total-variation error of the Democrat-minus-Republican difference in answer distributions (party identification 0–2 vs 4–6); cells = size-weighted mean total variation distance within party (three groups) × ideology (three groups) cells with at least 10 test people. N\*_task = log-linear interpolation of the cohort size at which the curve's mean task error equals the model's; values at or below 20 are censored at 20, values beyond the full cohort at its size.

**Hypotheses (point estimates; the nine open-weight models).**
- **H60.** N\*_gap > N\*_individual for at least 7 of the 9 models.
- **H61.** N\*_marginal < N\*_individual for at least 7 of the 9 models (equal censored values count against).
- **H62.** The Spearman correlation between N\*_individual and N\*_gap across the nine models is below 0.5.
- Descriptive: N\*_cells; Spearman of individual with marginal and cells; ensemble; Brier minus COH for every model.

**Order.** This file and `gss_v351.py` → commit → model calls → gate and manifest commit → one run → report all outcomes, including failures.
