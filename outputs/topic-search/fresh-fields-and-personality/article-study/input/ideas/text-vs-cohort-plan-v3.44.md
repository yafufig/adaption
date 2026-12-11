---
title: "Text vs cohort — amendment v3.44: a sealed test of the exchange rate N* on nine unread GSS 2024 spending items, with forecasts registered in advance"
type: plan-amendment
created: 2026-12-11
status: pre-registered; written before any model call and before any answer to these nine 2024 items is read
version: v3.44
methodology: quantitative
---

# Amendment v3.44

**Why.** The paper's most general quantity is the exchange rate N*: the number of surveyed people a cohort regression needs to match a language model. On ANES 2024 (v3.41, post hoc `anes-worth.json`) it ranged from ≤ 20 to 143 across nine open-weight models and was ≥ 969 for GPT-6.2. A top-venue reviewer asked for a result that is predicted, not only observed. This block forecasts N* before the data are opened, on survey items this project has not read.

**Data.** GSS cumulative file 1972–2024 (as in v3.33). Cohort: GSS 2021–2022. Sealed test: GSS 2024. Targets: nine national-spending items never read in 2024 by this project — natenvir, natheal, natcrime, nateduc, natarms, natrace, natfare, natspac, natdrug (too little / about right / too much). Persona: the 14 attributes of v3.33. Inclusion: all 14 persona attributes and all nine targets non-missing (missingness only): 2,713 cohort people, 1,208 test people. The loader refuses 2024 target values until this block's manifest is committed (`gss_v344.py check`: seal ok).

**Methods.** As v3.33: P1 (cohort marginals); COH (multinomial logistic regression per item on the one-hot persona, penalty by five-fold cross-validation); COH on N ∈ {20, 50, 100, 200, 400, 800} cohort people (50 subsamples each, `default_rng(4444)`); the nine open-weight models through Adaption (temperature 0, no reasoning, probabilities per option, seeds 0/1/2 only to retry an unparseable answer); their mean (ensemble); GPT-6.2 through the ChatGPT website on the first 200 test people in id order (one temporary chat and one attempt per person; the model label is checked before each send). Gate ≥ 95 % valid. Score: Brier over the nine items, per person; 10,000 person bootstraps.

**Exchange rate.** N* = log-linear interpolation of the cohort size at which the COH curve (N grid plus the full cohort of 2,713) reaches the model's Brier score; ≤ 20 and ≥ 2,713 are censored.

**Hypotheses and registered forecasts.**
- **H48.** Each of the nine open-weight models is less accurate than COH (Holm over nine). Forecast: confirmed for all nine.
- **H49 (exchange-rate forecast).** Open-weight models are worth few people on these items: N* ≤ 50 for at least seven of the nine models. Reasoning: spending items are less tied to party identification than the ANES vote, and in v3.33 COH on 50 people beat every model on GSS spending items.
- **H50 (the ranking transfers).** Spearman correlation between the nine models' N* on ANES (v3.41) and here ≥ 0.5.
- **H51 (frontier model).** GPT-6.2 (web, 200 people) has N* ≥ 200 against the COH curve on the same 200 people; and its Brier minus COH on those people is reported with its interval (forecast: interval includes zero or favours COH by less than 0.02).
- Descriptive: the ensemble; per-item differences; the full N* table.

**Order.** This file and `gss_v344.py` → commit → model calls and web arm → gate and manifest commit → one run → report all outcomes.
