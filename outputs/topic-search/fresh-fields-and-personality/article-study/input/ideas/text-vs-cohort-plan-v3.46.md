---
title: "Text vs cohort — amendment v3.46: a sealed test of the domain explanation of the exchange rate on 13 unread GSS 2024 items"
type: plan-amendment
created: 2026-12-12
status: pre-registered; written before any model call and before any 2024 answer to these items is read
version: v3.46
methodology: quantitative
---

# Amendment v3.46

**Why.** After v3.44 the paper argues that the exchange rate N* is set mainly by the domain: models lose least where the persona, above all party identification, determines the answer. The third adversarial review noted that this was only shown post hoc (Spearman −0.52 over 16 items). This block tests it with a prediction made before the data are opened.

**Data.** GSS cumulative file; cohort GSS 2021–2022, sealed test GSS 2024. Thirteen items never read for 2024 in this project: abany, homosex ("other" counts as missing), letdie1, colath, spkath, courts, grass, fepol, trust, fair, helpful, postlife, prayer. Persona: the 14 attributes of v3.33. Test: 800 GSS 2024 people with a complete persona, drawn with `default_rng(4646)` from those sorted by id; each item is scored on the test people who answered it (missingness only, because of the GSS split ballots). COH per item is fitted on the cohort people who answered that item. The loader refuses 2024 answers to these items until this block's manifest is committed (`gss_v346.py check`: seal ok).

**Predictor, fixed now from the cohort only.** Party gain per item = Brier of the cohort marginals minus Brier of a party-identification-only logistic regression, five-fold cross-validated on 2021–22 (`gss-v346-partygain.json`): abany 0.091, homosex 0.042, grass 0.024, prayer 0.015, colath 0.011, letdie1 0.009, helpful 0.007, courts 0.006, fepol 0.005, postlife 0.005, fair 0.003, spkath 0.002, trust −0.002.

**Models.** Qwen3.5-397B, DeepSeek-V4-Flash, GLM-5.2, Gemma-4-31B through Adaption (temperature 0, no reasoning, probabilities per option, all 13 items in one prompt); their mean ("mean4"). Gate ≥ 95 % valid per model.

**Hypotheses.**
- **H54 (primary).** Across the 13 items, the Spearman correlation between party gain and (Brier of mean4 − Brier of COH) is ≤ −0.3 (models lose less where party predicts more). Reported with a one-sided permutation p-value.
- **H55.** For each model, COH is ahead (model minus COH > 0) on at least 10 of the 13 items.

**Forecasts.** H54 confirmed (about −0.5); H55 confirmed for all four.

**Order.** This file and `gss_v346.py` (and the party-gain file) → commit → model calls → manifest commit → one run → report.
