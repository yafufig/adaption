---
title: "Text vs cohort — amendment v3.37: replication of the hidden-demographics stereotype in another period and in nine models"
type: plan-amendment
created: 2026-12-10
status: pre-registered; written and committed before any model call of this block
version: v3.37
methodology: quantitative
---

# Amendment v3.37

**Why.** v3.36 confirmed H31 narrowly (G = −0.097 [−0.200, −0.005]). A single sample from one period and four models cannot show the stereotype is general. This block replicates it unchanged on respondents from a different political period that no analysis of this project has used, with all nine hosted models of Section 5.18.

**Data.** GSS 2016 and 2018 respondents with the ten shown items and sex, race and age non-missing (2,751 people). Test: 900 respondents, 300 per political-views group (liberal 1–3, moderate 4, conservative 5–7), `default_rng(3737)`. Cohort: the remaining 2016–18 respondents. No 2021–24 data are used.

**Input, prompt, rival, statistics.** As v3.36 (`gss_persona.py`), with "in 2016 or 2018" in place of "in 2021 or 2022". Models: the four of v3.36 and five more (Qwen3.8-27B, GLM-5.3-Flash, Gemma-4-26B-A4B, Nemotron-SEA-LION-v4.8-120B, Qwen-SEA-LION-v5-397B), temperature 0, three seeds for unparsable answers. 2,000 stratified bootstraps over test people.

**H33 (primary).** The nine-model mean stereotype gap on women, G9, is below zero: confirmed if the upper 95 % bound < 0, refuted if the lower bound > 0.
**H33r (registered secondary, direct replication).** The same for the mean of the four v3.36 models.
**H34 (registered secondary).** Per model, Brier for woman worse than COH; Holm over nine models.
**Descriptives.** Per-model gaps on women, white and age; MAE and Brier against COH; and, descriptively, the gap pooled with v3.36 (inverse-variance over the two samples for the four shared models).

**Forecast.** H33 and H33r confirmed with G between −0.05 and −0.20; H34 confirmed for most models.

**Order.** This file and `gss_persona2.py` → commit → model calls → one analysis run → report.

## Addendum v3.37a (committed during collection, before any analysis of v3.37 responses)

Prompted by an internal adversarial review: H31/H33 subtract a noisy true gap. **Registered secondary H33p:** the paired gap Gp = mean over the nine models of [(conservative − liberal mean p_woman of the model) − (conservative − liberal mean p_woman of COH)], on the same test people and the same bootstraps; the true gap cancels. Confirmed if the upper 95 % bound < 0. The same statistic is reported for the four v3.36 models on v3.36 data, labelled post hoc there. H33 stays the primary.
