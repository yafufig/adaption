---
title: "Text vs cohort — amendment v3.41: silicon respondents against a fair rival on ANES 2024 (sealed test split), with nine open-weight models and GPT through the ChatGPT website"
type: plan-amendment
created: 2026-12-11
status: pre-registered; written before any model call and before any test answer is read
version: v3.41
methodology: quantitative
---

# Amendment v3.41

**Why.** The two top-venue reviews of the short paper (2026-12-11) asked for (a) a test on the home data of the silicon-sample literature, the American National Election Studies [Argyle et al. 2023], and (b) a closed frontier model run by us. ANES has never been opened in this project. This block repeats the v3.33 GSS design on ANES 2024.

**Data.** ANES 2024 Time Series, public CSV release of 2026-05-19 (`anes_timeseries_2024_csv_20260519.zip`, sha256 31082da1…773c), downloaded 2026-12-11 through the ANES Data Center at the user's request, under the ANES terms of use (research use only, no identification of respondents). Individual answers stay local; only aggregates are released.

**What has been seen before this plan.** The codebook (variable names, codes), the number of eligible people (1,769) and the cohort split's sizes, and the cohort's answer counts for the seven targets (printed by `anes_v341.py check`, the cohort is open by design). No test person's target answer has been read.

**Sample.** Fresh cross-section (sample types 2 web and 3 face-to-face), not the paper form, completed both waves. Eligible if every persona attribute and every target has a valid code (inclusion uses only whether an item was answered). Presidential vote requires reported turnout (V242095x = 1); vote is collapsed to Harris / Trump / someone else; abortion option 5 "other" counts as missing. Eligible people sorted by case ID, permuted with `default_rng(4141)`; the first 800 are the sealed test, the remaining 969 the cohort. The 2016-2020-2024 panel is excluded, because its earlier answers may be in training data. Unweighted (person-level accuracy is the estimand).

**Persona (12 attributes, all pre-election).** Age (V241458x), sex (V241550), race and ethnicity (V241501x), education (V241465x), household income (V241567x, six bands), marital status (V241461x), Census region (V243007), religion (V241445x), religious attendance (built from V241439/V241440), party identification (V241227x), liberal–conservative self-placement (V241177; "haven't thought much about it" is its own category), attention to politics (V241004). Pre-election vote intention is not an input.

**Targets (7).** 2024 presidential vote (V242096x, collapsed), death penalty (V241308x, 4 options), abortion (V241302, 4), gun purchase rules (V242325, 3), immigration levels (V242227, 5), federal health-care spending (V242351, 3), less vs more government (V242246, 2). Death penalty and abortion are pre-election items; the rest are post-election.

**Methods.**
- P1: cohort marginals per item.
- COH: per-item multinomial logistic regression on the one-hot persona (67 features), penalty by five-fold cohort cross-validation on log loss (grid 0.01–1). Also COH fitted on N = 50 and 200 cohort people (200 subsamples each, `default_rng(4142)`), descriptive.
- Open-weight language models through Adaption (all nine available: Qwen3.5-397B, DeepSeek-V4-Flash, GLM-5.2, Gemma-4-31B, Qwen3.8-27B, GLM-5.3-Flash, Gemma-4-26B-A4B, Nemotron-SEA-LION-v4.8-120B, Qwen-SEA-LION-v5-397B), temperature 0, no reasoning, the prompt of `anes_v341.prompt` (persona as a list; probability for each option of each question; JSON); seeds 0/1/2 only to retry an unparseable answer. Ensemble: mean of the nine models' probabilities.
- GPT through the ChatGPT website (the user's subscription): the first 200 test people in case-ID order, one temporary chat per person (no memory), the same prompt text, the default model offered by the interface; its name is recorded. One attempt per person; an unparseable reply is recorded as invalid, not retried with other wording. This arm runs only through the web interface, so temperature and seed cannot be controlled; it is a single sample.
- Gate: at least 95 % valid answers per model; invalid answers are replaced by P1 for the analysis and counted.

**Measures.** Per person, the Brier score over the response options averaged over the seven targets (primary; lower is better); MSE of the expected value on [0, 1] (secondary). Intervals: 10,000 person bootstraps, seed 42.

**Hypotheses.**
- **H41 (primary).** For each of the four models of v3.33 (Qwen3.5-397B, DeepSeek-V4-Flash, GLM-5.2, Gemma-4-31B): Brier(model) − Brier(COH) > 0. Confirmed if the 95 % lower bound > 0 and Holm p < 0.05 over the four; refuted if the upper bound < 0.
- **H42.** The nine-model ensemble minus COH > 0 (same rule, one test).
- **H43.** GPT (web) minus COH on the same 200 people > 0 (same rule, one test).
- Descriptive: the other five models; model minus P1; model minus COH at N = 50 and 200; per-item Brier; predicted against true vote shares.

**Forecasts of the author.** H41 confirmed for all four, H42 confirmed, H43 confirmed (COH ahead of GPT as well), with GPT closest to COH; at least one model ahead of P1; COH at N = 50 ahead of most models. Vote choice will be the item where models come closest to COH, because party identification nearly determines it.

**Deviations already known.** None.

**Order.** This file and `anes_v341.py` → commit → model calls and web arm → gate and manifest commit → one run → report every outcome, including refutations, in Section 5 and the ledger.
