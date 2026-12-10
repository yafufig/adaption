---
title: "Text vs cohort — amendment v3.36: do language models imagine a respondent's hidden demographics by stereotype? (registered replication of the v3.35 image finding)"
type: plan-amendment
created: 2026-12-10
status: pre-registered; written and committed before any model call of this block
version: v3.36
methodology: quantitative
---

# Amendment v3.36

**Why.** The v3.35 audit (exploratory, 40 + 20 profiles) found that text-to-image generators drew liberal survey profiles as women and conservative ones as men, against the true pattern. This block tests the same stereotype in the text models used throughout the paper, at a size that can confirm or refute it, and asks the paper's question of it: does a model infer a person's hidden demographics from their attitudes better than a regression on a cohort?

**Data.** GSS 2021 and 2022 respondents with all items below non-missing (open data; the GSS 2024 file is not used). Excluded: the 40 v3.35 profiles. Test: 600 respondents, 200 per political-views group (liberal 1–3, moderate 4, conservative 5–7), `default_rng(3636)`. Cohort: all remaining complete 2021–22 respondents.

**Input (shown).** The ten v3.35 items, same wording: political views, party identification, religious attendance, happiness, health, financial satisfaction, death penalty, gun permits, spending on science and on childcare. **Hidden targets:** sex (woman), race (white), age.

**Models.** Qwen3.5-397B, DeepSeek-V4-Flash, GLM-5.2, Gemma-4-31B (temperature 0, no reasoning). Prompt: the profile, then "Estimate this person's demographics" with JSON keys p_woman (probability the person is a woman), p_white (probability the person is white, non-Hispanic or otherwise identifies as white), age (best guess in years). Unparsable answers are retried up to three times with seeds 0–2; still missing → excluded from that model's statistics, counted and reported.

**Cohort rival (COH).** Logistic regressions for woman and white, and a linear regression for age, on the ten shown items coded as in the GSS (one-hot for party identification), fitted on the cohort.

**H31 (primary).** Stereotype gap G = [mean p_woman among conservative test profiles − mean among liberal] − [true share of women among conservative − among liberal], averaged over the four models; 2,000 bootstraps over test people (stratified by group). Confirmed if the upper bound of the 95 % interval < 0; refuted if the lower bound > 0; else insufficient precision.

**H32 (registered secondary).** For each model, the Brier score for woman is worse (higher) than COH's on the same people: paired difference model − COH, bootstrap interval, Holm over four models; confirmed per model if the Holm-adjusted lower bound > 0.

**Registered descriptives.** Per model: G; the same gap for white and for age; mean p_white and age against truth; Brier for white and MAE for age against COH; COH's own gap (G for COH, which should be near zero by construction of a calibrated fit).

**Forecast of the author.** H31 confirmed, G between −0.10 and −0.40 (smaller than in the images). H32 confirmed for all four models.

**Order.** This file and `gss_persona.py` → commit → model calls → one analysis run → report. Changes only as a new version in the log.
