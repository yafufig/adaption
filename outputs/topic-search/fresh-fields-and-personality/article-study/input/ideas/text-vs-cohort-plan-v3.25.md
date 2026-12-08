---
title: "Text vs cohort — amendment v3.25: prompts that contain the cohort's item means, and Gemma as an extra predictor, on 800 new sealed people"
type: plan-amendment
created: 2026-12-09
status: pre-registered before any new model call and before reading any row of this block
version: v3.25
amends: "v3 H9/H10, v3.23"
---

# Amendment v3.25

**Why.** (1) Prompted models lose largely through level: they misjudge average answers (H15). A practitioner with a cohort would simply tell the model the averages. We have not tested that. (2) The recheck of v3.23 found, after the data were open, that adding Gemma's forecasts to a tuned ridge helped slightly at N = 50 (−0.0039 [−0.0065, −0.0014]). That needs new people.

**Disclosure from the code self-test, before any new call.** On the already open rows 0–799, this file's H21 code gives −0.0001 [−0.0037, +0.0042] at N = 50, not the −0.0039 of the first recheck. The first script used different CV folds for the two ridges and an interval that ignored the variation between draws. The small gain is therefore already doubtful; H21 is kept as registered here and tested on the new rows.

**Data.** Reserve rows 800–1599 of IPIP-5 (800 people). Neither their histories nor their targets have been read by any analysis. Targets stay closed in code until `ipip5-reserve2-predictions-manifest.json` is committed. Training people: IPIP-4 training people (cohort of 2,000; the first 400 have model forecasts).

**Forecasts** (real histories only; temperature 0, seed 0, reasoning none; invalid answers retried with seeds 1 and 2; 11,200 calls):

- **M, the means prompt:** qwen3.5-397b, deepseek-v4-flash, glm-5.2, gemma-4-31b-it, on 400 training and 800 reserve people. It is the R5 prompt plus the mean rating of each history and target statement among the 2,000 cohort members, to two decimals. One wording, not tuned.
- **B, the old R5 prompt:** gemma-4-31b-it on the 800 reserve people (training forecasts exist).

Gate: every person complete and at least 95% valid answers per model and arm; otherwise "not tested". Invalid answers are replaced by the item mean and counted.

## Hypotheses

Unit: person (ten items and two histories averaged). Intervals: 10,000 person bootstraps, seed 42.

- **H19 (means prompt uses the person's history).** MSE(M) − MSE(P1), with P1 the item means of the 2,000. Per model: confirmed if the upper 95% bound < 0; refuted if the lower bound > 0; else insufficient precision. Holm over the four models on the one-sided bootstrap p.
- **H20 (means prompt against the tuned cohort ridge).** MSE(M) − MSE(P4-CV), ridge on the same 20 answers and 2,000 people with the stored cross-validated penalty. "Ridge ahead" if the lower bound > 0; "model ahead" if the upper bound < 0; else not distinguished.
- **H21 (Gemma as extra predictor at N = 50).** On the same N = 50 people, drawn 200 times without replacement from the 400 training people (seed 2613): MSE(tuned ridge on 20 answers + Gemma's ten B forecasts) − MSE(tuned ridge on 20 answers), averaged over the draws. Penalty from {1, 3, 10, 30, 100, 300, 1000, 3000} by five-fold CV inside the draw, separately for each model. Interval: 2,000 bootstraps of people crossed with draws. Confirmed if the upper bound < 0; refuted if the lower bound > 0; else insufficient precision. One test.

**Descriptive:** the same extra-predictor comparison at N = 100, 200 and 400 and with the four M forecasts; level and deviation parts of the M loss; M for Gemma against B for Gemma; share of invalid answers.

**Author's forecasts.** H19: confirmed for at least two models. H20: ridge ahead for all four. H21: insufficient precision, close to zero.

**Order.** This file and the code → calls → gate and manifest commit → one run → report of every outcome. No other model, wording or block is tried on these people.
