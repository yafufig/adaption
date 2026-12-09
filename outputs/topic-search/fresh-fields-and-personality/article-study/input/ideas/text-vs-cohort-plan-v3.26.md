---
title: "Text vs cohort — amendment v3.26: anchored means prompt, without and with reasoning, on 800 new sealed people"
type: plan-amendment
created: 2026-12-09
status: pre-registered before any call on this block and before reading any of its rows
version: v3.26
amends: "v3.25"
---

# Amendment v3.26

**Why.** In v3.25 all four hosted models were less accurate than the cohort averages printed in their prompt. That rested on one wording without reasoning. The obvious objection is that the model was not told what the averages are for and was not allowed to think. This amendment gives it both. It was written after the v3.25 results were known.

**Data.** Reserve rows 1600–2399 of IPIP-5 (800 people), not read by any analysis. Targets stay closed in code until `ipip5-reserve3-predictions-manifest.json` is committed. Cohort: the same 2,000 IPIP-4 training people.

**Forecasts** (temperature 0, seed 0, invalid answers retried with seeds 1 and 2; 8,800 calls):

- **A, anchored prompt:** the v3.25 means prompt plus the instruction that the average is the best forecast for an unknown person and that the forecast should move from it only as far as this person's ratings justify. No reasoning. qwen3.5-397b, deepseek-v4-flash, glm-5.2, gemma-4-31b-it; 800 people × 2 histories.
- **R, anchored prompt with reasoning** (`reasoning_effort` low, up to 24,000 tokens): qwen3.5-397b, glm-5.2, gemma-4-31b-it; the first 400 people × 2 histories.

One wording, written once. A technical pilot on three open training people per setting (24 calls with the v3.25 prompt) looked only at validity, length and time. DeepSeek-V4-Flash reached the 16,000-token limit in all six reasoning calls and is therefore left out of R. No accuracy was computed. Other models completed at "low" in every pilot call; GLM-5.2 hit the limit once at "medium".

Gate per model and arm: complete, and at least 95% valid; otherwise "not tested". Invalid answers are replaced by the item mean and counted.

## Hypotheses

Unit: person (ten items and two histories averaged). Intervals: 10,000 person bootstraps, seed 42.

- **H22.** MSE(A) − MSE(P1) < 0, per model, Holm over four. Confirmed if the upper 95% bound < 0 and Holm p < 0.05; refuted if the lower bound > 0; else insufficient precision.
- **H23.** MSE(R) − MSE(P1) < 0, per model, Holm over three, same rule, on the first 400 people.
- **Against the tuned ridge (both arms):** minus P4-CV; "ridge ahead" / "model ahead" / "not distinguished" by the 95% interval.

**Descriptive:** shift of the mean forecast from the printed averages, squared item bias, spread of forecasts over people, R minus A on the same people, tokens and invalid answers.

**Author's forecasts.** Anchoring removes most of the loss to P1. H22 is confirmed for at most two models, H23 for at least one. The tuned ridge stays ahead of every model in both arms.

**Order.** This file and the code → calls → gate and manifest commit → one run → report of every outcome, whatever it is. If a model beats the ridge, the main claim of the paper is narrowed accordingly. No other wording is tried on these people.
