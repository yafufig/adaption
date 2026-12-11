---
title: "Text vs cohort — amendment v3.43: does the ANES result depend on how the silicon respondent is asked? Three elicitation variants (open data, registered before the new calls)"
type: plan-amendment
created: 2026-12-11
status: registered after the ANES 2024 test answers were read (v3.41), before any of the new model calls
version: v3.43
methodology: quantitative
---

# Amendment v3.43

**Why.** Reviews asked whether the respondent result depends on prompt wording and generation settings. v3.41 used one prompt (third-person persona list, the model states probabilities, temperature 0, no reasoning). This block varies the elicitation on the same 800 ANES 2024 test people and the same four registered models. The test answers were read in v3.41, so this block is on open data; it is registered before the calls and reported as such.

**Fixed from v3.41.** Data, split, persona attributes, targets, COH forecasts (`work/anes/v341/forecasts.npz`), scoring (Brier over seven targets) and bootstrap (10,000 person resamples, seed 42). Models: Qwen3.5-397B, DeepSeek-V4-Flash, GLM-5.2, Gemma-4-31B (Adaption).

**Variants.**
- **V1, first-person backstory (Argyle et al. style).** The persona is written as the respondent speaking ("I am 67 years old. I am a woman. …"), followed by the same questions; the model states probabilities. Temperature 0, no reasoning.
- **V2, sampled silicon respondent.** The same third-person persona; the model is asked to answer as this person, choosing one option per question. Temperature 1, five samples (seeds 0–4); the forecast is the share of samples choosing each option, shrunk towards uniform by one pseudo-count per question (p = (count + 1/k) / (5 + 1)). This is the sampling procedure of the silicon-sample literature.
- **V3, reasoning.** The v3.41 prompt with reasoning effort "medium" (max 8,000 tokens).
Invalid answers (unparseable after seeds 0/1/2 for V1 and V3; fewer than 3 valid samples for V2) fall back to P1; gate ≥ 95 % valid per model and variant.

**Hypotheses.**
- **H46.** For every model and variant (12 cells), Brier − Brier(COH) > 0 ("COH ahead"), Holm over 12. Confirmed if every cell has a 95 % lower bound > 0 after Holm; any cell with an upper bound < 0 refutes it for that cell.
- **H47.** For each model, the best of V1–V3 minus the v3.41 prompt: descriptive, with intervals (does any elicitation help?).

**Forecasts of the author.** H46 confirmed in all 12 cells; V2 (sampling) worst, because five samples give coarse probabilities; V1 close to the v3.41 prompt; V3 no better than no reasoning (as in v3.38).

**Order.** This file and `anes_v343.py` → commit → calls → manifest commit → one run → report.
