---
title: "Text vs cohort — amendment v3.38: the strongest language-model configuration we can run, on the last sealed reserve rows"
type: plan-amendment
created: 2026-12-10
status: pre-registered; written and committed before any model call on these rows and before their targets are read
version: v3.38
methodology: quantitative
---

# Amendment v3.38

**Why.** An internal adversarial review (2026-12-10) objected that the rival is tuned while the models are not: one prompt, no reasoning except a small arm (v3.26 R, 400 people, low effort). This block gives the language models their best shot available to us on the last sealed IPIP-5 reserve rows: an ensemble of all nine hosted models, and three large models with high-effort reasoning.

**Data.** IPIP-5 reserve rows 4000–4316 (317 people), never used; targets refused by `ipip5_access` until this block's manifest is committed. Same cohort (2,000), histories (2), targets (10 Conscientiousness items) and scoring as v3.25/v3.26 (expected rating from the model's probabilities; MSE on the item scale, averaged over the two histories).

**Prompt.** The means prompt of v3.25 (`reserve2.means_prompt`: each statement with its cohort average), unchanged.

**Arms.**
- E (ensemble): Qwen3.5-397B, DeepSeek-V4-Flash, GLM-5.2, Gemma-4-31B, Qwen3.8-27B, GLM-5.3-Flash, Gemma-4-26B-A4B, Nemotron-SEA-LION-v4.8-120B, Qwen-SEA-LION-v5-397B; no reasoning, max 1,500 tokens. Forecast = mean over the nine models' expected ratings (an invalid answer falls back to P1 for that model, as registered before).
- H (high reasoning): Qwen3.5-397B, DeepSeek-V4-Flash, GLM-5.2; reasoning_effort "high", max 32,000 tokens.
Each call up to three seeds for an unparsable answer. Gate: a model passes if ≤ 5 % of its 634 calls are invalid.

**Rivals.** P4-CV (ridge on the history, penalty by 5-fold CV on the 2,000 cohort), P1 (cohort item means).

**H35 (primary).** Ensemble E minus P4-CV (paired MSE difference over the 317 people, 10,000 person bootstraps). Confirmed (the ensemble beats the ridge) if the upper bound < 0; refuted if the lower bound > 0; else insufficient precision.
**H36 (registered secondary).** Each H-arm model minus P4-CV, Holm over three, same rule.
**Descriptives.** Each E model and the ensemble minus P1; H minus the same model in E (effect of reasoning); tokens and finish reasons.

**Forecast of the author.** H35 refuted (ensemble behind P4-CV by 0.05 to 0.15); H36 refuted for all three; the ensemble better than the best single E model; reasoning not significantly better than no reasoning.

**Order.** This file and `reserve6.py` → commit → model calls → manifest commit → one run → report.
