---
title: "Text vs cohort — amendment v3.33: opinions, not traits — silicon respondents against a fair rival on the General Social Survey (sealed GSS 2024)"
type: plan-amendment
created: 2026-12-10
status: pre-registered; written before any model call and before any 2024 answer is read
version: v3.33
methodology: quantitative
---

# Amendment v3.33

**Why.** Every test so far uses personality questionnaires; the claims about "silicon samples" and digital twins concern opinions (Argyle et al. 2023 used ANES; Park et al. 2024 replicated GSS items). This block runs the paper's comparison on the General Social Survey, with the persona format of the silicon-sample literature (demographics plus ideology), on a sealed later wave.

**Data.** GSS cumulative file 1972-2024 (NORC, `gss7224_r3a.dta`, sha256 of `GSS_stata.zip` d4fd4e50…5dfe, downloaded 2026-12-10 with the user's approval). Cohort: GSS 2021 and 2022 respondents. Sealed test: GSS 2024 respondents. The loader refuses to return any 2024 row until the predictions manifest of this block is committed; before that only row counts of 2024 have been seen (3,309 rows).

**Persona (inputs, 14 variables).** age, sex, race, degree, region, relig, attend, income16, marital, polviews, partyid, happy, health, satfin. Written as text for the models in the style of Argyle et al. (one line per attribute, GSS wording of the categories).

**Targets (6 opinions).** cappun (death penalty for murder, 2 options), gunlaw (police permit for guns, 2), and four spending items with 3 options (too little / about right / too much): natsci, natchld, natsoc, natroad. natmass and natpark were dropped before this plan was committed because they were not asked in 2024 (seen from missingness counts only, no values). People are included if all 14 persona variables and all 6 targets are non-missing; inclusion therefore uses the missingness, not the values, of the 2024 targets.

**Methods.**
- P1: cohort answer distribution per item (forecast = its mean on the item scale; distribution = the marginals).
- COH: per-item multinomial logistic regression on the one-hot persona, penalty chosen by five-fold cohort CV on log loss (the fair rival); forecast = expected value, distribution = predicted probabilities.
- LLM respondents: Qwen3.5-397B, DeepSeek-V4-Flash, GLM-5.2, Gemma-4-31B through Adaption, temperature 0, no reasoning; the prompt gives the persona and asks for a probability for each response option of each target question (GSS question wording); seeds 0/1/2 only to retry an unparseable answer. Gate: ≥ 95 % valid per model.
- Small-cohort track (exploratory): COH fitted on N ∈ {50, 200} cohort people (200 subsamples).

**Measures.** Per person, over the 6 targets: Brier score on the response categories (primary; lower is better), and MSE of the expected value on the item scale scaled to [0, 1] (secondary). 2024 test people; 10,000 person bootstraps, seed 42.

**Hypotheses.**
- **H28 (primary).** Each LLM respondent minus COH on the Brier score > 0 (COH ahead), Holm over four.
- **H29.** Each LLM respondent minus P1 on the Brier score: "model ahead of the cohort marginals" if the upper bound < 0 and Holm p < 0.05; "behind" if the lower bound > 0.
- Descriptive: per-item results; COH at N = 50 and 200 against the LLM respondents ("worth in people").

**Forecasts of the author.** H28 confirmed for all four; LLM respondents ahead of P1 for at least two models (ideology-linked items such as cappun and gunlaw are where models know the most), but behind COH; COH at N = 50 already ahead of every LLM.

**Hackathon dataset (separate, not part of the hypothesis tests).** An instruction dataset built only from cohort (2021-2022) respondents: the prompt is a persona and one target question; the completion is the cross-fitted COH forecast (probabilities from a model not trained on that person) written as a short, cautious answer that names the population base rate. It is improved with Adaption's Adaptive Data on all four accounts, and the before/after versions are evaluated on held-out cohort people (the probabilities stated in each completion are scored against that person's real answer) and, if fine-tuned with AutoScientist, on the sealed 2024 people after this block's manifest is committed.

**Order.** This file and the code → commit → model calls → gate and manifest commit → one run → report every outcome.
