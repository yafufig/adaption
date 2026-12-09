---
title: "Text vs cohort — amendment v3.28: does the main result transfer to other target traits? (sealed reserve rows 2400-3199)"
type: plan-amendment
created: 2026-12-09
status: pre-registered; written and committed before any call on these rows
version: v3.28
amends: "v3 §3.1 (reserve), v3.25, v3.26"
methodology: quantitative
reserve_seen: false
---

# Amendment v3.28

**Why.** Every test so far predicts the same ten Conscientiousness items. An internal adversarial review (2026-12-09) asked whether the main result is a property of one trait. Conscientiousness also has the smallest person signal in our setting (P1 → P4-CV gap about 0.09 MSE). This block asks the main question once more, on new people, for two other traits. It was written after v3.25 and the v3.27 picture block were known, and while v3.26 was still being collected; no answer of these rows has been read.

**Data.** IPIP-5 reserve rows 2400-3199 in the fixed order (800 people, the next block after v3.26). Cohort: the same 2,000 IPIP-4 training people.

**Tasks.**
- *AGR*: history = the 10 Extraversion and 10 Conscientiousness items (20 answers) → the 10 Agreeableness items.
- *EST*: history = the 10 Conscientiousness and 10 Openness items → the 10 Emotional-stability items (the statements as worded in IPIP-50, e.g. "I get stressed out easily").

Neither history contains either target trait. Before the manifest is committed only the Extraversion, Conscientiousness and Openness columns of these rows are read; the target loader refuses until the manifest is in git HEAD. One history per task (not two), to keep target columns out of every prompt.

**Models and prompt.** Qwen3.5-397B, DeepSeek-V4-Flash, GLM-5.2, Gemma-4-31B through Adaption; the original R5 prompt (`adapter_identity_r5.build_prompt` with the target list replaced), temperature 0, no reasoning, max 1,500 tokens, seeds 0/1/2 used only to retry an unparseable answer. Gate per task and model: complete and at least 95 % valid; otherwise "not tested". Invalid answers are replaced by the cohort item means and counted.

**Rivals.** P1 (cohort item means of the target items), P4 (ridge α = 30, shown) and P4-CV (ridge with α chosen by five-fold CV on the cohort, folds `default_rng(0)`), all on the same 20 history answers.

**Hypotheses.** Unit: person; metric: MSE over the ten target items; intervals: 10,000 person bootstraps, seed 42; one-sided bootstrap p.
- **H24 (main).** For each of the 8 task × model cells, MSE(model) − MSE(P4-CV) > 0. Holm over 8. "Confirmed (ridge ahead)" if the 95 % lower bound > 0 and Holm p < 0.05; "refuted (model ahead)" if the upper bound < 0; else insufficient precision.
- **H25 (secondary).** MSE(model) − MSE(P1), Holm over 8: "model ahead of item means" if the upper bound < 0 and Holm p < 0.05; "behind" if the lower bound > 0; else not distinguished.
- Descriptive: P4-CV − P1 per task (the size of the person signal), squared item bias of each model.

**Forecasts of the author.** H24 confirmed in all 8 cells. H25: models behind the item means in at least 5 of 8 cells; the ridge's advantage over P1 larger than for Conscientiousness in both tasks.

**What would change the paper.** If any cell is "model ahead" of P4-CV, the claim that the ridge beats prompted models is narrowed to the traits where it holds, and this is reported in the abstract. If models beat P1 on a trait with a larger person signal, the level/deviation reading of Section 6 is revised for that trait.

**Order.** This file and `reserve4.py` → commit → calls → gate and manifest commit → one run (`reserve4.py run`) → report every outcome. Self-test of the mechanics was run on open IPIP-4 test people (fake models P1 and ridge), not on reserve rows.

**Reserve after this block.** 1,117 rows.
