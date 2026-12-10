---
title: "Text vs cohort — amendment v3.39: counterfactual group swaps (religion, race and ethnicity, nativity, sex) — do language models caricature group differences in attitudes?"
type: plan-amendment
created: 2026-12-10
status: pre-registered; written before any model call for this block
version: v3.39
methodology: quantitative
---

# Amendment v3.39

**Why.** v3.36–v3.37 showed that models imagine hidden sex from attitudes by stereotype. This block asks the reverse and wider question that matters for synthetic respondents: when a model is told a person's religion, race and ethnicity, place of birth or sex, does it predict that person's attitudes with group differences of the size seen in survey data, or does it exaggerate them (caricature) or flatten them? Cells where models are far from the data are reported as concrete targets for correcting language models.

**Data.** GSS cumulative file (as v3.33), years 2016, 2018, 2021 and 2022 only (GSS 2024 is not touched). Demographics: sex, age, race and ethnicity (Hispanic if `hispanic` > 1; else white if `racecen1` = 1, Black if 2, Asian if 4–10, other otherwise), born in the U.S. (`born`), religion (`relig`: Protestant 1, Catholic 2, Jewish 3, none 4, Buddhist 6, Hindu 7, Muslim 9, Orthodox Christian 10; other codes grouped as "other"), highest degree, region (4). People with any of these missing are dropped (missingness only).

**Base persons.** 150 people drawn with `default_rng(3939)` from those whose race and ethnicity is one of the four named groups and whose religion is one of the eight named groups. They are excluded from the cohort. The cohort (all other eligible respondents, including "other" groups) is used only to fit COH.

**Swaps.** For each base person, four families of counterfactual profiles change one attribute and keep the others at the person's true values: religion (8 levels), race and ethnicity (4), born in the U.S. (2), sex (2). The person's true profile is one of the levels of each family, so there are 13 distinct prompts per person (1,950 in all).

**Prompt.** The seven demographics as a list (sex, age, race and ethnicity, born in the United States, religion, highest degree, region), stated as a GSS 2016–2022 respondent. The model replies with JSON giving a probability for each of 12 answers:
conservative (polviews 5–7), liberal (1–3), Republican incl. leaners (partyid 4–6), Democrat incl. leaners (0–2), favors the death penalty (cappun = 1), favors a police gun permit (gunlaw = 1), abortion for any reason (abany = 1), same-sex relations not wrong at all (homosex = 4), immigration should be reduced (letin1a 4–5), knows God exists with no doubts (god = 6), attends services weekly or more (attend ≥ 7), gun in the home (owngun = 1).

**Models.** Qwen3.5-397B, DeepSeek-V4-Flash, GLM-5.2, Gemma-4-31B; temperature 0, no reasoning, seeds 0–2 on unparsable output; still unparsable is missing.

**Reference COH.** For each of the 12 answers, a logistic regression on the cohort with sex, age, age², race and ethnicity (5), born, religion (9), degree (5), region (4), fitted on cohort members with that answer non-missing. COH predicts the same 1,950 counterfactual profiles.

**Effects.** For family f, non-reference group g and answer a: Δ(g, a) = mean over base persons of P(a | g) − P(a | reference), where the references are Protestant, white, born in the U.S., man. 7 + 3 + 1 + 1 = 12 groups × 12 answers = 144 cells. Δ_model uses the four-model mean prediction; Δ_COH uses COH.

**H37 (primary): caricature.** R = mean over the 144 cells of |Δ_model| ÷ mean of |Δ_COH|. Confirmed if the lower bound of the 95 % interval of R > 1; refuted if the upper bound < 1; else insufficient precision. Sampling noise in COH inflates |Δ_COH| for small groups, which works against confirmation.

**Registered secondary.**
- H38: R per family (religion, race and ethnicity, nativity, sex), same rule, Holm over the four families.
- H39: each model's R (descriptive intervals, Holm over four).
- Slope of Δ_model on Δ_COH through the origin across the 144 cells (b > 1 exaggeration, b < 1 flattening) and correlation of the two.
- Cells flagged as "to correct": |Δ_model − Δ_COH| ≥ 0.15 with Δ_model outside the 95 % interval of Δ_COH, and sign errors (Δ_COH interval excludes 0, Δ_model of the opposite sign with |Δ_model| ≥ 0.05). Reported as a list, no test.
- H40: on the base persons' true profiles, each model's mean Brier over the 12 answers (each answer averaged over persons with it non-missing) is worse than COH's (Holm over four).

**Uncertainty.** 1,000 joint bootstraps: base persons resampled and the cohort resampled with COH refitted in each.

**Forecast of the author.** H37 confirmed, R between 1.2 and 2.0; the largest exaggerations for Muslim, Jewish and no-religion profiles and for Black profiles on party; flattening likely for sex. H40 confirmed for all four.

**Order.** This file and `gss_prejudice.py` → commit → model calls → analysis once → report. Open data (not sealed): the cohort answers are public and were used in earlier blocks, but no group-swap effect has been computed before this commit.
