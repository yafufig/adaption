---
title: "Text vs cohort — amendment v3.34: the language-model prior on opinions, sealed GSS 2024 (second sealed test of the prior)"
type: plan-amendment
created: 2026-12-10
status: pre-registered; written before any pair judgement and before any 2024 answer to the target items is read
version: v3.34
methodology: quantitative
---

# Amendment v3.34

**Why.** The prior result (v3.31) has one sealed confirmation; its method and N = 50 were chosen on open IPIP data, and 100NP (v3.32) is open. This block is a second sealed test, on a different survey and on opinions, with the method frozen as registered in v3.31.

**Data.** GSS cumulative file (as v3.33). Cohort pool: GSS 2021 and 2022 respondents with all 16 items below non-missing. Test: GSS 2024 respondents with all 16 items non-missing. The 2024 answers to the 8 target items have not been read by anyone (v3.33 used other targets); the loader refuses them until this block's manifest is committed. Inclusion uses missingness only.

**Items (coded as in the GSS; "other party" in partyid set to missing).**
- History (8): polviews (1 extremely liberal … 7 extremely conservative), partyid (0 strong Democrat … 6 strong Republican), attend (0 never … 8 several times a week), god (1 don't believe … 6 no doubts), helppoor, helpnot, helpsick (1 government should help/do more … 5 people/government should not), eqwlth (1 government should reduce income differences … 7 should not). homosex, premarsx, fepresch and fefam were dropped before this plan was committed because they were asked to only half of the people who answered the confidence items (missingness counts only).
- Targets (8): confidence in the people running the executive branch (confed), the press (conpress), the scientific community (consci), medicine (conmedic), the Supreme Court (conjudge), Congress (conlegis), major companies (conbus), the military (conarmy); 1 a great deal, 2 only some, 3 hardly any.

**Prior.** Qwen3.5-397B, DeepSeek-V4-Flash, GLM-5.2 and Gemma-4-31B each judge the Pearson correlation of the coded answers for each of the 120 item pairs (temperature 0, no reasoning; the prompt states each item's wording and coding). Four-model mean, projected to a correlation matrix.

**Method (frozen from v3.31).** Gaussian conditional mean of the 8 targets given the 8 history answers; means and SDs from the N cohort people; correlations I + κ(R − I) with κ ∈ {0.25, 0.5, 0.75, 1} chosen by five-fold CV inside N. Rival: P4-CV (ridge on the 8 history answers, α by five-fold CV inside N). N ∈ {20, 50, 100}, 200 subsamples, `default_rng(3434)`. Statistic and bootstrap as v3.31 (median paired MSE difference over subsamples, MSE on the item scale averaged over the 8 targets; 2,000 joint bootstraps of people and subsamples).

**H30 (primary): N = 50.** Confirmed if the upper bound of the 95 % interval of Δ_50 (prior minus P4-CV) < 0; refuted if the lower bound > 0; else insufficient precision.

**Registered secondary.** (a) The best data-only rival from v3.31's controls, Ledoit–Wolf correlations of the N people re-estimated inside each CV fold, with κ ∈ {0, 0.05, 0.1, 0.25, 0.5, 0.75, 1}; the LLM prior with the same wider grid; their difference. (b) P1 (item means of the N people). (c) N = 20 and 100.

**Forecast of the author.** H30 confirmed with Δ_50 between −0.005 and −0.03 on the item scale; the LLM prior ahead of the Ledoit–Wolf rival.

**Order.** This file and `gss_prior.py` → commit → pair judgements → forecasts and manifest commit → one run → report.
