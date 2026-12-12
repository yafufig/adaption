---
title: "Text vs cohort — amendment v3.49: a sealed test of the LLM correlation prior on unread GSS 2024 gender-role items, with a data-only prior as co-primary rival"
type: plan-amendment
created: 2026-12-12
status: pre-registered; written before any pair judgement and before any 2024 answer to these items is read
version: v3.49
methodology: quantitative
---

# Amendment v3.49

**Why.** The fifth adversarial review: the prior's opinion story rests on two refuted sealed tests (H30, H56) and one exploratory rescue on open data (v3.48), which also did not beat a data-only Ledoit–Wolf prior at N = 50. It asked for a sealed test on an unopened block with mixed coding direction and the data-only prior as a co-primary rival.

**Design.** `gss_prior.py` verbatim via `gss_v349.py`. History: polviews, partyid, attend, god. Targets (never read for 2024): fefam, fepresch, fechld (4-point agree–disagree), fehire, meovrwrk (5-point). Coding direction is mixed: agreeing is the traditional view for fefam and fepresch and the egalitarian view for fechld, fehire and meovrwrk. Standard wording with each code's meaning stated (no direction hints beyond the codes). Cohort GSS 2021–22 complete on all nine items (2,321); sealed test GSS 2024 (940). Four models judge the 36 pair correlations; prior = their mean; κ by cross-validation; N ∈ {20, 50, 100}, 200 subsamples.

**Hypotheses (co-primary, no multiplicity correction; both reported).**
- **H58.** At N = 50 the LLM prior beats P4-CV (rule of H26/H30/H56).
- **H59.** At N = 50 the LLM prior (κ grid with 0) beats the Ledoit–Wolf prior from the same N people (same rule, `LLMfair_minus_LWfair`).

**Forecasts.** Uncertain after H30, H56 and v3.48: H58 insufficient precision, H59 insufficient precision. A confirmation of H59 would be the first sealed evidence that model knowledge adds to a data-only prior on opinions.

**Order.** This file and `gss_v349.py` → commit → pair judgements → forecasts → manifest commit → one run → report.
