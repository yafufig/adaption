---
title: "Text vs cohort — amendment v3.53: a sealed test of halfway shrinkage and level correction on unread ANES 2024 items"
type: plan-amendment
created: 2026-12-13
status: pre-registered; written before any model call and before any answer to these 12 items is read
version: v3.53
methodology: quantitative
---

# Amendment v3.53

**Why.** Post hoc analyses of the sealed GSS blocks v3.51/v3.52 suggested two simple corrections of language-model survey forecasts: (a) shrink a model's person-level deviations toward its own mean forecast within the person's party x ideology cell; (b) reset the model's level to that of the N surveyed people at hand. On the GSS, the best shrinkage factor differed by block (0.73, 0.51), and an AI-assisted review showed that lambda = 1/2 lies inside the range where shrinkage beats both extremes for all nine models in both blocks (point estimates). This block tests both corrections, with lambda fixed at 1/2 in advance, in a different survey on items never read.

**Data.** ANES 2024 (file of v3.41, same SHA-256), the same 800 sealed test people and 969 cohort people as v3.41 (split `default_rng(4141)`, persona of v3.41). Twelve pre-election items never read in this project: six 7-point self-placements (V241239 services/spending, V241242 defense spending, V241245 government vs private medical insurance, V241252 guaranteed jobs, V241255 aid to Black people, V241258 environment vs business; "haven't thought much" and refusals missing) and six federal-spending summaries (V241263x Social Security, V241266x public schools, V241269x border security, V241272x crime, V241275x welfare, V241281x aid to the poor; 5 options). Availability was checked by counting valid answers only (test 714–798 per item). The codebook entries had been listed in `work/anes/varmap.md` as alternatives when v3.41 was planned; no answers were read.

**Models.** Nine open-weight models of v3.41 through Adaption (temperature 0, no reasoning, probabilities per option, seeds 0/1/2 only to retry an unparseable answer); ensemble9. Gate: no missing call, ≤ 5 % invalid per model.

**Corrections (fixed now).** Cells: party (Democrat incl. leaners 1–3 / independent 4 / Republican incl. leaners 5–7) x ideology (liberal 1–3 / moderate or "haven't thought" 4, 99 / conservative 5–7); the anchor is the model's mean forecast over all 800 test people in the cell (no answers used). Shrunk forecast = anchor + 1/2 (forecast − anchor). Level correction at N = 100: shift the model's mean forecast per item over the 800 test people to the answer distribution of 100 cohort people, clip at 10⁻⁶, renormalise; 40 subsamples (`default_rng(5353)`), averaged per person.

**Rivals at N = 100.** The persona logit of v3.41 (CV penalty) fitted on the same 100 people; and, for H70, the best per subsample (chosen on the test people, which favours the rival) of that logit, a logit on the nine cells (C = 0.3) and the 100 people's answer distribution.

**Score.** Per-person mean Brier score over the items the person answered; paired differences, 10,000 person bootstraps.

**Hypotheses (nine open-weight models).**
- **H67.** The halfway-shrunk forecast has a lower Brier score than the original forecast, 95 % interval below zero, for at least 7 of 9.
- **H68.** The halfway-shrunk forecast has a lower Brier score than the model's own cell-mean forecast, interval below zero, for at least 7 of 9.
- **H69.** At N = 100, the level-corrected model beats the persona logit fitted on the same 100 people, interval below zero, for at least 7 of 9 (replication of H66 in another survey).
- **H70.** At N = 100, the level-corrected nine-model ensemble beats the best rival of the family on the same 100 people, interval below zero.

**Order.** This file and `anes_v353.py` → commit → model calls → gate and manifest commit → one run → report all outcomes.
