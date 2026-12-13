---
title: "Text vs cohort — amendment v3.54: a sealed test of multilevel rectification on the Big Five item tree (IPIP-NEO)"
type: plan-amendment
created: 2026-12-13
status: pre-registered; written before any model call and before any IPIP-NEO target answer is read
version: v3.54
methodology: quantitative
---

# Amendment v3.54

**Why.** The framework `text-vs-cohort-framework-two-trees.md` treats a language model's error as node effects on a person tree and an item tree. The person tree was probed in v3.51–v3.53; the item tree had only two levels in our data. Early plan task 19 listed Johnson's IPIP-NEO (OSF tbmh5), which has the full Big Five tree. This block tests whether a correction learned on some items transfers to an unseen item through its facet and domain, which neither prediction-powered inference nor a global level correction can do.

**Data.** IPIP-NEO-300 file `IPIP300.dat` (Johnson 2014; 307,313 records; SHA-256 in `work/ipipneo/SHA256SUMS`), restricted to the 120 items of the IPIP-NEO-120 short form (4 items per facet, 30 facets, 5 domains; item key `IPIP-NEO-ItemKey.xls`); records complete on these 120 items (209,925; counted from missingness only). Reverse-keyed items are returned to the raw response scale. Within each facet, the two items with the lowest IPIP-NEO-120 numbers form the history (60 items, shown to the model) and the other two are targets (60 items). 800 sealed test people and 400 calibration people drawn with `default_rng(5454)`. Test targets are released by the loader only after the manifest is committed.

**Models.** The nine open-weight models of v3.51–v3.53 through Adaption (temperature 0, no reasoning, probability per option; seeds 0/1/2 only to retry an unparseable answer); queried for test and calibration people; ensemble9 = mean. Gate: no missing call, ≤ 5 % invalid per model and group.

**Corrections (leave one item out).** The forecast is the expected response. For each target item i, a correction is estimated from N calibration people (N ∈ {50, 100, 200}, 40 subsamples, `default_rng(5454)`) using the mean residual (answer − forecast) of the OTHER target items only: none; global (all other items); domain (other items of i's domain); facet (the other target item of i's facet); multilevel (empirical-Bayes combination global → domain → facet with weights τ²/(τ² + σ²/n) estimated on the same N people).

**Rival.** Facet score: the person's mean on the two history items of i's facet (keyed, reversed for reverse-keyed targets), shifted by the N people's mean (answer − facet score) on the sibling target item. It uses the same information as the corrections plus none from the model.

**Score.** Mean squared error of the expected response per person over the 60 targets; paired person-bootstrap intervals (10,000 draws).

**Hypotheses (N = 100; nine open-weight models).**
- **H71.** The facet correction beats the global correction (interval below zero) for at least 7 of 9 models: model level errors are organised by facet.
- **H72.** The multilevel correction is within 0.005 of the best of the global, domain and facet corrections and beats no correction (interval below zero) for at least 7 of 9.
- **H73.** The multilevel-corrected nine-model ensemble beats the facet-score rival (interval below zero).
- Descriptive: N = 50 and 200; every model's MSE under each correction.

**Caveat.** IPIP items are public; pre-training exposure cannot be excluded. The test concerns transfer of corrections across items, which exposure to item texts does not obviously favour.

**Order.** This file and `ipipneo_v354.py` → commit → model calls → smoke test of the analysis on calibration people only → gate and manifest commit → one run → report all outcomes.
