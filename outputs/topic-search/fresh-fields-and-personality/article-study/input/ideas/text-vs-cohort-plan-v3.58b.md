---
title: "Text vs cohort — amendment v3.58b: an out-of-sample test of the exponent law b = rho^(1 - gamma)"
type: plan amendment
created: 2026-12-14
status: pre-registered before the v3.58 manifest is written and before any v3.58 answer is read
---

**Why.** On the opened text blocks (post hoc, `powerlaw_levels.py`, `powerlaw-levels.json`), the calibration slope of a reader's level deviations rose with the signal at that level, following b = ρ^(1 − γ): a reader that samples from the true conditional distribution has b = corr(F, Y) (γ = 0, simulator), one that reports the conditional mean has b = 1 (γ = 1, predictor). Single models had γ ≈ 0.65–0.76 (two higher), ensembles ≈ 0.95. This amendment tests the law on the sealed v3.58 items before any answer is read.

**Frozen.** Each model's γ (law through the origin) and its mean log b on the opened blocks (`v358b-frozen-gamma.json`).

**Data and units.** v3.58 English arm; for every item and the group (party × ideology cell) and person (within cell) levels of the hierarchical ledger, ρ_j and b_j; units with ρ > 0.05 and b > 0.

**Hypotheses** (T = models tested in v3.58):
- **H93** For at least T − 2 models, the frozen law log b = (1 − γ) log ρ predicts log b with lower mean squared error than the model's frozen constant mean log b.
- **H94** The γ fitted on v3.58 for the nine-model average exceeds the median γ of the single models fitted on v3.58 (averaging moves a reader toward a predictor).

**Order.** This file, `gss_v358b.py` and `v358b-frozen-gamma.json` → commit → v3.58 manifest → v3.58 run → v3.58b run → report.
