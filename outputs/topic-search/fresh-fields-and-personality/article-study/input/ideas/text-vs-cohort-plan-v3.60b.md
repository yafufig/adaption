---
title: "Text vs cohort — amendment v3.60b: the lens-model reading of language-model judges, out of sample"
type: plan amendment
created: 2026-12-14
status: pre-registered before the v3.60 manifest is written and before any v3.60 answer is read
---

**Why.** On the opened v3.55 block (post hoc, `lens_model.py`), a Brunswik lens model of each language model as a judge of respondents showed consistent cue use (R_s 0.80–0.89), half-matched cue weights (G 0.46–0.56) and no valid knowledge beyond the linear use of persona cues (C between −0.001 and 0.021); the linear model of each judge was more accurate than the judge for all nine models (Goldberg's bootstrapping). That analysis fitted the environment model on the test people. This amendment tests the two claims on the sealed v3.60 items with the environment model fitted on the cohort and the judge model validated on held-out people (`anes_v360b.py`).

**Hypotheses** (T = models tested in v3.60):
- **H107** |C| < 0.05 for at least T − 2 models.
- **H108** the linear model of the judge, fitted on half of the test people, is more accurate on the other half than the judge's own forecasts, for at least T − 2 models (20 splits).

**Order.** This file and `anes_v360b.py` → commit → v3.60 manifest → v3.60 run → v3.60b run → report.
