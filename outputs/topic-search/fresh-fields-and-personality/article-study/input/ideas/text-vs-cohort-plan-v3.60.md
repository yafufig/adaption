---
title: "Text vs cohort — amendment v3.60: a sealed test of shared person readings, monoculture and within-group over-dispersion (ANES)"
type: plan amendment
created: 2026-12-14
status: pre-registered (this file and anes_v360.py are committed before any model call and before any answer to these items is read)
---

**Why.** Post hoc analyses of the opened v3.55 ANES block (main paper Part I, Section 8) found that the nine models read the same people far more alike than any of them matches the people's answers or the cohort regression (Procrustes and identity agreement), that they fail on the same people (monoculture), and that a rotation adds little agreement with the answers; across 80 opened model-blocks the within-group slope b_I was below one, and below one half in 35. v3.59 confirmed b_I < 1 on GSS items but found no model below one half. This amendment tests these findings on items never read.

**Data.** ANES 2024 (file of v3.41), the same 800 sealed test and 969 cohort people as v3.41 (they have answered other items used in v3.41, v3.53 and v3.55; their answers to these items are unread). Twelve pre-election items never named in the project's code: V241230, V241231, V241232, V241233, V241235, V241291, V241314, V241315, V241335, V241345, V241303, V241324 (wordings and codes from the ANES 2024 codebook in `anes_v360.py`). Nine models through Adaption, 7,200 calls, gate as before.

**Quantities.** Person-level deviation matrices (people answering all twelve items × item-options, item means removed) for each model, the cohort regression (COH, fitted on the 969 cohort people at run time) and the answers; agreement = correlation of the vectorised matrices. Procrustes gain = cross-validated orthogonal-Procrustes agreement with the answers (50 half splits, `default_rng(6060)`) minus identity agreement. Monoculture = correlation across people of per-person Brier. Within-group slope b_I as in v3.59 (party × ideology cells), two-way bootstrap (1,000, `default_rng(6060)`).

**Hypotheses** (T = models passing the gate):
- **H101** the median model–model agreement exceeds the median model–COH agreement.
- **H102** the median model–model agreement exceeds the median model–answers agreement by at least 0.3.
- **H103** the median model–model correlation of per-person Brier exceeds the median model–COH correlation.
- **H104** the Procrustes gain is below 0.10 for at least T − 2 models.
- **H105** b_I's upper bound is below 1 for at least T − 2 models.
- **H106** for at least one model, b_I's upper bound is below 1/2 (personalisation worse than the model's own group forecast, with confidence).

**Order.** This file and `anes_v360.py` → commit → model calls → gate and manifest commit → one run → report.
