---
title: "Text vs cohort — amendment v3.61: a fixed partial-personalisation weight, difficulty-adjusted monoculture and a text JEPA rival (ANES, sealed)"
type: plan amendment
created: 2026-12-14
status: pre-registered (this file, anes_v361.py and jepa_text.py are committed before any model call, any embedding and any answer to these items is read)
---

**Why.** An external review of version 4.2 (the user's ChatGPT review v5; reproduced post hoc on our data) showed that (i) the registered monoculture criterion H103 is not specific: persona-free forecasters built from resampled cohort marginals have per-person Brier correlations of 0.95 with each other on the v3.60 items, because a person's loss is driven by how unusual the answers are; after adjusting for that difficulty (partial correlation given the loss of the cohort marginal) the models still shared errors (0.60 vs 0.41 with the cohort regression, post hoc, `mono_specificity.py`); (ii) Proposition 13 implies that shrinking a model's within-group deviations by t around its own group forecast B, F_t = B + t(F − B), beats both F and B iff 2 b_I − 1 < t < 2 b_I, and that one t works for a family of models iff b_max − b_min < 1/2. On the 99 opened model-blocks (80 historical, 10 v3.59, 9 v3.60) the window held for 91 at t = 0.6 (the count is maximal for t in [0.598, 0.654]); we fix **t = 0.6** before this block. The user also asked for a text JEPA rival: a latent-space predictor that reads the same persona text as the language models but is fitted to answers on the cohort.

**Data.** ANES 2024 (file of v3.41), the same 800 sealed test and 969 cohort people. Twelve pre-election items never named in the project's code (checked against every V24xxxx string in both repositories): V241322x (felons voting), V241350x (presidential immunity decision), V241353x (courts treated Trump fairly), V241389x (ending birthright citizenship), V241392x (Dreamers), V241395x (border wall), V241400x (weapons to Ukraine), V241403x (military aid to Israel), V241406x (humanitarian aid to Gaza), V241409x (side with Israelis or Palestinians), V241412x (campus Gaza protests), V241338x (compromise vs principles). Negative codes are missing. Same prompt format and nine models as v3.60.

**Quantities.** B = a model's own forecast averaged within party × ideology cells (as for b_I). Brier per person-item; paired differences bootstrapped over items and people (1,000 draws, `default_rng(6161)`). Difficulty-adjusted monoculture: per-person mean Brier; partial correlation given the per-person Brier of the cohort marginal, and correlation of excess loss over the marginal; medians over model pairs and over models against COH. Text JEPA (`jepa_text.py`): frozen encoders BAAI/bge-small-en-v1.5 and Qwen/Qwen3.5-2B embed the persona text and "question + option"; a ridge predictor maps persona to chosen-option embedding on the cohort; forecast = softmax of cosine/tau; ridge penalty and tau by 5-fold CV log-loss on the cohort. Embeddings are computed and hashed into the manifest before any answer is read.

**Hypotheses** (T = models passing the gate):
- **H109** Brier(F_0.6) < Brier(F) with the 95 % upper bound of the difference below 0 for at least T − 2 models.
- **H110** Brier(F_0.6) < Brier(B) with the upper bound below 0 for at least T − 2 models.
- **H111** F_0.6 beats both F and B in point estimate for at least T − 2 models.
- **H112** median model–model partial loss correlation (given the marginal's loss) exceeds median model–COH by at least 0.10.
- **H113** the same for the correlation of excess loss over the marginal.
- **H114** both JEPA forecasters beat the cohort marginal in Brier (upper bound of the difference below 0).
- **H115** both JEPA forecasters have within-group slope b_I above the median model's (a cohort-fitted latent reader is less over-dispersed than the generating models).
- **H116** for both encoders, the median model–JEPA partial loss correlation is below the median model–model one (the monoculture is not shared by a latent reader of the same text).

Also reported, without a decision rule: JEPA vs COH Brier with interval, the fitted penalties and temperatures, all b_I.

**Order.** This file, `anes_v361.py`, `jepa_text.py` → commit → model calls and embeddings → gate and manifest commit → one run → report.
