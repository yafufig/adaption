---
title: "Text vs cohort — amendment v3.42: GPT-6.2 on all 800 ANES 2024 test people, with an equivalence margin (open data, registered before the new model calls)"
type: plan-amendment
created: 2026-12-11
status: registered after the v3.41 test answers were read (open data), before any of the new GPT-6.2 calls
version: v3.42
methodology: quantitative
---

# Amendment v3.42

**Why.** In v3.41, GPT-6.2 (ChatGPT website) was level with the cohort regression on 200 people (−0.003 [−0.014, +0.009]; H43, insufficient precision). The adversarial re-review asked for more power. This block extends the same arm to the remaining 600 test people. The ANES 2024 test answers were read in the v3.41 run, so this is a test on open data: it is registered before the new calls and reported as such, not as a sealed test.

**What is fixed from v3.41.** Data, split, persona, prompt text (`anes_v341.prompt`), COH forecasts (`work/anes/v341/forecasts.npz`, sha256 in the v3.41 manifest), scoring and bootstrap. Interface: ChatGPT website, the same Business workspace, model label GPT-6.2 checked before every send, one temporary chat and one attempt per person; a reply that does not parse counts as invalid (replaced by P1).

**New calls.** Test people 201–800 in case-ID order (600 people). The 193 valid v3.41 replies are reused unchanged.

**Hypotheses.**
- **H44 (equivalence).** Over all 800 test people, Brier(GPT-6.2) − Brier(COH) lies within ±0.02 (90 % bootstrap interval inside the margin): "level". If the 95 % interval lies above 0, "COH ahead"; below 0, "GPT-6.2 ahead". The margin is about half the gap between COH and the median open-weight model in v3.41 (+0.037).
- **H45.** Over all 800, GPT-6.2 minus the best registered open-weight model in v3.41 (GLM-5.2) < 0 (95 % interval below 0).
- Descriptive: the same without the vote item; GPT-6.2 minus COH fitted on 50 and 200 people; per-item Brier; predicted vote share.

**Forecasts of the author.** H44 "level"; H45 confirmed.

**Gate.** At least 95 % valid replies over the 600 new calls; otherwise reported as not tested.

**Order.** This file and the code (`anes_v342.py`) → commit → 600 web calls → manifest commit → one run → report.
