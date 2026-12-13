---
title: "Text vs cohort — amendment v3.57: a language arm of v3.56 (Spanish prompts)"
type: plan amendment
created: 2026-12-13
status: registered before any Spanish forecast exists; the answers to these items were opened by the single v3.56 run, so this is a registered test on opened targets, not an independent confirmation
---

**Why.** The adversarial review and Section 3.13 leave transfer across languages untested. The answers are fixed, so a second language changes only the model side: if over-dispersion about persons and item-level errors are properties of how the models read respondents rather than of English prompting, they should persist in Spanish.

**Design.** The 800 v3.56 test people and the 12 v3.56 items; persona labels, questions, options and instructions translated into Spanish by the authors (`gss_v357.py`, `VAL_ES`, `Q_ES`; option order and codes unchanged); nine models through Adaption (7,200 calls); gate as before. The English forecasts are those of v3.56.

**Hypotheses** (T = models passing the gate; two-way bootstrap over items and people, 1,000, `default_rng(5757)`):
- **H87** over-dispersion persists in Spanish: b's upper bound < 1 for at least T − 2 models.
- **H88** item-level errors carry across languages: for at least T − 2 models, the correlation between the Spanish and the English level errors (μ_F − μ_Y over item-options) exceeds 0.5.

Descriptive: forward slopes and Brier scores in both languages.

**Order.** This file and `gss_v357.py` → commit → model calls → gate and manifest commit → one run → report.
