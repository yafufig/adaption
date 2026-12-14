---
title: "Text vs cohort — amendment v3.59: a sealed test of hierarchical miscalibration and two-level recalibration"
type: plan amendment
created: 2026-12-14
status: pre-registered (this file and gss_v359.py are committed before any model call and before any answer to these items is read)
---

**Why.** An AI-assisted review of version 4.0 showed that the registered over-dispersion slopes (H81, H89, H90) pool a between-group and a within-group part, b = (V_G b_G + V_I b_I)/(V_G + V_I), and, post hoc over 80 model-blocks, that the within-group slope b_I was below one and below b_G in 80 of 80, and below one half (personalisation worse than the model's own group forecast; Proposition 13) in 35 of 80. This amendment tests these patterns and a recalibration method that follows from them on items never read.

**Data.** GSS 2024, 12 items never named in the project's code: nathealy, natracey, natcityy, marhisp, marwht, workblks, workwhts, relpersn, sprtprsn, fear, parsol, goodlife (wordings and codes in `gss_v359.py`). Of the 2,682 eligible GSS 2024 respondents only 149 have never appeared in an earlier block (list of used ids kept locally, SHA-256 bff84d4d…); the test sample is all 149 plus 651 drawn from the others (`default_rng(5959)`), the pilot pool 400 further people. The answers of all of them to these items are unread. Results are also reported for the 149 never-used people (descriptive).

**Models and calls.** Nine models through Adaption, one call per person and model (1,200 people, 10,800 calls), v3.51 prompt and parser, gate as before. Cells: party (Democrat ≤ 2, Republican 4–6, other) × ideology (liberal ≤ 3, conservative ≥ 5, moderate), as before.

**Quantities.** For each item the person-level deviations of forecast and answer are split into a group part (cell mean minus item mean) and a within-group part; b_G and b_I are their pooled calibration slopes (answer on forecast). Two-way bootstrap over items and test people (1,000, `default_rng(5959)`).

**Procedures on the pilot** (40 draws of 50 pilot people, `default_rng(5960)`): level-only repair (per-item offset); one-factor repair (offset plus one shrinkage of all person deviations by the pilot's pooled slope); two-level repair (offset plus separate shrinkage of group and within-group parts by the pilot's b_G and b_I, clipped to [0, 1.5]); rivals on the same 50 people: the persona logistic regression and a ridge regression on the two political scales with penalty chosen by 5-fold cross-validation. Paired person-bootstrap (5,000) over the 800 test people.

**Hypotheses** (T = models passing the gate):
- **H95** within-group over-dispersion: b_I's upper bound < 1 for at least T − 2 models.
- **H96** levels differ: the upper bound of b_I − b_G is below 0 for at least T − 2 models.
- **H97** the threshold transfers: whether personalisation helps on the test people (Brier of the level-repaired forecast below that of the same forecast with its within-group part removed, in more than half of the pilot draws) agrees with the pilot's b_I > 1/2 (in more than half of the draws) for at least T − 2 models.
- **H98** two-level repair beats level-only repair (upper bound < 0) for at least T − 2 models.
- **H99** the two-level-repaired ensemble beats the better of the two rivals on the same 50 pilot people (upper bound < 0).
- **H100** two-level repair beats one-factor repair (upper bound < 0) for at least T − 2 models.

**Order.** This file and `gss_v359.py` → commit → model calls → gate and manifest commit → one run → report all outcomes.
