---
title: "Text vs cohort — amendment v3.58: independent sealed test of language transfer and replication of the surviving core"
type: plan amendment
created: 2026-12-14
status: pre-registered (this file and gss_v358.py are committed before any model call and before any answer to these items is read)
---

**Why.** The Spanish arm v3.57 reused targets opened by v3.56. This amendment tests language transfer independently, on items and people never used, and replicates the three results that survived the severe test v3.56 (Section 3.13) in a fresh block.

**Data.** GSS 2024, 12 items never named in the project's code (checked by token search; availability by non-missing counts only): immjobs, adoptus, colrac, suicide2, suicide4, polmurdr, teensex (code 5 "other" treated as missing), natspacy, natfarey, nateducy, natarmsy, marasian (English and Spanish wordings in `gss_v358.py`; Spanish persona labels as v3.57). 800 GSS 2024 test people with complete persona, `default_rng(5858)`.

**Calls.** Nine models through Adaption, each person asked once in English and once in Spanish (14,400 calls), gate as before per language; a model is tested only if it passes in both.

**Hypotheses** (T = tested models; two-way bootstrap over items and people, 1,000, `default_rng(5858)`):
- **H89** (replicates H81, English): b's upper bound < 1 for at least T − 2 models.
- **H90** (Spanish, independent of v3.57): b's upper bound < 1 for at least T − 2 models.
- **H91** (replicates H88 independently): the English–Spanish correlation of item-level errors exceeds 0.5 for at least T − 2 models.
- **H92** (replicates H86, English): the median pairwise correlation of item-level errors after removing each model's linear fit exceeds 0.5.

**Order.** This file and `gss_v358.py` → commit → model calls (both languages) → gate and manifest commit → one run → report.
