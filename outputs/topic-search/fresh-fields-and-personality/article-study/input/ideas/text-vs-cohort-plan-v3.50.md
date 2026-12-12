---
title: "Text vs cohort — amendment v3.50 (exploratory, pre-specified): the v3.40 counterfactual image swaps for ten more persons"
type: plan-amendment
created: 2026-12-12
status: pre-specified before any v3.50 image is generated
version: v3.50
methodology: quantitative, exploratory
---

# Amendment v3.50

**Why.** v3.40 (Appendix B.0d) used 10 base persons, so its paired intervals are wide; the user asked to continue the image audit. This block applies the identical design to the next 10 base persons and analyses all 20 together.

**Fixed from v3.40.** Generator (ChatGPT image generation, the user's account, one new chat per image, option 1 kept, 768-px JPEG), prompt text, swap families (politics 2, religion 5, race 4, born abroad 1 → 11 images per person), rating questionnaire and raters (Qwen3.5-397B, Gemma-4-31B, temperature 0), comparisons, benchmarks and the "to correct in generators" rule. Refusals are counted, not reworded.

**New.** Base persons 11–20 in the v3.40 order (`default_rng(3939)` v3.39 base persons, sorted, filtered as in v3.40); image ids 110–219, generation order shuffled with `default_rng(5050)`. Because ChatGPT flagged automated text requests on 12 December, images are requested in small batches with pauses; if the site shows a warning or limit, generation stops and the block is reported with the images obtained.

**Analysis.** The v3.40 analysis code, run once on the 20 persons pooled (`genimage-cgpt-all-results.json`); v3.40's own result stays as reported. Exploratory; not counted in the ledger.

**Order.** This file and `genimage_cgpt2.py` → commit → images → ratings → combine → analysis once → report.
