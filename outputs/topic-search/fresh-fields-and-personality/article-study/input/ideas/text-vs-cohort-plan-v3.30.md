---
title: "Text vs cohort — amendment v3.30: audit of the published Twin-2K-500 digital twins against the population mean and a tuned regression"
type: plan-amendment
created: 2026-12-09
status: written and committed before any twin answer was compared with any rival (files downloaded and their structure inspected only)
version: v3.30
methodology: quantitative (re-analysis of public data)
---

# Amendment v3.30

**Why.** Our own results concern one questionnaire and open-weight models. The most-cited public benchmark for LLM digital twins, Twin-2K-500 (Toubia et al. 2025; CC BY 4.0), releases the twins' answers from 13 specifications, including GPT-4.1, GPT-4.1-mini, Gemini-2.5-Flash and a fine-tuned GPT-4.1-mini, to the wave-4 questions (heuristics-and-biases items and a pricing study, repeated from waves 1–3). The paper compares the twins with random guessing (59 %) and human test–retest (82 %), and reports 72 % for the twins. It reports no comparison with the population mean or with a regression on the same persona. This is exactly the rival our paper argues for. The audit tests whether our main finding transfers to another data set, other domains (judgment, pricing) and closed frontier models.

**Data.** For each specification, `responses_llm_imputed_formatted.csv` (twin answers to the wave-4 questions), `responses_wave4_formatted.csv` (the same people's wave-4 answers, the target) and `responses_wave1_3_formatted.csv` (their answers to the same questions in waves 1–3, part of the persona the twins saw). Rows are aligned by `TWIN_ID`. Columns: the formatted columns that are numeric in all three files and non-missing for at least half of the people. Normalisation per column: (x − min) / (max − min), with min and max taken from the wave 1–3 human answers only.

**Rivals** (no rival uses a person's own wave-4 answer). Cross-fitting over people, five folds, `default_rng(0)`.
- *M13*: the column mean of the wave 1–3 answers over all people (uses no wave-4 data at all; a twin could know it).
- *M4*: the column mean of wave-4 answers of the people in the other folds (the population mean in our sense).
- *R0*: the person's own wave 1–3 answer (test–retest, the paper's ceiling).
- *RS*: per column, a + b · own wave 1–3 answer, fitted on the other folds (regression toward the mean).
- *RR*: per column, ridge on all selected wave 1–3 columns of the person (missing values set to the column mean), penalty chosen by inner five-fold CV from 10^(−2…3).

**Measures.** Per person, the mean over the available columns of (i) normalised absolute error (accuracy = 1 − error, the paper's measure for numeric items) and (ii) normalised squared error. Contrasts twin − rival per person; 95 % intervals from 10,000 person bootstraps, seed 42. "Rival ahead" if the interval of (twin error − rival error) lies above zero, "twin ahead" if below, otherwise not distinguished. Also per task block (heuristics-and-biases vs pricing) as listed in the mapping file. A replication check: our accuracy for "Text Persona - GPT4.1-mini" should be close to the published 71.72 %; a difference is reported, not tuned away.

**Forecasts of the author.** RS and RR are ahead of every twin specification on both measures. M4 is ahead of most specifications on squared error. R0 is ahead of every twin. The fine-tuned twin is the closest to RS.

**What would change the paper.** If any specification is ahead of RS and RR, the claim that a tuned regression on the same input beats prompted models is narrowed accordingly, and this is stated in the abstract.

**Order.** This file → commit → one analysis script, run once → report all outcomes.
