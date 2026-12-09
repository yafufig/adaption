---
title: "Text vs cohort — amendment v3.31: language-model item correlations as a prior for a small cohort (sealed reserve rows 3200-3999)"
type: plan-amendment
created: 2026-12-09
status: pre-registered; written and committed before any target of these rows is read
version: v3.31
methodology: quantitative
reserve_seen: false
---

# Amendment v3.31

**Why.** The paper finds that language models are poor respondents but know the questionnaire: their judged item correlations are close to human ones (Section 4, E11). An internal review proposed testing them as a *prior* rather than as respondents. Exploration on open IPIP-4 (`llm_prior_explore.py`, `llm-prior-explore-v1.json`, `llm-prior-explore.json`; log 2026-12-09) found that shrinking toward the judged correlations failed as first specified, because the judged correlations are inflated (mean |r| 0.19 against 0.135), and that a version with the judged correlations attenuated by a factor κ chosen by cross-validation inside the small cohort beat the tuned ridge on the same people at N = 10 to 100. That version, and the size N = 50, were chosen after seeing open test people; this test on sealed people is the check.

**Data.** IPIP-5 reserve rows 3200-3999 in the fixed order (800 people, the next block after v3.28). Inputs: the two 20-item histories (E+A, ES+O), as in the main study; targets: the ten Conscientiousness items, read only after the manifest is committed. Cohorts: subsamples of the 2,000 IPIP-4 training people, 200 per N, `default_rng(3131)`.

**Prior.** R = the element-wise mean of the judged 50 × 50 correlation matrices of Qwen3.5-397B, DeepSeek-V4-Flash, GLM-5.2 and Gemma-4-31B (E11 R5 pair judgements, collected 2026-12-05/06), projected to the nearest correlation matrix with eigenvalues ≥ 0.001. Its sha256 is stored in the manifest. No model is called for this test.

**Method (X).** For a cohort of N people and one history h: means and standard deviations of the 30 relevant items (20 history, 10 target) from the N people; correlation matrix I + κ (R − I) restricted to those items; forecast = Gaussian conditional mean of the targets given the history. κ ∈ {0.25, 0.5, 0.75, 1} chosen by five-fold CV inside the N people (folds by position, `arange(N) % 5`). Forecasts are averaged over nothing: each history gives its own forecast, and the MSE is averaged over both histories, as everywhere.

**Rival.** P4-CV fitted on the same N people (ridge on the 20 history answers, α from the usual grid by five-fold CV inside the N people). Also shown: P1 (the N people's item means) and the full-cohort P4-CV (N = 2,000).

**Statistic.** For each subsample s, D_s = MSE(X) − MSE(P4-CV) over the 800 people; Δ_N = median over s. 95 % interval: 2,000 bootstrap draws that resample people and subsamples jointly, `default_rng(42)`.

**H26 (primary, one test): N = 50.** Confirmed (the language-model prior helps) if the upper bound of the 95 % interval of Δ_50 < 0; refuted if the lower bound > 0; otherwise insufficient precision.

**Secondary (descriptive).** Δ_N at N = 10, 20, 100, 200; κ fixed at 0.5; each of the four single-model priors; the share of subsamples with D_s < 0; the published scoring key as a prior (it has no cross-domain entries, so it equals P1, shown as a control). If the five further models' pair judgements (started 2026-12-09) are complete before the manifest, a nine-model mean is added as a secondary row; otherwise not.

**Forecasts of the author.** H26 confirmed, with Δ_50 between −0.01 and −0.03; Δ_200 not distinguished from zero.

**What would change the paper.** If confirmed, the paper gains a constructive result: language models are useful as priors on questionnaire structure for small cohorts, not as respondents. If refuted or not distinguished, the exploratory gain is reported as not replicated.

**Order.** This file and `reserve5.py` → commit → forecasts computed and hashed → manifest commit → one run → report every outcome.

**Reserve after this block.** 317 rows.
