---
title: "Text vs cohort — amendment v3.32: the language-model prior on a second, less public questionnaire (100NP)"
type: plan-amendment
created: 2026-12-09
status: registered before any 100NP item pair is judged and before the prior is evaluated on 100NP
version: v3.32
---

# Amendment v3.32

**Why.** v3.31 confirmed, on sealed IPIP-5 people, that the hosted models' judged item correlations help a 50-person cohort. Two objections remain: the IPIP-50 items and their correlations are public and may be recalled from training data, and the test used one instrument. 100NP (Henry & Mõttus; the 100 personality nuances panel, already used in v3.22) has different, less widely published items. The method is transferred unchanged.

**Data.** 100NP wave 1, the 50 items and the two histories (25 E+A items, 15 N+O items) and ten Conscientiousness targets exactly as constructed by `adapter_identity_100np.load_cohort` for v3.22 (HEXACO overlap excluded; 188 cohort people, 245 test people). These answers were analysed in v3.22 with other methods; the prior method has never been run on them.

**Prior.** The same four hosted models judge the correlation of each of the 1,225 item pairs, with the E11 prompt adapted only in the response scale ("1 (very inaccurate) to 5 (very accurate) as a description of themselves", the 100NP format); temperature 0, no reasoning; unparseable answers are retried with seeds 1 and 2, then left missing (set to 0 in the matrix). Four-model mean, projected to a correlation matrix.

**Method and rival.** Exactly as v3.31: Gaussian conditional mean with the prior correlations attenuated by κ ∈ {0.25, 0.5, 0.75, 1} chosen by five-fold CV inside N; means and SDs from the N people; rival P4-CV on the same N people. N ∈ {20, 50, 100} (the cohort has 188), 200 subsamples, `default_rng(3232)`; statistic and bootstrap as v3.31.

**H27 (primary): N = 50.** Confirmed if the upper bound of the 95 % interval of Δ_50 < 0; refuted if the lower bound > 0; else insufficient precision.

**Descriptive.** Each single-model prior; correlation of the judged with the cohort correlations; mean |r| of judged against cohort correlations (inflation).

**Forecast of the author.** H27 confirmed but smaller than on IPIP (Δ_50 between −0.005 and −0.02), because the items are less familiar and the test sample is small.

**Order.** This file and `np100_prior.py` → commit → pair judgements → one run → report.
