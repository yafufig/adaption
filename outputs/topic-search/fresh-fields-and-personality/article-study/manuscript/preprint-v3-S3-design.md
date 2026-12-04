## 3 Design

Everything in this section was fixed before any IPIP-5 target answer was read. The plan consists of a base version (v3) and eight amendments, each kept as a separate file. Section 3.8 lists them in order, with what was known when each was written. Full protocols are given in Section 7.

### 3.1 Data and the sealed confirmation sample

All data come from the IPIP-FFM raw-data archive of the Open-Source Psychometrics Project (release of 8 November 2018; 1,015,341 records). Respondents rated the 50 IPIP Big-Five markers [Goldberg 1992] on a 1–5 scale. A fixed lottery (`random.Random(28477)` < 0.025) drew 25,218 rows. Of these, 14,893 had IPC = 1, the archive's flag for a single submission from one network address, and complete answers. The eligible rows were put in one fixed random order. Four consecutive blocks of 3,600 rows in that order, IPIP-1 to IPIP-4, are open development data, each with 2,000 training and 1,600 test respondents. The 2,000 IPIP-4 training respondents are the cohort for every approach: every rival is fitted on them, every adapter is fine-tuned on them, and every in-context example is drawn from them.

The confirmation sample, IPIP-5, comes from a second lottery over the rows the first lottery passed over. `random.Random(50505)` was called once, in archive order and before filtering, for every such row, and selected it if the value was < 0.01. Of the 9,920 rows selected, 5,917 passed the filters. After a fixed permutation, the first 1,600 are the test people. The other 4,317 rows are a reserve, which a future plan version may use only if it is written before the rows are read. A blind manifest records only aggregates: archive and index digests, a SHA-256 commitment to the 1,600 × 10 target matrix, and counts of exact answer matches with earlier blocks. These counts found three test people whose 50-answer vectors match someone in IPIP-1 to IPIP-4, although their archive rows differ. Amendment v3.1 then fixed the rule, before any prediction. The primary analysis keeps all 1,600 people, because a coincident pattern in a fresh draw is a property of the population rather than a leak. Sensitivity analyses exclude matches by hash, without anyone inspecting them (one person under S-dup(a), three under S-dup(b)). An outcome that changes under either is labelled "not robust to duplicates".

Access to IPIP-5 is split in code. Predictions are made through a loader that returns only the 40 history columns. The loader for the targets raises an error until a predictions manifest has been committed. That manifest lists every approach in the plan, each either with the SHA-256 digest of its predictions or as "not tested", with a dated reason. The seal is procedural: the archive is public, and hosted models may have seen it in pre-training, which affects all five blocks alike.

### 3.2 Task and units

Each person contributes two problems with the same target, their ten Conscientiousness answers. In one, the history is their 20 Extraversion and Agreeableness answers; in the other, their 20 Emotional Stability and Openness answers. Every approach receives exactly these 20 answers, plus the item texts where it can read them, and the same cohort. Results are averaged over the two histories. The person is the unit for accuracy. The matched pair of people is the unit for the pairing contrast (Section 3.5).

### 3.3 Cohort rivals

The rivals (Table 1) run from no information to flexible non-linear learners. Ridge on item-level answers is the natural linear baseline for item-level personality prediction [Elleman et al. 2020]. P4, a ridge with α = 30, is the benchmark for every verdict. Its penalty was frozen without tuning, whereas P5, P6 and H9-b are tuned by cross-validation on the cohort. The order of the rivals therefore holds only at the given settings. Exploration later showed that α = 30 is under-regularised: CV selects α = 300. The benchmark was not replaced after this was seen. Instead, P4-CV is always reported as a qualifier. Where it changes a verdict, both verdicts are stated, but the consequences of a refutation against P4 still apply.

H9-a and H9-b read item text without using the cohort. H9-b reimplements a per-person nearest-neighbour regression on item embeddings [Abdurahman et al. 2024] from the source's description. The V-M1 mixtures ask whether non-linear response-style structure, which ridge cannot represent, beats ridge. With one component, the mixture of regressions is exactly P4. PS is a simple response-style rival; it does not reproduce the scale-use model of [Grimmond et al. 2025].

**Table 1.** Rivals on the same input: 20 history answers, with the 2,000 IPIP-4 training respondents as the cohort.

| Code | Model |
|---|---|
| P0 / P1 | Scale midpoint / cohort mean of each item |
| PS | Response style (answer histograms within domain × key) → ridge |
| P2 | Keyed domain scores of the history → ridge |
| P3 | Five-factor model, conditional expectation |
| **P4** | **Ridge on 20 standardised answers, α = 30 (benchmark)** |
| P4-CV | Same ridge, α by 5-fold CV (qualifier) |
| P5 / P6 / P7 | kNN / soft-impute [Mazumder et al. 2010] / gradient-boosted trees, tuned by CV |
| T0 | Item-text embeddings → ridge |
| H9-a / H9-b | Text-similarity rule / per-person kNN on item embeddings (no cohort) |
| V-M1 | Gaussian mixture or mixture of ridge regressions, K by CV |

### 3.4 Language-model approaches

The language-model approaches (Table 2) differ in how much of the cohort they can use.

**Table 2.** Language-model approaches.

| Code | Base model(s) | Cohort access | Role |
|---|---|---|---|
| T1 | Qwen3-0.6B, personal LoRA on a shared adapter | item marginals | confirmatory |
| T2 (R3) | Qwen3-4B-Base, pooled LoRA reader | full | confirmatory if it passes the gate |
| T5 | Qwen3.5-9B, same reader | full | confirmatory (H11) |
| T5 series | Qwen3.5-2B/4B, Qwen3.6-27B | full | descriptive; 4B is the fallback for H11 |
| T5-perm / T5-rep | as T5, histories permuted within key / repeat run | full | controls |
| v3.5 / v3.5.1 | platform-chosen and stronger recipes; Gemma-3-4B, gpt-oss-20b; batch size 8 | full | secondary / exploratory |
| R5 | qwen3.5-397b, deepseek-v4-flash, glm-5.2, gemma-4-31b-it | none | confirmatory |
| R5-icl | the same four, with 50 respondents in the prompt | sample | co-primary (H12) |

The pooled readers were fine-tuned on the Adaption platform on 40,000 rows: one row per training person, history and target item. Each prompt lists the 20 history statements with the person's answers, then the target statement, and the completion is one digit. A single LoRA recipe (rank 16, two epochs, learning rate 10⁻⁴, one platform iteration) was fixed in advance for every base. T5-perm keeps the targets but permutes the histories within domain and key, so comparing it with T5 shows whether the adapter learns answer–item pairing. The checkpoints revealed that the platform packs sequences at maximal batch size, which leaves only 184 optimiser steps. Amendment v3.5 had already registered recipe and model-family variants. v3.5.1 added small-batch runs after the T5-2B result on IPIP-4 had been seen, so those runs are exploratory.

The platform does not serve fine-tuned models, so the adapters are scored on a rented GPU with vLLM. The prediction is the expectation over the probabilities of the digits 1–5. The fine-tuning template is undocumented, and a first raw reading of T2 put almost no probability on digits. The reading format is therefore chosen by the lowest negative log-likelihood on 200 training people. A technical gate then requires more than 0.9 of the probability mass on the digits and at least 95% valid predictions.

R5 asks each hosted model for a JSON probability distribution over 1–5 for each target item, under fixed decoding: temperature 0, no reasoning, at most 1,500 tokens. Each person is scored with the real history, four within-key permutations of it, and no history. A model qualifies if, on training people, at least 95% of its responses are valid and its signal SD exceeds 0.05. The signal SD is the between-person SD left after subtracting repeat-call noise. Three derived predictors are fitted on training people only. R5-mc substitutes the cohort item means, R5-cal recalibrates each item, and R5-stack adds a cross-fitted β_j(R5 − P4) to P4. R5-icl prepends 50 randomly drawn training respondents, each with their history and target answers. This is the in-context imputation design of [Holtdirk et al. 2026] on our equal input. Under a platform limit of about 25 requests per minute per account, call volumes were fixed in advance (v3.3, v3.7). If R5 has not covered all 1,600 IPIP-5 people by the registered cutoff, it is confirmed on the first 800.

### 3.5 Metrics

For each approach, accuracy is the MSE over the ten target items. Δ = MSE(X) − MSE(P4), with 95% intervals from a paired bootstrap over people (10,000 draws).

An approach can lose to ridge because it has the wrong item means even while ordering people correctly. X-mc replaces X's item means, estimated on training people, with the cohort means. Level is L = MSE(X) − MSE(X-mc), and deviations are D = MSE(X-mc) − MSE(P1). By construction, L + D = MSE(X) − MSE(P1).

The pairing contrast C asks whether a prediction uses the link between a specific answer and a specific item. Test people in one random half are matched to people in the other half on the histogram of their history answers. For each pair, the difference between the two person-centred prediction profiles is multiplied by the difference between their person-centred answer profiles. C is this score on real histories minus its mean over four within-key permutations. Permuting within key keeps response style and domain level but breaks which answer belongs to which item. We call the result item pairing rather than nuance [Mõttus et al. 2017], because calibration (Section 3.6) attributes the ridge's C to heterogeneous factor loadings. Since one random pairing adds noise of its own, C̄ averages C over 50 pairings, with an interval from a bootstrap over people's influence values. LLM predictions can be compressed or exaggerated. C̃ = k·C rescales them to the amplitude of the ridge, with k = SD(P4)/SD(X) between people on training data. The equivalence bands for R5 are ±0.25·C̄(P4).

S1p asks whether an approach's pairing signal lies outside what ridge already extracts. It is the partial correlation between the approach's real-minus-permuted prediction and the answer, controlling for real and permuted ridge predictions along the regularisation path α ∈ {3, 30, 300, 3,000}. A positive S1p means information beyond ridge's regularisation path on the same cohort. It means neither information beyond the cohort nor higher accuracy. Its interval also includes the variance from refitting the path on bootstrapped training sets. Finally, N\* is the smallest cohort size, from 1 to 2,000, at which the better of P1 and P4, trained on 200 random subsamples of that size, matches a hosted model's MSE.

### 3.6 Calibration and controls

Every instrument was first tested on synthetic data with a known truth (E1). A five-factor model fitted to the IPIP-4 training respondents generated 200 data sets per condition, rounded to 1–5. Under the exact null, loadings and thresholds are equal within each domain × key group, so the true C is zero. The interval for C(P4) excluded zero from above in 1.0% of sets, below the 7.5% threshold. Empirical loadings with no item-specific signal already give C(P4) = 0.100, against 0.090 observed on IPIP-4. As a result, the registered power criterion was met trivially.

The same exercise exposed instrument defects, which amendment v3.4 fixed before IPIP-5 was opened. The registered subset statistic was biased downward (−0.077 under the null), which made "subset" nearly automatic. It was replaced by the path-controlled S1p. On synthetic nulls S1p gave false refutations in 0–7.5% of sets at a nominal 5%, and it had 100% power against non-linear signal outside the path. The registered negative control was underpowered: under the null it passed for P4 only 48% of the time. It became a criterion over 100 permutations of the target among test people. At least 78 of the 100 90% intervals must cover zero, and the mean C̃ must be equivalent to zero within ±0.25·C̄(P4). The under-regularised benchmark gained the P4-CV qualifier. A missing check for leakage into training was added: targets are permuted among training respondents before refitting, 100 times. For learners that use only the cohort, the 99% interval of the mean C̃ must contain zero. On IPIP-4 this check detects leakage of 5% of test people at z ≈ 9–11, but it cannot detect memorisation during pre-training. On IPIP-5, two placebo gates guard H3: if a ridge with α = 100 or α = 1,000 is "refuted" by S1p, H3 becomes exploratory.

### 3.7 Hypotheses and decision rules

Each hypothesis ends as confirmed, refuted, insufficient precision, or not tested with a stated reason. "For every X" requires each X to pass on its own. Refutations "for some X" use one-sided bootstrap p-values with Holm correction [Holm 1979].

**Table 3.** Confirmatory rules. L and U are the bounds of the 95% interval.

| H | Quantity | Confirmed | Refuted |
|---|---|---|---|
| H1 / H1+ | Δ (T1, T2, R5) | L > −0.02 / L > +0.10, every X | U < −0.02 / U < +0.10, some X |
| H2a | C̃̄(P4) − C̃̄(X) (T1, T2, T5) | L > 0 | not specified |
| H2b | C̃̄(X) | T1, T2, T5: L > 0. R5: 90% CI within ±0.25·C̄(P4) | U < 0. R5: L > 0 or U < 0 |
| H3 | S1p(X), if L of C̃̄ > 0 | U < 0.02 and L ≤ 0 | Holm p < 0.05 (takes precedence) |
| H4 | N\* (R5) | ≤ 50 | > 200 |
| H9 | MSE(R5) − best no-cohort rival | U < 0 | L > 0 |
| H10a / H10b | R5-mc − P1 / R5-stack − P4 | L > −0.02 / L > −0.005 | U < −0.02 / U < −0.005 |
| H11a / H11b | T5 − P4 / T5-stack − P4 | L > −0.02 / L > −0.005 | U < −0.02 / U < −0.005 |
| H11c | C̃̄(T5) − C̃̄(T5-perm) | L > 0 | — |
| H12a–c | R5-icl, rules of H11a, H10b, H2b | | |
| H13 | V-M1 − P4 | gain: U < −0.01 | failure (predicted): L > −0.01 or K = 1 |

Scenario rules were fixed with the hypotheses. If H10a is confirmed, the thesis becomes "no individual information beyond the cohort mean". If H10b or H11b is refuted, the paper turns to where language models add to the cohort, and that result must be replicated on external retest corpora before submission. If T5-9B is not scored, H11 is tested on T5-4B and reported as a claim about that class.

### 3.8 Registration timeline and disclosures

v2 was frozen on 4 December 2026, after pre-tests on IPIP-4. On the same day, after three independent reviews, v3 added the null calibration, L/D, C̃ and the three-outcome rules. Amendments v3.1 to v3.5.1 followed that day: duplicate handling and split access; R5-icl and the T5 series; call volumes; adapter variants; and, last, the v3.4 instrument repairs. On 5 December, v3.6 added the cohort curve and the closed prediction list, and v3.7 fitted call volumes to the user's preprint deadline. No version was written after any IPIP-5 target was read.

Two disclosures follow. First, S1p and the new negative-control criterion were chosen after their values had been seen on the open IPIP-4 and IPIP-1. Their confirmatory force therefore rests entirely on IPIP-5 having remained closed, and the originally registered versions are reported alongside. Second, IPIP-4 has been analysed repeatedly, so Section 4 is exploration, not confirmation.
