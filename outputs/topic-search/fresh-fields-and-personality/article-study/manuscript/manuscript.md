---
title: "What Does a Personal LoRA Keep from a Questionnaire? Item–Response Pairing, Prediction Error, and Retest Transfer"
version: "v0.2 (draft, not externally reviewed)"
date: "2026-12-04"
---

# Abstract

Personalized language models can learn how a respondent uses a rating scale and which answer the respondent gave to which question. A gain in telling respondents apart can come from either source. We isolate the second by training each respondent's low-rank adapter on their true item–response history and, as a control, on eight histories in which the responses are permuted among items of the same domain and keying direction. The permutation leaves the respondent's response frequencies in every domain-by-key group unchanged. We evaluate on held-out respondents and on target items absent from the personal history, including a second measurement occasion. The primary outcome is the reduction in squared error obtained by assigning two matched respondents' predictions to their correct owners rather than swapping them, after removing each respondent's mean level.

Across 3,744 evaluated respondents from four public instruments, a rank-4 adapter on the last MLP projection of Qwen3-0.6B gained from the true pairing in two disjoint IPIP-50 samples (0.041 MSE units, 95% CI 0.021–0.060, and 0.047, 0.029–0.064; 800 pairs each) and on the retest occasion of the 100 Nuances of Personality panel (0.055, 0.012–0.101; 122 pairs). The pre-specified joint criterion on Twin-2K-500 BFI-44 and the HEXACO-100 retest was not met. Rank-based versions of the effect were not distinguishable from zero in any corpus. Qwen2.5-1.5B showed the effect in the second IPIP sample but not on the 100NP retest; SmolLM2-135M showed it nowhere. Ridge regression applied to the same true and permuted histories showed a pairing contrast about twice as large as the adapter's on both IPIP samples (paired difference +0.052, 0.030–0.073, and +0.050, 0.031–0.070). In a fresh IPIP-50 sample analysed under a protocol frozen before the data were opened (1,600 respondents), the adapter's pairing effect replicated a third time (+0.046, 0.026–0.066), but stacking the adapter onto ridge did not reduce error (ΔMSE −0.0008, −0.0034 to 0.0017, inside the pre-declared equivalence margin of ±0.005). In ordinary prediction error, ridge regression on the same history beat every personal adapter (Qwen3-0.6B exceeded ridge MSE by 0.33–0.62), and giving Qwen3-0.6B the same history in its prompt was also worse than ridge. A conditional pairwise training objective that cancels group-level response offsets increased validation MSE and was not carried forward.

The adapter therefore keeps some information about which answer belongs to which question, and part of it transfers to a later session, but that information is a subset of what a linear model on the same items already extracts, and the adapter is an inferior predictor of the answers themselves. Evaluations of personalized survey prediction need both a pairing control and an absolute-error baseline that sees the same input.

# 1 Introduction

Personal parameter-efficient fine-tuning stores a user's history in adapter weights and has been proposed as an alternative to placing the history in the prompt [OPPU]. In survey and personality simulation, the same idea promises a "digital twin" that answers new questions as a particular person would [Twin-2K-500; Park et al.]. Two kinds of personal information are available in a questionnaire history. The first is response style and level: how often the person uses each scale point within a content domain, including on reversed items. The second is the pairing of specific answers with specific statements, which psychometrics calls item-level or nuance information [Mõttus nuance papers]. Both can make a personalized model's predictions differ between people. Only the second requires the model to read which statement received which answer.

Common metrics do not separate them. A model that only learns a person's typical answer per domain can already beat a pooled model on held-out items and can tell many respondents apart. Recent work on LLM digital twins shows that much of the apparent individual fidelity is reproduced by item-mean surrogates and person-level shifts [Item-Mean Surrogates]. A direct test needs an intervention on the history that destroys the item–answer pairing but keeps everything else the adapter could use.

We use such an intervention: within each respondent, domain and keying direction, we permute the responses among items. Each respondent keeps the same multiset of answers in every domain-by-key cell. We train identical adapters on the true and permuted histories and ask whether the true history yields better owner assignment of predictions on items that are not in the history. Matching respondents on their history histograms makes the assignment task hard for any style-only predictor.

We ask three questions:

1. **Pairing.** Does the adapter's predictive difference between people depend on which answer was given to which item?
2. **Transfer.** Does that dependence survive when the targets come from a different measurement occasion?
3. **Accuracy.** Is the adapter a good predictor of the answers, relative to simple baselines that receive the same history?

Contributions. (i) A within-person, within-key permutation control for personal adapters that holds response frequencies fixed, paired with a matched-respondent assignment metric. (ii) Frozen-protocol tests across four public instruments, two of them with a retest, three model families and two disjoint samples, with negative results reported alongside positive ones. (iii) Evidence that the pairing effect and absolute accuracy diverge: the effect exists for one model in three tests, while ridge regression is more accurate everywhere. (iv) A reference showing that a linear model trained on other respondents extracts about twice as much pairing information from the same histories, and a frozen test on a fresh sample showing that the adapter adds nothing practically relevant to that model.

# 2 Related work

**Personal adapters.** OPPU gives each user a parameter-efficient module trained on that user's history and compares it with prompting and retrieval [Tan et al., arXiv 2402.04401]. Aplaud adapts this idea to survey respondents on Pew ATP and GSS with 7B models; its experiments include OPPU and a shared LoRA, while its own method adds a compact user-specific correction rather than a full per-user adapter [Li et al., arXiv 2609.04738, §3.1]. In the parts of Aplaud we could read, the baselines are other LoRA variants and LLM profile/RAG methods; we did not find an item-mean, ridge or collaborative-filtering baseline, nor a shuffled-history control. These works establish that per-user adapters can help; they do not ask which part of the history the adapter uses.

**Simple baselines for individual prediction.** Item-Mean Surrogates reports that the per-item population mean beats LLM surrogates on all four datasets it studies, that stable person-by-item signal is about 8.5 times the person-level signal, and that earlier answers to the same items recover 58% of it against about 10% for the LLM [Ahn, Mao, Lee, arXiv 2608.29455v2, §2.1–2.2]. Their LLMs receive personas in the prompt; no per-respondent adapter is trained. GEMS compares LLM fine-tuning with graph models and classical methods for close-ended human simulation [Suh, Moon, Chang, ACL 2026]. In its imputation setting on Twin-2K-500, where 60% of a held-out respondent's answers are hidden and the rest plus all training respondents are available, few-shot fine-tuned 7–8B LLMs reach 66.36% exact-option accuracy against 62.77% for matrix factorization (Tables 1 and 5). That result runs opposite to our accuracy finding, with a different metric, a larger pooled model and a broader question set; Section 4.6 tests the closest analogue we could run.

**Item-level information in psychometrics.** Personality nuances — item variance not shared with facets — show rank-order stability and cross-rater agreement [Mõttus et al., JPSP 2019; full text not re-checked for this draft]. Response-style models predict a person's answers in a held-out domain from how they use the scale [Grimmond, Brown, Hawkins, PNAS 2025; full text not re-checked for this draft]. Our permutation is designed against exactly that alternative: it keeps every response-style statistic computable within a domain-by-key group and destroys only the item assignment.

**Controls for personalization.** Whether each user needs private adapter weights at all is itself under study: LINEUP decouples personalization from per-user LoRA [Sui et al., arXiv 2610.02353], and VISTA maps a latent profile inferred from a few survey answers to a steering intervention in a frozen LLM [Xu et al., arXiv 2610.23702]. Owner-swap controls, which give a model another person's history, are a common check. To our knowledge, no prior study applies a within-person, within-key permutation to a per-person adapter's input and pairs it with an absolute-error baseline on the same input. We read the methodological contribution narrowly: it is a control, and the substantive results concern one adaptation recipe.

# 3 Design

## 3.1 Data

| Corpus | Train / held-out respondents | Personal histories (items) | Targets | Occasion of targets |
|---|---|---|---|---|
| Twin-2K-500, BFI-44 | 1,655 / 195 | E+A (16), N+O (18) | C (9) | same session |
| HEXACO-100 retest | 208 / 104 | E+A (32), X+O (32) | C+H (32) | T2, median 13 days later |
| IPIP-50, sample 1 | 2,000 / 1,600 | E+A (20), ES+O (20) | C (10) | same session |
| IPIP-50, sample 2 (disjoint) | 2,000 / 1,600 | E+A (20), ES+O (20) | C (10) | same session |
| IPIP-50, sample 3 (R2, disjoint) | 2,000 / 1,600 | E+A (20), ES+O (20) | C (10) | same session |
| 100 Nuances of Personality | 188 / 245 | E+A (25), N+O (15) | C (10) | T2 |

*Respondent counts are after exclusions. HEXACO histories and targets exclude four interstitial altruism items. The 100NP split excludes all 416 respondents who also appear in the HEXACO panel, before splitting.*

Twin-2K-500 is a public Hugging Face dataset of an online panel; we use its BFI-44 block. HEXACO-100 retest data come from the public supplement of a PLOS ONE article (CC BY 4.0); wave linkage follows the authors' export order and was checked by reproducing the published facet scores on training respondents. IPIP-50 comes from the Open Psychometrics raw-data archive. We drew 2.5% of rows by a fixed lottery (seed 28477), kept rows with `IPC=1` and all 50 answers in 1–5 (14,893 of 25,218 sampled rows), and fixed one random order (seed 99860); samples 1, 2 and 3 are consecutive disjoint blocks of 3,600 rows in that order (records 0–3,599, 3,600–7,199, 7,200–10,799), and records 10,800–14,399 are reserved for Section 4.6. 100 Nuances of Personality (100NP) comes from its OSF repository; we excluded the 416 respondents who also appear in the HEXACO panel, checked the identifier linkage against all 2,496 available ratings of six shared items, and kept 433 of the remaining 455 respondents with complete answers on the selected items.

Keying is official for BFI, IPIP and HEXACO. For 100NP it is the empirical sign of each item against three anchor items per domain on training respondents; only three openness items passed this filter. The 100NP T1 scale has six categories; in inputs the two middle categories are merged, and T2 outcomes are rescaled linearly to 1–5.

## 3.2 Models and adaptation

Each item is presented independently with a fixed instruction ("Choose 1 (strongly disagree) … 5 (strongly agree).", "Statement: …", "Answer: "). The prediction is the expectation of the answer under the softmax over the five digit tokens at the final position. The base model is frozen.

A pooled adapter of rank 4 on the down-projection of the last MLP block is fitted, for 60 AdamW steps, to the per-item answer distributions of the training respondents, including the target items. A personal adapter of the same rank and location is then fitted on top of it to one history of one held-out respondent: 35 AdamW steps, learning rate 0.005, cross-entropy on the five answer tokens, fixed initialization seed. The same recipe is used for the true history and for each of eight permuted histories.

Because the adapter acts on the last MLP of a frozen model, it changes only the final hidden state at the answer position. In effect each personal adapter is a person-specific low-rank map from the frozen item representation to the five answer logits. We verified numerically that caching the inputs of the last down-projection reproduces the full-model logits under a random update (tolerance 1e-5).

Models: Qwen3-0.6B (primary), SmolLM2-135M-Instruct (all frozen tests), Qwen2.5-1.5B-Instruct (second IPIP sample and 100NP, added after the first results).

## 3.3 Permutation control

Within each held-out respondent and each domain-by-key group of a history, responses are permuted among the group's items. Each permuted history has exactly the respondent's histogram in every group. Eight independent permutations are drawn per history. Their predictions are averaged before scoring; because the primary metric is linear in the predictions, this equals averaging the eight scores.

## 3.4 Matching and metric

Held-out respondents are split at random into two halves and matched one-to-one by the Hungarian algorithm on the L1 distance between their history histograms. No target data enter the matching. For a pair (u, v) and target items i, the assignment gain is

$$ g(u,v) = \frac{1}{I}\sum_i (\hat y_{u i} - \hat y_{v i})(y_{u i} - y_{v i}), $$

which equals half the reduction in summed squared error obtained by assigning the predictions to their owners rather than swapping them. In the centered version, each respondent's mean over target items is subtracted from predictions and outcomes before computing g. The primary statistic is the centered gain with the true history minus the centered gain with the averaged permuted histories, averaged over the two histories. Uncertainty: 10,000 bootstrap resamples of pairs, conditional on the fitted models, histories and matching.

Secondary metrics: the same contrast on unit-variance and rank-transformed profiles; per-respondent MSE; paired differences in MSE against the pooled adapter, ridge on item responses and ridge on domain-by-key histograms, bootstrapped over respondents.

## 3.5 Baselines

- **Pooled adapter**: the shared adapter without a personal step.
- **Ridge on items** (alpha 30, standardized): regresses each target item on the history items, fitted on training respondents.
- **Ridge on histograms**: the same on the five-bin histograms of each domain-by-key group of the history.
- **In-context** (100NP only): Qwen3-0.6B with the respondent's true T1 history in the prompt.

Ridge uses the target items of other respondents. The adapters see the target items only through the pooled step. The comparison therefore concerns the regime in which target items have been answered by a training cohort.

## 3.6 Pre-specified decisions

The Twin/HEXACO confirmation was frozen after development runs and before any held-out evaluation. A replication required, in each corpus, a positive point estimate in both histories and a 95% lower bound above zero. An interval inside [−0.02, 0.02] was pre-declared as a small effect. IPIP sample 1 was frozen from the codebook before parsing the response file; the 100NP analysis and IPIP sample 2 were frozen before their models were run. The ridge reference (R1) was frozen as a re-analysis of already-opened data. The stacking test (R2) was frozen before IPIP sample 3 was opened, with a primary statistic, an equivalence margin and four decision outcomes (Section 4.5); its exploratory counterpart on 100NP uses opened data. The history-conditioned fine-tuning test (R3, Section 4.6) was frozen before the training dataset was built. Sensitivity analyses on unit/rank profiles and the T2-calibrated pooled adapter were added after the first results and are reported as such.

# 4 Results

## 4.1 Primary pairing effect

| Corpus | Pairs | Qwen3-0.6B | SmolLM2-135M | Qwen2.5-1.5B |
|---|---:|---:|---:|---:|
| Twin BFI | 97 | +0.032 [−0.023, +0.083] | −0.007 [−0.027, +0.013] | — |
| HEXACO T1→T2 | 52 | +0.006 [−0.029, +0.043] | +0.012 [−0.005, +0.031] | — |
| IPIP-50, sample 1 | 800 | **+0.041 [+0.021, +0.060]** | +0.005 [−0.003, +0.012] | — |
| IPIP-50, sample 2 | 800 | **+0.047 [+0.029, +0.064]** | — | **+0.029 [+0.011, +0.047]** |
| 100NP T1→T2 | 122 | **+0.055 [+0.012, +0.101]** | +0.011 [−0.008, +0.031] | +0.026 [−0.009, +0.060] |

*Centered assignment gain, true minus permuted history, in MSE units on the 1–5 scale. Bold: the pre-specified criterion is met (both histories positive and lower bound above zero).*

Twin and HEXACO. The two Qwen3 histories disagreed in sign in both corpora (Twin +0.091 and −0.027; HEXACO −0.002 and +0.015), so the joint criterion failed. Neither interval is inside the small-effect band; with 52 HEXACO pairs, effects as large as those in IPIP remain compatible.

IPIP-50. Both histories were positive in both samples (sample 1: +0.046, +0.035; sample 2: +0.054, +0.039).

100NP retest. Both histories were positive (+0.048, +0.061). The targets were rated on a different day by respondents who never appear in HEXACO. Recalibrating the pooled adapter on training respondents' T2 answers left the effect positive (+0.066 [+0.023, +0.113]).

## 4.2 Scale and rank

| Corpus | Unit-variance profile | Rank profile |
|---|---:|---:|
| Twin | +0.010 [−0.064, +0.086] | −0.002 [−0.073, +0.070] |
| HEXACO | −0.011 [−0.082, +0.057] | −0.013 [−0.086, +0.057] |
| IPIP-50, sample 1 | +0.013 [−0.009, +0.035] | +0.019 [−0.004, +0.041] |
| IPIP-50, sample 2 | **+0.027 [+0.007, +0.048]** | +0.018 [−0.003, +0.040] |
| 100NP | +0.027 [−0.042, +0.098] | +0.035 [−0.038, +0.109] |

*Qwen3-0.6B, true minus permuted, unit-free profile metrics. In sample 2 Qwen2.5-1.5B gave +0.024 [+0.003, +0.046] and +0.014 [−0.008, +0.037].*

The centered gain depends on prediction amplitude: for two respondents with answers (4, 2) and (2, 4), exact predictions give a gain of 4 and MSE 0, while (5, 1) and (1, 5) give 8 and MSE 1. After amplitude is removed, only the second IPIP sample keeps an interval above zero. The rank contrast is positive in four of five corpora but never excludes zero. We therefore claim an effect on the centered assignment metric, with partial support after amplitude normalization, and no established effect on rank order. Because the control arm averages eight adapters, its normalized profiles are less noisy than a single adapter's; this biases the profile contrasts toward zero.

## 4.3 Accuracy

| Corpus | Qwen3 LoRA | Pooled | Ridge | Histogram ridge | LoRA − ridge |
|---|---:|---:|---:|---:|---:|
| Twin | 1.456 | 1.216 | 0.896 | 0.944 | +0.559 [+0.456, +0.667] |
| HEXACO | 1.743 | 1.409 | 1.204 | 1.165 | +0.539 [+0.443, +0.641] |
| IPIP-50, sample 1 | 1.937 | 1.529 | 1.321 | 1.366 | +0.616 [+0.579, +0.651] |
| IPIP-50, sample 2 | 1.909 | 1.487 | 1.311 | 1.351 | +0.598 [+0.564, +0.634] |
| 100NP | 1.259 | 1.064 | 0.925 | 0.971 | +0.334 [+0.276, +0.392] |

*MSE on the 1–5 scale, mean over two histories. Last column: paired difference with 95% CI, bootstrapped over respondents. Point MSEs are not comparable across corpora.*

The personal step made predictions worse than the pooled adapter in every corpus. Qwen2.5-1.5B did not close the gap (IPIP sample 2: +0.528 [+0.495, +0.561] over ridge; 100NP: +0.444 [+0.387, +0.505]). In 100NP, Qwen3-0.6B with the same T1 history in its prompt reached MSE 1.333 (ridge +0.408 [+0.349, +0.467]); its centered assignment gain was 0.019, against 0.128 for the personal adapter and 0.145 for ridge. Giving the pooled adapter the training respondents' T2 distributions did not remove the gap to ridge (HEXACO +0.522, 100NP +0.348).

A personalized model can therefore separate respondents in the assignment metric while predicting their answers much less accurately. On Twin, the adapter's absolute centered assignment gain (0.335) was nominally above ridge's (0.312) with an MSE higher by 0.56.

## 4.4 How much pairing does a linear model extract? (R1)

The adapter's positive contrast says that it uses the pairing; it does not say how much of the available pairing information it uses. We froze a re-analysis (R1) that applies the same contrast to ridge. Ridge is fitted once on training respondents' true histories; we apply it to each held-out respondent's true history and to the same eight permutations the adapters saw, and score the centered assignment gain exactly as for the adapter (R1a). A second version refits ridge in a world where training and test histories are both permuted (R1b). For IPIP-1, IPIP-2 and 100NP we re-ran the frozen Qwen3-0.6B code, which reproduced the published contrasts to within 4·10⁻⁴ (largest gap, 100NP: 0.0544 vs 0.0548), and computed the paired difference.

| Corpus | Pairs | Ridge contrast (R1a) | LoRA contrast | Ridge − LoRA (paired) |
|---|---:|---:|---:|---:|
| Twin | 97 | +0.069 [+0.023, +0.114] | +0.032 [−0.023, +0.083] | — |
| HEXACO T1→T2 | 52 | −0.003 [−0.045, +0.043] | +0.006 [−0.029, +0.043] | — |
| IPIP-50, sample 1 | 800 | +0.092 [+0.074, +0.112] | +0.041 [+0.021, +0.060] | **+0.052 [+0.030, +0.073]** |
| IPIP-50, sample 2 | 800 | +0.097 [+0.080, +0.114] | +0.046 [+0.029, +0.064] | **+0.050 [+0.031, +0.070]** |
| 100NP T1→T2 | 122 | +0.093 [+0.059, +0.131] | +0.054 [+0.011, +0.100] | +0.039 [−0.018, +0.099] |

*Centered assignment gain, true minus permuted history, same pairs and permutations for both models. R1b gives the same picture (IPIP-1 +0.088, IPIP-2 +0.093, 100NP +0.073). Twin and HEXACO LoRA values are from the frozen run; no paired difference was computed there.*

The frozen decision rule (lower bound above zero in at least two of the three corpora, all point estimates positive) was met: in this regime the adapter extracts less pairing information than a ridge model that reads the same items and has seen other respondents, roughly half on IPIP. Two further readings follow. First, the HEXACO null is not specific to the adapter: ridge shows no pairing contrast on that retest either, so the HEXACO test had little pairing signal to detect. Second, on the 100NP retest the adapter's contrast is closer to ridge's, and the paired difference is not resolved.

## 4.5 Does the adapter add anything to ridge? (R2, frozen, fresh sample)

R1 leaves two readings. Either the adapter extracts a smaller part of the same information ridge uses (A), or it holds item-text information ridge lacks and loses on calibration (B). Under B, a combination of ridge and the adapter should be more accurate than ridge, and the gain should require the true pairing. We froze this test before opening IPIP sample 3 (records 7,200–10,799; 2,000 training and 1,600 held-out respondents). For each history and target item, a linear regression `y ~ ridge + adapter` is fitted on training respondents, using 5-fold cross-fitted ridge predictions and personal adapters trained on their own histories, and applied unchanged to held-out respondents. A second stack uses the adapter trained on permuted histories. The primary statistic P1 is MSE(stack) − MSE(ridge), with a practical margin of ±0.005 (about 0.4% of ridge's error). P2 is MSE(stack) − MSE(stack with permuted adapter). P3 repeats the primary pairing contrast of Section 4.1 under the same criterion.

| Statistic (IPIP-50 sample 3, Qwen3-0.6B, 1,600 respondents / 800 pairs) | Estimate [95% CI] |
|---|---:|
| P1: MSE(stack) − MSE(ridge) | −0.0008 [−0.0034, +0.0017] |
| P2: MSE(stack) − MSE(stack, permuted adapter) | −0.0000 [−0.0008, +0.0008] |
| P3: centered pairing contrast of the adapter | **+0.046 [+0.026, +0.066]** (histories: +0.034, +0.058) |
| MSE: ridge / pooled adapter / personal adapter / stack | 1.353 / 1.540 / 1.937 / 1.353 |

The P1 interval lies inside the equivalence margin, which the frozen rule reads as A: in this regime the personal adapter adds no practically relevant information to ridge. The stack put weights of 0.5–1.0 on ridge and −0.05 to +0.15 on the adapter across the 20 history-by-item regressions. P3 met the replication criterion, so the adapter's pairing effect was observed for the third time on new respondents. The two results are compatible: the adapter uses the pairing, and ridge already captures what it uses.

The exploratory run on the opened 100NP retest gave P1 −0.009 [−0.028, +0.011] and P2 +0.004 [−0.004, +0.013], which the same rule classes as insufficient precision. A second-scale branch with Qwen3-4B on sample 3 is reported in Section 4.5.1.

### 4.5.1 Qwen3-4B (secondary)

[R2 4B results.]

## 4.6 A pooled model fine-tuned to read the history (R3)

[R3 results.]

## 4.7 A conditional training objective (validation only)

To remove group-level offsets from training, we trained adapters with a pairwise conditional likelihood: for two items of the same domain and key with different observed answers, the loss compares the summed log-probabilities of the observed assignment with the swapped one. Any per-group shift of the answer logits cancels, which we verified programmatically. On validation data the conditional adapter's pairing contrast was +0.081 [−0.065, +0.229] (Twin) and +0.074 [+0.002, +0.144] (HEXACO), but MSE rose from 1.482 to 3.139 and from 1.744 to 2.546. The objective is uncalibrated by construction, and we did not carry it into the confirmation. We report it as a negative result.

# 5 Discussion

**What the adapter keeps.** Against a permutation that holds every within-group response frequency fixed, the personal adapter on Qwen3-0.6B separates matched respondents better with the true history in three independent IPIP-50 samples and on a retest occasion of a different instrument. The pairing signal is therefore not only a by-product of response style. It is small: about 0.04–0.05 MSE units of centered assignment gain, against absolute centered assignment gains for ridge of 0.11 (IPIP sample 3) and 0.145 (100NP), and it is not detectable when profiles are rescaled to unit variance or ranks, except in one sample.

**What it does not add.** Two measurements locate this signal relative to a linear model. Ridge, applied to the same true and permuted histories, shows twice the pairing contrast (R1). A frozen stacking test on a fresh sample shows that the adapter's predictions do not reduce ridge's error (R2). The simplest account is that the adapter recovers part of the inter-item covariance that ridge estimates directly from the training cohort, through the pooled step and the item representations of the frozen model. We did not find evidence that reading item text gives the adapter information that ridge lacks.

**Transfer.** The retest result on 100NP shows that the pairing signal carries to answers given on another day. The HEXACO retest gave no signal, but ridge showed none there either, so that null says little about the adapter. Transfer for Qwen2.5-1.5B was not established.

**Accuracy and metrics.** Personalization lowered accuracy relative to the pooled adapter in every corpus, while still separating respondents. An evaluation that reports only discrimination, or only a pairing contrast, would have called this adapter a success. We recommend that evaluations of personalized survey prediction report (a) a pairing control that preserves response frequencies, (b) absolute error against a regression baseline that sees the same input and the same training cohort, and (c) whether the personalized predictions add to that baseline.

**What would change these conclusions.** A personal adapter that beats ridge in MSE and whose advantage disappears under the permutation; a pooled model conditioned on the history (Section 4.6) that does so; or a regime without a training cohort for the target items, where ridge is not available.

## Limitations

- One adaptation recipe: rank 4 on the last MLP down-projection, 35 steps, fixed seed; 15–32 history items. Larger or deeper adapters, more steps, or larger models may behave differently.
- Target items were available on the training cohort; the comparison with ridge concerns that regime. Fully new items were not tested.
- Intervals are conditional on the fitted models, the permutation draws and the matching; training-seed variation is not included.
- Twin and HEXACO were underpowered for effects of the size seen in IPIP. The two IPIP samples come from one archive; repeat respondents with different network addresses cannot be excluded.
- The 100NP keying is estimated empirically, only three openness items passed, and its scale was transformed.
- Outcomes are questionnaire answers. Nothing here concerns personality beyond the questionnaire.
- Qwen2.5-1.5B was added after the first results; its 100NP run uses already-opened respondents.
- R1 is a frozen re-analysis of opened data, not an independent test. R2 on IPIP sample 3 is the only frozen test of the stacking question; its intervals are conditional on the fitted models and the stack weights.
- The Qwen3-4B branch caches hidden states in bfloat16 because the float32 model does not fit in memory; the head and adapters run in float32. The change of the cache check is recorded as protocol amendment v1.1 before 4B results were seen.
- Section 4.6 rests on one training run on a commercial platform without a settable seed.

# 6 Conclusion

A rank-4 personal adapter on a frozen language model keeps some information about which answer a respondent gave to which questionnaire item. The signal replicates on new respondents and carries to a retest. It is roughly half of what ridge regression on the same items extracts, it adds nothing to ridge in a fresh frozen test, and the adapter's predictions are less accurate than ridge's in every corpus. Claims that personal adapters capture an individual should be checked against both a frequency-preserving permutation and a regression baseline on the same input.

# Data and code availability

Code, frozen protocols, input hashes and aggregate results: repository directory `outputs/topic-search/fresh-fields-and-personality/article-study`. Raw responses and weights are fetched from their original sources by `tools/fetch_inputs.py`; individual answers are not redistributed.
