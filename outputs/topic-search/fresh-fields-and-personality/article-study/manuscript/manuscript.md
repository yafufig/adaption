---
title: "What Does a Personal LoRA Keep from a Questionnaire? Item–Response Pairing, Prediction Error, and Retest Transfer"
version: "v0.3 (draft; internal review round 1 addressed)"
date: "2026-12-04"
---

# Abstract

Personalized language models can learn how a respondent uses a rating scale (how often they choose each answer within a trait domain) and which answer they gave to which question. A gain in telling respondents apart can come from either source. We isolate the second by training each respondent's low-rank adapter on their true item–response history and, as a control, on eight histories in which the responses are permuted among items of the same domain and keying direction. The permutation leaves the respondent's response frequencies unchanged within every group of items that share a trait domain and a scoring direction. We evaluate on held-out respondents and on target items absent from the personal history, including a second measurement occasion. The primary outcome is the reduction in mean squared error (MSE, on the 1–5 answer scale) obtained by assigning two matched respondents' predictions to their correct owners rather than swapping them, after removing each respondent's mean level; we report it as the difference between true and permuted histories.

Across 3,744 held-out respondents from four public instruments in the original confirmatory tests, a rank-4 adapter on the last MLP projection of Qwen3-0.6B gained from the true pairing in two disjoint IPIP-50 samples (0.041 MSE units, 95% CI 0.021–0.060, and 0.047, 0.029–0.064; 800 pairs each) and on the retest occasion of the 100 Nuances of Personality panel (0.055, 0.012–0.101; 122 pairs). The pre-specified joint criterion on Twin-2K-500 BFI-44 and the HEXACO-100 retest was not met. Rank-based versions of the effect were not distinguishable from zero in any corpus. Qwen2.5-1.5B showed the effect in the second IPIP sample but not on the 100NP retest; SmolLM2-135M showed it nowhere. Ridge regression trained on other respondents and applied to the same true and permuted histories showed a pairing contrast about twice as large as the adapter's on both IPIP samples (paired difference +0.052, 0.030–0.073, and +0.050, 0.031–0.070). In a third, disjoint IPIP-50 sample analysed under a protocol frozen before the data were opened (1,600 further respondents), the adapter's pairing effect replicated (+0.046, 0.026–0.066), but stacking the adapter onto ridge did not reduce error (ΔMSE −0.0008, −0.0034 to 0.0017, inside the pre-declared equivalence margin of ±0.005). In ordinary prediction error, ridge beat every personal adapter (Qwen3-0.6B exceeded ridge MSE by 0.33–0.62); the personal step of this recipe was also less accurate than the pooled adapter it started from. On the one corpus where we tried it, giving Qwen3-0.6B the same history in its prompt was also worse than ridge. A conditional pairwise training objective that cancels group-level response offsets increased validation MSE and was not carried forward.

The adapter therefore keeps some information about which answer belongs to which question, and part of it transfers to a later session, but that information largely overlaps with what a linear model trained on other respondents already extracts from the same items, adds no practically relevant accuracy to it, and the adapter is an inferior predictor of the answers themselves. [R4 sentence.] Evaluations of personalized survey prediction need both a pairing control and a regression baseline on the same history items and training cohort.

# 1 Introduction

Personal parameter-efficient fine-tuning stores a user's history in adapter weights and has been proposed as an alternative to placing the history in the prompt [Tan et al. 2024]. In survey and personality simulation, the same idea promises a "digital twin" that answers new questions as a particular person would [Toubia et al. 2025; Park et al. 2024]. Two kinds of personal information are available in a questionnaire history. The first is response style and level: how often the person uses each scale point within a content domain, including on reversed items. The second is the pairing of specific answers with specific statements, which psychometrics calls item-level or nuance information [Mõttus et al. 2017]. Both can make a personalized model's predictions differ between people. Only the second requires the model to read which statement received which answer.

Common metrics do not separate them. A model that only learns a person's typical answer per domain can already beat a pooled model on held-out items and can tell many respondents apart. Recent work on LLM digital twins shows that much of the apparent individual fidelity is reproduced by item-mean surrogates and person-level shifts [Ahn et al. 2026]. A direct test needs an intervention on the history that destroys the item–answer pairing but keeps everything else the adapter could use.

We use such an intervention: within each respondent, domain and keying direction, we permute the responses among items. Each respondent keeps the same multiset of answers in every domain-by-key cell. We train identical adapters on the true and permuted histories and ask whether the true history yields better owner assignment of predictions on items that are not in the history. Matching respondents on their history histograms makes the absolute assignment task harder for style-only predictors; the permutation contrast, which compares true and permuted histories on the same pairs, is what removes style.

We ask three questions:

1. **Pairing.** Does the adapter's predictive difference between people depend on which answer was given to which item?
2. **Transfer.** Does that dependence survive when the targets come from a different measurement occasion?
3. **Accuracy.** Is the adapter a good predictor of the answers, relative to simple baselines that receive the same history?

A simple expectation frames the results. Because the adapter acts on the last MLP of a frozen model (Section 3.2), a personal adapter is a person-specific low-rank readout over frozen item representations, fitted to 15–32 answers of one person. Ridge, in contrast, estimates the covariance between history and target items from thousands of training respondents. One should expect the adapter to recover at most part of the inter-item information that ridge has; the question is whether it recovers any, and whether it adds anything ridge lacks.

Contributions. (i) A within-person, within-key permutation control for personal adapters that holds response frequencies fixed, paired with a matched-respondent assignment metric. (ii) Frozen-protocol tests across four public instruments (two with a retest), three models from two families and three disjoint IPIP samples, with negative results reported alongside positive ones. (iii) Evidence that the pairing effect and absolute accuracy diverge: Qwen3-0.6B shows the effect in four of six frozen tests, while ridge is more accurate everywhere. (iv) A reference showing that ridge extracts about twice as much pairing information from the same histories, and a frozen test on a fresh sample showing that stacking the adapter onto ridge does not improve accuracy.

# 2 Related work

**Personal adapters.** OPPU gives each user a parameter-efficient module trained on that user's history and compares it with prompting and retrieval [Tan et al., arXiv 2402.04401]. Aplaud adapts this idea to survey respondents on Pew ATP and GSS with 7B models; its experiments include OPPU and a shared LoRA, while its own method adds a compact user-specific correction rather than a full per-user adapter [Li et al., arXiv 2609.04738, §3.1]. In the parts of Aplaud we could read, the baselines are other LoRA variants and LLM profile/RAG methods; we did not find an item-mean, ridge or collaborative-filtering baseline, nor a shuffled-history control. These works establish that per-user adapters can help; they do not ask which part of the history the adapter uses.

**Simple baselines for individual prediction.** Item-Mean Surrogates reports that the per-item population mean beats LLM surrogates on all four datasets it studies, that stable person-by-item signal is about 8.5 times the person-level signal, and that earlier answers to the same items recover 58% of it against about 10% for the LLM [Ahn, Mao, Lee, arXiv 2608.29455v2, §2.1–2.2]. Their LLMs receive personas in the prompt; no per-respondent adapter is trained. GEMS compares LLM fine-tuning with graph models and classical methods for close-ended human simulation [Suh, Moon, Chang, ACL 2026]. In its imputation setting on Twin-2K-500, where 60% of a held-out respondent's answers are hidden and the rest plus all training respondents are available, few-shot fine-tuned 7–8B LLMs reach 66.36% exact-option accuracy against 62.77% for matrix factorization (Tables 1 and 5). That result runs opposite to our accuracy finding, with a different metric, a larger pooled model and a broader question set; Section 4.6 tests the closest analogue we could run.

**Item-level information in psychometrics.** Personality nuances — item variance not shared with facets — show rank-order stability and cross-rater agreement [Mõttus et al. 2017; full text not re-checked for this draft]. Response-style models predict a person's answers in a held-out domain from how they use the scale [Grimmond, Brown, Hawkins, PNAS 2025; full text not re-checked for this draft]. Our permutation is designed against exactly that alternative: it keeps every response-style statistic computable within a domain-by-key group and destroys only the item assignment.

**Controls for personalization.** Whether each user needs private adapter weights at all is itself under study: LINEUP decouples personalization from per-user LoRA [Sui et al., arXiv 2610.02353], and VISTA maps a latent profile inferred from a few survey answers to a steering intervention in a frozen LLM [Xu et al., arXiv 2610.23702]. Owner-swap controls, which give a model another person's history, are a common check; unlike our permutation, they change the response frequencies as well as the pairing. To our knowledge, no prior study applies a within-person, within-key permutation to a per-person adapter's input and pairs it with a regression baseline on the same history items. We read the methodological contribution narrowly: it is a control, and the substantive results concern one adaptation recipe.

# 3 Design

## 3.1 Data

| Corpus | Train / held-out respondents | Personal histories (items) | Targets | Occasion of targets |
|---|---|---|---|---|
| Twin-2K-500, BFI-44 | 1,655 / 195 | E+A (17), N+O (18) | C (9) | same session |
| HEXACO-100 retest | 208 / 104 | Em+A (32), X+O (32) | C+H (32) | T2, median 13 days later |
| IPIP-50, sample 1 | 2,000 / 1,600 | E+A (20), ES+O (20) | C (10) | same session |
| IPIP-50, sample 2 (disjoint) | 2,000 / 1,600 | E+A (20), ES+O (20) | C (10) | same session |
| IPIP-50, sample 3 (R2, disjoint) | 2,000 / 1,600 | E+A (20), ES+O (20) | C (10) | same session |
| 100 Nuances of Personality | 188 / 245 | E+A (25), N+O (15) | C (10) | T2 |

*Respondent counts are after exclusions. Domains: E extraversion, A agreeableness, C conscientiousness, N neuroticism, ES emotional stability (IPIP's reversed N), O openness; in HEXACO, Em emotionality, X extraversion, H honesty–humility. HEXACO histories and targets exclude four interstitial altruism items. The 100NP split excludes all 416 respondents who also appear in the HEXACO panel, before splitting. Twin and HEXACO also had a development split (208 and 104 respondents) used only to choose the recipe (Section 3.6); it does not overlap the held-out split.*

**Histories.** Each corpus defines two alternative personal histories, the two item blocks in the table. Each held-out respondent gets one personal adapter (and eight permuted controls) per history, so 18 adapters per respondent; both histories predict the same target items. Results are computed per history and then averaged over the two histories within a respondent or a pair. Treating the two histories as two views of one respondent lets the replication criterion require the same sign in both.

Twin-2K-500 is a public Hugging Face dataset of an online panel; we use its BFI-44 block. HEXACO-100 retest data come from the public supplement of a PLOS ONE article (CC BY 4.0); wave linkage follows the authors' export order and was checked by reproducing the published facet scores on training respondents. IPIP-50 comes from the Open Psychometrics raw-data archive. We drew 2.5% of rows by a fixed lottery (seed 28477), kept rows with `IPC=1` (the archive's flag for exactly one submission from the respondent's network address) and all 50 answers in 1–5 (14,893 of 25,218 sampled rows), and fixed one random order (seed 99860); samples 1, 2 and 3 are consecutive disjoint blocks of 3,600 rows in that order (records 0–3,599, 3,600–7,199, 7,200–10,799), and records 10,800–14,399 are reserved for Section 4.6. 100 Nuances of Personality (100NP) comes from its OSF repository; we excluded the 416 respondents who also appear in the HEXACO panel, checked the identifier linkage against all 2,496 available ratings of six shared items, and kept 433 of the remaining 455 respondents with complete answers on the selected items.

Keying is official for BFI, IPIP and HEXACO. For 100NP, an item of a domain is kept if its T1 correlation with the mean of three anchor items of that domain is at least 0.15 in absolute value among the first 200 training respondents, and its sign gives the direction; items below the threshold are dropped. Only three openness items passed, so the N+O history has 12 neuroticism and 3 openness items. The 100NP T1 scale has six categories; in inputs the two middle categories are merged, and T2 outcomes are rescaled linearly to 1–5.

## 3.2 Models and adaptation

Each item is presented independently with a fixed instruction ("Choose 1 (strongly disagree) … 5 (strongly agree).", "Statement: …", "Answer: "). The prediction is the expectation of the answer under the softmax over the five digit tokens at the final position. The base model is frozen.

A pooled adapter of rank 4 on the down-projection of the last MLP block is fitted, for 60 AdamW steps, to the per-item answer distributions of the training respondents, including the target items. A personal adapter of the same rank and location is then fitted on top of it to one history of one held-out respondent: 35 AdamW steps, learning rate 0.005, cross-entropy on the five answer tokens, fixed initialization seed. The same recipe is used for the true history and for each of eight permuted histories.

Because the adapter acts on the last MLP of a frozen model, it changes only the final hidden state at the answer position. In effect each personal adapter is a person-specific low-rank map from the frozen item representation to the five answer logits. We verified numerically that caching the inputs of the last down-projection reproduces the full-model logits under a random update (tolerance 1e-5).

The personal adapter is a second LoRA stacked on the pooled one, which stays fixed. The recipe (rank, location, 35 steps, learning rate) was chosen on the Twin and HEXACO development splits; there the personal step already raised MSE above the pooled adapter (Twin development: 1.311 pooled vs 1.482 personal), and we kept it because the question was what the adapter stores, not how to tune it for accuracy.

Models: Qwen3-0.6B (primary, all tests), SmolLM2-135M-Instruct (Twin, HEXACO, IPIP sample 1, 100NP), Qwen2.5-1.5B-Instruct (IPIP sample 2 and 100NP; added after the Twin/HEXACO results but frozen before IPIP sample 2 was opened), and Qwen3-4B (IPIP sample 3, secondary; hidden states cached in bfloat16).

## 3.3 Permutation control

Within each held-out respondent and each domain-by-key group of a history, responses are permuted among the group's items. Each permuted history has exactly the respondent's histogram in every group. Eight independent permutations are drawn per history. Their predictions are averaged before scoring; because the primary metric is linear in the predictions, this equals averaging the eight scores. Because respondents often give the same answer to several items of a group, about half of all answers keep their value after permutation (IPIP sample 3: 51–52% per history; 100NP: 45–52%), while a fully unchanged history is rare (at most 0.5%). Unchanged answers bias the contrast toward zero (post hoc count, 8 draws with the frozen seed).

## 3.4 Matching and metric

Held-out respondents are split at random into two halves and matched one-to-one by the Hungarian algorithm on the L1 distance between their history histograms. No target data enter the matching. For a pair (u, v) and target items i, the assignment gain is

$$ g(u,v) = \frac{1}{I}\sum_i (\hat y_{u i} - \hat y_{v i})(y_{u i} - y_{v i}), $$

which equals the reduction in MSE, averaged over the pair's 2I predictions, obtained by assigning the predictions to their owners rather than swapping them. In the centered version, each respondent's mean over target items is subtracted from predictions and outcomes before computing g. The primary statistic is the centered gain with the true history minus the centered gain with the averaged permuted histories, averaged over the two histories. Uncertainty: 10,000 bootstrap resamples of pairs, conditional on the fitted models, histories and matching.

Secondary metrics: the same contrast on unit-variance profiles (each respondent's predictions and answers over the target items are centered and divided by their root mean square) and on rank profiles (ranks over the target items within a respondent, average ranks for ties, then the same normalization), so that these contrasts are unit-free and bounded by 2; per-respondent MSE; paired differences in MSE against the pooled adapter, ridge on item responses and ridge on domain-by-key histograms, bootstrapped over respondents.

## 3.5 Baselines

- **Pooled adapter**: the shared adapter without a personal step.
- **Ridge on items** (alpha 30, standardized): regresses each target item on the history items, fitted on training respondents.
- **Ridge on histograms**: the same on the five-bin histograms of each domain-by-key group of the history.
- **In-context** (100NP only): Qwen3-0.6B with the respondent's true T1 history in the prompt.

Ridge uses the joint answers of other respondents to history and target items, and so estimates their covariance. The adapters see the training cohort only through the pooled step, which is fitted to each item's marginal answer distribution and carries no covariance between items; any inter-item information in the personal adapter must come from the frozen model's representations of the item texts. The comparison therefore concerns the regime in which target items have been answered by a training cohort, and ridge has more cohort information than the adapter.

## 3.6 Pre-specified decisions

Tests were run in this order: Twin and HEXACO (frozen after development runs, before held-out evaluation); IPIP sample 1; 100NP; IPIP sample 2 with Qwen2.5-1.5B added; R1; R2 on IPIP sample 3; R4 (Section 4.5.2). New corpora were added after the joint Twin/HEXACO criterion failed. A replication required, in each corpus, a positive point estimate in both histories and a 95% lower bound above zero. An interval inside [−0.02, 0.02] was pre-declared as a negligible effect (equivalence band). The early protocols were committed to the repository together with their results; their timing rests on protocol text and manifest hashes rather than on separate commits. R1, R2, R3 and R4 were each committed before their results. IPIP sample 1 was frozen from the codebook before parsing the response file; the 100NP analysis and IPIP sample 2 were frozen before their models were run. The ridge reference (R1) was frozen as a re-analysis of already-opened data. Its rule: the adapter extracts less pairing information than ridge if the paired difference (ridge contrast minus adapter contrast) is positive in all three corpora where it was computed (IPIP samples 1 and 2, 100NP) and its lower bound is above zero in at least two. The stacking test (R2) was frozen before IPIP sample 3 was opened. Its rules on P1 = MSE(stack) − MSE(ridge), with margin 0.005: reading B (the adapter adds pairing-dependent information) if the upper bound of P1 is below −0.005 and the upper bound of P2 below zero; partial B if the upper bound of P1 is below zero otherwise; reading A (no practically relevant addition) if the P1 interval lies inside [−0.005, 0.005] or above zero; insufficient precision otherwise. MSE intervals are percentile intervals from 10,000 bootstrap resamples of respondents; we use 95% intervals for the equivalence decision, which is more conservative than the usual 90% (TOST) convention. Its exploratory counterpart on 100NP uses opened data. The history-conditioned fine-tuning test (R3, Section 4.6) was frozen before the training dataset was built. Sensitivity analyses on unit/rank profiles and the T2-calibrated pooled adapter were added after the first results and are reported as such.

## 3.7 A visual channel: comparing image-generation methods

Text is one way to give a model a person's answers; an image is another. We use the image channel as a second test of the paper's question. If a vision-language model (VLM) predicts held-out answers from an image built from the same history, how much of the person survives the trip through pixels? And does a mapping that follows published form- and colour-meaning norms help, relative to the same information mapped against those norms? The image is a code for the respondent's own answers. It is not a measurement of personality, and nothing in this section treats drawings or colour preferences as diagnostic (cf. Lilienfeld et al. 2000; Jonauskaite et al. 2021). All analyses use open questionnaire data and synthetic profiles. No participants were recruited and no human rated any image.

**What is encoded.** Unless stated otherwise, every method receives the same six numbers from the 20-item history:
- the keyed scores of the two history domains, with absent domains set to neutral;
- an extremity index: the share of answers 1 or 5;
- an acquiescence index: the mean unkeyed answer.

All six are scaled to [−1, 1]. Item-level variants (see the list of methods below) encode all 20 answers. Because a holistic image carries only six numbers, its fair same-information rival is a ridge regression on those six numbers, not item ridge (P4). Item-level images are compared with P4.

**A staged screening reported in full.** We do not pre-select channels or methods outside the paper. Every candidate enters a three-stage screen, and the paper reports every candidate's numbers at each stage, including those that drop out. The thresholds were fixed before any respondent image was rendered.

- *Stage 1: can the models see the channel?* Thirteen renderer parameters are candidate channels: object count, roundness, number of lobes, irregularity, gloss, fur, lightness, saturation, colour variety, warmth, object size, merging and background lightness.
  - Design: each channel is varied over five levels with all other parameters at neutral defaults, in a 3D and a 2.5D rendering, with two placement seeds (260 synthetic images, 256 px).
  - Raters: the two hosted models that accept images, `qwen3.5-397b` (reasoning disabled) and `gemma-4-31b-it`. Each rates all 13 properties of every image in JSON at temperature 0.
  - Output: a perceptibility matrix of Spearman correlations between the manipulated level and every rated property. The diagonal is how visible a channel is; the off-diagonal is crosstalk.
  - A channel passes if its diagonal correlation is at least 0.6 for both models in at least one mode and its largest absolute crosstalk is below 0.4.
  - Failing channels stay in the renderer as nuisance and are listed in the table with their values.
- *Stage 2: does the method carry and deliver the information?* Every generation method below is scored on synthetic profiles:
  - pixel decodability (V1);
  - VLM readability with a legend (V2);
  - between-image separability of psychotypes (B1–B2).

  A method passes if V2 has r ≥ 0.5 for at least one model, and if its B2 type accuracy exceeds chance with the lower bound above chance.
- *Stage 3: does it predict?* Only methods that pass Stage 2 are run on respondents. They are evaluated on the fresh sample with the confirmatory contrast below.

Methods that fail an earlier stage are not tested on respondents. The paper reports at which stage, and on which metric, each one stopped.

**Methods compared.** Generation methods form a ladder from plain to elaborate. Each draws on an established technique. All of them enter Stage 2.

- *L0, text in the image.* The six numbers are printed in the image. This controls for the cost of the visual route itself: the model only has to read.
- *L1, charts.* A horizontal bar chart and a radar plot. Position along a common scale is the most accurately decoded graphical attribute for human readers (Cleveland & McGill 1984), and current multimodal models read charts and plots well (Masry et al. 2022; Daswani et al. 2024).
- *L2, statistical glyphs.* A Chernoff face (Chernoff 1973) and an Andrews curve (Andrews 1972). In the face, mouth curvature carries agreeableness, an anxious brow carries low emotional stability, eye openness and head size carry extraversion, and hair complexity carries openness. The face is the one glyph whose features have an affective reading that models are known to recognise.
- *L3, colour field.* Lightness and saturation follow the pleasure–arousal regressions of Valdez and Mehrabian (1994); colour–emotion associations are broadly shared across countries (Jonauskaite et al. 2020).
- *L4, single shape on the round–angular axis.* Agreeableness sets roundness and emotional stability sets contour smoothness, following the bouba/kiki correspondence (Ćwiek et al. 2022) and the threat reading of angular forms (Bar & Neta 2006; Larson et al. 2007).
- *L5, composition.* Emotional stability sets balance (the displacement of the centre of mass; Arnheim 1954), extraversion sets density, and openness sets complexity (Berlyne 1971).
- *L6, procedural scene.* A deterministic renderer combines all 13 channels; for Stage 3 the channels that failed Stage 1 carry nuisance only:
  - 3D Gielis supershapes rendered by sphere tracing of a signed-distance field with smooth domain warping;
  - smooth-union overlaps;
  - Blinn–Phong gloss with a Fresnel rim;
  - strand fur, with glossy and furry regions mixed by a smooth noise mask;
  - cosine colour palettes;
  - a 2.5D variant built from Fourier contours.

  Every image is a deterministic function of the profile and a placement seed. Positions, rotations, warp phases and per-object hue are nuisance; their amplitude ν ∈ {0.1, 0.5, 0.95} is an experimental factor.
- *L6-item, item scene.* Twenty objects, one per history item. The item is identified by a fixed object "species" (symmetry order and base hue), the answer is encoded in material and roundness, and positions are random. This is the only image method to which the paper's within-key permutation control applies.
- *L7, model-generated images.* Adaption's documentation warns that multimodal context makes a dataset unusable for fine-tuning. We therefore let a text model choose image parameters, and the deterministic renderer draws them.
  - In *G1*, Qwen3-4B-Base is fine-tuned on the training cohort with the R3 recipe. Its input is the 20-item history and its target is the renderer parameter vector computed from the person's full 50-item profile, so the model must infer unseen traits before drawing them. Comparing G1's image route with the same model's direct text prediction measures the cost of the visual bottleneck.
  - In *G2*, the history text is embedded (Qwen3-Embedding-0.6B), mapped to the 50-item profile by ridge fitted on the training cohort, and rendered.
  - In *G3* (exploratory), the profile-to-parameter matrix is searched by CMA-ES to maximise how differently a local image encoder represents different people. The searched mapping is then compared with the psychological norms behind L2–L5.
- *Generated SVG (exploratory).* A hosted LLM writes an SVG "abstract composition expressing this person" from the 20 answers. The SVG is rendered locally and read by a different VLM. This round trip measures what an LLM "artist" adds as stereotype.

**Congruent and reversed mappings.** Each semantic method (L2a, L3–L6) is rendered twice: with the congruent mapping above, and with a *reversed* mapping that keeps every channel and flips every sign (for example, a high-agreeableness person becomes spiky and frowning). Reversal keeps channel salience fixed, so a difference between the two isolates semantics. A synthetic check showed that this control matters: a mapping that reassigns traits to different channels changes cheap pixel separability (adjusted Rand index of image clusters with true types 0.39 congruent vs 0.18 reassigned), which confounds semantics with salience. A reassigned mapping is reported as secondary.

**How images are used for prediction.** We compare five uses of the same image:
- *U1, zero-shot, without a legend:* the image and the ten target statements;
- *U2, with a legend:* the mapping is described in the prompt;
- *U3, few-shot:* k ∈ {1, 4, 8, 16} training images with their target answers;
- *U6, image retrieval:* the mean target answers of the k nearest training people in a local image-embedding space, compared with kNN on the answers themselves (P5);
- *U8, pairwise judgement:* "which of these two people agrees more with statement t?", scored with a Bradley–Terry model, which maps directly onto the paper's paired assignment metric.

In every VLM use, the output is a JSON distribution over the five answer options per target item; the forecast is its expectation, with temperature 0, seed 0 and storage disabled.

**Evaluation.** Each method is evaluated on three levels.
1. *Within an image:*
   - V1, pixel-level decodability by a VLM-free decoder (does the renderer keep the information?);
   - V2, VLM readability with a legend (r between decoded and true numbers on 200 synthetic profiles; H5 is interpretable only if r ≥ 0.5).
2. *Between images:* do different people, and different psychotypes, get different pictures?
   - Psychotypes are taken from the data: a Gaussian mixture on the training cohort's domain scores, with the number of types chosen by BIC (cf. the four-type solution of Gerlach et al. 2018).
   - We report representational similarity (Spearman correlation between profile distances and image distances) in three spaces: pixel features, a local image encoder, and VLM judgements.
   - We also report type separability (silhouette, kNN type accuracy, adjusted Rand index of image clusters) relative to the same metrics on the profiles themselves.
   - Re-render identification checks whether an image of the same person with new nuisance is closer to that person's image than to anyone else's.
   - Two VLM tasks complete this level: odd-one-out triplets (two images of one type, one of another) and sorting 12 images into groups.
3. *Prediction:*
   - MSE against the same-information ridge and against P4;
   - the congruent-minus-reversed MSE difference (H5) with a paired bootstrap over respondents;
   - for L6-item, the permutation contrast;
   - the cohort-equivalent N\* of Section 4 for each method.

The confirmatory comparison (H5: congruent minus reversed, U1, two VLMs) uses the fresh IPIP sample 5. Every other contrast in this section is secondary or exploratory.

# 4 Results

## 4.1 Primary pairing effect

| Corpus | Pairs | Qwen3-0.6B | SmolLM2-135M | Qwen2.5-1.5B |
|---|---:|---:|---:|---:|
| Twin BFI | 97 | +0.032 [−0.023, +0.083] | −0.007 [−0.027, +0.013] | — |
| HEXACO T1→T2 | 52 | +0.006 [−0.029, +0.043] | +0.012 [−0.005, +0.031] | — |
| IPIP-50, sample 1 | 800 | **+0.041 [+0.021, +0.060]** | +0.005 [−0.003, +0.012] | — |
| IPIP-50, sample 2 | 800 | **+0.047 [+0.029, +0.064]** | — | **+0.029 [+0.011, +0.047]** |
| 100NP T1→T2 | 122 | **+0.055 [+0.012, +0.101]** | +0.011 [−0.008, +0.031] | +0.026 [−0.009, +0.060] |
| IPIP-50, sample 3 (R2) | 800 | **+0.046 [+0.026, +0.066]** | — | — |

*Centered assignment gain, true minus permuted history, in MSE units on the 1–5 scale. Bold: the pre-specified criterion is met (both histories positive and lower bound above zero). Values are from the frozen runs; re-running the frozen code for R1 reproduced them to within 4·10⁻⁴ (Table 4.4 shows the re-run values). For scale: the like-for-like contrast of ridge is about 0.09 (Section 4.4), and the absolute centered assignment gain of ridge, including style and level, is 0.11 on IPIP sample 3.*

Twin and HEXACO. The two Qwen3 histories disagreed in sign in both corpora (Twin +0.091 and −0.027; HEXACO −0.002 and +0.015), so the joint criterion failed. Neither interval is inside the negligible-effect band; with 52 HEXACO pairs, effects as large as those in IPIP remain compatible. The two nulls differ. On Twin, ridge does show a pairing contrast on the same pairs (+0.069 [+0.023, +0.114], Section 4.4) while the adapter does not, so the Twin failure is not explained by an absence of pairing signal. On HEXACO, ridge shows none either. For calibration, on the development splits the adapter's contrast had been positive in both corpora (Twin +0.037 [+0.003, +0.072], HEXACO +0.057 [+0.013, +0.103]).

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

A personalized model can therefore separate respondents in the assignment metric while predicting their answers much less accurately. On Twin, the adapter's absolute centered assignment gain (0.335) was nominally above ridge's (0.312) with an MSE higher by 0.56; this comparison of absolute gains, which include style and level, illustrates the divergence of metrics and is not a test.

The same contrast can be read directly in MSE, without pairs or centering (post hoc, descriptive; no intervals). Compared with the mean error of the single permuted adapters, the true-history adapter had lower MSE by 0.071 (Twin), 0.036 (IPIP-1), 0.037 (IPIP-2), 0.046 (IPIP-3) and 0.064 (100NP), and higher by 0.006 on HEXACO. Averaging the eight permuted adapters' predictions, however, gives lower MSE than the single true-history adapter (IPIP-3: 1.822 vs 1.937). The personal adapters' error is dominated by variance from fitting 15–32 answers, which the averaged control partly removes. This is why the stacking test of Section 4.5 recalibrates the adapter before comparing it with ridge.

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

The frozen decision rule (Section 3.6) was met: in this regime the adapter extracts less pairing information than a ridge model that reads the same items and has seen other respondents, about half on IPIP (ratio of contrasts 2.1–2.3) and about 0.6 of ridge's on 100NP, where the difference is not resolved. R1a feeds permuted histories to a ridge trained on true ones; R1b, which refits ridge on permuted training histories, gives similar contrasts, but the paired difference was computed from R1a only. Two further readings follow. First, the HEXACO null is not specific to the adapter: ridge shows no pairing contrast on that held-out retest either. With 52 pairs the interval still admits about half of ridge's IPIP contrast, and on the HEXACO development split ridge did show a contrast (exploratory), so this says that the held-out HEXACO sample had little detectable pairing signal, not that the instrument has none. Second, on the 100NP retest the adapter's contrast is closer to ridge's, and the paired difference is not resolved.

## 4.5 Does the adapter add anything to ridge? (R2, frozen, fresh sample)

R1 leaves two readings. Either the adapter extracts a smaller part of the same information ridge uses (A), or it holds item-text information ridge lacks and loses on calibration (B). Under B, a combination of ridge and the adapter should be more accurate than ridge, and the gain should require the true pairing. We froze this test before opening IPIP sample 3 (records 7,200–10,799; 2,000 training and 1,600 held-out respondents). For each history and target item, a linear regression `y ~ ridge + adapter` is fitted on training respondents, using 5-fold cross-fitted ridge predictions and personal adapters trained on their own histories, and applied unchanged to held-out respondents. A second stack uses the adapter trained on permuted histories. The primary statistic P1 is MSE(stack) − MSE(ridge), with a practical margin of ±0.005 (about 0.4% of ridge's error). P2 is MSE(stack) − MSE(stack with permuted adapter). P3 repeats the primary pairing contrast of Section 4.1 under the same criterion.

| Statistic (IPIP-50 sample 3, Qwen3-0.6B, 1,600 respondents / 800 pairs) | Estimate [95% CI] |
|---|---:|
| P1: MSE(stack) − MSE(ridge) | −0.0008 [−0.0034, +0.0017] |
| P2: MSE(stack) − MSE(stack, permuted adapter) | 0.0000 [−0.0008, +0.0008] |
| P3: centered pairing contrast of the adapter | **+0.046 [+0.026, +0.066]** (histories: +0.034, +0.058) |
| MSE: ridge / pooled adapter / personal adapter / stack | 1.353 / 1.540 / 1.937 / 1.353 |

The P1 interval lies inside the equivalence margin, which the frozen rule reads as A: in this regime the personal adapter adds no practically relevant accuracy to ridge. The stack put weights of 0.5–1.0 on ridge and −0.05 to +0.15 on the adapter across the 20 history-by-item regressions. Stacking also lowered the centered assignment gain relative to ridge alone (−0.016 [−0.019, −0.012]), as expected when ridge's predictions are shrunk. P3 met the replication criterion, so the adapter's pairing effect was observed in a third disjoint IPIP sample.

R2 answers a practical question, not whether the adapter's signal is contained in ridge's. A post hoc calculation from the review (Section 4.5.2) showed that even if the adapter's pairing signal were entirely orthogonal to ridge, the best possible stacking gain on IPIP-3 would be about 0.007 MSE, close to the margin; R2 could therefore not have confirmed reading B. We froze a direct test of that question (R4).

Deviations from the R2 protocol: the exploratory P1/P2 on IPIP samples 1 and 2 and the ridge contrast R1a on sample 3 were planned as secondary analyses but were not run.

The exploratory run on the opened 100NP retest gave P1 −0.009 [−0.028, +0.011] and P2 +0.004 [−0.004, +0.013], which the same rule classes as insufficient precision. There, the stack with the permuted adapter was slightly more accurate than the stack with the true adapter (MSE 0.912 vs 0.916), so whatever the adapter adds to ridge on 100NP does not appear to depend on the pairing. A second-scale branch with Qwen3-4B on sample 3 is reported in Section 4.5.1.

### 4.5.1 Qwen3-4B (secondary)

[R2 4B results.]

### 4.5.2 Does the adapter hold pairing signal that ridge lacks? (R4)

Let d be the true-history adapter's prediction minus the mean prediction of the permuted adapters: the part of the forecast that depends on the pairing. The primary statistic S1 is the Pearson correlation, across held-out respondents, between d and ridge's residual, computed per history and target item and averaged over the 20 combinations; S0 is the same correlation with the outcome itself. Intervals: 10,000 bootstrap resamples of respondents. Frozen rule: an upper bound of S1 below 0.02 (at most about 0.0005 MSE of possible gain) with a lower bound at or below zero reads as "no own signal detected"; a lower bound above zero means an own signal, negligible if the upper bound is below 0.02 and non-negligible otherwise; anything else is insufficient precision. The primary test is Qwen3-0.6B on a fresh block (IPIP sample 4, records 10,800–14,399); Qwen3-4B on sample 3 is secondary.

On the already-opened IPIP sample 3 (exploratory), S0 = 0.058 [0.045, 0.072] and S1 = 0.013 [0.000, 0.027]: about a quarter of the pairing component's correlation with the outcome is not explained by ridge.

[R4 confirmatory results.]

## 4.6 A pooled model fine-tuned to read the history (R3)

[R3 results.]

## 4.7 A conditional training objective (validation only)

To remove group-level offsets from training, we trained adapters with a pairwise conditional likelihood: for two items of the same domain and key with different observed answers, the loss compares the summed log-probabilities of the observed assignment with the swapped one. Any per-group shift of the answer logits cancels, which we verified programmatically. On validation data the conditional adapter's pairing contrast was +0.081 [−0.065, +0.229] (Twin) and +0.074 [+0.002, +0.144] (HEXACO), but MSE rose from 1.482 to 3.139 and from 1.744 to 2.546. The objective is uncalibrated by construction, and we did not carry it into the confirmation. We report it as a negative result.

## 4.8 Visual channel: screening of image-generation methods

### 4.8.1 Stage 1: which channels can the models see

Both VLMs returned parseable JSON for all 260 synthetic images: 520 calls, 233,740 prompt and 54,200 completion tokens in total (`prototypes/perception-pilot.json`). Figure V-1 (`prototypes/perception-matrix.png`) shows the perceptibility matrices.

**Diagonal.** Ten of the 13 channels pass the visibility rule, reaching ρ ≥ 0.6 for both models in at least one rendering mode:
- in both modes: count (0.97–1.00), fur (0.90–0.97), saturation (0.91–0.98) and background lightness (0.97–1.00);
- in 3D only: roundness (0.75 and 0.89), irregularity (0.96, 0.87) and gloss (0.87, 0.85);
- in 2.5D only: number of lobes (0.97, 1.00), colour variety (0.71, 0.71) and object size (0.86, 0.93).

Three channels fail in every cell: object lightness, warmth and merging.

The failures are partly properties of the renderer rather than of the readers. In 2.5D the roundness parameter barely changes the drawn contour, and in 3D the lobes of a supershape are hard to see even by eye (`perception-sheet-3d.png`). The palette-phase manipulation of warmth and the lightness offset are largely overridden by shading. Stage 2's pixel decodability (C4) separates these renderer losses from reader losses.

**Crosstalk.** The pre-specified separability rule (largest absolute off-diagonal ρ below 0.4) passes no channel. A permutation null shows that the rule was ill-posed for this design. With 10 images per channel, the 95% quantile of the largest of 12 off-diagonal |ρ| under random relabelling of levels is 0.71–0.87 (median 0.77; `prototypes/perception-crosstalk-null.json`), so the threshold of 0.4 is below the chance level.

Against its own null, the observed largest crosstalk exceeds chance in 54% of channel-by-model-by-mode cells. Much of it is physical coupling in the renderer, not reader confusion:
- more objects raise fill and colour variety;
- fur changes the perceived roundness and gloss of the same surface.

**Amendment.** We record the following change before any respondent image is rendered and report it as an amendment of the Stage 1 rule. Separability will be judged against the permutation null and against the pixel-level coupling measured on the same images, with 10 seeds per level (50 images per channel) instead of 2. The visibility criterion is unchanged.

### 4.8.2 Stage 2: formal audit of generation methods (synthetic profiles)

This audit uses synthetic profiles only. There are 160 profiles drawn around four illustrative types, with SD 0.25 per dimension. Each profile is rendered with two nuisance seeds at $\nu=0.5$. $F$ is the vector of cheap pixel features (no VLM). On the profiles themselves, $k$-means recovers the types with ARI 0.89, which is the ceiling for K1. Results are in `prototypes/mapping-audit.json`.

| Method | Encodes | C1 | C2 | C3 top-1 | C4 min $R^2$ (encoded) | C5 $\rho_S$ | C6 $T$ / $C$ | C7 ICC | C8 D / C | K1 ARI | K2 Jaccard | K4 tree |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| L1a bars | all 6 | 1 | 0 | 1.00 | 0.999 | 0.77 | 0.98 / 0.96 | 1.00 | 0.98 / 0.55 | 0.86 | 0.87 | 0.65 |
| L1b radar | all 6 | 1 | 0 | 1.00 | 0.954 | 0.73 | 0.98 / 0.96 | 1.00 | 0.93 / 0.65 | 0.62 | 0.69 | 0.84 |
| L2a face | E, A, ES, O | 1 | 0 | 1.00 | 0.719 (ES) | 0.73 | 0.92 / 0.93 | 1.00 | 0.59 / 0.40 | 0.64 | 0.78 | 0.70 |
| L2b Andrews | all 6 | 1 | 0 | 1.00 | 0.854 | 0.67 | 0.97 / 0.95 | 1.00 | 0.38 / 0.31 | 0.88 | 0.75 | 0.45 |
| L3 colour | E, A, ES, O, ext. | 1 | 0 | 1.00 | 0.574 (O) | 0.71 | 0.93 / 0.89 | 1.00 | 0.55 / 0.45 | 0.59 | 0.94 | 0.89 |
| L4 shape | A, ES | 1 | 0 | 1.00 | 0.994 (ES) | 0.58 | 0.83 / 0.85 | 1.00 | 0.23 / 0.36 | 0.41 | 0.81 | 0.89 |
| L5 composition | E, ES, O | 1 | 0 | **0.03** | **0.454 (O)** | **0.25** | **0.71 / 0.65** | 0.12 | 0.26 / 0.31 | 0.39 | 0.64 | 0.65 |
| L6 rich, 2.5D | all 6 | 1 | 0 | **0.08** | **−0.221 (acq.)** | 0.58 | 0.81 / 0.83 | 0.46 | 0.53 / 0.43 | 0.34 | 0.67 | 0.69 |
| L6 rich, 3D | all 6 | 1 | 0 | **0.32** | **−0.013 (acq.)** | 0.54 | 0.82 / 0.87 | 0.96 | 0.53 / 0.43 | 0.32 | 0.80 | 0.71 |

Bold marks a failure of the Appendix V threshold. For every method, the K1 permutation $p$ is 0.001, the smallest value 999 permutations allow, and the 95% null quantile of ARI is 0.016–0.017. C2 counts feature collisions among 12,720 pairs.

**What passes.**
- *Defects (C1, C2).* No method is defective. All are bit-deterministic and none has collisions.
- *Methods without nuisance (L1–L4).* These are injective with an exactly recoverable fibre: C3 gives 1.00, and $\sigma/\delta$ is unbounded because $\delta=0$. Each recovers every dimension it encodes with $R^2\ge0.57$. They also preserve neighbourhoods ($T,C\ge0.83$).
- *Unencoded dimensions.* L2a, L3 and L4 leave some dimensions unencoded, and the decoder correctly finds nothing there: for example, acquiescence $R^2=-0.18$ for the face. This confirms that the decoder does not invent signal.

**What fails.**
- *L5 composition* fails C3, C4, C5 and C6. With random placement, the nuisance carries most of the image variance (ICC 0.12).
- *Rich renderer, C4.* Both modes fail C4 for two of the six dimensions. Acquiescence enters only through object size and spread, and extremity enters only through a saturation multiplier; both $R^2$ stay below 0.41.
- *Rich renderer, C3.* At $\nu=0.5$ both modes also fail C3. Re-render identification is 0.08 in 2.5D and 0.32 in 3D, so the nuisance hides individual identity while keeping the type-level structure (K1 $p=0.001$).
- *Under the rule fixed in Appendix V,* L5 and both L6 variants do not go to Stage 3 in their present form. The rich renderer is the most VLM-friendly family in Stage 1. A revised version, with acquiescence and extremity moved to channels that Stage 1 found visible (count, background lightness), is a new method. It will be audited and reported as such, not substituted.

**Explicit cluster differences (K3, K4).** Every method gives clusters that differ significantly on profile dimensions and on named image features: 26–48 effects survive FDR 0.05.
- *L3, L4 and L1b:* the differences are also explicit by the K4 criterion, with depth-2 tree fidelity of at least 0.8.
- *L3 example:* the tree splits on mean value at 0.78 and then on mean hue at 0.34. Cluster 0 is light and cool-hued, with higher extraversion (+0.57) and extremity (+0.44), and lower agreeableness (−0.84) and emotional stability (−0.53).
- *Rich 3D:* the clusters are separated mainly by object value and background lightness (both about −1.7 SD for the low-ES cluster). Their tree fidelity is 0.71, so the separation is statistical rather than rule-like.
- *Bars and Andrews curves:* these cluster best (ARI 0.86–0.88) but are the least explicit (fidelity 0.65 and 0.45). The information is spread across many features, and no two named features summarise it.

**Limitations of this audit.**
- *Pixel features only.* $F$ is a cheap pixel feature set, so C4 here is a lower bound on what any reader could use. The VLM readout (V2) is a separate test.
- *One nuisance level.* Only $\nu=0.5$ was run. The C3 and C7 trade-off over $\nu\in\{0.1,0.95\}$ is still to be run.
- *K5 not yet implemented.* The K5 null controls (nuisance-only images of a fixed profile, and shuffled assignment) are not yet in the audit. K1 currently rests on the label-permutation null alone.
- *Capped information bound.* The C4 information bound is computed with $R^2$ capped at 0.999, about 5 bits per dimension. Totals of 30 bits for bars therefore mean "at the cap", not 30 bits of usable information.

# 5 Discussion

**What the adapter keeps.** Against a permutation that holds every within-group response frequency fixed, the personal adapter on Qwen3-0.6B separates matched respondents better with the true history in three disjoint IPIP-50 samples and on a retest occasion of a different instrument. The pairing signal is therefore not only a by-product of response style. It is small: about 0.04–0.05 MSE units of centered assignment gain, about half of ridge's like-for-like contrast on IPIP, and it is detectable after rescaling profiles to unit variance in only one sample and never on ranks.

**What it does not add.** Three measurements locate this signal relative to a linear model. Ridge, applied to the same true and permuted histories, shows about twice the pairing contrast (R1). A frozen stacking test on a fresh sample shows that the adapter's predictions do not reduce ridge's error by a practically relevant amount (R2). The direct test of overlap (R4) [R4 reading]. Because the pooled step carries no inter-item covariance, the overlap must come from the frozen model's representations of the item texts: reading the statements gives the adapter some of the inter-item structure that ridge estimates from thousands of respondents. Ridge, which sees more of the cohort, has more of it.

**Transfer.** The retest result on 100NP shows that the pairing signal carries to answers given on another day, for one model and 122 pairs. The HEXACO retest gave no signal, but ridge showed none there either, so that null says little about the adapter. Transfer for Qwen2.5-1.5B was not established. We regard transfer as a secondary observation rather than an established property.

**Accuracy and metrics.** The personal step of this recipe lowered accuracy relative to the pooled adapter in every corpus, while still separating respondents in four of six tests. The accuracy result is therefore partly a property of a recipe that overfits a few answers; the stacking test removes this by recalibration and still finds no practical gain. An evaluation that reports only discrimination, or only a pairing contrast, would have called this adapter a success. We recommend that evaluations of personalized survey prediction report (a) a pairing control that preserves response frequencies, (b) absolute error against a regression baseline that reads the same history items and has the same training cohort, and (c) whether the personalized predictions add to that baseline.

**What would change these conclusions.** A personal adapter that beats ridge in MSE and whose advantage disappears under the permutation; a pooled model conditioned on the history (Section 4.6) that does so; or a regime without a training cohort for the target items, where ridge is not available.

## Limitations

- One adaptation recipe: rank 4 on the last MLP down-projection, 35 steps, fixed seed; 15–32 history items. Larger or deeper adapters, more steps, or larger models may behave differently.
- Target items were available on the training cohort; the comparison with ridge concerns that regime. Fully new items were not tested.
- Intervals are conditional on the fitted models, the permutation draws and the matching; training-seed variation is not included.
- Twin and HEXACO were underpowered for effects of the size seen in IPIP. The IPIP samples are disjoint blocks of one archive drawn with the same seeds; repeat respondents with different network addresses cannot be excluded, so they are not fully independent.
- About half of the permuted answers equal the original ones, which biases contrasts toward zero.
- The recipe was not tuned for accuracy; the personal step was already worse than the pooled adapter on development data.
- The 100NP keying is estimated empirically, only three openness items passed, and its scale was transformed.
- Outcomes are questionnaire answers. Nothing here concerns personality beyond the questionnaire.
- Qwen2.5-1.5B was added after the first results; its 100NP run uses already-opened respondents.
- R1 is a frozen re-analysis of opened data, not an independent test. R2 on IPIP sample 3 is the only frozen test of the stacking question; its intervals are conditional on the fitted models and the stack weights.
- The Qwen3-4B branch caches hidden states in bfloat16 because the float32 model does not fit in memory; the head and adapters run in float32. The first cache check (float head on the cached states against the full bfloat16 model, tolerance 0.05) failed by 0.07–0.10 because of rounding in the bfloat16 reference; it was replaced by a bfloat16 emulation of the head (tolerance 10⁻³) as protocol amendment v1.1, before 4B results were seen.
- Section 4.6 rests on one training run on a commercial platform without a settable seed.

# 6 Conclusion

A rank-4 personal adapter on a frozen language model keeps some information about which answer a respondent gave to which questionnaire item. For Qwen3-0.6B the signal replicates on three disjoint IPIP-50 samples and carries to one retest. It is about half of what ridge regression on the same items extracts on IPIP, it adds no practically relevant accuracy to ridge in a fresh frozen test, and with this recipe the adapter's predictions are less accurate than ridge's, and than the pooled adapter's, in every corpus. [R4 clause.] Claims that personal adapters capture an individual should be checked against a frequency-preserving permutation and against a regression baseline that reads the same history items.

# Resources

All local computation ran on a 4-core CPU with 15 GB of memory, without a GPU. [Wall-clock times per corpus and model.] The history-conditioned fine-tuning in Section 4.6 ran on the Adaption platform (one run); the platform API does not report its cost.

# Data and code availability

Code, frozen protocols, input hashes and aggregate results: repository directory `outputs/topic-search/fresh-fields-and-personality/article-study`. Raw responses and weights are fetched from their original sources by `tools/fetch_inputs.py`; individual answers are not redistributed.

# Appendix V. Formal criteria for image-generation methods

**Setting.** Let $\mathcal X$ be the encoded input:
- $\mathcal X \subset [-1,1]^6$ for holistic methods (two domain scores, extremity, acquiescence);
- $\mathcal X = \{1,\dots,5\}^{20}$ for item-level methods.

A generation method is a map
$$G:\mathcal X\times\Omega\to\mathcal I,\qquad G(x,\omega)=R(\varphi(x),\omega),$$
with the following parts:
- an encoding $\varphi:\mathcal X\to\Theta\subset\mathbb R^p$ (the *mapping*: which visual parameter carries which trait, in which direction);
- a renderer $R$;
- nuisance $\omega\in\Omega$ (placement seed, phases, per-object jitter of amplitude $\nu$);
- the image space $\mathcal I=[0,1]^{H\times W\times 3}$.

A reader is a feature map $F:\mathcal I\to\mathbb R^q$. We use three:
- pixel features (no model): a lower bound on what any reader can use;
- a local image encoder;
- the VLM's own ratings.

Write $d_{\mathcal X}$ for the Euclidean distance on standardised inputs and $d_F$ for the Euclidean distance on standardised features. The reversed mapping is $\varphi^{-}=\varphi\circ(-\mathrm{id})$, a reflection of $\mathcal X$. It is an isometry of the input space, so every criterion below takes the same population value under $\varphi$ and $\varphi^{-}$ for a reader without semantics. A congruent–reversed difference in *prediction* can therefore come only from the reader's semantics. A trait-to-channel reassignment $\varphi\circ P$ (with $P$ a permutation) does not have this property, because channels differ in salience.

The generator is judged on the eight criteria below. Each is defined as a property, estimated on synthetic profiles, and given a pass rule fixed before any respondent image is rendered.

**C1 Determinism.** $G$ is a function: repeated evaluation at the same $(x,\omega)$ gives the same image.
- *Estimate:* SHA-256 equality of the encoded image bytes across repeated calls and across processes.
- *Pass:* equality in every tested case.

**C2 Injectivity of the encoding.** The encoding is injective: $\varphi(x)=\varphi(x')\Rightarrow x=x'$.
- *Linear or monotone case:* for $\varphi(x)=Wx+b$, injectivity is equivalent to $\operatorname{rank}W=\dim\mathcal X$, and $W^{+}$ is a left inverse. This is checked symbolically.
- *Item-level methods:* injectivity follows from composition. Each item has its own object with a distinct identity, and each answer maps to a distinct level of a parameter.
- *Empirical estimate:* the number of pairs of distinct profiles whose features coincide within $10^{-9}$.
- *Pass:* zero collisions.

**C3 Fibre separation: the relation is left-unique up to nuisance.** With nuisance, $G$ defines the binary relation $\mathcal R=\{(x,G(x,\omega))\}\subset\mathcal X\times\mathcal I$. A reader can invert it only if the fibres $G(x,\Omega)$ of different $x$ do not overlap.
- *Empirical version.* For person $i$:
  - nuisance diameter $\delta_i=d_F(G(x_i,\omega_1),G(x_i,\omega_2))$;
  - separation $\sigma_i=\min_{j\ne i}d_F(G(x_i,\omega_1),G(x_j,\omega_2))$.
- *Report:* the re-render identification rate $\Pr[\delta_i<\sigma_i]$ (top-1 retrieval of a person's own re-render) and the median of $\sigma_i/\delta_i$.
- *Pass:* identification rate at least 0.5 at the chosen $\nu$.
- *Without nuisance* ($\delta_i=0$), C3 reduces to C2.

**C4 Nuisance-invariant identifiability.** There exists a decoder $D$ with $D(F(G(x,\omega)))\approx x$ for all $\omega$.
- *Estimate:* a ridge decoder is trained on people A rendered with seed $\omega_1$ and tested on disjoint people B rendered with seed $\omega_2$ (5-fold), giving $R^2_k$ per input dimension.
- *Information:* by the Gaussian channel bound, $I(x_k;F)\ge-\tfrac12\log_2(1-R^2_k)$ bits per dimension; we report the sum.
- *Pass:* $R^2_k\ge 0.5$ for every encoded dimension, with pixel features (does the renderer keep the information?) and, separately, with the VLM's legend-based readout (does the reader recover it?; this is V2).

**C5 Bi-Lipschitz distortion.** $G$ preserves geometry if there are constants $0<a\le b$ with
$$a\,d_{\mathcal X}(x,x')\le d_F\big(G(x,\omega),G(x',\omega')\big)\le b\,d_{\mathcal X}(x,x')$$
outside the nuisance scale.
- *Estimate:* the robust distortion $\kappa=q_{0.95}/q_{0.05}$ of the ratios $d_F/d_{\mathcal X}$ over all pairs ($\kappa=1$ is an isometry up to scale); and, as an order-only version, the representational-similarity correlation $\rho_S(d_{\mathcal X},d_F)$.
- *Pass:* $\rho_S\ge0.5$; $\kappa$ is reported without a threshold.

**C6 Neighbourhood preservation.**
- *Estimate:* trustworthiness $T(k)$ (image-space neighbours that are false) and continuity $C(k)$ (profile-space neighbours that are lost), with $k=10$ (Venna & Kaski 2001, 2006).
- *Pass:* $T(10)\ge0.8$ and $C(10)\ge0.8$.

**C7 Signal share.** For each feature, the share of variance due to the person rather than the nuisance is $\mathrm{ICC}(1)=\frac{\mathrm{MS_B}-\mathrm{MS_W}}{\mathrm{MS_B}+(m-1)\mathrm{MS_W}}$ over $m=2$ renders per person.
- *Report:* the median over features, at each $\nu\in\{0.1,0.5,0.95\}$.
- This is the quantity that $\nu$ manipulates.

**C8 Disentanglement and monotonicity.**
- *Disentanglement and completeness:* DCI (Eastwood & Williams 2018), with random-forest importances of features for each input dimension.
- *Perceptual counterpart:* the Stage 1 perceptibility matrix $M_{cj}=\rho_S(\text{level of channel }c,\ \text{rating of property }j)$. A channel is *monotone and visible* if $M_{cc}\ge0.6$, and *separable* if $\max_{j\ne c}|M_{cj}|<0.4$.

**K. Do clusters of images show explicit differences?** Clusters must agree with the structure of the people, be stable, and be describable in named terms. Clustering is $k$-means on $F$, with $k$ equal to the number of profile types.
- **K1 Agreement:** adjusted Rand index and normalised mutual information between image clusters and profile types. Significance comes from a permutation null in which type labels are shuffled across people (999 permutations).
- **K2 Stability:** mean best-match Jaccard similarity of clusters over 30 bootstrap resamples (Hennig 2007); values above 0.75 indicate stable clusters.
- **K3 Explicit differences:** for each cluster against the rest, Welch tests on every profile dimension and on named image features (foreground share, edge density, mean hue, saturation and value, background level), with Benjamini–Hochberg control of the false discovery rate at 0.05. The output is a list of effects of the form "cluster 2: higher agreeableness (+0.9 SD), larger foreground share (+1.1 SD)".
- **K4 Rules:** a depth-2 decision tree that predicts the cluster from the named features, with its cross-validated fidelity. A cluster structure counts as *explicit* if the fidelity is at least 0.8.
- **K5 Null controls:** the same pipeline on images of a fixed profile with nuisance only, and on images assigned to shuffled people, must give ARI near zero (below the 95% quantile of the permutation null).

**Use in the paper.** Stage 2 of Section 3.7 applies C1–C7 and K1–K5 to every method with the thresholds above. A method failing C1 or C2 is excluded as defective. A method failing C4 (pixel), C6 or K1 is reported and not taken to Stage 3. The audit code is `prototypes/mapping_audit.py`.

# References

- Andrews, D. F. (1972). Plots of high-dimensional data. Biometrics 28(1), 125–136. doi:10.2307/2528964.
- Arnheim, R. (1954). Art and Visual Perception: A Psychology of the Creative Eye. Berkeley: University of California Press (rev. ed. 1974).
- Bar & Neta (2006). Humans prefer curved visual objects. Psychological Science. doi:10.1111/j.1467-9280.2006.01759.x.
- Berlyne, D. E. (1971). Aesthetics and Psychobiology. New York: Appleton-Century-Crofts.
- Chernoff (1973). The use of faces to represent points in k-dimensional space graphically. JASA 68. doi:10.1080/01621459.1973.10482434.
- Cleveland, W. S., & McGill, R. (1984). Graphical perception: Theory, experimentation, and application to the development of graphical methods. JASA 79(387), 531–554. doi:10.1080/01621459.1984.10478080.
- Ćwiek et al. (2022). The bouba/kiki effect is robust across cultures and writing systems. Phil. Trans. R. Soc. B. doi:10.1098/rstb.2020.0390.
- Daswani et al. (2024). Plots unlock time-series understanding in multimodal models. arXiv:2410.02637.
- Eastwood, C., & Williams, C. K. I. (2018). A framework for the quantitative evaluation of disentangled representations. ICLR 2018 (OpenReview).
- Gerlach, M., Farb, B., Revelle, W., & Nunes Amaral, L. A. (2018). A robust data-driven approach identifies four personality types across four large data sets. Nature Human Behaviour 2(10), 735–742. doi:10.1038/s41562-018-0419-z. (Data sets: three IPIP-based and one BFI-44; see also the comment doi:10.1038/s41562-019-0721-4 and reply doi:10.1038/s41562-019-0722-3.)
- Jonauskaite et al. (2020). Universal patterns in color-emotion associations. Psychological Science. doi:10.1177/0956797620948810.
- Jonauskaite, Thalmayer, Müller, Mohr (2021). What does your favourite colour say about your personality? Not much. Personality Science 2. doi:10.5964/ps.6297.
- Larson, Aronoff, Stearns (2007). The shape of threat. Emotion. doi:10.1037/1528-3542.7.3.526.
- Lilienfeld, Wood, Garb (2000). The scientific status of projective techniques. Psychological Science in the Public Interest 1. doi:10.1111/1529-1006.002.
- Masry, A., Long, D. X., Tan, J. Q., Joty, S., & Hoque, E. (2022). ChartQA: A benchmark for question answering about charts with visual and logical reasoning. Findings of ACL 2022, 2263–2279. doi:10.18653/v1/2022.findings-acl.177.
- Venna, J., & Kaski, S. (2001). Neighborhood preservation in nonlinear projection methods: An experimental study. ICANN 2001, LNCS 2130, 485–491. doi:10.1007/3-540-44668-0_68.
- Venna, J., & Kaski, S. (2006). Local multidimensional scaling. Neural Networks 19(6–7), 889–899. doi:10.1016/j.neunet.2006.05.014.
- Valdez, P., & Mehrabian, A. (1994). Effects of color on emotions. JEP: General 123(4), 394–409. doi:10.1037/0096-3445.123.4.394.
- Ahn, Mao, Lee (2026). Item-mean surrogates for LLM digital twins. arXiv:2608.29455v2.
- Grimmond, Brown, Hawkins (2025). Response-style model of questionnaire answers. PNAS. doi:10.1073/pnas.2412807122. [Full text not re-checked.]
- Hennig, C. (2007). Cluster-wise assessment of cluster stability. Computational Statistics & Data Analysis 52(1), 258–271. doi:10.1016/j.csda.2006.11.025.
- HEXACO-100 retest data: PLOS ONE (2022), doi:10.1371/journal.pone.0262465, supplement S2.
- Hu et al. (2021). LoRA: Low-rank adaptation of large language models. arXiv:2106.09685.
- Kuhn (1955). The Hungarian method for the assignment problem. Naval Research Logistics Quarterly 2.
- Li et al. (2026). Aplaud. arXiv:2609.04738.
- Mõttus, Kandler, Bleidorn, Riemann, McCrae (2017). Personality traits below facets: the consensual validity, longitudinal stability, heritability, and utility of personality nuances. Journal of Personality and Social Psychology 112(3). [Full text not re-checked.]
- 100 Nuances of Personality: OSF repository doi:10.17605/OSF.IO/TCFGZ; preprint doi:10.31234/osf.io/zgwna_v2.
- Open Psychometrics, IPIP Big-Five Factor Markers raw data, https://openpsychometrics.org/_rawdata/.
- Park et al. (2024). Generative agent simulations of 1,000 people. arXiv:2411.10109.
- Sui et al. (2026). LINEUP. arXiv:2610.02353.
- Suh, Moon, Chang (2026). GEMS. Proceedings of ACL 2026 (long papers), aclanthology 2026.acl-long.2157.
- Tan et al. (2024). Democratizing large language models via personalized parameter-efficient fine-tuning (OPPU). arXiv:2402.04401.
- Toubia et al. (2025). Twin-2K-500: a dataset for building digital twins of over 2,000 people. arXiv:2505.17479; data at huggingface.co/datasets/LLM-Digital-Twin/Twin-2K-500.
- Xu et al. (2026). VISTA. arXiv:2610.23702.

*Bibliographic details marked or titled briefly are to be completed against the sources before submission.*
