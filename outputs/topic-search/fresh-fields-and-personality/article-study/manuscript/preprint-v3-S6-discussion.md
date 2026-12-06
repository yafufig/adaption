<!--
S6 draft (preprint v3), written 2026-12-06 before the 15:00 cutoff. No IPIP-5 target was opened. Every number is exploratory (open IPIP-4; IPIP-1 for K_ref) and is taken from S4 or from the result files S4 cites.

Sources (paths relative to article-study/):
- manuscript/preprint-v3-S4-exploratory.md (Tables 4-7, 4.1-4.8) — main source of numbers
- v39-images.json, analysis/models/*/channels/text (R5 base on the first 200 IPIP-4 test people; delta_P4, delta_P1, L_D_r7_literal) — prompted-model level numbers in 6.1; S4 4.6 quotes only Qwen's text Δ (+0.280), so S4 4.7 should add the Gemma text row and both L values
- e11-platonic-kernel.md (judged kernels of all four hosted models: mknn5 0.784-0.788, N_eq 94-187 across metrics)
- h17-prh-vs-lecun.md (R5 kernel series 31B-753B, mknn5 ρ = 0.447 [-0.80, 0.949]; T5 series reading "structure diverges")
- knowledge/_meta/log.md (technical deviations; R5 test coverage 200 on IPIP-4; R5 IPIP-5 1,600 for all four; R5-icl IPIP-5 0-399 done, 400-799 not reached by cutoff)
- manuscript/outline/preprint-v3.md (chain amendments of 2026-12-06), preprint-v3-S3-design.md (rules, scenarios, reserve), literature-map.md (2.22-2.24)

Markers: [S5] = number or verdict to be taken from the confirmatory section; [IF CONFIRMED: …] / [IF NOT: …] = alternative sentences, keep one after unsealing.
-->

## 6 Discussion and limitations

### 6.1 What a language model is worth against a cohort

On open IPIP-4, no language-model approach was reliably more accurate than a ridge regression fitted on the same 2,000 people and the same 20 answers (Section 4). [IF CONFIRMED: The sealed IPIP-5 block repeats this result (H1, H11a, H12a; Section 5).] [IF NOT: On IPIP-5, [S5: X] beats P4 beyond the registered margin, and the exchange rates below understate it.]

The exchange rate N\* differs by class, and the classes lose for different reasons. Fine-tuned pooled readers come closest. The 27B reader trails P4 by +0.0057 [−0.0076, +0.0188] on 800 people, the platform-recipe 9B by +0.0092 [+0.0002, +0.0180] on 1,600. On the cohort curve they are worth about 1,000–2,000 people. Their level error is near zero; they lose in the deviations and reproduce 0.49–0.87 of ridge's pairing. The permuted-history twins show where that pairing comes from. Real minus permuted C̃̄ is 0.046–0.063 at every size, so the pairing is learned from the cohort's histories. A reader fine-tuned on 2,000 people reaches parity with a ridge on those people, because it learned from them, but does not pass it.

Prompted hosted models lose by level. On the first 200 IPIP-4 test people, Qwen3.5-397B and Gemma-4-31B read the same history as text and trailed P4 by +0.280 [+0.193, +0.370] and +0.298 [+0.231, +0.370]. Both were also worse than the plain item mean P1, by +0.184 and +0.202. Most of that gap was level: L = 0.124 [0.059, 0.189] and 0.211 [0.163, 0.259]. These models place the item means wrongly before pairing even comes into play. [S5: N\*, L/D and C̃̄ of all four hosted models on IPIP-5; H4, H10a, H15.] The item-text methods behave alike. They lose mainly by level (L = 0.164 and 0.175 for H9-a and H9-b) and are worth about ten people. The personal LoRA is worth five. It loses on both counts: level is 0.21 of its loss, and it keeps 0.15 of ridge's pairing.

The cohort curve gives these rates a scale. The better of item mean and ridge, trained on 20 people, has MSE 1.4534. At 200 people it only matches the item mean of all 2,000 (1.4014 against 1.4016). Ten people therefore already beat the text methods, and the fine-tuned readers sit where ridge itself starts to pay off. The registered expectation N\* ≤ 50 failed for the pooled readers because they use the cohort, not because they add to it. N\* rises with size on the T5 ladder (ρ = 0.77), but on four points and a coarse grid [IF CONFIRMED: H14 …] [S5].

A language-model prior recalibrated on a small cohort did not help in the one case we could test. The personal LoRA was worse than the cohort envelope at every N up to 50 (H16). [S5: N_x for the hosted models.]

### 6.2 Where the knowledge lives

The representation results separate two kinds of knowledge. The first is knowledge of the items: how they hang together in the population. The explicit judgments of four hosted models about 1,225 item-pair correlations reproduce the human kernel at mutual-kNN 0.784–0.788, against a ceiling of 0.896 for 2,000 people. That is worth roughly 100–190 respondents. It does not grow from 31B to 753B parameters (ρ = 0.45 [−0.80, 0.95], four points). Hidden states of open 2B–27B models carry much less, 5–20 people at most. They do not improve with size, and fine-tuning on real rather than permuted histories does not move them (9B: −0.004 [−0.020, +0.016]). Meanwhile the behavioural pairing of the fine-tuned readers rises in point estimate, from 0.59 to 0.87 of ridge's, while their base kernel does not (ρ = −0.80). Under the registered rule (H17) the series reads "structure diverges". The readers learn the cohort's pairing in their outputs without changing their item representations.

The second kind is knowledge of the person: where a given respondent sits. Here we find almost nothing outside the cohort. Kernels over people built from text and picture representations lie near the visible history but not near the unseen Conscientiousness answers (CKA 0.013–0.046). A linear reader on untrained hidden states gains at most 0.014 MSE over item means. A model can know how the items hang together without knowing where a given person sits.

This agrees with the Platonic Representation Hypothesis in one direction and not in the other [@huh2024platonic]. Representations converge across modalities: in Qwen3.5-9B, text and picture kernels over the same people reach CKA 0.683 and 0.765, more than either reaches with the answers (Gemma-3-4B's image path is the exception). They do not converge on people's unseen answers. Treating these answers as "reality" is our operationalisation, not PRH's own claim. The check is also weakly sensitive, because the history answers themselves reach only 0.039 and 0.064 against the target kernel.

The world-model critique holds that text gives only part of the world and that predictive, language-free learning can recover more [@balestriero2026jepaprh; @dawid2024lecun]. In this task pictures do not supply what text lacks. I-JEPA on the bar chart came no closer to the unseen answers than text did. Qwen3.5-397B predicted far worse from the chart than from text (+2.562 against +0.280 to P4), although a one-image probe suggests it read the bars correctly. Where glyphs beat text on the visible history, the gain traces to compression into six numbers. The missing information is not perceptual. Answers to unseen items are not in the history beyond what regression on the cohort extracts.

Plato's Key carries a reader from one model to another by one rotation [@cheng2026platoskey]. That presupposes a reader with something to carry. For the unseen answers, own readers barely beat item means, so transfer shares are ratios of noise and undefined in substance. On the visible history the transfer works (shares 0.60 between sizes, 0.49 text to picture, 0.28 to I-JEPA). Rotation transfers what a representation holds; it does not create knowledge of the person.

All of this is exploratory. Each scaling series has four points, so a permutation p cannot fall below 0.083. The person bootstrap measures the precision of each point, not the sampling of models. The hosted series mixes families. Mutual-kNN over 50 items captures coarse structure only [@koepke2026platocave]. [S5: behavioural points of the hosted models for H17, available only from IPIP-5.]

### 6.3 Practical implications

For personality science and survey imputation, four practices follow.

First, compare a language-model method with the item mean and a ridge on the same input. Without them, a gain over the scale midpoint or over other model variants says little. Our reimplementation of an embedding method reproduced its published accuracy (r = 0.376 against 0.37), yet the profile of item means reached 0.477 on the same metric [@abdurahman2024deep].

Second, split the error into level and deviations. A model can order people reasonably and still lose by level. Level can be repaired by substituting cohort means, but that requires a cohort.

Third, report a calibrated pairing contrast with a permuted-history twin. Only the twin shows whether pairing comes from the model's prior or from the training histories. Calibration matters: under the original single-seed negative control, ridge itself failed.

Fourth, state the result in people. N\* tells a reader whether 20, 200 or 2,000 respondents would serve better than the model.

Where might language-model priors still help? Without any cohort, text methods beat the scale midpoint (MSE 1.587 and 1.618 against 1.672), but ten respondents do better. For new items with no response data, the judged kernels carry item structure worth about 100–190 people, which could serve as a prior for item covariance. We did not test that use, and pre-training exposure may inflate it (Section 6.4). [S5: whether a hosted-model hybrid helps below N_x (H16).]

### 6.4 Limitations

*Public archive.* The IPIP-FFM archive is public. Hosted models may have seen it, or work derived from it, in pre-training. This affects all blocks alike, and our leakage control cannot detect it. We cannot tell how much of the judged kernel was learned from the data themselves.

*One instrument and one target.* All results concern the IPIP-50 markers, Conscientiousness as target and a 20-answer history. On IPIP-4 the cohort ladder kept nearly the same order across rotated targets, but no language-model approach was scored on them.

*Platform and models.* All adapters come from one platform with one recipe. The platform ignored the requested batch size, so the small-batch runs are replicates, and the number of optimiser steps never varied on its own. The variants were scored on 400 people. Hosted models are closed and versioned; their weights and training data cannot be inspected, and later versions may differ.

*Decisions after seeing open data.* IPIP-4 was analysed repeatedly. S1p, the new negative-control criterion and the P4-CV qualifier were chosen after their values on open data were seen. The reading of H3 changed: the claim that model pairing lies inside ridge's path does not hold on IPIP-4 (T5-9B S1p +0.0206 [+0.0027, +0.0386]), although stacking adds nothing (−0.0001). The full scoring of the platform-recipe 9B and the small-batch runs were decided after earlier results. All are disclosed (Section 3.8).

*Technical deviations.* A merge error left the first round of Qwen3.5/3.6 adapters with zero LoRA updates; those numbers are void. Gemma-3-4B needed a key remapping. E11f ran after an items-hash constant was updated to an extended package with identical texts. Each is logged with its fix and disclosed.

*Few size points.* Four points per series support descriptions, not slope estimates.

*Images.* The renders carry different amounts of information: the bar chart all 20 answers, the glyphs six numbers. Gemma-4-31B returned 2,020 invalid picture answers.

*Cutoff.* R5 on the IPIP-4 test block covers only 200 people, so H4, H9, H10 and H12 were untested in exploration, and the hosted points of H17's behavioural series exist only on IPIP-5. R5-icl on IPIP-5 covers 400 of the 800 people the fallback rule names [S5: final coverage]. T5-27B was scored on 800 people.

### 6.5 What would change the conclusions

[IF CONFIRMED: The sealed results support the main claim; its generality rests on the replications below.] [IF NOT: If H10b, H11b or H12b is refuted on IPIP-5, the registered scenario rule turns the paper to where language models add to the cohort. That result must then be replicated on external retest data before submission.] Such data are at hand: HEXACO-100 retest data [@henry2022hexaco] and the 100 Nuances pool [@henry2025nuances; @henry2021nuancesdata]. A different instrument and population would test whether the exchange rate is a property of IPIP-50 or of the task. The 4,317 reserve rows of IPIP-5 allow one more sealed test, under a plan written before they are read. More size points, with hosted-model behaviour on full blocks and fine-tuning recipes that vary the number of steps alone, would turn the four-point series into estimates. Until then, the conclusion is narrow. On this task, a language model's knowledge of the items is real, but against a cohort it is worth between five people and the cohort it was trained on.
