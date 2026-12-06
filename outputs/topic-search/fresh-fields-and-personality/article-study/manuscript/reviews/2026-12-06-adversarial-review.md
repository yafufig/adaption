---
title: "Adversarial Review — preprint v3 (pre-unseal)"
role: adversarial
date: 2026-12-06
manuscript: manuscript/preprint-v3-S1..S6
reporting_standard: TRIPOD + preregistration
---

Reviewer stance: Reviewer 2, an external referee in ML evaluation and psychometrics. I read S1–S2, S3, S4 and S6; the plan v3 and amendments v3.6–v3.18; the deviations log; the dry runs 0612 and 0612b; and the E11, E11e, E11f, H17 and V-M2-lite result files. I also read the code where a claim depends on an implementation detail (`adapter_identity_confirm5.py`, `v39_images.py`, `e11_platonic_kernel.py`). I opened no IPIP-5 target. I made no API or GPU calls. I ran one local CPU computation on the saved open kernels (`work/e11/kernels-local.npz`: IPIP-1 K_ref and IPIP-4 K_people). The script is in the session scratchpad (`keykernel.py`).

## Summary

The manuscript asks how many surveyed people a language model is worth when it predicts a person's ten Conscientiousness answers from 20 other answers. On open IPIP-4 it reports that no language-model approach beats a ridge fitted on the same 2,000-person cohort. It also reports three further things. Fine-tuned readers reach near-parity, but only by learning from the cohort. Hosted models encode the item correlation structure, which it values at about 100–190 people, but not knowledge of the person. Scale buys structure in behaviour but not in representation.

The equal-input audit, the extensive negative reporting and the sealed-sample design are real strengths. However, several central inferences are not identified by the design:
- One registered verdict, H11b, is biased by an implementation choice toward the authors' thesis.
- The "common currency" mixes units that do not convert into each other.
- The headline kernel result is largely reproducible from the public scoring key.
- The PRH/LeCun "tests" cannot discriminate with four points.

Several of these can and should be fixed by an amendment before IPIP-5 is unsealed.

## Major Issues

**1. The registration record in the manuscript is incomplete and partly wrong.** (S3 §3 opening; §3.8; S6 §6.4)
- *What is wrong.* S3 says the plan is "a base version (v3) and eight amendments", and §3.8 narrates only up to v3.7. The repository holds v3.1–v3.18 plus v3.5.1, which is 19 amendment files. §3.8 never mentions the following:
  - v3.8 (E11) and v3.9 (images);
  - v3.10, which introduces H14–H16 and the whole "exchange rate" framing of the paper;
  - v3.11, which moves the cutoff and makes unsealing a user decision, with hypotheses still changeable;
  - v3.12/v3.16 (H17), v3.13 (H18) and v3.15 (E11f);
  - v3.14, which changed H16 *after* the IPIP-4 dry run showed OLS instability, and tightened the global refutation rule;
  - v3.17, which scored auto-9B in full *after* seeing its 400-person result;
  - v3.18 (glyphs).
- *Why it matters.* S6 §6.4 says "All are disclosed (Section 3.8)". That is false for v3.14 and v3.17. The H17 operational decisions D1–D5 and the E11f choices outside v3.15 (PCA k = 199, pooled-ratio shares, "undefined" rule) are not disclosed in the manuscript at all.
- *Mislabelled contributions.* S1 presents two contributions as findings of a sealed design: contribution 1 (N\*, N_eq, N_x) and contribution 4 ("A test of what scale buys, PRH against its world-model critique"). In fact H14, H15, H17 and H18 are descriptive, and E11/E11e/E11f/H18 use open data only.
- *Resolution.*
  - Replace §3.8 with a complete amendment table: version, timestamp, what had been seen (IPIP-4 results, dry runs, void T5 numbers), confirmatory or descriptive status, and whether the amendment loosened or tightened any rule.
  - Label every Abstract/S1 claim as confirmatory (IPIP-5, registered rule) or exploratory.
  - State whether the author forecasts in v3.10 (N\* ≤ 50; "rise with size not significant") were written before or after the invalid-LoRA discovery (log 2026-12-05 02:50). v3.5.1 was motivated by void numbers; v3.10 may have been too.

**2. H11b (and, via the same machinery, H2a/H15 ratios) is biased toward "the LLM adds nothing".** (S3 §3.4/§3.5; code `adapter_identity_confirm5.py` docstring A5–A6, `derived_forecasts`)
- *The mechanism.* X-stack = P4 + β_j(X − P4), with β_j fitted on IPIP-4 training people 0–399. For T5/T2, those are the people the adapter was trained on. The in-sample predictions look much better than out-of-sample ones (`adapter-identity-t5-ipip4.md`):

  | Adapter | MSE in sample, training 0–399 | P4 cross-fit, same people | Test Δ to P4 |
  |---|---|---|---|
  | T5-9B | 1.3547 | 1.3540 | +0.0215 |
  | auto-9B | 1.3100 | 1.3540 | +0.0092 |
  | hp-9B | 1.1622 | 1.3540 | — |

- *Why that biases the verdict.* An inflated β (dry run: mean β = 0.507 for 9B) over-weights the reader on test data and degrades the stack. A correctly fitted stack has expected Δst ≤ 0, so "confirmed" (lower bound > −0.005) essentially requires the stack to fail. Mis-fitted β makes failing more likely. The margin −0.005 is also the size of the CI half-width (dry run: −0.0001 [−0.0051, +0.0049]). On IPIP-4 the verdict flipped when a single person was removed (S-dup). That is not "not robust to duplicates"; it is a knife-edge.
- *The refutation rule is asymmetric.* v3.14 §5 requires both the CI bound and a Holm p for "refuted" (the LLM adds, scenario D′). "Confirmed" needs only the CI bound.
- *Related problem with k for C̃.* The docstring A5 calls the in-sample k "conservative". The authors' own numbers show the opposite: training-based k exceeds test-based k for every adapter (9B 1.297 vs 1.230; 27B-perm 1.843 vs 1.712; oss-20B 2.254 vs 2.042). C̃ for adapters is therefore inflated by 3–10%. That favours H2b, and changes the "share of ridge's pairing" ratios.
- *Resolution, before unsealing (new version).*
  - Estimate the T5/T2 stack β and k on IPIP-4 *test* people. They are open, and the adapters never saw them. Use them for IPIP-5.
  - Make the refutation and confirmation rules symmetric.
  - Report H11b as an estimate with its CI, together with a precision statement (the minimal detectable gain at n = 1,600).
  - Keep the registered version as a sensitivity analysis.

**3. The real-vs-permuted twin does not show that "pairing is learned from the cohort, not supplied by the model's prior".** (S4 §4.2 "Real against permuted histories"; S6 §6.1; Table 4 row 4)
- *Why the control cannot do this.* T5-perm is trained on histories permuted within domain × key. That destroys the cohort's answer–item signal. The control therefore shows that the cohort signal is *necessary*. It cannot show that the model's semantic prior contributes nothing. A reader could need the cohort to "unlock" its text prior, and the twin would look identical. The training also actively teaches T5-perm that item identity is uninformative.
- *Resolution.* Two designs answer the question.
  - An item-text relabelling control: consistently swap item statements across items in training and test (or use meaningless item IDs). This keeps the cohort statistics and removes semantics.
  - A data-efficiency curve: fine-tune the same reader on N ∈ {20, 50, 200, 500} random cohort members and compare with ridge on the same N. This is literally the paper's exchange-rate question for the class that comes closest to ridge. H16 excludes T5 for exactly this reason, so the paper currently has no N-matched evidence for its best class.
- Until one of these is run, S6's sentence "because it learned from them" is an assertion.

**4. N\*, N_eq and N_x are not a common currency, and N\* is weakly identified where it matters.** (S1 contributions; S4 §4.3, §4.5; S6 §6.1–6.2)
- *N\* for fine-tuned readers counts people the reader itself consumed.* "Worth 1,000–2,000 of the 2,000 it was trained on" is a data-efficiency ratio, not the value of a prior.
- *Between 500 and 2,000 the cohort curve is nearly flat.* The N\* bins there correspond to MSE differences of about the size of replicate noise: 9B vs 9B-rep differ by −0.0063 [−0.0102, −0.0025], larger than the 27B Δ to P4.
- *The size trend rests on one point.* The reported ρ = 0.77 [0.63, 0.89] comes from three ties at 1,000 and a single 27B point at 2,000. That point is on 800 people and its Δ CI includes zero. The bracket is a person bootstrap of N\* with the four models held fixed; it is not inference about scaling. The degenerate CIs ([5, 5], [1,000, 1,000]) are grid artefacts.
- *N_eq is a different kind of quantity.* It measures how fast a 50 × 50 correlation estimate converges under a chosen similarity metric. It depends on the metric: for DeepSeek it is ≈187 by mknn5 and ≈105 by CKA. It says nothing about predicting a person.
- *The units are then compared directly.* S6 §6.2–6.3 sets "worth 100–190 people" (kernel) beside "worth five/ten people" (behaviour) as if they were the same unit.
- *Resolution.*
  - Make N_eq behavioural. Plug each judged kernel into a conditional-expectation predictor (Gaussian/P3-type: LLM correlations combined with cohort means and SDs, or with N-person means). Its N\* is then commensurable with everything else.
  - Interpolate N\* continuously, and bootstrap over subsamples × people.
  - Report the MSE gap next to every N\*.
  - Otherwise, drop "common currency" from the contributions.

**5. The judged-kernel result ("worth about 100–190 respondents") is largely reproducible from the public scoring key, and is exposed to pre-training contamination.** (S4 §4.5; S6 §6.2–6.3)
- *What I computed* (open data only). K_ref is the IPIP-1 test kernel saved by E11. A binary kernel needs only to know each item's domain and keying: +1 for same domain and same key sign, −1 for same domain and opposite sign, 0 otherwise. I took the signs from the first within-domain eigenvector of IPIP-4 K_people.

  | Kernel | mknn5 | RSA | CKA |
  |---|---|---|---|
  | Binary key kernel | 0.719 [0.700, 0.738]* | 0.661 | 0.813 |
  | One factor per domain (IPIP-4 loadings) | 0.764 | 0.663 | 0.901 |
  | Hosted judged kernels | 0.784–0.788 | 0.80–0.86 | 0.91–0.93 |

  \*Range over random tie-breaks.

- *What this means.* On E11's own curve, the binary key kernel's mknn5 equals N ≈ 100 (0.716 at N = 100). So on the headline metric, most of the "100–190 people" is reachable from the scoring key, which is published with the IPIP items. Judged kernels do add something on RSA and CKA, and that increment is the defensible finding.
- *Contamination.* The IPIP-FFM archive (also mirrored as a widely used 1M-row Kaggle dataset) has many public EDA notebooks showing exactly these correlation heatmaps. The "flat with size" result is also consistent with recall of a fixed public artefact.
- *Resolution.*
  - Add key-only and factor baselines to E11 and report N_eq *above* the key baseline.
  - Repeat the judged kernel on a less-exposed pool with retest data: 100NP or HEXACO, paraphrased items, or newly written items.
  - Add a membership/canary probe: ask models to complete archive rows versus synthetic rows.
  - Soften "a language model's knowledge of the items is real" (S6 §6.5) to "knowledge of the published structure of these items".

**6. H17 cannot discriminate between its outcomes, its reading depends on the metric, and S4 quotes a stale number.** (S4 §4.5 and Figure 3; S6 §6.2; `h17-prh-vs-lecun.md`)
- *The registered rule cannot be met.* v3.12 requires slopes "significant at 5%". With n = 4 the smallest permutation p is 0.083, so (i) and (ii) are unattainable by permutation.
- *The substitute test is the wrong one.* D1, adopted outside the plan, replaces this with a person bootstrap. That treats the four models as fixed and declares ρ = −0.80 "significant". In the earlier 5-point version, ρ = 0.10 [0.10, 0.30] was also "significant".
- *The reading depends on the metric.* The primary metric (last layer, signed, mknn5) gives ρ = −0.80, whereas RSA (last, signed) gives ρ = +0.80, "significant > 0". RSA would yield reading (ii), the author's forecast. S4 does not report this disagreement.
- *The two sides of the comparison come from different models.* The kernel series uses base models; the pairing series uses adapters.
- *Stale number.* S4 says "Adding the judged 397B kernel as a fifth point turns the kernel's ρ to 0.10". That is the commit-ea186c5 version. The current file has an 8-point pooled series with ρ = 0.723 [0.587, 0.810], permutation p = 0.051, reading (ii). The Figure 3 caption ("the point at 397B is the judged kernel") is stale too.
- *The R5 series contains no signal.* Judged kernels differ by 0.784 vs 0.788, which is one neighbour out of 250. Sizes are MoE *total* parameters (Qwen3.5-397B-A17B entered as 403B); by active parameters the order changes.
- *Resolution.* Report H17 as description only, with all metrics side by side. Remove "test" language. If kept, a decisive version needs at least 8 within-family sizes and effect-size estimates.

**7. "PRH / LeCun tested on real people" is overclaimed, and the person-level negatives are underpowered by construction.** (S1 ¶4 and contribution 4; S4 §4.6; S6 §6.2)
- *Cross-modal "convergence".* It is measured *within one model*: the same Qwen3.5-9B backbone reads text and a picture of the same 20 numbers. PRH concerns independently trained models. Gemma-3-4b-pt's image path fails (text ~ picture CKA 0.13), and that should be read as a reader failure, not as data.
- *The person-level check has no headroom.* The "not on people's unseen answers" check has a ceiling of 0.039/0.064: the history answers themselves reach no further.
- *E11f fits each reader on 200 people with PCA k = 199.* On the authors' own cohort curve, ridge on the *raw answers* at N = 200 equals the 2,000-person item mean (1.4014 vs 1.4016). The null "own readers gain ≤ 0.014" is therefore expected from sample size alone. Two further signs that the probe is underpowered:
  - E11f has no raw-answer reader at the same n.
  - T5-9B-real's hidden-state reader gains 0.008–0.012, although that model's own outputs gain about 0.065 over P1.
- *The LeCun position is weakly sourced.* It is attributed to a tutorial on energy-based models (Dawid & LeCun 2024, already carrying a [CHECK]) and to an abstract-only reading of Balestriero & LeCun 2026.
- *Resolution.*
  - Fit E11f readers on the 2,000 IPIP-4 training people; their hidden states are cheap to compute.
  - Add the raw-answer reader as the reference.
  - Restate §6.2 as "within-model text/picture agreement".
  - Drop "tested on real people" until there is a design that can fail.

**8. The image experiments are confounded beyond the information-volume caveat already given.** (S4 §4.6, Table 7, V-M2-lite; Table 4 last rows; S6 §6.2)
- *Pooling.* The feature is the mean over image-token positions. That discards spatial position, which is where a bar chart's information lives. Glyph global properties (colour, area, size) survive mean pooling. "Encoding matters at equal information" (L6 vs L1a-agg) may be "survives mean pooling" rather than "is better encoded".
- *Resolution.* Renders were 256 px, against 96 px in the audit and I-JEPA's 224 px input. Legibility under the readers' preprocessing was not checked.
- *Gemma's picture answers.* V-M2-lite replaced 2,020 invalid picture answers with the training item mean P1 (`v39_images.py`, V3). No denominator is given, and the unit (call or item answer) is unstated. Gemma's "picture" score (MSE 1.405) beats its own text score (1.600) by 0.195 [0.132, 0.259]. Table 4 ("hosted models reading the bar chart or the face predict worse than from text") and S6 ("pictures do not supply what text lacks") therefore rest on Qwen only.
- *Qwen's bar-chart failure.* MSE 3.86 on a 1–5 scale with L = 1.478 points to a systematic prompt or reading failure, not "less information in pictures".
- *Resolution.*
  - Add a linear decodability probe of the 20 values from each feature (a manipulation check).
  - Use position-preserving features.
  - Report denominators, and restrict the claims to Qwen.

**9. The benchmark choice (P4, α = 30) and missing strong rivals can drive verdicts.** (S3 §3.3, §3.7; S4 §4.1–4.2; S6 §6.1)
- *Parity disappears against the tuned ridge.* P4 is under-regularised: P4-CV gains −0.0040. The "parity" claims weaken against P4-CV: 27B +0.0098 [−0.0017, +0.0210]; auto-9B +0.0131 [+0.0043, +0.0219], a significant loss.
- *Refutations could be shrinkage artefacts.* Stacking onto an under-regularised P4 can gain through shrinkage alone; β for 9B is 0.507 against P4 and 0.442 against P4-CV. Yet S3 says "the consequences of a refutation against P4 still apply". A regularisation artefact could therefore turn the paper to scenario D′.
- *Missing rivals:*
  - TabPFN and MICE-PMM, which are the rivals Holtdirk et al. actually used;
  - an ordinal MIRT/graded-response model, the psychometric standard for item imputation;
  - a GEMS-type graph model;
  - the LLM-kernel conditional expectation (see issue 4).
- *Resolution.* Amend before unsealing: scenario D′ requires refutation against both P4 and P4-CV. Add TabPFN and MICE as descriptive rivals.

**10. One citation is mis-characterised, quotations are unverified, and the literature has gaps.** (S1 ¶1–2; S2)
- *Suh et al. 2026 is mis-characterised.* Its own title is "Graph-Based Alternatives to LLMs for Human Simulation". GEMS is a *graph neural network, non-LLM* method that matches or beats the best LLM methods with about three orders of magnitude fewer parameters. S1 cites it for "pooled fine-tuning teaches a 7–8B model…". S2 says "GEMS evaluates pooled and few-shot fine-tuning" and "finds fine-tuned 7–8B models ahead of matrix factorisation". The table numbers (66.36% vs 62.77%) are correct, but the paper's main result directly supports this manuscript's thesis and is omitted.
- *Ahn et al. 2026 quotations.* "a reference, not a competitor on the same information" appears in the project notes only as a Russian paraphrase (`novelty-review.md` l. 50). It must not carry quotation marks until checked against the PDF. The ridge R² figures are contested in the project's own notes.
- *Missing literature:*
  - Argyle et al. 2023 (flagged [CHECK], no bib key);
  - silicon-sampling critiques: Bisbee et al. 2024 (*Political Analysis*), Dominguez-Olmedo et al. 2024 (NeurIPS), Santurkar et al. 2023 (OpinionQA), Wang, Morgenstern & Dickerson 2025 (*Nature Machine Intelligence*);
  - psychometric work that predicts item correlations from text: Hommel & Arslan (SurveyBot3000), Wulff & Mata 2025 (*Nature Human Behaviour*), Rosenbusch et al. 2020 (Semantic Scale Network). This last group directly anticipates E11.
  - All of these are to be verified before citing.

**11. The meaning of the pairing contrast C/C̃ is narrower than the text implies.** (S3 §3.5–3.6; S4 §4.2–4.3; S6 §6.1)
- *What ridge's pairing actually is.* The calibration shows that ridge's empirical C is fully explained by heterogeneous loadings (C = 0.100 under N1 vs 0.090 observed). "Pairing" is therefore knowledge of differential loadings, which the factor model P3 also has (0.098). "Reproduces 0.49–0.87 of ridge's pairing" means "partly reproduces the loading pattern".
- *Normalisation mixes in noise.* C̃ is normalised by the total between-person SD, so a noisy copy of P4 gets C̃ < C(P4). The ratio confounds noise with missing pairing.
- *Small positive bias under the null.* Under the target-permutation control, the mean C̃ is positive for most cohort learners: P4 +0.0022 [+0.0006, +0.0037]. The 100 permutations share predictions, so the "CI of the mean" understates variance.
- *A tension worth stating.* Hosted models state the item correlation structure (kernel ≈ 0.78) yet show no pairing in prediction (Qwen text C̃ −0.005 on 200 people).
- *Resolution.* Rename C as loading-pattern pairing. Report C, k and the noise share separately. Discuss the tension explicitly; it is interesting.

## Minor Issues

1. Table 6 lists R3 steps as "— [TODO]", but the log (2026-12-04, R3 task 4′) records `trainer_state`: 92 steps, 2 epochs.
2. S3 §3.5 defines N\* against "a hosted model's MSE", but it is computed for every X.
3. Scenario rule: plan v3 H11 says "H11a **or** H11b refuted → main result changes"; S3 §3.7 and v3 §8 say "H10b or H11b". Reconcile.
4. The H15 level share is a ratio with small denominators (27B 0.17 of 0.0057; auto-9B −0.16). Report L and Δ instead.
5. The series mixes n: 27B is on 800 people, the others on 1,600, and the 400-person variants sit in the same tables. Mark them in every figure.
6. E11e person bootstrap with replacement duplicates people, which inflates kernel similarity; the CIs above point estimates are evidence of this. Contrast CIs inherit the bias. Use subsampling without replacement or the jackknife.
7. The gpt-oss-20B negative is attributed to the "reading format", which was chosen from two candidates only. Do not generalise to MoE chat models.
8. Hosted models were accessed through a third-party gateway. Report the exact API model identifiers, dates and any quantisation. A single temperature-0 sample is used for judged kernels; report repeat-call agreement.
9. Holtdirk 2026: "MICE Forest", "the mode" and "lower coverage" are not in the abstract. Verify against the full text. "84 configurations", "six open-weight LLMs", "MICE PMM", "TabPFN" and "2–3 orders of magnitude more compute" are confirmed.
10. The one-image reading probe (n = 1 per model) is not evidence that "it read the bars correctly" in general.
11. TRIPOD participant flow: the IPC = 1 and complete-case filters select respondents. Give a flow diagram (1,015,341 → 25,218 → 14,893; 9,920 → 5,917) and a comparison of excluded vs included on available variables.
12. E11 hidden states are taken without the chat template, whereas the readers run with it. The kernel and behaviour therefore come from different input distributions.
13. Kim & Lee (arXiv 2305.09620), Argyle 2023, Chernoff 1973 and Andrews 1972 are cited or named but are not in the .bib.

## Editorial

- Harmonise the citation style: S3 uses "[Author year]", the other sections use [@key].
- Figures carry Russian labels. "2 020" should be "2,020".
- Replace "the author predicted" with a consistent voice ("we", or "the registered forecast").
- Avoid "worth N people" without stating the unit (behavioural MSE vs kernel metric) every time.
- Table 4 compresses too much into the last two rows. Split the E11e, E11f and V-M2-lite answers.
- The S6 §6.5 closing sentence ("worth between five people and the cohort it was trained on") is quotable but collapses incommensurable units (issue 4).

## Methodological Assessment

| Standard item | Status | Comment |
|---|---|---|
| Prereg: hypotheses, metrics, decision rules fixed before test data | Largely met | Seal is procedural and code-enforced; good. But 19 amendments, several written after open-data results (v3.4, v3.5.1, v3.10, v3.14, v3.17), and v3.11 allows further changes before unsealing. |
| Prereg: deviations disclosed in manuscript | Not met | §3.8 stops at v3.7 and miscounts the amendments (issue 1). |
| Prereg: confirmatory vs exploratory separation | Partly met | S4 is clearly labelled. S1 contributions 1 and 4 blur it. |
| Prereg: power/precision | Not met | No precision analysis for the H10b/H11b margins (−0.005), which are about the size of the CI half-width. H17 cannot reach its own significance rule. |
| TRIPOD: source of data, participants, flow | Partial | Lottery specified, but no flow diagram and no selection analysis (minor 11). |
| TRIPOD: outcome and predictors defined | Met | Same 20 answers for every X. |
| TRIPOD: sample size | Partial | Fixed by design; no justification for 200/400/800-person subsets. |
| TRIPOD: missing data | Partial | Invalid LLM answers are replaced by P1 (R5, V-M2). Denominators are not reported for Gemma pictures. |
| TRIPOD: model development and tuning | Problem | P4 untuned while rivals are tuned. In-sample β and k for adapters (issue 2). |
| TRIPOD: performance (calibration + discrimination) | Strength | The L/D split is a calibration-in-the-large decomposition. Report calibration slopes too. |
| TRIPOD: internal/external validation | Pending | IPIP-5 is a same-population temporal-free split, not external validation. The registered external replication (100NP/HEXACO) applies only under scenario D′. |
| Reproducibility | Strong | Hashes, seeds, self-checks (40 in the dry run, 373 in H17), frozen code. |
| Leakage | Mostly controlled | Leak control works for cohort learners. Uncontrolled: pre-training exposure of the public archive (issue 5). In-sample adapter quantities (issue 2) are not leakage but an optimistic bias of the same kind. |

## Falsification Test

- *Core claim.* "Against a ridge on the same input, language models add nothing; their value is worth fewer people than the cohort they need."
- *What would falsify it on IPIP-5.* H10b or H11b refuted (the stack beats P4 by more than 0.005 with Holm), or H11a or H1 refuted (an LLM beats P4 by more than 0.02).
- *Can the design produce that outcome?* For R5, yes. For T5, the falsifying direction is handicapped in three ways:
  - in-sample β inflation;
  - a refutation rule stricter than the confirmation rule;
  - a margin equal to the CI half-width.

  If H11b is "confirmed" on IPIP-5 under the current code, that is weak evidence. If it is "refuted" against P4 only, that may be a shrinkage artefact (issue 9). Both problems can be removed by a pre-unseal amendment.
- *H17/H18.* As registered, neither can falsify PRH or the LeCun position (issue 6). H16 can be falsified, but on IPIP-4 it had a single, worst-case candidate (T1).
- *Credit.* The authors honestly recorded several failed forecasts: N\* ≤ 50; kernel growth with size; H17 (ii); "face not better than bars"; H3 inside the ridge path.

## Spot-checks (numbers; citations)

| # | Claim in manuscript | Source checked | Result |
|---|---|---|---|
| N1 | T5-9B Δ = +0.0215 [+0.0119, +0.0311], C̃̄ 0.0638, S1p +0.0206 [+0.0027, +0.0386], Holm p 0.037 (S4 §4.2–4.3) | dryrun-0612.md | Correct |
| N2 | Cohort curve 1.4534 (N = 20), 1.4014 (N = 200) vs P1 1.4016 (S4 §4.3, S6 §6.1) | dryrun-0612.json (median envelope 1.45344; 1.40139) | Correct |
| N3 | Judged kernels mknn5 0.784–0.788; Qwen N_eq 180/141/129; ceiling 0.896 (S4 §4.5) | e11-platonic-kernel.md | Correct (but see issue 5) |
| N4 | "Adding the judged 397B kernel as a fifth point turns the kernel's ρ to 0.10" (S4 §4.5) | h17-prh-vs-lecun.md (current) vs commit ea186c5 | **Stale**: now 8 points, ρ = 0.723 [0.587, 0.810], p = 0.051 |
| N5 | Qwen/Gemma text Δ +0.280 / +0.298; vs P1 +0.184 / +0.202; L 0.124 / 0.211 (S6 §6.1) | v39-images.json (L = R7-literal) | Correct |
| N6 | Gemma picture +0.103 [0.044, 0.164] to P4; "hosted models … from the bar chart … predict worse than from text" (Table 4) | v39-images.json | Number correct; **generalisation false for Gemma** (picture/fallback beats text by 0.195) |
| N7 | H14 ρ = 0.77 [0.63, 0.89] (S4 §4.3) | dryrun-0612.md | Number correct; interval is a person bootstrap over 4 fixed models with ties — not scaling inference |
| N8 | "eight amendments" (S3 §3) | input/ideas/ | **Wrong**: v3.1–v3.18 + v3.5.1 |
| N9 | k "in-sample; conservative" (code A5, underlying C̃ in S4) | t5-ipip4.md per-adapter k | **Contradicted**: training k > test k for all adapters |
| N10 | R3 steps "— [TODO]" (Table 6) | log 2026-12-04 | Available: 92 steps |
| C1 | Suh et al. 2026 (GEMS): "fine-tuned 7–8B models ahead of matrix factorisation"; "GEMS evaluates pooled and few-shot fine-tuning" | ACL Anthology abstract; project novelty-review | **Mis-characterised**: GEMS is a graph (non-LLM) method that matches or beats LLMs; the numbers are correct |
| C2 | Holtdirk et al. 2026: 84 ICL configurations, six open models, at best competitive with MICE/TabPFN, 2–3 orders of magnitude more compute | arXiv 2606.09351 abstract | Correct; "MICE Forest", "mode" and "coverage" not verifiable from the abstract |
| C3 | Ahn et al. 2026: quoted "a reference, not a competitor on the same information"; "a gain at one level does not show a gain at another" | arXiv 2608.29455 abstract; project notes | **Unverified quotations**; the first exists only as a Russian paraphrase in the notes |
| C4 | Dawid & LeCun 2024 as the source of "text gives only part of the world; scale does not repair this" | bib entry, S1 [CHECK] | Weak: a tutorial on EBMs; the authors' own CHECK is unresolved |
| C5 | Cheng et al. 2026 "Plato's Key" | bib note | A blog post only, no paper or code; cite as such and soften the methodological reliance |

## Evidence grading of the 3 central claims

| Claim | Evidence type | Grade | Rationale |
|---|---|---|---|
| A. No language-model approach is reliably more accurate than ridge on the same input; prompted, item-text and personal-LoRA methods lose mainly by level | Exploratory on one open block; registered confirmatory test pending; one instrument and target | **Moderate** for prompted, text and T1 (large, consistent effects; R5 on 200 people only). **Low** for pooled readers (near-parity, knife-edge H11b with in-sample β bias, under-regularised benchmark) | Downgrade: imprecision and design bias (issue 2, issue 9). Upgrade: preregistration and the seal, once IPIP-5 is read with the fixed code |
| B. Pooled readers' pairing is learned from the cohort, not supplied by the LM's prior | Exploratory; single control (within-key permuted training) | **Low** | The control cannot separate "prior irrelevant" from "prior needs the cohort" (issue 3); C̃ normalisation and the in-sample k add bias (issues 2, 11) |
| C. LMs know the items (worth ~100–190 people) but not the person; representations converge across modalities but not on people; scale buys no representational structure | Exploratory, open data; 4-point series; within-model cross-modal comparisons; 200-person readers | **Very low** | A key-only kernel reaches N_eq ≈ 100 on mknn5 (issue 5); contamination is untested; H17 cannot discriminate and is metric-dependent (issue 6); the E11f null is expected at n = 200 (issue 7); image confounds (issue 8) |

**Overall recommendation (adversarial): major revision.** Do not unseal IPIP-5 until a new amendment does the following:
- (a) fixes the T5 stack β and k by estimating them on open IPIP-4 test people;
- (b) symmetrises the refutation and confirmation rules and adds the P4-CV requirement for scenario D′;
- (c) fixes the confirmatory set that will appear in the abstract.

Separately, rewrite §3.8 completely, and recast H17, H18 and the "common currency" as descriptive unless the redesigns in issues 3–5 are run.
