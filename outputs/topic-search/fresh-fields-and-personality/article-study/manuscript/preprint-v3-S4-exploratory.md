<!--
S4 draft (preprint v3), written 2026-12-06. EXPLORATORY ONLY: open IPIP-4 (and IPIP-1 for E11 K_ref). No IPIP-5 target was opened for this draft.

Sources used (all paths relative to article-study/):
- REVISION 2026-12-06 (after reviews M1–M10, m1–m4): numbers updated from adapter-identity-confirm5-ipip4-dryrun-v319.md / .json (code d6560faa522c…, 52/52 self-checks; same verdicts as 0612 plus v3.19 blocks: S-stack, N*₀/N*_trained, interpolation, wide envelope, P4-CV columns, P8_mice), e11-platonic-kernel.md (K_key section), e11f-platos-key.md (raw20 reference reader), e11e-crossmodal.json (v319_cka_C_over_ceiling), h17-prh-vs-lecun.md (current, 08:27), knowledge/_meta/log.md (R3: 92 steps).
- adapter-identity-confirm5-ipip4-dryrun-0612.md / .json  (main "Все X" table, H1-H3, H11, H13-H16 dry-run verdicts, T5-stack in json "derived", negative control, leak control, S-dup, technical gates, R5/R5-icl gate on training answers, H16 envelope medians from json)
- adapter-identity-r7-ipip4.md  (cohort ladder, target rotation, H9-b positive control and native metric, best no-cohort rival)
- adapter-identity-vm1-ipip4.md  (V-M1 / H13, alpha curve, PS+P4, tied mixture vs P4-CV)
- adapter-identity-t5-ipip4.md  (T5 ladder, real/perm/rep, H11c exploration, variants, item-mean SD/correlations, in-sample MSE of hp-9B)
- knowledge/_meta/log.md  (invalid-LoRA bug and rerun; G4B key remap; actual recipes from trainer_state: steps/epochs/rank/lr; batch_size ignored (v3.5.1); auto-9B 400 vs 1600; decisions taken after seeing IPIP-4 results)
- e11-platonic-kernel.md  (E11a-d, hidden-state and judged kernels, N_eq)
- h17-prh-vs-lecun.md  (H17 slopes, reading rule, S1 item-bootstrap caveat)
- e11e-crossmodal.json  (E11e/H18: keys H18, H18_reading, v318_renders incl. agg6_reference, forecast, reading_rule, limitation; ans_hist~ans_C reference under models/*; constant_answer_people) — 4.6, Table 7
- e11f-platos-key.md / .json  (E11f: own readers vs P1, group transfer shares for C and history targets, 20 splits) — 4.6
- input/ideas/text-vs-cohort-plan-v3.9.md, v3.13.md, v3.15.md, v3.18.md  (design of E11e, H18 reading rule, E11f, v3.18 renders and forecasts)
- e11e_crossmodal_gpu.py docstring  (render list, picture feature = mean over image-token positions)
- knowledge/_meta/log.md 2026-12-06 03:15 and 03:30  (orientation only; numbers re-read from the JSON/MD). NB: the log calls L6 a "glyph face" and L2a a "radar"; the JSON and v3.18 define L2a = Chernoff face, L6 = rich 3D of the six aggregates — the JSON labels are used.
- v39-images.md  (design only)
- adapter-identity-evidence.md  (earlier personal-LoRA result on IPIP-50, one sentence in 4.4)
- figures/t5-size-ladder-ipip4.png, figures/e11-alignment.png, figures/h17-structure-vs-level.png
- Style/terminology: manuscript/preprint-v3-S3-design.md, preprint-v3-S1-S2.md, outline/preprint-v3.md, final-package-checklist.md
- Citation keys: manuscript/references-preprint-v3.bib only. Format [@key] in every section (S3 harmonised 2026-12-06).

Open spots:
- V-M2-lite filled from v39-images.json (analysis created 2026-12-06 06:30; first 200 IPIP-4 test people)
- 4.6: no .bib entries for Chernoff (1973) or Andrews (1972); glyphs are named without citation
- 4.6: person-bootstrap CIs of single CKA values lie above the point estimate in many cells (e11e-crossmodal.json); only contrast CIs are quoted
- [RESULTS PENDING: T5-2b-relabel] in 4.2, Table 4 and Table 6 (v3.19 §7)
- [PENDING] R5 and R5-icl on the IPIP-4 test block in 4.7 (and the R5 rows of Table 4, H14, H16, H17)
- [TODO] number of optimiser steps for T1 is not in the sources (Table 6 shows "—"); R3 = 92 (log 2026-12-04, task 4′)
- [TODO] reason why T5-27B-perm keeps C̃̄ = 0.0167 is not analysed in the sources (4.2)
- Figures carry Russian labels; they need English versions before submission.
- The outline's §4 plan ("2B adapter fails by level at 184 steps") rests on the invalid-LoRA run; corrected here (4.2).
- Outline thesis says model pairing lies "inside ridge's regularisation path"; on IPIP-4 the dry run reads H3 as refuted (T5-9B S1p > 0) — S4 reports this; thesis/abstract wording needs revisiting after IPIP-5.
- Outline §4a expected kernels to converge with size and T5-real to shift them more than T5-perm; E11 shows neither (reported as is).
- S1p, C̃̄ intervals, L and N* are taken from the dry run (0612). adapter-identity-t5-ipip4.md reports earlier v3.4-draft S1p values (e.g. 2B 0.0335) and same-people L; not used.
- Word count: ~3,100 words of prose excluding tables/captions (budget 2,300-2,800 + tables) before 4.6 was filled; 4.6 moved to Appendix B (old Table 7 → B1). The revision adds Table 7 (H17, all metrics) and the relabelling and S-stack paragraphs.
-->

## 4 Exploratory results on open IPIP-4

Every number in this section comes from the open IPIP-4 test block of 1,600 people; only the reference kernel in Section 4.5 uses IPIP-1. These people were used in pre-tests, in the v3.4 repairs and in choosing which adapter variants to score, so nothing here has confirmatory force. Where we read a number against a registered rule, the reading comes from a dry run of the confirmatory code (version with the v3.19 blocks) and is labelled "as if IPIP-4 were confirmatory". The dry run passed all 52 of its self-checks. Every Δ to P4 is given with the Δ to P4-CV, and "parity" always names its reference. Table 4 summarises the section.

**Table 4.** Questions, experiments and answers on open IPIP-4 (exploratory).

| Question | Experiment | Answer on IPIP-4 |
|---|---|---|
| Which cohort rival is strongest on the shared input? | Ladder P0–P8, PS, five rotated targets (4.1) | P4; the tuned P4-CV gains a further 0.004; MICE loses 0.030 to P4; level L ≈ 0 for every cohort rival |
| Do item-text methods compete? | T0, H9-a, H9-b (4.1) | No; they lose 0.07–0.30, mostly through level |
| Do response-style types beat ridge? | V-M1 mixtures, H13 (4.1) | No; CV selects K = 1, and the best K ≥ 2 mixture ties P4-CV |
| Does a fine-tuned reader beat ridge, and does size help? | T5, 2B→27B, real / perm / rep, five variants (4.2) | No reader beats P4. The best reach parity with P4, not with P4-CV (27B +0.0098 [−0.0017, +0.0210]; platform 9B +0.0131 [+0.0043, +0.0219]). Pairing disappears when histories and targets are decoupled |
| Does the reader take pairing from the item texts? | Item-text relabelling, T5-2B-relabel (4.2; v3.19 §7) | [RESULTS PENDING: T5-2b-relabel] |
| How many people is a reader worth? | N\*₀, N\*_trained, H14 (4.3) | Text methods N\*₀ ≈ 10. Fine-tuned readers N\*_trained ≈ 1,000–2,000 on the grid, bounded by their own cohort, and about half that against a wider envelope. The rise with size rests on the 27B point |
| Is the loss level or structure? | Level share and C̃̄ ratio, H15 (4.3) | Structure for pooled Qwen readers; level for text methods and gpt-oss-20B |
| Does a language-model prior help a small cohort? | X-cal_N against the cohort envelope, H16 (4.3) | Not for the personal LoRA; hosted models pending |
| Does a model's item kernel approach the human kernel? | E11 with a scoring-key baseline (4.5) | The published key alone matches about 107 people (kNN5). Hidden states and embedders fall below the key. Judgments of all four hosted models lie above the key (ΔCKA +0.096 to +0.115) |
| What does scale buy, structure or level? | H17, descriptive (4.5) | Four points per series; the sign of the kernel trend depends on the metric; no reading is possible |
| Do pictures or a shared rotation carry the same structure? | E11e (H18, v3.18 renders), E11f, V-M2-lite (Appendix B) | Within Qwen3.5-9B, text and picture representations agree with each other and with the visible history. Against the unseen C answers they reach 0.33–0.81 of a low ceiling. No hidden-state reader reaches the raw-answer reader at n = 200. For Qwen3.5-397B, picture predictions are worse than text; Gemma's picture score mostly reflects replaced answers |
| Do hosted models beat ridge by prompt or in context? | R5, R5-icl (4.7) | Pending |

### 4.1 What a 2,000-person ridge already captures

On the Conscientiousness target, P4 has MSE 1.3155, against 1.4016 for the item mean P1 and 1.6719 for the midpoint P0 (Table 5). No other rival on the ladder is more accurate. The nearest is soft-impute P6, Δ = +0.0125 [+0.0047, +0.0201], then the factor model P3 (+0.0200) and kNN P5 (+0.0223). Choosing the penalty by cross-validation (P4-CV, α = 300) gains −0.0040 [−0.0061, −0.0018], less than the gap to any other rival. When the target rotates through the other four domains, P4-CV gains between −0.0024 and +0.0003, and the order is nearly the same on every target: P4 < {P3, P6} < {P5, P7} < {T0, PS, P2, P1} ≪ {H9-a, H9-b, P0}. These are 5 × 13 uncorrected comparisons, so we read only the order. Multiple imputation by chained equations (P8, added descriptively in v3.19) is no closer: Δ = +0.0295 [+0.0164, +0.0427] to P4 and +0.0334 [+0.0221, +0.0449] to P4-CV, with C̃̄ = 0.0596.

For every cohort rival the level term is zero (|L| ≤ 0.0001). A learner fitted on the cohort inherits its item means, so all of its gain over P1 lies in the deviations (D = −0.0861 for P4). Pairing separates the rivals further: C̃̄(P4) = 0.0936 [0.0756, 0.1118], the factor model reaches 0.0981, and the more flexible P5 and P7 retain less (0.0601, 0.0789). PS and P2 have C = 0 by construction, because a within-key permutation does not change their input.

Response style adds nothing beyond ridge. PS loses +0.0423, and adding its features to P4 changes MSE by −0.0002 [−0.0049, +0.0045]. Mixtures do no better (V-M1, H13). Cross-validated MSE rises with every added component, in both variants and both histories, so K = 1 is selected. A one-component Gaussian mixture is a ridge with α = n/12 on raw answers, which shrinks more than P4. V-M1 therefore beats P4 (−0.0017 [−0.0026, −0.0009]) but loses to P4-CV (+0.0022 [+0.0009, +0.0035]). The best mixture with K ≥ 2 (tied covariance, K = 3) ties with P4-CV: +0.0004 [−0.0010, +0.0017]. Its apparent gain over P4 is regularisation. As if IPIP-4 were confirmatory, H13 reads "failure (K = 1)", as we had forecast.

The text methods lose by level. Without a cohort, the text-similarity rule H9-a loses +0.2713 and our reimplementation of Abdurahman et al. (H9-b) +0.3025, mostly through level: L = 0.164 and 0.175, against D = +0.021 and +0.042. T0 borrows the cohort's moments, so its level is zero, but its deviations recover little (D = −0.0129) and its pairing is slightly negative (C̃̄ = −0.0022): signed text similarity does not tell apart items within one domain and key. Only H9-b keeps a small positive pairing, 0.0187 [0.0131, 0.0244].

H9-b passes a positive control. In the source's regime (all 50 items, 10-fold cross-validation over items, nearest neighbours with K = 5 on SBERT) it gives a mean within-person correlation of 0.376 on IPIP-4 training people, against 0.37 reported for IPIP [@abdurahman2024deep]. The normative profile of item means reaches 0.477 on the same metric. On our task, in that metric, H9-b reaches 0.223, against 0.408 for P1 and 0.442 for P4. Much of the method's apparent accuracy needs no information about the person.

**Table 5.** Cohort ladder and cohort-free text methods (target C, mean of two histories, 1,600 test people). Δ is MSE(X) − MSE(P4) or MSE(X) − MSE(P4-CV), with a 95% paired bootstrap interval over people; Δ > 0 means worse than the reference. C̃̄ is averaged over 50 pairings, with a 95% influence interval.

| X | MSE | Δ to P4 [95% CI] | Δ to P4-CV [95% CI] | L / D | C̃̄ [95% CI] |
|---|---|---|---|---|---|
| P0 midpoint | 1.6719 | +0.3564 [+0.3273, +0.3847] | +0.3604 [+0.3322, +0.3875] | +0.2703 / 0.0000 | 0 |
| P1 item mean | 1.4016 | +0.0861 [+0.0673, +0.1047] | +0.0900 [+0.0731, +0.1070] | 0.0000 / 0.0000 | 0 |
| PS response style | 1.3578 | +0.0423 [+0.0290, +0.0558] | +0.0462 [+0.0346, +0.0581] | +0.0001 / −0.0439 | 0 |
| P2 domain ridge | 1.3690 | +0.0534 [+0.0395, +0.0674] | +0.0574 [+0.0455, +0.0694] | 0.0000 / −0.0326 | 0 |
| P3 factor model | 1.3355 | +0.0200 [+0.0122, +0.0278] | +0.0239 [+0.0160, +0.0318] | 0.0000 / −0.0661 | 0.0981 [0.0775, 0.1192] |
| **P4 ridge, α = 30** | **1.3155** | **0** | **+0.0040 [+0.0018, +0.0061]** | **0.0000 / −0.0861** | **0.0936 [0.0756, 0.1118]** |
| P4-CV, α = 300 | 1.3116 | −0.0040 [−0.0061, −0.0018] | 0 | 0.0000 / −0.0900 | 0.0921 [0.0746, 0.1102] |
| P5 kNN | 1.3379 | +0.0223 [+0.0115, +0.0332] | +0.0263 [+0.0173, +0.0353] | 0.0000 / −0.0638 | 0.0601 [0.0465, 0.0741] |
| P6 soft-impute | 1.3281 | +0.0125 [+0.0047, +0.0201] | +0.0165 [+0.0100, +0.0228] | 0.0000 / −0.0736 | 0.0826 [0.0640, 0.1022] |
| P7 boosted trees | 1.3543 | +0.0387 [+0.0290, +0.0484] | +0.0427 [+0.0337, +0.0517] | 0.0000 / −0.0473 | 0.0789 [0.0624, 0.0957] |
| P8 MICE (v3.19, descriptive) | 1.3450 | +0.0295 [+0.0164, +0.0427] | +0.0334 [+0.0221, +0.0449] | 0.0000 / −0.0566 | 0.0596 [0.0490, 0.0706] |
| V-M1 (K = 1) | 1.3138 | −0.0017 [−0.0026, −0.0009] | +0.0022 [+0.0009, +0.0035] | 0.0000 / −0.0878 | 0.0916 [0.0741, 0.1093] |
| PS + P4 | 1.3153 | −0.0002 [−0.0049, +0.0045] | +0.0037 [−0.0014, +0.0089] | +0.0001 / −0.0864 | 0.0861 [0.0696, 0.1029] |
| T0 text → ridge | 1.3887 | +0.0732 [+0.0572, +0.0893] | +0.0771 [+0.0629, +0.0915] | 0.0000 / −0.0129 | −0.0022 [−0.0042, −0.0001] |
| H9-a text rule | 1.5869 | +0.2713 [+0.2484, +0.2936] | +0.2753 [+0.2535, +0.2965] | +0.1640 / +0.0213 | −0.0020 [−0.0034, −0.0005] |
| H9-b Abdurahman | 1.6180 | +0.3025 [+0.2807, +0.3247] | +0.3064 [+0.2854, +0.3278] | +0.1747 / +0.0417 | 0.0187 [0.0131, 0.0244] |
| H9-b, K = 5 (source setting) | 1.9189 | +0.6033 [+0.5735, +0.6335] | +0.6073 [+0.5781, +0.6370] | +0.2378 / +0.2795 | 0.0046 [−0.0010, 0.0104] |

### 4.2 Fine-tuned readers (T5)

A scoring error comes first. The Qwen3.5/3.6 adapters were trained on the platform's multimodal wrapper, but our merge step loaded each base as a text-only model. The keys did not match, the LoRA update stayed at zero, and the first round of "adapter" predictions came from the base models. The error surfaced when T5-2B real and permuted predictions agreed bit for bit. All T5 numbers from that round are void, including an earlier reading that T5-2B failed by level (Δ = +0.283, L = 0.204), which had partly motivated amendment v3.5.1. The merge now selects the model class from the adapter keys and asserts a non-zero update. Gemma-3-4B had the opposite mismatch and was fixed by a deterministic renaming of keys. R3 was valid from the start.

**Size.** With the fixed recipe (rank 16, two epochs, learning rate 10⁻⁴, 184 steps), none of the readers beats P4 (Table 6, Figure 1). Δ is +0.0235 [+0.0136, +0.0335] for 2B, +0.0256 [+0.0148, +0.0366] for 4B and +0.0215 [+0.0119, +0.0311] for 9B. On the ladder, the 27B reader, scored on the first 800 people against P4 on the same people, comes closest: +0.0057 [−0.0076, +0.0188] to P4, but +0.0098 [−0.0017, +0.0210] to P4-CV. Against P4-CV the 2B, 4B and 9B readers lose +0.0274, +0.0296 and +0.0254, each with an interval above zero. Level is near zero throughout (−0.0006 to +0.0019); the readers' item means correlate 0.995–1.000 with those of P1. They lose in deviations. Pairing goes from C̃̄ = 0.0553 (2B) and 0.0460 (4B) to 0.0638 (9B) and 0.0800 (27B), against 0.0936 for P4 (0.0919 on the first 800).

**Real against permuted histories.** The permuted twins see the same targets, with training histories shuffled within domain and key. They lose more (Δ = +0.0525, +0.0533, +0.0489, +0.0397 from 2B to 27B), and their pairing collapses (C̃̄ = 0.0034, −0.0001, 0.0012, 0.0167). Real minus permuted C̃̄ is 0.0519, 0.0461, 0.0626 and 0.0633 from 2B to 27B. For the 9B reader, the registered H11c code gives 0.0626 [0.0498, 0.0756]; for the other sizes, intervals from the decomposition bootstrap (`adapter-identity-t5-ipip4.md`) also exclude zero. The permuted readers still improve on P1 (MSE 1.3644–1.3688 against 1.4016), because the permutation keeps response style and domain level. The pairing disappears when histories and targets are decoupled. This shows that the readers need the cohort's link between histories and targets. It does not show that the model's prior knowledge of the item texts plays no part: a reader could need the cohort to unlock that prior, and the twin would look the same. Why the 27B permuted reader keeps some pairing is not yet analysed [TODO].

**Item-text relabelling control (v3.19 §7).** To separate the cohort from the item texts, amendment v3.19 added one more 2B reader. The 50 item texts are permuted once by a fixed derangement (`numpy.random.default_rng(9393)`, no item keeps its own text). Item j is always shown with the text of item π(j), in training and in scoring alike. Answers, order, template and recipe are those of T5-2B-real. The cohort statistics are thus intact, but the texts no longer match the items. The comparison is T5-2B-real (and T5-2B-perm) on the same people. The reading rule was written before training. Let R = C̃̄(relabel)/C̃̄(real), with a person bootstrap. If R ≥ 0.7 and its lower bound is ≥ 0.5, pairing comes mainly from the cohort data. If the upper bound of R is ≤ 0.5, a substantial part of the pairing relies on the meaning of the item texts. Otherwise the two are not distinguished. Our forecast was R ≈ 0.8–1.0. [RESULTS PENDING: T5-2b-relabel — R, C̃̄, Δ to P4 and P4-CV on training 0–399 and the first 400 IPIP-4 test people; IPIP-5 first 400 if scored before the cutoff, otherwise "not tested (deadline)".]

**Replicates.** A second 9B run differs by −0.0063 [−0.0102, −0.0025] in MSE and 0.0025 [0.0000, 0.0049] in C̃̄, as large as the differences between 2B, 4B and 9B.

**Recipe and family variants** were scored on the first 400 test people (P4: MSE 1.3298), with actual recipes read from the trainer logs before any prediction.

- *Platform-chosen recipe, 9B* (three epochs, rank 32, 276 steps). On 400 people it reached parity with P4: Δ = −0.0028 [−0.0230, +0.0165] (to P4-CV +0.0013 [−0.0190, +0.0203]), C̃̄ = 0.0952. After seeing this we scored all 1,600 (v3.17, disclosed), where it loses narrowly to P4, +0.0092 [+0.0002, +0.0180], and clearly to P4-CV, +0.0131 [+0.0043, +0.0219]; C̃̄ = 0.0872. The first 400 favoured it. It is the most accurate pooled reader and still does not pass P4.
- *Stronger recipe, 9B* (four epochs, learning rate 2 × 10⁻⁴, rank 64, 368 steps). Δ = +0.0732 [+0.0405, +0.1051]. Its MSE on its own training people is 1.1622, against 1.3540 for cross-fitted P4: it overfits. Its pairing is high (C̃̄ = 0.0960), but its predictions spread too widely (k = 0.706).
- *Small batch, 9B and 4B.* The platform ignored the requested batch size of 8 and ran 184 steps again, so these are replicates, not tests of more steps: +0.0129 [−0.0074, +0.0333] and +0.0258 [+0.0028, +0.0485].
- *Gemma-3-4B* (188 steps). Δ = +0.0521 [+0.0261, +0.0779], L = 0.0166, C̃̄ = 0.0440: a second family repeats the Qwen-4B pattern with slightly more level error.
- *gpt-oss-20B* (216 steps). Δ = +0.1428 [+0.1041, +0.1807], L = 0.0911. Its item means have SD 0.217 (P1: 0.489) and correlate 0.886 with P1's. We keep this as a negative result of the reading format on a mixture-of-experts chat model.

**What the extra pairing is worth.** For the real readers, S1p lies a little outside ridge's regularisation path: +0.0254 [+0.0091, +0.0418] for 2B, +0.0206 [+0.0027, +0.0386] for 9B, +0.0358 [+0.0109, +0.0608] for 27B. The permuted readers sit at zero. Boosted trees on the same cohort are also outside the path (+0.0152 [+0.0012, +0.0293]). This points to non-linear structure in the cohort, not to knowledge from outside it (Section 3.5). Under the registered stack, it does not buy accuracy: stacking the 9B reader onto P4 changes MSE by −0.0001 [−0.0051, +0.0049] (to P4-CV +0.0038 [+0.0001, +0.0075]). The registered stack fits β_j on training people 0–399, on whom the reader was trained. The S-stack of v3.19 refits β_j on the 1,600 test people instead. Its mean β falls from 0.507 to 0.309, and the stack then gains −0.0066 [−0.0097, −0.0035] over P4 and −0.0026 [−0.0052, −0.0003] over P4-CV (Holm p = 0.157; "insufficient precision", like the registered reading). **These S-stack numbers are in-sample**: β was fitted and evaluated on the same people, so they overstate the gain. The direction of the gap agrees with the concern behind v3.19: β fitted on the reader's own training people is too large and over-weights the reader. Only IPIP-5, where the S-stack β is applied unchanged, can show which reading holds.

![Figure 1](../figures/t5-size-ladder-ipip4.png)

**Figure 1.** T5 size ladder on open IPIP-4. Left: MSE (95% person bootstrap) of real, permuted and replicate readers, with P4, P4-CV and P1. Right: C̃̄ (95% CI). Open markers: first 800 test people.

**Table 6.** Language-model approaches on open IPIP-4 (exploratory). n is the number of test people. P4 and P4-CV are recomputed on the same people; Δ > 0 means worse than the reference. L is the level term (literal R7 variant). C̃̄ intervals are influence intervals, as in Table 5. Every N\* here is N\*_trained: each reader was trained on the 2,000-person cohort, so N\* is bounded by that cohort and the grid ends at 2,000. The N\* cell gives the grid median over cohort subsamples (grid 1, 2, 5, …, 1,000, 2,000) with its person-bootstrap 95% interval / the log-linear interpolation between grid points / the interpolation against the wider envelope of P1, P2, P3, P4 and P4-CV (v3.19 §2; descriptive).

| X | n | Steps | Δ to P4 [95% CI] | Δ to P4-CV [95% CI] | L | C̃̄ [95% CI] | C̃̄ / C̃̄(P4) | N\*_trained: grid [95% CI] / interp. / wide env. |
|---|---|---|---|---|---|---|---|---|
| T1 personal LoRA | 1,600 | — [TODO] | +0.5673 [+0.5320, +0.6032] | +0.5713 [+0.5362, +0.6071] | +0.1205 | 0.0141 [0.0058, 0.0225] | 0.15 | 5 [5, 5] / 3 / 3 |
| R3, Qwen3-4B-Base | 1,600 | 92 | +0.0571 [+0.0429, +0.0710] | +0.0610 [+0.0487, +0.0735] | +0.0034 | 0.0222 [0.0166, 0.0280] | 0.24 | 500 [500, 500] / 342 / 122 |
| T5-2B real | 1,600 | 184 | +0.0235 [+0.0136, +0.0335] | +0.0274 [+0.0189, +0.0360] | −0.0006 | 0.0553 [0.0441, 0.0671] | 0.59 | 1,000 [1,000, 1,000] / 743 / 366 |
| T5-2B perm | 1,600 | 184 | +0.0525 [+0.0380, +0.0671] | +0.0565 [+0.0437, +0.0693] | +0.0040 | 0.0034 [0.0003, 0.0066] | — | — |
| T5-4B real | 1,600 | 184 | +0.0256 [+0.0148, +0.0366] | +0.0296 [+0.0202, +0.0389] | −0.0001 | 0.0460 [0.0366, 0.0556] | 0.49 | 1,000 [500, 1,000] / 697 / 338 |
| T5-4B perm | 1,600 | 184 | +0.0533 [+0.0390, +0.0677] | +0.0572 [+0.0446, +0.0699] | +0.0023 | −0.0001 [−0.0041, 0.0040] | — | — |
| T5-9B real | 1,600 | 184 | +0.0215 [+0.0119, +0.0311] | +0.0254 [+0.0172, +0.0335] | +0.0019 | 0.0638 [0.0506, 0.0770] | 0.68 | 1,000 [1,000, 2,000] / 790 / 394 |
| T5-9B perm | 1,600 | 184 | +0.0489 [+0.0341, +0.0637] | +0.0529 [+0.0399, +0.0659] | +0.0009 | 0.0012 [−0.0032, 0.0055] | — | — |
| T5-9B rep | 1,600 | 184 | +0.0278 [+0.0181, +0.0375] | +0.0317 [+0.0231, +0.0402] | +0.0044 | 0.0613 [0.0480, 0.0746] | — | — |
| T5-27B real | 800 | 184 | +0.0057 [−0.0076, +0.0188] | +0.0098 [−0.0017, +0.0210] | +0.0010 | 0.0800 [0.0578, 0.1032] | 0.87 | 2,000 [1,000, >2,000] / 1,491 / 878 |
| T5-27B perm | 800 | 184 | +0.0397 [+0.0199, +0.0595] | +0.0438 [+0.0265, +0.0613] | −0.0007 | 0.0167 [0.0097, 0.0239] | — | — |
| T5-2B relabel (v3.19 §7) | [PENDING] | — [PENDING] | [RESULTS PENDING: T5-2b-relabel] | [PENDING] | [PENDING] | [PENDING] | [PENDING] | — |
| Platform recipe 9B | 1,600 | 276 | +0.0092 [+0.0002, +0.0180] | +0.0131 [+0.0043, +0.0219] | −0.0015 | 0.0872 [0.0684, 0.1061] | 0.93 | 2,000 [1,000, 2,000] / 1,251 / 709 |
| Platform recipe 9B | 400 | 276 | −0.0028 [−0.0230, +0.0165] | +0.0013 [−0.0190, +0.0203] | −0.0043 | 0.0952 [0.0557, 0.1365] | 0.98 | >2,000 [1,000, >2,000] / >2,000 / 1,779 |
| Stronger recipe 9B | 400 | 368 | +0.0732 [+0.0405, +0.1051] | +0.0774 [+0.0428, +0.1110] | +0.0037 | 0.0960 [0.0531, 0.1412] | 0.99 | 500 [50, 500] / 252 / 81 |
| Small batch 9B | 400 | 184 | +0.0129 [−0.0074, +0.0333] | +0.0170 [−0.0022, +0.0356] | +0.0022 | 0.0720 [0.0447, 0.1000] | 0.74 | 2,000 [1,000, >2,000] / 1,044 / 602 |
| Small batch 4B | 400 | 184 | +0.0258 [+0.0028, +0.0485] | +0.0299 [+0.0088, +0.0502] | −0.0014 | 0.0490 [0.0271, 0.0716] | 0.51 | 1,000 [500, 2,000] / 701 / 349 |
| Gemma-3-4B | 400 | 188 | +0.0521 [+0.0261, +0.0779] | +0.0562 [+0.0329, +0.0791] | +0.0166 | 0.0440 [0.0265, 0.0619] | 0.46 | 500 [500, 1,000] / 377 / 145 |
| gpt-oss-20B | 400 | 216 | +0.1428 [+0.1041, +0.1807] | +0.1469 [+0.1112, +0.1820] | +0.0911 | 0.0260 [0.0116, 0.0408] | 0.27 | 20 [20, 50] / 19 / 19 |

### 4.3 Exchange rate, level against structure, and the hybrid (dry run)

**Exchange rate (H14).** The cohort pays off slowly. The median error of the better of P1 and P4, trained on N random IPIP-4 respondents, is 1.4534 at N = 20, 1.4244 at N = 50 and 1.4014 at N = 200, still the error of the item mean trained on all 2,000 (1.4016). Ridge pulls ahead only with several hundred people.

Two kinds of exchange rate must be kept apart (v3.19 §2). Approaches that use no cohort answers have an N\*₀, the worth of their prior. Both text methods without a cohort are worth N\*₀ = 10 on the grid (interpolated 7 for H9-a and 6 for H9-b). Readers fine-tuned on the 2,000-person cohort have an N\*_trained. It is bounded above by that cohort, so it measures how efficiently a reader uses the cohort, not what it knows without it. On this curve the personal LoRA is worth N\*_trained = 5 and gpt-oss-20B 20 [20, 50]. R3, Gemma-3-4B and the stronger 9B recipe are worth 500 on the grid. The main T5 ladder is worth 1,000 at 2B, 4B and 9B and 2,000 [1,000, >2,000] at 27B; the platform-chosen 9B is also worth 2,000 (Table 6).

These grid values are coarse, and they depend on the rival. Between 200 and 2,000 the grid has only two points, 500 and 1,000, so a small MSE difference moves N\* by a whole grid step. Interpolated between grid points, the T5 ladder is worth 743, 697, 790 and 1,491 people. Against the wider envelope (the best of P1, P2, P3, P4 and P4-CV at each N), these values roughly halve: 366, 338, 394 and 878. N\* is therefore relative to the cohort learners we chose, not a fixed property of a model. The text methods do not move under the wider envelope (N\*₀ ≈ 6–7).

Across the T5 ladder, Spearman's ρ between log parameters and N\* is 0.77 [0.63, 0.89] on the grid and 0.80 interpolated. The trend rests on the 27B point. Without 27B, the grid values tie and ρ is undefined; interpolated, ρ falls to 0.5. Dropping 9B instead gives the same 0.5. The 27B point comes from 800 people, and its Δ interval includes zero. The interval for ρ is a person bootstrap with the four models held fixed; it measures the precision of the points, not the sampling of models. Our forecast in v3.10 (N\* ≤ 50 for every X) does not hold for the pooled readers. The hypothesis itself (H4) concerns only the hosted models' N\*₀.

These rates must be read with the permutation control of Section 4.2. A reader fine-tuned on the 2,000-person cohort is worth between about 340 and 1,500 of those same people, depending on size, envelope and interpolation, and its pairing disappears when histories and targets are decoupled. A model that reads only the item texts is worth about ten.

**Level against structure (H15).** On the main T5 ladder, level explains almost none of the loss to P4: shares of −0.02, −0.00, 0.09 and 0.17 from 2B to 27B (the last a fraction of a small loss, 0.0057, and unstable). The ladder reproduces 0.59, 0.49, 0.68 and 0.87 of P4's pairing. Under heterogeneous loadings this means a share of the loading pattern that ridge exploits, and a lower ratio also reflects noise in the reader's predictions (Section 3.5). The pooled Qwen readers thus lose through structure. Level dominates for gpt-oss-20B (share 0.64) and for the text methods (Section 4.1). The personal LoRA loses on both counts (level share 0.21; pairing 0.15 of P4).

**Hybrid (H16).** H16 asks whether a language-model prior recalibrated on N people beats the cohort envelope trained on the same N. Under v3.14 the candidates are the hosted models and the personal LoRA; without hosted-model test data, the personal LoRA is the only one. It is worse than the envelope at every N up to 50: ΔN = +0.508 [+0.394, +0.611] at N = 2, +0.112 [+0.089, +0.136] at N = 20, +0.029 [+0.013, +0.045] at N = 50, and indistinguishable at N = 100 (−0.003 [−0.015, +0.009]). As if IPIP-4 were confirmatory, H16 reads "refuted". The T5 rows are negative at every N (9B at N = 20: −0.046 [−0.064, −0.030]), but the rule excludes them: each reader was trained on the full cohort, calibration people included, so they are not small-cohort hybrids.

**Other dry-run readings and controls.** As if IPIP-4 were confirmatory: H1 is confirmed for T1 and R3 (neither beats P4 by 0.02). H1+ is confirmed for T1, which trails P4 by more than 0.10, and refuted for R3. H2a and H2b are confirmed. H3 is refuted by T5-9B (S1p = +0.0206 [+0.0027, +0.0386], Holm p = 0.037), with neither placebo gate firing (ridge α = 100: +0.0079 [−0.0155, +0.0313]; α = 1,000: −0.0045 [−0.0287, +0.0197]). H11a and H11c are confirmed: T5-9B is not more accurate than P4 by 0.02 (to P4-CV it loses +0.0254 [+0.0172, +0.0335]), and its pairing exceeds its permuted twin's (0.0626 [0.0498, 0.0756]). H11b has insufficient precision (−0.0001 [−0.0051, +0.0049]) and is the only reading that changes under the duplicate exclusions (to "confirmed"), so it is "not robust to duplicates". Its margin of −0.005 is about the half-width of its interval. The S-stack sensitivity also reads "insufficient precision" on IPIP-4, where it is in-sample (Section 4.2). The negative-control target passes for every X under the v3.4 criterion; under the original single-seed criterion several X fail, P4 among them, as calibration predicted (Section 3.6). The leakage control passes for every mandatory cohort learner, and every adapter passes the technical gate with 100% valid predictions.

### 4.4 Personal LoRA (T1) and the pooled 4B base (R3)

The personal LoRA is the least accurate language-model approach: MSE 1.8829, Δ = +0.5673 [+0.5320, +0.6032] to P4 and +0.5713 [+0.5362, +0.6071] to P4-CV, worse than the item mean. Level accounts for L = 0.1205; the larger part is D = +0.3607, so its personal deviations add error. Its predictions are exaggerated (k = 0.483). Yet its pairing is positive, C̃̄ = 0.0141 [0.0058, 0.0225], with S1p's interval including zero (+0.0071 [−0.0069, +0.0210]). This repeats an earlier pre-registered study on IPIP-50, where the personal adapter's centred assignment gain was positive (+0.0407 [+0.0214, +0.0599]) while its MSE of 1.937 stood far above ridge's 1.321. A personal adapter learns something about which answer belongs to which item and pays for it with badly scaled predictions.

R3, the pooled reader on Qwen3-4B-Base (92 optimiser steps), loses +0.0571 [+0.0429, +0.0710] to P4 and +0.0610 [+0.0487, +0.0735] to P4-CV, with little level error (L = 0.0034; item means correlate 0.989 with P1's). It keeps a quarter of P4's pairing (C̃̄ = 0.0222 [0.0166, 0.0280]) and is worth N\*_trained = 500 on the grid (342 interpolated; 122 against the wider envelope). On the same recipe, the newer Qwen3.5-4B base (T5-4B) loses less than half as much and doubles the pairing (Table 6).

### 4.5 The item kernel (E11) and what scale buys (H17, descriptive)

**Design.** Following the Platonic Representation Hypothesis [@huh2024platonic], we compare kernels over the 50 items. The human reference K_ref is the item correlation matrix of the 1,600 IPIP-1 test people. A model's kernel is the cosine similarity of its representations of the item texts; for language models, the mean hidden state over the item's tokens in the last and middle layers. Similarity is measured by mutual nearest neighbours (k = 5; null q95 = 0.140), RSA and CKA. The kernel of 2,000 IPIP-4 people sets the ceiling, 0.896. N_eq is the smallest number of IPIP-4 people whose kernel matches the model's similarity (Figure 2).

**Prior work.** Item correlations have been recovered from item text before. Hommel and Arslan fine-tune a sentence encoder on empirical item correlations and reach .59–.71 for item–item correlations and .84–.89 for scales, against .19–.33 for untuned SBERT [@hommel2025surveybot]; Wulff and Mata predict unsigned item correlations at r ≈ .64 [@wulff2025incommensurability]. What is new here is the scoring-key baseline and explicit judgments of large untuned hosted models, compared with the key and with hidden states. Their metric is the correlation between predicted and observed correlations over all pairs, ours is kernel alignment within one instrument with strong domain structure, so the numbers are not directly comparable.

**Hidden states are weak and flat with size.** Two sentence-embedding models reach 0.468 (nli-roberta-large) and 0.456 (Qwen3-Embedding-0.6B), worth about 20 people. Hidden states of base and adapted language models from 2B to 27B reach only 0.19–0.26 in the last layer and 0.26–0.38 in the middle layer, worth at most 5 to 20 people. Across the Qwen ladder, similarity does not grow with size (ρ = −0.80, n = 4). Fine-tuning does not move the kernel: at no size is the shift towards K_ref after real histories larger than after permuted ones (9B: −0.004 [−0.020, +0.016]). Over 14 approaches, similarity is related to behaviour only loosely: the rank correlation is 0.37 with Δ and −0.54 with C̃. The second is moderate and in the unexpected direction: kernels closer to the human one go with less behavioural pairing.

**The scoring key as a baseline (v3.19 §5).** The IPIP-50 markers come with a published key: each item belongs to one domain and is keyed + or −. A kernel built from the key alone uses no respondents. It is +1 for two items of the same domain and key sign, −1 for the same domain and opposite signs, and 0 across domains. Against K_ref this key kernel reaches mutual-kNN 0.724 [0.700, 0.740], RSA 0.661 and CKA 0.813. That is worth about 107 people by mutual-kNN and about 38–39 by RSA and CKA (interpolated N_eq; grid values 200, 50 and 50). Every hidden-state and embedding kernel falls below the key on all three metrics. One likely reason is noted by Hommel and Arslan: untuned sentence encoders produce few negative cosines [@hommel2025surveybot], whereas K_ref and the key kernel are signed. For example, the best embedding model, nli-roberta-large, trails the key by −0.256 [−0.292, −0.232] on mutual-kNN and −0.142 [−0.156, −0.125] on CKA.

**Explicit judgments lie above the key.** Asked to estimate the correlation of each of the 1,225 item pairs, all four hosted models produce kernels close to the human one and to each other: by mutual-kNN (k = 5) 0.784 [0.748, 0.796] for Qwen3.5-397B, 0.788 [0.744, 0.792] for DeepSeek-V4-Flash, 0.784 [0.752, 0.796] for Gemma-4-31B and 0.788 [0.748, 0.804] for GLM-5.2; by RSA 0.803–0.855 and by CKA 0.909–0.928. Their interpolated N_eq lies between about 94 and 187 people, depending on model and metric (Qwen3.5-397B: 180, 141 and 129); on the grid, almost every value is 200. Much of this is the scoring key. All four models, however, exceed the key, with intervals above zero: by +0.096 to +0.115 in CKA, +0.142 to +0.194 in RSA and +0.060 to +0.064 in mutual-kNN. Holding the key fixed, the partial RSA between each judged kernel and K_ref is 0.65–0.74. Under the reading rule of v3.19 §5 this is knowledge beyond the key. A large model's explicit statements thus carry the published structure of the items and somewhat more; hidden states of the open models carry less than the key. Across the four hosted sizes (31B to 753B parameters) the judged kernel does not grow on mutual-kNN (ρ = 0.45 [−0.80, 0.95], n = 4), although CKA gives ρ = 0.80 (Table 7). Our forecast that the best N_eq is at most 50 does not hold. The archive and its key are public, so we cannot tell how much of this picture was learned from the data themselves (Section 3.1).

![Figure 2](../figures/e11-alignment.png)

**Figure 2.** Item kernels against K_ref (signed family); columns: mutual-kNN (k = 5), RSA (Spearman), linear CKA. Top: similarity of K_N built from N IPIP-4 people (median and 95% band over 200 subsamples; N = 2,000 is the ceiling), with horizontal lines for the scoring-key kernel K_key (dashed), the best base-model hidden state (Qwen3.5-9B base, middle layer, chosen on mutual-kNN and drawn at the same kernel in all three columns), the two sentence-embedding models, and the judged kernels of the four hosted models (Qwen3.5-397B, DeepSeek-V4-Flash, Gemma-4-31B, GLM-5.2; on mutual-kNN their lines nearly coincide at 0.784–0.788). Bottom: last-layer hidden-state similarity of the Qwen3.5/3.6 ladder (2B, 4B, 9B, 27B) for the base models and for the same bases with T5-real and T5-perm adapters (adapters drawn at their base's size, slightly offset), with the K_key line for reference.

**Structure against level (H17, descriptive).** Amendment v3.12 asked whether scale improves the structure of predictions, their level, or both. PRH would predict both; the counter-position, in the form of Balestriero and LeCun [@balestriero2026jepaprh; @lecun2022path], that structure may improve while level will not. The registered rule calls a slope significant at 5%. With four points per series a permutation p cannot fall below 0.083, so the rule cannot be met, and the person bootstrap measures the precision of each point, not the sampling of models. We therefore report H17 only as a description, across all metrics (Table 7), and draw no reading from it.

**Table 7.** Spearman ρ between log parameters and each measure (open IPIP-4 behaviour; IPIP-1 K_ref). Person-bootstrap 95% intervals hold the models fixed; the item bootstrap resamples the 50 items. Kernel measures for the T5 ladder use the base models; C̃̄ and L use the T5-real adapters. Hosted sizes are total parameters of mixture-of-experts models. Last layer, signed family unless stated.

| Series (points) | Measure | ρ | Person bootstrap | Item bootstrap | Permutation p |
|---|---|---|---|---|---|
| T5 ladder (4) | C̃̄ / C̃̄(P4) | 0.80 | [0.00, 0.80] | — | 0.333 |
| T5 ladder (4) | L | 0.80 | [−0.40, 1.00] | — | 0.333 |
| T5 ladder (4) | Kernel, mutual-kNN k = 5 | −0.80 | [−0.80, −0.40] | [−1.00, 0.80] | 0.333 |
| T5 ladder (4) | Kernel, mutual-kNN k = 3 | −0.80 | [−0.95, −0.40] | [−1.00, 0.80] | 0.333 |
| T5 ladder (4) | Kernel, mutual-kNN k = 10 | −0.40 | [−0.80, 0.00] | [−1.00, 0.80] | 0.750 |
| T5 ladder (4) | Kernel, RSA | 0.80 | [0.80, 1.00] | [−0.80, 1.00] | 0.333 |
| T5 ladder (4) | Kernel, CKA | −0.80 | [−0.80, −0.80] | [−1.00, −0.20] | 0.333 |
| T5 ladder (4) | Kernel, middle layer, mutual-kNN k = 5 | −0.40 | [−0.95, −0.20] | [−1.00, 0.80] | 0.750 |
| Hosted, judged (4; 31B–753B) | Kernel, mutual-kNN k = 5 | 0.45 | [−0.80, 0.95] | [−1.00, 1.00] | 0.667 |
| Hosted, judged (4) | Kernel, RSA | −0.20 | [−0.20, −0.20] | [−0.40, 0.40] | 0.917 |
| Hosted, judged (4) | Kernel, CKA | 0.80 | [0.40, 0.80] | [0.20, 1.00] | 0.333 |
| T5 + hosted, pooled (8) | Kernel, mutual-kNN k = 5 | 0.72 | [0.59, 0.81] | [0.56, 0.91] | 0.051 |

The table shows three things. First, the behavioural pairing of the fine-tuned readers rises in point estimate (C̃̄/C̃̄(P4): 0.591, 0.492, 0.681, 0.871), and level stays near zero. Second, the sign of the kernel trend on the T5 ladder depends on the metric: mutual-kNN and CKA fall with size, RSA rises. Third, the pooled eight-point series rises, but it mixes families, base models with prompted judgments, and hidden states with explicit statements; its rise reflects the gap between the two kinds of kernel rather than scale. The behavioural and kernel measures also come from different models (adapters and bases). Hosted-model behaviour exists only on IPIP-5. A version that could discriminate the positions would need many more sizes within one family and effect sizes rather than rank correlations.

![Figure 3](../figures/h17-structure-vs-level.png)

**Figure 3.** Structure and level against model size (descriptive; no outcome is read from it). Left: structure as a share of the human reference against total parameters (log scale). Filled circles: behavioural pairing of the T5-real readers on open IPIP-4, C̃̄/C̃̄(P4) on the same people (2B–27B). Open markers: kernel similarity to K_ref (mutual-kNN, k = 5, signed) as a share of the ceiling 0.896 — last-layer hidden-state kernels of the T5 base models (open circles, dashed line) and judged kernels of the four hosted models (Gemma-4-31B, DeepSeek-V4-Flash, Qwen3.5-397B, GLM-5.2; 31B–753B, total parameters of mixture-of-experts models), one marker shape and colour per family. No intervals are shown on the left. Right: level error L of the T5-real readers with 95% person-bootstrap intervals (×10⁻³; 27B on 800 people, the others on 1,600).

### 4.6 Images and Plato's key (Appendix B)

The picture and cross-modal experiments (E11e/H18, the v3.18 renders, E11f "Plato's key" and V-M2-lite) are reported in full in Appendix B. In short, within Qwen3.5-9B, representations of the same history in text and in pictures agree with each other and with the visible answers; in Gemma-3-4B they do not. This is agreement within one model, not convergence of independently trained models. Against the unseen target answers, their kernels reach 0.33–0.81 of a low ceiling: the history answers themselves reach only CKA 0.039 and 0.064. No linear reader on hidden states beats item means by much. A reference reader on the 20 raw answers, fitted on the same 200 people, gains 0.053 [0.027, 0.080] over item means, and the best hidden-state reader reaches 0.26 of that gain. Part of the null is therefore expected at n = 200. For Qwen3.5-397B, predictions from a picture are worse than from the same history as text, and all fall far behind the cohort ridge; Gemma-4-31B's picture score mostly reflects replaced invalid answers. None of this changes the main account, so it is kept out of the main line.

### 4.7 Hosted models by prompt (R5) and in context (R5-icl)

So far the hosted models have been checked only on training answers. On 400 training people, all four primary models returned 100% valid distributions, with signal SDs, net of repeat-call noise, of 0.264 (qwen3.5-397b), 0.107 (deepseek-v4-flash), 0.177 (glm-5.2) and 0.237 (gemma-4-31b-it), all above the 0.05 threshold. With 50 cohort rows in the prompt (R5-icl, 100 training people), between-person SDs were 0.376, 0.280, 0.377 and 0.245; repeat-call noise was not estimated. Test-block collection is still running. At the dry run, complete blocks covered 200 people for all four models. The registered rule needs a common block of at least 800, so H4, H9, H10 and H12 were left untested on IPIP-4.

[PENDING: R5 and R5-icl on the IPIP-4 test block — Δ, L/D, C̃̄, S1p, N\*, H16 candidates]

### 4.8 From exploration to confirmation

On open IPIP-4, no language-model approach scored so far was reliably more accurate than a ridge fitted on the same 2,000 people. The best pooled readers reached parity with P4 but trailed P4-CV (27B +0.0098 [−0.0017, +0.0210]; platform-recipe 9B +0.0131 [+0.0043, +0.0219]). They lost through structure rather than level, and their pairing disappeared when histories and targets were decoupled. Whether the item texts contribute awaits the relabelling control [RESULTS PENDING: T5-2b-relabel]. The exchange rates and kernels above are exploratory, and the dry run's readings carry no confirmatory weight. Section 5 reports the sealed confirmation on IPIP-5, where the same frozen code is applied once to 1,600 people whose targets were not read while any of this section was produced.
