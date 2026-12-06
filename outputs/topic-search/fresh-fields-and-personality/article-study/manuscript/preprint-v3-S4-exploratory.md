<!--
S4 draft (preprint v3), written 2026-12-06. EXPLORATORY ONLY: open IPIP-4 (and IPIP-1 for E11 K_ref). No IPIP-5 target was opened for this draft.

Sources used (all paths relative to article-study/):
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
- Citation keys: manuscript/references-preprint-v3.bib only. Format [@key] as in S1-S2 (NB: S3 uses "[Author year]"; harmonise at assembly).

Open spots:
- V-M2-lite filled from v39-images.json (analysis created 2026-12-06 06:30; first 200 IPIP-4 test people)
- 4.6: no .bib entries for Chernoff (1973) or Andrews (1972); glyphs are named without citation
- 4.6: person-bootstrap CIs of single CKA values lie above the point estimate in many cells (e11e-crossmodal.json); only contrast CIs are quoted
- [PENDING] R5 and R5-icl on the IPIP-4 test block in 4.7 (and the R5 rows of Table 4, H14, H16, H17)
- [TODO] number of optimiser steps for T1 and R3 is not in the sources (Table 6 shows "—")
- [TODO] reason why T5-27B-perm keeps C̃̄ = 0.0167 is not analysed in the sources (4.2)
- Figures carry Russian labels; they need English versions before submission.
- The outline's §4 plan ("2B adapter fails by level at 184 steps") rests on the invalid-LoRA run; corrected here (4.2).
- Outline thesis says model pairing lies "inside ridge's regularisation path"; on IPIP-4 the dry run reads H3 as refuted (T5-9B S1p > 0) — S4 reports this; thesis/abstract wording needs revisiting after IPIP-5.
- Outline §4a expected kernels to converge with size and T5-real to shift them more than T5-perm; E11 shows neither (reported as is).
- S1p, C̃̄ intervals, L and N* are taken from the dry run (0612). adapter-identity-t5-ipip4.md reports earlier v3.4-draft S1p values (e.g. 2B 0.0335) and same-people L; not used.
- Word count: ~3,100 words of prose excluding tables/captions (budget 2,300-2,800 + tables) before 4.6 was filled; 4.6 adds ~950 words + Table 7.
-->

## 4 Exploratory results on open IPIP-4

Every number in this section comes from the open IPIP-4 test block of 1,600 people; only the reference kernel in Section 4.5 uses IPIP-1. These people were used in pre-tests, in the v3.4 repairs and in choosing which adapter variants to score, so nothing here has confirmatory force. Where we read a number against a registered rule, the reading comes from a dry run of the confirmatory code and is labelled "as if IPIP-4 were confirmatory". The dry run passed all 40 of its self-checks. Table 4 summarises the section.

**Table 4.** Questions, experiments and answers on open IPIP-4 (exploratory).

| Question | Experiment | Answer on IPIP-4 |
|---|---|---|
| Which cohort rival is strongest on the shared input? | Ladder P0–P7, PS, five rotated targets (4.1) | P4; P4-CV gains 0.004; level L ≈ 0 for every cohort rival |
| Do item-text methods compete? | T0, H9-a, H9-b (4.1) | No; they lose 0.07–0.30, mostly through level |
| Do response-style types beat ridge? | V-M1 mixtures, H13 (4.1) | No; CV selects K = 1, and the best K ≥ 2 mixture ties P4-CV |
| Does a fine-tuned reader beat ridge, and does size help? | T5, 2B→27B, real / perm / rep, five variants (4.2) | No reader beats P4; the best reach parity; pairing is learned from the cohort |
| How many people is a reader worth? | N\*, H14 (4.3) | 5 (personal LoRA) to about 1,000–2,000 (pooled readers) |
| Is the loss level or structure? | Level share and C̃̄ ratio, H15 (4.3) | Structure for pooled Qwen readers; level for text methods and gpt-oss-20B |
| Does a language-model prior help a small cohort? | X-cal_N against the cohort envelope, H16 (4.3) | Not for the personal LoRA; hosted models pending |
| Does a model's item kernel approach the human kernel? | E11 (4.5) | Hidden states: about 5–20 people, flat with size; judgments of four hosted models (31B–753B): about 100–190 people, flat with size |
| What does scale buy, structure or level? | H17 (4.5) | Behavioural pairing rises (not significant), the kernel does not, level is flat |
| Do images or a shared rotation carry the same structure? | E11e (H18, v3.18 renders), E11f, V-M2-lite (4.6) | Text and pictures converge on each other and on the visible history (text first for the 20-answer bars; six-number glyphs higher, at the level of the six numbers' own kernel), not on the unseen C answers; no reader beats item means on C, so Plato's-key shares are undefined; hosted models reading the bar chart or the face predict worse than from text, and all far worse than P4 (V-M2-lite) |
| Do hosted models beat ridge by prompt or in context? | R5, R5-icl (4.7) | Pending |

### 4.1 What a 2,000-person ridge already captures

On the Conscientiousness target, P4 has MSE 1.3155, against 1.4016 for the item mean P1 and 1.6719 for the midpoint P0 (Table 5). No other rival on the ladder is more accurate. The nearest is soft-impute P6, Δ = +0.0125 [+0.0047, +0.0201], then the factor model P3 (+0.0200) and kNN P5 (+0.0223). Choosing the penalty by cross-validation (P4-CV, α = 300) gains −0.0040 [−0.0061, −0.0018], less than the gap to any other rival. When the target rotates through the other four domains, P4-CV gains between −0.0024 and +0.0003, and the order is nearly the same on every target: P4 < {P3, P6} < {P5, P7} < {T0, PS, P2, P1} ≪ {H9-a, H9-b, P0}. These are 5 × 13 uncorrected comparisons, so we read only the order.

For every cohort rival the level term is zero (|L| ≤ 0.0001). A learner fitted on the cohort inherits its item means, so all of its gain over P1 lies in the deviations (D = −0.0861 for P4). Pairing separates the rivals further: C̃̄(P4) = 0.0936 [0.0756, 0.1118], the factor model reaches 0.0981, and the more flexible P5 and P7 retain less (0.0601, 0.0789). PS and P2 have C = 0 by construction, because a within-key permutation does not change their input.

Response style adds nothing beyond ridge. PS loses +0.0423, and adding its features to P4 changes MSE by −0.0002 [−0.0049, +0.0045]. Mixtures do no better (V-M1, H13). Cross-validated MSE rises with every added component, in both variants and both histories, so K = 1 is selected. A one-component Gaussian mixture is a ridge with α = n/12 on raw answers, which shrinks more than P4. V-M1 therefore beats P4 (−0.0017 [−0.0026, −0.0009]) but loses to P4-CV (+0.0022 [+0.0009, +0.0035]). The best mixture with K ≥ 2 (tied covariance, K = 3) ties with P4-CV: +0.0004 [−0.0010, +0.0017]. Its apparent gain over P4 is regularisation. As if IPIP-4 were confirmatory, H13 reads "failure (K = 1)", as the author predicted.

The text methods lose by level. Without a cohort, the text-similarity rule H9-a loses +0.2713 and our reimplementation of Abdurahman et al. (H9-b) +0.3025, mostly through level: L = 0.164 and 0.175, against D = +0.021 and +0.042. T0 borrows the cohort's moments, so its level is zero, but its deviations recover little (D = −0.0129) and its pairing is slightly negative (C̃̄ = −0.0022): signed text similarity does not tell apart items within one domain and key. Only H9-b keeps a small positive pairing, 0.0187 [0.0131, 0.0244].

H9-b passes a positive control. In the source's regime (all 50 items, 10-fold cross-validation over items, nearest neighbours with K = 5 on SBERT) it gives a mean within-person correlation of 0.376 on IPIP-4 training people, against 0.37 reported for IPIP [@abdurahman2024deep]. The normative profile of item means reaches 0.477 on the same metric. On our task, in that metric, H9-b reaches 0.223, against 0.408 for P1 and 0.442 for P4. Much of the method's apparent accuracy needs no information about the person.

**Table 5.** Cohort ladder and cohort-free text methods (target C, mean of two histories, 1,600 test people). Δ is MSE(X) − MSE(P4), with a 95% paired bootstrap interval over people. C̃̄ is averaged over 50 pairings, with a 95% influence interval.

| X | MSE | Δ to P4 [95% CI] | L / D | C̃̄ [95% CI] |
|---|---|---|---|---|
| P0 midpoint | 1.6719 | +0.3564 [+0.3273, +0.3847] | +0.2703 / 0.0000 | 0 |
| P1 item mean | 1.4016 | +0.0861 [+0.0673, +0.1047] | 0.0000 / 0.0000 | 0 |
| PS response style | 1.3578 | +0.0423 [+0.0290, +0.0558] | +0.0001 / −0.0439 | 0 |
| P2 domain ridge | 1.3690 | +0.0534 [+0.0395, +0.0674] | 0.0000 / −0.0326 | 0 |
| P3 factor model | 1.3355 | +0.0200 [+0.0122, +0.0278] | 0.0000 / −0.0661 | 0.0981 [0.0775, 0.1192] |
| **P4 ridge, α = 30** | **1.3155** | **0** | **0.0000 / −0.0861** | **0.0936 [0.0756, 0.1118]** |
| P4-CV, α = 300 | 1.3116 | −0.0040 [−0.0061, −0.0018] | 0.0000 / −0.0900 | 0.0921 [0.0746, 0.1102] |
| P5 kNN | 1.3379 | +0.0223 [+0.0115, +0.0332] | 0.0000 / −0.0638 | 0.0601 [0.0465, 0.0741] |
| P6 soft-impute | 1.3281 | +0.0125 [+0.0047, +0.0201] | 0.0000 / −0.0736 | 0.0826 [0.0640, 0.1022] |
| P7 boosted trees | 1.3543 | +0.0387 [+0.0290, +0.0484] | 0.0000 / −0.0473 | 0.0789 [0.0624, 0.0957] |
| V-M1 (K = 1) | 1.3138 | −0.0017 [−0.0026, −0.0009] | 0.0000 / −0.0878 | 0.0916 [0.0741, 0.1093] |
| PS + P4 | 1.3153 | −0.0002 [−0.0049, +0.0045] | +0.0001 / −0.0864 | 0.0861 [0.0696, 0.1029] |
| T0 text → ridge | 1.3887 | +0.0732 [+0.0572, +0.0893] | 0.0000 / −0.0129 | −0.0022 [−0.0042, −0.0001] |
| H9-a text rule | 1.5869 | +0.2713 [+0.2484, +0.2936] | +0.1640 / +0.0213 | −0.0020 [−0.0034, −0.0005] |
| H9-b Abdurahman | 1.6180 | +0.3025 [+0.2807, +0.3247] | +0.1747 / +0.0417 | 0.0187 [0.0131, 0.0244] |
| H9-b, K = 5 (source setting) | 1.9189 | +0.6033 [+0.5735, +0.6335] | +0.2378 / +0.2795 | 0.0046 [−0.0010, 0.0104] |

### 4.2 Fine-tuned readers (T5)

A scoring error comes first. The Qwen3.5/3.6 adapters were trained on the platform's multimodal wrapper, but our merge step loaded each base as a text-only model. The keys did not match, the LoRA update stayed at zero, and the first round of "adapter" predictions came from the base models. The error surfaced when T5-2B real and permuted predictions agreed bit for bit. All T5 numbers from that round are void, including an earlier reading that T5-2B failed by level (Δ = +0.283, L = 0.204), which had partly motivated amendment v3.5.1. The merge now selects the model class from the adapter keys and asserts a non-zero update. Gemma-3-4B had the opposite mismatch and was fixed by a deterministic renaming of keys. R3 was valid from the start.

**Size.** With the fixed recipe (rank 16, two epochs, learning rate 10⁻⁴, 184 steps), none of the readers beats P4 (Table 6, Figure 1). Δ is +0.0235 [+0.0136, +0.0335] for 2B, +0.0256 [+0.0148, +0.0366] for 4B and +0.0215 [+0.0119, +0.0311] for 9B. On the ladder, the 27B reader, scored on the first 800 people against P4 on the same people, comes closest: +0.0057 [−0.0076, +0.0188]. Level is near zero throughout (−0.0006 to +0.0019); the readers' item means correlate 0.995–1.000 with those of P1. They lose in deviations. Pairing goes from C̃̄ = 0.0553 (2B) and 0.0460 (4B) to 0.0638 (9B) and 0.0800 (27B), against 0.0936 for P4 (0.0919 on the first 800).

**Real against permuted histories.** The permuted twins see the same targets, with training histories shuffled within domain and key. They lose more (Δ = +0.0525, +0.0533, +0.0489, +0.0397 from 2B to 27B), and their pairing collapses (C̃̄ = 0.0034, −0.0001, 0.0012, 0.0167). Real minus permuted C̃̄ is 0.0519 [0.0443, 0.0596], 0.0461 [0.0407, 0.0514], 0.0626 [0.0547, 0.0704] and 0.0633 [0.0453, 0.0814]. The permuted readers still improve on P1 (MSE 1.3644–1.3688 against 1.4016), because the permutation keeps response style and domain level. The link between a given answer and a given item, however, is learned from the cohort's histories, not supplied by the model's prior knowledge of the items. Why the 27B permuted reader keeps some pairing is not yet analysed [TODO].

**Replicates.** A second 9B run differs by −0.0063 [−0.0102, −0.0025] in MSE and 0.0025 [0.0000, 0.0049] in C̃̄, as large as the differences between 2B, 4B and 9B.

**Recipe and family variants** were scored on the first 400 test people (P4: MSE 1.3298), with actual recipes read from the trainer logs before any prediction.

- *Platform-chosen recipe, 9B* (three epochs, rank 32, 276 steps). On 400 people it reached parity: Δ = −0.0028 [−0.0230, +0.0165], C̃̄ = 0.0952. After seeing this we scored all 1,600 (v3.17, disclosed), where it loses narrowly: +0.0092 [+0.0002, +0.0180], C̃̄ = 0.0872. The first 400 favoured it. It is the most accurate pooled reader and still does not pass P4.
- *Stronger recipe, 9B* (four epochs, learning rate 2 × 10⁻⁴, rank 64, 368 steps). Δ = +0.0732 [+0.0405, +0.1051]. Its MSE on its own training people is 1.1622, against 1.3540 for cross-fitted P4: it overfits. Its pairing is high (C̃̄ = 0.0960), but its predictions spread too widely (k = 0.706).
- *Small batch, 9B and 4B.* The platform ignored the requested batch size of 8 and ran 184 steps again, so these are replicates, not tests of more steps: +0.0129 [−0.0074, +0.0333] and +0.0258 [+0.0028, +0.0485].
- *Gemma-3-4B* (188 steps). Δ = +0.0521 [+0.0261, +0.0779], L = 0.0166, C̃̄ = 0.0440: a second family repeats the Qwen-4B pattern with slightly more level error.
- *gpt-oss-20B* (216 steps). Δ = +0.1428 [+0.1041, +0.1807], L = 0.0911. Its item means have SD 0.217 (P1: 0.489) and correlate 0.886 with P1's. We keep this as a negative result of the reading format on a mixture-of-experts chat model.

**What the extra pairing is worth.** For the real readers, S1p lies a little outside ridge's regularisation path: +0.0254 [+0.0091, +0.0418] for 2B, +0.0206 [+0.0027, +0.0386] for 9B, +0.0358 [+0.0109, +0.0608] for 27B. The permuted readers sit at zero. Boosted trees on the same cohort are also outside the path (+0.0152 [+0.0012, +0.0293]). This points to non-linear structure in the cohort, not to knowledge from outside it (Section 3.5), and it does not buy accuracy: stacking the 9B reader onto P4 changes MSE by −0.0001 [−0.0051, +0.0049].

![Figure 1](../figures/t5-size-ladder-ipip4.png)

**Figure 1.** T5 size ladder on open IPIP-4. Left: MSE (95% person bootstrap) of real, permuted and replicate readers, with P4, P4-CV and P1. Right: C̃̄ (95% CI). Open markers: first 800 test people.

**Table 6.** Language-model approaches on open IPIP-4 (exploratory). n is the number of test people. P4 is recomputed on the same people. L is the level term (literal R7 variant). C̃̄ intervals are influence intervals, as in Table 5. N\* is the median over cohort subsamples on the grid 1, 2, 5, …, 1,000, 2,000, with the person-bootstrap 95% interval.

| X | n | Steps | Δ to P4 [95% CI] | L | C̃̄ [95% CI] | C̃̄ / C̃̄(P4) | N\* [95% CI] |
|---|---|---|---|---|---|---|---|
| T1 personal LoRA | 1,600 | — [TODO] | +0.5673 [+0.5320, +0.6032] | +0.1205 | 0.0141 [0.0058, 0.0225] | 0.15 | 5 [5, 5] |
| R3, Qwen3-4B-Base | 1,600 | — [TODO] | +0.0571 [+0.0429, +0.0710] | +0.0034 | 0.0222 [0.0166, 0.0280] | 0.24 | 500 [500, 500] |
| T5-2B real | 1,600 | 184 | +0.0235 [+0.0136, +0.0335] | −0.0006 | 0.0553 [0.0441, 0.0671] | 0.59 | 1,000 [1,000, 1,000] |
| T5-2B perm | 1,600 | 184 | +0.0525 [+0.0380, +0.0671] | +0.0040 | 0.0034 [0.0003, 0.0066] | — | — |
| T5-4B real | 1,600 | 184 | +0.0256 [+0.0148, +0.0366] | −0.0001 | 0.0460 [0.0366, 0.0556] | 0.49 | 1,000 [500, 1,000] |
| T5-4B perm | 1,600 | 184 | +0.0533 [+0.0390, +0.0677] | +0.0023 | −0.0001 [−0.0041, 0.0040] | — | — |
| T5-9B real | 1,600 | 184 | +0.0215 [+0.0119, +0.0311] | +0.0019 | 0.0638 [0.0506, 0.0770] | 0.68 | 1,000 [1,000, 2,000] |
| T5-9B perm | 1,600 | 184 | +0.0489 [+0.0341, +0.0637] | +0.0009 | 0.0012 [−0.0032, 0.0055] | — | — |
| T5-9B rep | 1,600 | 184 | +0.0278 [+0.0181, +0.0375] | +0.0044 | 0.0613 [0.0480, 0.0746] | — | — |
| T5-27B real | 800 | 184 | +0.0057 [−0.0076, +0.0188] | +0.0010 | 0.0800 [0.0578, 0.1032] | 0.87 | 2,000 [1,000, >2,000] |
| T5-27B perm | 800 | 184 | +0.0397 [+0.0199, +0.0595] | −0.0007 | 0.0167 [0.0097, 0.0239] | — | — |
| Platform recipe 9B | 1,600 | 276 | +0.0092 [+0.0002, +0.0180] | −0.0015 | 0.0872 [0.0684, 0.1061] | 0.93 | 2,000 [1,000, 2,000] |
| Platform recipe 9B | 400 | 276 | −0.0028 [−0.0230, +0.0165] | −0.0043 | 0.0952 [0.0557, 0.1365] | 0.98 | >2,000 [1,000, >2,000] |
| Stronger recipe 9B | 400 | 368 | +0.0732 [+0.0405, +0.1051] | +0.0037 | 0.0960 [0.0531, 0.1412] | 0.99 | 500 [50, 500] |
| Small batch 9B | 400 | 184 | +0.0129 [−0.0074, +0.0333] | +0.0022 | 0.0720 [0.0447, 0.1000] | 0.74 | 2,000 [1,000, >2,000] |
| Small batch 4B | 400 | 184 | +0.0258 [+0.0028, +0.0485] | −0.0014 | 0.0490 [0.0271, 0.0716] | 0.51 | 1,000 [500, 2,000] |
| Gemma-3-4B | 400 | 188 | +0.0521 [+0.0261, +0.0779] | +0.0166 | 0.0440 [0.0265, 0.0619] | 0.46 | 500 [500, 1,000] |
| gpt-oss-20B | 400 | 216 | +0.1428 [+0.1041, +0.1807] | +0.0911 | 0.0260 [0.0116, 0.0408] | 0.27 | 20 [20, 50] |

### 4.3 Exchange rate, level against structure, and the hybrid (dry run)

**Exchange rate (H14).** The cohort pays off slowly. The median error of the better of P1 and P4, trained on N random IPIP-4 respondents, is 1.4534 at N = 20, 1.4244 at N = 50 and 1.4014 at N = 200, still the error of the item mean trained on all 2,000 (1.4016). Ridge pulls ahead only with several hundred people. On this curve the personal LoRA is worth N\* = 5 people, both text methods 10, and gpt-oss-20B 20 [20, 50]. R3, Gemma-3-4B and the stronger 9B recipe are worth 500. The main T5 ladder is worth about 1,000 at 2B, 4B and 9B and 2,000 [1,000, >2,000] at 27B; the platform-chosen 9B is also worth 2,000. Across the ladder, Spearman's ρ between log parameters and N\* is 0.77 [0.63, 0.89]: four points on a coarse grid, the 27B point on 800 people. The author's registered expectation that N\* ≤ 50 for every X does not hold for the pooled readers.

These rates must be read with the permutation control of Section 4.2. A reader fine-tuned on the 2,000-person cohort is worth about 1,000–2,000 of those same people, and its pairing comes from their histories. A model that reads only the item texts is worth about ten.

**Level against structure (H15).** On the main T5 ladder, level explains almost none of the loss to P4: shares of −0.02, −0.00, 0.09 and 0.17 from 2B to 27B (the last a fraction of a small loss, 0.0057, and unstable). The ladder reproduces 0.59, 0.49, 0.68 and 0.87 of P4's pairing. The pooled Qwen readers thus lose through structure. Level dominates for gpt-oss-20B (share 0.64) and for the text methods (Section 4.1). The personal LoRA loses on both counts (level share 0.21; pairing 0.15 of P4).

**Hybrid (H16).** H16 asks whether a language-model prior recalibrated on N people beats the cohort envelope trained on the same N. Under v3.14 the candidates are the hosted models and the personal LoRA; without hosted-model test data, the personal LoRA is the only one. It is worse than the envelope at every N up to 50: ΔN = +0.508 [+0.394, +0.611] at N = 2, +0.112 [+0.089, +0.136] at N = 20, +0.029 [+0.013, +0.045] at N = 50, and indistinguishable at N = 100 (−0.003 [−0.015, +0.009]). As if IPIP-4 were confirmatory, H16 reads "refuted". The T5 rows are negative at every N (9B at N = 20: −0.046 [−0.064, −0.030]), but the rule excludes them: each reader was trained on the full cohort, calibration people included, so they are not small-cohort hybrids.

**Other dry-run readings and controls.** As if IPIP-4 were confirmatory: H1 is confirmed for T1 and R3 (neither beats P4 by 0.02). H1+ is confirmed for T1, which trails P4 by more than 0.10, and refuted for R3. H2a and H2b are confirmed. H3 is refuted by T5-9B (S1p = +0.0206 [+0.0027, +0.0386], Holm p = 0.037), with neither placebo gate firing (ridge α = 100: +0.0079 [−0.0155, +0.0313]; α = 1,000: −0.0045 [−0.0287, +0.0197]). H11a and H11c are confirmed: T5-9B is not more accurate than P4 by 0.02, and its pairing exceeds its permuted twin's. H11b has insufficient precision and is the only reading that changes under the duplicate exclusions (to "confirmed"), so it is "not robust to duplicates". The negative-control target passes for every X under the v3.4 criterion; under the original single-seed criterion several X fail, P4 among them, as calibration predicted (Section 3.6). The leakage control passes for every mandatory cohort learner, and every adapter passes the technical gate with 100% valid predictions.

### 4.4 Personal LoRA (T1) and the pooled 4B base (R3)

The personal LoRA is the least accurate language-model approach: MSE 1.8829, Δ = +0.5673 [+0.5320, +0.6032], worse than the item mean. Level accounts for L = 0.1205; the larger part is D = +0.3607, so its personal deviations add error. Its predictions are exaggerated (k = 0.483). Yet its pairing is positive, C̃̄ = 0.0141 [0.0058, 0.0225], with S1p's interval including zero (+0.0071 [−0.0069, +0.0210]). This repeats an earlier pre-registered study on IPIP-50, where the personal adapter's centred assignment gain was positive (+0.0407 [+0.0214, +0.0599]) while its MSE of 1.937 stood far above ridge's 1.321. A personal adapter learns something about which answer belongs to which item and pays for it with badly scaled predictions.

R3, the pooled reader on Qwen3-4B-Base, loses +0.0571 [+0.0429, +0.0710] with little level error (L = 0.0034; item means correlate 0.989 with P1's). It keeps a quarter of P4's pairing (C̃̄ = 0.0222 [0.0166, 0.0280]) and is worth N\* = 500. On the same recipe, the newer Qwen3.5-4B base (T5-4B) loses less than half as much and doubles the pairing (Table 6).

### 4.5 The item kernel (E11) and what scale buys (H17)

**Design.** Following the Platonic Representation Hypothesis [@huh2024platonic], we compare kernels over the 50 items. The human reference K_ref is the item correlation matrix of the 1,600 IPIP-1 test people. A model's kernel is the cosine similarity of its representations of the item texts; for language models, the mean hidden state over the item's tokens in the last and middle layers. Similarity is measured by mutual nearest neighbours (k = 5; null q95 = 0.140), RSA and CKA. The kernel of 2,000 IPIP-4 people sets the ceiling, 0.896. N_eq is the smallest number of IPIP-4 people whose kernel matches the model's similarity (Figure 2).

**Hidden states are weak and flat with size.** Two sentence-embedding models reach 0.468 (nli-roberta-large) and 0.456 (Qwen3-Embedding-0.6B), worth about 20 people. Hidden states of base and adapted language models from 2B to 27B reach only 0.19–0.26 in the last layer and 0.26–0.38 in the middle layer, worth at most 5 to 20 people. Across the Qwen ladder, similarity does not grow with size (ρ = −0.80, n = 4). Fine-tuning does not move the kernel: at no size is the shift towards K_ref after real histories larger than after permuted ones (9B: −0.004 [−0.020, +0.016]). Over 14 approaches, similarity is only weakly related to behaviour (rank correlation 0.37 with Δ, −0.54 with C̃).

**Explicit judgments come closer.** Asked to estimate the correlation of each of the 1,225 item pairs, all four hosted models produce kernels close to the human one and to each other: by mutual-kNN (k = 5) 0.784 [0.748, 0.796] for Qwen3.5-397B, 0.788 [0.744, 0.792] for DeepSeek-V4-Flash, 0.784 [0.752, 0.796] for Gemma-4-31B and 0.788 [0.748, 0.804] for GLM-5.2; by RSA 0.803–0.855 and by CKA 0.909–0.928. Their N_eq lies between about 94 and 187 people depending on model and metric (Qwen3.5-397B: 180, 141 and 129). A large model's explicit statements thus carry a picture of the human answer structure worth roughly 100–190 respondents; hidden states of the open models do not. Across the four hosted sizes (31B to 753B parameters) the judged kernel does not grow (mutual-kNN ρ = 0.45 [−0.80, 0.95], n = 4). The registered expectation that the best N_eq is at most 50 does not hold. The archive is public, so we cannot tell how much of this picture was learned from the data themselves (Section 3.1).

![Figure 2](../figures/e11-alignment.png)

**Figure 2.** Item kernels against K_ref (signed). Top: similarity of K_N from N IPIP-4 people (median, 95% band over 200 subsamples), with lines for embedding models, the best base hidden state and the judged Qwen3.5-397B kernel; mutual-kNN (k = 5), RSA, CKA. Bottom: last-layer hidden-state similarity against parameters for base, T5-real and T5-perm models.

**Structure against level (H17).** PRH predicts that both structure and level improve with scale; the counter-position, in the form of Balestriero and LeCun [@balestriero2026jepaprh; @dawid2024lecun], that structure may improve while level will not. Over the four T5 sizes, behavioural pairing rises in point estimate (C̃̄/C̃̄(P4): 0.591, 0.492, 0.681, 0.871), but its ρ = 0.80 has a person-bootstrap interval of [0.00, 0.80] and permutation p = 0.333: not distinguishable from zero under the registered rule. The base kernel, as a share of the ceiling, goes the other way (0.286, 0.254, 0.268, 0.246): ρ = −0.80 [−0.80, −0.40] by person bootstrap, widening to [−1.00, 0.80] when the 50 items are resampled. Level stays near zero (ρ = 0.80 [−0.40, 1.00]). Under the pre-registered reading, pairing with level gives outcome (iii), a ceiling; the kernel with level matches none of the three outcomes; the summary is "structure diverges" (Figure 3). The author had predicted (ii). Adding the judged 397B kernel as a fifth point turns the kernel's ρ to 0.10 and the reading to (ii), but that series mixes families and mixes adapters with prompting, so it is descriptive only.

With four points a permutation p cannot fall below 0.083, and a person bootstrap measures the precision of each point, not the sampling of models. The tentative picture: as the reader grows, its behavioural pairing moves towards ridge's while its internal picture of the items does not. With the permutation control, this suggests that scale buys the capacity to absorb the cohort's pairing rather than a better prior about people. We hold this reading open until hosted-model points exist.

![Figure 3](../figures/h17-structure-vs-level.png)

**Figure 3.** H17 on the T5 ladder. Left: structure as a share of the human reference, behavioural (C̃̄/C̃̄(P4), filled) and representational (kernel share of the ceiling, open; the point at 397B is the judged kernel). Right: level L with 95% intervals.

### 4.6 Images and Plato's key

**Design.** E11e gives both histories of the first 400 IPIP-4 test people to three readers: as text to a language model, as a picture to the same model in its vision–language form (Qwen3.5-9B, Gemma-3-4B), and as a picture to I-JEPA, a vision model trained without language [@assran2023ijepa]. The registered picture, L1a, is a labelled bar chart of the 20 answers; amendment v3.18 added five glyphs of a six-number summary of the history: bars of the six numbers (L1a-agg, the same-information control), an Andrews curve (L2b), a colour field (L3), a Chernoff face (L2a) and a three-dimensional figure (L6). Each reader yields a 400 × 400 cosine kernel over people, compared with the kernel of the same people's history answers, which the reader sees, and of their ten Conscientiousness answers, which it does not. Metrics are mutual-kNN (k = 10, chance 0.025), RSA and linear CKA against 1,000 relabellings of people; we quote last-layer CKA (Table 7). A shape glyph was dropped beforehand, because it failed the pre-registered rendering audit in every version tried.

**Text first; nothing reaches the target.** For the E+A history, the text kernel lies closest to the history answers: CKA 0.442 in Qwen3.5-9B and 0.388 in Gemma-3-4B. The bar chart in the same models follows at 0.269 and 0.105, and I-JEPA at 0.149. Text beats both picture readers with intervals excluding zero (Qwen: picture − text −0.173 [−0.195, −0.134]). Which picture reader comes second depends on the model, and on the ES+O history I-JEPA (0.357) reaches Qwen's text (0.318) and exceeds Gemma's (0.249; +0.108 [+0.052, +0.149]). Against the unseen Conscientiousness answers, every representation drops to 0.013–0.046 by CKA and 0.021–0.032 by mutual-kNN. Many CKA values clear the permutation null, by at most 0.021, but the headroom is small: the kernel of the history answers themselves reaches only 0.039 (E+A) and 0.064 (ES+O) against the kernel of C.

**Reading H18.** Under the rule of amendment v3.13, the L1a result fits neither the pattern that would favour LeCun's position (picture without language at or above picture in language, above text) nor "all low". The representations agree with each other: in Qwen3.5-9B, text and picture kernels reach CKA 0.683 (E+A) and 0.765 (ES+O), more than either reaches with the answers, and text against I-JEPA 0.533 and 0.481. Gemma's image path is the exception (text ~ picture 0.131). Models thus converge on each other across modality, as PRH describes [@huh2024platonic], but not on the person's unseen answers. With the three-dimensional figure L6, the global metrics do show the LeCun ordering on the history answers (I-JEPA 0.751, Qwen picture 0.604, text 0.442). Mutual-kNN does not separate the three, and the gain traces to compression rather than modality.

**Which render (v3.18).** Against the author's forecast (L1a > L1a-agg ≈ L2b > L3 ≈ L2a; face no better than bars), the glyphs won by global metrics. On the E+A history, L6 (CKA 0.582–0.751 across readers) and the Chernoff face L2a (0.547–0.615) lie closer to the history answers than the 20-answer bars L1a (0.105–0.269) and than text; L2a falls to 0.307–0.342 on ES+O. Both beat the same-information bars L1a-agg in every reader (L6 − L1a-agg over both histories: +0.245 to +0.393, intervals above zero), so encoding matters at equal information. The caveat is information volume: L6 and L2a draw six numbers, whose own kernel already reaches 0.634 (E+A) and 0.513 (ES+O) against the full history answers. The glyphs approach that reference; they do not recover what the 20 answers add. On mutual-kNN the 20-answer bars still rank first among pictures for Qwen and, at k ≤ 5, for I-JEPA. Against C, no render separates from the others.

**Plato's key (E11f).** Following Cheng et al. [@cheng2026platoskey], E11f fits a ridge reader of the ten C answers in one model's representation (people 0–199) and carries it to another model through one orthogonal rotation with a common scale, fitted on the same people without targets; people 200–399 evaluate. The transfer share divides the transferred reader's gain over item means (P1) by the receiving model's own reader's gain. The denominator is the problem. Against P1's MSE of 1.432, own readers gain at most 0.014. Of 19 spaces, only two have intervals excluding zero: Qwen3.5-9B's middle layer on text, 0.010 [0.001, 0.018], and I-JEPA on the bar chart, 0.014 [0.003, 0.025]. Group shares are therefore ratios of noise: fixed-split intervals run from −3.09 to 5.31, and medians over 20 random splits of 0.83–1.15 show only that the rotation does not destroy an already negligible gain. The author's four forecasts are formally met and uninformative. The procedure works when there is something to carry. For the visible history answers own readers gain 0.63–1.16 over P1 (MSE 1.386), and last-layer shares fall from 0.60 between sizes to 0.49 between text and picture and 0.28 to I-JEPA. For C the result is negative: in untrained hidden states of the history a linear reader finds almost no knowledge of the person's Conscientiousness beyond item means, so there is nothing to transfer.

**Hosted models reading pictures (V-M2-lite).** On the first 200 IPIP-4 test people, two hosted models predicted the ten target answers from the bar chart of the history instead of its text (v3.9), and Qwen3.5-397B also from the face rendering (v3.18). No picture channel came close to the cohort. Against P4 (MSE 1.302), Qwen3.5-397B lost +2.562 [2.268, 2.865] from the bars, almost entirely by level (L = 1.478), +0.403 [0.279, 0.528] from the face and +0.280 [0.193, 0.370] from the same history as text; the face beat the bars by 2.159 [1.956, 2.366] but stayed behind the text by 0.123 [0.052, 0.197]. Gemma-4-31B returned no valid distribution for 2 020 of the picture answers, which were replaced by the fallback; its bar-chart score (+0.103 [0.044, 0.164] to P4, +0.007 [−0.054, 0.050] to item means) therefore mostly measures the fallback and is not read as picture skill. Neither model showed pairing from the picture (C̃ −0.025 [−0.079, 0.027] for Qwen; 0.000 [−0.036, 0.038] for Gemma). The pre-recorded forecasts — a picture not more accurate than text or P4, and the face not better than the bars — hold for the first and fail for the second. In a one-image reading probe each model returned all 20 bar values exactly, so the loss most likely lies in turning the picture into a prediction rather than in seeing it (one probe per model; not a reading-accuracy estimate).

**Synthesis.** With Section 4.5, the account is consistent. Hidden states of text and pictures encode the visible history well enough to agree across models and modalities, but they neither lie near the person's unseen answers nor let a linear reader predict them beyond item means. Knowledge of the particular person enters only through the cohort: fine-tuned readers acquire pairing from it (Section 4.2), and ridge acquires it by regression. The explicit judgments of the 397B model carry the item structure, worth 130–180 respondents (Section 4.5). But an item kernel describes the population: a large model can know how the items hang together without knowing where a given person sits.

**Table 7.** Similarity of person kernels to the kernel of the history answers (linear CKA, last layer; E+A / ES+O history; 400 open IPIP-4 people). Text and pictures in a column were read by the same vision–language model; I-JEPA reads pictures only. Permutation 95th percentiles are at most 0.052 for answer comparisons and 0.062 for mutual ones. Person-bootstrap intervals for single CKA values often lie above the point estimate, so intervals are given in the text only for contrasts.

| Representation | Qwen3.5-9B | Gemma-3-4B | I-JEPA |
|---|---|---|---|
| Text of the history | 0.442 / 0.318 | 0.388 / 0.249 | — |
| L1a: bars of the 20 answers | 0.269 / 0.271 | 0.105 / 0.146 | 0.149 / 0.357 |
| L1a-agg: bars of the six numbers | 0.204 / 0.128 | 0.290 / 0.270 | 0.452 / 0.323 |
| L2b: Andrews curve | 0.221 / 0.168 | 0.126 / 0.140 | 0.173 / 0.196 |
| L3: colour field | 0.459 / 0.525 | 0.402 / 0.263 | 0.485 / 0.297 |
| L2a: Chernoff face | 0.547 / 0.342 | 0.615 / 0.307 | 0.563 / 0.307 |
| L6: three-dimensional figure | 0.604 / 0.514 | 0.582 / 0.468 | 0.751 / 0.601 |
| Reference: the six numbers themselves | 0.634 / 0.513 | 0.634 / 0.513 | 0.634 / 0.513 |
| Mutual: text ~ L1a in the same model | 0.683 / 0.765 | 0.131 / 0.113 | — |
| Mutual: text ~ I-JEPA on L1a | 0.533 / 0.481 | 0.522 / 0.428 | — |
| Any row above, against the C answers | 0.017–0.046 | 0.013–0.036 | 0.015–0.036 |

### 4.7 Hosted models by prompt (R5) and in context (R5-icl)

So far the hosted models have been checked only on training answers. On 400 training people, all four primary models returned 100% valid distributions, with signal SDs, net of repeat-call noise, of 0.264 (qwen3.5-397b), 0.107 (deepseek-v4-flash), 0.177 (glm-5.2) and 0.237 (gemma-4-31b-it), all above the 0.05 threshold. With 50 cohort rows in the prompt (R5-icl, 100 training people), between-person SDs were 0.376, 0.280, 0.377 and 0.245; repeat-call noise was not estimated. Test-block collection is still running. At the dry run, complete blocks covered 200 people for qwen3.5-397b and gemma-4-31b-it and 31 for glm-5.2, with no block common to all four, so H4, H9, H10 and H12 were left untested on IPIP-4.

[PENDING: R5 and R5-icl on the IPIP-4 test block — Δ, L/D, C̃̄, S1p, N\*, H16 candidates]

### 4.8 From exploration to confirmation

On open IPIP-4, no language-model approach scored so far was reliably more accurate than a ridge fitted on the same 2,000 people. The best pooled readers reached parity. They lost through structure rather than level, and their pairing was learned from the cohort. The exchange rates and kernels above are exploratory, and the dry run's readings carry no confirmatory weight. Section 5 reports the sealed confirmation on IPIP-5, where the same frozen code is applied once to 1,600 people whose targets were not read while any of this section was produced.
