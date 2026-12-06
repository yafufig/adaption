---
title: "Constructive Review — preprint v3 (pre-unseal)"
reviewer: "peer-reviewer subagent (quantitative personality psychology + ML evaluation)"
role: constructive
date: 2026-12-06
manuscript: manuscript/preprint-v3-S1..S6
reporting_standard: TRIPOD + preregistration
---

Scope of what I read: S1–S2, S3, S4, S6; the outline and its "Поправки к цепочке после разведки"; plan v3 (§5, §8) and amendments v3.6, v3.10, v3.12–v3.14, v3.16, v3.17 (plus titles of the others); the result files `adapter-identity-confirm5-ipip4-dryrun-0612(.md/.json)` and `-0612b`, `adapter-identity-t5-ipip4.md`, `e11-platonic-kernel.md`, `h17-prh-vs-lecun.md`, `e11f-platos-key.md`, `v39-images.json`; the .bib, its audit, `novelty-review.md`, `literature-map.md`, `reviews/2026-12-04-gap.md`; and `knowledge/_meta/log.md`. I did not open any IPIP-5 target and ran no model, API or GPU job. Everything I recomputed used open IPIP-4 outputs already on disk.

## Summary

The manuscript asks one question that has a lot of value: how many surveyed people is a language model worth when it has to predict a person's unseen questionnaire answers from 20 known ones? It answers with an equal-input audit, meaning every approach gets the same 20 answers and the same 2,000-person cohort. The audit includes a cohort ladder, a level/deviation split, a calibrated within-key pairing contrast, and a sealed confirmation block. The design is unusually honest. Instrument defects were found by synthetic calibration and fixed before unsealing. Negative results and refuted author forecasts are reported, including H3 on IPIP-4, H16, the E11 expectations, the v3.18 forecasts and H17's predicted outcome (ii). Before unsealing, the paper's main risk is not rigour. It is that the headline currency, N\*, is defined in a way that mixes "what the model knows" with "what the model borrowed from the cohort". Some of the representation-level conclusions also lack the same-sample reference they need. Both can be repaired with open-data analyses and a short amendment written before IPIP-5 is opened. The broad scope also needs one organising figure and one summary table to read as a single paper.

## Major Issues

**1. The exchange rate N\* is not one currency. Split it, and add an incremental "effective prior sample size", before unsealing.**
*Where:* S1 ¶4 and contribution 1; S3.5, last sentence; S4.3 ("Exchange rate (H14)"); S6.1 ¶2–3 and the closing sentence of S6.5; Tables 4 and 6.
*Why it matters:* N\* is the title claim and the thread that connects the paper's parts. As defined, it means different things for different approaches.
- **Fine-tuned readers.** For T5, R3 and the variants, N\* answers "how close to the full-cohort ridge does a model get after training on that same cohort?" The grid stops at 2,000, so 27B and the platform-recipe 9B are right-censored ("2,000 [1,000, >2,000]"; the dry run codes the upper bound as 4,000). S4.3 ¶2 already recognises this. Still, the T5 values of 1,000–2,000 sit in the same column as T1 = 5 and H9 = 10 and invite the reading "a 27B model is worth 2,000 people".
- **Approaches that borrow cohort moments.** T0, R5-mc, R5-cal, R5-stack and every X-cal_N take item means and scales from the cohort. The cohort curve shows that the 2,000-person item mean alone is worth about 200 people: the envelope at N = 200 is 1.4014, against P1 at 1.4016. Any approach that inherits P1 from 2,000 people and adds nothing personal therefore gets N\* ≈ 200 by construction. H4 registers N\*(R5-mc) and N\*(R5-cal) to be "reported together" with N\*(R5). Without a warning, readers will take those numbers as the model's worth.
- **Cohort-free approaches.** Only for H9-a/b, raw R5 and arguably T1 does N\* measure what the title promises: the worth of the prior in people.

*Suggested resolution:*
- Report two currencies, in separate columns and with separate names. (a) **Prior worth, N\*₀**: N\* for approaches with no access to cohort answers. This is what H4 registers for R5. (b) **Incremental worth, ΔN_eff(N)**: for a hybrid that combines the language-model prior with N people, the cohort size the envelope needs to match it, minus N. This is the effective sample size of a prior (Morita, Thall & Müller 2008, *Biometrics*). It is also the survey analogue of "effective data transferred" in Hernandez et al. 2021 (arXiv:2102.01293), and it gives the ML reader a familiar anchor.
- ΔN_eff can be computed from H16 outputs that are already frozen. Record it as a secondary, descriptive quantity in a short v3.19 amendment before unsealing, so that it is not chosen after seeing IPIP-5.
- For readers trained on the cohort, report "cohort efficiency" (N\*/N_train, flagged as censored at 1) rather than an exchange rate.
- Report N\* with log-interpolation between grid points as well as the grid value. Between 200 and 2,000 people the grid has only 500 and 1,000, and the curve spans 0.086 MSE there, so a 0.02 difference in MSE moves N\* by a factor of two. The ρ = 0.77 for H14 rests largely on ties at 1,000.

**2. N\* depends on the rival envelope, and the registered envelope is probably weak at the N where H4's thresholds sit.**
*Where:* S3.5; v3.6 §1 (envelope = min(P1_N, P4_N); P4 fixed at α = 30 and not fitted for N < 21).
*Why it matters:* H4's thresholds (≤ 50 and > 200) fall in the region where a model with few parameters should beat both the item mean and a 20-predictor ridge. Even at full cohort, P2 (keyed domain scores → ridge, 4 predictors) gains 0.033 over P1, and P3 (factor model) gains 0.066 (Table 5). At N = 20–200 these models will most likely pay off much earlier than P4. If they do, every N\* in the paper is overstated, so the language models look better than they are. That works against the thesis. The thesis is therefore safe, but the numbers are not stable to the choice of rival.
*Suggested resolution:* Keep the registered envelope as primary. Add, as a labelled sensitivity analysis that does not change any verdict, an envelope that also includes P2_N, P3_N and P4-CV_N (α chosen by inner CV at each N). Pre-register it in v3.19 with item 1. In S6, state that N\* is "relative to the best of these cohort learners at N", not an absolute property of a model.

**3. The hosted-model class, which gives the exchange rate its name, is "pending" in S4, although informative exploratory data already exist.**
*Where:* S4.7 ("[PENDING]"); S6.1 ¶3; Table 4, last row.
*Why it matters:* H4 (N\*) is registered only for R5. The registered rule needs a common block of ≥ 800 (log, 06:40), so no R5 test-block analysis exists. The text channel of V-M2-lite, however, is exactly R5 base on the first 200 IPIP-4 test people (`v39-images.json`, `channels/text`), and it previews H10a, H2b and H4:
- **Qwen3.5-397B:** Δ to P4 +0.280 [0.193, 0.370]; L = 0.124 [0.059, 0.189]; **D = +0.060 [0.011, 0.108]**, so even after its item means are replaced by the cohort's it is *worse than the item mean*. C̃ = −0.005 [−0.048, 0.041], and real − permuted MSE = −0.004 [−0.041, 0.029].
- **Gemma-4-31B:** L = 0.211; D = −0.009 [−0.072, 0.042]; C̃ = 0.029 [−0.001, 0.062].
- S6.1 reports only L ("most of that gap was level"). The reader misses the stronger and cleaner message: once level is repaired, these prompted models carry roughly no person-specific information beyond the item mean. Qwen's prediction even deteriorates. On the cohort curve this puts N\*₀ near the text methods (≈ 5–10).

*Suggested resolution:*
- Move these numbers into S4.7 as "R5 base, first 200 IPIP-4 test people, exploratory, not the registered block", with L, D, C̃, real − perm and an exploratory N\*₀.
- In S6.1, report D next to L.
- Before unsealing, write the S5 shell table (Table 3 columns × {IPIP-4 dry run, IPIP-5}) and decide in advance how a three-outcome reading of H12 on the 400 R5-icl people will be phrased. The fallback rule names 800, so "insufficient precision" is a live outcome.

**4. The representation-level claims "no knowledge of the person" lack the same-sample reference, so they are not yet identified.**
*Where:* S4.6 ("Plato's key", ¶ beginning "Following Cheng et al."; "Text first; nothing reaches the target"); S4.6 "Synthesis"; S6.2 ¶2 ("Here we find almost nothing outside the cohort… gains at most 0.014 MSE over item means").
*Why it matters:*
- **E11f.** The own readers are ridge models trained on 199 people (`e11f-platos-key.md`: k = 199, people 0–199). The cohort curve shows that ridge on the *raw 20 answers* also gains almost nothing over the item mean at N ≈ 200 (envelope 1.4014 against P1 at 2,000, 1.4016). An own-reader gain of 0.010–0.014 over P1 fitted on 0–199 may therefore be about what the answers themselves give at that sample size. If so, the hidden states keep much of the linearly available person information, and the limit is n, not the representation.
- **E11e.** The CKA of every representation to the C kernel is 0.013–0.046. The ceiling, the kernel of the history answers against C, is only 0.039 (E+A) and 0.064 (ES+O). Read against that ceiling, several representations recover a substantial fraction of what is attainable. "Nothing reaches the target" overstates the result. S6.2 ¶3 partly acknowledges this ("weakly sensitive"), but S4.6 and the Synthesis do not.

*Suggested resolution:*
- Add a raw-answer reader with the same pipeline (same PCA/ridge, α grid, splits and evaluation people 200–399) as the E11f reference. Report each space's gain as a share of the raw-answer gain.
- Report E11e similarities to C as a share of the answer-kernel ceiling, as E11 already does for item kernels (kernel share of the ceiling).
- Both checks are cheap CPU work on open IPIP-4. Until they are done, phrase S6.2 as "a linear reader trained on 199 people finds no more than the answers themselves give at that sample size".

**5. The judged-kernel N_eq (≈ 100–190 people) needs a zero-people baseline: the published scoring key.**
*Where:* S4.5 "Explicit judgments come closer"; S6.2 ¶1; S6.3 last ¶ ("could serve as a prior for item covariance").
*Why it matters:* The IPIP-50 markers come with a public key (Goldberg 1992): 5 domains × 10 items, each item + or − keyed. A block kernel built from the key alone (+1 for the same domain and key, −1 for the same domain and opposite key, 0 otherwise) uses no respondents at all. With k = 5 and 9 same-domain neighbours per item, mutual-kNN against K_ref is likely to be high under such a kernel. If the key alone reaches, say, 0.6–0.7, then most of the "100–190 people" the hosted models are credited with is knowledge of the scoring key, which is also widespread in pre-training text. The E11 file has no such baseline; I found none in `e11-platonic-kernel.md` or `h17-prh-vs-lecun.md`.
*Suggested resolution:*
- Compute the key kernel's similarity to K_ref and its N_eq.
- Report the judged kernels' alignment *beyond* the key: partial RSA, or alignment of the residual kernels after projecting out the block structure.
- State that N_eq values such as 180, 141 and 129 are log-linear interpolations between grid points 100 and 200. In the E11 table the grid value is 200 for almost every metric.
- If the increment over the key is small, the S6.3 suggestion (a prior for item covariance) should say so.

**6. A broad paper needs a single organising figure, a single ledger table, and a clear statement of evidence status.**
*Where:* the whole manuscript. S4 has roughly 4,000 words of prose against a 2,300 budget. S4.6 alone is ~950 words plus Table 7, for a peripheral claim.
*Why it matters:* A reader currently meets 18 hypotheses and about 40 codes (P0–P7, PS, T0/T1/T2/T5, R3, R5/-icl/-mc/-cal/-stack, V-M1, V-M2-lite, E11a–f, L1a/L1a-agg/L2a/L2b/L3/L6, S1p, C̃̄, N\*, N_eq, N_x, K_ref, v3.x). The cohort ladder, the fine-tuning ladder, the hosted models and PRH/LeCun/Plato's Key are all valuable. Without a spine, though, the paper reads as a lab notebook.
*Suggested resolution (concrete):*
- **Figure 1, "exchange-rate map", three panels.**
  - (A) The cohort learning curve: envelope median and 95 % band against log N. Every approach appears as a labelled horizontal tick at its test MSE, coloured by cohort access (none / item marginals / 50 rows in context / full cohort). N\* is where the tick meets the curve, and the 2,000 cap is drawn explicitly.
  - (B) The same for representations: K_N similarity against N (from E11b), with hidden-state, embedding, judged and scoring-key kernels as ticks, which gives N_eq.
  - (C) The hybrid: ΔN against N for the X-cal_N candidates (H16), with ΔN_eff on the right axis.
- **Table 1 of results, "ledger".** One row per approach class. Columns: cohort access, Δ to P4, L share, C̃/C̃(P4), real − perm C̃, N\*₀ or cohort efficiency, N_eq, and evidence status (confirmatory IPIP-5 / exploratory IPIP-4 / descriptive).
- **Three tiers of claims.** Part I is the confirmatory core (H1–H3, H10–H12). Part II is the exchange rates (H4 confirmatory for R5; H14–H16; N_eq). Part III is "what scale and modality buy": H17, H18 and E11f condensed to about 600 words, with Table 7, the glyph details and Plato's Key moved to a supplement.
- **A glossary box** in S3. Drop internal codes (V-M2-lite, E11f, R7, v3.18) from the main text and keep them in the methods appendix. Translate the figure labels into English (already noted in the S4 header).

**7. The psychologist reader needs anchors that are currently missing.**
*Where:* S1, S3.5, S4.1, S6.3.
*Why it matters and what to add:*
- **Link L/D/C to the person-perception accuracy literature.** The level/deviation split and the pairing contrast are close relatives of Cronbach's (1955, *Psychological Bulletin*) components of accuracy: elevation and stereotype accuracy versus differential accuracy. They also map onto normative versus distinctive profile accuracy (Furr 2008, *Journal of Personality*; Biesanz 2010, *Multivariate Behavioral Research*). Naming this lineage makes the instruments legible to personality psychologists and pre-empts "reinvented wheel" objections. C̃ can then be introduced as distinctive accuracy with response style held fixed.
- **Interpretable effect sizes.** MSE values of 1.31–1.40 on a 1–5 scale mean little to most readers. Report RMSE, per-item r(pred, obs), and the r between predicted and observed Conscientiousness scale scores for P1, P4 and the best language-model approach. Also report the share of variance beyond the item mean that ridge explains. By my reading of Table 5 it is about 6 % (0.086/1.40), and every language-model gap is a fraction of that slice. Readers should see this upfront.
- **A reliability ceiling.** Item-level retest reliability bounds what any predictor can achieve; Ahn et al.'s 58 % retest recovery is the natural reference. One sentence and a number would help.
- **Sample description.** Give age, gender, country and the share of native English speakers in IPIP-4 and IPIP-5, from aggregates only. Give subgroup MSE for at least country groups and English as first language. Hosted models read English items, and the archive is international (see TRIPOD+AI below).
- **Task choice.** Predicting one Big-Five domain from two others is near the floor by design, because the domains are built to be roughly orthogonal. Say so, and say what it implies for generality. A within-domain holdout (C items from other C items) is the natural next test and could use the IPIP-5 reserve under a new plan.

**8. Preregistration transparency in S3 lags behind the amendments that the results depend on.**
*Where:* S3 intro ("a base version (v3) and eight amendments"); S3.8 (the timeline stops at v3.7); S6.4.
*Why it matters:* S4–S6 rest on v3.8–v3.18: E11, the image channels, H14–H16, H17, H18, E11f, the glyphs and auto-9B-full. Two of these were written after IPIP-4 results had been seen:
- v3.14, which changed H16's calibration after a dry run on IPIP-4;
- v3.17, which scored all 1,600 after seeing the first 400.

Both are disclosed in their own files. S3.8, however, does not list them, so a reader of the paper cannot reconstruct what was fixed when.

Amendment v3.1 also says that the SHA-256 digests of the plans and manifests are written to OSF or AsPredicted "when the plan is registered" in an external registry. S3 does not say whether this happened. The seal's credibility currently rests on git history.
*Suggested resolution:*
- Expand S3.8 into a table with one row per amendment: version, date and time, what changed, what had been seen on IPIP-4, and whether IPIP-5 was untouched. Put "after seeing IPIP-4" flags on v3.4 (S1p), v3.14 and v3.17.
- Before unsealing, deposit the plan hashes, the predictions-manifest hash and the 1,600 × 10 target commitment in a public, time-stamped registry, and cite it in S3.1.
- Add [IF INSUFFICIENT PRECISION] branches to S6. Every hypothesis has three outcomes, and H11b is already "insufficient precision / not robust to duplicates" on IPIP-4.

## Minor Issues

1. **S4.2, "Real against permuted histories".** The quoted intervals (e.g. 9B: 0.0626 [0.0547, 0.0704]) are the "decomposition" intervals from `adapter-identity-t5-ipip4.md` (l. 254–257). The registered H11c code in the dry run gives [0.0498, 0.0756]. The S4 header says intervals come from the dry run, so use the dry-run intervals everywhere and keep one method.
2. **S4.7.** "Complete blocks covered … 31 for glm-5.2" is outdated. Dry run 0612b and the log entry at 06:40 show 200 for all four models. Cite 0612b; it has the same code hash and the same verdicts.
3. **S4.5.** The E11 rank correlation with C̃ is −0.54 (n = 14, 13 distinct kernels). "Only weakly related" undersells a moderate correlation in the *unexpected* direction: kernels closer to the human kernel go with less pairing. Say so.
4. **S4.5 and S6.2, the hosted kernel series.** mknn5 is flat (ρ = 0.45 [−0.80, 0.95]), but CKA gives ρ = 0.8, significant under the person bootstrap but not the item bootstrap (log, 06:30). mknn5 is the registered metric. Still, mention CKA in one clause so the plateau is not read as metric-independent.
5. **S4.6, V-M2-lite.** "Gemma-4-31B returned no valid distribution for 2 020 of the picture answers": give the denominator, and use one number format (S6.4 writes 2,020). Qwen's picture channel has k = 0.47, meaning strongly exaggerated predictions; worth one clause.
6. **S4.3 (H16).** The dry-run table lists N_x = 2 for T1, although T1 never beats the envelope. Define the convention for "never crosses" (e.g. "N_x not reached"), or the number will be misread.
7. **S4.1.** T0 borrows cohort moments, so its N\* is not "text worth ten people". S6.1 says "the item-text methods … are worth about ten people". Restrict this to H9-a/b, or give T0's N\* separately (see Major 1).
8. **S6.1 ¶3, S4.3.** "The registered expectation that N\* ≤ 50…": in v3.10 this is the *author's forecast* for all X. The *hypothesis* (H4) covers R5 only. Use "forecast" for non-R5 X.
9. **S3.1.** Give the participant flow: 25,218 drawn → 14,893 eligible, split by reason (IPC ≠ 1 vs incomplete). Do the same for IPIP-5 (9,920 → 5,917).
10. **S3.4.** Give exact API model identifiers, provider, and the dates of the calls for the four hosted models, and the full prompt templates (appendix). The T5 "series" mixes Qwen3.5 (2B/4B/9B) with Qwen3.6-27B. Say this where H17 treats it as a size ladder.
11. **Table 6.** Steps for T1 and R3 are still "[TODO]". The unanalysed C̃̄ = 0.0167 of 27B-perm ([TODO] in S4.2) deserves one hypothesis, e.g. residual within-key structure that the permutation preserves, or 800-person noise.
12. **Citations: [CHECK] markers.** Argyle et al. 2023 has no .bib key. Kim & Lee (arXiv 2305.09620) has no key. Park et al. needs the v1/v4 decision. Holtdirk 2025 and Tan 2024 are flagged "abstract only".
13. **Citations: GEMS framing.** The framing of GEMS (suh2026graph) is partly off; see the spot-check below. This matters substantively, because the paper's central finding is an *ally*: a non-LLM graph model matches the best fine-tuned LLMs.
14. **Citations: the LeCun position.** It is attributed to dawid2024lecun. The plan (v3.12) sources it to LeCun 2022, which is already in the .bib as `lecun2022path` but is uncited; see the spot-check.
15. **The audit is incomplete.** `references-preprint-v3-audit.md` covers 24 of the 32 .bib keys. The PRH/JEPA block (dawid2024lecun, assran2023ijepa, cheng2026platoskey, murphy2026jacobian, balestriero2026jepaprh, koepke2026platocave, doshi2026platonictheory, lecun2022path) has only in-file notes. The audit is also metadata-only by its own statement, so claim-level checks rely on `novelty-review.md` and `gap.md`, and these disagree in one place (Ahn; see the spot-check). cheng2026platoskey is a blog post; label it as grey literature.
16. **S3 citation style.** S3 uses "[Author year]"; S1, S2, S4 and S6 use [@key]. Harmonise them, as already noted in the S4 header.

## Editorial

- **Title.** The v3.10 working title is good. Consider a subtitle that states the answer once it is known, e.g. "*…: a few people for prompted models, the training cohort for fine-tuned ones*".
- **Codes in the main text.** Use one name per object in the main text (e.g. "fine-tuned reader" rather than T5/R3/auto-9B/hp-9B). Keep the codes in tables and the appendix.
- **Sentence length in S4.6.** "Which render (v3.18)" and "Plato's key" each run past 200 words with nested parentheticals. Split each into a two-sentence result and a one-sentence caveat.
- **"The author" / "the author's forecast".** It appears about 8 times. In a single-author preprint, "our forecast" reads more naturally and avoids sounding like a third party.
- **Sign conventions.** Keep "Δ > 0 = worse than P4" visible in every table caption. Write "N_eq" and "N\*" the same way in every section.
- **S6.5, last sentence.** It is a pre-written conclusion ("worth between five people and the cohort it was trained on"). Mark it [S5] so it is revisited after unsealing.
- **Abstract (S0).** Plan it now around the ledger: one sentence each for the design, the confirmatory verdict, the two currencies (N\*₀ and incremental), and the boundary results (representations, pictures).

## Methodological Assessment (vs TRIPOD items that apply)

The standard used is TRIPOD (2015). TRIPOD+AI (Collins et al. 2024, *BMJ* 385:e078378) is the better template for machine-learning and LLM predictors, and I recommend citing and following it.

| TRIPOD / TRIPOD+AI item | Status | Comment |
|---|---|---|
| Title/abstract (1–2) | Pending | Abstract waits on S5; see Editorial. |
| Background, objectives (3) | Met | S1 is clear; the gap is well positioned against Ahn, Holtdirk, GEMS and Abdurahman. |
| Source of data, dates (4) | Met | Archive release, lotteries and seeds are given (S3.1). |
| Participants, eligibility (5) | Partly | Filters are stated. Flow counts by exclusion reason and demographics are missing (Minor 9; Major 7). |
| Outcome (6) | Met | 10 C items, 1–5, averaged over two histories. |
| Predictors (7) | Met | The 20 answers + item text + cohort, identical across X. |
| Sample size (8) | Partly | No formal justification. The synthetic calibration (E1) supplies power for C and S1p; say so explicitly. |
| Missing data (9) | Partly | Complete cases only. State the count and argue ignorability (or not). |
| Analysis: model building (10a–d) | Met | Rivals, recipes and reading formats are fixed in advance; deviations are logged. The actual recipes come from trainer logs (good practice). |
| Performance measures (10d) | Met / improve | MSE, L/D, C̃, S1p. In TRIPOD terms, L is calibration-in-the-large and k (SD ratio) is the inverse calibration slope. Name them so. Add per-item r and scale-score r (Major 7). |
| Model updating (10e, 17) | Met | H16 recalibration is TRIPOD "updating". Report ΔN_eff (Major 1). |
| Risk groups / fairness (TRIPOD+AI 12, 26) | Missing | No subgroup performance. Relevant because hosted models read English items in an international sample. |
| Development vs validation (12) | Met (strong) | Open IPIP-4 is exploration; sealed IPIP-5 is a separate lottery with split loaders and a hash commitment. |
| Participant flow and characteristics (13–14) | Missing | Add a flow diagram and Table 0. |
| Model specification (15) | Partly | Prompts, API versions and dates are needed (Minor 10). Adapter weight hashes are recorded (log 17:10); say so in the paper. |
| Performance with uncertainty (16) | Met | Paired person bootstrap and influence intervals. Make interval methods consistent (Minor 1). |
| Limitations (18) | Met | S6.4 is candid (public archive, one instrument, four-point series, cutoff). |
| Interpretation (19) | Partly | Some over-reach in S6.2 on representations (Major 4) and the judged kernel (Major 5). |
| Registration, protocol (TRIPOD+AI 18e) | Partly | The plan and amendments exist, but the external timestamp is unstated and S3.8 is outdated (Major 8). |
| Code/data availability (TRIPOD+AI 18f) | Missing | Add a statement. The archive is public; give the code hash (`7834b850e21c…`) and the repository. |
| Funding/conflicts (22) | Missing | Add (platform credits, GPU rental). |

## Falsification Test

**What the manuscript does well.** It engages with its own refutations instead of explaining them away:
- **H3.** The outline's central thesis (model pairing lies "inside ridge's regularisation path") is reported as refuted on IPIP-4: T5-9B S1p +0.0206 [+0.0027, +0.0386], Holm p = 0.037, with neither placebo gate firing. The outline was amended accordingly. The paper also shows that boosted trees are outside the path too (+0.0152), which points to non-linear structure in the cohort rather than outside knowledge, and that stacking adds −0.0001. That is exactly the right follow-up.
- **H16.** The author predicted confirmation with N_x ≤ 20. It reads "refuted" for T1, and the T5 rows are correctly excluded under v3.14, because those readers saw the calibration people.
- **E11.** Both P2 (N_eq ≤ 50) and P3 (real shifts the kernel more than perm) failed, and both are reported.
- **H17.** The author predicted (ii); the series gives (iii) for pairing × level and a combination outside the rule for the kernel. It is reported as such.
- **v3.18.** The author's forecast (bars > glyphs) failed, and the face-versus-bars forecast in V-M2-lite failed.
- **Instrument defects.** Defects found by calibration are disclosed together with the original registered criteria (S3.6, S4.3 "Other dry-run readings").

**Where the engagement can be tightened.**
1. **H17.** "Structure diverges" is a post-hoc label for a combination the v3.12 rule does not cover. Keep the registered wording verbatim ("outside the registered reading rule") and present "diverges" as the authors' description. With n = 4, the person bootstrap of Spearman's ρ is close to degenerate: the interval [0.00, 0.80] for ρ = 0.80 shows this. Say plainly that H17 cannot discriminate PRH from the LeCun position with these data.
2. **S1p and the new negative control.** Both were chosen after seeing IPIP-4 and IPIP-1 values (S3.8, disclosed). The H3 refutation shows the change did not favour the author's thesis. Say that explicitly, because it strengthens the disclosure.
3. **S6 branches.** S6 uses [IF CONFIRMED]/[IF NOT] for hypotheses that have *three* registered outcomes. Add [IF INSUFFICIENT PRECISION] text now for H11b, H12a–c (R5-icl on 400 against the fallback of 800) and H4, whose middle band of 51–200 is "not distinguished".
4. **Scenario rules.** The scenario rules (G, H, D′) should appear in S6 as the decision tree they are. The reader should see, before S5, which outcome turns the paper into "where language models add to the cohort" and that this triggers external replication (100NP, HEXACO).
5. **v3.17.** Auto-9B-full was scored after the favourable first 400. The paper handles this well: the full-sample result is less favourable (+0.0092 [+0.0002, +0.0180]) and is reported as such. Keep the sentence "The first 400 favoured it."

## Spot-checks (numbers; citations)

**Numbers (S4/S6 against result files)**

| # | Claim and location | Source checked | Verdict |
|---|---|---|---|
| N1 | H3: T5-9B S1p +0.0206 [+0.0027, +0.0386], Holm p = 0.037; placebos α = 100 +0.0079, α = 1,000 −0.0045 (S4.3 "Other dry-run readings"; S6.4) | `adapter-identity-confirm5-ipip4-dryrun-0612.md`, H3 table | **Match.** |
| N2 | 9B real − perm C̃̄ = 0.0626 [0.0547, 0.0704]; also 2B/4B/27B (S4.2 ¶3) | `adapter-identity-t5-ipip4.md` l. 254–257 ("decomposition"); dry run H11c gives 0.0626 [0.0498, 0.0756] | **Partial.** The points match; the intervals come from a method other than the registered one (Minor 1). |
| N3 | Judged kernels mknn5 0.784–0.788; Qwen3.5-397B N_eq 180/141/129; N_eq 94–187 (S4.5; S6.2) | `e11-platonic-kernel.md` rows for R5:* | **Match.** These are interpolated values; the grid value is 200 (100 for Gemma CKA) (Major 5). |
| N4 | H17: C̃̄/C̃̄(P4) 0.591/0.492/0.681/0.871, ρ = 0.80 [0.00, 0.80], p = 0.333; kernel shares 0.286/0.254/0.268/0.246, ρ = −0.80 [−0.80, −0.40], item bootstrap [−1.00, 0.80] (S4.5) | `h17-prh-vs-lecun.md` tables (rows t5-2b…27b; ρ table) | **Match.** |
| N5 | Prompted hosted models on 200: Qwen/Gemma Δ +0.280 [0.193, 0.370] / +0.298 [0.231, 0.370]; vs P1 +0.184/+0.202; L 0.124 [0.059, 0.189] / 0.211 [0.163, 0.259]; Qwen bars +2.562, L 1.478 (S6.1 ¶3; S4.6) | `v39-images.json` → `analysis/models/*/channels/{text,img}` (L from `L_D_r7_literal`) | **Match.** Omitted and informative: Qwen D = +0.060 [0.011, 0.108]; C̃ ≈ 0 for both (Major 3). |
| N6 | E11f: own-reader gain ≤ 0.014; Qwen mid 0.010 [0.001, 0.018]; I-JEPA 0.014 [0.003, 0.025]; history shares 0.60/0.49/0.28 (S4.6; S6.2) | `e11f-platos-key.md` | **Match.** Interpretation needs a raw-answer reference (Major 4). |
| N7 | Cohort envelope 1.4534 (N = 20), 1.4244 (N = 50), 1.4014 (N = 200) (S4.3; S6.1) | dry-run JSON, `verdicts/H16/X/*/curve/*/median_mse_envelope` | **Match.** |
| N8 | "complete blocks covered 200 people for qwen3.5-397b and gemma-4-31b-it and 31 for glm-5.2" (S4.7) | log 2026-12-06 06:40; dry run 0612b | **Outdated.** All four now have 200 (Minor 2). |

**Citations (claim against source, via the .bib, the audit and the project's full-text notes)**

| # | Key and claim | What the source notes say | Verdict |
|---|---|---|---|
| C1 | `ahn2026itemmean` (S1 ¶2): ridge on other participants is "stronger still", explicitly "a reference, not a competitor on the same information"; also: item mean beats LLMs in all four data sets; 8.5×; 58 %; ≈ 10 % (S2) | `reviews/2026-12-04-gap.md` l. 89 gives ridge 15.35 % vs LLM 5.28 % and the quote. The later full-text recheck (`novelty-review.md` l. 13) says the 15.35 % ridge figure was *not found*. Four data sets, 8.5×, 58 % and ≈ 10 % are confirmed there. | **Partly verified.** The sources conflict over the ridge comparison and the quote. Re-check both in the PDF (§2 "As a reference…", SI 1.1.7) before keeping them. |
| C2 | `suh2026graph` (S1 ¶1: "Pooled fine-tuning teaches a 7–8B model…"; ¶2: "GEMS finds fine-tuned 7–8B models ahead of matrix factorisation"; S2: "the amortised reader of the GEMS class") | `novelty-review.md` §2.2: GEMS is a *graph neural network* over people–option graphs that is comparable to the best LLM methods at ~100× less compute (Twin: GEMS 66.62 %, best LLM 66.36 %, MF 62.77 %; 40 % visible). | **Numbers match; the framing does not.** GEMS is the non-LLM alternative, not the fine-tuned LLM. Re-attribute the LLM numbers to "the LLM baselines in Suh et al." and present GEMS's own result as converging evidence for the thesis. |
| C3 | `dawid2024lecun` for "a text-trained model receives only the part of the world that language expresses, and scale does not repair this" (S1 ¶5; S2 ¶5; S6.2) | Plan v3.12 sources this to LeCun 2022, *A Path Towards Autonomous Machine Intelligence*. The .bib has `lecun2022path`, uncited; the log says it was verified by metadata only. Dawid & LeCun 2024 is a tutorial on latent-variable energy-based models. The conditional-PRH formulation the paper uses (v3.16) is from `balestriero2026jepaprh`. | **Mismatch of attribution.** Cite `lecun2022path` for the position and `balestriero2026jepaprh` for the "good views / bad views" formulation. Keep `dawid2024lecun` only for EBM/JEPA background. This resolves the S1 [CHECK]. |

(An extra check, not in the table: `holtdirk2026imputation`. "84 configurations, six open LLMs, at best competitive, lower coverage, two to three orders of magnitude more compute" matches `gap.md` l. 99–106 and the audit's abstract check.)

## Overall recommendation (constructive)

**Revise before unsealing; the core design is sound.** Five things will make the confirmatory section land and the title claim hold. They are all cheap, all use open data, and none needs a new API call:
- a v3.19 amendment that fixes the two-currency reporting (N\*₀ and ΔN_eff) and the envelope sensitivity (Majors 1–2);
- the raw-answer reference for E11f and the ceiling-normalised E11e (Major 4);
- the scoring-key kernel baseline (Major 5);
- moving the existing 200-person R5 text-channel results into S4.7 (Major 3);
- an expanded registration timeline with an external timestamp (Major 8).

The exchange-rate map figure and the ledger table (Major 6), plus the psychometric anchors (Major 7), will turn a very rigorous lab record into a paper that both personality psychologists and ML evaluators can read in one sitting.
