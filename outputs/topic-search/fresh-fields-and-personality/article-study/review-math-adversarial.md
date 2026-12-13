---
title: "Adversarial review of the mathematical account (Sections 3.10-3.12, Appendix E)"
reviewer: "Peer-reviewer subagent (adversarial role)"
role: adversarial
date: 2026-12-13
manuscript: "Text vs cohort, preprint v3: main-paper.md sections 3.10-3.12; preprint-v3-appendix-E-math.md"
reporting_standard: "Statistical-reporting checklist for ML/stats venues (NeurIPS/ICML reproducibility checklist; JASA/JRSS-A reproducibility); pre-registration standard (sealed confirmatory test); DH-style computational reproducibility"
files_reviewed:
  - /Users/fufig/Documents/Codex/2026-12-01/b/adaption-handoff/work/text-vs-cohort-public/outputs/topic-search/fresh-fields-and-personality/article-study/manuscript/main-paper.md (L280-L394)
  - /Users/fufig/Documents/Codex/2026-12-01/b/adaption-handoff/work/text-vs-cohort-public/outputs/topic-search/fresh-fields-and-personality/article-study/manuscript/preprint-v3-appendix-E-math.md (L1-L348)
  - error_ledger.py, ledger_summary.py, anes_v355.py, shared_bias.py, group_vs_marginal.py, survey_laws.py, survey_methods.py, nstar_law.py, prior_geometry.py, lora_weights_all.py and their JSON outputs; input/ideas/text-vs-cohort-plan-v3.55.md
---

Line references: `MP:Lnnn` = main-paper.md, `E:Lnnn` = preprint-v3-appendix-E-math.md. Code and JSON paths are relative to `.../article-study/`.
Re-analyses I ran myself (read-only, nothing in the repo edited) are labelled **[recomputed]**; the scripts are in the session scratchpad (`rev_checks.py`, `rev_v355.py`) and use the same loaders as `error_ledger.py` and `anes_v355.py`.

## Summary

The identities in E.0 are almost all algebraically correct. The account built on them is not. The two quantities read as "conservatism", the population slope a and the evidence weight β, are both slopes of the forecast regressed on a better-informed quantity (the outcome, or the reference). Any calibrated forecaster that has less information than the regressor will show slopes below one. So H74 and H75 cannot tell "conservative" apart from "less informed". H77 is an exact algebraic identity of arithmetic averaging, and H76 and H78 follow largely from Jensen's inequality and from the shared compression. When the statistic that does diagnose under-reaction is used (the Mincer-Zarnowitz/calibration direction: outcome regressed on forecast), the result is the opposite of the headline: single models over-react to the person (b < 1), and the population-level calibration slopes are scattered around 1 (0.45-1.32 in v3.55). The person-level MSE split is Theil's (1966) decomposition and Murphy's (1988) skill-score decomposition. Neither is cited. I verified 30+ numbers against the JSON. Almost all match. I found one factual error ("five of seven" blocks), one definitional inconsistency (a = 0.48 vs 0.61 on IPIP-NEO), and one apples-to-oranges "exact" match (N\* 84 vs 84).

## Major Issues

### 1. Regression direction: a < 1 and β < 1 do not measure conservatism (fatal to the headline of 3.11-3.12)

- **Definitions.** a is the slope of μ_F on μ_Y (MP:L318; `error_ledger.py` L44; `anes_v355.py` L109). β is the slope of D_F on D_R (MP:L325; `anes_v355.py` L110). Both regress the *forecast* on a *more informed* variable.
- **Why a < 1 says nothing about conservatism.** Take any calibrated forecaster, F = E[Y | S]. Then Cov(F, Y) = Var F ≤ Var Y, so the slope of F on Y is ≤ 1, with equality only when it is omniscient. This is the regression effect behind the simultaneous over- and underconfidence of Erev, Wallsten and Budescu (1994), which the paper cites (MP:L329) but does not apply. It is also the likelihood-base-rate vs calibration-refinement factorisation of Murphy and Winkler (1987), and the "regression artefact" critique of Juslin, Winman and Olsson (2000).
- **β < 1 is exactly what Bayes predicts for a less-informed reader.** This follows from the paper's own Proposition 2 (E:L19-L23). Let a Bayesian reader see a garbling S of the reference's information, F = E[R | S]. Then β = Var F / Var R ≤ 1, η = F − βR satisfies both orthogonality conditions, V_η = β(1 − β)V_R, and **b = 1 exactly**. The rational less-informed reader therefore sits on the boundary of Proposition 2 with β < 1. The claim "a reader that uses the reference's information in Bayes' way has a = β = 1" (MP:L325) holds only for a reader that *has* the reference's information. The models never see the cohort, so they cannot "neglect" or "under-weight" a base rate they do not possess. The Grether (1980) analogy fails for the same reason: in Grether the regressors are stimuli shown to the subject.
- **Under Prop. 2, β is a function of accuracy and calibration.** With a calibrated reference and Cov(η, D_Y) = 0, β = (ρ²/ρ_R²)/b. So "β < 1 in 51 of 52" (MP:L344) is mostly "the model is less accurate than COH" (S > 0, Table 6) divided by a b near 1. **[recomputed]** (ρ²/ρ_R²)/b tracks β closely in every block (e.g. v344 DeepSeek 0.25 vs β 0.23; v352 Qwen-397B 0.95 vs 0.78).
- **The correct test.** Regress the outcome on the forecast. At the person level that slope is b, and single models have b < 1 in 52 of 61: they *over*-react relative to their own information. At the population level it is the slope of μ_Y on μ_F. **[recomputed]** This slope exceeds 1 for only 31 of 53 single-model opinion blocks: v333 4/4, v344 8/9, v346 1/4, v351 3/9, v352 3/9, v341 9/9, v353 3/9. In the sealed v3.55 run it is 0.45-1.32 with median 0.98, and above 1 for 4 of 9 models (DeepSeek 1.32, GLM-5.3-Flash 1.28, GLM-5.2 1.03, Qwen-SEA-LION 1.00). Qwen3.8-27B has the lowest a (0.18) and also the lowest reverse slope (0.45), so at the population level it is *over*-dispersed relative to its own information.
- **Consequence.** "Uniformly conservative, under-reacting to both the population and the person" (MP:L344) is not supported. What the data support is "less informed than COH, compressed toward uniform in absolute terms, and noisy (over-dispersed) at the person level". The vision-rater row of Table 7 (a = 0.39-0.41, b = 1.04-1.14, labelled "conservative"; MP:L370, E:L133) is the cleanest example of a calibrated but uninformed reader.

### 2. The "reader model" is a reparametrisation; predictions (i)-(ii) are not predictions, (iii) is Jensen's inequality

- D_F = βD_R + η with β the OLS coefficient makes Cov(η, D_R) = 0 hold by construction, for *any* forecast. The only empirical content of Proposition 2 is Cov(η, D_Y) = 0 together with a calibrated reference (E:L19).
- **Both assumptions fail in the authors' data.** Under them, Cov(D_F, D_Y)/Cov(D_R, D_Y) should equal β. **[recomputed]** It exceeds β in 43 of 44 opinion model-blocks (by 0.02-0.14), and by 0.08-0.15 for all nine models in v3.55. So η is positively correlated with the answer: the "noise" contains signal. The reference is also not calibrated: COH b = 0.87-1.05 (`error-ledger-*.json`), RIDGE400 1.10, and the Twin-2K retest b = 0.54 even though E:L346 calls it "the calibrated reader".
- **Predictions (i) and (ii) (MP:L329).** "a < 1 and β < 1" and "single b < 1" are not implied by the model. Proposition 2 allows any b, depending on V_η.
- **Prediction (iii).** For an arithmetic ensemble, the level error is linear in the forecasts and OLS slopes are linear in the response, so **a_ens = mean(a_m) exactly**. Hence C_ens = (1 − ā)² Σ(d − d̄)² ≤ mean C_m. This is an identity, not a behavioural finding. Likewise K_ens = mean K_m and V_ens ≤ mean V_m, so b_ens ≥ ΣK_m / ΣV_m (a V-weighted mean of the b_m). Averaging any imperfectly correlated forecasts raises b.
- **Prior literature on ensemble timidity.** Ranjan and Gneiting (2010) proved that linear pools of calibrated forecasts are under-dispersed. This is the extremising literature (Baron et al. 2014; Satopää et al. 2014; Hora 2004). The "timid" ensemble in v3.55 (b = 1.11; MP:L394) is therefore predicted equally by perfectly Bayesian members, and is not evidence of member conservatism.
- **"B falls" is not implied by Corollary 3 and is false in the data.** As b_M → 1/β > 1, B = V(1 − b)² can grow. On IPIP-NEO the ensemble B is **2.53×** the median single B (`error-ledger-summary.json`, `ens_B_over_median_B` = 2.527). Yet MP:L344 says "All three predictions hold".

### 3. The registered test v3.55 is largely non-severe (task 4)

| Hyp. | What the rule can detect | Assessment |
|---|---|---|
| H74 (a upper CI < 1) | Any calibrated, imperfect forecaster passes (Issue 1). Prior data: 61/61 a < 1. | Near-tautological. Rival "calibrated, less informed" predicts the same. |
| H75 (β upper CI < 1) | β ≈ (ρ²/ρ_R²)/b. Passes whenever the model is clearly worse than COH and b is not tiny. | Near-tautological given S > 0 in all prior blocks. |
| H76 (b_ens ≥ med b; B_ens ≤ ½ med B) | First clause almost guaranteed by Jensen. Second clause is the only part that could fail, and it did fail on IPIP-NEO. | Weak. |
| H77 (C_ens ≥ 0.8 med C) | **Exact identity**: ratio = ((1 − ā)/(1 − ã))². Verified: v3.55 ā = 0.3999 = a_ens, ã = 0.4089, predicted ratio 1.0310 = reported 1.0310 (`anes-v355-results.json`). Fails only if mean a exceeds median a by about 0.06. | Tautological. Must be withdrawn as a hypothesis. |
| H78 (median r of level errors > 0.5) | r = (a − 1)(d − d̄) + e contains the common regressor d. Shared compression alone induces correlation. **[recomputed]** median r of the residual e: 0.72 (v3.55; vs 0.89 reported); 0.44-0.72 in the opened blocks (vs 0.55-0.85). | Partly mechanical. Registered on the wrong quantity. |
| H79 (structure ratio > level ratio for ≥ T − 2) | Driven by dividing by COH's group slope (0.60 in v3.55; 0.58-0.77 elsewhere). That slope is attenuated by sampling noise in cells of ≥ 15 people. **[recomputed]** Raw model group slopes are *below* raw marginal slopes in v333 (0.51 vs 0.75), v346 (0.60 vs 0.69) and v352 (0.58 vs 0.76) (`group-vs-marginal-*.json`). | Depends on normalisation. Defensible, but must be stated. |
| H80 (larger a in ≥ 3 of 4 families) | P(≥ 3 of 4 \| null) = 5/16 = 0.31. With 3 families, 2/3 passes (P = 0.5). The SEA-LION "pair" is two architectures. | Very weak. Item-resampled intervals overlap (below). |

- **Inference unit.** CIs bootstrap the 800 people only, with the 12 items held fixed (`anes_v355.py` L135-L136). A claim about "how these models read survey respondents" generalises over items. **[recomputed]** With an item bootstrap, the CI for a widens 5-10× (Qwen3.8-27B [−0.02, 0.40]; GLM-5.2 [0.43, 0.71]; GLM-5.3-Flash [0.36, 0.58]). H74 still passes, but the H80 contrasts are not resolved.
- **Independence.** Same nine models, same persona template, same 800 test people as v3.41/v3.53. Only the items are new.
- **No competing hypothesis.** No rival with different predictions (e.g. "calibrated less-informed readers + linear pooling") and no quantitative prediction (e.g. b_ens computed from Corollary 3 with r_η estimated out of block). Severity in Mayo's sense is low.
- **What is non-trivial in v3.55.** b < 1 for 8/9 single models (genuine person-level over-dispersion) and B_ens ≤ ½ median B. The sentence "a confirmed description of how these language models read survey respondents" (MP:L394) overclaims.
- **What is clean.** Process integrity: the plan was committed (71bd3c2, 16:28) before the manifest (49995de, 17:53) and the result (c6f6def, 17:54) in the private repository. The public worktree squashes all three into 6099ee0, so a reader of the public repo cannot verify the order.

### 4. Definitions of a are inconsistent and contaminated by option count

- **Two values for IPIP-NEO.** MP:L318 says "a is the population slope of Section 3.10". For IPIP-NEO, Section 3.10 reports 0.48 (`shared_bias.py`, 5-category share slope), while Table 6 reports 0.61 (`error_ledger.py`, 1-5 expected score).
- **Two level slopes in one test.** v3.55 uses two different slopes: a (with intercept, uncentred; H74, H80) and `marg_slope` (centred at 1/K, through the origin; H79). For Qwen-397B in v3.55 these are 0.40 vs 0.33.
- **Option-count floor.** With mixed numbers of options, regressing μ_F on μ_Y over pooled item-options gives a > 0 even for a uniform forecaster, because 1/K_j covaries with d across items. **[recomputed]** The uniform-forecaster a is 0.10 in v3.55 (K = 7,5,5,5,5,3,7,7,7,7,7,4), 0.065-0.22 in the mixed-K blocks, and 0 only in v344. Qwen3.8-27B's a = 0.18 in v3.55 is therefore barely above a forecaster that ignores the items.
- **O is identically zero.** For one-hot probability forecasts, Σ_k r_jk = 0 within each item, so r̄ = 0 and **O ≡ 0** in all seven opinion blocks. **[verified]** O = 1e-17 to 1e-21 in every `error-ledger-v3xx.json`. "O needs one number and transfers to any item" (MP:L323) is vacuous for opinion data. The O/C/I split there is really a C/I split.
- **Fix.** Use one within-item-centred definition, e.g. regress μ_F − 1/K_j on μ_Y − 1/K_j, or use logit-scale per-item effects.

### 5. Pooled b and β hide large per-item heterogeneity

- b = ΣK / ΣV is a V-weighted average of item slopes. **[recomputed]** Per-item b ranges widely within a model: v352 Gemma-26B −1.12 to 1.91; v3.55 DeepSeek −0.04 to 1.68; v3.55 Qwen-397B 0.40 to 1.10.
- "B needs one shrinkage factor" (MP:L323) is true by definition of B, but the substantive claim that boldness is a single model-level trait is not supported.
- E:L279 already shows the pooled/item gap for adapters: item slopes 1.14-1.81 vs pooled 0.82-0.95.

### 6. N\* "law" check is apples-to-oranges (MP:L358(1); E:L69)

- **What is compared.** "84 predicted against 84 observed" compares the law's *oracle* ceiling (O + C + I removed in-sample on the test people) with the *interpolated* N\* of a 50-person pilot from another pool.
- **What a consistent comparison gives.** Applying the same law to the pilot's own MSE gives 72.6 (GLM-5.2), 88.9 (Gemma-4-31B) and 75.4 (ensemble), against interpolated 84 / 108 / 88 (`nstar-law-ipipneo.json`, `N*_law_pilot50`).
- **What that means.** The pilot reaches less than the oracle (as it must), and the law under-predicts the interpolation at N ≈ 80-110 by 10-20 %. The two errors cancel, which produces the "exact" matches.
- **Consequence.** "The exchange rate is therefore not a free parameter" (E:L69) is unsupported. The check should be law-vs-law or interpolation-vs-interpolation, with uncertainty.

### 7. "Added information" and other in-sample quantities are not bias-corrected

- W(ρ²_RF − ρ_R²) (MP:L319; `error_ledger.py` L52) is an in-sample R² gain from one extra regressor, so it is ≥ 0 by construction.
- With about 800 people per item, the expected gain from a pure-noise regressor is of order W/n_eff, i.e. about 0.1 % of error. The GSS values of 0.05-0.38 % (Table 6) are within this envelope.
- The link to H70 (MP:L351) therefore rests on numbers indistinguishable from zero except in ANES (1.2 %) and IPIP-NEO (0.7 %). Cross-fitting is required.
- The same applies to "repairable share" and to B: oracle quantities estimated on the scored people (acknowledged in MP:L374, but not propagated into MP:L348 or E:L67).

### 8. The "identity holds to machine precision" check is circular (MP:L321)

- `error_ledger.py` L47-L49 computes `mse` from the same components (Σr² + W − 2Cv + V) and then asserts that it equals their sum. The raw mean of (F − Y)² is never computed.
- The identity is true, so no harm is done, but the text presents an algebraic tautology as an empirical verification.
- The person-level split (W(1 − ρ²) + V(1 − b)²) is Theil's (1966) bias/regression/disturbance decomposition and the conditional-bias term of Murphy's (1988) MSE skill-score decomposition. It is not "Murphy's 1973 vector partition taken one level further" (MP:L316): Murphy (1973) partitions by forecast-value bins into reliability, resolution and uncertainty.

### 9. Cross-channel "one reader model" equivocates on parameters (MP:L360-L372; E:L121-L143)

- **Different estimands under one name.** In text, β is a pooled projection on a reference's person deviations. In images, β is a ratio of log odds ratios between two groups against a population benchmark. For adapters it is relative to a ridge. For twins it is relative to a retest with b = 0.54.
- **Unstable image ratio.** The image β = 3.97 has a denominator equal to the NHANES Black-white obesity log OR. That denominator is small and measures a different construct (drawn "overweight or obese" vs measured obesity; E:L156), and the CI ignores benchmark uncertainty.
- **H37.** "The caricature ratio is the evidence weight β" (E:L89; MP:L358(4)) equates a marginal persona-swap effect (four models, raw observed group differences) with a pooled conditional projection (nine models). "Two independent designs agree" is not justified.
- **Selective twin range.** E:L346 and Table 7 give twin a as "0.89-1.35 for the persona prompts". `twin-ledger.json` contains 0.505 ("Persona Summary - JSON Persona") and 0.761 ("Demographics Only").

### 10. Weight-space claims are confounded by LoRA initialisation (MP:L372; E:L263-L275)

- **The pattern.** Standard r = 16 runs (real, rep, perm, bs) agree at cosine 0.85-0.95. auto-9b (r = 32) and hp-9b (r = 64) are near-orthogonal to them (0.04) and to each other (0.057; `lora-weights-all.json`).
- **The likely cause.** LoRA's A matrix moves little from its random initialisation, so ΔW ≈ B·A₀ lives in the row space of A₀ (Zhu et al. 2024, "Asymmetry in low-rank adapters"; Hayou et al. 2024). Runs with the same seed and rank share A₀. Runs with a different rank or seed have essentially independent 16-64-dimensional row spaces in d ≈ 4,000, so a cosine near 0 is expected whatever the function.
- **Consequences.**
  - "Function-equivalent solutions sit in nearly orthogonal directions ... the reader parameters, not the weights, are the invariant" is very likely an initialisation artefact.
  - The "run-to-run baseline" (real vs rep) is a single pair that may share the seed.
  - "Pairing excess 0.07 beyond run-to-run noise" has no noise estimate (n = 1 pair per size).
- **Fix.** Report seeds; compare in a subspace-invariant way (e.g. CKA on activations, or principal angles after projecting out A₀).

## Minor Issues

1. **Prop. 1 (E:L9-L17).** Correct. State that S = W(ρ_R² − ρ²) can be negative (a model better than the reference). State that "L_R" is not "the error the reference itself leaves" (MP:L321): the reference also has its own O, C, I and B. Its error is W(1 − ρ_R²) plus its own level and boldness terms.
2. **Prop. 2 (E:L19).** Correct as algebra. Add that b < 1 ⇔ V_η > β(1 − β)V_R needs β V_R > 0 for the "iff" reading to be meaningful. Add the Bayesian boundary case (b = 1, β < 1) explicitly; it is the key interpretive fact (Issue 1).
3. **Corollary 3 (E:L25-L29).**
   - Correct under its assumptions (common a and β, equicorrelated equal-variance noise, β > 0 for the 1/β limit).
   - The empirical β values within a block range 0.14-0.89 (v333), so the "share β" assumption is far from true. DeepSeek's β ≈ 0.15-0.4 in every block is an outlier.
   - State the stronger and simpler fact that a_ens = mean a_m and β_ens = mean β_m exactly. Verified for v3.55: β_ens 0.548 = mean β.
4. **Prop. 4 (E:L31-L33).** Correct but trivial. In `survey_methods.py` L62 the level-corrected gap is *set* to the model gap, so the "flat error" (E:L77) is by construction.
5. **Prop. 5 (E:L35-L39).** Correct. Fitting k at n = 50 and checking the shape at n = 100 and 200 tests only the textbook √(1/n + 1/(N − n)) form, applied to a mean *absolute* error (`survey_methods.py` L56: |·|.mean()). That is valid only under approximate normality. The 26/30 crossover agreement uses three coarse bins; 4 misses (verified in `survey-laws-v351.json`).
6. **Prop. 6 (E:L41-L43).** Correct. "Predicted with correlation 0.91" (MP:L358; E:L79) compares the formula with an implementation of the same estimator on the same data. This is a consistency check, not a law.
7. **Prop. 7 and the N_b heuristic (E:L45-L49, E:L83).** Correct geometry. "[Fisher]" at E:L49 is an unresolved citation placeholder. N_b compares an oracle κ\* with raw sample correlations, while the comparator is a CV-tuned ridge (acknowledged). Connect to shrinkage-target literature (Ledoit and Wolf 2004; Schäfer and Strimmer 2005).
8. **Prop. 8 / E.7 Prop. 3 (E:L51-L55, E:L145).**
   - The Gaussian lower bound I ≥ ½ log(σ²/m) requires Gaussian T and the population MSE m. It is applied to LOO estimates and to discrete targets ("H = 2.54 bits" for stated political views, E:L148), for which ½ log₂(1/(1 − R²)) is not a valid lower bound.
   - Estimates from a fixed predictor class are V-usable information (Xu et al. 2020), which provably *can* violate the DPI. That, not only chance, explains the two "violations" (E:L151).
9. **Prop. 9 (E:L57-L59).** Needs M − ΣT > L. The "repaired" M is an in-sample oracle (Issue 6).
10. **Prop. 10 (E:L61-L63).** b = ρ sd(Y)/sd(F) holds for any F, not only binary F; the label "hard answers" adds nothing to the math.
11. **E.7 Prop. 2 (E:L117).** The s + t − 1 multiplier is exact for risk differences only. On the log-odds scale used for β, non-differential misclassification attenuates by a non-constant factor.
12. **E.6 (E:L97).** Correct. The within-key shuffle is not "independent of the target" (acknowledged), so 2 tr(·) is an upper bound on the gain the design measures, not its value.
13. **Logit Grether (MP:L344).** "Both weights below one for all 44 model-blocks" is verified (`logit_g1_prior`, `logit_g2_evidence`). It inherits the regression-direction problem, because the regressors are COH quantities the model never saw.
14. **v3.55 gate (`anes_v355.py` L91).** Invalid parses are imputed as uniform: 19 for Gemma-26B, 15 for GLM-5.3-Flash. This mechanically lowers a slightly. It does not drive H80, but it should be disclosed with the results.
15. **Sign test (MP:L304).** p = 0.0053 verified, but 23 pairs share blocks and items. A permutation over blocks or a mixed model is needed.
16. **Table 5 rounding (MP:L294-L299).** Recomputed ratios differ by 0.01 in four cells (v333 level 0.78 vs 0.79; v344 structure 0.72 vs 0.71; v346 1.01 vs 1.02; v351 0.84/0.42 vs 0.85/0.43). Probably a median-of-ratios vs ratio-of-medians difference; state which.

## Editorial

- **MP:L344.** "Averaging removed the boldness in five of seven blocks (ensemble B 0-4 %...; 29 % and 76 % in the other two)" is wrong. The JSON gives 0.4 %, 3.5 %, 0.0004 % and 4.3 % (four blocks), 29 % (v344), 76 % (v351) and **253 % (IPIP-NEO)**. Rewrite as "four of seven; increased 2.5-fold on IPIP-NEO".
- **MP:L318.** Delete "(a is the population slope of Section 3.10)" or harmonise the definition (Issue 4).
- **E:L49.** "[Fisher]" is unresolved.
- **E:L178-L184.** A stray YAML front-matter block sits in the middle of the appendix. Remove it.
- **E:L346.** "the retest is the calibrated reader (... b = 0.54)" is self-contradictory.
- **Terminology.** Rename "conservatism" to "attenuation relative to the reference" unless the reverse-regression evidence is added.

## Methodological Assessment

| Criterion | Status |
|---|---|
| Estimand clearly defined | Partly. a has two definitions; β changes meaning across channels. |
| Proofs correct | Yes for E.0 Props 1-7, 9-10 and Corollary 3 under its stated assumptions. Prop 8's Gaussian bound is misapplied to discrete and LOO data. |
| Assumptions checked | No. Cov(η, D_Y) = 0 and the calibrated reference are violated in the authors' data (Issue 2). |
| Uncertainty quantification | People-only bootstrap; items treated as fixed; no multiplicity across H74-H80; no CIs on the ensemble ratios, N\* or the "added information". |
| In-sample vs out-of-sample | Ledger, B, "added info" and repairable share are in-sample oracles. |
| Pre-registration | Process clean (plan → manifest → result, verified in private git). Hypotheses are largely non-severe (Issue 3). |
| Rival models | None registered. A calibrated, less-informed rival predicts H74-H78. |
| Reproducibility | Code is compact and runs. Data paths are hard-coded to the private tree (`error_ledger.py` L73, `lora_weights_all.py` L13). The public worktree lacks the forecast `.npz` files, so the ledger cannot be re-run from the public repo. |

## Falsification Test

The pre-registered claim is "LMs are conservative (a < 1, β < 1), noisy (single b < 1), averaging removes noise but keeps compression".

- **What would falsify conservatism properly:** outcome-on-forecast slopes ≤ 1 at the population level, and b ≤ 1 at the person level, i.e. no under-reaction relative to the model's own forecast. **[recomputed]** Single-model b < 1 in 52/61 (opened) and 8/9 (v3.55). Population reverse slopes ≤ 1 in 22/53 opened blocks and 5/9 in v3.55. **By the diagnostic that can actually falsify it, the conservatism claim fails at the person level and is mixed at the population level.**
- **What would falsify "averaging keeps compression":** nothing short of mean a > median a + 0.06. The hypothesis is not falsifiable in practice (Issue 3, H77).
- **What would falsify "B falls":** B_ens > median B. This occurred on IPIP-NEO (2.53×) and was not reported as a failure (MP:L344).
- **Honest restatement the data support:** (1) LMs are much less informed than a cohort regression about both level and person. (2) Their forecasts are compressed toward uniform in absolute terms, and that compression is shared across models. (3) Single models are over-dispersed at the person level (b < 1), and averaging cures this, as it would for any imperfectly correlated forecasts. (4) Shared item-specific error remains after removing compression (residual r about 0.6-0.7).

## Discipline-Specific Check (computational reproducibility / DH-style)

- Numbers trace to scripts and JSON. I re-derived the Table 6, Table 8 and E.1-E.3 numbers from the stored JSON and recomputed several from raw forecasts using the authors' loaders.
- Hard-coded absolute paths (`/Users/fufig/...`) in `error_ledger.py` L73, `lora_weights_all.py` L13, and through `tree_decomp.py` relative ROOTs. The public worktree cannot reproduce the ledger (forecasts absent at `work/gss/*/forecasts.npz`).
- `exec` of a string-split of `tree_decomp.py` (`error_ledger.py` L20; `survey_laws.py` L12; `group_vs_marginal.py` L9-L10) is fragile and unreviewable. Factor the loader into a module.
- The public git history squashes plan, manifest and result into one commit (6099ee0), which defeats external verification of the sealing order. Keep the three commits public.

## Cited Evidence Audit (5 citations)

| Citation (where) | What the paper attributes | What the source says | Verdict |
|---|---|---|---|
| Murphy 1973, J. Appl. Meteor. 12:595 (MP:L316) | The level/person split is Murphy's vector partition "taken one level further". | Partitions the multi-category probability score into uncertainty, reliability and resolution by forecast-value classes; no population/individual split. | Loose. The appropriate antecedents are Theil (1966), Murphy (1988) and Yates (1982). |
| Grether 1980, QJE 95:537 (MP:L325) | a and β are Grether's weights on base rate and evidence; Bayes has both = 1. | Regression of subjects' log posterior odds on log prior odds and log likelihood ratio *presented to the subject*. | Misapplied: the regressors here (μ_Y, COH) are not given to the model (Issue 1). |
| Benjamin 2019, Handbook Behav. Econ. 2:69 (MP:L325) | Grether-regression framework; conservatism vs base-rate neglect. | Reviews exactly that, including the caveat that conservatism is defined relative to the information the subject has. | Supported, but the caveat contradicts the paper's use. |
| Erev, Wallsten and Budescu 1994, Psych. Rev. 101:519 (MP:L329) | Simultaneous over- and underconfidence arise from noise. | Yes, and crucially: the *same data* show over- or underconfidence depending on the conditioning direction of the analysis. | Supported in letter; its central lesson is ignored (Issue 1). |
| "Fisher" (E:L49) | Var of the sample correlation ≈ (1 − ρ²)²/N. | Correct asymptotic result (Fisher 1915/1921), but there is no bibliographic entry. | Unresolved citation. |

## Overclaims (task 5)

1. "uniformly conservative, under-reacting to both the population and the person" (MP:L344). Not supported (Issue 1).
2. "All three predictions hold" (MP:L344). (i) and (ii) are not predictions; "B falls" failed on IPIP-NEO.
3. "a confirmed description of how these language models read survey respondents" (MP:L394). Non-severe test; items fixed; no rival.
4. "exactly as Corollary 3 predicts" (MP:L394). Equally predicted by Bayesian members and linear pooling.
5. "The 'bold about individuals' reading ... is wrong in mechanism" (MP:L344). The mechanism is not identified: noise and over-reaction to noisy cues are observationally equivalent here.
6. "the ledger ... predicted the N\* that a 50-person pilot ... reached (84 against 84 ...)" (MP:L358; E:L69). Offsetting errors (Issue 6).
7. "Two independent designs agree that text models damp group evidence by about a third" (E:L89). Different estimands and models.
8. "One reader model, every channel" (MP:L360; Table 7). Parameters change meaning across channels (Issue 9).
9. "the reader parameters, not the weights, are the invariant" (MP:L372; E:L275). Likely a LoRA-initialisation artefact (Issue 10).
10. "The identity holds to machine precision for every predictor" (MP:L321). The check is circular (Issue 8).
11. "Laws that follow" (MP:L358). These are textbook identities (finite-population variance, PPI variance, projection) checked on the same data, not laws.

## Missing related work on the "conservatism + noise" account (task 5)

Required beyond Erev et al. 1994, Grether 1980 and Murphy 1973:

- **MSE/forecast decompositions.**
  - Theil, *Applied Economic Forecasting* (1966): bias/regression/disturbance, identical to the person part of Prop. 1.
  - Mincer and Zarnowitz (1969): forecast-on-outcome vs outcome-on-forecast efficiency regressions.
  - Murphy (1988, Mon. Wea. Rev.): MSE skill score = ρ² − (ρ − s_F/s_Y)² − bias², i.e. S and B.
  - Yates (1982, OBHP): covariance decomposition of the probability score (bias, slope, scatter).
  - Murphy and Winkler (1987, Mon. Wea. Rev.): the two factorisations, central to Issue 1.
  - Sanders (1963).
- **Regression artefacts in over/underconfidence.** Juslin, Winman and Olsson (2000, Psych. Rev.); Budescu, Erev and Wallsten (1997); Griffin and Tversky (1992, strength vs weight); Kahneman and Tversky (1973, non-regressive prediction); Dawes and Mulford (1996).
- **Conservatism proper.** Phillips and Edwards (1966); Edwards (1968). These define conservatism relative to the information *given* to the subject.
- **Forecast aggregation.**
  - Stone (1961); Genest and Zidek (1986).
  - Hora (2004).
  - Ranjan and Gneiting (2010, JRSS-B): linear pools are under-dispersed.
  - Gneiting, Balabdaoui and Raftery (2007): calibration and sharpness.
  - Baron et al. (2014, Decision Analysis); Satopää et al. (2014, IJF): extremising.
- **Recalibration.** Platt (1999); Guo et al. (2017): temperature scaling is the B repair; Kull et al. (2017/2019): beta calibration.
- **Measurement error.** Fuller (1987); Frost and Thompson (2000): regression dilution and its direction.
- **LLM survey simulation.** These are cited elsewhere in the paper (MP:L13, L15, L455) but must be engaged in 3.10-3.12, since they report compression/flattening:
  - Bisbee et al. (2024): reduced variance.
  - Dominguez-Olmedo et al. (2024): near-uniform responses after bias adjustment.
  - Wang, Morgenstern and Dickerson (2025): flattening of groups.
  - Santurkar et al. (2023).
  - Also add Tian et al. (2023) and Xiong et al. (2024) on verbalised-probability calibration.
- **Information estimation.** Xu et al. (2020, ICLR): V-usable information can violate the DPI. McAllester and Stratos (2020); Poole et al. (2019).
- **LoRA geometry.** Hu et al. (2021); Zhu et al. (2024, ICML) on A/B asymmetry; Hayou et al. (2024).

## Numbers checked against JSON (task 3)

| # | Claim (location) | JSON / recomputation | OK? |
|---|---|---|---|
| 1 | Table 6, all 8 rows: a, β, b, b_ens, B and C ratios, repairable, added (MP:L333-L340) | `error-ledger-summary.json` | Yes (all) |
| 2 | a median 0.59; β < 1 in 51/52 (median 0.65); b < 1 in 52/61 (MP:L344) | `ALL` block | Yes |
| 3 | Logit Grether both < 1 for all 44 model-blocks (MP:L344) | per-block `logit_g*` | Yes |
| 4 | "five of seven ... 0-4 %" (MP:L344) | four of seven; IPIP-NEO 2.53× | **No** |
| 5 | Repairable 31-84 %, median 61 % (MP:L348) | 0.306-0.836, median 0.610 | Yes |
| 6 | Compression 36 % of level error, Big Five (MP:L352) | `C_share_of_level` 0.359 | Yes |
| 7 | Personal LoRA β 1.12, b 0.20, B 67 %, level 22 %, S 12 % (MP:L353) | `ipip4.T1_personal_lora` | Yes |
| 8 | Text rules β 0.39-0.60, level about 60 %; T0 all S (MP:L354) | 0.391/0.598; 0.605/0.581; S 1.004 | Yes |
| 9 | H74 a 0.18-0.58, median 0.41; COH 1.01 (MP:L384) | `anes-v355-results.json` | Yes |
| 10 | H75 β 0.34-0.73, median 0.59 | same | Yes |
| 11 | H76 b 1.11 vs 0.84; B 0.0005 vs 0.0019 | same | Yes |
| 12 | H77 1.03; H78 0.89; H79 9/9; H80 pairs | same; H77 = identity (1.0310) | Yes (H77 tautological) |
| 13 | b < 1 for 8/9 in v3.55 (MP:L394) | DeepSeek 1.26 only | Yes |
| 14 | Section 3.10 slope medians 0.34-0.81, IPIP-NEO 0.48; cross-model r 0.55-0.85 (0.82) | `shared-bias-*.json` | Yes, but conflicts with Table 6 a = 0.61 |
| 15 | Table 5 ratios (MP:L294-L299) | recomputed | ±0.01 in four cells |
| 16 | Sign test 18/23 p ≈ 0.005 (MP:L304) | 0.0053 | Yes |
| 17 | Survey law within 2.2 % (median 1.3 %, 0.9 %), 26/30, PPI r 0.91, MAD 0.01, n_eff/n 1.01-1.10 (E:L77-L79) | `survey-laws-v35x.json` | Yes |
| 18 | Flat gap error 9.96 at n = 50 (E:L77) | `gap_level_err` 9.965 | Yes |
| 19 | N\* law L 0.832, κ 8.67, fit error 0.017; 38/41, 40/42; 84/84, 105/108, 88/88, 22/22, 23/23, 36/37, 61/55 (E:L69) | `nstar-law-ipipneo.json` | Yes numerically; misleading (Issue 6) |
| 20 | Prior geometry cos² 0.88, κ\* 0.70, sign 84 %, N_b 210; GSS 0.80/0.90/0.06, 47 %, 28 vs 26 (E:L85) | `prior-geometry-*.json` | Yes |
| 21 | LoRA weight cosines (all rows of E:L265-L273) and pairing excess 0.070/0.030/0.009, 0.019/0.028/0.007 (E:L275) | `lora-weights-all.json` | Yes |
| 22 | Image β 3.97 [1.95, 7.16]; offset −0.91 [−1.65, −0.40]; −2.24; +3.58; −4.5/−6.5; age a 0.01/0.04 (E:L125-L132) | `img-math-ratings.json` | Yes |
| 23 | Twin a "0.89-1.35" for persona prompts (E:L346) | includes 0.505 and 0.761 | **Selective** |
| 24 | Twin β 0.01-0.07, b −0.00 to 0.11; retest b 0.54 | `twin-ledger.json` | Yes |

## Novelty and rigour verdict (task 6)

- **Novelty: low for the mathematics.**
  - Prop. 1 is Theil/Murphy-1988/Yates.
  - Props. 4-7 and 9 are textbook facts (additive offset cancellation, finite-population variance, PPI++ variance, projection, solving a learning curve).
  - Prop. 2 and Corollary 3 reparametrise an OLS projection and restate the known under-dispersion of linear pools.
  - The empirical regularities (compressed LM survey distributions, shared errors, ensembles better calibrated) are documented in Bisbee et al. 2024, Dominguez-Olmedo et al. 2024 and the aggregation literature.
  - What is new and valuable: the scale and sealing discipline of the evaluation; the per-term repair map; the residual shared item error after removing compression; and the cross-channel catalogue. The last should be presented as descriptive, not as one model.
- **Rigour: below the A\* bar.**
  - The central interpretive claim rests on the wrong regression direction.
  - One registered hypothesis is an identity and three more are near-guaranteed.
  - The inference ignores the item sampling unit.
  - Several in-sample oracle quantities are presented as predictions.
- **Recommendation (adversarial): reject in current form** for NeurIPS/ICML main track or JASA/JRSS-A. The ledger and the sealed-evaluation infrastructure could support a solid applied-statistics or workshop paper if the account is reframed as "attenuation relative to an informed reference plus person-level over-dispersion", with the reverse-regression diagnostics and a severe confirmatory test.

## The 5 most important fixes

1. **Use the calibration (outcome-on-forecast) direction and drop "conservatism" unless it survives.** Report the population Mincer-Zarnowitz slope (μ_Y on μ_F) and b side by side with a and β, with item-resampled CIs. State the Bayesian boundary (β < 1, b = 1) of Prop. 2 explicitly. Cite Erev et al. 1994's direction argument, Murphy and Winkler 1987, and Juslin et al. 2000. Rewrite MP:L325-L344 and L394 accordingly.
2. **Withdraw H77 as evidence and re-register a severe test.**
   - State a_ens = mean a_m (exact) and b_ens ≥ ΣK/ΣV (Jensen).
   - Register (a) numeric predictions of b_ens and B_ens from Corollary 3, with r_η estimated out of block;
   - (b) H78 on the residual e, not on r;
   - (c) a rival "calibrated, less-informed reader + linear pool" whose predictions differ from yours;
   - (d) items as the resampling unit, with new items *and* new people or a new survey.
3. **Fix the definitions.**
   - One within-item-centred level slope (remove the 1/K_j floor; uniform forecaster → a = 0).
   - Drop O for categorical blocks (O ≡ 0).
   - Harmonise IPIP-NEO a (0.48 vs 0.61).
   - Report per-item b and β distributions next to the pooled values.
   - Test Cov(η, D_Y) = 0 and reference calibration explicitly; both fail now.
4. **Correct the factual and accounting errors.**
   - "Five of seven" → four of seven; IPIP-NEO B rose 2.5×; prediction (iii) failed there.
   - N\* comparison law-vs-law (72.6 vs 83.5 for GLM-5.2) with uncertainty.
   - Cross-fit "added information", B and the repairable share.
   - Twin a range; the "[Fisher]" reference; the stray YAML block; the "calibrated" retest.
5. **Scope the cross-channel and weight-space claims.**
   - Present Table 7 as descriptive, with channel-specific estimands.
   - Drop "the caricature ratio is β" and "two independent designs agree".
   - For LoRA, report seeds and ranks, add multiple same-recipe seeds as a noise baseline, and use an initialisation-invariant similarity before claiming that "weights are not the invariant".
   - Correct Prop. 8's use on discrete and LOO targets, citing V-information (Xu et al. 2020).
