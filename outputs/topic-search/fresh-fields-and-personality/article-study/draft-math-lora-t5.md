---
title: "Mathematical anatomy of the cohort-trained LoRA adapters (T5 series), post hoc"
status: draft for the main paper / Appendix A; post hoc on the opened IPIP-4 test; no IPIP-5 target read
created: 2026-12-13
code: lora_math_t5.py, lora_math_curves.py, lora_math_weights.py
outputs: lora-math-t5.json, lora-math-curves.json, lora-math-weights.json
---

# What a LoRA adapter learns about people: level, evidence weight, pairing information and weights (post hoc)

**Setting.** Adapters were trained through Adaption on the histories and answers of the same 2,000 IPIP-4 training people (prompt: 20 history answers, target one of 10 Conscientiousness items; recipe r 16, alpha 32, 2 epochs, lr 1e-4 unless stated). Variants: a size ladder on Qwen3.5-2B, 4B, 9B and Qwen3.6-27B; *perm* (each training person's history shuffled within domain and key, so the person's domain means are kept but the answer–item pairing is destroyed); *rep* (same data, second run); *relabel* (2B; the item texts permuted, answers unchanged); a platform-chosen recipe (*auto*, r 32, 3 epochs); a strong fixed recipe (*hp*, r 64, 4 epochs, lr 2e-4); larger-batch runs (*bs*); and two other families (gemma-3-4b-pt, gpt-oss-20b). Scored on the first 400 IPIP-4 test people (all adapters have them; 1,600 or 800 where available, with the same conclusions), each with the real history and four within-key shuffles. Reference: the tuned ridge P4-CV on the same input.

## 1. Two exact identities

**MSE ledger** (main paper Section 3.11): MSE = O + C + I + B + S + L_R, with population slope a, calibration slope b, and evidence weight β = Cov(D_F, D_R) / Var(D_R) on the ridge's person deviations. Exact to 1e-9 for every adapter.

**Information chain** (nats per answer; NLL = mean negative log probability of the true digit):

log 5 − NLL_X(real) = [log 5 − NLL_P1] + [NLL_P1 − NLL_X(shuf)] + [NLL_X(shuf) − NLL_X(real)],

i.e. cohort marginals + history aggregate (net of miscalibration) + item pairing. The telescoping is exact. Because the shuffle keeps the person's domain and key means, the last term is the information carried only by which answer goes with which item. For the ridge, a discretised normal (per-item σ from training residuals) is used; only its pairing term is comparable, since the normal shape penalises its aggregate term.

## 2. Results

| Adapter (n = 400) | MSE | O + C + I | B | S | a | β | b | Item pairing (nats) [95 % CI] | Train→test NLL gap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2B real | 1.351 | 0.005 | 0.003 | 0.024 | 1.01 | 0.73 | 0.82 | 0.023 [0.017, 0.029] | 0.015 |
| 2B perm | 1.375 | 0.008 | 0.001 | 0.048 | 1.04 | 0.41 | 0.88 | −0.000 [−0.002, 0.002] | 0.006 |
| 2B relabel | 1.360 | 0.005 | 0.001 | 0.036 | 0.96 | 0.38 | 1.12 | 0.009 [0.006, 0.013] | 0.006 |
| 4B real | 1.351 | 0.005 | 0.001 | 0.027 | 0.95 | 0.64 | 0.89 | 0.019 [0.014, 0.024] | 0.013 |
| 9B real | 1.345 | 0.008 | 0.001 | 0.017 | 0.99 | 0.73 | 0.88 | 0.026 [0.020, 0.032] | 0.012 |
| 9B rep | 1.356 | 0.013 | 0.003 | 0.022 | 0.95 | 0.75 | 0.82 | 0.028 [0.021, 0.035] | 0.017 |
| 9B auto | 1.327 | 0.003 | 0.005 | 0.000 | 1.00 | 0.96 | 0.81 | 0.044 [0.032, 0.056] | 0.028 |
| 9B hp | 1.403 | 0.015 | 0.062 | 0.008 | 1.00 | 1.26 | 0.53 | 0.069 [0.049, 0.090] | 0.145 |
| 27B real | 1.331 | 0.008 | 0.000 | 0.004 | 0.98 | 0.75 | 0.95 | 0.033 [0.026, 0.041] | 0.012 |
| 27B perm | 1.366 | 0.004 | 0.000 | 0.044 | 0.98 | 0.42 | 0.98 | 0.003 [0.001, 0.006] | 0.006 |
| gemma-3-4b | 1.382 | 0.022 | 0.002 | 0.039 | 0.89 | 0.56 | 0.83 | 0.014 [0.011, 0.018] | 0.012 |
| gpt-oss-20b | 1.473 | 0.097 | 0.002 | 0.056 | 0.40 | 0.26 | 1.05 | 0.007 [0.004, 0.010] | −0.005 |
| Ridge P4-CV | 1.326 | — | — | 0 | — | 1 | — | 0.048 [0.038, 0.059] | — |

Cohort marginals contribute 0.120 nats for every predictor; the real adapters reach 0.20–0.21 nats over uniform in total (ridge under its normal approximation 0.14).

**(i) Training on the cohort fixes the level.** For the Qwen adapters O + C + I is 0.003–0.015, against 0.11–0.31 for the prompted models on the same 1–5 scale in the IPIP-NEO block (main paper Section 3.11): a ≈ 1. The level error that dominates prompted reading disappears once the adapter has seen the cohort's answers. The exception is gpt-oss-20b (a = 0.40, compression 0.086), whose adapter did not move the base model's answer distribution.

**(ii) The evidence weight splits into an aggregate and a pairing part.** Perm adapters, which can learn only the person's domain-level trait, have β = 0.39–0.42 at every size. Real adapters reach 0.64–0.75. So about 0.40 of the ridge's person signal is the trait level and a further 0.24–0.35 is item pairing. The pairing part is causal by construction, since perm differs from real only in the pairing. In perm adapters the pairing information is zero (2B–9B) or 0.003 nats (27B, probably the base model's knowledge of item meaning).

**(iii) Scaling.** Over the four Qwen sizes (log₁₀ parameters):
- the structure deficit S falls from 0.024 to 0.004 (slope −0.019 per decade, r = −0.92);
- item pairing rises from 0.023 to 0.033 nats (+0.010 per decade, r = 0.84);
- b rises toward 1 (0.82 → 0.95, r = 0.93), so boldness B shrinks;
- β is flat (0.64–0.75).

With four points these are descriptive, not laws. Larger adapters extract more pairing information and are less noisy, but under the standard recipe none reaches the ridge's 0.048 nats.

**(iv) Data and recipe set a bias–variance regime.** The platform's own recipe (auto) reaches the ridge in error (1.327 against 1.326), with S ≈ 0, β = 0.96 and 0.044 nats of pairing, and adds 0.008 of information beyond the ridge. A stronger recipe (hp: r 64, 4 epochs) extracts the most pairing information (0.069 nats) but overfits: its train-to-test NLL gap is 0.145 against 0.012–0.028 for the other real-data adapters, b = 0.53, and boldness B = 0.062 makes it the worst Qwen adapter in MSE. That is the noisy-reader regime of the personal LoRA (main paper: β 1.12, b 0.20, two thirds of its excess error is B), reached here by capacity instead of by training on one person's data. Data per parameter decides the regime: one person gives noise; a cohort with a modest recipe gives a conservative, well-calibrated reader; a cohort with a large recipe moves back toward noise.

**(v) Generalisation of the pairing advantage.** The real-minus-perm NLL gap is 0.018–0.021 nats on the 400 in-sample training people and 0.012–0.015 on test people. So 58 %, 70 %, 66 % and 72 % (2B, 4B, 9B, 27B) of the in-sample advantage generalises. On the platform's training curves the same gap is only 0.002–0.006 per token, diluted by template tokens. The curves' eval sets are a handful of rows, so their gaps are noise.

**(vi) Item texts carry part of the pairing.** Permuting the item texts (relabel) keeps the marginals (0.120 nats) and the level (a = 0.96). It lowers pairing information from 0.023 to 0.009 nats (ratio 0.41) and β from 0.73 to 0.38. About three fifths of what the 2B adapter learns about which answer goes with which item rests on the meaning of the item texts, not on the cohort's co-occurrences alone.

## 3. Weights

ΔW = (α / r)·B·A was computed exactly per module (singular values via QR of B and Aᵀ) for the 2B real adapter (identical by SHA-256 to the evaluated one), the 2B relabel adapter and the R3 adapter (Qwen3-4B-Base).

- **Shape.** Both 2B adapters use about 9 of 16 directions (median effective rank 8.9 and 8.8, top singular share 0.33). The MLP gate and up projections hold 75 % of the update energy. Energy is spread evenly over depth (33 / 33 / 34 % early / middle / late), with lower rank late (6.7 against 10.0 early).
- **R3 is different.** The R3 adapter is lower-rank (median 4.4, top share 0.58) and concentrated late (57 % of energy in the last third).
- **Real against relabel.** The two adapters saw identical answers with different texts. Their updates agree more with depth:
  - median Frobenius cosine 0.41 / 0.48 / 0.66 (early / middle / late), rising almost monotonically from 0.36–0.45 in layers 0–11 to 0.59–0.71 in layers 15–23;
  - output-subspace overlap 0.17 / 0.20 / 0.37, against a chance level of 0.003;
  - 41 % of the difference energy sits in the early third.

This fits a reading in which late layers carry what the two runs share (the answer distribution and level, identical by design) and early layers carry the text-dependent pairing that relabelling destroys.

## 4. Limits

- Post hoc, on the opened IPIP-4 test, first 400 people.
- No local weights for rep, perm or the larger sizes (only their hashes). So the real-versus-relabel weight divergence has no same-data, different-seed baseline: part of it may be run-to-run noise, and only the depth gradient, not the level of cosine, is interpretable.
- β uses the ridge as the signal, so information beyond the ridge (auto: 0.008) is not counted in β.
- Platform loss values mix template tokens and cannot be compared across tokenisers.
- Scaling rests on four sizes from one family.

## 5. Unit-level analysis (people, items, training rows, weights)

*Post hoc, opened IPIP-4, first 400 test people, both histories averaged (`lora_unit_t5.py`, `lora-unit-t5.json`; `lora_unit_train.py`, `lora-unit-train.json`; `lora_unit_fetch.py`).*

**Weights of the other adapters are not recoverable.** All 16 T5 runs registered in `t5-runs.json` and `t5x-runs*.json` return 404 "Training job not found" from the Adaption API under the only organisation now configured (slot 4, whose run list is empty); the runs were created under other organisations whose keys are not configured in this environment. The checkpoints had been downloaded to the GPU host (logs `work/t5/fetch-*.log`) and only their SHA-256 values and the 2B real/relabel weights were kept locally; `work/t5/analysis/model-*.npz` hold forecasts, not weights. The run-to-run weight baseline (rep) and the real-versus-perm weight contrast therefore cannot be computed; the weight analysis of Section 3 stays limited to 2B real versus relabel and its depth gradient.

**People.** Per-person pairing information is spread, not concentrated in a few people: 53–70 % of people have a positive real-minus-shuffled gain, and the top tenth of people hold 35–45 % of the positive gain (Gini 0.60–0.70) for every adapter. No single person matters: dropping the most influential person moves β by at most 0.69–0.97 jackknife standard errors, b by 0.24–0.71 and the mean pairing information by 0.16–0.27 (jackknife SE of β 0.016–0.033 at n = 400). Per-person gains are strongly correlated across the model ladder (2B, 4B, 9B, 27B, auto-9B: r = 0.72–0.82) and with the tuned ridge (0.61–0.79), but the same adapter's per-person gain under one history hardly predicts it under the other (split-history r = −0.07 to 0.14). The cross-model agreement is therefore a property of the data unit (the person's target answers and the shared shuffle draws), not of people that a given adapter has learned: at this n no adapter-specific set of "known" people is detectable. The real-minus-perm advantage per person is likewise shared across sizes (r = 0.62–0.81), is positive for 54–59 % of people and is unrelated to how atypical, extreme or variable the person's history is (|r| ≤ 0.07); it rises with the spread of the person's own target answers (r = 0.20–0.24).

**Items.** Item pairing information ranges 0.009–0.050 nats for the standard Qwen adapters and peaks on the same item (CSN4) for 2B, 9B, hp-9B and auto-9B. Item calibration slopes of the two-history average are above one (1.14–1.81 for 9B; 1.28–1.78 for 27B) although the pooled single-history slopes are 0.82–0.95: averaging two histories removes noise and exposes under-reaction, the same signature as the model ensembles of Section 3.11. The over-sized recipe (hp-9B) stays bold item by item (0.54–1.27).

**Training rows.** The training file (40,000 rows = 2,000 people × 2 histories × 10 targets; SHA-256 prefix 5109315f, as registered) has answer shares 0.139/0.193/0.227/0.268/0.173 (entropy 1.584 nats) and item means 2.51–4.02 (between-item SD 0.489). A linear reader can learn little from the rows: the in-sample R² of a target on the 20 history answers is 0.065–0.186 by item (highest for CSN4). The adapters learned the training level almost exactly: across the ten items, the slope of an adapter's test mean on the training mean is 0.95–1.05 and the RMS residual 0.017–0.065 for every Qwen adapter, real or perm (3–13 % of the between-item SD), against 0.115 for gemma-3-4b and 0.318 (slope 0.39) for gpt-oss-20b, the one adapter that compresses the level. What an adapter learns about pairing follows what the rows offer: across items, learnable R² correlates with the adapter's item pairing information at r = 0.40–0.84 for the nine real-data Qwen adapters, and at −0.19 for the relabel adapter, whose item texts no longer match the answers.
