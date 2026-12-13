# Draft: a mathematical account of the personal LoRA (post hoc)

*Status: exploratory, on opened data (IPIP-4 per person; other corpora from saved aggregates only). Scripts `plora_math_person.py`, `plora_math_noise.py`, `plora_math_r2.py`, `plora_math_corpora.py`; outputs `plora-math-*.json`. No IPIP-5 target was read.*

## Model

A personal adapter (Qwen3-0.6B, rank 4, 35 steps on one person's history; Appendix A) is read with the conservative-noisy reader of Section 3.11, with noise that depends on the person:

D_F(p, j) = β · D_R(p, j) + η(p, j),  Var η(p, ·) = σ²(x_p),

where D_R is the tuned ridge's deviation (the reference signal) and x_p are properties of the person's history: extremity (share of 1 or 5), acquiescence (mean answer), within-person SD, inconsistency (SD of keyed answers within a domain) and atypicality (root mean squared z-distance of the keyed history from the training mean). The calibration slope is then b = β C_YR / (β² V_R + V_η), and a person's excess error over the ridge splits exactly, by telescoping, into level [MSE_F − MSE_{μY+D_F}], boldness [MSE_{μY+D_F} − MSE_{μY+b·D_F}] and structure [MSE_{μY+b·D_F} − MSE_ridge]. Averaged over people, the first two parts equal the ledger terms O + C + I and B.

## Results (IPIP-4, 1,600 test people, two histories)

**The adapter is noisy, not conservative.** β = 1.30 (EXT+AGR history) and 0.94 (EST+OPN); 79 % and 77 % of the variance of its person deviations is noise η. The reader formula reproduces the observed calibration slope: 0.14 against 0.137, and 0.24 against 0.254.

**Where the error comes from, person by person.** Mean excess over the ridge is 0.665 and 0.478, of which boldness is 0.499 and 0.264, level 0.120 and 0.129, and structure 0.045 and 0.085. Averaged over the histories, boldness is 67 %, level 22 % and structure 11 % of the excess. The adapter is worse than the ridge for 79 % and 73 % of people.

**Which data make the adapter noisy.** Noise grows with how unusual a person's history is. Per SD of atypicality, the per-person noise variance rises by +0.33 [+0.30, +0.36] and +0.15 [+0.12, +0.18], against a mean of 0.53 and 0.36. The five properties explain 49 % and 27 % of its variation across people. From the least to the most atypical fifth of people, noise variance rises 5.5-fold (0.18 to 1.01) and 3.3-fold (0.18 to 0.58), while the ridge's signal variance rises 3.5-fold and 4.4-fold.

The adapter's own spread across items follows atypicality more closely than the ridge's does (correlation 0.76 against 0.47 for the first history; 0.56 against 0.55 for the second). In short, the adapter moves its forecasts in proportion to how unusual the history looks, whether or not the target is predictable from it. Accordingly, the boldness part of a person's error rises with atypicality (+0.45 [+0.37, +0.52] and +0.15 [+0.09, +0.20] per SD) and falls with how predictable the person's target is for the ridge (−0.51 [−0.57, −0.44] and −0.27 [−0.31, −0.24]). Other properties have smaller or inconsistent effects: within-person SD is positive in both histories, while extremity and inconsistency are negative or null, conditional on the rest.

**Information view.** Replacing the real history by within-key shuffles costs the adapter 0.020 and 0.051 in squared error, against 0.087 and 0.148 for the ridge. The adapter thus extracts 23–35 % of the pairing information the ridge extracts. In the R2 rerun, an adapter trained on a shuffled history has almost the same noise share (0.85 and 0.80) as the one trained on the real history (0.81 and 0.78), and a somewhat lower β (0.84 and 0.69 against 1.08 and 0.82). The noise is therefore produced by the training recipe, not by the person's real item–answer pairings. The pooled (global) adapter carries the level error: 0.097 per item, against 0.002–0.004 for the ridge.

## Across corpora and base models (aggregates only)

Thirteen saved runs (IPIP, 100NP, Twin BFI, HEXACO and retests; Qwen3-0.6B, Qwen2.5, SmolLM2-135M) allow one comparison per run:

- *memorisation depth* dCE: the fall of the personal training cross-entropy, in nats per answer;
- *noise cost*: (MSE_personal − MSE_pooled) / MSE_pooled.

Across runs, noise cost ≈ 0.26 · dCE (correlation 0.72, n = 13). In every corpus with both base models, Qwen3-0.6B memorised more than SmolLM2-135M and paid more: dCE 0.62–0.92 against 0.41–0.62, noise cost 0.18–0.27 against 0.03–0.12, 4 of 4 corpora.

The adapters lower their training loss by 0.41–0.96 nats per answer, whereas a tuned linear reader extracts only 0.05–0.39 nats per answer from the same histories (Gaussian approximation 0.5 ln(MSE_pooled / MSE_ridge)). The median ratio is 8.1. Most of what a personal adapter learns is the idiosyncrasy of the person's own answers, which does not carry to new items. That idiosyncrasy appears as noise η, and η is largest for atypical histories.

Item count per history (17.5–32), scale and cohort size (188–2,000) do not order the noise cost; with four corpora no law in them can be identified. The law found is in the training dynamics (dCE), not in the size of the data.

## Limits

- Post hoc throughout.
- Per-person forecasts exist only for IPIP-4. Other corpora enter only through means, so their β and b cannot be computed.
- The ridge is the reference signal. Where the adapter knows something the ridge does not, β is understated and the noise overstated.
- The structure part of the per-person decomposition contains the ridge's own gain; its strong dependence on ridge predictability is partly mechanical.
- The "linear information" is a Gaussian approximation from squared errors, not an entropy estimate and not an upper bound.
- Thirteen runs share recipes and partly data; the correlation of 0.72 is descriptive.

## Unit-level analysis (people and items)

*Post hoc, opened IPIP-4, 1,600 test people (`lora_unit_personal.py`, `lora-unit-personal.json`).*

**No single person drives the parameters.** Leave-one-person-out jackknife: β = 1.303 ± 0.035 and b = 0.137 ± 0.018 for the EXT+AGR history, β = 0.938 ± 0.025 and b = 0.254 ± 0.020 for EST+OPN; the most influential person shifts β, b or the error by at most 0.15–0.25 standard errors. The ridge's calibration slopes are 0.87 and 0.97 on the same people.

**Item by item the adapter is noisy everywhere.** Item calibration slopes are −0.00 to 0.26 (EXT+AGR) and 0.11 to 0.48 (EST+OPN), all far below the ridge's; item evidence weights β_j range 0.36–2.18 and 0.26–1.17, so over-reaction is item-specific while the noise is general. Boldness is 38–101 % of each item's excess error over the ridge (EXT+AGR) and 30–75 % (EST+OPN).

**The same people do not consistently defeat it.** A person's excess error over the ridge under one history correlates only r = 0.21 with the same person's excess under the other history, while 62 % of people are worse than the ridge under both: the adapter's failures are mostly history-specific noise around a general deficit, consistent with the recipe, not the person's data, producing the noise (Results above).

**Other saved forecasts.** The r7 forecasts (`work/r7/r7-ipip4.npy`) contain only the cohort rivals and text rules for five target domains, no LoRA; the R2 forecast files referenced in HANDOFF (`work/r2-local`) are not present on this machine, so the cross-model per-person comparison of R2 cannot be repeated here.
