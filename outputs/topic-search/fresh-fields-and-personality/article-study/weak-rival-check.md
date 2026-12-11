# Weak-rival check across small-N comparisons (POST HOC, descriptive)

Not registered. Written after all results below were known (2026-12-11). No model calls; only targets opened earlier under their own manifests. Each part first reproduces its registered number exactly (asserted), then swaps only the cohort ridge: frozen penalty alpha = 30 (P4) versus penalty chosen by 5-fold CV inside the N people (P4-CV). Delta = MSE(LM approach) - MSE(rival); negative favours the language model. Same bootstrap draws for both rivals.

| Comparison | Data | N | LM approach | Delta vs frozen rival [95% CI] | Delta vs tuned rival [95% CI] | Verdict frozen -> tuned | Flip? |
|---|---|---:|---|---:|---:|---|---|
| H16-G (v3.21, registered) | IPIP-5 reserve rows 0-799 (800) | 100 | Gemma-4-31B recalibrated on N | -0.0186 [-0.0319, -0.0043] (registered rival) | +0.0126 [+0.0029, +0.0226] | LM ahead (confirmed) -> rival ahead (refuted) | **yes** |
| H16-G-100NP (v3.22, registered) | 100NP test (245) | 100 | Gemma-4-31B recalibrated on N | -0.0338 [-0.0487, -0.0100] (registered rival) | +0.0147 [-0.0003, +0.0309] | LM ahead (confirmed) -> insufficient precision | **yes** |
| H21 (v3.25, registered) | IPIP-5 reserve rows 800-1599 (800) | 50 | tuned ridge + Gemma's 10 forecasts | -0.0819 [-0.0953, -0.0680] | +0.0052 [+0.0002, +0.0134] (registered rival) | LM ahead (confirmed) -> rival ahead (refuted) | **yes** |
| H26 (v3.31, registered) | IPIP-5 reserve rows 3200-3999 (800) | 50 | LLM item-correlation prior (4-model mean) | -0.1168 [-0.1288, -0.1046] | -0.0265 [-0.0378, -0.0160] (registered rival) | LM ahead (confirmed) -> LM ahead (confirmed) | no |
| H27 (v3.32, registered) | 100NP test (245) | 50 | LLM item-correlation prior (4-model mean) | -0.0887 [-0.1049, -0.0734] | -0.0380 [-0.0532, -0.0226] (registered rival) | LM ahead (confirmed) -> LM ahead (confirmed) | no |
| H30 (v3.34, registered) | GSS 2024 confidence items (1,788) | 50 | LLM item-correlation prior (4-model mean) | +0.0116 [+0.0077, +0.0149] | +0.0171 [+0.0147, +0.0201] (registered rival) | rival ahead (refuted) -> rival ahead (refuted) | no |
| H16-G source row (IPIP-5 Table 14; selection sample, not a test) | IPIP-5 test (1,600) | 100 | Gemma-4-31B recalibrated on N | -0.0225 [-0.0320, -0.0129] (registered rival) | +0.0146 [+0.0070, +0.0208] | LM ahead (confirmed) -> rival ahead (refuted) | **yes** |

Frozen rival: envelope min(P1, P4 alpha 30) for the H16-G family, P4 alpha 30 alone where the registered rival was P4-CV. Tuned rival: min(P1, P4-CV) for the H16-G family, P4-CV otherwise.

**Verdicts that flip among the 6 registered comparisons recomputed: 3.**

Reading. The flips run in one direction: every comparison whose LM approach was itself fitted with a tuned or shrunk cohort step (H16-G, H16-G-100NP, and H21, whose LM approach is a CV-tuned ridge plus Gemma's forecasts) shows an LM 'win' against the frozen ridge and none against the tuned ridge. For H21 the frozen-rival 'win' is pure tuning (the same ridge with Gemma's columns is CV-tuned while the rival is not), which is the weak-rival artefact in its plainest form. The LLM item-correlation prior keeps its verdict against both rivals (H26, H27 ahead; H30 behind); its margin shrinks by a factor of 2-4 when the ridge is tuned (e.g. H26: -0.117 -> -0.027), so the frozen penalty would have overstated it. H16-G-100NP against the tuned rival alone (min(P1, P4-CV)) gives exactly the registered S-wide value, so P2 and P3 played no role in that reversal.

## Other sizes (descriptive)

| Part | N | Delta vs frozen | Delta vs tuned | MSE: LM / P4 alpha 30 / P4-CV / P1 |
|---|---:|---:|---:|---|
| h16g-reserve | 20 | +0.0110 [-0.0074, +0.0320] | +0.0153 [-0.0012, +0.0365] | 1.4784 / nan / 1.4736 / 1.4674 |
| h16g-reserve | 50 | -0.0097 [-0.0244, +0.0054] | +0.0055 [-0.0048, +0.0172] | 1.4241 / 1.5110 / 1.4192 / 1.4339 |
| h16g-reserve | 100 | -0.0186 [-0.0319, -0.0043] | +0.0126 [+0.0029, +0.0226] | 1.4051 / 1.4683 / 1.3925 / 1.4237 |
| h16g-reserve | 200 | -0.0200 [-0.0298, -0.0064] | +0.0250 [+0.0147, +0.0347] | 1.3953 / 1.4234 / 1.3703 / 1.4171 |
| h16g-ipip5 | 20 | +0.0090 [-0.0046, +0.0260] | +0.0150 [+0.0019, +0.0308] | 1.4421 / nan / 1.4358 / 1.4330 |
| h16g-ipip5 | 50 | -0.0155 [-0.0252, -0.0046] | +0.0051 [-0.0021, +0.0134] | 1.3873 / 1.4701 / 1.3822 / 1.4028 |
| h16g-ipip5 | 100 | -0.0225 [-0.0320, -0.0129] | +0.0146 [+0.0070, +0.0208] | 1.3693 / 1.4276 / 1.3547 / 1.3918 |
| h16g-ipip5 | 200 | -0.0184 [-0.0262, -0.0064] | +0.0274 [+0.0209, +0.0362] | 1.3588 / 1.3772 / 1.3314 / 1.3852 |
| h16g-100np | 20 | -0.0385 [-0.0702, -0.0037] | -0.0189 [-0.0425, +0.0102] | 0.9802 / nan / 0.9998 / 1.0187 |
| h16g-100np | 50 | -0.0443 [-0.0632, -0.0150] | +0.0027 [-0.0148, +0.0216] | 0.9488 / 1.0100 / 0.9461 / 0.9952 |
| h16g-100np | 100 | -0.0338 [-0.0487, -0.0100] | +0.0147 [-0.0003, +0.0309] | 0.9360 / 0.9698 / 0.9213 / 0.9860 |
| h21 | 50 | -0.0819 [-0.0953, -0.0680] | +0.0052 [+0.0002, +0.0134] | 1.4146 / 1.4965 / 1.4094 / nan |
| h21 | 100 | -0.0645 [-0.0772, -0.0521] | +0.0036 [+0.0006, +0.0070] | 1.3847 / 1.4492 / 1.3811 / nan |
| h21 | 200 | -0.0381 [-0.0500, -0.0264] | +0.0051 [+0.0020, +0.0085] | 1.3571 / 1.3952 / 1.3521 / nan |
| h26 | 10 | -0.1356 [-0.1550, -0.1246] | -0.0485 [-0.0623, -0.0340] | 1.4904 / 1.6461 / 1.5523 / 1.5288 |
| h26 | 20 | -0.1318 [-0.1462, -0.1193] | -0.0416 [-0.0560, -0.0304] | 1.4151 / 1.5473 / 1.4583 / 1.4559 |
| h26 | 50 | -0.1168 [-0.1288, -0.1046] | -0.0265 [-0.0378, -0.0160] | 1.3746 / 1.4961 / 1.4045 / 1.4212 |
| h26 | 100 | -0.0873 [-0.1011, -0.0742] | -0.0128 [-0.0229, -0.0034] | 1.3625 / 1.4521 / 1.3760 / 1.4108 |
| h26 | 200 | -0.0514 [-0.0651, -0.0355] | +0.0017 [-0.0071, +0.0119] | 1.3545 / 1.4067 / 1.3528 / 1.4047 |
| h27 | 20 | -0.0921 [-0.1069, -0.0765] | -0.0605 [-0.0804, -0.0423] | 0.8462 / 0.9373 / 0.9043 / 0.9259 |
| h27 | 50 | -0.0887 [-0.1049, -0.0734] | -0.0380 [-0.0532, -0.0226] | 0.8212 / 0.9111 / 0.8592 / 0.9076 |
| h27 | 100 | -0.0719 [-0.0898, -0.0541] | -0.0265 [-0.0397, -0.0135] | 0.8102 / 0.8827 / 0.8362 / 0.8989 |
| h30 | 20 | +0.0073 [+0.0032, +0.0111] | +0.0096 [+0.0066, +0.0125] | 0.4657 / 0.4602 / 0.4570 / 0.4640 |
| h30 | 50 | +0.0116 [+0.0077, +0.0149] | +0.0171 [+0.0147, +0.0201] | 0.4562 / 0.4462 / 0.4393 / 0.4551 |
| h30 | 100 | +0.0151 [+0.0114, +0.0189] | +0.0216 [+0.0184, +0.0246] | 0.4508 / 0.4363 / 0.4295 / 0.4508 |

H16-family N = 20 rows: the frozen rival is P1 alone (the registered curve fits no ridge below 21 people); the tuned rival adds P4-CV. H21 uses means over 200 draws (its registered statistic); the others medians over 200 subsamples.

## Not recomputed

- **H16 (v3.10/v3.14)** (IPIP-5 test, N <= 20): Registered rival at N <= 20 was P1 alone (the v3.6 curve fits no ridge below N = 21), so there is no frozen ridge to swap. Adding any rival can only raise Delta; the selected candidate (R5-icl Gemma) has no N <= 20 with an upper bound below zero, and its N = 2 interval [-0.044, +0.182] covers zero where no 5-fold P4-CV can be fitted, so neither 'confirmed' nor 'refuted' is reachable: the verdict cannot flip. Not recomputed (R5-icl candidate pipeline not rerun).
- **H4 (N*0 <= 50) and H14 (N*, descriptive)** (IPIP-5 test): Exchange rates, not a win/loss of an LM approach over a rival. A stronger cohort curve can only lower N*, so 'N*0 <= 50' (confirmed) cannot flip; wide-envelope N* values are already in Table 12. Not recomputed.
- **H49, H50, H51 (GSS N*), H28, H32, H34, H40-H43, H48** (GSS / ANES): Cohort rival COH is a multinomial logistic regression whose penalty was CV-tuned from the start; there is no frozen-penalty variant to compare, and H28/H40-H43/H48 use the full cohort (N > 200).
- **H1, H1+, H9-H12, H19-H20, H22-H25, H35-H36** (IPIP-5 test / reserve): Rivals fitted on the full 2,000-person cohort (N > 200); out of scope (there the frozen alpha costs ~0.005 MSE).

Reproduce: `python weak_rival_check.py` (parts write to work/weak-rival-check/, outside git).
