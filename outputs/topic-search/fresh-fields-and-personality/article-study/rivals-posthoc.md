# Stronger cohort rivals: POST HOC, EXPLORATORY (open IPIP-4 only)

**Status.** Post hoc and exploratory, run after reviewers asked about the rivals. Not registered and not confirmatory. Data: only the open IPIP-4 block. The cohort is the 2,000 training people and scoring is on the 1,600 test people. These same test people were used to choose the language-model prior method, its κ grid and N = 50 (log 2026-12-09), so this comparison favours the LLM prior. No IPIP-5 or reserve data were read, no new model calls were made, and no existing file was changed. Code: `rivals_posthoc.py`. Numbers: `rivals-posthoc.json`. Runtime is about 77 minutes on 10 cores.

**Task and metric.** Each method predicts the 10 Conscientiousness answers from one 20-item history (E+A or ES+O). The metric is per-person MSE over the 10 targets, averaged over the two histories. For N ≤ 200 the table shows the median over cohort subsamples. Cohorts are the first 50 of the 200 rng(9090) draws used by `llm_prior_explore.py`. The 95% CI comes from a joint bootstrap over people and subsamples (B = 2000, seed 42), as in `reserve5.py`. N = 2000 has one cohort, so its CI is a bootstrap over people only.

**Reproduction gate (passed, exact).** At N = 2000: P4 = 1.31554 and P4-CV = 1.31158, so Δ = −0.0040. This matches manuscript §4.1 and `EXPECTED_IPIP4` in confirm5. Across all 200 subsamples at N = 10, 20, 50, 100 and 200, the median MSE of P4-CV and of llm-mean equals `llm-prior-explore.json` to machine precision.

**Rivals.** P4-CV is ridge with α chosen by CV. PPCA-CV and FA-CV fit a low-rank covariance for the conditional-Gaussian imputation, with rank chosen by 5-fold CV. HGB-CV is HistGradientBoosting per item, choosing one of 4 configurations per item by CV. ORD-CV is a proportional-odds model per item with an L2 penalty chosen by CV; it is written in scipy because mord and statsmodels are not installed. LLM is the H26 method, reused unchanged: the four-model mean prior with κ chosen by CV.

| N | P4-CV MSE | LLM MSE | PPCA−P4CV | FA−P4CV | HGB−P4CV | ORD−P4CV | LLM−P4CV | LLM − best rival |
|---|---|---|---|---|---|---|---|---|
| 20 | 1.4645 | 1.4297 | +0.117 [+0.072, +0.166] | +0.074 [+0.055, +0.117] | +0.193 [+0.177, +0.213] | +0.022 [+0.012, +0.030] | −0.035 [−0.047, −0.025] | −0.035 (P4-CV) |
| 50 | 1.4101 | 1.3828 | +0.074 [+0.062, +0.103] | +0.057 [+0.037, +0.083] | +0.165 [+0.150, +0.178] | +0.015 [+0.009, +0.020] | −0.021 [−0.032, −0.014] | −0.021 [−0.032, −0.014] (P4-CV) |
| 100 | 1.3824 | 1.3671 | +0.051 [+0.039, +0.062] | +0.049 [+0.035, +0.062] | +0.117 [+0.109, +0.124] | +0.009 [+0.006, +0.011] | −0.013 [−0.021, −0.004] | −0.013 (P4-CV) |
| 200 | 1.3568 | 1.3604 | +0.034 [+0.023, +0.045] | +0.037 [+0.031, +0.049] | +0.048 [+0.042, +0.054] | +0.008 [+0.007, +0.011] | +0.006 [−0.002, +0.014] | +0.006 (P4-CV) |
| 2000 | 1.3116 | 1.3540 | +0.006 [+0.003, +0.009] | +0.008 [+0.004, +0.012] | +0.010 [+0.004, +0.016] | +0.001 [−0.001, +0.002] | +0.042 [+0.032, +0.053] | +0.042 (P4-CV) |

**Reading.** None of the added rivals beats P4-CV at any N. The ordinal model comes closest and ties it at N = 2000. At N = 50, P4-CV is still the best rival, and the LLM prior beats it by −0.021 [−0.032, −0.014]. The LLM prior also leads at N = 20 and N = 100, ties at N = 200 and trails at N = 2000. The pattern matches the registered sealed-reserve result (H26, Δ50 = −0.0265).

**Assumption checks and caveats.**
- The fitted history covariances were well conditioned: max cond(C_HH) is 79 at N = 20.
- At N = 20, 32% of ordinal item fits saw fewer than 5 answer categories. A weak threshold penalty handled these.
- Several tuning choices sit on the edge of their grids, so some rivals may be under-tuned. This is unlikely to change the ranking at small N:
  - ORD picks λ = 100, the top of its grid, in 59–65% of fits.
  - PPCA and FA pick the largest rank on their grids at N = 2000.
  - HGB's CV at small N picks configurations that overfit, so it does worse than P1.
- PPCA and FA mostly choose rank 1 at N ≤ 50 and do worse than item means.
- The new rivals use 50 subsamples per N, against 200 in the gate.
- This is one instrument, and the test people are already open. Read it as a robustness description, not as evidence.
