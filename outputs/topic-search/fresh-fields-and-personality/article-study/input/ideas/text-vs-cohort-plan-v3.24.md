---
title: "Text vs cohort — amendment v3.24: where does the picture channel fail, reading or predicting?"
type: plan-amendment
created: 2026-12-09
status: exploratory; design fixed before the new calls
version: v3.24
amends: "v3.9 (V-M2-lite)"
---

# Amendment v3.24

**Status.** Exploratory, on open data (IPIP-4 test people 0–199, two histories). The earlier V-M2-lite result is known: one-step prediction from the bar chart failed (Qwen3.5-397B: MSE 3.86, near-certain 1s and 5s; Gemma-4-31B: all-zero probabilities in 389 of 400 real-history calls). Reading accuracy had been probed on one chart per model only. No sealed sample is involved and no earlier verdict changes.

**Calls** (the same charts L1a, 768 px; temperature 0, seed 0, reasoning none; invalid answers retried with seeds 1 and 2; 400 charts × 2 models × 2 tasks = 1,600 calls):

1. **Read.** Transcribe the 20 ratings (the v3.9 reading prompt). Output: share of the 8,000 ratings read exactly, mean absolute error, share of charts read without any error.
2. **Read, then predict.** One call: return the 20 ratings first and the ten probability distributions second, in one JSON object. The prompt is the v3.9 picture prompt plus this output format and the sentence "Each list of five probabilities must sum to 1."

**Comparison on the same 200 people:** MSE of read-then-predict, the old one-step picture, the same history as text (R5), item means P1 and cohort ridge P4; paired person-bootstrap intervals. Invalid forecasts are replaced by item means and counted; if more than 5% are invalid, the model's score is not read as skill.

**Reading, fixed in advance.** If at least 95% of ratings are read exactly and read-then-predict is within ±0.05 MSE of text (95% interval inside), the earlier failure was in the one-step format, not in seeing. If reading is at least 95% exact but read-then-predict stays worse than text by more than 0.05, the failure is in using what was read. If reading is below 95%, the chart itself is a bottleneck. Otherwise: not distinguished.

**Author's forecast.** Reading at least 95% for both models; read-then-predict close to text and still far behind P4.
