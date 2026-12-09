---
title: "Text vs cohort — amendment v3.29: the picture route as the source papers ran it (trained CNNs), hosted readers on the new encodings, and PRH by layer and scale"
type: plan-amendment
created: 2026-12-09
status: written and committed before any part of this block was computed; exploratory (open IPIP-4)
version: v3.29
amends: "v3.24, v3.27"
---

# Amendment v3.29

**Why.** v3.27 (Appendix B.0) left three gaps that a reader of the source papers would notice. (1) DeepInsight, IGTD, SuperTML and Tab2Visual train a convolutional network on the pictures; we only used frozen readers with a ridge on top. (2) The hosted vision–language models never saw the v3.27 encodings. (3) PRH is a claim about depth and scale; we used the last layer only and one text encoder. Open IPIP-4 only; nothing here is confirmatory. The reserve is not touched.

## Part 1 — trained CNNs (the source papers' route)

- Pictures: the six v3.27 encodings (same renderer and layouts), downsampled to 112 × 112.
- Network: four blocks of 3 × 3 convolution, batch norm, ReLU and 2 × 2 pooling (32-64-128-128 channels), global average pooling, a linear layer to the ten standardised targets. Adam (learning rate 1e-3, weight decay 1e-4), batch 64, up to 60 epochs, early stopping on a fixed 10 % of the cohort (patience 8), then predictions averaged over three seeds. One network per encoding and history, trained on the 2,000 cohort members only.
- Control with the same training: an MLP (20 → 128 → 128 → 10, same optimiser, early stopping and seeds) on the 20 standardised answers. This separates "trained network" from "picture".
- Scored on the 1,600 test people against P4-CV and against the MLP; 10,000 person bootstraps, seed 42.
- **Forecast:** every CNN is behind P4-CV; the best CNN is not better than the answer-MLP.

## Part 2 — hosted vision–language models on the new encodings

- Models: Gemma-4-31B and Qwen3.5-397B (the v3.24 pair), through Adaption, temperature 0, no reasoning, JSON output, seeds 0/1/2 only to retry an unparseable answer.
- Encodings: four that can be described in words: bars (unlabelled, left to right), digits (4 × 5 grid, row by row), IGTD (4 × 5 grey cells; darker is higher; the cell of each statement is given), star (20 spokes clockwise from the top; longer is higher). GAF and DeepInsight are not used because a reader cannot be told in a sentence where each value sits.
- Each prompt lists the 20 statements with their position in the picture, so the model knows which mark is which statement.
- Two tasks per picture: *read* (return the 20 ratings) and *predict* (return probabilities for the ten Conscientiousness targets, the R5 format).
- People: open IPIP-4 test 0-199, both histories: 2 models × 4 encodings × 400 pictures × 2 tasks = 6,400 calls.
- Measures: share of ratings read exactly; MSE of the prediction against P4-CV, P1 and the same model's text forecast for the same people (from R5).
- **Forecast:** reading is near-perfect for digits and bars, worse for IGTD and star; predictions from every encoding are behind P4-CV and not better than text.

## Part 3 — PRH by layer and by scale

- Vision readers: the eight v3.27 readers, every transformer layer, mean pooling, on the first 1,000 test people, six encodings.
- Text readers of different size: Qwen3.5-0.8B, -2B and -4B (local), every layer, mean over tokens of the history written as "statement: rating" lines; plus all-mpnet-base-v2 (last layer).
- Measures: linear CKA and mutual-kNN (k = 10), each minus the mean over 100 relabellings of people. For each reader: alignment with the history kernel and with the C kernel by relative depth. For pairs of readers: alignment at matched relative depth, and the maximum over layer pairs with its permutation null computed with the same maximisation (so that layer selection cannot inflate it).
- Scale questions (descriptive): does vision–text alignment rise from Qwen3.5-0.8B to 4B, and from DINOv2-S to L; does alignment with C rise with depth or size anywhere.
- **Forecast:** some layer of every reader aligns with the history more than the last layer; alignment with C stays below the ceiling of the raw answers (0.049) at every layer and size; vision–text alignment rises weakly with text-model size, with no matching rise in alignment with C.

## Reporting

All three parts are reported in Appendix B, whatever the outcome, with the forecasts above.
