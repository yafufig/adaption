---
title: "Text vs cohort — amendment v3.27: published ways to draw a table as a picture, independent vision models, and JEPA"
type: plan-amendment
created: 2026-12-09
status: written before any feature of this block was computed; exploratory (open IPIP-4)
version: v3.27
amends: "v3.9, v3.13, v3.18"
---

# Amendment v3.27

**Why.** Appendix B names its own weak points: picture features were averaged over space, nobody checked how much of the 20 answers survives in them, some glyphs drew six numbers while others drew twenty, the text and picture readers were the same model although the Platonic Representation Hypothesis (PRH) concerns independently trained models, and readers were fitted on 200 people. This block repairs all five.

**Data.** Open IPIP-4: the 2,000 training people (cohort) and the 1,600 test people, both histories. The test people have been analysed many times, so nothing here is confirmatory.

**Pictures.** Six encodings, 224 × 224 px, each a deterministic function of all 20 answers and of nothing else about the person; layouts use cohort histories only.

1. *bars*: 20 vertical bars (plots for multimodal models, Daswani et al. 2024, arXiv 2410.02637; bar widths in Tab2Visual, arXiv 2502.07181);
2. *digits*: the 20 ratings as large printed digits in a grid (after SuperTML, Sun et al. 2019, arXiv 1903.06246);
3. *igtd*: a 4 × 5 grid of grey cells, items placed so that distances between cells follow distances between items (after IGTD, Zhu et al. 2021);
4. *deepinsight*: grey squares at the t-SNE positions of the items (after DeepInsight, Sharma et al. 2019);
5. *gaf*: Gramian angular summation and difference fields as two colour channels (after Wang and Oates 2015);
6. *star*: a 20-spoke star glyph (filled radar polygon).

These are our re-implementations for 20 ordinal items, not the authors' code.

**Readers** (frozen, last layer): DINOv2 small, base and large; CLIP ViT-L/14 (vision tower); ViT-B/16 supervised on ImageNet-21k; MAE ViT-H/14; I-JEPA ViT-H/14; and a randomly initialised ViT-B/16 as a control. An independent text reader, all-mpnet-base-v2, reads the same history as text. Pooling: *cls* (where the model has one), *mean* over patches, and *grid* (4 × 4 spatial averages, then 512 principal components fitted on the cohort).

**A JEPA on the answers themselves.** Following LeJEPA (Balestriero and LeCun 2025, arXiv 2511.08544) and the tabular T-JEPA (Thimonier et al., arXiv 2410.05016): a small network learns, on the 2,000 cohort members only, to give similar embeddings to different random subsets of a person's 50 answers, with the SIGReg regulariser against collapse. A test person's 20 history answers are then embedded and read by ridge. Fixed settings, three seeds averaged, no tuning on test people.

## Questions

All ridge readers are fitted on the 2,000 cohort members, with the penalty chosen by five-fold CV inside the cohort. Unit: person. Intervals: 10,000 person bootstraps, seed 42. P1 and P4-CV as before.

- **Q1, what survives.** Share of variance (R²) of the 20 visible answers recovered by a linear reader on test people, per encoding, reader and pooling.
- **Q2, does a picture predict the person better than the numbers do?** The encoding × reader × pooling with the lowest cohort CV error is chosen without test people, and compared once with P4-CV on the raw 20 answers. "Ridge ahead" if the 95% lower bound > 0, "picture ahead" if the upper bound < 0, else not distinguished. The same for raw answers plus the chosen features (one ridge on a weighted sum of both kernels, weight chosen by cohort CV). All other cells are reported as a table without verdicts.
- **Q3, LeCun's position.** I-JEPA minus MAE: same architecture and training set, no language, different objective. Test error of the C forecasts averaged over the six encodings (mean pooling). JEPA ahead if the upper bound < 0. Also the JEPA trained on the answers against P4-CV.
- **Q4, PRH.** Mutual-kNN (k = 10) and linear CKA between person kernels of independently trained readers: vision–vision on the same encoding, vision–text, and each against the kernel of the history and of the C answers; on the first 1,000 test people. Each value is shown minus its permutation mean (a permutation calibration, because arXiv 2602.14486 shows that raw similarity scores are confounded by model width and depth), with no selection over layers. The random network is the reference for what the pictures alone produce. Descriptive: whether alignment rises from DINOv2 small to large.

**Forecasts of the author.** Q1: digits are read worst by mean pooling, and grid pooling recovers more than mean pooling everywhere. Q2: ridge on the raw answers is ahead of the best picture; adding the picture is not distinguished from zero. Q3: I-JEPA is ahead of MAE; the answer JEPA is behind P4-CV. Q4: vision models agree with each other clearly above the random network, but agreement with the C kernel stays near the ceiling of the raw answers, which is low.

**Afterwards.** A hosted read-then-predict run on further encodings may follow as a separate amendment, when the API is free.
