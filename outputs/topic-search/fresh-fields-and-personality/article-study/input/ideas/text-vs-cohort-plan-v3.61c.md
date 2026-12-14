---
title: "Text vs cohort — amendment v3.61c: does a JEPA read people like the language models or like the world? (Platonic test, sealed)"
type: plan amendment
created: 2026-12-14
status: pre-registered before the v3.61 manifest is written and before any v3.61 answer is read; no JEPA has been trained yet
---

**Why.** Balestriero and LeCun (arXiv 2610.39302) prove that JEPAs trained on "good views" (two observations of one state of the world) converge to one representation up to a rotation, and read next-token prediction as a JEPA with "bad views"; a 109M text JEPA trained on caption pairs aligned with image models better than 70B language models. Our v3.60 test found the opposite of convergence-to-the-world for nine generative models: they agree with each other about people (0.73) far more than with the people's answers (0.24). The user asked for the JEPA comparison. If the theorem's account is right, a text JEPA with good views should read the same persona texts more like the people's answers, and less like the language models' consensus, than its next-token twin trained on the same data.

**Readers.** Three text encoders trained by us with the authors' code (`galilai-group/prh-proof`, MIT, commit recorded in the results) on Flickr30k + COCO captions only (public, no survey data), identical BERT-S architecture, data, schedule and seed: **J-good** (`--modality text --caption-views`: another caption of the same image as the view), **J-bad** (`--modality text`: spans of one caption), **NTP** (`--modality text --objective ntp`). Training runs on a rented GPU; checkpoints are copied to the laptop, and the 800 v3.61 test persona texts (the exact persona text the language models saw) are embedded locally (`prh.features.embed_texts`, the encoders' own pooling); no respondent data leaves the laptop. Also embedded, already frozen in the v3.61 manifest: BAAI/bge-small-en-v1.5 (contrastive) and Qwen/Qwen3.5-2B (next-token, mean pooling).

**References.** People answering all twelve v3.61 items. *World*: their answers (one-hot, item means removed). *LLM consensus*: the mean over the nine models of their person-level forecast deviations; *LLM readings*: each model's deviations. *COH*: the cohort regression's deviations.

**Metric.** Mutual 10-nearest-neighbour alignment (Huh et al. 2024; cosine; the authors' metric), between person representations, with intervals from 1,000 subsamples of 80 % of the people (`default_rng(6162)`); differences between readers are computed on the same subsample.

**Hypotheses.**
- **H117** mKNN(J-good, answers) > mKNN(NTP, answers), 95 % interval of the difference above 0.
- **H118** mKNN(J-good, answers) > mKNN(J-bad, answers), interval above 0.
- **H119** for J-good, mKNN with the answers minus mKNN with the LLM consensus exceeds the same contrast for NTP (interval above 0): good views move the reading from the models' consensus toward the world.
- **H120** every text reader (J-good, J-bad, NTP, bge, Qwen-2B) aligns with the LLM consensus more than with the answers (point estimates): on persona texts, the shared reading is a property of the text, not of the objective.

Reported without a decision rule: all pairwise mKNN among readers and references, CKA, the language models' own mKNN with the answers, the training curves. The JEPA readers of v3.61 (H114–H116) are latent regressions fitted on the cohort, not JEPAs in this sense, and are reported as such.

**Budget and order.** This file and `jepa_prh.py` → commit → v3.61 manifest → training on the rented GPU (all three arms equal; epochs fixed from the first arm's speed before any persona text is embedded, and recorded) → local embedding → one run → report. The GPU server is deleted after training.

**Amendment v3.61d (2026-12-14, before any JEPA checkpoint exists or any persona text is embedded by these readers).** (1) The authors' Flickr30k recipe is used (their main-table arms: 200 epochs, batch 256, AdamW lr 5e-4, SIGReg 0.02, seed 0, BERT-S), because Hugging Face rate-limited the server's COCO download; the three arms remain identical except for the objective/views. (2) The encoders were trained on 64-token windows and the persona texts are 91–117 tokens long, so plain truncation would drop party and ideology. Each persona text is therefore embedded line by line (the header line and each "- attribute: value" line, each under 64 tokens, with the authors' evaluation view and pooling) and a person is the mean of the line embeddings; bge and Qwen-2B keep the whole-text embeddings frozen in the v3.61 manifest. (3) Disclosure: the v3.61 single run (H109–H116) had already read the v3.61 answers when this amendment was written; no alignment between any text reader and the answers had been computed.

**Addendum to v3.61d (same day, before any embedding).** With batch 256 the two JEPA arms (two global and six local views per caption) ran out of the RTX 4090's 24 GB; all three arms are therefore trained with batch 128 (the next-token arm retrained at 128 so that the three remain identical); everything else follows the authors' Flickr recipe. The batch-256 next-token run is kept on the server log only and not used.
