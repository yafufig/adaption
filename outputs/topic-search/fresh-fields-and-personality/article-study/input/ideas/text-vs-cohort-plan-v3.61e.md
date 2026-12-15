---
title: "Text vs cohort — amendment v3.61e: retraining the three caption-trained text encoders with the authors' anti-collapse recipe"
type: plan amendment
created: 2026-12-15
status: registered before any retraining; the v3.61 answers and the v3.61c results are already known (disclosed)
---

**Why.** In v3.61c the good-view JEPA (J-good) collapsed: its output varied across inputs by 5e-6 of its norm, on persona texts and on Flickr captions alike, so H117–H119 tested nothing about JEPAs. The authors warn that longer text runs need `--lr 1e-4 --clip 1.0`, without which a post-LN BERT eventually collapses; our batch-128 run had twice the authors' steps. The registered v3.61c result stands as run and is reported; this amendment retrains, it does not replace it.

**Recipe.** All three arms (J-good `--caption-views`, J-bad, NTP `--objective ntp`) with the authors' Flickr30k setup, BERT-S, 200 epochs, seed 0, batch 128, and `--lr 1e-4 --clip 1.0` for all three; nothing else changes.

**Collapse gate (decided now).** Before any persona text is embedded, each encoder embeds the first 500 Flickr30k validation captions; an encoder passes if the mean per-dimension standard deviation across captions exceeds 1e-3 of the mean absolute embedding value. If J-good fails again, v3.61e is reported as a failed replication of the recipe and no further tuning is done.

**Analysis.** Exactly `jepa_prh.py` (line-wise persona embedding, mutual 10-NN, 1,000 subsamples of 80 %, `default_rng(6162)`), hypotheses H117–H120 re-tested as H121–H124 on the new encoders, written to `anes-v361e-results.json`.
