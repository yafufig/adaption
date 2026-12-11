---
title: "Text vs cohort — amendment v3.45: GPT-6.2 on all 1,208 GSS 2024 spending-item test people (open data, registered before the new calls)"
type: plan-amendment
created: 2026-12-11
status: registered after the v3.44 test answers were read (open data), before any of the new GPT-6.2 calls
version: v3.45
methodology: quantitative
---

# Amendment v3.45

**Why.** In v3.44 GPT-6.2 was run on the first 200 of 1,208 test people (N* ≈ 26, 95 % interval 20–137). The third adversarial review asked for more power. v3.44 opened all 1,208 answers, so this block is on open data and is reported as such.

**Fixed.** v3.44 data, persona, prompt (`gss_v344.prompt`), COH curve and forecasts (`work/gss/v344/forecasts.npz`), scoring, bootstrap. Interface as v3.42a: ChatGPT website, Business workspace, GPT-6.2 checked before every send, one temporary chat and one attempt per person, scraper that waits for a closed JSON object. The 200 v3.44 replies are reused.

**New calls.** Test people 201–1,208 in id order (1,008 people). Gate ≥ 95 % valid.

**Hypotheses.** H52: over all 1,208 people GPT-6.2 minus COH > 0 (COH ahead; 95 % interval above 0). H53: GPT-6.2's N* (person bootstrap, curve and model resampled together) has an upper 95 % bound below the lower bound of its ANES N* (141), i.e. the domain difference holds with the full sample. Descriptive: per-item differences; N* of the ensemble on the same people.

**Forecasts.** H52 confirmed; H53 confirmed.

**Order.** This file and `gss_v345.py` → commit → 1,008 web calls → manifest commit → one run → report.
