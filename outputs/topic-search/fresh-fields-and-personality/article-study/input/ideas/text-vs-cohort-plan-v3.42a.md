---
title: "Text vs cohort — amendment v3.42a: re-asking the 68 GPT-6.2 ANES persons whose reply was not captured"
type: plan-amendment
created: 2026-12-11
status: written after the v3.42 single run (gate failed: 61 of 600 invalid) and after diagnosing the cause; before any re-ask
version: v3.42a
methodology: quantitative
---

# Amendment v3.42a

**What happened.** The v3.42 single run failed its gate: 61 of the 600 new GPT-6.2 replies did not parse, so H44 and H45 are "not tested" (`anes-v342-results.json`). Diagnosis: in 60 of the 61, and in all 7 invalid replies of v3.41, the stored text is only the interface header "ChatGPT said:" (13 characters). The scraper read the reply area before the answer had streamed, because the busy indicator was not detected; the model's answer was never captured. This is a measurement failure of our scraper, not an unparseable model answer. The scraper now waits until the reply ends with a closed JSON object (fixed before the GSS web arm of v3.44 had stored any reply, and verified on its first replies).

**Amendment.** Re-ask each of the 68 persons once (61 from v3.42, 7 from v3.41), with the same registered prompt, the same interface and model check (Business workspace, GPT-6.2, temporary chat), one attempt each. Replace their invalid entries with the new replies; all other replies are unchanged. Re-run the v3.42 analysis (H44 equivalence ±0.02 over all 800; H45 GPT-6.2 minus GLM-5.2) as v3.42a.

**Status of the evidence.** The registered verdicts of v3.41 (H43, insufficient precision) and v3.42 (not tested) stand and are reported. v3.42a is an amended analysis on open data, decided after the v3.42 numbers were seen (GPT-6.2 minus COH +0.018 with the 61 invalid replies replaced by P1); it is labelled as such. Any re-ask that is again invalid stays invalid.
