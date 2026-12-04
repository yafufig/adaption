# When Do Self-Descriptions Support Fine-Grained Personality Inference?

Confirmatory study design, version 0.2, 4 December 2026. Development results are already known. The unscored test split and independent replication are future analyses.

## What the experiment can establish

Among English-speaking Twin-2K-500 participants, a model with access to short self-descriptions can improve prediction of facet-specific BFI self-reports after accounting for the five broad domains. The unit of inference is the participant. The practical decision is whether a researcher should retain a model's facet-level score in a personality study when only short self-descriptions are available.

The competing explanation is that additional scores reflect a typical profile associated with broad factors or writing conventions. Consider two people with similar domain scores who differ on orderliness. A model using evidence specific to the writer should rank them correctly more often with their own texts. Exchanging texts should reduce that advantage. If there is no detectable advantage, a precise interval relative to a prespecified margin is needed before setting a bound on incremental usefulness.

## Data and locked analysis

- Twin-2K-500 contains 2,058 participants. There are 1,655 training participants, 208 development participants and 195 locked test participants. Keep every text and survey response of a person in one split. The public CSV and column definitions are pinned by the source checksum in the reproduction guide. Use the three free-form actual, ideal and ought self-descriptions. Exclude persona summaries, which include questionnaire information.
- Score ten BFI-44 facets using the Soto and John key. For each target, remove its items when constructing survey-derived domain predictors. Report scale consistency in training and account for the use of non-identical facet scales in any replication. The fourth survey wave repeated behavioural and pricing tasks, so it provides no repeat BFI measurement. [Data and wave design](https://pubsonline.informs.org/doi/10.1287/mksc.2025.0262) · [Facet scoring](https://www.colby.edu/wp-content/uploads/2013/08/Soto_John_2009a.pdf#page=6)
- Freeze one principal metric. Use mean squared error after training-set scale normalization, averaged first over the ten facet outcomes and then over participants. Estimate the paired difference by resampling participants. Report its interval in relative units and show the facet results as secondary comparisons. Set a practically relevant margin independently of the test results. A provisional 2% relative reduction is a planning value and needs domain justification before registration.
- Conduct one secondary contrast at a common word budget for actual versus ideal descriptions. The estimand is predictive usefulness in this dataset. Source prompts and elicitation order are fixed, so the comparison supports a descriptive conclusion.
- Replicate the measurement question on fully authorised material from a second cohort. CROSSDA has 378 eligible participants with essays and IPIP-NEO-120. Predefine any scale correspondence before running either evaluation. A method-level replication can repeat the contrast with each cohort's own validated scales. Direct transfer of exact scores requires compatible scales. [CROSSDA access terms and documentation](https://data.crossda.hr/dataset.xhtml?persistentId=doi%3A10.23669%2FVMTKLW)

## Proposed method and deciding controls

Fit the expected facet score from broad domains using only training participants. Train the same base LLM in two ways. The direct model predicts the facet score. The proposed model predicts the residual using exactly the same writers, input view mix and number of updates. In the survey-controlled diagnostic, use a separate prediction per target facet. Each input contains only that facet's five survey-domain controls computed without its items. In a separate text-only evaluation both models use identical predictions of the five domains from a frozen training-only model. Ten-output inference is permitted in the text-only evaluation. Both methods have identical inputs within each comparison.

Calibrate reporting separately from prediction. On development data, use repeated estimates from the available views and fit a simple rule for when a residual can improve on the broad-domain prediction. Retain the domain-based prediction when the model chooses to withhold the correction. This allows comparison at 100% overall coverage and an explicit comparison of selective error at matched coverage. Evaluate a fixed shrinking rule and a regularized regression with the same view-level inputs, then compare against fixed-prompt Qwen, TF-IDF ridge, a frozen sentence encoder plus a ridge head, the direct tuned model and the residual model with no selective rule.

For the author-exchange control form pairs without replacement within a facet, matched on broad domain scores and text length. Construct pairs from the frozen baseline scores and questionnaire outcomes using a rule chosen on development. Compare predictions from authentic input and swapped input on the same pair. In the two-arm comparison both people retain their own broad-domain scores. Pool facet results by participant, preserving dependencies across facets when resampling. Report how many people remain after matching. If power at the observed coverage is low, retain this as a secondary diagnostic. Full-set evaluation remains primary.

Use the exported adapter from each training run and re-evaluate them through the same prediction runner. A deterministic conversion of human scores into targets is enough for the primary test. The vendor's adaptive augmentation would create a second intervention so it belongs in a separate experiment, with the original participant split and targets preserved. The local pilot is independent of Adaption. Finetuning price and exported predictions have yet to be verified for this study. [Training workflow](https://docs.adaptionlabs.ai/runbooks/autoscientist-app-walkthrough) · [Export](https://docs.adaptionlabs.ai/autoscientist/download-the-model/)

## Interpreting the result

| Result | Claim justified |
|---|---|
| Improvement over domain scores and strong text baselines, with degradation under exchange | Author-specific information is recoverable under the measured conditions. Independent replication determines the scope. |
| The strongest simple model performs similarly | The resulting evidence may inform measurement practice. The added algorithm needs a separate advantage in calibrated coverage or consistency to support a method claim. |
| The upper interval bound is below a justified practical margin | The tested short texts and methods support a quantitative bound on additional usefulness under these conditions. |
| Broad interval across both meaningful gain and zero | The experiment leaves the magnitude unresolved. |

Audit data contamination because the corpus is public. A held-out participant controls our training split. It provides limited evidence about unknown pretraining exposure. An independent newly collected or access-controlled cohort strengthens the claim. Obtain reuse permission before moving any restricted participant data to an external platform. Share aggregate statistics and code with the draft.
