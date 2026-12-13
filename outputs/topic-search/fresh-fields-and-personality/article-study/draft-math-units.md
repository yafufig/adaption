# Draft: unit-level analysis of the survey blocks and the Twin-2K-500 twins (post hoc, 2026-12-13)

*Exploratory, on opened forecasts (v3.55 opened after its registered run). Scripts `unit_blocks.py`, `unit_twin.py`; outputs `unit-blocks-<block>.json`, `unit-blocks-summary.json`, `unit-twin.json`. Per-person and per-item rows stay local; only aggregates are reported. Notation as in Section 3.11 and Appendix E.0.*

## Items

Per item, the level error Σ_k(μ_F − μ_Y)², a per-item population slope (over the item's options) and two item properties were computed for every model in nine blocks (six GSS, three ANES including v3.55, and IPIP-NEO; 143 items).

**No single item drives the block-level parameters.** Dropping any one item changed a model's block-level a by at most 0.05–0.16 (block medians 0.03–0.12), and no deletion pushed any model's a to 1 or above in any block. (A jackknife influence expressed in jackknife standard errors is bounded near one by construction, so we report the raw ranges.)

**Compression is item-specific, not explained by simple item properties.** Within blocks the rank correlation between an item's median per-item slope and its polarisation (share of the modal option) ranged from −0.60 to +0.67 and changed sign between blocks; pooled over 66 opinion items with three or more options (block-centred), it was 0.07, and with the partisan gap (total variation between Democrats' and Republicans' answers) −0.25. Which items a model compresses is not predicted by how lopsided or how partisan they are, consistent with the large item-specific term I of the ledger and with the failure of a calibration curve across items (Section 3.10).

## People

The pooled boldness B and structure deficit S split exactly into per-person contributions (B_p = Σ_j[(D_F − D_Y)² − (b D_F − D_Y)²]/n_j, and similarly for S against the reference).

| Block | Top 10 % share of positive B (median model) | Spearman of S with ideology extremity | with party strength | with education |
|---|---:|---:|---:|---:|
| GSS v3.33 | 0.47 | 0.05 | 0.08 | −0.00 |
| GSS v3.44 | 0.51 | 0.09 | 0.07 | 0.03 |
| GSS v3.46 | 0.61 | −0.06 | −0.04 | −0.02 |
| GSS v3.51 | 0.48 | 0.21 | 0.14 | 0.04 |
| GSS v3.52 | 0.52 | 0.07 | 0.02 | 0.09 |
| ANES v3.41 | 0.52 | 0.05 | 0.04 | 0.00 |
| ANES v3.55 | 0.47 | 0.24 | 0.16 | −0.10 |
| IPIP-NEO | 0.48 | history atypicality 0.31 | history extremity 0.18 | — |

(ANES v3.53: 0.45; it has no reference, so no S.)

**Boldness is concentrated but not predictable from the persona.** In every block the top tenth of people carried 45–61 % of the positive boldness contributions, but B_p was unrelated to party strength, ideology extremity, age or education (median |ρ| ≤ 0.15; the largest, education, −0.10 to −0.15 in the five GSS blocks). The noise of the language-model reader falls on people the persona does not mark out.

**The structure deficit falls on people far from the mean.** S_p rose with ideology extremity and party strength in the blocks with the most partisan items (v3.51: 0.21 and 0.14; v3.55: 0.24 and 0.16) and with the atypicality of the personality history (0.31). This is what the reader model predicts: under-reaction with weight β < 1 costs about (1 − β)² D_R² per person, largest where the true deviation D_R is largest.

## Twin-2K-500: offers, products, people

**Products.** The level error of a twin specification averaged 0.09–0.27 in buy share per product. Its direction depends on the specification: the share of products a twin over-buys ranged from 0.10 to 1.00, and its rank correlation with price from −0.73 to +0.53 and with the human buy share from −0.94 (the fine-tuned GPT-4.1-mini, which flattens offers: a = 0.19) to +0.64. There is no common product-level law across specifications; the level error is a property of each specification.

**People.** Per-person error correlated across the 13 specifications with median 0.31 (range −0.20 to 0.85): some people are hard for every twin, but most of a twin's person error is its own. The twins erred more on people whose own answers were less consistent between waves (ρ of per-person error with retest agreement −0.01 to −0.40; mean retest agreement 0.83, SD 0.11). Boldness was diffuse (top tenth of people 24 % of positive B). The per-person structure deficit S_p rose strongly with retest consistency (ρ = 0.68–0.69), but this is mechanical: S is measured against the person's own earlier answer, which predicts consistent people well.

**Stability.** Grouped jackknife over people (20 groups) and leave-one-product-out over the 40 products: standard errors of a at most 0.027 and 0.067, of b and β at most 0.02; deleting any product moved a by at most 0.06, b by 0.013 and β by 0.007. The twins' near-zero evidence weights (β = 0.01–0.07) are not an artefact of a few products or people.

## Limits

Per-item slopes rest on three to seven options per item; topic was not coded, so "which topics are compressed" is not answered. Persona properties are the few coded attributes; ideology and party are the persona's own inputs, so their relation to S partly reflects how much signal the persona carries. All results are post hoc; v3.55 was opened only after its registered single run.
