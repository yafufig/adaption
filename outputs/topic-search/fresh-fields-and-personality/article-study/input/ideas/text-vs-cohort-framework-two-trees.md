---
title: "Text vs cohort — unifying framework: what a language model knows about people, on two trees"
type: design
created: 2026-12-13
status: draft framework; no new data read
---

# One framework for all experiments

## The object

A language model gives a forecast f(p, i) for person p and item i. The answer is Y(p, i). Both indices sit in a tree:

- **Person tree P:** population → coarse groups (party; or demographic group) → cells (party × ideology; or full persona cell) → the individual.
- **Item tree I:** survey → block or Big Five domain → facet → item → nuance (item-specific residual; Mõttus et al.).

The error e(p, i) = Y − f decomposes over the crossed tree into node effects:

e(p, i) = μ + Σ_item-nodes b(node ∋ i) + Σ_person-nodes c(node ∋ p) + Σ_crossed (b × c) + matching + noise,

and, for squared error within any stratum S, MSE = M + V_y + V_p − G (level error M, answer spread V_y, forecast spread V_p, matching gain G = 2 E[Cov(Y, f | S)]).

Three properties of a model are then separate quantities:

1. **Level** — the node biases b, c, (b × c): where the average answer lies.
2. **Structure** — how forecasts covary across nodes: between items (item × item correlation), between groups (the partisan gap), and person × item (who answers what).
3. **Scale and matching** — at the leaves: G (does the model put the right answer on the right person) against V_p (how much spread it spends to do so).

## The method this suggests: multilevel rectification

Estimate the node biases from n surveyed people with empirical-Bayes shrinkage toward the parent node, w_node = τ²_node / (τ²_node + σ²/n_node), and add them to the forecast. Special cases: root only = the level correction of v3.52/v3.53; every cell separately with w = 1 = prediction-powered inference; f = 0 = multilevel regression and poststratification. New: a correction learned on some items of a facet transfers to unseen items of the same facet through the facet and domain nodes, which neither PPI nor a global level correction can do.

## Where every experiment sits

| Experiment (sections, hypotheses) | Tree and node | What it measured |
|---|---|---|
| IPIP sealed respondent tests (H1–H16) | items: item node; persons: leaf | level error at the item node is 44–73 % of the loss to the frozen ridge |
| Printing cohort averages (H19), reasoning (H20–H22) | items: item node | telling the model the level does not make it use it |
| Correlation prior, personality (H26, H27) | items: item × item structure | structure between items is right and useful at small N |
| Correlation prior, opinions (H30, H56–H59) | person × item (history → target) | within-block structure right, persona → item signs wrong |
| GSS / ANES respondents (H28–H55), N\* erratum | whole tree, leaf loss | exchange rates; regression wins on the full cohort |
| Task-dependent N\* (H60–H62) | persons: root (marginal), party node (gap), cells, leaf | the model is worth more for nodes above the leaf than at the leaf, because of level |
| Level correction (H63–H66, H69, H70; Section 3.8) | items × persons: root level per item | resetting the root level makes the leaf forecast worth hundreds of respondents; for subgroup contrasts it halves the sample needed |
| Within-cell G, shrinkage (H67, H68) | persons: leaf below cells | matching present (G > 0) but mostly not worth its spread (G < V_p) |
| Twin-2K-500 decomposition | items: offer node; persons: leaf | 0.4–2.2 points of matching beyond the offer |
| Synthetic five-factor control (E1) | items: domain node | structure alone produces apparent personalisation |
| Personal LoRA, adapter identity (Appendix A) | persons: leaf | learning the leaf from a person's own history does not help |
| Weak rival (Section 4), averaging error (Section 3.6) | the rival's own curve | estimator errors can move any node's exchange rate either way |
| Image audit (B.0c–B.0d, B7c) | persons: group nodes (religion, race, party) in another output channel | group associations are drawn, often exaggerated (level of markers) |
| Renderers, glyphs, JEPA, charts (Appendix B) | channel between f and the reader | a transformation cannot add information about the leaf |
| Adaption explanation dataset (gate) | text channel for node levels | keeping the stated level intact is itself a measurable failure |
| Shared compression (Section 3.10, post hoc) | items: item node across all blocks; persons: cell nodes | every model compresses item levels; errors shared across models; structure reproduced better than level; larger models compress less |
| Early plan B3 (nuances) and B9 (semantic item correlations) | items: nuance node; item × item structure | B9 became the prior line; B3 (nuance) is untested and is the lowest node of this tree |

## The missing test

Every node of the person tree has been probed, but the item tree has only two levels in our data (block → item). IPIP-NEO-300 (Johnson; OSF tbmh5) has the full Big Five item tree: 5 domains → 30 facets → 300 items, 10 items per facet. With it one can test, sealed:

1. whether model level errors cluster by facet and domain (a variance decomposition of b over the item tree);
2. whether a facet-level correction learned on some items of a facet improves forecasts for held-out items of the same facet (transfer through the tree) against no correction, the global level and the domain level;
3. how much of a person's answer is left at the nuance node after facets — the part no persona-level model can know.

A plan amendment (v3.54) will fix the design, models and thresholds before any IPIP-NEO answer is used as a target.
