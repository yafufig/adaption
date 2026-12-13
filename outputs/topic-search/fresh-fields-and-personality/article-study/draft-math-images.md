## Draft: a mathematical account of the image channel (post hoc, exploratory; 2026-12-13)

*Tree node: person group nodes (religion, race, nativity, politics) and the leaf, read through a second output channel. Every number below comes from `img_math_pixels.py`, `img_math_ratings.py` and `img_math_chain.py` (`img-math-pixels.json`, `img-math-ratings.json`, `img-math-chain.json`). Nothing here was registered.*

**Model.** A profile X (stated attributes) produces an image I = g(X, ε), with generator noise ε; a rater produces R = h(I, δ), with rater noise δ. For a person whose true traits are Y, the chain is Y → X → I → R. Three questions follow: how much of the pixel variation is caused by each stated attribute (pixel level); how reliably and with what weight the raters' readings track the stated attribute and the population (rating level); and how much information about the person's true traits survives each link (chain level).

**Proposition 1 (exact pixel decomposition).** In the controlled design (v3.40/v3.50: 20 base persons, one attribute swapped at a time), each swap family is a randomized complete block design: every base person i appears once at every level j of the swapped attribute. For any pixel statistic y_ij, with the model y_ij = μ + π_i + α_j + e_ij,

  SS_total = SS_person + SS_attribute + SS_residual

holds exactly, because in a balanced complete block design the row, column and residual projections are orthogonal. For a vector statistic (the 16 × 16 RGB thumbnail, 768 numbers) the same holds with sums of squares replaced by traces. We test α = 0 by permuting levels within persons (1,000 permutations), which keeps the block structure, and report the method-of-moments signal-to-noise ratio SNR = Var(α_j) / σ²_e.

**Result 1: stated attributes leave almost no trace in global pixel statistics.** Across the four families, the base person explains 26–54 % of the variance of the thumbnail and the residual explains 44–71 %. The swapped attribute explains only 2.0 % (politics), 4.8 % (religion), 3.3 % (race) and 3.1 % (nativity). The multivariate test detects only religion (p = 0.036). Of the eleven interpretable statistics (luminance, its spread, RGB means, warm–cool balance, saturation, colour entropy, edge density, a skin-pixel share and a skin-tone angle), colour entropy moves with politics, religion and race (attribute share 11–13 %, p = 0.049, 0.004, 0.011; SNR 0.16–0.19), and edge density moves with politics (8 %, p = 0.013; SNR 0.33). The skin-pixel share also moves with race (12 %, p = 0.010), but the rule behind it failed its validity check (below), so it is not interpreted. All other SNRs are at most 0.11. With 44 univariate tests, about two are expected below 0.05 by chance (five were observed), so only the colour-entropy pattern, which recurs in three families, is worth noting.

**Result 2: the semantic signal is spatially sparse.** The same images, read by the raters, give the opposite picture (Proposition 1 applied to the ratings). The swapped attribute explains 98 % of the variance in "Muslim item", 62 % in "Christian item", 61 % in "Jewish item" and 33 % in rated body size within the race family; the base person explains 96–97 % of rated age. The attribute changes almost nothing in the image as a whole but almost everything in a few objects: a head covering, a cross, a body outline. Information about the stated attribute is carried by a small set of pixels that global statistics average away. This is why the pixel channel of Appendix B (renderers, glyphs, colour) could not carry the person, and why a rater must read objects.

**Negative result: the skin-tone proxy is invalid.** A standard skin-pixel rule with the individual typology angle (ITA) gave white versions the *lowest* angle (−16.3°, against −2.5° to −3.6° for the other levels; 20 images per level). That is the reverse of the expected ordering, so the rule picks up furniture and walls. The proxy is excluded from every other analysis.

**Proposition 2 (rater noise attenuates binary contrasts).** If a rater classifies a binary feature with sensitivity s and specificity t, independently of the swapped attribute, the observed rate is p* = (1 − t) + (s + t − 1) p. Every difference between groups is therefore multiplied by s + t − 1 ≤ 1. Contrasts measured with an unreliable rater understate the drawn contrast.

**Result 3: rater reliability.** The two raters (Qwen3.5-397B, Gemma-4-31B) agree almost perfectly on gender, race and religious objects (Cohen's κ 1.00, 0.97; Muslim item 0.97, Christian 0.95, Jewish 0.87) and on age (ICC(2,1) = 0.97). They agree moderately on affluence (0.75) and tidiness (0.69), and poorly on body size (ICC 0.33; κ = 0.33 for overweight or obese). By Proposition 2, the body-size contrasts below are lower bounds.

**Result 4: the generator reads cues with weights far from one.** In the notation of Section 3.11, a group-level reader has population slope a, offset O and, for a pair of groups, weight β = drawn log odds ratio / benchmark log odds ratio. Bayes-consistent depiction means a = β = 1 and O = 0. Rates use the Jeffreys estimate; 95 % intervals come from 2,000 bootstraps over base persons.

| Cue (benchmark) | Weight | Offset (logit) | Reading |
|---|---|---|---|
| Body size by race, four groups (NHANES obesity) | a = 1.31 [0.88, 1.81] | −0.91 [−1.65, −0.40] | gradient kept or amplified, level far too thin |
| Black − white, overweight or obese (NHANES obesity) | β = 3.97 [1.95, 7.16] | — | amplified about fourfold |
| All 220 images, overweight or obese (≈ 72 %) | — | −2.24 | level offset |
| Muslim women with a Muslim marker, 13/13 (Pew 43 % always or mostly) | — | +3.58 | marker imposed |
| Firearm, conservative − liberal, 0/20 and 0/20 (GSS gun in home 50 % vs 24 %) | β = 0 [0, 0] | — | cue suppressed |
| Woman, conservative − liberal (true sample, v3.35) | β = −4.5 (GPT), −6.5 (Nano) | — | stereotype with the wrong sign |
| Whiteness (true sample, v3.35) | — | +1.79 (GPT), +0.26 (Nano) | level offset |
| Apparent on true age (v3.35) | a = 0.01 (GPT), 0.04 (Nano) | −12.8 y (GPT), −2.4 y (Nano) | hidden trait not conveyed |
| Rated on stated political views (v3.35, photo) | a = 0.39 / 0.41; b = 1.04 / 1.14 | — | conservative, like the text models |

The ledger of Section 3.11, applied across the four race groups on the logit scale, puts 69 % of the squared level error in the common offset O, 4 % in the slope term C and 26 % in group-specific error I. The image channel's level error is mostly a uniform thinning.

**Result 5: a taxonomy of cues.** The weights sort into four classes, and one reader model covers all of them:
- stated attributes with a conventional visual marker (religion, race and body) are amplified (β ≫ 1, large positive marker offsets);
- stated attributes whose marker is avoided are suppressed (firearms, flags: β = 0);
- stated attitudes drawn and read back are conservative (a ≈ 0.4, b ≈ 1), as in text;
- traits the prompt does not state are either not conveyed (age, a ≈ 0) or imputed by stereotype with the wrong sign (gender by politics, β < 0).

The text models of Section 3.11 sit in the third class only. The image channel adds the first, second and fourth.

**Proposition 3 (data processing).** The generator sees only the profile, so Y → X → I → R is a Markov chain. For every true trait Y, I(Y; R) ≤ I(Y; I) ≤ I(Y; X); for an attribute stated in X, I(Y; X) = H(Y). We estimate each term from below with leave-one-out predictive information: for binary Y, the cross-entropy gain in bits over the leave-one-out marginal; for continuous Y, the leave-one-out R², converted to Gaussian-equivalent bits −½ log₂(1 − R²). Penalties are fixed (L2 logistic, ridge), and each estimate gets a permutation null of 200 shuffles. These are lower bounds from a fixed model class, so estimates for different links can cross even though the true quantities cannot.

**Result 6: what survives the chain (v3.35, real GSS respondents).**
- *Stated political views.* These are fully in X: H = 2.54 bits for the 40 GPT profiles and 2.57 for the 20 Nano profiles. They survive into the abstract painting's pixels: ten colour and texture statistics give leave-one-out R² = 0.70 (GPT, 0.87 bits, p = 0.005) and 0.44 (Nano, 0.42 bits, p = 0.01). They survive less well into the rater's reading of the same painting (R² 0.40 and 0.18) and of the photograph (0.48 and 0.30), and not at all into the photograph's global pixels (−0.03 and 0.06).
- *A simple colour statistic carries more of the stated attitude than a large vision–language model reading the same picture.* The rater is the lossy link, and it under-reads the colour signal, consistent with its conservative slope (a = 0.41 for the painting, Result 4).
- *Hidden traits.* Six were tested: woman, white, college degree, married, age and income. Of 30 estimates per generator, 4 (GPT) and 9 (Nano) are positive. The significant ones are married and income from the stated answers (GPT: 0.10 bits, R² 0.06), married from the stated answers (Nano: 0.20 bits), and college and married from the rater's reading of the Nano painting (0.21 and 0.31 bits).
- *Two apparent violations of the data-processing inequality.* In both, R carries more than X about a hidden trait (Nano, n = 20; college: 0.21 against −0.03 bits; married: 0.31 against 0.20). They are what the lower-bound estimator and chance produce: X has ten predictors for twenty people and R has three, and 2 of 48 image-link tests below 0.05 is the chance rate. No violation appears in the larger GPT sample.
- *Gender, the trait the generators most visibly draw.* It is not recovered (GPT photo rating: −0.34 bits, worse than the marginal), because it is drawn from stated politics with the wrong sign (Result 4).

The image adds stereotype, not information about the person.

**Limits.** The analyses are post hoc, on 220 controlled and 60 + 60 v3.35 images. Groups are small: 20 base persons; 13 Muslim women images; 40 and 20 profiles in v3.35. Benchmarks are external and measure related but different constructs: obesity rather than rated overweight, and head-covering wear rather than any Muslim marker. Body size is the least reliable rating (ICC 0.33). The pixel statistics are deliberately interpretable, not exhaustive; a learned image embedding could find more structure, but none was available locally and none was downloaded. The images were generated through consumer interfaces whose settings we could not control.
