"""Post hoc (2026-12-14), ANES v3.55 (sealed forecasts, opened answers): three classical links.
(1) Ambiguity decomposition (Krogh and Vedelsby 1995): for the equal-weight ensemble, Brier(ensemble) = mean Brier(models) - diversity, exactly,
    with diversity = mean over models of the squared distance to the ensemble; split into the item-level (population) part and the person part.
(2) Outcome homogenisation (Bommasani et al. 2022): correlation across people of per-person Brier between models, against the same for a
    model and the full-cohort regression; share of people in the worst decile of every model.
(3) Effective dimension of person readings: participation ratio (sum lambda)^2 / sum lambda^2 of the covariance of person-level deviations
    (people x item-options) for each model, the ensemble, the cohort regression and the answers."""
import json
import numpy as np, anes_v341 as a, anes_v355 as M
z = np.load(M.W / "forecasts.npz"); Yd = M.test_targets(); ITEMS = M.ITEMS; K = [len(M.Q[x][1]) for x in ITEMS]; MODELS = list(a.NINE)
ok = np.all([np.isfinite(Yd[x].to_numpy()) for x in ITEMS], axis=0)
Y = [np.eye(K[j])[Yd[x].to_numpy()[ok].astype(int) - 1] for j, x in enumerate(ITEMS)]
F = {m: [z[f"{m}|{j}"].astype(float)[ok] for j in range(len(ITEMS))] for m in MODELS}; E = [np.mean([F[m][j] for m in MODELS], 0) for j in range(len(ITEMS))]
t = M.test_inputs(); c = a.cohort(); ct = M.cohort_targets(); Xc, Xt = a.onehot(c), a.onehot(t); COH = []
for j, x in enumerate(ITEMS):
    yy = ct[x].to_numpy(); w = ~np.isnan(yy); COH.append(a.coh_fit(Xc[w], yy[w].astype(int), Xt, K[j])[0][ok])
brier = lambda P: np.mean([((P[j] - Y[j]) ** 2).sum(1).mean() for j in range(len(ITEMS))])
pop = lambda P: np.mean([((P[j].mean(0) - Y[j].mean(0)) ** 2).sum() for j in range(len(ITEMS))])
mb = np.mean([brier(F[m]) for m in MODELS]); div = np.mean([np.mean([((F[m][j] - E[j]) ** 2).sum(1).mean() for j in range(len(ITEMS))]) for m in MODELS])
mp = np.mean([pop(F[m]) for m in MODELS]); divp = np.mean([np.mean([((F[m][j].mean(0) - E[j].mean(0)) ** 2).sum() for j in range(len(ITEMS))]) for m in MODELS])
out = {"ambiguity": {"mean_model_brier": mb, "diversity": div, "ensemble_brier": brier(E), "identity_check": mb - div - brier(E),
                     "population_part": {"mean_model": mp, "diversity": divp, "ensemble": pop(E)}, "person_part": {"mean_model": mb - mp, "diversity": div - divp, "ensemble": brier(E) - pop(E)}}}
print("(1) ambiguity: mean model", round(mb, 4), "- diversity", round(div, 4), "= ensemble", round(brier(E), 4), "| check", round(out['ambiguity']['identity_check'], 8))
print("    population part: mean", round(mp, 4), "diversity", round(divp, 4), f"({100 * divp / mp:.0f}% of its error) | person part: mean", round(mb - mp, 4), "diversity", round(div - divp, 4), f"({100 * (div - divp) / (mb - mp):.0f}%)")
pp = lambda P: np.mean([((P[j] - Y[j]) ** 2).sum(1) for j in range(len(ITEMS))], 0)
L = np.array([pp(F[m]) for m in MODELS]); Lc = pp(COH); iu = np.triu_indices(len(MODELS), 1)
mm = float(np.median(np.corrcoef(L)[iu])); mc = float(np.median([np.corrcoef(l, Lc)[0, 1] for l in L]))
worst = np.array([l >= np.quantile(l, 0.9) for l in L]); allworst = float(worst.all(0).mean())
out["homogenisation"] = {"model_model_corr_median": mm, "model_COH_corr_median": mc, "share_in_worst_decile_of_all_models": allworst, "expected_if_independent": 0.1 ** len(MODELS)}
print("(2) per-person Brier: model-model corr median", round(mm, 3), "| model-COH", round(mc, 3), "| in worst decile of all 9 models:", f"{100 * allworst:.1f}% of people (independent: ~0%)")
def pr(P):
    X = np.hstack([P[j] - P[j].mean(0) for j in range(len(ITEMS))]); ev = np.clip(np.linalg.eigvalsh(np.cov(X.T)), 0, None); return float(ev.sum() ** 2 / (ev ** 2).sum())
dims = {m: pr(F[m]) for m in MODELS}; dims["ensemble"] = pr(E); dims["COH"] = pr(COH); dims["answers"] = pr(Y)
out["participation_ratio"] = dims
print("(3) effective dimension: models", round(min(dims[m] for m in MODELS), 2), "-", round(max(dims[m] for m in MODELS), 2), "| ensemble", round(dims["ensemble"], 2), "| COH", round(dims["COH"], 2), "| answers", round(dims["answers"], 2))
json.dump(out, open("classic-links-v355.json", "w"), indent=1, default=float)
