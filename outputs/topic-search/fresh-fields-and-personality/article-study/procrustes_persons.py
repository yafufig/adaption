"""Post hoc (2026-12-14): orthogonal Procrustes on person representations, v3.58 (sealed forecasts, opened answers).
For each model, X = people x item-options matrix of the forecast's within-item deviations (person minus item mean), Y = the same for the
answers. Identity agreement: correlation of vec(X_test) and vec(Y_test). Procrustes: R = argmin ||X R - Y|| over orthogonal R (SVD of X'Y),
fitted on a random half of the people and evaluated (correlation of vec(X R) with vec(Y)) on the other half; 50 splits. Block-orthogonal
variant: rotations only within each item's own options (no mixing across items). Also model-to-model (English) and English-to-Spanish
(same model) agreement, identity vs cross-validated Procrustes."""
import json
import numpy as np
import sys, anes_v341 as A
BLK = sys.argv[1] if len(sys.argv) > 1 else "v355"
if BLK == "v355":
    import anes_v355 as M
    z0 = np.load(M.W / "forecasts.npz"); Yd = M.test_targets(); ITEMS = M.ITEMS; LANGS = ("en",); getz = lambda m, l, j: z0[f"{m}|{j}"].astype(float)
else:
    import gss_v358 as M
    z0 = np.load("/Users/fufig/Documents/Codex/2026-12-01/b/adaption-handoff/work/gss/v358-forecasts.npz"); Yd = M.targets(); ITEMS = ["immjobs", "adoptus", "colrac"]; LANGS = ("en", "es"); getz = lambda m, l, j: z0[f"{l}|{m}|{M.ITEMS.index(ITEMS[j])}"].astype(float)
K = [len(M.Q[x][1]) for x in ITEMS]
ok = np.all([np.isfinite(Yd[x].to_numpy()) for x in ITEMS], axis=0)
def mat(get):
    cols = []
    for j, x in enumerate(ITEMS): F = get(j)[ok]; cols.append(F - F.mean(0))
    return np.hstack(cols)
Ycols = []
for j, x in enumerate(ITEMS): y = Yd[x].to_numpy()[ok].astype(int); OH = np.eye(K[j])[y - 1]; Ycols.append(OH - OH.mean(0))
Y = np.hstack(Ycols); blocks = np.cumsum([0] + K)
def proc(X, T, block=False):
    if not block: U, _, Vt = np.linalg.svd(X.T @ T); return U @ Vt
    R = np.zeros((X.shape[1], X.shape[1]))
    for a, b in zip(blocks[:-1], blocks[1:]): U, _, Vt = np.linalg.svd(X[:, a:b].T @ T[:, a:b]); R[a:b, a:b] = U @ Vt
    return R
cor = lambda a, b: float(np.corrcoef(a.ravel(), b.ravel())[0, 1])
def cv(X, T, block=False, S=50):
    rng = np.random.default_rng(0); n = len(X); r = []
    for _ in range(S):
        p = rng.permutation(n); a, b = p[: n // 2], p[n // 2:]; R = proc(X[a], T[a], block); r.append(cor(X[b] @ R, T[b]))
    return float(np.mean(r))
print("people with all items:", int(ok.sum()), "| columns:", Y.shape[1])
out = {"n": int(ok.sum()), "models": {}}
Xs = {(m, l): mat(lambda j, m=m, l=l: getz(m, l, j)) for m in A.NINE for l in LANGS}
for m in A.NINE:
    X = Xs[(m, "en")]; o = {"identity": cor(X, Y), "procrustes_block_cv": cv(X, Y, True), "procrustes_full_cv": cv(X, Y, False),
                         "en_es_identity": cor(Xs[(m, "en")], Xs[(m, "es")]) if "es" in LANGS else float("nan"), "en_es_procrustes_full_cv": cv(Xs[(m, "es")], Xs[(m, "en")]) if "es" in LANGS else float("nan")}
    out["models"][m] = o; print(f"{m[:30]:30s} vs answers: identity {o['identity']:.3f} block-Procrustes {o['procrustes_block_cv']:.3f} full-Procrustes {o['procrustes_full_cv']:.3f} | EN-ES identity {o['en_es_identity']:.3f} Procrustes {o['en_es_procrustes_full_cv']:.3f}")
ids = [(a, b) for i, a in enumerate(A.NINE) for b in A.NINE[i + 1:]]
mm_id = [cor(Xs[(a, "en")], Xs[(b, "en")]) for a, b in ids]; mm_pr = [cv(Xs[(a, "en")], Xs[(b, "en")], False, 10) for a, b in ids]
out["model_model"] = {"identity_median": float(np.median(mm_id)), "procrustes_cv_median": float(np.median(mm_pr))}
print("model-to-model (EN): identity median", round(np.median(mm_id), 3), "Procrustes CV median", round(np.median(mm_pr), 3))
# human split-half ceiling: answers of half the people cannot be compared; report the cohort regression's identity agreement instead is not available here
json.dump(out, open(f"procrustes-persons-{BLK}.json", "w"), indent=1)
# reference: the full-cohort persona regression (COH) on the same people, ANES only
if BLK == "v355":
    a = A; t = M.test_inputs(); c = a.cohort(); ct = M.cohort_targets(); Xc, Xt = a.onehot(c), a.onehot(t); C = []
    for j, x in enumerate(ITEMS):
        yy = ct[x].to_numpy(); w = ~np.isnan(yy); p, _ = a.coh_fit(Xc[w], yy[w].astype(int), Xt, K[j]); C.append(p[ok] - p[ok].mean(0))
    XC = np.hstack(C); out["COH"] = {"identity": cor(XC, Y), "procrustes_full_cv": cv(XC, Y)}
    sims = [cor(Xs[(m, "en")], XC) for m in A.NINE]; out["model_COH_identity_median"] = float(np.median(sims))
    print("COH vs answers: identity", round(out["COH"]["identity"], 3), "Procrustes", round(out["COH"]["procrustes_full_cv"], 3), "| model-to-COH identity median", round(np.median(sims), 3))
    json.dump(out, open(f"procrustes-persons-{BLK}.json", "w"), indent=1)
