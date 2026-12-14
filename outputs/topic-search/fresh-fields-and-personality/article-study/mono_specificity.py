"""Post hoc (2026-12-14, after review v5): is H103 specific? On the sealed v3.60 forecasts, compare per-person Brier correlations with
(i) persona-free controls: the cohort marginal and bootstrap-resampled marginals; (ii) difficulty-adjusted excess loss over the marginal;
(iii) partial correlation given the marginal's loss."""
import json, numpy as np, anes_v360 as M
a = M.a; z = np.load(M.W / "forecasts.npz"); man = json.loads(M.MAN.read_text())
t = M.test_inputs(); yt = M.test_targets(); c = a.cohort(); ct = M.cohort_targets(); Xc, Xt = a.onehot(c), a.onehot(t)
J = len(M.ITEMS); K = [len(M.Q[v][1]) for v in M.ITEMS]; n = len(t); tested = [m for m in M.MODELS if man["gate"][m]["passed"]]
y = [yt[v].to_numpy() for v in M.ITEMS]; ok = [~np.isnan(v) for v in y]; OH = [np.eye(K[j])[np.nan_to_num(y[j], nan=1).astype(int) - 1] for j in range(J)]
P = {m: [z[f"{m}|{j}"].astype(float) for j in range(J)] for m in tested}; COH, MARG, BOOT = [], [], [[] for _ in range(9)]
rng = np.random.default_rng(1)
for j, v in enumerate(M.ITEMS):
    yy = ct[v].to_numpy(); w = ~np.isnan(yy); yc = yy[w].astype(int)
    COH.append(np.asarray(a.coh_fit(Xc[w], yc, Xt, K[j])[0], float))
    MARG.append(np.tile(np.bincount(yc - 1, minlength=K[j]) / len(yc), (n, 1)))
    for b in range(9):
        s = rng.choice(yc, 100); BOOT[b].append(np.tile((np.bincount(s - 1, minlength=K[j]) + .5) / (100 + .5 * K[j]), (n, 1)))
def pp(F):
    L = np.zeros(n); cnt = np.zeros(n)
    for j in range(J): L[ok[j]] += ((F[j][ok[j]] - OH[j][ok[j]]) ** 2).sum(1); cnt[ok[j]] += 1
    return L / np.maximum(cnt, 1)
Lm = {m: pp(P[m]) for m in tested}; Lc, L0 = pp(COH), pp(MARG); Lb = [pp(B) for B in BOOT]
cor = lambda u, v: float(np.corrcoef(u, v)[0, 1]); med = lambda x: float(np.median(x))
pairs = [(x, y_) for i, x in enumerate(tested) for y_ in tested[i + 1:]]
def pc(u, v, w):  # partial corr given w
    ru = u - np.polyval(np.polyfit(w, u, 1), w); rv = v - np.polyval(np.polyfit(w, v, 1), w); return cor(ru, rv)
o = {"raw_model_model": med([cor(Lm[x], Lm[y_]) for x, y_ in pairs]), "raw_model_COH": med([cor(Lm[x], Lc) for x in tested]),
     "persona_free_boot100_pairs": med([cor(Lb[i], Lb[k]) for i in range(9) for k in range(i + 1, 9)]), "persona_free_boot_vs_COH": med([cor(L, Lc) for L in Lb]),
     "model_vs_marginal": med([cor(Lm[x], L0) for x in tested]), "COH_vs_marginal": cor(Lc, L0),
     "excess_model_model": med([cor(Lm[x] - L0, Lm[y_] - L0) for x, y_ in pairs]), "excess_model_COH": med([cor(Lm[x] - L0, Lc - L0) for x in tested]),
     "partial_model_model": med([pc(Lm[x], Lm[y_], L0) for x, y_ in pairs]), "partial_model_COH": med([pc(Lm[x], Lc, L0) for x in tested])}
for k, v in o.items(): print(f"{k:28s} {v:.3f}")
json.dump(o, open("mono-specificity-v360.json", "w"), indent=1)
