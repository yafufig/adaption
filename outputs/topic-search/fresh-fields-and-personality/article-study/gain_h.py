"""Shift-invariant personalisation gain per person: H = 2<D, Y - Ybar_cell> - |D|^2 with D = F - B (B the model's cell mean),
Ybar_cell the observed answer shares in the person's party x ideology cell for the item; summed over answered items, averaged per person.
Correlation of H between models vs with COH's own H, and under permutation."""
import json, sys, importlib, numpy as np
blk = sys.argv[1]; M = importlib.import_module({"v360": "anes_v360", "v361": "anes_v361"}[blk]); a = M.a
man = json.loads(M.MAN.read_text()); z = np.load(M.W / "forecasts.npz"); t = M.test_inputs(); yt = M.test_targets(); c = a.cohort(); ct = M.cohort_targets(); Xc, Xt = a.onehot(c), a.onehot(t)
J = len(M.ITEMS); K = [len(M.Q[v][1]) for v in M.ITEMS]; n = len(t); T = [m for m in M.MODELS if man["gate"][m]["passed"]]
y = [yt[v].to_numpy() for v in M.ITEMS]; ok = [~np.isnan(v) for v in y]; OH = [np.eye(K[j])[np.nan_to_num(y[j], nan=1).astype(int) - 1] for j in range(J)]
pid, ide = t.V241227x.to_numpy(), t.V241177.to_numpy(); cell = np.where(pid <= 3, 0, np.where(pid >= 5, 2, 1)) * 3 + np.where(ide <= 3, 0, np.where((ide >= 5) & (ide <= 7), 2, 1))
COH = []
for j, v in enumerate(M.ITEMS):
    yy = ct[v].to_numpy(); w = ~np.isnan(yy); COH.append(np.asarray(a.coh_fit(Xc[w], yy[w].astype(int), Xt, K[j])[0], float))
def Hstat(Fs):
    S = np.zeros(n); cnt = np.zeros(n)
    for j in range(J):
        o = ok[j]; F = Fs[j]; B = np.zeros_like(F); Yb = np.zeros_like(F)
        for q in np.unique(cell):
            u = cell == q; B[u] = F[u].mean(0); uo = u & o; Yb[u] = OH[j][uo].mean(0) if uo.any() else 0
        D = F - B; h = 2 * (D * (OH[j] - Yb)).sum(1) - (D ** 2).sum(1); S[o] += h[o]; cnt[o] += 1
    return S / np.maximum(cnt, 1)
H = {m: Hstat([z[f"{m}|{j}"].astype(float) for j in range(J)]) for m in T}; Hc = Hstat(COH)
cor = lambda u, v: float(np.corrcoef(u, v)[0, 1]); pairs = [(x, y_) for i, x in enumerate(T) for y_ in T[i + 1:]]; rng = np.random.default_rng(0)
o = {"model_model_median": float(np.median([cor(H[x], H[y_]) for x, y_ in pairs])), "model_COH_median": float(np.median([cor(H[x], Hc) for x in T])),
     "permutation_95": float(np.quantile([abs(cor(H[x], rng.permutation(H[y_]))) for x, y_ in pairs for _ in range(20)], .95)), "mean_H": {m: float(H[m].mean()) for m in T}, "mean_H_COH": float(Hc.mean())}
json.dump(o, open(f"gain-h-{blk}.json", "w"), indent=1); print(blk, {k: (round(v, 3) if isinstance(v, float) else '') for k, v in o.items() if not isinstance(v, dict)})
