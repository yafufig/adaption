"""Post hoc (2026-12-15, after review 4.3): (1) exact risk curve R(t) of F_t = B + t(F - B) per model (Brier is quadratic in t),
optimal t*, share of the attainable gain realised at t = 0.6, and the best attainable Brier against the cohort shares and COH;
(2) monoculture of the personalisation gain G_m = loss(B_m) - loss(F_m) per person (free of shared item-level error), model-model vs
a permutation control and vs COH's own gain over its group mean."""
import json, sys, importlib, numpy as np
blk = sys.argv[1]; M = importlib.import_module({"v360": "anes_v360", "v361": "anes_v361"}[blk]); a = M.a
man = json.loads(M.MAN.read_text()); z = np.load(M.W / "forecasts.npz"); t = M.test_inputs(); yt = M.test_targets(); c = a.cohort(); ct = M.cohort_targets(); Xc, Xt = a.onehot(c), a.onehot(t)
J = len(M.ITEMS); K = [len(M.Q[v][1]) for v in M.ITEMS]; n = len(t); T = [m for m in M.MODELS if man["gate"][m]["passed"]]
y = [yt[v].to_numpy() for v in M.ITEMS]; ok = [~np.isnan(v) for v in y]; OH = [np.eye(K[j])[np.nan_to_num(y[j], nan=1).astype(int) - 1] for j in range(J)]
pid, ide = t.V241227x.to_numpy(), t.V241177.to_numpy(); cell = np.where(pid <= 3, 0, np.where(pid >= 5, 2, 1)) * 3 + np.where(ide <= 3, 0, np.where((ide >= 5) & (ide <= 7), 2, 1))
COH, MARG = [], []
for j, v in enumerate(M.ITEMS):
    yy = ct[v].to_numpy(); w = ~np.isnan(yy); yc = yy[w].astype(int)
    COH.append(np.asarray(a.coh_fit(Xc[w], yc, Xt, K[j])[0], float)); MARG.append(np.tile(np.bincount(yc - 1, minlength=K[j]) / len(yc), (n, 1)))
def gm(F):
    B = np.zeros_like(F)
    for q in np.unique(cell): u = cell == q; B[u] = F[u].mean(0)
    return B
def brier(Fs): return float(np.nanmean(np.concatenate([((Fs[j][ok[j]] - OH[j][ok[j]]) ** 2).sum(1) for j in range(J)])))
def pp(Fs):
    L = np.zeros(n); cnt = np.zeros(n)
    for j in range(J): L[ok[j]] += ((Fs[j][ok[j]] - OH[j][ok[j]]) ** 2).sum(1); cnt[ok[j]] += 1
    return L / np.maximum(cnt, 1)
out = {"brier_marginal": brier(MARG), "brier_COH": brier(COH), "models": {}}; G = {}
for m in T:
    F = [z[f"{m}|{j}"].astype(float) for j in range(J)]; B = [gm(f) for f in F]
    R = lambda s: brier([b + s * (f - b) for f, b in zip(F, B)])
    r0, r1, rh = R(0), R(1), R(0.5); V = (0.5 * r0 + 0.5 * r1 - rh) / 0.25; beta = 0.5 * (1 - (r1 - r0) / V); rmin = r0 - V * beta ** 2; r6 = R(0.6)
    out["models"][m] = {"R0": r0, "R1": r1, "R06": r6, "t_star": beta, "R_min": rmin, "share_of_gain_at_0.6": (min(r0, r1) - r6) / (min(r0, r1) - rmin) if min(r0, r1) > rmin else None,
                        "share_vs_R1": (r1 - r6) / (r1 - rmin), "beats_marginal_at_optimum": rmin < out["brier_marginal"]}
    G[m] = pp(B) - pp(F)
Bc = [gm(f) for f in COH]; G["COH"] = pp(Bc) - pp(COH)
cor = lambda u, v: float(np.corrcoef(u, v)[0, 1]); pairs = [(x, y_) for i, x in enumerate(T) for y_ in T[i + 1:]]
rng = np.random.default_rng(0)
perm = [cor(G[x], rng.permutation(G[y_])) for x, y_ in pairs for _ in range(20)]
out["gain_monoculture"] = {"model_model_median": float(np.median([cor(G[x], G[y_]) for x, y_ in pairs])), "model_COH_median": float(np.median([cor(G[x], G["COH"]) for x in T])),
                           "permutation_95": float(np.quantile(np.abs(perm), .95))}
out["pooled"] = {"R0": float(np.mean([v["R0"] for v in out["models"].values()])), "R1": float(np.mean([v["R1"] for v in out["models"].values()])), "R06": float(np.mean([v["R06"] for v in out["models"].values()])), "Rmin": float(np.mean([v["R_min"] for v in out["models"].values()]))}
P = out["pooled"]; out["pooled"]["share_of_attainable_gain_vs_R1"] = (P["R1"] - P["R06"]) / (P["R1"] - P["Rmin"])
json.dump(out, open(f"repair-limit-{blk}.json", "w"), indent=1)
print(blk, "marginal", round(out["brier_marginal"], 5), "COH", round(out["brier_COH"], 5))
for m, v in out["models"].items(): print(f"  {m[:24]:24s} R1 {v['R1']:.5f} R0.6 {v['R06']:.5f} Rmin {v['R_min']:.5f} t* {v['t_star']:.2f} beats shares at optimum: {v['beats_marginal_at_optimum']}")
print("pooled", {k: round(v, 5) for k, v in out["pooled"].items()}); print("gain monoculture", {k: round(v, 3) for k, v in out["gain_monoculture"].items()})
