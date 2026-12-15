"""Post hoc (2026-12-15, candidate, unreviewed): effective number of independent forecasters among the language models.
Per person, excess Brier over the cohort shares e_m = L_m - L_0 (difficulty removed). For a set S of forecasters,
n_eff(S) = mean_m Var(e_m) / Var(mean_{m in S} e_m)  (Kish-type design effect on per-person errors).
Also the realised Brier of the averaged forecast against the mean single-model Brier, and what adding COH does."""
import json, sys, numpy as np, importlib
blk = sys.argv[1]; M = importlib.import_module({"v360": "anes_v360", "v361": "anes_v361"}[blk]); a = M.a
man = json.loads(M.MAN.read_text()); z = np.load(M.W / "forecasts.npz")
t = M.test_inputs(); yt = M.test_targets(); c = a.cohort(); ct = M.cohort_targets(); Xc, Xt = a.onehot(c), a.onehot(t)
J = len(M.ITEMS); K = [len(M.Q[v][1]) for v in M.ITEMS]; n = len(t); T = [m for m in M.MODELS if man["gate"][m]["passed"]]
y = [yt[v].to_numpy() for v in M.ITEMS]; ok = [~np.isnan(v) for v in y]; OH = [np.eye(K[j])[np.nan_to_num(y[j], nan=1).astype(int) - 1] for j in range(J)]
COH, MARG = [], []
for j, v in enumerate(M.ITEMS):
    yy = ct[v].to_numpy(); w = ~np.isnan(yy); yc = yy[w].astype(int)
    COH.append(np.asarray(a.coh_fit(Xc[w], yc, Xt, K[j])[0], float)); MARG.append(np.tile(np.bincount(yc - 1, minlength=K[j]) / len(yc), (n, 1)))
P = {m: [z[f"{m}|{j}"].astype(float) for j in range(J)] for m in T}; P["COH"] = COH
def pp(F):
    L = np.zeros(n); cnt = np.zeros(n)
    for j in range(J): L[ok[j]] += ((F[j][ok[j]] - OH[j][ok[j]]) ** 2).sum(1); cnt[ok[j]] += 1
    return L / np.maximum(cnt, 1)
L0 = pp(MARG); E = {m: pp(P[m]) - L0 for m in P}
def neff(S):
    X = np.array([E[m] for m in S]); return float(X.var(1).mean() / X.mean(0).var())
def avgF(S): return [np.mean([P[m][j] for m in S], 0) for j in range(J)]
br = lambda F: float(pp(F).mean())
rng = np.random.default_rng(0); res = {"T": len(T), "neff_all_llm": neff(T), "neff_llm_plus_coh": neff(T + ["COH"]),
  "brier_mean_single_llm": float(np.mean([br(P[m]) for m in T])), "brier_avg_llm": br(avgF(T)), "brier_COH": br(COH), "brier_avg_llm_plus_coh": br(avgF(T + ["COH"]))}
# neff as a function of k random LLMs, and with COH
for k in range(1, len(T) + 1):
    s = [list(rng.choice(T, k, replace=False)) for _ in range(30)]
    res[f"k{k}"] = {"neff": float(np.mean([neff(x) for x in s])) if k > 1 else 1.0, "neff_plus_coh": float(np.mean([neff(x + ["COH"]) for x in s])),
                    "brier_avg": float(np.mean([br(avgF(x)) for x in s])), "brier_avg_plus_coh": float(np.mean([br(avgF(x + ["COH"])) for x in s]))}
json.dump(res, open(f"eff-n-{blk}.json", "w"), indent=1)
print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items() if not k.startswith("k")})
for k in range(1, len(T) + 1): r = res[f"k{k}"]; print(k, {q: round(v, 4) for q, v in r.items()})
