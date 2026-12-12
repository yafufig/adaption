"""Exploratory sensitivity (post hoc on opened v3.52 data, 2026-12-12), prompted by the second adversarial review: an INDUCTIVE level correction.
The registered correction compared the model's mean prediction over the test people with the N cohort people's answers. Here the model is also
queried on 400 cohort (2021-22) people; for a calibration set of N of them, the correction is mean(Y - f(X)) on those N people (the rectifier of
prediction-powered inference), added to the model's test predictions. Three models (GLM-5.2, Gemma-4-31B, Qwen3.5-397B).
collect SHARD SHARDS | run"""
import json, sys
import numpy as np, pandas as pd
import gss_v352 as v
b, g = v.b, v.g
MODELS3 = ("glm-5.2", "gemma-4-31b-it", "qwen3.5-397b"); W = g.ROOT / "work/gss/v352cal"; NCAL = 400
def cal_inputs():
    c = b.cohort().copy(); c["id"] = (c.year.astype(int) * 100000 + c.id.astype(int)); ix = np.sort(np.random.default_rng(9393).permutation(len(c))[:NCAL])
    return c.iloc[ix].reset_index(drop=True)
if __name__ == "__main__" and sys.argv[1] == "collect":
    b.W = W; b.MODELS = MODELS3; b.test_inputs = lambda: cal_inputs()[["id"] + g.PERSONA]; W.mkdir(parents=True, exist_ok=True)
    b.collect(int(sys.argv[2]), int(sys.argv[3])); sys.exit()
if __name__ == "__main__" and sys.argv[1] == "run":
    cal = cal_inputs(); C = {json.loads(l)["key"]: json.loads(l) for p in W.glob("cache-*.jsonl") for l in p.open()}
    t = v.test_inputs(); yt = b.test_targets(); z = np.load(g.ROOT / "work/gss/v352/forecasts.npz")
    J = range(len(b.ITEMS)); K = [len(b.Q[x][1]) for x in b.ITEMS]; ok = [yt[x].notna().to_numpy() for x in b.ITEMS]
    OH = [np.eye(K[j])[np.nan_to_num(yt[x].to_numpy(), nan=1).astype(int) - 1] for j, x in enumerate(b.ITEMS)]
    def ind(P): return float(np.mean([np.square(P[j][ok[j]] - OH[j][ok[j]]).sum(1).mean() for j in J]))
    aw = json.load(open(g.HERE / "v352-added-worth.json")); env = {int(k): v_ for k, v_ in aw["envelope"].items()}
    def inv(e):
        Ns = sorted(env); B = [env[n] for n in Ns]
        if e >= B[0]: return 20.0
        for (n0, b0), (n1, b1) in zip(zip(Ns, B), zip(Ns[1:], B[1:])):
            if b1 <= e <= b0 and b0 > b1: return float(np.exp(np.log(n0) + (np.log(n1) - np.log(n0)) * (b0 - e) / (b0 - b1)))
        return float(Ns[-1])
    rng = np.random.default_rng(9494); out = {"note": __doc__, "models": {}}
    for m in MODELS3:
        F = []; miss = 0
        for _, r in cal.iterrows():
            q = C.get(f"{m}|{int(r.id)}"); miss += not (q and q["probs"])
            F.append(q["probs"] if q and q["probs"] else None)
        keep = np.array([f is not None for f in F]); Fc = [np.array([F[i][j] for i in range(len(F)) if keep[i]]) for j in J]; calk = cal[keep].reset_index(drop=True)
        T = [z[f"{m}|{j}"].astype(float) for j in J]; res = {"missing_or_invalid": int(miss)}
        for N in (50, 100, 200):
            L = []
            for s in range(40):
                ix = rng.choice(len(calk), N, replace=False); P = []
                for j, x in enumerate(b.ITEMS):
                    y = calk[x].to_numpy()[ix]; okc = y == y; Y = np.eye(K[j])[y[okc].astype(int) - 1]
                    delta = (Y - Fc[j][ix][okc]).mean(0) if okc.sum() else 0.0
                    q = np.clip(T[j] + delta, 1e-6, None); P.append(q / q.sum(1, keepdims=True))
                L.append(ind(P))
            e = float(np.mean(L)); res[str(N)] = {"brier": e, "N_prime": inv(e), "registered_transductive_N_prime": aw["models"][m][str(N)]["N_prime"]}
        out["models"][m] = res; print(m, {k: (round(v_["N_prime"]), round(v_["registered_transductive_N_prime"])) if isinstance(v_, dict) else v_ for k, v_ in res.items()}, flush=True)
    json.dump(out, open(g.HERE / "v352-inductive-level.json", "w"), indent=1, default=float)
