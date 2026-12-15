"""Leave-own-answer-out group shares on GSS blocks with local forecasts (v3.56, v3.59): Yhat_i = Ybar_{c,-i} + t (F_i - Fbar_{c,-i}),
t optimal after the fact (optimistic for the models), cells party x ideology as in the blocks' code; against the block's COH forecasts."""
import json, sys, importlib, numpy as np
blk = sys.argv[1]; M = importlib.import_module({"v356": "gss_v356", "v359": "gss_v359"}[blk]); b = M.b
man = json.loads(b.MAN.read_text()); z = np.load(b.W / "forecasts.npz"); A = M.all_inputs(); assert (A.id.to_numpy() == z["ids"]).all()
Y = M._targets(A.id.to_numpy()); te = np.arange(M.NTEST); A = A.iloc[te]; T = [m for m in b.MODELS if man["gate"][m]["passed"]]
J = len(M.ITEMS); K = [len(b.Q[x][1]) for x in M.ITEMS]
y = [Y[x].to_numpy()[te] for x in M.ITEMS]; ok = [np.isfinite(v) for v in y]; OH = [np.eye(K[j])[np.nan_to_num(y[j], nan=1).astype(int) - 1] for j in range(J)]
pid, ide = A.partyid.to_numpy(), A.polviews.to_numpy(); cell = np.where(pid <= 2, 0, np.where(pid >= 4, 2, 1)) * 3 + np.where(ide <= 3, 0, np.where(ide >= 5, 2, 1))
NOBS = sum(o.sum() for o in ok)
def brier(Fs): return float(sum(((Fs[j][ok[j]] - OH[j][ok[j]]) ** 2).sum() for j in range(J)) / NOBS)
COH = [z[f"COH|{j}"].astype(float)[te] for j in range(J)]; bc = brier(COH); res = {}
for m in T:
    F_ = [z[f"{m}|{j}"].astype(float)[te] for j in range(J)]; A_ = B_ = C_ = 0.0; Af = Bf = Cf = 0.0
    for j in range(J):
        o = ok[j]; F = F_[j][o]; Yo = OH[j][o]; cc = cell[o]
        for q in np.unique(cc):
            u = cc == q; nq = u.sum()
            if nq < 2: continue
            Yb = (Yo[u].sum(0) - Yo[u]) / (nq - 1); Fb = (F[u].sum(0) - F[u]) / (nq - 1); e0 = Yo[u] - Yb; d = F[u] - Fb
            A_ += (e0 ** 2).sum(); B_ += (e0 * d).sum(); C_ += (d ** 2).sum()
            e1 = Yo[u] - Yo[u].mean(0); d1 = F[u] - F[u].mean(0); Af += (e1 ** 2).sum(); Bf += (e1 * d1).sum(); Cf += (d1 ** 2).sum()
    res[m] = {"loo": float((A_ - B_ ** 2 / C_) / NOBS), "full": float((Af - Bf ** 2 / Cf) / NOBS), "brier_model": brier(F_)}
o = {"brier_COH": bc, "models": res, "COH_better_loo": int(sum(v["loo"] > bc for v in res.values())), "COH_better_full": int(sum(v["full"] > bc for v in res.values())), "T": len(T)}
json.dump(o, open(f"gss-loo-{blk}.json", "w"), indent=1); print(blk, "COH", round(bc, 4), "LOO: COH better", o["COH_better_loo"], "/", len(T), "| with own answer:", o["COH_better_full"], "/", len(T), "| min LOO", round(min(v["loo"] for v in res.values()), 4))
