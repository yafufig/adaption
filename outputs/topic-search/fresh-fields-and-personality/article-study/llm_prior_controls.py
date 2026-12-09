"""Post hoc controls for v3.31/v3.32 (written after both registered runs): does any data-only structured covariance on the
same N people do what the LLM prior does? Same Gaussian conditional mean, same subsample seeds and people as the registered
runs; only the correlation source changes:
  LW     Ledoit-Wolf shrinkage of the N people's covariance (sklearn), no LLM;
  FA-k   factor-analysis covariance with k in {1,2,3,5} factors chosen by 5-fold CV inside N (sklearn), no LLM;
  LLM    the registered prior (four-model mean, kappa by CV inside N) -- recomputed for a paired comparison.
Corpora: IPIP-5 reserve rows 3200-3999 (targets opened by v3.31) and 100NP (v3.32). N in (20, 50, 100). 200 subsamples."""
import json, sys
import numpy as np
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import FactorAnalysis
import llm_prior_explore as lp
import reserve2 as r

KS = (1, 2, 3, 5)


def cond_cov(Xf, Yf, Xt, C):
    Z = np.c_[Xf, Yf]; mu = Z.mean(0); h = Xf.shape[1]
    return mu[h:] + (Xt - mu[:h]) @ np.linalg.solve(C[:h, :h] + 1e-6 * np.eye(h), C[:h, h:])


def lw(Xf, Yf, Xt): return cond_cov(Xf, Yf, Xt, LedoitWolf().fit(np.c_[Xf, Yf]).covariance_)


def fa_cov(Z, k): return FactorAnalysis(k, random_state=0).fit(Z).get_covariance()


def fa(Xf, Yf, Xt):
    n = len(Xf); fold = np.arange(n) % 5; e = np.zeros(len(KS))
    for f in range(5):
        a, b = fold != f, fold == f
        for i, k in enumerate(KS):
            if k < a.sum() - 1: e[i] += np.square(cond_cov(Xf[a], Yf[a], Xf[b], fa_cov(np.c_[Xf[a], Yf[a]], k)) - Yf[b]).sum()
            else: e[i] += np.inf
    k = KS[int(np.argmin(e))]; return cond_cov(Xf, Yf, Xt, fa_cov(np.c_[Xf, Yf], k))


def evaluate(train, x, y, H, T, R, seed, NS=(20, 50, 100), S=200):
    g = np.random.default_rng(seed); out = {}; dr = np.random.default_rng(42); n = len(y)
    for N in NS:
        E = {k: np.zeros((S, n)) for k in ("P4CV", "LW", "FA", "LLM")}
        for s in range(S):
            ix = g.choice(len(train), N, replace=False); tr = train[ix].astype(float); acc = {k: [] for k in E}
            for c in H:
                Xf, Yf, Xt = tr[:, c], tr[:, T], x[:, c]; cols = np.r_[c, T]
                acc["P4CV"].append(r.tuned(Xf, Yf, Xt, np.arange(N) % 5)); acc["LW"].append(lw(Xf, Yf, Xt)); acc["FA"].append(fa(Xf, Yf, Xt))
                acc["LLM"].append(lp.fit(Xf, Yf, Xt, R[np.ix_(cols, cols)])[0])
            for k in E: E[k][s] = np.mean([np.square(p - y).mean(1) for p in acc[k]], 0)
        q = {k: float(np.median(v.mean(1))) for k, v in E.items()}; B = 1000; bi = dr.integers(n, size=(B, n)); bs = dr.integers(S, size=(B, S))
        for name, d in (("LW_minus_P4CV", E["LW"] - E["P4CV"]), ("FA_minus_P4CV", E["FA"] - E["P4CV"]), ("LLM_minus_P4CV", E["LLM"] - E["P4CV"]),
                        ("LLM_minus_LW", E["LLM"] - E["LW"]), ("LLM_minus_FA", E["LLM"] - E["FA"])):
            boot = np.array([np.median(d[bs[b]][:, bi[b]].mean(1)) for b in range(B)])
            q[name] = {"median": float(np.median(d.mean(1))), "ci95": np.quantile(boot, [.025, .975]).tolist()}
        out[N] = q; print(N, json.dumps({k: (round(v, 4) if isinstance(v, float) else (round(v["median"], 4), [round(t, 4) for t in v["ci95"]])) for k, v in q.items()}), flush=True)
    return out


def main():
    o = {"plan": "post hoc controls for v3.31/v3.32", "status": "exploratory, after both registered runs"}
    import reserve5 as r5m
    train, st, H = r.cohort(); x = r.inputs(); y = r.targets(); P = r5m.priors()
    o["ipip5_reserve_3200_3999"] = evaluate(train, x, y, H, r.T, P["llm-mean"], 3131)
    import np100_prior as npm
    tr, te, H2, T2, items, info = npm.data(); P2, _ = npm.priors()
    o["np100"] = evaluate(tr, te, te[:, T2], H2, T2, P2["llm-mean"], 3232)
    (r.HERE / "llm-prior-controls.json").write_text(json.dumps(o, indent=1) + "\n")


if __name__ == "__main__":
    main()
