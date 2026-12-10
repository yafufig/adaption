"""Post hoc controls, part 3 (after a third internal review): the same priors as part 2, but every prior -- the LLM one
included -- gets the kappa grid (0, 0.05, 0.1, 0.25, 0.5, 0.75, 1) chosen by CV inside N, so any noisy prior can fall back
to the item means (kappa = 0 gives P1). Added rival: EXTERNAL, correlations from a separate open sample (the 1,600 IPIP-4
test people, disjoint from the cohort and from the reserve), standing in for a published correlation table (IPIP only).
Data-derived priors (BLOCK, LWK, FA2K) are now re-estimated inside every CV fold, so the choice of kappa does not see the
held-out fold (in part 2 they were estimated on all N people before the CV, which made the CV favour kappa = 1).
Same people and subsample seeds as parts 1-2."""
import json
import numpy as np
import llm_prior_explore as lp
import llm_prior_controls2 as c2
import reserve2 as r

lp.KAPS = (0.0, 0.05, 0.1, 0.25, 0.5, 0.75, 1.0)


def fit_data(Xf, Yf, Xt, make):
    """kappa by 5-fold CV with the prior re-estimated on the training folds only; final prior from all N people."""
    n = len(Xf); fold = np.arange(n) % 5; e = np.zeros(len(lp.KAPS))
    for k in range(5):
        a, b = fold != k, fold == k; R = make(np.c_[Xf[a], Yf[a]])
        for i, kap in enumerate(lp.KAPS): e[i] += np.square(lp.cond(Xf[a], Yf[a], Xf[b], lp.att(R, kap), 1.0) - Yf[b]).sum()
    kap = lp.KAPS[int(np.argmin(e))]; return lp.cond(Xf, Yf, Xt, lp.att(make(np.c_[Xf, Yf]), kap), 1.0)


def evaluate(train, x, y, H, T, P, dom, seed, NS=(20, 50, 100), S=200):
    g = np.random.default_rng(seed); out = {}; dr = np.random.default_rng(42); n = len(y)
    data_priors = {"BLOCK": None, "LWK": c2.lwk_R, "FA2K": c2.fa2_R}
    for N in NS:
        E = {k: np.zeros((S, n)) for k in ("P4CV", *data_priors, *P)}
        for s in range(S):
            ix = g.choice(len(train), N, replace=False); tr = train[ix].astype(float); acc = {k: [] for k in E}
            for c in H:
                Xf, Yf, Xt = tr[:, c], tr[:, T], x[:, c]; cols = np.r_[c, T]; dcols = dom[cols]
                acc["P4CV"].append(r.tuned(Xf, Yf, Xt, np.arange(N) % 5))
                acc["BLOCK"].append(fit_data(Xf, Yf, Xt, lambda Z: c2.block_R(Z, dcols)))
                acc["LWK"].append(fit_data(Xf, Yf, Xt, c2.lwk_R)); acc["FA2K"].append(fit_data(Xf, Yf, Xt, c2.fa2_R))
                for k, R in P.items(): acc[k].append(lp.fit(Xf, Yf, Xt, R[np.ix_(cols, cols)])[0])
            for k in E: E[k][s] = np.mean([np.square(p - y).mean(1) for p in acc[k]], 0)
        q = {k: float(np.median(v.mean(1))) for k, v in E.items()}; B = 1000; bi = dr.integers(n, size=(B, n)); bs = dr.integers(S, size=(B, S))
        for k in E:
            if k == "P4CV": continue
            for ref in ("P4CV", "LLM"):
                if k == ref: continue
                d = E[k] - E[ref]; boot = np.array([np.median(d[bs[b]][:, bi[b]].mean(1)) for b in range(B)])
                q[f"{k}_minus_{ref}"] = {"median": float(np.median(d.mean(1))), "ci95": np.quantile(boot, [.025, .975]).tolist()}
        out[N] = q; print(N, json.dumps({k: (round(v, 4) if isinstance(v, float) else (round(v["median"], 4), [round(t, 4) for t in v["ci95"]])) for k, v in q.items()}), flush=True)
    return out


def main():
    o = {"plan": "post hoc controls part 3", "kappa_grid": lp.KAPS}
    import reserve5 as r5m
    from adapter_identity_ipip import load_ipip
    train, st, H = r.cohort(); x = r.inputs(); y = r.targets(); P = r5m.priors(); dom = np.repeat(np.arange(5), 10)
    _, test4, *_ = load_ipip(r.ARCH, offset=10800)
    PI = {"LLM": P["llm-mean"], "EMBED": c2.embed_R([" ".join(str(s).split()) for s in st]), "EXTERNAL": lp.psd(np.corrcoef(test4.astype(float), rowvar=False)),
          "ORACLE": lp.psd(np.corrcoef(train.astype(float), rowvar=False))}
    o["ipip5_reserve_3200_3999"] = evaluate(train, x, y, H, r.T, PI, dom, 3131)
    import np100_prior as npm
    tr, te, H2, T2, items, info = npm.data(); P2, _ = npm.priors(); dom2 = np.repeat(np.arange(5), [12, 13, 12, 3, 10])
    PI2 = {"LLM": P2["llm-mean"], "EMBED": c2.embed_R(items), "ORACLE": lp.psd(np.corrcoef(tr, rowvar=False))}
    o["np100"] = evaluate(tr, te, te[:, T2], H2, T2, PI2, dom2, 3232)
    (r.HERE / "llm-prior-controls3.json").write_text(json.dumps(o, indent=1) + "\n")


if __name__ == "__main__":
    main()
