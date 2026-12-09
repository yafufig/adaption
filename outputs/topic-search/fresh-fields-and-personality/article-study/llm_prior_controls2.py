"""Post hoc controls, part 2 (after an internal review of v1.9): priors that use the questionnaire's structure without an LLM.
All use the same Gaussian conditional and kappa-by-CV fit as the registered LLM prior (lp.fit), same subsamples and people.
  BLOCK  keyed block-constant correlations estimated from the N people: items get a sign from their correlation with
         their domain's mean in the N people; r_ij = s_i s_j * c(d_i, d_j), c = mean signed inter-item correlation within
         and between domains in the N people (uses the published domain assignment).
  EMBED  cosine similarity of all-mpnet-base-v2 embeddings of the item texts (no person data, no LLM judgement).
  ORACLE correlations of the whole cohort pool (2,000 IPIP-4 people; 188 for 100NP) -- an upper bound, not a rival.
  LWK    Ledoit-Wolf covariance of the N people turned into a correlation matrix, then the same kappa-by-CV fit;
  FA2K   two-factor factor-analysis correlation of the N people, then the same kappa-by-CV fit;
  LLM    the registered four-model prior, recomputed for paired differences."""
import json
import numpy as np
import llm_prior_explore as lp
import reserve2 as r


def block_R(Z, dom):
    C = np.corrcoef(Z, rowvar=False); C = np.nan_to_num(C); k = len(dom); s = np.ones(k)
    for d in np.unique(dom):
        m = dom == d; ref = Z[:, m].mean(1)
        for i in np.where(m)[0]:
            c = np.corrcoef(Z[:, i], ref)[0, 1]; s[i] = 1 if not np.isfinite(c) or c >= 0 else -1
    S = C * np.outer(s, s); R = np.eye(k); ds = np.unique(dom)
    for a in ds:
        for b in ds:
            ia, ib = np.where(dom == a)[0], np.where(dom == b)[0]; blk = S[np.ix_(ia, ib)]
            v = blk[~np.eye(len(ia), dtype=bool)].mean() if a == b else blk.mean()
            R[np.ix_(ia, ib)] = v
    R = R * np.outer(s, s); np.fill_diagonal(R, 1); return lp.psd(R)


def embed_R(texts):
    import torch, transformers as tf
    repo = "sentence-transformers/all-mpnet-base-v2"; tok = tf.AutoTokenizer.from_pretrained(repo); m = tf.AutoModel.from_pretrained(repo, use_safetensors=True).eval()
    b = tok(list(texts), padding=True, return_tensors="pt")
    with torch.no_grad(): s = m(**b).last_hidden_state
    w = b["attention_mask"][..., None]; E = ((s * w).sum(1) / w.sum(1)).numpy(); E = E / np.linalg.norm(E, axis=1, keepdims=True)
    return lp.psd(E @ E.T)


def corr(C): d = np.sqrt(np.diag(C)); return lp.psd(C / np.outer(d, d))


def lwk_R(Z):
    from sklearn.covariance import LedoitWolf
    return corr(LedoitWolf().fit(Z).covariance_)


def fa2_R(Z):
    from sklearn.decomposition import FactorAnalysis
    return corr(FactorAnalysis(2, random_state=0).fit(Z).get_covariance())


def evaluate(train, x, y, H, T, P, dom, seed, NS=(20, 50, 100), S=200):
    g = np.random.default_rng(seed); out = {}; dr = np.random.default_rng(42); n = len(y)
    for N in NS:
        E = {k: np.zeros((S, n)) for k in ("P4CV", "BLOCK", "LWK", "FA2K", *P)}
        for s in range(S):
            ix = g.choice(len(train), N, replace=False); tr = train[ix].astype(float); acc = {k: [] for k in E}
            for c in H:
                Xf, Yf, Xt = tr[:, c], tr[:, T], x[:, c]; cols = np.r_[c, T]
                acc["P4CV"].append(r.tuned(Xf, Yf, Xt, np.arange(N) % 5))
                Zn = np.c_[Xf, Yf]; acc["BLOCK"].append(lp.fit(Xf, Yf, Xt, block_R(Zn, dom[cols]))[0])
                acc["LWK"].append(lp.fit(Xf, Yf, Xt, lwk_R(Zn))[0]); acc["FA2K"].append(lp.fit(Xf, Yf, Xt, fa2_R(Zn))[0])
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
    o = {"plan": "post hoc controls part 2 for v3.31/v3.32", "status": "exploratory, after both registered runs and an internal review"}
    import reserve5 as r5m
    train, st, H = r.cohort(); x = r.inputs(); y = r.targets(); P = r5m.priors()
    dom = np.repeat(np.arange(5), 10); texts = [" ".join(str(s).split()) for s in st]
    PI = {"LLM": P["llm-mean"], "EMBED": embed_R(texts), "ORACLE": lp.psd(np.corrcoef(train.astype(float), rowvar=False))}
    o["ipip5_reserve_3200_3999"] = evaluate(train, x, y, H, r.T, PI, dom, 3131)
    import np100_prior as npm
    tr, te, H2, T2, items, info = npm.data(); P2, _ = npm.priors()
    dom2 = np.repeat(np.arange(5), [12, 13, 12, 3, 10])
    PI2 = {"LLM": P2["llm-mean"], "EMBED": embed_R(items), "ORACLE": lp.psd(np.corrcoef(tr, rowvar=False))}
    o["np100"] = evaluate(tr, te, te[:, T2], H2, T2, PI2, dom2, 3232)
    (r.HERE / "llm-prior-controls2.json").write_text(json.dumps(o, indent=1) + "\n")


if __name__ == "__main__":
    main()
