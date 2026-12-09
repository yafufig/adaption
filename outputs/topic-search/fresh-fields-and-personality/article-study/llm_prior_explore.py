"""Exploratory (open IPIP-4). Second version (after a first run showed LLM correlations are inflated and lam-shrinkage toward them hurts): lam = 1, prior correlations attenuated by kappa chosen by CV inside N; also kappa fixed at 0.5.\n: language-model item correlations as a prior for a small cohort.
Predictor: Gaussian conditional mean y_T = mu_T + S_TH S_HH^-1 (x_H - mu_H) with mu and variances from N cohort people and
S = (1 - lam) * sample covariance + lam * D^1/2 R_prior D^1/2. lam chosen by 5-fold CV inside the N people (grid 0..1).
Priors: LLM-judged correlations (each of four hosted models and their mean), the published scoring key (+-r for same
domain, r fitted? no: same-domain correlation fixed at the mean absolute same-domain correlation the LLM gave -> to keep the
key free of data we use 0.3), identity (Ledoit-Wolf-type target). Rivals: P1 and P4-CV (ridge, alpha by 5-fold CV inside N).
N in (10, 20, 50, 100, 200), 200 cohort subsamples each (default_rng(9090)); scored on the 1,600 IPIP-4 test people."""
import json, sys
from pathlib import Path
import numpy as np
import reserve2 as r
import e11_platonic_kernel as e

HERE = Path(__file__).resolve().parent
LAMS = np.linspace(0, 1, 11); NS = (10, 20, 50, 100, 200); S = 200; KAPS = (0.25, 0.5, 0.75, 1.0)


def psd(R):
    w, V = np.linalg.eigh((R + R.T) / 2); R2 = V @ np.diag(np.maximum(w, 1e-3)) @ V.T; d = np.sqrt(np.diag(R2)); return R2 / np.outer(d, d)


def priors():
    K = e.load_r5_kernels(); out = {m: psd(v["K"]) for m, v in K.items() if v["complete"]}
    out["llm-mean"] = psd(np.mean([v for v in out.values()], 0))
    from adapter_identity_ipip import POSITIVE
    sign = np.concatenate([[1 if i + 1 in pos else -1 for i in range(10)] for pos in POSITIVE.values()]); dom = np.repeat(np.arange(5), 10)
    key = np.where(dom[:, None] == dom[None], .3 * np.outer(sign, sign), 0.0); np.fill_diagonal(key, 1); out["key"] = psd(key)
    out["identity"] = np.eye(50); return out


def cond(Xf, Yf, Xt, R, lam):
    Z = np.c_[Xf, Yf]; mu = Z.mean(0); C = np.cov(Z, rowvar=False); d = np.sqrt(np.maximum(np.diag(C), 1e-3)); C = (1 - lam) * C + lam * np.outer(d, d) * R
    h = Xf.shape[1]; return mu[h:] + (Xt - mu[:h]) @ np.linalg.solve(C[:h, :h] + 1e-6 * np.eye(h), C[:h, h:])


def att(R, k): return np.eye(len(R)) + k * (R - np.eye(len(R)))


def fit(Xf, Yf, Xt, R):
    """kappa (attenuation of the prior correlations) chosen by 5-fold CV inside the N people, with lam = 1 (pure prior structure)."""
    n = len(Xf); fold = np.arange(n) % 5; e_ = np.zeros(len(KAPS))
    for k in range(5):
        a, b = fold != k, fold == k
        for i, kap in enumerate(KAPS): e_[i] += np.square(cond(Xf[a], Yf[a], Xf[b], att(R, kap), 1.0) - Yf[b]).sum()
    kap = KAPS[e_.argmin()]; return cond(Xf, Yf, Xt, att(R, kap), 1.0), kap


def main():
    from adapter_identity_ipip import load_ipip
    train, test, st, hist, *_ = load_ipip(r.ARCH, offset=10800); H = [np.asarray(h[0]) for h in hist]; T = r.T
    P = priors(); emp = np.corrcoef(train.T.astype(float))
    print({k: round(float(np.corrcoef(v[np.triu_indices(50, 1)], emp[np.triu_indices(50, 1)])[0, 1]), 3) for k, v in P.items()}, flush=True)
    y = test[:, T].astype(float); g = np.random.default_rng(9090); o = {"status": "exploratory, open IPIP-4", "N": {}}
    for N in NS:
        E = {k: [] for k in list(P) + ["llm-mean-k0.5", "P1", "P4-CV"]}; L = {k: [] for k in P}
        for s in range(S):
            idx = g.choice(len(train), N, replace=False); tr = train[idx].astype(float); res = {k: [] for k in E}
            for c in H:
                Xf, Yf, Xt = tr[:, c], tr[:, T], test[:, c].astype(float)
                res["P1"].append(np.broadcast_to(Yf.mean(0), y.shape)); fo = np.arange(N) % 5; res["P4-CV"].append(r.tuned(Xf, Yf, Xt, fo))
                for k, R in P.items():
                    cols = np.r_[c, T]; Rc = R[np.ix_(cols, cols)]; pr, l = fit(Xf, Yf, Xt, Rc); res[k].append(pr); L[k].append(l)
                    if k == "llm-mean": res["llm-mean-k0.5"].append(cond(Xf, Yf, Xt, att(Rc, .5), 1.0))
            for k, v in res.items(): E[k].append(np.mean([np.square(p - y).mean(1) for p in v], 0))
        q = {}
        for k, v in E.items():
            A = np.array(v); med = np.median(A.mean(1)); q[k] = {"median_mse": float(med), "minus_P4CV_median": float(np.median(A.mean(1) - np.array(E["P4-CV"]).mean(1))),
                                                             "share_of_subsamples_better_than_P4CV": float((A.mean(1) < np.array(E["P4-CV"]).mean(1)).mean())}
            if k in L: q[k]["median_kappa"] = float(np.median(L[k]))
        o["N"][N] = q; print(N, {k: (round(v["median_mse"], 4), round(v["minus_P4CV_median"], 4), round(v["share_of_subsamples_better_than_P4CV"], 2)) for k, v in q.items()}, flush=True)
    (HERE / "llm-prior-explore.json").write_text(json.dumps(o, indent=1) + "\n")


if __name__ == "__main__":
    main()
