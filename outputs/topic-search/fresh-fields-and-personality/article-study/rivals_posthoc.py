"""POST HOC, EXPLORATORY (reviewer request: are the cohort rivals strong enough?). OPEN IPIP-4 DATA ONLY.

Task: predict a person's 10 Conscientiousness answers (items 20..29, 1-5) from the 20 answers of one history (E+A or
ES+O; both histories are scored and averaged, as in llm_prior_explore.py), with a cohort of N people subsampled from the
2,000 IPIP-4 training people, scored on the 1,600 open IPIP-4 test people (load_ipip(ARCH, offset=10800)).
No IPIP-5 / reserve data are touched: reserve2 is imported only for ARCH, T, ridge() and tuned(); r.targets(),
r.inputs(), ipip5_access loaders and anything under work/gss, work/anes are never called. No model calls: the language-
model correlation prior is read from the cached pair judgements (work/e11/r5-pairs-*.jsonl) via e11_platonic_kernel.

Methods (all fitted on the same N cohort people, same subsample, same history):
  P1        item means of the cohort
  P4        standardized ridge, alpha = 30 (frozen)
  P4-CV     reserve2.tuned: alpha in {1..3000} by 5-fold CV inside N (folds arange(N) % 5; N = 2000: rng(0) permutation)
  PPCA-CV   probabilistic PCA (closed form, Tipping & Bishop) on the standardized 30 variables [history, targets];
            targets imputed by the Gaussian conditional mean; rank k in {1,2,3,4,5,6,8,10,15} (k <= n_train - 2) by
            5-fold CV of target MSE
  FA-CV     same with sklearn FactorAnalysis (heteroscedastic noise), k in {1,2,3,4,5,6,8} by 5-fold CV
  HGB-CV    sklearn HistGradientBoostingRegressor per target item, one of 4 fixed configs chosen per item by 5-fold CV
  ORD-CV    proportional-odds (cumulative logit) model per target item on the standardized history, L2 penalty
            lambda in {1, 10, 100} by 5-fold CV (log-likelihood), prediction = expected answer; implemented with
            scipy (mord / statsmodels are not installed; no new installs)
  LLM       the registered H26 method, reused unchanged: llm_prior_explore.fit (kappa in (0.25, 0.5, 0.75, 1) by CV
            inside N, lam = 1) with the four-model mean prior exactly as reserve5.priors()["llm-mean"]

Assumptions (stated; checked where checkable, see "checks" in the JSON):
  A1 People in the test block are independent draws; the person bootstrap is valid for per-person MSE.
  A2 Cohort subsamples are exchangeable draws from the 2,000 pool; the joint people x subsamples bootstrap (as in
     reserve5.run) captures both sources of variation. For N = 2,000 there is one cohort: people bootstrap only.
  A3 The Gaussian conditional-mean imputation (PPCA, FA, LLM) needs a positive-definite history covariance: checked
     via the condition number of the fitted C_HH.
  A4 Ordinal model: categories absent from a small cohort are handled by a weak penalty on the threshold parameters
     (0.01 * ||theta||^2); category coverage is logged.
  A5 Bias warning (not checkable): the LLM-prior method, its kappa grid and N = 50 were chosen on THIS open test block
     (log 2026-12-09), so this comparison favours the LLM prior; the rivals here were added after seeing results of
     the paper. Nothing here is confirmatory.

Reproduction gate (stops the script on failure): N = 2,000 P4 and P4-CV against the manuscript (S4, P4 = 1.3155,
P4-CV - P4 = -0.0040; confirm5 EXPECTED_IPIP4), and P4-CV / llm-mean median MSE at N = 10..200 over the 200
rng(9090) subsamples against llm-prior-explore.json (4 decimals).

Subsamples: the rng(9090) draw sequence of llm_prior_explore.py (200 per N for N = 10, 20, 50, 100, 200, in that
order); the new rivals use the first S_NEW of the 200 for N in {20, 50, 100, 200}. Seeds: 9090 (subsamples),
42 (bootstrap), 0 (FA, HGB, N = 2000 folds).

Run: OMP_NUM_THREADS=1 .venv/bin/python rivals_posthoc.py   (writes rivals-posthoc.json)"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")
import json, sys, time, warnings
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from joblib import Parallel, delayed

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import reserve2 as r                      # constants + ridge/tuned only
import llm_prior_explore as lp            # H26 implementation (psd, cond, att, fit, KAPS)
from adapter_identity_ipip import load_ipip

OUT = HERE / "rivals-posthoc.json"
NS_EXPLORE = (10, 20, 50, 100, 200); S_EXPLORE = 200; NS = (20, 50, 100, 200); S_NEW = 50; B = 2000
FOUR = ("qwen3.5-397b", "deepseek-v4-flash", "glm-5.2", "gemma-4-31b-it")      # = reserve5.FOUR
PPCA_K = (1, 2, 3, 4, 5, 6, 8, 10, 15); FA_K = (1, 2, 3, 4, 5, 6, 8); ORD_L = (1.0, 10.0, 100.0)
HGB_CFG = ({"max_iter": 50, "learning_rate": 0.05, "max_depth": 2, "min_samples_leaf": 5},
           {"max_iter": 150, "learning_rate": 0.05, "max_depth": 3, "min_samples_leaf": 10},
           {"max_iter": 300, "learning_rate": 0.03, "max_leaf_nodes": 15, "min_samples_leaf": 20, "l2_regularization": 1.0},
           {"max_iter": 100, "learning_rate": 0.1, "max_depth": 1, "min_samples_leaf": 5})
METHODS = ("P1", "P4", "P4-CV", "PPCA-CV", "FA-CV", "HGB-CV", "ORD-CV", "LLM")
RIVALS = ("P1", "P4", "P4-CV", "PPCA-CV", "FA-CV", "HGB-CV", "ORD-CV")


def llm_prior():
    """Exactly reserve5.priors()['llm-mean'] (reserve5 is not imported: its import has side effects on reserve2)."""
    K = lp.e.load_r5_kernels(); P = {m: lp.psd(K[m]["K"]) for m in FOUR}
    assert all(K[m]["complete"] for m in FOUR)
    return lp.psd(np.mean([P[m] for m in FOUR], 0))


# ---------------------------------------------------------------- Gaussian conditional mean from a covariance
def cond_from_cov(mu, C, Xt, h):
    Chh = C[:h, :h]; return mu[h:] + (Xt - mu[:h]) @ np.linalg.solve(Chh + 1e-8 * np.eye(h), C[:h, h:]), np.linalg.cond(Chh)


def ppca_cov(Zs, k):
    """Closed-form PPCA covariance of standardized data: W W' + s2 I with s2 = mean of discarded eigenvalues."""
    S = np.cov(Zs, rowvar=False); w, V = np.linalg.eigh(S); w, V = w[::-1], V[:, ::-1]; p = S.shape[0]
    s2 = max(float(w[k:].mean()), 1e-3); W = V[:, :k] * np.sqrt(np.maximum(w[:k] - s2, 0)); return W @ W.T + s2 * np.eye(p)


def fa_cov(Zs, k):
    from sklearn.decomposition import FactorAnalysis
    with warnings.catch_warnings():
        warnings.simplefilter("ignore"); return FactorAnalysis(k, random_state=0).fit(Zs).get_covariance()


def lowrank_predict(Xf, Yf, Xt, k, covf):
    Z = np.c_[Xf, Yf]; mu = Z.mean(0); sd = Z.std(0); sd = np.where(sd > 1e-6, sd, 1.0)
    C = covf((Z - mu) / sd, k) * np.outer(sd, sd); return cond_from_cov(mu, C, Xt, Xf.shape[1])


def lowrank_cv(Xf, Yf, Xt, fold, grid, covf):
    ntr = min(int(np.sum(fold != k)) for k in range(5)); g = [k for k in grid if k <= ntr - 2]
    e = np.zeros(len(g))
    for f in range(5):
        a, b = fold != f, fold == f
        for i, k in enumerate(g): e[i] += np.square(lowrank_predict(Xf[a], Yf[a], Xf[b], k, covf)[0] - Yf[b]).sum()
    k = g[int(e.argmin())]; p, cn = lowrank_predict(Xf, Yf, Xt, k, covf); return p, k, cn


# ---------------------------------------------------------------- gradient-boosted trees, per item
def hgb_cv(Xf, Yf, Xt, fold):
    from sklearn.ensemble import HistGradientBoostingRegressor as HGB
    out = np.zeros((len(Xt), Yf.shape[1])); ch = []
    mk = lambda c: HGB(early_stopping=False, random_state=0, **c)
    for j in range(Yf.shape[1]):
        y = Yf[:, j]; e = np.zeros(len(HGB_CFG))
        for f in range(5):
            a, b = fold != f, fold == f
            for i, c in enumerate(HGB_CFG): e[i] += np.square(mk(c).fit(Xf[a], y[a]).predict(Xf[b]) - y[b]).sum()
        i = int(e.argmin()); ch.append(i); out[:, j] = mk(HGB_CFG[i]).fit(Xf, y).predict(Xt)
    return out, ch


# ---------------------------------------------------------------- proportional-odds ordinal model, per item
def _ord_unpack(w, p):
    beta, t1, dl = w[:p], w[p], w[p + 1:]; return beta, np.r_[t1, t1 + np.cumsum(np.exp(dl))]


def _ord_probs(X, beta, th):
    cdf = expit(th[None, :] - (X @ beta)[:, None]); cdf = np.c_[np.zeros(len(X)), cdf, np.ones(len(X))]
    return np.clip(np.diff(cdf, axis=1), 1e-12, 1)


def ord_fit(X, y, lam):
    p = X.shape[1]; yi = y.astype(int) - 1
    pr = np.bincount(yi, minlength=5) + 0.5; cum = np.cumsum(pr)[:4] / pr.sum(); th0 = np.log(cum / (1 - cum))
    w0 = np.r_[np.zeros(p), th0[0], np.log(np.maximum(np.diff(th0), 1e-2))]

    def nll(w):
        beta, th = _ord_unpack(w, p); P = _ord_probs(X, beta, th)
        return -np.log(P[np.arange(len(y)), yi]).sum() + lam * beta @ beta + 0.01 * (w[p:] @ w[p:])
    return minimize(nll, w0, method="L-BFGS-B", options={"maxiter": 500}).x


def ord_predict(X, w):
    beta, th = _ord_unpack(w, X.shape[1]); return _ord_probs(X, beta, th) @ np.arange(1, 6)


def ord_cv(Xf, Yf, Xt, fold):
    m, s = Xf.mean(0), Xf.std(0); s = np.where(s > 0, s, 1); Xs, Xts = (Xf - m) / s, (Xt - m) / s
    out = np.zeros((len(Xt), Yf.shape[1])); ch = []; cover = []
    for j in range(Yf.shape[1]):
        y = Yf[:, j]; e = np.zeros(len(ORD_L)); cover.append(len(np.unique(y)))
        for f in range(5):
            a, b = fold != f, fold == f
            for i, lam in enumerate(ORD_L):
                P = _ord_probs(Xs[b], *_ord_unpack(ord_fit(Xs[a], y[a], lam), Xs.shape[1]))
                e[i] -= np.log(P[np.arange(int(b.sum())), y[b].astype(int) - 1]).sum()
        i = int(e.argmin()); ch.append(i); out[:, j] = ord_predict(Xts, ord_fit(Xs, y, ORD_L[i]))
    return out, ch, cover


# ---------------------------------------------------------------- one cohort subsample
def one_cohort(tr, test, H, T, R, fold, new=True):
    """Per-person MSE (mean over the two histories) for every method; plus diagnostics."""
    y = test[:, T].astype(float); acc = {k: [] for k in METHODS}; diag = {"ppca_k": [], "fa_k": [], "hgb_cfg": [], "ord_lam": [],
                                                                         "kappa": [], "cond_ppca": [], "cond_fa": [], "ord_cover": []}
    for c in H:
        Xf, Yf, Xt = tr[:, c], tr[:, T], test[:, c].astype(float); cols = np.r_[c, T]
        acc["P4-CV"].append(r.tuned(Xf, Yf, Xt, fold))
        p, kap = lp.fit(Xf, Yf, Xt, R[np.ix_(cols, cols)]); acc["LLM"].append(p); diag["kappa"].append(kap)
        if not new:
            continue
        acc["P1"].append(np.broadcast_to(Yf.mean(0), y.shape)); acc["P4"].append(r.ridge(Xf, Yf, Xt, [30.0])[0])
        p, k, cn = lowrank_cv(Xf, Yf, Xt, fold, PPCA_K, ppca_cov); acc["PPCA-CV"].append(p); diag["ppca_k"].append(k); diag["cond_ppca"].append(cn)
        p, k, cn = lowrank_cv(Xf, Yf, Xt, fold, FA_K, fa_cov); acc["FA-CV"].append(p); diag["fa_k"].append(k); diag["cond_fa"].append(cn)
        p, ch = hgb_cv(Xf, Yf, Xt, fold); acc["HGB-CV"].append(p); diag["hgb_cfg"] += ch
        p, ch, cov = ord_cv(Xf, Yf, Xt, fold); acc["ORD-CV"].append(p); diag["ord_lam"] += [ORD_L[i] for i in ch]; diag["ord_cover"] += cov
    E = {k: np.mean([np.square(p - y).mean(1) for p in v], 0) for k, v in acc.items() if v}
    return E, diag


# ---------------------------------------------------------------- statistics
def delta(A, Bm, bi, bs):
    """A, Bm: (S, n) per-person MSE. Median over subsamples of mean over people; joint bootstrap as reserve5.run."""
    d = A - Bm; Ds = d.mean(1); est = float(np.median(Ds))
    if d.shape[0] == 1:
        boot = np.array([d[0, bi[b]].mean() for b in range(len(bi))])
    else:
        boot = np.array([np.median(d[bs[b]][:, bi[b]].mean(1)) for b in range(len(bi))])
    lo, hi = np.quantile(boot, [.025, .975])
    return {"delta": est, "ci95": [float(lo), float(hi)], "share_subsamples_better": float((Ds < 0).mean())}


def main():
    t0 = time.time()
    train, test, st, hist, *_ = load_ipip(r.ARCH, offset=10800); H = [np.asarray(h[0]) for h in hist]; T = r.T
    assert train.shape == (2000, 50) and test.shape == (1600, 50)
    R = llm_prior(); n = len(test); tr_all = train.astype(float)
    o = {"status": "POST HOC, EXPLORATORY - open IPIP-4 test block (1,600), already used to choose the LLM-prior method; not confirmatory",
         "code": "rivals_posthoc.py", "seeds": {"subsamples": 9090, "bootstrap": 42, "fa_hgb_and_N2000_folds": 0},
         "S_new_rivals": S_NEW, "S_explore": S_EXPLORE, "B": B, "methods": METHODS, "checks": {}, "N": {}}

    # ---- reproduction gate 1: N = 2000 against the manuscript / confirm5 EXPECTED_IPIP4
    fold2k = np.random.default_rng(0).permutation(2000) % 5
    E2k, d2k = one_cohort(tr_all, test, H, T, R, fold2k, new=True)
    p4, p4cv = float(E2k["P4"].mean()), float(E2k["P4-CV"].mean())
    g1 = {"P4_mse": [p4, 1.3155365471854659], "P4CV_mse": [p4cv, 1.3115833068867309], "P4CV_minus_P4": [p4cv - p4, -0.003953240298735123],
          "manuscript_S4": "P4 = 1.3155; P4-CV gains -0.0040 [-0.0061, -0.0018]"}
    ok1 = abs(p4 - 1.3155365471854659) < 5e-5 and abs(p4cv - 1.3115833068867309) < 5e-5
    o["checks"]["reproduce_N2000_manuscript"] = {"values_got_expected": g1, "pass": ok1}; print("gate1", g1, ok1, flush=True)
    if not ok1:
        OUT.write_text(json.dumps(o, indent=1) + "\n"); raise SystemExit("P4/P4-CV at N = 2000 do not reproduce the manuscript; stopping")

    # ---- subsample draws: the llm_prior_explore rng(9090) sequence
    g = np.random.default_rng(9090); IDX = {N: [g.choice(len(train), N, replace=False) for _ in range(S_EXPLORE)] for N in NS_EXPLORE}

    # ---- reproduction gate 2: P4-CV and llm-mean over all 200 subsamples vs llm-prior-explore.json
    ref = json.loads((HERE / "llm-prior-explore.json").read_text())["N"]; gate2 = {}; BASE = {}
    with Parallel(n_jobs=10) as par:
        for N in NS_EXPLORE:
            res = par(delayed(one_cohort)(tr_all[ix], test, H, T, R, np.arange(N) % 5, False) for ix in IDX[N])
            BASE[N] = {k: np.array([e[k] for e, _ in res]) for k in ("P4-CV", "LLM")}
            got = {k: float(np.median(BASE[N][k].mean(1))) for k in ("P4-CV", "LLM")}
            exp = {"P4-CV": ref[str(N)]["P4-CV"]["median_mse"], "LLM": ref[str(N)]["llm-mean"]["median_mse"]}
            gate2[N] = {"got": got, "expected": exp, "pass": all(abs(got[k] - exp[k]) < 5e-5 for k in got),
                        "kappa_counts": {str(q): int(sum(np.sum(np.array(d["kappa"]) == q) for _, d in res)) for q in lp.KAPS}}
            print("gate2", N, gate2[N], round(time.time() - t0), flush=True)
        o["checks"]["reproduce_llm_prior_explore"] = gate2
        if not all(v["pass"] for v in gate2.values()):
            OUT.write_text(json.dumps(o, indent=1, default=str) + "\n"); raise SystemExit("P4-CV / llm-mean do not reproduce llm-prior-explore.json; stopping")

        # ---- main comparison
        dr = np.random.default_rng(42)
        for N in NS:
            res = par(delayed(one_cohort)(tr_all[ix], test, H, T, R, np.arange(N) % 5, True) for ix in IDX[N][:S_NEW])
            E = {k: np.array([e[k] for e, _ in res]) for k in METHODS}
            assert np.allclose(E["P4-CV"], BASE[N]["P4-CV"][:S_NEW]) and np.allclose(E["LLM"], BASE[N]["LLM"][:S_NEW])
            D = {k: sum((d[k] for _, d in res), []) for k in res[0][1]}
            o["N"][N] = summarize(E, D, dr, n, S_NEW, BASE[N]); print(N, json.dumps(brief(o["N"][N])), round(time.time() - t0), flush=True)
    E = {k: v[None] for k, v in E2k.items()}
    o["N"][2000] = summarize(E, d2k, np.random.default_rng(42), n, 1, None); print(2000, json.dumps(brief(o["N"][2000])), flush=True)
    o["runtime_s"] = round(time.time() - t0)
    OUT.write_text(json.dumps(o, indent=1, default=str) + "\n")


def summarize(E, D, dr, n, S, base):
    bi = dr.integers(n, size=(B, n)); bs = dr.integers(S, size=(B, S))
    q = {"median_mse": {k: float(np.median(v.mean(1))) for k, v in E.items()}, "vs_P4CV": {}, "vs_LLM": {}}
    if base is not None:
        q["median_mse_all200"] = {k: float(np.median(v.mean(1))) for k, v in base.items()}
    for k in METHODS:
        if k != "P4-CV": q["vs_P4CV"][k] = delta(E[k], E["P4-CV"], bi, bs)
        if k != "LLM": q["vs_LLM"][k] = delta(E[k], E["LLM"], bi, bs)
    best = min(RIVALS, key=lambda k: q["median_mse"][k]); q["best_rival"] = best
    q["LLM_minus_best_rival"] = delta(E["LLM"], E[best], bi, bs)
    cnt = lambda v, grid: {str(x): int(np.sum(np.array(v) == x)) for x in grid}
    q["diagnostics"] = {"ppca_k": cnt(D["ppca_k"], PPCA_K), "fa_k": cnt(D["fa_k"], FA_K), "hgb_cfg": cnt(D["hgb_cfg"], range(len(HGB_CFG))),
                        "ord_lambda": cnt(D["ord_lam"], ORD_L), "kappa": cnt(D["kappa"], lp.KAPS),
                        "cond_C_HH_max": {"ppca": float(np.max(D["cond_ppca"])), "fa": float(np.max(D["cond_fa"]))},
                        "ord_categories_present_min": int(np.min(D["ord_cover"])), "ord_items_with_<5_categories": int(np.sum(np.array(D["ord_cover"]) < 5)),
                        "ord_item_fits": len(D["ord_cover"])}
    return q


def brief(q):
    return {"mse": {k: round(v, 4) for k, v in q["median_mse"].items()},
            "vsP4CV": {k: [round(v["delta"], 4)] + [round(t, 4) for t in v["ci95"]] for k, v in q["vs_P4CV"].items()},
            "best": q["best_rival"], "LLM-best": [round(q["LLM_minus_best_rival"]["delta"], 4)] + [round(t, 4) for t in q["LLM_minus_best_rival"]["ci95"]]}


if __name__ == "__main__":
    main()
