"""V-M1: mixture of response manners as a forecast (H13), exploratory evaluation on opened IPIP-4.

Protocol: adapter-identity-vm1-protocol.md v1.1 (v1.0 + review fixes and exploratory additions) (plan v3.2 par. 5; E9-M1 of the experiments spec).
Metrics, pairs, permutations and bootstraps are imported from adapter_identity_r7 (R7 v1.0) unchanged.
IPIP-5 is not touched here (ipip5_access is not imported).

Assumptions (stated; checked in code where possible):
  A1. People are independent (person bootstrap 10 000, seed 42); matched pairs are the unit for C.
  A2. reg_covar = 1/12 (and the MFA Psi floor) is a fixed covariance regularization against components
      collapsing onto the 1..5 lattice. With K = 1 the GMM conditional expectation equals Ridge(alpha = n/12)
      on raw (unstandardized) items, i.e. stronger shrinkage than P4 (alpha = 30 on standardized items);
      checked numerically in evaluate (v1.1).
  A3. Mixture of ridge regressions with K = 1 is exactly P4 (checked, tolerance 1e-8).
  A4. Model selection uses training people only (the select stage drops the test matrix on load).

Seeds: 0 (KFold, GaussianMixture, KMeans, latent-class starts), 1974 (history shuffles), 42 (bootstraps),
4040 (negative control), 7 (leakage check: random replacement of test targets).

Reusable for IPIP-5 (fit on a cohort -> predict from a history):
  GMMConditional, MixtureRidge, MFAConditional, KMeansRidge, LatentClass, Rival, make_model, cv_curve,
  select_history, fit_predict

Subcommands:
  select   ROOT SELECTION.json                 CV on training people only (v1.0, frozen)
  select11 ROOT SELECTION11.json               v1.1 additions, training only: P4 alpha curve, GMM full/tied x reg_covar x K, BIC
  evaluate ROOT SELECTION.json OUT.json LOCAL_DIR [--extra SELECTION11.json]
"""

import argparse
import hashlib
import json
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
from scipy.special import logsumexp
from sklearn.cluster import KMeans
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Ridge
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

import adapter_identity_r7 as r7  # noqa: E402
from adapter_identity_audit import grouped_histograms, predict, shuffle_within_key, summary  # noqa: E402
from adapter_identity_ipip import load_ipip  # noqa: E402
from adapter_identity_ridge_reference import pairs_and_draws  # noqa: E402

OFFSET = 10800
REG = 1.0 / 12.0
N_INIT = 3
ALPHA = 30.0
K_GRID = (1, 2, 3, 4, 6, 8, 12)
MFA_GRID = tuple((k, q) for k in (1, 2, 3, 4, 6, 8) for q in (2, 5))
KMEANS_GRID = (1, 2, 3, 4, 6, 8, 12)
LCA_GRID = (1, 2, 4, 6, 8, 12, 16, 24, 32)
TARGET = r7.COLS["CSN"]
SHUFFLES = 4
H13_MARGIN = -0.01
# v1.1 additions (review 2026-12-04), training-only CV, outside H13
ALPHA_GRID = (1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0)
REG_GRID = (1.0 / 12.0, 0.25, 0.5, 1.0)
X_GRID = tuple((k, r) for k in K_GRID for r in REG_GRID)
PS_LABEL = ("PS — манера по гистограммам (мотивировано Austin 2006; модель Grimmond et al. 2025 "
            "не воспроизводится)")


# ---- shared Gaussian conditional expectation ---------------------------------------------------

class _GaussianConditional:
    """E[y|x] = sum_k w_k(x) (mu_ky + S_kyx S_kxx^-1 (x - mu_kx)), w_k by the marginal density of x."""

    def _set(self, weights, means, covs, h):
        self.h = h
        self.logw = np.log(weights)
        self.mu_x, self.mu_y = means[:, :h], means[:, h:]
        sxx, syx = covs[:, :h, :h], covs[:, h:, :h]
        self.chol = np.linalg.cholesky(sxx)
        self.logdet = 2 * np.log(np.diagonal(self.chol, axis1=1, axis2=2)).sum(1)
        self.B = np.stack([np.linalg.solve(s, c.T).T for s, c in zip(sxx, syx)])  # (K, ny, h)

    def posteriors(self, x):
        x = np.asarray(x, float)
        lp = []
        for k in range(len(self.logw)):
            sol = np.linalg.solve(self.chol[k], (x - self.mu_x[k]).T)
            lp.append(self.logw[k] - 0.5 * (np.square(sol).sum(0) + self.logdet[k] + self.h * np.log(2 * np.pi)))
        lp = np.column_stack(lp)
        return np.exp(lp - logsumexp(lp, axis=1, keepdims=True))

    def predict(self, x):
        x = np.asarray(x, float)
        r = self.posteriors(x)
        cond = np.stack([self.mu_y[k] + (x - self.mu_x[k]) @ self.B[k].T for k in range(len(self.logw))], 1)
        return np.einsum("nk,nkj->nj", r, cond)


class GMMConditional(_GaussianConditional):
    """V-M1 (a): full-covariance GMM on (history, target); conditional expectation of the target."""

    def __init__(self, k, reg=REG, cov="full"):
        self.k, self.reg, self.cov = k, reg, cov

    def fit(self, hist, y):
        z = np.hstack([hist, y]).astype(float)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            g = GaussianMixture(self.k, covariance_type=self.cov, reg_covar=self.reg, n_init=N_INIT, max_iter=500,
                                random_state=0).fit(z)
        self.converged = bool(g.converged_)
        self.bic = float(g.bic(z))
        covs = g.covariances_ if self.cov == "full" else np.broadcast_to(g.covariances_, (self.k,) + g.covariances_.shape)
        self._set(g.weights_, g.means_, np.asarray(covs), hist.shape[1])
        return self


class MixtureRidge:
    """V-M1 (b): GMM on the history -> per-component weighted standardization + Ridge(alpha=30), soft mixing.

    K = 1 is exactly P4 (no weights are passed)."""

    def __init__(self, k):
        self.k = k

    def fit(self, hist, y):
        hist, y = np.asarray(hist, float), np.asarray(y, float)
        self.converged = True
        if self.k == 1:
            resp, self.gmm = None, None
        else:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                self.gmm = GaussianMixture(self.k, covariance_type="full", reg_covar=REG, n_init=N_INIT, max_iter=500,
                                           random_state=0).fit(hist)
            self.converged = bool(self.gmm.converged_)
            resp = self.gmm.predict_proba(hist)
        self.parts = []
        for k in range(self.k):
            w = None if resp is None else resp[:, k]
            sc = StandardScaler().fit(hist, sample_weight=w)
            self.parts.append((sc, Ridge(alpha=ALPHA).fit(sc.transform(hist), y, sample_weight=w)))
        return self

    def predict(self, x):
        x = np.asarray(x, float)
        preds = np.stack([m.predict(sc.transform(x)) for sc, m in self.parts], 1)
        r = np.ones((len(x), 1)) if self.gmm is None else self.gmm.predict_proba(x)
        return np.einsum("nk,nkj->nj", r, preds)


# ---- exploratory models (outside H13) -----------------------------------------------------------

def _fa_from_cov(s, lam, psi, iters=10, floor=REG):
    q = lam.shape[1]
    for _ in range(iters):
        sigma = lam @ lam.T + np.diag(psi)
        beta = np.linalg.solve(sigma, lam).T                  # q x d
        ezz = np.eye(q) - beta @ lam + beta @ s @ beta.T
        lam = s @ beta.T @ np.linalg.inv(ezz)
        psi = np.maximum(np.diag(s - lam @ beta @ s), floor)
    return lam, psi


class MFAConditional(_GaussianConditional):
    """E1: mixture of factor analyzers on (history, target), Sigma_k = L_k L_k' + Psi_k, Psi >= 1/12."""

    def __init__(self, k, q, max_iter=300, tol=1e-6):
        self.k, self.q, self.max_iter, self.tol = k, q, max_iter, tol

    def fit(self, hist, y):
        z = np.hstack([hist, y]).astype(float)
        n, d = z.shape
        labels = np.zeros(n, int) if self.k == 1 else KMeans(self.k, n_init=3, random_state=0).fit_predict(z)
        resp = np.eye(self.k)[labels]
        lams, psis = [None] * self.k, [None] * self.k
        prev = -np.inf
        self.converged = False
        for it in range(self.max_iter):
            nk = resp.sum(0) + 1e-10
            w = nk / n
            mu = (resp.T @ z) / nk[:, None]
            covs = []
            for k in range(self.k):
                c = z - mu[k]
                s = (resp[:, k, None] * c).T @ c / nk[k]
                if lams[k] is None:
                    val, vec = np.linalg.eigh(s)
                    top = np.argsort(val)[::-1][:self.q]
                    lams[k] = vec[:, top] * np.sqrt(np.maximum(val[top] - REG, 1e-6))
                    psis[k] = np.maximum(np.diag(s - lams[k] @ lams[k].T), REG)
                lams[k], psis[k] = _fa_from_cov(s, lams[k], psis[k])
                covs.append(lams[k] @ lams[k].T + np.diag(psis[k]))
            covs = np.stack(covs)
            # E-step on the full 30-vector
            lp = np.column_stack([
                np.log(w[k]) - 0.5 * (np.square(np.linalg.solve(np.linalg.cholesky(covs[k]), (z - mu[k]).T)).sum(0)
                                      + np.linalg.slogdet(covs[k])[1] + d * np.log(2 * np.pi))
                for k in range(self.k)])
            ll = logsumexp(lp, axis=1)
            resp = np.exp(lp - ll[:, None])
            mean_ll = float(ll.mean())
            if abs(mean_ll - prev) < self.tol:
                self.converged = True
                break
            prev = mean_ll
        self.iterations = it + 1
        self._set(w, mu, covs, hist.shape[1])
        return self


class KMeansRidge:
    """E2: one-hot of a k-means cluster of the standardized history appended to the 20 items -> P4 ridge."""

    def __init__(self, k):
        self.k = k

    def _features(self, x):
        oh = np.eye(self.k)[self.km.predict(self.sc.transform(np.asarray(x, float)))]
        return np.hstack([x, oh])

    def fit(self, hist, y):
        self.sc = StandardScaler().fit(np.asarray(hist, float))
        self.km = KMeans(self.k, n_init=10, random_state=0).fit(self.sc.transform(np.asarray(hist, float)))
        self.converged = True
        self.fit_f, self.y = self._features(hist), np.asarray(y, float)
        return self

    def predict(self, x):
        return predict(self.fit_f, self._features(x), self.y)


class LatentClass:
    """E3: categorical latent class model on 30 items (values 1..5), conditional expectation of the target."""

    def __init__(self, k, n_init=3, max_iter=500, tol=1e-7, prior=1.0):
        self.k, self.n_init, self.max_iter, self.tol, self.prior = k, n_init, max_iter, tol, prior

    @staticmethod
    def _onehot(v):
        v = np.asarray(v, int)
        return (v[..., None] == np.arange(1, 6)).astype(float).reshape(len(v), -1)

    def fit(self, hist, y):
        self.h = hist.shape[1]
        oh = self._onehot(np.hstack([hist, y]))
        n, jc = oh.shape
        j = jc // 5
        rng = np.random.default_rng(0)
        best = (-np.inf, None)
        for _ in range(self.n_init):
            resp = rng.dirichlet(np.ones(self.k), size=n)
            prev, conv = -np.inf, False
            for _it in range(self.max_iter):
                nk = resp.sum(0)
                logpi = np.log((nk + self.prior) / (n + self.k * self.prior))
                counts = (resp.T @ oh).reshape(self.k, j, 5) + self.prior
                logth = np.log(counts / counts.sum(-1, keepdims=True)).reshape(self.k, jc)
                lp = logpi + oh @ logth.T
                ll = logsumexp(lp, axis=1)
                resp = np.exp(lp - ll[:, None])
                m = float(ll.mean())
                if abs(m - prev) < self.tol:
                    conv = True
                    break
                prev = m
            if m > best[0]:
                best = (m, (logpi, logth.reshape(self.k, j, 5), conv))
        self.mean_ll = best[0]
        self.logpi, self.logth, self.converged = best[1]
        return self

    def predict(self, x):
        oh = self._onehot(x)
        lh = self.logth[:, :self.h].reshape(self.k, -1)
        lp = self.logpi + oh @ lh.T
        r = np.exp(lp - logsumexp(lp, axis=1, keepdims=True))
        ey = (np.exp(self.logth[:, self.h:]) * np.arange(1, 6)).sum(-1)    # (K, ny)
        return r @ ey


class Rival:
    """P1, P4, P4 with CV alpha, PS (response style by histograms), PS+P4, P5 kNN; fit(hist, y) -> predict(x)."""

    def __init__(self, name, groups, param=None):
        self.name, self.groups, self.param = name, groups, param

    def _feat(self, x):
        x = np.asarray(x)
        if self.name == "PS_style_ridge":
            return grouped_histograms(x, self.groups)
        if self.name == "PS_plus_P4":
            return np.hstack([x, grouped_histograms(x, self.groups)])
        return x

    def fit(self, hist, y):
        self.hist, self.y = np.asarray(hist), np.asarray(y, float)
        self.converged = True
        if self.name == "P5_knn":
            self.sc = StandardScaler().fit(self.hist)
        return self

    def predict(self, x):
        if self.name == "P1_item_mean":
            return np.broadcast_to(self.y.mean(0), (len(x), self.y.shape[1])).copy()
        if self.name == "P5_knn":
            return r7.knn_pred(self.sc.transform(self.hist), self.y, self.sc.transform(x), self.param)
        if self.name == "P4_alpha":       # v1.1: P4 with alpha tuned by CV on training people
            sc = StandardScaler().fit(self.hist)
            return Ridge(alpha=self.param).fit(sc.transform(self.hist), self.y).predict(sc.transform(x))
        return predict(self._feat(self.hist), self._feat(x), self.y)


# ---- model registry, CV and selection ----------------------------------------------------------

FAMILIES = {
    "VM1a_gmm_conditional": K_GRID,
    "VM1b_mixture_ridge": K_GRID,
    "E1_mfa": MFA_GRID,
    "E2_kmeans_onehot_P4": KMEANS_GRID,
    "E3_latent_class": LCA_GRID,
    "P5_knn": r7.KNN_GRID,
}


def make_model(family, param, groups):
    if family == "VM1a_gmm_conditional":
        return GMMConditional(param)
    if family == "VM1b_mixture_ridge":
        return MixtureRidge(param)
    if family == "E1_mfa":
        return MFAConditional(*param)
    if family == "E2_kmeans_onehot_P4":
        return KMeansRidge(param)
    if family == "E3_latent_class":
        return LatentClass(param)
    if family in ("X_gmm_full", "X_gmm_tied"):          # v1.1 exploratory: param = (K, reg_covar)
        return GMMConditional(param[0], param[1], "full" if family == "X_gmm_full" else "tied")
    return Rival(family, groups, param)


def cv_curve(hist, y, groups, family, grid):
    """5-fold CV MSE (mean over folds of the mean over people x items) for every grid point; training only."""
    err = {p: [] for p in grid}
    conv = {p: [] for p in grid}
    for tr, va in r7.folds(len(hist)):
        for p in grid:
            m = make_model(family, p, groups).fit(hist[tr], y[tr])
            err[p].append(float(np.square(m.predict(hist[va]) - y[va]).mean()))
            conv[p].append(bool(m.converged))
    return {p: float(np.mean(e)) for p, e in err.items()}, {p: all(c) for p, c in conv.items()}


def _key(p):
    return json.dumps(p) if isinstance(p, tuple) else str(p)


def select_history(train, cols, groups, log=print):
    """All CV curves and selections for one history; uses training people only."""
    hist, y = train[:, cols], train[:, TARGET].astype(float)
    out = {}
    for family, grid in FAMILIES.items():
        t0 = time.time()
        err, conv = cv_curve(hist, y, groups, family, grid)
        best = min(grid, key=lambda p: (round(err[p], 12), p if not isinstance(p, tuple) else p))
        out[family] = {"cv_mse": {_key(p): err[p] for p in grid}, "all_folds_converged": {_key(p): conv[p] for p in grid},
                       "selected": list(best) if isinstance(best, tuple) else best, "selected_cv_mse": err[best]}
        log(f"  {family}: selected {best} cv {err[best]:.5f} ({time.time() - t0:.0f}s)", flush=True)
    # H13 model: (variant, K) with the smallest CV MSE among 2 x 7 candidates; ties -> smaller K, then (b)
    cands = [(out[f]["cv_mse"][str(k)], k, 0 if f == "VM1b_mixture_ridge" else 1, f)
             for f in ("VM1a_gmm_conditional", "VM1b_mixture_ridge") for k in K_GRID]
    cands.sort(key=lambda c: (round(c[0], 12), c[1], c[2]))
    out["VM1"] = {"variant": cands[0][3], "K": cands[0][1], "cv_mse": cands[0][0]}
    return out


def fit_predict(family, param, groups, fit_hist, fit_y, x_list):
    m = make_model(family, param, groups).fit(fit_hist, fit_y)
    return [m.predict(x) for x in x_list], m


def sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


# ---- stages ------------------------------------------------------------------------------------

def cmd_select(args):
    train, test, *_ = load_ipip(args.root / "ipip50.zip", offset=OFFSET)
    del test                                                    # A4: the test matrix is dropped here
    hist = r7.histories_for("CSN")
    res = {"protocol": "adapter-identity-vm1-protocol.md v1.0", "stage": "select (training people only)",
           "offset": OFFSET, "train_sha256": sha(train), "reg_covar": REG, "n_init": N_INIT,
           "folds": "KFold(5, shuffle=True, random_state=0)", "histories": {}}
    for cols, groups, label in hist:
        print(label, flush=True)
        res["histories"][label] = select_history(train, cols, groups)
    with Path(args.selection).open("x") as f:
        f.write(json.dumps(res, indent=1) + "\n")


def cmd_select11(args):
    """v1.1: P4 alpha curve; GMM full/tied x reg_covar x K (CV-MSE and BIC on all training people)."""
    train, test, *_ = load_ipip(args.root / "ipip50.zip", offset=OFFSET)
    del test                                                    # A4: the test matrix is dropped here
    res = {"protocol": "adapter-identity-vm1-protocol.md v1.1", "stage": "select11 (training people only)",
           "offset": OFFSET, "train_sha256": sha(train), "alpha_grid": ALPHA_GRID, "reg_grid": REG_GRID,
           "K_grid": K_GRID, "folds": "KFold(5, shuffle=True, random_state=0)", "histories": {}}
    for cols, groups, label in r7.histories_for("CSN"):
        hist, y = train[:, cols], train[:, TARGET].astype(float)
        out = {}
        err, _ = cv_curve(hist, y, groups, "P4_alpha", ALPHA_GRID)
        best = min(ALPHA_GRID, key=lambda a: err[a])
        out["P4_alpha"] = {"cv_mse": {str(a): err[a] for a in ALPHA_GRID}, "selected": best, "selected_cv_mse": err[best]}
        print(label, "P4 alpha", best, f"{err[best]:.5f}", flush=True)
        for fam in ("X_gmm_full", "X_gmm_tied"):
            t0 = time.time()
            err, conv = cv_curve(hist, y, groups, fam, X_GRID)
            bic = {p: make_model(fam, p, groups).fit(hist, y).bic for p in X_GRID}
            b_all = min(X_GRID, key=lambda p: (round(err[p], 12), p))
            b_k2 = min((p for p in X_GRID if p[0] >= 2), key=lambda p: (round(err[p], 12), p))
            out[fam] = {"cv_mse": {_key(p): err[p] for p in X_GRID}, "bic_full_training": {_key(p): bic[p] for p in X_GRID},
                        "all_folds_converged": {_key(p): conv[p] for p in X_GRID},
                        "selected": list(b_all), "selected_cv_mse": err[b_all],
                        "selected_K2plus": list(b_k2), "selected_K2plus_cv_mse": err[b_k2],
                        "bic_argmin": list(min(X_GRID, key=lambda p: bic[p]))}
            print(f"  {fam}: best {b_all} {err[b_all]:.5f}; best K>=2 {b_k2} {err[b_k2]:.5f} ({time.time() - t0:.0f}s)", flush=True)
        f = min(("X_gmm_full", "X_gmm_tied"), key=lambda fm: out[fm]["selected_K2plus_cv_mse"])
        out["X_mix_best_K2plus"] = {"family": f, "param": out[f]["selected_K2plus"], "cv_mse": out[f]["selected_K2plus_cv_mse"]}
        res["histories"][label] = out
    with Path(args.selection).open("x") as fh:
        fh.write(json.dumps(res, indent=1) + "\n")


def extra_specs(sel11):
    t = lambda v: tuple(v)  # noqa: E731
    return {
        "P4_cv": ("P4_alpha", sel11["P4_alpha"]["selected"]),
        "X_gmm_full_best": ("X_gmm_full", t(sel11["X_gmm_full"]["selected"])),
        "X_gmm_full_K2plus": ("X_gmm_full", t(sel11["X_gmm_full"]["selected_K2plus"])),
        "X_gmm_tied_best": ("X_gmm_tied", t(sel11["X_gmm_tied"]["selected"])),
        "X_gmm_tied_K2plus": ("X_gmm_tied", t(sel11["X_gmm_tied"]["selected_K2plus"])),
        "X_mix_best_K2plus": (sel11["X_mix_best_K2plus"]["family"], t(sel11["X_mix_best_K2plus"]["param"])),
    }


def _param(sel, family):
    p = sel[family]["selected"]
    return tuple(p) if isinstance(p, list) else p


def model_specs(sel):
    """name -> (family, param) for one history."""
    v = sel["VM1"]
    return {
        "P1_item_mean": ("P1_item_mean", None),
        "P4_item_ridge": ("P4_item_ridge", None),
        "PS_style_ridge": ("PS_style_ridge", None),
        "PS_plus_P4": ("PS_plus_P4", None),
        "P5_knn": ("P5_knn", _param(sel, "P5_knn")),
        "VM1": (v["variant"], v["K"]),
        "VM1a_gmm_conditional": ("VM1a_gmm_conditional", _param(sel, "VM1a_gmm_conditional")),
        "VM1b_mixture_ridge": ("VM1b_mixture_ridge", _param(sel, "VM1b_mixture_ridge")),
        "VM1b_K1_equals_P4": ("VM1b_mixture_ridge", 1),
        "E1_mfa": ("E1_mfa", _param(sel, "E1_mfa")),
        "E2_kmeans_onehot_P4": ("E2_kmeans_onehot_P4", _param(sel, "E2_kmeans_onehot_P4")),
        "E3_latent_class": ("E3_latent_class", _param(sel, "E3_latent_class")),
    }


EXPLORATORY = ("E1_mfa", "E2_kmeans_onehot_P4", "E3_latent_class")
EXPLORATORY_V11 = ("X_gmm_full_best", "X_gmm_full_K2plus", "X_gmm_tied_best", "X_gmm_tied_K2plus", "X_mix_best_K2plus")


def h13_verdict(ci, k_per_history):
    if all(k == 1 for k in k_per_history):
        return "отказ (CV выбрала K = 1 в обеих историях)"
    if ci[1] < H13_MARGIN:
        return "польза"
    if ci[0] > H13_MARGIN:
        return "отказ"
    return "недостаточная точность"


def cmd_evaluate(args):
    sel_all = json.loads(Path(args.selection).read_text())
    sel11 = json.loads(Path(args.extra).read_text()) if args.extra else None
    train, test, *_ = load_ipip(args.root / "ipip50.zip", offset=OFFSET)
    assert sha(train) == sel_all["train_sha256"], "training matrix differs from the one used for selection"
    assert sel11 is None or sha(train) == sel11["train_sha256"], "training matrix differs (select11)"
    hist = r7.histories_for("CSN")
    truth = test[:, TARGET].astype(float)
    y_train = train[:, TARGET].astype(float)
    u, v, draws = pairs_and_draws(test, [(c, g) for c, g, _ in hist])
    rng = np.random.default_rng(1974)
    real, perm, cf, fitted_info, leak = [], [], [], [], {}
    for cols, groups, label in hist:
        t0 = time.time()
        sel = sel_all["histories"][label]
        known = test[:, cols]
        perms = [shuffle_within_key(known, groups, rng) for _ in range(SHUFFLES)]
        specs = model_specs(sel)
        if sel11 is not None:
            specs.update(extra_specs(sel11["histories"][label]))
        r_h, p_h, c_h, info = {}, [{} for _ in perms], {}, {}
        for name, (family, param) in specs.items():
            preds, m = fit_predict(family, param, groups, train[:, cols], y_train, [known] + perms)
            r_h[name] = preds[0]
            for i, p in enumerate(preds[1:]):
                p_h[i][name] = p
            info[name] = {"family": family, "param": list(param) if isinstance(param, tuple) else param,
                          "converged_full_fit": bool(m.converged)}
            oof = np.zeros_like(y_train)
            for tr, va in r7.folds(len(train)):
                oof[va] = make_model(family, param, groups).fit(train[tr][:, cols], y_train[tr]).predict(train[va][:, cols])
            c_h[name] = oof
            if name == "VM1":   # leakage check (ii): forecasts depend on test histories only
                fake = test.copy()
                fake[:, TARGET] = np.random.default_rng(7).integers(1, 6, size=(len(test), len(TARGET)))
                leak[label] = float(np.max(np.abs(m.predict(fake[:, cols]) - r_h[name])))
        real.append(r_h)
        perm.append(p_h)
        cf.append(c_h)
        fitted_info.append(info)
        print(label, f"{time.time() - t0:.0f}s", flush=True)
    names = list(real[0])
    cohort_mean = y_train.mean(0)
    n = len(test)
    pdraws = np.random.default_rng(42).integers(n, size=(10000, n))
    per_person = {nm: r7.person_mse([r_[nm] for r_ in real], truth) for nm in names}
    per_hist = {nm: [float(np.square(r_[nm] - truth).mean()) for r_ in real] for nm in names}
    out, checks = {}, {}
    for nm in names:
        tp = [r_[nm] for r_ in real]
        pp = [[p[nm] for p in ps] for ps in perm]
        trp = [c[nm] for c in cf]
        dec = r7.mse_decomposition(tp, trp, cohort_mean, truth)
        vals, s_vals = r7.pairing_values(tp, pp, truth, u, v)
        kk = r7.rival_k(nm, cf)          # v1.1: P4 -> 1, P1 constant -> None (k undefined, C~ = 0)
        c_sum = r7.contrast_summary(vals, draws)
        out[nm] = {
            "mse": float(per_person[nm].mean()),
            "mse_by_history": dict(zip([h[2] for h in hist], per_hist[nm])),
            "delta_P4": r7.person_boot(per_person[nm] - per_person["P4_item_ridge"], pdraws),
            "delta_PS_plus_P4": r7.person_boot(per_person[nm] - per_person["PS_plus_P4"], pdraws),
            "delta_P5": r7.person_boot(per_person[nm] - per_person["P5_knn"], pdraws),
            **({"delta_P4_cv": r7.person_boot(per_person[nm] - per_person["P4_cv"], pdraws)} if "P4_cv" in per_person else {}),
            "L_level": r7.person_boot(dec["L"], pdraws),
            "D_deviations": r7.person_boot(dec["D"], pdraws),
            "C": c_sum,
            "C_full_summary": summary(vals, draws),
            "k_scale": kk,
            "train_between_person_sd": r7.between_person_sd(trp),
            "C_tilde": r7.normalized_contrast(vals, draws, kk),
            "variant_accuracy": r7.variant_accuracy(tp, truth),
            "r2_decentered": r7.decentered_r2(tp, truth),
            "crossfit_train_mse": float(np.mean([np.square(c - y_train).mean() for c in trp])),
            "fit": [fi[nm] for fi in fitted_info],
            "role": ("H13" if nm == "VM1" else "exploratory, outside registration" if nm in EXPLORATORY
                     else "exploratory v1.1 (review), outside registration" if nm in EXPLORATORY_V11
                     else "rival v1.1 (P4 with alpha by training CV)" if nm == "P4_cv"
                     else "code check" if nm == "VM1b_K1_equals_P4" else
                     "secondary V-M1 variant" if nm.startswith("VM1") else "rival"),
        }
        checks[nm] = {"L_plus_D_minus_(mse-P1)": float(np.max(np.abs(dec["L"] + dec["D"] - (dec["mse_x"] - dec["mse_p1"]))))}
    bundle = (real, perm, truth, u, v, draws, cf, hist)      # R7 v1.1+ bundle format
    c_p4 = out["P4_item_ridge"]["C"]["mean"]
    neg = r7.negative_control(test, bundle, c_p4)
    neg_null = r7.negative_control_null(bundle, c_p4)       # descriptive: power of the R7 criterion
    k_vm1 = [sel_all["histories"][h[2]]["VM1"]["K"] for h in hist]
    verdicts = {"VM1": h13_verdict(out["VM1"]["delta_P4"]["ci95"], k_vm1)}
    for nm in ("VM1a_gmm_conditional", "VM1b_mixture_ridge"):
        verdicts[nm] = h13_verdict(out[nm]["delta_P4"]["ci95"],
                                   [sel_all["histories"][h[2]][nm]["selected"] for h in hist]) + " (описательно)"
    beats = {nm: bool(out[nm]["delta_P4"]["ci95"][1] < 0) for nm in EXPLORATORY}
    # v1.1: GMM K = 1, reg_covar = 1/12 equals Ridge(alpha = n/12) on raw items
    eq, alpha_std = {}, {}
    for cols, groups, label in hist:
        g1 = GMMConditional(1).fit(train[:, cols], y_train).predict(test[:, cols])
        rr = Ridge(alpha=len(train) * REG).fit(train[:, cols].astype(float), y_train).predict(test[:, cols].astype(float))
        eq[label] = float(np.max(np.abs(g1 - rr)))
        var = train[:, cols].astype(float).var(0)
        alpha_std[label] = [float((len(train) * REG / var).min()), float((len(train) * REG / var).max())]
    import platform
    import scipy
    import sklearn
    import subprocess
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=HERE, capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "adapter_identity_vm1.py", "adapter_identity_r7.py"],
                               cwd=HERE, capture_output=True, text=True).stdout.strip().splitlines()
    except OSError:
        commit, dirty = None, None
    environment = {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
                   "sklearn": sklearn.__version__, "git_head": commit, "uncommitted_code_files": dirty,
                   "sha256_adapter_identity_vm1_py": hashlib.sha256((HERE / "adapter_identity_vm1.py").read_bytes()).hexdigest(),
                   "sha256_adapter_identity_r7_py": hashlib.sha256((HERE / "adapter_identity_r7.py").read_bytes()).hexdigest()}
    global_checks = {
        "selection_train_sha_matches": True,
        "selection_stage_had_no_test_matrix": True,
        "structural_check_VM1_forecast_unchanged_when_test_targets_randomized_maxabs": leak,
        "GMM_K1_minus_Ridge_alpha_n_over_12_raw_maxabs_test": eq,
        "GMM_K1_equivalent_standardized_alpha_range": alpha_std,
        "VM1b_K1_minus_P4_maxabs_test": float(max(np.max(np.abs(r_["VM1b_K1_equals_P4"] - r_["P4_item_ridge"])) for r_ in real)),
        "VM1b_K1_minus_P4_maxabs_crossfit": float(max(np.max(np.abs(c["VM1b_K1_equals_P4"] - c["P4_item_ridge"])) for c in cf)),
        "C_P1": out["P1_item_mean"]["C"]["mean"],
        "C_tilde_P4_minus_C_P4": out["P4_item_ridge"]["C_tilde"]["mean"] - c_p4,
        "R6_reference": {"mse_P4": 1.3155, "mse_P1": 1.4016, "C_P4": 0.0902},
        "here": {"mse_P4": out["P4_item_ridge"]["mse"], "mse_P1": out["P1_item_mean"]["mse"], "C_P4": c_p4},
        "negative_control_all_equivalent_to_zero": neg["all_equivalent_to_zero"],
    }
    v11 = {}
    if sel11 is not None:
        mix = out["X_mix_best_K2plus"]
        v11 = {"selection11_file_sha256": hashlib.sha256(Path(args.extra).read_bytes()).hexdigest(), "selection11": sel11,
               "P4_cv_alpha_per_history": [sel11["histories"][h[2]]["P4_alpha"]["selected"] for h in hist],
               "best_mixture_K2plus_vs_P4_cv": mix["delta_P4_cv"], "best_mixture_K2plus_vs_P4": mix["delta_P4"],
               "VM1_vs_P4_cv": out["VM1"]["delta_P4_cv"],
               "exploratory_v11_beats_P4_cv_upper_ci_below_0": {nm: bool(out[nm]["delta_P4_cv"]["ci95"][1] < 0)
                                                                for nm in EXPLORATORY_V11}}
    result = {"protocol": "adapter-identity-vm1-protocol.md v1.1", "corpus": "ipip4", "offset": OFFSET,
              "environment": environment, "v1_1": v11,
              "status": "разведочная оценка на открытом тесте IPIP-4 (не подтверждение); IPIP-5 не использовался",
              "author_forecast_H13": "отказ",
              "people": {"train": int(len(train)), "test": int(len(test))}, "pairs": int(len(u)),
              "selection_file_sha256": hashlib.sha256(Path(args.selection).read_bytes()).hexdigest(),
              "selection": sel_all, "H13": {"delta": "MSE(VM1) - MSE(P4)", "margin": H13_MARGIN,
                                            "K_per_history": k_vm1,
                                            "variant_per_history": [sel_all["histories"][h[2]]["VM1"]["variant"] for h in hist],
                                            "delta_P4": out["VM1"]["delta_P4"], "verdict_exploratory": verdicts["VM1"]},
              "secondary_verdicts": verdicts,
              "exploratory_beats_P4_upper_ci_below_0": beats,
              "exploratory_note": "E1-E3 вне регистрации; выигрыш у P4 здесь — разведка на открытом тесте, требует "
                                  "подтверждения на IPIP-5 отдельной версией плана",
              "labels": {"PS_style_ridge": PS_LABEL},
              "models": out, "checks": checks, "checks_global": global_checks,
              "negative_control_CSN": {"seed": 4040, "margin": 0.25, "C_P4_real": c_p4, "rivals": neg},
              "negative_control_CSN_null": neg_null}
    with Path(args.output).open("x") as f:
        f.write(json.dumps(result, indent=1, ensure_ascii=False) + "\n")
    os.makedirs(args.local, exist_ok=True)
    np.save(Path(args.local) / "vm1-ipip4.npy",
            np.array({"real": real, "perm_mean": [{nm: np.mean([p[nm] for p in ps], 0) for nm in names} for ps in perm],
                      "train_crossfit": cf, "u": u, "v": v}, dtype=object), allow_pickle=True)
    print(json.dumps(result["H13"], ensure_ascii=False, indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    s = sub.add_parser("select"); s.add_argument("root", type=Path); s.add_argument("selection", type=Path)
    e = sub.add_parser("evaluate"); e.add_argument("root", type=Path); e.add_argument("selection", type=Path)
    e.add_argument("output", type=Path); e.add_argument("local", type=Path)
    e.add_argument("--extra", type=Path, default=None)
    s11 = sub.add_parser("select11"); s11.add_argument("root", type=Path); s11.add_argument("selection", type=Path)
    a = parser.parse_args()
    {"select": cmd_select, "select11": cmd_select11, "evaluate": cmd_evaluate}[a.command](a)
