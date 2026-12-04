"""Plan amendment v3.4 (draft): operating characteristics of two instrument fixes, before any IPIP-5 forecast.

Defect 1 (H3): the registered S1 = mean_j corr(d_X, y - P4) is biased downwards under the null (E1: S1(P4)
-0.077 under N0, -0.029 under N1; empirical IPIP-4 -0.037). Mechanism checked here: under exact within-key
symmetry ridge's pairing contribution d_P4 = (beta_hat - beta)(h - mean_k Pi_k h) is pure coefficient noise,
and the same noise enters the residual y - P4 = u - (beta_hat - beta) h with the opposite sign. A slope-only
recalibration (S1a) multiplies this term by b and does not remove it; a residual that also controls the
permuted-history ridge forecast (S1c) does, because under the symmetry the real and the permuted forecasts are
exchangeable noisy copies of the same population forecast.

  S1   (registered, R4): e   = y - P4_real
  S1a  (slope only)    : e_a = y - (a_j + b_j P4_real)                    a, b: cross-fit OLS on training people
  S1c  (proposed)      : e_c = y - (a_j + b_j P4_real + c_j P4_perm)       a, b, c: cross-fit OLS on training
                         P4_perm = mean of P4 over the same 4 within-key shuffles that define d (rng 1974)
  S1p  (test partial)  : partial corr(d_X, y | P4_real, P4_perm) on the test people (undefined for X = P4)
All four: Pearson corr per (history, item), mean over 2 x 10, percentile bootstrap over people.

Defect 2 (R7 negative control target): with 800 pairs SE(C~) ~ 0.1 C(P4), so the single-permutation
criterion "90 % CI of C~ inside +-0.25 C(P4)" passes ~50 % of exact nulls for P4. Candidates:
  (v3)  single permutation (seed 4040), 90 % CI inside +-0.25 C(P4)              [registered]
  (ii)  single permutation, 90 % CI inside +-0.40 C(P4)
  (i-a) M = 100 target permutations (seeds 4041..4140), |mean C~| < 0.25 C(P4)
  (i-b) same, mean +- 1.645 SD/sqrt(M) inside +-0.25 C(P4)                       [proposed]
Operating characteristics on the opened IPIP-4 test (R7 / V-M1 forecasts from work/), with injected leaks:
  gated   : X_real <- X_real + eps (y~ - X_real), permuted forecasts untouched (the scoring target reaches
            the real-history forecast; detectable by C on y~)
  ungated : both real and permuted forecasts get eps (y~ - X)  -> C~ scales by (1 - eps); undetectable by design
  memorised real target (gated, y instead of y~)               -> ~0 on y~; undetectable by design
Optional extra control (P4 only): training targets permuted before fitting, C on the real test target, with a
leak of phi x 1 600 test people (real history + real target) into the fit.

Addendum (coordinator, after the E2 / V-M1 methods review): P4-CV (alpha by 5-fold CV on training people);
C-bar = C averaged over 50 pairings (split seeds 8149..8198) with a person-influence and a variance-decomposition
SE, coverage on null target permutations; coverage criterion for the negative control; training-target
permutation control for P3, P4, P5 (C~ and MSE vs P1). Subcommands p4cv, pairs, coverage, trainperm2.

Revision after the adversarial review of draft v3.4 (2026-12-04, items 1-10):
  - S1pp (primary for H3): partial corr(d_X, y | P4_real(a), P4_perm(a), a in PATH_ALPHAS = 3, 30, 300, 3000), i.e.
    the ridge regularisation path on the same training people is controlled. The two-control S1p of the first
    draft flagged ridge with another alpha on the same cohort as "own signal" (IPIP-4: alpha 1-10 -0.029,
    alpha 100-1000 +0.029). Null X "ridge alpha 100 / 1000 on the same training people" added to the synthetic
    sets and to IPIP-4; boot_partial orthonormalises the controls per column (numerical stability).
  - three outcomes for H3 (subset / own signal with Holm over X on p = 1 - Phi(S1pp / SE_total) / insufficient);
    partial r^2 bound on the MSE gain reported per X.
  - C-bar: primary CI = person influence (psi); secondary = variance decomposition with SE^2_pairs averaged
    over all 50 pairings (pairs2).
  - negative control: bound 0.25 x C-bar(P4) (50 pairings); extra X with call noise (P4 + N(0, 0.3^2)) and an
    R5-like no-cohort text forecast + N(0, 0.5^2) (nc_rivals).

ASSUMPTIONS (stated before running)
B1. Synthetic generator = E1 (synthetic_control.fit_generator / equalise on IPIP-4 training people; nuance
    scale s_emp read from synthetic-control.json). Seeds SeedSequence([20261204, 34, condition, set, stream]).
B2. Nonlinear alternative NL: for every target item t and history s one random pair (i, k) of history items;
    latent target += kappa * sum_s u_i u_k / sqrt(2), u = standardized unique parts (zero linear projection on
    the factors; ridge cannot represent it). X_NL = P4 + gamma_t,s * (z_i z_k - mean), z = observed answers
    standardized on training, gamma by OLS on the training in-sample ridge residual (X knows which pair matters,
    as a text prior might; it estimates only the size from the cohort).
B3. Oracle linear X: ridge (alpha 30) on 100 000 people from the same generator (same B / NL pairs): the
    population linear map without estimation noise ("prior knowledge of linear coupling").
B4. Null X's: P4; P4 + independent N(0, 0.3^2) per call (LLM-like noise); P3 = FA(5) conditional expectation
    on the same training people (own, partly shared estimation noise).
B5. Calibration on training people only: KFold(K, shuffle, random_state=0), K = 5 (as R7) and 20, 4 within-key
    shuffles of each held-out fold from default_rng(7341) (sequential over histories); and exact leave-one-out
    (LOO, closed form for ridge, scaler fixed on all training; shuffles of all training histories from the same
    seed). LOO matches the fit size (1 999 vs 2 000) of the forecasts the calibration is applied to.
B4b. Extra null X: ridge on training people 0..999 only (its pairing information is a subset of P4's).
B6. S1 bootstrap: 2 000 person draws (seed 42) in synthetic sets (as E1); 10 000 (seed 42) on IPIP-4.
B6b. Total-variance CI (added after the first synthetic run showed SD across sets > person-bootstrap SE, also for
    the registered S1): point +- 1.96 sqrt(SE_person^2 + SD_training^2), SD_training over B resamples of the
    training people (default_rng(4343)) with P4 and its LOO calibration refitted and X held fixed (X = P4: d
    refitted too). B = 100 in synthetic sets, 1 000 on IPIP-4.
B7. Negative control: target permutation j uses default_rng(4041 + j).permutation(1600); block r = seeds
    4041 + 100 r ... 4140 + 100 r; block 0 is the proposed registered block. C~ bootstrap = R7 pairs and draws.
B8. IPIP-5 is not read; ipip5_access is not imported.
"""

import argparse
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_var, "1")

import numpy as np
from scipy.stats import norm
from sklearn.decomposition import FactorAnalysis
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).parent
REPO = Path(__file__).resolve().parents[4]
WORK = REPO / "work" / "v34"
sys.path.insert(0, str(HERE))
import synthetic_control as sc  # noqa: E402
from adapter_identity_audit import predict, shuffle_within_key  # noqa: E402
from adapter_identity_ipip import load_ipip  # noqa: E402
from adapter_identity_r4 import THRESHOLD, correlations, verdict  # noqa: E402
from adapter_identity_r6 import TARGET  # noqa: E402
from adapter_identity_ridge_reference import pairs_and_draws  # noqa: E402
import adapter_identity_lora as experiment  # noqa: E402
import adapter_identity_r7 as r7  # noqa: E402

TRAIN, TEST, SHUFFLES = 2000, 1600, 4
ROOT = 20261204
CAL_SEED = 7341
TB_SEED = 4343
TB_SYNTH, TB_IPIP4 = 100, 1000
NOISE_SD = 0.3
ORACLE_N = 100_000
S1_DRAWS_SYNTH = 2000
CONDITIONS = {          # name: (loadings, nuance lambda, nonlinear kappa)
    "N0": ("equal", 0.0, 0.0),
    "N1": ("empirical", 0.0, 0.0),
    "N2_lambda1": ("empirical", 1.0, 0.0),
    "NL_kappa0.125": ("empirical", 0.0, 0.125),
    "NL_kappa0.18": ("empirical", 0.0, 0.18),
    "NL_kappa0.25": ("empirical", 0.0, 0.25),
}
VARIANTS = ("S1", "S1a_K5", "S1a_LOO", "S1c_K5", "S1c_K20", "S1c_LOO", "S1p", "S1pp", "S1_tb", "S1c_LOO_tb", "S1p_tb",
            "S1pp_tb")
PATH_ALPHAS = (3.0, 30.0, 300.0, 3000.0)       # review v3.4: S1p controls the ridge regularisation path (S1pp)
M_BLOCK, BLOCKS = 100, 10
EPS_GRID = (0.0, 0.0025, 0.005, 0.0075, 0.01, 0.0125, 0.015, 0.02, 0.03, 0.05)
MARGINS = {"v3_single_0.25": 0.25, "ii_single_0.40": 0.40, "single_0.50": 0.50}


# ---- ridge with one fit and many predictions (identical to adapter_identity_audit.predict) -------------

class RidgeFit:
    def __init__(self, x, y):
        self.scale = StandardScaler().fit(x)
        self.model = Ridge(alpha=30).fit(self.scale.transform(x), y)

    def __call__(self, x):
        return self.model.predict(self.scale.transform(x))


# ---- bootstrap machinery (counts matrices make the person bootstrap a matrix product) ------------------

class RidgePath:
    """Ridge (StandardScaler + sklearn Ridge, intercept) for several alphas from one SVD; equals RidgeFit per alpha."""

    def __init__(self, x, y, alphas):
        self.scale = StandardScaler().fit(x)
        xs = self.scale.transform(x)
        self.mu = y.mean(0)
        u, sv, vt = np.linalg.svd(xs, full_matrices=False)
        uy = u.T @ (y - self.mu)
        self.beta = {a: vt.T @ ((sv / (sv ** 2 + a))[:, None] * uy) for a in alphas}

    def __call__(self, x, alpha):
        return self.scale.transform(x) @ self.beta[alpha] + self.mu


def path_controls(fit_x_list, fit_y, test_list, perms_list, alphas=PATH_ALPHAS):
    """Concatenated over histories: [real_a1, perm_a1, real_a2, perm_a2, ...] for the alphas of the path."""
    out = {a: ([], []) for a in alphas}
    for fx, tx, perms in zip(fit_x_list, test_list, perms_list):
        m = RidgePath(fx, fit_y, alphas)
        for a in alphas:
            out[a][0].append(m(tx, a))
            out[a][1].append(np.mean([m(q, a) for q in perms], axis=0))
    ctrl = []
    for a in alphas:
        ctrl += [np.hstack(out[a][0]), np.hstack(out[a][1])]
    return ctrl


def partial_points(y, controls, dmap):
    """Point partial corr(y, d | controls), mean over columns, for several d at once (one QR per column).
    y, controls[i], d: (n, k). Returns {name: value or None (d in span of controls)}; also per-column details."""
    n, k = y.shape
    Q = [np.linalg.qr(np.column_stack([np.ones(n)] + [c[:, j] for c in controls]))[0] for j in range(k)]
    ry = np.column_stack([y[:, j] - Q[j] @ (Q[j].T @ y[:, j]) for j in range(k)])
    out, detail = {}, {}
    for name, d in dmap.items():
        rd = np.column_stack([d[:, j] - Q[j] @ (Q[j].T @ d[:, j]) for j in range(k)])
        if np.mean(rd.std(0)) < 1e-8 * max(float(np.mean(d.std(0))), 1e-12):
            out[name] = None
            continue
        r = (ry * rd).sum(0) / np.sqrt((ry * ry).sum(0) * (rd * rd).sum(0))
        out[name] = float(r.mean())
        resid_var = (ry * ry).sum(0) / (n - Q[0].shape[1])
        detail[name] = {"mean_r2": float(np.mean(r ** 2)), "mean_var_y_given_controls": float(resid_var.mean()),
                        "mse_gain_bound_mean_r2_var": float(np.mean(r ** 2 * resid_var))}
    return out, detail


def counts(draws, n):
    w = np.zeros((len(draws), n))
    for i, d in enumerate(draws):
        w[i] = np.bincount(d, minlength=n)
    return w


def corr_cols(a, b):
    a = a - a.mean(0)
    b = b - b.mean(0)
    return (a * b).sum(0) / np.sqrt((a * a).sum(0) * (b * b).sum(0))


def boot_corr(a, b, w):
    """Mean over columns of Pearson corr(a[:, k], b[:, k]); point and bootstrap (w = counts, D x n)."""
    n = len(a)
    a = a - a.mean(0)
    b = b - b.mean(0)
    k = a.shape[1]
    m = w @ np.hstack([a, b, a * b, a * a, b * b]) / n
    ma, mb, mab, maa, mbb = (m[:, i * k:(i + 1) * k] for i in range(5))
    r = (mab - ma * mb) / np.sqrt((maa - ma ** 2) * (mbb - mb ** 2))
    return float(corr_cols(a, b).mean()), r.mean(1)


def boot_partial(y, dx, controls, w):
    """Mean over columns of partial corr(y, dx | controls); None if dx is (numerically) in span(controls)."""
    n = len(y)
    # numerically stable: replace the controls of each column by an orthonormal basis of their centred span
    # (partial correlation depends only on the span; nearly collinear controls, e.g. ridge path alpha 3 vs 30,
    # otherwise give an ill-conditioned covariance and negative precision diagonals in bootstrap draws)
    k_ = y.shape[1]
    cen = [c - c.mean(0) for c in controls]
    ortho = [np.zeros_like(y) for _ in controls]
    for j in range(k_):
        qj = np.linalg.qr(np.column_stack([c[:, j] for c in cen]))[0] * np.sqrt(n)
        for i in range(len(controls)):
            ortho[i][:, j] = qj[:, i]
    vars_ = [y] + ortho + [dx]
    p = len(vars_)
    vars_ = [v - v.mean(0) for v in vars_]
    # dx collinear with controls -> undefined
    X = np.stack(controls + [np.ones_like(y)], axis=-1)              # n, k, q
    resid = []
    for col in range(y.shape[1]):
        coef, *_ = np.linalg.lstsq(X[:, col], dx[:, col], rcond=None)
        resid.append(dx[:, col] - X[:, col] @ coef)
    if np.mean([np.std(r) for r in resid]) < 1e-8 * max(np.std(dx), 1e-12):
        return None, None
    k = y.shape[1]
    pairs = [(i, j) for i in range(p) for j in range(i, p)]
    stack = np.hstack([vars_[i] for i in range(p)] + [vars_[i] * vars_[j] for i, j in pairs])
    def partial(mom):                                               # mom: (D, (p + len(pairs)) * k)
        D = mom.shape[0]
        means = mom[:, :p * k].reshape(D, p, k)
        cov = np.zeros((D, k, p, p))
        for idx, (i, j) in enumerate(pairs):
            c = mom[:, (p + idx) * k:(p + idx + 1) * k] - means[:, i] * means[:, j]
            cov[:, :, i, j] = c
            cov[:, :, j, i] = c
        prec = np.linalg.inv(cov)
        return -prec[..., 0, p - 1] / np.sqrt(prec[..., 0, 0] * prec[..., p - 1, p - 1])
    point = partial(stack.mean(0, keepdims=True) * 1.0)[0].mean()
    boot = partial(w @ stack / n).mean(1)
    return float(point), boot


def summarize(point, boot):
    if point is None:
        return None
    lo, hi = np.quantile(boot, [.025, .975]).tolist()
    return {"mean": point, "ci95": [lo, hi], "verdict": verdict([lo, hi]), "se_person": float(np.std(boot, ddof=1))}


def point_stats_many(y, p4r, p4p, dmap, cal, path_ctrl):
    """Point S1, S1c (calibration `cal`), S1p (controls P4 real/perm) and S1pp (path controls) for several X."""
    e, _, ec = residuals(y, p4r, p4p, cal)
    yy = np.hstack([y for _ in p4r])
    out = {x: {"S1": float(corr_cols(d, e).mean()), "S1c_LOO": float(corr_cols(d, ec).mean())} for x, d in dmap.items()}
    sp, _ = partial_points(yy, [np.hstack(p4r), np.hstack(p4p)], dmap)
    spp, _ = partial_points(yy, path_ctrl, dmap)
    for x in dmap:
        out[x]["S1p"] = sp[x]
        out[x]["S1pp"] = spp[x]
    return out


def training_bootstrap(train, test, histories, test_perms, d_fixed, B, seed=TB_SEED):
    """Variance of the point statistics over resamples of the TRAINING people (P4 and its LOO calibration refitted;
    forecasts of X are held fixed, except X = P4, whose d is refitted). The person bootstrap on the test people
    holds the fitted ridge fixed and misses this component (E1 / v3.4 check: SD across synthetic sets > bootstrap SE).
    """
    rng = np.random.default_rng(seed)
    y = test[:, TARGET].astype(float)
    vals = {x: [] for x in d_fixed}
    for _ in range(B):
        tb = train[rng.integers(len(train), size=len(train))]
        ytb = tb[:, TARGET].astype(float)
        ctrl = path_controls([tb[:, c] for c, _ in histories], ytb, [test[:, c] for c, _ in histories], test_perms)
        i30 = 2 * PATH_ALPHAS.index(30.0)
        p4r_h, p4p_h = ctrl[i30], ctrl[i30 + 1]
        k = y.shape[1]
        p4r = [p4r_h[:, s * k:(s + 1) * k] for s in range(len(histories))]
        p4p = [p4p_h[:, s * k:(s + 1) * k] for s in range(len(histories))]
        cal = calibration_loo(tb, histories, TARGET)
        dmap = {x: (p4r_h - p4p_h if d is None else np.hstack(d)) for x, d in d_fixed.items()}
        pts = point_stats_many(y, p4r, p4p, dmap, cal, ctrl)
        for x in d_fixed:
            vals[x].append(pts[x])
    out = {}
    for x, vs in vals.items():
        out[x] = {}
        for key in vs[0]:
            arr = [v[key] for v in vs if v[key] is not None]
            out[x][key] = float(np.std(arr, ddof=1)) if len(arr) > 2 else None
    return out


def combine(fam_entry, sd_train):
    """Total-variance CI: point +- 1.96 sqrt(se_person^2 + sd_train^2); R4 verdict on it."""
    if fam_entry is None or sd_train is None:
        return None
    se = float(np.sqrt(fam_entry["se_person"] ** 2 + sd_train ** 2))
    lo, hi = fam_entry["mean"] - 1.96 * se, fam_entry["mean"] + 1.96 * se
    return {"mean": fam_entry["mean"], "ci95": [lo, hi], "verdict": verdict([lo, hi]), "se_total": se,
            "se_person": fam_entry["se_person"], "sd_training": sd_train,
            "p_one_sided_gt0": float(1 - norm.cdf(fam_entry["mean"] / se))}


def holm(pvals):
    """Holm step-down adjusted p-values for a dict {name: p}."""
    names = sorted(pvals, key=pvals.get)
    m, run, out = len(names), 0.0, {}
    for i, nm in enumerate(names):
        run = max(run, min(1.0, (m - i) * pvals[nm]))
        out[nm] = run
    return out


def three_outcomes(entry, p_holm):
    """v3.4 H3 rule on S1pp (full CI): confirmed = R4 'subset within precision'; refuted = Holm p < 0.05;
    otherwise insufficient precision."""
    lo, hi = entry["ci95"]
    if p_holm < 0.05:
        return "refuted (own pairing signal beyond the ridge path)"
    if hi < THRESHOLD and lo <= 0:
        return "confirmed (subset within precision)"
    return "insufficient precision"


# ---- calibration of the ridge residual on training people (cross-fit) ---------------------------------

def ols(y, *cols):
    X = np.column_stack([np.ones(len(y))] + list(cols))
    return np.linalg.lstsq(X, y, rcond=None)[0]


def calibration(train, histories, target, k_folds):
    """Per history: per-item coefficients (a, b) for S1a and (a, b, c) for S1c from out-of-fold P4 forecasts."""
    rng = np.random.default_rng(CAL_SEED)
    y = train[:, target].astype(float)
    out = []
    for cols, groups in histories:
        real, perm = np.zeros_like(y), np.zeros_like(y)
        for tr, va in KFold(k_folds, shuffle=True, random_state=0).split(y):
            m = RidgeFit(train[tr][:, cols], y[tr])
            known = train[va][:, cols]
            real[va] = m(known)
            perm[va] = np.mean([m(shuffle_within_key(known, groups, rng)) for _ in range(SHUFFLES)], axis=0)
        slope = np.array([ols(y[:, j], real[:, j]) for j in range(y.shape[1])])
        full = np.array([ols(y[:, j], real[:, j], perm[:, j]) for j in range(y.shape[1])])
        out.append({"slope": slope, "full": full})
    return out


def calibration_loo(train, histories, target):
    """Exact leave-one-out version of `calibration` for ridge (Sherman-Morrison; scaler fixed on all training).

    Fit size 1 999 matches the 2 000-person fit used on the test people, so the noise level of the calibrating
    forecasts equals that of the forecasts it is applied to (K-fold cross-fit uses 1 600 / 1 900).
    """
    rng = np.random.default_rng(CAL_SEED)
    y = train[:, target].astype(float)
    out = []
    for cols, groups in histories:
        x = train[:, cols].astype(float)
        scaler = StandardScaler().fit(x)
        Z = np.column_stack([np.ones(len(x)), scaler.transform(x)])
        A = np.linalg.inv(Z.T @ Z + np.diag([0.0] + [30.0] * len(cols)))
        theta = A @ Z.T @ y
        h = np.einsum("ij,jk,ik->i", Z, A, Z)[:, None]
        e = y - Z @ theta
        real = Z @ theta - h * e / (1 - h)
        pv = []
        for _ in range(SHUFFLES):
            Zq = np.column_stack([np.ones(len(x)), scaler.transform(shuffle_within_key(train[:, cols], groups, rng))])
            cross = np.einsum("ij,jk,ik->i", Zq, A, Z)[:, None]
            pv.append(Zq @ theta - cross * e / (1 - h))
        perm = np.mean(pv, axis=0)
        slope = np.array([ols(y[:, j], real[:, j]) for j in range(y.shape[1])])
        full = np.array([ols(y[:, j], real[:, j], perm[:, j]) for j in range(y.shape[1])])
        out.append({"slope": slope, "full": full, "loo_real": real})
    return out


def residuals(y, p4_real, p4_perm, cal):
    """Concatenated over histories: e (raw), e_a (slope), e_c (real + perm)."""
    e, ea, ec = [], [], []
    for r, p, c in zip(p4_real, p4_perm, cal):
        e.append(y - r)
        ea.append(y - (c["slope"][:, 0] + c["slope"][:, 1] * r))
        ec.append(y - (c["full"][:, 0] + c["full"][:, 1] * r + c["full"][:, 2] * p))
    return np.hstack(e), np.hstack(ea), np.hstack(ec)


def s1_family(y, p4_real, p4_perm, d_x, cals, w, is_p4=False, path_ctrl=None):
    """All S1 variants for one X. d_x: list over histories of (n, items); cals: {"K5", "K20", "LOO"}."""
    d = np.hstack(d_x)
    e, ea5, ec5 = residuals(y, p4_real, p4_perm, cals["K5"])
    _, _, ec20 = residuals(y, p4_real, p4_perm, cals["K20"])
    _, eal, ecl = residuals(y, p4_real, p4_perm, cals["LOO"])
    out = {"S1": summarize(*boot_corr(d, e, w)),
           "S1a_K5": summarize(*boot_corr(d, ea5, w)),
           "S1a_LOO": summarize(*boot_corr(d, eal, w)),
           "S1c_K5": summarize(*boot_corr(d, ec5, w)),
           "S1c_K20": summarize(*boot_corr(d, ec20, w)),
           "S1c_LOO": summarize(*boot_corr(d, ecl, w))}
    if is_p4:
        out["S1p"] = None
    else:
        yy = np.hstack([y for _ in p4_real])
        out["S1p"] = summarize(*boot_partial(yy, d, [np.hstack(p4_real), np.hstack(p4_perm)], w))
    if path_ctrl is not None:
        yy = np.hstack([y for _ in p4_real])
        out["S1pp"] = summarize(*boot_partial(yy, d, list(path_ctrl), w))
        if out["S1pp"] is not None:
            out["S1pp"]["bound"] = partial_points(yy, list(path_ctrl), {"x": d})[1].get("x")
    return out


# ---- synthetic generator (E1 + nonlinear pairing) --------------------------------------------------------

def simulate(gen, n, rng, B, hist, nl):
    W, psi = gen["W"], gen["psi"]
    f = rng.standard_normal((n, W.shape[0]))
    e = rng.standard_normal((n, W.shape[1])) * np.sqrt(psi)
    z = f @ W + e
    var = (W ** 2).sum(0) + psi
    if B is not None:
        z[:, TARGET] += e[:, hist] @ B
        var[TARGET] += (B ** 2 * psi[hist][:, None]).sum(0)
    if nl is not None:
        kappa, pairs = nl
        u = e / np.sqrt(psi)
        for t, plist in pairs.items():
            z[:, TARGET[t]] += kappa * sum(u[:, i] * u[:, k] for i, k in plist) / np.sqrt(len(plist))
            var[TARGET[t]] += kappa ** 2
    cuts = gen["probit"] * np.sqrt(var)[:, None]
    return (1 + (z[:, :, None] > cuts[None]).sum(axis=2)).astype(np.int64)


def fa_rival(train, cols, target):
    fa = FactorAnalysis(n_components=5, random_state=0).fit(train.astype(float))
    cov = fa.components_.T @ fa.components_ + np.diag(fa.noise_variance_)
    b = cov[np.ix_(target, cols)] @ np.linalg.pinv(cov[np.ix_(cols, cols)])
    mu = fa.mean_
    return lambda x: mu[target] + (x - mu[cols]) @ b.T


def evaluate_synthetic(job):
    name, index, gen, s_emp, histories, n_tb = job
    kind, lam, kappa = CONDITIONS[name]
    cond = list(CONDITIONS).index(name)
    seq = lambda stream: np.random.default_rng([ROOT, 34, cond, index, stream])
    hist = sc.history_items(histories)
    B = seq(1).standard_normal((len(hist), len(TARGET))) * lam * s_emp if lam > 0 else None
    nl = None
    if kappa > 0:
        rp = seq(3)
        pairs = {t: [tuple(cols[rp.choice(len(cols), 2, replace=False)]) for cols, _ in histories]
                 for t in range(len(TARGET))}
        nl = (kappa, pairs)
    t0 = time.time()
    data = simulate(gen, TRAIN + TEST, seq(0), B, hist, nl)
    train, test = data[:TRAIN], data[TRAIN:]
    y_tr, y = train[:, TARGET].astype(float), test[:, TARGET].astype(float)
    big = None
    if kind == "empirical":
        big = simulate(gen, ORACLE_N, seq(4), B, hist, nl)
    noise = seq(2)
    rng = np.random.default_rng(1974)
    p4r, p4p, fx = [], [], {"P4": [], "P4_plus_noise0.3": [], "P4_half_cohort": [], "ridge_alpha100": [],
                            "ridge_alpha1000": [], "P3_FA5": []}
    if big is not None:
        fx["ORACLE_linear"] = []
    if nl is not None:
        fx["NL_aware"] = []
    zmu, zsd = train.mean(0), train.std(0)
    test_perms = []
    for s, (cols, groups) in enumerate(histories):
        known = test[:, cols]
        perms = [shuffle_within_key(known, groups, rng) for _ in range(SHUFFLES)]
        test_perms.append(perms)
        m = RidgeFit(train[:, cols], y_tr)
        r, ps = m(known), [m(p) for p in perms]
        p = np.mean(ps, 0)
        p4r.append(r)
        p4p.append(p)
        fx["P4"].append(r - p)
        eta = noise.standard_normal((SHUFFLES + 1,) + r.shape) * NOISE_SD
        fx["P4_plus_noise0.3"].append((r + eta[0]) - np.mean([q + eta[k + 1] for k, q in enumerate(ps)], 0))
        mh = RidgeFit(train[:TRAIN // 2][:, cols], y_tr[:TRAIN // 2])
        fx["P4_half_cohort"].append(mh(known) - np.mean([mh(q) for q in perms], 0))
        ma = RidgePath(train[:, cols], y_tr, (100.0, 1000.0))
        for a in (100.0, 1000.0):
            fx[f"ridge_alpha{a:g}"].append(ma(known, a) - np.mean([ma(q, a) for q in perms], 0))
        fa = fa_rival(train, cols, TARGET)
        fx["P3_FA5"].append(fa(known) - np.mean([fa(q) for q in perms], 0))
        if big is not None:
            o = RidgeFit(big[:, cols], big[:, TARGET].astype(float))
            fx["ORACLE_linear"].append(o(known) - np.mean([o(q) for q in perms], 0))
        if nl is not None:
            res_tr = y_tr - m(train[:, cols])
            def g(x, t):
                i, k = nl[1][t][s]
                zi, zk = (x[:, list(cols).index(i)] - zmu[i]) / zsd[i], (x[:, list(cols).index(k)] - zmu[k]) / zsd[k]
                return zi * zk
            gam = []
            for t in range(len(TARGET)):
                gt = g(train[:, cols], t)
                gam.append((ols(res_tr[:, t], gt)[1], gt.mean()))
            add = lambda x: np.column_stack([gam[t][0] * (g(x, t) - gam[t][1]) for t in range(len(TARGET))])
            fx["NL_aware"].append((r + add(known)) - np.mean([q + add(pp) for q, pp in zip(ps, perms)], 0))
    cals = {"K5": calibration(train, histories, TARGET, 5), "K20": calibration(train, histories, TARGET, 20),
            "LOO": calibration_loo(train, histories, TARGET)}
    cal5 = cals["K5"]
    w = counts(np.random.default_rng(42).integers(TEST, size=(S1_DRAWS_SYNTH, TEST)), TEST)
    out = {"condition": name, "set": index}
    ctrl = path_controls([train[:, c] for c, _ in histories], y_tr, [test[:, c] for c, _ in histories], test_perms)
    sd_tb = training_bootstrap(train, test, histories, test_perms,
                               {x: (None if x == "P4" else d) for x, d in fx.items()}, n_tb) if n_tb else None
    for xname, d in fx.items():
        fam = s1_family(y, p4r, p4p, d, cals, w, is_p4=(xname == "P4"), path_ctrl=ctrl)
        if fam.get("S1pp") is not None:
            fam["S1pp"].pop("bound", None)
        if sd_tb is not None:
            for v in ("S1", "S1c_LOO", "S1p", "S1pp"):
                fam[v + "_tb"] = combine(fam.get(v), sd_tb[xname].get(v))
        out[xname] = {k: (None if v is None else {"mean": v["mean"], "lo": v["ci95"][0], "hi": v["ci95"][1]})
                      for k, v in fam.items()}
    out["calibration_mean_coef_K5"] = {"slope_b": float(np.mean([c["slope"][:, 1] for c in cal5])),
                                       "full_b": float(np.mean([c["full"][:, 1] for c in cal5])),
                                       "full_c": float(np.mean([c["full"][:, 2] for c in cal5])),
                                       "LOO_slope_b": float(np.mean([c["slope"][:, 1] for c in cals["LOO"]])),
                                       "LOO_full_b": float(np.mean([c["full"][:, 1] for c in cals["LOO"]])),
                                       "LOO_full_c": float(np.mean([c["full"][:, 2] for c in cals["LOO"]]))}
    out["seconds"] = time.time() - t0
    return out


def aggregate_synthetic(rows):
    out = {}
    for name in CONDITIONS:
        rs = [r for r in rows if r["condition"] == name]
        if not rs:
            continue
        xs = [k for k in rs[0] if isinstance(rs[0][k], dict) and k != "calibration_mean_coef_K5"]
        cond = {"sets": len(rs), "calibration_mean_coef_K5": {
            k: float(np.mean([r["calibration_mean_coef_K5"][k] for r in rs])) for k in rs[0]["calibration_mean_coef_K5"]}}
        for x in xs:
            cond[x] = {}
            for v in VARIANTS:
                vals = [r[x][v] for r in rs if r[x].get(v) is not None]
                if not vals:
                    cond[x][v] = None
                    continue
                m = np.array([q["mean"] for q in vals])
                lo = np.array([q["lo"] for q in vals])
                hi = np.array([q["hi"] for q in vals])
                cond[x][v] = {"mean": float(m.mean()), "sd": float(m.std(ddof=1)), "mc_se": float(m.std(ddof=1) / np.sqrt(len(m))),
                              "share_lower_gt0": float((lo > 0).mean()), "share_upper_lt0": float((hi < 0).mean()),
                              "share_upper_lt_threshold_and_lower_le0_subset": float(((hi < THRESHOLD) & (lo <= 0)).mean()),
                              "share_lower_gt0_upper_ge_threshold": float(((lo > 0) & (hi >= THRESHOLD)).mean()),
                              "mean_ci_halfwidth": float(((hi - lo) / 2).mean())}
        out[name] = cond
    return out


def cmd_synthetic(args):
    train, test, _, histories, *_ = load_ipip(sc.ARCHIVE, offset=sc.IPIP4_OFFSET)
    gen = sc.fit_generator(train)
    gen0 = sc.equalise(gen)
    s_emp = json.loads((HERE / "synthetic-control.json").read_text())["nuance_scale"]["s_emp"]
    conds = args.conditions.split(",") if args.conditions else list(CONDITIONS)
    jobs = [(name, i, gen0 if CONDITIONS[name][0] == "equal" else gen, s_emp, histories, args.tb)
            for name in conds for i in range(args.sets)]
    t0 = time.time()
    with Pool(args.processes) as pool:
        rows = pool.map(evaluate_synthetic, jobs, chunksize=2)
    WORK.mkdir(parents=True, exist_ok=True)
    tag = f"-tb{args.tb}" if args.tb else ""
    (WORK / f"synthetic-per-set-{args.sets}{tag}.json").write_text(json.dumps(rows) + "\n")
    agg = {"sets_per_condition": args.sets, "training_bootstrap_draws": args.tb, "s_emp": s_emp,
           "wall_seconds": time.time() - t0, "conditions": aggregate_synthetic(rows)}
    (WORK / f"part-synthetic{tag}.json").write_text(json.dumps(agg, indent=1) + "\n")
    print("done", tag, time.time() - t0)


# ---- empirical IPIP-4 (exploratory, opened) -------------------------------------------------------------

R7_BUNDLE_CANDIDATES = (REPO / "work" / "r7" / "superseded-v1.1" / "r7-ipip4.npy",   # R7 v1.1 forecasts used here
                        REPO / "work" / "r7" / "r7-ipip4.npy")                       # location before 22:25 2026-12-04
VM1_BUNDLE = REPO / "work" / "vm1" / "vm1-ipip4.npy"


def r7_bundle_path():
    return next(p for p in R7_BUNDLE_CANDIDATES if p.exists())


def load_bundles():
    """R7 v1.1 (protocol v1.1 run of 2026-12-04 20:32) and V-M1 test forecasts on IPIP-4."""
    r7b = np.load(r7_bundle_path(), allow_pickle=True).item()["CSN"]
    vm1 = np.load(VM1_BUNDLE, allow_pickle=True).item()
    return r7b, vm1


def cmd_ipip4_s1(args):
    train, test, _, histories, *_ = load_ipip(sc.ARCHIVE, offset=sc.IPIP4_OFFSET)
    r7b, vm1 = load_bundles()
    y = test[:, TARGET].astype(float)
    y_tr = train[:, TARGET].astype(float)
    rng = np.random.default_rng(1974)
    p4r, p4p, checks, test_perms = [], [], {}, []
    for s, (cols, groups) in enumerate(histories):
        known = test[:, cols]
        perms = [shuffle_within_key(known, groups, rng) for _ in range(SHUFFLES)]
        test_perms.append(perms)
        m = RidgeFit(train[:, cols], y_tr)
        p4r.append(m(known))
        p4p.append(np.mean([m(q) for q in perms], 0))
        checks[f"P4_real_vs_R7_maxabs_h{s}"] = float(np.abs(p4r[-1] - r7b["real"][s]["P4_item_ridge"]).max())
        checks[f"P4_perm_vs_R7_maxabs_h{s}"] = float(np.abs(p4p[-1] - r7b["perm_mean"][s]["P4_item_ridge"]).max())
        checks[f"P4_real_vs_audit_predict_maxabs_h{s}"] = float(np.abs(p4r[-1] - predict(train[:, cols], known, y_tr)).max())
        checks[f"P4_real_vs_VM1_bundle_maxabs_h{s}"] = float(np.abs(p4r[-1] - vm1["real"][s]["P4_item_ridge"]).max())
    cals = {"K5": calibration(train, histories, TARGET, 5), "K20": calibration(train, histories, TARGET, 20),
            "LOO": calibration_loo(train, histories, TARGET)}
    cal5 = cals["K5"]
    # LOO closed form equals explicit refits (scaler fixed on all training) for 3 people
    cols0 = histories[0][0]
    sc0 = StandardScaler().fit(train[:, cols0].astype(float))
    for i in range(3):
        keep = np.arange(TRAIN) != i
        mdl = Ridge(alpha=30).fit(sc0.transform(train[keep][:, cols0].astype(float)), y_tr[keep])
        checks[f"LOO_closed_form_vs_refit_person{i}"] = float(np.abs(
            mdl.predict(sc0.transform(train[i:i + 1, cols0].astype(float)))[0] - cals["LOO"][0]["loo_real"][i]).max())
    draws = np.random.default_rng(42).integers(TEST, size=(10000, TEST))
    w = counts(draws, TEST)
    # boot_corr reproduces adapter_identity_r4.correlations exactly (same draws)
    d0 = np.hstack([r - p for r, p in zip(p4r, p4p)])
    e0 = np.hstack([y - r for r in p4r])
    ref = correlations(d0, e0, draws[:500])
    mine = boot_corr(d0, e0, w[:500])
    checks["S1_point_vs_r4_correlations"] = abs(ref["mean"] - mine[0])
    checks["S1_ci_vs_r4_correlations_maxabs"] = float(np.max(np.abs(np.array(ref["ci95"]) - np.quantile(mine[1], [.025, .975]))))
    xs = {"P4_item_ridge": r7b, "P3_factor_model": r7b, "P5_knn": r7b, "P6_softimpute": r7b, "P7_hgb": r7b,
          "H9b_abdurahman": r7b, "VM1": vm1, "PS_plus_P4": vm1, "E1_mfa": vm1}
    ctrl = path_controls([train[:, c] for c, _ in histories], y_tr, [test[:, c] for c, _ in histories], test_perms)
    # extra null X (review v3.4): ridge with other shrinkage on the SAME training people; P4-CV (alpha 300, on the path)
    extra = {}
    for a in (1.0, 10.0, 100.0, 300.0, 1000.0):
        dd = []
        for (cols, _), perms in zip(histories, test_perms):
            m = RidgePath(train[:, cols], y_tr, (a,))
            dd.append(m(test[:, cols], a) - np.mean([m(q, a) for q in perms], 0))
        extra[f"ridge_alpha{a:g}" + ("_P4CV" if a == 300.0 else "")] = dd
    out, dfix = {}, {}
    for name, b in xs.items():
        d = [b["real"][s][name] - b["perm_mean"][s][name] for s in range(len(histories))]
        out[name] = s1_family(y, p4r, p4p, d, cals, w, is_p4=(name == "P4_item_ridge"), path_ctrl=ctrl)
        dfix[name] = None if name == "P4_item_ridge" else d
    for name, d in extra.items():
        out[name] = s1_family(y, p4r, p4p, d, cals, w, path_ctrl=ctrl)
        dfix[name] = d
    sd_tb = training_bootstrap(train, test, histories, test_perms, dfix, TB_IPIP4)
    for name in out:
        for v in ("S1", "S1c_LOO", "S1p", "S1pp"):
            out[name][v + "_tb"] = combine(out[name].get(v), sd_tb[name].get(v))
    real_x = [nm for nm in xs if nm not in ("P4_item_ridge", "PS_plus_P4") and out[nm]["S1pp_tb"] is not None]
    ph = holm({nm: out[nm]["S1pp_tb"]["p_one_sided_gt0"] for nm in real_x})
    for nm in real_x:
        out[nm]["S1pp_tb"]["p_holm"] = ph[nm]
        out[nm]["S1pp_tb"]["three_outcome_v34"] = three_outcomes(out[nm]["S1pp_tb"], ph[nm])
    coef = {f"{kind}_h{s}": {"slope_b_mean": float(c["slope"][:, 1].mean()),
                             "full_b_mean": float(c["full"][:, 1].mean()), "full_c_mean": float(c["full"][:, 2].mean())}
            for kind in ("K5", "LOO") for s, c in enumerate(cals[kind])}
    WORK.mkdir(parents=True, exist_ok=True)
    res = {"status": "exploratory, opened IPIP-4 test (records 12800-14399); target C; 10 000 person draws, seed 42",
           "path_alphas": list(PATH_ALPHAS), "holm_family": "X with defined S1pp, excluding P4 and PS_plus_P4",
           "checks": checks, "calibration_coefficients": coef, "rivals": out,
           "not_available": "T1 (personal LoRA) IPIP-4 forecasts r2-ipip4-qwen3-0.6b.npy are not on this disk "
                            "(lost with the cloud container); S1c(T1) is not computed"}
    (WORK / "part-ipip4-s1.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({"checks": checks, **{k: {v: (None if s is None else (round(s["mean"], 4), [round(q, 4) for q in s["ci95"]]))
                                             for v, s in fam.items()} for k, fam in out.items()}}, indent=1))


# ---- negative control target: operating characteristics on IPIP-4 -----------------------------------------

def nc_components(real, perm_mean, truth, u, v, ytrue):
    """Per-pair vectors (pairs,) averaged over histories: base = s(real) - s(perm), gated = s(y~) - s(real),
    memorised = s(y_real) - s(real). All scores are the adjusted assignment score against `truth`."""
    s_t = experiment.scores(truth, truth, u, v)[1]
    s_y = experiment.scores(ytrue, truth, u, v)[1]
    base, gated, mem = [], [], []
    for r, p in zip(real, perm_mean):
        sr = experiment.scores(r, truth, u, v)[1]
        sp = experiment.scores(p, truth, u, v)[1]
        base.append(sr - sp)
        gated.append(s_t - sr)
        mem.append(s_y - sr)
    return np.mean(base, 0), np.mean(gated, 0), np.mean(mem, 0)


def nc_rivals(r7b, vm1):
    """Forecast sets for the negative-control checks: R7 v1.1 rivals, V-M1, and two X with call noise
    (review v3.4, item 9): P4 + N(0, 0.3^2) per call, and an R5-like no-cohort text forecast
    (H9a substitute on roberta embeddings, C~ ~ 0) + N(0, 0.5^2) per call. Noise is fixed (seed 7777 / 7778)
    across target permutations, as an LLM's forecasts are fixed while the target is permuted. k for the noisy
    X uses training forecasts with the same noise level."""
    cf = r7b["train_crossfit"]
    names = ["P3_factor_model", "P4_item_ridge", "P5_knn", "P6_softimpute", "P7_hgb", "H9b_abdurahman", "H9b_abdurahman_K5"]
    xs = {nm: ([r[nm] for r in r7b["real"]], [p[nm] for p in r7b["perm_mean"]], r7.rival_k(nm, cf)) for nm in names}
    xs["VM1"] = ([r["VM1"] for r in vm1["real"]], [p["VM1"] for p in vm1["perm_mean"]],
                 r7.scale_factor([c["P4_item_ridge"] for c in vm1["train_crossfit"]], [c["VM1"] for c in vm1["train_crossfit"]]))
    for label, base, sd, seed in (("P4_plus_call_noise0.3", "P4_item_ridge", 0.3, 7777),
                                  ("R5_like_text_noise0.5", "H9a_sub_roberta", 0.5, 7778)):
        rng = np.random.default_rng(seed)
        real, perm, trn = [], [], []
        for r, pm, c in zip(r7b["real"], r7b["perm_mean"], cf):
            real.append(r[base] + rng.standard_normal(r[base].shape) * sd)
            perm.append(pm[base] + rng.standard_normal((SHUFFLES,) + pm[base].shape).mean(0) * sd)
            trn.append(c[base] + rng.standard_normal(c[base].shape) * sd)
        xs[label] = (real, perm, r7.scale_factor([c["P4_item_ridge"] for c in cf], trn))
    return xs


def cbar_p4(test, histories, r7b):
    mp = MultiPair(test, histories, PAIR_SEEDS)
    return mp.values([r["P4_item_ridge"] for r in r7b["real"]], [p["P4_item_ridge"] for p in r7b["perm_mean"]],
                     test[:, TARGET].astype(float))[2]


def cmd_negctl(args):
    train, test, _, histories, *_ = load_ipip(sc.ARCHIVE, offset=sc.IPIP4_OFFSET)
    r7b, vm1 = load_bundles()
    truth = test[:, TARGET].astype(float)
    u, v, draws = pairs_and_draws(test, histories)
    assert np.array_equal(u, r7b["u"]) and np.array_equal(v, r7b["v"])
    assert np.array_equal(u, vm1["u"]) and np.array_equal(v, vm1["v"])
    w = counts(draws, len(u))
    xs = nc_rivals(r7b, vm1)
    # v3.4 (review item 6): one bound everywhere, +-0.25 C-bar(P4) (50 pairings); C(P4, 8149) kept as a check
    b0, g0, _ = nc_components(xs["P4_item_ridge"][0], xs["P4_item_ridge"][1], truth, u, v, truth)
    c_p4 = cbar_p4(test, histories, r7b)
    checks = {"C_P4_8149_real_target": float(b0.mean()), "C_P4_R7": 0.09023834224760026, "C_bar_P4_50_pairings": c_p4}
    seeds = [4040] + [4041 + j for j in range(M_BLOCK * BLOCKS)]
    est = {nm: {"base": [], "gated": [], "mem": []} for nm in xs}
    single = {nm: {crit: np.zeros((len(seeds), len(EPS_GRID)), bool) for crit in MARGINS} for nm in xs}
    single_mem = {nm: {crit: np.zeros(len(seeds), bool) for crit in MARGINS} for nm in xs}
    single_ungated = {nm: {crit: np.zeros((len(seeds), len(EPS_GRID)), bool) for crit in MARGINS} for nm in xs}
    t0 = time.time()
    for si, seed in enumerate(seeds):
        yt = truth[np.random.default_rng(seed).permutation(len(truth))]
        for nm, (real, perm, k) in xs.items():
            base, gated, mem = nc_components(real, perm, yt, u, v, truth)
            est[nm]["base"].append(k * base.mean())
            est[nm]["gated"].append(k * gated.mean())
            est[nm]["mem"].append(k * mem.mean())
            bb = k * (w @ np.column_stack([base, gated, mem]) / len(u))         # (10000, 3)
            for e_i, eps in enumerate(EPS_GRID):
                q = np.quantile(bb[:, 0] + eps * bb[:, 1], [.05, .95])
                qu = np.quantile((1 - eps) * bb[:, 0], [.05, .95])
                for crit, mg in MARGINS.items():
                    single[nm][crit][si, e_i] = (-mg * c_p4 < q[0]) and (q[1] < mg * c_p4)
                    single_ungated[nm][crit][si, e_i] = (-mg * c_p4 < qu[0]) and (qu[1] < mg * c_p4)
            qm = np.quantile(bb[:, 0] + 0.05 * bb[:, 2], [.05, .95])
            for crit, mg in MARGINS.items():
                single_mem[nm][crit][si] = (-mg * c_p4 < qm[0]) and (qm[1] < mg * c_p4)
        if si % 100 == 0:
            print(si, f"{time.time() - t0:.0f}s", flush=True)
    bound = 0.25 * c_p4
    res = {"C_P4": c_p4, "bound_definition": "0.25 x C-bar(P4), 50 pairings 8149..8198", "bound_0.25": bound,
           "eps_grid": list(EPS_GRID), "checks": checks,
           "seeds": {"v3_single": 4040, "blocks": [[4041 + M_BLOCK * r, 4040 + M_BLOCK * (r + 1)] for r in range(BLOCKS)]},
           "rivals": {}}
    allpass_single = {crit: np.ones((len(seeds) - 1, len(EPS_GRID)), bool) for crit in MARGINS}
    allpass_block = {"i_a": np.ones((BLOCKS, len(EPS_GRID)), bool), "i_b": np.ones((BLOCKS, len(EPS_GRID)), bool)}
    for nm in xs:
        base = np.array(est[nm]["base"])
        gated = np.array(est[nm]["gated"])
        mem = np.array(est[nm]["mem"])
        rb, rg = base[1:], gated[1:]                       # 1000 permutations 4041..5040
        info = {"k": xs[nm][2], "seed4040_C_tilde": float(base[0]),
                "null_mean": float(rb.mean()), "null_sd": float(rb.std(ddof=1)),
                "gated_leak_shift_per_unit_eps_mean": float(rg.mean()),
                "gated_leak_shift_per_unit_eps_sd": float(rg.std(ddof=1)),
                "eps_at_which_mean_shift_equals_bound": float(bound / rg.mean()) if rg.mean() > 0 else None,
                "memorised_real_target_shift_per_unit_eps_mean": float(mem[1:].mean()),
                "single": {}, "block": {}, "ungated_single": {}}
        for crit in MARGINS:
            info["single"][crit] = {f"{eps:g}": float(single[nm][crit][1:, e].mean()) for e, eps in enumerate(EPS_GRID)}
            info["ungated_single"][crit] = {f"{eps:g}": float(single_ungated[nm][crit][1:, e].mean()) for e, eps in enumerate(EPS_GRID)}
            info["single"][crit + "_memorised_real_eps0.05"] = float(single_mem[nm][crit][1:].mean())
            allpass_single[crit] &= single[nm][crit][1:]
        ia, ib, means, ses = np.zeros((BLOCKS, len(EPS_GRID)), bool), np.zeros((BLOCKS, len(EPS_GRID)), bool), [], []
        for r in range(BLOCKS):
            blk = slice(r * M_BLOCK, (r + 1) * M_BLOCK)
            for e, eps in enumerate(EPS_GRID):
                vals = rb[blk] + eps * rg[blk]
                mu, se = vals.mean(), vals.std(ddof=1) / np.sqrt(M_BLOCK)
                ia[r, e] = abs(mu) < bound
                ib[r, e] = (mu - 1.645 * se > -bound) and (mu + 1.645 * se < bound)
                if eps == 0:
                    means.append(mu)
                    ses.append(se)
        allpass_block["i_a"] &= ia
        allpass_block["i_b"] &= ib
        mu_all, se_m = rb.mean(), rb.std(ddof=1) / np.sqrt(M_BLOCK)
        approx = {}
        for e, eps in enumerate(EPS_GRID):
            shift = mu_all + eps * rg.mean()
            approx[f"{eps:g}"] = float(norm.cdf((bound - 1.645 * se_m - shift) / se_m) - norm.cdf((-bound + 1.645 * se_m - shift) / se_m))
        info["block"] = {"block0_seeds_4041_4140": {"mean": float(means[0]), "se": float(ses[0]),
                                                    "ci90": [float(means[0] - 1.645 * ses[0]), float(means[0] + 1.645 * ses[0])],
                                                    "pass_i_b": bool(ib[0, 0])},
                         "block_means_eps0": [float(x) for x in means],
                         "i_a_pass_rate_over_10_blocks": {f"{eps:g}": float(ia[:, e].mean()) for e, eps in enumerate(EPS_GRID)},
                         "i_b_pass_rate_over_10_blocks": {f"{eps:g}": float(ib[:, e].mean()) for e, eps in enumerate(EPS_GRID)},
                         "i_b_pass_prob_normal_approx": approx}
        res["rivals"][nm] = info
    res["all_rivals"] = {
        "single": {crit: {f"{eps:g}": float(allpass_single[crit][:, e].mean()) for e, eps in enumerate(EPS_GRID)} for crit in MARGINS},
        "block": {c: {f"{eps:g}": float(allpass_block[c][:, e].mean()) for e, eps in enumerate(EPS_GRID)} for c in allpass_block}}
    res["seconds"] = time.time() - t0
    WORK.mkdir(parents=True, exist_ok=True)
    (WORK / "part-negctl.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({"C_P4": c_p4, "all": res["all_rivals"],
                      "P4": {k: res["rivals"]["P4_item_ridge"][k] for k in ("null_sd", "gated_leak_shift_per_unit_eps_mean",
                                                                             "eps_at_which_mean_shift_equals_bound", "block")}}, indent=1))


# ---- optional extra control: training targets permuted before fitting (P4) --------------------------------

def cmd_trainperm(args):
    train, test, _, histories, *_ = load_ipip(sc.ARCHIVE, offset=sc.IPIP4_OFFSET)
    truth = test[:, TARGET].astype(float)
    y_tr = train[:, TARGET].astype(float)
    u, v, draws = pairs_and_draws(test, histories)
    rng = np.random.default_rng(1974)
    perms = []
    for cols, groups in histories:
        perms.append([shuffle_within_key(test[:, cols], groups, rng) for _ in range(SHUFFLES)])
    def contrast(fit_x_list, fit_y_list):
        vals = []
        for s, (cols, _) in enumerate(histories):
            m = RidgeFit(fit_x_list[s], fit_y_list)
            r = m(test[:, cols])
            p = np.mean([m(q) for q in perms[s]], 0)
            vals.append(experiment.scores(r, truth, u, v)[1] - experiment.scores(p, truth, u, v)[1])
        return float(np.mean(vals))
    c_p4 = contrast([train[:, c] for c, _ in histories], y_tr)
    leak_people = np.random.default_rng(6040).permutation(len(test))
    phis = (0.0, 0.02, 0.05, 0.1, 0.25, 1.0)
    out = {}
    for phi in phis:
        idx = leak_people[:int(round(phi * len(test)))]
        cs = []
        for m_ in range(M_BLOCK):
            yp = y_tr[np.random.default_rng(6041 + m_).permutation(len(train))]
            fx = [np.vstack([train[:, c], test[idx][:, c]]) for c, _ in histories]
            fy = np.vstack([yp, truth[idx]])
            cs.append(contrast(fx, fy))
        cs = np.array(cs)
        mu, se = cs.mean(), cs.std(ddof=1) / np.sqrt(len(cs))
        out[f"{phi:g}"] = {"leaked_test_people": int(len(idx)), "mean_C": float(mu), "sd_C": float(cs.std(ddof=1)),
                           "ci90_of_mean": [float(mu - 1.645 * se), float(mu + 1.645 * se)],
                           "mean_C_over_C_P4": float(mu / c_p4),
                           "pass_i_b_0.25": bool(mu - 1.645 * se > -0.25 * c_p4 and mu + 1.645 * se < 0.25 * c_p4),
                           "share_single_C_gt_0.25_C_P4": float((cs > 0.25 * c_p4).mean())}
    res = {"C_P4_real": c_p4, "M": M_BLOCK, "train_target_seeds": [6041, 6040 + M_BLOCK], "leak_choice_seed": 6040,
           "statistic": "raw C (k fixed at 1: with permuted training targets SD(X) ~ 0, so k = SD(P4)/SD(X) is not "
                        "defined meaningfully)", "phi": out}
    WORK.mkdir(parents=True, exist_ok=True)
    (WORK / "part-trainperm.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))


# ---- addendum (coordinator, after the E2 / V-M1 methods review) ------------------------------------------

ALPHA_GRID = (1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0)
PAIR_SEEDS = tuple(range(8149, 8199))          # M = 50 pairings; 8149 = the registered one
NULL_PERMS_PAIRS = 1000                        # target permutations 4041..5040 (as negctl)


def ridge_alpha(fit, y, x, alpha):
    sc_ = StandardScaler().fit(fit)
    return Ridge(alpha=alpha).fit(sc_.transform(fit), y).predict(sc_.transform(x))


def cmd_p4cv(args):
    """P4-CV: alpha by 5-fold CV on the IPIP-4 training people (grid ALPHA_GRID), per history; test MSE (exploratory)."""
    train, test, _, histories, *_ = load_ipip(sc.ARCHIVE, offset=sc.IPIP4_OFFSET)
    y_tr, y = train[:, TARGET].astype(float), test[:, TARGET].astype(float)
    folds = list(KFold(5, shuffle=True, random_state=0).split(np.arange(TRAIN)))
    curve, chosen, test_pred, p4_pred, slopes = {}, [], [], [], {}
    for s, (cols, _) in enumerate(histories):
        cv = {}
        oof = {a: np.zeros_like(y_tr) for a in ALPHA_GRID}
        for a in ALPHA_GRID:
            for tr, va in folds:
                oof[a][va] = ridge_alpha(train[tr][:, cols], y_tr[tr], train[va][:, cols], a)
            cv[a] = float(np.square(oof[a] - y_tr).mean())
        best = min(cv, key=cv.get)
        chosen.append(best)
        curve[f"h{s}"] = {f"{a:g}": v for a, v in cv.items()}
        slopes[f"h{s}"] = {f"{a:g}": float(np.mean([ols(y_tr[:, j], oof[a][:, j])[1] for j in range(y.shape[1])]))
                           for a in ALPHA_GRID}
        test_pred.append(ridge_alpha(train[:, cols], y_tr, test[:, cols], best))
        p4_pred.append(ridge_alpha(train[:, cols], y_tr, test[:, cols], 30.0))
    mse = lambda preds: np.mean([np.square(q - y).mean(axis=1) for q in preds], axis=0)
    diff = mse(test_pred) - mse(p4_pred)
    pdraws = np.random.default_rng(42).integers(TEST, size=(10000, TEST))
    w = counts(pdraws, TEST)
    boot = w @ diff / TEST
    # joint alpha (one alpha for both histories) for reference
    joint = {f"{a:g}": float(np.mean([curve[f"h{s}"][f"{a:g}"] for s in range(len(histories))])) for a in ALPHA_GRID}
    res = {"status": "exploratory, opened IPIP-4; alpha chosen on training people only",
           "alpha_grid": list(ALPHA_GRID), "cv": "KFold(5, shuffle, random_state=0), MSE over 10 items",
           "cv_mse_curve": curve, "cv_mse_joint_mean_over_histories": joint, "alpha_chosen_per_history": chosen,
           "oof_calibration_slope_mean": slopes,
           "test_mse_P4_alpha30": float(mse(p4_pred).mean()), "test_mse_P4CV": float(mse(test_pred).mean()),
           "delta_P4CV_minus_P4": {"mean": float(diff.mean()), "ci95": np.quantile(boot, [.025, .975]).tolist()}}
    WORK.mkdir(parents=True, exist_ok=True)
    (WORK / "part-p4cv.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))


def pairs_for_seed(test, histories, seed):
    """Exactly pairs_and_draws' matching with another split seed (8149 reproduces the registered pairs)."""
    from adapter_identity_audit import histogram
    from scipy.optimize import linear_sum_assignment
    from scipy.spatial.distance import cdist
    style = np.hstack([histogram(test[:, c]) for c, _ in histories])
    left, right = np.array_split(np.random.default_rng(seed).permutation(len(test)), 2)
    i, j = linear_sum_assignment(cdist(style[left], style[right], metric="cityblock"))
    return left[i], right[j], style


def match(style, idx, rng):
    from scipy.optimize import linear_sum_assignment
    from scipy.spatial.distance import cdist
    perm = rng.permutation(len(idx))
    left, right = np.array_split(idx[perm], 2)
    dist = cdist(style[left], style[right], metric="cityblock")
    dist[np.equal.outer(left, right)] = 1e6      # a bootstrap duplicate must not be paired with its own copy
    i, j = linear_sum_assignment(dist)
    return left[i], right[j]


# SE of C-bar by variance decomposition: Var(C-bar) ~ SE^2(single-pairing pair bootstrap) - (1 - 1/M) Var_over_pairings(C_m)
# (the pair bootstrap of one pairing measures sampling + pairing noise; averaging over M pairings removes the latter).


class MultiPair:
    """C-bar: the pairing contrast averaged over M pairings, with the person-level influence representation
    psi_i = 2 phi_i - C-bar, phi_i = mean over pairings of the value of the pair containing i
    (Hajek projection of the pair statistic; mean(psi) = C-bar; bootstrap over people of mean(psi))."""

    def __init__(self, test, histories, seeds):
        self.pairs = [pairs_for_seed(test, histories, sd)[:2] for sd in seeds]
        self.n = len(test)

    def values(self, real, perm, truth):
        """real/perm: lists over histories of (n, items). Returns per-split C and person phi."""
        cs, phi = [], np.zeros(self.n)
        for u, v in self.pairs:
            val = np.mean([experiment.scores(r, truth, u, v)[1] - experiment.scores(q, truth, u, v)[1]
                           for r, q in zip(real, perm)], axis=0)
            cs.append(val.mean())
            phi[u] += val
            phi[v] += val
        phi /= len(self.pairs)
        cbar = float(np.mean(cs))
        return np.array(cs), 2 * phi - cbar, cbar


def cmd_pairs(args):
    train, test, _, histories, *_ = load_ipip(sc.ARCHIVE, offset=sc.IPIP4_OFFSET)
    r7b, vm1 = load_bundles()
    truth = test[:, TARGET].astype(float)
    u0, v0, draws = pairs_and_draws(test, histories)
    u1, v1, style = pairs_for_seed(test, histories, 8149)
    assert np.array_equal(u0, u1) and np.array_equal(v0, v1)
    mp = MultiPair(test, histories, PAIR_SEEDS)
    wpair = counts(draws, len(u0)).astype(np.float32)
    wpers = counts(np.random.default_rng(42).integers(TEST, size=(10000, TEST)), TEST).astype(np.float32)
    cf = r7b["train_crossfit"]
    names = ["P3_factor_model", "P4_item_ridge", "P5_knn", "P6_softimpute", "P7_hgb", "H9b_abdurahman", "H9b_abdurahman_K5"]
    xs = {nm: ([r[nm] for r in r7b["real"]], [p[nm] for p in r7b["perm_mean"]], r7.rival_k(nm, cf)) for nm in names}
    xs["VM1"] = ([r["VM1"] for r in vm1["real"]], [p["VM1"] for p in vm1["perm_mean"]],
                 r7.scale_factor([c["P4_item_ridge"] for c in vm1["train_crossfit"]], [c["VM1"] for c in vm1["train_crossfit"]]))
    q = lambda b, lev: np.quantile(b, [(1 - lev) / 2, 1 - (1 - lev) / 2]).tolist()
    # real target
    real_res = {}
    for nm, (rl, pm, k) in xs.items():
        cs, psi, cbar = mp.values(rl, pm, truth)
        single = cs[0]
        val1 = np.mean([experiment.scores(r, truth, u0, v0)[1] - experiment.scores(p, truth, u0, v0)[1] for r, p in zip(rl, pm)], axis=0)
        bs = wpair @ val1.astype(np.float32) / len(u0)
        bp = wpers @ psi.astype(np.float32) / TEST
        real_res[nm] = {"k": k, "C_single_8149": float(k * single), "C_single_ci95": [k * x for x in q(bs, .95)],
                        "C_single_boot_se": float(k * bs.std()), "C_bar_50": float(k * cbar),
                        "sd_over_50_pairings": float(k * cs.std(ddof=1)),
                        "C_bar_ci95_person_influence": [k * x for x in q(bp, .95)],
                        "C_bar_se_person_influence": float(k * bp.std()),
                        "C_bar_ci95_conservative_single_split_se": [float(k * (cbar - 1.96 * bs.std())), float(k * (cbar + 1.96 * bs.std()))],
                        "C_bar_se_decomposition": float(k * np.sqrt(max(bs.std() ** 2 - (1 - 1 / len(cs)) * cs.var(ddof=1), 0.0)))}
    c_p4bar = real_res["P4_item_ridge"]["C_bar_50"]
    c_p4 = real_res["P4_item_ridge"]["C_single_8149"]
    # validation of the influence SE: person bootstrap WITH re-matching (P4, M = 10 pairings, B = 200)
    rng = np.random.default_rng(9090)
    rl, pm, _ = xs["P4_item_ridge"]
    sub = MultiPair(test, histories, PAIR_SEEDS[:10])
    _, psi10, cbar10 = sub.values(rl, pm, truth)
    infl_se10 = float((wpers @ psi10.astype(np.float32) / TEST).std())
    rem = []
    t0 = time.time()
    for _ in range(200):
        idx = rng.integers(TEST, size=TEST)
        vals = []
        for _m in range(10):
            a, b = match(style, idx, rng)
            vals.append(np.mean([experiment.scores(r, truth, a, b)[1] - experiment.scores(p, truth, a, b)[1]
                                 for r, p in zip(rl, pm)], axis=0).mean())
        rem.append(np.mean(vals))
    rematch = {"M": 10, "B": 200, "seed": 9090, "C_bar_10": cbar10, "se_rematching_bootstrap": float(np.std(rem, ddof=1)),
               "se_influence_bootstrap": infl_se10, "seconds": time.time() - t0}
    # null target permutations: coverage and negative-control operating characteristics
    seeds = [4041 + j for j in range(NULL_PERMS_PAIRS)]
    bound = 0.25 * c_p4bar
    acc = {nm: {"single": [], "single_cover90": [], "cbar": [], "cbar_cover90_infl": [], "cbar_cover90_cons": [],
                "cbar_se_infl": [], "cbar_se_decomp": [], "cbar_cover90_decomp": [], "gated": [], "pass_cbar_single": {f"{e:g}": [] for e in EPS_GRID},
                "pass_single_v3": []} for nm in xs}
    t0 = time.time()
    for si, seed in enumerate(seeds):
        yt = truth[np.random.default_rng(seed).permutation(TEST)]
        s_t = None
        for nm, (rl, pm, k) in xs.items():
            cs, psi, cbar = mp.values(rl, pm, yt)
            # gated leak component, averaged over pairings, person representation
            gphi = np.zeros(TEST)
            gcs = []
            for u, v in mp.pairs:
                st = experiment.scores(yt, yt, u, v)[1]
                g = np.mean([st - experiment.scores(r, yt, u, v)[1] for r in rl], axis=0)
                gcs.append(g.mean())
                gphi[u] += g
                gphi[v] += g
            gphi /= len(mp.pairs)
            gbar = float(np.mean(gcs))
            gpsi = 2 * gphi - gbar
            val1 = np.mean([experiment.scores(r, yt, u0, v0)[1] - experiment.scores(p, yt, u0, v0)[1] for r, p in zip(rl, pm)], axis=0)
            bs = k * (wpair @ val1.astype(np.float32) / len(u0))
            bp = k * (wpers @ np.column_stack([psi, gpsi]).astype(np.float32) / TEST)
            a = acc[nm]
            ci1 = q(bs, .90)
            a["single"].append(k * cs[0])
            a["single_cover90"].append(ci1[0] < 0 < ci1[1])
            a["pass_single_v3"].append(-0.25 * c_p4 < ci1[0] and ci1[1] < 0.25 * c_p4)
            a["cbar"].append(k * cbar)
            cib = q(bp[:, 0], .90)
            a["cbar_cover90_infl"].append(cib[0] < 0 < cib[1])
            sd1 = float(bs.std())
            a["cbar_cover90_cons"].append(k * cbar - 1.645 * sd1 < 0 < k * cbar + 1.645 * sd1)
            a["cbar_se_infl"].append(float(bp[:, 0].std()))
            se_dec = float(np.sqrt(max(sd1 ** 2 - (1 - 1 / len(cs)) * (k * cs.std(ddof=1)) ** 2, 0.0)))
            a["cbar_se_decomp"].append(se_dec)
            a["cbar_cover90_decomp"].append(abs(k * cbar) < 1.645 * se_dec)
            a["gated"].append(k * gbar)
            for e in EPS_GRID:
                ce = q(bp[:, 0] + e * bp[:, 1], .90)
                a["pass_cbar_single"][f"{e:g}"].append(-bound < ce[0] and ce[1] < bound)
        if si % 100 == 0:
            print("pairs null", si, f"{time.time() - t0:.0f}s", flush=True)
    null = {}
    allpass = {f"{e:g}": np.ones(len(seeds), bool) for e in EPS_GRID}
    allpass_v3 = np.ones(len(seeds), bool)
    for nm, a in acc.items():
        cb = np.array(a["cbar"])
        null[nm] = {"single_sd_over_perms": float(np.std(a["single"], ddof=1)),
                    "single_cover90_of_zero": float(np.mean(a["single_cover90"])),
                    "single_v3_pass": float(np.mean(a["pass_single_v3"])),
                    "cbar_mean": float(cb.mean()), "cbar_sd_over_perms": float(cb.std(ddof=1)),
                    "cbar_mean_se_influence": float(np.mean(a["cbar_se_infl"])),
                    "cbar_cover90_of_zero_influence": float(np.mean(a["cbar_cover90_infl"])),
                    "cbar_cover90_of_zero_conservative": float(np.mean(a["cbar_cover90_cons"])),
                    "cbar_mean_se_decomposition": float(np.mean(a["cbar_se_decomp"])),
                    "cbar_cover90_of_zero_decomposition": float(np.mean(a["cbar_cover90_decomp"])),
                    "gated_shift_per_unit_eps": float(np.mean(a["gated"])),
                    "cbar_single_perm_pass_0.25Cbar": {e: float(np.mean(v)) for e, v in a["pass_cbar_single"].items()}}
        for e in allpass:
            allpass[e] &= np.array(a["pass_cbar_single"][e])
        allpass_v3 &= np.array(a["pass_single_v3"])
        # (i-b) with C-bar: first block of 100
        blk = cb[:M_BLOCK]
        null[nm]["cbar_block0_mean_ci90"] = [float(blk.mean() - 1.645 * blk.std(ddof=1) / np.sqrt(M_BLOCK)),
                                              float(blk.mean() + 1.645 * blk.std(ddof=1) / np.sqrt(M_BLOCK))]
    res = {"status": "exploratory, opened IPIP-4; target C", "pair_seeds": [PAIR_SEEDS[0], PAIR_SEEDS[-1]],
           "C_P4_single": c_p4, "C_P4_bar": c_p4bar, "bound_0.25_C_P4_bar": bound,
           "real_target": real_res, "influence_se_validation": rematch,
           "null_permutations": {"seeds": [seeds[0], seeds[-1]], "rivals": null,
                                 "all_rivals_cbar_single_perm_pass": {e: float(v.mean()) for e, v in allpass.items()},
                                 "all_rivals_v3_single_pass": float(allpass_v3.mean())},
           "seconds": time.time() - t0}
    WORK.mkdir(parents=True, exist_ok=True)
    (WORK / "part-pairs.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: res[k] for k in ("C_P4_single", "C_P4_bar", "influence_se_validation")}, indent=1))


def cmd_trainperm2(args):
    """Leakage control: TRAINING targets permuted before fitting (P4, P3, P5), real test target.
    Reports C~ (k of the unpermuted rival, from R7) and MSE - MSE(P1); leak = phi x 1 600 test people added to the fit."""
    train, test, _, histories, *_ = load_ipip(sc.ARCHIVE, offset=sc.IPIP4_OFFSET)
    r7b, _ = load_bundles()
    truth = test[:, TARGET].astype(float)
    y_tr = train[:, TARGET].astype(float)
    u, v, _ = pairs_and_draws(test, histories)
    rng = np.random.default_rng(1974)
    perms = [[shuffle_within_key(test[:, c], g, rng) for _ in range(SHUFFLES)] for c, g in histories]
    ks = {nm: r7.rival_k(nm, r7b["train_crossfit"]) for nm in ("P3_factor_model", "P4_item_ridge", "P5_knn")}
    p1 = np.square(y_tr.mean(0) - truth).mean()
    def rivals(fit_full, fit_y, cols):
        x = fit_full[:, cols]
        m = RidgeFit(x, fit_y)
        full = np.array(fit_full, dtype=float).copy()
        full[:, TARGET] = fit_y
        fa = fa_rival(full, cols, TARGET)
        scl = StandardScaler().fit(x)
        nn = r7.NearestNeighbors(n_neighbors=100).fit(scl.transform(x))
        knn = lambda z: fit_y[nn.kneighbors(scl.transform(z), return_distance=False)].mean(1)
        return {"P4_item_ridge": m, "P3_factor_model": fa, "P5_knn": knn}
    leak_people = np.random.default_rng(6040).permutation(TEST)
    out = {}
    for phi in (0.0, 0.05, 0.25, 1.0):
        idx = leak_people[:int(round(phi * TEST))]
        rec = {nm: {"C_tilde": [], "mse_minus_P1": []} for nm in ks}
        for m_ in range(args.M):
            yp = y_tr[np.random.default_rng(6041 + m_).permutation(TRAIN)]
            fit_full = np.vstack([train, test[idx]])
            fit_y = np.vstack([yp, truth[idx]])
            vals = {nm: [] for nm in ks}
            mses = {nm: [] for nm in ks}
            for s, (cols, _) in enumerate(histories):
                rv = rivals(fit_full, fit_y, cols)
                for nm, f in rv.items():
                    r = f(test[:, cols])
                    pmean = np.mean([f(qq) for qq in perms[s]], 0)
                    vals[nm].append(experiment.scores(r, truth, u, v)[1] - experiment.scores(pmean, truth, u, v)[1])
                    mses[nm].append(np.square(r - truth).mean())
            for nm in ks:
                rec[nm]["C_tilde"].append(float(ks[nm] * np.mean(vals[nm])))
                rec[nm]["mse_minus_P1"].append(float(np.mean(mses[nm]) - p1))
        o = {}
        for nm, r in rec.items():
            c = np.array(r["C_tilde"]); d = np.array(r["mse_minus_P1"])
            se = c.std(ddof=1) / np.sqrt(len(c))
            o[nm] = {"k": ks[nm], "mean_C_tilde": float(c.mean()), "ci90_mean": [float(c.mean() - 1.645 * se), float(c.mean() + 1.645 * se)],
                     "sd_C_tilde": float(c.std(ddof=1)), "mean_mse_minus_P1": float(d.mean()),
                     "share_mse_below_P1": float((d < 0).mean())}
        out[f"{phi:g}"] = {"leaked_test_people": int(len(idx)), "rivals": o}
        print("phi", phi, json.dumps({nm: (round(o[nm]["mean_C_tilde"], 4), round(o[nm]["mean_mse_minus_P1"], 4)) for nm in o}), flush=True)
    res = {"M": args.M, "train_target_seeds": [6041, 6040 + args.M], "leak_choice_seed": 6040,
           "C_P4_real": 0.09023834224760026, "MSE_P1": float(p1), "phi": out,
           "note": "P5 k = 100 (R7 choice for both C histories); P3 = FA(5) on 50 items with permuted targets"}
    (WORK / "part-trainperm2.json").write_text(json.dumps(res, indent=1) + "\n")


def cmd_coverage(args):
    """Coverage criterion of the negative control: per block of 100 target permutations (seeds 4041 + 100 r ...),
    share of 90 % pair-bootstrap CIs of C~ (pairing 8149) that contain 0; pass if >= threshold for every X.
    Power: the same with a defective (too narrow) CI, half-width x f."""
    train, test, _, histories, *_ = load_ipip(sc.ARCHIVE, offset=sc.IPIP4_OFFSET)
    r7b, vm1 = load_bundles()
    truth = test[:, TARGET].astype(float)
    u, v, draws = pairs_and_draws(test, histories)
    w = counts(draws, len(u))
    xs = nc_rivals(r7b, vm1)
    shrink = (1.0, 0.9, 0.8, 0.7, 0.5)
    cover = {nm: np.zeros((M_BLOCK * BLOCKS, len(shrink)), bool) for nm in xs}
    for j in range(M_BLOCK * BLOCKS):
        yt = truth[np.random.default_rng(4041 + j).permutation(TEST)]
        for nm, (rl, pm, k) in xs.items():
            base, _, _ = nc_components(rl, pm, yt, u, v, truth)
            b = k * (w @ base / len(u))
            mid = k * base.mean()
            lo, hi = np.quantile(b, [.05, .95])
            for fi, f in enumerate(shrink):
                cover[nm][j, fi] = (mid - f * (mid - lo) < 0) and (0 < mid + f * (hi - mid))
    res = {"seeds": [4041, 4040 + M_BLOCK * BLOCKS], "block": M_BLOCK, "blocks": BLOCKS, "halfwidth_factor": list(shrink),
           "rivals": {}, "all_rivals_pass_rate": {}}
    for thr in (78, 80, 82, 84):
        allp = np.ones((BLOCKS, len(shrink)), bool)
        for nm in xs:
            cnt = cover[nm].reshape(BLOCKS, M_BLOCK, len(shrink)).sum(1)
            res["rivals"].setdefault(nm, {"coverage": {f"{f:g}": float(cover[nm][:, fi].mean()) for fi, f in enumerate(shrink)},
                                          "block_counts_f1": cnt[:, 0].tolist()})
            res["rivals"][nm][f"pass_rate_ge{thr}"] = {f"{f:g}": float((cnt[:, fi] >= thr).mean()) for fi, f in enumerate(shrink)}
            allp &= cnt >= thr
        res["all_rivals_pass_rate"][f"ge{thr}"] = {f"{f:g}": float(allp[:, fi].mean()) for fi, f in enumerate(shrink)}
    (WORK / "part-coverage.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res["all_rivals_pass_rate"]), json.dumps({nm: r["coverage"] for nm, r in res["rivals"].items()}))


def cmd_pairs2(args):
    """Review v3.4 item 2: C-bar SE by variance decomposition with SE^2_pairs averaged over ALL 50 pairings
    (secondary) vs the person-influence SE (primary); real target and 100 null permutations (4041..4140)."""
    train, test, _, histories, *_ = load_ipip(sc.ARCHIVE, offset=sc.IPIP4_OFFSET)
    r7b, vm1 = load_bundles()
    truth = test[:, TARGET].astype(float)
    mp = MultiPair(test, histories, PAIR_SEEDS)
    draws = np.random.default_rng(42).integers(len(mp.pairs[0][0]), size=(10000, len(mp.pairs[0][0])))
    wpair = counts(draws, len(mp.pairs[0][0])).astype(np.float32)
    wpers = counts(np.random.default_rng(42).integers(TEST, size=(10000, TEST)), TEST).astype(np.float32)
    xs = nc_rivals(r7b, vm1)

    def stats(rl, pm, k, yt):
        vals, phi = [], np.zeros(TEST)
        for u, v in mp.pairs:
            val = np.mean([experiment.scores(r, yt, u, v)[1] - experiment.scores(q, yt, u, v)[1] for r, q in zip(rl, pm)], axis=0)
            vals.append(val)
            phi[u] += val
            phi[v] += val
        phi /= len(mp.pairs)
        cs = np.array([v_.mean() for v_ in vals])
        cbar = float(cs.mean())
        psi = 2 * phi - cbar
        se_pairs = (wpair @ np.column_stack(vals).astype(np.float32) / len(vals[0])).std(axis=0)   # per pairing
        se_dec = float(np.sqrt(max(np.mean(se_pairs ** 2) - (1 - 1 / len(cs)) * cs.var(ddof=1), 0.0)))
        se_inf = float((wpers @ psi.astype(np.float32) / TEST).std())
        return k * cbar, k * se_dec, k * se_inf, k * float(cs.std(ddof=1)), k * float(np.sqrt(np.mean(se_pairs ** 2)))

    real = {}
    for nm, (rl, pm, k) in xs.items():
        cb, sd_, si, ssplit, sp = stats(rl, pm, k, truth)
        real[nm] = {"C_tilde_bar": cb, "se_influence_primary": si, "se_decomposition_avg50": sd_,
                    "sd_over_pairings": ssplit, "rms_pair_bootstrap_se_over_50": sp,
                    "ci95_influence": [cb - 1.96 * si, cb + 1.96 * si]}
    null = {nm: {"cbar": [], "inf": [], "dec": []} for nm in xs}
    t0 = time.time()
    for j in range(M_BLOCK):
        yt = truth[np.random.default_rng(4041 + j).permutation(TEST)]
        for nm, (rl, pm, k) in xs.items():
            cb, sd_, si, _, _ = stats(rl, pm, k, yt)
            null[nm]["cbar"].append(cb)
            null[nm]["inf"].append(si)
            null[nm]["dec"].append(sd_)
        if j % 20 == 0:
            print("pairs2", j, f"{time.time() - t0:.0f}s", flush=True)
    nres = {}
    for nm, a in null.items():
        cb, si, sd_ = (np.array(a[x]) for x in ("cbar", "inf", "dec"))
        nres[nm] = {"sd_cbar_over_perms": float(cb.std(ddof=1)), "mean_cbar": float(cb.mean()),
                    "mean_se_influence": float(si.mean()), "mean_se_decomposition_avg50": float(sd_.mean()),
                    "cover90_influence": float(np.mean(np.abs(cb) < 1.645 * si)),
                    "cover90_decomposition_avg50": float(np.mean(np.abs(cb) < 1.645 * sd_))}
    res = {"pair_seeds": [PAIR_SEEDS[0], PAIR_SEEDS[-1]], "null_perms": [4041, 4040 + M_BLOCK],
           "primary_ci": "person influence psi_i = 2 phi_i - C-bar, bootstrap over people (10 000, seed 42)",
           "secondary_ci": "variance decomposition, SE^2_pairs averaged over all 50 pairings",
           "real_target": real, "null": nres, "seconds": time.time() - t0}
    (WORK / "part-pairs2.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({nm: {k: round(v, 4) for k, v in r.items() if isinstance(v, float)} for nm, r in real.items()}, indent=0))
    print(json.dumps(nres, indent=0))


def three_outcome_shares(per_set_path):
    """Shares behind plan v3.4 r2 section 2.4: per condition, X and variant (full-CI variants), the share with
    one-sided p = 1 - Phi(mean / SE_total) < 0.05 ('refuted' for one X), R4 'subset', lower > 0, CI excluding 0."""
    rows = json.loads(Path(per_set_path).read_text())
    out = {}
    for cond in sorted({r["condition"] for r in rows}):
        rs = [r for r in rows if r["condition"] == cond]
        out[cond] = {}
        for x in [k for k in rs[0] if isinstance(rs[0][k], dict) and "S1" in rs[0][k]]:
            out[cond][x] = {}
            for v in ("S1_tb", "S1c_LOO_tb", "S1p_tb", "S1pp_tb"):
                q = [r[x].get(v) for r in rs if r[x].get(v)]
                if not q:
                    out[cond][x][v] = None
                    continue
                m = np.array([e["mean"] for e in q]); lo = np.array([e["lo"] for e in q]); hi = np.array([e["hi"] for e in q])
                pv = 1 - norm.cdf(m / ((hi - lo) / 3.92))
                out[cond][x][v] = {"n": len(q), "mean": float(m.mean()), "share_p_lt_0.05": float((pv < 0.05).mean()),
                                   "share_subset": float(((hi < THRESHOLD) & (lo <= 0)).mean()),
                                   "share_lower_gt0": float((lo > 0).mean()), "share_ci_excludes_0": float(((lo > 0) | (hi < 0)).mean())}
    return out


def cmd_assemble(args):
    parts = {p: json.loads((WORK / f"part-{p}.json").read_text())
             for p in ("synthetic", f"synthetic-tb{TB_SYNTH}", "ipip4-s1", "negctl", "coverage", "trainperm", "trainperm2",
                       "p4cv", "pairs", "pairs2")}
    result = {
        "task": "plan amendment v3.4 draft: calibrated S1 (H3) and negative-control criterion (R7), operating characteristics",
        "status": "synthetic (E1 generator) + exploratory on opened IPIP-4 (records 10800-14399); IPIP-5 not read",
        "ipip5_seen": False,
        "assumptions": [line.strip() for line in __doc__.split("ASSUMPTIONS")[1].split("\n") if line.strip()][1:],
        "code": "calibration_v34.py",
        "inputs_sha256": {"r7_v1.1_ipip4_forecasts": __import__("hashlib").sha256(r7_bundle_path().read_bytes()).hexdigest(),
                          "vm1_ipip4_forecasts": __import__("hashlib").sha256(VM1_BUNDLE.read_bytes()).hexdigest(),
                          "note": "R7 v1.1 bundle (moved to work/r7/superseded-v1.1/ by the R7 v1.2 session after these runs)"},
        "defect1_S1_synthetic": parts["synthetic"],
        "defect1_S1_synthetic_with_training_bootstrap": parts[f"synthetic-tb{TB_SYNTH}"],
        "defect1_S1_synthetic_three_outcome_shares": three_outcome_shares(WORK / f"synthetic-per-set-200-tb{TB_SYNTH}.json"),
        "defect1_S1_ipip4_exploratory": parts["ipip4-s1"],
        "defect2_negative_control_ipip4": parts["negctl"],
        "defect2_negative_control_coverage_criterion_ipip4": parts["coverage"],
        "defect2_optional_training_target_permutation_P4": parts["trainperm"],
        "addendum_training_target_permutation_P3_P4_P5": parts["trainperm2"],
        "addendum_P4CV_alpha_by_cv_ipip4": parts["p4cv"],
        "addendum_C_bar_50_pairings_ipip4": parts["pairs"],
        "review_C_bar_primary_influence_vs_decomposition_avg50": parts["pairs2"],
    }
    (HERE / "calibration-v34.json").write_text(json.dumps(result, indent=1, allow_nan=False) + "\n")
    print("written", HERE / "calibration-v34.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    s = sub.add_parser("synthetic"); s.add_argument("--sets", type=int, default=100); s.add_argument("--processes", type=int, default=3)
    s.add_argument("--tb", type=int, default=0, help="training-bootstrap draws per set (0 = off)")
    s.add_argument("--conditions", default="", help="comma-separated subset of CONDITIONS")
    sub.add_parser("ipip4-s1")
    sub.add_parser("negctl")
    sub.add_parser("trainperm")
    sub.add_parser("p4cv")
    sub.add_parser("pairs")
    sub.add_parser("coverage")
    sub.add_parser("pairs2")
    t2 = sub.add_parser("trainperm2"); t2.add_argument("--M", type=int, default=100)
    sub.add_parser("assemble")
    a = parser.parse_args()
    {"synthetic": cmd_synthetic, "ipip4-s1": cmd_ipip4_s1, "negctl": cmd_negctl, "trainperm": cmd_trainperm,
     "p4cv": cmd_p4cv, "pairs": cmd_pairs, "coverage": cmd_coverage, "pairs2": cmd_pairs2, "trainperm2": cmd_trainperm2,
     "assemble": cmd_assemble}[a.command](a)
