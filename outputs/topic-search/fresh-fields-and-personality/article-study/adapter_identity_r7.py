"""R7: ladder of rivals, MSE decomposition, normalized pairing contrast and a negative control target.

Protocol: adapter-identity-r7-protocol.md v1.1 (task 2' of text-vs-cohort-plan-v3.md; E2 of the experiments spec).

Assumptions (stated; checked in code where possible):
  A1. People are independent units; MSE/L/D bootstrap resamples people (10 000 draws, seed 42).
  A2. Matched pairs (pairs_and_draws) are the unit for C; bootstrap resamples pairs (10 000, seed 42).
  A3. C is shift-invariant per item, so C on X~ = m_j + k (X - m_j) equals k * C (checked numerically).
  A4. Within-key shuffles leave domain scores and keyed histograms unchanged, so C(P1) = C(P2) = 0 exactly.
  A5. The negative control target (C answers permuted between test people, seed 4040) carries no
      person-specific signal, so C~ must be equivalent to 0 for every rival.
  A6. Training-person forecasts for k and m_j: 5-fold cross-fit for cohort rivals; direct for no-cohort rivals.
  No distributional assumption (normality etc.) is needed: all intervals are percentile bootstraps.

Seeds: 1974 (history shuffles), 42 (bootstraps), 4040 (negative control), 0 (KFold, FA, HGB).

Importable helpers for the IPIP-5 analysis:
  mse_decomposition, scale_factor, between_person_sd, pairing_values, contrast_summary,
  normalized_contrast, equivalence_check, variant_accuracy, decentered_r2

Subcommands:
  embed   ROOT MODEL_DIR OUT.npy             SBERT nli-roberta-large mean-pooled item embeddings (H9-b)
  run     ROOT CORPUS EMB.npy OUT.json LOCAL_DIR
"""

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from sklearn.decomposition import FactorAnalysis  # noqa: E402
from sklearn.ensemble import HistGradientBoostingRegressor  # noqa: E402
from sklearn.model_selection import KFold  # noqa: E402
from sklearn.neighbors import NearestNeighbors  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from adapter_identity_audit import grouped_histograms, predict, shuffle_within_key, summary  # noqa: E402
from adapter_identity_ipip import POSITIVE, load_ipip  # noqa: E402
from adapter_identity_ridge_reference import pairs_and_draws  # noqa: E402
import adapter_identity_lora as experiment  # noqa: E402

OFFSETS = {"ipip1": 0, "ipip2": 3600, "ipip3": 7200, "ipip4": 10800}
CODEBOOK = ("EXT", "EST", "AGR", "CSN", "OPN")          # order in codebook.txt / data-final.csv
LOADER = tuple(POSITIVE)                                 # column order of load_ipip: EXT AGR CSN EST OPN
COLS = {d: np.arange(10 * i, 10 * i + 10) for i, d in enumerate(LOADER)}
DIRECTIONS = {d: np.isin(np.arange(1, 11), POSITIVE[d]) for d in LOADER}
KEYS = np.concatenate([np.where(DIRECTIONS[d], 1.0, -1.0) for d in LOADER])
SHUFFLES = 4
KNN_GRID = (10, 20, 50, 100, 200)
RANK_GRID = (1, 2, 3, 4, 5, 6, 8, 10, 15, 20)
SHRINK_GRID = (0.02, 0.05, 0.1, 0.2, 0.3)          # v1.1: lambda / sigma_max, 0.02 = fancyimpute default; joint CV with rank
ABD_KNN = (1, 5, 10, 15)                                 # Table A1; K = 50 > 20 history items is impossible
ABD_RIDGE = (1.0, 10.0, 100.0, 1000.0, 10000.0)
NO_COHORT = ("P0_midpoint", "H9b_abdurahman", "H9b_abdurahman_K5", "H9a_sub_roberta")
CONSTANT = ("P0_midpoint", "P1_item_mean")             # v1.1: k undefined by protocol (cross-fit fold means are not constant)
NULL_PERMUTATIONS = 200                                 # v1.1: descriptive null distribution of the negative control
SUBSTITUTES = ("T0_sub_roberta", "H9a_sub_roberta")


def folds(n):
    return list(KFold(5, shuffle=True, random_state=0).split(np.arange(n)))


# ---- target rotation --------------------------------------------------------------------------

def histories_for(target):
    rest = [d for d in CODEBOOK if d != target]
    out = []
    for pair in ((rest[0], rest[2]), (rest[1], rest[3])):
        cols = np.concatenate([COLS[d] for d in pair])
        groups = [10 * i + np.flatnonzero(DIRECTIONS[d] == direction)
                  for i, d in enumerate(pair) for direction in (False, True)]
        out.append((cols, groups, "+".join(pair)))
    return out


# ---- importable metric helpers ----------------------------------------------------------------

def person_mse(preds, truth):
    """preds: list over histories of (n, items); returns per-person MSE averaged over items and histories."""
    return np.mean([np.square(p - truth).mean(axis=1) for p in preds], axis=0)


def mse_decomposition(test_preds, train_preds, cohort_mean, truth):
    """L/D decomposition (plan v3 par. 3).

    test_preds, train_preds: lists over histories of (n_test, items) / (n_train, items) forecasts of X;
    cohort_mean: (items,) training item means (P1). X-mc = X - m_j(X on training) + P1_j.
    Returns per-person arrays mse_x, mse_mc, mse_p1 and L = mse_x - mse_mc, D = mse_mc - mse_p1.
    """
    mc = [p - tr.mean(axis=0) + cohort_mean for p, tr in zip(test_preds, train_preds)]
    mse_x = person_mse(test_preds, truth)
    mse_mc = person_mse(mc, truth)
    mse_p1 = np.square(cohort_mean - truth).mean(axis=1)
    return {"mse_x": mse_x, "mse_mc": mse_mc, "mse_p1": mse_p1, "L": mse_x - mse_mc, "D": mse_mc - mse_p1}


def between_person_sd(train_preds):
    """Between-person SD of forecasts, averaged over items and histories."""
    return float(np.mean([p.std(axis=0).mean() for p in train_preds]))


def scale_factor(ref_train_preds, x_train_preds):
    """k = SD(P4)/SD(X) on training people; None for constant forecasts."""
    sd = between_person_sd(x_train_preds)
    return None if sd < 1e-12 else between_person_sd(ref_train_preds) / sd


def pairing_values(real_preds, perm_preds, truth, u, v):
    """Per-pair centered assignment, real minus mean over permutations; columns = histories.

    real_preds: list over histories of (n, items); perm_preds: list over histories of lists of (n, items).
    """
    cols, s = [], []
    for real, perms in zip(real_preds, perm_preds):
        r = experiment.scores(real, truth, u, v)[1]
        p = experiment.scores(np.mean(perms, axis=0), truth, u, v)[1]
        cols.append(r - p)
        s.append(r)
    return np.column_stack(cols), np.column_stack(s)


def contrast_summary(values, draws, scale=1.0):
    by_pair = scale * values.mean(axis=1)
    boot = by_pair[draws].mean(axis=1)
    return {"mean": float(by_pair.mean()), "ci95": np.quantile(boot, [.025, .975]).tolist(),
            "ci90": np.quantile(boot, [.05, .95]).tolist()}


def normalized_contrast(values, draws, k):
    """C~ = k * C (C is invariant to per-item shifts). k None -> constant forecast, C~ = 0 by definition."""
    if k is None:
        return {"mean": 0.0, "ci95": [0.0, 0.0], "ci90": [0.0, 0.0], "note": "constant forecast; k undefined"}
    return contrast_summary(values, draws, scale=k)


def equivalence_check(ci90, c_p4, margin=0.25):
    bound = margin * c_p4
    return {"bound": [-bound, bound], "ci90": ci90, "equivalent_to_zero": bool(-bound < ci90[0] and ci90[1] < bound)}


def variant_accuracy(preds, truth):
    return float(np.mean([(np.clip(np.rint(p), 1, 5) == truth).mean() for p in preds]))


def decentered_r2(preds, truth):
    denom = np.square(truth - truth.mean(axis=0)).sum()
    return float(1 - np.mean([np.square(p - truth).sum() for p in preds]) / denom)


def person_boot(x, pdraws):
    return {"mean": float(x.mean()), "ci95": np.quantile(x[pdraws].mean(axis=1), [.025, .975]).tolist()}


# ---- embeddings (Abdurahman et al.: SBERT nli-roberta-large, mean pooled) ------------------------

def embed(args):
    import torch
    from transformers import AutoModel, AutoTokenizer
    torch.set_num_threads(2)
    _, _, statements, *_ = load_ipip(args.root / "ipip50.zip", offset=0)
    cfg = json.loads((args.model / "sentence_bert_config.json").read_text())
    texts = [" ".join(s.split()) for s in statements]
    if cfg.get("do_lower_case"):
        texts = [t.lower() for t in texts]
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModel.from_pretrained(args.model, dtype=torch.float32).eval()  # transformers 5: dtype
    with torch.no_grad():
        batch = tok(texts, padding=True, truncation=True, max_length=cfg["max_seq_length"], return_tensors="pt")
        hidden = model(**batch).last_hidden_state
        mask = batch["attention_mask"].unsqueeze(-1).float()
        emb = ((hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)).numpy()
    np.save(args.out, emb)
    print(emb.shape, np.linalg.norm(emb, axis=1)[:5])


# ---- rivals -------------------------------------------------------------------------------------

def domain_scores(x, cols):
    keyed = np.where(KEYS[cols] > 0, x, 6 - x)
    doms = cols // 10
    return np.column_stack([keyed[:, doms == d].mean(axis=1) for d in np.unique(doms)])


def knn_pred(a_tr, y_tr, a_te, k):
    idx = NearestNeighbors(n_neighbors=k).fit(a_tr).kneighbors(a_te, return_distance=False)
    return y_tr[idx].mean(1)


def soft_impute(z, observed, rank, frac=0.02, iters=200, tol=1e-5):
    """Soft-impute (Mazumder et al. 2010): shrinkage = frac * sigma_max(zero-filled), max_rank = rank.

    v1.0 fixed frac = 0.02 (fancyimpute default); with it the fit diverges for rank >= 2 (target components
    are not identified from the history and the forecast amplifies them), so v1.1 selects (rank, frac) by CV.
    """
    x = np.where(observed, z, 0.0)
    shrink = frac * np.linalg.norm(x, 2)
    for _ in range(iters):
        u, s, vt = np.linalg.svd(x, full_matrices=False)
        s = np.maximum(s[:rank] - shrink, 0)
        recon = (u[:, :rank] * s) @ vt[:rank]
        new = np.where(observed, z, recon)
        missing = ~observed
        # v1.1: fancyimpute convergence, sqrt(ssd) / ||old missing|| < tol (v1.0 compared the squared ratio)
        delta = np.sqrt(np.square(new[missing] - x[missing]).sum()) / max(np.sqrt(np.square(x[missing]).sum()), 1e-12)
        x = new
        if delta < tol:
            break
    return x


def mf_predict(fit_hist, fit_y, x_hist, rank, frac):
    full = np.hstack([fit_hist, fit_y]).astype(float)
    mu, sd = full.mean(0), full.std(0) + 1e-8
    n_t = len(x_hist)
    z = np.vstack([(full - mu) / sd, np.hstack([(x_hist - mu[:fit_hist.shape[1]]) / sd[:fit_hist.shape[1]],
                                                  np.zeros((n_t, fit_y.shape[1]))])])
    observed = np.ones_like(z, bool)
    observed[len(full):, fit_hist.shape[1]:] = False
    out = soft_impute(z, observed, rank, frac)
    h = fit_hist.shape[1]
    return out[len(full):, h:] * sd[h:] + mu[h:]


def abdurahman_smoothers(emb, cols, target):
    """Per-person regression from item embeddings to that person's raw answers, as linear smoothers.

    Returns {variant: S (items, 20)} so that forecast = answers @ S.T (KNN) or mean + (y - mean) @ W.T (ridge).
    """
    h, t = emb[cols], emb[target]
    out = {}
    dist = np.linalg.norm(t[:, None] - h[None], axis=-1)
    order = np.argsort(dist, axis=1, kind="stable")
    for k in ABD_KNN:
        s = np.zeros((len(target), len(cols)))
        np.put_along_axis(s, order[:, :k], 1.0 / k, axis=1)
        out[f"knn_K{k}"] = ("knn", s)
    hc = h - h.mean(0)
    gram = hc @ hc.T
    for a in ABD_RIDGE:
        w = (t - h.mean(0)) @ hc.T @ np.linalg.inv(gram + a * np.eye(len(cols)))
        out[f"ridge_a{a:g}"] = ("ridge", w)
    return out


def apply_smoother(kind, s, x):
    x = x.astype(float)
    if kind == "knn":
        return x @ s.T
    m = x.mean(1, keepdims=True)
    return m + (x - m) @ s.T


def text_rule(emb_n, cols, target, x, slope=0.5):
    cos = emb_n[cols] @ emb_n[target].T
    w = np.maximum(cos, 0) ** 2 * np.outer(KEYS[cols], KEYS[target])
    return 3.0 + slope * ((x - 3.0) @ w) / np.maximum(np.abs(w).sum(0), 1e-12)


class Ladder:
    """All rivals for one target and one history, fitted on one cohort."""

    def __init__(self, fit, cols, groups, target, emb, knn_k=None, rank=None, abd_variant=None):
        self.cols, self.groups, self.target = cols, groups, target
        self.fit_hist, self.y = fit[:, cols], fit[:, target].astype(float)
        self.mean = self.y.mean(0)
        fa = FactorAnalysis(n_components=5, random_state=0).fit(fit.astype(float))
        cov = fa.components_.T @ fa.components_ + np.diag(fa.noise_variance_)
        self.fa_mu = fa.mean_
        self.fa_b = cov[np.ix_(target, cols)] @ np.linalg.pinv(cov[np.ix_(cols, cols)])
        self.scaler = StandardScaler().fit(self.fit_hist)
        self.knn_k, self.rank = knn_k, rank
        self.hgb = [HistGradientBoostingRegressor(early_stopping=True, random_state=0).fit(self.fit_hist, self.y[:, j])
                    for j in range(len(target))]
        # T0 substitute (R6 T4 formula on roberta embeddings): cohort moments + one shrink factor
        en = emb / np.linalg.norm(emb, axis=1, keepdims=True)
        self.emb_n = en
        cos = en[cols] @ en[target].T
        self.w = np.maximum(cos, 0) ** 2 * np.outer(KEYS[cols], KEYS[target])
        self.mu_h, self.sd_h = self.fit_hist.mean(0), self.fit_hist.std(0) + 1e-8
        self.sd_t = self.y.std(0)
        raw = self._t0_raw(self.fit_hist)
        self.c = float((raw * (self.y - self.mean)).sum() / max((raw * raw).sum(), 1e-12))
        self.abd = abdurahman_smoothers(emb, cols, target)
        self.abd_variant = abd_variant

    def _t0_raw(self, x):
        z = (x - self.mu_h) / self.sd_h
        denom = np.abs(self.w).sum(0)
        return np.where(denom > 0, (z @ self.w) / np.maximum(denom, 1e-12), 0.0) * self.sd_t

    def forecasts(self, x):
        n = len(x)
        out = {
            "P0_midpoint": np.full((n, len(self.target)), 3.0),
            "P1_item_mean": np.broadcast_to(self.mean, (n, len(self.target))).copy(),
            "PS_style_ridge": predict(grouped_histograms(self.fit_hist, self.groups), grouped_histograms(x, self.groups), self.y),
            "P2_domain_ridge": predict(domain_scores(self.fit_hist, self.cols), domain_scores(x, self.cols), self.y),
            "P3_factor_model": self.fa_mu[self.target] + (x - self.fa_mu[self.cols]) @ self.fa_b.T,
            "P4_item_ridge": predict(self.fit_hist, x, self.y),
            "P5_knn": knn_pred(self.scaler.transform(self.fit_hist), self.y, self.scaler.transform(x), self.knn_k),
            "P6_softimpute": mf_predict(self.fit_hist, self.y, x, *self.rank),
            "P7_hgb": np.column_stack([m.predict(x) for m in self.hgb]),
            "T0_sub_roberta": self.mean + self.c * self._t0_raw(x),
            "H9a_sub_roberta": text_rule(self.emb_n, self.cols, self.target, x),
        }
        out["H9b_abdurahman"] = apply_smoother(*self.abd[self.abd_variant], x)
        out["H9b_abdurahman_K5"] = apply_smoother(*self.abd["knn_K5"], x)
        return out


def select_hyper(train, cols, target, emb):
    """Hyperparameters on training people only: kNN k (P5), soft-impute rank (P6), Abdurahman variant (H9-b)."""
    hist, y = train[:, cols], train[:, target].astype(float)
    knn_err = {k: 0.0 for k in KNN_GRID}
    mf_err = {(r, f): 0.0 for r in RANK_GRID for f in SHRINK_GRID}
    for tr, va in folds(len(train)):
        sc = StandardScaler().fit(hist[tr])
        a_tr, a_va = sc.transform(hist[tr]), sc.transform(hist[va])
        for k in KNN_GRID:
            knn_err[k] += np.square(knn_pred(a_tr, y[tr], a_va, k) - y[va]).mean()
        for r, f in mf_err:
            mf_err[(r, f)] += np.square(mf_predict(hist[tr], y[tr], hist[va], r, f) - y[va]).mean()
    abd = {name: float(np.square(apply_smoother(kind, s, hist) - y).mean())
           for name, (kind, s) in abdurahman_smoothers(emb, cols, target).items()}
    return knn_err, mf_err, abd


# ---- main run -----------------------------------------------------------------------------------

def run_target(train, test, target_name, emb, local):
    target = COLS[target_name]
    hist = histories_for(target_name)
    truth = test[:, target].astype(float)
    u, v, draws = pairs_and_draws(test, [(c, g) for c, g, _ in hist])
    rng = np.random.default_rng(1974)
    real, perm, cf, sel = [], [], [], []
    for cols, groups, label in hist:
        t0 = time.time()
        known = test[:, cols]
        perms = [shuffle_within_key(known, groups, rng) for _ in range(SHUFFLES)]
        knn_err, mf_err, abd_err = select_hyper(train, cols, target, emb)
        k = min(knn_err, key=knn_err.get)
        r = min(mf_err, key=mf_err.get)
        abd_v = min(abd_err, key=abd_err.get)
        sel.append({"history": label, "P5_k": k, "P5_cv_mse": {str(a): b / 5 for a, b in knn_err.items()},
                    "P6_rank_shrink": list(r), "P6_cv_mse": {f"r{a[0]}_l{a[1]}": b / 5 for a, b in mf_err.items()},
                    "H9b_variant": abd_v, "H9b_train_mse": abd_err})
        lad = Ladder(train, cols, groups, target, emb, k, r, abd_v)
        real.append(lad.forecasts(known))
        perm.append([lad.forecasts(p) for p in perms])
        # training forecasts: cross-fit for cohort rivals, direct for no-cohort rivals
        tr_pred = {}
        for tr, va in folds(len(train)):
            f = Ladder(train[tr], cols, groups, target, emb, k, r, abd_v).forecasts(train[va][:, cols])
            for name, p in f.items():
                tr_pred.setdefault(name, np.zeros((len(train), len(target))))[va] = p
        direct = lad.forecasts(train[:, cols])
        for name in NO_COHORT:
            tr_pred[name] = direct[name]
        cf.append(tr_pred)
        print(target_name, label, "k", k, "rank", r, "abd", abd_v, f"{time.time() - t0:.0f}s", flush=True)
    names = list(real[0])
    cohort_mean = train[:, target].astype(float).mean(0)
    n = len(test)
    pdraws = np.random.default_rng(42).integers(n, size=(10000, n))
    per_person = {name: person_mse([r_[name] for r_ in real], truth) for name in names}
    out, checks = {}, {}
    for name in names:
        tp = [r_[name] for r_ in real]
        pp = [[p[name] for p in ps] for ps in perm]
        trp = [c[name] for c in cf]
        dec = mse_decomposition(tp, trp, cohort_mean, truth)
        vals, s_vals = pairing_values(tp, pp, truth, u, v)
        kk = rival_k(name, cf)
        c_sum = contrast_summary(vals, draws)
        s_mean = float(s_vals.mean())
        out[name] = {
            "mse": float(per_person[name].mean()),
            "delta_P4": person_boot(per_person[name] - per_person["P4_item_ridge"], pdraws),
            "L_level": person_boot(dec["L"], pdraws),
            "D_deviations": person_boot(dec["D"], pdraws),
            "mse_mc": float(dec["mse_mc"].mean()),
            "C": c_sum,
            "C_full_summary": summary(vals, draws),
            "k_scale": kk,
            "train_between_person_sd": between_person_sd(trp),
            "C_tilde": normalized_contrast(vals, draws, kk),
            "S_centered_real": s_mean,
            "C_over_S": (c_sum["mean"] / s_mean) if abs(s_mean) > 1e-12 else None,
            "variant_accuracy": variant_accuracy(tp, truth),
            "r2_decentered": decentered_r2(tp, truth),
        }
        checks[name] = {"L_plus_D_minus_(mse-P1)": float(np.max(np.abs(dec["L"] + dec["D"] - (dec["mse_x"] - dec["mse_p1"]))))}
        if kk is not None:  # A3: C on rescaled forecasts equals k*C
            m = [p.mean(0) for p in tp]
            sc = [mj + kk * (p - mj) for p, mj in zip(tp, m)]
            scp = [[mj + kk * (q - mj) for q in qs] for qs, mj in zip(pp, m)]
            checks[name]["C_tilde_direct_minus_kC"] = float(abs(pairing_values(sc, scp, truth, u, v)[0].mean() - kk * c_sum["mean"]))
    local[target_name] = {"real": real, "perm_mean": [{nm: np.mean([p[nm] for p in ps], 0) for nm in names} for ps in perm],
                          "train_crossfit": cf, "truth_index": target, "u": u, "v": v}
    best_no_cohort = {nm: float(np.mean([np.square(c[nm] - train[:, target]).mean() for c in cf]))
                      for nm in ("P0_midpoint", "H9b_abdurahman")}
    return {"histories": [h[2] for h in hist], "pairs": int(len(u)), "selection": sel, "rivals": out, "checks": checks,
            "no_cohort_train_mse": best_no_cohort,
            "best_no_cohort_on_train": min(best_no_cohort, key=best_no_cohort.get)}, (real, perm, truth, u, v, draws, cf)


def rival_k(name, cf):
    if name == "P4_item_ridge":
        return 1.0
    if name in CONSTANT:
        return None
    return scale_factor([c["P4_item_ridge"] for c in cf], [c[name] for c in cf])


def negative_control_null(bundle, c_p4, reps=NULL_PERMUTATIONS, seed=4041):
    """v1.1, descriptive: C~ on `reps` further between-person permutations of the target (seeds != 4040).

    Shows where the single seed-4040 control falls and how often the +-0.25 C(P4) criterion passes under an
    exact null, i.e. the power of the equivalence criterion. Does not replace the criterion.
    """
    real, perm, truth, u, v, draws, cf = bundle
    rng = np.random.default_rng(seed)
    names = [nm for nm in real[0] if nm not in CONSTANT]
    ks = {nm: rival_k(nm, cf) for nm in names}
    est = {nm: [] for nm in names}
    passed = {nm: [] for nm in names}
    for _ in range(reps):
        shuffled = truth[rng.permutation(len(truth))]
        for nm in names:
            vals, _ = pairing_values([r[nm] for r in real], [[p[nm] for p in ps] for ps in perm], shuffled, u, v)
            ct = normalized_contrast(vals, draws, ks[nm])
            est[nm].append(ct["mean"])
            passed[nm].append(equivalence_check(ct["ci90"], c_p4)["equivalent_to_zero"])
    out = {nm: {"mean_C_tilde": float(np.mean(est[nm])), "sd_C_tilde": float(np.std(est[nm], ddof=1)),
                "q05_q95": np.quantile(est[nm], [.05, .95]).tolist(), "pass_rate": float(np.mean(passed[nm]))}
           for nm in names}
    out["all_pass_rate"] = float(np.mean(np.all([passed[nm] for nm in names], axis=0)))
    out["seed"], out["permutations"] = seed, reps
    return out


def negative_control(test, bundle, c_p4):
    real, perm, truth, u, v, draws, cf = bundle
    shuffled = truth[np.random.default_rng(4040).permutation(len(truth))]
    res = {}
    for name in real[0]:
        tp = [r[name] for r in real]
        pp = [[p[name] for p in ps] for ps in perm]
        vals, _ = pairing_values(tp, pp, shuffled, u, v)
        kk = rival_k(name, cf)
        ct = normalized_contrast(vals, draws, kk)
        res[name] = {"C": contrast_summary(vals, draws), "C_tilde": ct,
                     "mse": float(person_mse(tp, shuffled).mean()),
                     "equivalence": equivalence_check(ct["ci90"], c_p4)}
    res["all_equivalent_to_zero"] = bool(all(r["equivalence"]["equivalent_to_zero"] for r in res.values()))
    return res


def r6_crosscheck(corpus, rivals):
    """Protocol code checks: target C reproduces R6 part B (P1, PS, P3, P4); C(P1) = C(PS) = C(P2) = 0 exactly."""
    out = {f"C_exact_zero_{nm}": rivals[nm]["C"]["mean"] for nm in ("P1_item_mean", "PS_style_ridge", "P2_domain_ridge")}
    path = HERE / f"adapter-identity-r6-{corpus}.json"
    if not path.exists():
        return out
    r6 = json.loads(path.read_text())["part_B_full_cohort"]
    for nm in ("P1_item_mean", "PS_style_ridge", "P3_factor_model", "P4_item_ridge"):
        out[f"R6_mse_absdiff_{nm}"] = abs(rivals[nm]["mse"] - r6[nm]["mse"])
        out[f"R6_C_absdiff_{nm}"] = abs(rivals[nm]["C"]["mean"] - r6[nm]["pairing_contrast"]["mean"])
    return out


def run(args):
    os.makedirs(args.local, exist_ok=True)
    train, test, statements, histories, attempted, eligible = load_ipip(args.root / "ipip50.zip", offset=OFFSETS[args.corpus])
    # the rotation reproduces load_ipip's C-target histories exactly
    for (c0, g0), (c1, g1, _) in zip(histories, histories_for("CSN")):
        assert np.array_equal(c0, c1) and all(np.array_equal(a, b) for a, b in zip(g0, g1))
    emb = np.load(args.embeddings)
    # H9-b ridge smoother equals sklearn Ridge on one person
    from sklearn.linear_model import Ridge
    cols, _, _ = histories_for("CSN")[0]
    kind, w = abdurahman_smoothers(emb, cols, COLS["CSN"])["ridge_a10"]
    y0 = test[0, cols].astype(float)
    sk = Ridge(alpha=10.0).fit(emb[cols], y0).predict(emb[COLS["CSN"]])
    ridge_check = float(np.max(np.abs(apply_smoother(kind, w, test[:1, cols])[0] - sk)))
    result = {"protocol": "adapter-identity-r7-protocol.md v1.1", "corpus": args.corpus, "offset": OFFSETS[args.corpus],
              "status": "code check on opened sample" if args.corpus == "ipip1" else "exploratory (opened IPIP-4)",
              "people": {"train": int(len(train)), "test": int(len(test))},
              "embeddings_H9b": {"model": "sentence-transformers/nli-roberta-large",
                                 "revision": "f8af28fc8246358d69bfe9377837798ecafafdab",
                                 "pooling": "mean over tokens with attention mask, lowercased, max_seq_length 128",
                                 "sha256_npy": hashlib.sha256(Path(args.embeddings).read_bytes()).hexdigest()},
              "not_computed": {"T0_qwen3_embedding": "не посчитан: нет весов Qwen3-Embedding-0.6B и сохранённых эмбеддингов на диске",
                               "H9a_qwen3_embedding": "не посчитан: нет весов Qwen3-Embedding-0.6B (правило из pretest_extra использует эти эмбеддинги)"},
              "substitutes_not_in_protocol": {"T0_sub_roberta": "формула R6 T4 на эмбеддингах nli-roberta-large (L2-норм.)",
                                              "H9a_sub_roberta": "правило pretest_extra, наклон 0,5, эмбеддинги nli-roberta-large"},
              "checks_global": {"H9b_ridge_smoother_vs_sklearn_maxabs": ridge_check},
              "targets": {}}
    local = {}
    for target_name in ("CSN",) + tuple(d for d in CODEBOOK if d != "CSN"):
        res, bundle = run_target(train, test, target_name, emb, local)
        result["targets"][target_name] = res
        if target_name == "CSN":
            c_p4 = res["rivals"]["P4_item_ridge"]["C"]["mean"]
            result["negative_control_CSN"] = {"seed": 4040, "C_P4_real": c_p4, "margin": 0.25,
                                              "rivals": negative_control(test, bundle, c_p4)}
            print("negative control all equivalent:", result["negative_control_CSN"]["rivals"]["all_equivalent_to_zero"], flush=True)
            result["negative_control_CSN_null_v1_1"] = negative_control_null(bundle, c_p4)
            print("null all-pass rate:", result["negative_control_CSN_null_v1_1"]["all_pass_rate"], flush=True)
            result["checks_global"].update(r6_crosscheck(args.corpus, res["rivals"]))
    with args.output.open("x") as stream:
        stream.write(json.dumps(result, indent=1) + "\n")
    np.save(Path(args.local) / f"r7-{args.corpus}.npy", np.array(local, dtype=object), allow_pickle=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    e = sub.add_parser("embed"); e.add_argument("root", type=Path); e.add_argument("model", type=Path); e.add_argument("out", type=Path)
    r = sub.add_parser("run"); r.add_argument("root", type=Path); r.add_argument("corpus", choices=tuple(OFFSETS))
    r.add_argument("embeddings", type=Path); r.add_argument("output", type=Path); r.add_argument("local", type=Path)
    a = parser.parse_args()
    {"embed": embed, "run": run}[a.command](a)
