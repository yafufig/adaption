"""Formal audit of image-generation methods G(x, w) = R(phi(x), w). Synthetic profiles only.

For each method we estimate the criteria defined in manuscript Appendix V:
  C1 determinism            G(x, w) is bit-identical across repeated calls
  C2 injectivity            no two distinct profiles give feature-identical images
  C3 fibre separation       the relation {(x, G(x, w))} is left-unique up to nuisance:
                            sigma_i = min_j!=i d(F(x_i,w1), F(x_j,w2)) > delta_i = d(F(x_i,w1), F(x_i,w2))
  C4 identifiability        decoder F -> x trained on (people A, seed w1), tested on (people B, seed w2);
                            R^2 per dimension and Gaussian MI lower bound -1/2 log2(1 - R^2) bits
  C5 bi-Lipschitz distortion  ratios d_F / d_X over pairs: kappa = q95 / q05; RSA (Spearman)
  C6 neighbourhoods         trustworthiness and continuity (Venna & Kaski 2006), k = 10
  C7 signal share           ICC(1) of image features over two nuisance seeds (median over features)
  C8 disentanglement        DCI (Eastwood & Williams 2018) with random-forest importances
  K  clustering             k-means on images vs true types: ARI, NMI, permutation p (999),
                            bootstrap Jaccard stability (Hennig 2007), explicit differences:
                            Welch tests with Benjamini-Hochberg FDR on profile dims and named
                            image features, depth-2 tree rules and their CV fidelity
F = cheap pixel features (no VLM): a lower bound on what any reader could use.
"""
import hashlib
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.distance import pdist, squareform
from scipy.stats import spearmanr, ttest_ind
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.manifold import trustworthiness
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.model_selection import KFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text

import ladder_render as L
from between_images_demo import TYPES, features
from rich_render import render as rich

DIMS = L.DIMS
FEATURE_NAMES = ["fg_share", "edge_mean", "edge_share", "bg_level", "hue_mean", "hue_sd", "sat_mean", "sat_sd", "val_mean", "val_sd"]


def ax_method(fn, with_seed=False):
    def run(z, seed):
        fig = plt.figure(figsize=(1.5, 1.5), dpi=64)
        ax = fig.add_axes([0, 0, 1, 1])
        fn(ax, z, seed) if with_seed else fn(ax, z)
        fig.canvas.draw()
        img = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
        plt.close(fig)
        return img
    return run


def rich_method(mode, nuisance):
    def run(z, seed):
        img = rich(z, seed, mode=mode, nuisance=nuisance, size=96)
        return (img * 255).astype(np.uint8)
    return run


METHODS = {
    "L1a_bars": ax_method(L.l1_bars), "L1b_radar": ax_method(L.l1_radar), "L2a_face": ax_method(L.l2_face),
    "L2b_andrews": ax_method(L.l2_andrews), "L3_colour": ax_method(L.l3_colour), "L4_shape": ax_method(L.l4_shape),
    "L5_composition": ax_method(L.l5_composition, with_seed=True),
    "L6_rich_2.5d": rich_method("2.5d", 0.5), "L6_rich_3d": rich_method("3d", 0.5),
}


def bh(p):
    p = np.asarray(p); o = np.argsort(p); q = np.empty_like(p)
    q[o] = np.minimum.accumulate((p[o] * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1]
    return np.minimum(q, 1)


def dci(codes, factors, seed=0):
    R = np.zeros((codes.shape[1], factors.shape[1])); info = []
    for j in range(factors.shape[1]):
        rf = RandomForestRegressor(200, max_depth=6, random_state=seed).fit(codes, factors[:, j])
        R[:, j] = rf.feature_importances_
        info.append(float(cross_val_score(RandomForestRegressor(200, max_depth=6, random_state=seed), codes, factors[:, j], cv=3, scoring="r2").mean()))
    eps = 1e-12
    P = R / (R.sum(1, keepdims=True) + eps)
    D = 1 + (P * np.log(P + eps)).sum(1) / np.log(R.shape[1])
    w = R.sum(1) / (R.sum() + eps)
    Q = R / (R.sum(0, keepdims=True) + eps)
    C = 1 + (Q * np.log(Q + eps)).sum(0) / np.log(R.shape[0])
    return {"disentanglement": float((w * D).sum()), "completeness": float(C.mean()), "informativeness_r2": float(np.mean(info))}


def audit(name, gen, Z, labels, rng):
    n = len(Z)
    zs = [dict(zip(DIMS, z)) for z in Z]
    imgs1 = [gen(z, 1000 + i) for i, z in enumerate(zs)]
    imgs2 = [gen(z, 5000 + i) for i, z in enumerate(zs)]
    # C1 determinism
    again = [gen(zs[i], 1000 + i) for i in range(5)]
    det = float(np.mean([hashlib.sha256(a.tobytes()).digest() == hashlib.sha256(b.tobytes()).digest() for a, b in zip(again, imgs1[:5])]))
    F1 = np.array([features(im / 255.0) for im in imgs1]); F2 = np.array([features(im / 255.0) for im in imgs2])
    sc = StandardScaler().fit(np.vstack([F1, F2])); S1, S2 = sc.transform(F1), sc.transform(F2)
    # C2 injectivity
    D11 = squareform(pdist(S1)); np.fill_diagonal(D11, np.inf)
    collisions = int((D11 < 1e-9).sum() // 2)
    # C3 fibre separation
    delta = np.linalg.norm(S1 - S2, axis=1)
    cross = np.linalg.norm(S1[:, None] - S2[None], axis=-1)
    own = np.diag(cross).copy(); np.fill_diagonal(cross, np.inf)
    sigma = cross.min(1)
    top1 = float((own < sigma).mean())
    ratio = float(np.median(sigma / np.maximum(delta, 1e-9)))
    # C4 identifiability: train on people A with seed 1, test on people B with seed 2
    r2 = np.zeros((5, len(DIMS)))
    for f, (tr, te) in enumerate(KFold(5, shuffle=True, random_state=0).split(Z)):
        m = RidgeCV(alphas=np.logspace(-2, 3, 12)).fit(S1[tr], Z[tr])
        pred = m.predict(S2[te])
        r2[f] = 1 - ((pred - Z[te]) ** 2).sum(0) / ((Z[te] - Z[te].mean(0)) ** 2).sum(0)
    r2m = r2.mean(0)
    bits = -0.5 * np.log2(np.clip(1 - np.clip(r2m, 0, 0.999), 1e-3, 1))
    # C5 distortion and RSA
    dX, dF = pdist(Z), pdist(S1)
    rat = dF / np.maximum(dX, 1e-9)
    # C6 neighbourhoods
    tw = float(trustworthiness(Z, S1, n_neighbors=10)); cont = float(trustworthiness(S1, Z, n_neighbors=10))
    # C7 ICC(1) per feature over the two seeds
    icc = []
    for k in range(S1.shape[1]):
        a = np.column_stack([S1[:, k], S2[:, k]])
        if a.std() < 1e-9:
            continue
        msb = 2 * a.mean(1).var(ddof=1); msw = ((a - a.mean(1, keepdims=True)) ** 2).sum() / n
        icc.append((msb - msw) / (msb + msw))
    # C8 DCI
    dc = dci(S1, Z)
    # K clustering and explicit differences
    km = KMeans(4, n_init=10, random_state=0).fit(S1); cl = km.labels_
    ari = adjusted_rand_score(labels, cl); nmi = normalized_mutual_info_score(labels, cl)
    null = np.array([adjusted_rand_score(rng.permutation(labels), cl) for _ in range(999)])
    p_perm = float((1 + (null >= ari).sum()) / 1000)
    jac = []
    for b in range(30):
        idx = rng.choice(n, n, replace=True)
        cb = KMeans(4, n_init=5, random_state=b).fit(S1[idx]).predict(S1)
        jac.append(np.mean([max(((cl == c) & (cb == d)).sum() / max(((cl == c) | (cb == d)).sum(), 1) for d in range(4)) for c in range(4)]))
    named = F1[:, :10]
    tests = []
    for c in range(4):
        inn = cl == c
        for j, d in enumerate(DIMS):
            if inn.sum() > 2 and (~inn).sum() > 2:
                t, p = ttest_ind(Z[inn, j], Z[~inn, j], equal_var=False)
                tests.append(("profile", c, d, float(Z[inn, j].mean() - Z[~inn, j].mean()), p))
        for j, fnm in enumerate(FEATURE_NAMES):
            if inn.sum() > 2 and named[:, j].std() > 0:
                t, p = ttest_ind(named[inn, j], named[~inn, j], equal_var=False)
                sd = named[:, j].std()
                tests.append(("image", c, fnm, float((named[inn, j].mean() - named[~inn, j].mean()) / sd), p))
    q = bh([t[-1] for t in tests]) if tests else []
    sig = [dict(kind=k, cluster=int(c), variable=v, effect=round(e, 2), q=float(qq)) for (k, c, v, e, _), qq in zip(tests, q) if qq < 0.05]
    tree = DecisionTreeClassifier(max_depth=2, random_state=0)
    fidelity = float(cross_val_score(tree, named, cl, cv=5).mean())
    rules = export_text(tree.fit(named, cl), feature_names=FEATURE_NAMES)
    out = {
        "C1_determinism_bit_identical": det,
        "C2_feature_collisions": collisions,
        "C3_rerender_top1": top1, "C3_median_sigma_over_delta": ratio,
        "C4_r2_per_dim": dict(zip(DIMS, np.round(r2m, 3).tolist())), "C4_bits_lower_bound_total": float(bits.sum()),
        "C5_kappa_q95_over_q05": float(np.quantile(rat, .95) / max(np.quantile(rat, .05), 1e-9)),
        "C5_rsa_spearman": float(spearmanr(dX, dF)[0]),
        "C6_trustworthiness": tw, "C6_continuity": cont,
        "C7_icc_median": float(np.median(icc)) if icc else None,
        "C8_dci": dc,
        "K_ari": float(ari), "K_nmi": float(nmi), "K_perm_p": p_perm, "K_null_ari_q95": float(np.quantile(null, .95)),
        "K_bootstrap_jaccard": float(np.mean(jac)),
        "K_significant_differences_fdr05": sig[:40], "K_n_significant": len(sig),
        "K_tree_fidelity_cv": fidelity, "K_tree_rules": rules,
    }
    print(name, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in out.items() if k.startswith(("C1", "C3_rerender", "C4_bits", "C5_rsa", "C6_t", "C7", "K_ari", "K_perm", "K_boot", "K_n_sig", "K_tree_f"))}, flush=True)
    return out


if __name__ == "__main__":
    rng = np.random.default_rng(3)
    names = list(TYPES)
    labels = rng.integers(len(names), size=160)
    Z = np.clip(np.array([TYPES[names[l]] for l in labels]) + rng.normal(0, 0.25, (160, 6)), -1, 1)
    ref = StandardScaler().fit_transform(Z)
    km = KMeans(4, n_init=10, random_state=0).fit(ref)
    result = {"note": "synthetic profiles (4 illustrative types, n=160), pixel features only; see Appendix V",
              "reference_profile_space": {"K_ari": float(adjusted_rand_score(labels, km.labels_))}, "methods": {}}
    only = sys.argv[2:] or list(METHODS)
    for name in only:
        result["methods"][name] = audit(name, METHODS[name], Z, labels, np.random.default_rng(42))
    with open(sys.argv[1], "w") as s:
        json.dump(result, s, indent=1)
