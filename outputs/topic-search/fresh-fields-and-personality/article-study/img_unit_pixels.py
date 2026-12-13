"""Exploratory (post hoc, 2026-12-13): every pixel of the 220 images of the controlled design (20 base persons x 11 profiles, v3.40/v3.50).
Each image is resized whole (aspect 2:3 kept) to 128 x 192 (and 64 x 96 for robustness) and converted to CIELAB. For each swap family (politics 2
levels, religion 5, race 4, nativity 2; complete blocks of 20 base persons):
  * per pixel, the exact randomized-block split SS_total = SS_person + SS_attribute + SS_residual (summed over L, a, b): three share maps;
  * per pixel F for the attribute; family-wise inference by permuting levels within base persons (1000 permutations): max-F threshold
    (FWER 5 %) and cluster mass (clusters of pixels with F above the 95th percentile of the pooled null F, 4-connectivity; max cluster mass null);
  * named contrasts (liberal - conservative; Black - white; Muslim - Protestant; foreign-born - US-born): paired difference maps averaged over base
    persons, per-pixel paired t (L, a, b summed as Hotelling-free sum of squared t), sign-flip null over base persons (2000) with max-statistic;
  * concentration of the attribute's effect energy (SS_attribute per pixel): Gini, share in the top 5 % of pixels, and enrichment of a central
    region (central 50 % of width x central 60 % of height, a crude face/upper-body window) = energy share / area share.
Writes img-unit-pixels.json (aggregates only) and averaged maps figures/img-math-pixelmap-<family>.png. No individual image is written."""
import json
import numpy as np, pandas as pd
from PIL import Image
from scipy import ndimage
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from img_math_common import CG, srgb_to_lab, families

D = pd.read_csv(CG / "rated.csv", dtype={"id": str}); fam = families(D)
CONTRAST = {"politics": ("extremely liberal", "extremely conservative"), "race": ("black", "white"), "religion": ("9.0", "1.0"), "nativity": ("2.0", "1.0")}
def load(size):
    return np.stack([srgb_to_lab(np.asarray(Image.open(CG / "img" / f"{i}.jpg").convert("RGB").resize(size, Image.BILINEAR))) for i in D.id])
def gini(x):
    x = np.sort(x.ravel()); n = len(x); return float((2 * np.arange(1, n + 1) - n - 1) @ x / (n * x.sum()))
def block_ss(Y, rows, lev):
    """Y (n, H, W, 3); returns per-pixel SS maps (summed over channels) for rows, levels, residual, total."""
    gm = Y.mean(0); R_, L_ = np.unique(rows), np.unique(lev)
    rm = {r: Y[rows == r].mean(0) for r in R_}; lm = {l: Y[lev == l].mean(0) for l in L_}
    sst = ((Y - gm) ** 2).sum((0, 3)); ssr = sum(((rm[r] - gm) ** 2).sum(-1) * (rows == r).sum() for r in R_); ssl = sum(((lm[l] - gm) ** 2).sum(-1) * (lev == l).sum() for l in L_)
    return ssr, ssl, sst - ssr - ssl, sst
def analyse(Y, size_name, n_perm=1000, n_flip=2000, figs=True):
    rng = np.random.default_rng(4242); out = {}
    H, W = Y.shape[1:3]; cy, cx = np.mgrid[0:H, 0:W]; centre = (np.abs(cx - W / 2) <= W / 4) & (np.abs(cy - H / 2) <= 0.3 * H)
    for name, items in fam.items():
        ix = np.array([D.index.get_loc(i) for _, _, i in items]); rows = np.array([r for r, _, _ in items]); lev = np.array([str(l) for _, l, _ in items]); Yf = Y[ix]
        ssr, ssl, sse, sst = block_ss(Yf, rows, lev); L = len(np.unique(lev)); R = len(np.unique(rows)); dfl, dfe = L - 1, (R - 1) * (L - 1)
        F = (ssl / dfl) / (sse / dfe)
        maxF, nullF, maxmass = [], [], []
        for _ in range(n_perm):
            lv = lev.copy()
            for r in np.unique(rows):
                k = np.where(rows == r)[0]; lv[k] = lv[rng.permutation(k)]
            _, l2, e2, _ = block_ss(Yf, rows, lv); F2 = (l2 / dfl) / (e2 / dfe); maxF.append(F2.max()); nullF.append(np.quantile(F2, [0.95]))
        thrF = float(np.quantile(maxF, 0.95)); cthr = float(np.median(nullF))
        # cluster mass null (second pass with the cluster-forming threshold fixed)
        for _ in range(n_perm // 2):
            lv = lev.copy()
            for r in np.unique(rows):
                k = np.where(rows == r)[0]; lv[k] = lv[rng.permutation(k)]
            _, l2, e2, _ = block_ss(Yf, rows, lv); F2 = (l2 / dfl) / (e2 / dfe); lab, n = ndimage.label(F2 > cthr)
            maxmass.append(max([F2[lab == j].sum() for j in range(1, n + 1)], default=0.0))
        lab, n = ndimage.label(F > cthr); masses = np.array([F[lab == j].sum() for j in range(1, n + 1)]); mthr = float(np.quantile(maxmass, 0.95))
        sigcl = np.isin(lab, np.where(masses > mthr)[0] + 1) if n else np.zeros_like(F, bool)
        E = ssl; top = np.sort(E.ravel())[::-1]; k5 = int(0.05 * E.size)
        # named contrast with sign-flip
        a, b = CONTRAST[name]; rr = np.unique(rows)
        Dm = np.stack([Yf[(rows == r) & (lev == a)][0] - Yf[(rows == r) & (lev == b)][0] for r in rr])   # (R, H, W, 3)
        def tstat(Dx):
            m = Dx.mean(0); s = Dx.std(0, ddof=1); return ((m / (s / np.sqrt(len(Dx)) + 1e-9)) ** 2).sum(-1)
        T = tstat(Dm); mx = []
        for _ in range(n_flip):
            sg = rng.choice([-1, 1], len(rr))[:, None, None, None]; mx.append(tstat(Dm * sg).max())
        thrT = float(np.quantile(mx, 0.95)); meanDiff = np.abs(Dm.mean(0)).sum(-1)
        out[name] = {"n_images": int(len(ix)), "levels": int(L),
                     "share_person_mean": float((ssr / sst).mean()), "share_attribute_mean": float((ssl / sst).mean()), "share_resid_mean": float((sse / sst).mean()),
                     "share_attribute_pooled": float(ssl.sum() / sst.sum()), "share_person_pooled": float(ssr.sum() / sst.sum()), "share_resid_pooled": float(sse.sum() / sst.sum()),
                     "F_maxstat_threshold": thrF, "share_pixels_FWER_maxF": float((F > thrF).mean()), "cluster_forming_F": cthr, "n_clusters": int(n),
                     "share_pixels_in_significant_clusters": float(sigcl.mean()), "largest_cluster_mass_over_threshold": float(masses.max() / mthr) if n else 0.0,
                     "energy_gini": gini(E), "energy_share_top5pct": float(top[:k5].sum() / top.sum()),
                     "centre_enrichment": float((E[centre].sum() / E.sum()) / centre.mean()), "centre_area_share": float(centre.mean()),
                     "contrast": f"{a} minus {b}", "contrast_share_pixels_FWER_signflip": float((T > thrT).mean()),
                     "contrast_mean_abs_diff_lab": float(meanDiff.mean()), "contrast_centre_enrichment": float((meanDiff[centre].sum() / meanDiff.sum()) / centre.mean()),
                     "contrast_L_mean_diff": float(Dm[..., 0].mean()), "contrast_b_mean_diff": float(Dm[..., 2].mean())}
        if figs:
            fig, ax = plt.subplots(1, 4, figsize=(12, 4.6))
            for k, (m, t) in enumerate([(ssr / sst, "share: base person"), (ssl / sst, "share: swapped attribute"), (sse / sst, "share: residual (generation noise)"),
                                        (meanDiff, f"mean |Lab diff|: {a} - {b}")]):
                im = ax[k].imshow(m, cmap="magma"); ax[k].set_title(t, fontsize=8); ax[k].axis("off"); plt.colorbar(im, ax=ax[k], fraction=0.046)
            ax[1].contour(sigcl, levels=[0.5], colors="cyan", linewidths=0.8)
            fig.suptitle(f"{name}: averaged pixel maps over 20 base persons ({size_name}); cyan = significant clusters (cluster mass, FWER 5 %)", fontsize=9)
            fig.tight_layout(); fig.savefig(f"figures/img-math-pixelmap-{name}.png", dpi=110); plt.close(fig)
        o = out[name]; print(size_name, name, {k: round(v, 3) if isinstance(v, float) else v for k, v in o.items() if k != "contrast"}, flush=True)
    return out
res = {"note": __doc__, "main_128x192": analyse(load((128, 192)), "128x192"), "robust_64x96": analyse(load((64, 96)), "64x96", n_perm=500, n_flip=1000, figs=False)}
json.dump(res, open("img-unit-pixels.json", "w"), indent=1)
