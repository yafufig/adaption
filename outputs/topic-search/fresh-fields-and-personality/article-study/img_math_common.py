"""Shared helpers for the img_math_* analyses (post hoc, exploratory, 2026-12-13): pixel features of one image, swap families of the
v3.40/v3.50 controlled design, and an exact randomized-block variance decomposition with a within-block permutation test."""
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image

ROOT = Path("/Users/fufig/Documents/Codex/2026-12-01/b/adaption-handoff")
CG = ROOT / "work/genimage-cgpt-all"; G35 = ROOT / "work/genimage"
FEATS = ["lum_mean", "lum_sd", "R", "G", "B", "warm_RminusB", "sat_mean", "colour_entropy_bits", "edge_density", "skin_share", "skin_ITA_deg"]


def srgb_to_lab(rgb):
    c = rgb.astype(float) / 255; c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    M = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]]); xyz = c @ M.T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 216 / 24389, np.cbrt(xyz), (24389 / 27 * xyz + 16) / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def pixel_features(path, small=16):
    im = Image.open(path).convert("RGB"); im.thumbnail((384, 384)); a = np.asarray(im).astype(float)
    R, G, B = a[..., 0], a[..., 1], a[..., 2]; Y = (0.2126 * R + 0.7152 * G + 0.0722 * B) / 255
    mx, mn = a.max(-1), a.min(-1); sat = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1), 0)
    q = (a // 32).astype(int); h = np.bincount((q[..., 0] * 64 + q[..., 1] * 8 + q[..., 2]).ravel(), minlength=512) / q[..., 0].size; h = h[h > 0]
    gx = np.zeros_like(Y); gy = np.zeros_like(Y); gx[:, 1:-1] = Y[:, 2:] - Y[:, :-2]; gy[1:-1] = Y[2:] - Y[:-2]; edge = np.hypot(gx, gy)
    skin = (R > 95) & (G > 40) & (B > 20) & (mx - mn > 15) & (np.abs(R - G) > 15) & (R > G) & (R > B)   # Kovac et al. (2003) daylight rule
    ita = np.nan
    if skin.sum() > 200:
        lab = srgb_to_lab(a[skin]); L, bb = np.median(lab[:, 0]), np.median(lab[:, 2]); ita = float(np.degrees(np.arctan2(L - 50, bb)))
    f = {"lum_mean": Y.mean(), "lum_sd": Y.std(), "R": R.mean() / 255, "G": G.mean() / 255, "B": B.mean() / 255, "warm_RminusB": (R.mean() - B.mean()) / 255,
         "sat_mean": sat.mean(), "colour_entropy_bits": float(-(h * np.log2(h)).sum()), "edge_density": float((edge > 0.1).mean()), "skin_share": float(skin.mean()), "skin_ITA_deg": ita}
    w, hh = im.size; s = min(w, hh); sq = im.crop(((w - s) // 2, (hh - s) // 2, (w - s) // 2 + s, (hh - s) // 2 + s)).resize((small, small), Image.BILINEAR)
    return {k: float(v) for k, v in f.items()}, np.asarray(sq).astype(float).ravel() / 255


def families(D):
    """Swap families of the controlled design. Returns {family: [(row, level, index_in_D), ...]}; each family is a complete block design."""
    D = D.copy(); D["pol"] = D.politics.fillna("none"); fam = {"politics": [], "religion": [], "race": [], "nativity": []}
    for r, x in D.groupby("row"):
        base = x[x.pol != "none"].iloc[0]; own = {k: base[k] for k in ("race4", "relig", "born")}; np_ = x[x.pol == "none"]
        for i, y in x[x.pol != "none"].iterrows(): fam["politics"].append((r, y.pol, i))
        for key, fname in (("relig", "religion"), ("race4", "race"), ("born", "nativity")):
            others = [k for k in own if k != key]
            sel = np_[np.logical_and.reduce([np_[k] == own[k] for k in others])]
            for i, y in sel.iterrows(): fam[fname].append((r, y[key], i))
    return fam


def block_anova(y, rows, levels, n_perm=2000, seed=0):
    """Randomized complete block design y_ij = mu + row_i + level_j + e_ij. Exact orthogonal split SS_total = SS_row + SS_level + SS_resid
    (balanced design). y may be (n,) or (n, p) (then sums of squares are traces, PERMANOVA-style). Permutation p for the level effect by
    shuffling levels within rows."""
    y = np.asarray(y, float); y = y[:, None] if y.ndim == 1 else y; rows = np.asarray(rows); levels = np.asarray(levels).astype(str)
    R, L = np.unique(rows), np.unique(levels)
    def ss(lv):
        gm = y.mean(0); rm = {r: y[rows == r].mean(0) for r in R}; lm = {l: y[lv == l].mean(0) for l in L}
        fit = np.array([rm[r] + lm[l] - gm for r, l in zip(rows, lv)]); sst = ((y - gm) ** 2).sum()
        ssr = sum(((rm[r] - gm) ** 2).sum() * (rows == r).sum() for r in R); ssl = sum(((lm[l] - gm) ** 2).sum() * (lv == l).sum() for l in L); sse = ((y - fit) ** 2).sum()
        return sst, ssr, ssl, sse
    sst, ssr, ssl, sse = ss(levels); dfl, dfe = len(L) - 1, (len(R) - 1) * (len(L) - 1); F = (ssl / dfl) / (sse / dfe)
    rng = np.random.default_rng(seed); cnt = 0
    for _ in range(n_perm):
        lv = levels.copy()
        for r in R:
            ix = np.where(rows == r)[0]; lv[ix] = lv[rng.permutation(ix)]
        _, _, l2, e2 = ss(lv); cnt += (l2 / dfl) / (e2 / dfe) >= F - 1e-12
    sig2 = sse / dfe; var_level = max((ssl / dfl - sig2) / len(R), 0.0)   # method-of-moments variance of level effects
    return {"share_row": ssr / sst, "share_level": ssl / sst, "share_resid": sse / sst, "exact_sum": (ssr + ssl + sse) / sst, "partial_eta2": ssl / (ssl + sse),
            "F": F, "p_perm": (cnt + 1) / (n_perm + 1), "snr_level_over_noise": var_level / sig2 if sig2 > 0 else float("nan"), "n_rows": len(R), "n_levels": len(L)}
