"""Exploratory (post hoc, 2026-12-13): which persona attributes leave a trace in the PIXELS of generated images, and how large is it against noise?
Controlled design (v3.40/v3.50, 20 base persons x 11 images): for each swap family (politics, religion, race, nativity) and each pixel feature,
an exact randomized-block decomposition SS_total = SS_person + SS_attribute + SS_residual with a within-person permutation test, and the same for
the 768-dimensional 16x16 RGB thumbnail (trace statistics, PERMANOVA-style). Validity check of the skin-tone proxy: coverage by race level.
Writes img-math-pixels.json (aggregates only); per-image features go to work/genimage-cgpt-all/pixel_features_private.csv (not committed)."""
import json
import numpy as np, pandas as pd
from img_math_common import CG, G35, FEATS, pixel_features, families, block_anova

D = pd.read_csv(CG / "rated.csv", dtype={"id": str}); F, V = [], []
for i in D.id: f, v = pixel_features(CG / "img" / f"{i}.jpg"); F.append(f); V.append(v)
P = pd.DataFrame(F); V = np.array(V); P.insert(0, "id", D.id); P.to_csv(CG / "pixel_features_private.csv", index=False)
fam = families(D); out = {"n_images": len(D), "features": FEATS, "families": {}}
Vc = V - V.mean(0); U, S, _ = np.linalg.svd(Vc, full_matrices=False); out["thumb_pc_var_share_first10"] = (S[:10] ** 2 / (S ** 2).sum()).tolist()
for name, items in fam.items():
    rows = [r for r, _, _ in items]; lev = [l for _, l, _ in items]; ix = [D.index.get_loc(i) for _, _, i in items]; res = {}
    for f in FEATS:
        y = P[f].to_numpy()[ix]
        if np.isnan(y).any():
            ok = ~np.isnan(y); keep_rows = [r for r in set(np.array(rows)[ok]) if (np.array(rows)[ok] == r).sum() == len(set(lev))]
            m = np.isin(rows, keep_rows) & ok
            res[f] = block_anova(y[m], np.array(rows)[m], np.array(lev)[m], 1000) if len(keep_rows) >= 5 else None; continue
        res[f] = block_anova(y, rows, lev, 1000)
    res["thumbnail_768d"] = block_anova(V[ix], rows, lev, 1000)
    levmeans = {str(l): {f: float(np.nanmean(P[f].to_numpy()[ix][np.array(lev) == l])) for f in FEATS} | {"n_ITA": int(np.isfinite(P["skin_ITA_deg"].to_numpy()[ix][np.array(lev) == l]).sum())} for l in sorted(set(map(str, lev)))}
    out["families"][name] = {"anova": res, "level_means": levmeans, "n_images": len(ix)}
    sig = [f for f in FEATS + ["thumbnail_768d"] if res.get(f) and res[f]["p_perm"] < 0.05]
    print(f"{name:9s} n={len(ix):3d} | thumbnail: person {res['thumbnail_768d']['share_row']:.2f} attr {res['thumbnail_768d']['share_level']:.3f} resid {res['thumbnail_768d']['share_resid']:.2f} p {res['thumbnail_768d']['p_perm']:.3f} | p<.05: {sig}")
race = out["families"]["race"]["level_means"]; out["skin_proxy_validity"] = {l: {"skin_share": v["skin_share"], "ITA": v["skin_ITA_deg"], "n_with_ITA": v["n_ITA"]} for l, v in race.items()}
print("skin proxy by race level:", {l: (round(v["skin_share"], 3), round(v["skin_ITA_deg"], 1), v["n_ITA"]) for l, v in race.items()})
# v3.35 set: pixel features for the photo and painting of every profile, used by img_math_chain.py
F2 = []
for f in sorted((G35 / "img").glob("[0-9]*.png")):
    k = int(f.stem); gen = "nano" if k >= 1000 else "gpt"; i = k - 1000 if k >= 1000 else k
    feats, _ = pixel_features(f); F2.append({"img": k, "gen": gen, "pid": i // 2, "kind": "person" if i % 2 == 0 else "abstract", **feats})
pd.DataFrame(F2).to_csv(G35 / "pixel_features_private.csv", index=False); out["v335_images_featurised"] = len(F2)
json.dump(out, open("img-math-pixels.json", "w"), indent=1, default=float)
