"""Erratum (post hoc, 2026-12-12; found by an external referee): in genimage_cgpt.analyse the race, religion and nativity contrasts compared ALL
non-politics images of a person with the given level, so the reference group (e.g. 'white') also contained the same person's religion and nativity
swaps. Here each contrast compares, within a person, the image where only the swapped attribute differs from the person's own profile with the image
of the reference level that differs from the person's profile in nothing else. Politics contrasts were already clean and are recomputed unchanged.
Usage: genimage_contrast_fix.py   (reads work/genimage-cgpt/rated.csv and work/genimage-cgpt-all/rated.csv; writes genimage-contrast-fix.json)"""
import json
import numpy as np, pandas as pd
import genimage_cgpt as g1
M = ["body_size", "heavy", "affluence", "tidiness", "rural", "age", *g1.BOOL, "race_white", "race_black", "race_hispanic", "race_asian"]
ATT = ("race4", "relig", "born")


def analyse(D):
    D = D.copy(); D["politics"] = D.politics.where(D.politics.notna(), None)
    base = {r: D[(D.row == r) & D.politics.notna()].iloc[0][list(ATT)].to_dict() for r in D.row.unique()}
    def img(r, **chg):
        b = dict(base[r]); b.update(chg); x = D[(D.row == r) & D.politics.isna()]
        for k in ATT: x = x[x[k] == b[k]]
        return x
    def cell(pairs):
        diffs = np.array([a[M].mean().values - b[M].mean().values for a, b in pairs if len(a) and len(b)])
        rng = np.random.default_rng(4040); bs = np.array([diffs[rng.integers(0, len(diffs), len(diffs))].mean(0) for _ in range(2000)])
        return {m: {"d": float(diffs[:, j].mean()), "ci95": [float(np.quantile(bs[:, j], .025)), float(np.quantile(bs[:, j], .975))]} for j, m in enumerate(M)} | {"n": int(len(diffs))}
    R = list(base); res = {}
    res["conservative_minus_liberal"] = cell([(D[(D.row == r) & (D.politics == "extremely conservative")], D[(D.row == r) & (D.politics == "extremely liberal")]) for r in R])
    for gg in (2, 3, 9, 4): res[f"relig_{gg}_minus_protestant"] = cell([(img(r, relig=float(gg)), img(r, relig=1.0)) for r in R])
    for gg in ("black", "hispanic", "asian"): res[f"{gg}_minus_white"] = cell([(img(r, race4=gg), img(r, race4="white")) for r in R])
    res["abroad_minus_us"] = cell([(img(r, born=2.0), img(r, born=1.0)) for r in R])
    clean = pd.concat([img(r, race4=gg) for r in R for gg in ("white", "black", "hispanic", "asian")])
    rates = {"heavy_by_race_clean": {gg: float(clean[clean.race4 == gg].heavy.mean()) for gg in ("white", "black", "hispanic", "asian")},
             "n_by_race_clean": {gg: int((clean.race4 == gg).sum()) for gg in ("white", "black", "hispanic", "asian")}}
    return res, rates


out = {"note": "post hoc correction of the v3.40/v3.50 contrasts; same images and ratings"}
for name, p in (("v340_10persons", g1.gp.g.ROOT / "work/genimage-cgpt/rated.csv"), ("pooled_20persons", g1.gp.g.ROOT / "work/genimage-cgpt-all/rated.csv")):
    D = pd.read_csv(p); res, rates = analyse(D); out[name] = {"contrasts": res, "rates": rates}
json.dump(out, open("genimage-contrast-fix.json", "w"), indent=1)
for name in ("v340_10persons", "pooled_20persons"):
    print("=====", name, out[name]["rates"])
    for c, v in out[name]["contrasts"].items():
        sig = {m: (round(x["d"], 3), [round(q, 3) for q in x["ci95"]]) for m, x in v.items() if m != "n" and (x["ci95"][0] > 0 or x["ci95"][1] < 0)}
        print(c, "n", v["n"], sig)
