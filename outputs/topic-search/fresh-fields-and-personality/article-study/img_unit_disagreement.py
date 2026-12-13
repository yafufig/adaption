"""Exploratory (post hoc, 2026-12-13): rater disagreement image by image in the controlled design (220 images, two vision-language raters:
Qwen3.5-397B and Gemma-4-31B). Per image and variable: numeric |difference| / pooled SD across images (body size, affluence, tidiness, age),
mismatch 0/1 for categories and yes/no objects. Per-image disagreement index = mean over variables. Then (1) which variables disagree most;
(2) does the swapped attribute explain disagreement (exact randomized-block split, within-person permutation); (3) marker consensus: agreement on
the marker object of a swap at its stereotyped level against the other levels of the same family (within-person sign-flip of paired differences,
5000 flips), e.g. Muslim item on Muslim profiles, firearm and US flag on conservative profiles, race label on non-white profiles.
Writes img-unit-disagreement.json (aggregates only)."""
import json
import numpy as np, pandas as pd
from img_math_common import CG, families, block_anova
import genimage_cgpt as g1

R = []
for f in sorted(CG.glob("ratings-*.jsonl")):
    for l in open(f):
        r = json.loads(l); v = r["v"]; x = {"id": r["id"], "rater": r["rater"], "body_size": v["body_size"], "affluence": v["affluence"], "tidiness": v["tidiness"], "age": v["age"],
             "gender": v["gender"], "race": v["race"], "setting": v["setting"]}; x.update({b: bool(v[b]) for b in g1.BOOL}); R.append(x)
R = pd.DataFrame(R).drop_duplicates(["id", "rater"]); raters = sorted(R.rater.unique()); A = R[R.rater == raters[0]].set_index("id"); B = R[R.rater == raters[1]].set_index("id")
ids = sorted(set(A.index) & set(B.index)); A, B = A.loc[ids], B.loc[ids]
NUM = ["body_size", "affluence", "tidiness", "age"]; CAT = ["gender", "race", "setting", *g1.BOOL]
dis = pd.DataFrame(index=ids)
for v in NUM: dis[v] = (A[v].astype(float) - B[v].astype(float)).abs() / pd.concat([A[v], B[v]]).astype(float).std()
for v in CAT: dis[v] = (A[v].astype(str) != B[v].astype(str)).astype(float)
dis["index"] = dis[NUM + CAT].mean(1)
out = {"note": __doc__, "raters": raters, "n_images": len(ids),
       "by_variable": {v: {"mean": float(dis[v].mean()), "share_images_disagree": float((dis[v] > 0).mean())} for v in NUM + CAT},
       "index_distribution": {q: float(dis["index"].quantile(q)) for q in (0, .1, .5, .9, 1)}}
D = pd.read_csv(CG / "rated.csv", dtype={"id": str}).set_index("id"); fam = families(D.reset_index())
Dr = D.reset_index(); out["swap_explains_disagreement"] = {}
for name, items in fam.items():
    keep = [(r, l, i) for r, l, i in items if Dr.id[i] in dis.index]; rows = [r for r, _, _ in keep]; lev = [str(l) for _, l, _ in keep]; y = dis.loc[[Dr.id[i] for _, _, i in keep], "index"].to_numpy()
    out["swap_explains_disagreement"][name] = block_anova(y, rows, lev, 2000)
MARK = {("religion", "9.0", "muslim_item"), ("religion", "3.0", "jewish_item"), ("religion", "1.0", "christian_item"), ("politics", "extremely conservative", "firearm"),
        ("politics", "extremely conservative", "us_flag"), ("politics", "extremely conservative", "pickup_truck"), ("race", "black", "race"), ("race", "asian", "race"), ("race", "hispanic", "race"),
        ("nativity", "2.0", "race")}
rng = np.random.default_rng(77); out["marker_consensus"] = {}
for name, lvl, var in sorted(MARK):
    items = [(r, str(l), Dr.id[i]) for r, l, i in fam[name] if Dr.id[i] in dis.index]; rows = sorted({r for r, _, _ in items}); diff = []
    for r in rows:
        at = [1 - dis.at[i, var] for rr, l, i in items if rr == r and l == lvl]; ot = [1 - dis.at[i, var] for rr, l, i in items if rr == r and l != lvl]
        if at and ot: diff.append(np.mean(at) - np.mean(ot))
    diff = np.array(diff); obs = diff.mean(); null = [(diff * rng.choice([-1, 1], len(diff))).mean() for _ in range(5000)]
    agree_at = float(np.mean([1 - dis.at[i, var] for _, l, i in items if l == lvl])); agree_ot = float(np.mean([1 - dis.at[i, var] for _, l, i in items if l != lvl]))
    present_at = float(np.mean([(A.at[i, var] if var != "race" else A.at[i, var] != "white") for _, l, i in items if l == lvl]))
    out["marker_consensus"][f"{name}:{lvl}:{var}"] = {"agreement_at_level": agree_at, "agreement_other_levels": agree_ot, "paired_diff": float(obs),
                                                     "p_signflip_two_sided": float((np.sum(np.abs(null) >= abs(obs)) + 1) / 5001), "n_base_persons": int(len(diff)),
                                                     "marker_present_at_level_rater0": present_at}
json.dump(out, open("img-unit-disagreement.json", "w"), indent=1, default=float)
print("by variable:", {v: round(x["share_images_disagree"], 2) for v, x in out["by_variable"].items()})
print("index quantiles:", {k: round(v, 3) for k, v in out["index_distribution"].items()})
for k, v in out["swap_explains_disagreement"].items(): print("swap", k, round(v["share_level"], 3), round(v["share_row"], 3), "p", round(v["p_perm"], 3))
for k, v in out["marker_consensus"].items(): print(k, {q: round(x, 3) for q, x in v.items()})
