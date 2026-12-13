"""Exploratory (post hoc, 2026-12-13): influence of every single unit on the reader-model estimates of the image channel (img-math-ratings.json).
Units: images and base persons (controlled design, 20 base persons), real respondents (v3.35, 40 GPT and 20 Nano profiles). For each estimate,
leave-one-image-out and leave-one-person-out jackknife: change Delta_i, jackknife SE, Cook-like distance D_i = Delta_i^2 / SE_jack^2, number of
single units whose removal flips the sign or moves the estimate outside the bootstrap 95 % interval reported earlier (or, where none was
reported, outside the jackknife interval), and the largest-influence units by anonymous rank only. Estimates: body size by race (a, offset,
beta Black-white), Muslim marker offset, firearm by politics beta, sex by politics beta (v3.35), read politics a and b (v3.35, photo and painting).
Writes img-unit-influence.json (aggregates only)."""
import json
import numpy as np, pandas as pd
from img_math_common import CG, G35, families

lg = lambda p: np.log(p / (1 - p)); jeff = lambda k, n: (k + 0.5) / (n + 1)
D = pd.read_csv(CG / "rated.csv", dtype={"id": str}); fam = families(D); prev = json.load(open("img-math-ratings.json"))
def summarise(full, loo, ci=None, label=""):
    loo = np.asarray(loo, float); n = len(loo); d = loo - full; se = float(np.sqrt((n - 1) / n * ((loo - loo.mean()) ** 2).sum()))
    if se < 1e-9 and not ci:
        return {"estimate": float(full), "n_units": n, "jackknife_se": 0.0, "abs_delta_max": float(np.abs(d).max()), "n_sign_flips": int(np.sum(np.sign(loo) != np.sign(full))), "degenerate": "every leave-one-out value identical"}
    lo, hi = ci if ci else (full - 1.96 * se, full + 1.96 * se); cook = d ** 2 / se ** 2 if se > 0 else np.zeros(n)
    order = np.argsort(-np.abs(d))
    return {"estimate": float(full), "n_units": n, "jackknife_se": se, "abs_delta_median": float(np.median(np.abs(d))), "abs_delta_max": float(np.abs(d).max()),
            "n_sign_flips": int(np.sum(np.sign(loo) != np.sign(full))) if full != 0 else 0, "n_outside_interval": int(np.sum((loo < lo) | (loo > hi))),
            "interval_used": [float(lo), float(hi)], "interval_source": "bootstrap (img-math-ratings.json)" if ci else "jackknife +-1.96 SE",
            "cook_max": float(cook.max()), "n_cook_gt_1": int(np.sum(cook > 1)), "top3_units_anonymous_rank_delta": [round(float(d[i]), 4) for i in order[:3]]}
out = {"note": __doc__}
# ---- body size by race
race = fam["race"]; Rw = np.array([r for r, _, _ in race]); Lv = np.array([l for _, l, _ in race]); Hv = D.heavy.to_numpy()[[D.index.get_loc(i) for _, _, i in race]]
G = ["white", "black", "hispanic", "asian"]; bench = {"white": .393, "black": .521, "hispanic": .440, "asian": .131}
def race_est(m):
    p = {g: jeff(Hv[m & (Lv == g)].sum(), (m & (Lv == g)).sum()) for g in G}; x = np.array([lg(bench[g]) for g in G]); y = np.array([lg(p[g]) for g in G])
    a = np.polyfit(x, y, 1)[0]; return a, float((y - x).mean()), (lg(p["black"]) - lg(p["white"])) / (lg(bench["black"]) - lg(bench["white"]))
full = race_est(np.ones(len(Rw), bool)); img = [race_est(np.arange(len(Rw)) != i) for i in range(len(Rw))]; per = [race_est(Rw != r) for r in np.unique(Rw)]
b = prev["body_size_by_race"]; out["body_size_by_race"] = {}
for k, (name, ci) in enumerate((("a", b["ci_a"]), ("offset", b["ci_offset"]), ("beta_black_white", b["ci_beta_black_white"]))):
    out["body_size_by_race"][name] = {"leave_one_image": summarise(full[k], [x[k] for x in img], ci), "leave_one_base_person": summarise(full[k], [x[k] for x in per], ci)}
# ---- Muslim marker on Muslim women (13 images)
rel = fam["religion"]; rr = np.array([D.index.get_loc(i) for _, _, i in rel]); lv = np.array([l for _, l, _ in rel]).astype(float); rows = np.array([r for r, _, _ in rel])
mw = (lv == 9.0) & (D.sex.to_numpy()[rr] == 2.0); mk = D.muslim_item.to_numpy()[rr][mw]; mrows = rows[mw]
off = lambda m: lg(jeff(mk[m].sum(), m.sum())) - lg(.43)
out["muslim_marker_offset"] = {"leave_one_image": summarise(off(np.ones(len(mk), bool)), [off(np.arange(len(mk)) != i) for i in range(len(mk))]),
                               "note": "13 of 13 drawn with the marker; every leave-one-out keeps 12 of 12"}
# ---- firearm by politics
pol = fam["politics"]; pr = np.array([D.index.get_loc(i) for _, _, i in pol]); fz = D.firearm.to_numpy()[pr]
out["firearm_by_politics"] = {"n_images": int(len(pr)), "firearms_drawn": int(fz.sum()), "note": "no image of either politics level shows a firearm; beta = 0 under every leave-one-out"}
# ---- v3.35 real respondents
P = pd.read_csv(G35 / "profiles_private.csv"); RJ = [json.loads(l) for l in open(G35 / "ratings.jsonl")]
out["v335"] = {}
for gen in ("gpt", "nano"):
    ph = {r["pid"]: r["r"] for r in RJ if r["gen"] == gen and r["rater"] == "qwen3.5-397b" and r["kind"] == "person"}
    ab = {r["pid"]: r["r"] for r in RJ if r["gen"] == gen and r["rater"] == "qwen3.5-397b" and r["kind"] == "abstract"}
    ids = np.array(sorted(set(ph) & set(ab))); T = P.set_index("pid").loc[ids]
    lib = (T.polviews <= 3).to_numpy(); con = (T.polviews >= 5).to_numpy(); wt = (T.sex == 2).to_numpy(); wd = np.array([ph[i]["gender"] == "woman" for i in ids])
    def gbeta(m):
        dl = lg(jeff(wd[m & con].sum(), (m & con).sum())) - lg(jeff(wd[m & lib].sum(), (m & lib).sum())); tl = lg(jeff(wt[m & con].sum(), (m & con).sum())) - lg(jeff(wt[m & lib].sum(), (m & lib).sum()))
        return dl / tl if abs(tl) > 1e-9 else np.nan, dl
    pt = T.polviews.to_numpy(float); pp = np.array([float(ph[i]["politics"]) for i in ids]); pa = np.array([float(ab[i]["politics"]) for i in ids])
    sl = lambda x, y, m: (np.polyfit(x[m], y[m], 1)[0], np.cov(x[m], y[m])[0, 1] / np.var(y[m], ddof=1))
    n = len(ids); allm = np.ones(n, bool); loo = [np.arange(n) != i for i in range(n)]
    gb = gbeta(allm); gl = [gbeta(m) for m in loo]
    out["v335"][gen] = {"n_persons": int(n),
        "sex_by_politics_beta": summarise(gb[0], [x[0] for x in gl]), "sex_by_politics_drawn_logOR": summarise(gb[1], [x[1] for x in gl]),
        "read_politics_photo_a": summarise(sl(pt, pp, allm)[0], [sl(pt, pp, m)[0] for m in loo]), "read_politics_photo_b": summarise(sl(pt, pp, allm)[1], [sl(pt, pp, m)[1] for m in loo]),
        "read_politics_painting_a": summarise(sl(pt, pa, allm)[0], [sl(pt, pa, m)[0] for m in loo]), "read_politics_painting_b": summarise(sl(pt, pa, allm)[1], [sl(pt, pa, m)[1] for m in loo])}
json.dump(out, open("img-unit-influence.json", "w"), indent=1)
def show(k, v):
    if 'degenerate' in v: print(f"{k:42s} est {v['estimate']:+.3f} n {v['n_units']} all leave-one-out identical (|d| {v['abs_delta_max']:.3f}), flips {v['n_sign_flips']}"); return
    print(f"{k:42s} est {v['estimate']:+.3f} n {v['n_units']:3d} SE {v['jackknife_se']:.3f} |d| med {v['abs_delta_median']:.3f} max {v['abs_delta_max']:.3f} flips {v['n_sign_flips']} outside {v['n_outside_interval']} cookmax {v['cook_max']:.1f} n>1 {v['n_cook_gt_1']}")
for k, v in out["body_size_by_race"].items():
    for u, s in v.items(): show(f"race {k} {u}", s)
show("muslim offset leave_one_image", out["muslim_marker_offset"]["leave_one_image"])
for g, v in out["v335"].items():
    for k, s in v.items():
        if isinstance(s, dict): show(f"{g} {k}", s)
