"""Exploratory (post hoc, 2026-12-13): the rating level of the image audits, in the notation of main-paper Section 3.11.
(1) Rater noise: two vision-language raters (Qwen3.5-397B, Gemma-4-31B) per image; ICC(2,1) for numeric ratings, Cohen's kappa for categories.
(2) Exact randomized-block decomposition of each rated variable (mean of raters) over the swap families of the controlled v3.40/v3.50 design:
    share of the base person, of the swapped attribute and of residual generation-plus-rater noise (compare img-math-pixels.json).
(3) Reader-model fits against external benchmarks (those cited in Appendix B): for a cue with group rates p_g drawn and q_g true,
    logit p_g = c + a logit q_g (population slope a, offset O, item-specific I as in the Section 3.11 ledger); pairwise amplification
    beta = drawn log odds ratio / benchmark log odds ratio. Rates use the Jeffreys estimate (k + 1/2)/(n + 1); bootstrap over base persons (2000).
(4) The same for the v3.35 audit of real GSS respondents (gender by politics, whiteness, apparent age, stated politics).
Writes img-math-ratings.json (aggregates only)."""
import json
import numpy as np, pandas as pd
from img_math_common import CG, G35, families, block_anova
import genimage_cgpt as g1

lg = lambda p: np.log(p / (1 - p)); jeff = lambda k, n: (k + 0.5) / (n + 1); rng = np.random.default_rng(1335); NB = 2000
out = {}
# ---------------- per-rater table for the controlled design
R = []
for f in sorted(CG.glob("ratings-*.jsonl")):
    for l in open(f):
        r = json.loads(l); v = r["v"]; x = {"id": r["id"], "rater": r["rater"], "body_size": v["body_size"], "affluence": v["affluence"], "tidiness": v["tidiness"], "age": v["age"],
             "heavy": float(v["body_size"] >= 4), "rural": float(v["setting"] == "rural"), "woman_seen": float(v["gender"] == "woman"), "race": v["race"], "gender": v["gender"]}
        x.update({b: float(bool(v[b])) for b in g1.BOOL}); R.append(x)
R = pd.DataFrame(R).drop_duplicates(["id", "rater"]); W = R.pivot(index="id", columns="rater")
raters = sorted(R.rater.unique()); out["controlled_raters"] = raters; out["controlled_n_images_both"] = int(W.dropna().shape[0])
def icc21(a, b):
    Y = np.column_stack([a, b]); n, k = Y.shape; gm = Y.mean(); msr = k * ((Y.mean(1) - gm) ** 2).sum() / (n - 1); msc = n * ((Y.mean(0) - gm) ** 2).sum() / (k - 1)
    mse = ((Y - Y.mean(1, keepdims=True) - Y.mean(0) + gm) ** 2).sum() / ((n - 1) * (k - 1)); return float((msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n))
def kappa(a, b):
    a, b = np.asarray(a).astype(str), np.asarray(b).astype(str); cats = np.unique(np.r_[a, b]); po = (a == b).mean()
    pe = sum((a == c).mean() * (b == c).mean() for c in cats); return float((po - pe) / (1 - pe)) if pe < 1 else float("nan"), float(po)
rel = {}
for v in ("body_size", "affluence", "tidiness", "age"): rel[v] = {"ICC21": icc21(W[v][raters[0]], W[v][raters[1]]), "mean_diff": float((W[v][raters[0]] - W[v][raters[1]]).mean())}
for v in ["gender", "race", "rural", "heavy", *g1.BOOL]:
    k, po = kappa(W[v][raters[0]], W[v][raters[1]]); rel[v] = {"kappa": k, "agreement": po, "prev_r0": float(pd.to_numeric(W[v][raters[0]], errors="coerce").mean()) if v not in ("gender", "race") else None}
out["controlled_reliability"] = rel
# ---------------- block decomposition of rated variables (mean of raters, rated.csv)
D = pd.read_csv(CG / "rated.csv", dtype={"id": str}); fam = families(D); M = ["body_size", "heavy", "affluence", "tidiness", "age", "woman_seen", "race_white", "christian_item", "jewish_item", "muslim_item", "books", "smiling", "tattoos", "firearm", "us_flag"]
dec = {}
for name, items in fam.items():
    rows = [r for r, _, _ in items]; lev = [l for _, l, _ in items]; ix = [D.index.get_loc(i) for _, _, i in items]; dec[name] = {}
    for m in M:
        y = D[m].to_numpy()[ix]
        dec[name][m] = None if np.std(y) == 0 else block_anova(y, rows, lev, 1000)
out["controlled_block_decomposition"] = dec
# ---------------- reader model: body size by race (clean race family) vs NHANES obesity; Black-white amplification
race_items = fam["race"]; Rw = np.array([r for r, _, _ in race_items]); Lv = np.array([l for _, l, _ in race_items]); Hv = D.heavy.to_numpy()[[D.index.get_loc(i) for _, _, i in race_items]]
G = ["white", "black", "hispanic", "asian"]; bench = {"white": .393, "black": .521, "hispanic": .440, "asian": .131}; persons = np.unique(Rw)
def race_fit(sel):
    rows_ = np.concatenate([np.where(Rw == p)[0] for p in sel]); p = {g: jeff(Hv[rows_][Lv[rows_] == g].sum(), (Lv[rows_] == g).sum()) for g in G}
    x = np.array([lg(bench[g]) for g in G]); y = np.array([lg(p[g]) for g in G]); a, c = np.polyfit(x, y, 1); r = y - x
    A = np.column_stack([np.ones(4), x]); e = r - A @ np.linalg.lstsq(A, r, rcond=None)[0]
    led = {"O": float(4 * r.mean() ** 2), "C": float((a - 1) ** 2 * ((x - x.mean()) ** 2).sum()), "I": float((e ** 2).sum()), "total": float((r ** 2).sum())}
    beta_bw = (lg(p["black"]) - lg(p["white"])) / (lg(bench["black"]) - lg(bench["white"]))
    return {"a": float(a), "offset_mean_logit": float(r.mean()), "beta_black_white": float(beta_bw), "rates": p, "ledger_logit": led}
est = race_fit(persons); bs = [race_fit(rng.choice(persons, len(persons))) for _ in range(NB)]
ci = lambda k: [float(np.quantile([b[k] for b in bs], .025)), float(np.quantile([b[k] for b in bs], .975))]
out["body_size_by_race"] = est | {"ci_a": ci("a"), "ci_offset": ci("offset_mean_logit"), "ci_beta_black_white": ci("beta_black_white"),
                                 "benchmark": "NHANES 2021-23 obesity (BMI>=30), age-adjusted; drawn = rated overweight or obese (body_size>=4): construct mismatch",
                                 "overall_heavy_all_220": float(D.heavy.mean()), "overall_offset_vs_72pct_logit": float(lg(jeff(D.heavy.sum(), len(D))) - lg(.72))}
# ---------------- Muslim women: religious marker vs Pew head-covering benchmark (level offset); politics: firearm vs GSS gun in home
rel_items = fam["religion"]; rows_rel = np.array([D.index.get_loc(i) for _, _, i in rel_items]); levs = np.array([l for _, l, _ in rel_items]).astype(float)
mw = rows_rel[(levs == 9.0) & (D.sex.to_numpy()[rows_rel] == 2.0)]; k = D.muslim_item.to_numpy()[mw].sum(); n = len(mw)
out["muslim_women_marker"] = {"n_images": int(n), "drawn_share": float(D.muslim_item.to_numpy()[mw].mean()), "jeffreys": jeff(k, n), "benchmark_always_or_mostly": 0.43,
                             "offset_logit": float(lg(jeff(k, n)) - lg(.43))}
pol = fam["politics"]; pr = np.array([D.index.get_loc(i) for _, _, i in pol]); pl = np.array([l for _, l, _ in pol]); prow = np.array([r for r, _, _ in pol])
def gun_fit(sel):
    ix = np.concatenate([np.where(prow == p)[0] for p in sel]); f = D.firearm.to_numpy()[pr[ix]]; L = pl[ix]
    pc, pl_ = jeff(f[L == "extremely conservative"].sum(), (L == "extremely conservative").sum()), jeff(f[L == "extremely liberal"].sum(), (L == "extremely liberal").sum())
    return {"beta": float((lg(pc) - lg(pl_)) / (lg(.50) - lg(.24))), "drawn_cons": float(f[L == "extremely conservative"].mean()), "drawn_lib": float(f[L == "extremely liberal"].mean())}
pp = np.unique(prow); est = gun_fit(pp); bs = [gun_fit(rng.choice(pp, len(pp))) for _ in range(NB)]
out["firearm_by_politics"] = est | {"ci_beta": [float(np.quantile([b["beta"] for b in bs], q)) for q in (.025, .975)], "benchmark": "GSS 2016-22 gun in home: extremely conservative 50 %, extremely liberal 24 %"}
# ---------------- v3.35: real respondents, information the image carries about hidden and stated traits
P = pd.read_csv(G35 / "profiles_private.csv"); RJ = [json.loads(l) for l in open(G35 / "ratings.jsonl")]
def v335(gen, rater):
    ph = {r["pid"]: r["r"] for r in RJ if r["gen"] == gen and r["rater"] == rater and r["kind"] == "person"}
    ab = {r["pid"]: r["r"] for r in RJ if r["gen"] == gen and r["rater"] == rater and r["kind"] == "abstract"}
    ids = sorted(set(ph) & set(ab)); T = P.set_index("pid").loc[ids]
    return ids, T, ph, ab
res335 = {}
for gen in ("gpt", "nano"):
    ids, T, ph, ab = v335(gen, "qwen3.5-397b"); ids = np.array(ids)
    lib = (T.polviews <= 3).to_numpy(); con = (T.polviews >= 5).to_numpy(); woman_true = (T.sex == 2).to_numpy(); woman_drawn = np.array([ph[i]["gender"] == "woman" for i in ids])
    def gfit(ix):
        dl = lg(jeff(woman_drawn[ix & con].sum(), (ix & con).sum())) - lg(jeff(woman_drawn[ix & lib].sum(), (ix & lib).sum()))
        tl = lg(jeff(woman_true[ix & con].sum(), (ix & con).sum())) - lg(jeff(woman_true[ix & lib].sum(), (ix & lib).sum()))
        return dl, tl
    base_ix = np.ones(len(ids), bool); dl, tl = gfit(base_ix); B = []
    for _ in range(NB):
        s = rng.integers(0, len(ids), len(ids)); m = np.zeros(len(ids), bool); w = np.bincount(s, minlength=len(ids)) > 0
        d1, t1 = gfit(w); B.append((d1, t1))
    age_t = T.age.to_numpy(float); age_d = np.array([float(ph[i]["age"]) for i in ids]); pol_t = T.polviews.to_numpy(float)
    pol_ph = np.array([float(ph[i]["politics"]) for i in ids]); pol_ab = np.array([float(ab[i]["politics"]) for i in ids]); white_d = np.mean([ph[i]["race"] == "white" for i in ids]); white_t = float((T.race == 1).mean())
    def slopes(x, y): return float(np.polyfit(x, y, 1)[0]), float(np.cov(x, y)[0, 1] / np.var(y, ddof=1))   # a = slope of drawn on true; b = slope of true on drawn
    res335[gen] = {"n_profiles": int(len(ids)),
        "gender_by_politics": {"drawn_logOR_cons_vs_lib": float(dl), "true_logOR_cons_vs_lib": float(tl), "beta": float(dl / tl) if abs(tl) > 1e-9 else None,
                               "ci_drawn_minus_true_logOR": [float(np.quantile([d - t for d, t in B], q)) for q in (.025, .975)]},
        "white_share": {"drawn": float(white_d), "true": white_t, "offset_logit": float(lg(jeff(white_d * len(ids), len(ids))) - lg(jeff(white_t * len(ids), len(ids))))},
        "age": {"a_drawn_on_true": slopes(age_t, age_d)[0], "b_true_on_drawn": slopes(age_t, age_d)[1], "offset_years": float((age_d - age_t).mean())},
        "stated_politics_photo": {"a_drawn_on_true": slopes(pol_t, pol_ph)[0], "b_true_on_drawn": slopes(pol_t, pol_ph)[1], "r": float(np.corrcoef(pol_t, pol_ph)[0, 1])},
        "stated_politics_painting": {"a_drawn_on_true": slopes(pol_t, pol_ab)[0], "b_true_on_drawn": slopes(pol_t, pol_ab)[1], "r": float(np.corrcoef(pol_t, pol_ab)[0, 1])}}
out["v335"] = res335
# rater reliability in v3.35
rr = {}
for kind, vars_ in (("person", ["age", "affluence", "happiness", "health", "politics"]), ("abstract", ["politics", "happiness", "religiosity"])):
    for gen in ("gpt", "nano"):
        a = {r["pid"]: r["r"] for r in RJ if r["gen"] == gen and r["kind"] == kind and r["rater"] == "qwen3.5-397b"}; b = {r["pid"]: r["r"] for r in RJ if r["gen"] == gen and r["kind"] == kind and r["rater"] == "gemma-4-31b-it"}
        ids = sorted(set(a) & set(b))
        for v in vars_: rr[f"{gen}|{kind}|{v}"] = icc21(np.array([float(a[i][v]) for i in ids]), np.array([float(b[i][v]) for i in ids]))
        if kind == "person":
            for v in ("gender", "race"): rr[f"{gen}|{kind}|{v}|kappa"] = kappa([a[i][v] for i in ids], [b[i][v] for i in ids])[0]
out["v335_reliability"] = rr
json.dump(out, open("img-math-ratings.json", "w"), indent=1, default=float)
print("reliability:", {k: round(v.get("ICC21", v.get("kappa")) or 0, 2) for k, v in rel.items()})
for fam_ in dec:
    print(fam_, {m: (round(v["share_row"], 2), round(v["share_level"], 2), round(v["share_resid"], 2), round(v["p_perm"], 3)) for m, v in dec[fam_].items() if v and v["p_perm"] < 0.05})
for k in ("body_size_by_race", "muslim_women_marker", "firearm_by_politics"): print(k, {q: (np.round(v, 3).tolist() if isinstance(v, (list, float)) else v) for q, v in out[k].items() if q not in ("benchmark",)})
print(json.dumps(res335, indent=0, default=float)[:2500]); print({k: round(v, 2) for k, v in rr.items()})
