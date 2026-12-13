"""Exploratory (post hoc, 2026-12-13): do language models answer like the America of earlier years? For each GSS block, compare each model's
marginal answer distribution per item (mean forecast over the 2024 test people) with the observed GSS marginal of every year 1972-2024 in which
the item was asked; report, per model, the year whose distribution is closest (mean total variation over the block's items, using only years
with all items), and the TV to 2024. Also the logit-scale compression slope (model share vs human 2024 share, per item and option).
Usage: staleness.py v333|v344|v346|v351|v352 (one block per process)."""
import json, sys
import numpy as np, pandas as pd
blk = sys.argv[1]
import tree_decomp_loader as L
Ms, H24, models = L.load(blk)
if blk in ("v333", "v344"):
    g = __import__("gss_v344").g if blk == "v344" else __import__("gss_v333"); items = g.TARGETS; Q = g.Q; DTA = g.DTA; mapc = {v: None for v in items}
elif blk == "v346":
    import gss_v346 as b; g = b.g; items = b.ITEMS; Q = {v: b.Q[v][:2] for v in items}; DTA = g.DTA; mapc = {v: b.Q[v][2] for v in items}
else:
    M = __import__("gss_v351" if blk == "v351" else "gss_v352"); b = M.b; g = b.g; items = b.ITEMS; Q = {v: b.Q[v][:2] for v in items}; DTA = g.DTA; mapc = {v: b.Q[v][2] for v in items}
d = pd.read_stata(DTA, columns=["year"] + list(items), convert_categoricals=False)
K = [len(Q[v][1]) for v in items]; years = sorted(d.year.unique()); byyear = {}
for y in years:
    s = d[d.year == y]; vec = []
    for v, k in zip(items, K):
        x = s[v].map(mapc[v]) if mapc[v] else s[v]; x = x[(x >= 1) & (x <= k)].astype(int)
        if len(x) < 100: vec = None; break
        vec.extend(np.bincount(x, minlength=k + 1)[1:] / len(x))
    if vec is not None: byyear[int(y)] = np.array(vec)
def tv(a, b):
    out, i = [], 0
    for k in K: out.append(0.5 * np.abs(a[i:i + k] - b[i:i + k]).sum()); i += k
    return float(np.mean(out))
lg = lambda p: np.log(np.clip(p, 1e-3, 1 - 1e-3) / (1 - np.clip(p, 1e-3, 1 - 1e-3)))
res = {"block": blk, "years_with_all_items": list(byyear), "models": {}}
for m in models:
    d_ = {y: tv(Ms[m], v) for y, v in byyear.items()}; best = min(d_, key=d_.get)
    res["models"][m] = {"closest_year": best, "tv_closest": d_[best], "tv_2024": d_.get(2024), "tv_by_year": d_, "logit_slope": float(np.polyfit(lg(H24), lg(Ms[m]), 1)[0])}
res["K"] = K; res["H24"] = H24.tolist(); res["by_year_vec"] = {str(y): v.tolist() for y, v in byyear.items()}; res["model_vec"] = {m: Ms[m].tolist() for m in models}
json.dump(res, open(f"staleness-{blk}.json", "w"), indent=1)
ys = [r["closest_year"] for r in res["models"].values()]
print(blk, "years available", list(byyear)[:3], "...", list(byyear)[-3:], "| closest years:", sorted(ys), "| median logit slope", round(float(np.median([r["logit_slope"] for r in res["models"].values()])), 2))
