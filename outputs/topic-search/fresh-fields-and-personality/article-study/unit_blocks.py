"""Post hoc (2026-12-13): unit-level analysis of every sealed opinion block and IPIP-NEO, one block per process.
Per item: level error L_j = sum_k (muF - muY)^2, per-item population slope a_j (1 + slope of the level error on muY over the item's options,
with intercept; options >= 3 only), polarisation (observed share of the modal option) and partisan gap (total variation between Democrats'
and Republicans' observed distributions; opinion blocks). Leave-one-item-out jackknife of the block-level a and beta (pooled ledger of
error_ledger.py) per model: jackknife SE and the largest single-item influence in SE units. Per person: exact contributions to the pooled
boldness B = sum_p [(DF - DY)^2 - (b DF - DY)^2] / n_j and structure deficit S = sum_p [(DY - b DF)^2 - (DY - bR DR)^2] / n_j (they sum to
the ledger terms), related to persona properties (party strength, ideology extremity, age, education; IPIP-NEO: history atypicality and
extremity) by Spearman correlation and standardized OLS with 500 person-bootstrap CIs. Aggregates only.
Usage: unit_blocks.py v333|v344|v346|v351|v352|v341|v353|v355|ipipneo"""
import json, sys
import numpy as np
from scipy.stats import spearmanr
blk = sys.argv[1]
EXCL = ("COH", "P1", "mean4", "ensemble9", "ensemble", "RIDGE400")
if blk == "v355":
    import anes_v355 as M, anes_v341 as a
    z = np.load(M.W / "forecasts.npz"); t = M.test_inputs(); yt = M.test_targets(); c = a.cohort(); ct = M.cohort_targets(); Xc, Xt = a.onehot(c), a.onehot(t)
    items = M.ITEMS; K = [len(M.Q[v][1]) for v in items]; Yraw = [yt[v].to_numpy() for v in items]
    F = {m: [z[f"{m}|{j}"].astype(float) for j in range(len(items))] for m in M.MODELS}
    coh = []
    for j, v in enumerate(items):
        y = ct[v].to_numpy(); w = ~np.isnan(y); p, _ = a.coh_fit(Xc[w], y[w].astype(int), Xt, K[j]); coh.append(np.asarray(p, float))
    F["COH"] = coh; names = list(F); refname = "COH"; kind = "anes"
elif blk == "ipipneo":
    import ipipneo_v354 as V
    src = open("pilot_worth.py").read(); exec(src[src.index("def ridge"):src.index("def eb")])
    z = np.load(V.W / "forecasts.npz"); te, ca = V.people(); Yt = V.targets("test").iloc[:, 1:].to_numpy(float); Yc = V.targets("cal").iloc[:, 1:].to_numpy(float)
    Ht = te.iloc[:, 1:].to_numpy(float); Rf = ridge(ca.iloc[:, 1:].to_numpy(float), Yc, Ht); ev = lambda P: (P * np.arange(1, 6)).sum(-1)
    items = [f"item{j}" for j in range(Yt.shape[1])]; K = [1] * len(items)
    F = {m: [ev(z[f"{m}|test"].astype(float))[:, [j]] for j in range(len(items))] for m in V.MODELS if m != "gemma-4-26b-a4b-it"}; F["RIDGE400"] = [Rf[:, [j]] for j in range(len(items))]
    names = list(F); refname = "RIDGE400"; kind = "ipip"; Yraw = [Yt[:, j] for j in range(len(items))]
else:
    src = open("tree_decomp.py").read().split("J = range(len(items))")[0]; g = {"__name__": "x"}; sys.argv = ["x", blk]; exec(src, g)
    z, t, items, K, Yraw, names = g["z"], g["t"], g["items"], g["K"], g["Yraw"], g["names"]
    F = {m: [z[f"{m}|{j}"].astype(float) for j in range(len(items))] for m in names if f"{m}|0" in z.files}; names = list(F)
    refname = "COH" if "COH" in F else None; kind = "anes" if blk in ("v341", "v353") else "gss"
J = len(items)
if kind == "ipip":
    ok = [np.ones(len(y), bool) for y in Yraw]; Y = [y[:, None].astype(float) for y in Yraw]
else:
    ok = [np.isfinite(np.asarray(y, float)) & (np.nan_to_num(np.asarray(y, float)) >= 1) for y in Yraw]
    Y = [np.eye(K[j])[np.asarray(Yraw[j], float)[ok[j]].astype(int) - 1] for j in range(J)]
Fo = {m: [F[m][j][ok[j]] for j in range(J)] for m in names}
n = len(ok[0])
# persona properties
if kind == "anes":
    pid = t.V241227x.to_numpy(float); ide = t.V241177.to_numpy(float)
    props = {"party_strength": np.abs(pid - 4), "ideology_extremity": np.where(ide <= 7, np.abs(ide - 4), np.nan), "age": t.V241458x.to_numpy(float), "education": t.V241465x.to_numpy(float)}
    dem, rep = pid <= 3, pid >= 5
elif kind == "gss":
    pid = t.partyid.to_numpy(float); ide = t.polviews.to_numpy(float)
    props = {"party_strength": np.where(pid <= 6, np.abs(pid - 3), np.nan), "ideology_extremity": np.abs(ide - 4)}
    for col, nm in (("age", "age"), ("degree", "education"), ("educ", "education")):
        if col in t.columns and nm not in props: props[nm] = t[col].to_numpy(float)
    dem, rep = pid <= 2, (pid >= 4) & (pid <= 6)
else:
    keyed = Ht.copy(); zt = (keyed - keyed.mean(0)) / keyed.std(0)
    props = {"history_atypicality": np.sqrt((zt ** 2).mean(1)), "history_extremity": np.isin(Ht, (1, 5)).mean(1)}; dem = rep = None
for k in props: props[k] = np.where(np.isfinite(props[k]) & (props[k] >= 0), props[k], np.nan)
def pooled(Fs, Ys, Rs, drop=None):
    rr, dd = [], []; W = V = Kc = VR = CFR = 0.0
    for j in range(J):
        if j == drop: continue
        Yj, Fj = Ys[j], Fs[j]; muY, muF = Yj.mean(0), Fj.mean(0); DY, DF = Yj - muY, Fj - muF; rr.extend(muF - muY); dd.extend(muY)
        W += (DY ** 2).sum(1).mean(); V += (DF ** 2).sum(1).mean(); Kc += (DF * DY).sum(1).mean()
        if Rs is not None: DR = Rs[j] - Rs[j].mean(0); VR += (DR ** 2).sum(1).mean(); CFR += (DF * DR).sum(1).mean()
    r, d = np.array(rr), np.array(dd); A = np.column_stack([np.ones_like(d), d]); co = np.linalg.lstsq(A, r, rcond=None)[0]
    return {"a": float(1 + co[1]), "b": float(Kc / V), "beta": float(CFR / VR) if Rs is not None else None}
R = Fo[refname] if refname else None
models = [m for m in names if m not in EXCL]
out = {"block": blk, "n_people": int(n), "items": list(map(str, items)), "models": models, "per_item": {}, "jackknife": {}, "per_person": {}}
# per item
for j in range(J):
    muY = Y[j].mean(0); row = {"polarisation": float(muY.max()) if kind != "ipip" else None, "level_error": {}, "a_item": {}}
    if dem is not None and kind != "ipip":
        dj, rj = dem[ok[j]], rep[ok[j]]; row["partisan_gap_tv"] = float(0.5 * np.abs(Y[j][dj].mean(0) - Y[j][rj].mean(0)).sum())
    if kind == "ipip": row["mean"] = float(muY[0])
    for m in names:
        muF = Fo[m][j].mean(0); r = muF - muY; row["level_error"][m] = float((r ** 2).sum())
        if K[j] >= 3: row["a_item"][m] = float(1 + np.polyfit(muY, r, 1)[0])
    if kind == "ipip": row["bias"] = {m: float(Fo[m][j].mean() - muY[0]) for m in names}
    out["per_item"][str(items[j])] = row
# jackknife over items
for m in models:
    full = pooled(Fo[m], Y, R); loo = [pooled(Fo[m], Y, R, drop=j) for j in range(J)]; o = {"full": full}
    for q in ("a", "beta"):
        if full[q] is None: continue
        v = np.array([x[q] for x in loo]); se = float(np.sqrt((J - 1) / J * ((v - v.mean()) ** 2).sum())); infl = np.abs(v - full[q]) / max(se, 1e-12)
        o[q] = {"jack_se": se, "max_influence_se": float(infl.max()), "most_influential_item": str(items[int(infl.argmax())]), "range_loo": [float(v.min()), float(v.max())]}
    out["jackknife"][m] = o
# per-person B and S contributions
def person_parts(m):
    Bp = np.zeros(n); Sp = np.zeros(n); full = pooled(Fo[m], Y, R); b = full["b"]
    bR = pooled(R, Y, R)["b"] if R is not None else None
    for j in range(J):
        idx = np.where(ok[j])[0]; nj = len(idx); DY = Y[j] - Y[j].mean(0); DF = Fo[m][j] - Fo[m][j].mean(0)
        Bp[idx] += (((DF - DY) ** 2).sum(1) - ((b * DF - DY) ** 2).sum(1)) / nj
        if R is not None: DR = R[j] - R[j].mean(0); Sp[idx] += (((DY - b * DF) ** 2).sum(1) - ((DY - bR * DR) ** 2).sum(1)) / nj
    return Bp, Sp
rng = np.random.default_rng(77)
for m in models:
    Bp, Sp = person_parts(m); o = {"B_total": float(Bp.sum() / J), "S_total": float(Sp.sum() / J) if R is not None else None,
        "B_top10pct_share_of_positive": float(np.sort(Bp)[::-1][: max(1, n // 10)].sum() / Bp[Bp > 0].sum()) if (Bp > 0).any() else None, "B_positive_share": float((Bp > 0).mean())}
    for nm, v in (("B", Bp), ("S", Sp)):
        if nm == "S" and R is None: continue
        X = np.column_stack([props[k] for k in props]); w = np.isfinite(X).all(1); Xs = (X[w] - X[w].mean(0)) / X[w].std(0); yv = v[w] * n
        co = np.linalg.lstsq(np.column_stack([np.ones(w.sum()), Xs]), yv, rcond=None)[0][1:]; bs = []
        for _ in range(500):
            ix = rng.integers(w.sum(), size=w.sum()); bs.append(np.linalg.lstsq(np.column_stack([np.ones(len(ix)), Xs[ix]]), yv[ix], rcond=None)[0][1:])
        bs = np.array(bs); o[f"{nm}_ols_std"] = {k: {"coef": float(co[i]), "ci95": np.quantile(bs[:, i], [.025, .975]).tolist()} for i, k in enumerate(props)}
        o[f"{nm}_spearman"] = {k: float(spearmanr(props[k][w], yv).correlation) for k in props}
    out["per_person"][m] = o
# item-level relations (median over models)
ai = {it: np.median([v for mm, v in r["a_item"].items() if mm in models]) for it, r in out["per_item"].items() if r["a_item"]}
if ai and kind != "ipip":
    its = list(ai); pol = [out["per_item"][i]["polarisation"] for i in its]; out["item_relations"] = {"spearman_a_vs_polarisation": float(spearmanr(list(ai.values()), pol).correlation), "n_items": len(its)}
    if dem is not None: out["item_relations"]["spearman_a_vs_partisan_gap"] = float(spearmanr(list(ai.values()), [out["per_item"][i]["partisan_gap_tv"] for i in its]).correlation)
    out["item_relations"]["median_a_item"] = {i: float(v) for i, v in ai.items()}
json.dump(out, open(f"unit-blocks-{blk}.json", "w"), indent=1)
jm = lambda q: [out["jackknife"][m][q]["max_influence_se"] for m in models if q in out["jackknife"][m]]
print(blk, "items", J, "| max item influence on a (SE):", round(max(jm("a")), 2), "median", round(float(np.median(jm("a"))), 2), "| on beta:", (round(max(jm("beta")), 2) if jm("beta") else None),
      "| item rel:", {k: round(v, 2) for k, v in out.get("item_relations", {}).items() if not isinstance(v, dict)},
      "| B top10%:", round(float(np.median([out["per_person"][m]["B_top10pct_share_of_positive"] for m in models if out["per_person"][m]["B_top10pct_share_of_positive"]])), 2),
      "| B spearman med:", {k: round(float(np.median([out["per_person"][m]["B_spearman"][k] for m in models])), 2) for k in props},
      "| S spearman med:", ({k: round(float(np.median([out["per_person"][m]["S_spearman"][k] for m in models])), 2) for k in props} if R is not None else None))
