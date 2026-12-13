"""Post hoc (2026-12-13): unit-level analysis of the Twin-2K-500 ledger (twin_ledger.py). Same records (447 people with every released
specification and an earlier answer; 419 offers with >= 30 people). Per offer and per product (40): level error (twin buy share minus human
buy share) for every specification, its relation to price, to the human buy share and its sign (over- or under-buying); per person: exact
contributions to boldness B and structure deficit S (as in unit_blocks.py), cross-specification correlation of per-person error, and its
relation to the person's retest consistency (agreement of the earlier and current answer); jackknife over people (20 groups) and over
products (leave one out) of a, b and beta. Aggregates only."""
import json, re
import numpy as np
from scipy.stats import spearmanr
src = open("twin_ledger.py").read(); src = src[: src.index("items = {}")]; g = {"__name__": "x", "__file__": "twin_ledger.py"}; exec(src, g)
D, cols = g["D"].copy(), [c for c in g["cols"]] + ["p_retest"]; specs = [c[2:] for c in cols if c != "p_retest"]
D["price_num"] = D.price.str.replace(",", "").str.rstrip(".").apply(lambda x: float(x) if re.fullmatch(r"\d+(\.\d+)?", x or "") else np.nan)
def ledger_parts(d, col, ref="p_retest"):
    """pooled over offers: a (with intercept over offers), b, beta vs ref; per-record B and S contributions with 1/n_offer weights"""
    gr = d.groupby("offer"); muY = gr.y_json.transform("mean").to_numpy(); muF = gr[col].transform("mean").to_numpy(); muR = gr[ref].transform("mean").to_numpy()
    nj = gr.y_json.transform("size").to_numpy(); y, f, r = d.y_json.to_numpy(float), d[col].to_numpy(float), d[ref].to_numpy(float)
    DY, DF, DR = y - muY, f - muF, r - muR; w = 1 / nj
    V, W, K, VR, CFR, CYR = (w * DF ** 2).sum(), (w * DY ** 2).sum(), (w * DF * DY).sum(), (w * DR ** 2).sum(), (w * DF * DR).sum(), (w * DY * DR).sum()
    b = K / V if V > 0 else 0.0; bR = CYR / VR
    lev = gr.apply(lambda q: pd_pair(q, col)); my, mf = np.array([x[0] for x in lev]), np.array([x[1] for x in lev]); A = np.column_stack([np.ones_like(my), my]); co = np.linalg.lstsq(A, mf - my, rcond=None)[0]
    Bc = w * ((DF - DY) ** 2 - (b * DF - DY) ** 2); Sc = w * ((DY - b * DF) ** 2 - (DY - bR * DR) ** 2)
    return {"a": float(1 + co[1]), "b": float(b), "beta": float(CFR / VR)}, Bc, Sc
def pd_pair(q, col): return (q.y_json.mean(), q[col].mean())
out = {"records": int(len(D)), "people": int(D.pid.nunique()), "offers": int(D.offer.nunique()), "products": int(D["product"].nunique()), "specs": {}}
prod = D.groupby("product").agg(human=("y_json", "mean"), price=("price_num", "median"), n=("y_json", "size"))
D["agree"] = (D.y_json == D.p_retest).astype(float); cons = D.groupby("pid").agree.mean()
person_err = {}
for s in specs:
    c = "p_" + s; full, Bc, Sc = ledger_parts(D, c)
    # per product level error
    pe = D.groupby("product")[c].mean() - prod.human
    o = {"full": full, "product_level_error": {"mean_abs": float(pe.abs().mean()), "share_over_buying": float((pe > 0).mean()),
         "spearman_vs_price": float(spearmanr(pe, prod.price, nan_policy="omit").correlation), "spearman_vs_human_share": float(spearmanr(pe, prod.human).correlation),
         "spearman_abs_vs_human_share": float(spearmanr(pe.abs(), prod.human).correlation)}}
    oe = D.groupby("offer")[c].mean() - D.groupby("offer").y_json.mean(); o["offer_level_error"] = {"mean_abs": float(oe.abs().mean()), "sd": float(oe.std()), "share_over_buying": float((oe > 0).mean())}
    # per person contributions
    D["_B"], D["_S"] = Bc, Sc; Bp, Sp = D.groupby("pid")._B.sum(), D.groupby("pid")._S.sum(); pos = Bp[Bp > 0]
    o["person"] = {"B_total_per_offer": float(Bp.sum() / D.offer.nunique()), "S_total_per_offer": float(Sp.sum() / D.offer.nunique()),
                   "B_top10pct_share_of_positive": float(pos.sort_values(ascending=False)[: max(1, len(Bp) // 10)].sum() / pos.sum()),
                   "spearman_B_vs_retest_consistency": float(spearmanr(Bp.loc[cons.index], cons).correlation), "spearman_S_vs_retest_consistency": float(spearmanr(Sp.loc[cons.index], cons).correlation)}
    err = ((D[c] - D.y_json) ** 2).groupby(D.pid).mean(); person_err[s] = err; o["person"]["spearman_error_vs_retest_consistency"] = float(spearmanr(err.loc[cons.index], cons).correlation)
    # jackknife: people in 20 groups, products leave-one-out
    pids = np.array(sorted(D.pid.unique())); grp = np.random.default_rng(3).permutation(len(pids)) % 20; jk = {"people": [], "products": []}
    for k in range(20): jk["people"].append(ledger_parts(D[~D.pid.isin(pids[grp == k])], c)[0])
    for p_ in prod.index: jk["products"].append(ledger_parts(D[D["product"] != p_], c)[0])
    for unit, L in jk.items():
        G = len(L); o[f"jackknife_{unit}"] = {q: {"se": float(np.sqrt((G - 1) / G * np.sum((np.array([x[q] for x in L]) - np.mean([x[q] for x in L])) ** 2))),
                                                  "range": [float(min(x[q] for x in L)), float(max(x[q] for x in L))]} for q in ("a", "b", "beta")}
    out["specs"][s] = o; print(s[:44], {k: round(v, 3) for k, v in full.items()}, "| prod err vs human share", round(o["product_level_error"]["spearman_vs_human_share"], 2), "over-buy", round(o["product_level_error"]["share_over_buying"], 2), "| err vs consistency", round(o["person"]["spearman_error_vs_retest_consistency"], 2), flush=True)
E = np.array([person_err[s].sort_index().to_numpy() for s in specs]); C = np.corrcoef(E)[np.triu_indices(len(specs), 1)]
out["cross_spec_person_error_corr"] = {"median": float(np.median(C)), "min": float(C.min()), "max": float(C.max())}
out["retest_consistency"] = {"mean": float(cons.mean()), "sd": float(cons.std())}
json.dump(out, open("unit-twin.json", "w"), indent=1); print("cross-spec person-error r", out["cross_spec_person_error_corr"], "| retest consistency", out["retest_consistency"])
