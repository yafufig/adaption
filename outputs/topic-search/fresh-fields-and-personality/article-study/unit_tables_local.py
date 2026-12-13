"""Local only (work/unit-tables, git-ignored): per-unit tables behind Appendix E.11. Twin-2K-500: one row per person x specification
(level, boldness and structure contributions, retest agreement) and per offer x specification (level error, twin and human purchase shares).
Survey blocks: one row per item x model (forward and calibration slopes over options, level error) and per person x model (person Brier,
deviation contribution). Nothing here is committed."""
import json, sys, glob
from pathlib import Path
import numpy as np, pandas as pd
OUTD = Path("/Users/fufig/Documents/Codex/2026-12-01/b/adaption-handoff/work/unit-tables"); OUTD.mkdir(exist_ok=True)
which = sys.argv[1]
if which == "twin":
    src = open("twin_g.py").read().split("def decomp")[0]; g = {"__name__": "x", "__file__": "twin_g.py"}; exec(src, g)
    R, base, read, look = g["R"], g["base"], g["read"], g["look"]
    specs = sorted(p.split("/")[-4] for p in glob.glob(str(base / "*/csv_comparison/csv_formatted/responses_llm_imputed_formatted.csv")))
    for sp in specs:
        P = read(base / sp / "csv_comparison/csv_formatted/responses_llm_imputed_formatted.csv"); R["p_" + sp] = [(1.0 if v == 1 else 0.0) if v == v else np.nan for v in (look(P, r) for r in R.itertuples())]
    R = R.dropna(subset=["earlier"]).copy(); R["p_retest"] = (R.earlier == 1).astype(float)
    rows_p, rows_o = [], []
    for sp in ["retest"] + specs:
        c = "p_" + sp; D = R.dropna(subset=[c]).copy(); D["muY"] = D.groupby("offer").y_json.transform("mean"); D["muF"] = D.groupby("offer")[c].transform("mean")
        D["dY"], D["dF"] = D.y_json - D.muY, D[c] - D.muF; D["err"] = (D[c] - D.y_json) ** 2; D["agree_retest"] = (D.p_retest == D.y_json).astype(float)
        pp = D.groupby("pid").agg(n=("err", "size"), mse=("err", "mean"), cov=("dF", lambda s: 0), retest_agreement=("agree_retest", "mean")).reset_index()
        pp["dev_cov"] = D.assign(x=D.dF * D.dY).groupby("pid").x.mean().values; pp["dev_var"] = D.assign(x=D.dF ** 2).groupby("pid").x.mean().values; pp["spec"] = sp; rows_p.append(pp.drop(columns="cov"))
        oo = D.groupby(["offer", "product", "price"]).agg(n=("err", "size"), human_buy=("y_json", "mean"), twin_buy=(c, "mean")).reset_index(); oo["level_err"] = oo.twin_buy - oo.human_buy; oo["spec"] = sp; rows_o.append(oo)
    pd.concat(rows_p).to_csv(OUTD / "twin-per-person.csv", index=False); pd.concat(rows_o).to_csv(OUTD / "twin-per-offer.csv", index=False)
    print("twin rows", sum(len(x) for x in rows_p), sum(len(x) for x in rows_o))
else:
    blk = which; src = open("tree_decomp.py").read().split("J = range(len(items))")[0]; g = {"__name__": "x"}; sys.argv = ["x", blk]; exec(src, g)
    ri, rp = [], []
    for j, it in enumerate(g["items"]):
        y = np.asarray(g["Yraw"][j], float); ok = np.isfinite(y) & (np.nan_to_num(y) >= 1); K = g["K"][j]; Y = np.eye(K)[y[ok].astype(int) - 1]; ids = np.arange(len(y))[ok]
        for nm in g["names"]:
            if f"{nm}|{j}" not in g["z"].files: continue
            F = g["z"][f"{nm}|{j}"].astype(float)[ok]; dy, df = Y.mean(0) - 1 / K, F.mean(0) - 1 / K
            ri.append({"block": blk, "item": it, "model": nm, "K": K, "n": int(ok.sum()), "a_fwd_item": float(dy @ df / (dy @ dy)) if dy @ dy > 0 else np.nan,
                       "a_cal_item": float(dy @ df / (df @ df)) if df @ df > 0 else np.nan, "level_err": float(((F.mean(0) - Y.mean(0)) ** 2).sum()), "brier": float(((F - Y) ** 2).sum(1).mean())})
            DY, DF = Y - Y.mean(0), F - F.mean(0)
            rp.append(pd.DataFrame({"block": blk, "item": it, "model": nm, "person": ids, "brier": ((F - Y) ** 2).sum(1), "dev_cov": (DF * DY).sum(1), "dev_var": (DF ** 2).sum(1)}))
    pd.DataFrame(ri).to_csv(OUTD / f"{blk}-per-item.csv", index=False); pd.concat(rp).to_csv(OUTD / f"{blk}-per-person-item.csv.gz", index=False)
    print(blk, len(ri), sum(len(x) for x in rp))
