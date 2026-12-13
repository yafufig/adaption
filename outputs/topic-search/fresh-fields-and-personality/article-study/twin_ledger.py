"""Post hoc (2026-12-13): the error ledger and reader model of Section 3.11 for the released Twin-2K-500 digital twins (purchase decisions).
Items = offers (product x price); answers binary. Reference R = the same person's earlier answer to the same offer (the retest benchmark),
i.e. a noisy measurement of the person. For each released twin specification and for the retest itself: the exact ledger O + C + I + B + rest,
population slope a over offers, calibration slope b, evidence weight beta = slope of the twin's within-offer deviation on the reference's, and
the information the twin adds beyond the person's own earlier answer. Records with both twin and earlier answer; offers with >= 30 people."""
import json, re, glob
import numpy as np
src = open("twin_g.py").read().split("def decomp")[0]; g = {"__name__": "x", "__file__": __file__}; exec(src, g)
R, base, read, look = g["R"], g["base"], g["read"], g["look"]
_src = open("error_ledger.py").read(); _src = "import numpy as np\n" + _src[_src.index("def ledger"):_src.index("if blk in (\"ipipneo\"")]; _g = {}; exec(_src, _g); ledger = _g["ledger"]
specs = sorted(p.split("/")[-4] for p in glob.glob(str(base / "*/csv_comparison/csv_formatted/responses_llm_imputed_formatted.csv")))
for sp in specs:
    P = read(base / sp / "csv_comparison/csv_formatted/responses_llm_imputed_formatted.csv"); R["p_" + sp] = [(1.0 if v == 1 else 0.0) if v == v else np.nan for v in (look(P, r) for r in R.itertuples())]
R = R.dropna(subset=["earlier"]).copy(); R["p_retest"] = (R.earlier == 1).astype(float); cols = ["p_" + s for s in specs]
D = R.dropna(subset=cols); cnt = D.groupby("offer").size(); D = D[D.offer.isin(cnt[cnt >= 30].index)]
items = {}
for j, (o, d) in enumerate(D.groupby("offer")):
    items[j] = {"Y": d[["y_json"]].to_numpy(float), "F": {c[2:]: d[[c]].to_numpy(float) for c in cols + ["p_retest"]}}
res = ledger(items, "retest", False)
out = {"note": __doc__, "records": int(len(D)), "people": int(D.pid.nunique()), "offers": len(items), "readers": res}
json.dump(out, open("twin-ledger.json", "w"), indent=1)
print("records", len(D), "people", D.pid.nunique(), "offers", len(items))
for k, o in res.items():
    print(f"{k[:50]:50s} mse {o['mse']:.4f} | O {o['O']:.4f} C {o['C']:.4f} I {o['I']:.4f} B {o['B']:.4f} | a {o['pop_slope_a']:.2f} b {o['calib_slope_b']:.2f} rho {o['rho']:.2f} | beta {o['beta2_person']:.2f} S {o['S_struct_deficit']:+.4f} add {o['added_info']:.4f}")
