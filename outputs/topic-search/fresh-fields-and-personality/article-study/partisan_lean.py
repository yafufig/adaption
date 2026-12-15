"""Exploratory (2026-12-15, candidate): direction of persona-conditioned level errors. Per item-option:
e = mean forecast - mean answer over the test people (the level error);
d = mean answer among Democrats (party id 1-3) - among Republicans (5-7) (the partisan contrast, from the answers).
Statistic: corr(e, d) across item-options, per model; and the projection of e on the unit d-direction per item.
Discovery block v360; replications v361, v355 (formulated before running them)."""
import json, sys, importlib, numpy as np
blk = sys.argv[1]; M = importlib.import_module({"v355": "anes_v355", "v360": "anes_v360", "v361": "anes_v361"}[blk]); a = M.a
z = np.load(M.W / "forecasts.npz"); t = M.test_inputs(); yt = M.test_targets()
models = [m for m in a.NINE if f"{m}|0" in z.files]
if hasattr(M, "MAN") and M.MAN.exists():
    man = json.loads(M.MAN.read_text()); models = [m for m in models if man.get("gate", {}).get(m, {"passed": True})["passed"]]
pid = t.V241227x.to_numpy(); dem, rep = pid <= 3, pid >= 5
E = {m: [] for m in models}; D = []
for j, v in enumerate(M.ITEMS):
    y = yt[v].to_numpy(); ok = ~np.isnan(y); K = len(M.Q[v][1]); Y = np.eye(K)[np.nan_to_num(y, nan=1).astype(int) - 1]
    d = Y[ok & dem].mean(0) - Y[ok & rep].mean(0); D.append(d)
    for m in models: E[m].append(z[f"{m}|{j}"].astype(float)[ok].mean(0) - Y[ok].mean(0))
D = np.concatenate(D); out = {"n_item_options": int(len(D))}
for m in models:
    e = np.concatenate(E[m]); r = float(np.corrcoef(e, D)[0, 1])
    # sign test per item: is e projected on d positive?
    proj = [float(np.dot(ei, di) / (np.linalg.norm(di) + 1e-12)) for ei, di in zip(E[m], np.split(D, np.cumsum([len(x) for x in E[m]])[:-1]))]
    out[m] = {"corr_e_d": r, "items_leaning_dem": int(sum(p > 0 for p in proj)), "of": len(proj)}
out["median_corr"] = float(np.median([out[m]["corr_e_d"] for m in models]))
json.dump(out, open(f"partisan-lean-{blk}.json", "w"), indent=1)
print(blk, "n", out["n_item_options"], "median corr", round(out["median_corr"], 3)); [print(f"  {m[:28]:28s} r={out[m]['corr_e_d']:+.3f} items toward Dem {out[m]['items_leaning_dem']}/{out[m]['of']}") for m in models]
