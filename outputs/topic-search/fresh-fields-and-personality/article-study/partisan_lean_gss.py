"""Pre-stated replication (2026-12-15, before running): on GSS blocks, eD < 0 on most items and |eD| > |eR| for most models.
Same statistic as partisan_lean3.py; GSS partyid 0-2 Democrat, 4-6 Republican; test rows only."""
import json, sys, importlib, numpy as np
blk = sys.argv[1]; M = importlib.import_module({"v356": "gss_v356", "v359": "gss_v359"}[blk]); b = M.b
man = json.loads(b.MAN.read_text()); z = np.load(b.W / "forecasts.npz"); A = M.all_inputs(); assert (A.id.to_numpy() == z["ids"]).all()
Y = M._targets(A.id.to_numpy()); te = np.arange(M.NTEST); A = A.iloc[te]; tested = [m for m in b.MODELS if man["gate"][m]["passed"]]
pid = A.partyid.to_numpy(); G = {"D": pid <= 2, "I": pid == 3, "R": pid >= 4}; out = {"shares": {g: float(v.mean()) for g, v in G.items()}}
for m in tested:
    acc = {g: [] for g in G}
    for j, x in enumerate(M.ITEMS):
        y = Y[x].to_numpy()[te]; ok = np.isfinite(y); K = len(b.Q[x][1]); Yo = np.eye(K)[np.nan_to_num(y, nan=1).astype(int) - 1]; F = z[f"{m}|{j}"].astype(float)[te]
        d = Yo[ok & G["D"]].mean(0) - Yo[ok & G["R"]].mean(0); u = d / (np.linalg.norm(d) + 1e-12)
        for g, s in G.items(): acc[g].append(float((F[ok & s].mean(0) - Yo[ok & s].mean(0)) @ u))
    out[m] = {g: float(np.mean(v)) for g, v in acc.items()} | {"items_eD_neg": sum(v < 0 for v in acc["D"]), "items_eR_neg": sum(v < 0 for v in acc["R"]), "J": len(acc["D"])}
out["models_eD_neg_majority"] = sum(out[m]["items_eD_neg"] > out[m]["J"] / 2 for m in tested); out["models_absD_gt_absR"] = sum(abs(out[m]["D"]) > abs(out[m]["R"]) for m in tested); out["T"] = len(tested)
json.dump(out, open(f"partisan-lean-{blk}.json", "w"), indent=1)
print(blk, {g: round(v, 2) for g, v in out["shares"].items()}, "eD<0 on most items:", out["models_eD_neg_majority"], "/", len(tested), " |eD|>|eR|:", out["models_absD_gt_absR"], "/", len(tested))
[print(f"  {m[:26]:26s} eD {out[m]['D']:+.3f} ({out[m]['items_eD_neg']}/{out[m]['J']})  eI {out[m]['I']:+.3f}  eR {out[m]['R']:+.3f} ({out[m]['items_eR_neg']}/{out[m]['J']} neg)") for m in tested]
