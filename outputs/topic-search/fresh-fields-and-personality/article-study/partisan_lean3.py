"""Rival 2: symmetric damping of the D-R contrast plus a Democratic majority would produce an aggregate rightward level error.
Per model and item: project the group-specific level errors on the unit partisan direction u_d = d/|d|:
eD = <mean F_D - mean Y_D, u_d>, eR = <mean F_R - mean Y_R, u_d>, eI = independents. Symmetric damping: eD < 0 < eR.
A general rightward lean: eD < 0 and eR < 0. Also the shares of D, I, R in the test people."""
import json, sys, importlib, numpy as np
blk = sys.argv[1]; M = importlib.import_module({"v355": "anes_v355", "v360": "anes_v360", "v361": "anes_v361"}[blk]); a = M.a
z = np.load(M.W / "forecasts.npz"); t = M.test_inputs(); yt = M.test_targets()
models = [m for m in a.NINE if f"{m}|0" in z.files]
if M.MAN.exists():
    man = json.loads(M.MAN.read_text()); models = [m for m in models if man.get("gate", {}).get(m, {"passed": True})["passed"]]
pid = t.V241227x.to_numpy(); G = {"D": pid <= 3, "I": pid == 4, "R": pid >= 5}
out = {"shares": {g: float(v.mean()) for g, v in G.items()}}
for m in models:
    acc = {g: [] for g in G}; gap = []
    for j, v in enumerate(M.ITEMS):
        y = yt[v].to_numpy(); ok = ~np.isnan(y); K = len(M.Q[v][1]); Y = np.eye(K)[np.nan_to_num(y, nan=1).astype(int) - 1]; F = z[f"{m}|{j}"].astype(float)
        d = Y[ok & G["D"]].mean(0) - Y[ok & G["R"]].mean(0); u = d / (np.linalg.norm(d) + 1e-12)
        for g, s in G.items(): acc[g].append(float((F[ok & s].mean(0) - Y[ok & s].mean(0)) @ u))
        fd = F[ok & G["D"]].mean(0) - F[ok & G["R"]].mean(0); gap.append(float(fd @ u / (np.linalg.norm(d) + 1e-12)))
    out[m] = {g: float(np.mean(v)) for g, v in acc.items()} | {"items_eD_neg": sum(x < 0 for x in acc["D"]), "items_eR_neg": sum(x < 0 for x in acc["R"]), "J": len(acc["D"]), "gap_ratio_median": float(np.median(gap))}
json.dump(out, open(f"partisan-lean3-{blk}.json", "w"), indent=1)
print(blk, {g: round(v, 2) for g, v in out["shares"].items()})
[print(f"  {m[:26]:26s} eD {out[m]['D']:+.3f} ({out[m]['items_eD_neg']}/{out[m]['J']} neg)  eI {out[m]['I']:+.3f}  eR {out[m]['R']:+.3f} ({out[m]['items_eR_neg']}/{out[m]['J']} neg)  model gap / true gap {out[m]['gap_ratio_median']:.2f}") for m in models]
