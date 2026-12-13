"""Exploratory (post hoc, opened IPIP-4, 2026-12-13): level, structure and dispersion of every saved IPIP-4 predictor, including the personal
LoRA (T1), the vision-model branch (VM1), text rules and the regression rivals. Per predictor, averaged over the two histories:
MSE; level = mean over items of (mean forecast - mean answer)^2; structure r = correlation of item-centred forecast and answer;
calibration slope = slope of item-centred answer on item-centred forecast (1 = calibrated, > 1 = forecasts too timid, < 1 = too bold);
dispersion = sd of forecasts across people / sd that a calibrated forecast with the same r would have (= r * sd of answers)."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, ".")
from adapter_identity_ipip import load_ipip
W = Path("/Users/fufig/Documents/Codex/2026-12-01/b/adaption-handoff/work")
train, test, *_ = load_ipip(W / "adapter-evidence/ipip50.zip", offset=10800)
TGT = list(range(20, 30)); y = test[:, TGT].astype(float); out = {}
for f in sorted((W / "ipip4").glob("pred-*.npz")):
    z = np.load(f, allow_pickle=True); R = z["real"].astype(float); rows = []
    for h in range(R.shape[1]):
        P = R[:, h]; pc, yc = P - P.mean(0), y - y.mean(0)
        r = float(np.corrcoef(pc.ravel(), yc.ravel())[0, 1]) if pc.std() > 0 else 0.0
        slope = float((pc * yc).sum() / (pc ** 2).sum()) if pc.std() > 0 else float("nan")
        disp = float(pc.std() / (max(r, 1e-9) * yc.std())) if r > 0 else float("nan")
        rows.append([((P - y) ** 2).mean(), ((P.mean(0) - y.mean(0)) ** 2).mean(), r, slope, disp])
    m = np.nanmean(np.array(rows), 0); name = f.stem[5:]
    out[name] = dict(zip(["mse", "level", "r", "calib_slope", "dispersion"], map(float, m)))
    print(f"{name:20s} MSE {m[0]:.3f} level {m[1]:.4f} r {m[2]:.3f} slope {m[3]:.2f} dispersion {m[4]:.2f}")
json.dump(out, open("dispersion-ipip4.json", "w"), indent=1)
