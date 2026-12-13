"""Exploratory (post hoc, opened data, 2026-12-13): are language models' item-level errors shared across models, and do models compress
between-item differences? For each block, per item and answer option: model share = mean forecast probability, human share = observed share.
Reports the median cross-model correlation of (model share - human share) and, per model, the slope of model share on human share
(below 1 = compression toward uniform). Usage: shared_bias.py v333|v344|v346|v351|v352|v341|v353|ipipneo (one block per process)."""
import json, sys
import numpy as np
blk = sys.argv[1]
if blk == "ipipneo":
    import ipipneo_v354 as V
    z = np.load(V.W / "forecasts.npz"); Y = V.targets("test").iloc[:, 1:].to_numpy(int); models = list(V.MODELS); models.remove("gemma-4-26b-a4b-it")
    H = np.stack([np.eye(5)[Y[:, i] - 1].mean(0) for i in range(Y.shape[1])]); Ms = {m: z[f"{m}|test"].astype(float).mean(0) for m in models}
else:
    import tree_decomp_loader as L
    Ms, H, models = L.load(blk)
iu = np.triu_indices(len(models), 1); E = np.array([(Ms[m] - H).ravel() for m in models]); C = np.corrcoef(E)[iu]
slopes = {m: float(np.polyfit(H.ravel(), Ms[m].ravel(), 1)[0]) for m in models}
o = {"block": blk, "median_cross_model_r": float(np.median(C)), "min_r": float(C.min()), "slopes": slopes}
json.dump(o, open(f"shared-bias-{blk}.json", "w"), indent=1)
print(blk, "cross-model r median", round(o["median_cross_model_r"], 2), "min", round(o["min_r"], 2), "| slope model~human median", round(float(np.median(list(slopes.values()))), 2), "range", round(min(slopes.values()), 2), round(max(slopes.values()), 2))
