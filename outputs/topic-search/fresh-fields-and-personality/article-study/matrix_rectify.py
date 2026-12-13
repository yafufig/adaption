"""Exploratory (post hoc, opened IPIP-NEO v3.54 data, 2026-12-13): matrix-sampled rectification. With a fixed budget of B item-answers from
calibration people, is it better to ask few people all items (complete design) or many people a few items each (matrix sampling, as in NAEP)?
Per-item offsets (mean answer - mean forecast on the people who answered the item) shrunk toward the global offset (empirical Bayes), added to
the test forecasts. Score: MSE of the expected response on 800 test people x 60 items."""
import json
import numpy as np
import ipipneo_v354 as V
z = np.load(V.W / "forecasts.npz"); Yt = V.targets("test").iloc[:, 1:].to_numpy(float); Yc = V.targets("cal").iloc[:, 1:].to_numpy(float)
T = Yt.shape[1]; ev = lambda P: (P * np.arange(1, 6)).sum(-1); rng = np.random.default_rng(7); out = {}
def offsets(R, mask):
    n = mask.sum(0); mu = np.where(n > 0, (R * mask).sum(0) / np.maximum(n, 1), 0); g = (R * mask).sum() / mask.sum()
    s2 = ((R - mu) ** 2 * mask).sum() / max(mask.sum() - T, 1); tau2 = max(mu[n > 0].var() - np.mean(s2 / np.maximum(n[n > 0], 1)), 1e-6)
    w = tau2 / (tau2 + s2 / np.maximum(n, 1)); return g + w * (mu - g), g
for m in (*V.MODELS, "ensemble9"):
    Et, Ec = ev(z[f"{m}|test"].astype(float)), ev(z[f"{m}|cal"].astype(float)); R = Yc - Ec; res = {"none": float(((Et - Yt) ** 2).mean())}
    for B in (600, 1200, 3000, 6000):
        for k in (5, 10, 20, 60):
            n_people = B // k
            if n_people > len(Yc): continue
            acc = []
            for s in range(40):
                ix = rng.choice(len(Yc), n_people, replace=False); mask = np.zeros((n_people, T))
                for r in range(n_people): mask[r, rng.choice(T, k, replace=False)] = 1
                off, g = offsets(R[ix], mask); acc.append(((Et + off - Yt) ** 2).mean())
            res[f"B{B}_k{k}_people{n_people}"] = float(np.mean(acc))
    out[m] = res
    print(f"{m:34s} none {res['none']:.4f} |", " ".join(f"B{B}:" + ",".join(f"k{k}={res[f'B{B}_k{k}_people{B//k}']:.4f}" for k in (5, 10, 20, 60) if f"B{B}_k{k}_people{B//k}" in res) for B in (600, 1200, 3000)), flush=True)
json.dump(out, open("matrix-rectify-ipipneo.json", "w"), indent=1)
