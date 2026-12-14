"""Post hoc (2026-12-14): three candidate regularities on the sealed v3.58 English forecasts and the opened blocks.
(1) Sharpness: per model, mean entropy of its per-person forecast distributions (normalised by log K) against its frozen gamma.
(2) Low rank: the model x item-option matrix of level errors (mu_F - mu_Y); share of variance of the first principal component and the fit
    of a rank-1 'item difficulty x model susceptibility' law, per block.
(3) Size: gamma against family size (larger vs smaller model)."""
import json, sys
import numpy as np
fr = json.load(open("v358b-frozen-gamma.json"))["models"]; models = list(fr)
z = np.load("/Users/fufig/Documents/Codex/2026-12-01/b/adaption-handoff/work/gss/v358-forecasts.npz"); J = 12
ent = {}
for m in models:
    H = []
    for j in range(J):
        P = np.clip(z[f"en|{m}|{j}"].astype(float), 1e-9, 1); K = P.shape[1]; H.append((-(P * np.log(P)).sum(1) / np.log(K)).mean())
    ent[m] = float(np.mean(H))
g = np.array([fr[m]["gamma"] for m in models]); e = np.array([ent[m] for m in models])
from scipy.stats import spearmanr
r = float(np.corrcoef(g, e)[0, 1]); rs = float(spearmanr(g, e)[0])
print("(1) gamma vs mean normalised forecast entropy: Pearson", round(r, 2), "Spearman", round(rs, 2)); [print(f"   {m[:30]:30s} gamma {fr[m]['gamma']:.2f} entropy {ent[m]:.3f}") for m in models]
out = {"sharpness": {"pearson": r, "spearman": rs, "entropy": ent}}
# (2) low rank across blocks, using unify-level P components is not needed: recompute level errors from calib-direction inputs
import glob
lr = {}
for f in sorted(glob.glob("error-ledger-v3*.json")):
    pass
print("(2) see low-rank step below"); json.dump(out, open("hidden-laws.json", "w"), indent=1)
