"""Post hoc (2026-12-14): an answer-free diagnostic. Per block, each model's mean normalised forecast entropy (needs no answers) against its
gamma frozen in v358b-frozen-gamma.json; Spearman correlation across the nine models by block."""
import json, numpy as np
from scipy.stats import spearmanr
fr = json.load(open("v358b-frozen-gamma.json"))["models"]; M = list(fr); W = "/Users/fufig/Documents/Codex/2026-12-01/b/adaption-handoff/work"
src = {"ANES v3.41": (f"{W}/anes/v341/forecasts.npz", "{m}|{j}"), "ANES v3.53": (f"{W}/anes/v353/forecasts.npz", "{m}|{j}"), "ANES v3.55": (f"{W}/anes/v355/forecasts.npz", "{m}|{j}"),
       "GSS v3.51": (f"{W}/gss/v351/forecasts.npz", "{m}|{j}"), "GSS v3.52": (f"{W}/gss/v352/forecasts.npz", "{m}|{j}"), "GSS v3.56": (f"{W}/gss/v356/forecasts.npz", "{m}|{j}"),
       "GSS v3.57 es": (f"{W}/gss/v357/forecasts.npz", "{m}|{j}"), "GSS v3.58 en": (f"{W}/gss/v358-forecasts.npz", "en|{m}|{j}"), "GSS v3.58 es": (f"{W}/gss/v358-forecasts.npz", "es|{m}|{j}")}
out = {}
for name, (f, pat) in src.items():
    try: z = np.load(f)
    except FileNotFoundError: print(name, "missing"); continue
    E = []
    for m in M:
        H = []; j = 0
        while pat.format(m=m, j=j) in z.files:
            P = np.clip(z[pat.format(m=m, j=j)].astype(float), 1e-9, 1); H.append((-(P * np.log(P)).sum(1) / np.log(P.shape[1])).mean()); j += 1
        E.append(np.mean(H) if H else np.nan)
    rs = float(spearmanr([fr[m]["gamma"] for m in M], E, nan_policy="omit")[0]); out[name] = {"spearman": rs, "entropy": dict(zip(M, map(float, E)))}
    print(f"{name:14s} Spearman(gamma, entropy) = {rs:+.2f}")
json.dump(out, open("entropy-gamma.json", "w"), indent=1)
