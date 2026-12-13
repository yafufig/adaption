"""Post hoc (2026-12-13), opened IPIP-4: conservative-noisy reader model for the personal LoRA, person by person.
D_F = beta * D_R + eta (D_R: tuned-ridge deviation, the reference signal). Check of the Section 3.11 identity
b = Cov(D_Y, D_F) / Var(D_F) against its reader-model approximation beta * C_YR / (beta^2 V_R + V_eta); then the per-person noise variance
mean_j eta_pj^2 regressed on the person's history properties (as in plora_math_person.py), and the same for the ridge's own deviation size."""
import json, sys
import numpy as np
sys.path.insert(0, ".")
import importlib.util
spec = importlib.util.spec_from_file_location("pp", "plora_math_person.py")
src = open("plora_math_person.py").read().split("def mse(P)")[0]; g = {"__name__": "pp"}; exec(src, g)
Y, L, R, props, n = g["Y"], g["L"], g["R"], g["props"], g["n"]
rng = np.random.default_rng(7); out = {}
for h in range(2):
    F, Rr = L["real"][:, h].astype(float), R["real"][:, h].astype(float); DF, DR, DY = F - F.mean(0), Rr - Rr.mean(0), Y - Y.mean(0)
    beta = (DF * DR).sum() / (DR ** 2).sum(); eta = DF - beta * DR; VR, Ve, CYR = (DR ** 2).sum(), (eta ** 2).sum(), (DY * DR).sum()
    b = (DF * DY).sum() / (DF ** 2).sum(); b_model = beta * CYR / (beta ** 2 * VR + Ve)
    noise_share = Ve / (DF ** 2).sum(); bR = CYR / VR
    P = props(h); names = list(P); X1 = np.column_stack([np.ones(n)] + [(P[k] - P[k].mean()) / P[k].std() for k in names])
    t = (eta ** 2).mean(1); base = t.mean(); coef = np.linalg.lstsq(X1, t, rcond=None)[0][1:]
    bs = np.array([np.linalg.lstsq(X1[i], t[i], rcond=None)[0][1:] for i in (rng.integers(0, n, n) for _ in range(1000))])
    r2 = 1 - ((t - X1 @ np.linalg.lstsq(X1, t, rcond=None)[0]) ** 2).sum() / ((t - t.mean()) ** 2).sum()
    q = np.quantile(P["atypicality"], [0, .2, .4, .6, .8, 1]); qi = np.clip(np.searchsorted(q, P["atypicality"], side="right") - 1, 0, 4)
    by_q = [{"atyp_quintile": int(k + 1), "eta2": float(t[qi == k].mean()), "DR2": float((DR[qi == k] ** 2).mean()), "local_b": float((DF[qi == k] * DY[qi == k]).sum() / (DF[qi == k] ** 2).sum())} for k in range(5)]
    out[["EXT+AGR", "EST+OPN"][h]] = {"beta": float(beta), "b": float(b), "b_reader_model": float(b_model), "ridge_b": float(bR), "noise_share_of_forecast_variance": float(noise_share),
        "mean_eta2": float(base), "eta2_R2": float(r2), "eta2_coef_per_SD": {k: [float(coef[i]), float(np.percentile(bs[:, i], 2.5)), float(np.percentile(bs[:, i], 97.5))] for i, k in enumerate(names)},
        "by_atypicality_quintile": by_q}
json.dump(out, open("plora-math-noise.json", "w"), indent=1)
for k, v in out.items():
    print("==", k, {q: round(w, 3) for q, w in v.items() if isinstance(w, float)})
    print("  eta2 per SD:", {q: f"{w[0]:+.3f}[{w[1]:+.3f},{w[2]:+.3f}]" for q, w in v["eta2_coef_per_SD"].items()})
    print("  by atypicality quintile:", [(d["atyp_quintile"], round(d["eta2"], 3), round(d["DR2"], 3), round(d["local_b"], 2)) for d in v["by_atypicality_quintile"]])
