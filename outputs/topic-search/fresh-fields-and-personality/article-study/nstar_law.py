"""Post hoc (2026-12-13): a closed-form exchange rate. The ridge learning curve on IPIP-NEO (pilot-worth-ipipneo.json, N = 10..400) is fitted
by MSE(N) = L + kappa / N on N >= 20. A predictor with error M is then worth N* = kappa / (M - L) people. With the error ledger
(error-ledger-ipipneo.json), a level repair that removes O + C + I exactly would raise N* to kappa / (M - O - C - I - L), and also removing
boldness to kappa / (M - O - C - I - B - L): the ceiling a pilot can approach. Compared with the interpolated N* of the model alone and with
pilots of 10 and 50 people."""
import json
import numpy as np
pw = json.load(open("pilot-worth-ipipneo.json")); led = json.load(open("error-ledger-ipipneo.json")); cur = {int(k): v for k, v in pw["ridge_curve"].items()}
Ns = np.array([n for n in sorted(cur) if n >= 20], float); M = np.array([cur[int(n)] for n in Ns]); A = np.column_stack([np.ones_like(Ns), 1 / Ns]); L, kap = np.linalg.lstsq(A, M, rcond=None)[0]
fit_err = float(np.max(np.abs(A @ [L, kap] - M))); ns = lambda m: float(kap / (m - L)) if m > L else float("inf")
out = {"L": float(L), "kappa": float(kap), "max_fit_error": fit_err, "models": {}}
for m, r in pw["models"].items():
    if m not in led: continue
    l = led[m]; M0 = l["mse"]
    out["models"][m] = {"N*_law_model": ns(M0), "N*_interp_model": r["none_N*"], "N*_law_level_repaired": ns(M0 - l["O"] - l["C"] - l["I"]), "N*_law_level_and_scale_repaired": ns(M0 - l["O"] - l["C"] - l["I"] - l["B"]),
                        "N*_interp_pilot10": r["pilot10_N*"], "N*_interp_pilot50": r["pilot50_N*"], "N*_law_pilot50": ns(r["pilot50"])}
    print(f"{m[:26]:26s}", {k: (round(v) if isinstance(v, float) and np.isfinite(v) else v) for k, v in out["models"][m].items()})
print("L", round(L, 4), "kappa", round(kap, 2), "max fit error", round(fit_err, 4))
json.dump(out, open("nstar-law-ipipneo.json", "w"), indent=1)
