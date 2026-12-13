"""Post hoc (2026-12-13), opened IPIP-4 only: per-person error ledger of the personal LoRA (Qwen3-0.6B, T1) against the tuned ridge (P4cv),
and its dependence on properties of the person's history data.

Telescoping, exact per person p (history h fixed; muY item means of the test people; DF = F - muF; b pooled calibration slope):
  MSE_F,p - MSE_ridge,p = [MSE_F - MSE_{muY+DF}]_p (level) + [MSE_{muY+DF} - MSE_{muY+b DF}]_p (boldness) + [MSE_{muY+b DF} - MSE_ridge]_p (structure).
Population means of the first two parts equal the Section 3.11 ledger terms O+C+I and B exactly.
Pairing gain per person: MSE with within-key shuffled history (mean of 4) minus MSE with the real history.
Person properties (history columns only, raw 1-5): extremity (share of 1 or 5), acquiescence (mean raw answer), within-person SD,
inconsistency (mean SD of keyed answers within each domain), atypicality (distance of the keyed history from the training mean,
standardised), and ridge predictability (MSE of the training item means minus MSE of ridge for the person; uses targets, reported apart).
Standardised OLS coefficients (per SD of the property), 1000 person bootstraps, averaged over the two histories."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, ".")
from adapter_identity_ipip import load_ipip
W = Path("/Users/fufig/Documents/Codex/2026-12-01/b/adaption-handoff/work")
train, test, _, histories, *_ = load_ipip(W / "adapter-evidence/ipip50.zip", offset=10800)
Y = test[:, 20:30].astype(float); Ytr = train[:, 20:30].astype(float); n = len(Y)
L = np.load(W / "ipip4/pred-T1_personal_lora.npz", allow_pickle=True); R = np.load(W / "ipip4/pred-P4cv_ridge.npz", allow_pickle=True)
rng = np.random.default_rng(20261213)
def props(h):
    cols, groups = histories[h]; X = test[:, cols].astype(float); Xt = train[:, cols].astype(float)
    # keyed: groups[0], groups[2] are one key per domain in load order; recover direction by correlation with domain total in training
    K = X.copy(); Kt = Xt.copy(); dom = []
    for gi, g in enumerate(groups):
        tot = Xt[:, g].mean(1); other = [gg for gj, gg in enumerate(groups) if gj != gi and (gj // 2) == (gi // 2)][0]
        sign = np.sign(np.corrcoef(tot, Xt[:, other].mean(1))[0, 1])  # opposite keys correlate negatively
        dom.append((gi // 2, g, gi % 2))
    # reverse-key the second group of each domain if the two groups correlate negatively
    for d in (0, 1):
        g0, g1 = groups[2 * d], groups[2 * d + 1]
        if np.corrcoef(Xt[:, g0].mean(1), Xt[:, g1].mean(1))[0, 1] < 0: K[:, g1] = 6 - K[:, g1]; Kt[:, g1] = 6 - Kt[:, g1]
    incons = np.mean([K[:, np.concatenate([groups[2 * d], groups[2 * d + 1]])].std(1) for d in (0, 1)], 0)
    mu, sd = Kt.mean(0), Kt.std(0); atyp = np.sqrt((((K - mu) / sd) ** 2).mean(1))
    return {"extremity": np.isin(X, (1, 5)).mean(1), "acquiescence": X.mean(1), "within_sd": X.std(1), "inconsistency": incons, "atypicality": atyp}
def mse(P): return ((P - Y) ** 2).mean(1)
out = {"per_history": {}}; coefs = {}
for h in range(2):
    F, Rr = L["real"][:, h].astype(float), R["real"][:, h].astype(float); muY = Y.mean(0); DF = F - F.mean(0); DY = Y - muY
    b = (DF * DY).sum() / (DF ** 2).sum()
    lev = mse(F) - mse(muY + DF); bold = mse(muY + DF) - mse(muY + b * DF); struct = mse(muY + b * DF) - mse(Rr); exc = mse(F) - mse(Rr)
    assert np.allclose(lev + bold + struct, exc)
    pairL = np.mean([mse(L["perm"][:, h, k].astype(float)) for k in range(4)], 0) - mse(F)
    pairR = np.mean([mse(R["perm"][:, h, k].astype(float)) for k in range(4)], 0) - mse(Rr)
    P = props(h); P["ridge_predictability"] = mse(np.broadcast_to(Ytr.mean(0), Y.shape)) - mse(Rr)
    names = list(P); X = np.column_stack([(P[k] - P[k].mean()) / P[k].std() for k in names]); X1 = np.column_stack([np.ones(n), X])
    hist = {"b_pooled": float(b), "mean_excess": float(exc.mean()), "mean_level": float(lev.mean()), "mean_boldness": float(bold.mean()), "mean_structure": float(struct.mean()),
            "mean_pairing_lora": float(pairL.mean()), "mean_pairing_ridge": float(pairR.mean()),
            "share_people_excess_gt0": float((exc > 0).mean()), "corr_boldness_with_DF_norm": float(np.corrcoef(bold, (DF ** 2).mean(1))[0, 1])}
    for tname, t in (("excess", exc), ("boldness", bold), ("structure", struct), ("level", lev), ("pairing_lora", pairL), ("pairing_ridge", pairR)):
        beta = np.linalg.lstsq(X1, t, rcond=None)[0][1:]
        bs = np.array([np.linalg.lstsq(X1[i], t[i], rcond=None)[0][1:] for i in (rng.integers(0, n, n) for _ in range(1000))])
        r2 = 1 - ((t - X1 @ np.linalg.lstsq(X1, t, rcond=None)[0]) ** 2).sum() / ((t - t.mean()) ** 2).sum()
        hist[tname] = {"R2": float(r2), "coef_per_SD": {k: [float(beta[i]), float(np.percentile(bs[:, i], 2.5)), float(np.percentile(bs[:, i], 97.5))] for i, k in enumerate(names)}}
    # LoRA forecast spread vs person properties: which data make the adapter move far from its mean
    s = np.sqrt((DF ** 2).mean(1)); hist["corr_forecast_spread_with"] = {k: float(np.corrcoef(s, P[k])[0, 1]) for k in names}
    sR = np.sqrt(((Rr - Rr.mean(0)) ** 2).mean(1)); hist["ridge_corr_forecast_spread_with"] = {k: float(np.corrcoef(sR, P[k])[0, 1]) for k in names}
    out["per_history"][["EXT+AGR", "EST+OPN"][h]] = hist
json.dump(out, open("plora-math-person.json", "w"), indent=1)
for hn, hh in out["per_history"].items():
    print("==", hn, {k: round(v, 4) for k, v in hh.items() if isinstance(v, float)})
    for t in ("excess", "boldness", "structure", "pairing_lora", "pairing_ridge"):
        print(f"  {t:13s} R2 {hh[t]['R2']:.3f}", {k: f"{v[0]:+.3f}[{v[1]:+.3f},{v[2]:+.3f}]" for k, v in hh[t]["coef_per_SD"].items()})
    print("  LoRA spread corr", {k: round(v, 2) for k, v in hh["corr_forecast_spread_with"].items()})
    print("  ridge spread corr", {k: round(v, 2) for k, v in hh["ridge_corr_forecast_spread_with"].items()})
