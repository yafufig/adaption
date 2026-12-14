"""Post hoc (2026-12-14), ANES v3.55: Brunswik lens model of each language model as a judge of respondents (Tucker 1964).
Cues = the persona one-hot features the models saw. For each item-option (person-level deviations, all test people answering the item):
  R_e = corr(answer, linear prediction of the answer from the cues)          (environmental predictability; in-sample, cohort-free)
  R_s = corr(model forecast, linear prediction of the forecast from the cues) (judge consistency)
  G   = corr(the two linear predictions)                                      (matching of cue weights)
  C   = corr(the two residuals)                                               (unmodelled agreement)
  r_a = corr(model forecast, answer)                                          (achievement); Tucker: r_a = G R_e R_s + C sqrt(1-R_e^2) sqrt(1-R_s^2).
Also Goldberg's bootstrapping: achievement of the linear model of the judge (G R_e) against the judge itself (r_a). Ridge with a small penalty
to stabilise; R_e and R_s are fitted on the test people (descriptive). Averaged over item-options weighted by answer variance."""
import json
import numpy as np, anes_v341 as a, anes_v355 as M
z = np.load(M.W / "forecasts.npz"); yt = M.test_targets(); t = M.test_inputs(); X = a.onehot(t).astype(float); X = X[:, X.std(0) > 0]; X = (X - X.mean(0)) / X.std(0)
def lin(Xs, y, lam=5.0):
    A = Xs.T @ Xs + lam * np.eye(Xs.shape[1]); return Xs @ np.linalg.solve(A, Xs.T @ (y - y.mean())) + y.mean()
cor = lambda u, v: float(np.corrcoef(u, v)[0, 1]) if u.std() > 0 and v.std() > 0 else np.nan
out = {}
for m in (*a.NINE, "ensemble"):
    rows = []
    for j, v in enumerate(M.ITEMS):
        y = yt[v].to_numpy(); ok = ~np.isnan(y); K = len(M.Q[v][1]); OH = np.eye(K)[y[ok].astype(int) - 1]
        F = np.mean([z[f"{mm}|{j}"].astype(float) for mm in a.NINE], 0) if m == "ensemble" else z[f"{m}|{j}"].astype(float); F = F[ok]; Xs = X[ok]
        for k in range(K):
            yk, fk = OH[:, k], F[:, k]
            if yk.std() == 0 or fk.std() == 0: continue
            pe, ps = lin(Xs, yk), lin(Xs, fk); Re, Rs, G = cor(yk, pe), cor(fk, ps), cor(pe, ps); C = cor(yk - pe, fk - ps); ra = cor(fk, yk)
            rows.append((yk.var(), Re, Rs, G, C, ra, G * Re))
    R = np.array(rows); w = R[:, 0] / R[:, 0].sum(); avg = lambda c: float(np.nansum(w * R[:, c]))
    out[m] = {"R_e": avg(1), "R_s": avg(2), "G": avg(3), "C": avg(4), "achievement": avg(5), "linear_model_of_judge": avg(6)}
    o = out[m]; print(f"{m[:30]:30s} R_e {o['R_e']:.3f} R_s {o['R_s']:.3f} G {o['G']:.3f} C {o['C']:.3f} | achievement {o['achievement']:.3f} | linear model of judge {o['linear_model_of_judge']:.3f}")
json.dump(out, open("lens-model-v355.json", "w"), indent=1)
