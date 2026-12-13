"""Exploratory (post hoc, 2026-12-13): exact orthogonal error ledger and Grether weights for every predictor in every sealed block.

For item j with test people p and answer columns k (one-hot options, or the 1-5 score for personality), forecast F and answer Y, write
F = muF + DF and Y = muY + DY with mu the mean over people. Then, exactly,
  mean_p sum_k (F - Y)^2 = sum_k (muF - muY)^2  +  mean_p sum_k (DF - DY)^2.                       (level + person)
Level: over all item-columns, r = muF - muY regressed on d = muY with intercept: r = c + (a - 1) d + e, and by Pythagoras
  sum r^2 = N rbar^2 (O, global offset) + (1 - a)^2 sum (d - dbar)^2 (C, compression; a = population slope) + sum e^2 (I, item-specific).
Person (pooled over items): with W = sum DY^2, V = sum DF^2, Cv = sum DF DY, rho^2 = Cv^2 / (V W), b = Cv / V (calibration slope),
  sum (DF - DY)^2 = W (1 - rho^2) + V (1 - b)^2,  the second term (B, boldness) being what the best rescaling of DF removes.
With a reference R (full-cohort regression), W (1 - rho^2) = W (1 - rho_R^2) [left by the reference] + W (rho_R^2 - rho^2) [S, structure deficit].
Added information: W (rho_RF^2 - rho_R^2), rho_RF^2 the R^2 of DY on (DR, DF) jointly.
Grether weights (linear): population beta1 = slope of muF on muR across item-columns; person beta2 = slope of DF on DR (pooled);
  a Bayes-consistent reader that uses the reference's information has beta1 = beta2 = 1; beta2 / beta1 > 1 is base-rate neglect.
Logit Grether (opinion blocks): logit F = g0 + g1 logit piR + g2 (logit R - logit piR) over person-item-options, piR = mean of R over people.
All components are reported per item (divided by the number of items). Usage: error_ledger.py v333|v344|v346|v351|v352|v341|v353|ipipneo|ipip4"""
import json, sys
import numpy as np
blk = sys.argv[1]
def items_from_blocks():
    src = open("tree_decomp.py").read().split("J = range(len(items))")[0]; g = {"__name__": "x"}; exec(src, g)
    out, refname = {}, ("COH" if f"COH|0" in g["z"].files else None)
    for j in range(len(g["items"])):
        y = np.asarray(g["Yraw"][j], float); ok = np.isfinite(y) & (np.nan_to_num(y) >= 1); K = g["K"][j]
        Y = np.eye(K)[y[ok].astype(int) - 1]
        out[j] = {"Y": Y, "F": {nm: g["z"][f"{nm}|{j}"].astype(float)[ok] for nm in g["names"] if f"{nm}|{j}" in g["z"].files}}
    return out, refname, True
def items_ipipneo():
    import ipipneo_v354 as V
    from pilot_worth import ridge  # noqa: reuses the CV ridge
    raise SystemExit
def ledger(items, refname, logit):
    names = list(items[0]["F"]); J = len(items); res = {}
    for nm in names:
        rr, dd, mF, mR = [], [], [], []; W = V = Cv = VR = CFR = CYR = 0.0; Lx, Ly = [], []
        for it in items.values():
            Y, F = it["Y"], it["F"][nm]; muY, muF = Y.mean(0), F.mean(0); DY, DF = Y - muY, F - muF
            rr.extend(muF - muY); dd.extend(muY); mF.extend(muF); W += (DY ** 2).sum(1).mean(); V += (DF ** 2).sum(1).mean(); Cv += (DF * DY).sum(1).mean()
            if refname:
                R = it["F"][refname]; muR = R.mean(0); DR = R - muR; mR.extend(muR)
                VR += (DR ** 2).sum(1).mean(); CFR += (DF * DR).sum(1).mean(); CYR += (DY * DR).sum(1).mean()
                if logit and nm != refname:
                    lg = lambda p: np.log(np.clip(p, 5e-3, 1 - 5e-3) / (1 - np.clip(p, 5e-3, 1 - 5e-3)))
                    pi = np.broadcast_to(muR, R.shape); Lx.append(np.column_stack([np.ones(R.size), lg(pi).ravel(), (lg(R) - lg(pi)).ravel()])); Ly.append(lg(F).ravel())
        r, d = np.array(rr), np.array(dd); A = np.column_stack([np.ones_like(d), d]); coef = np.linalg.lstsq(A, r, rcond=None)[0]; e = r - A @ coef
        O = len(r) * r.mean() ** 2; C = coef[1] ** 2 * ((d - d.mean()) ** 2).sum(); I = (e ** 2).sum()
        rho2 = Cv ** 2 / (V * W) if V > 0 else 0.0; b = Cv / V if V > 0 else float("nan"); Bold = V * (1 - b) ** 2 if V > 0 else 0.0
        o = {"mse": float((r ** 2).sum() / J + (W - 2 * Cv + V) / J), "O": O / J, "C": C / J, "I": I / J, "B": Bold / J, "W1mrho2": W * (1 - rho2) / J,
             "pop_slope_a": float(1 + coef[1]), "calib_slope_b": float(b), "rho": float(np.sqrt(rho2)) * (1 if Cv >= 0 else -1)}
        assert abs(o["mse"] - (o["O"] + o["C"] + o["I"] + o["B"] + o["W1mrho2"])) < 1e-9
        if refname:
            rhoR2 = CYR ** 2 / (VR * W); M = np.array([[VR, CFR], [CFR, V]]); c = np.array([CYR, Cv])
            rhoRF2 = float(c @ np.linalg.solve(M, c) / W) if V > 0 and nm != refname else rhoR2
            mF_, mR_ = np.array(mF), np.array(mR)
            o.update({"S_struct_deficit": W * (rhoR2 - rho2) / J, "left_by_ref": W * (1 - rhoR2) / J, "added_info": W * (rhoRF2 - rhoR2) / J,
                      "beta1_pop": float(np.polyfit(mR_, mF_, 1)[0]), "beta2_person": float(CFR / VR)})
            o["neglect_ratio"] = o["beta2_person"] / o["beta1_pop"]
            if Lx:
                X, Yl = np.vstack(Lx), np.concatenate(Ly); g = np.linalg.lstsq(X, Yl, rcond=None)[0]; o.update({"logit_g1_prior": float(g[1]), "logit_g2_evidence": float(g[2])})
        res[nm] = o
    return res
if blk in ("ipipneo", "ipip4"):
    from pathlib import Path
    if blk == "ipipneo":
        import ipipneo_v354 as V
        from pilot_worth import ridge
        z = np.load(V.W / "forecasts.npz"); te, ca = V.people(); Yt = V.targets("test").iloc[:, 1:].to_numpy(float); Yc = V.targets("cal").iloc[:, 1:].to_numpy(float)
        Rf = ridge(ca.iloc[:, 1:].to_numpy(float), Yc, te.iloc[:, 1:].to_numpy(float)); ev = lambda P: (P * np.arange(1, 6)).sum(-1)
        Fs = {m: ev(z[f"{m}|test"].astype(float)) for m in (*V.MODELS, "ensemble9") if m != "gemma-4-26b-a4b-it"}; Fs["RIDGE400"] = Rf
        items = {j: {"Y": Yt[:, [j]], "F": {k: v[:, [j]] for k, v in Fs.items()}} for j in range(Yt.shape[1])}
        res = ledger(items, "RIDGE400", False)
    else:
        sys.path.insert(0, "."); from adapter_identity_ipip import load_ipip
        Wd = Path("/Users/fufig/Documents/Codex/2026-12-01/b/adaption-handoff/work"); _, test, *_ = load_ipip(Wd / "adapter-evidence/ipip50.zip", offset=10800); Y = test[:, 20:30].astype(float)
        P = {f.stem[5:]: np.load(f, allow_pickle=True)["real"].astype(float) for f in sorted((Wd / "ipip4").glob("pred-*.npz")) if not f.stem.endswith(("P0_midpoint", "P1_item_mean"))}
        per = []
        for h in range(2):
            items = {j: {"Y": Y[:, [j]], "F": {k: v[:, h, [j]] for k, v in P.items()}} for j in range(10)}; per.append(ledger(items, "P4cv_ridge", False))
        res = {k: {q: float(np.mean([per[0][k][q], per[1][k][q]])) for q in per[0][k]} for k in per[0]}
else:
    items, refname, _ = items_from_blocks(); res = ledger(items, refname, True)
json.dump(res, open(f"error-ledger-{blk}.json", "w"), indent=1)
print("==", blk)
for k, o in res.items():
    s = f"{k[:28]:28s} mse {o['mse']:.4f} | O {o['O']:.4f} C {o['C']:.4f} I {o['I']:.4f} B {o['B']:.4f} rest {o['W1mrho2']:.4f} | a {o['pop_slope_a']:.2f} b {o['calib_slope_b']:.2f}"
    if "beta2_person" in o: s += f" | S {o['S_struct_deficit']:+.4f} add {o['added_info']:.4f} | b1 {o['beta1_pop']:.2f} b2 {o['beta2_person']:.2f}" + (f" | g1 {o['logit_g1_prior']:.2f} g2 {o['logit_g2_evidence']:.2f}" if "logit_g1_prior" in o else "")
    print(s)
