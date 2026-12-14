"""v3.58b: amendment to the sealed v3.58 (registered before the v3.58 manifest and before any answer is read): out-of-sample test of the
exponent law b = rho^(1 - gamma) with each model's gamma frozen from the opened blocks (v358b-frozen-gamma.json). English arm.
Usage: gss_v358b.py run   (only after the v3.58 manifest is committed)"""
import json
import numpy as np
import gss_v358 as M
g, b = M.g, M.b
OUT = g.HERE / "gss-v358b-results.json"; FR = json.load(open(g.HERE / "v358b-frozen-gamma.json"))["models"]
def run():
    assert not OUT.exists(), "single run"
    m = json.loads(M.MAN.read_text()); z = np.load(g.ROOT / "work/gss/v358-forecasts.npz"); t = M.test_inputs(); Y = M.targets(); J = len(M.ITEMS); K = [len(M.Q[x][1]) for x in M.ITEMS]
    pid, ide = t.partyid.to_numpy(), t.polviews.to_numpy(); cell = np.where(pid <= 2, 0, np.where(pid >= 4, 2, 1)) * 3 + np.where(ide <= 3, 0, np.where(ide >= 5, 2, 1))
    tested = [mm for mm in b.MODELS if m["gate"][f"en|{mm}"]["passed"] and m["gate"][f"es|{mm}"]["passed"]]
    def per_item(F):
        out = []
        for j, x in enumerate(M.ITEMS):
            y = Y[x].to_numpy(); ok = np.isfinite(y); Yj = np.eye(K[j])[y[ok].astype(int) - 1]; Fj = F[j][ok]; c = cell[ok]; n = len(Yj)
            cY, cF = np.zeros_like(Yj), np.zeros_like(Fj)
            for q in np.unique(c): w = c == q; cY[w] = Yj[w].mean(0); cF[w] = Fj[w].mean(0)
            for l, (f, yy) in {"G": (cF - Fj.mean(0), cY - Yj.mean(0)), "I": (Fj - cF, Yj - cY)}.items():
                fy, ff, y2 = (f * yy).sum() / n, (f * f).sum() / n, (yy * yy).sum() / n
                if ff > 0 and y2 > 0: out.append((l, fy / np.sqrt(ff * y2), fy / ff))
        return out
    o = {"plan": "v3.58b", "models": {}}; ok_m = 0
    for mm in tested:
        R = [r for r in per_item([z[f"en|{mm}|{j}"].astype(float) for j in range(J)]) if r[1] > 0.05 and r[2] > 0]
        x = np.log([r[1] for r in R]); y = np.log([r[2] for r in R])
        mse_law = float(np.mean((y - (1 - FR[mm]["gamma"]) * x) ** 2)); mse_const = float(np.mean((y - FR[mm]["mean_log_b"]) ** 2)); gam_new = float(1 - x @ y / (x @ x))
        o["models"][mm] = {"n": len(R), "mse_law": mse_law, "mse_const": mse_const, "gamma_frozen": FR[mm]["gamma"], "gamma_v358": gam_new}; ok_m += mse_law < mse_const
    Fe = [np.mean([z[f"en|{mm}|{j}"].astype(float) for mm in tested], 0) for j in range(J)]; R = [r for r in per_item(Fe) if r[1] > 0.05 and r[2] > 0]
    x = np.log([r[1] for r in R]); y = np.log([r[2] for r in R]); gam_ens = float(1 - x @ y / (x @ x)); med_single = float(np.median([v["gamma_v358"] for v in o["models"].values()]))
    T = len(tested); o["hypotheses"] = {"H93": {"count_law_beats_constant": ok_m, "of": T, "confirmed": ok_m >= T - 2},
                                        "H94": {"gamma_ensemble": gam_ens, "median_gamma_single": med_single, "confirmed": gam_ens > med_single}}
    json.dump(o, open(OUT, "x"), indent=1)
    for k, v in o["models"].items(): print(f"{k[:30]:30s} n {v['n']} mse law {v['mse_law']:.3f} const {v['mse_const']:.3f} | gamma frozen {v['gamma_frozen']:.2f} new {v['gamma_v358']:.2f}")
    print(o["hypotheses"])
if __name__ == "__main__": run()
