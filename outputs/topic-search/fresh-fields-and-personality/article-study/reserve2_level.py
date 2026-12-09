"""v3.25, descriptive: level and deviation parts of the means-prompt loss on reserve rows 800-1599.

The plan lists this decomposition as descriptive; reserve2.py stored only the squared item bias. This file was written
AFTER the single registered run and after its results were seen. It calls no model and changes no verdict.
Paper definition (Section 3.5): X-mc replaces X's item means, estimated on the 400 training people, with the cohort means;
L = MSE(X) - MSE(X-mc), D = MSE(X-mc) - MSE(P1), so L + D = MSE(X) - MSE(P1). Also stored: how far the mean forecast lies
from the averages printed in the prompt, and the penalty that cross-validation chose for P4-CV.
"""
import json
import numpy as np
import reserve2 as r


def main():
    train, st, H = r.cohort(); Y = train[:, r.T].astype(float); p1 = Y.mean(0); x, y = r.inputs(), r.targets(); n = len(y)
    z = np.load(r.W / "arrays.npz"); fold = np.random.default_rng(0).permutation(2000) % 5
    F = {"P1": np.broadcast_to(p1, (2, n, 10)), "P4-CV": np.array([r.tuned(train[:, c].astype(float), Y, x[:, c], fold) for c in H])}
    F |= {f"M|{m}": z[f"M|{m}|res"] for m in r.MODELS} | {f"B|{r.G}": z[f"B|{r.G}|res"]}
    tr = {f"M|{m}": z[f"M|{m}|tr"] for m in r.MODELS} | {f"B|{r.G}": r.base_train()}
    dr = np.random.default_rng(42).integers(n, size=(10000, n)); pm = lambda f: np.square(f - y).mean((0, 2)); e1 = pm(F["P1"])
    ci = lambda d: {"mean": float(d.mean()), "ci95": np.quantile(d[dr].mean(1), [.025, .975]).tolist()}
    o = {"plan": "v3.25 descriptive, computed after the registered run", "n_people": n, "rows": {}}
    for k, f in F.items():
        e = pm(f); o["rows"][k] = {"mse": float(e.mean()), "person_sd_of_forecast": float(f.std(1).mean())}
        if k in tr:
            mc = pm(f - tr[k].mean(1, keepdims=True) + p1); shift = tr[k].mean((0, 1)) - p1
            o["rows"][k] |= {"L": ci(e - mc), "D": ci(mc - e1), "mse_mc": float(mc.mean()), "mc_minus_P4CV": ci(mc - pm(F["P4-CV"])),
                             "mean_abs_shift_from_cohort_means": float(np.abs(shift).mean()), "max_abs_shift": float(np.abs(shift).max()), "shift_per_item": shift.round(3).tolist()}
    al = []
    for c in H:
        X = train[:, c].astype(float); e = np.zeros(len(r.ALPH))
        for k in range(5):
            for i, p in enumerate(r.ridge(X[fold != k], Y[fold != k], X[fold == k], r.ALPH)): e[i] += np.square(p - Y[fold == k]).sum()
        al.append(float(r.ALPH[e.argmin()]))
    o["p4cv_alpha_per_history"] = al; o["cohort_item_means"] = p1.round(3).tolist(); o["target_person_sd"] = float(y.std(0).mean())
    s = json.loads((r.HERE / "reserve2-results.json").read_text())
    for m in r.MODELS: assert abs(s["models"][m]["mse"] - o["rows"][f"M|{m}"]["mse"]) < 1e-9
    assert abs(s["mse"]["P4-CV"] - o["rows"]["P4-CV"]["mse"]) < 1e-9 and abs(s["mse"]["P1"] - o["rows"]["P1"]["mse"]) < 1e-9
    (r.HERE / "reserve2-level.json").write_text(json.dumps(o, indent=1) + "\n")
    print(json.dumps(o, indent=1))


main()
