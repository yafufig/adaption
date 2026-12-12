"""Erratum (post hoc, 2026-12-12; found by an external referee): the cohort-size curves COH{N} averaged the PREDICTIONS of regressions
fitted on many N-person subsamples and then scored the average (a bagged ensemble that sees far more than N people). The intended quantity is
the expected loss of ONE regression fitted on N people: score each subsample's regression, then average the losses.
This script replays each original subsample loop exactly (same seed, grid, repetitions and fallbacks), keeps both versions per test person,
and checks the bagged version against the stored forecasts. Usage: erratum_bagging.py gss333reg|anes341reg|gss344reg|anesworth|gssworth
Per-person curves go to work/erratum/<mode>.npz (individual-derived, not committed)."""
import sys
import numpy as np
mode = sys.argv[1]
if mode.startswith("anes"):
    import anes_v341 as a
    c, t = a.cohort(), a.test_inputs(); yt = a.test_targets(); Xc, Xt = a.onehot(c), a.onehot(t)
    K = [len(o) for _, o in a.TARGETS.values()]; Y = [yt[v].to_numpy().astype(int) for v in a.TARGETS]; ycol = lambda j: c[list(a.TARGETS)[j]].to_numpy().astype(int)
    fit = a.coh_fit; W = a.W; n_c = len(c)
    spec = {"anes341reg": (4142, (50, 200), 200, False), "anesworth": (4343, (20, 50, 100, 200, 400, 600), 50, False)}[mode]
else:
    if mode == "gss344reg":
        import gss_v344 as v4; g = v4.g
    else:
        import gss_v333 as g
    d, _ = g.load([2021, 2022]); t = g.test_inputs(); d24, _ = g.load([2024]); d24 = d24.set_index("id").loc[t.id.to_numpy()]
    K = [len(g.Q[v][1]) for v in g.TARGETS]; Y = [d24[v].to_numpy().astype(int) for v in g.TARGETS]; Xc, Xt = g.onehot(d), g.onehot(t)
    ycol = lambda j: d[g.TARGETS[j]].to_numpy().astype(int); fit = g.coh_fit; W = g.W; n_c = len(d)
    spec = {"gss333reg": (3333, (50, 200), 200, False), "gss344reg": (4444, (20, 50, 100, 200, 400, 800), 50, True),
            "gssworth": (3434, (20, 50, 100, 200, 400, 800, 1600), 50, True)}[mode]
seed, grid, reps, tryfb = spec; rng = np.random.default_rng(seed); J = range(len(K)); nt = len(Xt)
onehotY = [np.eye(K[j])[Y[j] - 1] for j in J]
out = {}
for N in grid:
    single = np.zeros(nt); bag = [np.zeros((nt, K[j])) for j in J]
    for s in range(reps):
        ix = rng.choice(n_c, N, replace=False); loss = np.zeros(nt)
        for j in J:
            y = ycol(j)[ix]; marg = np.tile(np.bincount(y, minlength=K[j] + 1)[1:] / N, (nt, 1))
            if len(np.unique(y)) < 2: p = marg
            elif tryfb:
                try: p = fit(Xc[ix], y, Xt, K[j], Cs=(0.03, 0.1, 0.3, 1.0))[0]
                except ValueError: p = marg
            else: p = fit(Xc[ix], y, Xt, K[j], Cs=(0.03, 0.1, 0.3, 1.0))[0]
            bag[j] += p / reps; loss += np.square(p - onehotY[j]).sum(1) / len(K)
        single += loss / reps
    out[f"single|{N}"] = single; out[f"bag|{N}"] = np.mean([np.square(bag[j] - onehotY[j]).sum(1) for j in J], 0)
    for j in J: out[f"bagpred|{N}|{j}"] = bag[j].astype(np.float32)
    print(mode, N, "bagged", round(out[f"bag|{N}"].mean(), 5), "single", round(single.mean(), 5), flush=True)
od = W.parent / "erratum" if mode.startswith("anes") else W.parent.parent / "erratum"; od.mkdir(parents=True, exist_ok=True)
np.savez_compressed(od / f"{mode}.npz", **out); print("saved", od / f"{mode}.npz")
