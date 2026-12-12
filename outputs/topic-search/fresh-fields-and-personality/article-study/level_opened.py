"""Exploratory (post hoc, 2026-12-12): does the level correction of v3.51/v3.52 also hold on the three opened surveys (ANES 2024, GSS v3.44
spending items, GSS v3.33 opinions)? For each model: uncorrected individual N*, and individual N* after shifting the model's mean predicted
distribution per item to the answer distribution of the same N cohort people (crossing with the regression on those N people).
Usage: level_opened.py anes|gss344|gss333 -> level-opened-<mode>.json (aggregates only)."""
import json, sys
import numpy as np
mode = sys.argv[1]
if mode == "anes":
    import anes_v341 as a
    c, t = a.cohort(), a.test_inputs(); yt = a.test_targets(); Xc, Xt = a.onehot(c), a.onehot(t); z = np.load(a.W / "forecasts.npz")
    K = [len(o) for _, o in a.TARGETS.values()]; Y = [yt[v].to_numpy().astype(int) for v in a.TARGETS]; ycol = [c[v].to_numpy().astype(int) for v in a.TARGETS]
    fit = a.coh_fit; models = (*a.NINE, "ensemble9"); grid = (20, 50, 100, 200, 400, 800); seed = 7171
    R = {}
    for f in ("web.jsonl", "web2.jsonl", "web3.jsonl"):
        for l in (a.W / f).open(): q = json.loads(l); R[q["id"]] = a.parse(q.get("text") or "")
    ids = [str(int(i)) for i in t.V240001]; MP = {m: [z[f"{m}|{j}"].astype(float) for j in range(7)] for m in models}
    MP["gpt-6.2 (800)"] = [np.array([R[i][j] if R.get(i) else z[f"P1|{j}"][0] for i in ids]) for j in range(7)]
else:
    if mode == "gss344":
        import gss_v344 as v4; g = v4.g; grid = (20, 50, 100, 200, 400, 800, 1600)
    else:
        import gss_v333 as g; grid = (20, 50, 100, 200, 400, 800, 1600, 3200)
    d, _ = g.load([2021, 2022]); t = g.test_inputs(); d24, _ = g.load([2024]); d24 = d24.set_index("id").loc[t.id.to_numpy()]; z = np.load(g.W / "forecasts.npz")
    K = [len(g.Q[v][1]) for v in g.TARGETS]; Y = [d24[v].to_numpy().astype(int) for v in g.TARGETS]; ycol = [d[v].to_numpy().astype(int) for v in g.TARGETS]
    Xc, Xt = g.onehot(d), g.onehot(t); fit = g.coh_fit; seed = 7272
    models = tuple(g.MODELS) + (("ensemble9",) if mode == "gss344" else ()); MP = {m: [z[f"{m}|{j}"].astype(float) for j in range(len(K))] for m in models}
J = range(len(K)); OH = [np.eye(K[j])[Y[j] - 1] for j in J]; nc = len(ycol[0])
def ind(P): return float(np.mean([np.square(P[j] - OH[j]).sum(1).mean() for j in J]))
def shift(P, lev):
    out = []
    for j in J:
        q = np.clip(P[j] + (lev[j] - P[j].mean(0)), 1e-6, None); out.append(q / q.sum(1, keepdims=True))
    return out
rng = np.random.default_rng(seed); curve = {}; hy = {m: {} for m in MP}
for N in grid:
    a_, h_ = [], {m: [] for m in MP}
    for s in range(40):
        ix = rng.choice(nc, N, replace=False); P = []; lev = []
        for j in J:
            y = ycol[j][ix]; lv = np.bincount(y, minlength=K[j] + 1)[1:] / N; lev.append(lv); m_ = np.tile(lv, (len(Xt), 1))
            if len(np.unique(y)) < 2: P.append(m_); continue
            try: P.append(fit(Xc[ix], y, Xt, K[j], Cs=(0.03, 0.1, 0.3, 1.0))[0])
            except ValueError: P.append(m_)
        a_.append(ind(P))
        for m in MP: h_[m].append(ind(shift(MP[m], lev)))
    curve[N] = float(np.mean(a_))
    for m in MP: hy[m][N] = float(np.mean(h_[m])) - curve[N]
    print(mode, N, round(curve[N], 4), flush=True)
def nstar(e):
    Ns = sorted(curve); B = [curve[n] for n in Ns]
    if e >= B[0]: return 20.0, "<="
    for (n0, b0), (n1, b1) in zip(zip(Ns, B), zip(Ns[1:], B[1:])):
        if b1 <= e <= b0 and b0 > b1: return float(np.exp(np.log(n0) + (np.log(n1) - np.log(n0)) * (b0 - e) / (b0 - b1))), ""
    return float(Ns[-1]), ">="
def cross(dd):
    Ns = sorted(dd)
    if dd[Ns[0]] >= 0: return 20.0, "<="
    for n0, n1 in zip(Ns, Ns[1:]):
        if dd[n0] < 0 <= dd[n1]: return float(np.exp(np.log(n0) + (np.log(n1) - np.log(n0)) * (-dd[n0]) / (dd[n1] - dd[n0]))), ""
    return float(Ns[-1]), ">="
out = {"note": __doc__, "curve": curve, "models": {m: {"ind": nstar(ind(MP[m])), "ind_level_sameN": cross(hy[m])} for m in MP}}
json.dump(out, open(f"level-opened-{mode}.json", "w"), indent=1, default=float)
for m, r in out["models"].items(): print(f"{m:34s}", {k: f"{x[1]}{x[0]:.0f}" for k, x in r.items()})
