"""Exploratory (post hoc, 2026-12-12; data already opened): is a model's exchange rate N* the same for every research task?
For each survey, the regression is refitted on N-person cohort subsamples (one fit scored at a time) and each fit is scored on four tasks:
  individual = mean per-person Brier;  marginal = mean over items of the total variation distance between the mean predicted and the observed answer distribution;
  gap = mean over items of the TV error of the Democrat-minus-Republican difference in answer distributions;  cells = size-weighted mean TV over party x ideology cells.
N*_task = log-linear interpolation of the N at which the regression's mean task error equals the model's. Usage: task_nstar.py anes|gss344|gss333"""
import json, sys
import numpy as np
mode = sys.argv[1]
if mode == "anes":
    import anes_v341 as a
    c, t = a.cohort(), a.test_inputs(); yt = a.test_targets(); Xc, Xt = a.onehot(c), a.onehot(t); z = np.load(a.W / "forecasts.npz")
    K = [len(o) for _, o in a.TARGETS.values()]; Y = [yt[v].to_numpy().astype(int) for v in a.TARGETS]; ycol = [c[v].to_numpy().astype(int) for v in a.TARGETS]
    fit = a.coh_fit; pty = t.V241227x.to_numpy(); ide = t.V241177.to_numpy(); dem, rep = pty <= 3, (pty >= 5) & (pty <= 7)
    models = (*a.NINE, "ensemble9"); full_n = len(c); grid = (20, 50, 100, 200, 400, 600); seed = 5151
    R = {}
    for f in ("web.jsonl", "web2.jsonl", "web3.jsonl"):
        for l in (a.W / f).open(): q = json.loads(l); R[q["id"]] = a.parse(q.get("text") or "")
    ids = [str(int(i)) for i in t.V240001]; extra = {"gpt-6.2 (800, v3.42a)": [np.array([R[i][j] if R.get(i) else z[f"P1|{j}"][0] for i in ids]) for j in range(7)]}
else:
    if mode == "gss344":
        import gss_v344 as v4; g = v4.g; grid = (20, 50, 100, 200, 400, 800)
    else:
        import gss_v333 as g; grid = (20, 50, 100, 200, 400, 800, 1600)
    d, _ = g.load([2021, 2022]); t = g.test_inputs(); d24, _ = g.load([2024]); d24 = d24.set_index("id").loc[t.id.to_numpy()]; z = np.load(g.W / "forecasts.npz")
    assert (z["ids"] == t.id.to_numpy()).all()
    K = [len(g.Q[v][1]) for v in g.TARGETS]; Y = [d24[v].to_numpy().astype(int) for v in g.TARGETS]; ycol = [d[v].to_numpy().astype(int) for v in g.TARGETS]
    Xc, Xt = g.onehot(d), g.onehot(t); fit = g.coh_fit; pty = t.partyid.to_numpy(); ide = t.polviews.to_numpy(); dem, rep = pty <= 2, (pty >= 4) & (pty <= 6)
    models = tuple(g.MODELS) + (("ensemble9",) if mode == "gss344" else ()); full_n = len(d); seed = 5252
    extra = {}
    if mode == "gss344":
        web = np.zeros(len(t), bool); web[np.argsort(t.id.to_numpy(), kind="stable")[:200]] = True
J = range(len(K)); OH = [np.eye(K[j])[Y[j] - 1] for j in J]
pg = np.where(dem, 0, np.where(rep, 2, 1)); ig = np.where(ide <= 3, 0, np.where(ide == 4, 1, np.where(ide <= 7, 2, 1)))
cells = [(pg == p) & (ig == i) for p in range(3) for i in range(3)]; cells = [m for m in cells if m.sum() >= 10]
def tasks(P, rows=None):
    if rows is None: rows = np.ones(len(P[0]), bool)
    ind = np.mean([np.square(P[j][rows] - OH[j][rows]).sum(1).mean() for j in J])
    tv = lambda m: np.mean([0.5 * np.abs(P[j][m].mean(0) - OH[j][m].mean(0)).sum() for j in J])
    marg = tv(rows)
    gap = np.mean([0.5 * np.abs((P[j][rows & dem].mean(0) - P[j][rows & rep].mean(0)) - (OH[j][rows & dem].mean(0) - OH[j][rows & rep].mean(0))).sum() for j in J])
    cs = [m & rows for m in cells if (m & rows).sum() >= 5]; w = np.array([m.sum() for m in cs], float)
    cel = float(np.sum(w * np.array([tv(m) for m in cs])) / w.sum())
    return {"individual": float(ind), "marginal": float(marg), "gap": float(gap), "cells": float(cel)}
rng = np.random.default_rng(seed); curve, curve_w = {}, {}
for N in grid:
    acc, accw = [], []
    for s in range(50):
        ix = rng.choice(full_n, N, replace=False); P = []
        for j in J:
            y = ycol[j][ix]; marg = np.tile(np.bincount(y, minlength=K[j] + 1)[1:] / N, (len(Xt), 1))
            if len(np.unique(y)) < 2: P.append(marg); continue
            try: P.append(fit(Xc[ix], y, Xt, K[j], Cs=(0.03, 0.1, 0.3, 1.0))[0])
            except ValueError: P.append(marg)
        acc.append(tasks(P))
        if mode == "gss344": accw.append(tasks(P, web))
    curve[N] = {k: float(np.mean([a_[k] for a_ in acc])) for k in acc[0]}
    if accw: curve_w[N] = {k: float(np.mean([a_[k] for a_ in accw])) for k in accw[0]}
    print(mode, N, {k: round(v, 4) for k, v in curve[N].items()}, flush=True)
COH = [z[f"COH|{j}"] for j in J]; curve[full_n] = tasks(COH)
if mode == "gss344": curve_w[full_n] = tasks(COH, web)
def nstar(b, cv, k):
    Ns = sorted(cv); B = [cv[n][k] for n in Ns]
    if b >= B[0]: return 20.0, "<="
    if b <= min(B): return float(Ns[-1]), ">="
    for (n0, b0), (n1, b1) in zip(zip(Ns, B), zip(Ns[1:], B[1:])):
        if b1 <= b <= b0 and b0 > b1: return float(np.exp(np.log(n0) + (np.log(n1) - np.log(n0)) * (b0 - b) / (b0 - b1))), ""
    return float(Ns[-1]), ">="
out = {"note": __doc__, "curve": curve, "models": {}}
allm = {m: [z[f"{m}|{j}"] for j in J] for m in models}; allm.update(extra)
for m, P in allm.items():
    sc = tasks(P); out["models"][m] = {k: {"error": sc[k], "N_star": nstar(sc[k], curve, k)} for k in sc}
if mode == "gss344":
    P = [z[f"gpt-web|{j}"] for j in J]; sc = tasks(P, web); out["models"]["gpt-6.2 (200)"] = {k: {"error": sc[k], "N_star": nstar(sc[k], curve_w, k)} for k in sc}; out["curve_web200"] = curve_w
json.dump(out, open(f"task-nstar-{mode}.json", "w"), indent=1, default=float)
for m, v in out["models"].items(): print(f"{m:36s}", {k: f"{x['N_star'][1]}{x['N_star'][0]:.0f}" for k, x in v.items()})
