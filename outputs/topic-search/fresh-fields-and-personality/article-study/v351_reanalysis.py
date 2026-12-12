"""Post hoc re-analysis of the sealed v3.51 block (2026-12-12), prompted by an adversarial review. Two questions:
(1) Is the individual-vs-gap ordering produced by LEVEL error? Level-corrected individual loss: shift each predictor's per-item mean predicted
    distribution to a reference level, then renormalise. Two references: (a) the full-cohort marginals (level-free comparison for model and
    regression alike); (b) the marginals of the SAME N cohort people (a hybrid 'model + N people' whose N* is the first N at which the regression
    on N people beats it).
(2) Is the gap rival too weak? Task-appropriate rival for the gap: the raw Democrat-minus-Republican difference among the N cohort people;
    the gap curve is the better of the logit and the raw estimator at each N.
Grid extended to 1,600 and 3,200. Point estimates; per-person loss curves stored privately for bootstraps."""
import json, sys
import numpy as np
import gss_v351 as v
b, g = v.b, v.g
c = b.cohort(); t = v.test_inputs(); yt = b.test_targets(); z = np.load(b.W / "forecasts.npz"); Xc, Xt = g.onehot(c), g.onehot(t)
J = range(len(b.ITEMS)); K = [len(b.Q[x][1]) for x in b.ITEMS]; ok = [yt[x].notna().to_numpy() for x in b.ITEMS]
OH = [np.eye(K[j])[np.nan_to_num(yt[x].to_numpy(), nan=1).astype(int) - 1] for j, x in enumerate(b.ITEMS)]
pt = t.partyid.to_numpy(); dem, rep = pt <= 2, (pt >= 4) & (pt <= 6); pc = c.partyid.to_numpy(); cdem, crep = pc <= 2, (pc >= 4) & (pc <= 6)
ycol = [c[x].to_numpy() for x in b.ITEMS]
def marg_of(idx, j):
    y = ycol[j][idx]; y = y[y == y].astype(int); return np.bincount(y, minlength=K[j] + 1)[1:] / max(len(y), 1)
FULL = [marg_of(np.arange(len(c)), j) for j in J]
def shift(P, lev):
    out = []
    for j in J:
        q = np.clip(P[j] + (lev[j] - P[j][ok[j]].mean(0)), 1e-6, None); out.append(q / q.sum(1, keepdims=True))
    return out
def ind(P): return float(np.mean([np.square(P[j][ok[j]] - OH[j][ok[j]]).sum(1).mean() for j in J]))
obs_gap = [OH[j][dem & ok[j]].mean(0) - OH[j][rep & ok[j]].mean(0) for j in J]
def gap_err(D): return float(np.mean([0.5 * np.abs(D[j] - obs_gap[j]).sum() for j in J]))
def gap_of(P): return [P[j][dem & ok[j]].mean(0) - P[j][rep & ok[j]].mean(0) for j in J]
GRID = (20, 50, 100, 200, 400, 800, 1600, 3200); rng = np.random.default_rng(6161); cur = {}
for N in GRID:
    acc = {"ind": [], "ind_lvl_full": [], "gap_logit": [], "gap_raw": [], "lev": []}
    for s in range(40):
        ix = rng.choice(len(c), N, replace=False); P = []; lev = [marg_of(ix, j) for j in J]; raw = []
        for j in J:
            sub = ix[ycol[j][ix] == ycol[j][ix]]; y = ycol[j][sub].astype(int); m = np.tile(lev[j], (len(t), 1))
            if len(np.unique(y)) < 2: P.append(m)
            else:
                try: P.append(g.coh_fit(Xc[sub], y, Xt, K[j], Cs=(0.03, 0.1, 0.3, 1.0))[0])
                except ValueError: P.append(m)
            d_, r_ = sub[cdem[sub]], sub[crep[sub]]
            raw.append((marg_of(d_, j) if len(d_) else lev[j]) - (marg_of(r_, j) if len(r_) else lev[j]))
        acc["ind"].append(ind(P)); acc["ind_lvl_full"].append(ind(shift(P, FULL))); acc["gap_logit"].append(gap_err(gap_of(P))); acc["gap_raw"].append(gap_err(raw)); acc["lev"].append(lev)
    cur[N] = {k: float(np.mean(v_)) for k, v_ in acc.items() if k != "lev"}; cur[N]["levels"] = acc["lev"]
    print(N, {k: round(v_, 4) for k, v_ in cur[N].items() if k != "levels"}, flush=True)
def nstar(e, curve):
    Ns = sorted(curve); B = [curve[n] for n in Ns]
    if e >= B[0]: return 20.0, "<="
    for (n0, b0), (n1, b1) in zip(zip(Ns, B), zip(Ns[1:], B[1:])):
        if b1 <= e <= b0 and b0 > b1: return float(np.exp(np.log(n0) + (np.log(n1) - np.log(n0)) * (b0 - e) / (b0 - b1))), ""
    return float(Ns[-1]), ">="
C_ind = {N: cur[N]["ind"] for N in GRID}; C_lf = {N: cur[N]["ind_lvl_full"] for N in GRID}
C_gap = {N: min(cur[N]["gap_logit"], cur[N]["gap_raw"]) for N in GRID}; C_gapl = {N: cur[N]["gap_logit"] for N in GRID}
res = {"note": __doc__, "curve": {N: {k: v_ for k, v_ in cur[N].items() if k != "levels"} for N in GRID}, "models": {}}
for m in (*b.MODELS, "ensemble9", "P1"):
    P = [z[f"{m}|{j}"].astype(float) for j in J]
    r = {"ind": nstar(ind(P), C_ind), "ind_level_full": nstar(ind(shift(P, FULL)), C_lf),
         "gap_vs_logit": nstar(gap_err(gap_of(P)), C_gapl), "gap_vs_best": nstar(gap_err(gap_of(P)), C_gap)}
    # hybrid: model with the level of the same N people, against the regression on N people
    diff = {N: float(np.mean([ind(shift(P, lv)) for lv in cur[N]["levels"]])) - C_ind[N] for N in GRID}
    Ns = sorted(diff); hy = None
    if diff[Ns[0]] >= 0: hy = (20.0, "<=")
    else:
        for n0, n1 in zip(Ns, Ns[1:]):
            if diff[n0] < 0 <= diff[n1]: hy = (float(np.exp(np.log(n0) + (np.log(n1) - np.log(n0)) * (-diff[n0]) / (diff[n1] - diff[n0]))), ""); break
        hy = hy or (float(Ns[-1]), ">=")
    r["ind_level_sameN"] = hy; res["models"][m] = r
json.dump(res, open("v351-reanalysis.json", "w"), indent=1, default=float)
for m, r in res["models"].items(): print(f"{m:34s}", {k: f"{x[1]}{x[0]:.0f}" for k, x in r.items()})
