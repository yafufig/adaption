"""Post hoc sensitivity (2026-12-13): repeat the key v3.51 and v3.52 quantities without the items whose 2024 answers had been read as inputs in
v3.34 (v3.51: helppoor, helpsick, eqwlth; v3.52: helpnot). v3.51: H60/H61 counts (registered logit curve). v3.52: level-corrected crossover N*,
gap N* against the better of logit and raw difference, and the H66 difference at N = 100 with a person bootstrap. 40 subsamples per size."""
import json, sys
import numpy as np
mode = sys.argv[1]
if mode == "v351":
    import gss_v351 as V; drop = {"helppoor", "helpsick", "eqwlth"}; seed = 1151
else:
    import gss_v352 as V; drop = {"helpnot"}; seed = 1252
b, g = V.b, V.g
c = b.cohort(); t = V.test_inputs(); yt = b.test_targets(); z = np.load(b.W / "forecasts.npz"); Xc, Xt = g.onehot(c), g.onehot(t)
J = [j for j, x in enumerate(b.ITEMS) if x not in drop]; K = {j: len(b.Q[b.ITEMS[j]][1]) for j in J}; ok = {j: yt[b.ITEMS[j]].notna().to_numpy() for j in J}
OH = {j: np.eye(K[j])[np.nan_to_num(yt[b.ITEMS[j]].to_numpy(), nan=1).astype(int) - 1] for j in J}; ycol = {j: c[b.ITEMS[j]].to_numpy() for j in J}
pt = t.partyid.to_numpy(); dem, rep = pt <= 2, (pt >= 4) & (pt <= 6); pc = c.partyid.to_numpy(); cdem, crep = pc <= 2, (pc >= 4) & (pc <= 6)
def marg(idx, j):
    y = ycol[j][idx]; y = y[y == y].astype(int); return np.bincount(y, minlength=K[j] + 1)[1:] / max(len(y), 1)
def ind(P): return float(np.mean([np.square(P[j][ok[j]] - OH[j][ok[j]]).sum(1).mean() for j in J]))
def ind_pp(P):
    L = np.zeros(len(t)); n = np.zeros(len(t))
    for j in J: L[ok[j]] += np.square(P[j][ok[j]] - OH[j][ok[j]]).sum(1); n[ok[j]] += 1
    return L / np.maximum(n, 1), n > 0
def shift(P, lev):
    out = {}
    for j in J:
        q = np.clip(P[j] + (lev[j] - P[j][ok[j]].mean(0)), 1e-6, None); out[j] = q / q.sum(1, keepdims=True)
    return out
obs = {j: OH[j][dem & ok[j]].mean(0) - OH[j][rep & ok[j]].mean(0) for j in J}
def gap_err(D): return float(np.mean([0.5 * np.abs(D[j] - obs[j]).sum() for j in J]))
def gap_of(P): return {j: P[j][dem & ok[j]].mean(0) - P[j][rep & ok[j]].mean(0) for j in J}
MODELS = (*b.MODELS, "ensemble9"); MP = {m: {j: z[f"{m}|{j}"].astype(float) for j in J} for m in MODELS}
GRID = (20, 50, 100, 200, 400, 800, 1600, 3200); rng = np.random.default_rng(seed); ci, gl, gb, hy, pp100, hpp = {}, {}, {}, {m: {} for m in MODELS}, None, {}
for N in GRID:
    a, l_, r_ = [], [], []; hs = {m: [] for m in MODELS}; pps = 0; hps = {m: 0 for m in MODELS}
    for s in range(40):
        ix = rng.choice(len(c), N, replace=False); P = {}; lev = {}; raw = {}
        for j in J:
            sub = ix[ycol[j][ix] == ycol[j][ix]]; y = ycol[j][sub].astype(int); lev[j] = marg(ix, j); m_ = np.tile(lev[j], (len(t), 1))
            if len(np.unique(y)) < 2: P[j] = m_
            else:
                try: P[j] = g.coh_fit(Xc[sub], y, Xt, K[j], Cs=(0.03, 0.1, 0.3, 1.0))[0]
                except ValueError: P[j] = m_
            d_, e_ = sub[cdem[sub]], sub[crep[sub]]; raw[j] = (marg(d_, j) if len(d_) else lev[j]) - (marg(e_, j) if len(e_) else lev[j])
        a.append(ind(P)); l_.append(gap_err(gap_of(P))); r_.append(gap_err(raw))
        for m in MODELS:
            Q = shift(MP[m], lev); hs[m].append(ind(Q))
            if N == 100: hps[m] = hps[m] + ind_pp(Q)[0] / 40
        if N == 100: pps = pps + ind_pp(P)[0] / 40
    ci[N] = float(np.mean(a)); gl[N] = float(np.mean(l_)); gb[N] = min(gl[N], float(np.mean(r_)))
    for m in MODELS: hy[m][N] = float(np.mean(hs[m])) - ci[N]
    if N == 100: pp100, hpp = pps, hps
    print(mode, N, round(ci[N], 4), flush=True)
def nstar(e, cv):
    Ns = sorted(cv); B = [cv[n] for n in Ns]
    if e >= B[0]: return 20.0
    for (n0, b0), (n1, b1) in zip(zip(Ns, B), zip(Ns[1:], B[1:])):
        if b1 <= e <= b0 and b0 > b1: return float(np.exp(np.log(n0) + (np.log(n1) - np.log(n0)) * (b0 - e) / (b0 - b1)))
    return float(Ns[-1])
def cross(d):
    Ns = sorted(d)
    if d[Ns[0]] >= 0: return 20.0
    for n0, n1 in zip(Ns, Ns[1:]):
        if d[n0] < 0 <= d[n1]: return float(np.exp(np.log(n0) + (np.log(n1) - np.log(n0)) * (-d[n0]) / (d[n1] - d[n0])))
    return float(Ns[-1])
has = ind_pp(MP[MODELS[0]])[1]; rb = np.random.default_rng(42).integers(has.sum(), size=(5000, has.sum())); res = {"note": __doc__, "dropped": sorted(drop), "models": {}}
for m in MODELS:
    d = (hpp[m] - pp100)[has]; bs = d[rb].mean(1)
    res["models"][m] = {"ind": nstar(ind(MP[m]), ci), "gap_logit": nstar(gap_err(gap_of(MP[m])), gl), "gap_best": nstar(gap_err(gap_of(MP[m])), gb),
                        "marg_note": None, "ind_level_cross": cross(hy[m]), "h66": [float(d.mean()), *np.quantile(bs, [.025, .975]).tolist()]}
nine = b.MODELS; R = res["models"]
res["counts"] = {"gap_logit_gt_ind": int(sum(R[m]["gap_logit"] > R[m]["ind"] for m in nine)), "level_cross_gt_gap_best": int(sum(R[m]["ind_level_cross"] > R[m]["gap_best"] for m in nine)),
                 "level_cross_ge_100": int(sum(R[m]["ind_level_cross"] >= 100 for m in nine)), "h66_ci_below_0": int(sum(R[m]["h66"][2] < 0 for m in nine))}
json.dump(res, open(f"sens-items-{mode}.json", "w"), indent=1, default=float); print(json.dumps(res["counts"]))
for m, r in R.items(): print(f"{m:34s} ind {r['ind']:.0f} gapL {r['gap_logit']:.0f} gapB {r['gap_best']:.0f} cross {r['ind_level_cross']:.0f} h66 {[round(x,4) for x in r['h66']]}")
