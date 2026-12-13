"""Post hoc (2026-12-13), on the sealed forecasts of v3.51, v3.52 (GSS) and v3.53 (ANES): how do language-model forecasts compare with standard
survey-estimation methods when a researcher holds n surveyed people? Setting of prediction-powered inference: the 800 test people are split at
random into n labelled people (answers + forecasts) and the rest (forecasts only); the target is the answer distribution of the rest (whole sample,
Democrats, Republicans, and the Democrat-minus-Republican gap), per item and option. Estimators:
  classical  mean of the n labelled answers;
  model      mean forecast of the rest (no human data);
  PPI        model + mean(answer - forecast) on the labelled people (Angelopoulos et al. 2023);
  PPI++      power-tuned PPI (lambda = cov(Y,f) / ((1 + n/N) var f), estimated on the labelled people);
  MRP        logit on the nine party x ideology cells fitted on the labelled people, averaged over the rest (poststratification on known cells);
  level      the paper's level correction: model mean in the target group + ONE rectifier mean(answer - forecast) from ALL n labelled people,
             so subgroup structure comes from the model and the level from the people (variance from the pooled rectifier).
Error in percentage points (absolute, averaged over items and options), coverage of nominal 95 % intervals (classical, PPI, PPI++), and the
effective sample size n * var(classical) / var(estimator). 200 random splits per n. Usage: survey_methods.py v351|v352|v353 (one block per process)."""
import json, sys
import numpy as np
from sklearn.linear_model import LogisticRegression
blk = sys.argv[1]
if blk == "v353":
    import anes_v353 as M
    t = M.test_inputs(); yt = M.test_targets(); z = np.load(M.W / "forecasts.npz"); ITEMS = M.ITEMS; K = [len(M.Q[v][1]) for v in ITEMS]; models = (*M.MODELS, "ensemble9")
    pid = t.V241227x.to_numpy(); ide = t.V241177.to_numpy(); dem, rep = pid <= 3, pid >= 5
    cell = np.where(pid <= 3, 0, np.where(pid >= 5, 2, 1)) * 3 + np.where(ide <= 3, 0, np.where((ide >= 5) & (ide <= 7), 2, 1))
else:
    M = __import__("gss_v351" if blk == "v351" else "gss_v352"); b = M.b
    t = M.test_inputs(); yt = b.test_targets(); z = np.load(b.W / "forecasts.npz"); ITEMS = b.ITEMS; K = [len(b.Q[v][1]) for v in ITEMS]; models = (*b.MODELS, "ensemble9")
    pid = t.partyid.to_numpy(); ide = t.polviews.to_numpy(); dem, rep = pid <= 2, (pid >= 4) & (pid <= 6)
    cell = np.where(pid <= 2, 0, np.where((pid >= 4) & (pid <= 6), 2, 1)) * 3 + np.where(ide <= 3, 0, np.where(ide == 4, 1, 2))
n_all = len(t); J = range(len(ITEMS)); ok = [yt[v].notna().to_numpy() for v in ITEMS]
Y = [np.eye(K[j])[np.nan_to_num(yt[v].to_numpy(), nan=1).astype(int) - 1] for j, v in enumerate(ITEMS)]; E9 = np.eye(9)[cell]
F = {m: [z[f"{m}|{j}"].astype(float) for j in J] for m in models}
def est(yL, fL, fU):
    nL, nU = len(yL), len(fU); out = {}
    out["classical"] = (yL.mean(0), yL.var(0, ddof=1) / nL)
    out["model"] = (fU.mean(0), np.zeros(yL.shape[1]))
    r = yL - fL; out["PPI"] = (fU.mean(0) + r.mean(0), r.var(0, ddof=1) / nL + fU.var(0, ddof=1) / nU)
    fa = np.vstack([fL, fU]); cov = ((yL - yL.mean(0)) * (fL - fL.mean(0))).sum(0) / (nL - 1); lam = np.clip(cov / ((1 + nL / nU) * np.maximum(fa.var(0, ddof=1), 1e-9)), 0, 1)
    r2 = yL - lam * fL; out["PPI++"] = (lam * fU.mean(0) + r2.mean(0), r2.var(0, ddof=1) / nL + lam ** 2 * fU.var(0, ddof=1) / nU)
    return out
def mrp(yidx, L, U, j):
    y = yidx[L]; 
    if len(np.unique(y)) < 2: p = np.tile(np.bincount(y, minlength=K[j] + 1)[1:] / len(y), (len(U), 1)); return p
    lr = LogisticRegression(C=0.3, max_iter=2000).fit(E9[L], y); p = np.zeros((len(U), K[j])); p[:, lr.classes_ - 1] = lr.predict_proba(E9[U]); return p
rng = np.random.default_rng(6363); res = {"note": __doc__, "block": blk, "n": {}}
METH = ("classical", "model", "PPI", "PPI++", "MRP")
for n in (50, 100, 200):
    acc = {m: {g: {k: [] for k in ("err", "cov", "var_ratio")} for g in ("all", "dem", "rep", "gap")} for m in models}; accM = {g: [] for g in ("all", "dem", "rep", "gap")}
    for s in range(200):
        perm = rng.permutation(n_all); Lset = perm[:n]; Uset = perm[n:]
        for j in J:
            L = Lset[ok[j][Lset]]; U = Uset[ok[j][Uset]]; Uall = Uset
            yidx = np.nan_to_num(yt[ITEMS[j]].to_numpy(), nan=1).astype(int)
            groups = {"all": (L, U, Uall), "dem": (L[dem[L]], U[dem[U]], Uall[dem[Uall]]), "rep": (L[rep[L]], U[rep[U]], Uall[rep[Uall]])}
            truth = {g: Y[j][u].mean(0) for g, (_, u, _) in groups.items()}; truth["gap"] = truth["dem"] - truth["rep"]
            if min(len(groups["dem"][0]), len(groups["rep"][0])) < 3: continue
            mr = {g: mrp(yidx, l, ua, j).mean(0) for g, (l, _, ua) in groups.items()}; mr["gap"] = mr["dem"] - mr["rep"]
            for g in ("all", "dem", "rep", "gap"): accM[g].append(np.abs(mr[g] - truth[g]).mean() * 100)
            for m in models:
                e = {g: est(Y[j][l], F[m][j][l], F[m][j][ua]) for g, (l, _, ua) in groups.items()}
                rL = Y[j][L] - F[m][j][L]; rv = rL.var(0, ddof=1) / len(L)
                for g, (l, _, ua) in groups.items(): e[g]["level"] = (F[m][j][ua].mean(0) + rL.mean(0), rv + F[m][j][ua].var(0, ddof=1) / len(ua))
                e["gap"] = {k: (e["dem"][k][0] - e["rep"][k][0], e["dem"][k][1] + e["rep"][k][1]) for k in e["all"] if k != "level"}
                e["gap"]["level"] = (e["dem"]["model"][0] - e["rep"]["model"][0], np.zeros(K[j]))
                for g in ("all", "dem", "rep", "gap"):
                    vc = e[g]["classical"][1]
                    for k, (th, var) in e[g].items():
                        a = acc[m][g]; a["err"].append((k, np.abs(th - truth[g]).mean() * 100))
                        if k not in ("model", "level"): a["cov"].append((k, float(np.mean(np.abs(th - truth[g]) <= 1.96 * np.sqrt(np.maximum(var, 1e-12))))))
                        if k in ("PPI", "PPI++"): a["var_ratio"].append((k, float(np.mean(vc) / max(np.mean(var), 1e-12))))
    o = {"MRP_err_pp": {g: float(np.mean(v)) for g, v in accM.items()}}
    for m in models:
        o[m] = {}
        for g in ("all", "dem", "rep", "gap"):
            a = acc[m][g]; o[m][g] = {"err_pp": {k: float(np.mean([x for kk, x in a["err"] if kk == k])) for k in ("classical", "model", "PPI", "PPI++", "level")},
                                      "coverage": {k: float(np.mean([x for kk, x in a["cov"] if kk == k])) for k in ("classical", "PPI", "PPI++")},
                                      "n_eff": {k: float(n * np.mean([x for kk, x in a["var_ratio"] if kk == k])) for k in ("PPI", "PPI++")}}
    res["n"][n] = o; print(blk, n, "MRP", {g: round(v, 2) for g, v in o["MRP_err_pp"].items()}, flush=True)
    for m in ("glm-5.2", "ensemble9"):
        if m in o: print("  ", m, {g: {k: round(v, 2) for k, v in o[m][g]["err_pp"].items()} for g in ("all", "gap")}, "neff++", {g: round(o[m][g]["n_eff"]["PPI++"]) for g in ("all", "gap")}, "cov", {g: round(o[m][g]["coverage"]["PPI++"], 3) for g in ("all", "gap")}, flush=True)
json.dump(res, open(f"survey-methods-{blk}.json", "w"), indent=1, default=float)
