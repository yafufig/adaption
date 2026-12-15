"""Exact checks on the ANES blocks with local forecasts (v3.60, v3.61), all in-sample and optimistic for the models:
(1) leave-one-out group means: Yhat_i = Ybar_{c,-i} + t (F_i - Fbar_{c,-i}), t chosen optimally after the fact;
(2) best linear ensemble of all models, level by level (item P, group G, individual I components; separate real weights per model
    and level, fitted with the answers known): risk = sum_l [W_l - k_l' A_l^+ k_l];
(3) the personalisation gain H = C - V split into direction C = 2<D, Y - Ybar_c> and magnitude V = |D|^2: correlations between
    models and with COH for C and V separately, and the share of people on whom two models' H agree in sign vs the share expected
    if their signs were independent. All against COH's Brier on the same answers."""
import json, sys, importlib, numpy as np
blk = sys.argv[1]; M = importlib.import_module({"v360": "anes_v360", "v361": "anes_v361"}[blk]); a = M.a
man = json.loads(M.MAN.read_text()); z = np.load(M.W / "forecasts.npz"); t = M.test_inputs(); yt = M.test_targets(); c = a.cohort(); ct = M.cohort_targets(); Xc, Xt = a.onehot(c), a.onehot(t)
J = len(M.ITEMS); K = [len(M.Q[v][1]) for v in M.ITEMS]; n = len(t); T = [m for m in M.MODELS if man["gate"][m]["passed"]]
y = [yt[v].to_numpy() for v in M.ITEMS]; ok = [~np.isnan(v) for v in y]; OH = [np.eye(K[j])[np.nan_to_num(y[j], nan=1).astype(int) - 1] for j in range(J)]
pid, ide = t.V241227x.to_numpy(), t.V241177.to_numpy(); cell = np.where(pid <= 3, 0, np.where(pid >= 5, 2, 1)) * 3 + np.where(ide <= 3, 0, np.where((ide >= 5) & (ide <= 7), 2, 1))
COH = []
for j, v in enumerate(M.ITEMS):
    yy = ct[v].to_numpy(); w = ~np.isnan(yy); COH.append(np.asarray(a.coh_fit(Xc[w], yy[w].astype(int), Xt, K[j])[0], float))
P = {m: [z[f"{m}|{j}"].astype(float) for j in range(J)] for m in T}
NOBS = sum(o.sum() for o in ok)
def brier(Fs): return float(sum(((Fs[j][ok[j]] - OH[j][ok[j]]) ** 2).sum() for j in range(J)) / NOBS)
bc = brier(COH); out = {"brier_COH": bc, "T": len(T)}
# (1) leave-one-out group means with optimal t
loo = {}
for m in T:
    A_ = B_ = C_ = 0.0  # risk(t) = A - 2tB + t^2 C summed over observations
    for j in range(J):
        o = ok[j]; F = P[m][j][o]; Y = OH[j][o]; cc = cell[o]
        for q in np.unique(cc):
            u = cc == q; nq = u.sum()
            if nq < 2: continue
            Ys, Fs = Y[u].sum(0), F[u].sum(0); Ybar = (Ys - Y[u]) / (nq - 1); Fbar = (Fs - F[u]) / (nq - 1)
            e0 = Y[u] - Ybar; d = F[u] - Fbar; A_ += (e0 ** 2).sum(); B_ += (e0 * d).sum(); C_ += (d ** 2).sum()
    tstar = B_ / C_; loo[m] = {"t": tstar, "risk": float((A_ - B_ ** 2 / C_) / NOBS)}
out["loo_group_means"] = {"per_model": loo, "COH_better": int(sum(v["risk"] > bc for v in loo.values()))}
# full (not left-out) group means for comparison
def full_gm(m):
    A_ = B_ = C_ = 0.0
    for j in range(J):
        o = ok[j]; F = P[m][j][o]; Y = OH[j][o]; cc = cell[o]
        for q in np.unique(cc):
            u = cc == q; e0 = Y[u] - Y[u].mean(0); d = F[u] - F[u].mean(0); A_ += (e0 ** 2).sum(); B_ += (e0 * d).sum(); C_ += (d ** 2).sum()
    return float((A_ - B_ ** 2 / C_) / NOBS)
out["full_group_means_COH_better"] = int(sum(full_gm(m) > bc for m in T))
# (2) best linear ensemble by level, centred on the uniform distribution: prediction = U + sum_l sum_m w_ml F_ml with
# F_P = mu_F - U (item level), F_G, F_I the group and within-group deviations; the target is Y - U split the same way.
# (Centring on U makes the class the natural extension of Proposition 16; no free constant is needed.)
def levels(F, j, centre):
    o = ok[j]; Fo = F[j][o]; cc = cell[o]; mu = Fo.mean(0); G = np.zeros_like(Fo)
    for q in np.unique(cc): u = cc == q; G[u] = Fo[u].mean(0)
    return {"P": np.broadcast_to(mu - centre, Fo.shape), "G": G - mu, "I": Fo - G}
Ylev_all = {"P": [], "G": [], "I": []}; Flev = {m: {"P": [], "G": [], "I": []} for m in T}
for j in range(J):
    U = np.full(K[j], 1.0 / K[j]); Yl = levels(OH, j, U)
    for l in "PGI": Ylev_all[l].append(Yl[l].ravel())
    for m in T:
        Fl = levels(P[m], j, U)
        for l in "PGI": Flev[m][l].append(Fl[l].ravel())
ens = 0.0; suff = {"models": list(T), "n_obs": int(NOBS)}
for l in "PGI":
    Y = np.concatenate(Ylev_all[l]); X = np.stack([np.concatenate(Flev[m][l]) for m in T], 1)
    Ap = np.linalg.pinv(X.T @ X); k = X.T @ Y; ens += float(Y @ Y - k @ Ap @ k)
    suff[l] = {"XtX": (X.T @ X).tolist(), "Xty": k.tolist(), "yty": float(Y @ Y), "weights": (Ap @ k).tolist()}
best_single = min(brier(P[m]) for m in T)
out["best_linear_ensemble_by_level"] = {"risk": ens / NOBS, "COH_better": bool(ens / NOBS > bc), "best_single_model": best_single, "share_of_gap_closed": (best_single - ens / NOBS) / (best_single - bc),
    "sufficient_statistics": suff}  # risk = sum_l (yty - Xty' pinv(XtX) Xty) / n_obs
# (3) H = C - V decomposition
def parts(Fs):
    Cs = np.zeros(n); Vs = np.zeros(n); cnt = np.zeros(n)
    for j in range(J):
        o = ok[j]; F = Fs[j]; B = np.zeros_like(F); Yb = np.zeros_like(F)
        for q in np.unique(cell):
            u = cell == q; B[u] = F[u].mean(0); uo = u & o; Yb[u] = OH[j][uo].mean(0) if uo.any() else 0
        D = F - B; Cs[o] += 2 * (D * (OH[j] - Yb)).sum(1)[o]; Vs[o] += (D ** 2).sum(1)[o]; cnt[o] += 1
    return Cs / np.maximum(cnt, 1), Vs / np.maximum(cnt, 1)
PR = {m: parts(P[m]) for m in T}; PC = parts(COH)
cor = lambda u, v: float(np.corrcoef(u, v)[0, 1]); pairs = [(x, y_) for i, x in enumerate(T) for y_ in T[i + 1:]]
H = {m: PR[m][0] - PR[m][1] for m in T}
sign_obs = [float(np.mean(np.sign(H[x]) == np.sign(H[y_]))) for x, y_ in pairs]
sign_ind = [float(np.mean(H[x] > 0) * np.mean(H[y_] > 0) + np.mean(H[x] < 0) * np.mean(H[y_] < 0)) for x, y_ in pairs]
out["H_parts"] = {"C_model_model": float(np.median([cor(PR[x][0], PR[y_][0]) for x, y_ in pairs])), "C_model_COH": float(np.median([cor(PR[x][0], PC[0]) for x in T])),
                  "V_model_model": float(np.median([cor(PR[x][1], PR[y_][1]) for x, y_ in pairs])), "V_model_COH": float(np.median([cor(PR[x][1], PC[1]) for x in T])),
                  "sign_agreement_observed": float(np.median(sign_obs)), "sign_agreement_if_independent": float(np.median(sign_ind))}
json.dump(out, open(f"limits-exact-{blk}.json", "w"), indent=1)
print(blk, "COH", round(bc, 5), "| LOO group means: COH better", out["loo_group_means"]["COH_better"], "/", len(T), "(full group means:", out["full_group_means_COH_better"], ")",
      "| best linear ensemble by level", round(out["best_linear_ensemble_by_level"]["risk"], 5), "COH better:", out["best_linear_ensemble_by_level"]["COH_better"], "gap closed", round(out["best_linear_ensemble_by_level"]["share_of_gap_closed"], 3))
print("  min LOO risk", round(min(v["risk"] for v in loo.values()), 5), "| H parts", {k: round(v, 3) for k, v in out["H_parts"].items()})
