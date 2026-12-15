"""One hierarchical decomposition for every channel. Nested partition root > group > person; for forecast F and answer Y
(within item), level components are Doob-martingale increments: population P = mu (item mean, centred at 1/K), group G = E[.|cell] - mu,
person I = value - E[.|cell]. They are orthogonal across levels, so per item MSE = sum_l E[(F_l - Y_l)^2] exactly, and on each level
E[(F_l - Y_l)^2] = W_l (1 - rho_l^2) + V_l (1 - b_l)^2 with b_l = <F_l, Y_l>/<F_l, F_l> (calibration direction; b < 1: the reader spreads that
level's differences too far) and rho_l = corr(F_l, Y_l). Noise in Y's cell means does not bias b_l (it is in the regressand). Pooled over items
and options with person weights. Usage: unify_levels.py BLOCK  (v333 v344 v346 v351 v352 v341 v353 v355 v356 v357es v360 v361 ipip4)"""
import json, sys
import numpy as np
blk = sys.argv[1]
def levels(Ys, Fs, cells, ks):
    acc = {l: [0.0, 0.0, 0.0] for l in ("P", "G", "I")}; tot = 0.0  # [<F,Y>, <F,F>, <Y,Y>]
    for Y, F, c, K in zip(Ys, Fs, cells, ks):
        n = len(Y); muY, muF = Y.mean(0), F.mean(0); cY = np.zeros_like(Y); cF = np.zeros_like(F)
        for q in np.unique(c): w = c == q; cY[w] = Y[w].mean(0); cF[w] = F[w].mean(0)
        comp = {"P": (np.tile(muF - 1 / K, (n, 1)), np.tile(muY - 1 / K, (n, 1))), "G": (cF - muF, cY - muY), "I": (F - cF, Y - cY)}
        for l, (f, y) in comp.items():
            acc[l][0] += (f * y).sum() / n; acc[l][1] += (f * f).sum() / n; acc[l][2] += (y * y).sum() / n
        tot += ((F - Y) ** 2).sum() / n - ((np.tile(1 / K, (n, K)) - np.tile(1 / K, (n, K))) ** 2).sum() / n
    out = {}
    for l, (fy, ff, yy) in acc.items():
        out[l] = {"b": fy / ff if ff > 0 else float("nan"), "rho": fy / np.sqrt(ff * yy) if ff * yy > 0 else float("nan"), "V": ff, "W": yy, "share_of_answer_variance": yy}
    s = sum(out[l]["W"] for l in out)
    for l in out: out[l]["share_of_answer_variance"] = out[l]["W"] / s
    return out
def cells_from(party, ideo, pmax_dem, pmin_rep, imax_lib, imin_con):
    return np.where(party <= pmax_dem, 0, np.where(party >= pmin_rep, 2, 1)) * 3 + np.where(ideo <= imax_lib, 0, np.where(ideo >= imin_con, 2, 1))
res = {}
if blk in ("v333", "v344", "v346", "v351", "v352", "v341", "v353"):
    src = open("tree_decomp.py").read().split("J = range(len(items))")[0]; g = {"__name__": "x"}; sys.argv = ["x", blk]; exec(src, g)
    for nm in g["names"]:
        if f"{nm}|0" not in g["z"].files or nm == "P1": continue
        Ys, Fs, Cs, Ks = [], [], [], []
        for j in range(len(g["items"])):
            y = np.asarray(g["Yraw"][j], float); ok = np.isfinite(y) & (np.nan_to_num(y) >= 1); K = g["K"][j]
            Ys.append(np.eye(K)[y[ok].astype(int) - 1]); Fs.append(g["z"][f"{nm}|{j}"].astype(float)[ok]); Cs.append(np.asarray(g["cell"])[ok]); Ks.append(K)
        res[nm] = levels(Ys, Fs, Cs, Ks)
elif blk == "v355":
    import anes_v355 as M
    z = np.load(M.W / "forecasts.npz"); t = M.test_inputs(); yt = M.test_targets(); cell = cells_from(t.V241227x.to_numpy(), t.V241177.to_numpy(), 3, 5, 3, 5)
    for nm in (*M.MODELS, "ensemble"):
        Ys, Fs, Cs, Ks = [], [], [], []
        for j, v in enumerate(M.ITEMS):
            y = yt[v].to_numpy(); ok = ~np.isnan(y); K = len(M.Q[v][1]); Ys.append(np.eye(K)[y[ok].astype(int) - 1])
            F = np.mean([z[f"{m}|{j}"].astype(float) for m in M.MODELS], 0) if nm == "ensemble" else z[f"{nm}|{j}"].astype(float); Fs.append(F[ok]); Cs.append(cell[ok]); Ks.append(K)
        res[nm] = levels(Ys, Fs, Cs, Ks)
elif blk in ("v356", "v357es"):
    import gss_v356 as V
    t = V.test_inputs(); n = len(t); Y = V._targets(t.id.to_numpy()); cell = cells_from(t.partyid.to_numpy(), t.polviews.to_numpy(), 2, 4, 3, 5)
    z = np.load(V.b.W / "forecasts.npz") if blk == "v356" else np.load(V.g.ROOT / "work/gss/v357/forecasts.npz")
    names = [*V.b.MODELS, "ensemble"] + (["COH"] if blk == "v356" else [])
    for nm in names:
        Ys, Fs, Cs, Ks = [], [], [], []
        for j, x in enumerate(V.ITEMS):
            y = Y[x].to_numpy(); ok = np.isfinite(y); K = len(V.b.Q[x][1]); Ys.append(np.eye(K)[y[ok].astype(int) - 1])
            F = np.mean([z[f"{m}|{j}"].astype(float)[:n] for m in V.b.MODELS], 0) if nm == "ensemble" else z[f"{nm}|{j}"].astype(float)[:n]; Fs.append(F[ok]); Cs.append(cell[ok]); Ks.append(K)
        res[nm] = levels(Ys, Fs, Cs, Ks)
elif blk in ("v360", "v361"):
    import importlib
    M = importlib.import_module({"v360": "anes_v360", "v361": "anes_v361"}[blk]); a = M.a
    man = json.loads(M.MAN.read_text()); z = np.load(M.W / "forecasts.npz"); t = M.test_inputs(); yt = M.test_targets(); c = a.cohort(); ct = M.cohort_targets()
    Xc, Xt = a.onehot(c), a.onehot(t); T = [m for m in M.MODELS if man["gate"][m]["passed"]]
    pid, ide = t.V241227x.to_numpy(), t.V241177.to_numpy(); cell = np.where(pid <= 3, 0, np.where(pid >= 5, 2, 1)) * 3 + np.where(ide <= 3, 0, np.where((ide >= 5) & (ide <= 7), 2, 1))
    F_all = {m: [] for m in [*T, "COH"]}; Ys, Cs, Ks = [], [], []
    for j, v in enumerate(M.ITEMS):
        y = yt[v].to_numpy(); ok = ~np.isnan(y); K = len(M.Q[v][1]); Ys.append(np.eye(K)[y[ok].astype(int) - 1]); Cs.append(cell[ok]); Ks.append(K)
        yy = ct[v].to_numpy(); w = ~np.isnan(yy); F_all["COH"].append(np.asarray(a.coh_fit(Xc[w], yy[w].astype(int), Xt, K)[0], float)[ok])
        for m in T: F_all[m].append(z[f"{m}|{j}"].astype(float)[ok])
    for nm, Fs in F_all.items(): res[nm] = levels(Ys, Fs, Cs, Ks)
elif blk == "ipip4":
    from pathlib import Path
    from adapter_identity_ipip import load_ipip
    Wd = Path("/Users/fufig/Documents/Codex/2026-12-01/b/adaption-handoff/work"); _, test, _, hist, *_ = load_ipip(Wd / "adapter-evidence/ipip50.zip", offset=10800)
    Yall = test[:, 20:30].astype(float); n400 = 400
    # groups: tertiles of the two history domains' mean answers (keyed), the analogue of party x ideology
    H = [np.asarray(h[0]) for h in hist]
    def grp(h, N): x = test[:N][:, H[h]].astype(float).mean(1); q = np.quantile(x, [1 / 3, 2 / 3]); return np.digitize(x, q)
    preds = {}
    KEEP = ("P4cv_ridge", "T1_personal_lora", "VM1", "H9a_text_rule", "T0_text_ridge")
    for f in sorted((Wd / "ipip4").glob("pred-*.npz")):
        if f.stem[5:] not in KEEP: continue
        preds["rival:" + f.stem[5:]] = np.load(f, allow_pickle=True)["real"].astype(float)  # (1600,2,10)
    for f in sorted((Wd / "t5/probs").glob("probs-t5-*.npz")):
        if f.stem[9:] not in ("2b-real", "2b-perm", "4b-real", "9b-real", "27b-real", "auto-9b", "hp-9b", "oss20b", "g4b"): continue
        with np.load(f) as zz: P = zz["test4"][:, :, 0].astype(np.float32); N = int(np.isfinite(P).all(axis=(1, 2, 3)).sum()); preds["t5:" + f.stem[9:]] = (P * np.arange(1, 6)).sum(-1)[:N]
    for nm, E in preds.items():
        N = min(len(E), 1600)
        for h in range(2):
            Ys = [((Yall[:N, k] - 3)[:, None]) for k in range(10)]; Fs = [((E[:N, h, k] - 3)[:, None]) for k in range(10)]; c = grp(h, N)
            r = levels(Ys, Fs, [c] * 10, [1e9] * 10); res[f"{nm}|hist{h}"] = r
json.dump(res, open(f"unify-levels-{blk}.json", "w"), indent=1, default=float)
for nm, r in res.items(): print(f"{blk:7s} {nm[:34]:34s} " + " | ".join(f"{l}: rho {r[l]['rho']:.2f} b {r[l]['b']:.2f}" for l in ("P", "G", "I")))
