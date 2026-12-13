"""Post hoc (2026-12-13), opened IPIP-4 only: unit-level anatomy of the Adaption-trained T5 adapters (people and items).
Reuses the loaders and definitions of lora_math_t5.py (first 400 test people, both histories averaged; IPIP-5 never read).
Per person p (mean over the 10 targets and two histories), exact telescoping against the tuned ridge R:
  e_F - e_R = [e_F - e(muY + DF)]  level  +  [e(muY + DF) - e(muY + b DF)]  boldness  +  [e(muY + b DF) - e_R]  structure,
with b the adapter's pooled calibration slope; pairing nats per person = NLL(shuffled histories) - NLL(real history).
Reports: distribution and concentration of per-person pairing information (share held by the top 10 % of people, Gini),
leave-one-person-out jackknife SE and largest single-person influence on beta, b and mean pairing nats,
a per-item ledger (10 targets), which people and items carry the real-minus-perm advantage (correlation with person
properties: atypicality, extremity, within-person SD), and correlation of per-person pairing gains across model sizes
against the split-history reliability of each adapter (same adapter, history 1 vs history 2). Aggregates only."""
import json, sys
import numpy as np
src = open("lora_math_t5.py").read(); src = src[:src.index("res = {\"reference_P4cv\"")]; G = {"__name__": "x", "__file__": __file__}; exec(src, G)
W, Yte, Rreal, Rperm, D, nll, META, Ytr = G["W"], G["Yte"], G["Rreal"], G["Rperm"], G["D"], G["nll"], G["META"], G["Ytr"]
test_hist = G["test"]; N = 400; Y = Yte[:N].astype(float)
def load(name):
    f = W / "t5/probs" / f"probs-{name}.npz"; f = f if f.exists() else W / "t5/probs-relabel" / f"probs-{name}.npz"
    T = np.load(f)["test4"].astype(float)[:N]; return T / T.sum(-1, keepdims=True)
# person properties from the test person's full 50-item record minus targets (histories): atypicality, extremity, within SD
X = test_hist[:N].astype(float); H = np.delete(X, np.arange(20, 30), axis=1); Hz = (H - H.mean(0)) / H.std(0)
props = {"atypicality": np.sqrt((Hz ** 2).mean(1)), "extremity": np.isin(H, (1, 5)).mean(1), "within_sd": H.std(1), "target_sd": Y.std(1)}
def gini(x):
    x = np.sort(np.clip(x, 0, None)); n = len(x); return float((2 * np.arange(1, n + 1) - n - 1) @ x / (n * x.sum())) if x.sum() > 0 else float("nan")
def unit(name):
    T = load(name); per_level, per_bold, per_struct, pair, Fh, beta_parts = [], [], [], [], [], []
    for h in range(2):
        F = (T[:, h, 0] * D).sum(-1); Rf = Rreal[:N, h]; muY = Y.mean(0); DF = F - F.mean(0); DR = Rf - Rf.mean(0); DY = Y - muY
        b = (DF * DY).sum() / (DF ** 2).sum(); e = lambda P: ((P - Y) ** 2).mean(1)
        per_level.append(e(F) - e(muY + DF)); per_bold.append(e(muY + DF) - e(muY + b * DF)); per_struct.append(e(muY + b * DF) - e(Rf))
        nr = nll(T[:, h, 0], Yte[:N]); ns = np.mean([nll(T[:, h, k], Yte[:N]) for k in range(1, 5)], 0); pair.append(ns - nr); Fh.append(F)
        beta_parts.append((DF, DR, DY))
    pp = np.mean(pair, 0); exc = np.mean(per_level, 0) + np.mean(per_bold, 0) + np.mean(per_struct, 0)
    # jackknife over people (pooled over histories)
    def stats(mask):
        out = []
        for DF, DR, DY in beta_parts:
            df, dr, dy = DF[mask] - DF[mask].mean(0), DR[mask] - DR[mask].mean(0), DY[mask] - DY[mask].mean(0)
            out.append(((df * dr).sum() / (dr ** 2).sum(), (df * dy).sum() / (df ** 2).sum()))
        o = np.mean(out, 0); return np.array([o[0], o[1], pp[mask].mean()])
    full = stats(np.ones(N, bool)); jk = np.array([stats(np.arange(N) != i) for i in range(N)]); infl = (N - 1) * (full - jk)
    se = np.sqrt((N - 1) / N * ((jk - jk.mean(0)) ** 2).sum(0))
    # per item
    items = []
    for j in range(10):
        Fj = np.mean([f[:, j] for f in Fh], 0); yj = Y[:, j]; dfj = Fj - Fj.mean(); dyj = yj - yj.mean()
        items.append({"level_sq": float((Fj.mean() - yj.mean()) ** 2), "b": float((dfj * dyj).sum() / (dfj ** 2).sum()), "rho": float(np.corrcoef(Fj, yj)[0, 1]),
                      "pair_nats": float(np.mean([(np.mean([nll(T[:, h, k][:, [j]], Yte[:N, [j]]) for k in range(1, 5)], 0) - nll(T[:, h, 0][:, [j]], Yte[:N, [j]])).mean() for h in range(2)]))})
    top = np.sort(pp)[::-1]; pos = np.clip(pp, 0, None)
    o = {"excess_over_ridge_mean": float(exc.mean()), "share_people_worse_than_ridge": float((exc > 0).mean()),
         "parts_mean": {"level": float(np.mean(per_level)), "boldness": float(np.mean(per_bold)), "structure": float(np.mean(per_struct))},
         "pair_nats_mean": float(pp.mean()), "pair_share_people_positive": float((pp > 0).mean()), "pair_top10pct_share_of_positive": float(np.sort(pos)[::-1][:N // 10].sum() / pos.sum()),
         "pair_gini_positive": gini(pp), "beta": float(full[0]), "b": float(full[1]), "jackknife_se": {"beta": float(se[0]), "b": float(se[1]), "pair": float(se[2])},
         "max_abs_influence_over_se": {"beta": float(np.abs(infl[:, 0]).max() / (se[0] * np.sqrt(N))), "b": float(np.abs(infl[:, 1]).max() / (se[1] * np.sqrt(N))), "pair": float(np.abs(infl[:, 2]).max() / (se[2] * np.sqrt(N)))},
         "pair_by_property_r": {k: float(np.corrcoef(v, pp)[0, 1]) for k, v in props.items()}, "items": items,
         "split_history_reliability_pair": float(np.corrcoef(pair[0], pair[1])[0, 1])}
    return o, pp, np.mean(per_level, 0) + np.mean(per_bold, 0) + np.mean(per_struct, 0)
res = {"note": __doc__, "n_people": N, "adapters": {}}; PP, EX = {}, {}
for name in META:
    try: o, pp, ex = unit(name)
    except FileNotFoundError: continue
    res["adapters"][name] = o; PP[name], EX[name] = pp, ex
    print(f"{name:16s} pair {o['pair_nats_mean']:+.4f} pos {o['pair_share_people_positive']:.2f} top10% {o['pair_top10pct_share_of_positive']:.2f} gini {o['pair_gini_positive']:.2f} | beta {o['beta']:.2f}±{o['jackknife_se']['beta']:.3f} b {o['b']:.2f}±{o['jackknife_se']['b']:.3f} maxinfl/se {o['max_abs_influence_over_se']['beta']:.1f},{o['max_abs_influence_over_se']['b']:.1f} | worse {o['share_people_worse_than_ridge']:.2f} | rel {o['split_history_reliability_pair']:.2f} | atyp r {o['pair_by_property_r']['atypicality']:+.2f}", flush=True)
# ridge per-person pairing (same shuffles) for comparison
rp = []
for h in range(2):
    nr = nll(G["ridge_dist"](Rreal[:N, h], h), Yte[:N]); ns = np.mean([nll(G["ridge_dist"](Rperm[:N, h, k], h), Yte[:N]) for k in range(4)], 0); rp.append(ns - nr)
PP["ridge"] = np.mean(rp, 0)
ladder = [k for k in ("t5-2b-real", "t5-4b-real", "t5-9b-real", "t5-27b-real", "t5-auto-9b", "ridge") if k in PP]
C = np.corrcoef([PP[k] for k in ladder]); res["pair_gain_correlation_across_sizes"] = {"order": ladder, "matrix": C.tolist()}
# real-minus-perm advantage by person and item
adv = {}
for s in ("2b", "4b", "9b", "27b"):
    r_, p_ = f"t5-{s}-real", f"t5-{s}-perm"
    if r_ in EX and p_ in EX:
        d = EX[p_] - EX[r_]   # positive: the real adapter has lower error for this person
        adv[s] = {"mean": float(d.mean()), "share_people_real_better": float((d > 0).mean()), "by_property_r": {k: float(np.corrcoef(v, d)[0, 1]) for k, v in props.items()},
                  "items_pair_real_minus_perm": [res["adapters"][r_]["items"][j]["pair_nats"] - res["adapters"][p_]["items"][j]["pair_nats"] for j in range(10)]}
res["real_minus_perm_by_unit"] = adv
ks = list(adv); M = np.corrcoef([EX[f"t5-{s}-perm"] - EX[f"t5-{s}-real"] for s in ks]) if len(ks) > 1 else None
res["real_minus_perm_person_corr_across_sizes"] = {"order": ks, "matrix": M.tolist() if M is not None else None}
json.dump(res, open("lora-unit-t5.json", "w"), indent=1)
print("pair-gain corr across sizes", ladder); print(np.round(C, 2))
print("real-perm advantage", {s: (round(v["mean"], 4), round(v["share_people_real_better"], 2), round(v["by_property_r"]["atypicality"], 2)) for s, v in adv.items()})
if M is not None: print("adv corr across sizes", ks); print(np.round(M, 2))
