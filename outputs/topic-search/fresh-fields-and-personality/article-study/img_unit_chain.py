"""Exploratory (post hoc, 2026-12-13): the information chain of the v3.35 audit (img-math-chain.json) person by person.
Same targets, feature sets, fixed penalties and leave-one-out fits as img_math_chain.py. Per person i the leave-one-out gain is
  binary Y:     g_i = CE_i(marginal) - CE_i(model) in bits (their mean is the chain estimate),
  continuous Y: g_i = [(y_i - base_i)^2 - (y_i - pred_i)^2] / sum_j (y_j - base_j)^2 (their sum is the LOO R^2).
Reported per generator x target x feature set: number of persons with positive gain, share of the total positive gain carried by the top 10 %
of persons, and, along the chain X -> pixels -> rater, the correlation across persons of consecutive steps' gains and the number of persons whose
rater gain exceeds their stated-answer gain (the data-processing inequality holds in expectation, not person by person). Anonymous indices only.
Writes img-unit-chain.json (aggregates only)."""
import json
import numpy as np, pandas as pd
src = open("img_math_chain.py").read(); src = src[:src.index("rng = np.random.default_rng(3536)")]; g = {"__name__": "x"}; exec(src, g)
from sklearn.linear_model import LogisticRegression, Ridge
P, PX, RJ, XCOLS, PF, TARGETS, rfeat = g["P"], g["PX"], g["RJ"], g["XCOLS"], g["PF"], g["TARGETS"], g["rfeat"]
def loo_units(X, y, kind):
    n = len(y); pred = np.zeros(n); base = np.zeros(n)
    for i in range(n):
        tr = np.arange(n) != i; Xt = X[tr]; mu, sd = Xt.mean(0), Xt.std(0); sd[sd == 0] = 1; Xs, xi = (Xt - mu) / sd, (X[i] - mu) / sd
        if kind == "bin":
            yt = y[tr]; base[i] = (yt.sum() + .5) / (len(yt) + 1)
            pred[i] = base[i] if yt.min() == yt.max() else LogisticRegression(C=0.5, max_iter=2000).fit(Xs, yt).predict_proba(xi[None])[0, 1]
        else:
            base[i] = y[tr].mean(); pred[i] = Ridge(alpha=3.0).fit(Xs, y[tr]).predict(xi[None])[0]
    if kind == "bin":
        ce = lambda p: -(y * np.log2(np.clip(p, 1e-4, 1)) + (1 - y) * np.log2(np.clip(1 - p, 1e-4, 1))); return ce(base) - ce(pred)
    return ((y - base) ** 2 - (y - pred) ** 2) / ((y - base) ** 2).sum()
def conc(gv):
    pos = np.sort(gv[gv > 0])[::-1]; k = max(1, int(np.ceil(0.1 * len(gv)))); return float(pos[:k].sum() / pos.sum()) if pos.sum() > 0 else float("nan")
out = {"note": __doc__}
for gen in ("gpt", "nano"):
    ph = {r["pid"]: r["r"] for r in RJ if r["gen"] == gen and r["rater"] == "qwen3.5-397b" and r["kind"] == "person"}
    ab = {r["pid"]: r["r"] for r in RJ if r["gen"] == gen and r["rater"] == "qwen3.5-397b" and r["kind"] == "abstract"}
    ids = sorted(set(ph) & set(ab) & set(PX[(PX.gen == gen) & (PX.kind == "person")].pid) & set(PX[(PX.gen == gen) & (PX.kind == "abstract")].pid))
    T = P.set_index("pid").loc[ids]; px = PX[PX.gen == gen].set_index(["pid", "kind"])
    S = {"X_stated": T[XCOLS].to_numpy(float), "P_photo": np.array([px.loc[(i, "person"), PF].to_numpy(float) for i in ids]),
         "P_paint": np.array([px.loc[(i, "abstract"), PF].to_numpy(float) for i in ids]), "R_photo": np.array([rfeat(ph[i], "person") for i in ids]),
         "R_paint": np.array([rfeat(ab[i], "abstract") for i in ids])}
    res = {}
    for t, (kind, fn) in TARGETS.items():
        y = fn(T).to_numpy(); G_ = {s: loo_units(X, y, kind) for s, X in S.items() if not (t.endswith("_stated") and s == "X_stated")}
        r = {s: {"total": float(v.mean() if kind == "bin" else v.sum()), "n_positive": int((v > 0).sum()), "top10pct_share_of_positive": conc(v)} for s, v in G_.items()}
        chain = {}
        for a, b in (("X_stated", "P_photo"), ("P_photo", "R_photo"), ("X_stated", "P_paint"), ("P_paint", "R_paint"), ("X_stated", "R_photo"), ("X_stated", "R_paint")):
            if a in G_ and b in G_:
                chain[f"{a}->{b}"] = {"corr_across_persons": float(np.corrcoef(G_[a], G_[b])[0, 1]), "n_persons_later_exceeds_earlier": int((G_[b] > G_[a]).sum())}
        res[t] = {"kind": kind, "sets": r, "chain": chain}
    out[gen] = {"n": len(ids), "targets": res}
    for t, v in res.items():
        print(gen, t, {s: (round(x["total"], 3), x["n_positive"], round(x["top10pct_share_of_positive"], 2)) for s, x in v["sets"].items()},
              {k: (round(c["corr_across_persons"], 2), c["n_persons_later_exceeds_earlier"]) for k, c in v["chain"].items() if k in ("P_photo->R_photo", "X_stated->R_photo")}, flush=True)
json.dump(out, open("img-unit-chain.json", "w"), indent=1)
