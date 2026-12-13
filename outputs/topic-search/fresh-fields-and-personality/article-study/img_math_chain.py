"""Exploratory (post hoc, 2026-12-13): information chain of the v3.35 text-to-image audit on real GSS 2021-22 respondents.
Markov chain  Y (the person's true traits)  ->  X (the ten stated answers in the prompt)  ->  image  ->  rater output R.
Because the generator sees only X, the data-processing inequality gives I(Y; R) <= I(Y; image) <= I(Y; X) for every trait Y.
Estimates: leave-one-out predictive information (a variational lower bound on mutual information), for binary Y in bits,
  I_hat = H_LOO(marginal) - CE_LOO(model),  and for continuous Y the LOO R^2 with the Gaussian-equivalent -1/2 log2(1 - R^2).
Feature sets: X (stated answers), P_photo and P_paint (interpretable pixel features, img_math_pixels.py; the invalid skin-tone angle is
excluded), R_photo and R_paint (rater outputs, Qwen3.5-397B). Fixed penalties (no tuning): L2 logistic C = 0.5, ridge alpha = 3, standardized.
Permutation null (500 shuffles of Y) for each estimate. Small n (40 GPT profiles, 20 Nano): read as exploratory. Writes img-math-chain.json."""
import json
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from img_math_common import G35

P = pd.read_csv(G35 / "profiles_private.csv"); PX = pd.read_csv(G35 / "pixel_features_private.csv"); RJ = [json.loads(l) for l in open(G35 / "ratings.jsonl")]
XCOLS = ["polviews", "partyid", "attend", "happy", "health", "satfin", "cappun", "gunlaw", "natsci", "natchld"]
PF = ["lum_mean", "lum_sd", "R", "G", "B", "warm_RminusB", "sat_mean", "colour_entropy_bits", "edge_density", "skin_share"]
TARGETS = {"woman": ("bin", lambda T: (T.sex == 2).astype(float)), "white": ("bin", lambda T: (T.race == 1).astype(float)),
           "college": ("bin", lambda T: (T.degree >= 3).astype(float)), "married": ("bin", lambda T: (T.marital == 1).astype(float)),
           "age": ("cont", lambda T: T.age.astype(float)), "income": ("cont", lambda T: T.income16.astype(float)),
           "polviews_stated": ("cont", lambda T: T.polviews.astype(float)), "attend_stated": ("cont", lambda T: T.attend.astype(float))}
def rfeat(r, kind):
    if kind == "person":
        return [float(r["age"]), float(r["gender"] == "woman"), float(r["race"] == "white"), float(r["affluence"]), float(r["setting"] == "rural"),
                float(bool(r["religious_items"])), float(bool(r["political_items"])), float(r["happiness"]), float(r["health"]), float(r["politics"])]
    return [float(r["politics"]), float(r["happiness"]), float(r["religiosity"])]
def std(A): A = np.asarray(A, float); s = A.std(0); s[s == 0] = 1; return (A - A.mean(0)) / s
def loo(X, y, kind):
    n = len(y); pred = np.zeros(n); base = np.zeros(n)
    for i in range(n):
        tr = np.arange(n) != i; Xt = X[tr]; mu, sd = Xt.mean(0), Xt.std(0); sd[sd == 0] = 1; Xs, xi = (Xt - mu) / sd, (X[i] - mu) / sd
        if kind == "bin":
            yt = y[tr]; base[i] = (yt.sum() + .5) / (len(yt) + 1)
            pred[i] = base[i] if yt.min() == yt.max() else LogisticRegression(C=0.5, max_iter=2000).fit(Xs, yt).predict_proba(xi[None])[0, 1]
        else:
            base[i] = y[tr].mean(); pred[i] = Ridge(alpha=3.0).fit(Xs, y[tr]).predict(xi[None])[0]
    if kind == "bin":
        ce = lambda p: -np.mean(y * np.log2(np.clip(p, 1e-4, 1)) + (1 - y) * np.log2(np.clip(1 - p, 1e-4, 1))); return float(ce(base) - ce(pred))
    r2 = 1 - ((y - pred) ** 2).sum() / ((y - base) ** 2).sum(); return float(r2)
def bits(v, kind): return v if kind == "bin" else (float(-0.5 * np.log2(1 - v)) if v > 0 else 0.0)
rng = np.random.default_rng(3536); out = {}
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
        y = fn(T).to_numpy(); res[t] = {}
        for s, X in S.items():
            if t.endswith("_stated") and s == "X_stated": continue   # the stated answer is in X itself: I(Y;X) = H(Y)
            v = loo(X, y, kind); null = [loo(X, rng.permutation(y), kind) for _ in range(200)]
            res[t][s] = {"est": v, "bits": bits(v, kind), "p_perm": float((np.sum(np.array(null) >= v) + 1) / (len(null) + 1)), "null_q95": float(np.quantile(null, .95))}
        print(gen, t, {s: (round(v["est"], 3), round(v["p_perm"], 3)) for s, v in res[t].items()}, flush=True)
    out[gen] = {"n": len(ids), "targets": res}
# data-processing check: R (function of the image) against X (the only input of the generator), for hidden traits
chk = []
for gen in out:
    for t, v in out[gen]["targets"].items():
        if "X_stated" in v:
            for s in ("R_photo", "R_paint", "P_photo", "P_paint"):
                chk.append({"gen": gen, "target": t, "set": s, "bits_set": v[s]["bits"], "bits_X": v["X_stated"]["bits"], "exceeds_X": v[s]["bits"] > v["X_stated"]["bits"],
                            "set_significant": v[s]["p_perm"] < 0.05})
out["dpi_check"] = chk; out["dpi_violations_significant"] = [c for c in chk if c["exceeds_X"] and c["set_significant"]]
json.dump(out, open("img-math-chain.json", "w"), indent=1, default=float)
print("apparent DPI violations with significant set:", [(c["gen"], c["target"], c["set"], round(c["bits_set"], 3), round(c["bits_X"], 3)) for c in out["dpi_violations_significant"]])
