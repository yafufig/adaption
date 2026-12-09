"""Post hoc (after v3.25 run; reviewer request): proper scoring rules on reserve rows 800-1599.
Hosted models return a probability distribution over 1..5 per target item; the registered metric scored only its mean.
Here: ranked probability score (RPS, lower is better) and log score (negative log probability of the observed answer,
probabilities floored at 0.001 and renormalised) for every arm of v3.25, against two cohort distributions fitted on the
2,000 IPIP-4 cohort members: D1 = item marginal distribution (the distributional item mean), D4 = multinomial logistic
regression per item on the 20 history answers (standardised), penalty chosen by 5-fold cohort CV on log loss. Both
histories averaged as in the registered MSE. Person bootstrap 10,000, seed 42. Exploratory."""
import json
import numpy as np
from sklearn.linear_model import LogisticRegression
import reserve2 as r

FLOOR = 1e-3; CS = (0.001, 0.01, 0.1, 1.0, 10.0)


def probs(C, arm, m, n, d1):
    P = np.zeros((2, n, 10, 5)); bad = 0
    for h in range(2):
        for i in range(n):
            q = C.get(f"{arm}|{m}|res|{i}|{h}")
            if q is None or q["probs"] is None: P[h, i] = d1; bad += 1
            else: P[h, i] = np.asarray(q["probs"])
    P = np.clip(P, 0, None); P /= P.sum(-1, keepdims=True); return P, bad


def rps(P, y):
    O = (np.arange(1, 6)[None, None, :] >= y[..., None]).astype(float)  # observed CDF: 1 where k >= y
    return np.square(np.cumsum(P, -1) - O)[..., :4].sum(-1).mean(-1)  # mean over items, per person


def logs(P, y):
    Q = np.maximum(P, FLOOR); Q /= Q.sum(-1, keepdims=True)
    return -np.log(np.take_along_axis(Q, (y.astype(int) - 1)[..., None], -1)[..., 0]).mean(-1)


def cohort_logit(X, Y, Xt, fold):
    m, s = X.mean(0), X.std(0); Z, Zt = (X - m) / s, (Xt - m) / s; out = np.zeros((len(Xt), Y.shape[1], 5)); cs = []
    for j in range(Y.shape[1]):
        ll = []
        for c in CS:
            e = 0.0
            for k in range(5):
                a, b = fold != k, fold == k; f = LogisticRegression(C=c, max_iter=2000).fit(Z[a], Y[a, j]); p = np.full((b.sum(), 5), 1e-9)
                p[:, f.classes_.astype(int) - 1] = f.predict_proba(Z[b]); e -= np.log(p[np.arange(b.sum()), Y[b, j].astype(int) - 1]).sum()
            ll.append(e)
        c = CS[int(np.argmin(ll))]; cs.append(c); f = LogisticRegression(C=c, max_iter=2000).fit(Z, Y[:, j]); out[:, j, f.classes_.astype(int) - 1] = f.predict_proba(Zt)
    return out, cs


def main():
    train, st, H = r.cohort(); Y = train[:, r.T].astype(float); y = r.targets(); x = r.inputs(); n = len(y); C = r.cache()
    d1 = np.stack([np.bincount(Y[:, j].astype(int), minlength=6)[1:] / len(Y) for j in range(10)])
    fold = np.random.default_rng(0).permutation(2000) % 5; D4 = []; cs = []
    for c in H:
        p, k = cohort_logit(train[:, c].astype(float), Y, x[:, c], fold); D4.append(p); cs.append(k)
    D4 = np.stack(D4); D1 = np.broadcast_to(d1, (2, n, 10, 5))
    dr = np.random.default_rng(42).integers(n, size=(10000, n))
    s = lambda d: {"mean": float(d.mean()), "ci95": np.quantile(d[dr].mean(1), [.025, .975]).tolist()}
    sc = lambda P: {"rps": np.mean([rps(P[h], y) for h in range(2)], 0), "log": np.mean([logs(P[h], y) for h in range(2)], 0)}
    S = {"D1 item distribution": sc(D1), "D4 cohort logistic": sc(D4)}; bad = {}
    for m in r.MODELS:
        P, bad[f"M|{m}"] = probs(C, "M", m, n, d1); S[f"means prompt | {m}"] = sc(P)
    P, bad["B|gemma"] = probs(C, "B", r.G, n, d1); S["original prompt | gemma-4-31b-it"] = sc(P)
    o = {"plan": "post hoc after v3.25 (reviewer request)", "status": "exploratory, reserve rows 800-1599 already opened", "n_people": n,
         "logit_C_per_history": cs, "invalid_replaced_by_D1": bad, "floor": FLOOR, "scores": {}}
    for k, v in S.items():
        o["scores"][k] = {"rps": float(v["rps"].mean()), "log": float(v["log"].mean()),
                          "rps_minus_D1": s(v["rps"] - S["D1 item distribution"]["rps"]), "rps_minus_D4": s(v["rps"] - S["D4 cohort logistic"]["rps"]),
                          "log_minus_D1": s(v["log"] - S["D1 item distribution"]["log"]), "log_minus_D4": s(v["log"] - S["D4 cohort logistic"]["log"])}
        q = o["scores"][k]; print(f"{k:40s} RPS {q['rps']:.4f}  -D1 {q['rps_minus_D1']['mean']:+.4f}  -D4 {q['rps_minus_D4']['mean']:+.4f} {np.round(q['rps_minus_D4']['ci95'],4)} | log {q['log']:.4f} -D4 {q['log_minus_D4']['mean']:+.4f}", flush=True)
    (r.HERE / "reserve2-proper-scores.json").write_text(json.dumps(o, indent=1) + "\n")


if __name__ == "__main__":
    main()
