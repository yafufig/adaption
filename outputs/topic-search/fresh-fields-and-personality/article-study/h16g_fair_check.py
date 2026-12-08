"""Exploratory check of v3.23 (reserve, open targets): independent numpy ridge, same N people for every model.
A tuned ridge on 20 answers; B Gemma-cal (v3.14 recipe); C tuned ridge on 20 answers + Gemma's 10 forecasts;
D tuned ridge on the residual of Gemma-cal. Only the data loader is shared with the earlier analysis."""
import json
import numpy as np
import h16g_reserve as hg

data, p4tr, tarr, raw, curve, *_ = hg.prepare("reserve")
x = hg.gemma_x(data, hg.load_array(hg.ARRAY), [(0, 800)], p4tr, tarr)
tid, Y, YT = x.train_idx[:400], data.y_tr, data.truth
ALPH = np.array([1, 3, 10, 30, 100, 300, 1000, 3000.])


def ridge(Xf, yf, Xt, alphas):
    m, s = Xf.mean(0), Xf.std(0); s = np.where(s > 0, s, 1); ym = yf.mean(0)
    U, d, V = np.linalg.svd((Xf - m) / s, full_matrices=False)
    P, Z = U.T @ (yf - ym), (Xt - m) / s @ V.T
    return [ym + Z @ ((d / (d**2 + a))[:, None] * P) for a in alphas]


def tuned(Xf, yf, Xt, rng):
    f = rng.permutation(len(Xf)) % 5
    e = np.zeros(len(ALPH))
    for k in range(5):
        for i, p in enumerate(ridge(Xf[f != k], yf[f != k], Xf[f == k], ALPH)):
            e[i] += np.square(p - yf[f == k]).sum()
    return ridge(Xf, yf, Xt, [ALPH[e.argmin()]])[0]


rng, out = np.random.default_rng(2612), {}
W = np.random.default_rng(42).multinomial(800, np.ones(800) / 800, size=2000)
for n in (50, 100, 200, 400):
    S = 200 if n < 400 else 1
    L = {k: np.zeros((S, 800)) for k in "ABCD"}
    for s in range(S):
        ix = rng.choice(400, n, replace=False)
        for h, (cols, _) in enumerate(data.histories):
            Xf, Xt, yf = data.train[tid[ix]][:, cols].astype(float), data.test[:, cols], Y[tid[ix]]
            gf, gt = x.train[h][:400][ix], x.real[h]
            vx = ((gf - gf.mean(0))**2).sum(0)
            b = 1 + (((gf - gf.mean(0)) * (yf - yf.mean(0))).sum(0) / np.maximum(vx, 1e-12) - 1) * n / (n + 20)
            a = yf.mean(0) - b * gf.mean(0)
            cf, ct = a + b * gf, a + b * gt
            for k, p in (("A", tuned(Xf, yf, Xt, rng)), ("B", ct), ("C", tuned(np.c_[Xf, gf], yf, np.c_[Xt, gt], rng)),
                         ("D", ct + tuned(Xf, yf - cf, Xt, rng))):
                L[k][s] += np.square(p - YT).mean(1) / 2
    P = {k: v.mean(0) for k, v in L.items()}
    out[n] = {"mse": {k: float(v.mean()) for k, v in P.items()}}
    for k in "BCD":
        d = P[k] - P["A"]
        out[n][k + "-A"] = [float(d.mean()), *np.quantile(W @ d / 800, [.025, .975]).tolist()]
    print(n, {k: np.round(v, 4).tolist() if isinstance(v, list) else {a: round(b, 4) for a, b in v.items()} for k, v in out[n].items()}, flush=True)
json.dump({"status": "exploratory, post hoc, open reserve targets; person-bootstrap CI conditional on subsamples", "result": out},
          open("h16g-fair-check.json", "w"), indent=1)
