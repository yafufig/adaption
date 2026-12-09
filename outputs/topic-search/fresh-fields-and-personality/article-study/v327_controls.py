"""v3.27 post-hoc controls (exploratory, open IPIP-4; written after reading v327-pictures.json).
Question: is the 'answers + picture' gain over P4-CV specific to pictures, or would any second kernel on the same 20 answers give it?
Same blend grid, CV folds, bootstrap and people as v327_pictures.analyse Q2. Second kernels compared:
  mae-h|igtd|grid (the Q2 pick), random-b|igtd|grid (untrained net), dinov2-l|bars|mean, RBF on standardised answers
  (bandwidth = median distance), degree-2 polynomial on standardised answers."""
import json
import numpy as np
import v327_pictures as v
r = v.r


def main():
    train, test, st, H = v.data(); n, y = len(train), test[:, r.T]; Y = train[:, r.T]; fold = np.random.default_rng(0).permutation(n) % 5; A = np.concatenate([train, test]); B = len(test)
    pm = lambda P: np.mean([np.square(p - y).mean(1) for p in P], 0); dr = np.random.default_rng(42).integers(B, size=(10000, B))
    s = lambda d: {"mean": float(d.mean()), "ci95": np.quantile(d[dr].mean(1), [.025, .975]).tolist()}
    cv = pm([r.tuned(train[:, c], Y, test[:, c], fold) for c in H]); Xs = [(A[:, c] - train[:, c].mean(0)) / train[:, c].std(0) for c in H]; raw = [v.kern(X, n) for X in Xs]

    def rbf(X):
        sq = np.square(X).sum(1); D = sq[:, None] + sq[None, :n] - 2 * X @ X[:n].T; D = np.maximum(D, 0); return np.exp(-D / np.median(D[:n, :n]))

    def poly(X): G = X @ X[:n].T / X.shape[1]; return (1 + G) ** 2
    pic = lambda m, e, p: (lambda h: v.kern(np.load(v.W / f"{m}-{e}-h{h}.npz")[p], n))
    second = {"mae-h|igtd|grid": pic("mae-h", "igtd", "grid"), "random-b|igtd|grid": pic("random-b", "igtd", "grid"), "dinov2-l|bars|mean": pic("dinov2-l", "bars", "mean"),
              "rbf-answers": lambda h: rbf(Xs[h]), "poly2-answers": lambda h: poly(Xs[h])}
    ws = (0, .5, .8, .95, 1); o = {"plan": "v3.27 post-hoc control", "status": "exploratory, open IPIP-4, after seeing Q2", "blends": {}}
    for k, f in second.items():
        P, Wt, Pk, cvm = [], [], [], []
        for h in range(2):
            K2 = f(h); K2 = K2 / np.mean(np.diag(K2[:n, :n]))  # comparable scale
            res = [v.cvfit(w * raw[h] + (1 - w) * K2, Y, n, fold) for w in ws]; i = int(np.argmin([x[0] for x in res])); Wt.append(ws[i]); P.append(res[i][1]); Pk.append(res[0][1]); cvm.append(res[i][0])
        o["blends"][k] = {"blend_minus_P4CV": s(pm(P) - cv), "alone_minus_P4CV": s(pm(Pk) - cv), "weights_on_answers": Wt, "cohort_cv_mse": float(np.mean(cvm))}
        print(k, json.dumps(o["blends"][k]), flush=True)
    (r.HERE / "v327-controls.json").write_text(json.dumps(o, indent=1) + "\n")


if __name__ == "__main__":
    main()
