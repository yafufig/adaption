"""Extra pre-tests before freezing H1-H9 (opened IPIP-4 only; IPIP-5 untouched).

(a) H9 on the R5 pretest sample (IPIP-4 train rows 20-79): R5 'real' vs no-cohort rivals on the SAME people.
(b) H8 ceiling: kNN on the six image numbers vs kNN on answers vs P4; k chosen by 5-fold CV on the training cohort.

usage: pretest_extra.py ROOT OUT.json R5CACHE...
"""
import json, sys
from pathlib import Path
import numpy as np
from sklearn.model_selection import KFold
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
sys.path.insert(0, str(Path(__file__).parent))
from hypothesis_pretests import KEYS, TARGET, WORK, boot_ci, six_numbers
from adapter_identity_ipip import load_ipip
from adapter_identity_audit import predict

ID0, ROWS = 300000, np.arange(20, 80)
KS = (10, 20, 50, 100, 200)


def text_rule(emb, cols, x, slope=0.5):
    cos = emb[cols] @ emb[TARGET].T
    w = np.maximum(cos, 0) ** 2 * np.outer(KEYS[cols], KEYS[TARGET])
    return 3.0 + slope * ((x - 3.0) @ w) / np.maximum(np.abs(w).sum(0), 1e-12)


def knn_pred(a_tr, y_tr, a_te, k):
    idx = NearestNeighbors(n_neighbors=k).fit(a_tr).kneighbors(a_te, return_distance=False)
    return y_tr[idx].mean(1)


def cv_k(a, y):
    errs = {k: 0.0 for k in KS}
    for tr, va in KFold(5, shuffle=True, random_state=0).split(a):
        for k in KS:
            errs[k] += np.square(knn_pred(a[tr], y[tr], a[va], k) - y[va]).mean()
    return min(errs, key=errs.get)


def main():
    root, out, caches = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:]
    train, test, _, histories, *_ = load_ipip(root / "ipip50.zip", offset=10800)
    emb = np.load(WORK / "r6/ipip-embeddings.npy")
    res = {"note": "extra pre-tests on opened IPIP-4; not confirmatory"}

    # (a) H9 on the R5 sample
    people = train[ROWS]; y = people[:, TARGET].astype(float)
    mid = np.square(3.0 - y).mean(1)
    txt = np.mean([np.square(text_rule(emb, cols, people[:, cols]) - y).mean(1) for cols, _ in histories], 0)
    h9 = {"n": len(ROWS), "midpoint": float(mid.mean()), "text_rule_slope_0.5": float(txt.mean())}
    for c in caches:
        recs = {json.loads(l)["key"]: json.loads(l) for l in Path(c).read_text().splitlines()}
        ev = lambda k: np.asarray(recs[k]["probs"]) @ np.arange(1, 6) if recs.get(k, {}).get("probs") else np.full(10, np.nan)
        real = np.nanmean([[np.square(ev(f"{ID0+i}|h{h}|real") - y[i]).mean() for i in range(len(ROWS))]
                           for h in range(len(histories))], 0)
        best = np.minimum(mid.mean(), txt.mean())
        rival = mid if mid.mean() <= txt.mean() else txt
        d = real - rival
        h9[Path(c).stem] = {"mse_real": float(np.nanmean(real)), "minus_best_rival": float(np.nanmean(d)),
                            "ci95": boot_ci(d[np.isfinite(d)]), "minus_midpoint": float(np.nanmean(real - mid)),
                            "minus_midpoint_ci95": boot_ci((real - mid)[np.isfinite(real)]), "best_rival_mse": float(best)}
    res["H9_on_R5_sample"] = h9

    # (b) H8 ceiling on IPIP-4 test
    y_tr, y_te = train[:, TARGET].astype(float), test[:, TARGET].astype(float)
    h8 = {}
    for name, (cols, _) in zip(("EA", "ESO"), histories):
        p4 = np.square(predict(train[:, cols], test[:, cols], y_tr) - y_te).mean(1)
        row = {"P4": float(p4.mean())}
        for label, f in (("answers", lambda x: x[:, cols].astype(float)), ("six_numbers", lambda x: six_numbers(x[:, cols], cols))):
            s = StandardScaler().fit(f(train)); a_tr, a_te = s.transform(f(train)), s.transform(f(test))
            k = cv_k(a_tr, y_tr)
            m = np.square(knn_pred(a_tr, y_tr, a_te, k) - y_te).mean(1)
            row[label] = {"k_cv": k, "mse": float(m.mean()), "minus_P4": float((m - p4).mean()), "ci95": boot_ci(m - p4)}
        row["six_minus_answers"] = float(row["six_numbers"]["mse"] - row["answers"]["mse"])
        h8[name] = row
    res["H8_ceiling"] = h8
    out.write_text(json.dumps(res, indent=1) + "\n"); print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
