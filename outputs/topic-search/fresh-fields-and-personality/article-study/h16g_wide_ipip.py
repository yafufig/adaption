"""v3.23: S-wide sensitivity of H16-G (post hoc) on the IPIP-5 reserve (800) and on IPIP-5 (1,600). No model calls."""
import json

import numpy as np

import h16g_reserve as hg
from h16g_100np import delta_wide

c5, r7, vm1 = hg.c5, hg.r7, hg.vm1
NS = (50, 100, 200)


def wide(data, idxs):
    """Per-subsample person MSE of P2, P3, P4-CV; the body of c5.curve_sensitivity for arbitrary test people."""
    from adapter_identity_audit import predict
    from sklearn.decomposition import FactorAnalysis
    T = hg.TARGET
    M = {k: np.zeros((len(idxs), data.n)) for k in ("P2", "P3", "P4-CV")}
    alphas = []
    for si, ix in enumerate(idxs):
        fit, yf = data.train[ix], data.y_tr[ix]
        fa = FactorAnalysis(n_components=5, random_state=0).fit(fit.astype(float))
        cov = fa.components_.T @ fa.components_ + np.diag(fa.noise_variance_)
        for cols, groups, _ in r7.histories_for("CSN"):
            xt = data.test[:, cols]
            p2 = predict(r7.domain_scores(fit[:, cols], cols), r7.domain_scores(xt, cols), yf)
            b = cov[np.ix_(T, cols)] @ np.linalg.pinv(cov[np.ix_(cols, cols)])
            p3 = fa.mean_[T] + (xt - fa.mean_[cols]) @ b.T
            err, _ = vm1.cv_curve(fit[:, cols], yf, groups, "P4_alpha", c5.P4CV_GRID)
            a = min(c5.P4CV_GRID, key=lambda v: err[v])
            alphas.append(a)
            p4cv = vm1.fit_predict("P4_alpha", a, groups, fit[:, cols], yf, [xt])[0][0]
            for k, pr in (("P2", p2), ("P3", p3), ("P4-CV", p4cv)):
                M[k][si] += np.square(pr - data.truth).mean(1) / 2
    return M, {f"{a:g}": alphas.count(a) for a in c5.P4CV_GRID}


def corpus(name):
    data, p4tr, tarr, raw, curve, *_ = hg.prepare(name)
    res = name == "reserve"
    arr = hg.load_array(hg.ARRAY if res else hg.IPIP5_ARRAY)
    blocks = [(0, hg.RESERVE_N)] if res else c5.scheduler_blocks(hg.MODEL, "base", "ipip5")[0]
    x = hg.gemma_x(data, arr, blocks, p4tr, tarr)
    idx = np.arange(data.n)
    s = c5.Sample(data, idx, x.perm_hist, (x.perm_key, data.n, "wide"))
    fits = c5.h16_for_x(data, x, idx, s, curve, c5.h16_subsamples(400), 400)
    ref = json.loads((hg.HERE / ("h16g-reserve.json" if res else "h16g-selftest-ipip5-all.json")).read_text())["H16G"]["curve"]
    out = {"n_people": data.n, "N": {}}
    for n in NS:
        M, z = fits[n]["M"], curve["N"][n]
        W, alphas = wide(data, raw[n]["idx"].astype(int))
        sets = {"original": [z["M1"], z["M4"]], "wide": [z["M1"], z["M4"], *W.values()], "P4-CV only": [W["P4-CV"]]}
        row = {}
        for k, losses in sets.items():
            row[k] = delta_wide(s, M, losses, np.random.default_rng(c5.H16_BOOT_SEED))
            row[k].pop("models")
        d = abs(row["original"]["delta"] - ref[str(n)]["delta"])
        assert d < 1e-9, (name, n, d)
        row["original_point_vs_published_absdiff"] = d
        row["median_mse"] = {k: float(np.median(v.mean(1))) for k, v in
                             {"P1": z["M1"], "P4": z["M4"], **W, "Gemma-cal": M}.items()}
        row["alpha_counts"] = alphas
        out["N"][n] = row
        print(name, n, {k: (round(row[k]["delta"], 4), np.round(row[k]["ci95"], 4).tolist()) for k in sets}, row["median_mse"], flush=True)
    return out


if __name__ == "__main__":
    # one corpus per process: h16g_reserve closes the other corpus' targets in each mode
    import sys
    name, path = sys.argv[1], hg.HERE / "h16g-wide-ipip.json"
    out = json.loads(path.read_text()) if path.exists() else {
        "plan": "v3.23", "status": "post-hoc sensitivity; rule fixed before computation; H16-G verdict unchanged"}
    out[name] = corpus(name)
    if name == "reserve":
        lo, hi = out[name]["N"][100]["wide"]["ci95"]
        out["reading"] = ("gain holds against the tuned envelope" if hi < 0 else "tuned cohort beats the hybrid" if lo > 0
                          else "gain against the tuned envelope not established")
        print(out["reading"])
    path.write_text(json.dumps(c5.jsonable(out), indent=1, ensure_ascii=False) + "\n")
