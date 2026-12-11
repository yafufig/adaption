"""POST HOC, DESCRIPTIVE: does the "weak rival" reversal of H16-G (v3.23) generalise?

For every registered comparison in which a language-model approach (prompted model, recalibrated hybrid, LLM-forecast
predictors or LLM item-correlation prior) was compared against a cohort rival at small N (N <= 200), we keep the
language-model approach fixed and swap only the cohort ridge in the rival:
  (a) FROZEN rival: standardized ridge with the frozen penalty alpha = 30 (P4, adapter_identity_audit.predict);
  (b) TUNED rival:  the same ridge with the penalty chosen by 5-fold CV inside the N cohort people (P4-CV), exactly as
      the comparison's own code defines P4-CV.
Where the registered rival was an envelope (H16 family: min(P1_N, P4_N)) the tuned rival is min(P1_N, P4-CV_N); where
the registered rival was a single ridge (H21, H26, H27, H30: P4-CV) the frozen rival is P4 (alpha 30) alone.
The verdict rule of each comparison (upper 95% bound < 0 -> LM ahead / "confirmed"; lower > 0 -> rival ahead /
"refuted"; otherwise insufficient precision) is applied unchanged to both rivals. A "flip" is a change of label.

This is NOT a registered analysis. All targets used here were opened earlier under their own manifests; no model or
API is called; no sealed loader is touched (each part reproduces the registered number of its own comparison first and
asserts the match before computing anything new). Existing scripts, manifests and results files are only read.

ASSUMPTIONS (stated before running)
 W1. People are the independent unit; each part reuses its comparison's own bootstrap (people x cohort subsamples or
     people x draws) with the original seeds, so the frozen and the tuned contrasts share bootstrap draws.
 W2. Cohort subsamples are replayed from the original seeds (h16: 6060/6061; H21: 2613; H26: 3131; H27: 3232;
     H30: 3434). Replay is verified by reproducing the stored/registered rival forecasts or deltas (asserted).
 W3. P4 (alpha 30) = StandardScaler + Ridge(alpha=30) with intercept; reserve2.ridge(..., [30.]) is the same estimator
     (checked numerically in each part that uses it).
 W4. The ridge penalty grid of P4-CV is the one of the comparison: c5.P4CV_GRID / reserve2.ALPH = 1..3000.
 W5. No distributional assumption (percentile bootstrap). Medians over subsamples are used where the comparison used
     them (H16 family, H26, H27, H30); means where it used means (H21).
Seeds fixed: 42, 2613, 3131, 3232, 3434, 6060, 6061, 6062 (all inherited).

Usage:  python weak_rival_check.py            # runs every part in its own process, then writes json + md
        python weak_rival_check.py PART       # one part -> work/weak-rival-check/PART.json
Parts: h16g-reserve, h16g-ipip5, h16g-100np, h21, h26, h27, h30.
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "2")

import json
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
ROOT = HERE.parents[3]
PARTS_DIR = ROOT / "work" / "weak-rival-check"
OUT_JSON, OUT_MD = HERE / "weak-rival-check.json", HERE / "weak-rival-check.md"
PARTS = ("h16g-reserve", "h16g-ipip5", "h16g-100np", "h21", "h26", "h27", "h30")


def verdict(ci):
    lo, hi = ci
    return "LM ahead (confirmed)" if hi < 0 else "rival ahead (refuted)" if lo > 0 else "insufficient precision"


def check_ridge30():
    """W3: reserve2.ridge(alpha 30) equals sklearn StandardScaler + Ridge(30)."""
    import reserve2 as r
    from adapter_identity_audit import predict
    g = np.random.default_rng(0)
    X, Y, Xt = g.integers(1, 6, (40, 20)).astype(float), g.integers(1, 6, (40, 10)).astype(float), g.integers(1, 6, (7, 20)).astype(float)
    return float(np.abs(r.ridge(X, Y, Xt, [30.])[0] - predict(X, Xt, Y)).max())


# ---------------------------------------------------------------- H16 family (recalibrated Gemma vs envelope)

def _delta(sample_w, n, M, losses, rng, B):
    """= h16g_100np.delta_wide (median over subsamples; people x subsamples bootstrap), generic model list."""
    w = sample_w[:B]
    env = np.min(np.stack([l.mean(1) for l in losses]), 0)
    mx = M.mean(1)
    px = w @ M.T / n
    pe = np.min(np.stack([w @ l.T / n for l in losses]), 0)
    ix = rng.integers(M.shape[0], size=(B, M.shape[0]))
    ie = rng.integers(pe.shape[1], size=(B, pe.shape[1]))
    bm = np.median(np.take_along_axis(px, ix, 1), 1) - np.median(np.take_along_axis(pe, ie, 1), 1)
    return {"delta": float(np.median(mx) - np.median(env)), "ci95": [float(v) for v in np.quantile(bm, [.025, .975])],
            "median_mse_lm": float(np.median(mx)), "median_mse_rival": float(np.median(env))}


def part_h16g_ipip(corpus):
    import h16g_reserve as hg
    c5, r7, vm1 = hg.c5, hg.r7, hg.vm1
    data, p4tr, tarr, raw, curve, *_ = hg.prepare(corpus)
    res = corpus == "reserve"
    arr = hg.load_array(hg.ARRAY if res else hg.IPIP5_ARRAY)
    blocks = [(0, hg.RESERVE_N)] if res else c5.scheduler_blocks(hg.MODEL, "base", "ipip5")[0]
    x = hg.gemma_x(data, arr, blocks, p4tr, tarr)
    idx = np.arange(data.n)
    s = c5.Sample(data, idx, x.perm_hist, (x.perm_key, data.n, "wide"))
    fits = c5.h16_for_x(data, x, idx, s, curve, c5.h16_subsamples(400), 400)
    ref_reg = json.loads((HERE / ("h16g-reserve.json" if res else "h16g-selftest-ipip5-all.json")).read_text())["H16G"]["curve"]
    ref_wide = json.loads((HERE / "h16g-wide-ipip.json").read_text())["reserve" if res else "ipip5-all"]["N"]
    out = {"n_people": data.n, "N": {}}
    for n in (20, 50, 100, 200):
        M, z = fits[n]["M"], curve["N"][n]
        P4CV = np.zeros((c5.H16_SUBSAMPLES, data.n))
        alphas = []
        for si, ix in enumerate(raw[n]["idx"].astype(int)):
            fit, yf = data.train[ix], data.y_tr[ix]
            for cols, groups, _ in r7.histories_for("CSN"):
                err, _ = vm1.cv_curve(fit[:, cols], yf, groups, "P4_alpha", c5.P4CV_GRID)
                a = min(c5.P4CV_GRID, key=lambda v: err[v]); alphas.append(a)
                p = vm1.fit_predict("P4_alpha", a, groups, fit[:, cols], yf, [data.test[:, cols]])[0][0]
                P4CV[si] += np.square(p - data.truth).mean(1) / 2
        frozen = [z["M1"]] + ([z["M4"]] if z["M4"] is not None else [])
        sets = {"frozen": frozen, "tuned": [z["M1"], P4CV], "P4-CV only": [P4CV]}
        row = {k: _delta(s.w, s.n, M, v, np.random.default_rng(c5.H16_BOOT_SEED), c5.H16_B) for k, v in sets.items()}
        row["frozen_rival"] = "min(P1, P4 alpha 30)" if z["M4"] is not None else "P1 only (no ridge below N = 21 in the registered curve)"
        # reproduction checks
        row["check_frozen_point_vs_registered"] = abs(row["frozen"]["delta"] - ref_reg[str(n)]["delta"])
        assert row["check_frozen_point_vs_registered"] < 1e-9, (corpus, n)
        if str(n) in ref_wide:
            row["check_frozen_ci_vs_v323"] = float(np.abs(np.subtract(row["frozen"]["ci95"], ref_wide[str(n)]["original"]["ci95"])).max())
            row["check_P4CV_only_vs_v323"] = float(np.abs(np.subtract([row["P4-CV only"]["delta"], *row["P4-CV only"]["ci95"]],
                                                                       [ref_wide[str(n)]["P4-CV only"]["delta"], *ref_wide[str(n)]["P4-CV only"]["ci95"]])).max())
            assert row["check_P4CV_only_vs_v323"] < 1e-9, (corpus, n)
        row["alpha_counts"] = {f"{a:g}": alphas.count(a) for a in c5.P4CV_GRID}
        row["median_mse"] = {"P1": float(np.median(z["M1"].mean(1))), "P4": None if z["M4"] is None else float(np.median(z["M4"].mean(1))),
                             "P4-CV": float(np.median(P4CV.mean(1))), "Gemma-cal": float(np.median(M.mean(1)))}
        out["N"][n] = row
        print(corpus, n, {k: (round(row[k]["delta"], 4), np.round(row[k]["ci95"], 4).tolist()) for k in sets}, flush=True)
    return out


def part_h16g_100np():
    import h16g_100np as q
    c5, vm1 = q.c5, q.vm1
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler
    data = q.data_and_forecasts()
    curve = q.cohort_curve(data)
    fits = q.calibrated_losses(data)
    w = c5.cv.counts(np.random.default_rng(42).integers(q.N_TEST, size=(c5.B_PERSON, q.N_TEST)), q.N_TEST)
    ref = json.loads((HERE / "h16g-100np.json").read_text())
    out = {"n_people": q.N_TEST, "N": {}}
    for n in (20, 50, 100):
        z, M = curve["N"][n], fits[n]["M"]
        P4CV = np.zeros((q.SUBSAMPLES, q.N_TEST)); alphas = []
        for si, ix in enumerate(curve["indices"][n]):
            yf = data.y_tr[ix]
            acc = np.zeros(q.N_TEST)
            for cols, groups in data.histories:
                err, _ = vm1.cv_curve(data.train[ix][:, cols], yf, groups, "P4_alpha", c5.P4CV_GRID)
                a = min(c5.P4CV_GRID, key=lambda v: err[v]); alphas.append(a)
                sc = StandardScaler().fit(data.train[ix][:, cols])
                p = Ridge(alpha=a).fit(sc.transform(data.train[ix][:, cols]), yf).predict(sc.transform(data.test[:, cols]))
                acc += np.square(p - data.truth).mean(1) / 2
            P4CV[si] = acc

        def rng_at():  # replay the registered stream: one (ix, ie) pair per earlier grid point
            g = np.random.default_rng(c5.H16_BOOT_SEED)
            for _ in range(q.GRID.index(n)):
                g.integers(q.SUBSAMPLES, size=(c5.H16_B, q.SUBSAMPLES)); g.integers(q.SUBSAMPLES, size=(c5.H16_B, q.SUBSAMPLES))
            return g
        frozen = [z["M1"]] + ([z["M4"]] if z["M4"] is not None else [])
        sets = {"frozen": frozen, "tuned": [z["M1"], P4CV], "P4-CV only": [P4CV]}
        row = {k: _delta(w, q.N_TEST, M, v, rng_at(), c5.H16_B) for k, v in sets.items()}
        row["frozen_rival"] = "min(P1, P4 alpha 30)" if z["M4"] is not None else "P1 only (no ridge below N = 21 in the registered curve)"
        reg = ref["H16G_100NP"]["curve"][str(n)]
        row["check_frozen_vs_registered"] = float(np.abs(np.subtract([row["frozen"]["delta"], *row["frozen"]["ci95"]], [reg["delta"], *reg["ci95"]])).max())
        assert row["check_frozen_vs_registered"] < 1e-9, n
        row["alpha_counts"] = {f"{a:g}": alphas.count(a) for a in c5.P4CV_GRID}
        if n == 100:
            row["alpha_counts_vs_S_wide"] = row["alpha_counts"] == ref["S_wide_100"]["alpha_counts"]
        row["median_mse"] = {"P1": float(np.median(z["M1"].mean(1))), "P4": None if z["M4"] is None else float(np.median(z["M4"].mean(1))),
                             "P4-CV": float(np.median(P4CV.mean(1))), "Gemma-cal": float(np.median(M.mean(1)))}
        out["N"][n] = row
        print("100np", n, {k: (round(row[k]["delta"], 4), np.round(row[k]["ci95"], 4).tolist()) for k in sets}, flush=True)
    return out


# ---------------------------------------------------------------- H21 (tuned ridge + Gemma forecasts)

def part_h21():
    import reserve2 as r
    train, st, H = r.cohort(); x = r.inputs(); y = r.targets()          # reserve rows 800-1599, opened under v3.25
    z = np.load(r.W / "arrays.npz"); te = z[f"B|{r.G}|res"]; tr = r.base_train()
    Y = train[:, r.T].astype(float); ref = json.loads((HERE / "reserve2-results.json").read_text())["extra_predictor_B"]
    out = {"n_people": int(len(y)), "ridge30_equals_sklearn_maxabs": check_ridge30(), "N": {}}
    for k, n in enumerate((50, 100, 200)):
        rng = np.random.default_rng(2613); S = 200; L = np.zeros((3, S, len(y)))
        for s in range(S):
            ix = rng.choice(r.NT, n, replace=False); f = rng.permutation(n) % 5
            for h, c in enumerate(H):
                a, b = train[ix][:, c].astype(float), x[:, c]
                L[0, s] += np.square(r.tuned(a, Y[ix], b, f) - y).mean(1) / 2
                L[1, s] += np.square(r.tuned(np.c_[a, tr[h][ix]], Y[ix], np.c_[b, te[h]], f) - y).mean(1) / 2
                L[2, s] += np.square(r.ridge(a, Y[ix], b, [30.])[0] - y).mean(1) / 2
        dT, dF = L[1] - L[0], L[1] - L[2]
        g = np.random.default_rng(42); BT, BF = [], []
        for _ in range(2000):
            wt = np.bincount(g.integers(len(y), size=len(y)), minlength=len(y)) / len(y); j = g.integers(S, size=S)
            BT.append((dT[j] @ wt).mean()); BF.append((dF[j] @ wt).mean())
        row = {"tuned": {"delta": float(dT.mean()), "ci95": np.quantile(BT, [.025, .975]).tolist()},
               "frozen": {"delta": float(dF.mean()), "ci95": np.quantile(BF, [.025, .975]).tolist()},
               "mse": {"P4-CV": float(L[0].mean()), "P4-CV + Gemma": float(L[1].mean()), "P4 alpha 30": float(L[2].mean())}}
        row["check_tuned_vs_registered"] = float(np.abs(np.subtract([row["tuned"]["delta"], *row["tuned"]["ci95"]], [ref[k]["delta"], *ref[k]["ci95"]])).max())
        assert row["check_tuned_vs_registered"] < 1e-9, n
        out["N"][n] = row
        print("h21", n, {q: (round(row[q]["delta"], 4), np.round(row[q]["ci95"], 4).tolist()) for q in ("frozen", "tuned")}, row["mse"], flush=True)
    return out


# ---------------------------------------------------------------- LLM item-correlation prior (H26, H27, H30)

def _paired(dA, dB, bi, bs):
    """reserve5/np100_prior/gss_prior bootstrap: median over subsamples of the person-mean paired difference."""
    out = []
    for d in (dA, dB):
        boot = np.array([np.median(d[bs[b]][:, bi[b]].mean(1)) for b in range(len(bi))])
        out.append({"delta": float(np.median(d.mean(1))), "ci95": [float(v) for v in np.quantile(boot, [.025, .975])],
                    "share_better": float((d.mean(1) < 0).mean())})
    return out


def part_h26():
    import reserve2 as r
    r.A0, r.A1, r.W = 3200, 4000, ROOT / "work/reserve5"; r.MAN = HERE / "ipip5-reserve5-predictions-manifest.json"
    train, st, H = r.cohort(); x = r.inputs(); y = r.targets(); T = r.T; n = len(y); S = 200
    ref = json.loads((HERE / "reserve5-results.json").read_text())["N"]
    mse = lambda a: np.square(a - y[None, None]).mean(-1).mean(1)  # noqa: E731
    g = np.random.default_rng(3131); gb = np.random.default_rng(42); B = 2000
    out = {"n_people": int(n), "ridge30_equals_sklearn_maxabs": check_ridge30(), "N": {}}
    for N in (10, 20, 50, 100, 200):
        idx = [g.choice(len(train), N, replace=False) for _ in range(S)]
        zf = np.load(r.W / f"forecasts-{N}.npz"); cvf = zf[f"P4CV|{N}"]
        P30 = np.zeros((S, 2, n, 10)); maxdiff = 0.0
        for s, ix in enumerate(idx):
            t_ = train[ix].astype(float)
            for h, c in enumerate(H):
                P30[s, h] = r.ridge(t_[:, c], t_[:, T], x[:, c], [30.])[0]
                if s in (0, 1, S - 1):  # W2: replayed subsamples reproduce the stored P4-CV forecasts
                    maxdiff = max(maxdiff, float(np.abs(r.tuned(t_[:, c], t_[:, T], x[:, c], np.arange(N) % 5) - cvf[s, h]).max()))
        assert maxdiff < 1e-4, (N, maxdiff)
        bi = gb.integers(n, size=(B, n)); bs = gb.integers(S, size=(B, S))
        pr, cv, p30, p1 = mse(zf[f"llm-mean|{N}"]), mse(cvf), mse(P30), mse(zf[f"P1|{N}"])
        tuned, frozen = _paired(pr - cv, pr - p30, bi, bs)
        reg = ref[str(N)]["methods"]["llm-mean"]
        row = {"tuned": tuned, "frozen": frozen, "check_tuned_vs_registered": float(np.abs(np.subtract([tuned["delta"], *tuned["ci95"]], [reg["delta_median"], *reg["ci95"]])).max()),
               "check_replayed_P4CV_maxabs": maxdiff,
               "median_mse": {k: float(np.median(v.mean(1))) for k, v in (("prior", pr), ("P4-CV", cv), ("P4 alpha 30", p30), ("P1", p1))}}
        assert row["check_tuned_vs_registered"] < 1e-9, N
        out["N"][N] = row
        print("h26", N, {q: (round(row[q]["delta"], 4), np.round(row[q]["ci95"], 4).tolist()) for q in ("frozen", "tuned")}, row["median_mse"], flush=True)
    return out


def part_h27():
    import np100_prior as q
    import llm_prior_explore as lp
    import reserve2 as r
    tr, te, H, T, items, info = q.data(); P, valid = q.priors(); R = P["llm-mean"]
    g = np.random.default_rng(3232); y = te[:, T]; n = len(y); S = 200
    dr = np.random.default_rng(42); B = 2000
    ref = json.loads((HERE / "np100-prior-results.json").read_text())["N"]
    out = {"n_people": int(n), "N": {}}
    for N in q.NS:
        Pr, CV, F30, P1 = (np.zeros((S, n)) for _ in range(4))
        for s in range(S):
            ix = g.choice(len(tr), N, replace=False); c_ = tr[ix]; a = {k: [] for k in ("pr", "cv", "f30", "p1")}
            for c in H:
                Xf, Yf, Xt = c_[:, c], c_[:, T], te[:, c]; cols = np.r_[c, T]
                a["cv"].append(np.square(r.tuned(Xf, Yf, Xt, np.arange(N) % 5) - y).mean(1))
                a["f30"].append(np.square(r.ridge(Xf, Yf, Xt, [30.])[0] - y).mean(1))
                a["p1"].append(np.square(Yf.mean(0) - y).mean(1))
                a["pr"].append(np.square(lp.fit(Xf, Yf, Xt, R[np.ix_(cols, cols)])[0] - y).mean(1))
            Pr[s], CV[s], F30[s], P1[s] = (np.mean(a[k], 0) for k in ("pr", "cv", "f30", "p1"))
        bi = dr.integers(n, size=(B, n)); bs = dr.integers(S, size=(B, S))
        tuned, frozen = _paired(Pr - CV, Pr - F30, bi, bs)
        reg = ref[str(N)]["methods"]["llm-mean"]
        row = {"tuned": tuned, "frozen": frozen,
               "check_tuned_vs_registered": float(np.abs(np.subtract([tuned["delta"], *tuned["ci95"]], [reg["delta_median"], *reg["ci95"]])).max()),
               "median_mse": {k: float(np.median(v.mean(1))) for k, v in (("prior", Pr), ("P4-CV", CV), ("P4 alpha 30", F30), ("P1", P1))}}
        assert row["check_tuned_vs_registered"] < 1e-9, N
        out["N"][N] = row
        print("h27", N, {k: (round(row[k]["delta"], 4), np.round(row[k]["ci95"], 4).tolist()) for k in ("frozen", "tuned")}, row["median_mse"], flush=True)
    return out


def part_h30():
    import gss_prior as q
    import reserve2 as r
    c = q.cohort(); t = q.test_hist(); yt = q.test_targets()            # GSS 2024 confidence items, opened under v3.34
    Xc, Yc, Xt = c[q.HIST].to_numpy(float), c[q.TGT].to_numpy(float), t[q.HIST].to_numpy(float)
    Y = yt[q.TGT].to_numpy(float); n = len(Y); S = q.S
    ref = json.loads((HERE / "gss-prior-results.json").read_text())["N"]
    g = np.random.default_rng(3434); gb = np.random.default_rng(42); B = 2000
    mse = lambda a: np.square(a - Y[None]).mean(-1)  # noqa: E731
    out = {"n_people": int(n), "N": {}}
    for N in q.NS:
        z = np.load(q.W / f"forecasts-{N}.npz"); assert (z["ids"] == yt.id.to_numpy()).all()
        F30 = np.zeros((S, n, len(q.TGT))); maxdiff = 0.0
        for s in range(S):
            ix = g.choice(len(c), N, replace=False)
            F30[s] = r.ridge(Xc[ix], Yc[ix], Xt, [30.])[0]
            if s in (0, 1, S - 1):
                maxdiff = max(maxdiff, float(np.abs(r.tuned(Xc[ix], Yc[ix], Xt, np.arange(N) % 5) - z["P4CV"][s]).max()))
        assert maxdiff < 1e-4, (N, maxdiff)
        bi = gb.integers(n, size=(B, n)); bs = gb.integers(S, size=(B, S))
        pr, cv, f30, p1 = mse(z["LLM"]), mse(z["P4CV"]), mse(F30), mse(z["P1"])
        tuned, frozen = _paired(pr - cv, pr - f30, bi, bs)
        reg = ref[str(N)]["methods"]["LLM"]["minus_P4CV"]
        row = {"tuned": tuned, "frozen": frozen,
               "check_tuned_vs_registered": float(np.abs(np.subtract([tuned["delta"], *tuned["ci95"]], [reg["delta_median"], *reg["ci95"]])).max()),
               "check_replayed_P4CV_maxabs": maxdiff,
               "median_mse": {k: float(np.median(v.mean(1))) for k, v in (("prior", pr), ("P4-CV", cv), ("P4 alpha 30", f30), ("P1", p1))}}
        assert row["check_tuned_vs_registered"] < 1e-9, N
        out["N"][N] = row
        print("h30", N, {k: (round(row[k]["delta"], 4), np.round(row[k]["ci95"], 4).tolist()) for k in ("frozen", "tuned")}, row["median_mse"], flush=True)
    return out


RUN = {"h16g-reserve": lambda: part_h16g_ipip("reserve"), "h16g-ipip5": lambda: part_h16g_ipip("ipip5-all"),
       "h16g-100np": part_h16g_100np, "h21": part_h21, "h26": part_h26, "h27": part_h27, "h30": part_h30}

# registered comparisons: (part, registered N, label, data, registered rival, LM approach)
TABLE = [
    ("h16g-reserve", 100, "H16-G (v3.21, registered)", "IPIP-5 reserve rows 0-799 (800)", "envelope", "Gemma-4-31B recalibrated on N"),
    ("h16g-100np", 100, "H16-G-100NP (v3.22, registered)", "100NP test (245)", "envelope", "Gemma-4-31B recalibrated on N"),
    ("h21", 50, "H21 (v3.25, registered)", "IPIP-5 reserve rows 800-1599 (800)", "P4-CV", "tuned ridge + Gemma's 10 forecasts"),
    ("h26", 50, "H26 (v3.31, registered)", "IPIP-5 reserve rows 3200-3999 (800)", "P4-CV", "LLM item-correlation prior (4-model mean)"),
    ("h27", 50, "H27 (v3.32, registered)", "100NP test (245)", "P4-CV", "LLM item-correlation prior (4-model mean)"),
    ("h30", 50, "H30 (v3.34, registered)", "GSS 2024 confidence items (1,788)", "P4-CV", "LLM item-correlation prior (4-model mean)"),
    ("h16g-ipip5", 100, "H16-G source row (IPIP-5 Table 14; selection sample, not a test)", "IPIP-5 test (1,600)", "envelope", "Gemma-4-31B recalibrated on N"),
]

NOT_RECOMPUTED = [
    ("H16 (v3.10/v3.14)", "IPIP-5 test, N <= 20",
     "Registered rival at N <= 20 was P1 alone (the v3.6 curve fits no ridge below N = 21), so there is no frozen ridge "
     "to swap. Adding any rival can only raise Delta; the selected candidate (R5-icl Gemma) has no N <= 20 with an upper "
     "bound below zero, and its N = 2 interval [-0.044, +0.182] covers zero where no 5-fold P4-CV can be fitted, so neither "
     "'confirmed' nor 'refuted' is reachable: the verdict cannot flip. Not recomputed (R5-icl candidate pipeline not rerun)."),
    ("H4 (N*0 <= 50) and H14 (N*, descriptive)", "IPIP-5 test",
     "Exchange rates, not a win/loss of an LM approach over a rival. A stronger cohort curve can only lower N*, so "
     "'N*0 <= 50' (confirmed) cannot flip; wide-envelope N* values are already in Table 12. Not recomputed."),
    ("H49, H50, H51 (GSS N*), H28, H32, H34, H40-H43, H48", "GSS / ANES",
     "Cohort rival COH is a multinomial logistic regression whose penalty was CV-tuned from the start; there is no "
     "frozen-penalty variant to compare, and H28/H40-H43/H48 use the full cohort (N > 200)."),
    ("H1, H1+, H9-H12, H19-H20, H22-H25, H35-H36", "IPIP-5 test / reserve",
     "Rivals fitted on the full 2,000-person cohort (N > 200); out of scope (there the frozen alpha costs ~0.005 MSE)."),
]


def build():
    parts = {p: json.loads((PARTS_DIR / f"{p}.json").read_text()) for p in PARTS}
    rows, flips = [], 0
    for part, N, label, data, rival, lm in TABLE:
        r = parts[part]["N"][str(N)]
        vf, vt = verdict(r["frozen"]["ci95"]), verdict(r["tuned"]["ci95"])
        flip = vf != vt
        registered = "registered" in label
        flips += flip and registered
        rows.append({"comparison": label, "data": data, "N": N, "lm_approach": lm,
                     "frozen_rival": r.get("frozen_rival", "P4 alpha 30") if rival == "envelope" else "P4 (alpha 30)",
                     "tuned_rival": "min(P1, P4-CV)" if rival == "envelope" else "P4-CV",
                     "registered_rival": "frozen" if rival == "envelope" else "tuned",
                     "delta_frozen": r["frozen"]["delta"], "ci_frozen": r["frozen"]["ci95"], "verdict_frozen": vf,
                     "delta_tuned": r["tuned"]["delta"], "ci_tuned": r["tuned"]["ci95"], "verdict_tuned": vt, "flip": flip})
    out = {"status": "POST HOC, descriptive; not a registered analysis; no model calls; only already-opened targets",
           "question": "Does an LM win/loss verdict at small N depend on whether the cohort ridge has the frozen (alpha 30) or a CV-tuned penalty?",
           "rule": "Delta = MSE(LM approach) - MSE(rival); upper 95% < 0 -> LM ahead; lower > 0 -> rival ahead; else insufficient precision",
           "table": rows, "flips_among_registered": flips, "n_registered_recomputed": sum("registered" in r["comparison"] for r in rows),
           "not_recomputed": [{"comparison": a, "data": b, "reason": c} for a, b, c in NOT_RECOMPUTED], "parts": parts}
    OUT_JSON.write_text(json.dumps(out, indent=1) + "\n")
    f = lambda d, ci: f"{d:+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}]"  # noqa: E731
    L = ["# Weak-rival check across small-N comparisons (POST HOC, descriptive)\n",
         "Not registered. Written after all results below were known (2026-12-11). No model calls; only targets opened earlier "
         "under their own manifests. Each part first reproduces its registered number exactly (asserted), then swaps only the "
         "cohort ridge: frozen penalty alpha = 30 (P4) versus penalty chosen by 5-fold CV inside the N people (P4-CV). "
         "Delta = MSE(LM approach) - MSE(rival); negative favours the language model. Same bootstrap draws for both rivals.\n",
         "| Comparison | Data | N | LM approach | Delta vs frozen rival [95% CI] | Delta vs tuned rival [95% CI] | Verdict frozen -> tuned | Flip? |",
         "|---|---|---:|---|---:|---:|---|---|"]
    for r in rows:
        reg = " (registered rival)"
        L.append(f"| {r['comparison']} | {r['data']} | {r['N']} | {r['lm_approach']} | "
                 f"{f(r['delta_frozen'], r['ci_frozen'])}{reg if r['registered_rival'] == 'frozen' else ''} | "
                 f"{f(r['delta_tuned'], r['ci_tuned'])}{reg if r['registered_rival'] == 'tuned' else ''} | "
                 f"{r['verdict_frozen']} -> {r['verdict_tuned']} | {'**yes**' if r['flip'] else 'no'} |")
    L += ["", f"Frozen rival: envelope min(P1, P4 alpha 30) for the H16-G family, P4 alpha 30 alone where the registered rival was "
          f"P4-CV. Tuned rival: min(P1, P4-CV) for the H16-G family, P4-CV otherwise.", "",
          f"**Verdicts that flip among the {out['n_registered_recomputed']} registered comparisons recomputed: {flips}.**", "",
          "Reading. The flips run in one direction: every comparison whose LM approach was itself fitted with a tuned or shrunk "
          "cohort step (H16-G, H16-G-100NP, and H21, whose LM approach is a CV-tuned ridge plus Gemma's forecasts) shows an LM "
          "'win' against the frozen ridge and none against the tuned ridge. For H21 the frozen-rival 'win' is pure tuning "
          "(the same ridge with Gemma's columns is CV-tuned while the rival is not), which is the weak-rival artefact in its "
          "plainest form. The LLM item-correlation prior keeps its verdict against both rivals (H26, H27 ahead; H30 behind); its "
          "margin shrinks by a factor of 2-4 when the ridge is tuned (e.g. H26: -0.117 -> -0.027), so the frozen penalty would "
          "have overstated it. H16-G-100NP against the tuned rival alone (min(P1, P4-CV)) gives exactly the registered S-wide "
          "value, so P2 and P3 played no role in that reversal.", "",
          "## Other sizes (descriptive)\n", "| Part | N | Delta vs frozen | Delta vs tuned | MSE: LM / P4 alpha 30 / P4-CV / P1 |", "|---|---:|---:|---:|---|"]
    for p in PARTS:
        for N, r in parts[p]["N"].items():
            m = r.get("median_mse") or r.get("mse")
            lmv = m.get("Gemma-cal", m.get("prior", m.get("P4-CV + Gemma")))
            L.append(f"| {p} | {N} | {f(r['frozen']['delta'], r['frozen']['ci95'])} | {f(r['tuned']['delta'], r['tuned']['ci95'])} | "
                     f"{lmv:.4f} / {m.get('P4') or m.get('P4 alpha 30') or float('nan'):.4f} / {m['P4-CV']:.4f} / {m.get('P1', float('nan')):.4f} |")
    L += ["", "H16-family N = 20 rows: the frozen rival is P1 alone (the registered curve fits no ridge below 21 people); the tuned "
          "rival adds P4-CV. H21 uses means over 200 draws (its registered statistic); the others medians over 200 subsamples.", "",
          "## Not recomputed\n"]
    L += [f"- **{a}** ({b}): {c}" for a, b, c in NOT_RECOMPUTED]
    L += ["", "Reproduce: `python weak_rival_check.py` (parts write to work/weak-rival-check/, outside git)."]
    OUT_MD.write_text("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    if len(sys.argv) > 1:
        p = sys.argv[1]; t0 = time.time(); PARTS_DIR.mkdir(parents=True, exist_ok=True)
        if p == "build":
            return build()
        res = RUN[p](); res["seconds"] = round(time.time() - t0, 1)
        (PARTS_DIR / f"{p}.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
        return
    procs = [subprocess.Popen([sys.executable, __file__, p], cwd=HERE) for p in PARTS if not (PARTS_DIR / f"{p}.json").exists()]
    assert all(pr.wait() == 0 for pr in procs)
    build()


if __name__ == "__main__":
    main()
