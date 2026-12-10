"""Exploratory (open Twin-2K-500, after v3.30): does a twin add information beyond the person's own earlier answer?
Per block, a cross-fitted stack y ~ a + b*own_earlier + c*twin (+ population mean via intercept), fitted per column on the
other folds (five folds of people, default_rng(0)); scored on held-out folds against the regression on the earlier answer
alone (RS). Absolute error on [0,1] for ordinal/continuous; for binary, the stacked value is thresholded at 0.5 (hard answer)."""
import json
import numpy as np, pandas as pd
import twin2k_audit as t
import twin2k_blocks as tb


def main():
    o0 = json.loads(t.OUT.read_text()); cols = o0["columns"]; specs = sorted(o0["twins"])
    base = t.SPEC / specs[0] / "csv_comparison/csv_formatted"; H4, H13 = t.read(base / "responses_wave4_formatted.csv"), t.read(base / "responses_wave1_3_formatted.csv")
    ids = H4.index.intersection(H13.index); h4 = H4.loc[ids, cols].apply(pd.to_numeric, errors="coerce").to_numpy(float); h13 = H13.loc[ids, cols].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    vals = [np.unique(h13[~np.isnan(h13[:, j]), j]) for j in range(len(cols))]; nv = np.array([len(v) for v in vals]); lo = np.array([v.min() for v in vals]); hi = np.array([v.max() for v in vals])
    block = np.where(nv == 2, "binary", np.where(nv <= 7, "ordinal", "continuous")); X = np.where(np.isnan(h13), np.nanmean(h13, 0), h13); out = {}
    for s in specs:
        T = t.read(t.SPEC / s / "csv_comparison/csv_formatted/responses_llm_imputed_formatted.csv"); sid = [i for i in T.index if i in set(ids)]; pos = np.array([ids.get_loc(i) for i in sid])
        P = T.loc[sid, cols].apply(pd.to_numeric, errors="coerce").to_numpy(float); Y = h4[pos]; Xs = X[pos]; n = len(sid); fold = np.random.default_rng(0).permutation(n) % 5
        RS = np.full(Y.shape, np.nan); ST = np.full(Y.shape, np.nan)
        for f in range(5):
            tr, te = fold != f, fold == f
            for j in range(len(cols)):
                ok = tr & ~np.isnan(Y[:, j]) & ~np.isnan(P[:, j])
                if ok.sum() < 30: continue
                A1 = np.c_[np.ones(ok.sum()), Xs[ok, j]]; A2 = np.c_[A1, P[ok, j]]
                b1 = np.linalg.lstsq(A1, Y[ok, j], rcond=None)[0]; b2 = np.linalg.lstsq(A2, Y[ok, j], rcond=None)[0]
                pt = np.where(np.isnan(P[te, j]), np.nanmean(P[tr, j]), P[te, j])
                RS[te, j] = b1[0] + b1[1] * Xs[te, j]; ST[te, j] = b2[0] + b2[1] * Xs[te, j] + b2[2] * pt
        q = {"n": n}
        for b in ("binary", "ordinal", "continuous"):
            m = block == b; j = np.where(m)[0]
            def err(Pr):
                if b == "binary":
                    hard = np.where(Pr[:, m] >= (lo[j] + hi[j]) / 2, hi[j], lo[j]); return np.nanmean(np.where(np.isnan(Y[:, m]), np.nan, (hard != Y[:, m]).astype(float)), 1)
                A = np.clip((Pr[:, m] - lo[j]) / (hi[j] - lo[j]), 0, 1); B = (Y[:, m] - lo[j]) / (hi[j] - lo[j]); return np.nanmean(np.abs(A - B), 1)
            e1, e2 = err(RS), err(ST); d = e2 - e1; dr = np.random.default_rng(42).integers(n, size=(5000, n)); bt = np.nanmean(d[dr], 1)
            q[b] = {"RS_err": float(np.nanmean(e1)), "stack_err": float(np.nanmean(e2)), "stack_minus_RS": float(np.nanmean(d)), "ci95": np.quantile(bt, [.025, .975]).tolist()}
        out[s] = q; print(f"{s[:42]:42s}", {b: (round(q[b]['stack_minus_RS'], 4), [round(x, 4) for x in q[b]['ci95']]) for b in ("binary", "ordinal", "continuous")}, flush=True)
    (t.HERE / "twin2k-stack.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
