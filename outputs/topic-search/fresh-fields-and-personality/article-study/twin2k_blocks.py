"""Post hoc (after an internal review flagged that 44 of 78 columns are binary): v3.30 by block, with rivals that give
hard answers like the twins. Blocks by the number of distinct wave 1-3 values: binary (2), ordinal (3-7), continuous (>7).
Binary: share of exact matches. Ordinal/continuous: absolute error on the [0,1] scale and squared error.
Rivals (cross-fitted, five folds, default_rng(0); never the scored person's wave-4 answer):
  MODE / MEDIAN: majority answer (binary, ordinal) or median (continuous) of wave 4 in the other folds;
  MEAN: wave-4 mean of the other folds (not a hard answer; shown for reference);
  R0: the person's own wave 1-3 answer (in the twin's persona);
  RSH: regression toward the mean, a + b * own earlier answer, rounded to the nearest observed value (hard).
Sensitivity: ordinal block without Q158, Q161 and 'Omission bias ', which may be nominal codes.
All 13 specifications, each on all of its own people."""
import json
import numpy as np, pandas as pd
import twin2k_audit as t

NOMINAL = ("Q158", "Q161", "Omission bias ")


def main():
    o0 = json.loads(t.OUT.read_text()); cols = o0["columns"]; specs = sorted(o0["twins"])
    base = t.SPEC / specs[0] / "csv_comparison/csv_formatted"; H4, H13 = t.read(base / "responses_wave4_formatted.csv"), t.read(base / "responses_wave1_3_formatted.csv")
    ids = H4.index.intersection(H13.index); num = lambda d: d.loc[ids, cols].apply(pd.to_numeric, errors="coerce")
    h4, h13 = num(H4).to_numpy(float), num(H13).to_numpy(float); n, k = h4.shape
    vals = [np.unique(h13[~np.isnan(h13[:, j]), j]) for j in range(k)]; nv = np.array([len(v) for v in vals])
    block = np.where(nv == 2, "binary", np.where(nv <= 7, "ordinal", "continuous")); lo, hi = np.array([v.min() for v in vals]), np.array([v.max() for v in vals])
    sc = lambda a: np.clip((a - lo) / (hi - lo), 0, 1)
    fold = np.random.default_rng(0).permutation(n) % 5; X = np.where(np.isnan(h13), np.nanmean(h13, 0), h13)
    R = {r: np.full((n, k), np.nan) for r in ("MODE/MEDIAN", "MEAN", "R0", "RSH")}; R["R0"] = X.copy()
    snap = lambda a, j: vals[j][np.abs(vals[j][None, :] - np.asarray(a)[:, None]).argmin(1)]
    for f in range(5):
        tr, te = np.where(fold != f)[0], np.where(fold == f)[0]
        for j in range(k):
            y = h4[tr, j]; ok = ~np.isnan(y); y, x = y[ok], X[tr, j][ok]
            if block[j] == "continuous": R["MODE/MEDIAN"][te, j] = np.median(y)
            else: u, c = np.unique(y, return_counts=True); R["MODE/MEDIAN"][te, j] = u[c.argmax()]
            R["MEAN"][te, j] = y.mean(); b = np.cov(x, y)[0, 1] / (x.var(ddof=1) + 1e-12); R["RSH"][te, j] = snap(y.mean() + b * (X[te, j] - x.mean()), j)
    def score(P, Y, mask):
        E = {}
        Pm, Ym = P[:, mask], Y[:, mask]; bad = np.isnan(Pm) | np.isnan(Ym)
        if block[mask][0] == "binary": E["match"] = np.nanmean(np.where(bad, np.nan, (np.round(Pm) == Ym).astype(float)), 1)
        else:
            j = np.where(mask)[0]; A, B = sc(Pm) if False else (Pm - lo[j]) / (hi[j] - lo[j]), (Ym - lo[j]) / (hi[j] - lo[j]); A = np.clip(A, 0, 1); B = np.clip(B, 0, 1)
            E["abs"] = np.nanmean(np.where(bad, np.nan, np.abs(A - B)), 1); E["sq"] = np.nanmean(np.where(bad, np.nan, np.square(A - B)), 1)
        return E
    masks = {"binary": block == "binary", "ordinal": block == "ordinal", "ordinal_no_nominal": (block == "ordinal") & ~np.isin(np.array(cols), NOMINAL), "continuous": block == "continuous"}
    o = {"plan": "v3.30 post-hoc blocks", "n_columns": {b: int(m.sum()) for b, m in masks.items()}, "rivals": {}, "twins": {}}
    for b, m in masks.items():
        o["rivals"][b] = {r: {kk: float(np.nanmean(vv)) for kk, vv in score(P, h4, m).items()} for r, P in R.items()}
    for s in specs:
        T = t.read(t.SPEC / s / "csv_comparison/csv_formatted/responses_llm_imputed_formatted.csv"); sid = [i for i in T.index if i in set(ids)]; pos = np.array([ids.get_loc(i) for i in sid])
        P = T.loc[sid, cols].apply(pd.to_numeric, errors="coerce").to_numpy(float); Y = h4[pos]; q = {"n_people": len(sid)}
        for b, m in masks.items():
            st = score(P, Y, m); q[b] = {kk: float(np.nanmean(vv)) for kk, vv in st.items()}; q[b]["minus"] = {}
            for r, Pr in R.items():
                sr = score(Pr[pos], Y, m)
                q[b]["minus"][r] = {kk: t.boot(st[kk] - sr[kk] if kk != "match" else sr[kk] - st[kk], len(sid)) for kk in st}  # >0 = rival better
        o["twins"][s] = q
        print(f"{s[:44]:44s} bin match {q['binary']['match']:.3f} vs mode {o['rivals']['binary']['MODE/MEDIAN']['match']:.3f} R0 {o['rivals']['binary']['R0']['match']:.3f} RSH {o['rivals']['binary']['RSH']['match']:.3f} | ord abs {q['ordinal']['abs']:.3f} | cont abs {q['continuous']['abs']:.3f}", flush=True)
    print(json.dumps(o["rivals"], indent=0)[:1500])
    (t.HERE / "twin2k-blocks.json").write_text(json.dumps(o, indent=1) + "\n")


if __name__ == "__main__":
    main()
