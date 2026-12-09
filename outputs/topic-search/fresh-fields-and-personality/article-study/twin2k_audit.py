"""v3.30: audit of the released Twin-2K-500 digital twins (13 specifications) against population means,
test-retest, regression toward the mean and ridge on the persona. Public data, re-analysis. Run once."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[3]; D = ROOT / "work/twin2k/LLM_simulation_results"
SPEC = D / "llm_simulations_all_specifications"; OUT = HERE / "twin2k-audit.json"


def read(p):
    d = pd.read_csv(p, header=0, skiprows=[1, 2], low_memory=False); d = d[pd.to_numeric(d["TWIN_ID"], errors="coerce").notna()]
    d["TWIN_ID"] = d["TWIN_ID"].astype(float).astype(int); return d.set_index("TWIN_ID").sort_index()


def boot(d, n):
    dr = np.random.default_rng(42).integers(n, size=(10000, n)); b = np.nanmean(d[dr], 1) if np.isnan(d).any() else d[dr].mean(1)
    lo, hi = np.quantile(b, [.025, .975]); return {"mean": float(np.nanmean(d)), "ci95": [float(lo), float(hi)], "reading": "rival ahead" if lo > 0 else "twin ahead" if hi < 0 else "not distinguished"}


def ridge_cv(X, y, tr, te, alphas=10.0 ** np.arange(-2, 3.5, .5)):
    fold = np.random.default_rng(1).permutation(len(tr)) % 5; Xt, yt = X[tr], y[tr]; m, s = Xt.mean(0), Xt.std(0) + 1e-9; ym = yt.mean()
    def fit(a, b, al):
        Z = (Xt[a] - m) / s; U, dd, V = np.linalg.svd(Z, full_matrices=False); P = U.T @ (yt[a] - yt[a].mean()); return lambda Q: yt[a].mean() + ((Q - m) / s) @ V.T @ ((dd / (dd ** 2 + al)) * P)
    err = [sum(np.square(fit(fold != k, None, al)(Xt[fold == k]) - yt[fold == k]).sum() for k in range(5)) for al in alphas]
    return fit(np.ones(len(tr), bool), None, alphas[int(np.argmin(err))])(X[te])


def main():
    specs = sorted(p.name for p in SPEC.iterdir() if (p / "csv_comparison/csv_formatted/responses_llm_imputed_formatted.csv").exists())
    base = SPEC / specs[0] / "csv_comparison/csv_formatted"; H4, H13 = read(base / "responses_wave4_formatted.csv"), read(base / "responses_wave1_3_formatted.csv")
    mp = json.loads((D / "wave4_formatted_to_catalog_mapping.json").read_text()); mcols = [m["formatted_column"] for m in mp]; qid = {m["formatted_column"]: m["QuestionID"] for m in mp}
    T = {s: read(SPEC / s / "csv_comparison/csv_formatted/responses_llm_imputed_formatted.csv") for s in specs}
    ids = H4.index.intersection(H13.index)
    for s in specs: ids = ids.intersection(T[s].index)
    num = lambda d: d.loc[ids].apply(pd.to_numeric, errors="coerce")
    h4, h13 = num(H4[[c for c in mcols if c in H4]]), num(H13[[c for c in mcols if c in H13]])
    cols = [c for c in h4 if c in h13 and h4[c].notna().mean() >= .5 and h13[c].notna().mean() >= .5 and all(c in T[s] and pd.to_numeric(T[s].loc[ids, c], errors="coerce").notna().mean() >= .5 for s in specs)]
    lo, hi = h13[cols].min(), h13[cols].max(); keep = [c for c in cols if hi[c] > lo[c]]; cols = keep; rng_ = (hi - lo)[cols]
    nz = lambda d: ((d[cols] - lo[cols]) / rng_).clip(0, 1).to_numpy(float)
    Y, X13 = nz(h4), nz(h13); n, k = Y.shape; fold = np.random.default_rng(0).permutation(n) % 5
    Xf = np.where(np.isnan(X13), np.nanmean(X13, 0), X13)
    R = {"M13": np.broadcast_to(np.nanmean(X13, 0), Y.shape).copy(), "R0": X13.copy(), "M4": np.full(Y.shape, np.nan), "RS": np.full(Y.shape, np.nan), "RR": np.full(Y.shape, np.nan)}
    R["R0"] = np.where(np.isnan(R["R0"]), R["M13"], R["R0"])
    for f in range(5):
        tr, te = np.where(fold != f)[0], np.where(fold == f)[0]; R["M4"][te] = np.nanmean(Y[tr], 0)
        for j in range(k):
            ok = tr[~np.isnan(Y[tr, j])]; x, y = Xf[ok, j], Y[ok, j]; b = np.cov(x, y)[0, 1] / (x.var(ddof=1) + 1e-12); R["RS"][te, j] = y.mean() + b * (Xf[te, j] - x.mean())
            R["RR"][te, j] = ridge_cv(Xf, Y[:, j], ok, te)
    for key in R: R[key] = np.clip(R[key], 0, 1)
    tw = {s: np.clip(nz(T[s].loc[ids].apply(pd.to_numeric, errors="coerce")), 0, 1) for s in specs}
    def err(P, sq):
        E = np.abs(P - Y) if not sq else np.square(P - Y); E = np.where(np.isnan(Y) | np.isnan(P), np.nan, E); return np.nanmean(E, 1)
    o = {"plan": "v3.30", "status": "re-analysis of public data, single run", "n_people": int(n), "n_columns": int(k), "columns": cols,
         "question_ids": sorted({qid[c] for c in cols}), "rivals": {}, "twins": {}}
    for nm, P in R.items(): o["rivals"][nm] = {"accuracy": float(1 - np.nanmean(err(P, False))), "mse": float(np.nanmean(err(P, True)))}
    for s in specs:
        P = tw[s]; ea, es = err(P, False), err(P, True); cov = float(np.mean(~np.isnan(P)))
        q = {"accuracy": float(1 - np.nanmean(ea)), "mse": float(np.nanmean(es)), "coverage": cov, "minus": {}}
        for nm, Pr in R.items():
            q["minus"][nm] = {"abs_error": boot(ea - err(Pr, False), n), "sq_error": boot(es - err(Pr, True), n)}
        o["twins"][s] = q
        print(f"{s:55s} acc {q['accuracy']:.4f} mse {q['mse']:.4f} | -M4 sq {q['minus']['M4']['sq_error']['mean']:+.4f} {q['minus']['M4']['sq_error']['reading']} | -RR sq {q['minus']['RR']['sq_error']['mean']:+.4f} {q['minus']['RR']['sq_error']['reading']} | -RS abs {q['minus']['RS']['abs_error']['mean']:+.4f}", flush=True)
    print({k2: {kk: round(vv, 4) for kk, vv in v.items()} for k2, v in o["rivals"].items()})
    assert not OUT.exists(), "single run"; OUT.write_text(json.dumps(o, indent=1) + "\n")


if __name__ == "__main__":
    main()
