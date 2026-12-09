"""Post hoc robustness for v3.30 (written after twin2k-audit.json): same columns, normalisation and rivals, but each
specification is scored on all of its own people (rivals cross-fitted on all 2,057), not on the 500-person intersection."""
import json
import numpy as np, pandas as pd
import twin2k_audit as t


def main():
    o0 = json.loads(t.OUT.read_text()); cols = o0["columns"]; specs = sorted(o0["twins"])
    base = t.SPEC / specs[0] / "csv_comparison/csv_formatted"; H4, H13 = t.read(base / "responses_wave4_formatted.csv"), t.read(base / "responses_wave1_3_formatted.csv")
    ids = H4.index.intersection(H13.index); num = lambda d: d.loc[ids, cols].apply(pd.to_numeric, errors="coerce")
    h4, h13 = num(H4), num(H13); lo, hi = h13.min(), h13.max(); nz = lambda d: ((d - lo) / (hi - lo)).clip(0, 1).to_numpy(float)
    Y, X13 = nz(h4), nz(h13); n, k = Y.shape; fold = np.random.default_rng(0).permutation(n) % 5; Xf = np.where(np.isnan(X13), np.nanmean(X13, 0), X13)
    R = {"M4": np.full(Y.shape, np.nan), "RS": np.full(Y.shape, np.nan), "RR": np.full(Y.shape, np.nan)}
    for f in range(5):
        tr, te = np.where(fold != f)[0], np.where(fold == f)[0]; R["M4"][te] = np.nanmean(Y[tr], 0)
        for j in range(k):
            ok = tr[~np.isnan(Y[tr, j])]; x, y = Xf[ok, j], Y[ok, j]; b = np.cov(x, y)[0, 1] / (x.var(ddof=1) + 1e-12); R["RS"][te, j] = y.mean() + b * (Xf[te, j] - x.mean())
            R["RR"][te, j] = t.ridge_cv(Xf, Y[:, j], ok, te)
    R = {a: np.clip(v, 0, 1) for a, v in R.items()}
    def err(P, YY, sq): E = np.square(P - YY) if sq else np.abs(P - YY); E = np.where(np.isnan(YY) | np.isnan(P), np.nan, E); return np.nanmean(E, 1)
    o = {"plan": "v3.30 post-hoc robustness", "n_people_all": int(n), "twins": {}}
    for s in specs:
        T = t.read(t.SPEC / s / "csv_comparison/csv_formatted/responses_llm_imputed_formatted.csv"); sid = [i for i in T.index if i in set(ids)]; pos = np.array([ids.get_loc(i) for i in sid])
        P = np.clip(((T.loc[sid, cols].apply(pd.to_numeric, errors="coerce") - lo) / (hi - lo)).to_numpy(float), 0, 1); YY = Y[pos]
        q = {"n_people": len(sid), "accuracy": float(1 - np.nanmean(err(P, YY, False))), "mse": float(np.nanmean(err(P, YY, True))), "minus": {}}
        for a, Pr in R.items():
            q["minus"][a] = {"abs_error": t.boot(err(P, YY, False) - err(Pr[pos], YY, False), len(sid)), "sq_error": t.boot(err(P, YY, True) - err(Pr[pos], YY, True), len(sid))}
        o["twins"][s] = q; print(f"{s:52s} n {len(sid)} acc {q['accuracy']:.3f} | " + " ".join(f"{a} {q['minus'][a]['abs_error']['reading'][:5]}/{q['minus'][a]['sq_error']['reading'][:5]}" for a in R), flush=True)
    (t.HERE / "twin2k-robust.json").write_text(json.dumps(o, indent=1) + "\n")


if __name__ == "__main__":
    main()
