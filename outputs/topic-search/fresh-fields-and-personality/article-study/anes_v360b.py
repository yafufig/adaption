"""v3.60b: amendment to the sealed v3.60 (registered before the v3.60 manifest and before any answer is read): the lens-model reading of
language models as judges of respondents, out of sample. Cues: the standardised persona one-hot features the models saw. Per item-option
(test people answering the item): environment model = ridge (lambda 5) of the answer indicator on the cues fitted on the 969 cohort people;
judge model = ridge of the model's forecast on the cues; C = corr(answer - environment prediction, forecast - judge prediction) with the judge
model fitted on the test people; Goldberg bootstrapping: judge model fitted on a random half of the test people, achievement of its
predictions and of the raw forecast measured on the other half (20 splits, default_rng(6061)). Averages over item-options weighted by the
answer variance. Usage: anes_v360b.py run (after the v3.60 manifest)"""
import json, hashlib
import numpy as np
import anes_v360 as M
a = M.a; OUT = a.HERE / "anes-v360b-results.json"
def run():
    assert not OUT.exists(), "single run"
    m = json.loads(M.MAN.read_text()); z = np.load(M.W / "forecasts.npz"); assert hashlib.sha256((M.W / "forecasts.npz").read_bytes()).hexdigest() == m["forecasts_sha256"]
    t = M.test_inputs(); yt = M.test_targets(); c = a.cohort(); ct = M.cohort_targets(); tested = [mm for mm in M.MODELS if m["gate"][mm]["passed"]]; T = len(tested)
    Xt, Xc = a.onehot(t).astype(float), a.onehot(c).astype(float); keep = (Xt.std(0) > 0) & (Xc.std(0) > 0); mu, sd = Xc[:, keep].mean(0), Xc[:, keep].std(0); Xt, Xc = (Xt[:, keep] - mu) / sd, (Xc[:, keep] - mu) / sd
    def ridge(X, y, Xn, lam=5.0): A = X.T @ X + lam * np.eye(X.shape[1]); return Xn @ np.linalg.solve(A, X.T @ (y - y.mean())) + y.mean()
    cor = lambda u, v: float(np.corrcoef(u, v)[0, 1]) if u.std() > 0 and v.std() > 0 else np.nan
    rng = np.random.default_rng(6061); res = {}
    for mm in (*tested, "ensemble"):
        rows = []
        for j, v in enumerate(M.ITEMS):
            y = yt[v].to_numpy(); ok = ~np.isnan(y); K = len(M.Q[v][1]); OH = np.eye(K)[y[ok].astype(int) - 1]
            yc = ct[v].to_numpy(); okc = ~np.isnan(yc); OHc = np.eye(K)[yc[okc].astype(int) - 1]
            F = (np.mean([z[f"{x}|{j}"].astype(float) for x in tested], 0) if mm == "ensemble" else z[f"{mm}|{j}"].astype(float))[ok]; Xs = Xt[ok]; n = len(F)
            for k in range(K):
                yk, fk = OH[:, k], F[:, k]
                if yk.std() == 0 or fk.std() == 0 or OHc[:, k].std() == 0: continue
                pe = ridge(Xc[okc], OHc[:, k], Xs); ps = ridge(Xs, fk, Xs); C = cor(yk - pe, fk - ps)
                gl, raw = [], []
                for _ in range(20):
                    p = rng.permutation(n); A_, B_ = p[: n // 2], p[n // 2:]; pb = ridge(Xs[A_], fk[A_], Xs[B_]); gl.append(cor(pb, yk[B_])); raw.append(cor(fk[B_], yk[B_]))
                rows.append((yk.var(), cor(yk, pe), cor(fk, ps), cor(pe, ps), C, float(np.nanmean(raw)), float(np.nanmean(gl))))
        R = np.array(rows); w = R[:, 0] / R[:, 0].sum(); avg = lambda col: float(np.nansum(w * R[:, col]))
        res[mm] = {"R_e_out_of_sample": avg(1), "R_s": avg(2), "G": avg(3), "C": avg(4), "achievement_half": avg(5), "linear_judge_half": avg(6)}
    H = {"H107": {"count_abs_C_below_0.05": sum(abs(res[x]["C"]) < 0.05 for x in tested), "of": T, "confirmed": sum(abs(res[x]["C"]) < 0.05 for x in tested) >= T - 2},
         "H108": {"count_linear_judge_beats_judge": sum(res[x]["linear_judge_half"] > res[x]["achievement_half"] for x in tested), "of": T,
                  "confirmed": sum(res[x]["linear_judge_half"] > res[x]["achievement_half"] for x in tested) >= T - 2}}
    json.dump({"plan": "v3.58b-style amendment v3.60b", "models": res, "hypotheses": H}, open(OUT, "x"), indent=1)
    for x, v in res.items(): print(f"{x[:30]:30s} " + " ".join(f"{k} {val:.3f}" for k, val in v.items()))
    print(H)
if __name__ == "__main__": run()
