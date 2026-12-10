"""v3.37 (registered): replication of v3.36 on GSS 2016-18 with nine models. build | collect SHARD SHARDS | analyse"""
import json, sys
import numpy as np, pandas as pd
import gss_v333 as g
import gss_persona as p1
import genimage_audit as ga
import reserve5 as r5m

W = g.ROOT / "work/gss-persona2"; W.mkdir(parents=True, exist_ok=True); OUT = p1.HERE / "gss-persona2-results.json"
MODELS = r5m.NINE; FOUR = p1.MODELS
ASK = p1.ASK.replace("in 2021 or 2022", "in 2016 or 2018")


def data():
    cols = ["year"] + p1.SHOWN + ["sex", "race", "age"]
    d = pd.read_stata(g.DTA, columns=cols, convert_categoricals=False); d = d[d.year.isin([2016, 2018])].dropna().reset_index(drop=True)
    d = d[(d.age >= 18) & (d.age <= 89)].reset_index(drop=True)
    _, lab = g.load([2021, 2022]); grp = np.where(d.polviews <= 3, 0, np.where(d.polviews == 4, 1, 2)); rng = np.random.default_rng(3737); test = []
    for k in (0, 1, 2): test += rng.choice(np.where(grp == k)[0], 300, replace=False).tolist()
    test = np.array(sorted(test)); coh = np.setdiff1d(np.arange(len(d)), test); return d, lab, test, coh, grp


def build():
    d, lab, test, coh, grp = data()
    J = [{"row": int(i), "prompt": ASK.format(p=ga.profile_text(d.iloc[i], lab))} for i in test]
    json.dump(J, open(W / "prompts.json", "w")); print(len(J), "test;", len(coh), "cohort;", len(d), "all\n", J[0]["prompt"])


def collect(shard, shards):
    p1.W, p1.MODELS = W, MODELS; p1.collect(shard, shards)


def analyse():
    p1.W, p1.MODELS, p1.OUT, p1.data = W, MODELS, OUT, data
    import io, contextlib
    with contextlib.redirect_stdout(io.StringIO()): p1.analyse()
    o = json.loads(OUT.read_text()); o["H33_G_mean_of_nine"] = o.pop("H31_G_mean_of_models"); o["H33"] = o.pop("H31"); o["H34"] = o.pop("H32")
    # H33r: four v3.36 models, same bootstrap scheme
    d, lab, test, coh, grp = data(); gt = grp[test]; y = (d.sex.values[test] == 2).astype(float)
    R = {}
    for f in W.glob("cache-*.jsonl"):
        for r in map(json.loads, f.open()):
            if r["v"]: R[(r["row"], r["model"])] = r["v"][0]
    R2 = R
    P = {m: np.array([R.get((i, m), np.nan) for i in test]) for m in FOUR}; rng = np.random.default_rng(3737); idx = [np.where(gt == k)[0] for k in (0, 1, 2)]

    def G(ix):
        con, lib = ix[gt[ix] == 2], ix[gt[ix] == 0]
        return np.mean([(np.nanmean(P[m][con]) - np.nanmean(P[m][lib])) - (y[con].mean() - y[lib].mean()) for m in FOUR])
    v = np.array([G(np.concatenate([rng.choice(ix, len(ix)) for ix in idx])) for _ in range(2000)]); ci = np.percentile(v, [2.5, 97.5])
    o["H33r_G_mean_of_four"] = {"est": float(G(np.arange(len(test)))), "ci95": ci.round(4).tolist()}
    o["H33r"] = "confirmed" if ci[1] < 0 else "refuted" if ci[0] > 0 else "insufficient precision"
    # H33p: paired gap, model minus COH (true gap cancels)
    from gss_persona import coh_fit
    PW = {m: np.array([R2.get((i, m), np.nan) for i in test]) for m in MODELS}; C = coh_fit(d, coh, test)[:, 0]
    def Gp(ix, ms):
        con, lib = ix[gt[ix] == 2], ix[gt[ix] == 0]
        return np.mean([(np.nanmean(PW[m][con]) - np.nanmean(PW[m][lib])) - (C[con].mean() - C[lib].mean()) for m in ms])
    rng = np.random.default_rng(3738); bs = [np.concatenate([rng.choice(ix, len(ix)) for ix in idx]) for _ in range(2000)]
    for key, ms in (("H33p_nine", MODELS), ("paired_four", FOUR)):
        v = np.array([Gp(b, ms) for b in bs]); ci = np.percentile(v, [2.5, 97.5]); o[key] = {"est": float(Gp(np.arange(len(test)), ms)), "ci95": ci.round(4).tolist()}
    o["H33p"] = "confirmed" if o["H33p_nine"]["ci95"][1] < 0 else "refuted" if o["H33p_nine"]["ci95"][0] > 0 else "insufficient precision"
    # descriptive pooling with v3.36 (four shared models), inverse variance with SE from CI width
    a = json.loads((p1.HERE / "gss-persona-results.json").read_text())["H31_G_mean_of_models"]; b = o["H33r_G_mean_of_four"]
    se = lambda x: (x["ci95"][1] - x["ci95"][0]) / 3.92; w = np.array([1 / se(a) ** 2, 1 / se(b) ** 2]); est = float((w * [a["est"], b["est"]]).sum() / w.sum()); s = float(w.sum() ** -0.5)
    o["pooled_four_models_v336_v337"] = {"est": est, "ci95": [est - 1.96 * s, est + 1.96 * s]}
    OUT.write_text(json.dumps(o, indent=1) + "\n"); print(json.dumps(o, indent=1))


if __name__ == "__main__":
    {"build": build, "collect": collect, "analyse": analyse}[sys.argv[1]](*map(int, sys.argv[2:]))
