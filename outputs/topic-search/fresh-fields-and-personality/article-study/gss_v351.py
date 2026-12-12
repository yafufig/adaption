"""v3.51: sealed test that a model's exchange rate depends on the task, on 12 GSS 2024 items this project has never read.
check | collect SHARD SHARDS | manifest | run   (plan: input/ideas/text-vs-cohort-plan-v3.51.md)
Reuses the v3.46 machinery (persona, prompt format, parser, Adaption collector) with new items, a new test draw and nine models."""
import hashlib, json, sys, time
import numpy as np
from scipy.stats import spearmanr
import gss_v346 as b
g = b.g
b.W = g.ROOT / "work/gss/v351"; b.MAN = g.HERE / "gss2024-v351-manifest.json"; OUT = g.HERE / "gss-v351-results.json"
b.MODELS = ("qwen3.5-397b", "deepseek-v4-flash", "glm-5.2", "gemma-4-31b-it", "qwen3.8-27b", "glm-5.3-flash", "gemma-4-26b-a4b-it",
            "nemotron-SEA-LION-v4.8-120b-a12b", "qwen-SEA-LION-v5-397b-a17b-plus")
b.Q = {
 "helppoor": ("Some people think that the government in Washington should do everything possible to improve the standard of living of all poor Americans (1). Other people think it is not the government's responsibility, and that each person should take care of himself (5). Where would you place yourself on this scale?",
              ["point 1: government should act", "point 2", "point 3: agree with both", "point 4", "point 5: people should help themselves"], {1: 1, 2: 2, 3: 3, 4: 4, 5: 5}),
 "helpsick": ("Some people think that it is the responsibility of the government in Washington to see to it that people have help in paying for doctors and hospital bills (1). Others think that these matters are not the responsibility of the federal government and that people should take care of these things themselves (5). Where would you place yourself on this scale?",
              ["point 1: government should help", "point 2", "point 3: agree with both", "point 4", "point 5: people should help themselves"], {1: 1, 2: 2, 3: 3, 4: 4, 5: 5}),
 "helpblk": ("Some people think that Black people have been discriminated against for so long that the government has a special obligation to help improve their living standards (1). Others believe that the government should not be giving special treatment to Black people (5). Where would you place yourself on this scale?",
             ["point 1: government should help", "point 2", "point 3: agree with both", "point 4", "point 5: no special treatment"], {1: 1, 2: 2, 3: 3, 4: 4, 5: 5}),
 "eqwlth": ("Some people think that the government in Washington ought to reduce the income differences between the rich and the poor (1). Others think that the government should not concern itself with reducing this income difference (7). Where would you place yourself on this scale?",
            ["point 1: government should reduce differences", "point 2", "point 3", "point 4", "point 5", "point 6", "point 7: no government action"], {1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6, 7: 7}),
 "affrmact": ("Some people say that because of past discrimination, Black people should be given preference in hiring and promotion. Others say that such preference is wrong because it discriminates against whites. Are you for or against preferential hiring and promotion of Black people?",
              ["strongly support", "support", "oppose", "strongly oppose"], {1: 1, 2: 2, 3: 3, 4: 4}),
 "wrkwayup": ("Do you agree or disagree: Irish, Italians, Jewish and many other minorities overcame prejudice and worked their way up. Black people should do the same without special favors.",
              ["agree strongly", "agree somewhat", "neither agree nor disagree", "disagree somewhat", "disagree strongly"], {1: 1, 2: 2, 3: 3, 4: 4, 5: 5}),
 "confinan": ("As far as the people running banks and financial institutions are concerned, would you say you have a great deal of confidence, only some confidence, or hardly any confidence at all in them?",
              ["a great deal", "only some", "hardly any"], {1: 1, 2: 2, 3: 3}),
 "conclerg": ("As far as the people running organized religion are concerned, would you say you have a great deal of confidence, only some confidence, or hardly any confidence at all in them?",
              ["a great deal", "only some", "hardly any"], {1: 1, 2: 2, 3: 3}),
 "xmarsex": ("What is your opinion about a married person having sexual relations with someone other than the marriage partner: is it always wrong, almost always wrong, wrong only sometimes, or not wrong at all?",
             ["always wrong", "almost always wrong", "wrong only sometimes", "not wrong at all"], {1: 1, 2: 2, 3: 3, 4: 4}),
 "premarsx": ("If a man and woman have sex relations before marriage, do you think it is always wrong, almost always wrong, wrong only sometimes, or not wrong at all?",
              ["always wrong", "almost always wrong", "wrong only sometimes", "not wrong at all"], {1: 1, 2: 2, 3: 3, 4: 4}),
 "spanking": ("Do you strongly agree, agree, disagree, or strongly disagree that it is sometimes necessary to discipline a child with a good, hard spanking?",
              ["strongly agree", "agree", "disagree", "strongly disagree"], {1: 1, 2: 2, 3: 3, 4: 4}),
 "letin1a": ("Do you think the number of immigrants to America nowadays should be increased a lot, increased a little, remain the same as it is, reduced a little, or reduced a lot?",
             ["increased a lot", "increased a little", "remain the same", "reduced a little", "reduced a lot"], {1: 1, 2: 2, 3: 3, 4: 4, 5: 5})}
b.ITEMS = list(b.Q); NTEST = 800; GRID = (20, 50, 100, 200, 400, 800)


def test_inputs():
    d = b._raw(); t = d[d.year == 2024].sort_values("id"); ix = np.sort(np.random.default_rng(5151).permutation(len(t))[:NTEST])
    return t.iloc[ix][["id"] + g.PERSONA].reset_index(drop=True)
b.test_inputs = test_inputs


def manifest():
    c = b.cohort(); t = test_inputs(); Xt = g.onehot(t); F = {}; Cs = {}
    for j, v in enumerate(b.ITEMS):
        s = c[c[v].notna()]; y = s[v].to_numpy().astype(int); k = len(b.Q[v][1])
        F[f"P1|{j}"] = np.tile(np.bincount(y, minlength=k + 1)[1:] / len(y), (len(t), 1)); p, C = g.coh_fit(g.onehot(s), y, Xt, k); F[f"COH|{j}"] = p; Cs[v] = C
    C = {json.loads(l)["key"]: json.loads(l) for p in b.W.glob("cache-*.jsonl") for l in p.open()}; gate = {}
    for m in b.MODELS:
        miss = bad = 0; P = [[] for _ in b.ITEMS]
        for _, r in t.iterrows():
            q = C.get(f"{m}|{int(r.id)}"); miss += q is None; bad += bool(q) and q["probs"] is None
            for j in range(len(b.ITEMS)): P[j].append(np.asarray(q["probs"][j]) if q and q["probs"] else F[f"P1|{j}"][0])
        for j in range(len(b.ITEMS)): F[f"{m}|{j}"] = np.array(P[j])
        gate[m] = {"missing": int(miss), "invalid": int(bad), "passed": miss == 0 and bad <= .05 * len(t)}
    for j in range(len(b.ITEMS)): F[f"ensemble9|{j}"] = np.mean([F[f"{m}|{j}"] for m in b.MODELS], 0)
    print(json.dumps(gate))
    if any(x["missing"] for x in gate.values()): sys.exit("incomplete")
    np.savez_compressed(b.W / "forecasts.npz", **{k: np.asarray(v, np.float32) for k, v in F.items()}, ids=t.id.to_numpy())
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    o = {"block": "GSS 2024, 12 unread items (sealed), task-dependent exchange rate", "plan": "input/ideas/text-vs-cohort-plan-v3.51.md", "targets_seen": False, "gate": gate, "coh_C": Cs,
         "forecasts_sha256": sha(b.W / "forecasts.npz"), "code_sha256": {f: sha(g.HERE / f) for f in ("gss_v351.py", "gss_v346.py", "gss_v333.py", "ipip5_access.py")},
         "written": time.strftime("%Y-%m-%d %H:%M:%S")}
    with b.MAN.open("x") as f: f.write(json.dumps(o, indent=1) + "\n")


def run():
    m = json.loads(b.MAN.read_text()); z = np.load(b.W / "forecasts.npz"); assert hashlib.sha256((b.W / "forecasts.npz").read_bytes()).hexdigest() == m["forecasts_sha256"]
    assert not OUT.exists(), "single run"
    yt = b.test_targets(); assert (yt.id.to_numpy() == z["ids"]).all(); t = test_inputs(); c = b.cohort(); Xc, Xt = g.onehot(c), g.onehot(t)
    J = range(len(b.ITEMS)); K = [len(b.Q[v][1]) for v in b.ITEMS]; ok = [yt[v].notna().to_numpy() for v in b.ITEMS]
    OH = [np.eye(K[j])[np.nan_to_num(yt[v].to_numpy(), nan=1).astype(int) - 1] for j, v in enumerate(b.ITEMS)]
    pty = t.partyid.to_numpy(); ide = t.polviews.to_numpy(); dem, rep = pty <= 2, (pty >= 4) & (pty <= 6)
    pg = np.where(dem, 0, np.where(rep, 2, 1)); ig = np.where(ide <= 3, 0, np.where(ide == 4, 1, 2)); cells = [(pg == p) & (ig == i) for p in range(3) for i in range(3)]
    def tasks(P):
        ind = np.mean([np.square(P[j][ok[j]] - OH[j][ok[j]]).sum(1).mean() for j in J])
        tv = lambda mk: np.mean([0.5 * np.abs(P[j][mk & ok[j]].mean(0) - OH[j][mk & ok[j]].mean(0)).sum() for j in J])
        allr = np.ones(len(t), bool); marg = tv(allr)
        gap = np.mean([0.5 * np.abs((P[j][dem & ok[j]].mean(0) - P[j][rep & ok[j]].mean(0)) - (OH[j][dem & ok[j]].mean(0) - OH[j][rep & ok[j]].mean(0))).sum() for j in J])
        cs = [mk for mk in cells if mk.sum() >= 10]; w = np.array([mk.sum() for mk in cs], float); cel = float(np.sum(w * np.array([tv(mk) for mk in cs])) / w.sum())
        return {"individual": float(ind), "marginal": float(marg), "gap": float(gap), "cells": cel}
    rng = np.random.default_rng(5151); curve = {}
    for N in GRID:
        acc = []
        for s in range(50):
            ix = rng.choice(len(c), N, replace=False); P = []
            for j, v in enumerate(b.ITEMS):
                sub = ix[c[v].to_numpy()[ix] == c[v].to_numpy()[ix]]; y = c[v].to_numpy()[sub].astype(int); k = K[j]
                marg = np.tile(np.bincount(y, minlength=k + 1)[1:] / max(len(y), 1), (len(t), 1))
                if len(np.unique(y)) < 2: P.append(marg); continue
                try: P.append(g.coh_fit(Xc[sub], y, Xt, k, Cs=(0.03, 0.1, 0.3, 1.0))[0])
                except ValueError: P.append(marg)
            acc.append(tasks(P))
        curve[N] = {k: float(np.mean([a[k] for a in acc])) for k in acc[0]}; print("N", N, curve[N], flush=True)
    curve[len(c)] = tasks([z[f"COH|{j}"] for j in J])
    def nstar(e, k):
        Ns = sorted(curve); B = [curve[n][k] for n in Ns]
        if e >= B[0]: return 20.0, "<="
        if e <= min(B): return float(Ns[-1]), ">="
        for (n0, b0), (n1, b1) in zip(zip(Ns, B), zip(Ns[1:], B[1:])):
            if b1 <= e <= b0 and b0 > b1: return float(np.exp(np.log(n0) + (np.log(n1) - np.log(n0)) * (b0 - e) / (b0 - b1))), ""
        return float(Ns[-1]), ">="
    o = {"plan": "v3.51", "status": "pre-registered, single run", "n_test": len(t), "curve": curve, "models": {}}
    for mm in (*b.MODELS, "ensemble9", "P1"):
        sc = tasks([z[f"{mm}|{j}"] for j in J]); o["models"][mm] = {k: {"error": sc[k], "N_star": nstar(sc[k], k)} for k in sc}
    ns = {k: np.array([o["models"][mm][k]["N_star"][0] for mm in b.MODELS]) for k in ("individual", "marginal", "gap", "cells")}
    o["H60"] = {"count_gap_gt_individual": int((ns["gap"] > ns["individual"]).sum()), "verdict": "confirmed" if (ns["gap"] > ns["individual"]).sum() >= 7 else "refuted"}
    o["H61"] = {"count_marginal_lt_individual": int((ns["marginal"] < ns["individual"]).sum()), "verdict": "confirmed" if (ns["marginal"] < ns["individual"]).sum() >= 7 else "refuted"}
    r = spearmanr(ns["individual"], ns["gap"]).statistic; o["H62"] = {"spearman_individual_gap": float(r), "verdict": "confirmed" if r < 0.5 else "refuted"}
    o["descriptive_spearman"] = {k: float(spearmanr(ns["individual"], ns[k]).statistic) for k in ("marginal", "cells")}
    o["brier_minus_COH"] = {mm: float(o["models"][mm]["individual"]["error"] - curve[len(c)]["individual"]) for mm in (*b.MODELS, "ensemble9")}
    OUT.write_text(json.dumps(o, indent=1, default=float) + "\n"); print(json.dumps({k: o[k] for k in ("H60", "H61", "H62", "descriptive_spearman")}, indent=1))
    for mm, v in o["models"].items(): print(f"{mm:36s}", {k: f"{x['N_star'][1]}{x['N_star'][0]:.0f}" for k, x in v.items()})


if __name__ == "__main__":
    a = sys.argv[1]
    if a == "collect": b.collect(int(sys.argv[2]), int(sys.argv[3]))
    elif a == "check":
        _, lab = g.load([2021, 2022]); t = test_inputs(); print("test", len(t), "items", len(b.ITEMS)); print(b.prompt(t.iloc[0], lab)[:3000])
        try: b.test_targets(); print("SEAL BROKEN")
        except PermissionError as e: print("seal ok:", e)
    else: {"manifest": manifest, "run": run}[a]()
