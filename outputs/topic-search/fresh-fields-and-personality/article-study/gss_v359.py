"""v3.59: sealed test of hierarchical miscalibration and of two-level recalibration on 12 GSS 2024 items never read in this project.
Test: all 149 GSS 2024 people never used in any earlier block plus 651 drawn from the others; pilot pool: 400 further people.
check | collect SHARD SHARDS | manifest | run   (plan: input/ideas/text-vs-cohort-plan-v3.59.md)"""
import hashlib, json, sys, time
import numpy as np, pandas as pd
import gss_v346 as b
import anes_v341 as _a
g = b.g
b.W = g.ROOT / "work/gss/v359"; b.MAN = g.HERE / "gss2024-v359-manifest.json"; OUT = g.HERE / "gss-v359-results.json"; b.MODELS = tuple(_a.NINE)
USED = g.ROOT / "work/gss/v359/used_ids.json"; USED_SHA = "bff84d4dd98e7cc2a594064ec53c6c967464a1ac6777b541bcaa4072e6e9a47b"
NS = "We are faced with many problems in this country, none of which can be solved easily or inexpensively. Are we spending too much, too little, or about the right amount on "
SPY = ["too little", "about right", "too much"]; F5 = ["strongly favor", "favor", "neither favor nor oppose", "oppose", "strongly oppose"]
W7 = lambda grp: (f"Where would you rate {grp} in general on a scale from 1 to 7, where 1 means hard-working and 7 means lazy?", ["point 1: hard-working", "point 2", "point 3", "point 4", "point 5", "point 6", "point 7: lazy"], {i: i for i in range(1, 8)})
b.Q = {"nathealy": (NS + "health?", SPY, {1: 1, 2: 2, 3: 3}), "natracey": (NS + "assistance to Black people?", SPY, {1: 1, 2: 2, 3: 3}), "natcityy": (NS + "assistance to big cities?", SPY, {1: 1, 2: 2, 3: 3}),
 "marhisp": ("What about having a close relative marry a Hispanic or Latin American person? Would you strongly favor, favor, neither favor nor oppose, oppose, or strongly oppose it?", F5, {1: 1, 2: 2, 3: 3, 4: 4, 5: 5}),
 "marwht": ("What about having a close relative marry a white person? Would you strongly favor, favor, neither favor nor oppose, oppose, or strongly oppose it?", F5, {1: 1, 2: 2, 3: 3, 4: 4, 5: 5}),
 "workblks": W7("Black people"), "workwhts": W7("white people"),
 "relpersn": ("To what extent do you consider yourself a religious person?", ["very religious", "moderately religious", "slightly religious", "not religious at all"], {1: 1, 2: 2, 3: 3, 4: 4}),
 "sprtprsn": ("To what extent do you consider yourself a spiritual person?", ["very spiritual", "moderately spiritual", "slightly spiritual", "not spiritual at all"], {1: 1, 2: 2, 3: 3, 4: 4}),
 "fear": ("Is there any area right around where you live, that is within a mile, where you would be afraid to walk alone at night?", ["yes", "no"], {1: 1, 2: 2}),
 "parsol": ("Compared to your parents when they were the age you are now, do you think your own standard of living now is much better, somewhat better, about the same, somewhat worse, or much worse than theirs was?", ["much better", "somewhat better", "about the same", "somewhat worse", "much worse"], {1: 1, 2: 2, 3: 3, 4: 4, 5: 5}),
 "goodlife": ("The way things are in America, people like me and my family have a good chance of improving our standard of living. Do you strongly agree, agree, neither agree nor disagree, disagree, or strongly disagree?", ["strongly agree", "agree", "neither agree nor disagree", "disagree", "strongly disagree"], {1: 1, 2: 2, 3: 3, 4: 4, 5: 5})}
b.ITEMS = ITEMS = list(b.Q); NTEST, NPILOT = 800, 400
def _draw():
    assert hashlib.sha256(USED.read_bytes()).hexdigest() == USED_SHA; u = set(json.load(open(USED))["used"])
    d = b._raw(); t = d[d.year == 2024].sort_values("id").reset_index(drop=True); new = np.where(~t.id.isin(u))[0]; old = np.where(t.id.isin(u))[0]
    rng = np.random.default_rng(5959); old = rng.permutation(old); te = np.sort(np.r_[new, old[:NTEST - len(new)]]); pi = np.sort(old[NTEST - len(new):NTEST - len(new) + NPILOT])
    return t, te, pi, set(t.id.iloc[new])
def test_inputs(): t, te, _, _ = _draw(); return t.iloc[te][["id"] + g.PERSONA].reset_index(drop=True)
def pilot_inputs(): t, _, pi, _ = _draw(); return t.iloc[pi][["id"] + g.PERSONA].reset_index(drop=True)
def all_inputs(): return pd.concat([test_inputs(), pilot_inputs()], ignore_index=True)
def _targets(ids):
    if not b.committed(): raise PermissionError("GSS 2024 answers to the v3.59 items stay closed until the manifest is committed")
    d = b._raw(); t = d[d.year == 2024].set_index("id"); return t.loc[ids, ITEMS].reset_index()
def check():
    t, p = test_inputs(), pilot_inputs(); _, _, _, new = _draw(); assert not set(t.id) & set(p.id)
    print("test", len(t), "of which never used", len(set(t.id) & new), "pilot", len(p)); _, lab = g.load([2021, 2022]); print(b.prompt(t.iloc[0], lab)[-1800:])
    try: _targets(t.id); print("SEAL BROKEN")
    except PermissionError: print("seal ok")
def collect(shard, shards): b.test_inputs = all_inputs; b.collect(shard, shards)
def manifest():
    c = b.cohort(); A = all_inputs(); Xa = g.onehot(A); F = {}; Cs = {}
    for j, x in enumerate(ITEMS):
        s = c[c[x].notna()]; y = s[x].to_numpy().astype(int); k = len(b.Q[x][1]); p, C = g.coh_fit(g.onehot(s), y, Xa, k); F[f"COH|{j}"] = p; Cs[x] = C
    Cc = {json.loads(l)["key"]: json.loads(l) for p in b.W.glob("cache-*.jsonl") for l in p.open()}; gate = {}
    for m in b.MODELS:
        miss = bad = 0; P = [[] for _ in ITEMS]
        for _, r in A.iterrows():
            q = Cc.get(f"{m}|{int(r.id)}"); miss += q is None; bad += bool(q) and q["probs"] is None
            for j in range(len(ITEMS)): P[j].append(np.asarray(q["probs"][j]) if q and q["probs"] else np.full(len(b.Q[ITEMS[j]][1]), 1 / len(b.Q[ITEMS[j]][1])))
        for j in range(len(ITEMS)): F[f"{m}|{j}"] = np.array(P[j])
        gate[m] = {"missing": int(miss), "invalid": int(bad), "passed": miss == 0 and bad <= .05 * len(A)}
    print(json.dumps(gate))
    if any(x["missing"] for x in gate.values()): sys.exit("incomplete")
    np.savez_compressed(b.W / "forecasts.npz", **{k: np.asarray(v, np.float32) for k, v in F.items()}, ids=A.id.to_numpy())
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    o = {"block": "GSS 2024, 12 unread items, hierarchical miscalibration and two-level recalibration", "plan": "input/ideas/text-vs-cohort-plan-v3.59.md", "targets_seen": False, "gate": gate, "coh_C": Cs,
         "forecasts_sha256": sha(b.W / "forecasts.npz"), "code_sha256": {f: sha(g.HERE / f) for f in ("gss_v359.py", "gss_v346.py", "gss_v333.py", "ipip5_access.py")}, "written": time.strftime("%Y-%m-%d %H:%M:%S")}
    with b.MAN.open("x") as f: f.write(json.dumps(o, indent=1) + "\n")

# ---------------- frozen analysis ----------------
def run():
    m = json.loads(b.MAN.read_text()); z = np.load(b.W / "forecasts.npz"); assert hashlib.sha256((b.W / "forecasts.npz").read_bytes()).hexdigest() == m["forecasts_sha256"]; assert not OUT.exists(), "single run"
    A = all_inputs(); assert (A.id.to_numpy() == z["ids"]).all(); Y = _targets(A.id.to_numpy()); J = len(ITEMS); K = [len(b.Q[x][1]) for x in ITEMS]; _, _, _, NEW = _draw()
    te, pi = np.arange(NTEST), np.arange(NTEST, NTEST + NPILOT); tested = [mm for mm in b.MODELS if m["gate"][mm]["passed"]]; T = len(tested)
    y = [Y[x].to_numpy() for x in ITEMS]; ok = [np.isfinite(v) for v in y]; OH = [np.eye(K[j])[np.nan_to_num(y[j], nan=1).astype(int) - 1] for j in range(J)]
    pid, ide = A.partyid.to_numpy(), A.polviews.to_numpy(); cell = np.where(pid <= 2, 0, np.where(pid >= 4, 2, 1)) * 3 + np.where(ide <= 3, 0, np.where(ide >= 5, 2, 1))
    P = {mm: [z[f"{mm}|{j}"].astype(float) for j in range(J)] for mm in tested}; P["ensemble"] = [np.mean([P[mm][j] for mm in tested], 0) for j in range(J)]; P["COH"] = [z[f"COH|{j}"].astype(float) for j in range(J)]
    def split(F, Yo, c):
        cF, cY = np.zeros_like(F), np.zeros_like(Yo)
        for q in np.unique(c): w = c == q; cF[w] = F[w].mean(0); cY[w] = Yo[w].mean(0)
        return (cF - F.mean(0), cY - Yo.mean(0)), (F - cF, Yo - cY)
    def slopes(F, items, people):
        acc = {"G": [0.0, 0.0], "I": [0.0, 0.0]}
        for j in items:
            w = people[ok[j][people]]; (fg, yg), (fi, yi) = split(F[j][w], OH[j][w], cell[w]); n = len(w)
            acc["G"][0] += (fg * yg).sum() / n; acc["G"][1] += (fg * fg).sum() / n; acc["I"][0] += (fi * yi).sum() / n; acc["I"][1] += (fi * fi).sum() / n
        return {"bG": acc["G"][0] / acc["G"][1], "bI": acc["I"][0] / acc["I"][1]}
    rng = np.random.default_rng(5959); BOOT = [(rng.integers(J, size=J), te[rng.integers(NTEST, size=NTEST)]) for _ in range(1000)]
    o = {"plan": "v3.59", "status": "pre-registered, single run", "tested_models": tested, "n_never_used_in_test": int(A.id.iloc[te].isin(NEW).sum()), "models": {}}
    for mm in (*tested, "ensemble", "COH"):
        full = slopes(P[mm], range(J), te); bs = [slopes(P[mm], it, pe) for it, pe in BOOT]
        o["models"][mm] = full | {"bI_ci": np.quantile([x["bI"] for x in bs], [.025, .975]).tolist(), "diff_ci": np.quantile([x["bI"] - x["bG"] for x in bs], [.025, .975]).tolist(),
                                  "bI_never_used": slopes(P[mm], range(J), te[A.id.iloc[te].isin(NEW).to_numpy()])["bI"]}
    H = {}
    n95 = sum(o["models"][mm]["bI_ci"][1] < 1 for mm in tested); H["H95"] = {"count_bI_upper_below_1": n95, "of": T, "confirmed": n95 >= T - 2}
    n96 = sum(o["models"][mm]["diff_ci"][1] < 0 for mm in tested); H["H96"] = {"count_bI_minus_bG_upper_below_0": n96, "of": T, "confirmed": n96 >= T - 2}
    # pilot-based procedures, 40 draws of 50 pilot people
    Xa = g.onehot(A); Z = np.c_[(pd.Series(pid).replace(7, 3).to_numpy() - 3) / 2, (ide - 4) / 1.5]; rngp = np.random.default_rng(5960); draws = [np.sort(rngp.choice(pi, 50, replace=False)) for _ in range(40)]
    def brier_pp(F):
        L = np.zeros(NTEST); n = np.zeros(NTEST)
        for j in range(J): w = te[ok[j][te]]; L[w] += np.square(F[j][w] - OH[j][w]).sum(1); n[w] += 1
        return L / np.maximum(n, 1)
    def pilot_slopes(F, pil):
        s = slopes(F, range(J), pil); fy = ff = 0.0
        for j in range(J):
            w = pil[ok[j][pil]]; DF, DY = F[j][w] - F[j][w].mean(0), OH[j][w] - OH[j][w].mean(0); fy += (DF * DY).sum() / len(w); ff += (DF * DF).sum() / len(w)
        return s["bG"], s["bI"], fy / ff
    clip = lambda v: float(np.clip(v, 0, 1.5))
    def apply(F, pil, lg, li):
        out = []
        for j in range(J):
            w = pil[ok[j][pil]]; lev = OH[j][w].mean(0) - F[j][w].mean(0); Ft = F[j][te]; (fg, _), (fi, _) = split(Ft, Ft, cell[te])
            q = F[j].copy(); q[te] = Ft.mean(0) + lg * fg + li * fi + lev; q = np.clip(q, 1e-6, None); out.append(q / q.sum(1, keepdims=True))
        return out
    def ridge2(pil):
        out = []
        for j in range(J):
            w = pil[ok[j][pil]]; yy = OH[j][w]; x = Z[w]; mu = x.mean(0); X0 = x - mu; best, bl = None, None
            for lam in (2, 8, 32, 128, 512, 1e9):
                e = 0.0
                for k in range(5):
                    h = np.arange(len(w)) % 5 == k; Xt, Yt = X0[~h], yy[~h]; co = np.linalg.solve(Xt.T @ Xt + lam * np.eye(2), Xt.T @ (Yt - Yt.mean(0))); e += ((X0[h] @ co + Yt.mean(0) - yy[h]) ** 2).sum()
                if best is None or e < best: best, bl = e, lam
            co = np.linalg.solve(X0.T @ X0 + bl * np.eye(2), X0.T @ (yy - yy.mean(0))); q = np.maximum((Z - mu) @ co + yy.mean(0), 1e-6); out.append(q / q.sum(1, keepdims=True))
        return out
    def logit(pil):
        out = []
        for j in range(J):
            w = pil[ok[j][pil]]; yy = y[j][w].astype(int)
            try: out.append(g.coh_fit(Xa[w], yy, Xa, K[j], Cs=(0.03, 0.1, 0.3, 1.0))[0] if len(np.unique(yy)) > 1 else np.tile(np.bincount(yy, minlength=K[j] + 1)[1:] / len(yy), (len(A), 1)))
            except ValueError: out.append(np.tile(np.bincount(yy, minlength=K[j] + 1)[1:] / len(yy), (len(A), 1)))
        return out
    acc = {mm: {"level": 0, "one": 0, "two": 0, "pred_helps": [], "obs_helps": []} for mm in (*tested, "ensemble")}; rv = {"ridge2": 0, "logit": 0}
    for pil in draws:
        rv["ridge2"] = rv["ridge2"] + brier_pp(ridge2(pil)) / 40; rv["logit"] = rv["logit"] + brier_pp(logit(pil)) / 40
        for mm in acc:
            bg, bi, bp = pilot_slopes(P[mm], pil); Fl = apply(P[mm], pil, 1.0, 1.0); Fo = apply(P[mm], pil, clip(bp), clip(bp)); Ft = apply(P[mm], pil, clip(bg), clip(bi)); Fc = apply(P[mm], pil, 1.0, 0.0)
            acc[mm]["level"] = acc[mm]["level"] + brier_pp(Fl) / 40; acc[mm]["one"] = acc[mm]["one"] + brier_pp(Fo) / 40; acc[mm]["two"] = acc[mm]["two"] + brier_pp(Ft) / 40
            acc[mm]["pred_helps"].append(bi > 0.5); acc[mm]["obs_helps"].append(float(brier_pp(Fl).mean() < brier_pp(Fc).mean()))
    has = np.ones(NTEST, bool); rb = np.random.default_rng(42).integers(NTEST, size=(5000, NTEST)); ci = lambda d: [float(d.mean()), *np.quantile(d[rb].mean(1), [.025, .975]).tolist()]
    rep = {}
    for mm, v in acc.items():
        rep[mm] = {"two_minus_level": ci(v["two"] - v["level"]), "two_minus_one": ci(v["two"] - v["one"]), "brier_two": float(v["two"].mean()), "brier_level": float(v["level"].mean()),
                   "pilot_predicts_personalisation_helps_share": float(np.mean(v["pred_helps"])), "personalisation_helped_share": float(np.mean(v["obs_helps"]))}
    o["repair"] = rep; o["rivals"] = {k: float(v.mean()) for k, v in rv.items()}; o["COH_brier"] = float(brier_pp(P["COH"]).mean())
    best = rv["ridge2"] if rv["ridge2"].mean() < rv["logit"].mean() else rv["logit"]
    n97 = sum((rep[mm]["pilot_predicts_personalisation_helps_share"] > 0.5) == (rep[mm]["personalisation_helped_share"] > 0.5) for mm in tested); H["H97"] = {"count_pilot_threshold_agrees": n97, "of": T, "confirmed": n97 >= T - 2}
    n98 = sum(rep[mm]["two_minus_level"][2] < 0 for mm in tested); H["H98"] = {"count_two_level_beats_level_only": n98, "of": T, "confirmed": n98 >= T - 2}
    n100 = sum(rep[mm]["two_minus_one"][2] < 0 for mm in tested); H["H100"] = {"count_two_level_beats_one_factor": n100, "of": T, "confirmed": n100 >= T - 2}
    d99 = ci(acc["ensemble"]["two"] - best); H["H99"] = {"ensemble_two_minus_best_rival": d99, "best_rival": "ridge2" if best is rv["ridge2"] else "logit", "confirmed": d99[2] < 0}
    o["hypotheses"] = H; json.dump(o, open(OUT, "x"), indent=1, default=float)
    for k_, v in o["models"].items(): print(f"{k_[:30]:30s} bG {v['bG']:.2f} bI {v['bI']:.2f} {np.round(v['bI_ci'], 2)} diff {np.round(v['diff_ci'], 2)} | bI never-used {v['bI_never_used']:.2f}")
    for k_, v in rep.items(): print(f"{k_[:30]:30s} two-level {v['two_minus_level'][0]:+.4f} [{v['two_minus_level'][1]:+.4f},{v['two_minus_level'][2]:+.4f}] vs one {v['two_minus_one'][0]:+.4f} [{v['two_minus_one'][1]:+.4f},{v['two_minus_one'][2]:+.4f}] | brier two {v['brier_two']:.4f}")
    print("rivals", o["rivals"], "COH", o["COH_brier"]); [print(k_, v) for k_, v in H.items()]
if __name__ == "__main__":
    c_ = sys.argv[1]
    if c_ == "collect": collect(int(sys.argv[2]), int(sys.argv[3]))
    else: {"check": check, "manifest": manifest, "run": run}[c_]()
