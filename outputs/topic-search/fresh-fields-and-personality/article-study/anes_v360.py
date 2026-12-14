"""v3.60: sealed test of shared person readings, monoculture and within-group over-dispersion on 12 ANES 2024 items never read in this
project. Same 800 test people and 969 cohort people as v3.41; nine models; one call per person and model.
check | collect SHARD SHARDS | manifest | run   (plan: input/ideas/text-vs-cohort-plan-v3.60.md)"""
import hashlib, json, sys, threading, time, zipfile
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd
import anes_v341 as a
W = a.ROOT / "work/anes/v360"; MAN = a.HERE / "anes2024-v360-manifest.json"; OUT = a.HERE / "anes-v360-results.json"; MODELS = a.NINE
S7 = lambda lo, hi: ["point 1: " + lo, "point 2", "point 3", "point 4", "point 5", "point 6", "point 7: " + hi]
F7 = ["favor a great deal", "favor a moderate amount", "favor a little", "neither favor nor oppose", "oppose a little", "oppose a moderate amount", "oppose a great deal"]
SP = ["increased a lot", "increased a little", "kept the same", "decreased a little", "decreased a lot"]
TR = ["always", "most of the time", "about half the time", "some of the time", "never"]
T5 = ["always", "most of the time", "about half the time", "some of the time", "never"]
IMP = ["not important at all", "a little important", "moderately important", "very important", "extremely important"]
Q = {
 "V241230": ("How often can you trust the court system to do what is right?", T5),
 "V241231": ("Would you say the government is pretty much run by a few big interests looking out for themselves or that it is run for the benefit of all the people?", ["run by a few big interests", "for the benefit of all the people"]),
 "V241232": ("Do you think that people in government waste a lot of the money we pay in taxes, waste some of it, or don't waste very much of it?", ["waste a lot", "waste some", "don't waste very much"]),
 "V241233": ("How many of the people running the government are corrupt?", ["all", "most", "about half", "a few", "none"]),
 "V241235": ("How much do you feel that having elections makes the government pay attention to what the people think?", ["a good deal", "some", "not much"]),
 "V241291": ("Now thinking about the economy in the country as a whole, would you say that over the past year the nation's economy has gotten better, stayed about the same, or gotten worse?", ["gotten better", "stayed about the same", "gotten worse"]),
 "V241314": ("In the November 2024 general election, how accurately do you think the votes will be counted?", ["not at all accurately", "a little accurately", "moderately accurately", "very accurately", "completely accurately"]),
 "V241315": ("How much do you trust the officials who oversee elections where you live?", ["not at all", "a little", "a moderate amount", "a lot", "a great deal"]),
 "V241335": ("In general, how much trust and confidence do you have in the news media when it comes to reporting the news fully, accurately, and fairly?", ["none", "a little", "a moderate amount", "a lot", "a great deal"]),
 "V241345": ("Do you think the Manhattan jury that found Donald Trump guilty of felonies made the right decision or the wrong decision?", ["right decision", "wrong decision"]),
 "V241303": ("How important is the issue of abortion to you personally?", ["not at all important", "not too important", "somewhat important", "very important", "extremely important"]),
 "V241324": ("How important is it to the United States maintaining a strong democracy that news organizations are free to criticize political leaders?", IMP)}
ITEMS = list(Q); FAMILIES = [("qwen3.5-397b", "qwen3.8-27b"), ("glm-5.2", "glm-5.3-flash"), ("qwen-SEA-LION-v5-397b-a17b-plus", "nemotron-SEA-LION-v4.8-120b-a12b"), ("gemma-4-31b-it", "gemma-4-26b-a4b-it")]
def test_inputs(): return a.test_inputs()
def committed():
    import ipip5_access as ac
    return ac.predictions_committed(MAN)
def _targets(ids):
    with zipfile.ZipFile(a.ZIP) as z, z.open("anes_timeseries_2024_csv_20260519.csv") as f: d = pd.read_csv(f, usecols=["V240001"] + ITEMS, low_memory=False)
    d = d.set_index("V240001").loc[ids].reset_index()
    for v in ITEMS: d[v] = d[v].where(d[v].between(1, len(Q[v][1])))   # code 99 (abortion: haven't thought) and negative codes -> missing
    return d
def cohort_targets():
    if not committed(): raise PermissionError("cohort answers to the v3.60 items stay closed until the manifest is committed")
    return _targets(a.cohort().V240001.values)
def test_targets():
    if not committed(): raise PermissionError("ANES 2024 answers to the v3.60 items stay closed until the manifest is committed")
    return _targets(test_inputs().V240001.values)
def prompt(r):
    qs = [f"{k + 1}. {Q[v][0]} Options: " + "; ".join(f"{i + 1} = {o}" for i, o in enumerate(Q[v][1])) for k, v in enumerate(ITEMS)]
    return ("Below is a description of one adult who took part in the 2024 American National Election Studies, a national survey of the United States.\n\n"
            f"{a.persona_text(r)}\n\nFor each numbered question, estimate the probability that this person chose each option. "
            'Return only JSON of the form {"answers": [{"item": 1, "probabilities": [p1, p2, ...]}, ...]} with one entry per question, '
            "the probabilities in the order of the options, each list summing to 1.\n\n" + "\n".join(qs))
def parse(text):
    try:
        A = json.loads(text[text.index("{"):text.rindex("}") + 1])["answers"]; P = []
        for k, v in enumerate(ITEMS):
            e = [x for x in A if int(x["item"]) == k + 1][0]; p = np.clip(np.asarray(e["probabilities"], float), 0, None)
            if len(p) != len(Q[v][1]) or p.sum() <= 0: return None
            P.append((p / p.sum()).tolist())
        return P
    except Exception: return None
def check():
    t = test_inputs(); print("test", len(t), "cohort", len(a.cohort())); print(prompt(t.iloc[0])[-2200:])
    for fn in (test_targets, cohort_targets):
        try: fn(); print("SEAL BROKEN")
        except PermissionError: print("seal ok")
def collect(shard, shards):
    import adaption
    t = test_inputs(); W.mkdir(parents=True, exist_ok=True); cl = adaption.Adaption(max_retries=0, timeout=300)
    done = {json.loads(l)["key"] for p in W.glob("cache-*.jsonl") for l in p.open()}
    J = [(f"{m}|{int(r.V240001)}", m, prompt(r)) for _, r in t.iterrows() for m in MODELS]
    J = [j for j in J if int(hashlib.sha256(j[0].encode()).hexdigest(), 16) % shards == shard and j[0] not in done]; lock, last = threading.Lock(), [0.0]; out = W / f"cache-{shard}.jsonl"
    print(len(J), "jobs", flush=True)
    def one(j):
        key, m, p = j; rec = {"key": key, "probs": None}; err = ""
        for seed in (0, 1, 2):
            q = None
            for k in range(30):
                with lock: w = max(0, last[0] + 1.0 - time.time()); last[0] = time.time() + w
                time.sleep(w)
                try: q = cl.chat.completions.create(model=m, messages=[{"role": "user", "content": p}], temperature=0, seed=seed, max_tokens=2200, response_format={"type": "json_object"}, reasoning_effort="none", store=False); break
                except Exception as ex: err = repr(ex)[:140]; time.sleep(min(60, 3 * 2 ** min(k, 5)))
            if q is None: print(key, err, flush=True); return
            r_ = parse(q.choices[0].message.content or "")
            if r_ is not None: rec["probs"] = r_; break
        with lock, out.open("a") as f: f.write(json.dumps(rec) + "\n")
    with ThreadPoolExecutor(16) as ex: list(ex.map(one, J))
    print("finished", flush=True)
def manifest():
    t = test_inputs(); C = {json.loads(l)["key"]: json.loads(l) for p in W.glob("cache-*.jsonl") for l in p.open()}; F = {}; gate = {}
    uni = [np.full(len(Q[v][1]), 1 / len(Q[v][1])) for v in ITEMS]
    for m in MODELS:
        miss = bad = 0; P = [[] for _ in ITEMS]
        for _, r in t.iterrows():
            q = C.get(f"{m}|{int(r.V240001)}"); miss += q is None; bad += bool(q) and q["probs"] is None
            for j in range(len(ITEMS)): P[j].append(np.asarray(q["probs"][j]) if q and q["probs"] else uni[j])
        for j in range(len(ITEMS)): F[f"{m}|{j}"] = np.array(P[j])
        gate[m] = {"missing": int(miss), "invalid": int(bad), "passed": miss == 0 and bad <= .05 * len(t)}
    print(json.dumps(gate))
    if any(x["missing"] for x in gate.values()): sys.exit("incomplete")
    np.savez_compressed(W / "forecasts.npz", **{k: np.asarray(v, np.float32) for k, v in F.items()}, ids=t.V240001.to_numpy())
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    o = {"block": "ANES 2024, 12 unread items (sealed), shared readings and monoculture", "plan": "input/ideas/text-vs-cohort-plan-v3.60.md", "targets_seen": False, "gate": gate,
         "forecasts_sha256": sha(W / "forecasts.npz"), "code_sha256": {f: sha(a.HERE / f) for f in ("anes_v360.py", "anes_v341.py", "ipip5_access.py")}, "written": time.strftime("%Y-%m-%d %H:%M:%S")}
    with MAN.open("x") as f: f.write(json.dumps(o, indent=1) + "\n")

# ---------------- analysis (frozen with the plan) ----------------
def run():
    m = json.loads(MAN.read_text()); z = np.load(W / "forecasts.npz"); assert hashlib.sha256((W / "forecasts.npz").read_bytes()).hexdigest() == m["forecasts_sha256"]; assert not OUT.exists(), "single run"
    t = test_inputs(); yt = test_targets(); assert (yt.V240001.to_numpy() == z["ids"]).all(); c = a.cohort(); ct = cohort_targets(); Xc, Xt = a.onehot(c), a.onehot(t)
    J = len(ITEMS); K = [len(Q[v][1]) for v in ITEMS]; n = len(t); tested = [mm for mm in MODELS if m["gate"][mm]["passed"]]; T = len(tested)
    y = [yt[v].to_numpy() for v in ITEMS]; ok = [~np.isnan(v) for v in y]; OH = [np.eye(K[j])[np.nan_to_num(y[j], nan=1).astype(int) - 1] for j in range(J)]
    pid, ide = t.V241227x.to_numpy(), t.V241177.to_numpy(); cell = np.where(pid <= 3, 0, np.where(pid >= 5, 2, 1)) * 3 + np.where(ide <= 3, 0, np.where((ide >= 5) & (ide <= 7), 2, 1))
    P = {mm: [z[f"{mm}|{j}"].astype(float) for j in range(J)] for mm in tested}; COH = []
    for j, v in enumerate(ITEMS):
        yy = ct[v].to_numpy(); w = ~np.isnan(yy); COH.append(np.asarray(a.coh_fit(Xc[w], yy[w].astype(int), Xt, K[j])[0], float))
    allok = np.all(ok, axis=0)
    def dev(Fs): return np.hstack([Fs[j][allok] - Fs[j][allok].mean(0) for j in range(J)])
    Yd = dev(OH); Xd = {mm: dev(P[mm]) for mm in tested}; Cd = dev(COH)
    cor = lambda u, v: float(np.corrcoef(u.ravel(), v.ravel())[0, 1])
    pairs = [(x, y_) for i, x in enumerate(tested) for y_ in tested[i + 1:]]
    mm_ag = float(np.median([cor(Xd[x], Xd[y_]) for x, y_ in pairs])); mc_ag = float(np.median([cor(Xd[x], Cd) for x in tested])); ma_ag = float(np.median([cor(Xd[x], Yd) for x in tested]))
    def proc_cv(X, Y_, S=50):
        rng = np.random.default_rng(6060); N = len(X); r = []
        for _ in range(S):
            p = rng.permutation(N); a_, b_ = p[: N // 2], p[N // 2:]; U, _, Vt = np.linalg.svd(X[a_].T @ Y_[a_]); r.append(cor(X[b_] @ (U @ Vt), Y_[b_]))
        return float(np.mean(r))
    gain = {x: proc_cv(Xd[x], Yd) - cor(Xd[x], Yd) for x in tested}
    def pp(Fs):
        L = np.zeros(n); cnt = np.zeros(n)
        for j in range(J): L[ok[j]] += ((Fs[j][ok[j]] - OH[j][ok[j]]) ** 2).sum(1); cnt[ok[j]] += 1
        return L / np.maximum(cnt, 1)
    Lm = {x: pp(P[x]) for x in tested}; Lc = pp(COH); has = np.ones(n, bool)
    mono_mm = float(np.median([np.corrcoef(Lm[x], Lm[y_])[0, 1] for x, y_ in pairs])); mono_mc = float(np.median([np.corrcoef(Lm[x], Lc)[0, 1] for x in tested]))
    def bI(Fs, items, people):
        fy = ff = 0.0
        for j in items:
            w = people[ok[j][people]]; F = Fs[j][w]; Yo = OH[j][w]; cc = cell[w]; cF, cY = np.zeros_like(F), np.zeros_like(Yo)
            for q in np.unique(cc): u = cc == q; cF[u] = F[u].mean(0); cY[u] = Yo[u].mean(0)
            f, yy_ = F - cF, Yo - cY; fy += (f * yy_).sum() / len(w); ff += (f * f).sum() / len(w)
        return fy / ff
    rng = np.random.default_rng(6060); BOOT = [(rng.integers(J, size=J), rng.integers(n, size=n)) for _ in range(1000)]; allp = np.arange(n)
    bres = {}
    for x in tested:
        bs = [bI(P[x], it, pe) for it, pe in BOOT]; bres[x] = {"bI": float(bI(P[x], range(J), allp)), "bI_ci": np.quantile(bs, [.025, .975]).tolist()}
    bres["COH"] = {"bI": float(bI(COH, range(J), allp))}
    H = {"H101": {"model_model": mm_ag, "model_COH": mc_ag, "confirmed": mm_ag > mc_ag},
         "H102": {"model_model": mm_ag, "model_answers": ma_ag, "confirmed": mm_ag - ma_ag >= 0.3},
         "H103": {"mono_model_model": mono_mm, "mono_model_COH": mono_mc, "confirmed": mono_mm > mono_mc},
         "H104": {"count_gain_below_0.10": sum(g_ < 0.10 for g_ in gain.values()), "of": T, "confirmed": sum(g_ < 0.10 for g_ in gain.values()) >= T - 2},
         "H105": {"count_bI_upper_below_1": sum(bres[x]["bI_ci"][1] < 1 for x in tested), "of": T, "confirmed": sum(bres[x]["bI_ci"][1] < 1 for x in tested) >= T - 2},
         "H106": {"count_bI_upper_below_0.5": sum(bres[x]["bI_ci"][1] < 0.5 for x in tested), "of": T, "confirmed": sum(bres[x]["bI_ci"][1] < 0.5 for x in tested) >= 1}}
    o = {"plan": "v3.60", "status": "pre-registered, single run", "n_all_items": int(allok.sum()), "tested": tested, "procrustes_gain": gain, "bI": bres,
         "agreement": {"model_model_median": mm_ag, "model_COH_median": mc_ag, "model_answers_median": ma_ag, "COH_answers": cor(Cd, Yd)}, "hypotheses": H}
    json.dump(o, open(OUT, "x"), indent=1, default=float)
    print(json.dumps(o["agreement"])); [print(k_, v) for k_, v in bres.items()]; [print(k_, v) for k_, v in H.items()]
if __name__ == "__main__":
    {"check": check, "collect": lambda: collect(int(sys.argv[2]), int(sys.argv[3])), "manifest": manifest, "run": run}[sys.argv[1]]()
