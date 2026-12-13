"""v3.53: sealed, pre-registered test of two corrections on 12 ANES 2024 items never read in this project: (a) shrinking a model's person-level
deviations halfway toward its own mean forecast in the person's party x ideology cell (lambda = 1/2, fixed in advance), and (b) resetting the
model's level to that of N surveyed people (as in v3.52). Same 800 sealed test people and 969 cohort people as v3.41.
check | collect SHARD SHARDS | manifest | run   (plan: input/ideas/text-vs-cohort-plan-v3.53.md)"""
import hashlib, json, sys, threading, time, zipfile
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd
import anes_v341 as a
W = a.ROOT / "work/anes/v353"; MAN = a.HERE / "anes2024-v353-manifest.json"; OUT = a.HERE / "anes-v353-results.json"; MODELS = a.NINE
S7 = lambda lo, hi: ["point 1: " + lo, "point 2", "point 3", "point 4", "point 5", "point 6", "point 7: " + hi]
SP = ["increased a lot", "increased a little", "kept the same", "decreased a little", "decreased a lot"]
FB = "Should federal spending on {} be increased, decreased, or kept the same?"
Q = {
 "V241239": ("Some people think the government should provide fewer services even in areas such as health and education in order to reduce spending. Other people feel it is important for the government to provide many more services even if it means an increase in spending. Where would you place yourself on this scale?", S7("government should provide many fewer services", "government should provide many more services")),
 "V241242": ("Some people believe that we should spend much less money for defense. Others feel that defense spending should be greatly increased. Where would you place yourself on this scale?", S7("greatly decrease defense spending", "greatly increase defense spending")),
 "V241245": ("There is much concern about the rapid rise in medical and hospital costs. Some people feel there should be a government insurance plan which would cover all medical and hospital expenses for everyone. Others feel that all medical expenses should be paid by individuals through private insurance plans. Where would you place yourself on this scale?", S7("government insurance plan", "private insurance plan")),
 "V241252": ("Some people feel the government in Washington should see to it that every person has a job and a good standard of living. Others think the government should just let each person get ahead on their own. Where would you place yourself on this scale?", S7("government should see to jobs and standard of living", "government should let each person get ahead on own")),
 "V241255": ("Some people feel that the government in Washington should make every effort to improve the social and economic position of Black people. Others feel that the government should not make any special effort to help Black people because they should help themselves. Where would you place yourself on this scale?", S7("government should help Black people", "Black people should help themselves")),
 "V241258": ("Some people think we need much tougher government regulations on business in order to protect the environment. Others think that current regulations to protect the environment are already too much of a burden on business. Where would you place yourself on this scale?", S7("tougher regulations on business needed to protect the environment", "regulations to protect the environment are already too much of a burden on business")),
 "V241263x": (FB.format("Social Security"), SP), "V241266x": (FB.format("public schools"), SP), "V241269x": (FB.format("tightening border security to prevent illegal immigration"), SP),
 "V241272x": (FB.format("dealing with crime"), SP), "V241275x": (FB.format("welfare programs"), SP), "V241281x": (FB.format("aid to the poor"), SP)}
ITEMS = list(Q)
def test_inputs(): return a.test_inputs()
def committed():
    import ipip5_access as ac
    return ac.predictions_committed(MAN)
def _targets(ids):
    with zipfile.ZipFile(a.ZIP) as z, z.open("anes_timeseries_2024_csv_20260519.csv") as f: d = pd.read_csv(f, usecols=["V240001"] + ITEMS, low_memory=False)
    d = d.set_index("V240001").loc[ids].reset_index()
    for v in ITEMS: d[v] = d[v].where(d[v].between(1, len(Q[v][1])))
    return d
def cohort_targets(): return _targets(a.cohort().V240001.values)
def test_targets():
    if not committed(): raise PermissionError("ANES 2024 answers to the v3.53 items stay closed until the manifest is committed")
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
    t = test_inputs(); print("test", len(t), "cohort", len(a.cohort())); print(prompt(t.iloc[0])[-1500:])
    try: test_targets(); print("SEAL BROKEN")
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
                try: q = cl.chat.completions.create(model=m, messages=[{"role": "user", "content": p}], temperature=0, seed=seed, max_tokens=1800, response_format={"type": "json_object"}, reasoning_effort="none", store=False); break
                except Exception as ex: err = repr(ex)[:140]; time.sleep(min(60, 3 * 2 ** min(k, 5)))
            if q is None: print(key, err, flush=True); return
            r_ = parse(q.choices[0].message.content or "")
            if r_ is not None: rec["probs"] = r_; break
        with lock, out.open("a") as f: f.write(json.dumps(rec) + "\n")
    with ThreadPoolExecutor(16) as ex: list(ex.map(one, J))
    print("finished", flush=True)
def manifest():
    t = test_inputs(); C = {json.loads(l)["key"]: json.loads(l) for p in W.glob("cache-*.jsonl") for l in p.open()}; F = {}; gate = {}
    ct = cohort_targets()
    for j, v in enumerate(ITEMS):
        y = ct[v].dropna().astype(int).to_numpy(); F[f"P1|{j}"] = np.tile(np.bincount(y, minlength=len(Q[v][1]) + 1)[1:] / len(y), (len(t), 1))
    for m in MODELS:
        miss = bad = 0; P = [[] for _ in ITEMS]
        for _, r in t.iterrows():
            q = C.get(f"{m}|{int(r.V240001)}"); miss += q is None; bad += bool(q) and q["probs"] is None
            for j in range(len(ITEMS)): P[j].append(np.asarray(q["probs"][j]) if q and q["probs"] else F[f"P1|{j}"][0])
        for j in range(len(ITEMS)): F[f"{m}|{j}"] = np.array(P[j])
        gate[m] = {"missing": int(miss), "invalid": int(bad), "passed": miss == 0 and bad <= .05 * len(t)}
    for j in range(len(ITEMS)): F[f"ensemble9|{j}"] = np.mean([F[f"{m}|{j}"] for m in MODELS], 0)
    print(json.dumps(gate))
    if any(x["missing"] for x in gate.values()): sys.exit("incomplete")
    np.savez_compressed(W / "forecasts.npz", **{k: np.asarray(v, np.float32) for k, v in F.items()}, ids=t.V240001.to_numpy())
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    o = {"block": "ANES 2024, 12 unread items (sealed), shrinkage and level correction", "plan": "input/ideas/text-vs-cohort-plan-v3.53.md", "targets_seen": False, "gate": gate,
         "forecasts_sha256": sha(W / "forecasts.npz"), "code_sha256": {f: sha(a.HERE / f) for f in ("anes_v353.py", "anes_v341.py", "ipip5_access.py")}, "written": time.strftime("%Y-%m-%d %H:%M:%S")}
    with MAN.open("x") as f: f.write(json.dumps(o, indent=1) + "\n")
def run():
    m = json.loads(MAN.read_text()); z = np.load(W / "forecasts.npz"); assert hashlib.sha256((W / "forecasts.npz").read_bytes()).hexdigest() == m["forecasts_sha256"]; assert not OUT.exists(), "single run"
    t = test_inputs(); yt = test_targets(); assert (yt.V240001.to_numpy() == z["ids"]).all(); c = a.cohort(); ct = cohort_targets(); Xc, Xt = a.onehot(c), a.onehot(t)
    J = range(len(ITEMS)); K = [len(Q[v][1]) for v in ITEMS]; ok = [yt[v].notna().to_numpy() for v in ITEMS]
    OH = [np.eye(K[j])[np.nan_to_num(yt[v].to_numpy(), nan=1).astype(int) - 1] for j, v in enumerate(ITEMS)]; n = len(t)
    pid = t.V241227x.to_numpy(); ide = t.V241177.to_numpy(); cell = np.where(pid <= 3, 0, np.where(pid >= 5, 2, 1)) * 3 + np.where(ide <= 3, 0, np.where((ide >= 5) & (ide <= 7), 2, 1))
    ycol = [ct[v].to_numpy() for v in ITEMS]
    def cm(A):
        o = np.zeros_like(A)
        for k in np.unique(cell): w = cell == k; o[w] = A[w].mean(0)
        return o
    def pp(P):
        L = np.zeros(n); cnt = np.zeros(n)
        for j in J: L[ok[j]] += np.square(P[j][ok[j]] - OH[j][ok[j]]).sum(1); cnt[ok[j]] += 1
        return L / np.maximum(cnt, 1), cnt > 0
    def boot(d):
        rb = np.random.default_rng(42).integers(len(d), size=(10000, len(d))); return [float(d.mean()), *np.quantile(d[rb].mean(1), [.025, .975]).tolist()]
    MP = {mm: [z[f"{mm}|{j}"].astype(float) for j in J] for mm in (*MODELS, "ensemble9")}
    shr = lambda P: [cm(P[j]) + 0.5 * (P[j] - cm(P[j])) for j in J]
    def marg(ix, j):
        y = ycol[j][ix]; y = y[y == y].astype(int); return np.bincount(y, minlength=K[j] + 1)[1:] / max(len(y), 1)
    def lvl(P, lev):
        out = []
        for j in J:
            q = np.clip(P[j] + (lev[j] - P[j].mean(0)), 1e-6, None); out.append(q / q.sum(1, keepdims=True))
        return out
    o = {"plan": "v3.53", "status": "pre-registered, single run", "n_test": n, "models": {}}
    _, has = pp(MP[MODELS[0]])
    for mm, P in MP.items():
        L0, _ = pp(P); Ls, _ = pp(shr(P)); Lc, _ = pp([cm(P[j]) for j in J])
        o["models"][mm] = {"brier": float(L0[has].mean()), "shrunk_minus_orig": boot((Ls - L0)[has]), "shrunk_minus_cellmean": boot((Ls - Lc)[has])}
    # level correction at N = 100, 40 subsamples, against the registered persona logit and the best of a rival family on the same people
    from sklearn.linear_model import LogisticRegression
    pc = c.V241227x.to_numpy(); ic = c.V241177.to_numpy(); cc = np.where(pc <= 3, 0, np.where(pc >= 5, 2, 1)) * 3 + np.where(ic <= 3, 0, np.where((ic >= 5) & (ic <= 7), 2, 1))
    E9c, E9t = np.eye(9)[cc], np.eye(9)[cell]; rng = np.random.default_rng(5353); reg = np.zeros(n); best = np.zeros(n); hyb = {mm: np.zeros(n) for mm in MP}
    for s in range(40):
        ix = rng.choice(len(c), 100, replace=False); lev = [marg(ix, j) for j in J]; P1, P2, P3 = [], [], []
        for j in J:
            sub = ix[ycol[j][ix] == ycol[j][ix]]; y = ycol[j][sub].astype(int); m_ = np.tile(lev[j], (n, 1)); P3.append(m_)
            if len(np.unique(y)) < 2: P1.append(m_); P2.append(m_); continue
            try: P1.append(a.coh_fit(Xc[sub], y, Xt, K[j], Cs=(0.03, 0.1, 0.3, 1.0))[0])
            except ValueError: P1.append(m_)
            lr = LogisticRegression(C=0.3, max_iter=2000).fit(E9c[sub], y); q = np.full((n, K[j]), 1e-9); q[:, lr.classes_ - 1] = lr.predict_proba(E9t); P2.append(q / q.sum(1, keepdims=True))
        l1, l2, l3 = pp(P1)[0], pp(P2)[0], pp(P3)[0]; reg += l1 / 40; best += np.where(np.array([l1[has].mean(), l2[has].mean(), l3[has].mean()]).argmin() == 0, l1, np.where(np.array([l1[has].mean(), l2[has].mean(), l3[has].mean()]).argmin() == 1, l2, l3)) / 40
        for mm, P in MP.items(): hyb[mm] += pp(lvl(P, lev))[0] / 40
    for mm in MP: o["models"][mm]["level100_minus_logit100"] = boot((hyb[mm] - reg)[has]); o["models"][mm]["level100_minus_bestrival100"] = boot((hyb[mm] - best)[has])
    nine = MODELS; R = o["models"]
    o["H67"] = {"count": int(sum(R[x]["shrunk_minus_orig"][2] < 0 for x in nine))}; o["H67"]["verdict"] = "confirmed" if o["H67"]["count"] >= 7 else "refuted"
    o["H68"] = {"count": int(sum(R[x]["shrunk_minus_cellmean"][2] < 0 for x in nine))}; o["H68"]["verdict"] = "confirmed" if o["H68"]["count"] >= 7 else "refuted"
    o["H69"] = {"count": int(sum(R[x]["level100_minus_logit100"][2] < 0 for x in nine))}; o["H69"]["verdict"] = "confirmed" if o["H69"]["count"] >= 7 else "refuted"
    o["H70"] = {"ensemble": R["ensemble9"]["level100_minus_bestrival100"], "verdict": "confirmed" if R["ensemble9"]["level100_minus_bestrival100"][2] < 0 else "refuted"}
    OUT.write_text(json.dumps(o, indent=1, default=float) + "\n"); print(json.dumps({k: o[k] for k in ("H67", "H68", "H69", "H70")}, indent=1))
    for mm, r in R.items(): print(f"{mm:34s}", {k: ([round(x, 4) for x in v] if isinstance(v, list) else round(v, 4)) for k, v in r.items()})
if __name__ == "__main__":
    c_ = sys.argv[1]
    if c_ == "collect": collect(int(sys.argv[2]), int(sys.argv[3]))
    else: {"check": check, "manifest": manifest, "run": run}[c_]()
