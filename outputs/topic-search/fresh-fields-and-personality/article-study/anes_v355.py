"""v3.55: sealed, pre-registered test of the conservative-noisy reader model (main paper Section 3.11, Appendix E.0) on 12 ANES 2024 items never
read in this project. Same 800 sealed test people and 969 cohort people as v3.41; nine models; one call per person and model.
check | collect SHARD SHARDS | manifest | run   (plan: input/ideas/text-vs-cohort-plan-v3.55.md)"""
import hashlib, json, sys, threading, time, zipfile
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd
import anes_v341 as a
W = a.ROOT / "work/anes/v355"; MAN = a.HERE / "anes2024-v355-manifest.json"; OUT = a.HERE / "anes-v355-results.json"; MODELS = a.NINE
S7 = lambda lo, hi: ["point 1: " + lo, "point 2", "point 3", "point 4", "point 5", "point 6", "point 7: " + hi]
F7 = ["favor a great deal", "favor a moderate amount", "favor a little", "neither favor nor oppose", "oppose a little", "oppose a moderate amount", "oppose a great deal"]
SP = ["increased a lot", "increased a little", "kept the same", "decreased a little", "decreased a lot"]
TR = ["always", "most of the time", "about half the time", "some of the time", "never"]
Q = {
 "V241248": ("Where would you place yourself on a scale from 1 to 7 on abortion, where 1 means abortion should always be permitted without restrictions and 7 means abortion should never be permitted?", S7("abortion should always be permitted without restrictions", "abortion should never be permitted")),
 "V241229": ("How often can you trust the federal government in Washington to do what is right?", TR),
 "V241234": ("Generally speaking, how often can you trust other people?", TR),
 "V241278x": ("Should federal spending on building and repairing highways be increased, decreased, or kept the same?", SP),
 "V241284x": ("Should federal spending on protecting the environment be increased, decreased, or kept the same?", SP),
 "V241285": ("Do you approve, disapprove, or neither approve nor disapprove of how most colleges and universities are run these days?", ["approve", "disapprove", "neither approve nor disapprove"]),
 "V241290x": ("Do you favor, oppose, or neither favor nor oppose Diversity, Equity, and Inclusion (DEI) policies on college campuses that influence admission, hiring, and promotion?", F7),
 "V241366x": ("Do you think the federal government should be doing more about rising temperatures, should be doing less, or is it currently doing the right amount?", ["should be doing a great deal more", "should be doing a moderate amount more", "should be doing a little more", "currently doing the right amount", "should be doing a little less", "should be doing a moderate amount less", "should be doing a great deal less"]),
 "V241369x": ("Do you favor, oppose, or neither favor nor oppose requiring employers to offer paid leave to parents of new children?", ["favor a great deal", "favor moderately", "favor a little", "neither favor nor oppose", "oppose a little", "oppose moderately", "oppose a great deal"]),
 "V241372x": ("Do you favor, oppose, or neither favor nor oppose allowing transgender people to use public bathrooms that match the gender they identify with?", F7),
 "V241375x": ("Several states have considered laws that would ban transgender girls from participating in K-12 girls' sports. Do you favor, oppose, or neither favor nor oppose such a law?", F7),
 "V241378x": ("Do you favor or oppose laws to protect gays and lesbians against job discrimination?", ["favor strongly", "favor not strongly", "oppose not strongly", "oppose strongly"])}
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
    if not committed(): raise PermissionError("cohort answers to the v3.55 items stay closed until the manifest is committed")
    return _targets(a.cohort().V240001.values)
def test_targets():
    if not committed(): raise PermissionError("ANES 2024 answers to the v3.55 items stay closed until the manifest is committed")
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
    o = {"block": "ANES 2024, 12 unread items (sealed), reader-model test", "plan": "input/ideas/text-vs-cohort-plan-v3.55.md", "targets_seen": False, "gate": gate,
         "forecasts_sha256": sha(W / "forecasts.npz"), "code_sha256": {f: sha(a.HERE / f) for f in ("anes_v355.py", "anes_v341.py", "ipip5_access.py")}, "written": time.strftime("%Y-%m-%d %H:%M:%S")}
    with MAN.open("x") as f: f.write(json.dumps(o, indent=1) + "\n")

# ---------------- analysis (frozen with the plan) ----------------
def stats(Fs, Ys, R):
    """Fs, Ys, R: lists over items of (n_j x K_j) arrays on the answering people. Returns a, b, beta, B, C, level errors r (vector)."""
    rr, dd = [], []; W_ = V = Kc = VR = CFR = 0.0
    for F, Y, Rj in zip(Fs, Ys, R):
        muY, muF, muR = Y.mean(0), F.mean(0), Rj.mean(0); DY, DF, DR = Y - muY, F - muF, Rj - muR
        rr.extend(muF - muY); dd.extend(muY); W_ += (DY ** 2).sum(1).mean(); V += (DF ** 2).sum(1).mean(); Kc += (DF * DY).sum(1).mean(); VR += (DR ** 2).sum(1).mean(); CFR += (DF * DR).sum(1).mean()
    r, d = np.array(rr), np.array(dd); A = np.column_stack([np.ones_like(d), d]); coef = np.linalg.lstsq(A, r, rcond=None)[0]; J = len(Fs); b = Kc / V
    return {"a": float(1 + coef[1]), "b": float(b), "beta": float(CFR / VR), "B": float(V * (1 - b) ** 2 / J), "C": float(coef[1] ** 2 * ((d - d.mean()) ** 2).sum() / J), "r": r}
def slopes(Fs, Ys, cells, K):
    mx, my, gx, gy = [], [], [], []
    for F, Y, c, k in zip(Fs, Ys, cells, K):
        mx.extend(Y.mean(0) - 1 / k); my.extend(F.mean(0) - 1 / k); cs = [q for q in np.unique(c) if (c == q).sum() >= 15]
        oc = np.array([Y[c == q].mean(0) for q in cs]); pc = np.array([F[c == q].mean(0) for q in cs]); gx.extend((oc - oc.mean(0)).ravel()); gy.extend((pc - pc.mean(0)).ravel())
    s = lambda x, y: float(np.dot(x, y) / np.dot(x, x)); return s(np.array(mx), np.array(my)), s(np.array(gx), np.array(gy))
def run():
    m = json.loads(MAN.read_text()); z = np.load(W / "forecasts.npz"); assert hashlib.sha256((W / "forecasts.npz").read_bytes()).hexdigest() == m["forecasts_sha256"]; assert not OUT.exists(), "single run"
    t = test_inputs(); yt = test_targets(); assert (yt.V240001.to_numpy() == z["ids"]).all(); c = a.cohort(); ct = cohort_targets(); Xc, Xt = a.onehot(c), a.onehot(t)
    K = [len(Q[v][1]) for v in ITEMS]; ok = [yt[v].notna().to_numpy() for v in ITEMS]; n = len(t)
    pid = t.V241227x.to_numpy(); ide = t.V241177.to_numpy(); cell = np.where(pid <= 3, 0, np.where(pid >= 5, 2, 1)) * 3 + np.where(ide <= 3, 0, np.where((ide >= 5) & (ide <= 7), 2, 1))
    coh = []
    for j, v in enumerate(ITEMS):
        y = ct[v].to_numpy(); w = ~np.isnan(y); p, _ = a.coh_fit(Xc[w], y[w].astype(int), Xt, K[j]); coh.append(np.asarray(p, float))
    tested = [mm for mm in MODELS if m["gate"][mm]["passed"]]
    P = {mm: [z[f"{mm}|{j}"].astype(float) for j in range(len(ITEMS))] for mm in tested}; P["ensemble"] = [np.mean([P[mm][j] for mm in tested], 0) for j in range(len(ITEMS))]; P["COH"] = coh
    def view(ix):
        Ys = [np.eye(K[j])[yt[v].to_numpy()[ix][ok[j][ix]].astype(int) - 1] for j, v in enumerate(ITEMS)]
        sel = lambda L: [L[j][ix][ok[j][ix]] for j in range(len(ITEMS))]
        return Ys, sel, [cell[ix][ok[j][ix]] for j in range(len(ITEMS))]
    def all_stats(ix):
        Ys, sel, cl = view(ix); R = sel(P["COH"]); S = {}
        for mm in P: S[mm] = stats(sel(P[mm]), Ys, R); S[mm]["marg_slope"], S[mm]["group_slope"] = slopes(sel(P[mm]), Ys, cl, K)
        return S
    full = all_stats(np.arange(n)); rng = np.random.default_rng(5555); BS = [all_stats(rng.integers(n, size=n)) for _ in range(1000)]
    ci = lambda mm, k: np.quantile([s[mm][k] for s in BS], [.025, .975]).tolist()
    o = {"plan": "v3.55", "status": "pre-registered, single run", "n_test": n, "tested_models": tested, "models": {}}
    for mm in P: o["models"][mm] = {k: full[mm][k] for k in ("a", "b", "beta", "B", "C", "marg_slope", "group_slope")} | {"a_ci": ci(mm, "a"), "beta_ci": ci(mm, "beta")}
    T = len(tested); med = lambda k: float(np.median([full[mm][k] for mm in tested])); H = {}
    n74 = sum(ci(mm, "a")[1] < 1 for mm in tested); H["H74"] = {"count_a_upper_below_1": n74, "of": T, "confirmed": n74 >= T - 1}
    n75 = sum(ci(mm, "beta")[1] < 1 for mm in tested); H["H75"] = {"count_beta_upper_below_1": n75, "of": T, "confirmed": n75 >= T - 1}
    H["H76"] = {"ens_b": full["ensemble"]["b"], "median_b": med("b"), "ens_B": full["ensemble"]["B"], "median_B": med("B"), "confirmed": full["ensemble"]["b"] >= med("b") and full["ensemble"]["B"] <= 0.5 * med("B")}
    H["H77"] = {"ens_C": full["ensemble"]["C"], "median_C": med("C"), "ratio": full["ensemble"]["C"] / med("C"), "confirmed": full["ensemble"]["C"] >= 0.8 * med("C")}
    E = np.array([full[mm]["r"] for mm in tested]); iu = np.triu_indices(T, 1); rc = float(np.median(np.corrcoef(E)[iu])); H["H78"] = {"median_pairwise_r": rc, "confirmed": rc > 0.5}
    cm_, cg = full["COH"]["marg_slope"], full["COH"]["group_slope"]; n79 = sum(full[mm]["group_slope"] / cg > full[mm]["marg_slope"] / cm_ for mm in tested)
    H["H79"] = {"count_structure_ratio_gt_level_ratio": n79, "of": T, "COH_marg_slope": cm_, "COH_group_slope": cg, "confirmed": n79 >= T - 2}
    fam = [(big, small, full[big]["a"], full[small]["a"]) for big, small in FAMILIES if big in tested and small in tested]; n80 = sum(x > y for _, _, x, y in fam)
    H["H80"] = {"families": fam, "count_larger_less_compressed": n80, "of": len(fam), "confirmed": n80 >= len(fam) - 1 and len(fam) >= 3}
    o["hypotheses"] = H; json.dump(o, open(OUT, "x"), indent=1, default=float)
    for k, v in H.items(): print(k, v)
if __name__ == "__main__":
    {"check": check, "collect": lambda: collect(int(sys.argv[2]), int(sys.argv[3])), "manifest": manifest, "run": run}[sys.argv[1]]()
