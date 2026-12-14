"""v3.61: sealed test of a fixed partial-personalisation weight, difficulty-adjusted monoculture and a text JEPA rival on 12 ANES 2024 items
never read in this project. Same 800 test and 969 cohort people as v3.41; nine models; one call per person and model.
check | collect SHARD SHARDS | embed | manifest | run   (plan: input/ideas/text-vs-cohort-plan-v3.61.md)"""
import hashlib, json, sys, threading, time, zipfile
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd
import anes_v341 as a
W = a.ROOT / "work/anes/v361"; MAN = a.HERE / "anes2024-v361-manifest.json"; OUT = a.HERE / "anes-v361-results.json"; MODELS = a.NINE
S7 = lambda lo, hi: ["point 1: " + lo, "point 2", "point 3", "point 4", "point 5", "point 6", "point 7: " + hi]
F7 = ["favor a great deal", "favor a moderate amount", "favor a little", "neither favor nor oppose", "oppose a little", "oppose a moderate amount", "oppose a great deal"]
SP = ["increased a lot", "increased a little", "kept the same", "decreased a little", "decreased a lot"]
TR = ["always", "most of the time", "about half the time", "some of the time", "never"]
T5 = ["always", "most of the time", "about half the time", "some of the time", "never"]
IMP = ["not important at all", "a little important", "moderately important", "very important", "extremely important"]
F7b = ["favor a great deal", "favor moderately", "favor a little", "neither favor nor oppose", "oppose a little", "oppose moderately", "oppose a great deal"]
Q = {
 "V241322x": ("Do you favor, oppose, or neither favor nor oppose allowing convicted felons to vote once they complete their sentence?", F7b),
 "V241350x": ("Do you approve or disapprove of the Supreme Court decision that a former president is immune from criminal prosecution for official acts performed as president?", ["approve very strongly", "approve somewhat strongly", "approve not strongly", "disapprove not strongly", "disapprove somewhat strongly", "disapprove very strongly"]),
 "V241353x": ("Have the courts treated Donald Trump fairly or unfairly?", ["very strongly fairly", "somewhat strongly fairly", "not strongly fairly", "not strongly unfairly", "somewhat strongly unfairly", "very strongly unfairly"]),
 "V241389x": ("Some people have proposed that the U.S. Constitution should be changed so that the children of unauthorized immigrants do not automatically get citizenship if they are born in this country. Do you favor, oppose, or neither favor nor oppose this proposal?", F7b),
 "V241392x": ("What should happen to immigrants who were brought to the U.S. illegally as children and have lived here for at least 10 years and graduated high school here? Should they be sent back where they came from, or should they be allowed to live and work in the United States?", ["sent back, a great deal", "sent back, a moderate amount", "sent back, a little", "allowed to stay, a little", "allowed to stay, a moderate amount", "allowed to stay, a great deal"]),
 "V241395x": ("Do you favor, oppose, or neither favor nor oppose building a wall on the U.S. border with Mexico?", F7b),
 "V241400x": ("Do you favor, oppose, or neither favor nor oppose the United States giving weapons to help Ukraine fight Russia?", F7b),
 "V241403x": ("Do you favor, oppose, or neither favor nor oppose the United States giving military assistance to Israel?", F7b),
 "V241406x": ("Do you favor, oppose, or neither favor nor oppose the United States providing humanitarian assistance to Palestinians in the Gaza Strip?", F7b),
 "V241409x": ("In the Middle East conflict, do you side more with the Israelis, the Palestinians, both equally, or neither?", ["a lot with Israelis", "a moderate amount with Israelis", "a little with Israelis", "both equally", "a little with Palestinians", "a moderate amount with Palestinians", "a lot with Palestinians", "neither"]),
 "V241412x": ("Do you approve, disapprove, or neither approve nor disapprove of the protests on college campuses against the war in Gaza?", ["approve a lot", "approve a moderate amount", "approve a little", "neither approve nor disapprove", "disapprove a little", "disapprove a moderate amount", "disapprove a lot"]),
 "V241338x": ("Would you prefer a government official who compromises to get things done, or who sticks to their principles no matter what?", ["compromises, very strongly", "compromises, moderately strongly", "compromises, slightly", "sticks to principles, slightly", "sticks to principles, moderately strongly", "sticks to principles, very strongly"])}
ITEMS = list(Q); FAMILIES = [("qwen3.5-397b", "qwen3.8-27b"), ("glm-5.2", "glm-5.3-flash"), ("qwen-SEA-LION-v5-397b-a17b-plus", "nemotron-SEA-LION-v4.8-120b-a12b"), ("gemma-4-31b-it", "gemma-4-26b-a4b-it")]
def test_inputs(): return a.test_inputs()
def committed():
    import ipip5_access as ac
    return ac.predictions_committed(MAN)
def _targets(ids):
    with zipfile.ZipFile(a.ZIP) as z, z.open("anes_timeseries_2024_csv_20260519.csv") as f: d = pd.read_csv(f, usecols=["V240001"] + ITEMS, low_memory=False)
    d = d.set_index("V240001").loc[ids].reset_index()
    for v in ITEMS: d[v] = d[v].where(d[v].between(1, len(Q[v][1])))   # negative codes (DK, refused, inapplicable) -> missing
    return d
def cohort_targets():
    if not committed(): raise PermissionError("cohort answers to the v3.61 items stay closed until the manifest is committed")
    return _targets(a.cohort().V240001.values)
def test_targets():
    if not committed(): raise PermissionError("ANES 2024 answers to the v3.61 items stay closed until the manifest is committed")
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
def embed():
    import jepa_text as jt
    t, c = test_inputs(), a.cohort(); W.mkdir(parents=True, exist_ok=True)
    ctx = ["Description of one adult in the 2024 American National Election Studies:\n" + a.persona_text(r) for _, r in pd.concat([c, t]).iterrows()]
    opt = [f"{Q[v][0]} Answer: {o}" for v in ITEMS for o in Q[v][1]]
    for enc in jt.ENCODERS:
        E = jt.embed(ctx, enc); O = jt.embed(opt, enc); np.savez_compressed(W / f"jepa-{enc}.npz", cohort=E[: len(c)], test=E[len(c):], options=O); print(enc, E.shape, O.shape, flush=True)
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
    o = {"block": "ANES 2024, 12 unread items (sealed), partial personalisation, adjusted monoculture, text JEPA", "plan": "input/ideas/text-vs-cohort-plan-v3.61.md", "targets_seen": False, "gate": gate,
         "forecasts_sha256": sha(W / "forecasts.npz"), "jepa_sha256": {e: sha(W / f"jepa-{e}.npz") for e in ("bge", "qwen2b")}, "code_sha256": {f: sha(a.HERE / f) for f in ("anes_v361.py", "anes_v341.py", "ipip5_access.py", "jepa_text.py")}, "written": time.strftime("%Y-%m-%d %H:%M:%S")}
    with MAN.open("x") as f: f.write(json.dumps(o, indent=1) + "\n")

# ---------------- analysis (frozen with the plan) ----------------
T_FIXED = 0.6   # chosen before this block from the opened model-blocks (window 2 b_I - 1 < t < 2 b_I held for 91 of 99 at t = 0.6)
def run():
    import jepa_text as jt
    m = json.loads(MAN.read_text()); z = np.load(W / "forecasts.npz"); sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    assert sha(W / "forecasts.npz") == m["forecasts_sha256"] and all(sha(W / f"jepa-{e}.npz") == h for e, h in m["jepa_sha256"].items()); assert not OUT.exists(), "single run"
    t = test_inputs(); yt = test_targets(); assert (yt.V240001.to_numpy() == z["ids"]).all(); c = a.cohort(); ct = cohort_targets(); Xc, Xt = a.onehot(c), a.onehot(t)
    J = len(ITEMS); K = [len(Q[v][1]) for v in ITEMS]; n = len(t); tested = [mm for mm in MODELS if m["gate"][mm]["passed"]]; T = len(tested)
    y = [yt[v].to_numpy() for v in ITEMS]; ok = [~np.isnan(v) for v in y]; OH = [np.eye(K[j])[np.nan_to_num(y[j], nan=1).astype(int) - 1] for j in range(J)]
    pid, ide = t.V241227x.to_numpy(), t.V241177.to_numpy(); cell = np.where(pid <= 3, 0, np.where(pid >= 5, 2, 1)) * 3 + np.where(ide <= 3, 0, np.where((ide >= 5) & (ide <= 7), 2, 1))
    P = {mm: [z[f"{mm}|{j}"].astype(float) for j in range(J)] for mm in tested}; COH, MARG = [], []; JE = {e: [] for e in jt.ENCODERS}; jinfo = {e: [] for e in jt.ENCODERS}
    EMB = {e: np.load(W / f"jepa-{e}.npz") for e in jt.ENCODERS}; off = np.cumsum([0] + K)
    for j, v in enumerate(ITEMS):
        yy = ct[v].to_numpy(); w = ~np.isnan(yy); yc = yy[w].astype(int)
        COH.append(np.asarray(a.coh_fit(Xc[w], yc, Xt, K[j])[0], float)); MARG.append(np.tile(np.bincount(yc - 1, minlength=K[j]) / len(yc), (n, 1)))
        for e in jt.ENCODERS:
            pr, info = jt.fit_predict(EMB[e]["cohort"][w], yc, EMB[e]["options"][off[j]:off[j + 1]], EMB[e]["test"]); JE[e].append(pr); jinfo[e].append(info)
    def groupmean(F):
        B = np.zeros_like(F)
        for q in np.unique(cell): u = cell == q; B[u] = F[u].mean(0)
        return B
    FT = {x: [groupmean(F) + T_FIXED * (F - groupmean(F)) for F in P[x]] for x in tested}; FB = {x: [groupmean(F) for F in P[x]] for x in tested}
    def loss_mat(Fs):  # J x n Brier, nan where unanswered
        L = np.full((J, n), np.nan)
        for j in range(J): L[j, ok[j]] = ((Fs[j][ok[j]] - OH[j][ok[j]]) ** 2).sum(1)
        return L
    rng = np.random.default_rng(6161); BOOT = [(rng.integers(J, size=J), rng.integers(n, size=n)) for _ in range(1000)]
    def mean_boot(D):
        pt = float(np.nanmean(D)); bs = [np.nanmean(D[np.ix_(it, pe)]) for it, pe in BOOT]; return pt, np.quantile(bs, [.025, .975]).tolist()
    pers = {}
    for x in tested:
        LF, LT, LB = loss_mat(P[x]), loss_mat(FT[x]), loss_mat(FB[x])
        dF, ciF = mean_boot(LT - LF); dB, ciB = mean_boot(LT - LB)
        pers[x] = {"brier_F": float(np.nanmean(LF)), "brier_Ft": float(np.nanmean(LT)), "brier_B": float(np.nanmean(LB)), "Ft_minus_F": dF, "Ft_minus_F_ci": ciF, "Ft_minus_B": dB, "Ft_minus_B_ci": ciB}
    def pp(Fs): return np.nanmean(loss_mat(Fs), 0)
    Lm = {x: pp(P[x]) for x in tested}; Lc, L0 = pp(COH), pp(MARG); Lj = {e: pp(JE[e]) for e in jt.ENCODERS}
    has = np.isfinite(L0); cor = lambda u, v: float(np.corrcoef(u[has], v[has])[0, 1]); med = lambda q: float(np.median(q))
    def pc(u, v):
        w_ = L0[has]; ru = u[has] - np.polyval(np.polyfit(w_, u[has], 1), w_); rv = v[has] - np.polyval(np.polyfit(w_, v[has], 1), w_); return float(np.corrcoef(ru, rv)[0, 1])
    pairs = [(x, y_) for i, x in enumerate(tested) for y_ in tested[i + 1:]]
    mono = {"partial_model_model": med([pc(Lm[x], Lm[y_]) for x, y_ in pairs]), "partial_model_COH": med([pc(Lm[x], Lc) for x in tested]),
            "excess_model_model": med([cor(Lm[x] - L0, Lm[y_] - L0) for x, y_ in pairs]), "excess_model_COH": med([cor(Lm[x] - L0, Lc - L0) for x in tested]),
            "raw_model_model": med([cor(Lm[x], Lm[y_]) for x, y_ in pairs]), "raw_model_COH": med([cor(Lm[x], Lc) for x in tested])}
    for e in jt.ENCODERS: mono[f"partial_model_JEPA_{e}"] = med([pc(Lm[x], Lj[e]) for x in tested]); mono[f"partial_COH_JEPA_{e}"] = pc(Lc, Lj[e])
    def bI(Fs):
        fy = ff = 0.0
        for j in range(J):
            w = np.where(ok[j])[0]; F = Fs[j][w]; Yo = OH[j][w]; cc = cell[w]; cF, cY = np.zeros_like(F), np.zeros_like(Yo)
            for q in np.unique(cc): u = cc == q; cF[u] = F[u].mean(0); cY[u] = Yo[u].mean(0)
            f, yy_ = F - cF, Yo - cY; fy += (f * yy_).sum() / len(w); ff += (f * f).sum() / len(w)
        return fy / ff
    b = {x: float(bI(P[x])) for x in tested}; b["COH"] = float(bI(COH)); b.update({f"JEPA_{e}": float(bI(JE[e])) for e in jt.ENCODERS})
    brier = {"COH": float(np.nanmean(loss_mat(COH))), "marginal": float(np.nanmean(loss_mat(MARG))), **{f"JEPA_{e}": float(np.nanmean(loss_mat(JE[e]))) for e in jt.ENCODERS}, **{x: pers[x]["brier_F"] for x in tested}}
    jc = {}
    for e in jt.ENCODERS:
        d, ci = mean_boot(loss_mat(JE[e]) - loss_mat(MARG)); d2, ci2 = mean_boot(loss_mat(JE[e]) - loss_mat(COH)); jc[e] = {"JEPA_minus_marginal": d, "ci": ci, "JEPA_minus_COH": d2, "ci_COH": ci2}
    medb = med([b[x] for x in tested]); cnt = lambda f: sum(bool(f(x)) for x in tested)
    H = {"H109": {"count": cnt(lambda x: pers[x]["Ft_minus_F_ci"][1] < 0), "of": T, "confirmed": cnt(lambda x: pers[x]["Ft_minus_F_ci"][1] < 0) >= T - 2},
         "H110": {"count": cnt(lambda x: pers[x]["Ft_minus_B_ci"][1] < 0), "of": T, "confirmed": cnt(lambda x: pers[x]["Ft_minus_B_ci"][1] < 0) >= T - 2},
         "H111": {"count_point_both": cnt(lambda x: pers[x]["Ft_minus_F"] < 0 and pers[x]["Ft_minus_B"] < 0), "of": T, "confirmed": cnt(lambda x: pers[x]["Ft_minus_F"] < 0 and pers[x]["Ft_minus_B"] < 0) >= T - 2},
         "H112": {"partial_model_model": mono["partial_model_model"], "partial_model_COH": mono["partial_model_COH"], "confirmed": mono["partial_model_model"] - mono["partial_model_COH"] >= 0.10},
         "H113": {"excess_model_model": mono["excess_model_model"], "excess_model_COH": mono["excess_model_COH"], "confirmed": mono["excess_model_model"] - mono["excess_model_COH"] >= 0.10},
         "H114": {"JEPA": jc, "confirmed": all(jc[e]["ci"][1] < 0 for e in jt.ENCODERS)},
         "H115": {"bI_JEPA": {e: b[f"JEPA_{e}"] for e in jt.ENCODERS}, "median_model_bI": medb, "confirmed": all(b[f"JEPA_{e}"] > medb for e in jt.ENCODERS)},
         "H116": {"partial_model_JEPA": {e: mono[f"partial_model_JEPA_{e}"] for e in jt.ENCODERS}, "partial_model_model": mono["partial_model_model"], "confirmed": all(mono[f"partial_model_JEPA_{e}"] < mono["partial_model_model"] for e in jt.ENCODERS)}}
    o = {"plan": "v3.61", "status": "pre-registered, single run", "t_fixed": T_FIXED, "tested": tested, "personalisation": pers, "monoculture": mono, "bI": b, "brier": brier, "jepa": jc, "jepa_fit": jinfo, "hypotheses": H}
    json.dump(o, open(OUT, "x"), indent=1, default=float)
    for k_, v in pers.items(): print(k_, json.dumps(v))
    print(json.dumps(mono)); print(json.dumps(b)); print(json.dumps(brier)); [print(k_, v) for k_, v in H.items()]
if __name__ == "__main__":
    {"check": check, "collect": lambda: collect(int(sys.argv[2]), int(sys.argv[3])), "embed": embed, "manifest": manifest, "run": run}[sys.argv[1]]()
