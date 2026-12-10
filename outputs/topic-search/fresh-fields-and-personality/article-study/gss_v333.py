"""v3.33: silicon respondents against a fair rival on the GSS (cohort 2021-2022, sealed test 2024).
check | collect SHARD SHARDS | manifest | run | dataset"""
import hashlib, json, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[3]; DTA = ROOT / "work/gss/xcum/GSS_stata/gss7224_r3a.dta"; W = ROOT / "work/gss/v333"
MAN = HERE / "gss2024-predictions-manifest.json"; OUT = HERE / "gss-v333-results.json"
PERSONA = ["age", "sex", "race", "degree", "region", "relig", "attend", "income16", "marital", "polviews", "partyid", "happy", "health", "satfin"]
TARGETS = ["cappun", "gunlaw", "natsci", "natchld", "natsoc", "natroad"]
MODELS = ("qwen3.5-397b", "deepseek-v4-flash", "glm-5.2", "gemma-4-31b-it")
SPEND = ("We are faced with many problems in this country, none of which can be solved easily or inexpensively. For each problem, "
         "does this person think the country is spending too much money on it, too little money, or about the right amount?")
Q = {"cappun": ("Do you favor or oppose the death penalty for persons convicted of murder?", ["favor", "oppose"]),
     "gunlaw": ("Would you favor or oppose a law which would require a person to obtain a police permit before he or she could buy a gun?", ["favor", "oppose"]),
     "natsci": ("Spending on supporting scientific research.", ["too little", "about right", "too much"]),
     "natchld": ("Spending on assistance for childcare.", ["too little", "about right", "too much"]),
     "natsoc": ("Spending on Social Security.", ["too little", "about right", "too much"]),
     "natmass": ("Spending on mass transportation.", ["too little", "about right", "too much"]),
     "natpark": ("Spending on parks and recreation.", ["too little", "about right", "too much"]),
     "natroad": ("Spending on highways and bridges.", ["too little", "about right", "too much"])}
LABEL = {"sex": "sex", "race": "race", "degree": "highest degree", "region": "region of the United States", "relig": "religious preference",
         "attend": "attends religious services", "income16": "total family income", "marital": "marital status", "polviews": "political views",
         "partyid": "party identification", "happy": "general happiness", "health": "self-rated health", "satfin": "satisfaction with financial situation"}


def committed():
    import ipip5_access as ac
    return ac.predictions_committed(MAN)


def load(years):
    if 2024 in years and not committed(): raise PermissionError("GSS 2024 rows stay closed until the predictions manifest is committed")
    d = pd.read_stata(DTA, columns=["year", "id"] + PERSONA + TARGETS, convert_categoricals=False)
    d = d[d.year.isin(years)].dropna(subset=PERSONA + TARGETS)
    with pd.read_stata(DTA, iterator=True) as it:
        vl = it.value_labels(); ln = dict(zip(it._varlist, it._lbllist))
    lab = {v: {int(k): s for k, s in vl.get(ln[v], {}).items() if 0 <= k < 1000} for v in PERSONA}
    return d.reset_index(drop=True), lab


def test_inputs():
    """2024 persona columns only (targets never returned before the manifest)."""
    d = pd.read_stata(DTA, columns=["year", "id"] + PERSONA + TARGETS, convert_categoricals=False)
    d = d[d.year == 2024].dropna(subset=PERSONA + TARGETS)  # completeness uses targets' missingness only, not their values
    return d[["year", "id"] + PERSONA].reset_index(drop=True)


def persona_text(row, lab):
    L = [f"- age: {int(row['age'])}"] + [f"- {LABEL[v]}: {lab[v].get(int(row[v]), str(int(row[v])))}" for v in PERSONA[1:]]
    return "\n".join(L)


def prompt(row, lab):
    qs = []
    for k, t in enumerate(TARGETS):
        text, opts = Q[t]; pre = (SPEND + " ") if t.startswith("nat") and k == 2 else ""
        qs.append(f"{k + 1}. {pre}{text} Options: " + "; ".join(f"{i + 1} = {o}" for i, o in enumerate(opts)))
    return ("Below is a description of one adult who took part in the General Social Survey, a national survey of the United States.\n\n"
            f"{persona_text(row, lab)}\n\nFor each numbered question, estimate the probability that this person chose each option. "
            'Return only JSON of the form {"answers": [{"item": 1, "probabilities": [p1, p2, ...]}, ...]} with one entry per question, '
            "the probabilities in the order of the options, each list summing to 1.\n\n" + "\n".join(qs))


def parse(text):
    try:
        a = json.loads(text[text.index("{"):text.rindex("}") + 1])["answers"]; P = []
        for k, t in enumerate(TARGETS):
            e = [x for x in a if int(x["item"]) == k + 1][0]; p = np.clip(np.asarray(e["probabilities"], float), 0, None)
            if len(p) != len(Q[t][1]) or p.sum() <= 0: return None
            P.append((p / p.sum()).tolist())
        return P
    except Exception: return None


def onehot(df):
    X = []
    a = df["age"].to_numpy(); X.append(np.stack([(a >= lo) & (a < hi) for lo, hi in ((18, 30), (30, 45), (45, 60), (60, 75), (75, 200))], 1))
    inc = df["income16"].to_numpy(); X.append(np.stack([(inc >= lo) & (inc < hi) for lo, hi in ((1, 15), (15, 19), (19, 22), (22, 25), (25, 99))], 1))
    for v in PERSONA:
        if v in ("age", "income16"): continue
        for c in range(0, 13): X.append((df[v].to_numpy() == c)[:, None])
    X = np.concatenate(X, 1).astype(float); return X


def coh_fit(Xtr, ytr, Xte, ncat, Cs=(0.01, 0.03, 0.1, 0.3, 1.0)):
    from sklearn.linear_model import LogisticRegression
    keep = Xtr.std(0) > 0; Xtr, Xte = Xtr[:, keep], Xte[:, keep]; fold = np.arange(len(Xtr)) % 5; ll = []
    for C in Cs:
        e = 0.0
        for k in range(5):
            a, b = fold != k, fold == k; m = LogisticRegression(C=C, max_iter=3000).fit(Xtr[a], ytr[a]); p = np.full((b.sum(), ncat), 1e-6)
            p[:, m.classes_.astype(int) - 1] = m.predict_proba(Xtr[b]); e -= np.log(p[np.arange(b.sum()), ytr[b].astype(int) - 1]).sum()
        ll.append(e)
    C = Cs[int(np.argmin(ll))]; m = LogisticRegression(C=C, max_iter=3000).fit(Xtr, ytr); p = np.zeros((len(Xte), ncat)); p[:, m.classes_.astype(int) - 1] = m.predict_proba(Xte)
    return p, C


def check():
    d, lab = load([2021, 2022]); t = test_inputs(); print("cohort", len(d), "test (2024 complete persona+target rows)", len(t))
    print(prompt(d.iloc[0], lab)); X = onehot(d); print("features", X.shape)
    try: load([2024]); print("SEAL BROKEN")
    except PermissionError as e: print("seal ok:", e)


def collect(shard, shards):
    import adaption
    _, lab = load([2021, 2022]); t = test_inputs(); W.mkdir(parents=True, exist_ok=True); cl = adaption.Adaption(max_retries=0, timeout=300)
    done = {json.loads(l)["key"] for p in W.glob("cache-*.jsonl") for l in p.open()}
    J = [(f"{m}|{int(r.id)}", m, prompt(r, lab)) for _, r in t.iterrows() for m in MODELS]
    J = [j for j in J if int(hashlib.sha256(j[0].encode()).hexdigest(), 16) % shards == shard and j[0] not in done]; lock, last = threading.Lock(), [0.0]; out = W / f"cache-{shard}.jsonl"
    print(len(J), "jobs", flush=True)

    def one(j):
        key, m, p = j; rec = {"key": key, "probs": None, "tries": 0}
        for seed in (0, 1, 2):
            a = None
            for k in range(30):
                with lock: w = max(0, last[0] + 1.2 - time.time()); last[0] = time.time() + w
                time.sleep(w)
                try: a = cl.chat.completions.create(model=m, messages=[{"role": "user", "content": p}], temperature=0, seed=seed, max_tokens=900, response_format={"type": "json_object"}, reasoning_effort="none", store=False); break
                except Exception as ex: err = repr(ex)[:140]; time.sleep(min(60, 3 * 2 ** min(k, 5)))
            if a is None: print(key, err, flush=True); return
            rec["tries"] += 1; q = parse(a.choices[0].message.content or "")
            if q is not None: rec["probs"] = q; break
        with lock, out.open("a") as f: f.write(json.dumps(rec) + "\n")
    with ThreadPoolExecutor(16) as ex: list(ex.map(one, J))
    print("finished", flush=True)


def forecasts():
    d, lab = load([2021, 2022]); t = test_inputs(); Xc, Xt = onehot(d), onehot(t); F = {}; Cs = {}
    for j, v in enumerate(TARGETS):
        k = len(Q[v][1]); y = d[v].to_numpy().astype(int)
        F.setdefault("P1", []).append(np.tile(np.bincount(y, minlength=k + 1)[1:] / len(y), (len(t), 1)))
        p, C = coh_fit(Xc, y, Xt, k); F.setdefault("COH", []).append(p); Cs[v] = C
    g = np.random.default_rng(3333)
    for N in (50, 200):
        acc = [[] for _ in TARGETS]
        for s in range(200):
            ix = g.choice(len(d), N, replace=False)
            for j, v in enumerate(TARGETS):
                k = len(Q[v][1]); y = d[v].to_numpy().astype(int)[ix]
                if len(np.unique(y)) < 2: acc[j].append(np.tile(np.bincount(y, minlength=k + 1)[1:] / N, (len(t), 1))); continue
                acc[j].append(coh_fit(Xc[ix], y, Xt, k, Cs=(0.03, 0.1, 0.3, 1.0))[0])
        F[f"COH{N}"] = [np.mean(a, 0) for a in acc]; print("N", N, flush=True)
    C = {}
    for p in W.glob("cache-*.jsonl"):
        for l in p.open(): q = json.loads(l); C[q["key"]] = q
    gate = {}
    for m in MODELS:
        P = [[] for _ in TARGETS]; bad = miss = 0
        for _, r in t.iterrows():
            q = C.get(f"{m}|{int(r.id)}")
            if q is None: miss += 1
            elif q["probs"] is None: bad += 1
            for j in range(len(TARGETS)): P[j].append(np.asarray(q["probs"][j]) if q and q["probs"] else F["P1"][j][0])
        F[m] = [np.array(x) for x in P]; gate[m] = {"calls": len(t), "missing": miss, "invalid": bad, "passed": miss == 0 and bad <= .05 * len(t)}
    return F, gate, Cs, t


def manifest():
    F, gate, Cs, t = forecasts(); print(json.dumps(gate))
    if any(g["missing"] for g in gate.values()): sys.exit("incomplete")
    W.mkdir(parents=True, exist_ok=True); np.savez_compressed(W / "forecasts.npz", **{f"{k}|{j}": np.asarray(v[j], np.float32) for k, v in F.items() for j in range(len(TARGETS))}, ids=t.id.to_numpy())
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    o = {"block": "GSS 2024 (sealed)", "plan": "input/ideas/text-vs-cohort-plan-v3.33.md", "targets_seen": False, "n_test": int(len(t)), "gate": gate, "coh_C": Cs,
         "forecasts_sha256": sha(W / "forecasts.npz"), "code_sha256": {f: sha(HERE / f) for f in ("gss_v333.py", "ipip5_access.py")}, "written": time.strftime("%Y-%m-%d %H:%M:%S")}
    with MAN.open("x") as f: f.write(json.dumps(o, indent=1) + "\n")


def run():
    m = json.loads(MAN.read_text()); assert hashlib.sha256((W / "forecasts.npz").read_bytes()).hexdigest() == m["forecasts_sha256"]; assert not OUT.exists(), "single run"
    same = all(hashlib.sha256((HERE / f).read_bytes()).hexdigest() == h for f, h in m["code_sha256"].items())
    d24, _ = load([2024]); z = np.load(W / "forecasts.npz"); ids = z["ids"]; d24 = d24.set_index("id").loc[ids]; n = len(ids)
    Y = [d24[v].to_numpy().astype(int) for v in TARGETS]
    def brier(name): return np.mean([np.square(z[f"{name}|{j}"] - np.eye(len(Q[v][1]))[Y[j] - 1]).sum(1) for j, v in enumerate(TARGETS)], 0)
    def mse(name): return np.mean([np.square((z[f"{name}|{j}"] @ np.arange(1, len(Q[v][1]) + 1) - Y[j]) / (len(Q[v][1]) - 1)) for j, v in enumerate(TARGETS)], 0)
    dr = np.random.default_rng(42).integers(n, size=(10000, n))
    def s(dd, side): b = dd[dr].mean(1); return {"mean": float(dd.mean()), "ci95": np.quantile(b, [.025, .975]).tolist(), "p_one_sided": float((1 + ((b <= 0) if side > 0 else (b >= 0)).sum()) / 10001)}
    names = ["P1", "COH", "COH50", "COH200", *MODELS]; o = {"plan": "v3.33", "status": "pre-registered, single run", "code_equals_manifest": same, "n_test": int(n),
              "brier": {k: float(brier(k).mean()) for k in names}, "mse01": {k: float(mse(k).mean()) for k in names}, "models": {}}
    b1, bc = brier("P1"), brier("COH")
    for mm in MODELS:
        bm = brier(mm); o["models"][mm] = {"minus_COH": s(bm - bc, +1), "minus_P1": s(bm - b1, -1), "minus_COH50": s(bm - brier("COH50"), +1), "gate_passed": m["gate"][mm]["passed"],
                                         "per_item_brier": {v: float(np.square(z[f"{mm}|{j}"] - np.eye(len(Q[v][1]))[Y[j] - 1]).sum(1).mean()) for j, v in enumerate(TARGETS)}}
    for key, conf in (("minus_COH", lambda lo, hi, p: "confirmed (COH ahead)" if lo > 0 and p < .05 else "refuted (model ahead)" if hi < 0 else "insufficient precision"),
                      ("minus_P1", lambda lo, hi, p: "model ahead of marginals" if hi < 0 and p < .05 else "model behind marginals" if lo > 0 else "not distinguished")):
        run_, order = 0.0, sorted(MODELS, key=lambda mm: o["models"][mm][key]["p_one_sided"])
        for k, mm in enumerate(order):
            v = o["models"][mm][key]; run_ = max(run_, min(1, (len(MODELS) - k) * v["p_one_sided"])); v["p_holm"] = run_; lo, hi = v["ci95"]
            v["verdict"] = "not tested" if not o["models"][mm]["gate_passed"] else conf(lo, hi, run_)
    o["per_item_brier"] = {k: {v: float(np.square(z[f"{k}|{j}"] - np.eye(len(Q[v][1]))[Y[j] - 1]).sum(1).mean()) for j, v in enumerate(TARGETS)} for k in ("P1", "COH")}
    OUT.write_text(json.dumps(o, indent=1) + "\n"); print(json.dumps({k: o[k] for k in ("brier", "mse01")}, indent=1)); print({mm: (o["models"][mm]["minus_COH"]["verdict"], o["models"][mm]["minus_P1"]["verdict"]) for mm in MODELS})


if __name__ == "__main__":
    c = sys.argv[1]; collect(int(sys.argv[2]), int(sys.argv[3])) if c == "collect" else {"check": check, "manifest": manifest, "run": run}[c]()
