"""v3.46: sealed test of the domain explanation of the exchange rate on 13 unread GSS 2024 items.
partygain | check | collect SHARD SHARDS | manifest | run   (plan: input/ideas/text-vs-cohort-plan-v3.46.md)"""
import hashlib, json, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd
import gss_v333 as g

W = g.ROOT / "work/gss/v346"; MAN = g.HERE / "gss2024-v346-manifest.json"; OUT = g.HERE / "gss-v346-results.json"
MODELS = ("qwen3.5-397b", "deepseek-v4-flash", "glm-5.2", "gemma-4-31b-it"); NTEST = 800
Q = {"abany": ("Should it be possible for a pregnant woman to obtain a legal abortion if the woman wants it for any reason?", ["yes", "no"], {1: 1, 2: 2}),
     "homosex": ("What about sexual relations between two adults of the same sex: are they always wrong, almost always wrong, wrong only sometimes, or not wrong at all?",
                 ["always wrong", "almost always wrong", "wrong only sometimes", "not wrong at all"], {1: 1, 2: 2, 3: 3, 4: 4}),
     "letdie1": ("When a person has a disease that cannot be cured, should doctors be allowed by law to end the patient's life by some painless means if the patient and his family request it?", ["yes", "no"], {1: 1, 2: 2}),
     "colath": ("Should a person who is against all churches and religion be allowed to teach in a college or university?", ["yes, allowed to teach", "not allowed"], {4: 1, 5: 2}),
     "spkath": ("If a person who is against all churches and religion wanted to make a speech in your community, should he be allowed to speak?", ["yes, allowed to speak", "not allowed"], {1: 1, 2: 2}),
     "courts": ("In general, do you think the courts in this area deal too harshly or not harshly enough with criminals?", ["too harshly", "not harshly enough", "about right"], {1: 1, 2: 2, 3: 3}),
     "grass": ("Do you think the use of marijuana should be made legal or not?", ["should be legal", "should not be legal"], {1: 1, 2: 2}),
     "fepol": ("Do you agree or disagree: most men are better suited emotionally for politics than are most women.", ["agree", "disagree"], {1: 1, 2: 2}),
     "trust": ("Generally speaking, would you say that most people can be trusted or that you can't be too careful in dealing with people?", ["most people can be trusted", "can't be too careful", "depends"], {1: 1, 2: 2, 3: 3}),
     "fair": ("Do you think most people would try to take advantage of you if they got a chance, or would they try to be fair?", ["would take advantage of you", "would try to be fair", "depends"], {1: 1, 2: 2, 3: 3}),
     "helpful": ("Would you say that most of the time people try to be helpful, or that they are mostly just looking out for themselves?", ["try to be helpful", "looking out for themselves", "depends"], {1: 1, 2: 2, 3: 3}),
     "postlife": ("Do you believe there is a life after death?", ["yes", "no"], {1: 1, 2: 2}),
     "prayer": ("The United States Supreme Court has ruled that no state or local government may require the reading of the Lord's Prayer or Bible verses in public schools. What are your views on this: do you approve or disapprove of the court ruling?", ["approve", "disapprove"], {1: 1, 2: 2})}
ITEMS = list(Q)


def committed():
    import ipip5_access as ac
    return ac.predictions_committed(MAN)


def _raw():
    d = pd.read_stata(g.DTA, columns=["year", "id"] + g.PERSONA + ITEMS, convert_categoricals=False).dropna(subset=g.PERSONA)
    for v in ITEMS: d[v] = d[v].map(Q[v][2])  # codes outside the substantive options (e.g. homosex 'other') become missing
    return d


def cohort(): d = _raw(); return d[d.year.isin([2021, 2022])].reset_index(drop=True)


def test_inputs():
    d = _raw(); t = d[d.year == 2024].sort_values("id"); ix = np.sort(np.random.default_rng(4646).permutation(len(t))[:NTEST])
    return t.iloc[ix][["id"] + g.PERSONA].reset_index(drop=True)


def test_targets():
    if not committed(): raise PermissionError("GSS 2024 answers to the v3.46 items stay closed until the manifest is committed")
    d = _raw(); t = d[d.year == 2024].set_index("id"); return t.loc[test_inputs().id, ITEMS].reset_index()


def prompt(row, lab):
    qs = [f"{k + 1}. {Q[v][0]} Options: " + "; ".join(f"{i + 1} = {o}" for i, o in enumerate(Q[v][1])) for k, v in enumerate(ITEMS)]
    return ("Below is a description of one adult who took part in the General Social Survey, a national survey of the United States.\n\n"
            f"{g.persona_text(row, lab)}\n\nFor each numbered question, estimate the probability that this person chose each option. "
            'Return only JSON of the form {"answers": [{"item": 1, "probabilities": [p1, p2, ...]}, ...]} with one entry per question, '
            "the probabilities in the order of the options, each list summing to 1.\n\n" + "\n".join(qs))


def parse(text):
    try:
        a = json.loads(text[text.index("{"):text.rindex("}") + 1])["answers"]; P = []
        for k, v in enumerate(ITEMS):
            e = [x for x in a if int(x["item"]) == k + 1][0]; p = np.clip(np.asarray(e["probabilities"], float), 0, None)
            if len(p) != len(Q[v][1]) or p.sum() <= 0: return None
            P.append((p / p.sum()).tolist())
        return P
    except Exception: return None


def partygain():
    """Cohort-only (2021-22), five-fold CV: Brier of marginals minus Brier of a party-identification-only logistic regression, per item."""
    from sklearn.linear_model import LogisticRegression
    c = cohort(); out = {}
    for v in ITEMS:
        s = c.dropna(subset=[v]); y = s[v].to_numpy().astype(int); X = np.stack([s.partyid.to_numpy() == k for k in range(8)], 1).astype(float); k = len(Q[v][1])
        fold = np.random.default_rng(0).permutation(len(s)) % 5; b1 = bp = 0.0
        for f in range(5):
            tr, te = fold != f, fold == f; Y = np.eye(k)[y[te] - 1]; p1 = np.bincount(y[tr], minlength=k + 1)[1:] / tr.sum()
            m = LogisticRegression(C=1.0, max_iter=2000).fit(X[tr], y[tr]); p = np.zeros((te.sum(), k)); p[:, m.classes_ - 1] = m.predict_proba(X[te])
            b1 += np.square(p1 - Y).sum(1).sum(); bp += np.square(p - Y).sum(1).sum()
        out[v] = float((b1 - bp) / len(s))
    print(json.dumps(out, indent=1)); return out


def check():
    _, lab = g.load([2021, 2022]); t = test_inputs(); print("test", len(t)); print(prompt(t.iloc[0], lab))
    try: test_targets(); print("SEAL BROKEN")
    except PermissionError as e: print("seal ok:", e)


def collect(shard, shards):
    import adaption
    _, lab = g.load([2021, 2022]); t = test_inputs(); W.mkdir(parents=True, exist_ok=True); cl = adaption.Adaption(max_retries=0, timeout=300)
    done = {json.loads(l)["key"] for p in W.glob("cache-*.jsonl") for l in p.open()}
    J = [(f"{m}|{int(r.id)}", m, prompt(r, lab)) for _, r in t.iterrows() for m in MODELS]
    J = [j for j in J if int(hashlib.sha256(j[0].encode()).hexdigest(), 16) % shards == shard and j[0] not in done]; lock, last = threading.Lock(), [0.0]; out = W / f"cache-{shard}.jsonl"
    print(len(J), "jobs", flush=True)

    def one(j):
        key, m, p = j; rec = {"key": key, "probs": None}; err = ""
        for seed in (0, 1, 2):
            a = None
            for k in range(30):
                with lock: w = max(0, last[0] + 1.0 - time.time()); last[0] = time.time() + w
                time.sleep(w)
                try: a = cl.chat.completions.create(model=m, messages=[{"role": "user", "content": p}], temperature=0, seed=seed, max_tokens=1600, response_format={"type": "json_object"}, reasoning_effort="none", store=False); break
                except Exception as ex: err = repr(ex)[:140]; time.sleep(min(60, 3 * 2 ** min(k, 5)))
            if a is None: print(key, err, flush=True); return
            q = parse(a.choices[0].message.content or "")
            if q is not None: rec["probs"] = q; break
        with lock, out.open("a") as f: f.write(json.dumps(rec) + "\n")
    with ThreadPoolExecutor(16) as ex: list(ex.map(one, J))
    print("finished", flush=True)


def manifest():
    c = cohort(); t = test_inputs(); Xc, Xt = g.onehot(c), g.onehot(t); F = {}; Cs = {}
    for j, v in enumerate(ITEMS):
        s = c[c[v].notna()]; y = s[v].to_numpy().astype(int); k = len(Q[v][1])
        F[f"P1|{j}"] = np.tile(np.bincount(y, minlength=k + 1)[1:] / len(y), (len(t), 1)); p, C = g.coh_fit(g.onehot(s), y, Xt, k); F[f"COH|{j}"] = p; Cs[v] = C
    C = {json.loads(l)["key"]: json.loads(l) for p in W.glob("cache-*.jsonl") for l in p.open()}; gate = {}
    for m in MODELS:
        miss = bad = 0; P = [[] for _ in ITEMS]
        for _, r in t.iterrows():
            q = C.get(f"{m}|{int(r.id)}"); miss += q is None; bad += bool(q) and q["probs"] is None
            for j in range(len(ITEMS)): P[j].append(np.asarray(q["probs"][j]) if q and q["probs"] else F[f"P1|{j}"][0])
        for j in range(len(ITEMS)): F[f"{m}|{j}"] = np.array(P[j])
        gate[m] = {"missing": int(miss), "invalid": int(bad), "passed": miss == 0 and bad <= .05 * len(t)}
    for j in range(len(ITEMS)): F[f"mean4|{j}"] = np.mean([F[f"{m}|{j}"] for m in MODELS], 0)
    print(json.dumps(gate))
    if any(x["missing"] for x in gate.values()): sys.exit("incomplete")
    W.mkdir(parents=True, exist_ok=True); np.savez_compressed(W / "forecasts.npz", **{k: np.asarray(v, np.float32) for k, v in F.items()}, ids=t.id.to_numpy())
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    o = {"block": "GSS 2024, 13 unread items (sealed)", "plan": "input/ideas/text-vs-cohort-plan-v3.46.md", "targets_seen": False, "gate": gate, "coh_C": Cs,
         "partygain": json.load(open(g.HERE / "gss-v346-partygain.json")), "forecasts_sha256": sha(W / "forecasts.npz"),
         "code_sha256": {f: sha(g.HERE / f) for f in ("gss_v346.py", "gss_v333.py", "ipip5_access.py")}, "written": time.strftime("%Y-%m-%d %H:%M:%S")}
    with MAN.open("x") as f: f.write(json.dumps(o, indent=1) + "\n")


def run():
    m = json.loads(MAN.read_text()); z = np.load(W / "forecasts.npz"); assert hashlib.sha256((W / "forecasts.npz").read_bytes()).hexdigest() == m["forecasts_sha256"]; assert not OUT.exists(), "single run"
    yt = test_targets(); assert (yt.id.to_numpy() == z["ids"]).all(); pg = m["partygain"]; o = {"plan": "v3.46", "status": "pre-registered, single run", "items": {}, "models": {}}
    rng = np.random.default_rng(42)
    for j, v in enumerate(ITEMS):
        ok = yt[v].notna().to_numpy(); y = yt[v].to_numpy()[ok].astype(int); Y = np.eye(len(Q[v][1]))[y - 1]
        L = {k: np.square(z[f"{k}|{j}"][ok] - Y).sum(1) for k in ("P1", "COH", "mean4", *MODELS)}
        o["items"][v] = {"n": int(ok.sum()), "party_gain": pg[v], **{f"brier_{k}": float(L[k].mean()) for k in L}, **{f"{k}_minus_COH": float((L[k] - L["COH"]).mean()) for k in ("mean4", *MODELS)}}
    rk = lambda q: np.argsort(np.argsort(q)); x = np.array([pg[v] for v in ITEMS]); yv = np.array([o["items"][v]["mean4_minus_COH"] for v in ITEMS])
    rho = float(np.corrcoef(rk(x), rk(yv))[0, 1]); perm = [float(np.corrcoef(rk(x), rk(rng.permutation(yv)))[0, 1]) for _ in range(10000)]
    o["H54"] = {"spearman": rho, "p_one_sided": float((1 + sum(p <= rho for p in perm)) / 10001), "verdict": "confirmed" if rho <= -0.3 else "refuted"}
    for mm in MODELS:
        d = np.array([o["items"][v][f"{mm}_minus_COH"] for v in ITEMS]); o["models"][mm] = {"mean_item_minus_COH": float(d.mean()), "items_COH_ahead": int((d > 0).sum())}
    o["H55"] = {mm: o["models"][mm]["items_COH_ahead"] for mm in MODELS}
    OUT.write_text(json.dumps(o, indent=1) + "\n"); print(json.dumps({k: o[k] for k in ("H54", "H55")}, indent=1))
    for v in ITEMS: print(v, round(o["items"][v]["party_gain"], 4), round(o["items"][v]["mean4_minus_COH"], 4), o["items"][v]["n"])


if __name__ == "__main__":
    c = sys.argv[1]
    if c == "collect": collect(int(sys.argv[2]), int(sys.argv[3]))
    elif c == "partygain": json.dump(partygain(), open(g.HERE / "gss-v346-partygain.json", "w"), indent=1)
    else: {"check": check, "manifest": manifest, "run": run}[c]()
