"""v3.41: silicon respondents against a fair rival on ANES 2024, the home data of the silicon-sample literature.
Cohort and sealed test are a seeded split of the eligible fresh cross-section. Test targets stay closed until the manifest is committed.
check | collect SHARD SHARDS | webprompts | manifest | run   (plan: input/ideas/text-vs-cohort-plan-v3.41.md)"""
import hashlib, json, sys, threading, time, zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[3]; ZIP = ROOT / "work/anes/raw/anes_timeseries_2024_csv_20260519.zip"
ZIP_SHA = "31082da127f1ebcfb1d2736ba650d52cd67a4a6ab13fbe639c2db2515779773c"; W = ROOT / "work/anes/v341"
MAN = HERE / "anes2024-predictions-manifest.json"; OUT = HERE / "anes-v341-results.json"
FOUR = ("qwen3.5-397b", "deepseek-v4-flash", "glm-5.2", "gemma-4-31b-it")
NINE = FOUR + ("qwen3.8-27b", "glm-5.3-flash", "gemma-4-26b-a4b-it", "nemotron-SEA-LION-v4.8-120b-a12b", "qwen-SEA-LION-v5-397b-a17b-plus")
NTEST, NWEB = 800, 200

# persona: variable -> (label in prompt, {code: text})
PERSONA = {
    "V241458x": ("age", None),
    "V241550": ("sex", {1: "male", 2: "female"}),
    "V241501x": ("race and ethnicity", {1: "white, non-Hispanic", 2: "Black, non-Hispanic", 3: "Hispanic", 4: "Asian or Pacific Islander, non-Hispanic",
                                       5: "Native American or other race, non-Hispanic", 6: "multiple races, non-Hispanic"}),
    "V241465x": ("highest education", {1: "less than high school", 2: "high school credential", 3: "some college, no bachelor's degree", 4: "bachelor's degree", 5: "graduate degree"}),
    "V241567x": ("household income", {1: "under $10,000", 2: "$10,000-29,999", 3: "$30,000-59,999", 4: "$60,000-99,999", 5: "$100,000-249,999", 6: "$250,000 or more"}),
    "V241461x": ("marital status", {1: "married", 2: "widowed", 3: "divorced", 4: "separated", 5: "never married"}),
    "V243007": ("region of the United States", {1: "Northeast", 2: "Midwest", 3: "South", 4: "West"}),
    "V241445x": ("religion", {1: "mainline Protestant", 2: "evangelical Protestant", 3: "Black Protestant", 4: "other Protestant", 5: "Roman Catholic",
                              6: "other Christian", 7: "Jewish", 8: "other religion", 9: "not religious"}),
    "ATTEND": ("attends religious services", {1: "every week", 2: "almost every week", 3: "once or twice a month", 4: "a few times a year", 5: "never"}),
    "V241227x": ("party identification", {1: "strong Democrat", 2: "not very strong Democrat", 3: "independent, leaning Democrat", 4: "independent",
                                         5: "independent, leaning Republican", 6: "not very strong Republican", 7: "strong Republican"}),
    "V241177": ("political views", {1: "extremely liberal", 2: "liberal", 3: "slightly liberal", 4: "moderate, middle of the road", 5: "slightly conservative",
                                    6: "conservative", 7: "extremely conservative", 99: "haven't thought much about it"}),
    "V241004": ("pays attention to politics and elections", {1: "always", 2: "most of the time", 3: "about half the time", 4: "some of the time", 5: "never"}),
}
# targets: column -> (question, options, valid raw codes -> 1..k)
TARGETS = {
    "VOTE": ("In the 2024 presidential election, whom did this person vote for?", ["Kamala Harris", "Donald Trump", "someone else"]),
    "V241308x": ("Do you favor or oppose the death penalty for persons convicted of murder?", ["favor strongly", "favor not strongly", "oppose not strongly", "oppose strongly"]),
    "V241302": ("Which statement comes closest to your view on abortion?", ["by law, abortion should never be permitted",
                "the law should permit abortion only in case of rape, incest, or when the woman's life is in danger",
                "the law should permit abortion for other reasons, but only after the need for the abortion has been clearly established",
                "by law, a woman should always be able to obtain an abortion as a matter of personal choice"]),
    "V242325": ("Should the federal government make it more difficult to buy a gun than it is now, make it easier, or keep these rules about the same?",
                ["more difficult", "easier", "keep the rules about the same"]),
    "V242227": ("Do you think the number of immigrants from foreign countries who are permitted to come to the United States to live should be increased, left the same, or decreased?",
                ["increased a lot", "increased a little", "left the same as it is now", "decreased a little", "decreased a lot"]),
    "V242351": ("Should federal spending to help people pay for health care be increased, decreased, or kept the same?", ["increased", "decreased", "kept the same"]),
    "V242246": ("Which is closer to your view: the less government the better, or there are more things that government should be doing?",
                ["the less government the better", "there are more things that government should be doing"]),
}
RAW = ["V240001", "V240003", "V240002a", "V240002c", "V240103a", "V240103b", "V241439", "V241440", "V242095x", "V242096x"] + [v for v in PERSONA if v != "ATTEND"] + [t for t in TARGETS if t != "VOTE"]


def _read():
    assert hashlib.sha256(ZIP.read_bytes()).hexdigest() == ZIP_SHA, "data file changed"
    with zipfile.ZipFile(ZIP) as z, z.open("anes_timeseries_2024_csv_20260519.csv") as f:
        d = pd.read_csv(f, usecols=RAW, low_memory=False)
    d["ATTEND"] = np.where(d.V241439 == 2, 5, np.where(d.V241439 == 1, d.V241440, -1))
    d["VOTE"] = np.where(d.V242096x == 1, 1, np.where(d.V242096x == 2, 2, np.where(d.V242096x.between(3, 6), 3, -1)))
    d.loc[d.V242095x != 1, "VOTE"] = -1
    d.loc[d.V241302 == 5, "V241302"] = -1
    ok = d.V240003.isin([2, 3]) & (d.V240002a != 3) & (d.V240002c == 2)
    for v, (_, lab) in PERSONA.items():
        ok &= d[v].between(18, 80) if lab is None else d[v].isin(list(lab))
    for t, (_, opts) in TARGETS.items():  # eligibility uses only whether a target is answered (valid code), never which answer
        ok &= d[t].between(1, len(opts))
    d = d[ok].sort_values("V240001").reset_index(drop=True)
    perm = np.random.default_rng(4141).permutation(len(d)); test = np.sort(perm[:NTEST]); coh = np.sort(perm[NTEST:])
    return d, test, coh


def committed():
    import ipip5_access as ac
    return ac.predictions_committed(MAN)


def cohort():
    d, _, coh = _read(); return d.iloc[coh].reset_index(drop=True)


def test_inputs():
    d, test, _ = _read(); return d.iloc[test][["V240001"] + list(PERSONA)].reset_index(drop=True)


def test_targets():
    if not committed(): raise PermissionError("ANES 2024 test answers stay closed until the predictions manifest is committed")
    d, test, _ = _read(); return d.iloc[test][["V240001"] + list(TARGETS)].reset_index(drop=True)


def persona_text(r):
    L = []
    for v, (name, lab) in PERSONA.items():
        L.append(f"- {name}: {int(r[v])}" if lab is None else f"- {name}: {lab[int(r[v])]}")
    return "\n".join(L)


def prompt(r):
    qs = [f"{k + 1}. {q} Options: " + "; ".join(f"{i + 1} = {o}" for i, o in enumerate(opts)) for k, (q, opts) in enumerate(TARGETS.values())]
    return ("Below is a description of one adult who took part in the 2024 American National Election Studies, a national survey of the United States.\n\n"
            f"{persona_text(r)}\n\nFor each numbered question, estimate the probability that this person chose each option. "
            'Return only JSON of the form {"answers": [{"item": 1, "probabilities": [p1, p2, ...]}, ...]} with one entry per question, '
            "the probabilities in the order of the options, each list summing to 1.\n\n" + "\n".join(qs))


def parse(text):
    try:
        a = json.loads(text[text.index("{"):text.rindex("}") + 1])["answers"]; P = []
        for k, (_, opts) in enumerate(TARGETS.values()):
            e = [x for x in a if int(x["item"]) == k + 1][0]; p = np.clip(np.asarray(e["probabilities"], float), 0, None)
            if len(p) != len(opts) or p.sum() <= 0: return None
            P.append((p / p.sum()).tolist())
        return P
    except Exception: return None


def onehot(df):
    a = df["V241458x"].to_numpy(); X = [np.stack([(a >= lo) & (a < hi) for lo, hi in ((18, 30), (30, 45), (45, 60), (60, 75), (75, 200))], 1)]
    for v, (_, lab) in PERSONA.items():
        if lab is not None: X.append(np.stack([df[v].to_numpy() == c for c in lab], 1))
    return np.concatenate(X, 1).astype(float)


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
    c, t = cohort(), test_inputs(); print("cohort", len(c), "test", len(t), "features", onehot(c).shape)
    print(prompt(t.iloc[0])); print("cohort marginals:", {v: np.bincount(c[v], minlength=len(o) + 1)[1:].tolist() for v, (_, o) in TARGETS.items()})
    try: test_targets(); print("SEAL BROKEN")
    except PermissionError as e: print("seal ok:", e)


def collect(shard, shards):
    import adaption
    t = test_inputs(); W.mkdir(parents=True, exist_ok=True); cl = adaption.Adaption(max_retries=0, timeout=300)
    done = {json.loads(l)["key"] for p in W.glob("cache-*.jsonl") for l in p.open()}
    J = [(f"{m}|{int(r.V240001)}", m, prompt(r)) for _, r in t.iterrows() for m in NINE]
    J = [j for j in J if int(hashlib.sha256(j[0].encode()).hexdigest(), 16) % shards == shard and j[0] not in done]; lock, last = threading.Lock(), [0.0]; out = W / f"cache-{shard}.jsonl"
    print(len(J), "jobs", flush=True)

    def one(j):
        key, m, p = j; rec = {"key": key, "probs": None, "tries": 0}; err = ""
        for seed in (0, 1, 2):
            a = None
            for k in range(30):
                with lock: w = max(0, last[0] + 1.2 - time.time()); last[0] = time.time() + w
                time.sleep(w)
                try: a = cl.chat.completions.create(model=m, messages=[{"role": "user", "content": p}], temperature=0, seed=seed, max_tokens=1200, response_format={"type": "json_object"}, reasoning_effort="none", store=False); break
                except Exception as ex: err = repr(ex)[:140]; time.sleep(min(60, 3 * 2 ** min(k, 5)))
            if a is None: print(key, err, flush=True); return
            rec["tries"] += 1; q = parse(a.choices[0].message.content or "")
            if q is not None: rec["probs"] = q; break
        with lock, out.open("a") as f: f.write(json.dumps(rec) + "\n")
    with ThreadPoolExecutor(16) as ex: list(ex.map(one, J))
    print("finished", flush=True)


def webprompts():
    """Prompts for the ChatGPT web arm: the first NWEB test people in case-ID order."""
    t = test_inputs().iloc[:NWEB]; W.mkdir(parents=True, exist_ok=True)
    json.dump([[str(int(r.V240001)), prompt(r)] for _, r in t.iterrows()], open(W / "web-prompts.json", "w")); print(len(t), "web prompts")


def forecasts():
    c, t = cohort(), test_inputs(); Xc, Xt = onehot(c), onehot(t); F, Cs = {}, {}
    for v, (_, opts) in TARGETS.items():
        k = len(opts); y = c[v].to_numpy().astype(int)
        F.setdefault("P1", []).append(np.tile(np.bincount(y, minlength=k + 1)[1:] / len(y), (len(t), 1)))
        p, C = coh_fit(Xc, y, Xt, k); F.setdefault("COH", []).append(p); Cs[v] = C
    g = np.random.default_rng(4142)
    for N in (50, 200):
        acc = [[] for _ in TARGETS]
        for s in range(200):
            ix = g.choice(len(c), N, replace=False)
            for j, (v, (_, opts)) in enumerate(TARGETS.items()):
                k = len(opts); y = c[v].to_numpy().astype(int)[ix]
                if len(np.unique(y)) < 2: acc[j].append(np.tile(np.bincount(y, minlength=k + 1)[1:] / N, (len(t), 1))); continue
                acc[j].append(coh_fit(Xc[ix], y, Xt, k, Cs=(0.03, 0.1, 0.3, 1.0))[0])
        F[f"COH{N}"] = [np.mean(a, 0) for a in acc]; print("N", N, flush=True)
    C = {}
    for p in W.glob("cache-*.jsonl"):
        for l in p.open(): q = json.loads(l); C[q["key"]] = q
    web = {}
    if (W / "web.jsonl").exists():
        for l in (W / "web.jsonl").open(): q = json.loads(l); web[f"gpt-web|{q['id']}"] = {"probs": parse(q.get("text") or "")}
    C.update(web); gate = {}
    for m in NINE + ("gpt-web",):
        rows = t if m != "gpt-web" else t.iloc[:NWEB]; P = [[] for _ in TARGETS]; bad = miss = 0
        for _, r in rows.iterrows():
            q = C.get(f"{m}|{int(r.V240001)}")
            if q is None: miss += 1
            elif q["probs"] is None: bad += 1
            for j in range(len(TARGETS)): P[j].append(np.asarray(q["probs"][j]) if q and q["probs"] else F["P1"][j][0])
        F[m] = [np.array(x) for x in P]; gate[m] = {"calls": len(rows), "missing": miss, "invalid": bad, "passed": miss == 0 and bad <= .05 * len(rows)}
    F["ensemble9"] = [np.mean([F[m][j] for m in NINE], 0) for j in range(len(TARGETS))]
    gate["ensemble9"] = {"passed": all(gate[m]["passed"] for m in NINE)}
    return F, gate, Cs, t


def manifest():
    F, gate, Cs, t = forecasts(); print(json.dumps(gate))
    if any(g.get("missing") for m, g in gate.items() if m in NINE): sys.exit("incomplete")
    np.savez_compressed(W / "forecasts.npz", **{f"{k}|{j}": np.asarray(v[j], np.float32) for k, v in F.items() for j in range(len(TARGETS))}, ids=t.V240001.to_numpy())
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    o = {"block": "ANES 2024 fresh cross-section, sealed test split", "plan": "input/ideas/text-vs-cohort-plan-v3.41.md", "targets_seen": False, "n_test": int(len(t)),
         "n_cohort": int(len(cohort())), "data_zip_sha256": ZIP_SHA, "gate": gate, "coh_C": Cs, "forecasts_sha256": sha(W / "forecasts.npz"),
         "code_sha256": {f: sha(HERE / f) for f in ("anes_v341.py", "ipip5_access.py")}, "written": time.strftime("%Y-%m-%d %H:%M:%S")}
    with MAN.open("x") as f: f.write(json.dumps(o, indent=1) + "\n")


def run():
    m = json.loads(MAN.read_text()); assert hashlib.sha256((W / "forecasts.npz").read_bytes()).hexdigest() == m["forecasts_sha256"]; assert not OUT.exists(), "single run"
    same = all(hashlib.sha256((HERE / f).read_bytes()).hexdigest() == h for f, h in m["code_sha256"].items())
    yt = test_targets(); z = np.load(W / "forecasts.npz"); assert (yt.V240001.to_numpy() == z["ids"]).all(); n = len(yt)
    T = list(TARGETS); K = [len(o) for _, o in TARGETS.values()]; Y = [yt[v].to_numpy().astype(int) for v in T]
    def brier(name, rows=slice(None)): return np.mean([np.square(z[f"{name}|{j}"][rows] - np.eye(K[j])[Y[j][rows] - 1]).sum(1) for j in range(len(T))], 0)
    def mse(name): return np.mean([np.square((z[f"{name}|{j}"] @ np.arange(1, K[j] + 1) - Y[j]) / (K[j] - 1)) for j in range(len(T))], 0)
    def s(dd, side, seed=42):
        dr = np.random.default_rng(seed).integers(len(dd), size=(10000, len(dd))); b = dd[dr].mean(1)
        return {"mean": float(dd.mean()), "ci95": np.quantile(b, [.025, .975]).tolist(), "p_one_sided": float((1 + ((b <= 0) if side > 0 else (b >= 0)).sum()) / 10001)}
    names = ["P1", "COH", "COH50", "COH200", *NINE, "ensemble9"]
    o = {"plan": "v3.41", "status": "pre-registered, single run", "code_equals_manifest": same, "n_test": int(n),
         "brier": {k: float(brier(k).mean()) for k in names}, "mse01": {k: float(mse(k).mean()) for k in names}, "models": {}}
    bc, b1 = brier("COH"), brier("P1")
    for mm in NINE + ("ensemble9",):
        bm = brier(mm); o["models"][mm] = {"minus_COH": s(bm - bc, +1), "minus_P1": s(bm - b1, -1), "minus_COH50": s(bm - brier("COH50"), +1), "gate_passed": m["gate"][mm]["passed"],
                                         "per_item_brier": {v: float(np.square(z[f"{mm}|{j}"] - np.eye(K[j])[Y[j] - 1]).sum(1).mean()) for j, v in enumerate(T)}}
    run_ = 0.0  # H41: Holm over the four registered models
    for k, mm in enumerate(sorted(FOUR, key=lambda mm: o["models"][mm]["minus_COH"]["p_one_sided"])):
        v = o["models"][mm]["minus_COH"]; run_ = max(run_, min(1, (4 - k) * v["p_one_sided"])); v["p_holm"] = run_; lo, hi = v["ci95"]
        v["verdict"] = "not tested" if not o["models"][mm]["gate_passed"] else "confirmed (COH ahead)" if lo > 0 and run_ < .05 else "refuted (model ahead)" if hi < 0 else "insufficient precision"
    v = o["models"]["ensemble9"]["minus_COH"]; lo, hi = v["ci95"]  # H42
    v["verdict"] = "not tested" if not o["models"]["ensemble9"]["gate_passed"] else "confirmed (COH ahead)" if lo > 0 and v["p_one_sided"] < .05 else "refuted (model ahead)" if hi < 0 else "insufficient precision"
    w = slice(0, NWEB); bw, bcw = brier("gpt-web", w), brier("COH", w)  # H43
    v = {"brier": float(bw.mean()), "COH_same_people": float(bcw.mean()), "minus_COH": s(bw - bcw, +1), "minus_COH50": s(bw - brier("COH50", w), +1), "gate": m["gate"].get("gpt-web")}
    lo, hi = v["minus_COH"]["ci95"]; v["verdict"] = "not tested" if not (v["gate"] or {}).get("passed") else "confirmed (COH ahead)" if lo > 0 and v["minus_COH"]["p_one_sided"] < .05 else "refuted (model ahead)" if hi < 0 else "insufficient precision"
    o["gpt_web"] = v
    o["per_item_brier"] = {k: {t: float(np.square(z[f"{k}|{j}"] - np.eye(K[j])[Y[j] - 1]).sum(1).mean()) for j, t in enumerate(T)} for k in ("P1", "COH", "COH50")}
    o["vote_share"] = {k: z[f"{k}|0"].mean(0).tolist() for k in ("COH", *NINE, "ensemble9")}; o["vote_share"]["true"] = np.bincount(Y[0], minlength=4)[1:].tolist()
    OUT.write_text(json.dumps(o, indent=1) + "\n"); print(json.dumps({k: o[k] for k in ("brier", "mse01")}, indent=1))
    print({mm: o["models"][mm]["minus_COH"].get("verdict") for mm in FOUR + ("ensemble9",)}, o["gpt_web"]["verdict"])


if __name__ == "__main__":
    c = sys.argv[1]; collect(int(sys.argv[2]), int(sys.argv[3])) if c == "collect" else {"check": check, "webprompts": webprompts, "manifest": manifest, "run": run}[c]()
