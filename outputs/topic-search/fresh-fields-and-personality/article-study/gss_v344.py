"""v3.44: sealed GSS 2024 test on nine unread spending items, with pre-registered forecasts of the exchange rate N*.
check | collect SHARD SHARDS | webcompact | manifest | run   (plan: input/ideas/text-vs-cohort-plan-v3.44.md)"""
import hashlib, json, sys, time
import numpy as np
import gss_v333 as g

g.W = g.ROOT / "work/gss/v344"; g.MAN = g.HERE / "gss2024-v344-manifest.json"; OUT = g.HERE / "gss-v344-results.json"
g.MODELS = ("qwen3.5-397b", "deepseek-v4-flash", "glm-5.2", "gemma-4-31b-it", "qwen3.8-27b", "glm-5.3-flash", "gemma-4-26b-a4b-it",
            "nemotron-SEA-LION-v4.8-120b-a12b", "qwen-SEA-LION-v5-397b-a17b-plus")
SP = ["too little", "about right", "too much"]
NEW = {"natenvir": "Spending on improving and protecting the environment.", "natheal": "Spending on improving and protecting the nation's health.",
       "natcrime": "Spending on halting the rising crime rate.", "nateduc": "Spending on improving the nation's education system.",
       "natarms": "Spending on the military, armaments and defense.", "natrace": "Spending on improving the conditions of Blacks.",
       "natfare": "Spending on welfare.", "natspac": "Spending on the space exploration program.", "natdrug": "Spending on dealing with drug addiction."}
for k, v in NEW.items(): g.Q[k] = (v, SP)
g.TARGETS = list(NEW)
NWEB = 200; GRID = (20, 50, 100, 200, 400, 800)


def _patch_prompt():
    """gss_v333.prompt puts the spending preamble before the third item; here every item is a spending item, so put it first."""
    def prompt(row, lab):
        qs = [f"{k + 1}. {g.Q[t][0]} Options: " + "; ".join(f"{i + 1} = {o}" for i, o in enumerate(g.Q[t][1])) for k, t in enumerate(g.TARGETS)]
        return ("Below is a description of one adult who took part in the General Social Survey, a national survey of the United States.\n\n"
                f"{g.persona_text(row, lab)}\n\nFor each numbered question, estimate the probability that this person chose each option. "
                'Return only JSON of the form {"answers": [{"item": 1, "probabilities": [p1, p2, ...]}, ...]} with one entry per question, '
                "the probabilities in the order of the options, each list summing to 1.\n\n" + g.SPEND + "\n\n" + "\n".join(qs))
    g.prompt = prompt
_patch_prompt()


def check():
    d, lab = g.load([2021, 2022]); t = g.test_inputs(); print("cohort", len(d), "test", len(t)); print(g.prompt(t.iloc[0], lab))
    try: g.load([2024]); print("SEAL BROKEN")
    except PermissionError as e: print("seal ok:", e)


def webcompact():
    """Prompts for the first NWEB test people (sorted by id) for the ChatGPT web arm; written whole, with their sha256."""
    _, lab = g.load([2021, 2022]); t = g.test_inputs().sort_values("id").iloc[:NWEB]; g.W.mkdir(parents=True, exist_ok=True)
    P = [[str(int(r.id)), g.prompt(r, lab)] for _, r in t.iterrows()]; sha = hashlib.sha256("".join(p for _, p in P).encode()).hexdigest()
    json.dump({"P": P, "sha": sha}, open(g.W / "webprompts.json", "w")); print(len(P), sha)


def forecasts():
    d, lab = g.load([2021, 2022]); t = g.test_inputs(); Xc, Xt = g.onehot(d), g.onehot(t); F, Cs = {}, {}
    for v in g.TARGETS:
        y = d[v].to_numpy().astype(int); F.setdefault("P1", []).append(np.tile(np.bincount(y, minlength=4)[1:] / len(y), (len(t), 1)))
        p, C = g.coh_fit(Xc, y, Xt, 3); F.setdefault("COH", []).append(p); Cs[v] = C
    rng = np.random.default_rng(4444)
    for N in GRID:
        acc = [[] for _ in g.TARGETS]
        for s in range(50):
            ix = rng.choice(len(d), N, replace=False)
            for j, v in enumerate(g.TARGETS):
                y = d[v].to_numpy().astype(int)[ix]
                marg = np.tile(np.bincount(y, minlength=4)[1:] / N, (len(t), 1))
                try: acc[j].append(marg if len(np.unique(y)) < 2 else g.coh_fit(Xc[ix], y, Xt, 3, Cs=(0.03, 0.1, 0.3, 1.0))[0])
                except ValueError: acc[j].append(marg)  # a CV fold with one class at small N
        F[f"COH{N}"] = [np.mean(a, 0) for a in acc]; print("N", N, flush=True)
    C = {json.loads(l)["key"]: json.loads(l) for p in g.W.glob("cache-*.jsonl") for l in p.open()}
    web = {}
    if (g.W / "web.jsonl").exists():
        for l in (g.W / "web.jsonl").open(): q = json.loads(l); web[f"gpt-web|{q['id']}"] = {"probs": g.parse(q.get("text") or "")}
    C.update(web); gate = {}; webids = set(t.sort_values("id").id.iloc[:NWEB].astype(int))
    for m in g.MODELS + ("gpt-web",):
        P = [[] for _ in g.TARGETS]; bad = miss = 0; rows = t[t.id.astype(int).isin(webids)] if m == "gpt-web" else t
        for _, r in t.iterrows():
            q = C.get(f"{m}|{int(r.id)}"); inside = m != "gpt-web" or int(r.id) in webids
            if inside and q is None: miss += 1
            elif inside and q["probs"] is None: bad += 1
            for j in range(len(g.TARGETS)): P[j].append(np.asarray(q["probs"][j]) if q and q["probs"] else F["P1"][j][0])
        F[m] = [np.array(x) for x in P]; gate[m] = {"calls": int(len(rows)), "missing": miss, "invalid": bad, "passed": miss == 0 and bad <= .05 * len(rows)}
    F["ensemble9"] = [np.mean([F[m][j] for m in g.MODELS], 0) for j in range(len(g.TARGETS))]; gate["ensemble9"] = {"passed": all(gate[m]["passed"] for m in g.MODELS)}
    return F, gate, Cs, t


def manifest():
    F, gate, Cs, t = forecasts(); print(json.dumps(gate))
    if any(gate[m]["missing"] for m in g.MODELS + ("gpt-web",)): sys.exit("incomplete")
    np.savez_compressed(g.W / "forecasts.npz", **{f"{k}|{j}": np.asarray(v[j], np.float32) for k, v in F.items() for j in range(len(g.TARGETS))}, ids=t.id.to_numpy())
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    o = {"block": "GSS 2024 nine spending items (sealed)", "plan": "input/ideas/text-vs-cohort-plan-v3.44.md", "targets_seen": False, "n_test": int(len(t)), "gate": gate,
         "coh_C": Cs, "forecasts_sha256": sha(g.W / "forecasts.npz"), "code_sha256": {f: sha(g.HERE / f) for f in ("gss_v344.py", "gss_v333.py", "ipip5_access.py")},
         "written": time.strftime("%Y-%m-%d %H:%M:%S")}
    with g.MAN.open("x") as f: f.write(json.dumps(o, indent=1) + "\n")


def run():
    m = json.loads(g.MAN.read_text()); z = np.load(g.W / "forecasts.npz"); assert hashlib.sha256((g.W / "forecasts.npz").read_bytes()).hexdigest() == m["forecasts_sha256"]
    assert not OUT.exists(), "single run"; d24, _ = g.load([2024]); ids = z["ids"]; d24 = d24.set_index("id").loc[ids]; n = len(ids)
    Y = [d24[v].to_numpy().astype(int) for v in g.TARGETS]; J = range(len(g.TARGETS)); order = np.argsort(ids, kind="stable"); web = np.zeros(n, bool); web[order[:NWEB]] = True
    def br(name, rows=slice(None)): return np.mean([np.square(z[f"{name}|{j}"][rows] - np.eye(3)[Y[j][rows] - 1]).sum(1) for j in J], 0)
    def s(d, side=+1):
        b = d[np.random.default_rng(42).integers(len(d), size=(10000, len(d)))].mean(1)
        return {"mean": float(d.mean()), "ci95": np.quantile(b, [.025, .975]).tolist(), "p_one_sided": float((1 + ((b <= 0) if side > 0 else (b >= 0)).sum()) / 10001)}
    curve = {N: float(br(f"COH{N}").mean()) for N in GRID}; curve[2713] = float(br("COH").mean())
    curve_w = {N: float(br(f"COH{N}", web).mean()) for N in GRID}; curve_w[2713] = float(br("COH", web).mean())
    def nstar(b, cv):
        Ns = sorted(cv); B = [cv[k] for k in Ns]
        if b <= min(B): return float(max(Ns))
        if b >= B[0]: return float(Ns[0])
        for (n0, b0), (n1, b1) in zip(zip(Ns, B), zip(Ns[1:], B[1:])):
            if b1 <= b <= b0 and b0 > b1: return float(np.exp(np.log(n0) + (np.log(n1) - np.log(n0)) * (b0 - b) / (b0 - b1)))
        return float(max(Ns))
    o = {"plan": "v3.44", "status": "pre-registered, single run", "n_test": n, "curve": curve, "curve_web200": curve_w, "models": {}}
    bc = br("COH")
    for mm in g.MODELS + ("ensemble9",):
        b = br(mm); o["models"][mm] = {"brier": float(b.mean()), "minus_COH": s(b - bc), "N_star": nstar(float(b.mean()), curve), "gate": m["gate"][mm]["passed"]}
    run_ = 0.0
    for k, mm in enumerate(sorted(g.MODELS, key=lambda x: o["models"][x]["minus_COH"]["p_one_sided"])):
        c = o["models"][mm]["minus_COH"]; run_ = max(run_, min(1, (9 - k) * c["p_one_sided"])); c["p_holm"] = run_; lo, hi = c["ci95"]
        c["verdict"] = "not tested" if not o["models"][mm]["gate"] else "COH ahead" if lo > 0 and run_ < .05 else "model ahead" if hi < 0 else "not distinguished"
    o["H48"] = sum(o["models"][mm]["minus_COH"]["verdict"] == "COH ahead" for mm in g.MODELS)
    ns = {mm: o["models"][mm]["N_star"] for mm in g.MODELS}; o["H49_count_le50"] = sum(v <= 50 for v in ns.values())
    anes = {k: v["N_star"] for k, v in json.load(open(g.HERE / "anes-worth.json"))["models"].items()}; num = lambda x: 20.0 if x == "<=20" else 969.0 if x == ">=969" else float(x)
    a_ = np.array([num(anes[mm]) for mm in g.MODELS]); b_ = np.array([ns[mm] for mm in g.MODELS]); rk = lambda x: np.argsort(np.argsort(x))
    o["H50_spearman"] = float(np.corrcoef(rk(a_), rk(b_))[0, 1])
    bw = br("gpt-web", web); o["gpt_web"] = {"brier": float(bw.mean()), "COH_same": float(br("COH", web).mean()), "minus_COH": s(bw - br("COH", web)), "N_star": nstar(float(bw.mean()), curve_w), "gate": m["gate"]["gpt-web"]}
    OUT.write_text(json.dumps(o, indent=1) + "\n"); print(json.dumps({k: o[k] for k in ("curve", "H48", "H49_count_le50", "H50_spearman")}, indent=1))
    print({mm: (round(v["brier"], 4), round(v["minus_COH"]["mean"], 4), v["minus_COH"].get("verdict"), round(v["N_star"])) for mm, v in o["models"].items()}); print("GPT", o["gpt_web"])


if __name__ == "__main__":
    c = sys.argv[1]; g.collect(int(sys.argv[2]), int(sys.argv[3])) if c == "collect" else {"check": check, "webcompact": webcompact, "manifest": manifest, "run": run}[c]()
