"""v3.54: sealed test of multilevel (domain -> facet -> item) rectification on IPIP-NEO (Johnson, OSF tbmh5), 120-item subset (4 items per facet).
For each of the 30 facets, the two items with the lowest IPIP-NEO-120 numbers are the HISTORY shown to the model; the other two are TARGETS.
check | collect SHARD SHARDS | manifest | run   (plan: input/ideas/text-vs-cohort-plan-v3.54.md)"""
import hashlib, json, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[3]; D = ROOT / "work/ipipneo"; W = ROOT / "work/ipipneo/v354"
MAN = HERE / "ipipneo-v354-manifest.json"; OUT = HERE / "ipipneo-v354-results.json"
MODELS = ("qwen3.5-397b", "deepseek-v4-flash", "glm-5.2", "gemma-4-31b-it", "qwen3.8-27b", "glm-5.3-flash", "gemma-4-26b-a4b-it",
          "nemotron-SEA-LION-v4.8-120b-a12b", "qwen-SEA-LION-v5-397b-a17b-plus")
LAB = ["Very Inaccurate", "Moderately Inaccurate", "Neither Accurate nor Inaccurate", "Moderately Accurate", "Very Accurate"]
NTEST, NCAL = 800, 400
K = pd.read_excel(D / "IPIP-NEO-ItemKey.xls"); K = K[K["Short#"].notna()].copy(); K["full"] = K["Full#"].astype(int); K["short"] = K["Short#"].astype(int)
K["rev"] = K["Sign"].str.startswith("-"); K["domain"] = K["Key"].str[0]; K = K.sort_values(["Key", "short"])
HIST = K.groupby("Key").head(2); TGT = K.groupby("Key").tail(2); TGT = TGT.sort_values("short").reset_index(drop=True); HIST = HIST.sort_values("short").reset_index(drop=True)
def _read():
    """Raw responses (1 Very Inaccurate ... 5 Very Accurate) for complete records on the 120 items; reverse-keyed items are un-recoded."""
    cols = K["full"].to_numpy() - 1; rev = dict(zip(K["full"], K["rev"])); rows = []
    with open(D / "IPIP300.dat", "rb") as f:
        for line in f:
            s = line.decode("latin-1").rstrip("\n")
            if len(s) < 333: continue
            a = np.frombuffer(s[33:333].encode(), dtype=np.uint8).astype(int) - 48
            v = a[cols]
            if ((v >= 1) & (v <= 5)).all(): rows.append([int(s[0:6])] + v.tolist())
    d = pd.DataFrame(rows, columns=["case"] + [f"I{x}" for x in K["full"]])
    for x in K["full"]:
        if rev[x]: d[f"I{x}"] = 6 - d[f"I{x}"]
    return d
def split():
    d = _read(); perm = np.random.default_rng(5454).permutation(len(d)); return d, np.sort(perm[:NTEST]), np.sort(perm[NTEST:NTEST + NCAL])
def committed():
    import ipip5_access as ac
    return ac.predictions_committed(MAN)
def people():
    """Histories of test and calibration people (inputs only)."""
    d, te, ca = split(); h = ["case"] + [f"I{x}" for x in HIST["full"]]
    return d.iloc[te][h].reset_index(drop=True), d.iloc[ca][h].reset_index(drop=True)
def targets(which):
    if which == "test" and not committed(): raise PermissionError("IPIP-NEO test targets stay closed until the v3.54 manifest is committed")
    d, te, ca = split(); ix = te if which == "test" else ca
    return d.iloc[ix][["case"] + [f"I{x}" for x in TGT["full"]]].reset_index(drop=True)
def prompt(r):
    hist = "\n".join(f'- "{it}": {LAB[int(r[f"I{x}"]) - 1]}' for x, it in zip(HIST["full"], HIST["Item"]))
    qs = "\n".join(f'{k + 1}. "{it}"' for k, it in enumerate(TGT["Item"]))
    return ("An adult described themselves on a personality questionnaire. For each statement they chose how accurately it describes them "
            "(Very Inaccurate, Moderately Inaccurate, Neither Accurate nor Inaccurate, Moderately Accurate, Very Accurate). Their answers:\n\n"
            f"{hist}\n\nFor each numbered statement below, estimate the probability that this person chose each of the five options, in the order "
            "Very Inaccurate, Moderately Inaccurate, Neither Accurate nor Inaccurate, Moderately Accurate, Very Accurate. "
            'Return only JSON of the form {"answers": [{"item": 1, "probabilities": [p1, p2, p3, p4, p5]}, ...]} with one entry per statement.\n\n' + qs)
def parse(text):
    try:
        A = json.loads(text[text.index("{"):text.rindex("}") + 1])["answers"]; P = []
        for k in range(len(TGT)):
            e = [x for x in A if int(x["item"]) == k + 1][0]; p = np.clip(np.asarray(e["probabilities"], float), 0, None)
            if len(p) != 5 or p.sum() <= 0: return None
            P.append((p / p.sum()).tolist())
        return P
    except Exception: return None
def check():
    te, ca = people(); print("test", len(te), "cal", len(ca), "hist items", len(HIST), "targets", len(TGT)); print(prompt(te.iloc[0])[:1500])
    try: targets("test"); print("SEAL BROKEN")
    except PermissionError: print("seal ok")
def collect(shard, shards):
    import adaption
    te, ca = people(); W.mkdir(parents=True, exist_ok=True); cl = adaption.Adaption(max_retries=0, timeout=300)
    done = {json.loads(l)["key"] for p in W.glob("cache-*.jsonl") for l in p.open()}
    J = [(f"{m}|{g}|{int(r.case)}", m, prompt(r)) for g, df in (("test", te), ("cal", ca)) for _, r in df.iterrows() for m in MODELS]
    J = [j for j in J if int(hashlib.sha256(j[0].encode()).hexdigest(), 16) % shards == shard and j[0] not in done]; lock, last = threading.Lock(), [0.0]; out = W / f"cache-{shard}.jsonl"
    print(len(J), "jobs", flush=True)
    def one(j):
        key, m, p = j; rec = {"key": key, "probs": None}; err = ""
        for seed in (0, 1, 2):
            q = None
            for k in range(30):
                with lock: w = max(0, last[0] + 1.0 - time.time()); last[0] = time.time() + w
                time.sleep(w)
                try: q = cl.chat.completions.create(model=m, messages=[{"role": "user", "content": p}], temperature=0, seed=seed, max_tokens=4000, response_format={"type": "json_object"}, reasoning_effort="none", store=False); break
                except Exception as ex: err = repr(ex)[:140]; time.sleep(min(60, 3 * 2 ** min(k, 5)))
            if q is None: print(key, err, flush=True); return
            r_ = parse(q.choices[0].message.content or "")
            if r_ is not None: rec["probs"] = r_; break
        with lock, out.open("a") as f: f.write(json.dumps(rec) + "\n")
    with ThreadPoolExecutor(16) as ex: list(ex.map(one, J))
    print("finished", flush=True)
def manifest():
    te, ca = people(); C = {json.loads(l)["key"]: json.loads(l) for p in W.glob("cache-*.jsonl") for l in p.open()}; F = {}; gate = {}; flat = np.full(5, 0.2)
    for g, df in (("test", te), ("cal", ca)):
        for m in MODELS:
            miss = bad = 0; P = []
            for _, r in df.iterrows():
                q = C.get(f"{m}|{g}|{int(r.case)}"); miss += q is None; bad += bool(q) and q["probs"] is None
                P.append(np.asarray(q["probs"]) if q and q["probs"] else np.tile(flat, (len(TGT), 1)))
            F[f"{m}|{g}"] = np.array(P); gate[f"{m}|{g}"] = {"missing": int(miss), "invalid": int(bad), "passed": miss == 0 and bad <= .05 * len(df)}
        F[f"ensemble9|{g}"] = np.mean([F[f"{m}|{g}"] for m in MODELS], 0)
    print(json.dumps(gate))
    if any(x["missing"] for x in gate.values()): sys.exit("incomplete")
    np.savez_compressed(W / "forecasts.npz", **{k: v.astype(np.float32) for k, v in F.items()}, test_case=te.case.to_numpy(), cal_case=ca.case.to_numpy())
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    o = {"block": "IPIP-NEO-120 subset, multilevel rectification (sealed)", "plan": "input/ideas/text-vs-cohort-plan-v3.54.md", "targets_seen": False, "gate": gate,
         "forecasts_sha256": sha(W / "forecasts.npz"), "code_sha256": {f: sha(HERE / f) for f in ("ipipneo_v354.py", "ipip5_access.py")}, "data_sha256": sha(D / "IPIP300.dat"), "written": time.strftime("%Y-%m-%d %H:%M:%S")}
    with MAN.open("x") as f: f.write(json.dumps(o, indent=1) + "\n")
def run():
    m_ = json.loads(MAN.read_text()); z = np.load(W / "forecasts.npz"); assert hashlib.sha256((W / "forecasts.npz").read_bytes()).hexdigest() == m_["forecasts_sha256"]; assert not OUT.exists(), "single run"
    te, ca = people(); Yt = targets("test").iloc[:, 1:].to_numpy(float); Yc = targets("cal").iloc[:, 1:].to_numpy(float)
    assert (targets("test").case.to_numpy() == z["test_case"]).all()
    res = analyse({mm: z[f"{mm}|test"] for mm in (*MODELS, "ensemble9")}, {mm: z[f"{mm}|cal"] for mm in (*MODELS, "ensemble9")}, Yt, Yc, te.iloc[:, 1:].to_numpy(float), ca.iloc[:, 1:].to_numpy(float))
    res |= {"plan": "v3.54", "status": "pre-registered, single run", "n_test": len(te)}
    OUT.write_text(json.dumps(res, indent=1, default=float) + "\n"); print(json.dumps({k: res[k] for k in ("H71", "H72", "H73")}, indent=1))
    for mm, r in res["models"].items(): print(mm, round(r["mse_none"], 4), {k: round(v, 4) for k, v in r["100"].items() if isinstance(v, float)})
def analyse(PT, PC, Yt, Yc, Ht, Hc):
    """Pure analysis used by run() and by the calibration-only smoke test."""
    T = len(TGT); dom = TGT["domain"].to_numpy(); fac = TGT["Key"].to_numpy(); sib = np.array([np.where((fac == fac[i]) & (np.arange(T) != i))[0][0] for i in range(T)])
    hk = HIST["Key"].to_numpy()
    ev = lambda P: (P * np.arange(1, 6)).sum(-1)
    # facet-score rival: the person's mean on the two history items of the same facet (raw scale, keyed direction), flipped for reverse-keyed targets
    hk_rev = HIST["rev"].to_numpy(); trev = TGT["rev"].to_numpy()
    def fscore(H):
        Hk = np.where(hk_rev, 6 - H, H); f_ = np.stack([Hk[:, hk == fac[i]].mean(1) for i in range(T)], 1); return np.where(trev, 6 - f_, f_)
    fs, fs_cal = fscore(Ht), fscore(Hc)
    def corr(Rc, kind):
        """Leave-one-item-out correction for every target item from calibration residuals Rc (people x items)."""
        mu = Rc.mean(0); out = np.zeros(T)
        for i in range(T):
            o = np.arange(T) != i
            g = mu[o].mean(); d_ = mu[o & (dom == dom[i])].mean(); f_ = mu[sib[i]]
            if kind == "none": out[i] = 0
            elif kind == "global": out[i] = g
            elif kind == "domain": out[i] = d_
            elif kind == "facet": out[i] = f_
            elif kind == "multilevel":
                se2 = Rc[:, o].var(0, ddof=1).mean() / len(Rc)                                  # sampling variance of one item's mean residual
                dm = np.array([mu[o & (dom == x)].mean() for x in np.unique(dom)]); tau_d = max(dm.var(ddof=1) - se2 / max(o.sum() / 5, 1), 0)
                fm = mu[o & (dom == dom[i])]; tau_f = max(fm.var(ddof=1) - se2, 0)                # spread of item residual means within the domain
                n_d = (o & (dom == dom[i])).sum(); w_d = tau_d / (tau_d + se2 / n_d) if tau_d > 0 else 0.0; w_f = tau_f / (tau_f + se2) if tau_f > 0 else 0.0
                base = g + w_d * (d_ - g); out[i] = base + w_f * (f_ - base)
        return out
    def pp(pred): return ((pred - Yt) ** 2).mean(1)
    def boot(d):
        rb = np.random.default_rng(42).integers(len(d), size=(10000, len(d))); return [float(d.mean()), *np.quantile(d[rb].mean(1), [.025, .975]).tolist()]
    rng = np.random.default_rng(5454); res = {"models": {}}; nT, nC = len(Yt), len(Yc)
    KINDS = ("none", "global", "domain", "facet", "multilevel")
    for mm in PT:
        Et, Ec = ev(PT[mm]), ev(PC[mm]); r = {"mse_none": float(pp(Et).mean())}; L = {N: {k: np.zeros(nT) for k in KINDS} for N in (50, 100, 200)}; LR = {N: np.zeros(nT) for N in (50, 100, 200)}
        for N in (50, 100, 200):
            for s in range(40):
                ix = rng.choice(nC, N, replace=False); Rc = Yc[ix] - Ec[ix]
                for k in KINDS: L[N][k] += pp(Et + corr(Rc, k)) / 40
                # rival: the person's facet score, shifted per item by the N people's mean (answer - facet score) on the SIBLING item of the facet
                LR[N] += pp(fs + np.array([(Yc[ix, sib[i]] - fs_cal[ix, sib[i]]).mean() for i in range(T)])) / 40
            r[str(N)] = {k: float(L[N][k].mean()) for k in KINDS} | {"facet_score_rival": float(LR[N].mean())}
            r[str(N)]["facet_minus_global"] = boot(L[N]["facet"] - L[N]["global"]); r[str(N)]["multilevel_minus_none"] = boot(L[N]["multilevel"] - L[N]["none"])
            r[str(N)]["multilevel_minus_best_single"] = float(L[N]["multilevel"].mean() - min(L[N][k].mean() for k in ("global", "domain", "facet")))
            r[str(N)]["multilevel_minus_rival"] = boot(L[N]["multilevel"] - LR[N])
        res["models"][mm] = r
    nine = MODELS; R = res["models"]
    res["H71"] = {"count": int(sum(R[x]["100"]["facet_minus_global"][2] < 0 for x in nine))}; res["H71"]["verdict"] = "confirmed" if res["H71"]["count"] >= 7 else "refuted"
    c72 = sum((R[x]["100"]["multilevel_minus_best_single"] <= 0.005) and (R[x]["100"]["multilevel_minus_none"][2] < 0) for x in nine)
    res["H72"] = {"count": int(c72), "verdict": "confirmed" if c72 >= 7 else "refuted"}
    res["H73"] = {"ensemble": R["ensemble9"]["100"]["multilevel_minus_rival"], "verdict": "confirmed" if R["ensemble9"]["100"]["multilevel_minus_rival"][2] < 0 else "refuted"}
    return res

if __name__ == "__main__":
    c_ = sys.argv[1]
    if c_ == "collect": collect(int(sys.argv[2]), int(sys.argv[3]))
    elif c_ == "smoke":
        # calibration people only: first 200 as pseudo-test, last 200 as pseudo-calibration; no test target is read
        _, ca = people(); C = {json.loads(l)["key"]: json.loads(l) for p in W.glob("cache-*.jsonl") for l in p.open()}; Yc = targets("cal").iloc[:, 1:].to_numpy(float); H = ca.iloc[:, 1:].to_numpy(float)
        P = {m: np.array([np.asarray(C[f"{m}|cal|{int(r.case)}"]["probs"]) if C.get(f"{m}|cal|{int(r.case)}", {}).get("probs") else np.full((len(TGT), 5), .2) for _, r in ca.iterrows()]) for m in MODELS}
        P["ensemble9"] = np.mean([P[m] for m in MODELS], 0)
        r = analyse({m: v[:200] for m, v in P.items()}, {m: v[200:] for m, v in P.items()}, Yc[:200], Yc[200:], H[:200], H[200:])
        print("SMOKE (calibration only)", json.dumps({k: r[k] for k in ("H71", "H72", "H73")})); print({m: {k: round(v, 3) for k, v in x["100"].items() if isinstance(v, float)} for m, x in list(r["models"].items())[:2]})
    else: {"check": check, "manifest": manifest, "run": run}[c_]()
