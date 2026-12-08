"""v3.25: means prompt and Gemma as extra predictor on reserve rows 800-1599.
collect SHARD SHARDS | manifest | run | selftest (mechanics on the already open reserve rows 0-799)"""
import hashlib, json, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import ipip5_access as ac
import adapter_identity_r5 as r5
from adapter_identity_ipip import load_ipip

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]; ARCH = ROOT / "work/adapter-evidence/ipip50.zip"; W = ROOT / "work/reserve2"
MAN = HERE / "ipip5-reserve2-predictions-manifest.json"
MODELS = ("qwen3.5-397b", "deepseek-v4-flash", "glm-5.2", "gemma-4-31b-it"); G = "gemma-4-31b-it"
A0, A1, NT, NR = 800, 1600, 400, 800
T = np.asarray(ac.TARGET); D = np.arange(1, 6); ALPH = np.array([1, 3, 10, 30, 100, 300, 1000, 3000.])


def rows():
    idx, drawn, el = ac.select_ipip5_rows(ARCH); ac.verify_selection(ARCH, idx, drawn, el)
    r = np.asarray(idx[ac.TEST_ROWS + A0:ac.TEST_ROWS + A1], dtype=np.int64)
    assert len(r) == NR and not set(r.tolist()) & set(np.asarray(idx[:ac.TEST_ROWS + A0]).tolist())
    return r


def inputs():
    x = np.full((NR, 50), np.nan); x[:, ac.HISTORY] = ac._read_answers(ARCH, rows(), ac.HISTORY); return x


def targets():
    if not ac.predictions_committed(MAN):
        raise PermissionError("reserve2 targets stay closed until the predictions manifest is committed")
    return ac._read_answers(ARCH, rows(), ac.TARGET).astype(float)


def cohort():
    train, _, st, hist, *_ = load_ipip(ARCH, offset=10800)
    return train, st, [np.asarray(h[0]) for h in hist]


def means_prompt(st, cols, ans, m):
    ins = r5.INSTRUCTION.replace("For each numbered target", "The number in brackets is the average rating of the statement among 2,000 "
                                 "other respondents. For each numbered target", 1)
    assert ins != r5.INSTRUCTION
    h = "\n".join(f"- {r5.clean(st[c])} [average {m[c]:.2f}] → {int(ans[c])}" for c in cols)
    t = "\n".join(f"{k + 1}. {r5.clean(st[c])} [average {m[c]:.2f}]" for k, c in enumerate(T))
    return f"{ins}\n\nThis person's ratings:\n{h}\n\nTarget statements:\n{t}"


def jobs():
    train, st, H = cohort(); m = train.mean(0); x = inputs(); J = []
    for h, cols in enumerate(H):
        for i in range(NR):
            J += [(f"M|{mm}|res|{i}|{h}", mm, means_prompt(st, cols, x[i], m)) for mm in MODELS]
            J.append((f"B|{G}|res|{i}|{h}", G, r5.build_prompt(st, cols, x[i])))
        for i in range(NT):
            J += [(f"M|{mm}|tr|{i}|{h}", mm, means_prompt(st, cols, train[i], m)) for mm in MODELS]
    return J


def cache():
    C = {}
    for p in sorted(W.glob("cache-*.jsonl")):
        for l in p.open():
            r = json.loads(l); C[r["key"]] = r
    return C


def collect(shard, shards):
    import adaption
    cl = adaption.Adaption(max_retries=0, timeout=180); W.mkdir(parents=True, exist_ok=True); done = cache()
    J = [j for j in jobs() if int(hashlib.sha256(j[0].encode()).hexdigest(), 16) % shards == shard and j[0] not in done]
    lock, last, out = threading.Lock(), [0.0], W / f"cache-{shard}.jsonl"
    print(len(J), "jobs", flush=True)

    def one(j):
        key, model, prompt = j; rec = {"key": key, "probs": None, "tries": 0, "prompt_sha": hashlib.sha256(prompt.encode()).hexdigest()[:16]}
        for seed in (0, 1, 2):
            r = None
            for k in range(40):
                with lock:
                    w = max(0.0, last[0] + 2.7 - time.time()); last[0] = time.time() + w
                time.sleep(w)
                try:
                    r = cl.chat.completions.create(model=model, messages=[{"role": "user", "content": prompt}], temperature=0, seed=seed,
                                                   max_tokens=1500, response_format={"type": "json_object"}, reasoning_effort="none", store=False)
                    break
                except Exception as e:
                    err = repr(e)[:160]; time.sleep(min(60, 3 * 2 ** min(k, 5)))
            if r is None:
                print(key, err, flush=True); return
            rec["tries"] += 1; p = r5.parse(r.choices[0].message.content or "")
            if p is not None:
                rec["probs"] = np.asarray(p).round(6).tolist(); break
        with lock, out.open("a") as f:
            f.write(json.dumps(rec) + "\n")
    with ThreadPoolExecutor(16) as ex:
        list(ex.map(one, J))
    print("finished", flush=True)


def arr(C, arm, m, split, n, p1):
    f = np.zeros((2, n, 10)); bad = miss = 0
    for h in range(2):
        for i in range(n):
            r = C.get(f"{arm}|{m}|{split}|{i}|{h}")
            if r is None: miss += 1; f[h, i] = p1
            elif r["probs"] is None: bad += 1; f[h, i] = p1
            else: f[h, i] = np.asarray(r["probs"]) @ D
    return f, bad, miss


def all_arrays():
    C = cache(); p1 = cohort()[0][:, T].mean(0); F, gate = {}, {}
    for arm, m, s, n in [("M", m, s, n) for m in MODELS for s, n in (("tr", NT), ("res", NR))] + [("B", G, "res", NR)]:
        F[f"{arm}|{m}|{s}"], b, miss = arr(C, arm, m, s, n, p1); gate[f"{arm}|{m}|{s}"] = {"calls": 2 * n, "missing": miss, "invalid": b, "passed": miss == 0 and b <= .05 * 2 * n}
    return F, gate


def manifest():
    F, gate = all_arrays()
    if any(g["missing"] for g in gate.values()): sys.exit("incomplete: " + json.dumps(gate))
    np.savez_compressed(W / "arrays.npz", **F)
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    o = {"block": "IPIP-5 reserve rows 800-1599", "plan": "input/ideas/text-vs-cohort-plan-v3.25.md", "targets_seen": False, "index_sha256": ac.index_digest(rows()),
         "gate": gate, "arrays_sha256": sha(W / "arrays.npz"), "code_sha256": {f: sha(HERE / f) for f in ("reserve2.py", "adapter_identity_r5.py", "ipip5_access.py")},
         "written": time.strftime("%Y-%m-%d %H:%M:%S")}
    with MAN.open("x") as f: f.write(json.dumps(o, indent=1) + "\n")
    print(json.dumps(gate, indent=1))


def ridge(Xf, yf, Xt, al):
    m, s = Xf.mean(0), Xf.std(0); s = np.where(s > 0, s, 1); ym = yf.mean(0)
    U, d, V = np.linalg.svd((Xf - m) / s, full_matrices=False); P, Z = U.T @ (yf - ym), (Xt - m) / s @ V.T
    return [ym + Z @ ((d / (d**2 + a))[:, None] * P) for a in al]


def tuned(Xf, yf, Xt, f):
    e = np.zeros(len(ALPH))
    for k in range(5):
        for i, p in enumerate(ridge(Xf[f != k], yf[f != k], Xf[f == k], ALPH)): e[i] += np.square(p - yf[f == k]).sum()
    return ridge(Xf, yf, Xt, [ALPH[e.argmin()]])[0]


def extra(train, x, y, H, tr, te, n, S=200):
    """Person x draw losses: tuned ridge alone and with the model's ten forecasts; same people, same folds."""
    rng = np.random.default_rng(2613); S = S if n < NT else 1; L = np.zeros((2, S, len(y))); Y = train[:, T].astype(float)
    for s in range(S):
        ix = rng.choice(NT, n, replace=False); f = rng.permutation(n) % 5
        for h, c in enumerate(H):
            a, b = train[ix][:, c].astype(float), x[:, c]
            L[0, s] += np.square(tuned(a, Y[ix], b, f) - y).mean(1) / 2
            L[1, s] += np.square(tuned(np.c_[a, tr[h][ix]], Y[ix], np.c_[b, te[h]], f) - y).mean(1) / 2
    d = L[1] - L[0]; r = np.random.default_rng(42); B = []
    for _ in range(2000):
        w = np.bincount(r.integers(len(y), size=len(y)), minlength=len(y)) / len(y); B.append((d[r.integers(S, size=S)] @ w).mean())
    return {"N": n, "mse_ridge": float(L[0].mean()), "mse_ridge_plus_model": float(L[1].mean()), "delta": float(d.mean()), "ci95": np.quantile(B, [.025, .975]).tolist()}


def base_train():
    p1 = cohort()[0][:, T].mean(0); C = {(r := json.loads(l))["key"]: r for l in (ROOT / f"work/r5/train-{G}.jsonl").open()}
    f = np.zeros((2, NT, 10))
    for h in range(2):
        for i in range(NT):
            p = C[f"{100000 + i}|h{h}|real"]["probs"]; f[h, i] = p1 if p is None else np.asarray(p) @ D
    return f


def analyse(x, y, F, gate):
    train, st, H = cohort(); Y = train[:, T].astype(float); p1 = Y.mean(0); n = len(y); pm = lambda f: np.mean([np.square(f[h] - y).mean(1) for h in range(2)], 0)
    dr = np.random.default_rng(42).integers(n, size=(10000, n))
    def s(d):
        b = d[dr].mean(1); return {"mean": float(d.mean()), "ci95": np.quantile(b, [.025, .975]).tolist(), "p_less0": float((1 + (b >= 0).sum()) / 10001)}
    fold = np.random.default_rng(0).permutation(2000) % 5
    cv = pm([tuned(train[:, c].astype(float), Y, x[:, c], fold) for c in H]); m1 = pm([p1, p1]); p30 = pm([ridge(train[:, c].astype(float), Y, x[:, c], [30.])[0] for c in H])
    o = {"n_people": n, "mse": {"P1": float(m1.mean()), "P4": float(p30.mean()), "P4-CV": float(cv.mean())}, "models": {}}
    for m in MODELS:
        f = F[f"M|{m}|res"]; e = pm(f); bias = np.mean([f[h].mean(0) - y.mean(0) for h in range(2)], 0)
        r = {"mse": float(e.mean()), "H19_minus_P1": s(e - m1), "H20_minus_P4CV": s(e - cv), "mean_squared_item_bias": float(np.square(bias).mean()),
             "extra_predictor_M": [extra(train, x, y, H, F[f"M|{m}|tr"], f, k) for k in (50, 100, 200, 400)], "gate_passed": gate[f"M|{m}|res"]["passed"] and gate[f"M|{m}|tr"]["passed"]}
        lo, hi = r["H20_minus_P4CV"]["ci95"]; r["H20"] = "ridge ahead" if lo > 0 else "model ahead" if hi < 0 else "not distinguished"
        o["models"][m] = r
    ps = sorted(MODELS, key=lambda m: o["models"][m]["H19_minus_P1"]["p_less0"]); run = 0.0
    for k, m in enumerate(ps):
        q = o["models"][m]; run = max(run, min(1, (4 - k) * q["H19_minus_P1"]["p_less0"])); lo, hi = q["H19_minus_P1"]["ci95"]; q["H19_p_holm"] = run
        q["H19"] = "not tested" if not q["gate_passed"] else "confirmed" if hi < 0 and run < .05 else "refuted" if lo > 0 else "insufficient precision"
    b = F[f"B|{G}|res"]; e = pm(b); o["gemma_B"] = {"mse": float(e.mean()), "minus_P4CV": s(e - cv), "M_minus_B": s(pm(F[f"M|{G}|res"]) - e)}
    o["extra_predictor_B"] = [extra(train, x, y, H, base_train(), b, k) for k in (50, 100, 200, 400)]
    lo, hi = o["extra_predictor_B"][0]["ci95"]; o["H21"] = "confirmed" if hi < 0 else "refuted" if lo > 0 else "insufficient precision"
    return o


def run():
    m = json.loads(MAN.read_text()); assert hashlib.sha256((W / "arrays.npz").read_bytes()).hexdigest() == m["arrays_sha256"]
    out = HERE / "reserve2-results.json"; assert not out.exists(), "single run"
    y = targets(); z = np.load(W / "arrays.npz"); o = analyse(inputs(), y, {k: z[k] for k in z.files}, m["gate"])
    o = {"plan": "v3.25", "status": "pre-registered, single run", "code_equals_manifest": hashlib.sha256(Path(__file__).read_bytes()).hexdigest() == m["code_sha256"]["reserve2.py"], **o}
    out.write_text(json.dumps(o, indent=1) + "\n"); print(json.dumps(o, indent=1))


def selftest():
    """Open rows 0-799 with the published Gemma forecasts in every slot: checks code, not a result."""
    z = np.load(ROOT / "work/ipip5/r5arr-base-gemma-reserve.npz"); b = np.moveaxis(z["expect"][:, :, 0], 1, 0); bt = base_train()
    x = ac.load_reserve_inputs(ARCH)[0]; y = ac.load_reserve_targets(ARCH).astype(float)
    F = {f"M|{m}|res": b for m in MODELS} | {f"M|{m}|tr": bt for m in MODELS} | {f"B|{G}|res": b}
    o = analyse(x, y, F, {k: {"passed": True} for k in F}); print(json.dumps({"mse": o["mse"], "gemma": o["gemma_B"], "B": o["extra_predictor_B"], "H19_mock": o["models"][G]["H19"], "H21_mock": o["H21"]}, indent=1))
    try: targets(); print("SEAL BROKEN")
    except PermissionError as e: print("seal ok:", e)


if __name__ == "__main__":
    c = sys.argv[1]
    collect(int(sys.argv[2]), int(sys.argv[3])) if c == "collect" else {"manifest": manifest, "run": run, "selftest": selftest}[c]()
