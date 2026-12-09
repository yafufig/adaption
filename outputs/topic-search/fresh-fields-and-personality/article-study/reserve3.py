"""v3.26: anchored means prompt, without and with reasoning, on reserve rows 1600-2399.
collect SHARD SHARDS | manifest | run | selftest (mechanics on the already open reserve rows 0-799)"""
import hashlib, json, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import reserve2 as r
import adapter_identity_r5 as r5

r.A0, r.A1, r.W = 1600, 2400, r.ROOT / "work/reserve3"; r.MAN = r.HERE / "ipip5-reserve3-predictions-manifest.json"
OUT = r.HERE / "reserve3-results.json"
ARMS = {"A": (r.MODELS, 800, "none", 1500), "R": (("qwen3.5-397b", "glm-5.2", "gemma-4-31b-it"), 400, "low", 24000)}
ANCHOR = ("The number in brackets is the average rating of the statement among 2,000 other respondents. For someone you know nothing about, "
          "this average is the best forecast. Start from it: the mean of your probabilities should equal the average unless this person's "
          "ratings give a reason to move, and then move only as far as they justify. For each numbered target")


def prompt(st, cols, ans, m):
    old = "The number in brackets is the average rating of the statement among 2,000 other respondents. For each numbered target"
    p = r.means_prompt(st, cols, ans, m); assert p.count(old) == 1; return p.replace(old, ANCHOR)


def jobs():
    train, st, H = r.cohort(); m = train.mean(0); x = r.inputs(); J = []
    for arm, (models, n, _, _) in ARMS.items():
        for h, cols in enumerate(H):
            for i in range(n):
                p = prompt(st, cols, x[i], m); J += [(f"{arm}|{mm}|res|{i}|{h}", arm, mm, p) for mm in models]
    return sorted(J, key=lambda j: hashlib.sha256(j[0].encode()).hexdigest())


def collect(shard, shards):
    import adaption
    cl = adaption.Adaption(max_retries=0, timeout=400); r.W.mkdir(parents=True, exist_ok=True); done = r.cache()
    J = [j for j in jobs() if int(hashlib.sha256(j[0].encode()).hexdigest(), 16) % shards == shard and j[0] not in done]
    lock, last, out = threading.Lock(), [0.0], r.W / f"cache-{shard}.jsonl"; print(len(J), "jobs", flush=True)

    def one(j):
        key, arm, model, p = j; eff, mt = ARMS[arm][2:]; rec = {"key": key, "probs": None, "tries": 0, "finish": [], "tokens": []}
        for seed in (0, 1, 2):
            a = None
            for k in range(40):
                with lock:
                    w = max(0.0, last[0] + 2.7 - time.time()); last[0] = time.time() + w
                time.sleep(w)
                try:
                    a = cl.chat.completions.create(model=model, messages=[{"role": "user", "content": p}], temperature=0, seed=seed, max_tokens=mt,
                                                   response_format={"type": "json_object"}, reasoning_effort=eff, store=False); break
                except Exception as e:
                    err = repr(e)[:160]; time.sleep(min(60, 3 * 2 ** min(k, 5)))
            if a is None: print(key, err, flush=True); return
            rec["tries"] += 1; rec["finish"].append(a.choices[0].finish_reason); rec["tokens"].append(getattr(a.usage, "completion_tokens", None))
            q = r5.parse(a.choices[0].message.content or "")
            if q is not None: rec["probs"] = np.asarray(q).round(6).tolist(); break
        with lock, out.open("a") as f: f.write(json.dumps(rec) + "\n")
    with ThreadPoolExecutor(32) as ex: list(ex.map(one, J))
    print("finished", flush=True)


def manifest():
    C = r.cache(); p1 = r.cohort()[0][:, r.T].mean(0); F, gate = {}, {}
    for arm, (models, n, _, _) in ARMS.items():
        for m in models:
            k = f"{arm}|{m}"; F[k], b, miss = r.arr(C, arm, m, "res", n, p1)
            gate[k] = {"calls": 2 * n, "missing": miss, "invalid": b, "passed": miss == 0 and b <= .05 * 2 * n}
    print(json.dumps(gate, indent=1))
    if any(g["missing"] for g in gate.values()): sys.exit("incomplete")
    np.savez_compressed(r.W / "arrays.npz", **F); sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    o = {"block": "IPIP-5 reserve rows 1600-2399", "plan": "input/ideas/text-vs-cohort-plan-v3.26.md", "targets_seen": False, "index_sha256": r.ac.index_digest(r.rows()),
         "gate": gate, "arrays_sha256": sha(r.W / "arrays.npz"), "code_sha256": {f: sha(r.HERE / f) for f in ("reserve3.py", "reserve2.py", "adapter_identity_r5.py", "ipip5_access.py")},
         "written": time.strftime("%Y-%m-%d %H:%M:%S")}
    with r.MAN.open("x") as f: f.write(json.dumps(o, indent=1) + "\n")


def analyse(x, y, F, gate):
    train, st, H = r.cohort(); Y = train[:, r.T].astype(float); p1 = Y.mean(0); fold = np.random.default_rng(0).permutation(2000) % 5
    cvf = np.array([r.tuned(train[:, c].astype(float), Y, x[:, c], fold) for c in H]); o = {"arms": {}}
    for arm, (models, n, _, _) in ARMS.items():
        yy = y[:n]; pm = lambda f: np.square(f[:, :n] - yy).mean((0, 2)); e1, cv = pm(np.broadcast_to(p1, cvf.shape)), pm(cvf)
        dr = np.random.default_rng(42).integers(n, size=(10000, n)); q = {"n_people": n, "mse_P1": float(e1.mean()), "mse_P4CV": float(cv.mean()), "models": {}}
        def s(d):
            b = d[dr].mean(1); return {"mean": float(d.mean()), "ci95": np.quantile(b, [.025, .975]).tolist(), "p_less0": float((1 + (b >= 0).sum()) / 10001)}
        for m in models:
            f = F[f"{arm}|{m}"]; e = pm(f); g = f[:, :n].mean((0, 1)) - p1
            v = {"mse": float(e.mean()), "minus_P1": s(e - e1), "minus_P4CV": s(e - cv), "mean_abs_shift_from_printed_average": float(np.abs(g).mean()),
                 "mean_squared_item_bias": float(np.square(f[:, :n].mean(1) - yy.mean(0)).mean()), "person_sd_of_forecast": float(f[:, :n].std(1).mean()), "gate_passed": gate[f"{arm}|{m}"]["passed"]}
            lo, hi = v["minus_P4CV"]["ci95"]; v["vs_ridge"] = "ridge ahead" if lo > 0 else "model ahead" if hi < 0 else "not distinguished"; q["models"][m] = v
            if arm == "R": v["R_minus_A_same_people"] = s(e - pm(F[f"A|{m}"]))
        run = 0.0
        for k, m in enumerate(sorted(models, key=lambda m: q["models"][m]["minus_P1"]["p_less0"])):
            v = q["models"][m]; run = max(run, min(1, (len(models) - k) * v["minus_P1"]["p_less0"])); lo, hi = v["minus_P1"]["ci95"]; v["p_holm"] = run
            v["verdict"] = "not tested" if not v["gate_passed"] else "confirmed" if hi < 0 and run < .05 else "refuted" if lo > 0 else "insufficient precision"
        o["arms"][arm] = q
    return o


def run():
    m = json.loads(r.MAN.read_text()); assert hashlib.sha256((r.W / "arrays.npz").read_bytes()).hexdigest() == m["arrays_sha256"]; assert not OUT.exists(), "single run"
    same = all(hashlib.sha256((r.HERE / f).read_bytes()).hexdigest() == h for f, h in m["code_sha256"].items()); y = r.targets(); z = np.load(r.W / "arrays.npz")
    o = {"plan": "v3.26", "status": "pre-registered, single run", "code_equals_manifest": same, **analyse(r.inputs(), y, {k: z[k] for k in z.files}, m["gate"])}
    OUT.write_text(json.dumps(o, indent=1) + "\n"); print(json.dumps(o, indent=1))


def selftest():
    z = np.load(r.ROOT / "work/ipip5/r5arr-base-gemma-reserve.npz"); b = np.moveaxis(z["expect"][:, :, 0], 1, 0)
    F = {f"{a}|{m}": b[:, :v[1]] for a, v in ARMS.items() for m in v[0]}
    o = analyse(r.ac.load_reserve_inputs(r.ARCH)[0], r.ac.load_reserve_targets(r.ARCH).astype(float), F, {k: {"passed": True} for k in F})
    print(json.dumps({a: {"P1": q["mse_P1"], "CV": q["mse_P4CV"], "gemma": q["models"][r.G]} for a, q in o["arms"].items()}, indent=1))
    J = jobs(); print(len(J), len({j[0] for j in J})); train, st, H = r.cohort(); print(prompt(st, H[0], train[0], train.mean(0))[:1100])
    try: r.targets(); print("SEAL BROKEN")
    except PermissionError as e: print("seal ok:", e)


if __name__ == "__main__":
    c = sys.argv[1]; collect(int(sys.argv[2]), int(sys.argv[3])) if c == "collect" else {"manifest": manifest, "run": run, "selftest": selftest}[c]()
