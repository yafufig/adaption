"""v3.28: does the main result transfer to other target traits? Sealed reserve rows 2400-3199 (800 people).
Task AGR: history EXT+CSN (20 items) -> 10 Agreeableness items. Task EST: history CSN+OPN -> 10 Emotional-stability items.
Neither history contains either target trait, so target columns are never read before the manifest is committed.
Original R5 prompt (adapter_identity_r5.build_prompt with the target list), four hosted models, no reasoning.
collect SHARD SHARDS | manifest | run | selftest"""
import hashlib, json, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import reserve2 as r
import adapter_identity_r5 as r5

r.A0, r.A1, r.W = 2400, 3200, r.ROOT / "work/reserve4"; r.MAN = r.HERE / "ipip5-reserve4-predictions-manifest.json"
OUT = r.HERE / "reserve4-results.json"
E_, A_, C_, S_, O_ = (np.arange(10 * k, 10 * k + 10) for k in range(5))  # load_ipip order: EXT AGR CSN EST OPN
TASKS = {"AGR": (np.r_[E_, C_], A_), "EST": (np.r_[C_, O_], S_)}
SEEN = np.r_[E_, C_, O_]  # the only columns read before the manifest
N = 800


def inputs():
    x = np.full((N, 50), np.nan); x[:, SEEN] = r.ac._read_answers(r.ARCH, r.rows(), SEEN); return x


def targets():
    if not r.ac.predictions_committed(r.MAN): raise PermissionError("reserve4 targets stay closed until the predictions manifest is committed")
    y = np.full((N, 50), np.nan); cols = np.r_[A_, S_]; y[:, cols] = r.ac._read_answers(r.ARCH, r.rows(), cols); return y


def jobs():
    train, st, _ = r.cohort(); x = inputs(); J = []
    for t, (h, tg) in TASKS.items():
        for i in range(N):
            p = r5.build_prompt(st, h, x[i], target=list(tg)); J += [(f"{t}|{m}|res|{i}", t, m, p) for m in r.MODELS]
    return sorted(J, key=lambda j: hashlib.sha256(j[0].encode()).hexdigest())


def collect(shard, shards, threads=24):
    import adaption
    cl = adaption.Adaption(max_retries=0, timeout=400); r.W.mkdir(parents=True, exist_ok=True); done = r.cache()
    J = [j for j in jobs() if int(hashlib.sha256(j[0].encode()).hexdigest(), 16) % shards == shard and j[0] not in done]
    lock, last, out = threading.Lock(), [0.0], r.W / f"cache-{shard}.jsonl"; print(len(J), "jobs", flush=True)

    def one(j):
        key, t, model, p = j; rec = {"key": key, "probs": None, "tries": 0, "finish": [], "tokens": []}
        for seed in (0, 1, 2):
            a = None
            for k in range(40):
                with lock:
                    w = max(0.0, last[0] + 2.7 - time.time()); last[0] = time.time() + w
                time.sleep(w)
                try:
                    a = cl.chat.completions.create(model=model, messages=[{"role": "user", "content": p}], temperature=0, seed=seed, max_tokens=1500,
                                                   response_format={"type": "json_object"}, reasoning_effort="none", store=False); break
                except Exception as e:
                    err = repr(e)[:160]; time.sleep(min(60, 3 * 2 ** min(k, 5)))
            if a is None: print(key, err, flush=True); return
            rec["tries"] += 1; rec["finish"].append(a.choices[0].finish_reason); rec["tokens"].append(getattr(a.usage, "completion_tokens", None))
            q = r5.parse(a.choices[0].message.content or "")
            if q is not None: rec["probs"] = np.asarray(q).round(6).tolist(); break
        with lock, out.open("a") as f: f.write(json.dumps(rec) + "\n")
    with ThreadPoolExecutor(threads) as ex: list(ex.map(one, J))
    print("finished", flush=True)


def arrays():
    C = r.cache(); train = r.cohort()[0]; F, gate = {}, {}
    for t, (h, tg) in TASKS.items():
        p1 = train[:, tg].mean(0)
        for m in r.MODELS:
            f = np.zeros((N, 10)); bad = miss = 0
            for i in range(N):
                q = C.get(f"{t}|{m}|res|{i}")
                if q is None: miss += 1; f[i] = p1
                elif q["probs"] is None: bad += 1; f[i] = p1
                else: f[i] = np.asarray(q["probs"]) @ r.D
            F[f"{t}|{m}"] = f; gate[f"{t}|{m}"] = {"calls": N, "missing": miss, "invalid": bad, "passed": miss == 0 and bad <= .05 * N}
    return F, gate


def manifest():
    F, gate = arrays(); print(json.dumps(gate, indent=1))
    if any(g["missing"] for g in gate.values()): sys.exit("incomplete")
    np.savez_compressed(r.W / "arrays.npz", **F); sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    o = {"block": "IPIP-5 reserve rows 2400-3199", "plan": "input/ideas/text-vs-cohort-plan-v3.28.md", "targets_seen": False, "index_sha256": r.ac.index_digest(r.rows()),
         "gate": gate, "arrays_sha256": sha(r.W / "arrays.npz"), "code_sha256": {f: sha(r.HERE / f) for f in ("reserve4.py", "reserve2.py", "adapter_identity_r5.py", "ipip5_access.py")},
         "written": time.strftime("%Y-%m-%d %H:%M:%S")}
    with r.MAN.open("x") as f: f.write(json.dumps(o, indent=1) + "\n")


def analyse(x, y, F, gate):
    train = r.cohort()[0].astype(float); fold = np.random.default_rng(0).permutation(2000) % 5; dr = np.random.default_rng(42).integers(N, size=(10000, N)); o = {"tasks": {}}
    def s(d, side):
        b = d[dr].mean(1); return {"mean": float(d.mean()), "ci95": np.quantile(b, [.025, .975]).tolist(), "p_one_sided": float((1 + ((b <= 0) if side > 0 else (b >= 0)).sum()) / 10001)}
    cells = []
    for t, (h, tg) in TASKS.items():
        yy = y[:, tg]; Y = train[:, tg]; p1 = Y.mean(0); cv = np.square(r.tuned(train[:, h], Y, x[:, h], fold) - yy).mean(1); e1 = np.square(p1 - yy).mean(1)
        p30 = np.square(r.ridge(train[:, h], Y, x[:, h], [30.])[0] - yy).mean(1)
        q = {"mse_P1": float(e1.mean()), "mse_P4": float(p30.mean()), "mse_P4CV": float(cv.mean()), "P4CV_minus_P1": s(cv - e1, -1), "models": {}}
        for m in r.MODELS:
            f = F[f"{t}|{m}"]; e = np.square(f - yy).mean(1)
            q["models"][m] = {"mse": float(e.mean()), "minus_P4CV": s(e - cv, +1), "minus_P1": s(e - e1, -1), "mean_squared_item_bias": float(np.square(f.mean(0) - yy.mean(0)).mean()),
                              "gate_passed": gate[f"{t}|{m}"]["passed"]}; cells.append((t, m))
        o["tasks"][t] = q
    def holm(key, conf):
        run = 0.0
        for k, (t, m) in enumerate(sorted(cells, key=lambda c: o["tasks"][c[0]]["models"][c[1]][key]["p_one_sided"])):
            v = o["tasks"][t]["models"][m]; run = max(run, min(1, (len(cells) - k) * v[key]["p_one_sided"])); lo, hi = v[key]["ci95"]; v[key]["p_holm"] = run
            v[key]["verdict"] = "not tested" if not v["gate_passed"] else conf(lo, hi, run)
    holm("minus_P4CV", lambda lo, hi, p: "confirmed (ridge ahead)" if lo > 0 and p < .05 else "refuted (model ahead)" if hi < 0 else "insufficient precision")
    holm("minus_P1", lambda lo, hi, p: "model ahead of item means" if hi < 0 and p < .05 else "model behind item means" if lo > 0 else "not distinguished")
    return o


def run():
    m = json.loads(r.MAN.read_text()); assert hashlib.sha256((r.W / "arrays.npz").read_bytes()).hexdigest() == m["arrays_sha256"]; assert not OUT.exists(), "single run"
    same = all(hashlib.sha256((r.HERE / f).read_bytes()).hexdigest() == h for f, h in m["code_sha256"].items()); z = np.load(r.W / "arrays.npz")
    o = {"plan": "v3.28", "status": "pre-registered, single run", "code_equals_manifest": same, **analyse(inputs(), targets(), {k: z[k] for k in z.files}, m["gate"])}
    OUT.write_text(json.dumps(o, indent=1) + "\n"); print(json.dumps(o, indent=1))


def selftest():
    """Mechanics on open IPIP-4 test people (no reserve targets): P1 and ridge as fake models."""
    from adapter_identity_ipip import load_ipip
    train, test, *_ = load_ipip(r.ARCH, offset=10800); test = test[:N].astype(float); F = {}
    for t, (h, tg) in TASKS.items():
        for k, m in enumerate(r.MODELS): F[f"{t}|{m}"] = np.broadcast_to(train[:, tg].mean(0), (N, 10)) if k % 2 else r.ridge(train[:, h].astype(float), train[:, tg].astype(float), test[:, h], [300.])[0]
    o = analyse(test, test, F, {k: {"passed": True} for k in F}); print(json.dumps({t: {"P1": q["mse_P1"], "P4": q["mse_P4"], "CV": q["mse_P4CV"], "m": {m: (round(v["mse"], 4), v["minus_P4CV"]["verdict"]) for m, v in q["models"].items()}} for t, q in o["tasks"].items()}, indent=1))
    J = jobs(); print(len(J), len({j[0] for j in J})); print(J[0][3][:1500])
    try: targets(); print("SEAL BROKEN")
    except PermissionError as e: print("seal ok:", e)


if __name__ == "__main__":
    c = sys.argv[1]; collect(int(sys.argv[2]), int(sys.argv[3])) if c == "collect" else {"manifest": manifest, "run": run, "selftest": selftest}[c]()
