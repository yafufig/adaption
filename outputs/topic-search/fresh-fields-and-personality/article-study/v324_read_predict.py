"""v3.24 (exploratory): chart transcription and read-then-predict. collect SHARD SHARDS | analyze"""
import json, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import v39_images as v

W = v.V39 / "v324"; N = 200
RTP_FMT = ('First read the rating of every statement from the chart. Then, for each numbered target statement, estimate the '
           'probability that this person chose each rating 1, 2, 3, 4 and 5. Each list of five probabilities must sum to 1. '
           'Return only JSON of the form {"ratings": [r1, ..., r20], "predictions": [{"item": 1, "probabilities": '
           '[p1, p2, p3, p4, p5]}, ...]} with the 20 integer ratings in the order of the statement numbers and one entry for '
           'each of the 10 target statements.')


def ratings(t):
    try:
        t = t[t.index("{"):t.rindex("}") + 1]
        r = [int(x) for x in json.loads(t)["ratings"]]
        return r if len(r) == 20 and all(1 <= x <= 5 for x in r) else None
    except Exception:
        return None


def collect(shard, shards):
    import adaption
    cl = adaption.Adaption(max_retries=0, timeout=180)
    _, _, st, hist = v.load()
    targets = v.img_prompt_text(st).split("\n\n", 1)[1]
    head = v.IMG_INSTRUCTION.split("For each numbered")[0]
    assert "length of each bar" in head
    text = {"read": v.READ_PROMPT, "rtp": head + RTP_FMT + "\n\n" + targets}
    W.mkdir(parents=True, exist_ok=True); out = W / f"cache-{shard}.jsonl"
    done = {json.loads(l)["key"] for p in W.glob("cache-*.jsonl") for l in p.open()}
    jobs = [(f"{m}|{i}|{h}|{t}", m, i, h, t) for t in text for i in range(N) for h in range(2) for m in v.MODELS]
    jobs = [j for n, j in enumerate(jobs) if n % shards == shard and j[0] not in done]
    lock, last = threading.Lock(), [0.0]

    def one(j):
        key, m, i, h, t = j; rec = {"key": key, "ratings": None, "probs": None, "tries": 0}
        for seed in (0, 1, 2):
            r = None
            for k in range(12):
                with lock:
                    w = max(0, last[0] + 3.5 - time.time()); last[0] = time.time() + w
                time.sleep(w)
                try:
                    r = cl.chat.completions.create(model=m, temperature=0, seed=seed, max_tokens=2200, store=False, reasoning_effort="none",
                        response_format={"type": "json_object"},
                        messages=[{"role": "user", "content": v.content_for(v.IMG / v.img_name("l1a", i, h), text[t])}])
                    break
                except Exception as e:
                    err = repr(e)[:200]; time.sleep(min(60, 4 * 2 ** k))
            if r is None:
                print(key, err, flush=True); return
            c = r.choices[0].message.content or ""; rec["tries"] += 1; rec["ratings"] = ratings(c)
            if t == "rtp":
                p = v.parse(c); rec["probs"] = None if p is None else np.asarray(p).tolist()
            if rec["ratings"] and (t == "read" or rec["probs"]):
                break
            rec["bad_tail"] = c[-150:]
        with lock, out.open("a") as f:
            f.write(json.dumps(rec) + "\n")
    print(len(jobs), "jobs", flush=True)
    with ThreadPoolExecutor(6) as ex:
        list(ex.map(one, jobs))
    print("finished", flush=True)


def analyze():
    from adapter_identity_audit import predict
    train, test, st, hist = v.load(); T = np.asarray(v.TARGET)
    R = {}
    for p in W.glob("cache-*.jsonl"):
        for l in p.open():
            r = json.loads(l); R[r["key"]] = r
    y = test[:N, T].astype(float); p1 = train[:, T].mean(0); D = np.arange(1, 6)
    draws = np.random.default_rng(42).integers(N, size=(10000, N))
    s = lambda d: {"mean": float(d.mean()), "ci95": np.quantile(d[draws].mean(1), [.025, .975]).tolist()}
    pm = lambda f: np.mean([np.square(f[h] - y).mean(1) for h in range(2)], 0)
    p4 = pm([predict(train[:, c], test[:N, c], train[:, T].astype(float)) for c, *_ in hist]); m1 = pm([p1, p1])
    out = {"plan": "v3.24", "status": "exploratory, open IPIP-4 test 0-199", "n_people": N, "mse_P4": float(p4.mean()), "mse_P1": float(m1.mean()), "models": {}}
    def old(path, fmt):
        c = {(r := json.loads(l))["key"]: r for l in (v.V39.parent / "r5" / path).open()}
        bad = 0; f = [np.tile(p1, (N, 1)) for _ in range(2)]
        for h in range(2):
            for i in range(N):
                pr = c[fmt.format(i=i, h=h)]["probs"]
                if pr is None: bad += 1
                else: f[h][i] = np.asarray(pr) @ D
        return pm(f), bad
    for m in v.MODELS:
        o = {}
        for t in ("read", "rtp"):
            ex, n, full, miss = [], 0, 0, 0
            for h, (c, *_) in enumerate(hist):
                for i in range(N):
                    r = R.get(f"{m}|{i}|{h}|{t}")
                    if r is None or r["ratings"] is None: miss += 1; continue
                    e = np.abs(np.array(r["ratings"]) - test[i, c]); ex.append(e); full += bool((e == 0).all())
            E = np.array(ex)
            o["reading_" + t] = {"charts_valid": len(ex), "charts_missing_or_invalid": miss, "ratings_exact_share_of_valid": float((E == 0).mean()) if len(E) else None,
                                 "ratings_exact_share_of_all": float((E == 0).sum() / 8000) if len(E) else 0.0, "mae": float(E.mean()) if len(E) else None, "charts_without_error_share": full / 400}
        f = [np.tile(p1, (N, 1)) for _ in range(2)]; bad = 0; P = []
        for h in range(2):
            for i in range(N):
                r = R.get(f"{m}|{i}|{h}|rtp")
                if r is None or r["probs"] is None: bad += 1
                else: f[h][i] = np.asarray(r["probs"]) @ D; P.append(r["probs"])
        e = {"read_then_predict": pm(f)}
        e["one_step_picture"], b1 = old(f"img-test-{m}.jsonl", "{i}|h{h}|real|img"); e["text"], b2 = old(f"test-{m}.jsonl", "{i}|h{h}|real")
        o["invalid_of_400"] = {"read_then_predict": bad, "one_step_picture": b1, "text": b2}
        o["mse"] = {k: float(x.mean()) for k, x in e.items()}
        rt = e["read_then_predict"]
        o["read_then_predict_minus"] = {"text": s(rt - e["text"]), "one_step_picture": s(rt - e["one_step_picture"]), "P1": s(rt - m1), "P4": s(rt - p4)}
        o["mean_distribution_read_then_predict"] = np.mean(P, (0, 1)).tolist() if P else None
        acc = o["reading_read"]["ratings_exact_share_of_all"]; lo, hi = o["read_then_predict_minus"]["text"]["ci95"]
        o["reading_rule"] = ("not read as skill (>5% invalid)" if bad > 20 else "chart is a bottleneck" if acc < .95 else
                             "failure was in the one-step format" if lo > -.05 and hi < .05 else "failure is in using what was read" if lo > .05 else "not distinguished")
        out["models"][m] = o
    (v.HERE / "v324-read-predict.json").write_text(json.dumps(out, indent=1) + "\n"); print(json.dumps(out, indent=1))


if __name__ == "__main__":
    collect(int(sys.argv[2]), int(sys.argv[3])) if sys.argv[1] == "collect" else analyze()
