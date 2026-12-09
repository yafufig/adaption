"""Technical rerun for the last R|glm-5.2 calls whose long reasoning generations lost the connection (APIConnectionError
after 40 tries). Identical request content (prompt, model, temperature 0, seed, max_tokens 24000, reasoning_effort low,
json_object); only transport changes: stream=True, so the connection stays active. Writes the same record format."""
import sys, json, time, hashlib, threading
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, "outputs/topic-search/fresh-fields-and-personality/article-study")
import numpy as np, adaption
import reserve3 as q
r, r5 = q.r, q.r5


def call(cl, model, p, seed, eff, mt):
    s = cl.chat.completions.create(model=model, messages=[{"role": "user", "content": p}], temperature=0, seed=seed, max_tokens=mt,
                                   response_format={"type": "json_object"}, reasoning_effort=eff, store=False, stream=True,
                                   stream_options={"include_usage": True})
    text, fin, tok = [], None, None
    for ch in s:
        if ch.choices:
            d = ch.choices[0].delta
            if d is not None and getattr(d, "content", None): text.append(d.content)
            if ch.choices[0].finish_reason: fin = ch.choices[0].finish_reason
        if getattr(ch, "usage", None): tok = ch.usage.completion_tokens
    return "".join(text), fin, tok


def main(shard, shards, threads=4):
    cl = adaption.Adaption(max_retries=0, timeout=3000); done = r.cache()
    J = [j for j in q.jobs() if int(hashlib.sha256(j[0].encode()).hexdigest(), 16) % shards == shard and j[0] not in done]
    out = r.W / f"cache-{shard}.jsonl"; lock = threading.Lock(); print(len(J), "jobs", flush=True)

    def one(j):
        key, arm, model, p = j; eff, mt = q.ARMS[arm][2:]; rec = {"key": key, "probs": None, "tries": 0, "finish": [], "tokens": [], "transport": "stream"}
        for seed in (0, 1, 2):
            res = None
            for k in range(12):
                try: res = call(cl, model, p, seed, eff, mt); break
                except Exception as e: err = repr(e)[:160]; time.sleep(min(60, 5 * 2 ** min(k, 4)))
            if res is None: print(key, err, flush=True); return
            text, fin, tok = res; rec["tries"] += 1; rec["finish"].append(fin); rec["tokens"].append(tok)
            pr = r5.parse(text or "")
            if pr is not None: rec["probs"] = np.asarray(pr).round(6).tolist(); break
        with lock, out.open("a") as f: f.write(json.dumps(rec) + "\n")
        print(key, "done", rec["finish"], rec["tokens"], rec["probs"] is not None, flush=True)
    with ThreadPoolExecutor(threads) as ex: list(ex.map(one, J))
    print("finished", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]))
