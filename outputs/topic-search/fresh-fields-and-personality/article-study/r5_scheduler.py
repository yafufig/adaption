"""Rate-limited scheduler for all hosted-LLM calls (R5, R5-icl, robustness) across Adaption slots.

Measured 2026-12-04: about 25 requests/min per organisation, all models together. One process per slot
(`--shard k --shards n`) takes the jobs whose key hash falls in its shard and paces itself with a token bucket.
Blocks run in the priority order of the queue file. Caches are append-only JSONL in work/ (never in git).

Queue lines (JSON): {"model":..., "variant": "base|icl|point|t1|img|img-face", "split": "train|test|ipip5",
                     "start": int, "end": int, "repeat": int (base only), "conds": [...] (img-face only)}
IPIP-5 histories come only from ipip5_access.load_ipip5_inputs (targets are never loaded here).
Variant "img" (plan v3.9, V-M2-lite): the history is a pre-rendered L1a picture (v39_images.scheduler_jobs, IPIP-4
train/test only); the job's prompt is a callable that builds the multimodal message content when the call is made.
Variant "img-face" (plan v3.18): the same with the L2a Chernoff face of the six-number history profile; cache
work/r5/img-face-<split>-<model>.jsonl.
"""

import argparse
import hashlib
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from adapter_identity_ipip import load_ipip  # noqa: E402
from adapter_identity_r5 import OFFSET, build_prompt, jobs_for, parse  # noqa: E402
from adapter_identity_r5x import VariantCaller, jobs as variant_jobs, parse_point  # noqa: E402

ROOT = Path(__file__).resolve().parents[4] / "work"


class Bucket:
    def __init__(self, per_minute):
        self.gap, self.lock, self.next = 60.0 / per_minute, threading.Lock(), time.time()

    def wait(self):
        with self.lock:
            now = time.time()
            slot = max(now, self.next)
            self.next = slot + self.gap
        time.sleep(max(0.0, slot - time.time()))

    def penalise(self, seconds):
        with self.lock:
            self.next = max(self.next, time.time() + seconds)


class PacedCaller(VariantCaller):
    def __init__(self, bucket, retry_seeds, **kw):
        super().__init__(**kw)
        import adaption
        self.client = adaption.Adaption(max_retries=0, timeout=180)
        self.bucket, self.retry_seeds, self.rate_error = bucket, retry_seeds, adaption.RateLimitError

    def call(self, key, prompt, seed=0):
        if key in self.cache:
            return self.cache[key]
        rec = {"key": key, "attempts": [], "probs": None, "usage": []}
        for attempt_seed in [seed + s for s in self.retry_seeds]:
            r = None
            for retry in range(30):
                self.bucket.wait()
                try:
                    content = prompt() if callable(prompt) else prompt    # img: lazily built image content
                    kwargs = dict(model=self.model, messages=[{"role": "user", "content": content}],
                                  temperature=self.temperature, seed=attempt_seed, max_tokens=self.max_tokens,
                                  response_format={"type": "json_object"}, store=False)
                    if self.reasoning:
                        kwargs["reasoning_effort"] = self.reasoning
                    r = self.client.chat.completions.create(**kwargs)
                    break
                except self.rate_error:
                    self.bucket.penalise(5 + 5 * np.random.rand())
                except Exception:
                    time.sleep(min(60, 2 ** min(retry, 6)) + np.random.rand())
            if r is None:
                rec["error"] = "api"
                break
            text = r.choices[0].message.content or ""
            u = r.usage
            rec["usage"].append({"in": u.prompt_tokens, "out": u.completion_tokens,
                                 "reasoning": getattr(u.completion_tokens_details, "reasoning_tokens", None)})
            rec["attempts"].append(attempt_seed)
            probs = self.parser(text)
            if probs is not None:
                rec["probs"] = probs.tolist()
                break
            rec.setdefault("invalid_text_tail", text[-200:])
        if rec.get("error") == "api":
            return rec  # not cached: retried on the next run
        with self.lock:
            self.cache[key] = rec
            with self.cache_path.open("a") as stream:
                stream.write(json.dumps(rec) + "\n")
        return rec


def cache_path(block):
    if block["split"] == "ipip5":
        folder = ROOT / "ipip5"
    else:
        folder = ROOT / "r5"
    folder.mkdir(parents=True, exist_ok=True)
    if block["variant"] == "base" and block["split"] in ("train", "test"):
        return folder / f"{block['split']}-{block['model']}.jsonl"   # same files as adapter_identity_r5
    return folder / f"{block['variant']}-{block['split']}-{block['model']}.jsonl"


class Args:  # adapter for adapter_identity_r5x.jobs
    def __init__(self, variant, split):
        self.variant, self.split = variant, split


def block_jobs(block, data):
    train, test, statements, histories, ipip5 = data
    v, split, a, b = block["variant"], block["split"], block["start"], block["end"]
    if split == "train":
        people, offset_id = train[a:b], 100000 + a
    elif split == "test":
        people, offset_id = test[a:b], a
    else:
        people, offset_id = ipip5[a:b], 500000 + a
    if v in ("img", "img-face"):
        from v39_images import scheduler_jobs
        return scheduler_jobs(block, data)
    if v == "base":
        jobs = [(k, p, 0) for k, p in jobs_for(people, statements, histories, ("real", "perm", "none"), offset_id)]
        if block.get("repeat"):
            jobs += [(f"{k}|rep", p, 0) for k, p in
                     jobs_for(people[:block["repeat"]], statements, histories, ("real",), offset_id)]
        return jobs
    return variant_jobs(Args(v, "train" if split == "train" else "test"), train, people, statements, histories,
                        offset_id)


def shard_of(key, shards):
    return int(hashlib.sha256(key.encode()).hexdigest(), 16) % shards


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("queue", type=Path)
    ap.add_argument("--shard", type=int, required=True); ap.add_argument("--shards", type=int, required=True)
    ap.add_argument("--rpm", type=float, default=22.0); ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    train, test, statements, histories, *_ = load_ipip(ROOT / "adapter-evidence" / "ipip50.zip", offset=OFFSET)
    queue = [json.loads(l) for l in args.queue.read_text().splitlines() if l.strip() and not l.startswith("#")]
    ipip5 = None
    if any(b["split"] == "ipip5" for b in queue):
        from ipip5_access import load_ipip5_inputs
        ipip5 = load_ipip5_inputs(ROOT / "adapter-evidence" / "ipip50.zip")[0]
    data = (train, test, statements, histories, ipip5)
    bucket = Bucket(args.rpm)
    for block in queue:
        caller = PacedCaller(bucket, (0, 1, 2) if block["variant"] in ("base", "img", "img-face") else (0, 1000, 2000),
                             model=block["model"], cache=cache_path(block), reasoning=block.get("reasoning", "none"),
                             max_tokens=block.get("max_tokens", 1500),
                             temperature=1.0 if block["variant"] == "t1" else 0.0,
                             parser=parse_point if block["variant"] == "point" else parse)
        jobs = [j for j in block_jobs(block, data) if shard_of(j[0], args.shards) == args.shard]
        todo = [j for j in jobs if j[0] not in caller.cache]
        print(json.dumps({"block": block, "shard": args.shard, "jobs": len(jobs), "todo": len(todo),
                          "t": time.strftime("%H:%M:%S")}), flush=True)
        with ThreadPoolExecutor(args.workers) as pool:
            list(pool.map(lambda j: caller.call(*j), todo))
        print(json.dumps({"done": block["model"], "variant": block["variant"], "split": block["split"],
                          "t": time.strftime("%H:%M:%S")}), flush=True)


if __name__ == "__main__":
    main()
