"""R5 variants registered in plan v3.2: cohort-in-context (icl, H12), decoding robustness (t1, point).

Subcommands (all cached and resumable in work/ only; individual answers never enter the repository):
  run   --variant {icl,t1,point} --split {train,test} --start --end
Keys: train people 100000 + index, IPIP-4 test people index (as in adapter_identity_r5).
IPIP-5 is not supported here on purpose: its runner goes through ipip5_access.load_ipip5_inputs (task 7).
"""

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from adapter_identity_ipip import load_ipip  # noqa: E402
from adapter_identity_r5 import OFFSET, PERMS, TARGET, Caller, clean, parse, build_prompt  # noqa: E402

K_COHORT = 50
ICL_INSTRUCTION = (
    "Personality statements are rated from 1 (disagree) to 5 (agree). First you see the ratings of {k} other "
    "people from the same survey: each row gives their ratings of history statements H1-H20, then of target "
    "statements T1-T10. Then you see a new person's ratings of H1-H20. For each target statement T1-T10, estimate "
    "the probability that the new person chose each rating 1, 2, 3, 4 and 5. "
    'Return only JSON of the form {{"predictions": [{{"item": 1, "probabilities": [p1, p2, p3, p4, p5]}}, ...]}} '
    "with one entry for each of the 10 target statements (item 1 = T1).")
POINT_INSTRUCTION = (
    "Below are one person's ratings of personality statements on a scale from 1 (disagree) to 5 (agree). "
    "For each numbered target statement, give the single rating 1-5 this person most likely chose. "
    'Return only JSON of the form {"predictions": [{"item": 1, "rating": r}, ...]} with one entry for each of the '
    "10 target statements.")


def icl_prompt(statements, cols, answers, cohort):
    head = "\n".join(f"H{j + 1}. {clean(statements[c])}" for j, c in enumerate(cols))
    tail = "\n".join(f"T{k + 1}. {clean(statements[t])}" for k, t in enumerate(TARGET))
    rows = "\n".join(" ".join(str(int(v)) for v in row[cols]) + " | " + " ".join(str(int(v)) for v in row[TARGET])
                     for row in cohort)
    person = " ".join(str(int(answers[c])) for c in cols)
    return (ICL_INSTRUCTION.format(k=len(cohort)) + f"\n\nStatements:\n{head}\n{tail}\n\n"
            f"Other people (H1-H20 | T1-T10):\n{rows}\n\nNew person (H1-H20): {person}")


def point_prompt(statements, cols, answers):
    base = build_prompt(statements, cols, answers)
    return POINT_INSTRUCTION + base[base.index("\n\n"):]


def parse_point(text):
    try:
        start, end = text.index("{"), text.rindex("}") + 1
        data = json.loads(text[start:end])["predictions"]
        probs, seen = np.zeros((10, 5)), set()
        for entry in data:
            k, r = int(entry["item"]) - 1, int(round(float(entry["rating"])))
            if not 0 <= k < 10 or not 1 <= r <= 5:
                return None
            probs[k, r - 1] = 1.0
            seen.add(k)
        return probs if len(seen) == 10 else None
    except Exception:
        return None


class VariantCaller(Caller):
    """Caller with variant-specific parser and temperature; same cache format."""

    def __init__(self, model, cache, reasoning, max_tokens, temperature=0.0, parser=parse):
        super().__init__(model, cache, reasoning, max_tokens)
        self.temperature, self.parser = temperature, parser

    def call(self, key, prompt, seed=0):
        import time
        if key in self.cache:
            return self.cache[key]
        rec = {"key": key, "attempts": [], "probs": None, "usage": []}
        for attempt_seed in (seed, seed + 1000, seed + 2000):
            for retry in range(8):
                try:
                    kwargs = dict(model=self.model, messages=[{"role": "user", "content": prompt}],
                                  temperature=self.temperature, seed=attempt_seed, max_tokens=self.max_tokens,
                                  response_format={"type": "json_object"}, store=False)
                    if self.reasoning:
                        kwargs["reasoning_effort"] = self.reasoning
                    r = self.client.chat.completions.create(**kwargs)
                    break
                except Exception:
                    if retry == 7:
                        rec["error"] = "api"
                        r = None
                        break
                    time.sleep(2 ** retry + np.random.rand())
            if r is None:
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
        with self.lock:
            self.cache[key] = rec
            with self.cache_path.open("a") as stream:
                stream.write(json.dumps(rec) + "\n")
        return rec


def jobs(args, train, people, statements, histories, offset_id):
    from adapter_identity_audit import shuffle_within_key
    rng = np.random.default_rng(1974)
    out = []
    for h, (cols, groups) in enumerate(histories):
        known = people[:, cols]
        perms = [shuffle_within_key(known, groups, rng) for _ in range(PERMS)]
        for i, person in enumerate(people):
            pid = offset_id + i
            variants = [("real", person)]
            for d, draw in enumerate(perms):
                row = person.copy(); row[cols] = draw[i]
                variants.append((f"perm{d}", row))
            if args.variant == "icl":
                pick = np.random.default_rng(70000 + pid).choice(len(train), K_COHORT, replace=False)
                if args.split == "train":  # never show a training person to themself
                    own = pid - 100000
                    pick = pick[pick != own][:K_COHORT - 1] if own in pick else pick
                cohort = train[pick]
                for name, row in variants:
                    out.append((f"{pid}|h{h}|{name}|icl", icl_prompt(statements, cols, row, cohort), 0))
            elif args.variant == "point":
                for name, row in variants:
                    out.append((f"{pid}|h{h}|{name}|point", point_prompt(statements, cols, row), 0))
            elif args.variant == "t1":
                for name, row in variants[:1] + variants[1:]:
                    for rep in range(5):
                        out.append((f"{pid}|h{h}|{name}|t1r{rep}", build_prompt(statements, cols, row), rep))
    return out


def run(args):
    train, test, statements, histories, *_ = load_ipip(args.root / "ipip50.zip", offset=OFFSET)
    if args.split == "train":
        people, offset_id = train[args.start:args.end], 100000 + args.start
    else:
        people, offset_id = test[args.start:args.end], args.start
    caller = VariantCaller(args.model, args.cache, args.reasoning, args.max_tokens,
                           temperature=1.0 if args.variant == "t1" else 0.0,
                           parser=parse_point if args.variant == "point" else parse)
    todo = [j for j in jobs(args, train, people, statements, histories, offset_id) if j[0] not in caller.cache]
    print(f"{args.model} {args.variant} {args.split}: {len(todo)} to do", flush=True)
    done = [0]

    def work(job):
        caller.call(*job)
        done[0] += 1
        if done[0] % 200 == 0:
            print(f"{done[0]}/{len(todo)}", flush=True)

    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(work, todo))
    recs = list(caller.cache.values())
    usage = [u for r in recs for u in r["usage"]]
    summary = {"model": args.model, "variant": args.variant, "split": args.split, "start": args.start,
               "end": args.end, "records": len(recs), "invalid": sum(r["probs"] is None for r in recs),
               "tokens_in": sum(u["in"] for u in usage), "tokens_out": sum(u["out"] for u in usage)}
    args.out.write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("run")
    p.add_argument("root", type=Path); p.add_argument("model"); p.add_argument("cache", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--variant", choices=("icl", "t1", "point"), required=True)
    p.add_argument("--split", choices=("train", "test"), required=True)
    p.add_argument("--start", type=int, default=0); p.add_argument("--end", type=int, default=20)
    p.add_argument("--reasoning", default="none"); p.add_argument("--max-tokens", type=int, default=1500)
    p.add_argument("--workers", type=int, default=12)
    run(parser.parse_args())
