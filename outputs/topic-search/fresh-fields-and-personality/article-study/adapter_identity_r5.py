"""R5: hosted LLMs with the respondent's history in the prompt. Protocol: adapter-identity-r5-protocol.md.

Subcommands:
  pilot    20 training respondents, LLM-real only (technical check)
  run      test respondents, all LLM conditions (cached, resumable)
  train    training respondents [start, end): real, 4 perm, none; real repeated for the first --repeat people
           (plan v3, task 6'; protocol amendment v1.1)
  analyze  statistics from the cached responses
Responses are cached in work/ only; individual answers never enter the repository.
"""

import argparse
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

OFFSET = 10800
TARGET = list(range(20, 30))
PERMS = 4
INSTRUCTION = (
    "Below are one person's ratings of personality statements on a scale from 1 (disagree) to 5 (agree). "
    "For each numbered target statement, estimate the probability that this person chose each rating 1, 2, 3, 4 and 5. "
    'Return only JSON of the form {"predictions": [{"item": 1, "probabilities": [p1, p2, p3, p4, p5]}, ...]} '
    "with one entry for each of the 10 target statements.")
INSTRUCTION_NONE = (
    "A person rated personality statements on a scale from 1 (disagree) to 5 (agree). Nothing else is known about this person. "
    "For each numbered target statement, estimate the probability that this person chose each rating 1, 2, 3, 4 and 5. "
    'Return only JSON of the form {"predictions": [{"item": 1, "probabilities": [p1, p2, p3, p4, p5]}, ...]} '
    "with one entry for each of the 10 target statements.")


def clean(text):
    return " ".join(text.split())


def build_prompt(statements, cols, answers, target=None):
    target = TARGET if target is None else target
    targets = "\n".join(f"{k + 1}. {clean(statements[t])}" for k, t in enumerate(target))
    if cols is None:
        return f"{INSTRUCTION_NONE}\n\nTarget statements:\n{targets}"
    history = "\n".join(f"- {clean(statements[c])} → {int(answers[c])}" for c in cols)
    return f"{INSTRUCTION}\n\nThis person's ratings:\n{history}\n\nTarget statements:\n{targets}"


def parse(text):
    try:
        start, end = text.index("{"), text.rindex("}") + 1
        data = json.loads(text[start:end])["predictions"]
        probs = np.zeros((10, 5))
        seen = set()
        for entry in data:
            k = int(entry["item"]) - 1
            p = np.asarray(entry["probabilities"], dtype=float)
            if not 0 <= k < 10 or p.shape != (5,) or (p < 0).any() or p.sum() <= 0:
                return None
            probs[k] = p / p.sum()
            seen.add(k)
        return probs if len(seen) == 10 else None
    except Exception:
        return None


class Caller:
    def __init__(self, model, cache, reasoning, max_tokens):
        from adaption import Adaption
        self.client, self.model, self.reasoning, self.max_tokens = Adaption(), model, reasoning, max_tokens
        self.cache_path = cache
        self.cache = {}
        if cache.exists():
            for line in cache.read_text().splitlines():
                rec = json.loads(line)
                self.cache[rec["key"]] = rec
        self.lock = threading.Lock()

    def call(self, key, prompt):
        if key in self.cache:
            return self.cache[key]
        rec = {"key": key, "attempts": [], "probs": None, "usage": []}
        for seed in (0, 1, 2):
            for retry in range(6):
                try:
                    kwargs = dict(model=self.model, messages=[{"role": "user", "content": prompt}], temperature=0,
                                  seed=seed, max_tokens=self.max_tokens, response_format={"type": "json_object"},
                                  store=False)
                    if self.reasoning:
                        kwargs["reasoning_effort"] = self.reasoning
                    r = self.client.chat.completions.create(**kwargs)
                    break
                except Exception as error:
                    if retry == 5:
                        raise
                    time.sleep(2 ** retry + np.random.rand())
            text = r.choices[0].message.content or ""
            u = r.usage
            rec["usage"].append({"in": u.prompt_tokens, "out": u.completion_tokens,
                                 "reasoning": getattr(u.completion_tokens_details, "reasoning_tokens", None)})
            rec["attempts"].append(seed)
            probs = parse(text)
            if probs is not None:
                rec["probs"] = probs.tolist()
                break
            rec.setdefault("invalid_text_tail", text[-200:])
        with self.lock:
            self.cache[key] = rec
            with self.cache_path.open("a") as stream:
                stream.write(json.dumps(rec) + "\n")
        return rec


def jobs_for(people, statements, histories, conditions, offset_id, target=None):
    from adapter_identity_audit import shuffle_within_key
    rng = np.random.default_rng(1974)
    jobs = []
    if "none" in conditions:
        for i in range(len(people)):
            jobs.append((f"{offset_id + i}|none", build_prompt(statements, None, None, target=target)))
    for h, (cols, groups) in enumerate(histories):
        known = people[:, cols]
        perms = [shuffle_within_key(known, groups, rng) for _ in range(PERMS)]
        for i, person in enumerate(people):
            if "real" in conditions:
                jobs.append((f"{offset_id + i}|h{h}|real", build_prompt(statements, cols, person, target=target)))
            if "perm" in conditions:
                for d, draw in enumerate(perms):
                    row = person.copy(); row[cols] = draw[i]
                    jobs.append((f"{offset_id + i}|h{h}|perm{d}", build_prompt(statements, cols, row, target=target)))
    return jobs


def execute(args, people, offset_id, conditions):
    _, _, statements, histories, *_ = load_ipip(args.root / "ipip50.zip", offset=OFFSET)
    caller = Caller(args.model, args.cache, args.reasoning, args.max_tokens)
    jobs = jobs_for(people, statements, histories, conditions, offset_id)
    todo = [j for j in jobs if j[0] not in caller.cache]
    print(f"{args.model}: {len(jobs)} jobs, {len(todo)} to do", flush=True)
    done = [0]

    def work(job):
        caller.call(*job)
        done[0] += 1
        if done[0] % 200 == 0:
            print(f"{args.model}: {done[0]}/{len(todo)}", flush=True)

    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(work, todo))
    recs = [caller.cache[k] for k, _ in jobs]
    invalid = sum(r["probs"] is None for r in recs)
    usage = [u for r in recs for u in r["usage"]]
    summary = {"model": args.model, "jobs": len(jobs), "invalid": invalid, "invalid_share": invalid / len(jobs),
               "retried": sum(len(r["attempts"]) > 1 for r in recs),
               "tokens_in": sum(u["in"] for u in usage), "tokens_out": sum(u["out"] for u in usage),
               "reasoning_tokens": sum((u["reasoning"] or 0) for u in usage),
               "reasoning_effort": args.reasoning, "max_tokens": args.max_tokens}
    print(json.dumps(summary), flush=True)
    return summary


def pilot(args):
    train, *_ = load_ipip(args.root / "ipip50.zip", offset=OFFSET)
    summary = execute(args, train[:20], 100000, ("real",))
    args.out.write_text(json.dumps(summary, indent=1) + "\n")


def train_block(args):
    train, *_ = load_ipip(args.root / "ipip50.zip", offset=OFFSET)
    people = train[args.start:args.end]
    summary = execute(args, people, 100000 + args.start, ("real", "perm", "none"))
    if args.repeat:
        _, _, statements, histories, *_ = load_ipip(args.root / "ipip50.zip", offset=OFFSET)
        caller = Caller(args.model, args.cache, args.reasoning, args.max_tokens)
        jobs = [(f"{key}|rep", prompt) for key, prompt in
                jobs_for(people[:args.repeat], statements, histories, ("real",), 100000 + args.start)]
        todo = [j for j in jobs if j[0] not in caller.cache]
        with ThreadPoolExecutor(args.workers) as pool:
            list(pool.map(lambda job: caller.call(*job), todo))
        summary["repeat_jobs"] = len(jobs)
        summary["repeat_invalid"] = sum(caller.cache[k]["probs"] is None for k, _ in jobs)
    summary.update(start=args.start, end=args.end)
    args.out.write_text(json.dumps(summary, indent=1) + "\n")


def run(args):
    _, test, *_ = load_ipip(args.root / "ipip50.zip", offset=OFFSET)
    summary = execute(args, test[: args.test_people], 0, ("real", "perm", "none"))
    args.out.write_text(json.dumps(summary, indent=1) + "\n")


def analyze(args):
    from adapter_identity_audit import predict, shuffle_within_key, summary
    from adapter_identity_ridge_reference import pairs_and_draws
    from sklearn.linear_model import LinearRegression
    from sklearn.model_selection import KFold
    import adapter_identity_lora as experiment
    train, test, statements, histories, *_ = load_ipip(args.root / "ipip50.zip", offset=OFFSET)
    people = test[: args.test_people]
    n = len(people)
    truth = people[:, TARGET].astype(float)
    y = train[:, TARGET].astype(float)
    cache = {}
    for line in args.cache.read_text().splitlines():
        rec = json.loads(line); cache[rec["key"]] = rec
    values = np.arange(1, 6)
    pooled = np.broadcast_to(y.mean(0), truth.shape)
    invalid = 0

    def expect(key, mode=False):
        nonlocal invalid
        rec = cache[key]
        if rec["probs"] is None:
            invalid += 1
            return y.mean(0)
        p = np.asarray(rec["probs"])
        return (p.argmax(1) + 1.0) if mode else p @ values

    u, v, draws = pairs_and_draws(people, histories)
    rng = np.random.default_rng(1974)
    none = np.array([expect(f"{i}|none") for i in range(n)])
    mse = {k: [] for k in ("llm_real", "llm_perm", "llm_none", "llm_real_mode", "ridge", "pooled", "stack")}
    assign = {k: [] for k in ("llm_real", "llm_perm", "ridge", "ridge_perm")}
    for h, (cols, groups) in enumerate(histories):
        known = people[:, cols]
        perms = [shuffle_within_key(known, groups, rng) for _ in range(PERMS)]
        real = np.array([expect(f"{i}|h{h}|real") for i in range(n)])
        mode = np.array([expect(f"{i}|h{h}|real", mode=True) for i in range(n)])
        perm = np.mean([[expect(f"{i}|h{h}|perm{d}") for i in range(n)] for d in range(PERMS)], axis=0)
        ridge = predict(train[:, cols], known, y)
        ridge_perm = np.mean([predict(train[:, cols], p, y) for p in perms], axis=0)
        stack = np.zeros_like(truth)
        for fit, hold in KFold(5, shuffle=True, random_state=1221).split(truth):
            for j in range(10):
                X = np.column_stack([ridge[:, j], real[:, j]])
                stack[hold, j] = LinearRegression().fit(X[fit], truth[fit, j]).predict(X[hold])
        series = {"llm_real": real, "llm_perm": perm, "llm_none": none, "llm_real_mode": mode, "ridge": ridge,
                  "pooled": pooled, "stack": stack, "ridge_perm": ridge_perm}
        for k in mse:
            mse[k].append(np.square(series[k] - truth).mean(axis=1))
        for k in assign:
            assign[k].append(experiment.scores(series[k], truth, u, v)[1])
    person = {k: np.mean(x, axis=0) for k, x in mse.items()}
    pair = {k: np.column_stack(x) for k, x in assign.items()}
    pdraws = np.random.default_rng(42).integers(n, size=(10000, n))
    boot = lambda x: {"mean": float(x.mean()), "ci95": np.quantile(x[pdraws].mean(axis=1), [.025, .975]).tolist()}
    q1 = boot(person["llm_real"] - person["ridge"])
    lo, hi = q1["ci95"]
    verdict = ("LLM more accurate than ridge" if hi < -0.02 else "LLM worse than ridge" if lo > 0.02 else
               "practically equivalent" if -0.02 <= lo and hi <= 0.02 else "insufficient precision")
    q2 = summary(pair["llm_real"] - pair["llm_perm"], draws)
    result = {"protocol": "adapter-identity-r5-protocol.md", "model": args.model, "people": int(n), "pairs": int(len(u)),
              "Q1_mse_llm_minus_ridge": q1, "Q1_verdict": verdict,
              "Q2_centered_pairing_increment": q2,
              "Q2_criterion_met": bool(q2["view_A"] > 0 and q2["view_B"] > 0 and q2["conditional_pair_bootstrap_95_ci"][0] > 0),
              "ridge_r1a_same_people": summary(pair["ridge"] - pair["ridge_perm"], draws),
              "mse": {k: float(x.mean()) for k, x in person.items()},
              "mse_real_minus_perm": boot(person["llm_real"] - person["llm_perm"]),
              "mse_real_minus_none": boot(person["llm_real"] - person["llm_none"]),
              "mse_real_minus_pooled": boot(person["llm_real"] - person["pooled"]),
              "mse_stack_minus_ridge_exploratory": boot(person["stack"] - person["ridge"]),
              "invalid_forecasts_replaced": invalid}
    args.out.write_text(json.dumps(result, indent=1) + "\n")
    np.save(args.local, np.array(person, dtype=object), allow_pickle=True)
    print(json.dumps({k: result[k] for k in ("Q1_mse_llm_minus_ridge", "Q1_verdict", "Q2_centered_pairing_increment",
                                             "Q2_criterion_met", "mse")}, indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("pilot", "run", "train", "analyze"):
        p = sub.add_parser(name)
        p.add_argument("root", type=Path); p.add_argument("model"); p.add_argument("cache", type=Path)
        p.add_argument("out", type=Path)
        p.add_argument("--reasoning", default=None); p.add_argument("--max-tokens", type=int, default=1200)
        p.add_argument("--workers", type=int, default=16); p.add_argument("--test-people", type=int, default=1600)
        if name == "analyze":
            p.add_argument("--local", type=Path, required=True)
        if name == "train":
            p.add_argument("--start", type=int, default=0); p.add_argument("--end", type=int, default=2000)
            p.add_argument("--repeat", type=int, default=0)
    args = parser.parse_args()
    {"pilot": pilot, "run": run, "train": train_block, "analyze": analyze}[args.command](args)
