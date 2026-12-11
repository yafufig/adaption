"""v3.43: three elicitation variants on ANES 2024 (open since v3.41), four registered models.
check | collect SHARD SHARDS | manifest | run   (plan: input/ideas/text-vs-cohort-plan-v3.43.md)"""
import hashlib, json, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import anes_v341 as a

W = a.W.parent / "v343"; MAN = a.HERE / "anes2024-v343-manifest.json"; OUT = a.HERE / "anes-v343-results.json"
MODELS = a.FOUR; VARS = ("V1", "V2", "V3"); K = [len(o) for _, o in a.TARGETS.values()]
FIRST = {"V241550": {1: "I am a man.", 2: "I am a woman."}}


def first_person(r):
    L = [f"I am {int(r['V241458x'])} years old.", FIRST["V241550"][int(r["V241550"])]]
    for v in ("V241501x", "V241465x", "V241567x", "V241461x", "V243007", "V241445x", "V241227x", "V241177"):
        name, lab = a.PERSONA[v]; L.append(f"My {name}: {lab[int(r[v])]}.")
    L.append(f"I attend religious services {a.PERSONA['ATTEND'][1][int(r['ATTEND'])]}.")
    L.append(f"I pay attention to politics and elections {a.PERSONA['V241004'][1][int(r['V241004'])]}.")
    return " ".join(L)


def questions():
    return "\n".join(f"{k + 1}. {q} Options: " + "; ".join(f"{i + 1} = {o}" for i, o in enumerate(opts)) for k, (q, opts) in enumerate(a.TARGETS.values()))


def prompt(r, var):
    if var == "V1":
        return ("The following is a person who took part in the 2024 American National Election Studies, a national survey of the United States, describing themselves.\n\n"
                f"\"{first_person(r)}\"\n\nFor each numbered question, estimate the probability that this person chose each option. "
                'Return only JSON of the form {"answers": [{"item": 1, "probabilities": [p1, p2, ...]}, ...]} with one entry per question, '
                "the probabilities in the order of the options, each list summing to 1.\n\n" + questions())
    if var == "V2":
        return ("Below is a description of one adult who took part in the 2024 American National Election Studies, a national survey of the United States.\n\n"
                f"{a.persona_text(r)}\n\nAnswer each numbered question as this person would, choosing exactly one option. "
                'Return only JSON of the form {"answers": [{"item": 1, "option": n}, ...]} with one entry per question.\n\n' + questions())
    return a.prompt(r)


def parse_choice(text):
    try:
        ans = json.loads(text[text.index("{"):text.rindex("}") + 1])["answers"]; out = []
        for k in range(len(K)):
            e = [x for x in ans if int(x["item"]) == k + 1][0]; o = int(e["option"])
            if not 1 <= o <= K[k]: return None
            out.append(o)
        return out
    except Exception: return None


def jobs():
    t = a.test_inputs(); J = []
    for _, r in t.iterrows():
        for m in MODELS:
            for v in VARS: J.append((f"{v}|{m}|{int(r.V240001)}", v, m, prompt(r, v)))
    return J


def check():
    t = a.test_inputs(); r = t.iloc[0]
    for v in VARS: print(v, "\n", prompt(r, v)[:900], "\n")
    print(len(jobs()), "jobs")


def collect(shard, shards):
    import adaption
    W.mkdir(parents=True, exist_ok=True); cl = adaption.Adaption(max_retries=0, timeout=600)
    done = {json.loads(l)["key"] for p in W.glob("cache-*.jsonl") for l in p.open()}
    J = [j for j in jobs() if int(hashlib.sha256(j[0].encode()).hexdigest(), 16) % shards == shard and j[0] not in done]
    lock, last, out = threading.Lock(), [0.0], W / f"cache-{shard}.jsonl"; print(len(J), "jobs", flush=True)

    def call(m, p, seed, temp, eff, mt):
        for k in range(30):
            with lock: w = max(0, last[0] + 1.0 - time.time()); last[0] = time.time() + w
            time.sleep(w)
            try:
                return cl.chat.completions.create(model=m, messages=[{"role": "user", "content": p}], temperature=temp, seed=seed, max_tokens=mt,
                                                  response_format={"type": "json_object"}, reasoning_effort=eff, store=False).choices[0].message.content or ""
            except Exception as ex: err = repr(ex)[:140]; time.sleep(min(60, 3 * 2 ** min(k, 5)))
        print(m, err, flush=True); return None

    def one(j):
        key, v, m, p = j; rec = {"key": key, "probs": None}
        if v == "V2":
            ch = [parse_choice(x) for x in (call(m, p, s, 1.0, "none", 600) for s in range(5)) if x is not None]
            ch = [c for c in ch if c]; rec["n_valid"] = len(ch)
            if len(ch) >= 3:
                rec["probs"] = [((np.bincount([c[q] for c in ch], minlength=K[q] + 1)[1:] + 1 / K[q]) / (len(ch) + 1)).round(6).tolist() for q in range(len(K))]
        else:
            eff, mt = ("medium", 8000) if v == "V3" else ("none", 1200)
            for s in (0, 1, 2):
                x = call(m, p, s, 0, eff, mt)
                if x is None: return
                q = a.parse(x)
                if q is not None: rec["probs"] = q; break
        with lock, out.open("a") as f: f.write(json.dumps(rec) + "\n")
    with ThreadPoolExecutor(16) as ex: list(ex.map(one, J))
    print("finished", flush=True)


def manifest():
    t = a.test_inputs(); C = {json.loads(l)["key"]: json.loads(l) for p in W.glob("cache-*.jsonl") for l in p.open()}
    z = np.load(a.W / "forecasts.npz"); F, gate = {}, {}
    for v in VARS:
        for m in MODELS:
            P = [[] for _ in K]; miss = bad = 0
            for _, r in t.iterrows():
                q = C.get(f"{v}|{m}|{int(r.V240001)}")
                if q is None: miss += 1
                elif q["probs"] is None: bad += 1
                for j in range(len(K)): P[j].append(np.asarray(q["probs"][j]) if q and q["probs"] else z[f"P1|{j}"][0])
            for j in range(len(K)): F[f"{v}|{m}|{j}"] = np.array(P[j], np.float32)
            gate[f"{v}|{m}"] = {"missing": miss, "invalid": bad, "passed": miss == 0 and bad <= .05 * len(t)}
    print(json.dumps(gate))
    if any(g["missing"] for g in gate.values()): sys.exit("incomplete")
    np.savez_compressed(W / "forecasts.npz", **F, ids=t.V240001.to_numpy()); sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    o = {"block": "ANES 2024 test (open since v3.41)", "plan": "input/ideas/text-vs-cohort-plan-v3.43.md", "gate": gate, "forecasts_sha256": sha(W / "forecasts.npz"),
         "code_sha256": {f: sha(a.HERE / f) for f in ("anes_v343.py", "anes_v341.py")}, "written": time.strftime("%Y-%m-%d %H:%M:%S")}
    with MAN.open("x") as f: f.write(json.dumps(o, indent=1) + "\n")


def run():
    m = json.loads(MAN.read_text()); assert hashlib.sha256((W / "forecasts.npz").read_bytes()).hexdigest() == m["forecasts_sha256"]; assert not OUT.exists(), "single run"
    yt = a.test_targets(); z = np.load(a.W / "forecasts.npz"); f = np.load(W / "forecasts.npz"); assert (f["ids"] == yt.V240001.to_numpy()).all()
    Y = [yt[v].to_numpy().astype(int) for v in a.TARGETS]; n = len(yt)
    def br(src, name): return np.mean([np.square(src[f"{name}|{j}"] - np.eye(K[j])[Y[j] - 1]).sum(1) for j in range(len(K))], 0)
    dr = np.random.default_rng(42).integers(n, size=(10000, n))
    def s(d, side=+1):
        b = d[dr].mean(1); return {"mean": float(d.mean()), "ci95": np.quantile(b, [.025, .975]).tolist(), "p_one_sided": float((1 + ((b <= 0) if side > 0 else (b >= 0)).sum()) / 10001)}
    bc = br(z, "COH"); o = {"plan": "v3.43", "status": "registered on open data, single run", "n": n, "cells": {}, "H47": {}}
    for v in VARS:
        for mm in MODELS:
            b = br(f, f"{v}|{mm}"); o["cells"][f"{v}|{mm}"] = {"brier": float(b.mean()), "minus_COH": s(b - bc), "minus_v341": s(b - br(z, mm), -1), "gate": m["gate"][f"{v}|{mm}"]["passed"]}
    run_ = 0.0
    for k, key in enumerate(sorted(o["cells"], key=lambda c: o["cells"][c]["minus_COH"]["p_one_sided"])):
        c = o["cells"][key]["minus_COH"]; run_ = max(run_, min(1, (12 - k) * c["p_one_sided"])); c["p_holm"] = run_; lo, hi = c["ci95"]
        c["verdict"] = "not tested" if not o["cells"][key]["gate"] else "COH ahead" if lo > 0 and run_ < .05 else "model ahead" if hi < 0 else "not distinguished"
    o["H46"] = "confirmed" if all(c["minus_COH"]["verdict"] == "COH ahead" for c in o["cells"].values()) else "not confirmed in every cell"
    for mm in MODELS:
        best = min(VARS, key=lambda v: o["cells"][f"{v}|{mm}"]["brier"]); o["H47"][mm] = {"best_variant": best, "minus_v341": o["cells"][f"{best}|{mm}"]["minus_v341"]}
    OUT.write_text(json.dumps(o, indent=1) + "\n")
    print(o["H46"]); [print(k, round(c["brier"], 4), round(c["minus_COH"]["mean"], 4), [round(x, 4) for x in c["minus_COH"]["ci95"]], c["minus_COH"]["verdict"], round(c["minus_v341"]["mean"], 4)) for k, c in o["cells"].items()]


if __name__ == "__main__":
    c = sys.argv[1]; collect(int(sys.argv[2]), int(sys.argv[3])) if c == "collect" else {"check": check, "manifest": manifest, "run": run}[c]()
