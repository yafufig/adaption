"""v3.45: GPT-6.2 on all 1,208 GSS 2024 v3.44 test people (open data). webcompact | manifest | run"""
import hashlib, json, sys, time
import numpy as np
import gss_v344 as v
g = v.g; W = g.W; WEB2 = W / "web2.jsonl"; MAN = g.HERE / "gss2024-v345-manifest.json"; OUT = g.HERE / "gss-v345-results.json"


def webcompact():
    _, lab = g.load([2021, 2022]); t = g.test_inputs().sort_values("id").iloc[v.NWEB:]
    P = [[str(int(r.id)), g.prompt(r, lab)] for _, r in t.iterrows()]; sha = hashlib.sha256("".join(p for _, p in P).encode()).hexdigest()
    json.dump({"P": P, "sha": sha}, open(W / "webprompts2.json", "w")); print(len(P), sha)


def gpt():
    z = np.load(W / "forecasts.npz"); ids = [str(int(i)) for i in z["ids"]]; R = {}
    for f in (W / "web.jsonl", WEB2):
        for l in f.open(): q = json.loads(l); R[q["id"]] = g.parse(q.get("text") or "")
    return z, ids, R


def manifest():
    z, ids, R = gpt(); new = [i for i in ids if i not in {json.loads(l)["id"] for l in (W / "web.jsonl").open()}]
    gate = {"new_calls": len(new), "missing": sum(i not in R for i in new), "invalid": sum(i in R and R[i] is None for i in new)}
    gate["passed"] = gate["missing"] == 0 and gate["invalid"] <= .05 * len(new); print(gate)
    if gate["missing"]: sys.exit("incomplete")
    F = {f"gpt|{j}": np.array([R[i][j] if R.get(i) else z[f"P1|{j}"][0] for i in ids], np.float32) for j in range(9)}
    np.savez_compressed(W / "gpt1208.npz", **F, ids=z["ids"]); sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    o = {"plan": "input/ideas/text-vs-cohort-plan-v3.45.md", "gate": gate, "gpt_sha256": sha(W / "gpt1208.npz"), "code_sha256": {f: sha(g.HERE / f) for f in ("gss_v345.py", "gss_v344.py")}, "written": time.strftime("%Y-%m-%d %H:%M:%S")}
    with MAN.open("x") as f: f.write(json.dumps(o, indent=1) + "\n")


def run():
    sys.path.insert(0, str(g.ROOT / "work/text-vs-cohort-public/outputs/topic-search/fresh-fields-and-personality/article-study/nstar")); from nstar import exchange_rate, bootstrap_exchange_rate
    m = json.loads(MAN.read_text()); assert not OUT.exists(), "single run"; z = np.load(W / "forecasts.npz"); G = np.load(W / "gpt1208.npz")
    assert hashlib.sha256((W / "gpt1208.npz").read_bytes()).hexdigest() == m["gpt_sha256"]
    d24, _ = g.load([2024]); d24 = d24.set_index("id").loc[z["ids"]]; Y = [d24[x].to_numpy().astype(int) for x in g.TARGETS]; n = len(Y[0])
    pl = lambda src, name: np.mean([np.square(src[f"{name}|{j}"] - np.eye(3)[Y[j] - 1]).sum(1) for j in range(9)], 0)
    curve = {N: pl(z, f"COH{N}") for N in v.GRID}; curve[2713] = pl(z, "COH"); bg = pl(G, "gpt"); d = bg - pl(z, "COH")
    b = d[np.random.default_rng(42).integers(n, size=(10000, n))].mean(1)
    o = {"plan": "v3.45", "status": "registered on open data, single run", "gate": m["gate"], "n": n, "brier_gpt": float(bg.mean()),
         "minus_COH": {"mean": float(d.mean()), "ci95": np.quantile(b, [.025, .975]).tolist()}}
    ns, fl = exchange_rate(bg, curve); ci = bootstrap_exchange_rate(bg, curve); o["N_star"] = {"value": ns, "flag": fl, "ci95": list(ci)}
    o["H52"] = "confirmed" if o["minus_COH"]["ci95"][0] > 0 else "not confirmed"; o["H53"] = "confirmed" if ci[1] < 141 else "not confirmed"
    o["ensemble_N_star"] = exchange_rate(pl(z, "ensemble9"), curve)
    o["per_item_minus_COH"] = {x: float((np.square(G[f"gpt|{j}"] - np.eye(3)[Y[j] - 1]).sum(1) - np.square(z[f"COH|{j}"] - np.eye(3)[Y[j] - 1]).sum(1)).mean()) for j, x in enumerate(g.TARGETS)}
    OUT.write_text(json.dumps(o, indent=1, default=float) + "\n"); print(json.dumps(o, indent=1, default=float))


if __name__ == "__main__":
    {"webcompact": webcompact, "manifest": manifest, "run": run}[sys.argv[1]]()
