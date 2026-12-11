"""v3.42: GPT-6.2 (ChatGPT web) on all 800 ANES 2024 test people; equivalence margin ±0.02 (open data, registered before new calls).
compact | manifest | run   (plan: input/ideas/text-vs-cohort-plan-v3.42.md)"""
import hashlib, json, sys, time
import numpy as np
import anes_v341 as a

W = a.W; WEB2 = W / "web2.jsonl"; MAN = a.HERE / "anes2024-v342-manifest.json"; OUT = a.HERE / "anes-v342-results.json"; MARGIN = 0.02


def compact():
    """Persona codes of test people 201-800 for the in-page prompt builder, with the sha256 of all their prompts."""
    t = a.test_inputs().iloc[a.NWEB:]
    P = [[str(int(r.V240001))] + [int(r[v]) for v in a.PERSONA] for _, r in t.iterrows()]
    sha = hashlib.sha256("".join(a.prompt(r) for _, r in t.iterrows()).encode()).hexdigest()
    json.dump({"P": P, "sha": sha}, open(W / "compact2.json", "w"), separators=(",", ":")); print(len(P), sha)


def gpt_probs():
    t = a.test_inputs(); R = {}
    for f in (W / "web.jsonl", WEB2):
        for l in f.open(): q = json.loads(l); R[q["id"]] = a.parse(q.get("text") or "")
    return t, R


def manifest():
    t, R = gpt_probs(); z = np.load(W / "forecasts.npz"); ids = [str(int(i)) for i in t.V240001]
    new = ids[a.NWEB:]; miss = sum(i not in R for i in new); bad = sum(i in R and R[i] is None for i in new)
    gate = {"new_calls": len(new), "missing": miss, "invalid": bad, "passed": miss == 0 and bad <= .05 * len(new)}
    if miss: sys.exit(f"incomplete: {miss} missing")
    F = {f"gpt|{j}": np.array([R[i][j] if R.get(i) else z[f"P1|{j}"][0] for i in ids], np.float32) for j in range(len(a.TARGETS))}
    np.savez_compressed(W / "gpt800.npz", **F, ids=t.V240001.to_numpy()); sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    o = {"block": "ANES 2024 test, all 800 (open since v3.41)", "plan": "input/ideas/text-vs-cohort-plan-v3.42.md", "gate": gate,
         "gpt800_sha256": sha(W / "gpt800.npz"), "web2_sha256": sha(WEB2), "code_sha256": {f: sha(a.HERE / f) for f in ("anes_v342.py", "anes_v341.py")},
         "written": time.strftime("%Y-%m-%d %H:%M:%S")}
    with MAN.open("x") as f: f.write(json.dumps(o, indent=1) + "\n")
    print(json.dumps(gate))


def run():
    m = json.loads(MAN.read_text()); assert hashlib.sha256((W / "gpt800.npz").read_bytes()).hexdigest() == m["gpt800_sha256"]; assert not OUT.exists(), "single run"
    yt = a.test_targets(); z = np.load(W / "forecasts.npz"); g = np.load(W / "gpt800.npz"); assert (g["ids"] == yt.V240001.to_numpy()).all()
    K = [len(o) for _, o in a.TARGETS.values()]; Y = [yt[v].to_numpy().astype(int) for v in a.TARGETS]; n = len(yt)
    def br(src, name, items=range(7)): return np.mean([np.square(src[f"{name}|{j}"] - np.eye(K[j])[Y[j] - 1]).sum(1) for j in items], 0)
    dr = np.random.default_rng(42).integers(n, size=(10000, n))
    def s(d):
        b = d[dr].mean(1); return {"mean": float(d.mean()), "ci95": np.quantile(b, [.025, .975]).tolist(), "ci90": np.quantile(b, [.05, .95]).tolist()}
    bg = br(g, "gpt"); o = {"plan": "v3.42", "status": "registered on open data, single run", "n": n, "gate": m["gate"], "brier_gpt": float(bg.mean())}
    o["minus_COH"] = s(bg - br(z, "COH")); lo, hi = o["minus_COH"]["ci95"]; l9, h9 = o["minus_COH"]["ci90"]
    o["H44"] = "not tested" if not m["gate"]["passed"] else "level (within ±0.02)" if (l9 > -MARGIN and h9 < MARGIN) else "COH ahead" if lo > 0 else "GPT-6.2 ahead" if hi < 0 else "not distinguished, not equivalent"
    o["minus_GLM"] = s(bg - br(z, "glm-5.2")); o["H45"] = "not tested" if not m["gate"]["passed"] else "confirmed" if o["minus_GLM"]["ci95"][1] < 0 else "not confirmed"
    nv = range(1, 7); o["minus_COH_novote"] = s(br(g, "gpt", nv) - br(z, "COH", nv))
    for N in (50, 200): o[f"minus_COH{N}"] = s(bg - br(z, f"COH{N}"))
    o["minus_ensemble9"] = s(bg - br(z, "ensemble9"))
    o["per_item"] = {k: [float(np.square(src[f"{nm}|{j}"] - np.eye(K[j])[Y[j] - 1]).sum(1).mean()) for j in range(7)] for k, src, nm in (("gpt", g, "gpt"), ("COH", z, "COH"))}
    o["vote_share"] = {"gpt": g["gpt|0"].mean(0).tolist(), "COH": z["COH|0"].mean(0).tolist(), "true": (np.bincount(Y[0], minlength=4)[1:] / n).tolist()}
    OUT.write_text(json.dumps(o, indent=1) + "\n"); print(json.dumps({k: o[k] for k in ("brier_gpt", "minus_COH", "H44", "minus_GLM", "H45", "minus_COH_novote")}, indent=1))


if __name__ == "__main__":
    {"compact": compact, "manifest": manifest, "run": run}[sys.argv[1]]()
