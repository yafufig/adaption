"""v3.42a: v3.42 analysis after re-asking the 68 persons whose GPT-6.2 reply was not captured (plan v3.42a)."""
import hashlib, json, sys
import numpy as np
import anes_v341 as a
import anes_v342 as b

W = a.W; WEB3 = W / "web3.jsonl"; OUT = a.HERE / "anes-v342a-results.json"


def probs():
    t = a.test_inputs(); R = {}
    for f in (W / "web.jsonl", W / "web2.jsonl", WEB3):
        for l in f.open(): q = json.loads(l); R[q["id"]] = a.parse(q.get("text") or "")
    return t, R


def run():
    assert not OUT.exists(), "single run"
    reask = json.load(open(W / "reask_ids.json")); got = {json.loads(l)["id"] for l in WEB3.open()}; assert set(reask) <= got, "re-ask incomplete"
    t, R = probs(); z = np.load(W / "forecasts.npz"); ids = [str(int(i)) for i in t.V240001]; K = [len(o) for _, o in a.TARGETS.values()]
    G = {f"gpt|{j}": np.array([R[i][j] if R.get(i) else z[f"P1|{j}"][0] for i in ids]) for j in range(7)}
    yt = a.test_targets(); Y = [yt[v].to_numpy().astype(int) for v in a.TARGETS]; n = len(ids)
    def br(src, name, items=range(7)): return np.mean([np.square(src[f"{name}|{j}"] - np.eye(K[j])[Y[j] - 1]).sum(1) for j in items], 0)
    dr = np.random.default_rng(42).integers(n, size=(10000, n))
    def s(d): bb = d[dr].mean(1); return {"mean": float(d.mean()), "ci95": np.quantile(bb, [.025, .975]).tolist(), "ci90": np.quantile(bb, [.05, .95]).tolist()}
    invalid = sum(R.get(i) is None for i in ids); bg = br(G, "gpt")
    o = {"plan": "v3.42a", "status": "amended analysis on open data, after the v3.42 run", "n": n, "invalid_after_reask": invalid, "brier_gpt": float(bg.mean())}
    o["minus_COH"] = s(bg - br(z, "COH")); l9, h9 = o["minus_COH"]["ci90"]; lo, hi = o["minus_COH"]["ci95"]
    o["H44"] = "level (within ±0.02)" if (l9 > -b.MARGIN and h9 < b.MARGIN) else "COH ahead" if lo > 0 else "GPT-6.2 ahead" if hi < 0 else "not distinguished, not equivalent"
    o["minus_GLM"] = s(bg - br(z, "glm-5.2")); o["H45"] = "confirmed" if o["minus_GLM"]["ci95"][1] < 0 else "not confirmed"
    nv = range(1, 7); o["minus_COH_novote"] = s(br(G, "gpt", nv) - br(z, "COH", nv)); o["minus_ensemble9"] = s(bg - br(z, "ensemble9"))
    for N in (50, 200): o[f"minus_COH{N}"] = s(bg - br(z, f"COH{N}"))
    names = ["vote", "death penalty", "abortion", "guns", "immigration", "health spending", "size of govt"]
    o["per_item_minus_COH"] = {names[j]: s(np.square(G[f"gpt|{j}"] - np.eye(K[j])[Y[j] - 1]).sum(1) - np.square(z[f"COH|{j}"] - np.eye(K[j])[Y[j] - 1]).sum(1))["mean"] for j in range(7)}
    o["vote_share"] = {"gpt": G["gpt|0"].mean(0).tolist(), "COH": z["COH|0"].mean(0).tolist(), "true": (np.bincount(Y[0], minlength=4)[1:] / n).tolist()}
    OUT.write_text(json.dumps(o, indent=1) + "\n"); print(json.dumps(o, indent=1))


if __name__ == "__main__":
    {"run": run}[sys.argv[1]]()
