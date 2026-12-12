"""Erratum, extra contrasts for the text: GPT-6.2 (800, v3.42a) against single regressions on 50 and 200 ANES people (registered v3.41 subsamples)."""
import json, numpy as np
import anes_v341 as a
from pathlib import Path
E = a.ROOT / "work/anes/erratum"
t = a.test_inputs(); yt = a.test_targets(); z = np.load(a.W / "forecasts.npz"); K = [len(o) for _, o in a.TARGETS.values()]; Y = [yt[v].to_numpy().astype(int) for v in a.TARGETS]
pl = lambda P: np.mean([np.square(P[j] - np.eye(K[j])[Y[j] - 1]).sum(1) for j in range(7)], 0)
def s(d):
    b = d[np.random.default_rng(42).integers(len(d), size=(10000, len(d)))].mean(1); return {"mean": float(d.mean()), "ci95": [float(x) for x in np.quantile(b, [.025, .975])]}
R = {}
for f in ("web.jsonl", "web2.jsonl", "web3.jsonl"):
    for l in (a.W / f).open(): q = json.loads(l); R[q["id"]] = a.parse(q.get("text") or "")
ids = [str(int(i)) for i in t.V240001]; gpt = pl([np.array([R[i][j] if R.get(i) else z[f"P1|{j}"][0] for i in ids]) for j in range(7)])
zr = np.load(E / "anes341reg.npz"); o = {"gpt800_minus_single50": s(gpt - zr["single|50"]), "gpt800_minus_single200": s(gpt - zr["single|200"])}
for m in ("glm-5.2",): o[f"{m}_minus_single200"] = s(pl([z[f"{m}|{j}"] for j in range(7)]) - zr["single|200"])
json.dump(o, open(Path(__file__).resolve().parent / "erratum-extra.json", "w"), indent=1); print(o)
