"""Post hoc, descriptive: where models win and lose against COH on ANES 2024, by item and by subgroup."""
import json
import numpy as np
import anes_v341 as a
t, yt = a.test_inputs(), a.test_targets(); z = np.load(a.W / "forecasts.npz"); K = [len(o) for _, o in a.TARGETS.values()]
Y = [yt[v].to_numpy().astype(int) for v in a.TARGETS]; names = ["vote", "death penalty", "abortion", "guns", "immigration", "health spending", "size of govt"]
def pb(m): return np.stack([np.square(z[f"{m}|{j}"] - np.eye(K[j])[Y[j] - 1]).sum(1) for j in range(7)], 1)  # person x item
coh = pb("COH"); dr = np.random.default_rng(42).integers(800, size=(4000, 800))
def ci(d, rows):
    d = d[rows]; b = d[np.random.default_rng(42).integers(len(d), size=(4000, len(d)))].mean(1); return [round(float(d.mean()), 3), round(float(np.quantile(b, .025)), 3), round(float(np.quantile(b, .975)), 3)]
groups = {"party: Democrat (1-3)": t.V241227x <= 3, "party: independent (4)": t.V241227x == 4, "party: Republican (5-7)": t.V241227x >= 5,
          "ideology: haven't thought": t.V241177 == 99, "race: white": t.V241501x == 1, "race: Black": t.V241501x == 2, "race: Hispanic": t.V241501x == 3,
          "race: other": t.V241501x >= 4, "age < 35": t.V241458x < 35, "age 65+": t.V241458x >= 65, "no degree (1-3)": t.V241465x <= 3, "degree (4-5)": t.V241465x >= 4,
          "attention: always/most": t.V241004 <= 2, "attention: some/never": t.V241004 >= 4, "religion: evangelical": t.V241445x == 2, "religion: none": t.V241445x == 9}
out = {"note": "post hoc, descriptive; difference = model Brier minus COH Brier (negative = model better)", "items": {}, "groups": {}}
allr = np.ones(800, bool)
for m in ("glm-5.2", "ensemble9", "qwen3.5-397b"):
    d = pb(m) - coh
    out["items"][m] = {names[j]: ci(d[:, j], allr) for j in range(7)}
    out["groups"][m] = {g: [int(r.sum())] + ci(d.mean(1), r.to_numpy()) for g, r in groups.items()}
w = np.arange(800) < 200; d = pb("COH") * 0  # placeholder
gw = json.load(open("anes-v341-results.json"))
json.dump(out, open("anes-breakdown.json", "w"), indent=1)
for m in out["items"]:
    print("\n==", m, "by item:"); [print(f"  {k:16s} {v}") for k, v in out["items"][m].items()]
    print("   by group:"); [print(f"  {k:28s} n={v[0]:3d} {v[1:]}") for k, v in out["groups"][m].items()]
