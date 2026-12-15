"""Level-by-level comparison of language models with the cohort regression (COH), 53 model-block pairs.

For each level l in {P, G, I} the ledger gives W_l (target variance), V_l (forecast variance), b_l (slope), rho_l.
Raw risk R_l = W_l + (1 - 2 b_l) V_l; best linear rescaling of that level alone gives R_l* = W_l (1 - rho_l^2).
W_l is a property of the answers, so it is the same for every forecaster in a block. Hence the comparison of best
rescaled risks at a level reduces to the comparison of rho_l^2, which is scale-free.
Output: within-level.json (counts and medians) and within-level.csv (one row per pair)."""
import json, csv
import numpy as np
blocks = dict(json.load(open("repair-bound.json"))["blocks"])  # 53 pairs of the three-level bound
for b in ("v360", "v361"):  # ANES 2024 blocks, levels from unify_levels.py
    blocks[b] = [m for m in json.load(open(f"unify-levels-{b}.json")) if m != "COH"]
rows = []
for b, models in blocks.items():
    z = json.load(open(f"unify-levels-{b}.json")); c = z["COH"]
    for m in models:
        f = z[m]; r = {"block": b, "model": m}
        for l in "PGI":
            assert abs(f[l]["W"] - c[l]["W"]) < 1e-9
            raw = lambda x: x[l]["W"] + (1 - 2 * x[l]["b"]) * x[l]["V"]
            opt = lambda x: x[l]["W"] * (1 - x[l]["rho"] ** 2)
            r[f"{l}_COHraw_minus_LLMopt"] = raw(c) - opt(f)   # < 0: raw COH beats optimally rescaled LLM
            r[f"{l}_COHopt_minus_LLMopt"] = opt(c) - opt(f)
            r[f"{l}_rho_LLM"] = f[l]["rho"]; r[f"{l}_rho_COH"] = c[l]["rho"]
        r["I_ratio_rho2"] = f["I"]["rho"] ** 2 / c["I"]["rho"] ** 2
        rows.append(r)
def summary(rows):
  out = {"pairs": len(rows)}
  for l in "PGI":
    out[l] = {"COH_raw_beats_LLM_opt": sum(r[f"{l}_COHraw_minus_LLMopt"] < 0 for r in rows),
              "COH_opt_beats_LLM_opt": sum(r[f"{l}_COHopt_minus_LLMopt"] < 0 for r in rows),
              "median_rho_LLM": float(np.median([r[f"{l}_rho_LLM"] for r in rows])),
              "median_rho_COH": float(np.median([r[f"{l}_rho_COH"] for r in rows]))}
  q = [r["I_ratio_rho2"] for r in rows]
  out["I"]["ratio_rho2"] = {"median": float(np.median(q)), "min": float(min(q)), "max": float(max(q))}
  out["exceptions_raw"] = [(r["block"], r["model"], l) for r in rows for l in "PGI" if r[f"{l}_COHraw_minus_LLMopt"] >= 0]
  return out
out = {"seven_blocks_53": summary([r for r in rows if r["block"] not in ("v360", "v361")]),
       "anes2024_16": summary([r for r in rows if r["block"] in ("v360", "v361")]), "all": summary(rows)}
json.dump(out, open("within-level.json", "w"), indent=1)
with open("within-level.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(json.dumps(out, indent=1))
