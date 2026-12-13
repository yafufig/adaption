"""Post hoc (2026-12-13): per-product table for Twin-2K-500 (40 products; no person-level data). For each product, pooled over its price
offers: human purchase share, the best released twin's share (JSON persona, GPT-4.1), the median over the 13 specifications, and the
retest share. Reads the local per-offer table written by unit_tables_local.py; writes twin-per-product.json and a markdown table."""
import json
import pandas as pd, numpy as np
d = pd.read_csv("/Users/fufig/Documents/Codex/2026-12-01/b/adaption-handoff/work/unit-tables/twin-per-offer.csv")
w = lambda x, c: float(np.average(x[c], weights=x["n"]))
rows = []
for prod, x in d.groupby("product"):
    best = x[x.spec == "JSON Persona - GPT4.1"]; ret = x[x.spec == "retest"]; specs = x[~x.spec.isin(["retest"])]
    per = specs.groupby("spec").apply(lambda s: w(s, "twin_buy"))
    rows.append({"product": prod, "n_records": int(best.n.sum()), "human_buy": w(best, "human_buy"), "twin_best": w(best, "twin_buy"), "twin_median_spec": float(per.median()), "retest": w(ret, "twin_buy")})
T = pd.DataFrame(rows).sort_values("human_buy"); T["best_minus_human"] = T.twin_best - T.human_buy
json.dump(T.to_dict("records"), open("twin-per-product.json", "w"), indent=1)
print("corr human vs best twin across products", round(np.corrcoef(T.human_buy, T.twin_best)[0, 1], 3), "| best twin over-buys in", int((T.best_minus_human > 0).sum()), "of", len(T), "| mean abs error", round(T.best_minus_human.abs().mean(), 3))
md = "| Product | Records | Human buy share | Best twin | Median of 13 specs | Retest |\n|---|---:|---:|---:|---:|---:|\n" + "\n".join(f"| {r['product'][:60]} | {r['n_records']} | {r['human_buy']:.2f} | {r['twin_best']:.2f} | {r['twin_median_spec']:.2f} | {r['retest']:.2f} |" for r in T.to_dict("records"))
open("/private/tmp/claude-501/-Users-fufig-Documents-Codex-2026-12-01-b-adaption-handoff/56724d1b-2342-407e-a8c2-421864f6e775/scratchpad/twin_prod.md", "w").write(md)
