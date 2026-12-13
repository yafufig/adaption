"""Derived numbers for draft-math-images.md (post hoc, 2026-12-13): entropy of the stated political views in each v3.35 sample, information
about stated politics retained at each link (Gaussian-equivalent bits / entropy), and the count of significant estimates for hidden traits.
Reads img-math-chain.json and the private profiles; writes img-math-summary.json (aggregates only)."""
import json
import numpy as np, pandas as pd
from img_math_common import G35
C = json.load(open("img-math-chain.json")); P = pd.read_csv(G35 / "profiles_private.csv"); out = {}
for gen in ("gpt", "nano"):
    ids = range(40) if gen == "gpt" else range(20); pv = P.set_index("pid").loc[list(ids)].polviews
    p = pv.value_counts(normalize=True).to_numpy(); H = float(-(p * np.log2(p)).sum()); T = C[gen]["targets"]
    ret = {s: {"R2": v["est"], "bits": v["bits"], "share_of_H": v["bits"] / H, "p": v["p_perm"]} for s, v in T["polviews_stated"].items()}
    hidden = [t for t in T if not t.endswith("_stated")]; tests = [(t, s, v["est"], v["p_perm"]) for t in hidden for s, v in T[t].items()]
    out[gen] = {"H_polviews_bits": H, "polviews_retained": ret, "hidden_tests": len(tests), "hidden_significant": [x for x in tests if x[3] < 0.05],
                "hidden_positive_estimates": sum(x[2] > 0 for x in tests)}
    print(gen, "H", round(H, 2), {s: (round(v["R2"], 2), round(v["bits"], 2), round(v["share_of_H"], 2)) for s, v in ret.items()}, "| hidden sig:", [(a, b, round(c, 3)) for a, b, c, _ in out[gen]["hidden_significant"]], "of", len(tests), "| positive", out[gen]["hidden_positive_estimates"])
json.dump(out, open("img-math-summary.json", "w"), indent=1, default=float)
