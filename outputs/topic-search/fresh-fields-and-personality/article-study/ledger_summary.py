"""Summary of error-ledger-*.json (post hoc, 2026-12-13): medians by block of the population slope a, person evidence weight beta2, calibration
slope b, ensemble effect on boldness B and compression C, repairable share of the excess over the reference, share of compression in the level."""
import json, numpy as np
tot = {"a": [], "b2": [], "b": [], "rep": [], "C_share": []}; out = {}
for blk in ("v333", "v344", "v346", "v351", "v352", "v341", "v353", "ipipneo"):
    o = json.load(open(f"error-ledger-{blk}.json")); ref = {"ipipneo": "RIDGE400"}.get(blk, "COH")
    ms = {k: v for k, v in o.items() if k not in ("COH", "P1", "RIDGE400", "mean4", "ensemble9")}; ens = o.get("ensemble9") or o.get("mean4")
    a = [v["pop_slope_a"] for v in ms.values()]; b = [v["calib_slope_b"] for v in ms.values()]; b2 = [v["beta2_person"] for v in ms.values() if "beta2_person" in v]
    rep, add = [], []
    if ref in o:
        R = o[ref]; rr = R["O"] + R["C"] + R["I"] + R["B"]
        for v in ms.values():
            e = v["mse"] - R["mse"]; rep.append((v["O"] + v["C"] + v["I"] + v["B"] - rr) / e); add.append(v["added_info"] / v["mse"])
    csh = [v["C"] / (v["O"] + v["C"] + v["I"]) for v in ms.values()]
    for k, x in (("a", a), ("b2", b2), ("b", b), ("rep", rep), ("C_share", csh)): tot[k] += x
    medB, medC = np.median([v["B"] for v in ms.values()]), np.median([v["C"] for v in ms.values()])
    row = {"a": np.median(a), "beta2": np.median(b2) if b2 else None, "beta2_lt1": f"{sum(x < 1 for x in b2)}/{len(b2)}", "b": np.median(b), "b_lt1": f"{sum(x < 1 for x in b)}/{len(b)}",
           "ens_b": ens["calib_slope_b"] if ens else None, "ens_B_over_median_B": ens["B"] / medB if ens else None, "ens_C_over_median_C": ens["C"] / medC if ens else None,
           "repairable_share": np.median(rep) if rep else None, "C_share_of_level": np.median(csh), "added_info_pct": 100 * np.median(add) if add else None}
    out[blk] = row; print(blk, {k: (round(float(v), 2) if isinstance(v, (float, np.floating)) else v) for k, v in row.items()})
allr = {"a": np.median(tot["a"]), "beta2": np.median(tot["b2"]), "beta2_lt1": f"{sum(x < 1 for x in tot['b2'])}/{len(tot['b2'])}", "b_lt1": f"{sum(x < 1 for x in tot['b'])}/{len(tot['b'])}",
        "repairable_median": np.median(tot["rep"]), "repairable_range": [min(tot["rep"]), max(tot["rep"])], "C_share_median": np.median(tot["C_share"])}
print("ALL", {k: (np.round(v, 2).tolist() if not isinstance(v, str) else v) for k, v in allr.items()})
o = json.load(open("error-ledger-ipip4.json")); r = o["P4cv_ridge"]["mse"]; out["ipip4"] = {}
for k in ("T1_personal_lora", "H9a_text_rule", "H9b_abdurahman", "VM1", "T0_text_ridge"):
    v = o[k]; e = v["mse"] - r; out["ipip4"][k] = {"excess": e, "B_share": v["B"] / e, "level_share": (v["O"] + v["C"] + v["I"]) / e, "S_share": v["S_struct_deficit"] / e, "beta2": v["beta2_person"], "b": v["calib_slope_b"]}
    print(k, {q: round(float(w), 2) for q, w in out["ipip4"][k].items()})
out["ALL"] = {k: (v if isinstance(v, str) else np.asarray(v, float).tolist()) for k, v in allr.items()}
json.dump(out, open("error-ledger-summary.json", "w"), indent=1, default=float)
