"""Stage-2 audit and admission of L4 v3 (ladder_render.l4_shape_v3 = l4_shape_v2 without constant-area rescaling).

Admission rule (knowledge/_meta/log.md, 2026-12-05, written BEFORE this run):
  (a) full Stage-2 audit on the canonical inputs (160 synthetic profiles, rng 3; audit rng 42), mapping_audit.audit
      unchanged, plus K5 (as l4v2_audit.k5): every Appendix V rule passes (l4v2_audit.gate -> all_pass);
  (b) C6 trustworthiness T >= 0.8 in at least 5 of 6 FRESH synthetic draws, profile seeds 9-14 (never used before;
      seeds 3-8 do not count); same synthetic design (4 TYPES, SD 0.25, n = 160), 96 px pixel features, k = 10;
  (c) geometry: 3-fold harmonic share of the radius at A = +1 < 0.05 (max over the ES grid of 9 values).
  Admitted only if (a), (b) and (c) all hold.
Also: v3 must equal the diagnosed ablation l4v2_audit._v2_no_area_norm pixel for pixel (definition check), and v1
is re-audited (reproduction of mapping-audit.json).
Seeds: 3, 42 (canonical), 505 (K5 shuffles), 9-14 (fresh draws).
usage: python l4v3_audit.py OUT.json
"""
import hashlib
import inspect
import json
import sys
import time
import warnings

import numpy as np
from sklearn.manifold import trustworthiness
from sklearn.preprocessing import StandardScaler

import ladder_render as L
import l4v2_audit as V2
import mapping_audit as M
from between_images_demo import TYPES, features

FRESH = (9, 10, 11, 12, 13, 14)


def fresh_T(fn, seeds=FRESH):
    gen = M.ax_method(fn)
    out = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        lab = rng.integers(len(TYPES), size=160)
        Z = np.clip(np.array([TYPES[list(TYPES)[l]] for l in lab]) + rng.normal(0, 0.25, (160, 6)), -1, 1)
        S = StandardScaler().fit_transform(np.array([features(gen(dict(zip(M.DIMS, z)), 0) / 255.0) for z in Z]))
        out.append({"seed": seed, "T": float(trustworthiness(Z, S, n_neighbors=10)),
                    "C": float(trustworthiness(S, Z, n_neighbors=10))})
    return out


def harmonic3_at_A1(fn):
    vals = np.round(np.linspace(-1, 1, 9), 3)
    return {f"ES={es:+.2f}": V2.shape_stats(V2.polygon_of(fn, dict(E=0, A=1.0, ES=es, O=0, extremity=0,
                                                                     acquiescence=0)))["harmonic3_share"]
            for es in vals}


def main(out):
    warnings.filterwarnings("ignore", message="Number of distinct clusters")
    t0 = time.time()
    Z, labels = V2.synthetic()
    src = inspect.getsource(L.l4_shape_v3) + inspect.getsource(L.l4v3_contour) + inspect.getsource(L._l4v2_star_radius)
    gen3 = M.ax_method(L.l4_shape_v3)
    abl = M.ax_method(V2._v2_no_area_norm)
    same = [np.array_equal(gen3(dict(zip(M.DIMS, z)), 0), abl(dict(zip(M.DIMS, z)), 0)) for z in Z[:40]]
    res = {"note": "Stage-2 audit + pre-registered admission of L4 v3 (see docstring); synthetic profiles only",
           "rule": "knowledge/_meta/log.md 2026-12-05 'правило для L4 v3, записано до прогона'",
           "renderer_v3_sha256": hashlib.sha256(src.encode()).hexdigest(),
           "definition_check_equals_ablation_v2_no_area_norm": {"pixel_identical": f"{sum(same)}/{len(same)}",
                                                               "pass": all(same)},
           "methods": {}}
    for name, gen in (("L4_shape", M.ax_method(L.l4_shape)), ("L4v3_shape", gen3)):
        m = M.audit(name, gen, Z, labels, np.random.default_rng(42))
        m["K5"] = V2.k5(gen, Z, labels, m["K_null_ari_q95"])
        m["appendix_V_gate"] = V2.gate(m)
        res["methods"][name] = m
    old = json.load(open(M.__file__.replace("mapping_audit.py", "mapping-audit.json")))["methods"]["L4_shape"]
    new = res["methods"]["L4_shape"]
    keys = [k for k in old if not isinstance(old[k], (dict, list, str))] + ["C4_r2_per_dim"]
    res["reproduction_v1_vs_mapping_audit_json"] = {
        "max_abs_diff_scalars": max(abs(old[k] - new[k]) for k in keys if k != "C4_r2_per_dim"),
        "C4_identical": old["C4_r2_per_dim"] == new["C4_r2_per_dim"]}
    fr = fresh_T(L.l4_shape_v3)
    h3 = harmonic3_at_A1(L.l4_shape_v3)
    g = res["methods"]["L4v3_shape"]["appendix_V_gate"]
    n_ok = sum(x["T"] >= 0.8 for x in fr)
    crit = {"a_stage2_all_appendix_V": {"pass": g["all_pass"], "failed": [k for k, v in g["rules"].items() if not v]},
            "b_fresh_T>=0.8_in_>=5_of_6": {"seeds": list(FRESH), "per_seed": fr, "n_pass": n_ok, "pass": n_ok >= 5},
            "c_harmonic3_at_A=+1_<0.05": {"per_ES": h3, "max": max(h3.values()), "pass": max(h3.values()) < 0.05}}
    res["admission"] = {**crit, "definition_check": all(same),
                        "ADMITTED": all(c["pass"] for c in crit.values()) and all(same)}
    res["geometry_v3"] = {"area_ratio_star_over_circle": V2.shape_stats(V2.polygon_of(L.l4_shape_v3, dict(
        A=-1.0, ES=1.0)))["area"] / V2.shape_stats(V2.polygon_of(L.l4_shape_v3, dict(A=1.0, ES=1.0)))["area"]}
    res["seconds"] = round(time.time() - t0, 1)
    with open(out, "w") as s:
        json.dump(res, s, indent=1)
    print(json.dumps({"gate": g, "admission": {k: (v["pass"] if isinstance(v, dict) else v)
                                               for k, v in res["admission"].items()},
                      "fresh_T": [round(x["T"], 4) for x in fr], "h3_max": crit["c_harmonic3_at_A=+1_<0.05"]["max"],
                      "repro": res["reproduction_v1_vs_mapping_audit_json"], "def": res[
                          "definition_check_equals_ablation_v2_no_area_norm"], "geom": res["geometry_v3"]}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
