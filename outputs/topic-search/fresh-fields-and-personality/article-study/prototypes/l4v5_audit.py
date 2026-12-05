"""Stage-2 audit and admission of L4 v5 (ladder_render.l4_shape_v5), the LAST iteration of the L4 shape method.

Admission rule (knowledge/_meta/log.md, 2026-12-05, written BEFORE this run), following Appendix V "Use in the paper"
(exclusion only by C1/C2 = defective and by C4 pixel, C6, K1):
  (a) canonical inputs (160 synthetic profiles, rng 3; audit rng 42; mapping_audit.audit unchanged): C1 identical,
      C2 0 collisions, C4 R^2 >= 0.5 for all six dimensions (pixel features), C6 T and C >= 0.8, K1 permutation
      p < 0.05; C3, C5, K2, K4 are reported (descriptive);
  (b) C6 T >= 0.8 in at least 5 of 6 fresh synthetic draws, profile seeds 21-26;
  (c) 3-fold harmonic share at A = +1, O = 0 < 0.05 (max over ES x acquiescence x E, as l4v4_audit);
  (d) K5 null controls pass.
  Admitted only if (a)-(d) all hold; otherwise L4 is finally not used (no further iterations).
Renderer source and constants must equal prototypes/l4v5-constants.json (frozen before the audit).
Seeds: 3, 42 (canonical), 505 (K5), 21-26 (fresh draws).
usage: python l4v5_audit.py OUT.json EXAMPLES.png
"""
import hashlib
import inspect
import json
import sys
import time
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import ladder_render as L
import l4v2_audit as V2
import l4v3_audit as V3
import mapping_audit as M

FRESH = (21, 22, 23, 24, 25, 26)
FN = L.l4_shape_v5


def frozen_check():
    rec = json.load(open(M.__file__.replace("mapping_audit.py", "l4v5-constants.json")))
    src = inspect.getsource(L.l4_shape_v5) + inspect.getsource(L.l4v5_contour) + inspect.getsource(L._l4v2_star_radius)
    consts = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in vars(L).items()
              if k.startswith(("L4V5_", "L4V4_", "L4V2_"))}
    ok = (hashlib.sha256(src.encode()).hexdigest() == rec["source_sha256"]
          and hashlib.sha256(json.dumps(consts, sort_keys=True).encode()).hexdigest() == rec["constants_sha256"])
    if not ok:
        raise SystemExit("l4_shape_v5 differs from the frozen version (l4v5-constants.json)")
    return {"source_sha256": rec["source_sha256"], "constants_sha256": rec["constants_sha256"],
            "frozen_utc": rec["frozen_utc"], "matches_frozen": True}


def gate(m):
    r2 = m["C4_r2_per_dim"]
    required = {
        "C1_determinism": m["C1_determinism_bit_identical"] == 1.0,
        "C2_injectivity": m["C2_feature_collisions"] == 0,
        "C4_r2>=0.5_all_six": all(r2[d] >= 0.5 for d in M.DIMS),
        "C6_T,C>=0.8": m["C6_trustworthiness"] >= 0.8 and m["C6_continuity"] >= 0.8,
        "K1_perm_p<0.05": m["K_perm_p"] < 0.05,
    }
    reported = {"C3_top1": m["C3_rerender_top1"], "C5_rsa": m["C5_rsa_spearman"],
                "K2_jaccard": m["K_bootstrap_jaccard"], "K2_above_0.75": m["K_bootstrap_jaccard"] > 0.75,
                "K4_fidelity": m["K_tree_fidelity_cv"]}
    return {"required": required, "all_required_pass": all(required.values()),
            "failed": [k for k, v in required.items() if not v], "reported": reported}


def harmonic3():
    out = {}
    for es in np.round(np.linspace(-1, 1, 9), 3):
        for acq in (-1.0, -0.5, 0.0, 0.5, 1.0):
            for e in (-1.0, 0.0, 1.0):
                z = dict(E=e, A=1.0, ES=es, O=0.0, extremity=0.0, acquiescence=acq)
                out[f"ES={es:+.2f},acq={acq:+.1f},E={e:+.0f}"] = V2.shape_stats(V2.polygon_of(FN, z))["harmonic3_share"]
    return out


def sheet(path):
    vals = (-1, -0.5, 0, 0.5, 1)
    fig, axes = plt.subplots(6, 5, figsize=(5 * 1.5, 6 * 1.6))
    for i, d in enumerate(M.DIMS):
        for j, v in enumerate(vals):
            z = {k: 0.0 for k in M.DIMS}
            z[d] = float(v)
            FN(axes[i, j], z)
            axes[i, j].set_title(f"{d} = {v:+g}", fontsize=7)
    fig.suptitle("L4 v5: one dimension varied, the other five at 0", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main(out, sheet_path):
    warnings.filterwarnings("ignore", message="Number of distinct clusters")
    warnings.filterwarnings("ignore", message="The least populated class")
    t0 = time.time()
    frozen = frozen_check()
    Z, labels = V2.synthetic()
    gen = M.ax_method(FN)
    m = M.audit("L4v5_shape", gen, Z, labels, np.random.default_rng(42))
    m["K5"] = V2.k5(gen, Z, labels, m["K_null_ari_q95"])
    g = gate(m)
    m["appendix_V_gate"] = g
    fr = V3.fresh_T(FN, FRESH)
    h3 = harmonic3()
    n_ok = sum(x["T"] >= 0.8 for x in fr)
    k5ok = m["K5"]["fixed_profile_nuisance_only"]["pass"] and m["K5"]["shuffled_assignment"]["pass"]
    crit = {"a_C1_C2_C4_C6_K1": {"pass": g["all_required_pass"], "failed": g["failed"]},
            "b_fresh_T>=0.8_in_>=5_of_6": {"seeds": list(FRESH), "per_seed": fr, "n_pass": n_ok, "pass": n_ok >= 5},
            "c_harmonic3_at_A=+1,O=0_<0.05": {"max": max(h3.values()), "n_configs": len(h3),
                                              "pass": max(h3.values()) < 0.05},
            "d_K5": {"pass": k5ok}}
    res = {"note": "Stage-2 audit + pre-registered admission of L4 v5 (last iteration); synthetic profiles only",
           "rule": "knowledge/_meta/log.md 2026-12-05 'правило для L4 v5 (последняя итерация)'",
           "frozen": frozen, "methods": {"L4v5_shape": m},
           "admission": {**crit, "ADMITTED": all(c["pass"] for c in crit.values())},
           "harmonic3_per_config": h3}
    res["seconds"] = round(time.time() - t0, 1)
    with open(out, "w") as s:
        json.dump(res, s, indent=1)
    sheet(sheet_path)
    print(json.dumps({"C4": m["C4_r2_per_dim"], "gate": g, "T_C": [m["C6_trustworthiness"], m["C6_continuity"]],
                      "fresh_T": [round(x["T"], 4) for x in fr], "h3_max": crit["c_harmonic3_at_A=+1,O=0_<0.05"]["max"],
                      "K5": k5ok, "K_ari": m["K_ari"], "ADMITTED": res["admission"]["ADMITTED"]}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
