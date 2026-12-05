"""Stage-2 audit and admission of L4 v4 (ladder_render.l4_shape_v4), "shape on 6 dimensions" (new method).

Admission rule (knowledge/_meta/log.md, 2026-12-05, written BEFORE this run):
  (a) full Stage-2 audit on the canonical inputs (160 synthetic profiles, rng 3; audit rng 42; mapping_audit.audit
      unchanged): every Appendix V threshold - C1 identical, C2 0 collisions, C3 top-1 >= 0.5, C4 R^2 >= 0.5 for
      EVERY encoded dimension (all six), C5 rho_S >= 0.5, C6 T and C >= 0.8, K1 permutation p < 0.05,
      K2 Jaccard > 0.75, K4 tree fidelity >= 0.8;
  (b) C6 T >= 0.8 in at least 5 of 6 FRESH synthetic draws, profile seeds 15-20 (seeds 3-14 not used for the
      decision); same design (4 TYPES, SD 0.25, n = 160), 96 px pixel features, k = 10;
  (c) 3-fold harmonic share of the contour radius at A = +1 and O = 0 < 0.05 (max over ES (9 levels) x
      acquiescence (5) x E (3), extremity 0);
  (d) K5 null controls pass (as l4v2_audit.k5: fixed profile nuisance-only; shuffled assignment, seed 505).
  Admitted only if (a)-(d) all hold. Renderer source and constants must equal prototypes/l4v4-constants.json
  (frozen before the first audit); the script stops otherwise.
Seeds: 3, 42 (canonical), 505 (K5), 15-20 (fresh draws).
usage: python l4v4_audit.py OUT.json EXAMPLES.png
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

FRESH = (15, 16, 17, 18, 19, 20)


def frozen_check():
    rec = json.load(open(M.__file__.replace("mapping_audit.py", "l4v4-constants.json")))
    src = inspect.getsource(L.l4_shape_v4) + inspect.getsource(L.l4v4_contour) + inspect.getsource(L._l4v2_star_radius)
    consts = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in vars(L).items()
              if k.startswith(("L4V4_", "L4V2_"))}
    ok_src = hashlib.sha256(src.encode()).hexdigest() == rec["source_sha256"]
    ok_c = hashlib.sha256(json.dumps(consts, sort_keys=True).encode()).hexdigest() == rec["constants_sha256"]
    if not (ok_src and ok_c):
        raise SystemExit("l4_shape_v4 differs from the frozen version (l4v4-constants.json)")
    return {"source_sha256": rec["source_sha256"], "constants_sha256": rec["constants_sha256"],
            "frozen_utc": rec["frozen_utc"], "matches_frozen": True}


def gate6(m):
    r2 = m["C4_r2_per_dim"]
    rules = {
        "C1_determinism": m["C1_determinism_bit_identical"] == 1.0,
        "C2_injectivity": m["C2_feature_collisions"] == 0,
        "C3_fibre_top1>=0.5": m["C3_rerender_top1"] >= 0.5,
        "C4_r2>=0.5_all_six": all(r2[d] >= 0.5 for d in M.DIMS),
        "C5_rsa>=0.5": m["C5_rsa_spearman"] >= 0.5,
        "C6_T,C>=0.8": m["C6_trustworthiness"] >= 0.8 and m["C6_continuity"] >= 0.8,
        "K1_perm_p<0.05": m["K_perm_p"] < 0.05,
        "K2_jaccard>0.75": m["K_bootstrap_jaccard"] > 0.75,
        "K4_fidelity>=0.8": m["K_tree_fidelity_cv"] >= 0.8,
    }
    return {"rules": rules, "all_pass": all(rules.values()), "failed": [k for k, v in rules.items() if not v]}


def harmonic3():
    out = {}
    for es in np.round(np.linspace(-1, 1, 9), 3):
        for acq in (-1.0, -0.5, 0.0, 0.5, 1.0):
            for e in (-1.0, 0.0, 1.0):
                z = dict(E=e, A=1.0, ES=es, O=0.0, extremity=0.0, acquiescence=acq)
                out[f"ES={es:+.2f},acq={acq:+.1f},E={e:+.0f}"] = V2.shape_stats(V2.polygon_of(L.l4_shape_v4, z))[
                    "harmonic3_share"]
    return out


def sheet(path):
    vals = (-1, -0.5, 0, 0.5, 1)
    fig, axes = plt.subplots(6, 5, figsize=(5 * 1.5, 6 * 1.6))
    for i, d in enumerate(M.DIMS):
        for j, v in enumerate(vals):
            z = {k: 0.0 for k in M.DIMS}
            z[d] = float(v)
            L.l4_shape_v4(axes[i, j], z)
            axes[i, j].set_title(f"{d} = {v:+g}", fontsize=7)
    fig.suptitle("L4 v4: one dimension varied, the other five at 0", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main(out, sheet_path):
    warnings.filterwarnings("ignore", message="Number of distinct clusters")
    t0 = time.time()
    frozen = frozen_check()
    Z, labels = V2.synthetic()
    gen = M.ax_method(L.l4_shape_v4)
    m = M.audit("L4v4_shape", gen, Z, labels, np.random.default_rng(42))
    m["K5"] = V2.k5(gen, Z, labels, m["K_null_ari_q95"])
    g = gate6(m)
    m["appendix_V_gate"] = g
    fr = V3.fresh_T(L.l4_shape_v4, FRESH)
    h3 = harmonic3()
    n_ok = sum(x["T"] >= 0.8 for x in fr)
    k5ok = m["K5"]["fixed_profile_nuisance_only"]["pass"] and m["K5"]["shuffled_assignment"]["pass"]
    crit = {"a_stage2_all_appendix_V": {"pass": g["all_pass"], "failed": g["failed"]},
            "b_fresh_T>=0.8_in_>=5_of_6": {"seeds": list(FRESH), "per_seed": fr, "n_pass": n_ok, "pass": n_ok >= 5},
            "c_harmonic3_at_A=+1,O=0_<0.05": {"max": max(h3.values()), "n_configs": len(h3),
                                              "pass": max(h3.values()) < 0.05},
            "d_K5": {"pass": k5ok}}
    res = {"note": "Stage-2 audit + pre-registered admission of L4 v4 (see docstring); synthetic profiles only",
           "rule": "knowledge/_meta/log.md 2026-12-05 'правило для L4 v4, записано до прогона'",
           "frozen": frozen, "methods": {"L4v4_shape": m},
           "admission": {**crit, "ADMITTED": all(c["pass"] for c in crit.values())},
           "harmonic3_per_config": h3, "seconds": None}
    res["seconds"] = round(time.time() - t0, 1)
    with open(out, "w") as s:
        json.dump(res, s, indent=1)
    sheet(sheet_path)
    print(json.dumps({"C4": m["C4_r2_per_dim"], "gate": g, "fresh_T": [round(x["T"], 4) for x in fr],
                      "fresh_C": [round(x["C"], 4) for x in fr], "h3_max": crit["c_harmonic3_at_A=+1,O=0_<0.05"]["max"],
                      "K5": {k: m["K5"][k]["pass"] for k in ("fixed_profile_nuisance_only", "shuffled_assignment")},
                      "ADMITTED": res["admission"]["ADMITTED"]}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
