"""Stage-2 audit of L4 v2 (ladder_render.l4_shape_v2), a NEW version of the L4 shape method (plan v3 par. 7.4).

Synthetic profiles only (no respondent data, IPIP-5 never touched). Same code and same inputs as the audit of
manuscript par. 4.8.2: mapping_audit.audit() is imported and called UNCHANGED, on the same 160 synthetic profiles
(4 illustrative types of between_images_demo.TYPES, SD 0.25, rng 3) with the same audit rng (42).

Parts
  audit     C1-C8, K1-K4 for L4_shape (v1, reproduction of mapping-audit.json) and L4v2_shape (v2)
  K5        null controls of Appendix V, not implemented in mapping_audit.py (added here, same features/k-means):
            (a) fixed profile with nuisance only: 160 renders of one profile (type "average") with the audit's seeds;
            (b) shuffled assignment: images of the 160 profiles assigned to randomly permuted people (seed 505,
                100 shuffles; the first is the primary). Pass: ARI below the K1 permutation-null 95% quantile.
  geometry  descriptive direction check of the bouba-kiki axis on the rendered polygon (no reader): on a 9 x 9 grid
            of (A, ES) in [-1, 1]^2: circularity 4 pi area / perimeter^2, solidity (area / convex-hull area),
            3-fold harmonic share of the radius (the v1 trefoil), area (size confound). Expected for a congruent
            L4: circularity rises with A (at every ES) and with ES (at every A); the A = +1 figure is a circle.

ASSUMPTIONS (stated before running)
  A1. Pixel features F (between_images_demo.features at 96 px) are a lower bound of what any reader can use
      (as in the original audit); C4 here says whether the renderer keeps A and ES, not whether a VLM reads them.
  A2. Pass rules = Appendix V (C1 all identical; C2 0 collisions; C3 top-1 >= 0.5; C4 R^2 >= 0.5 for every ENCODED
      dimension (A, ES); C5 rho_S >= 0.5; C6 T, C >= 0.8; K1 permutation p < 0.05; K2 Jaccard > 0.75 = stable;
      K4 fidelity >= 0.8 = explicit; K5 ARI < null q95). C7, C8, kappa are reported without a threshold.
      Exclusion: C1 or C2 fails -> defective; C4 (pixel), C6 or K1 fails -> not taken to Stage 3.
  A3. L4 has no nuisance (nu irrelevant): C3 reduces to C2 and C7 = 1 by construction; K5(a) is degenerate
      (one distinct image) and reported as such.
  A4. The renderer constants of l4_shape_v2 were fixed BEFORE the first run of this audit (sha256 of its source is
      written to the JSON); no constant was tuned on audit output.
  A5. The signed readability admission (hypothesis-pretests.md, H5: congruent r >= +0.5 on A or ES with the expected
      sign, reversed r <= -0.5; VLM trait ratings on training people 100-219) needs hosted VLM calls and is NOT run
      here (GPU/API not allowed in this task); the JSON says so and gives the command.

  sensitivity (EXPLORATORY, added after the gate result was seen; does not change the gate): C6 and C4 of v1, v2
            and an ablation (v2 without constant area) on synthetic draws with profile seeds 3..8.

Seeds: 3 (profiles), 42 (audit rng, as mapping_audit), 505 (K5 shuffles), 4..8 (sensitivity draws).
usage: python l4v2_audit.py OUT.json [SHEET.png]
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
from scipy.spatial import ConvexHull
from scipy.stats import spearmanr
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import StandardScaler

import ladder_render as L
import mapping_audit as M
from between_images_demo import TYPES, features

METHODS = {"L4_shape": M.ax_method(L.l4_shape), "L4v2_shape": M.ax_method(L.l4_shape_v2)}
ENCODED = ("A", "ES")


def synthetic():
    """Exactly the profiles of mapping_audit.__main__."""
    rng = np.random.default_rng(3)
    names = list(TYPES)
    labels = rng.integers(len(names), size=160)
    Z = np.clip(np.array([TYPES[names[l]] for l in labels]) + rng.normal(0, 0.25, (160, 6)), -1, 1)
    return Z, labels


def k5(gen, Z, labels, null_q95):
    n = len(Z)
    # (a) fixed profile, nuisance only
    z0 = dict(zip(M.DIMS, TYPES["average"]))
    imgs = [gen(z0, 1000 + i) for i in range(n)]
    F = np.array([features(im / 255.0) for im in imgs])
    distinct = len({hashlib.sha256(im.tobytes()).hexdigest() for im in imgs})
    if distinct < 4:
        ari_a, note = 0.0, f"degenerate: {distinct} distinct image(s) -> one cluster, ARI = 0 by construction"
    else:
        S = StandardScaler().fit_transform(F)
        ari_a = float(adjusted_rand_score(labels, KMeans(4, n_init=10, random_state=0).fit_predict(S)))
        note = "k-means on nuisance-only renders"
    # (b) shuffled assignment
    imgs1 = [gen(dict(zip(M.DIMS, z)), 1000 + i) for i, z in enumerate(Z)]
    S1 = StandardScaler().fit_transform(np.array([features(im / 255.0) for im in imgs1]))
    rng = np.random.default_rng(505)
    aris = []
    for _ in range(100):
        perm = rng.permutation(n)
        cl = KMeans(4, n_init=10, random_state=0).fit_predict(S1[perm])
        aris.append(adjusted_rand_score(labels, cl))
    aris = np.array(aris)
    return {"fixed_profile_nuisance_only": {"profile": "TYPES['average']", "distinct_images": distinct,
                                            "ari": ari_a, "note": note, "pass": bool(ari_a < null_q95)},
            "shuffled_assignment": {"shuffles": 100, "seed": 505, "ari_primary": float(aris[0]),
                                    "ari_mean": float(aris.mean()), "ari_q95": float(np.quantile(aris, .95)),
                                    "share_below_null_q95": float((aris < null_q95).mean()),
                                    "pass": bool(aris[0] < null_q95)},
            "null_q95_used": null_q95}


def polygon_of(fn, z):
    fig = plt.figure(figsize=(1.5, 1.5), dpi=64)
    ax = fig.add_axes([0, 0, 1, 1])
    fn(ax, z)
    xy = np.asarray(ax.patches[0].get_xy(), float)
    plt.close(fig)
    if np.allclose(xy[0], xy[-1]):
        xy = xy[:-1]
    return xy


def shape_stats(xy):
    x, y = xy[:, 0], xy[:, 1]
    area = 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
    per = np.linalg.norm(np.diff(np.vstack([xy, xy[:1]]), axis=0), axis=1).sum()
    hull = ConvexHull(xy).volume
    th = np.arctan2(y, x)
    r = np.hypot(x, y)
    o = np.argsort(th)
    grid = np.linspace(-np.pi, np.pi, 1024, endpoint=False)
    rr = np.interp(grid, th[o], r[o], period=2 * np.pi)
    spec = np.abs(np.fft.rfft(rr - rr.mean()))
    return {"circularity": float(4 * np.pi * area / per ** 2), "solidity": float(area / hull),
            "harmonic3_share": float(spec[3] / max(spec[1:60].sum(), 1e-12)), "area": float(area)}


def geometry():
    vals = np.round(np.linspace(-1, 1, 9), 3)
    out = {}
    for name, fn in (("L4_shape", L.l4_shape), ("L4v2_shape", L.l4_shape_v2)):
        G = {}
        for a in vals:
            for es in vals:
                G[(a, es)] = shape_stats(polygon_of(fn, dict(E=0, A=a, ES=es, O=0, extremity=0, acquiescence=0)))
        rho_a = [spearmanr(vals, [G[(a, es)]["circularity"] for a in vals])[0] for es in vals]
        rho_es = [spearmanr(vals, [G[(a, es)]["circularity"] for es in vals])[0] for a in vals]
        areas = np.array([g["area"] for g in G.values()])
        out[name] = {
            "circularity_vs_A_spearman_per_ES": {"min": float(np.min(rho_a)), "max": float(np.max(rho_a))},
            "circularity_vs_ES_spearman_per_A": {"min": float(np.min(rho_es)), "max": float(np.max(rho_es))},
            "area_cv": float(areas.std() / areas.mean()),
            "corners": {f"A={a:+.0f},ES={es:+.0f}": G[(a, es)] for a in (1.0, -1.0) for es in (1.0, 0.0, -1.0)},
            "A=+1,ES=0 vs A=-1,ES=0": {k: [G[(1.0, 0.0)][k], G[(-1.0, 0.0)][k]] for k in G[(1.0, 0.0)]},
        }
    return out


def sheet(path):
    vals = (1, 0.5, 0, -0.5, -1)
    fig, axes = plt.subplots(5, 11, figsize=(11 * 1.25, 5 * 1.35))
    for i, es in enumerate(vals):
        for j, a in enumerate(vals):
            z = dict(E=0, A=a, ES=es, O=0, extremity=0, acquiescence=0)
            L.l4_shape(axes[i, j], z)
            L.l4_shape_v2(axes[i, j + 6], z)
            axes[i, j].set_title(f"v1 A{a:+g} ES{es:+g}", fontsize=6)
            axes[i, j + 6].set_title(f"v2 A{a:+g} ES{es:+g}", fontsize=6)
        axes[i, 5].axis("off")
    fig.suptitle("L4 shape: v1 (left, defective) and v2 (right); columns A = +1 .. -1, rows ES = +1 .. -1", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def _v2_no_area_norm(ax, z):
    """EXPLORATORY ablation, NOT a method version: l4_shape_v2 without the constant-area rescaling (axes scale 1.0)."""
    from matplotlib.patches import Polygon
    th = np.linspace(0, 2 * np.pi, L.L4V2_N, endpoint=False)
    s, g = (1 - z["A"]) / 2, L.L4V2_RAG_MAX * (1 - z["ES"]) / 2
    r = (1 - s) + s * L._l4v2_star_radius(th)
    rag = np.sin(np.outer(th, L.L4V2_FREQS) + L.L4V2_PHASES).sum(1)
    rag = rag / np.abs(np.sin(np.outer(np.linspace(0, 2 * np.pi, 20000), L.L4V2_FREQS) + L.L4V2_PHASES).sum(1)).max()
    r = r * (1 + g * rag)
    ax.add_patch(Polygon(np.column_stack([r * np.cos(th), r * np.sin(th)]), fc="0.25", ec="none"))
    ax.set_xlim(-1.3, 1.3); ax.set_ylim(-1.3, 1.3); ax.set_aspect("equal"); ax.axis("off")


def sensitivity(seeds=(3, 4, 5, 6, 7, 8)):
    """EXPLORATORY, run after the gate result was seen: C6 (T, C) and C4 (A, ES) of v1, v2 and the no-area ablation
    on other draws of the same synthetic design (profile rng seed 3 = the audit). Diagnoses whether the C6 result is
    sampling noise or systematic; nothing here changes the gate."""
    from sklearn.linear_model import RidgeCV
    from sklearn.manifold import trustworthiness
    from sklearn.model_selection import KFold
    fns = {"L4_shape": L.l4_shape, "L4v2_shape": L.l4_shape_v2, "ablation_v2_no_area_norm": _v2_no_area_norm}
    out = {k: [] for k in fns}
    for seed in seeds:
        rng = np.random.default_rng(seed)
        lab = rng.integers(len(TYPES), size=160)
        Z = np.clip(np.array([TYPES[list(TYPES)[l]] for l in lab]) + rng.normal(0, 0.25, (160, 6)), -1, 1)
        for k, fn in fns.items():
            gen = M.ax_method(fn)
            S = StandardScaler().fit_transform(np.array([features(gen(dict(zip(M.DIMS, z)), 0) / 255.0) for z in Z]))
            r2 = np.zeros((5, 6))
            for f, (tr, te) in enumerate(KFold(5, shuffle=True, random_state=0).split(Z)):
                p = RidgeCV(alphas=np.logspace(-2, 3, 12)).fit(S[tr], Z[tr]).predict(S[te])
                r2[f] = 1 - ((p - Z[te]) ** 2).sum(0) / ((Z[te] - Z[te].mean(0)) ** 2).sum(0)
            out[k].append({"seed": seed, "T": float(trustworthiness(Z, S, n_neighbors=10)),
                           "C": float(trustworthiness(S, Z, n_neighbors=10)),
                           "T_profile_A_ES_only": float(trustworthiness(Z[:, 1:3], S, n_neighbors=10)),
                           "r2_A": float(r2.mean(0)[1]), "r2_ES": float(r2.mean(0)[2])})
    summ = {}
    for k, v in out.items():
        T = np.array([x["T"] for x in v])
        summ[k] = {"T_mean": float(T.mean()), "T_min": float(T.min()), "T_max": float(T.max()),
                   "share_T>=0.8": float((T >= 0.8).mean()), "C_min": float(min(x["C"] for x in v)),
                   "r2_ES_min": float(min(x["r2_ES"] for x in v))}
    return {"note": "exploratory, after the gate; seeds of the synthetic profile draw; ablation is not a method",
            "seeds": list(seeds), "summary": summ, "per_seed": out}


def gate(m):
    r2 = m["C4_r2_per_dim"]
    rules = {
        "C1_determinism": m["C1_determinism_bit_identical"] == 1.0,
        "C2_injectivity": m["C2_feature_collisions"] == 0,
        "C3_fibre_top1>=0.5": m["C3_rerender_top1"] >= 0.5,
        "C4_r2>=0.5_encoded(A,ES)": all(r2[d] >= 0.5 for d in ENCODED),
        "C5_rsa>=0.5": m["C5_rsa_spearman"] >= 0.5,
        "C6_T,C>=0.8": m["C6_trustworthiness"] >= 0.8 and m["C6_continuity"] >= 0.8,
        "K1_perm_p<0.05": m["K_perm_p"] < 0.05,
        "K2_jaccard>0.75 (stable)": m["K_bootstrap_jaccard"] > 0.75,
        "K4_fidelity>=0.8 (explicit)": m["K_tree_fidelity_cv"] >= 0.8,
        "K5_nulls_below_q95": m["K5"]["fixed_profile_nuisance_only"]["pass"] and m["K5"]["shuffled_assignment"]["pass"],
    }
    defective = not (rules["C1_determinism"] and rules["C2_injectivity"])
    stage3 = not defective and rules["C4_r2>=0.5_encoded(A,ES)"] and rules["C6_T,C>=0.8"] and rules["K1_perm_p<0.05"]
    return {"rules": rules, "all_pass": all(rules.values()), "defective": defective, "to_stage3": stage3}


def main(out, sheet_path=None):
    warnings.filterwarnings("ignore", message="Number of distinct clusters")
    t0 = time.time()
    Z, labels = synthetic()
    src = inspect.getsource(L.l4_shape_v2) + inspect.getsource(L.l4v2_contour) + inspect.getsource(L._l4v2_star_radius)
    consts = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in vars(L).items() if k.startswith("L4V2_")}
    res = {"note": ("Stage-2 audit of L4 v2 (new version of the L4 method; v1 kept and re-audited for reproduction). "
                    "Synthetic profiles (4 types, n=160, SD 0.25, rng 3), 96 px, pixel features only; "
                    "mapping_audit.audit unchanged; K5 and geometry added here. See l4v2_audit.py docstring."),
           "renderer_v2_sha256": hashlib.sha256(src.encode()).hexdigest(), "renderer_v2_constants": consts,
           "reference_profile_space": {"K_ari": float(adjusted_rand_score(
               labels, KMeans(4, n_init=10, random_state=0).fit(StandardScaler().fit_transform(Z)).labels_))},
           "methods": {}}
    for name, gen in METHODS.items():
        m = M.audit(name, gen, Z, labels, np.random.default_rng(42))
        m["K5"] = k5(gen, Z, labels, m["K_null_ari_q95"])
        m["appendix_V_gate"] = gate(m)
        res["methods"][name] = m
    old = json.load(open(M.__file__.replace("mapping_audit.py", "mapping-audit.json")))["methods"]["L4_shape"]
    new = res["methods"]["L4_shape"]
    keys = [k for k in old if not isinstance(old[k], (dict, list, str))] + ["C4_r2_per_dim"]
    res["reproduction_v1_vs_mapping_audit_json"] = {
        "identical_scalars_and_C4": all(old[k] == new[k] for k in keys),
        "differences": {k: [old[k], new[k]] for k in keys if old[k] != new[k]}}
    res["geometry"] = geometry()
    res["readability_admission_vlm"] = {
        "status": "NOT RUN (hosted VLM calls; not allowed in this task)",
        "rule": ("hypothesis-pretests.md H5: admitted if, on training people 100-219 (2 histories), the congruent "
                 "mapping is read with r >= +0.5 of the expected sign on A or ES and the reversed with r <= -0.5"),
        "how": ("prototypes/pretest_vlm.py with l4_shape_v2 added to METHODS (trait jobs only: 120 people x 2 "
                "histories x 2 mappings = 480 calls per VLM); read trait_corr_cong / trait_corr_rev for A and ES. "
                "Not prepared further: the method does not pass Stage 2 (C6), so the admission is moot for v2")}
    res["sensitivity_exploratory"] = sensitivity()
    g = res["methods"]["L4v2_shape"]["appendix_V_gate"]
    res["verdict"] = {
        "L4v2_passes_stage2": g["all_pass"], "L4v2_to_stage3": g["to_stage3"],
        "failed_rules": [k for k, v in g["rules"].items() if not v],
        "consequence": ("Appendix V: a method failing C6 is reported and not taken to Stage 3 -> L4 v2 is NOT added "
                        "to E11e or any VLM run" if not g["to_stage3"] else "L4 v2 may go to Stage 3")}
    res["seconds"] = round(time.time() - t0, 1)
    with open(out, "w") as s:
        json.dump(res, s, indent=1)
    if sheet_path:
        sheet(sheet_path)
    for name, m in res["methods"].items():
        print(name, json.dumps(m["appendix_V_gate"]), "C4", m["C4_r2_per_dim"], "K5",
              m["K5"]["shuffled_assignment"]["ari_primary"])
    print("reproduction v1:", res["reproduction_v1_vs_mapping_audit_json"])
    print(json.dumps(res["geometry"], indent=1)[:3000])


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
