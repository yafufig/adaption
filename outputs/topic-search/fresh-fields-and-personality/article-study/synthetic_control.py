"""Task 3' / E1: synthetic calibration of the pairing contrast C (plan v3 §4).

Question: does the within-key permutation contrast C(P4) stay at zero where no item-level pairing
exists by construction (N0), what does a factor model with empirical loadings produce (N1), and does C
detect an item-specific "history item -> target item" component of empirical size (N2, power)?

Data. Generator parameters come only from the 2 000 TRAINING people of IPIP-4 (load_ipip offset=10800).
The IPIP-4 test half is read once, only to recompute the already published empirical C(P4)
(≈0.090, R6) for the descriptive decomposition. IPIP-5 is never touched.

ASSUMPTIONS (stated before any synthetic run)
A1. Generator = 5-factor sklearn FactorAnalysis on the 50 items standardised with training means/SDs.
    Continuous responses z = f·W + e, f ~ N(0, I5), e_j ~ N(0, psi_j) (FA uniquenesses).
A2. Rounding: each item's continuous value is cut into 1..5 at sigma_j·Phi^-1(cumulative category share),
    shares from the training IPIP-4 responses; sigma_j is the model-implied SD (incl. nuance in N2), so the
    synthetic marginals equal the empirical ones in expectation. FA is fitted to Pearson correlations of
    5-point data and then re-discretised (double attenuation); accepted as in the plan/premortem.
A3. Groups "domain x key" = 10 groups (5 domains x keyed +/-), POSITIVE codebook of adapter_identity_ipip.
    N0 replaces, within each group, the loading rows (all 5 factors, incl. cross-loadings), the uniqueness
    and the probit cut points by the group mean -> items of a group are exchangeable, the within-key
    shuffle is an exact symmetry of the joint law.
A4. N2 nuance: target_t += sum_i B[i,t]·e_i over the 40 history items (E, A, ES, O), e_i = the item's
    UNIQUE part (pure item-specific, factor structure unchanged). B ~ N(0, s^2) iid, a fresh B per
    synthetic set (seeded). s = lambda x s_emp.
A5. Empirical nuance scale (proposal; justification written to JSON): on the real training IPIP-4,
    for each history h, residual r = z_C - E_FA[z_C | z_h] (FA conditional expectation, as rival P3) is
    OLS-regressed on z_h. Signal SD of the 2x20x10 coefficients = sqrt(mean(beta^2) - mean(SE^2))
    (sampling noise removed). s_emp is the B scale for which the SAME estimator, applied to a large
    synthetic sample (n=100 000, rounded, re-standardised, FA refitted) under N1+nuance, returns the same
    signal SD (two fixed-point iterations, analytic start).
A6. C(P4) = adapter_identity_ridge_reference.ridge_reference -> r1a_increment (ridge alpha=30 with
    standardisation; real history minus mean of within-key shuffles, rng 1974; histogram pairs, seed 8149;
    centred score; pair bootstrap seed 42, 10 000 draws as frozen). SHUFFLES is patched 8 -> 4 (plan: 4).
A7. C(P2): domain scores of the history (adapter_identity_r6.domain_scores) -> ridge alpha=30 (predict),
    scored by the R6-ladder code path (experiment.scores, same shuffles/pairs/draws). Domain scores are
    invariant under within-key shuffles, so C(P2) = 0 up to float rounding: an exact-zero code check.
    The mirror path is verified against ridge_reference on P4 (max abs difference reported).
A8. S1(P4) = adapter_identity_r4.correlations(d, y - P4) with d = P4(real) - mean P4(shuffled), the two
    histories concatenated as in R4; R4 verdict, threshold 0.02. Bootstrap over people: 2 000 draws
    (seed 42) instead of 10 000 for speed (deviation, recorded).
A10. Supplementary (added after the smoke test, not pre-registered, descriptive only): N0 loadings +
    nuance at lambda=1, and the share of N2 sets whose C(P4) exceeds the 95th percentile of C(P4) under N1
    (power against the loading-only null rather than against zero).
A9. Synthetic sets are independent: seed = SeedSequence([20261204, condition, set]).
"""

import argparse
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path
from unittest.mock import patch

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import numpy as np
from scipy.stats import norm
from sklearn.decomposition import FactorAnalysis

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import adapter_identity_lora as experiment  # noqa: E402
import adapter_identity_ridge_reference as rr  # noqa: E402
from adapter_identity_audit import predict, shuffle_within_key, summary  # noqa: E402
from adapter_identity_ipip import load_ipip  # noqa: E402
from adapter_identity_r4 import correlations, verdict  # noqa: E402
from adapter_identity_r6 import DOMAIN, KEYS, TARGET, domain_scores  # noqa: E402

ARCHIVE = (Path(__file__).resolve().parents[4] / "work" / "adapter-evidence/ipip50.zip")
IPIP4_OFFSET = 10800
TRAIN, TEST = 2000, 1600
PERMUTATIONS = 4
S1_DRAWS = 2000
ROOT_SEED = 20261204
CONDITIONS = {"N0": ("equal", 0.0), "N1": ("empirical", 0.0), "N2_lambda0.5": ("empirical", 0.5),
              "N2_lambda1": ("empirical", 1.0), "N2_lambda2": ("empirical", 2.0),
              # supplementary, NOT pre-registered: power of C for nuance alone, without loading heterogeneity
              "SUPP_N0_plus_nuance_lambda1": ("equal", 1.0)}
GROUPS = [np.flatnonzero((DOMAIN == d) & (KEYS == k)) for d in range(5) for k in (-1.0, 1.0)]


# ---- generator ----------------------------------------------------------------------------------

def fit_generator(train):
    x = train.astype(float)
    z = (x - x.mean(0)) / x.std(0)
    fa = FactorAnalysis(n_components=5, random_state=0).fit(z)
    shares = np.stack([(train == c).mean(0) for c in range(1, 6)], axis=1)       # 50 x 5
    probit = norm.ppf(np.clip(np.cumsum(shares, axis=1)[:, :4], 1e-6, 1 - 1e-6))  # 50 x 4
    return {"W": fa.components_.copy(), "psi": fa.noise_variance_.copy(), "probit": probit, "shares": shares}


def equalise(gen):
    out = {k: v.copy() for k, v in gen.items()}
    for g in GROUPS:
        out["W"][:, g] = gen["W"][:, g].mean(axis=1, keepdims=True)
        out["psi"][g] = gen["psi"][g].mean()
        out["probit"][g] = gen["probit"][g].mean(axis=0)
    return out


def history_items(histories):
    return np.concatenate([cols for cols, _ in histories])


def simulate(gen, n, rng, nuance_scale, hist):
    W, psi = gen["W"], gen["psi"]
    f = rng.standard_normal((n, W.shape[0]))
    e = rng.standard_normal((n, W.shape[1])) * np.sqrt(psi)
    z = f @ W + e
    var = (W ** 2).sum(0) + psi
    B = None
    if nuance_scale > 0:
        B = rng.standard_normal((len(hist), len(TARGET))) * nuance_scale
        z[:, TARGET] += e[:, hist] @ B
        var[TARGET] += (B ** 2 * psi[hist][:, None]).sum(0)
    cuts = gen["probit"] * np.sqrt(var)[:, None]                                  # 50 x 4
    y = 1 + (z[:, :, None] > cuts[None]).sum(axis=2)
    return y.astype(np.int64), B


def fidelity(gen, gen0, train, histories):
    """Assumption check: marginals and inter-item correlations of a large N1 / N0 sample vs real training."""
    hist = history_items(histories)
    real = np.corrcoef(train.astype(float), rowvar=False)
    off = ~np.eye(50, dtype=bool)
    out = {}
    for name, g in (("N1", gen), ("N0", gen0)):
        data, _ = simulate(g, 200_000, np.random.default_rng([ROOT_SEED, 97, int(name[1])]), 0.0, hist)
        shares = np.stack([(data == c).mean(0) for c in range(1, 6)], axis=1)
        syn = np.corrcoef(data.astype(float), rowvar=False)
        hc = np.ix_(hist, TARGET)
        out[name] = {"max_abs_category_share_diff_vs_real": float(np.abs(shares - gen["shares"]).max()),
                     "rms_corr_diff_all_pairs": float(np.sqrt(np.mean((syn - real)[off] ** 2))),
                     "mean_abs_corr_real": float(np.abs(real[off]).mean()),
                     "mean_abs_corr_synthetic": float(np.abs(syn[off]).mean()),
                     "history_target_rms_corr_diff": float(np.sqrt(np.mean((syn[hc] - real[hc]) ** 2))),
                     "history_target_mean_abs_corr_real": float(np.abs(real[hc]).mean()),
                     "history_target_mean_abs_corr_synthetic": float(np.abs(syn[hc]).mean())}
    return out


# ---- empirical nuance scale ---------------------------------------------------------------------

def residual_coefficients(data, histories):
    """OLS of the FA-residual of the 10 C items on each 20-item history; returns signal SD estimate."""
    x = data.astype(float)
    z = (x - x.mean(0)) / x.std(0)
    fa = FactorAnalysis(n_components=5, random_state=0).fit(z)
    cov = fa.components_.T @ fa.components_ + np.diag(fa.noise_variance_)
    betas, ses = [], []
    for cols, _ in histories:
        expected = z[:, cols] @ (cov[np.ix_(TARGET, cols)] @ np.linalg.pinv(cov[np.ix_(cols, cols)])).T
        r = z[:, TARGET] - expected
        X = np.column_stack([np.ones(len(z)), z[:, cols]])
        coef, *_ = np.linalg.lstsq(X, r, rcond=None)
        resid = r - X @ coef
        sigma2 = (resid ** 2).sum(0) / (len(z) - X.shape[1])
        diag = np.diag(np.linalg.inv(X.T @ X))[1:]
        betas.append(coef[1:])
        ses.append(np.sqrt(diag[:, None] * sigma2[None]))
    beta, se = np.concatenate(betas), np.concatenate(ses)
    raw = float(np.sqrt(np.mean(beta ** 2)))
    noise = float(np.sqrt(np.mean(se ** 2)))
    signal = float(np.sqrt(max(0.0, np.mean(beta ** 2) - np.mean(se ** 2))))
    return {"rms_coefficient": raw, "rms_standard_error": noise, "signal_sd": signal,
            "mean_coefficient": float(beta.mean()), "n_coefficients": int(beta.size)}


def calibrate_nuance(gen, histories, target_sd, n=100_000, iterations=2):
    hist = history_items(histories)
    W, psi = gen["W"], gen["psi"]
    cov0 = W.T @ W + np.diag(psi)
    # analytic start: population beta = Sigma_hh^-1 Psi_h B_h, per history
    rng = np.random.default_rng(ROOT_SEED + 7)
    ratios = []
    for _ in range(20):
        B = rng.standard_normal((len(hist), len(TARGET)))
        parts, start = [], 0
        for cols, _ in histories:
            Bh = B[start:start + len(cols)]
            start += len(cols)
            parts.append(np.linalg.solve(cov0[np.ix_(cols, cols)], psi[cols][:, None] * Bh))
        ratios.append(np.sqrt(np.mean(np.concatenate(parts) ** 2)) / np.sqrt(np.mean(B ** 2)))
    scale = target_sd / float(np.mean(ratios))
    trace = [{"iteration": 0, "scale": scale, "source": "analytic population coefficient, continuous scale"}]
    for it in range(1, iterations + 1):
        measured = []
        for rep in range(2):
            data, _ = simulate(gen, n, np.random.default_rng([ROOT_SEED, 99, it, rep]), scale, hist)
            measured.append(residual_coefficients(data, histories)["signal_sd"])
        got = float(np.mean(measured))
        trace.append({"iteration": it, "scale_tested": scale, "synthetic_signal_sd": got})
        scale = scale * target_sd / got
    # baseline: estimator under N1 (no nuance) on a large sample, should be ~0
    base = residual_coefficients(simulate(gen, n, np.random.default_rng([ROOT_SEED, 98]), 0.0, hist)[0], histories)
    return scale, trace, base


# ---- C, S1 per data set -------------------------------------------------------------------------

def p2_contrast(train, test, histories, u, v, draws, forecast):
    """R6-ladder code path: scores(real) - scores(mean of 4 within-key shuffles), rng 1974."""
    truth = test[:, TARGET].astype(float)
    y = train[:, TARGET].astype(float)
    rng = np.random.default_rng(1974)
    real, perm = [], []
    for cols, groups in histories:
        known = test[:, cols]
        shuffled = [shuffle_within_key(known, groups, rng) for _ in range(PERMUTATIONS)]
        real.append(experiment.scores(forecast(train[:, cols], known, y, cols), truth, u, v)[1])
        avg = np.mean([forecast(train[:, cols], s, y, cols) for s in shuffled], axis=0)
        perm.append(experiment.scores(avg, truth, u, v)[1])
    return np.column_stack(real) - np.column_stack(perm)


def p2_forecast(fit, known, y, cols):
    return predict(domain_scores(fit, cols), domain_scores(known, cols), y)


def p4_forecast(fit, known, y, cols):
    return predict(fit, known, y)


def evaluate_set(train, test, histories):
    with patch.object(rr, "SHUFFLES", PERMUTATIONS):
        reference, local, draws = rr.ridge_reference(train, test, sources=histories, target=TARGET)
    u, v = local["u"], local["v"]
    c_p4 = reference["r1a_increment"]
    c_p2_values = p2_contrast(train, test, histories, u, v, draws, p2_forecast)
    c_p2 = summary(c_p2_values, draws)
    y = test[:, TARGET].astype(float)
    d = np.concatenate([f["ridge"] - f["ridge_input_shuffled"] for f in local["forecasts"]], axis=1)
    e = np.concatenate([y - f["ridge"] for f in local["forecasts"]], axis=1)
    s1_draws = np.random.default_rng(42).integers(len(y), size=(S1_DRAWS, len(y)))
    s1 = correlations(d, e, s1_draws)
    return {"C_P4": c_p4["mean"], "C_P4_lo": c_p4["conditional_pair_bootstrap_95_ci"][0],
            "C_P4_hi": c_p4["conditional_pair_bootstrap_95_ci"][1],
            "C_P4_world": reference["r1b_increment"]["mean"],
            "C_P4_world_lo": reference["r1b_increment"]["conditional_pair_bootstrap_95_ci"][0],
            "ridge_centered": reference["ridge_centered"]["mean"],
            "C_P2": c_p2["mean"], "C_P2_maxabs": float(np.abs(c_p2_values).max()),
            "C_P2_lo": c_p2["conditional_pair_bootstrap_95_ci"][0],
            "S1": s1["mean"], "S1_lo": s1["ci95"][0], "S1_hi": s1["ci95"][1], "S1_verdict": verdict(s1["ci95"]),
            "pairs": reference["pairs"]}


def run_one(job):
    name, index, gen, scale, histories = job
    cond = list(CONDITIONS).index(name)
    seed = [ROOT_SEED, cond, index]
    rng = np.random.default_rng(seed)
    data, _ = simulate(gen, TRAIN + TEST, rng, scale, history_items(histories))
    t0 = time.time()
    out = evaluate_set(data[:TRAIN], data[TRAIN:], histories)
    out.update({"condition": name, "set": index, "seed": seed, "seconds": time.time() - t0})
    return out


def aggregate(rows):
    arr = lambda k: np.array([r[k] for r in rows], dtype=float)
    q = lambda x: np.quantile(x, [.025, .5, .975]).tolist()
    c, lo, s1 = arr("C_P4"), arr("C_P4_lo"), arr("S1")
    share = float((lo > 0).mean())
    n = len(rows)
    verdicts = {}
    for r in rows:
        verdicts[r["S1_verdict"]] = verdicts.get(r["S1_verdict"], 0) + 1
    return {
        "sets": n,
        "C_P4": {"mean": float(c.mean()), "sd": float(c.std(ddof=1)), "q025_q50_q975": q(c),
                 "mc_se_of_mean": float(c.std(ddof=1) / np.sqrt(n))},
        "share_C_P4_lower_bound_gt0": share,
        "share_C_P4_lower_bound_gt0_mc_se": float(np.sqrt(share * (1 - share) / n)),
        "share_C_P4_upper_bound_lt0": float((arr("C_P4_hi") < 0).mean()),
        "C_P4_world_shuffle": {"mean": float(arr("C_P4_world").mean()),
                               "share_lower_bound_gt0": float((arr("C_P4_world_lo") > 0).mean())},
        "ridge_centered_assignment_mean": float(arr("ridge_centered").mean()),
        "C_P2": {"mean": float(arr("C_P2").mean()), "max_abs_pair_value_any_set": float(arr("C_P2_maxabs").max()),
                 "share_lower_bound_gt0": float((arr("C_P2_lo") > 0).mean())},
        "S1_P4": {"mean": float(s1.mean()), "sd": float(s1.std(ddof=1)), "q025_q50_q975": q(s1),
                  "share_lower_bound_gt0": float((arr("S1_lo") > 0).mean()), "R4_verdict_counts": verdicts},
        "seconds_per_set_mean": float(arr("seconds").mean()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sets", type=int, default=200)
    parser.add_argument("--processes", type=int, default=3)
    parser.add_argument("--output", type=Path, default=HERE / "synthetic-control.json")
    parser.add_argument("--local", type=Path, default=(Path(__file__).resolve().parents[4] / "work" / "synthetic-control"))
    args = parser.parse_args()
    started = time.time()
    train, test, _, histories, *_ = load_ipip(ARCHIVE, offset=IPIP4_OFFSET)
    assert sorted(np.concatenate([g for g in GROUPS])) == list(range(50))
    for cols, groups in histories:   # history groups of load_ipip are the domain x key groups
        for g in groups:
            assert any(set(cols[g]) == set(G) for G in GROUPS)

    gen = fit_generator(train)
    gen0 = equalise(gen)
    checks = fidelity(gen, gen0, train, histories)
    empirical_nuance = residual_coefficients(train, histories)
    scale, trace, n1_estimator = calibrate_nuance(gen, histories, empirical_nuance["signal_sd"])

    # empirical C on the already-opened IPIP-4 test half (re-analysis; reproduces R6 0.0902)
    emp = evaluate_set(train, test, histories)
    with patch.object(rr, "SHUFFLES", PERMUTATIONS):
        ref, local, draws = rr.ridge_reference(train, test, sources=histories, target=TARGET)
    mirror = p2_contrast(train, test, histories, local["u"], local["v"], draws, p4_forecast)
    mirror_check = float(np.abs(mirror - local["r1a"]).max())

    jobs = []
    for name, (kind, lam) in CONDITIONS.items():
        g = gen0 if kind == "equal" else gen
        jobs += [(name, i, g, lam * scale, histories) for i in range(args.sets)]
    t0 = time.time()
    with Pool(args.processes) as pool:
        rows = pool.map(run_one, jobs, chunksize=4)
    wall = time.time() - t0

    args.local.mkdir(parents=True, exist_ok=True)
    (args.local / f"per-set-{args.sets}.json").write_text(json.dumps(rows) + "\n")
    by = {name: aggregate([r for r in rows if r["condition"] == name]) for name in CONDITIONS}
    n0, n2 = by["N0"]["share_C_P4_lower_bound_gt0"], by["N2_lambda1"]["share_C_P4_lower_bound_gt0"]
    n1_mean = by["N1"]["C_P4"]["mean"]
    n1_q95 = float(np.quantile([r["C_P4"] for r in rows if r["condition"] == "N1"], 0.95))
    result = {
        "task": "3' / E1 synthetic calibration of the pairing contrast C (text-vs-cohort-plan-v3 §4)",
        "status": "generator fitted on IPIP-4 training people only; IPIP-4 test used only for the already "
                  "published empirical C; IPIP-5 not read",
        "assumptions": [line.strip() for line in __doc__.split("ASSUMPTIONS")[1].split("\n") if line.strip()][1:],
        "design": {"sets_per_condition": args.sets, "people": TRAIN + TEST, "train": TRAIN, "test": TEST,
                   "permutations": PERMUTATIONS, "ridge_alpha": 30,
                   "C_bootstrap": "10 000 pair draws, seed 42 (frozen ridge_reference)",
                   "S1_bootstrap": f"{S1_DRAWS} person draws, seed 42 (deviation from 10 000, speed)",
                   "seeds": f"numpy default_rng(SeedSequence([{ROOT_SEED}, condition_index, set_index])), "
                            f"condition_index = position in {list(CONDITIONS)}",
                   "conditions": {k: {"loadings": v[0], "lambda": v[1], "nuance_scale_s": v[1] * scale}
                                  for k, v in CONDITIONS.items()}},
        "generator": {"factor_analysis": "sklearn FactorAnalysis(n_components=5, random_state=0) on z-scored items",
                      "mean_uniqueness": float(gen["psi"].mean()),
                      "target_C_loading_rows_sd_within_groups": float(np.mean(
                          [gen["W"][:, g].std(axis=1).mean() for g in GROUPS])),
                      "groups": [g.tolist() for g in GROUPS]},
        "nuance_scale": {
            "definition": "Empirical estimate = signal SD of OLS coefficients of the FA-residual of the 10 "
                          "standardised C items on each standardised 20-item history (real IPIP-4 training, "
                          "2x20x10 coefficients), noise-corrected: sqrt(mean beta^2 - mean SE^2). The generator "
                          "scale s_emp is calibrated so that the same estimator on a 100 000-person synthetic "
                          "sample (N1 + nuance through item unique parts, rounded) returns the same value.",
            "justification": "Residualising on the FA conditional expectation removes what the 5-factor model "
                             "(the N1 generator) already explains, so what remains in the coefficients is the "
                             "item-to-item link beyond factors - exactly the component N2 adds. Noise correction "
                             "removes the part of the coefficient spread due to n = 2 000 sampling error; matching "
                             "on the same estimator under the generator removes rounding attenuation and FA "
                             "refitting absorption. Injecting through unique parts keeps the factor structure "
                             "(and thus the N1 part of C) unchanged.",
            "empirical_estimator_ipip4_train": empirical_nuance,
            "estimator_under_N1_large_sample": n1_estimator,
            "calibration_trace": trace,
            "s_emp": scale,
        },
        "empirical_ipip4_test": {
            "C_P4": {"mean": emp["C_P4"], "ci95": [emp["C_P4_lo"], emp["C_P4_hi"]]},
            "C_P4_world_shuffle": emp["C_P4_world"], "ridge_centered_assignment": emp["ridge_centered"],
            "C_P2": emp["C_P2"], "C_P2_max_abs_pair_value": emp["C_P2_maxabs"],
            "S1_P4": {"mean": emp["S1"], "ci95": [emp["S1_lo"], emp["S1_hi"]], "verdict": emp["S1_verdict"]},
            "mirror_code_path_vs_ridge_reference_max_abs_diff": mirror_check,
        },
        "generator_fidelity_checks": checks,
        "conditions": by,
        "criteria": {
            "N0_share_lower_bound_gt0": n0, "N0_threshold": 0.075, "N0_pass": bool(n0 <= 0.075),
            "N2_lambda1_share_lower_bound_gt0": n2, "N2_threshold": 0.80, "N2_pass": bool(n2 >= 0.80),
            "scenario_G_triggered": bool(n0 > 0.075),
            "note": "N1 (lambda=0, empirical loadings) already gives the N2 share; see power_against_N1_null",
        },
        "power_against_N1_null_descriptive": {
            "N1_C_P4_q95": n1_q95,
            **{f"{k}_share_C_P4_gt_N1_q95": float(np.mean([r["C_P4"] > n1_q95 for r in rows if r["condition"] == k]))
               for k in CONDITIONS if k.startswith("N2") or k.startswith("SUPP")},
        },
        "decomposition_empirical_C_P4": {
            "empirical": emp["C_P4"], "from_loadings_C_under_N1": n1_mean,
            "from_nuance_empirical_minus_N1": emp["C_P4"] - n1_mean,
            "N1_mean_premortem_reference": 0.098,
        },
        "timing": {"wall_seconds_synthetic": wall, "total_seconds": time.time() - started,
                   "processes": args.processes},
    }
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"criteria": result["criteria"], "decomposition": result["decomposition_empirical_C_P4"],
                      "nuance_scale": scale, "empirical": result["empirical_ipip4_test"],
                      "C_P4": {k: v["C_P4"] for k, v in by.items()},
                      "share": {k: v["share_C_P4_lower_bound_gt0"] for k, v in by.items()},
                      "power_vs_N1": result["power_against_N1_null_descriptive"], "fidelity": checks,
                      "timing": result["timing"]}, indent=1))


if __name__ == "__main__":
    main()
