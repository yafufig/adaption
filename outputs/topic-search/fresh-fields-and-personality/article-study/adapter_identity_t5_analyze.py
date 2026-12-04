"""T5 / R3 adapters (scored on GPU) on the OPENED IPIP-4 test: exploratory analysis, all available probs files.

Status: EXPLORATION on the opened IPIP-4 test. H11 verdicts are made on IPIP-5 only. Nothing here reads an IPIP-5
target: the `ipip5` arrays in the probs files are pre-unblinding forecasts and are only hashed (sha256 of the raw
array bytes); ipip5_access is not imported.

Protocol / plan: adapter-identity-t5-protocol.md v1.0 (H11a/b/c, T5-rep recipe noise), plan v3 par. 3 (metrics,
H2b, H3, H11), v3.2 (size ladder 2B/4B/9B/27B), v3.4 DRAFT (S1p primary for H3, S1c secondary, C-bar over 50
pairings, P4-CV secondary reference), v3.5 (recipe / family variants, descriptive). Metric code is imported from
adapter_identity_r7.py and calibration_v34.py (not modified).

Inputs
  work/t5/inputs.npz                 adapter_identity_t5.prepare: shown_test4 (1600,2,5,50), shown_train (400,2,1,50)
  work/t5/probs/probs-<name>.npz     test4 (n,2,5,10,5) normalised P(digit 1..5), train (400,2,1,10,5), mass_*
  work/t5/probs/probs-<name>.npz.json  scorer record (format, digit mass, valid share, sha256)
  work/adapter-evidence/ipip50.zip   truth: load_ipip(offset=10800); target = columns 20..29 (CSN)
Outputs
  A/adapter-identity-t5-ipip4.json, A/adapter-identity-t5-ipip4.md, A/figures/t5-size-ladder-ipip4.png (aggregates)
  work/t5/analysis/                  per-person / per-pair arrays and per-model caches (local only)

ASSUMPTIONS (stated before running; checked in code where possible)
 T1. Forecast = expectation sum_d d * p(d) over the scorer's normalised digit probabilities. Entries with a
     non-finite expectation (digit mass 0) would be replaced by the training item mean P1_j and counted; the
     technical gate (scorer record): mean digit mass on training people > 0.9 AND valid share (mass > 0.5) >= 95 %
     on train and test4. A model failing the gate is still reported, marked `gate_passed: false`, and is left
     out of the size-ladder figure.
 T2. People are independent units: MSE, Delta, L/D, S1 family bootstrap people (10 000 draws, seed 42).
     Matched pairs are the unit of C (pairs_and_draws, split seed 8149, 10 000 pair draws, seed 42).
 T3. The within-key shuffles shown to the model (inputs.npz) are the shuffles of R7 (rng 1974, history by
     history, 4 draws); checked bit-for-bit below. All rivals (P4, P4-CV) use exactly these shuffles.
 T4. P4 = ridge alpha 30 on standardised history (2 000 training people); P4-CV = same with alpha chosen by
     5-fold CV (KFold(5, shuffle, random_state=0)) on training people per history from v3.4's grid; v3.4 fixes
     300 / 300 and the code asserts the CV reproduces it.
 T5. Scale k for C~ (models without a cross-fit): k = SD_between(P4 on training people 0..399) /
     SD_between(X on the same 400), SD averaged over items and histories (r7.scale_factor). P4 forecasts on
     0..399 are R7's 5-fold cross-fit (fit on 1 600, the people never in their own fit). X's forecasts on 0..399
     are IN-SAMPLE for the adapter (it was trained on all 2 000 training people, these included); memorisation
     would inflate SD(X) and shrink k (C~ conservative). Sensitivities reported: k with in-sample P4 on 0..399,
     and k on test forecasts (SD(P4 test)/SD(X test); uses no test targets).
 T6. L/D (plan v3 par. 3, r7.mse_decomposition) needs X's item means on training people. R7 uses the same
     2 000 people for X's mean and the cohort mean P1. Here X exists on 0..399 only, so the primary analogue
     is the same-people level correction: X-mc = X - (m_j(X, 0..399) - ybar_j(0..399)); D = MSE(X-mc) - MSE(P1),
     P1 = training item mean over 2 000 (L + D = MSE(X) - MSE(P1) exactly). Sensitivity: R7-literal with
     m_j(X, 0..399) against P1 over 2 000 (adds the sampling difference ybar_400 - ybar_2000 to the level).
 T7. S1 (registered, R4) = mean_j corr(d_X, y - P4_real); S1c_LOO and S1p (v3.4) via calibration_v34.s1_family;
     total-variance CI with 1 000 training-people bootstraps (rng 4343) via calibration_v34.training_bootstrap
     (X's forecasts held fixed; P4 refitted). Verdict table of R4 (thresholds 0 and 0.02).
 T8. C-bar: mean of C over 50 pairings (seeds 8149..8198), CI by variance decomposition (primary) and by
     person influence (conservative), exactly as calibration_v34.cmd_pairs. C~-bar = k * C-bar.
 T9. Models evaluated on fewer test people (27B: first 800) are compared with references refitted on the same
     people (pairs rebuilt on those people with the same seeds).
 No normality assumption: all intervals are percentile bootstraps, except the v3.4 decomposition / total-variance
 CIs, which are normal approximations by definition of v3.4.

Seeds: 1974 (history shuffles; from inputs), 42 (person and pair bootstraps), 8149..8198 (pairings),
       4343 (training bootstrap), 7341 (LOO calibration shuffles), 0 (KFold).

Usage: OMP_NUM_THREADS=3 .venv/bin/python A/adapter_identity_t5_analyze.py [--b-train 1000] [--force]
Idempotent: every probs-*.npz present is analysed; per-model results are cached in work/t5/analysis keyed by the
probs sha256 and the sha256 of this script, so new files are picked up and old ones are not recomputed.
"""

import argparse
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_var, "3")

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
sys.path.insert(0, str(HERE))

from sklearn.linear_model import Ridge  # noqa: E402
from sklearn.model_selection import KFold  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

import adapter_identity_r7 as r7  # noqa: E402
import calibration_v34 as cv  # noqa: E402
from adapter_identity_audit import predict, shuffle_within_key  # noqa: E402
from adapter_identity_ipip import load_ipip  # noqa: E402
from adapter_identity_ridge_reference import pairs_and_draws  # noqa: E402
import adapter_identity_lora as experiment  # noqa: E402

TARGET = np.arange(20, 30)
OFFSET = 10800
SHUFFLES = 4
WORK = REPO / "work" / "t5"
PROBS = WORK / "probs"
LOCAL = WORK / "analysis"
ARCHIVE = REPO / "work" / "adapter-evidence" / "ipip50.zip"
OUT_JSON = HERE / "adapter-identity-t5-ipip4.json"
OUT_MD = HERE / "adapter-identity-t5-ipip4.md"
FIG = HERE / "figures" / "t5-size-ladder-ipip4.png"
GATE_MASS, GATE_VALID = 0.9, 0.95
P4CV_ALPHA_V34 = 300.0
N_TRAIN_X = 400
DIGITS = np.arange(1, 6, dtype=float)
SIZES = ("2b", "4b", "9b", "27b")
VARIANTS = ("real", "perm", "rep")
RECIPE_NOISE_FLAG = 0.02
EXPECTED = {"P4_mse": 1.3155365471854659, "P4_C_8149": 0.09023834224760026, "P4_Cbar_50": 0.09362063338740503,
            "P4CV_mse": 1.3115833068867309, "S1_P4": -0.03723284857417569, "S1cLOO_P4": -0.0001562784811521327}
SCRIPT_SHA = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
# imported metric code is part of the cache key (calibration_v34.py / adapter_identity_r7.py may be revised)
DEP_SHA = {name: hashlib.sha256((HERE / name).read_bytes()).hexdigest()
           for name in ("adapter_identity_r7.py", "calibration_v34.py", "adapter_identity_ipip.py", "adapter_identity_audit.py")}
CODE_KEY = hashlib.sha256((SCRIPT_SHA + json.dumps(DEP_SHA, sort_keys=True)).encode()).hexdigest()


def sha_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sha_array(a):
    a = np.ascontiguousarray(a)
    h = hashlib.sha256()
    h.update(str(a.dtype).encode()); h.update(str(a.shape).encode()); h.update(a.tobytes())
    return h.hexdigest()


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return jsonable(x.tolist())
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


# ---- data and input checks --------------------------------------------------------------------------------

def load_all():
    train, test, statements, histories, *_ = load_ipip(ARCHIVE, offset=OFFSET)
    hist = [(np.asarray(c), [np.asarray(g) for g in gs]) for c, gs in histories]
    for (c0, g0), (c1, g1, _) in zip(hist, r7.histories_for("CSN")):
        assert np.array_equal(c0, c1) and all(np.array_equal(a, b) for a, b in zip(g0, g1))
    inp = np.load(WORK / "inputs.npz", allow_pickle=True)
    shown, shown_tr = inp["shown_test4"].astype(np.int64), inp["shown_train"].astype(np.int64)
    checks = {"inputs_sha256": sha_file(WORK / "inputs.npz")}
    checks["history_cols_match_load_ipip"] = bool(all(np.array_equal(inp["history_cols"][h], c) for h, (c, _) in enumerate(hist)))
    checks["statements_match"] = bool(list(inp["statements"]) == list(statements))
    checks["test4_real_equals_test_all50"] = bool(all(np.array_equal(shown[:, h, 0], test) for h in range(len(hist))))
    checks["train_real_equals_train0_399_all50"] = bool(all(np.array_equal(shown_tr[:, h, 0], train[:N_TRAIN_X]) for h in range(len(hist))))
    # R7's construction of the shuffles (rng 1974, history by history, 4 draws over all test people)
    rng = np.random.default_rng(1974)
    same, outside = True, True
    perms = []
    for h, (cols, groups) in enumerate(hist):
        ps = []
        for d in range(SHUFFLES):
            q = shuffle_within_key(test[:, cols], groups, rng)
            same &= bool(np.array_equal(q, shown[:, h, d + 1][:, cols]))
            other = np.setdiff1d(np.arange(50), cols)
            outside &= bool(np.array_equal(shown[:, h, d + 1][:, other], test[:, other]))
            ps.append(shown[:, h, d + 1][:, cols].astype(float))
        perms.append(ps)
    checks["test4_perms_equal_r7_rng1974"] = same
    checks["test4_perms_nonhistory_cols_untouched"] = outside
    assert all(v for k, v in checks.items() if k != "inputs_sha256"), checks
    return train, test, hist, perms, checks


# ---- reference rivals (P1, P4, P4-CV) ---------------------------------------------------------------------

def ridge(alpha):
    def fit(x, y):
        s = StandardScaler().fit(x)
        m = Ridge(alpha=alpha).fit(s.transform(x), y)
        return lambda z: m.predict(s.transform(z))
    return fit


def references(train, test, hist, perms):
    y_tr = train[:, TARGET].astype(float)
    folds = r7.folds(len(train))
    # P4-CV alpha selection (calibration_v34.cmd_p4cv)
    chosen, curves = [], []
    for cols, _ in hist:
        err = {}
        for a in cv.ALPHA_GRID:
            oof = np.zeros_like(y_tr)
            for tr, va in folds:
                oof[va] = cv.ridge_alpha(train[tr][:, cols], y_tr[tr], train[va][:, cols], a)
            err[a] = float(np.square(oof - y_tr).mean())
        chosen.append(min(err, key=err.get))
        curves.append({f"{a:g}": e for a, e in err.items()})
    assert chosen == [P4CV_ALPHA_V34] * len(hist), chosen
    out = {}
    for name, alpha in (("P4_item_ridge", 30.0), ("P4CV_ridge", P4CV_ALPHA_V34)):
        real, perm, cf = [], [], []
        for h, (cols, _) in enumerate(hist):
            f = ridge(alpha)(train[:, cols].astype(float), y_tr)
            real.append(f(test[:, cols].astype(float)))
            perm.append([f(p) for p in perms[h]])
            c = np.zeros_like(y_tr)
            for tr, va in folds:
                c[va] = ridge(alpha)(train[tr][:, cols].astype(float), y_tr[tr])(train[va][:, cols].astype(float))
            cf.append(c)
        direct = [ridge(alpha)(train[:, cols].astype(float), y_tr)(train[:N_TRAIN_X][:, cols].astype(float)) for cols, _ in hist]
        out[name] = {"real": real, "perm": perm, "train_cf2000": cf, "train_direct400": direct}
    # P4 is audit.predict (R7's P4)
    out["_check_P4_vs_audit_predict_maxabs"] = float(max(np.abs(out["P4_item_ridge"]["real"][h] - predict(
        train[:, c], test[:, c], y_tr)).max() for h, (c, _) in enumerate(hist)))
    out["_p4cv_cv_curves"] = curves
    out["_p4cv_alphas"] = chosen
    return out


# ---- evaluation context for a set of test people (first n) -------------------------------------------------

class Context:
    def __init__(self, train, test, hist, perms, refs, n):
        self.n, self.hist, self.train = n, hist, train
        self.test = test[:n]
        self.truth = self.test[:, TARGET].astype(float)
        self.perms = [[p[:n] for p in ps] for ps in perms]
        self.cohort_mean = train[:, TARGET].astype(float).mean(0)
        self.ybar400 = train[:N_TRAIN_X, TARGET].astype(float).mean(0)
        self.u, self.v, self.draws = pairs_and_draws(self.test, hist)
        self.mp = cv.MultiPair(self.test, hist, cv.PAIR_SEEDS)
        assert np.array_equal(self.mp.pairs[0][0], self.u) and np.array_equal(self.mp.pairs[0][1], self.v)
        self.pdraws = np.random.default_rng(42).integers(n, size=(10000, n))
        self.w = cv.counts(self.pdraws, n)
        self.wpair = cv.counts(self.draws, len(self.u))
        self.cals = {"K5": cv.calibration(train, hist, TARGET, 5), "K20": cv.calibration(train, hist, TARGET, 20),
                     "LOO": cv.calibration_loo(train, hist, TARGET)}
        self.refs = {}
        for nm in ("P4_item_ridge", "P4CV_ridge"):
            r = refs[nm]
            self.refs[nm] = {"real": [x[:n] for x in r["real"]], "perm": [[q[:n] for q in qs] for qs in r["perm"]],
                             "train_cf2000": r["train_cf2000"], "train_direct400": r["train_direct400"]}
        p4 = self.refs["P4_item_ridge"]
        self.p4r = p4["real"]
        self.p4p = [np.mean(q, axis=0) for q in p4["perm"]]
        self.p4_cf400 = [c[:N_TRAIN_X] for c in p4["train_cf2000"]]
        self.mse_p4 = r7.person_mse(self.p4r, self.truth)
        self.mse_p4cv = r7.person_mse(self.refs["P4CV_ridge"]["real"], self.truth)
        self.mse_p1 = np.square(self.cohort_mean - self.truth).mean(axis=1)

    # -- pairing contrast family
    def contrast(self, real, perm_list, k):
        vals, s_vals = r7.pairing_values(real, perm_list, self.truth, self.u, self.v)
        pm = [np.mean(q, axis=0) for q in perm_list]
        cs, psi, cbar = self.mp.values(real, pm, self.truth)
        by_pair = vals.mean(1)
        bs = self.wpair @ by_pair / len(self.u)
        bp = self.w @ psi / self.n
        se_dec_raw = bs.std() ** 2 - (1 - 1 / len(cs)) * cs.var(ddof=1)
        se_dec = float(np.sqrt(max(se_dec_raw, 0.0)))
        kk = 0.0 if k is None else k
        q = lambda b, lev: np.quantile(b, [(1 - lev) / 2, 1 - (1 - lev) / 2]).tolist()
        cbar_out = {"C_bar_50": float(cbar), "sd_over_50_pairings": float(cs.std(ddof=1)),
                    "C_single_8149_from_multipair": float(cs[0]),
                    "C_bar_se_decomposition": se_dec, "radicand_positive": bool(se_dec_raw > 0),
                    "C_bar_ci95_person_influence": q(bp, .95), "C_bar_ci90_person_influence": q(bp, .90)}
        if k is None:
            ct = {"mean": 0.0, "ci95": [0.0, 0.0], "ci90": [0.0, 0.0], "note": "constant forecast; k undefined"}
        else:
            if se_dec_raw > 0:
                ci95 = [kk * (cbar - 1.96 * se_dec), kk * (cbar + 1.96 * se_dec)]
                ci90 = [kk * (cbar - 1.645 * se_dec), kk * (cbar + 1.645 * se_dec)]
                src = "decomposition"
            else:
                ci95, ci90, src = [kk * x for x in q(bp, .95)], [kk * x for x in q(bp, .90)], "influence (radicand <= 0)"
            ct = {"mean": kk * float(cbar), "ci95": ci95, "ci90": ci90, "ci_source": src,
                  "ci95_influence": [kk * x for x in q(bp, .95)]}
        return {"C": r7.contrast_summary(vals, self.draws), "C_tilde": r7.normalized_contrast(vals, self.draws, k),
                "C_bar": cbar_out, "C_tilde_bar": ct, "S_centered_real": float(s_vals.mean())}, \
               {"pair_vals": vals, "cs": cs, "psi": psi}

    # -- S1 family (registered S1, v3.4 S1c / S1p) with total-variance CIs
    def s1(self, d, is_p4, b_train):
        fam = cv.s1_family(self.truth, self.p4r, self.p4p, d, self.cals, self.w, is_p4=is_p4)
        if b_train > 0:
            sd = cv.training_bootstrap(self.train, self.test, self.hist, self.perms, {"x": None if is_p4 else d}, b_train)["x"]
            for v in ("S1", "S1c_LOO", "S1p"):
                fam[v + "_tb"] = cv.combine(fam[v], sd.get(v))
        return {k: fam[k] for k in ("S1", "S1c_LOO", "S1p", "S1_tb", "S1c_LOO_tb", "S1p_tb", "S1a_LOO", "S1c_K5") if k in fam}

    def evaluate(self, real, perm_list, train400, k, extra_k, ld_variants, is_p4, b_train):
        """real: list over histories (n,10); perm_list: list over histories of 4 (n,10); train400: list (400,10)."""
        truth, pd = self.truth, self.pdraws
        mse = r7.person_mse(real, truth)
        res = {"n_people": self.n, "mse": float(mse.mean()), "mse_ci95": r7.person_boot(mse, pd)["ci95"],
               "delta_P4": r7.person_boot(mse - self.mse_p4, pd), "delta_P4CV": r7.person_boot(mse - self.mse_p4cv, pd),
               "delta_P1": r7.person_boot(mse - self.mse_p1, pd)}
        ld = {}
        for label, trp in ld_variants.items():
            dec = r7.mse_decomposition(real, trp, self.cohort_mean, truth)
            ld[label] = {"L_level": r7.person_boot(dec["L"], pd), "D_deviations": r7.person_boot(dec["D"], pd),
                         "mse_mc": float(dec["mse_mc"].mean()),
                         "check_L_plus_D_minus_(mse-P1)": float(np.max(np.abs(dec["L"] + dec["D"] - (dec["mse_x"] - dec["mse_p1"]))))}
        res["L_D"] = ld
        res["k_scale"] = k
        res["k_sensitivity"] = extra_k
        res["train_between_person_sd_400"] = r7.between_person_sd(train400) if train400 is not None else None
        con, arrays = self.contrast(real, perm_list, k)
        res.update(con)
        if k is not None:   # A3 of R7: C on rescaled forecasts = k * C
            m = [p.mean(0) for p in real]
            sc_ = [mj + k * (p - mj) for p, mj in zip(real, m)]
            scp = [[mj + k * (q - mj) for q in qs] for qs, mj in zip(perm_list, m)]
            res["check_C_tilde_direct_minus_kC"] = float(abs(r7.pairing_values(sc_, scp, truth, self.u, self.v)[0].mean() - k * con["C"]["mean"]))
        d = [r - np.mean(q, axis=0) for r, q in zip(real, perm_list)]
        res["S1_family"] = self.s1(d, is_p4, b_train)
        res["variant_accuracy"] = r7.variant_accuracy(real, truth)
        res["r2_decentered"] = r7.decentered_r2(real, truth)
        res["profile_r"] = r7.profile_r(real, truth, TARGET, pd)
        res["within_person_r"] = r7.within_person_r(real, truth)
        res["forecast_sd_test_between_person"] = r7.between_person_sd(real)
        arrays["person_mse"] = mse
        return res, arrays


def reference_rows(ctx, b_train):
    """P1, P4, P4-CV on the context's people; L/D as R7 (cross-fit on 2 000) and same-people on 0..399."""
    rows, arrays = {}, {}
    p4cf400 = ctx.p4_cf400
    for nm in ("P4_item_ridge", "P4CV_ridge"):
        r = ctx.refs[nm]
        cf400 = [c[:N_TRAIN_X] for c in r["train_cf2000"]]
        k = 1.0 if nm == "P4_item_ridge" else r7.scale_factor(p4cf400, cf400)
        ldv = {"r7_crossfit_2000": r["train_cf2000"],
               "same_people_0_399": [c - ctx.ybar400 + ctx.cohort_mean for c in cf400]}
        res, arr = ctx.evaluate(r["real"], r["perm"], cf400, k, {}, ldv, nm == "P4_item_ridge", b_train)
        rows[nm], arrays[nm] = res, arr
    mse = ctx.mse_p1
    rows["P1_item_mean"] = {"n_people": ctx.n, "mse": float(mse.mean()), "delta_P4": r7.person_boot(mse - ctx.mse_p4, ctx.pdraws),
                            "variant_accuracy": r7.variant_accuracy([np.broadcast_to(ctx.cohort_mean, ctx.truth.shape)], ctx.truth),
                            "r2_decentered": r7.decentered_r2([np.broadcast_to(ctx.cohort_mean, ctx.truth.shape)], ctx.truth),
                            "C": 0.0, "note": "constant forecast; C = C~ = 0 by definition"}
    return rows, arrays


# ---- model files ------------------------------------------------------------------------------------------

def parse_name(name):
    m = re.fullmatch(r"t5-(\d+b)-(real|perm|rep)", name)
    if m:
        return {"series": "T5 ladder", "size": m.group(1), "variant": m.group(2)}
    m = re.search(r"(\d+)b", name)
    return {"series": "other", "size": (m.group(1) + "b") if m else None, "variant": name}


def load_model(path, inputs_sha):
    name = path.name[len("probs-"):-len(".npz")]
    rec_path = Path(str(path) + ".json")
    rec = json.loads(rec_path.read_text()) if rec_path.exists() else {}
    data = np.load(path)
    info = {"name": name, "file": str(path.relative_to(REPO)), "probs_sha256": sha_file(path),
            "record_probs_sha256_match": rec.get("probs_sha256") == sha_file(path) if rec else None,
            "record_inputs_sha256_match": rec.get("inputs_sha256") == inputs_sha if rec else None,
            "format": rec.get("format"), "base": rec.get("base"), **parse_name(name)}
    # IPIP-5: hash only (pre-unblinding forecasts; never analysed here)
    info["ipip5_forecasts"] = ({"sha256_array_probs": sha_array(data["ipip5"]), "shape": list(data["ipip5"].shape),
                                "sha256_array_mass": sha_array(data["mass_ipip5"]) if "mass_ipip5" in data.files else None}
                               if "ipip5" in data.files else None)
    p_te, p_tr = data["test4"].astype(float), data["train"].astype(float)
    m_te, m_tr = data["mass_test4"], data["mass_train"]
    gate = {"train_mean_digit_mass_record": rec.get("train_mean_digit_mass"),
            "format_digit_mass_record": rec.get("formats", {}).get(rec.get("format"), {}).get("digit_mass"),
            "train_mean_digit_mass": float(m_tr.mean()), "test4_mean_digit_mass": float(m_te.mean()),
            "train_valid_share": float((m_tr > 0.5).mean()), "test4_valid_share": float((m_te > 0.5).mean()),
            "train_valid_share_record": rec.get("train_valid_share"), "test4_valid_share_record": rec.get("test4_valid_share"),
            "probs_rows_sum_max_abs_dev_from_1": float(np.nanmax(np.abs(p_te.sum(-1) - 1)))}
    gate["passed"] = bool(gate["train_mean_digit_mass"] > GATE_MASS and gate["train_valid_share"] >= GATE_VALID
                          and gate["test4_valid_share"] >= GATE_VALID)
    e_te, e_tr = (p_te * DIGITS).sum(-1), (p_tr * DIGITS).sum(-1)
    info["n_nonfinite_test4"], info["n_nonfinite_train"] = int((~np.isfinite(e_te)).sum()), int((~np.isfinite(e_tr)).sum())
    info["gate"] = gate
    info["format_nll_record"] = rec.get("formats", {}).get(rec.get("format"), {}).get("nll")
    return info, e_te, e_tr, p_te[:, :, 0]


def model_forecasts(e_te, e_tr, cohort_mean):
    """e_te: (n, 2, 5, 10); e_tr: (400, 2, 1, 10) -> real, perm list, train400 (lists over histories)."""
    fill = lambda a: np.where(np.isfinite(a), a, cohort_mean)
    real = [fill(e_te[:, h, 0]) for h in range(e_te.shape[1])]
    perm = [[fill(e_te[:, h, d]) for d in range(1, e_te.shape[2])] for h in range(e_te.shape[1])]
    tr = [fill(e_tr[:, h, 0]) for h in range(e_tr.shape[1])]
    return real, perm, tr


def level_diagnostics(ctx, real, tr, p_real):
    """Item-level diagnostics: does X reproduce the item means? NLL of the true digit vs the P1 marginal."""
    y = ctx.truth.astype(int)
    tr_y = ctx.train[:, TARGET]
    freq = np.stack([np.bincount(tr_y[:, j], minlength=6)[1:] / len(tr_y) for j in range(len(TARGET))])
    nll_x = float(np.mean([-np.log(np.clip(p_real[:, h][np.arange(len(y))[:, None], np.arange(len(TARGET))[None], y - 1], 1e-12, None))
                           for h in range(p_real.shape[1])]))
    nll_p1 = float(-np.mean(np.log(freq[np.arange(len(TARGET))[None], y - 1])))
    fmt = np.load(WORK / "inputs.npz", allow_pickle=True)["fmt_targets"]
    nll_p1_fmt = float(-np.mean(np.log(freq[np.arange(len(TARGET))[None], fmt - 1])))
    m_test = np.mean([r.mean(0) for r in real], axis=0)
    m_tr = np.mean([t.mean(0) for t in tr], axis=0)
    return {"item_mean_forecast_test": m_test, "item_mean_truth_test": ctx.truth.mean(0), "item_mean_train_P1": ctx.cohort_mean,
            "item_mean_forecast_train_0_399": m_tr,
            "corr_items_forecast_mean_vs_P1": float(np.corrcoef(m_test, ctx.cohort_mean)[0, 1]),
            "sd_items_forecast_mean": float(m_test.std()), "sd_items_P1": float(ctx.cohort_mean.std()),
            "nll_true_digit_test_real": nll_x, "nll_P1_marginal_test": nll_p1,
            "nll_P1_marginal_format_people": nll_p1_fmt,
            "argmax_digit_share_test_real": (np.bincount(p_real.argmax(-1).ravel() + 1, minlength=6)[1:] / p_real[..., 0].size)}


def analyse_model(ctx, info, e_te, e_tr, b_train, refs, p_real=None):
    real, perm, tr = model_forecasts(e_te, e_tr, ctx.cohort_mean)
    k = r7.scale_factor(ctx.p4_cf400, tr)
    extra_k = {"k_P4_insample_0_399": r7.scale_factor(refs["P4_item_ridge"]["train_direct400"], tr),
               "k_test_forecasts": r7.scale_factor(ctx.p4r, real)}
    ldv = {"same_people_0_399": [x - ctx.ybar400 + ctx.cohort_mean for x in tr], "r7_literal_P1_2000": tr}
    res, arrays = ctx.evaluate(real, perm, tr, k, extra_k, ldv, False, b_train)
    res["forecast_range_test"] = [float(np.min(real)), float(np.max(real))]
    res["train_mse_0_399_insample"] = float(np.mean([np.square(t - ctx.train[:N_TRAIN_X, TARGET]).mean() for t in tr]))
    res["P4_crossfit_train_mse_0_399"] = float(np.mean([np.square(t - ctx.train[:N_TRAIN_X, TARGET]).mean() for t in ctx.p4_cf400]))
    if p_real is not None:
        res["level_diagnostics"] = level_diagnostics(ctx, real, tr, p_real)
        res["level_diagnostics"]["format_nll_record"] = info.get("format_nll_record")
    return res, arrays


# ---- paired comparisons -----------------------------------------------------------------------------------

def paired_contrast(ctx, a, b, ka, kb):
    """C~(a) - C~(b) on the same pairs: registered split 8149 (pair bootstrap) and C-bar (decomposition, influence)."""
    q = lambda x, lev: np.quantile(x, [(1 - lev) / 2, 1 - (1 - lev) / 2]).tolist()
    diff = ka * a["pair_vals"].mean(1) - kb * b["pair_vals"].mean(1)
    bs = ctx.wpair @ diff / len(ctx.u)
    cs = ka * a["cs"] - kb * b["cs"]
    psi = ka * a["psi"] - kb * b["psi"]
    bp = ctx.w @ psi / ctx.n
    rad = bs.std() ** 2 - (1 - 1 / len(cs)) * cs.var(ddof=1)
    se = float(np.sqrt(max(rad, 0.0)))
    cbar = float(cs.mean())
    prim = ([cbar - 1.96 * se, cbar + 1.96 * se], "decomposition") if rad > 0 else (q(bp, .95), "influence (radicand <= 0)")
    return {"single_8149": {"mean": float(diff.mean()), "ci95": q(bs, .95), "ci90": q(bs, .90)},
            "C_tilde_bar_50": {"mean": cbar, "ci95": prim[0], "ci_source": prim[1], "se_decomposition": se,
                               "ci95_influence": q(bp, .95)}}


def paired_mse(ctx, a, b):
    d = a["person_mse"] - b["person_mse"]
    return r7.person_boot(d, ctx.pdraws)


# ---- figure -----------------------------------------------------------------------------------------------

def figure(result):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.ticker  # noqa: F401
    import matplotlib.pyplot as plt
    colors = {"real": "#257de0", "perm": "#f47230", "rep": "#00b894"}
    markers = {"real": "o", "perm": "s", "rep": "^"}
    offs = {"real": -0.04, "perm": 0.0, "rep": 0.04}
    sizes_b = {"2b": 2, "4b": 4, "9b": 9, "27b": 27}
    ref = result["references"]["n1600"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), dpi=150)
    ink, ink2 = "#222222", "#6b6b6b"
    for ax, metric in zip(axes, ("mse", "ctb")):
        for var in VARIANTS:
            xs, ys, lo, hi = [], [], [], []
            for name, m in result["models"].items():
                if m["info"]["series"] != "T5 ladder" or m["info"]["variant"] != var or not m["info"]["gate"]["passed"]:
                    continue
                r = m["metrics"]
                x = sizes_b[m["info"]["size"]] * 10 ** offs[var]
                if metric == "mse":
                    y, (l, h) = r["mse"], r["mse_ci95"]
                else:
                    y, (l, h) = r["C_tilde_bar"]["mean"], r["C_tilde_bar"]["ci95"]
                xs.append(x); ys.append(y); lo.append(y - l); hi.append(h - y)
                face = colors[var] if r["n_people"] == 1600 else "white"
                ax.errorbar([x], [y], yerr=[[y - l], [h - y]], fmt=markers[var], color=colors[var], mfc=face,
                            ms=7, lw=1.5, capsize=3, zorder=3)
            if xs:
                order = np.argsort(xs)
                ax.plot(np.array(xs)[order], np.array(ys)[order], color=colors[var], lw=1, alpha=.6, zorder=2)
                ax.plot([], [], markers[var], color=colors[var], label=f"T5-{var}")
        if metric == "mse":
            lines = (("P4 (α=30)", ref["P4_item_ridge"]["mse"], "-"), ("P4-CV (α=300)", ref["P4CV_ridge"]["mse"], "--"),
                     ("P1 (средние)", ref["P1_item_mean"]["mse"], ":"))
            ax.set_ylabel("MSE, тестовые IPIP-4 (цель C)")
            ax.set_title("MSE по размеру (95 % ИИ бутстрэпа людей)", fontsize=10, color=ink)
        else:
            lines = ((r"P4 (α=30): $\bar{C}$", ref["P4_item_ridge"]["C_tilde_bar"]["mean"], "-"),
                     (r"P4-CV (α=300): $\bar{\tilde{C}}$", ref["P4CV_ridge"]["C_tilde_bar"]["mean"], "--"), ("ноль", 0.0, ":"))
            ax.set_ylabel(r"$\bar{\tilde{C}} = k\cdot\bar{C}$ (50 разбиений)")
            ax.set_title(r"$\bar{\tilde{C}}$ по размеру (95 % ИИ, разложение v3.4)", fontsize=10, color=ink)
        for lab, val, ls in lines:
            ax.axhline(val, color=ink2, ls=ls, lw=1, zorder=1, label=lab)
        ax.set_xscale("log")
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xticks([2, 4, 9, 27]); ax.set_xticklabels(["2B", "4B", "9B", "27B"])
        ax.set_xlim(1.6, 34)
        ax.set_xlabel("размер базовой модели (Qwen3.5 / 3.6)")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.grid(axis="y", color="#e6e6e6", lw=.6)
        ax.tick_params(colors=ink2, labelsize=8)
    for ax in axes:
        ax.legend(frameon=False, fontsize=7.5, loc="center right")
    fig.suptitle("Ряд T5 по размеру — РАЗВЕДКА на открытом тесте IPIP-4 (вердикты H11 только на IPIP-5)", fontsize=10)
    fig.text(0.01, 0.01, "Пустой маркер — модель оценена на первых 800 тестовых людях (эталонные линии — на 1 600).",
             fontsize=7, color=ink2)
    fig.tight_layout(rect=(0, 0.03, 0.95, 0.95))
    FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG)
    plt.close(fig)


# ---- markdown ---------------------------------------------------------------------------------------------

def f(x, d=4):
    return "—" if x is None else f"{x:.{d}f}".replace(".", ",")


def ci(c, d=4):
    return "—" if c is None else f"[{f(c[0], d)}; {f(c[1], d)}]"


def markdown(result):
    L = []
    L.append("# T5 / R3: адаптеры на тестовых IPIP‑4 — разведка\n")
    L.append("> **Разведка на открытом тесте IPIP‑4; вердикты H11 — только на IPIP‑5.** Тест IPIP‑4 открыт с R2–R7, "
             "поэтому числа ниже не являются подтверждением и не меняют пороги. Отрицательные результаты сохраняются. "
             "Прогнозы на IPIP‑5 из тех же файлов только хэшированы (цели IPIP‑5 не загружались).\n")
    L.append(f"Скрипт: `adapter_identity_t5_analyze.py` (sha256 `{result['script_sha256'][:16]}…`). "
             f"Сгенерировано {result['generated']}. Протокол T5 v1.0, план v3 §3, v3.2, v3.4 (ПРОЕКТ), v3.5.\n")
    ck = result["checks"]
    L.append("## Проверки конвейера\n")
    L.append("| Проверка | Ожидается | Получено | OK |\n|---|---|---|---|")
    for row in ck["table"]:
        L.append(f"| {row['check']} | {row['expected']} | {row['got']} | {'да' if row['ok'] else '**нет**'} |")
    L.append("")
    L.append("## Модели (цель C, 2 истории × 10 пунктов)\n")
    L.append("Δ — MSE(X) − MSE(эталон), 95 % ИИ парного бутстрэпа людей (10 000, зерно 42). "
             "C — разбиение 8149 (бутстрэп пар); C̃ = k·C; C̃̄ = k·C̄ по 50 разбиениям, 95 % ИИ разложения (v3.4). "
             "k = SD(P4, кросс‑фит, обучающие 0–399) / SD(X, обучающие 0–399).\n")
    L.append("| Модель | n | допуск | MSE | Δ к P4 [95 % ИИ] | Δ к P4‑CV [95 % ИИ] | C (8149) | k | C̃ (8149) [95 %] | C̃̄ (50) [95 %] |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for key in result["references"]:
        ref = result["references"][key]
        for nm in ("P1_item_mean", "P4_item_ridge", "P4CV_ridge"):
            r = ref[nm]
            if nm == "P1_item_mean":
                L.append(f"| {nm} ({key}) | {r['n_people']} | — | {f(r['mse'])} | {f(r['delta_P4']['mean'])} {ci(r['delta_P4']['ci95'])} | — | 0 | — | 0 | 0 |")
                continue
            L.append(f"| {nm} ({key}) | {r['n_people']} | — | {f(r['mse'])} | {f(r['delta_P4']['mean'])} {ci(r['delta_P4']['ci95'])} | "
                     f"{f(r['delta_P4CV']['mean'])} {ci(r['delta_P4CV']['ci95'])} | {f(r['C']['mean'])} | {f(r['k_scale'], 3)} | "
                     f"{f(r['C_tilde']['mean'])} {ci(r['C_tilde']['ci95'])} | {f(r['C_tilde_bar']['mean'])} {ci(r['C_tilde_bar']['ci95'])} |")
    for nm, m in result["models"].items():
        r, g = m["metrics"], m["info"]["gate"]
        L.append(f"| **{nm}** | {r['n_people']} | {'да' if g['passed'] else '**нет**'} | {f(r['mse'])} | "
                 f"{f(r['delta_P4']['mean'])} {ci(r['delta_P4']['ci95'])} | {f(r['delta_P4CV']['mean'])} {ci(r['delta_P4CV']['ci95'])} | "
                 f"{f(r['C']['mean'])} | {f(r['k_scale'], 3)} | {f(r['C_tilde']['mean'])} {ci(r['C_tilde']['ci95'])} | "
                 f"{f(r['C_tilde_bar']['mean'])} {ci(r['C_tilde_bar']['ci95'])} |")
    L.append("")
    L.append("### Разложение MSE, S1 и описательные метрики\n")
    L.append("L/D: основной вариант — коррекция уровня по тем же 400 обучающим (X − (m_j(X) − ȳ_j)), P1 — среднее по 2 000; "
             "для P4/P4‑CV — как в R7 (кросс‑фит на 2 000). S1 — зарегистрированная R4; S1p/S1c — v3.4 (ПРОЕКТ), "
             "95 % ИИ полной дисперсии (люди + 1 000 бутстрэпов обучающих). Вердикт R4 — по S1p.\n")
    L.append("| Модель | L (уровень) [95 %] | D (отклонения) [95 %] | S1 (R4) [95 % люди] | S1c (LOO) [95 % полн.] | S1p [95 % полн.] | вердикт R4 по S1p | точн. варианта | R² де‑центр. | r профиля |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")

    def s1row(nm, r, ldkey):
        ld = r["L_D"][ldkey]
        s = r["S1_family"]
        s1, s1c, s1p = s.get("S1"), s.get("S1c_LOO_tb") or s.get("S1c_LOO"), s.get("S1p_tb") or s.get("S1p")
        pr = r["profile_r"]
        L.append(f"| {nm} | {f(ld['L_level']['mean'])} {ci(ld['L_level']['ci95'])} | {f(ld['D_deviations']['mean'])} {ci(ld['D_deviations']['ci95'])} | "
                 f"{f(s1['mean']) if s1 else '—'} {ci(s1['ci95']) if s1 else ''} | {f(s1c['mean']) if s1c else '—'} {ci(s1c['ci95']) if s1c else ''} | "
                 f"{f(s1p['mean']) if s1p else '—'} {ci(s1p['ci95']) if s1p else ''} | {s1p['verdict'] if s1p else 'не определена (X = P4)'} | "
                 f"{f(r['variant_accuracy'], 3)} | {f(r['r2_decentered'], 3)} | {f(pr['mean'], 3) if pr else '—'} |")
    for key in result["references"]:
        for nm in ("P4_item_ridge", "P4CV_ridge"):
            s1row(f"{nm} ({key})", result["references"][key][nm], "r7_crossfit_2000")
    for nm, m in result["models"].items():
        s1row(f"**{nm}**", m["metrics"], "same_people_0_399")
    L.append("")
    L.append("Чувствительность (по моделям): L/D в буквальном варианте R7 (m_j(X) по 0–399 против P1 по 2 000), "
             "k по P4 в выборке и по тестовым прогнозам — в JSON (`L_D.r7_literal_P1_2000`, `k_sensitivity`).\n")
    for nm, m in result["models"].items():
        r = m["metrics"]
        lit = r["L_D"]["r7_literal_P1_2000"]
        L.append(f"- {nm}: L/D буквально = {f(lit['L_level']['mean'])} / {f(lit['D_deviations']['mean'])}; "
                 f"k: основной {f(r['k_scale'], 3)}, по P4 в выборке {f(r['k_sensitivity']['k_P4_insample_0_399'], 3)}, "
                 f"по тестовым прогнозам {f(r['k_sensitivity']['k_test_forecasts'], 3)}; "
                 f"MSE на своих обучающих 0–399 (в выборке) {f(r['train_mse_0_399_insample'])} против P4 кросс‑фит {f(r['P4_crossfit_train_mse_0_399'])}; "
                 f"формат чтения `{m['info']['format']}`, масса на цифрах (обуч./тест) {f(m['info']['gate']['train_mean_digit_mass'], 3)} / {f(m['info']['gate']['test4_mean_digit_mass'], 3)}.")
        dg = r.get("level_diagnostics")
        if dg:
            L.append(f"  - Уровни пунктов: SD средних прогнозов по пунктам {f(dg['sd_items_forecast_mean'], 3)} против SD средних P1 {f(dg['sd_items_P1'], 3)}; "
                     f"корреляция по пунктам средних прогнозов с P1 {f(dg['corr_items_forecast_mean_vs_P1'], 3)}. "
                     f"NLL истинной цифры (тест, real) {f(dg['nll_true_digit_test_real'], 3)} против маргинали P1 {f(dg['nll_P1_marginal_test'], 3)}; "
                     f"на 200 людях выбора формата: модель {f(dg['format_nll_record'], 3)} против P1 {f(dg['nll_P1_marginal_format_people'], 3)}. "
                     f"Доля argmax по цифрам 1–5: {', '.join(f(x, 2) for x in dg['argmax_digit_share_test_real'])}.")
    L.append("")
    L.append("## Пары\n")
    L.append("### H11c‑разведка: C̃(real) − C̃(perm) по размеру\n")
    pc = result["pairs"]["H11c_real_minus_perm"]
    if pc:
        L.append("| Размер | n | C̃(real) − C̃(perm), 8149 [95 %] | C̃̄(real) − C̃̄(perm), 50 [95 %, источник ИИ] | ИИ по влиянию |\n|---|---|---|---|---|")
        for size, p in pc.items():
            L.append(f"| {size} | {p['n_people']} | {f(p['single_8149']['mean'])} {ci(p['single_8149']['ci95'])} | "
                     f"{f(p['C_tilde_bar_50']['mean'])} {ci(p['C_tilde_bar_50']['ci95'])} ({p['C_tilde_bar_50']['ci_source']}) | {ci(p['C_tilde_bar_50']['ci95_influence'])} |")
    else:
        L.append("Пар real/perm пока нет (нужны оба файла одного размера).")
    L.append("")
    L.append("### Шум рецепта: real против rep\n")
    rn = result["pairs"]["recipe_noise_real_minus_rep"]
    if rn:
        L.append("| Размер | MSE(real) − MSE(rep) [95 %] | |Δ| > 0,02? | C̃̄(real) − C̃̄(rep) [95 %] |\n|---|---|---|---|")
        for size, p in rn.items():
            L.append(f"| {size} | {f(p['mse_diff']['mean'])} {ci(p['mse_diff']['ci95'])} | {'да' if p['abs_mse_diff_gt_0.02'] else 'нет'} | "
                     f"{f(p['C_tilde_bar_diff']['C_tilde_bar_50']['mean'])} {ci(p['C_tilde_bar_diff']['C_tilde_bar_50']['ci95'])} |")
    else:
        L.append("Пар real/rep пока нет.")
    L.append("")
    L.append("## Ряд по размеру (v3.2, описательно)\n")
    L.append(f"Рисунок: `figures/{FIG.name}`.\n")
    L.append("| Размер | Вариант | n | MSE [95 %] | Δ к P4 [95 %] | Δ к P4‑CV [95 %] | C̃̄ [95 %] | S1p [95 % полн.] |\n|---|---|---|---|---|---|---|---|")
    for row in result["ladder"]:
        L.append(f"| {row['size']} | {row['variant']} | {row['n_people']} | {f(row['mse'])} {ci(row['mse_ci95'])} | "
                 f"{f(row['delta_P4']['mean'])} {ci(row['delta_P4']['ci95'])} | {f(row['delta_P4CV']['mean'])} {ci(row['delta_P4CV']['ci95'])} | "
                 f"{f(row['C_tilde_bar']['mean'])} {ci(row['C_tilde_bar']['ci95'])} | "
                 f"{f(row['S1p']['mean']) if row['S1p'] else '—'} {ci(row['S1p']['ci95']) if row['S1p'] else ''} |")
    L.append("")
    L.append("## Что сравнивается с заранее записанными правилами (только как ориентир; вердикт — на IPIP‑5)\n")
    for line in result["pre_registered_readout"]:
        L.append(f"- {line}")
    L.append("")
    L.append("## Хэши прогнозов IPIP‑5 (до вскрытия; не анализировались)\n")
    L.append("| Модель | sha256 массива `ipip5` | форма |\n|---|---|---|")
    for nm, m in result["models"].items():
        h = m["info"]["ipip5_forecasts"]
        L.append(f"| {nm} | `{h['sha256_array_probs']}` | {h['shape']} |" if h else f"| {nm} | нет массива | — |")
    L.append("")
    L.append("## Не сделано и оговорки\n")
    for line in result["not_done"]:
        L.append(f"- {line}")
    L.append("")
    return "\n".join(L) + "\n"


# ---- main -------------------------------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--b-train", type=int, default=cv.TB_IPIP4, help="training bootstraps for S1 CIs (v3.4: 1 000)")
    ap.add_argument("--force", action="store_true", help="ignore per-model caches")
    args = ap.parse_args()
    t0 = time.time()
    LOCAL.mkdir(parents=True, exist_ok=True)
    train, test, hist, perms, in_checks = load_all()
    refs = references(train, test, hist, perms)
    files = sorted(PROBS.glob("probs-*.npz"))
    loaded = []
    for path in files:
        info, e_te, e_tr, p_real = load_model(path, in_checks["inputs_sha256"])
        loaded.append((info, e_te, e_tr, p_real))
        print("found", info["name"], "test people", e_te.shape[0], "gate", info["gate"]["passed"], flush=True)
    ns = sorted({e.shape[0] for _, e, _, _ in loaded} | {len(test)}, reverse=True)
    ctxs, ref_rows, ref_arrays = {}, {}, {}
    for n in ns:
        ctx = Context(train, test, hist, perms, refs, n)
        ctxs[n] = ctx
        cache = LOCAL / f"refs-n{n}-{args.b_train}.json"
        key = CODE_KEY + in_checks["inputs_sha256"]
        rows, arrs = (None, None)
        if cache.exists() and not args.force:
            c = json.loads(cache.read_text())
            if c.get("key") == key:
                rows = c["rows"]
                arrs = {nm: dict(np.load(LOCAL / f"refs-n{n}-{nm}.npz")) for nm in ("P4_item_ridge", "P4CV_ridge")}
        if rows is None:
            rows, arrs = reference_rows(ctx, args.b_train)
            rows = jsonable(rows)
            cache.write_text(json.dumps({"key": key, "rows": rows}) + "\n")
            for nm, a in arrs.items():
                np.savez_compressed(LOCAL / f"refs-n{n}-{nm}.npz", **a)
        ref_rows[f"n{n}"], ref_arrays[n] = rows, arrs
        print("references n =", n, "P4 mse", rows["P4_item_ridge"]["mse"], f"{time.time() - t0:.0f}s", flush=True)
    models, arrays = {}, {}
    for info, e_te, e_tr, p_real in loaded:
        n = e_te.shape[0]
        ctx = ctxs[n]
        cache = LOCAL / f"model-{info['name']}.json"
        key = info["probs_sha256"] + CODE_KEY + f"b{args.b_train}"
        res = None
        if cache.exists() and not args.force:
            c = json.loads(cache.read_text())
            if c.get("key") == key:
                res = c["metrics"]
                arr = dict(np.load(LOCAL / f"model-{info['name']}.npz"))
        if res is None:
            ts = time.time()
            res, arr = analyse_model(ctx, info, e_te, e_tr, args.b_train, refs, p_real)
            res = jsonable(res)
            cache.write_text(json.dumps({"key": key, "metrics": res}) + "\n")
            np.savez_compressed(LOCAL / f"model-{info['name']}.npz", **arr)
            print("analysed", info["name"], f"{time.time() - ts:.0f}s", flush=True)
        models[info["name"]] = {"info": info, "metrics": res}
        arrays[info["name"]] = arr
    # paired comparisons
    h11c, rep = {}, {}
    for size in SIZES:
        a = f"t5-{size}-real"
        for other, store in ((f"t5-{size}-perm", h11c), (f"t5-{size}-rep", rep)):
            if a in models and other in models and arrays[a]["person_mse"].shape == arrays[other]["person_mse"].shape:
                n = arrays[a]["person_mse"].shape[0]
                ctx = ctxs[n]
                ka, kb = models[a]["metrics"]["k_scale"], models[other]["metrics"]["k_scale"]
                pcon = paired_contrast(ctx, arrays[a], arrays[other], ka, kb)
                if store is h11c:
                    h11c[size] = {"n_people": n, **pcon, "gates_passed": [models[a]["info"]["gate"]["passed"], models[other]["info"]["gate"]["passed"]]}
                else:
                    dm = paired_mse(ctx, arrays[a], arrays[other])
                    rep[size] = {"n_people": n, "mse_diff": dm, "abs_mse_diff": abs(dm["mean"]),
                                 "abs_mse_diff_gt_0.02": bool(abs(dm["mean"]) > RECIPE_NOISE_FLAG), "C_tilde_bar_diff": pcon}
    ladder = []
    for size in SIZES:
        for var in VARIANTS:
            nm = f"t5-{size}-{var}"
            if nm in models:
                r = models[nm]["metrics"]
                s1p = r["S1_family"].get("S1p_tb") or r["S1_family"].get("S1p")
                ladder.append({"size": size, "variant": var, "name": nm, "n_people": r["n_people"], "mse": r["mse"],
                               "mse_ci95": r["mse_ci95"], "delta_P4": r["delta_P4"], "delta_P4CV": r["delta_P4CV"],
                               "C_tilde": r["C_tilde"], "C_tilde_bar": r["C_tilde_bar"], "S1p": s1p,
                               "gate_passed": models[nm]["info"]["gate"]["passed"]})
    # self-consistency table
    p4 = ref_rows["n1600"]["P4_item_ridge"]
    p4cv = ref_rows["n1600"]["P4CV_ridge"]
    table = []
    def add(check, expected, got, ok):
        table.append({"check": check, "expected": expected, "got": got, "ok": bool(ok)})
    for k_, v_ in in_checks.items():
        if k_ != "inputs_sha256":
            add(k_, "true", str(v_), v_)
    add("P4 = audit.predict (max |Δ|)", "0", f"{refs['_check_P4_vs_audit_predict_maxabs']:.2e}", refs["_check_P4_vs_audit_predict_maxabs"] < 1e-10)
    add("α P4‑CV по CV на обучающих", "300 / 300", " / ".join(f"{a:g}" for a in refs["_p4cv_alphas"]), True)
    add("MSE(P4), 1 600 людей", "1,3155 (R6/R7)", f"{p4['mse']:.6f}", abs(p4["mse"] - EXPECTED["P4_mse"]) < 1e-9)
    add("C(P4), разбиение 8149", "0,0902 (R6/R7)", f"{p4['C']['mean']:.6f}", abs(p4["C"]["mean"] - EXPECTED["P4_C_8149"]) < 1e-9)
    add("C̄(P4), 50 разбиений", "0,0936 (v3.4)", f"{p4['C_bar']['C_bar_50']:.6f}", abs(p4["C_bar"]["C_bar_50"] - EXPECTED["P4_Cbar_50"]) < 1e-9)
    add("MSE(P4‑CV)", "1,3116 (v3.4/R7)", f"{p4cv['mse']:.6f}", abs(p4cv["mse"] - EXPECTED["P4CV_mse"]) < 1e-9)
    add("S1(P4), зарегистрированная", "−0,0372 (v3.4)", f"{p4['S1_family']['S1']['mean']:.6f}", abs(p4["S1_family"]["S1"]["mean"] - EXPECTED["S1_P4"]) < 1e-9)
    add("S1c_LOO(P4), калибровка", "−0,0002 (v3.4)", f"{p4['S1_family']['S1c_LOO']['mean']:.6f}", abs(p4["S1_family"]["S1c_LOO"]["mean"] - EXPECTED["S1cLOO_P4"]) < 1e-9)
    r7json = json.loads((HERE / "adapter-identity-r7-ipip4.json").read_text())["targets"]["CSN"]["rivals"]["P4_item_ridge"]
    add("L/D(P4) как в R7", f"{r7json['L_level']['mean']:.2e} / {r7json['D_deviations']['mean']:.5f}",
        f"{p4['L_D']['r7_crossfit_2000']['L_level']['mean']:.2e} / {p4['L_D']['r7_crossfit_2000']['D_deviations']['mean']:.5f}",
        abs(p4['L_D']['r7_crossfit_2000']['D_deviations']['mean'] - r7json['D_deviations']['mean']) < 1e-9)
    add("r профиля (P4) как в R7", f"{r7json['profile_r']['mean']:.5f}", f"{p4['profile_r']['mean']:.5f}",
        abs(p4["profile_r"]["mean"] - r7json["profile_r"]["mean"]) < 1e-9)
    add("Δ(P4‑CV − P4)", "−0,0040 [−0,0061; −0,0018]", f"{p4cv['delta_P4']['mean']:.4f} {[round(x, 4) for x in p4cv['delta_P4']['ci95']]}",
        abs(p4cv["delta_P4"]["mean"] + 0.003953240298735123) < 1e-9)
    for nm, m in models.items():
        i, r = m["info"], m["metrics"]
        add(f"{nm}: sha256 probs = запись скорера", "true", str(i["record_probs_sha256_match"]), i["record_probs_sha256_match"])
        add(f"{nm}: inputs sha256 = запись скорера", "true", str(i["record_inputs_sha256_match"]), i["record_inputs_sha256_match"])
        add(f"{nm}: вероятности нормированы (max |Σp − 1|)", "< 1e‑4", f"{i['gate']['probs_rows_sum_max_abs_dev_from_1']:.1e}", i["gate"]["probs_rows_sum_max_abs_dev_from_1"] < 1e-4)
        add(f"{nm}: неконечные ожидания (тест/обуч.)", "0 / 0", f"{i['n_nonfinite_test4']} / {i['n_nonfinite_train']}", i["n_nonfinite_test4"] == 0 and i["n_nonfinite_train"] == 0)
        add(f"{nm}: C̃ напрямую − k·C (A3)", "≈ 0", f"{r.get('check_C_tilde_direct_minus_kC', 0):.1e}", r.get("check_C_tilde_direct_minus_kC", 0) < 1e-8)
        add(f"{nm}: L + D − (MSE − MSE(P1))", "≈ 0", f"{r['L_D']['same_people_0_399']['check_L_plus_D_minus_(mse-P1)']:.1e}",
            r["L_D"]["same_people_0_399"]["check_L_plus_D_minus_(mse-P1)"] < 1e-9)
        add(f"{nm}: C(8149) = первое из 50 разбиений", "равны", f"{abs(r['C']['mean'] - r['C_bar']['C_single_8149_from_multipair']):.1e}",
            abs(r["C"]["mean"] - r["C_bar"]["C_single_8149_from_multipair"]) < 1e-12)
    readout = []
    for nm, m in models.items():
        r = m["metrics"]
        lo, hi = r["delta_P4"]["ci95"]
        h11a = ("как «подтверждение» H11a (нижняя граница > −0,02)" if lo > -0.02 else
                "как «опровержение» H11a (верхняя граница < −0,02)" if hi < -0.02 else "недостаточная точность для H11a")
        ct = r["C_tilde_bar"]["ci95"]
        readout.append(f"{nm}: Δ к P4 = {f(r['delta_P4']['mean'])} {ci(r['delta_P4']['ci95'])} — читалось бы {h11a}; "
                       f"прогноз v3.5 «верхняя граница Δ не ниже −0,02»: {'выполнен' if hi >= -0.02 else 'НЕ выполнен'}; "
                       f"C̃̄ {f(r['C_tilde_bar']['mean'])} {ci(ct)} — нижняя граница {'> 0' if ct[0] > 0 else '≤ 0'}.")
    for size, p in h11c.items():
        lo = p["C_tilde_bar_50"]["ci95"][0]
        readout.append(f"H11c‑разведка {size}: C̃̄(real) − C̃̄(perm) = {f(p['C_tilde_bar_50']['mean'])} {ci(p['C_tilde_bar_50']['ci95'])} — "
                       f"прогноз «нижняя граница > 0» {'выполнен' if lo > 0 else 'НЕ выполнен'}.")
    not_done = [
        "Разведка на открытом тесте IPIP‑4: те же тестовые люди использовались в R2–R7 и при выборе инструментов v3.4. "
        "Подтверждающая сила — нулевая; вердикты H11a/b/c выносятся только на IPIP‑5.",
        "T5‑stack (H11b) здесь не считается: требует кросс‑фита β_j на обучающих 0–399 и не входил в поручение; "
        "отрицательная контрольная цель (R7/v3.4) для T5 тоже не считалась.",
        "k для C̃ взят по обучающим 0–399, на которых адаптер обучался (прогнозы в выборке). Запоминание обучающих завысило бы "
        "SD(X) и занизило k (C̃ консервативна). Для сравнения в JSON даны k по прогнозам P4 в выборке и по тестовым прогнозам.",
        "L/D: R7 считает средние X и P1 по одним и тем же 2 000 обучающим; у T5 есть только 0–399, поэтому основной вариант — "
        "смещение уровня по тем же 400 людям; буквальный вариант R7 (m_j по 400 против P1 по 2 000) — в JSON.",
        "S1p/S1c, C̄ и P4‑CV — инструменты ПРОЕКТА v3.4 (не зарегистрирован); рядом сообщаются зарегистрированные S1 и C/C̃ (8149).",
        "ИИ S1/S1c/S1p полной дисперсии держат прогнозы T5 фиксированными: изменчивость обучения самого адаптера "
        "(зерно, рецепт) не входит; её частично показывает пара real/rep.",
        "Модели, оценённые на первых 800 тестовых людях (27B), сравниваются с эталонами, пересчитанными на тех же людях (пары заново, те же зёрна).",
    ]
    result = {
        "status": "EXPLORATORY on the opened IPIP-4 test (records 12800-14399); H11 verdicts on IPIP-5 only. "
                  "IPIP-5 targets not loaded; ipip5 forecast arrays only hashed.",
        "protocol": ["adapter-identity-t5-protocol.md v1.0", "text-vs-cohort-plan-v3.md par. 3, H2b, H3, H11",
                     "v3.2 (size ladder)", "v3.4 DRAFT (S1p, S1c, C-bar, P4-CV)", "v3.5 (recipe/family)"],
        "generated": time.strftime("%Y-%m-%d %H:%M:%S"),
        "script_sha256": SCRIPT_SHA,
        "imported_code_sha256": DEP_SHA,
        "seeds": {"history_shuffles": 1974, "bootstrap": 42, "pairings": [cv.PAIR_SEEDS[0], cv.PAIR_SEEDS[-1]],
                  "training_bootstrap": cv.TB_SEED, "loo_calibration": cv.CAL_SEED, "kfold": 0},
        "b_train": args.b_train,
        "inputs_sha256": in_checks["inputs_sha256"],
        "p4cv": {"alphas": refs["_p4cv_alphas"], "cv_curves": refs["_p4cv_cv_curves"]},
        "checks": {"table": table, "all_ok": bool(all(r["ok"] for r in table))},
        "references": ref_rows,
        "models": models,
        "pairs": {"H11c_real_minus_perm": h11c, "recipe_noise_real_minus_rep": rep},
        "ladder": ladder,
        "pre_registered_readout": readout,
        "not_done": not_done,
        "seconds": round(time.time() - t0, 1),
    }
    result = jsonable(result)
    OUT_JSON.write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n")
    OUT_MD.write_text(markdown(result))
    figure(result)
    print("checks all ok:", result["checks"]["all_ok"])
    for row in table:
        if not row["ok"]:
            print("FAILED CHECK:", row)
    print(f"done in {time.time() - t0:.0f}s ->", OUT_JSON.name, OUT_MD.name, FIG.name)


if __name__ == "__main__":
    main()
