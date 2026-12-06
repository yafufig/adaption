"""Task 15 (plan v2 task 15; v3 par. 5, 8, 10; amendments v3.1-v3.8): closed list of X and the confirmatory analysis.

Subcommands
  manifest-draft
      Closed list of every X of the plan (v3.6 par. 4) with status "есть: path + sha256 + N people" or
      "не проверено: причина" (draft-only status "ожидается" while a block is still running). Reads work/ipip5/pred-*,
      trainperm-*, curve-*, work/t5/probs/probs-*.npz (array `ipip5`), the R5 / R5-icl caches
      (work/ipip5/{base,icl}-ipip5-<model>.jsonl, keys pid = 500000 + i, conditions real / perm0..3 / none) and the
      R5 training caches. R5 caches are converted to arrays (n, 2, 5, 10) of expectations + status
      (work/ipip5/r5arr-<variant>-<model>.npz); v3.7: if any of the 4 primary models lacks a complete 800-1599 block,
      the common R5 N is 800. Writes work/ipip5/predictions-manifest-draft.json. Never creates
      A/ipip5-predictions-manifest.json (the coordinator commits it) and never touches IPIP-5 targets.
  run --corpus ipip4|ipip5 [--b-train 1000] [--out-prefix PATH] [--explore-t5 NAME] [--skip-sdup]
      Full confirmatory analysis with frozen rules: H1 / H1+, H2a / H2b, H3 (S1p along the ridge path, three outcomes,
      priority "refuted", Holm, placebo gates), H4 (N* from the cohort curve), H9, H10a/b/c (R5-mc, R5-cal, R5-stack;
      beta by cross-fit on training 0-399), H11a-c (T5-9B; v3.2 substitution 9B -> 4B), H12a-c (R5-icl), H13 (V-M1);
      H14-H16 (v3.10; H16 as amended by v3.14: slope shrunk to 1 by N/(N + 20), candidates R5 / R5-icl / T1, grid
      to 200, median Delta_N); negative control (a), (a'), (b) and the registered v3 single permutation; training-target permutation leak
      control; P4-CV qualifier; technical gate (training people); S-dup(a/b) sensitivity (v3.1).
      ipip4: targets = opened IPIP-4 test (EXPLORATION / dry run, verdicts are "as if"); forecasts work/ipip4/*,
             T5 `test4` arrays, R5 test caches work/r5/test-<model>.jsonl (absent -> "нет данных").
      ipip5: targets ONLY through ipip5_access.load_ipip5_targets (refuses until the predictions manifest is
             committed); every file of the committed closed list is checked against its sha256 first.
      Output (mode "x"): <prefix>.json (verdicts and statistics) and <prefix>.md (verdict tables).

ASSUMPTIONS (stated before running; checked in code where possible)
 A1. People are independent units (MSE, Delta, L/D, S1 family, C-bar influence): percentile bootstrap, 10 000 draws,
     seed 42. Matched pairs are the unit of the registered single-split C (pairs_and_draws, split seed 8149).
 A2. C is linear in d = real - mean(perm) after per-person centring, so C = mean_pairs mean_items
     (D[u] - D[v]) (Tc[u] - Tc[v]) with D = mean over histories of centred d (checked against
     adapter_identity_r7.pairing_values and calibration_v34.MultiPair to 1e-12). C~ = k C (r7 A3).
 A3. Every X is compared with references on exactly its own people (first n test people); pairs and the 50
     pairings are rebuilt on those people with the same seeds; P4 / P1 / P4-CV are restricted to them.
 A4. d_X uses X's own 4 within-key permutations: local rivals, T1, T2 and T5 the shared ones (rng 1974 once over
     all 1 600, checked against work/t5/inputs.npz), R5 / R5-icl the per-block ones of r5_scheduler (rng 1974 per
     block; blocks read from the scheduler logs and queue). The S1p path controls Q_a use the same permutations.
 A5. k: local cohort rivals SD(P4 cross-fit)/SD(X cross-fit) on 2 000 training people (r7.rival_k); T1 by its
     cross-fit file (v3.6 par. 2); T2 / T5 on training 0-399 (adapter in-sample; v3.19 par. 1: no direction of
     the bias of k is claimed -- on IPIP-4 k_train 1.297 > k_test 1.230); R5 on training 0-399,
     R5-icl on training 0-99 (v3.7); constant forecasts: k undefined, C~ = 0.
 A6. R5 forecast = sum_d d p(d) of the parsed distribution; invalid answers (probs null after 3 attempts) are
     replaced by the training item mean P1 and counted. R5-mc = R5 - mean_j(R5 on training 0-399) + P1_j (v3 literal;
     same-people variant reported). R5-cal = a_j + b_j R5 (OLS on training 0-399, per item and history).
     X-stack = P4 + beta_j (X - P4), beta_j = OLS without intercept of (y - P4_cf) on (X - P4_cf) on the training
     people (P4_cf = P4 5-fold cross-fit forecasts); training stack forecasts for k by KFold(5, shuffle, 0) cross-fit.
 A7. Three outcomes (v3 par. 5 as clarified by v3.14 par. 5). Confirmed: the 95 % CI bound on the confirming side passes the threshold (for every X:
     intersection). Refuted: the 95 % CI bound on the refuting side passes the threshold AND the Holm-adjusted
     one-sided bootstrap p (share of bootstrap means on the null side, (c + 1)/(B + 1)) is < 0.05 within the
     hypothesis. H3 follows v3.4 par. 2.3 literally (refuted = Holm p < 0.05 on p = 1 - Phi(S1p / SE_total);
     priority "refuted"). Otherwise "insufficient precision".
 A8. S1p total-variance SD_training: calibration_v34.training_bootstrap (B = 1 000, rng 4343) per sample of people
     and permutations, X held fixed. In S-dup the SD_training of the main analysis is reused (shortcut, reported).
 A9. Cohort curve: per subsample envelope = min(MSE(P1_s), MSE(P4_s)) (P1 only for N < 21); N* = smallest N with the
     median envelope <= MSE(X) on the same people; also with the p10 / p90 envelope. If X beats the full-cohort
     envelope, N* = "> 2000" (censored above).
 A10. Negative control: target permutation j = default_rng(4040 + j).permutation(n), j = 1..100, on X's own people.
 A11. v3.19 par. 1 (S-stack, sensitivity row of H10b / H11b / H12b; main verdicts unchanged): beta_j = OLS without
     intercept of (y - P4) on (X - P4) on the OPENED IPIP-4 test people (P4 = ordinary cohort forecast, alpha 30, file
     work/ipip4/pred-P4_item_ridge.npz): T5 / T2 all their IPIP-4 test people (T5-27B: its 800), R5 the first 200 if
     that block is complete for the model (else "не проверено"), R5-icl likewise (no IPIP-4 test answers of R5-icl
     exist -> "не проверено"). beta is applied unchanged to the corpus of the run: X-Sstack = P4 + beta (X - P4).
     On corpus = ipip4 the fit and the evaluation people overlap: S-stack is in-sample there and informative only on
     IPIP-5 (stated in the output). Same threshold -0.005, Holm within the S-stack row set.
 A12. v3.19 par. 2 (H14, descriptive): N*_0 for X without cohort calibration (R5, R5-icl, text rules) and N*_trained
     for X trained on the 2 000 cohort people (T1, T2/R3, T5; bounded above by their own training cohort; grid top
     2 000). Envelope sensitivity min(P1_N, P2_N, P3_N, P4_N, P4-CV_N) on the SAME stored v3.6 subsamples (rng 6060,
     200 per N; idx from curve-N*.npz): P2 = domain ridge (alpha 30), P3 = factor model (FA 5, random_state 0) as in
     R7 v1.2, P4-CV = standardized ridge with alpha by KFold(5, shuffle, 0) inside the subsample over
     (1, 3, 10, 30, 100, 300, 1000, 3000). As for P4, the extra rivals are fitted only for N >= 21 (envelope = P1 below).
     Log-linear interpolation of N* between grid nodes (first crossing of the median envelope; descriptive).
     Spearman rho(T5) is also reported without 27B and leave-one-out.
 A13. v3.19 par. 4: P8_mice (pred-P8_mice.npz of adapter_identity_predict5.py stage `mice`) is a local X without verdict.
 No normality assumption except the v3.4 total-variance S1p CIs and the (b) criterion (normal by definition of v3.4).

Seeds: 42 (bootstraps), 1974 (history permutations), 8149..8198 (pairings), 4041..4140 (negative control),
       4040 (registered v3 negative control), 4343 (training bootstrap), 7341 (LOO calibration shuffles),
       0 (KFold), 6041..6140 (training-target permutations, stored files), 6060 (curve, stored files),
       1919 (v3.19 S-stack synthetic self-check only).

Usage
  OMP_NUM_THREADS=3 .venv/bin/python A/adapter_identity_confirm5.py manifest-draft
  OMP_NUM_THREADS=3 .venv/bin/python A/adapter_identity_confirm5.py run --corpus ipip4     # dry run (exploration)
"""

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_var, "3")

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import re  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
sys.path.insert(0, str(HERE))

from scipy.stats import norm  # noqa: E402
from sklearn.model_selection import KFold  # noqa: E402

import adapter_identity_r7 as r7  # noqa: E402
import calibration_v34 as cv  # noqa: E402
import ipip5_access  # noqa: E402
from adapter_identity_audit import shuffle_within_key  # noqa: E402
from adapter_identity_ipip import load_ipip  # noqa: E402
from adapter_identity_ridge_reference import pairs_and_draws  # noqa: E402

WORK = REPO / "work"
ARCHIVE = WORK / "adapter-evidence" / "ipip50.zip"
CORPUS_DIR = {"ipip4": WORK / "ipip4", "ipip5": WORK / "ipip5"}
T5_PROBS = WORK / "t5" / "probs"
T5_INPUTS = WORK / "t5" / "inputs.npz"
R5_DIR = WORK / "r5"
DRAFT = WORK / "ipip5" / "predictions-manifest-draft.json"
REGISTERED = HERE / "ipip5-predictions-manifest.json"
ADDENDUM = HERE / "ipip5-manifest-addendum.json"
OFFSET = 10800
TARGET = np.arange(20, 30)
SHUFFLES = 4
N_TEST = 1600
B_PERSON = 10000
DIGITS = np.arange(1, 6, dtype=float)
PATH_ALPHAS = cv.PATH_ALPHAS                       # (3, 30, 300, 3000): S1p (path) controls
PLACEBO = ("ridge_a100", "ridge_a1000")            # v3.4 par. 2.3 placebo gates
PAIR_SEEDS = cv.PAIR_SEEDS                         # 8149..8198
NC_SEEDS = tuple(4040 + j for j in range(1, 101))  # v3.4 par. 4.3
NC_V3_SEED = 4040
TB_DEFAULT = cv.TB_IPIP4                           # 1 000 training bootstraps
HOSTED = ("qwen3.5-397b", "deepseek-v4-flash", "glm-5.2", "gemma-4-31b-it")
HOSTED_SECONDARY = ("glm-5.3-flash", "qwen3.8-27b", "gemma-4-26b-a4b-it")
R5_OFFSET = {"train": 100000, "test": 0, "ipip5": 500000}
R5_TRAIN_PEOPLE = 400
ICL_TRAIN_PEOPLE = 100                             # v3.7: k and stack for icl from training 0-99
RULE_800 = 800
ICL_MIN = 400
GATE_VALID, GATE_SIGNAL_SD, GATE_MASS = 0.95, 0.05, 0.9
# rivals with stored files (task 7), closed list v3.6
LOCAL = ("P0_midpoint", "P1_item_mean", "PS_style_ridge", "P2_domain_ridge", "P3_factor_model", "P4_item_ridge",
         "P5_knn", "P6_softimpute", "P7_hgb", "T0_text_ridge", "H9a_text_rule", "H9b_abdurahman", "H9b_abdurahman_K5",
         "P4cv_ridge", "PS_plus_P4", "VM1", "VM1_v11_best_mix", "ridge_a3", "ridge_a100", "ridge_a1000", "ridge_a3000",
         "T1_personal_lora", "P8_mice")
CONSTANT = ("P0_midpoint", "P1_item_mean")
NO_COHORT_BEST = ("P0_midpoint", "H9a_text_rule", "H9b_abdurahman")    # v3 H9
TRAINPERM_OBLIGATORY = ("PS_style_ridge", "P2_domain_ridge", "P3_factor_model", "P4_item_ridge", "P5_knn",
                        "P6_softimpute", "P7_hgb", "T0_text_ridge", "P4cv_ridge", "PS_plus_P4", "VM1")
TRAINPERM_DESCRIPTIVE = ("VM1_v11_best_mix", "ridge_a3", "ridge_a100", "ridge_a1000", "ridge_a3000")
CURVE_GRID = (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000)
T5_LADDER = tuple(f"t5-{s}-{v}" for s in ("2b", "4b", "9b", "27b") for v in ("real", "perm", "rep")
                  if not (v == "rep" and s in ("2b", "27b")))
T5_V35 = ("t5-auto-9b", "t5-hp-9b", "t5-g4b", "t5-oss20b")
T5_V351 = ("t5-bs-9b", "t5-bs-4b")
T2_NAME = "r3-4b-base"
EXPECTED_IPIP4 = {"P4_mse": 1.3155365471854659, "P4_C_8149": 0.09023834224760026, "P4_Cbar_50": 0.09362063338740503,
                  "P4CV_mse": 1.3115833068867309, "S1_P4": -0.03723284857417569,
                  "S1cLOO_P4": -0.0001562784811521327, "P4CV_minus_P4": -0.003953240298735123}
_FORBIDDEN = "load_ipip5_" + "targets"
# v3.10 H14: total parameters (MoE: all experts) from the Hugging Face model cards (API field safetensors.total,
# queried 2026-12-05); hosted R5 ids are assumed to be these checkpoints
MODEL_PARAMS = {"t5-2b": 2274069824, "t5-4b": 4659865088, "t5-9b": 9653104368, "t5-27b": 27781427952,
                "qwen3.5-397b": 403397928944, "deepseek-v4-flash": 290944616402, "glm-5.2": 753329940480,
                "gemma-4-31b-it": 31273088876}
MODEL_PARAMS_SOURCE = {"t5-2b": "Qwen/Qwen3.5-2B", "t5-4b": "Qwen/Qwen3.5-4B", "t5-9b": "Qwen/Qwen3.5-9B",
                       "t5-27b": "Qwen/Qwen3.6-27B", "qwen3.5-397b": "Qwen/Qwen3.5-397B-A17B",
                       "deepseek-v4-flash": "deepseek-ai/DeepSeek-V4-Flash", "glm-5.2": "zai-org/GLM-5.2",
                       "gemma-4-31b-it": "google/gemma-4-31B-it",
                       "_how": "huggingface.co/api/models/<repo> safetensors.total, 2026-12-05"}


def size_key(nm):
    m = re.match(r"t5-(\d+b)-", nm)
    if m:
        return f"t5-{m.group(1)}"
    if ":" in nm:
        return nm.split(":", 1)[1]
    return None


# ---- small utilities ---------------------------------------------------------------------------------------

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def sha_array(a):
    a = np.ascontiguousarray(a)
    h = hashlib.sha256()
    h.update(str(a.dtype).encode()); h.update(str(a.shape).encode()); h.update(a.tobytes())
    return h.hexdigest()


def rel(path):
    p = Path(path).resolve()
    try:
        return p.relative_to(REPO).as_posix()
    except ValueError:          # outside the repository (only in code tests)
        return p.as_posix()


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return jsonable(x.tolist())
    if isinstance(x, np.floating):
        return None if not np.isfinite(x) else float(x)
    if isinstance(x, float):
        return None if not np.isfinite(x) else x
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def git(*args):
    return subprocess.run(["git", *args], cwd=HERE, capture_output=True, text=True).stdout.strip()


def environment():
    import scipy
    import sklearn
    return {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
            "sklearn": sklearn.__version__, "platform": platform.platform(), "git_head": git("rev-parse", "HEAD"),
            "git_dirty_article_study": git("status", "--porcelain", "--", ".").splitlines(),
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS")}


def code_hashes():
    files = ("adapter_identity_confirm5.py", "adapter_identity_r7.py", "calibration_v34.py", "adapter_identity_audit.py",
             "adapter_identity_ipip.py", "adapter_identity_ridge_reference.py", "adapter_identity_lora.py",
             "adapter_identity_r4.py", "ipip5_access.py", "adapter_identity_r5.py", "r5_scheduler.py",
             "adapter_identity_r5x.py", "adapter_identity_predict5.py")
    return {f: sha256_file(HERE / f) for f in files if (HERE / f).exists()}


def refuse_targets():
    """Dry runs and the manifest draft never read IPIP-5 targets: the loader is replaced in this process."""
    def refuse(*_a, **_k):
        raise PermissionError("this mode must not read IPIP-5 targets")
    setattr(ipip5_access, _FORBIDDEN, refuse)
    return True


def q2(b, lev):
    return np.quantile(b, [(1 - lev) / 2, 1 - (1 - lev) / 2], axis=0)


def p_side(boot, thr, null_side):
    """One-sided bootstrap p: share of bootstrap means on the null side of thr ((c + 1) / (B + 1))."""
    c = np.sum(boot >= thr) if null_side == "ge" else np.sum(boot <= thr)
    return float((c + 1) / (len(boot) + 1))


# ---- R5 caches -> arrays -----------------------------------------------------------------------------------

def read_cache(path):
    out, bad = {}, 0
    if not Path(path).exists():
        return out, 0
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:   # a line being written by the scheduler
                bad += 1
                continue
            out[rec["key"]] = rec
    return out, bad


def cache_arrays(cache, offset_id, n, variant):
    """Returns probs (n,2,5,10,5) float32 NaN-missing, expect (n,2,5,10), status (n,2,5) int8 (0 missing, 1 valid,
    2 invalid); base also none (n,10,5)/(n,10)/(n,) and rep (n,2,10,5)/(n,2,10)/(n,2)."""
    names = ["real"] + [f"perm{d}" for d in range(SHUFFLES)]
    probs = np.full((n, 2, 5, 10, 5), np.nan, np.float32)
    status = np.zeros((n, 2, 5), np.int8)
    extra = {}
    for i in range(n):
        pid = offset_id + i
        for h in range(2):
            for c, nm in enumerate(names):
                key = f"{pid}|h{h}|{nm}" + ("|icl" if variant == "icl" else "")
                rec = cache.get(key)
                if rec is None:
                    continue
                if rec.get("probs") is None:
                    status[i, h, c] = 2
                else:
                    status[i, h, c] = 1
                    probs[i, h, c] = np.asarray(rec["probs"], np.float32)
    if variant == "base":
        pn = np.full((n, 10, 5), np.nan, np.float32); sn = np.zeros(n, np.int8)
        pr = np.full((n, 2, 10, 5), np.nan, np.float32); sr = np.zeros((n, 2), np.int8)
        for i in range(n):
            pid = offset_id + i
            rec = cache.get(f"{pid}|none")
            if rec is not None:
                sn[i] = 2 if rec.get("probs") is None else 1
                if sn[i] == 1:
                    pn[i] = np.asarray(rec["probs"], np.float32)
            for h in range(2):
                rec = cache.get(f"{pid}|h{h}|real|rep")
                if rec is not None:
                    sr[i, h] = 2 if rec.get("probs") is None else 1
                    if sr[i, h] == 1:
                        pr[i, h] = np.asarray(rec["probs"], np.float32)
        extra = {"none_probs": pn, "none_status": sn, "none_expect": (pn.astype(float) * DIGITS).sum(-1),
                 "rep_probs": pr, "rep_status": sr, "rep_expect": (pr.astype(float) * DIGITS).sum(-1)}
    expect = (probs.astype(float) * DIGITS).sum(-1)
    return {"probs": probs, "expect": expect, "status": status, **extra}


def complete_people(arr, variant):
    ok = (arr["status"] > 0).all(axis=(1, 2))
    if variant == "base":
        ok &= arr["none_status"] > 0
    return ok


def prefix_len(ok):
    bad = np.flatnonzero(~ok)
    return int(bad[0]) if len(bad) else int(len(ok))


def cache_file(variant, split, model):
    if split == "ipip5":
        return WORK / "ipip5" / f"{variant}-ipip5-{model}.jsonl"
    if variant == "base":
        return R5_DIR / f"{split}-{model}.jsonl"
    return R5_DIR / f"{variant}-{split}-{model}.jsonl"


def scheduler_blocks(model, variant, split):
    """Blocks (start, end) actually started by r5_scheduler for (model, variant, split): sched-*.log lines, else queue."""
    blocks = set()
    for p in sorted(R5_DIR.glob("sched-*.log")):
        for line in p.read_text().splitlines():
            if '"block"' not in line:
                continue
            try:
                b = json.loads(line)["block"]
            except Exception:
                continue
            if b["model"] == model and b["variant"] == variant and b["split"] == split:
                blocks.add((b["start"], b["end"]))
    source = "scheduler logs"
    if not blocks and (R5_DIR / "queue.jsonl").exists():
        for line in (R5_DIR / "queue.jsonl").read_text().splitlines():
            if line.strip() and not line.startswith("#"):
                b = json.loads(line)
                if b.get("model") == model and b.get("variant") == variant and b.get("split") == split:
                    blocks.add((b["start"], b["end"]))
        source = "queue.jsonl"
    blocks = sorted(blocks)
    for (a0, b0), (a1, b1) in zip(blocks, blocks[1:]):
        assert b0 <= a1, f"overlapping scheduler blocks {blocks} for {model} {variant} {split}"
    return blocks, source


def block_perms(inputs, histories, blocks, n):
    """Per-block within-key permutations exactly as r5 jobs_for / r5x jobs (rng 1974 created per block)."""
    perms = [[np.full((n, len(c)), np.nan) for _ in range(SHUFFLES)] for c, _ in histories]
    covered = np.zeros(n, bool)
    for a, b in blocks:
        b_ = min(b, n)
        if a >= b_:
            continue
        people = inputs[a:b]
        rng = np.random.default_rng(1974)
        for h, (cols, groups) in enumerate(histories):
            known = people[:, cols]
            for d in range(SHUFFLES):
                q = shuffle_within_key(known, groups, rng)
                perms[h][d][a:b_] = q[: b_ - a]
        covered[a:b_] = True
    return perms, covered


# ---- manifest draft ----------------------------------------------------------------------------------------

def closed_list_spec():
    """Every X of plan v3-v3.8 (closed list, v3.6 par. 4): id, family, role, plan reference."""
    L = []
    role_local = {"P4_item_ridge": "основной эталон (H1-H13)", "P4cv_ridge": "квалификатор P4-CV (v3.4 §6)",
                  "VM1": "H13 (V-M1)", "PS_plus_P4": "соперник H13", "VM1_v11_best_mix": "описательно (V-M1 v1.1)",
                  "ridge_a3": "контроль пути S1p", "ridge_a3000": "контроль пути S1p",
                  "ridge_a100": "плацебо-ворота H3", "ridge_a1000": "плацебо-ворота H3",
                  "T1_personal_lora": "T1 (H1, H1+, H2a, H2b, H3)", "P0_midpoint": "соперник H9 без когорты",
                  "H9a_text_rule": "соперник H9 без когорты", "H9b_abdurahman": "соперник H9 (Abdurahman 2023)",
                  "H9b_abdurahman_K5": "описательно (H9-b, K=5)", "P1_item_mean": "эталон L/D, H10a, H4",
                  "P8_mice": "описательно, без вердикта (MICE: IterativeImputer + BayesianRidge)"}
    for nm in LOCAL:
        L.append({"id": nm, "family": "local", "role": role_local.get(nm, "соперник P (описательно)"),
                  "plan": "v3.19 §4" if nm == "P8_mice" else "v2 задача 7; v3 §2; v3.4; v3.6"})
    L.append({"id": "T1_personal_lora:train_crossfit5", "family": "local-train", "role": "k для C̃ T1 (v3.6 §2)",
              "plan": "v3.6 §2"})
    for nm in TRAINPERM_OBLIGATORY + TRAINPERM_DESCRIPTIVE:
        L.append({"id": f"trainperm:{nm}", "family": "trainperm",
                  "role": "контроль утечки (обязательно)" if nm in TRAINPERM_OBLIGATORY else "контроль утечки (описательно)",
                  "plan": "v3.4 §5; v3.6 §3"})
    for n in CURVE_GRID:
        L.append({"id": f"curve:N{n}", "family": "curve", "role": "кривая когорты H4", "plan": "v3.6 §1"})
    L.append({"id": T2_NAME, "family": "T2", "role": "T2 (R3, Qwen3-4B-Base; H1, H1+, H2, H3 при допуске)",
              "plan": "v2; v3 §2, задача 4′"})
    for nm in T5_LADDER:
        role = ("H11 основная (9B)" if nm == "t5-9b-real" else "H11c контроль (9B)" if nm == "t5-9b-perm"
                else "запасная H11 (4B, v3.2 §2)" if nm in ("t5-4b-real", "t5-4b-perm") else
                "шум рецепта (T5-rep)" if nm.endswith("rep") else "ряд по размеру (описательно)")
        L.append({"id": nm, "family": "T5", "role": role, "plan": "v3 H11; v3.2 §2"})
    for nm in T5_V35:
        L.append({"id": nm, "family": "T5-v3.5", "role": "устойчивость к рецепту/семейству (описательно)", "plan": "v3.5"})
    for nm in T5_V351:
        L.append({"id": nm, "family": "T5-v3.5.1", "role": "малый батч (разведка)", "plan": "v3.5.1"})
    for m in HOSTED:
        L.append({"id": f"R5:{m}", "family": "R5", "role": "T3·m (H1, H1+, H2, H3, H4, H9, H10)", "plan": "v2; v3; v3.3; v3.7"})
        for d in ("mc", "cal", "stack"):
            L.append({"id": f"R5-{d}:{m}", "family": "R5-derived", "role": {"mc": "H10a, N*(R5-mc)", "cal": "H10c, N*(R5-cal)",
                                                                             "stack": "H10b"}[d],
                      "plan": "v3 §2 (без новых вызовов; параметры на обучающих 0–399)"})
    for m in HOSTED:
        L.append({"id": f"R5-icl:{m}", "family": "R5-icl", "role": "H12a–c (+ R5-icl-stack)", "plan": "v3.2 §1; v3.7"})
    for m in HOSTED_SECONDARY:
        L.append({"id": f"R5-secondary:{m}", "family": "R5-secondary", "role": "вторично (v3.2 §3)", "plan": "v3.2 §3; v3.7"})
    for v in ("R5-T1", "R5-point", "R5-cot"):
        L.append({"id": f"{v}", "family": "R5-robustness", "role": "устойчивость (только тест IPIP-4)", "plan": "v3.2 §4"})
    L.append({"id": "V-M2", "family": "V", "role": "разведка (только тест IPIP-4, первые 800)", "plan": "v3.2 §5"})
    L.append({"id": "OPPU-7-8B", "family": "GPU", "role": "персональные адаптеры 7–8B (вторично)", "plan": "v3 §2"})
    L.append({"id": "E11", "family": "E11", "role": "платоническое ядро (разведка)", "plan": "v3.8"})
    L.append({"id": "E11e", "family": "E11", "role": "кросс-модальное ядро (разведка)", "plan": "v3.9"})
    L.append({"id": "V-M2-lite", "family": "V", "role": "картинка против текста (разведка, тест IPIP-4 0–199)", "plan": "v3.9"})
    L.append({"id": "curve:N400", "family": "curve-extra", "role": "огибающая H16 при N = 400 (v3.10 Q3)", "plan": "v3.10"})
    # v3.19 par. 1: inputs of the S-stack beta (opened IPIP-4 test people); T5 test4 arrays are inside the probs files
    L.append({"id": "S-stack-fit:P4_item_ridge@ipip4", "family": "S-stack-fit", "role": "P4 на тестовых IPIP-4 для β S-stack",
              "plan": "v3.19 §1"})
    for m in HOSTED:
        for v in ("R5", "R5-icl"):
            L.append({"id": f"S-stack-fit:{v}:{m}", "family": "S-stack-fit",
                      "role": f"ответы {v} на тестовых IPIP-4 0–{SSTACK_R5_PEOPLE - 1} для β S-stack", "plan": "v3.19 §1"})
    return L


def npz_entry(path, key=None):
    with np.load(path, allow_pickle=False) as z:
        shapes = {k: list(z[k].shape) for k in z.files if k != "meta"}
        n = None
        if key and key in z.files:
            n = int(z[key].shape[0])
        elif "real" in z.files:
            n = int(z["real"].shape[0])
        elif "pred" in z.files:
            n = int(z["pred"].shape[1])
        elif "P4" in z.files:
            n = int(z["P4"].shape[1])
        info = {"path": rel(path), "sha256": sha256_file(path), "bytes": path.stat().st_size, "n_people": n,
                "shapes": shapes}
        if key and key in z.files:
            info[f"sha256_array_{key}"] = sha_array(z[key])
    return info


def r5_draft(variant, models, split="ipip5", n=N_TEST, write=True):
    """Convert the IPIP-5 caches of `models` to arrays; completeness per person; files written unless registered."""
    out = {}
    for m in models:
        path = cache_file(variant, split, m)
        if not path.exists():
            out[m] = {"cache": None}
            continue
        cache, bad = read_cache(path)
        arr = cache_arrays(cache, R5_OFFSET[split], n, variant)
        ok = complete_people(arr, variant)
        st = arr["status"]
        present = st > 0
        info = {"cache": {"path": rel(path), "sha256": sha256_file(path), "bytes": path.stat().st_size,
                          "records": len(cache), "unparsed_lines": bad},
                "complete_people": int(ok.sum()), "complete_prefix": prefix_len(ok),
                "complete_0_799": bool(ok[:RULE_800].all()), "complete_800_1599": bool(ok[RULE_800:].all()),
                "valid_share_present": float((st == 1).sum() / max(present.sum(), 1)),
                "blocks": scheduler_blocks(m, variant, split)[0]}
        if variant == "base":
            info["none_valid_share_present"] = float((arr["none_status"] == 1).sum() / max((arr["none_status"] > 0).sum(), 1))
        if write:
            dest = WORK / "ipip5" / f"r5arr-{variant}-{m}.npz"
            meta = {"kind": "r5arr", "variant": variant, "model": m, "split": split, "offset_id": R5_OFFSET[split],
                    "cache_sha256": info["cache"]["sha256"], "records": len(cache),
                    "format": "probs (n,2,5,10,5) float32 NaN = missing/invalid; expect = sum d p(d); status 0 missing "
                              "1 valid 2 invalid; axis 2 = real, perm0..3; base: none_*, rep_*",
                    "written": time.strftime("%Y-%m-%d %H:%M:%S")}
            arrays = {k: v for k, v in arr.items()}
            with dest.open("wb") as f:
                np.savez_compressed(f, **arrays, meta=np.array(json.dumps(meta)))
            info["array"] = {"path": rel(dest), "sha256": sha256_file(dest), "bytes": dest.stat().st_size}
        out[m] = info
    return out


def train_cache_entry(variant, model, people, write=False):
    """Training cache of R5 / R5-icl (people 0..people-1): counts; the draft also freezes it as an array file."""
    path = cache_file(variant, "train", model)
    if not path.exists():
        return None
    cache, bad = read_cache(path)
    arr = cache_arrays(cache, R5_OFFSET["train"], people, variant)
    ok = (arr["status"][:, :, 0] > 0).all(1)
    out = {"path": rel(path), "sha256": sha256_file(path), "records": len(cache), "unparsed_lines": bad,
           "people_with_real": int(ok.sum()), "real_prefix": prefix_len(ok)}
    if write:
        dest = WORK / "ipip5" / f"r5arr-train-{variant}-{model}.npz"
        meta = {"kind": "r5arr-train", "variant": variant, "model": model, "people": people, "cache_sha256": out["sha256"],
                "written": time.strftime("%Y-%m-%d %H:%M:%S")}
        with dest.open("wb") as f:
            np.savez_compressed(f, **arr, meta=np.array(json.dumps(meta)))
        out["array"] = {"path": rel(dest), "sha256": sha256_file(dest)}
    return out


def registered_manifest_committed():
    return ipip5_access.predictions_committed(REGISTERED)


def cmd_manifest_draft(args):
    refuse_targets()
    t0 = time.time()
    d5 = CORPUS_DIR["ipip5"]
    committed = registered_manifest_committed()
    write_arrays = not committed
    spec = closed_list_spec()
    entries = []
    r5_base = r5_draft("base", HOSTED + HOSTED_SECONDARY, write=write_arrays)
    r5_icl = r5_draft("icl", HOSTED, write=write_arrays)
    # v3.7: common N for the 4 primary models
    primary = [r5_base[m] for m in HOSTED]
    if all(p.get("cache") and p["complete_0_799"] and p["complete_800_1599"] for p in primary):
        n_r5, rule = N_TEST, "все 4 модели полны 0–1599 → N = 1 600"
    elif all(p.get("cache") and p["complete_0_799"] for p in primary):
        n_r5, rule = RULE_800, "v3.7: блок 800–1599 не полон хотя бы у одной модели → правило 800, N = 800"
    else:
        n_r5, rule = 0, "блок 0–799 не полон хотя бы у одной модели → R5 «не проверено (срок)», если так на отсечке"
    icl_prefix = min((r5_icl[m].get("complete_prefix", 0) if r5_icl[m].get("cache") else 0) for m in HOSTED)
    n_icl = icl_prefix if icl_prefix >= ICL_MIN else 0
    t5_files = {p.name[len("probs-"):-len(".npz")]: p for p in sorted(T5_PROBS.glob("probs-*.npz"))}
    for e in spec:
        x, fam = e["id"], e["family"]
        st = {"status": None}
        try:
            if fam == "local":
                p = d5 / f"pred-{x}.npz"
                st = ({"status": "есть", "files": [npz_entry(p)]} if p.exists()
                      else {"status": "не проверено", "reason": "файл прогнозов отсутствует"})
            elif fam == "local-train":
                p = d5 / "train-T1_personal_lora_crossfit5.npz"
                st = ({"status": "есть", "files": [npz_entry(p)]} if p.exists()
                      else {"status": "не проверено", "reason": "кросс-фит T1 отсутствует"})
            elif fam == "trainperm":
                p = d5 / f"trainperm-{x.split(':', 1)[1]}.npz"
                st = ({"status": "есть", "files": [npz_entry(p)]} if p.exists()
                      else {"status": "не проверено", "reason": "файл перестановок обучающих целей отсутствует"})
            elif fam == "curve":
                p = d5 / f"curve-N{int(x.split(':N')[1]):04d}.npz"
                st = ({"status": "есть", "files": [npz_entry(p)]} if p.exists()
                      else {"status": "не проверено", "reason": "файл кривой отсутствует"})
            elif fam in ("T2", "T5", "T5-v3.5", "T5-v3.5.1"):
                p = t5_files.get(x)
                if p is None:
                    st = {"status": "ожидается" if fam in ("T2", "T5") or x in ("t5-hp-9b", "t5-g4b") else "не проверено",
                          "reason": ("GPU-оценка в очереди vast.ai (журнал 2026-12-05)" if fam in ("T2", "T5") or
                                     x in ("t5-hp-9b", "t5-g4b") else
                                     "GPU-оценка не помещается в срок (журнал 2026-12-05 01:45)")}
                else:
                    with np.load(p) as z:
                        has5 = "ipip5" in z.files
                    if not has5:
                        st = {"status": "не проверено", "reason": "в файле нет массива ipip5"}
                    else:
                        ent = npz_entry(p, key="ipip5")
                        recp = Path(str(p) + ".json")
                        if recp.exists():
                            rec = json.loads(recp.read_text())
                            ent["scorer_record"] = {"path": rel(recp), "sha256": sha256_file(recp),
                                                    "probs_sha256_match": rec.get("probs_sha256") == ent["sha256"],
                                                    "train_mean_digit_mass": rec.get("train_mean_digit_mass"),
                                                    "train_valid_share": rec.get("train_valid_share"),
                                                    "ipip5_valid_share": rec.get("ipip5_valid_share")}
                        st = {"status": "есть", "files": [ent]}
            elif fam == "R5":
                m = x.split(":", 1)[1]
                info = r5_base[m]
                tr = train_cache_entry("base", m, R5_TRAIN_PEOPLE, write=write_arrays)
                if not info.get("cache"):
                    st = {"status": "ожидается", "reason": "кэш IPIP-5 отсутствует (очередь v3.7)"}
                else:
                    files = [info["cache"]] + ([info["array"]] if "array" in info else []) + ([tr] if tr else []) + \
                            ([tr["array"]] if tr and "array" in tr else [])
                    if n_r5 and info["complete_prefix"] >= n_r5:
                        st = {"status": "есть", "files": files, "n_people": n_r5, "detail": info}
                    else:
                        st = {"status": "ожидается", "files": files, "detail": info,
                              "reason": f"полных людей с начала: {info['complete_prefix']} (нужно ≥ 800 к отсечке 2026-12-06 15:00, v3.11)"}
            elif fam == "R5-derived":
                m = x.split(":", 1)[1]
                tr = train_cache_entry("base", m, R5_TRAIN_PEOPLE)
                base_ok = r5_base[m].get("cache") and n_r5
                st = ({"status": "есть (производная)", "derived_from": [f"R5:{m}", f"train:{m}"], "files": [tr],
                       "n_people": n_r5} if base_ok and tr and tr["real_prefix"] >= R5_TRAIN_PEOPLE else
                      {"status": "ожидается", "reason": "зависит от R5 на IPIP-5 и обучающих 0–399"})
            elif fam == "R5-icl":
                m = x.split(":", 1)[1]
                info = r5_icl[m]
                tr = train_cache_entry("icl", m, ICL_TRAIN_PEOPLE, write=write_arrays)
                files = ([info["cache"]] if info.get("cache") else []) + ([info["array"]] if "array" in info else []) + \
                        ([tr] if tr else []) + ([tr["array"]] if tr and "array" in tr else [])
                if info.get("cache") and n_icl:
                    st = {"status": "есть", "files": files, "n_people": n_icl, "detail": info}
                else:
                    st = {"status": "ожидается", "files": files, "detail": info if info.get("cache") else None,
                          "reason": "H12 требует R5-icl у всех 4 моделей у ≥ 400 людей (v3.7); обучающие icl 0–99 — "
                                    f"{'есть' if tr and tr['real_prefix'] >= ICL_TRAIN_PEOPLE else 'не полны'}"}
            elif fam == "R5-secondary":
                m = x.split(":", 1)[1]
                info = r5_base[m]
                st = ({"status": "не проверено", "reason": "не проверено (срок): блок 6 очереди v3.7 (журнал 2026-12-05 01:45)"}
                      if not info.get("cache") else {"status": "ожидается", "files": [info["cache"]], "detail": info})
            elif fam == "R5-robustness":
                st = {"status": "не проверено", "reason": "по v3.2 §4 только тест IPIP-4 (разведка), на IPIP-5 не "
                                                          "предусмотрено; на тесте IPIP-4 — не проверено (срок, журнал 2026-12-05 01:45)"}
            elif fam == "V":
                st = {"status": "не проверено", "reason": f"{e['id']} ({e['plan']}): на IPIP-5 не переносится; на IPIP-4 — разведка"}
            elif fam == "GPU":
                st = {"status": "не проверено", "reason": "протокол OPPU/Aplaud не зарегистрирован, GPU-бюджет занят рядом T5 (v3 §2: вторично)"}
            elif fam == "E11":
                st = {"status": "не проверено", "reason": f"{e['plan']}: IPIP-5 не используется (разведка на открытых данных)"}
            elif fam == "S-stack-fit":
                if x.endswith("@ipip4"):
                    p = CORPUS_DIR["ipip4"] / "pred-P4_item_ridge.npz"
                    st = {"status": "есть", "files": [npz_entry(p)]} if p.exists() else \
                        {"status": "не проверено", "reason": "нет pred-P4_item_ridge.npz IPIP-4"}
                else:
                    _, v, m = x.split(":", 2)
                    variant = "icl" if v == "R5-icl" else "base"
                    path = cache_file(variant, "test", m)
                    if not path.exists():
                        st = {"status": "не проверено", "reason": f"нет ответов {v} на тесте IPIP-4 ({rel(path)}): "
                                                                  "строка S-stack для этой модели не проверяется"}
                    else:
                        cache, bad = read_cache(path)
                        ok = complete_people(cache_arrays(cache, R5_OFFSET["test"], N_TEST, variant), variant)
                        ent = {"path": rel(path), "sha256": sha256_file(path), "records": len(cache), "unparsed_lines": bad,
                               "complete_prefix": prefix_len(ok)}
                        st = ({"status": "есть", "files": [ent], "n_people": SSTACK_R5_PEOPLE}
                              if prefix_len(ok) >= SSTACK_R5_PEOPLE else
                              {"status": "не проверено", "files": [ent],
                               "reason": f"блок 0–{SSTACK_R5_PEOPLE - 1} не полон (префикс {prefix_len(ok)})"})
            elif fam == "curve-extra":
                p = d5 / "curve-N0400.npz"
                st = ({"status": "есть", "files": [npz_entry(p)]} if p.exists() else
                      {"status": "не проверено", "reason": "сетка кривой v3.6 не содержит N = 400; H16 сообщает Δ_400 как "
                                                          "«не определено», если координатор не добавит curve-N0400 до манифеста"})
        except Exception as error:  # a file being written must not break the draft
            st = {"status": "ожидается", "reason": f"ошибка чтения: {error!r}"}
        entries.append({**e, **st})
    pending = [e["id"] for e in entries if e["status"] not in ("есть", "есть (производная)", "не проверено")]
    out = {"status": "DRAFT — не закоммичен; зарегистрированный манифест (A/ipip5-predictions-manifest.json) пишет "
                     "координатор. Статусы «ожидается» должны стать «есть» или «не проверено (причина)» до коммита.",
           "generated": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "corpus": "ipip5",
           "task": "v3 §10, задача 15: закрытый список X (v3.6 §4)",
           "code": rel(HERE / "adapter_identity_confirm5.py"), "code_sha256": code_hashes(), "environment": environment(),
           "registered_manifest_committed": committed,
           "plan_versions": {v: sha256_file(HERE / "input" / "ideas" / f"text-vs-cohort-plan-{v}.md")
                             for v in ("v3", "v3.1", "v3.2", "v3.3", "v3.4", "v3.5", "v3.5.1", "v3.6", "v3.7", "v3.8", "v3.9",
                                       "v3.10", "v3.11", "v3.12", "v3.13", "v3.14", "v3.15", "v3.16", "v3.17", "v3.18",
                                       "v3.19")
                             if (HERE / "input" / "ideas" / f"text-vs-cohort-plan-{v}.md").exists()},
           "r5_arrays_written": write_arrays,
           "rules_recorded_in_advance": {
               "T5_substitution_v3.2": "если прогнозы T5-9B на IPIP-5 не сохранены к задаче 15, H11 проверяется на T5-4B "
                                       "и сообщается как «класс 4B»",
               "rule_800_v2_v3.3_v3.7": "если блок R5 IPIP-5 800–1599 не завершён у всех 4 моделей к отсечке "
                                        "2026-12-06 15:00 (v3.11 §1; было 05:00 по v3.7), подтверждающий анализ R5 — на первых 800; прочие X — на 1 600 и, "
                                        "для сравнения, на тех же 800",
               "R5_icl_v3.7": "H12 — на людях, у которых R5-icl есть у всех 4 моделей (≥ 400), иначе «не проверена (срок)»; "
                              "k и stack icl — по обучающим 0–99",
               "cutoff_v3.11": "2026-12-06 15:00 MSK для прогнозов IPIP-5 (v3.11 §1; заменяет 05:00 из v3.7 §3)",
               "unblinding_v3.11": "вскрытие IPIP-5 (коммит манифеста прогнозов) — только по явному решению пользователя после "
                                   "отсечки; до этого load_ipip5_targets не вызывается никем (v3.11 §2)",
               "H16_v3.14": "наклон X-cal сжат к 1: b = 1 + (b_OLS − 1)·N/(N + 20), N ≤ 2 — сдвиг; кандидаты R5, R5-icl, T1; "
                            "сетка до 200; ΔN — медиана по подвыборкам",
               "S_stack_v3.19": "чувствительность H10b/H11b/H12b: β_j по OLS без свободного члена на открытых тестовых "
                                "IPIP-4 (T5 — все его люди теста, 27B — 800; R5 — первые 200 при полном блоке; R5-icl — "
                                "нет ответов на тесте IPIP-4 → «не проверено»), применяется к IPIP-5 без изменений; "
                                "порог −0,005; основные вердикты не меняются",
               "N_star_v3.19": "N*₀ / N*_trained; огибающая-чувствительность min(P1, P2, P3, P4, P4-CV) на тех же "
                               "подвыборках v3.6 (rng 6060, 200); лог-линейная интерполяция N*; ρ(T5) без 27B",
               "P8_mice_v3.19": "IterativeImputer(BayesianRidge, max_iter=10, sample_posterior=False, random_state=0) на 2 000 "
                                "обучающих IPIP-4; описательно, без вердикта",
               "refutation_rule_v3.14": "«опровергнута» = 95 % граница по ту сторону порога И Holm-p < 0,05 внутри гипотезы; "
                                        "H3 — по v3.4",
               "post_opening": "SD бутстрэпа обучающих для S1p (B = 1 000, rng 4343), LOO-калибровка S1c, конверсия кэшей "
                               "R5 по r5arr-файлам этого манифеста; ротация целей на IPIP-5 невозможна по построению"},
           "r5_common_N": {"N": n_r5, "rule": rule,
                           "per_model": {m: {k: r5_base[m].get(k) for k in ("complete_prefix", "complete_people",
                                                                             "complete_0_799", "complete_800_1599",
                                                                             "valid_share_present", "blocks")}
                                         for m in HOSTED}},
           "r5_icl_common_N": {"N": n_icl, "common_complete_prefix": icl_prefix, "min_required": ICL_MIN},
           "closed_list": entries,
           "pending_in_draft": pending,
           "counts": {s: sum(e["status"] == s for e in entries) for s in sorted({e["status"] for e in entries})},
           "seconds": round(time.time() - t0, 1)}
    DRAFT.write_text(json.dumps(jsonable(out), indent=1, ensure_ascii=False, allow_nan=False) + "\n")
    log("manifest draft", DRAFT, json.dumps(out["counts"], ensure_ascii=False), "R5 N:", n_r5, "icl N:", n_icl,
        f"{out['seconds']}s")


# ---- data ----------------------------------------------------------------------------------------------------

class Data:
    """Corpus-level data: cohort, test histories (+ truth), histories, shared permutations, calibrations."""

    def __init__(self, corpus):
        self.corpus = corpus
        train, test4, statements, histories, *_ = load_ipip(ARCHIVE, offset=OFFSET)
        self.histories = [(np.asarray(c), [np.asarray(g) for g in gs]) for c, gs in histories]
        for (c0, g0), (c1, g1, _) in zip(self.histories, r7.histories_for("CSN")):
            assert np.array_equal(c0, c1) and all(np.array_equal(a, b) for a, b in zip(g0, g1))
        self.train = train
        self.y_tr = train[:, TARGET].astype(float)
        self.cohort_mean = self.y_tr.mean(0)
        self.statements = statements
        self.test4_truth = test4[:, TARGET].astype(float)      # opened IPIP-4 test (v3.19 S-stack fit people)
        self.checks = {}
        if corpus == "ipip4":
            inputs = test4.astype(np.float64)
            truth = test4[:, TARGET].astype(float)
        else:
            inputs, _, hist5, *_ = ipip5_access.load_ipip5_inputs(ARCHIVE)
            assert np.isnan(inputs[:, TARGET]).all()
            targets = ipip5_access.load_ipip5_targets(ARCHIVE)          # refuses until the manifest is committed
            commit = json.loads(ADDENDUM.read_text())["target_commitment_sha256_1600x10_uint8"]
            got = hashlib.sha256(np.ascontiguousarray(targets, dtype=np.uint8).tobytes()).hexdigest()
            assert got == commit, "IPIP-5 targets differ from the addendum commitment"
            self.checks["ipip5_target_commitment_matches_addendum"] = True
            truth = targets.astype(float)
            inputs = inputs.copy()
            inputs[:, TARGET] = truth
        self.test = inputs                       # (1600, 50) float with target columns = truth
        self.truth = truth
        rng = np.random.default_rng(1974)        # shared permutations (R7 run_target / predict5.shared_perms)
        self.shared = []
        for cols, groups in self.histories:
            known = self.test[:, cols]
            self.shared.append([shuffle_within_key(known, groups, rng) for _ in range(SHUFFLES)])
        self.cals = {"K5": cv.calibration(train, self.histories, TARGET, 5),
                     "K20": cv.calibration(train, self.histories, TARGET, 20),
                     "LOO": cv.calibration_loo(train, self.histories, TARGET)}


# ---- forecasts of X -----------------------------------------------------------------------------------------

class X:
    def __init__(self, name, family, role, idx, real, perm, perm_key, perm_hist, train=None, train_idx=None, k=None,
                 gate=None, info=None, train_for_ld=None):
        self.name, self.family, self.role = name, family, role
        self.idx = np.asarray(idx)
        self.real, self.perm = real, perm                     # lists over h: (n,10); [h][d] (n,10)
        self.perm_key, self.perm_hist = perm_key, perm_hist   # [h][d] (n,20) permuted histories (for path controls)
        self.train, self.train_idx = train, train_idx         # list over h (m,10) and training people indices
        self.train_for_ld = train_for_ld if train_for_ld is not None else train
        self.k = k
        self.gate = gate or {}
        self.info = info or {}


def load_local(data):
    d = CORPUS_DIR[data.corpus]
    xs, files = {}, {}
    p4 = np.load(d / "pred-P4_item_ridge.npz")
    p4tr = [p4["train"][:, h] for h in range(2)]
    for nm in LOCAL:
        p = d / f"pred-{nm}.npz"
        if not p.exists():
            continue
        z = np.load(p)
        meta = json.loads(str(z["meta"]))
        real = [z["real"][:, h] for h in range(2)]
        perm = [[z["perm"][:, h, q] for q in range(SHUFFLES)] for h in range(2)]
        train = [z["train"][:, h] for h in range(2)]
        info = {"file": rel(p), "sha256": sha256_file(p), "train_kind": meta.get("train_kind"), "hyper": meta.get("hyper")}
        if nm == "P4_item_ridge":
            k = 1.0
        elif nm in CONSTANT:
            k = None
        else:
            k = r7.scale_factor(p4tr, train)
        train_ld = train
        if nm == "T1_personal_lora":
            cfp = d / "train-T1_personal_lora_crossfit5.npz"
            if cfp.exists():
                cf = np.load(cfp)["train"]
                cf = [cf[:, h] for h in range(2)]
                info["k_direct"] = r7.scale_factor(p4tr, train)
                k = r7.scale_factor(p4tr, cf)
                info["k_source"] = "crossfit5 (v3.6 §2)"
                info["crossfit_file"] = rel(cfp)
                info["crossfit_sha256"] = sha256_file(cfp)
                train_ld = cf
            else:
                info["k_source"] = "direct (cross-fit file absent)"
        sd = r7.between_person_sd(train)
        gate = {"valid_share": 1.0, "signal_sd": sd, "var_repeat": 0.0, "deterministic": True,
                "passed": bool(sd > GATE_SIGNAL_SD) or nm in CONSTANT, "note": "детерминированный локальный X"}
        xs[nm] = X(nm, "local" if nm != "T1_personal_lora" else "T1", "", np.arange(N_TEST), real, perm, "shared",
                   data.shared, train=train, train_idx=np.arange(2000), k=k, gate=gate, info=info, train_for_ld=train_ld)
        files[nm] = info
    return xs, p4tr


def load_t5(data, p4tr, names=None):
    """T5 ladder / variants / T2 from work/t5/probs: test key test4 (ipip4) or ipip5."""
    key = "test4" if data.corpus == "ipip4" else "ipip5"
    out = {}
    inp = np.load(T5_INPUTS, allow_pickle=True)
    shown = inp["shown_test4" if data.corpus == "ipip4" else "shown_ipip5"].astype(np.int64)
    perm_ok = all(np.array_equal(shown[:, h, q + 1][:, cols], data.shared[h][q].astype(np.int64))
                  for h, (cols, _) in enumerate(data.histories) for q in range(SHUFFLES))
    real_ok = all(np.array_equal(shown[:, h, 0][:, cols], data.test[:, cols].astype(np.int64))
                  for h, (cols, _) in enumerate(data.histories))
    data.checks[f"t5_inputs_{key}_perms_equal_shared"] = bool(perm_ok)
    data.checks[f"t5_inputs_{key}_real_histories_equal"] = bool(real_ok)
    assert perm_ok and real_ok
    for p in sorted(T5_PROBS.glob("probs-*.npz")):
        nm = p.name[len("probs-"):-len(".npz")]
        if names is not None and nm not in names:
            continue
        z = np.load(p)
        if key not in z.files:
            continue
        rec_p = Path(str(p) + ".json")
        rec = json.loads(rec_p.read_text()) if rec_p.exists() else {}
        pt, ptr = z[key].astype(float), z["train"].astype(float)
        mt, mtr = z["mass_" + key], z["mass_train"]
        n = pt.shape[0]
        fill = lambda a: np.where(np.isfinite(a), a, data.cohort_mean)  # noqa: E731
        e, etr = (pt * DIGITS).sum(-1), (ptr * DIGITS).sum(-1)
        real = [fill(e[:, h, 0]) for h in range(2)]
        perm = [[fill(e[:, h, q]) for q in range(1, 5)] for h in range(2)]
        train = [fill(etr[:, h, 0]) for h in range(2)]
        ntr = len(train[0])
        k = r7.scale_factor([t[:ntr] for t in p4tr], train)
        sd = r7.between_person_sd(train)
        gate = {"train_mean_digit_mass": float(mtr.mean()), "train_valid_share": float((mtr > 0.5).mean()),
                "test_valid_share": float((mt > 0.5).mean()), "signal_sd": sd, "var_repeat": 0.0,
                "nonfinite_test": int((~np.isfinite(e)).sum()), "nonfinite_train": int((~np.isfinite(etr)).sum())}
        gate["passed"] = bool(gate["train_mean_digit_mass"] > GATE_MASS and gate["train_valid_share"] >= GATE_VALID
                              and gate["test_valid_share"] >= GATE_VALID and sd > GATE_SIGNAL_SD)
        fam = "T2" if nm == T2_NAME else "T5"
        info = {"file": rel(p), "sha256": sha256_file(p), "record_probs_sha256_match": rec.get("probs_sha256") == sha256_file(p)
                if rec else None, "format": rec.get("format"), "n_test": n, "n_train": ntr}
        perm_hist = [[q[:n] for q in data.shared[h]] for h in range(2)]
        out[nm] = X(nm, fam, "", np.arange(n), real, perm, "shared", perm_hist, train=train, train_idx=np.arange(ntr),
                    k=k, gate=gate, info=info)
    return out


def r5_gate(train_arr, ntr, with_repeat=True):
    st = train_arr["status"][:ntr]
    present = st > 0
    valid_parts = [(st == 1).sum()]
    total_parts = [present.sum()]
    if "none_status" in train_arr:
        valid_parts.append((train_arr["none_status"][:ntr] == 1).sum()); total_parts.append((train_arr["none_status"][:ntr] > 0).sum())
        valid_parts.append((train_arr["rep_status"][:ntr] == 1).sum()); total_parts.append((train_arr["rep_status"][:ntr] > 0).sum())
    valid = float(sum(valid_parts) / max(sum(total_parts), 1))
    e = train_arr["expect"][:ntr, :, 0]               # (ntr, 2, 10) NaN for invalid
    var_between = np.nanvar(e, axis=0, ddof=1)        # (2, 10)
    var_rep, n_rep = 0.0, 0
    if with_repeat and "rep_expect" in train_arr:
        rep = train_arr["rep_expect"][:ntr]
        both = np.isfinite(rep) & np.isfinite(e)
        dd = np.where(both, (e - rep) ** 2 / 2.0, np.nan)       # variance of two calls (ddof 1)
        n_rep = int(both[:, 0, 0].sum())
        var_rep = np.nanmean(dd, axis=0) if n_rep else np.zeros((2, 10))
    sig = np.sqrt(np.maximum(0.0, var_between - var_rep))
    return {"valid_share_train": valid, "signal_sd": float(np.mean(sig)), "between_sd_raw": float(np.mean(np.sqrt(var_between))),
            "var_repeat_mean": float(np.mean(var_rep)), "repeat_people": n_rep,
            "passed": bool(valid >= GATE_VALID and float(np.mean(sig)) > GATE_SIGNAL_SD),
            "train_people_with_real": int((st[:, :, 0] > 0).all(1).sum())}


def r5_split_arrays(data, variant, model):
    """(arrays, source) for the corpus test split; ipip5 reads the registered r5arr file (sha checked by caller)."""
    if data.corpus == "ipip4":
        path = cache_file(variant, "test", model)
        if not path.exists():
            return None, None
        cache, _ = read_cache(path)
        return cache_arrays(cache, R5_OFFSET["test"], N_TEST, variant), {"cache": rel(path), "sha256": sha256_file(path)}
    path = WORK / "ipip5" / f"r5arr-{variant}-{model}.npz"
    if not path.exists():
        return None, None
    z = np.load(path)
    return {k: z[k] for k in z.files if k != "meta"}, {"array": rel(path), "sha256": sha256_file(path)}


def load_r5(data, p4tr, variant, models, n_rule=None):
    """R5 (base) or R5-icl: test arrays + training arrays; common N per v3.7 / H12 rule."""
    split = "test" if data.corpus == "ipip4" else "ipip5"
    ntr = R5_TRAIN_PEOPLE if variant == "base" else ICL_TRAIN_PEOPLE
    arrs, srcs, oks = {}, {}, {}
    for m in models:
        a, s = r5_split_arrays(data, variant, m)
        if a is None:
            continue
        arrs[m], srcs[m] = a, s
        oks[m] = complete_people(a, variant)
    status = {"models_with_data": list(arrs), "split": split}
    if not arrs:
        return {}, {**status, "N": 0, "reason": "нет данных (кэш/массив отсутствует)"}
    prefixes = {m: prefix_len(o) for m, o in oks.items()}
    status["complete_prefix"] = prefixes
    if n_rule is not None:
        n = n_rule
    elif variant == "base":
        if len(arrs) == len(models) and all(p >= N_TEST for p in prefixes.values()):
            n = N_TEST
        elif len(arrs) == len(models) and all(p >= RULE_800 for p in prefixes.values()):
            n = RULE_800
        else:
            n = 0
    else:
        common = min(prefixes.values()) if len(arrs) == len(models) else 0
        n = common if common >= ICL_MIN else 0
    status["N"] = n
    if n == 0:
        status["reason"] = ("не проверено (срок): нет полного общего блока у всех моделей"
                            + (f"; полные префиксы {prefixes}" if prefixes else ""))
        return {}, status
    out = {}
    for m, a in arrs.items():
        blocks, bsrc = scheduler_blocks(m, variant, split)
        perm_hist, covered = block_perms(data.test, data.histories, blocks, n)
        if not covered.all():
            raise RuntimeError(f"permutation blocks {blocks} do not cover people 0..{n - 1} for {m} {variant}")
        tr_path = cache_file(variant, "train", m)
        frozen = WORK / "ipip5" / f"r5arr-train-{variant}-{m}.npz"
        if data.corpus == "ipip5" and frozen.exists():        # training arrays frozen with the manifest
            z = np.load(frozen)
            tarr = {k: z[k] for k in z.files if k != "meta"}
            tr_path = frozen
        else:
            tcache, _ = read_cache(tr_path)
            tarr = cache_arrays(tcache, R5_OFFSET["train"], ntr, variant)
        gate = r5_gate(tarr, ntr, with_repeat=(variant == "base"))
        if variant == "icl":
            gate["note"] = "R5-icl: повтора нет, Var_повтора = 0"
        e = a["expect"][:n]
        inv = ~np.isfinite(e)
        e = np.where(inv, data.cohort_mean, e)
        have = (tarr["status"][:, :, 0] > 0).all(1)          # training people whose real call exists (both histories)
        tidx = np.flatnonzero(have)
        etr = tarr["expect"][tidx, :, 0]
        inv_tr = ~np.isfinite(etr)                           # invalid answers (status 2) -> P1, counted
        etr = np.where(inv_tr, data.cohort_mean, etr)
        real = [e[:, h, 0] for h in range(2)]
        perm = [[e[:, h, q] for q in range(1, 5)] for h in range(2)]
        train = [etr[:, h] for h in range(2)]
        k = r7.scale_factor([t[tidx] for t in p4tr], train) if len(tidx) > 2 else None
        info = {**srcs[m], "train_cache": rel(tr_path), "train_cache_sha256": sha256_file(tr_path) if tr_path.exists() else None,
                "invalid_test_replaced_by_P1": int(inv.sum()), "invalid_train_replaced_by_P1": int(inv_tr.sum()),
                "perm_blocks": blocks, "perm_blocks_source": bsrc, "n_train_planned": ntr,
                "n_train_with_real": int(len(tidx))}
        if variant == "base":
            en = a["none_expect"][:n]
            info["invalid_none_replaced"] = int((~np.isfinite(en)).sum())
            info["none"] = np.where(np.isfinite(en), en, data.cohort_mean)
        nm = ("R5:" if variant == "base" else "R5-icl:") + m
        out[nm] = X(nm, "R5" if variant == "base" else "R5-icl", "", np.arange(n), real, perm,
                    f"{variant}:{split}:{tuple(blocks)}", perm_hist, train=train, train_idx=tidx, k=k,
                    gate=gate, info=info)
    return out, status


# ---- evaluation samples -------------------------------------------------------------------------------------

def centred(a):
    return a - a.mean(axis=-1, keepdims=True)


def dmat(real, perm):
    return np.mean([centred(r - np.mean(p, axis=0)) for r, p in zip(real, perm)], axis=0)


class Sample:
    """People idx (positions in the test set) + permutation set: pairs, bootstrap weights, P4 / ridge path."""

    def __init__(self, data, idx, perm_hist, key, need_multi=True):
        self.data, self.idx, self.key = data, np.asarray(idx), key
        self.n = n = len(self.idx)
        self.test = data.test[self.idx]
        self.truth = data.truth[self.idx]
        self.Tc = centred(self.truth)
        self.perm_hist = perm_hist                          # [h][d] (n, 20)
        self.u, self.v, self.draws = pairs_and_draws(self.test, data.histories)
        self.wpair = cv.counts(self.draws, len(self.u))
        self.pdraws = np.random.default_rng(42).integers(n, size=(B_PERSON, n))
        self.w = cv.counts(self.pdraws, n)
        self.mp = cv.MultiPair(self.test, data.histories, PAIR_SEEDS) if need_multi else None
        if self.mp is not None:
            assert np.array_equal(self.mp.pairs[0][0], self.u) and np.array_equal(self.mp.pairs[0][1], self.v)
        # ridge path on the cohort (alphas of the S1p path + placebo): real and per-permutation forecasts
        alphas = tuple(sorted(set(PATH_ALPHAS) | {100.0, 1000.0}))
        self.path = {a: ([], []) for a in alphas}
        for h, (cols, _) in enumerate(data.histories):
            m = cv.RidgePath(data.train[:, cols], data.y_tr, alphas)
            for a in alphas:
                self.path[a][0].append(m(self.test[:, cols], a))
                self.path[a][1].append([m(q, a) for q in perm_hist[h]])
        self.p4r = self.path[30.0][0]
        self.p4p = [np.mean(q, axis=0) for q in self.path[30.0][1]]
        ctrl = []
        for a in PATH_ALPHAS:
            ctrl += [np.hstack(self.path[a][0]), np.hstack([np.mean(q, axis=0) for q in self.path[a][1]])]
        self.path_ctrl = ctrl
        self.mse_p1 = np.square(data.cohort_mean - self.truth).mean(axis=1)

    def boot(self, x):
        return self.w @ x / self.n


def summ(x, b):
    lo95, hi95 = q2(b, .95)
    lo90, hi90 = q2(b, .90)
    return {"mean": float(np.mean(x)), "ci95": [float(lo95), float(hi95)], "ci90": [float(lo90), float(hi90)]}


def c_family(s, Ds, ks, need_secondary=True):
    """Pairing contrasts for several X on sample s. Ds: (nX, n, 10) centred d; ks: list of k (None -> constant).
    Returns per X: C (8149, pair bootstrap), C~, C-bar (50 pairings), C~-bar with influence CI (primary) and the
    variance-decomposition SE (secondary); and arrays psi, cs, pair values."""
    nX = len(Ds)
    Tc = s.Tc
    u, v = s.u, s.v
    vals = ((Ds[:, u] - Ds[:, v]) * (Tc[u] - Tc[v])[None]).mean(-1)        # (nX, npairs)
    bpair = s.wpair @ vals.T / len(u)                                          # (B, nX)
    cs, phi = [], np.zeros((nX, s.n))
    se2_pairs = []
    for (uu, vv) in s.mp.pairs:
        vm = ((Ds[:, uu] - Ds[:, vv]) * (Tc[uu] - Tc[vv])[None]).mean(-1)
        cs.append(vm.mean(1))
        np.add.at(phi, (slice(None), uu), vm)
        np.add.at(phi, (slice(None), vv), vm)
        if need_secondary:
            se2_pairs.append((s.wpair @ vm.T / len(uu)).var(axis=0, ddof=0))
    cs = np.array(cs).T                                                       # (nX, 50)
    phi /= len(s.mp.pairs)
    cbar = cs.mean(1)
    psi = 2 * phi - cbar[:, None]
    binf = s.w @ psi.T / s.n                                                  # (B, nX)
    out = []
    for i in range(nX):
        k = ks[i]
        kk = 0.0 if k is None else k
        c1 = summ(vals[i], bpair[:, i])
        sec = None
        if need_secondary:
            rad = float(np.mean([se[i] for se in se2_pairs]) - (1 - 1 / cs.shape[1]) * cs[i].var(ddof=1))
            se = float(np.sqrt(max(rad, 0.0)))
            sec = {"se_decomposition_avg50": kk * se, "radicand_positive": rad > 0,
                   "ci95": [kk * (cbar[i] - 1.96 * se), kk * (cbar[i] + 1.96 * se)]}
        cb = summ(psi[i], binf[:, i])
        res = {"C": c1, "C_tilde": ({"mean": kk * c1["mean"], "ci95": [kk * x for x in c1["ci95"]],
                                      "ci90": [kk * x for x in c1["ci90"]]} if k is not None else
                                     {"mean": 0.0, "ci95": [0.0, 0.0], "ci90": [0.0, 0.0], "note": "константа; k не определён"}),
               "C_bar": {"mean": float(cbar[i]), "sd_over_50": float(cs[i].std(ddof=1)), "ci95_influence": cb["ci95"],
                         "ci90_influence": cb["ci90"], "C_single_8149_from_multipair": float(cs[i, 0])},
               "C_tilde_bar": ({"mean": kk * float(cbar[i]), "ci95": [kk * x for x in cb["ci95"]],
                                "ci90": [kk * x for x in cb["ci90"]], "ci_source": "influence (primary, v3.4 §3.2)",
                                "secondary_decomposition": sec} if k is not None else
                               {"mean": 0.0, "ci95": [0.0, 0.0], "ci90": [0.0, 0.0], "note": "константа; k не определён"}),
               "k": k}
        out.append(res)
    return out, {"vals": vals, "psi": psi, "cs": cs, "binf": binf, "bpair": bpair}


def ld_rows(s, x, real):
    """L/D (plan v3 par. 3). Literal: X-mc = X - m_j(X on its training people) + P1_j (P1 over 2 000)."""
    if x.train_for_ld is None:
        return None
    out = {}
    variants = {"literal": [t for t in x.train_for_ld]}
    if x.train_idx is not None and len(x.train_idx) < 2000:
        ybar = s.data.y_tr[x.train_idx].mean(0)
        variants["same_people"] = [t - ybar + s.data.cohort_mean for t in x.train_for_ld]
    for lab, trp in variants.items():
        dec = r7.mse_decomposition(real, trp, s.data.cohort_mean, s.truth)
        out[lab] = {"L_level": summ(dec["L"], s.boot(dec["L"])), "D_deviations": summ(dec["D"], s.boot(dec["D"])),
                    "mse_mc": float(dec["mse_mc"].mean()),
                    "check_L_plus_D": float(np.max(np.abs(dec["L"] + dec["D"] - (dec["mse_x"] - dec["mse_p1"]))))}
    return out


def restrict(xx, idx_sub):
    """Forecast lists of X restricted to positions idx_sub (positions within X's own people)."""
    real = [r[idx_sub] for r in xx.real]
    perm = [[q[idx_sub] for q in p] for p in xx.perm]
    ph = [[q[idx_sub] for q in p] for p in xx.perm_hist]
    return real, perm, ph


# ---- stacking / calibration derived from training -----------------------------------------------------------

def stack_fit(y, base, x):
    """beta per item: OLS without intercept of (y - base) on (x - base)."""
    dx = x - base
    den = (dx * dx).sum(0)
    return np.where(den > 1e-12, ((y - base) * dx).sum(0) / np.where(den > 1e-12, den, 1.0), 0.0)


def derived_forecasts(data, x, ref_train_cf, ref_test_real):
    """X-stack (vs ref), X-cal, X-mc on X's people; training cross-fit stack forecasts for k."""
    tidx = x.train_idx
    y = data.y_tr[tidx]
    folds = list(KFold(5, shuffle=True, random_state=0).split(tidx))
    out = {"stack": [], "stack_train_oof": [], "beta": [], "cal": [], "cal_coef": [], "mc": [], "mc_same": []}
    for h in range(2):
        xt, bt = x.train[h], ref_train_cf[h][tidx]
        beta = stack_fit(y, bt, xt)
        out["beta"].append(beta)
        out["stack"].append(ref_test_real[h] + beta * (x.real[h] - ref_test_real[h]))
        oof = np.zeros_like(xt)
        for tr, va in folds:
            b_ = stack_fit(y[tr], bt[tr], xt[tr])
            oof[va] = bt[va] + b_ * (xt[va] - bt[va])
        out["stack_train_oof"].append(oof)
        coef = np.array([cv.ols(y[:, j], xt[:, j]) for j in range(10)])           # a_j, b_j
        out["cal_coef"].append(coef)
        out["cal"].append(coef[:, 0] + coef[:, 1] * x.real[h])
        out["mc"].append(x.real[h] - xt.mean(0) + data.cohort_mean)
        out["mc_same"].append(x.real[h] - xt.mean(0) + y.mean(0))
    return out


# ---- v3.19 par. 1: S-stack (beta fitted on the opened IPIP-4 test people) -----------------------------------

SSTACK_R5_PEOPLE = 200
SSTACK_SYNTH_SEED = 1919


def s_stack_ipip4_forecasts(data, x):
    """X's real forecasts on the opened IPIP-4 test people used to fit the S-stack beta (v3.19 par. 1).
    Returns (people_idx, [x_h0, x_h1], source) or (None, None, reason)."""
    nm = x.name
    if x.family in ("T5", "T2"):
        p = T5_PROBS / f"probs-{nm}.npz"
        if not p.exists():
            return None, None, f"нет файла {rel(p)}"
        with np.load(p) as z:
            if "test4" not in z.files:
                return None, None, "в файле нет массива test4"
            e = (z["test4"].astype(float) * DIGITS).sum(-1)
        n = e.shape[0]
        real = [np.where(np.isfinite(e[:, h, 0]), e[:, h, 0], data.cohort_mean) for h in range(2)]
        return np.arange(n), real, {"probs": rel(p), "sha256": sha256_file(p), "people": f"0–{n - 1} (все его тестовые IPIP-4)"}
    if x.family in ("R5", "R5-icl", "R5-secondary"):
        variant = "icl" if x.family == "R5-icl" else "base"
        model = nm.split(":", 1)[1]
        path = cache_file(variant, "test", model)
        if not path.exists():
            return None, None, (f"нет ответов {x.family} на тесте IPIP-4 ({rel(path)}) — S-stack не проверено")
        cache, _ = read_cache(path)
        arr = cache_arrays(cache, R5_OFFSET["test"], N_TEST, variant)
        ok = complete_people(arr, variant)
        if prefix_len(ok) < SSTACK_R5_PEOPLE:
            return None, None, f"блок 0–{SSTACK_R5_PEOPLE - 1} на тесте IPIP-4 не полон (полный префикс {prefix_len(ok)})"
        e = arr["expect"][:SSTACK_R5_PEOPLE]
        e = np.where(np.isfinite(e), e, data.cohort_mean)
        return (np.arange(SSTACK_R5_PEOPLE), [e[:, h, 0] for h in range(2)],
                {"cache": rel(path), "sha256": sha256_file(path), "people": f"0–{SSTACK_R5_PEOPLE - 1}",
                 "invalid_replaced_by_P1": int((~np.isfinite(arr["expect"][:SSTACK_R5_PEOPLE, :, 0])).sum())})
    return None, None, f"семья {x.family}: S-stack не предусмотрен"


def s_stack_beta(data, x, p4_ipip4_real):
    """beta_j per history (OLS without intercept of (y - P4) on (X - P4)) on the opened IPIP-4 test people."""
    idx, real, src = s_stack_ipip4_forecasts(data, x)
    if idx is None:
        return {"status": "не проверено", "reason": src}
    y = data.test4_truth[idx]
    beta = [stack_fit(y, p4_ipip4_real[h][idx], real[h]) for h in range(2)]
    return {"status": "есть", "beta": beta, "n_fit": int(len(idx)), "source": src,
            "beta_mean": float(np.mean(beta)), "beta_per_history_item": [b.tolist() for b in beta]}


def s_stack_selfcheck():
    """Synthetic: y = base + beta_true (x - base) + noise -> stack_fit recovers beta_true (v3.19 code check)."""
    rng = np.random.default_rng(SSTACK_SYNTH_SEED)
    n = 5000
    base = rng.normal(3.0, 0.6, (n, 10))
    x = base + rng.normal(0.0, 1.0, (n, 10))
    beta_true = np.linspace(-0.2, 0.9, 10)
    y = base + beta_true * (x - base) + rng.normal(0.0, 0.5, (n, 10))
    b = stack_fit(y, base, x)
    return float(np.abs(b - beta_true).max())


# ---- v3.19 par. 2: N* sensitivity of the envelope ----------------------------------------------------------

SENS_GRID = tuple(n for n in CURVE_GRID if n >= 21)
P4CV_GRID = (1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0)        # as adapter_identity_predict5 P4CV_GRID


def curve_sensitivity(data, checks=None):
    """Per N >= 21 of the v3.6 curve (stored subsample idx, rng 6060): person-MSE (S, 1600) of P2 (domain ridge),
    P3 (factor model), P4-CV (alpha by 5-fold CV inside the subsample) fitted on the subsample, real histories.
    Cached on `data`. `checks` (list) receives the reproduction checks."""
    if getattr(data, "_curve_sens", None) is not None:
        return data._curve_sens
    import adapter_identity_vm1 as vm1
    from adapter_identity_audit import predict
    from sklearn.decomposition import FactorAnalysis
    t0 = time.time()
    d = CORPUS_DIR[data.corpus]
    hist = r7.histories_for("CSN")
    y_all = data.y_tr
    out = {"N": {}, "alpha_counts": {}}
    for n in SENS_GRID:
        p = d / f"curve-N{n:04d}.npz"
        if not p.exists():
            continue
        with np.load(p) as z:
            idxs = z["idx"].astype(np.int64)
            p4_stored = z["P4"] if "P4" in z.files else None
        M = {k: np.zeros((len(idxs), N_TEST)) for k in ("M2", "M3", "M4cv")}
        alphas = []
        for si, ix in enumerate(idxs):
            fit = data.train[ix]
            yf = y_all[ix]
            fa = FactorAnalysis(n_components=5, random_state=0).fit(fit.astype(float))
            cov = fa.components_.T @ fa.components_ + np.diag(fa.noise_variance_)
            acc = {k: np.zeros(N_TEST) for k in M}
            for h, (cols, groups, _) in enumerate(hist):
                xt = data.test[:, cols]
                p2 = predict(r7.domain_scores(fit[:, cols], cols), r7.domain_scores(xt, cols), yf)
                fa_b = cov[np.ix_(TARGET, cols)] @ np.linalg.pinv(cov[np.ix_(cols, cols)])
                p3 = fa.mean_[TARGET] + (xt - fa.mean_[cols]) @ fa_b.T
                err, _ = vm1.cv_curve(fit[:, cols], yf, groups, "P4_alpha", P4CV_GRID)
                a = min(P4CV_GRID, key=lambda a_: err[a_])
                alphas.append(a)
                p4cv = vm1.fit_predict("P4_alpha", a, groups, fit[:, cols], yf, [xt])[0][0]
                for k, pr in (("M2", p2), ("M3", p3), ("M4cv", p4cv)):
                    acc[k] += np.square(pr - data.truth).mean(1) / 2
                if checks is not None and n == SENS_GRID[0] and si < 2 and p4_stored is not None:
                    p4 = predict(fit[:, cols], xt, yf)
                    checks.append({"check": f"N* чувствительность: P4 пересчитан = curve-N{n:04d} (подвыборка {si}, история {h})",
                                   "expected": "< 1e-10", "got": f"{np.abs(p4 - p4_stored[si][:, h]).max():.1e}",
                                   "ok": bool(np.abs(p4 - p4_stored[si][:, h]).max() < 1e-10)})
                if checks is not None and n == 2000:
                    for nm, pr in (("P2_domain_ridge", p2), ("P3_factor_model", p3), ("P4cv_ridge", p4cv)):
                        with np.load(d / f"pred-{nm}.npz") as zz:
                            dd = float(np.abs(zz["real"][:, h] - pr).max())
                        checks.append({"check": f"N* чувствительность: {nm} при N = 2 000 = pred-{nm} (история {h})",
                                       "expected": "< 1e-8", "got": f"{dd:.1e}", "ok": dd < 1e-8})
            for k in M:
                M[k][si] = acc[k]
        out["N"][n] = M
        out["alpha_counts"][n] = {f"{a:g}": int(np.sum(np.array(alphas) == a)) for a in P4CV_GRID}
        log("curve sensitivity N", n, f"{time.time() - t0:.0f}s")
    out["seconds"] = round(time.time() - t0, 1)
    data._curve_sens = out
    return out


def envelope_medians(curve, idx, sens=None):
    """Median (over subsamples) of the per-subsample envelope on people idx; main = min(P1, P4); sens adds P2, P3, P4-CV."""
    med = {}
    for n in CURVE_GRID:
        z = curve["N"].get(n)
        if z is None:
            continue
        e = z["M1"][:, idx].mean(1)
        if z["M4"] is not None:
            e = np.minimum(e, z["M4"][:, idx].mean(1))
        if sens is not None and n in sens["N"]:
            for k in ("M2", "M3", "M4cv"):
                e = np.minimum(e, sens["N"][n][k][:, idx].mean(1))
        med[n] = float(np.median(e))
    return med


def n_star_interp(med, mse_x):
    """Log-linear interpolation of N* between grid nodes at the first crossing of the median envelope (descriptive)."""
    ns = sorted(med)
    if not ns:
        return None, "нет кривой"
    if med[ns[0]] <= mse_x:
        return float(ns[0]), f"≤ {ns[0]} (огибающая уже при N = {ns[0]} не хуже X)"
    for n0, n1 in zip(ns, ns[1:]):
        if med[n1] <= mse_x:
            t = (med[n0] - mse_x) / (med[n0] - med[n1])
            v = float(np.exp(np.log(n0) + t * (np.log(n1) - np.log(n0))))
            return v, f"{v:.0f} (между {n0} и {n1})"
    return None, f"> {ns[-1]}"


def n_star_from_med(med, mse_x):
    hit = [n for n in CURVE_GRID if n in med and med[n] <= mse_x]
    return hit[0] if hit else "> 2000"


# ---- hypothesis helpers ------------------------------------------------------------------------------------

def outcome_threshold(est, thr, confirm_side, p_holm):
    """confirm_side 'gt': confirmed lower > thr; refuted upper < thr and Holm p < 0.05. 'lt': mirrored."""
    lo, hi = est["ci95"]
    if confirm_side == "gt":
        if lo > thr:
            return "подтверждена"
        if hi < thr and p_holm < 0.05:
            return "опровергнута"
    else:
        if hi < thr:
            return "подтверждена"
        if lo > thr and p_holm < 0.05:
            return "опровергнута"
    return "недостаточная точность"


def aggregate(rows, not_tested=None):
    oc = [r["outcome"] for r in rows.values()]
    if not oc:
        return "не проверена" + (f" ({not_tested})" if not_tested else "")
    if any(o == "опровергнута" for o in oc):
        return "опровергнута"
    if all(o == "подтверждена" for o in oc):
        return "подтверждена"
    return "недостаточная точность"


def threshold_hypothesis(rows_in, thr, confirm_side):
    """rows_in: {X: {"est": summ, "boot": array}} -> rows with p, Holm, outcome."""
    null_side = "ge" if confirm_side == "gt" else "le"   # refutation alternative is the opposite side of the threshold
    ps = {x: p_side(r["boot"], thr, null_side) for x, r in rows_in.items()}
    ph = cv.holm(ps) if ps else {}
    out = {}
    for x, r in rows_in.items():
        out[x] = {**r["est"], "p_one_sided_refute": ps[x], "p_holm": ph[x], **r.get("extra", {}),
                  "outcome": outcome_threshold(r["est"], thr, confirm_side, ph[x])}
    return out


# ---- the analysis -------------------------------------------------------------------------------------------

class Analysis:
    def __init__(self, data, xs, b_train, keep=None, sd_train=None, light=False):
        self.data, self.xs, self.b_train, self.keep, self.light = data, xs, b_train, keep, light
        self.sd_train_given = sd_train
        self.sens_checks = []
        self.samples = {}
        self.res = {}
        self.arr = {}
        self.sd_train = {}

    def sample_for(self, x):
        idx = x.idx if self.keep is None else x.idx[self.keep[x.idx]]
        pos = np.searchsorted(x.idx, idx)
        key = (x.perm_key, len(idx), int(idx[-1]) if len(idx) else -1, hashlib.sha1(idx.tobytes()).hexdigest()[:8])
        if key not in self.samples:
            _, _, ph = restrict(x, pos)
            self.samples[key] = Sample(self.data, idx, ph, key)
        return key, pos

    def p4_on(self, s):
        """P4 with its own (shared) permutations on the sample's people (reference for H2a / bounds)."""
        p4 = self.xs["P4_item_ridge"]
        pos = s.idx
        real = [r[pos] for r in p4.real]
        perm = [[q[pos] for q in p] for p in p4.perm]
        return real, perm

    def evaluate_all(self, names):
        """Per-X statistics on their samples. Groups X by sample for the vectorised C family."""
        groups = {}
        for nm in names:
            key, pos = self.sample_for(self.xs[nm])
            groups.setdefault(key, []).append((nm, pos))
        for key, items in groups.items():
            s = self.samples[key]
            p4r, p4perm = self.p4_on(s)
            ds, ks, labels = [], [], []
            for nm, pos in items:
                real, perm, _ = restrict(self.xs[nm], pos)
                ds.append(dmat(real, perm)); ks.append(self.xs[nm].k); labels.append(nm)
            ds.append(dmat(p4r, p4perm)); ks.append(1.0); labels.append("_P4_ref")
            cres, carr = c_family(s, np.array(ds), ks, need_secondary=not self.light)
            s.p4_ref = {"res": cres[-1], "psi": carr["psi"][-1], "cs": carr["cs"][-1]}
            mse_p4 = r7.person_mse(p4r, s.truth)
            s.mse_p4 = mse_p4
            p4cv = self.xs["P4cv_ridge"]
            s.mse_p4cv = r7.person_mse([r[s.idx] for r in p4cv.real], s.truth)
            for i, (nm, pos) in enumerate(items):
                x = self.xs[nm]
                real, perm, _ = restrict(x, pos)
                mse = r7.person_mse(real, s.truth)
                r = {"family": x.family, "n_people": s.n, "sample": list(map(str, key)), "k": x.k,
                     "mse": float(mse.mean()),
                     "delta_P4": summ(mse - mse_p4, s.boot(mse - mse_p4)),
                     "delta_P4CV": summ(mse - s.mse_p4cv, s.boot(mse - s.mse_p4cv)),
                     "delta_P1": summ(mse - s.mse_p1, s.boot(mse - s.mse_p1)),
                     **cres[i], "gate": x.gate, "info": {k: v for k, v in x.info.items() if k != "none"}}
                if not self.light:
                    r["L_D"] = ld_rows(s, x, real)
                    r["variant_accuracy"] = r7.variant_accuracy(real, s.truth)
                    r["r2_decentered"] = r7.decentered_r2(real, s.truth)
                    r["profile_r"] = r7.profile_r(real, s.truth, TARGET, s.pdraws)
                    D_real = np.mean([centred(rr) for rr in real], axis=0)
                    r["S_centered_real"] = float(((D_real[s.u] - D_real[s.v]) * (s.Tc[s.u] - s.Tc[s.v])).mean())
                self.res[nm] = r
                self.arr[nm] = {"mse": mse, "psi": carr["psi"][i], "cs": carr["cs"][i], "vals": carr["vals"][i],
                                "binf": carr["binf"][:, i], "sample": key, "pos": pos}
            log("evaluated", len(items), "X on sample", key[:2], "n", s.n)

    # -- S1 family with total-variance CIs
    def s1_all(self, names):
        groups = {}
        for nm in names:
            if nm in CONSTANT or nm == "P4_item_ridge" and False:
                continue
            key, pos = self.sample_for(self.xs[nm])
            groups.setdefault(key, []).append((nm, pos))
        for key, items in groups.items():
            s = self.samples[key]
            y = s.truth
            dfix = {}
            for nm, pos in items:
                real, perm, _ = restrict(self.xs[nm], pos)
                d = [r_ - np.mean(p, axis=0) for r_, p in zip(real, perm)]
                is_p4 = nm == "P4_item_ridge"
                fam = cv.s1_family(y, s.p4r, s.p4p, d, self.data.cals, s.w, is_p4=is_p4, path_ctrl=s.path_ctrl)
                keep = {k: fam.get(k) for k in ("S1", "S1c_LOO", "S1p", "S1pp")}
                self.res[nm]["S1_family"] = keep
                dfix[nm] = None if is_p4 else d
            if self.sd_train_given is not None:
                sd = {nm: self.sd_train_given.get(nm, {}) for nm in dfix}
                src = "reused from the main analysis (S-dup shortcut, A8)"
            elif self.b_train > 0:
                t0 = time.time()
                sub = Path("/dev/null")  # noqa: F841
                test_full = s.test.copy()
                sd = cv.training_bootstrap(self.data.train, test_full, self.data.histories, s.perm_hist, dfix, self.b_train)
                src = f"calibration_v34.training_bootstrap B = {self.b_train}, rng 4343 ({time.time() - t0:.0f}s)"
                log("training bootstrap", key[:2], f"{time.time() - t0:.0f}s")
            else:
                sd, src = {nm: {} for nm in dfix}, "none (b_train = 0)"
            for nm in dfix:
                self.sd_train[nm] = sd.get(nm, {})
                fam = self.res[nm]["S1_family"]
                for v in ("S1", "S1c_LOO", "S1p", "S1pp"):
                    fam[v + "_tb"] = cv.combine(fam.get(v), sd.get(nm, {}).get(v))
                fam["sd_training_source"] = src
                if fam.get("S1pp") is not None:
                    yy = np.hstack([y for _ in s.p4r])
                    dd = np.hstack([self.xs[nm].real[h][items[[i for i, (a, _) in enumerate(items) if a == nm][0]][1]]
                                    - np.mean(self.xs[nm].perm[h], axis=0)[items[[i for i, (a, _) in enumerate(items) if a == nm][0]][1]]
                                    for h in range(2)])
                    fam["S1pp_bound"] = cv.partial_points(yy, list(s.path_ctrl), {"x": dd})[1].get("x")

    # -- negative control (a), (a'), (b) and registered v3
    def negative_control(self, names):
        groups = {}
        for nm in names:
            if nm in CONSTANT or self.xs[nm].k is None:
                continue
            key, pos = self.sample_for(self.xs[nm])
            groups.setdefault(key, []).append((nm, pos))
        out = {}
        for key, items in groups.items():
            s = self.samples[key]
            Ds, ks, kept = [], [], []
            for nm, pos in items:
                real, perm, _ = restrict(self.xs[nm], pos)
                D = dmat(real, perm)
                if np.abs(D).max() < 1e-12:      # within-key invariant X (PS, P2): C = 0 by construction (r7 A4)
                    out[nm] = {"n_people": s.n, "note": "d ≡ 0: C = 0 по построению (инвариантен к перестановке "
                                                        "внутри ключа); критерий не применим", "defect": False}
                    continue
                Ds.append(D * self.xs[nm].k); ks.append(self.xs[nm].k); kept.append((nm, pos))
            items = kept
            if not items:
                continue
            Ds = np.array(Ds)
            bound = 0.25 * s.p4_ref["res"]["C_bar"]["mean"]
            c_p4_single = s.p4_ref["res"]["C"]["mean"]
            cov_a = np.zeros(len(items), int); cov_ap = np.zeros(len(items), int)
            means = []
            for seed in NC_SEEDS:
                perm = np.random.default_rng(seed).permutation(s.n)
                Tc = s.Tc[perm]
                vals = ((Ds[:, s.u] - Ds[:, s.v]) * (Tc[s.u] - Tc[s.v])[None]).mean(-1)
                b = s.wpair @ vals.T / len(s.u)
                lo, hi = q2(b, .90)
                cov_a += (lo < 0) & (0 < hi)
                phi = np.zeros((len(items), s.n)); cs = []
                for (uu, vv) in s.mp.pairs:
                    vm = ((Ds[:, uu] - Ds[:, vv]) * (Tc[uu] - Tc[vv])[None]).mean(-1)
                    cs.append(vm.mean(1))
                    np.add.at(phi, (slice(None), uu), vm); np.add.at(phi, (slice(None), vv), vm)
                phi /= len(s.mp.pairs)
                cbar = np.mean(cs, axis=0)
                psi = 2 * phi - cbar[:, None]
                bi = s.w @ psi.T / s.n
                lo2, hi2 = q2(bi, .90)
                cov_ap += (lo2 < 0) & (0 < hi2)
                means.append(vals.mean(1))
            means = np.array(means)                                        # (100, nX) C~ single split
            # registered v3: seed 4040, single permutation, 90 % CI inside +-0.25 C(P4, 8149)
            perm0 = np.random.default_rng(NC_V3_SEED).permutation(s.n)
            Tc0 = s.Tc[perm0]
            vals0 = ((Ds[:, s.u] - Ds[:, s.v]) * (Tc0[s.u] - Tc0[s.v])[None]).mean(-1)
            b0 = s.wpair @ vals0.T / len(s.u)
            lo0, hi0 = q2(b0, .90)
            for i, (nm, _) in enumerate(items):
                mu, sd = float(means[:, i].mean()), float(means[:, i].std(ddof=1))
                ci = [mu - 1.645 * sd / 10.0, mu + 1.645 * sd / 10.0]
                out[nm] = {"n_people": s.n, "k": ks[i], "bound_0.25_Cbar_P4": bound,
                           "a_coverage_single_ci90": int(cov_a[i]), "a_pass": bool(cov_a[i] >= 78),
                           "a_prime_coverage_Cbar_influence_ci90": int(cov_ap[i]), "a_prime_pass": bool(cov_ap[i] >= 78),
                           "b_mean_C_tilde": mu, "b_sd": sd, "b_ci90_of_mean": ci,
                           "b_pass": bool(-bound < ci[0] and ci[1] < bound),
                           "v3_registered_seed4040": {"C_tilde": float(vals0[i].mean()), "ci90": [float(lo0[i]), float(hi0[i])],
                                                      "bound": 0.25 * c_p4_single,
                                                      "pass": bool(-0.25 * c_p4_single < lo0[i] and hi0[i] < 0.25 * c_p4_single)}}
                out[nm]["defect"] = not (out[nm]["a_pass"] and out[nm]["a_prime_pass"] and out[nm]["b_pass"])
            log("negative control", key[:2], len(items), "X")
        return out

    # -- training-target permutation leak control (local X)
    def leak_control(self):
        d = CORPUS_DIR[self.data.corpus]
        out = {}
        s = None
        for nm in TRAINPERM_OBLIGATORY + TRAINPERM_DESCRIPTIVE:
            p = d / f"trainperm-{nm}.npz"
            if not p.exists() or nm not in self.xs:
                out[nm] = {"status": "нет файла"}
                continue
            x = self.xs[nm]
            key, pos = self.sample_for(x)
            s = self.samples[key]
            z = np.load(p)
            pred = z["pred"]                                            # (100, 1600, 2, 5, 10) float32
            cs, dm = [], []
            for si in range(pred.shape[0]):
                a = pred[si][x.idx[pos]].astype(float)
                real = [a[:, h, 0] for h in range(2)]
                perm = [[a[:, h, q] for q in range(1, 5)] for h in range(2)]
                D = dmat(real, perm)
                cs.append(x.k * float(((D[s.u] - D[s.v]) * (s.Tc[s.u] - s.Tc[s.v])).mean()))
                dm.append(float(r7.person_mse(real, s.truth).mean() - s.mse_p1.mean()))
            cs, dm = np.array(cs), np.array(dm)
            se = cs.std(ddof=1) / np.sqrt(len(cs))
            ci99 = [float(cs.mean() - 2.576 * se), float(cs.mean() + 2.576 * se)]
            out[nm] = {"obligatory": nm in TRAINPERM_OBLIGATORY, "file": rel(p), "sha256": sha256_file(p), "k": x.k,
                       "seeds": [int(z["seeds"][0]), int(z["seeds"][-1])], "mean_C_tilde": float(cs.mean()),
                       "sd_C_tilde": float(cs.std(ddof=1)), "ci99_of_mean": ci99,
                       "pass": bool(ci99[0] <= 0 <= ci99[1]),
                       "mean_mse_minus_P1": float(dm.mean()), "share_mse_below_P1": float((dm < 0).mean())}
        log("leak control done")
        return out


def n_star(curve, mse_x, idx):
    """H4 (v3 / v3.6 par. 1): envelope per subsample on people idx; N* by median, p10, p90 of the envelope."""
    env = {}
    for n, z in curve["N"].items():
        m1 = z["M1"][:, idx].mean(1)
        e = np.minimum(m1, z["M4"][:, idx].mean(1)) if z["M4"] is not None else m1
        env[n] = {"median": float(np.median(e)), "mean": float(e.mean()), "p10": float(np.quantile(e, .10)),
                  "p90": float(np.quantile(e, .90)), "subsamples": int(len(e))}
    res = {}
    for stat in ("median", "p10", "p90"):
        hit = [n for n in CURVE_GRID if n in env and env[n][stat] <= mse_x]
        res[stat] = hit[0] if hit else "> 2000"
    return res, env


def n_star_boot(curve, s, idx_pos, mse_person, B=1000):
    """H14 (v3.10 Q1): bootstrap of N* over people (first B person draws of the sample, seed 42); envelope recomputed
    on every draw. Returns the N* draws (np.inf = '> 2000')."""
    w = s.w[:B]
    mx = w @ mse_person / s.n
    stars = np.full(B, np.inf)
    for n in sorted(curve["N"], reverse=True):
        z = curve["N"][n]
        p1 = w @ z["M1"][:, idx_pos].T / s.n
        e = np.minimum(p1, w @ z["M4"][:, idx_pos].T / s.n) if z["M4"] is not None else p1
        hit = np.median(e, axis=1) <= mx
        stars = np.where(hit, n, stars)
    return stars


def load_curve(data):
    """Cohort curve files (v3.6): per N person-MSE matrices of P1 and P4 (S, 1600) on the corpus truth."""
    d = CORPUS_DIR[data.corpus]
    out = {"N": {}, "files": {}}
    grid = sorted(set(CURVE_GRID) | {400})
    for n in grid:
        p = d / f"curve-N{n:04d}.npz"
        if not p.exists():
            continue
        z = np.load(p)
        m1 = np.square(z["P1"][:, None, :] - data.truth[None]).mean(-1)                     # (S, 1600)
        m4 = (np.square(z["P4"] - data.truth[None, :, None, :]).mean(axis=(2, 3)) if "P4" in z.files else None)
        out["N"][n] = {"M1": m1, "M4": m4, "S": int(z["P1"].shape[0])}
        out["files"][n] = {"path": rel(p), "sha256": sha256_file(p)}
    return out


# ---- H16 (v3.10 Q3): hybrid X-cal_N ------------------------------------------------------------------------

H16_GRID = (2, 5, 10, 20, 50, 100, 200)               # v3.14 par. 3 (N = 400 dropped: no v3.6 curve point)
H16_SHRINK = 20.0                                      # v3.14 par. 1: b = 1 + (b_OLS - 1) N / (N + 20)
H16_CANDIDATES = ("R5", "R5-icl", "T1")                # v3.14 par. 2: external training forecasts only
H16_SEED, H16_SUBSAMPLES, H16_BOOT_SEED, H16_B = 6061, 200, 6062, 1000


def h16_subsamples(pool):
    """default_rng(6061) created once per pool size; for N in grid order (N <= pool), 200 draws without replacement."""
    rng = np.random.default_rng(H16_SEED)
    return {n: [rng.choice(pool, n, replace=False) for _ in range(H16_SUBSAMPLES)] for n in H16_GRID if n <= pool}


def xcal_fit(xs_, ys_, n):
    """Per item (v3.14 par. 1): slope shrunk towards 1, b = 1 + (b_OLS - 1) N / (N + 20); intercept by OLS given the
    shrunk slope (a = ybar - b xbar); N <= 2: shift only (b = 1); degenerate variance of X: b_OLS := 1 (shift only)."""
    xm, ym = xs_.mean(0), ys_.mean(0)
    if n <= 2:
        return ym - xm, np.ones_like(xm)
    vx = ((xs_ - xm) ** 2).sum(0)
    b_ols = np.where(vx > 1e-12, ((xs_ - xm) * (ys_ - ym)).sum(0) / np.where(vx > 1e-12, vx, 1.0), 1.0)
    b = 1.0 + (b_ols - 1.0) * n / (n + H16_SHRINK)
    return ym - b * xm, b


def h16_for_x(data, x, pos, s, curve, subs, pool):
    """X-cal_N on X's people: per-person MSE matrices (S, n) per N; training MSE of X-cal_N outside the subsample."""
    y = data.y_tr[x.train_idx[:pool]]                  # pool = first `pool` training people of X (0..399 when complete)
    xtr = [t[:pool] for t in x.train_for_ld]          # T1: cross-fit training forecasts (v3.6 par. 2)
    real = [r[pos] for r in x.real]
    out = {}
    for n, draws in subs.items():
        M = np.zeros((len(draws), s.n))
        tr_mse = []
        for si, idx in enumerate(draws):
            rest = np.setdiff1d(np.arange(pool), idx)
            acc = np.zeros(s.n)
            tm = []
            for h in range(2):
                a_, b_ = xcal_fit(xtr[h][idx], y[idx], n)
                acc += np.square(a_ + b_ * real[h] - s.truth).mean(1)
                tm.append(np.square(a_ + b_ * xtr[h][rest] - y[rest]).mean())
            M[si] = acc / 2
            tr_mse.append(np.mean(tm))
        out[n] = {"M": M, "train_mse_out_of_subsample": float(np.mean(tr_mse))}
    return out


def h16_delta(s, M, curve_n, idx_pos, rng):
    """v3.14 par. 4: primary Delta_N = median_s MSE(X-cal_N) - median_s' MSE(envelope_N) over the 200 subsamples; the mean
    difference is reported beside it. CI: bootstrap of people (first 1 000 draws, seed 42) x subsamples of both sets
    (resampled with replacement, rng 6062); the envelope min(P1, P4) is recomputed on every draw."""
    w = s.w[:H16_B]
    m1 = curve_n["M1"][:, idx_pos]
    env = np.minimum(m1.mean(1), curve_n["M4"][:, idx_pos].mean(1)) if curve_n["M4"] is not None else m1.mean(1)
    mx = M.mean(1)
    px = w @ M.T / s.n                                                       # (B, S) person-bootstrap MSE per subsample
    p1 = w @ m1.T / s.n
    pe = np.minimum(p1, w @ curve_n["M4"][:, idx_pos].T / s.n) if curve_n["M4"] is not None else p1
    ix = rng.integers(M.shape[0], size=(H16_B, M.shape[0]))
    ie = rng.integers(pe.shape[1], size=(H16_B, pe.shape[1]))
    rx, re_ = np.take_along_axis(px, ix, 1), np.take_along_axis(pe, ie, 1)
    b_med = np.median(rx, 1) - np.median(re_, 1)
    b_mean = rx.mean(1) - re_.mean(1)
    q = lambda b: [float(v) for v in np.quantile(b, [.025, .975])]  # noqa: E731
    return {"delta": float(np.median(mx) - np.median(env)), "ci95": q(b_med), "statistic": "median over subsamples (v3.14)",
            "delta_mean": float(mx.mean() - env.mean()), "ci95_mean": q(b_mean),
            "median_mse_xcal": float(np.median(mx)), "median_mse_envelope": float(np.median(env)),
            "mean_mse_xcal": float(mx.mean()), "mean_mse_envelope": float(env.mean())}


def h4_outcome(nstar):
    if nstar == "> 2000":
        return "опровергнута", "> 2 000 (цензурировано сверху: X лучше огибающей полной когорты)"
    if nstar <= 10:
        lab = f"≤ 10, цензурировано снизу (точно {nstar})"
    else:
        lab = str(nstar)
    if nstar <= 50:
        return "подтверждена", lab
    if nstar > 200:
        return "опровергнута", lab
    return "не различено", lab


def sdup_sets(data):
    """S-dup(a/b) exclusion sets (v3.1 par. 1). ipip5: IPIP-5 test vs IPIP-4 training (a) and IPIP-1..4 (b), checked
    against the blind counters of the addendum. ipip4 (code exercise): IPIP-4 test vs IPIP-4 training (a) and
    IPIP-1..3 + IPIP-4 training (b)."""
    from ipip5_manifest_addendum import CEO, EAC, people_with_match
    test = np.asarray(data.test, dtype=np.uint8) if data.corpus == "ipip5" else data.test.astype(np.uint8)
    train4 = data.train
    blocks = []
    for name, off in r7.OFFSETS.items():
        tr, te, *_ = load_ipip(ARCHIVE, offset=off)
        if data.corpus == "ipip4" and name == "ipip4":
            blocks.append(tr)                  # exclude the test block itself
        else:
            blocks.append(np.concatenate([tr, te]))
    allb = np.concatenate(blocks)
    a = people_with_match(test, train4) | people_with_match(test[:, EAC], train4[:, EAC]) | people_with_match(test[:, CEO], train4[:, CEO])
    b = people_with_match(test, allb)
    info = {"S_dup_a_excluded": len(a), "S_dup_b_excluded": len(b)}
    if data.corpus == "ipip5":
        add = json.loads(ADDENDUM.read_text())["sensitivity_rules_excluded_counts"]
        info["matches_addendum"] = bool(len(a) == add["S_dup_a"]["excluded_people"] and len(b) == add["S_dup_b"]["excluded_people"])
        assert info["matches_addendum"], info
    return sorted(a), sorted(b), info


# ---- verdict assembly ---------------------------------------------------------------------------------------

def run_analysis(data, xs, b_train, keep=None, sd_train=None, light=False, explore_t5=None, r5_status=None,
                 icl_status=None, curve_cache=None):
    A = Analysis(data, xs, b_train, keep=keep, sd_train=sd_train, light=light)
    names = list(xs)
    A.evaluate_all(names)
    s1_names = [nm for nm in names if nm not in CONSTANT and not nm.startswith("R5-sec")]
    A.s1_all(s1_names)
    R = A.res
    V = {}
    fam = lambda f: [nm for nm in names if xs[nm].family == f]  # noqa: E731
    gated = lambda lst: [nm for nm in lst if xs[nm].gate.get("passed", True)]  # noqa: E731
    r5 = gated(fam("R5"))
    r5_excluded = {nm: xs[nm].gate for nm in fam("R5") if nm not in r5}
    t1 = [nm for nm in names if nm == "T1_personal_lora"]
    t2 = gated([nm for nm in names if xs[nm].family == "T2"])
    t5_main, t5_rule = None, None
    for cand, lab in (("t5-9b-real", "9B (основная)"), ("t5-4b-real", "4B (замена по v3.2 §2: прогнозов 9B нет)")):
        if cand in xs and xs[cand].gate.get("passed"):
            t5_main, t5_rule = cand, lab
            break
    if t5_main is None and explore_t5 and explore_t5 in xs:
        t5_main, t5_rule = explore_t5, f"{explore_t5}: ПОДМЕНА ДЛЯ ПРОВЕРКИ КОДА (только сухой прогон IPIP-4, правилом не предусмотрена)"
    t5_perm = t5_main.replace("-real", "-perm") if t5_main else None
    # H1 / H1+
    f1 = t1 + t2 + r5
    for hname, thr in (("H1", -0.02), ("H1+", 0.10)):
        rows = threshold_hypothesis({nm: {"est": R[nm]["delta_P4"], "boot": A.samples[A.arr[nm]["sample"]].boot(
            A.arr[nm]["mse"] - A.samples[A.arr[nm]["sample"]].mse_p4)} for nm in f1}, thr, "gt")
        V[hname] = {"rule": f"Δ = MSE(X) − MSE(P4); подтверждение: нижняя граница > {thr:+.2f} для каждого X; "
                            f"опровержение: верхняя граница < {thr:+.2f} и Holm p < 0,05", "X": rows,
                    "verdict": aggregate(rows, "нет X с прогнозами"), "excluded_by_gate": r5_excluded}
    # H2a / H2b
    def cdiff(a_psi, ka, b_psi, kb, s):
        psi = ka * a_psi - kb * b_psi
        b = s.boot(psi)
        return summ(psi, b), b
    h2a_in, h2a_desc = {}, {}
    tx = t1 + t2 + ([t5_main] if t5_main else [])
    for nm in tx + r5:
        s = A.samples[A.arr[nm]["sample"]]
        est, b = cdiff(s.p4_ref["psi"], 1.0, A.arr[nm]["psi"], xs[nm].k or 0.0, s)
        (h2a_in if nm in tx else h2a_desc)[nm] = {"est": est, "boot": b}
    rows = threshold_hypothesis(h2a_in, 0.0, "gt")
    V["H2a"] = {"rule": "C̃̄(P4) − C̃̄(X) (ИИ по влиянию); T1, T2, T5: подтверждение нижняя > 0; опровержение верхняя < 0 + Holm; "
                        "R5 описательно", "X": rows, "verdict": aggregate(rows),
                "R5_descriptive": {nm: v["est"] for nm, v in h2a_desc.items()}}
    h2b = {}
    ps = {}
    for nm in tx:
        ct = R[nm]["C_tilde_bar"]
        b = (xs[nm].k or 0.0) * A.arr[nm]["binf"]
        ps[nm] = p_side(b, 0.0, "ge")
        h2b[nm] = {"est": ct, "kind": "T: нижняя > 0", "boot": b}
    for nm in r5:
        ct = R[nm]["C_tilde_bar"]
        b = (xs[nm].k or 0.0) * A.arr[nm]["binf"]
        ps[nm] = min(1.0, 2 * min(p_side(b, 0.0, "ge"), p_side(b, 0.0, "le")))
        h2b[nm] = {"est": ct, "kind": "R5: эквивалентность нулю", "boot": b}
    ph = cv.holm(ps) if ps else {}
    rows = {}
    for nm, r in h2b.items():
        lo, hi = r["est"]["ci95"]
        s = A.samples[A.arr[nm]["sample"]]
        bound = 0.25 * s.p4_ref["res"]["C_bar"]["mean"]
        if nm in tx:
            oc = "подтверждена" if lo > 0 else ("опровергнута (вредная привязка)" if hi < 0 and ph[nm] < 0.05 else
                                                  "недостаточная точность")
            extra = {}
        else:
            l90, h90 = r["est"]["ci90"]
            extra = {"bound": [-bound, bound], "ci90": [l90, h90]}
            if lo > 0 and ph[nm] < 0.05:
                oc = "опровергнута (использует историю как свою)"
            elif hi < 0 and ph[nm] < 0.05:
                oc = "опровергнута (вредная привязка)"
            elif -bound < l90 and h90 < bound:
                oc = "подтверждена"
            else:
                oc = "недостаточная точность"
        rows[nm] = {**r["est"], "rule": r["kind"], "p": ps[nm], "p_holm": ph[nm], **extra,
                    "outcome": "опровергнута" if oc.startswith("опровергнута") else oc, "outcome_detail": oc}
    V["H2b"] = {"rule": "знак C̃̄(X), ИИ по влиянию; T1/T2/T5: нижняя > 0; R5: 90 % ИИ внутри ±0,25·C̄(P4) той же выборки; "
                        "опровержение с Holm внутри гипотезы", "X": rows, "verdict": aggregate(rows)}
    # H3 (v3.4 par. 2.3) with placebo gates
    elig = [nm for nm in tx + r5 if R[nm]["C_tilde_bar"]["ci95"][0] > 0]
    ps = {nm: R[nm]["S1_family"]["S1pp_tb"]["p_one_sided_gt0"] for nm in elig if R[nm]["S1_family"].get("S1pp_tb")}
    ph = cv.holm(ps) if ps else {}
    rows = {}
    for nm in elig:
        e = R[nm]["S1_family"].get("S1pp_tb")
        if e is None:
            rows[nm] = {"outcome": "не определена (d_X в оболочке контролей)"}
            continue
        lo, hi = e["ci95"]
        conf = hi < 0.02 and lo <= 0
        refu = ph[nm] < 0.05
        rows[nm] = {**e, "p_holm": ph[nm], "R4_row": e.get("verdict"),
                    "outcome": "опровергнута" if refu else ("подтверждена" if conf else "недостаточная точность"),
                    "both_conditions": bool(conf and refu)}
    placebo = {}
    for nm in PLACEBO:
        e = R.get(nm, {}).get("S1_family", {}).get("S1pp_tb") if nm in R else None
        placebo[nm] = None if e is None else {"mean": e["mean"], "ci95": e["ci95"], "p_one_sided": e["p_one_sided_gt0"],
                                               "fires": bool(e["p_one_sided_gt0"] < 0.05)}
    gate_fires = any(p and p["fires"] for p in placebo.values())
    gate_missing = any(p is None for p in placebo.values())
    V["H3"] = {"rule": "S1p по пути (α ∈ {3, 30, 300, 3 000}), полный ИИ; для X с нижней границей C̃̄ > 0; Holm; приоритет «опровергнута»",
               "eligible": elig, "not_eligible": [nm for nm in tx + r5 if nm not in elig], "X": rows,
               "verdict": aggregate(rows, "нет X с нижней границей C̃̄ > 0") if not rows or True else None,
               "placebo_gates": placebo,
               "status": ("разведочная (сработали плацебо-ворота)" if gate_fires else
                          "ворота не проверены (нет плацебо-прогнозов)" if gate_missing else "подтверждающая (ворота пройдены)")}
    # H4 (R5) with R5-mc / R5-cal descriptive
    derived = {}
    p4 = xs["P4_item_ridge"]
    p4cv = xs["P4cv_ridge"]
    for nm in r5 + [n for n in fam("R5-icl")] + ([t5_main] if t5_main else []):
        x = xs[nm]
        pos = A.arr[nm]["pos"]
        idx = x.idx[pos]
        s = A.samples[A.arr[nm]["sample"]]
        der = derived_forecasts(data, x, p4.train, [r[x.idx] for r in p4.real])
        dcv = derived_forecasts(data, x, p4cv.train, [r[x.idx] for r in p4cv.real])
        out = {}
        for lab, preds, ref in (("stack", der["stack"], s.mse_p4), ("cal", der["cal"], s.mse_p4), ("mc", der["mc"], s.mse_p1),
                                ("mc_same_people", der["mc_same"], s.mse_p1), ("stack_vs_P4CV", dcv["stack"], s.mse_p4cv)):
            mse = r7.person_mse([p[pos] for p in preds], s.truth)
            out[lab] = {"mse": float(mse.mean()), "delta_ref": summ(mse - ref, s.boot(mse - ref)), "_mse": mse,
                        "_boot": s.boot(mse - ref)}
        mse_cal = out["cal"]["_mse"]
        out["cal_minus_P4"] = out["cal"]["delta_ref"]
        out["k_stack"] = r7.scale_factor([t[x.train_idx] for t in p4.train], der["stack_train_oof"])
        out["beta_mean"] = float(np.mean(der["beta"]))
        out["beta_P4CV_mean"] = float(np.mean(dcv["beta"]))
        out["cal_slope_mean"] = float(np.mean([c[:, 1].mean() for c in der["cal_coef"]]))
        derived[nm] = out
    curve = curve_cache if curve_cache is not None else load_curve(data)
    A.curve = curve
    h4 = {}
    for nm in r5 + [n for n in fam("R5-secondary")]:
        x = xs[nm]
        idx = x.idx[A.arr[nm]["pos"]]
        ns, env = n_star(curve, R[nm]["mse"], idx)
        oc, lab = h4_outcome(ns["median"])
        rr = {"N_star_median": ns["median"], "N_star_p10_env": ns["p10"], "N_star_p90_env": ns["p90"], "label": lab,
              "outcome": oc, "mse_X": R[nm]["mse"], "envelope": env}
        if nm in derived:
            for lab2 in ("mc", "cal"):
                ns2, _ = n_star(curve, derived[nm][lab2]["mse"], idx)
                rr[f"N_star_R5_{lab2}"] = ns2
        h4[nm] = rr
    h4p = {nm: v for nm, v in h4.items() if nm in r5}
    agg = ("не проверена (нет R5)" if not h4p else "опровергнута" if any(v["outcome"] == "опровергнута" for v in h4p.values())
           else "подтверждена" if all(v["outcome"] == "подтверждена" for v in h4p.values()) else "не различено")
    V["H4"] = {"rule": "N* по медиане огибающей min(P1, P4) (200 подвыборок, зерно 6060); ≤ 50 подтверждение; > 200 опровержение; "
                       "51–200 не различено", "X": h4p, "verdict": agg,
               "secondary": {nm: v for nm, v in h4.items() if nm not in r5},
               "curve_files": curve["files"]}
    # H9
    best = None
    tr_mse = {}
    for nm in NO_COHORT_BEST:
        if nm in xs:
            tr_mse[nm] = float(np.mean([np.square(t - data.y_tr).mean() for t in xs[nm].train]))
    if tr_mse:
        best = min(tr_mse, key=tr_mse.get)
    rows_in = {}
    for nm in r5:
        s = A.samples[A.arr[nm]["sample"]]
        mb = r7.person_mse([r[s.idx] for r in xs[best].real], s.truth)
        d9 = A.arr[nm]["mse"] - mb
        rows_in[nm] = {"est": summ(d9, s.boot(d9)), "boot": s.boot(d9)}
    rows = threshold_hypothesis(rows_in, 0.0, "lt")
    V["H9"] = {"rule": "Δ9 = MSE(R5) − MSE(лучший без когорты на обучающих); подтверждение верхняя < 0; опровержение нижняя > 0 + Holm",
               "best_no_cohort": best, "train_mse": tr_mse, "X": rows, "verdict": aggregate(rows, "нет R5")}
    # H10
    ra, rb = {}, {}
    for nm in r5:
        dd = derived[nm]
        ra[nm] = {"est": dd["mc"]["delta_ref"], "boot": dd["mc"]["_boot"]}
        rb[nm] = {"est": dd["stack"]["delta_ref"], "boot": dd["stack"]["_boot"],
                  "extra": {"P4CV_qualifier": dd["stack_vs_P4CV"]["delta_ref"], "beta_mean": dd["beta_mean"]}}
    rows_a = threshold_hypothesis(ra, -0.02, "gt")
    rows_b = threshold_hypothesis(rb, -0.005, "gt")
    for nm, r in rows_b.items():
        qd = r["P4CV_qualifier"]
        q_oc = "подтверждена" if qd["ci95"][0] > -0.005 else ("опровергнута" if qd["ci95"][1] < -0.005 else "недостаточная точность")
        r["P4CV_qualifier_outcome_unadjusted"] = q_oc
        r["discordant_with_P4CV"] = q_oc != r["outcome"]
    h10c = {}
    for nm in r5:
        L = R[nm]["L_D"]["literal"]["L_level"]["mean"] if R[nm].get("L_D") else None
        denom = R[nm]["mse"] - float(A.samples[A.arr[nm]["sample"]].mse_p1.mean())
        cm = derived[nm]["cal_minus_P4"]
        h10c[nm] = {"L_share": (L / denom) if (L is not None and abs(denom) > 1e-12) else None,
                    "delta_cal_minus_P4": cm, "upper_below_0.10": bool(cm["ci95"][1] < 0.10),
                    "N_star_cal": h4.get(nm, {}).get("N_star_R5_cal")}
    V["H10a"] = {"rule": "Δmc = MSE(R5-mc) − MSE(P1); подтверждение нижняя > −0,02; опровержение верхняя < −0,02 + Holm",
                 "X": rows_a, "verdict": aggregate(rows_a, "нет R5")}
    V["H10b"] = {"rule": "Δst = MSE(R5-stack) − MSE(P4); подтверждение нижняя > −0,005; опровержение верхняя < −0,005 + Holm; "
                         "P4-CV — квалификатор (v3.4 §6)", "X": rows_b, "verdict": aggregate(rows_b, "нет R5")}
    V["H10c"] = {"rule": "описательно: L/(MSE(R5) − MSE(P1)); Δ(R5-cal − P4) против 0,10", "X": h10c}
    # v3.19 par. 1: S-stack sensitivity (beta from the opened IPIP-4 test people), separate rows, same threshold
    with np.load(CORPUS_DIR["ipip4"] / "pred-P4_item_ridge.npz") as z4:
        p4_ipip4 = [z4["real"][:, h].astype(float) for h in range(2)]
    if data.corpus == "ipip4":
        assert all(np.array_equal(a, b) for a, b in zip(p4_ipip4, p4.real))

    def s_stack_block(nms, hyp):
        rows_in, fits = {}, {}
        for nm in nms:
            x = xs[nm]
            f = s_stack_beta(data, x, p4_ipip4)
            fits[nm] = {k: v for k, v in f.items() if k != "beta"}
            if f["status"] != "есть":
                continue
            pos = A.arr[nm]["pos"]
            s_ = A.samples[A.arr[nm]["sample"]]
            ids = x.idx[pos]
            p4r = [r[ids] for r in p4.real]
            pred = [p4r[h] + f["beta"][h] * (x.real[h][pos] - p4r[h]) for h in range(2)]
            mse = r7.person_mse(pred, s_.truth)
            d_, dcv = mse - s_.mse_p4, mse - s_.mse_p4cv
            fits[nm]["eval_people_also_in_fit"] = (int(np.isin(ids, np.arange(f["n_fit"])).sum())
                                                   if data.corpus == "ipip4" else 0)
            rows_in[nm] = {"est": summ(d_, s_.boot(d_)), "boot": s_.boot(d_),
                           "extra": {"P4CV_qualifier": summ(dcv, s_.boot(dcv)), "beta_mean": f["beta_mean"],
                                     "n_fit": f["n_fit"], "mse": float(mse.mean()),
                                     "beta_main_mean": derived.get(nm, {}).get("beta_mean")}}
        rows = threshold_hypothesis(rows_in, -0.005, "gt")
        return {"rule": f"{hyp} S-stack (v3.19 §1): Δ = MSE(P4 + β_IPIP-4·(X − P4)) − MSE(P4); β_j — OLS без свободного "
                        "члена на открытых тестовых IPIP-4; подтверждение нижняя > −0,005; опровержение верхняя < −0,005 + "
                        "Holm (внутри строки S-stack)", "X": rows, "fit": fits,
                "verdict": aggregate(rows, "нет X с β по тестовым IPIP-4"),
                "note": ("на IPIP-4 S-stack in-sample (β подогнан на тех же людях), информативен только на IPIP-5"
                         if data.corpus == "ipip4" else "β по открытым тестовым IPIP-4 применён к IPIP-5 без изменений")}

    class _Probe:                                   # beta availability for every hosted model (readiness for IPIP-5)
        def __init__(self, name, family):
            self.name, self.family = name, family
    V["S_stack"] = {"plan": "v3.19 §1 (чувствительность; основные вердикты H10b/H11b/H12b не меняются)",
                    "H10b": s_stack_block(r5, "H10b"),
                    "beta_fit_availability": {f"{fam_}:{m}": {k: v for k, v in s_stack_beta(
                        data, _Probe(f"{fam_}:{m}", fam_), p4_ipip4).items() if k != "beta"}
                        for fam_ in ("R5", "R5-icl") for m in HOSTED}}
    # H11
    if t5_main:
        s = A.samples[A.arr[t5_main]["sample"]]
        r11a = threshold_hypothesis({t5_main: {"est": R[t5_main]["delta_P4"], "boot": s.boot(A.arr[t5_main]["mse"] - s.mse_p4)}}, -0.02, "gt")
        dd = derived[t5_main]
        r11b = threshold_hypothesis({t5_main: {"est": dd["stack"]["delta_ref"], "boot": dd["stack"]["_boot"],
                                               "extra": {"P4CV_qualifier": dd["stack_vs_P4CV"]["delta_ref"]}}}, -0.005, "gt")
        h11c = None
        if t5_perm in xs and A.arr.get(t5_perm) and A.arr[t5_perm]["sample"] == A.arr[t5_main]["sample"]:
            est, b = cdiff(A.arr[t5_main]["psi"], xs[t5_main].k, A.arr[t5_perm]["psi"], xs[t5_perm].k, s)
            h11c = threshold_hypothesis({t5_main: {"est": est, "boot": b}}, 0.0, "gt")
        a_, b_ = r11a[t5_main]["outcome"], r11b[t5_main]["outcome"]
        s1 = V["H3"]["X"].get(t5_main, {}).get("outcome")
        interp = ("(а) «привязка сильного адаптера — подмножество ridge» распространяется на класс"
                  if a_ == "подтверждена" and b_ == "подтверждена" and s1 == "подтверждена" else
                  "(б) главный результат меняется на «где LLM добавляет к когорте», сценарий D′" if "опровергнута" in (a_, b_)
                  else "ни (а), ни (б) не выполнены полностью")
        V["S_stack"]["H11b"] = s_stack_block([t5_main], "H11b")
        V["H11"] = {"model": t5_main, "substitution": t5_rule, "H11a": r11a, "H11b": r11b,
                    "H11c": h11c if h11c is not None else "не проверена (нет T5-perm того же размера на тех же людях)",
                    "H3_for_T5": V["H3"]["X"].get(t5_main, "не применима (нижняя граница C̃̄ ≤ 0)"),
                    "interpretation_pre_registered": interp,
                    "verdict": {"H11a": aggregate(r11a), "H11b": aggregate(r11b),
                                "H11c": aggregate(h11c) if h11c else "не проверена"}}
    else:
        V["H11"] = {"verdict": {"H11a": "не проверена (платформа)", "H11b": "не проверена (платформа)", "H11c": "не проверена (платформа)"},
                    "reason": "нет прогнозов T5-9B и T5-4B, прошедших допуск"}
    # H12 (R5-icl)
    icl = gated(fam("R5-icl"))
    if icl:
        ra = {nm: {"est": R[nm]["delta_P4"], "boot": A.samples[A.arr[nm]["sample"]].boot(A.arr[nm]["mse"] - A.samples[A.arr[nm]["sample"]].mse_p4)} for nm in icl}
        rb = {nm: {"est": derived[nm]["stack"]["delta_ref"], "boot": derived[nm]["stack"]["_boot"],
                   "extra": {"P4CV_qualifier": derived[nm]["stack_vs_P4CV"]["delta_ref"]}} for nm in icl}
        rc = {}
        for nm in icl:
            b = (xs[nm].k or 0.0) * A.arr[nm]["binf"]
            rc[nm] = {"est": R[nm]["C_tilde_bar"], "boot": b}
        V["H12"] = {"H12a": threshold_hypothesis(ra, -0.02, "gt"), "H12b": threshold_hypothesis(rb, -0.005, "gt"),
                    "H12c": threshold_hypothesis(rc, 0.0, "gt"), "N": icl_status}
        V["H12"]["verdict"] = {k: aggregate(V["H12"][k]) for k in ("H12a", "H12b", "H12c")}
        V["S_stack"]["H12b"] = s_stack_block(icl, "H12b")
    else:
        V["H12"] = {"verdict": {"H12a": "не проверена", "H12b": "не проверена", "H12c": "не проверена"}, "N": icl_status}
        V["S_stack"]["H12b"] = {"verdict": "не проверена (нет R5-icl в прогоне)", "X": {}}
    if "H11b" not in V["S_stack"]:
        V["S_stack"]["H11b"] = {"verdict": "не проверена (нет T5 для H11)", "X": {}}
    # H13 (V-M1)
    if "VM1" in xs:
        import adapter_identity_vm1 as vm1
        ks_ = [h.get("param") for h in xs["VM1"].info.get("hyper", [])]
        ci = R["VM1"]["delta_P4"]["ci95"]
        V["H13"] = {"rule": "Δ = MSE(V-M1) − MSE(P4); польза: верхняя < −0,01; отказ: нижняя > −0,01 или CV выбрала K = 1",
                    "delta": R["VM1"]["delta_P4"], "K_per_history": ks_, "verdict": vm1.h13_verdict(ci, ks_)}
    # v3.10: H14 (N* for every gated LLM-X + Spearman with log size), H15 (level share, C~ ratio), H16 (hybrid X-cal_N)
    llm = [nm for nm in names if xs[nm].family in ("T1", "T2", "T5", "R5", "R5-icl") and xs[nm].gate.get("passed")
           and not nm.endswith("-perm") and not nm.endswith("-rep")]
    text_nc = [nm for nm in ("H9a_text_rule", "H9b_abdurahman") if nm in xs]
    h14 = {}
    nboot_cache = {}
    sens = curve_sensitivity(data, checks=A.sens_checks) if not light else None
    for nm in llm + text_nc:
        x = xs[nm]
        pos = A.arr[nm]["pos"]
        idx = x.idx[pos]
        s = A.samples[A.arr[nm]["sample"]]
        ns, _ = n_star(curve, R[nm]["mse"], idx)
        draws = n_star_boot(curve, s, idx, A.arr[nm]["mse"]) if not light else None
        row = {"family": xs[nm].family, "n_people": int(len(idx)), "N_star_median": ns["median"],
               "N_star_p10_env": ns["p10"], "N_star_p90_env": ns["p90"], "size_params": MODEL_PARAMS.get(size_key(nm))}
        if draws is not None:
            fin = np.where(np.isinf(draws), 4000, draws)
            row["N_star_boot_q025_q975"] = [float(np.quantile(fin, .025)), float(np.quantile(fin, .975))]
            row["N_star_boot_share_gt2000"] = float(np.isinf(draws).mean())
            nboot_cache[nm] = fin
        # v3.19 par. 2: N*_0 vs N*_trained; interpolation; envelope sensitivity min(P1, P2, P3, P4, P4-CV)
        trained = xs[nm].family in ("T1", "T2", "T5")
        row["N_star_kind"] = "N*_trained" if trained else "N*₀"
        if trained:
            row["N_star_note"] = ("ограничен сверху собственной обучающей когортой (2 000 обучающих IPIP-4); верхняя "
                                  "граница сетки — 2 000")
        med = envelope_medians(curve, idx)
        assert n_star_from_med(med, R[nm]["mse"]) == ns["median"]
        row["N_star_interp"], row["N_star_interp_label"] = n_star_interp(med, R[nm]["mse"])
        row["envelope_median_main"] = med
        if sens is not None:
            med_s = envelope_medians(curve, idx, sens)
            row["N_star_sens"] = n_star_from_med(med_s, R[nm]["mse"])
            row["N_star_sens_interp"], row["N_star_sens_interp_label"] = n_star_interp(med_s, R[nm]["mse"])
            row["envelope_median_sens"] = med_s
        h14[nm] = row
    rho = {}
    from scipy.stats import spearmanr
    for series, members in (("T5", [n for n in ("t5-2b-real", "t5-4b-real", "t5-9b-real", "t5-27b-real") if n in h14]),
                            ("R5", [n for n in h14 if xs[n].family == "R5"]),
                            ("R5-icl", [n for n in h14 if xs[n].family == "R5-icl"])):
        mem = [n for n in members if h14[n]["size_params"] is not None]
        if len(mem) < 3:
            rho[series] = {"members": members, "rho": None, "note": "меньше 3 точек с известным размером"}
            continue
        lsz = np.log([h14[n]["size_params"] for n in mem])
        val = lambda v: 4000.0 if v == "> 2000" else float(v)  # noqa: E731
        r_ = spearmanr(lsz, [val(h14[n]["N_star_median"]) for n in mem]).statistic
        br = None
        if all(n in nboot_cache for n in mem):
            bs = np.array([spearmanr(lsz, [nboot_cache[n][b] for n in mem]).statistic for b in range(len(nboot_cache[mem[0]]))])
            bs = bs[np.isfinite(bs)]
            br = [float(np.quantile(bs, .025)), float(np.quantile(bs, .975))] if len(bs) else None
        rho[series] = {"members": mem, "log_params": lsz.tolist(), "rho": None if not np.isfinite(r_) else float(r_),
                       "note": None if np.isfinite(r_) else "N* одинаковы у всех моделей — ρ не определён",
                       "rho_boot_ci95_people": br,
                       "excluded_no_size": [n for n in members if n not in mem]}
        # v3.19 par. 2: interpolated / sensitivity N*, leave-one-out and (T5) without 27B
        def rho_of(vals, keep=None):
            kk = [i for i in range(len(mem)) if keep is None or keep(mem[i])]
            if len(kk) < 3:
                return None
            v_ = [vals[i] for i in kk]
            if len(set(v_)) < 2:
                return "не определён (все N* равны)"
            rr = spearmanr(lsz[kk], v_).statistic
            return float(rr) if np.isfinite(rr) else None
        ival = lambda v: 4000.0 if v is None else float(v)  # noqa: E731
        series_vals = {"median": [val(h14[n]["N_star_median"]) for n in mem],
                       "interp": [ival(h14[n]["N_star_interp"]) for n in mem]}
        if all("N_star_sens" in h14[n] for n in mem):
            series_vals["sens"] = [val(h14[n]["N_star_sens"]) for n in mem]
            series_vals["sens_interp"] = [ival(h14[n]["N_star_sens_interp"]) for n in mem]
        rho[series]["v3_19"] = {
            "values": {k: dict(zip(mem, v)) for k, v in series_vals.items()},
            "rho": {k: rho_of(v) for k, v in series_vals.items()},
            "leave_one_out": {k: {f"без {m}": rho_of(v, keep=lambda q, m=m: q != m) for m in mem}
                              for k, v in series_vals.items()},
            "note": "значения «> 2000» кодируются 4 000; ρ при n = 3 точек — только описательно"}
        if series == "T5":
            rho[series]["v3_19"]["without_27b"] = {k: rho_of(v, keep=lambda q: not q.startswith("t5-27b"))
                                                   for k, v in series_vals.items()}
    V["H14"] = {"rule": "N* (v3 H4 / v3.6) для всех LLM-X и текстовых без когорты; Спирмен ρ(log параметров, N*) по T5 и R5; "
                        "описательно; бутстрэп людей для N* (1 000 выборок)", "X": h14, "spearman": rho,
                "v3_19": {"kinds": "N*₀ — X без когортной калибровки (R5, R5-icl, текстовые); N*_trained — X, обученные на "
                                   "2 000 людях когорты (T1, T2/R3, T5): ограничены сверху своей обучающей когортой",
                          "sensitivity": "огибающая min(P1_N, P2_N, P3_N, P4_N, P4-CV_N) на тех же подвыборках v3.6 "
                                         "(rng 6060, 200 на N); P2/P3/P4-CV — только при N ≥ 21, как P4",
                          "interpolation": "лог-линейная между узлами сетки в первом пересечении медианной огибающей",
                          "sensitivity_seconds": sens["seconds"] if sens else None,
                          "P4CV_alpha_counts_in_subsamples": sens["alpha_counts"] if sens else None},
                "author_prediction": "N* ≤ 50 у всех X; рост с размером незначим",
                "author_prediction_N_star_le_50_all": all(v["N_star_median"] != "> 2000" and v["N_star_median"] <= 50
                                                          for n, v in h14.items() if n in llm) if llm else None,
                "sizes": {k: v for k, v in MODEL_PARAMS.items()}, "sizes_source": MODEL_PARAMS_SOURCE}
    h15 = {}
    cp4 = None
    for nm in llm:
        s = A.samples[A.arr[nm]["sample"]]
        p4c = s.p4_ref["res"]["C_bar"]["mean"]
        ld = (R[nm].get("L_D") or {}).get("literal")
        den = R[nm]["delta_P4"]["mean"]
        h15[nm] = {"L_level": ld["L_level"]["mean"] if ld else None, "mse_minus_P4": den,
                   "mse_minus_P4CV": R[nm]["delta_P4CV"]["mean"],
                   "level_share_of_loss": (ld["L_level"]["mean"] / den) if (ld and den > 0) else None,
                   "C_tilde_bar_ratio_to_P4": R[nm]["C_tilde_bar"]["mean"] / p4c if p4c else None,
                   "C_tilde_ratio_to_P4_single": R[nm]["C_tilde"]["mean"] / s.p4_ref["res"]["C"]["mean"],
                   "C_tilde_bar_lower_gt0": bool(R[nm]["C_tilde_bar"]["ci95"][0] > 0), "E11_N_eq": None}
    e11 = sorted(HERE.glob("*e11*.json"))
    V["H15"] = {"rule": "описательно: L/(MSE(X) − MSE(P4)) при знаменателе > 0; C̃̄(X)/C̃̄(P4) (и одно разбиение)",
                "X": h15, "E11": [rel(p) for p in e11] or "нет результатов E11 на диске — сопоставление с N_eq не сделано",
                "author_prediction": "уровень ≥ 50 % проигрыша; C̃ > 0 с нижней границей > 0 хотя бы у части LLM"}
    if not light:
        subs = {}
        h16 = {}
        rng = np.random.default_rng(H16_BOOT_SEED)
        for nm in llm:
            x = xs[nm]
            pool = min(400, len(x.train_idx))
            if pool < 20:
                continue
            if pool not in subs:
                subs[pool] = h16_subsamples(pool)
            pos = A.arr[nm]["pos"]
            idx = x.idx[pos]
            s = A.samples[A.arr[nm]["sample"]]
            fits = h16_for_x(data, x, pos, s, curve, subs[pool], pool)
            row = {"pool": f"{pool} training people (first of X's training set; 0–399 when complete)", "curve": {}}
            for n, f_ in fits.items():
                if n in curve["N"]:
                    row["curve"][n] = {**h16_delta(s, f_["M"], curve["N"][n], idx, rng),
                                       "train_mse_out_of_subsample": f_["train_mse_out_of_subsample"]}
                else:
                    row["curve"][n] = {"delta": None, "note": "нет огибающей при этом N в кривой v3.6",
                                       "median_mse_xcal": float(np.median(f_["M"].mean(1))),
                                       "train_mse_out_of_subsample": f_["train_mse_out_of_subsample"]}
            ok = [n for n in H16_GRID if n in row["curve"] and row["curve"][n].get("delta") is not None]
            hit = [n for n in ok if row["curve"][n]["median_mse_envelope"] <= row["curve"][n]["median_mse_xcal"]]
            row["N_x"] = hit[0] if hit else f"> {max(ok)}" if ok else None
            row["train_mse_xcal20"] = row["curve"].get(20, {}).get("train_mse_out_of_subsample")
            h16[nm] = row
        for nm in h16:
            h16[nm]["candidate_v314"] = xs[nm].family in H16_CANDIDATES
        cand = {nm: r["train_mse_xcal20"] for nm, r in h16.items()
                if r.get("train_mse_xcal20") is not None and r["candidate_v314"]}
        best = min(cand, key=cand.get) if cand else None
        if best:
            small = [n for n in (2, 5, 10, 20) if h16[best]["curve"].get(n, {}).get("delta") is not None]
            if any(h16[best]["curve"][n]["ci95"][1] < 0 for n in small):
                verdict = "подтверждена"
            elif small and all(h16[best]["curve"][n]["ci95"][0] > 0 for n in small):
                verdict = "опровергнута"
            else:
                verdict = "недостаточная точность"
        else:
            verdict = "не проверена (нет кандидатов R5 / R5-icl / T1 с прогнозами на обучающих)"
        V["H16"] = {"rule": "X-cal_N = a_j + b̂_j·E[X], b̂ = 1 + (b_OLS − 1)·N/(N + 20), свободный член по OLS при сжатом наклоне, "
                            "на N обучающих из 0–399 (default_rng(6061), 200 подвыборок; N ≤ 2 — только сдвиг); сетка N до 200; "
                            "соперник — огибающая min(P1_N, P4_N) кривой v3.6 (подвыборки из 2 000, зерно 6060); "
                            "ΔN — медиана по подвыборкам (среднее рядом); кандидаты — R5, R5-icl, T1 (v3.14), T5/T2 описательно; "
                            "подтверждение: у лучшего кандидата (MSE X-cal_20 на обучающих вне подвыборки) есть N ≤ 20 с верхней "
                            "границей ΔN < 0; опровержение: при всех N ≤ 20 нижняя > 0",
                    "plan": "v3.10 Q3 с уточнениями v3.14 §1–§4",
                    "best_X": best, "train_mse_xcal20": cand, "X": h16, "verdict": verdict,
                    "notes": ["огибающая — из кривой v3.6 (подвыборки из всех 2 000 обучающих, rng 6060), X-cal — из 0–399 "
                              "(rng 6061), как в тексте v3.10; наборы людей когорты у X-cal и огибающей разные",
                              "v3.14: сетка до 200 (N = 400 исключено); T5/T2 не кандидаты (прогнозы на обучающих — в выборке "
                              "обучения адаптера), считаются описательно",
                              "R5-icl: пул обучающих 0–99 (v3.7), N ≤ 100; ИИ: 1 000 выборок людей (seed 42) × подвыборки (rng 6062)"]}
    else:
        V["H16"] = {"verdict": "не пересчитывалась в S-dup", "note": "light mode"}
    # technical gate
    V["technical_gate"] = {nm: {"family": xs[nm].family, **xs[nm].gate} for nm in names if xs[nm].family not in ("local",)}
    A.derived = derived
    A.V = V
    A.t5_main = t5_main
    return A


# ---- checks (dry run) ---------------------------------------------------------------------------------------

def checks_ipip4(A, data):
    R = A.res
    rows = []

    def add(name, exp, got, ok):
        rows.append({"check": name, "expected": exp, "got": got, "ok": bool(ok)})
    p4, pcv = R["P4_item_ridge"], R["P4cv_ridge"]
    add("MSE(P4), 1 600", "1,3155 (R6/R7)", f"{p4['mse']:.10f}", abs(p4["mse"] - EXPECTED_IPIP4["P4_mse"]) < 1e-9)
    add("C(P4), разбиение 8149", "0,0902", f"{p4['C']['mean']:.10f}", abs(p4["C"]["mean"] - EXPECTED_IPIP4["P4_C_8149"]) < 1e-9)
    add("C̄(P4), 50 разбиений", "0,0936", f"{p4['C_bar']['mean']:.10f}", abs(p4["C_bar"]["mean"] - EXPECTED_IPIP4["P4_Cbar_50"]) < 1e-9)
    add("MSE(P4-CV)", "1,3116", f"{pcv['mse']:.10f}", abs(pcv["mse"] - EXPECTED_IPIP4["P4CV_mse"]) < 1e-9)
    add("Δ(P4-CV − P4)", "−0,0040", f"{pcv['delta_P4']['mean']:.10f}", abs(pcv["delta_P4"]["mean"] - EXPECTED_IPIP4["P4CV_minus_P4"]) < 1e-9)
    s1 = p4["S1_family"]
    add("S1(P4) зарегистрированная", "−0,0372", f"{s1['S1']['mean']:.10f}", abs(s1["S1"]["mean"] - EXPECTED_IPIP4["S1_P4"]) < 1e-9)
    add("S1c_LOO(P4)", "−0,0002", f"{s1['S1c_LOO']['mean']:.10f}", abs(s1["S1c_LOO"]["mean"] - EXPECTED_IPIP4["S1cLOO_P4"]) < 1e-9)
    # C via the linear identity equals r7.pairing_values / MultiPair
    s = A.samples[A.arr["P4_item_ridge"]["sample"]]
    x = A.xs["P4_item_ridge"]
    vals, _ = r7.pairing_values(x.real, x.perm, s.truth, s.u, s.v)
    add("C линейная формула = r7.pairing_values (max |Δ| по парам)", "< 1e-12",
        f"{np.abs(vals.mean(1) - A.arr['P4_item_ridge']['vals']).max():.1e}", np.abs(vals.mean(1) - A.arr["P4_item_ridge"]["vals"]).max() < 1e-12)
    cs, psi, cbar = s.mp.values(x.real, [np.mean(p, 0) for p in x.perm], s.truth)
    add("C̄ и ψ = calibration_v34.MultiPair", "< 1e-12", f"{max(abs(cbar - R['P4_item_ridge']['C_bar']['mean']), np.abs(psi - A.arr['P4_item_ridge']['psi']).max()):.1e}",
        max(abs(cbar - R["P4_item_ridge"]["C_bar"]["mean"]), np.abs(psi - A.arr["P4_item_ridge"]["psi"]).max()) < 1e-12)
    # stored ridge-path files equal the sample's path (controls of S1p)
    d = CORPUS_DIR["ipip4"]
    mx = 0.0
    for nm, a in (("ridge_a3", 3.0), ("P4_item_ridge", 30.0), ("P4cv_ridge", 300.0), ("ridge_a3000", 3000.0),
                  ("ridge_a100", 100.0), ("ridge_a1000", 1000.0)):
        z = np.load(d / f"pred-{nm}.npz")
        for h in range(2):
            mx = max(mx, np.abs(z["real"][:, h] - s.path[a][0][h]).max())
            for q in range(SHUFFLES):
                mx = max(mx, np.abs(z["perm"][:, h, q] - s.path[a][1][h][q]).max())
    add("путь ridge (α 3/30/100/300/1000/3000) = файлы pred-* (real и каждая перестановка)", "< 1e-8", f"{mx:.1e}", mx < 1e-8)
    # R7 v1.2 rivals
    r7j = json.loads((HERE / "adapter-identity-r7-ipip4.json").read_text())["targets"]["CSN"]["rivals"]
    for nm in ("P3_factor_model", "P5_knn", "P6_softimpute", "P7_hgb", "H9b_abdurahman", "T0_text_ridge", "H9a_text_rule"):
        if nm in R and nm in r7j:
            dd = abs(R[nm]["delta_P4"]["mean"] - r7j[nm]["delta_P4"]["mean"])
            dc = abs(R[nm]["C"]["mean"] - r7j[nm]["C"]["mean"])
            add(f"{nm}: Δ к P4 и C как в R7 v1.2", f"{r7j[nm]['delta_P4']['mean']:+.4f} / {r7j[nm]['C']['mean']:.4f}",
                f"{R[nm]['delta_P4']['mean']:+.4f} / {R[nm]['C']['mean']:.4f}", dd < 1e-9 and dc < 1e-9)
            if "L_D" in R[nm] and R[nm]["L_D"]:
                dl = abs(R[nm]["L_D"]["literal"]["D_deviations"]["mean"] - r7j[nm]["D_deviations"]["mean"])
                add(f"{nm}: D (L/D) как в R7", f"{r7j[nm]['D_deviations']['mean']:+.5f}", f"{R[nm]['L_D']['literal']['D_deviations']['mean']:+.5f}", dl < 1e-9)
    # V-M1
    if "VM1" in R:
        add("V-M1: Δ к P4", "−0,0017 [−0,0026; −0,0009] (журнал)", f"{R['VM1']['delta_P4']['mean']:+.4f} {[round(v, 4) for v in R['VM1']['delta_P4']['ci95']]}",
            abs(R["VM1"]["delta_P4"]["mean"] + 0.0017) < 5e-5)
    # v3.4 IPIP-4 exploration numbers for the null ridges (S1p path, full CI)
    part = WORK / "v34" / "part-ipip4-s1.json"
    if part.exists():
        pj = json.loads(part.read_text())["rivals"]
        for nm, ref in (("ridge_a100", "ridge_alpha100"), ("ridge_a1000", "ridge_alpha1000"), ("P3_factor_model", "P3_factor_model"),
                        ("P5_knn", "P5_knn"), ("P7_hgb", "P7_hgb"), ("H9b_abdurahman", "H9b_abdurahman")):
            if nm in R and ref in pj and pj[ref].get("S1pp_tb") and R[nm]["S1_family"].get("S1pp_tb"):
                a_, b_ = R[nm]["S1_family"]["S1pp_tb"], pj[ref]["S1pp_tb"]
                add(f"S1p по пути {nm} = v3.4 §2.5 / part-ipip4-s1 (точка; SE полн.)", f"{b_['mean']:+.4f} {[round(v, 3) for v in b_['ci95']]}",
                    f"{a_['mean']:+.4f} {[round(v, 3) for v in a_['ci95']]}", abs(a_["mean"] - b_["mean"]) < 1e-7 and abs(a_["se_total"] - b_["se_total"]) < 1e-6)
    # T5 exploration file
    t5j = HERE / "adapter-identity-t5-ipip4.json"
    if t5j.exists() and "t5-2b-real" in R:
        m = json.loads(t5j.read_text())["models"]["t5-2b-real"]["metrics"]
        add("T5-2B-real: MSE и C̄ как в adapter-identity-t5-ipip4.json", f"{m['mse']:.6f} / {m['C_bar']['C_bar_50']:.6f}",
            f"{R['t5-2b-real']['mse']:.6f} / {R['t5-2b-real']['C_bar']['mean']:.6f}",
            abs(m["mse"] - R["t5-2b-real"]["mse"]) < 1e-9 and abs(m["C_bar"]["C_bar_50"] - R["t5-2b-real"]["C_bar"]["mean"]) < 1e-9)
    return rows


def checks_negctl_ipip4(nc, leak):
    rows = []

    def add(name, exp, got, ok):
        rows.append({"check": name, "expected": exp, "got": got, "ok": bool(ok)})
    if "P4_item_ridge" in nc:
        add("отр. контроль: среднее C̃(P4) по 100 перестановкам", "+0,0022 (v3.4 §4.3)", f"{nc['P4_item_ridge']['b_mean_C_tilde']:+.4f}",
            abs(nc["P4_item_ridge"]["b_mean_C_tilde"] - 0.0022) < 5e-5)
        cov = json.loads((WORK / "v34" / "part-coverage.json").read_text())["rivals"]["P4_item_ridge"]["block_counts_f1"][0]
        add("отр. контроль (а): покрытие P4, блок 4041–4140", f"{cov}/100 (part-coverage)", f"{nc['P4_item_ridge']['a_coverage_single_ci90']}/100",
            nc["P4_item_ridge"]["a_coverage_single_ci90"] == cov)
        p2 = json.loads((WORK / "v34" / "part-pairs2.json").read_text())["null"]["P4_item_ridge"]["cover90_influence"]
        add("отр. контроль (а′): покрытие C̄ по влиянию P4", f"{p2:.2f} (part-pairs2, ±1,645·SE)",
            f"{nc['P4_item_ridge']['a_prime_coverage_Cbar_influence_ci90'] / 100:.2f} (перцентили)",
            abs(nc["P4_item_ridge"]["a_prime_coverage_Cbar_influence_ci90"] / 100 - p2) <= 0.03)
    tp = json.loads((WORK / "v34" / "part-trainperm2.json").read_text())["phi"]["0"]["rivals"]
    for nm in ("P4_item_ridge", "P3_factor_model", "P5_knn"):
        if nm in leak and "mean_C_tilde" in leak[nm]:
            add(f"утечка: {nm} среднее C̃ = part-trainperm2 (φ = 0)", f"{tp[nm]['mean_C_tilde']:+.5f}", f"{leak[nm]['mean_C_tilde']:+.5f}",
                abs(leak[nm]["mean_C_tilde"] - tp[nm]["mean_C_tilde"]) < 1e-6)
    return rows


# ---- markdown -----------------------------------------------------------------------------------------------

def fmt(x, d=4):
    if x is None:
        return "—"
    if isinstance(x, str):
        return x
    return f"{x:+.{d}f}".replace(".", ",").replace("-", "−")


def fci(c, d=4):
    return "[" + "; ".join(fmt(v, d) for v in c) + "]" if c else "—"


def markdown(out):
    L = []
    corpus = out["corpus"]
    head = ("# Задача 15 — сухой прогон на открытом IPIP‑4 (РАЗВЕДКА)\n\n**Статус.** IPIP‑4 открыт; вердикты ниже — «как если бы IPIP‑4 был "
            "подтверждающим». Подтверждающей силы нет. Код тот же, что будет запущен на IPIP‑5.\n"
            if corpus == "ipip4" else "# Задача 15 — подтверждающий анализ IPIP‑5\n")
    L.append(head)
    L.append(f"Сгенерировано {out['generated']}; время {out['seconds']} с; код sha256 `{out['code_sha256']['adapter_identity_confirm5.py'][:12]}…`.\n")
    V = out["verdicts"]
    L.append("## Сводка вердиктов\n")
    L.append("| Гипотеза | Вердикт | Примечание |\n|---|---|---|")
    for h in ("H1", "H1+", "H2a", "H2b", "H3", "H4", "H9", "H10a", "H10b"):
        v = V.get(h, {})
        note = ""
        if h == "H3":
            note = f"{v.get('status')}; кандидаты: {', '.join(v.get('eligible', [])) or 'нет'}"
        if h in ("H1", "H1+") and v.get("excluded_by_gate"):
            note = "исключены допуском: " + ", ".join(v["excluded_by_gate"])
        L.append(f"| {h} | {v.get('verdict')} | {note} |")
    for h in ("H11", "H12"):
        for kk, vv in V.get(h, {}).get("verdict", {}).items():
            note = V[h].get("substitution") or V[h].get("reason") or ""
            L.append(f"| {kk} | {vv} | {note} |")
    if "H13" in V:
        L.append(f"| H13 | {V['H13']['verdict']} | K = {V['H13']['K_per_history']} |")
    if "H16" in V:
        L.append(f"| H16 | {V['H16']['verdict']} | лучший X: {V['H16'].get('best_X')} |")
    for hk, vv in (V.get("S_stack") or {}).items():
        if hk in ("H10b", "H11b", "H12b"):
            L.append(f"| {hk} S-stack (v3.19 §1, чувствительность) | {vv.get('verdict')} | {vv.get('note', '')} |")
    L.append("| H14, H15 | описательно | см. ниже |")
    L.append("")
    for h in ("H1", "H1+", "H2a", "H9", "H10a", "H10b"):
        rows = V.get(h, {}).get("X", {})
        if not rows:
            continue
        L.append(f"### {h}\n\n{V[h]['rule']}\n\n| X | оценка | 95 % ИИ | Δ к P4‑CV [95 %] | p (одност.) | p Holm | исход |"
                 "\n|---|---|---|---|---|---|---|")
        for nm, r in rows.items():
            if h in ("H1", "H1+"):
                dcv = out["X"][nm]["delta_P4CV"]
            elif h == "H10b":
                dcv = r.get("P4CV_qualifier")
            else:
                dcv = None
            dcell = f"{fmt(dcv['mean'])} {fci(dcv['ci95'])}" if dcv else "—"
            L.append(f"| {nm} | {fmt(r['mean'])} | {fci(r['ci95'])} | {dcell} | {r['p_one_sided_refute']:.4f} | "
                     f"{r['p_holm']:.4f} | {r['outcome']} |")
        L.append("")
    sst = V.get("S_stack") or {}
    if sst:
        L.append("### S-stack (v3.19 §1): β по открытым тестовым IPIP‑4, чувствительность H10b / H11b / H12b\n")
        L.append("Основные вердикты не меняются; при расхождении в статье — «зависит от подгонки стэкинга» с обоими числами.\n")
        L.append("| строка | X | β̄ (S-stack) | β̄ (основной) | n подгонки | Δ к P4 [95 %] | Δ к P4‑CV [95 %] | p Holm | исход |\n"
                 "|---|---|---|---|---|---|---|---|---|")
        for hk in ("H10b", "H11b", "H12b"):
            blk = sst.get(hk) or {}
            for nm, r in (blk.get("X") or {}).items():
                q = r.get("P4CV_qualifier")
                L.append(f"| {hk} | {nm} | {fmt(r['beta_mean'], 3)} | {fmt(r.get('beta_main_mean'), 3)} | {r['n_fit']} | "
                         f"{fmt(r['mean'])} {fci(r['ci95'])} | {fmt(q['mean']) + ' ' + fci(q['ci95']) if q else '—'} | "
                         f"{r['p_holm']:.4f} | {r['outcome']} |")
            for nm, f in (blk.get("fit") or {}).items():
                if f.get("status") != "есть":
                    L.append(f"| {hk} | {nm} | — | — | — | {f.get('reason')} | | | не проверено |")
        notes = sorted({blk.get("note") for hk, blk in sst.items() if isinstance(blk, dict) and blk.get("note")})
        for nt in notes:
            L.append(f"\n{nt}.")
        av = sst.get("beta_fit_availability") or {}
        if av:
            L.append("\nГотовность β для IPIP‑5: " + "; ".join(
                f"{k}: {'есть (n = ' + str(v['n_fit']) + ', β̄ = ' + fmt(v['beta_mean'], 3) + ')' if v.get('status') == 'есть' else v.get('reason')}"
                for k, v in av.items()) + "\n")
    rows = V.get("H2b", {}).get("X", {})
    if rows:
        L.append("### H2b\n\n" + V["H2b"]["rule"] + "\n\n| X | C̃̄ | 95 % ИИ (влияние) | 90 % ИИ | граница | исход |\n|---|---|---|---|---|---|")
        for nm, r in rows.items():
            L.append(f"| {nm} | {fmt(r['mean'])} | {fci(r['ci95'])} | {fci(r['ci90'])} | {fci(r.get('bound'))} | {r['outcome_detail']} |")
        L.append("")
    h3 = V.get("H3", {})
    L.append("### H3 (S1p по пути)\n\n" + h3.get("rule", "") + f"\n\nСтатус: **{h3.get('status')}**. Плацебо-ворота:\n")
    for nm, p in (h3.get("placebo_gates") or {}).items():
        L.append(f"- {nm}: " + ("нет данных" if p is None else f"S1p {fmt(p['mean'])} {fci(p['ci95'])}, p = {p['p_one_sided']:.3f} → "
                                 + ("СРАБОТАЛИ" if p["fires"] else "не сработали")))
    if h3.get("X"):
        L.append("\n| X | S1p | 95 % ИИ (полный) | p Holm | исход |\n|---|---|---|---|---|")
        for nm, r in h3["X"].items():
            L.append(f"| {nm} | {fmt(r.get('mean'))} | {fci(r.get('ci95'))} | {fmt(r.get('p_holm'), 3)} | {r['outcome']} |")
    L.append("")
    if V.get("H4", {}).get("X"):
        L.append("### H4\n\n| R5 | N* (медиана) | N* (p10 / p90 огибающей) | R5-mc / R5-cal | исход |\n|---|---|---|---|---|")
        for nm, r in V["H4"]["X"].items():
            L.append(f"| {nm} | {r['label']} | {r['N_star_p10_env']} / {r['N_star_p90_env']} | "
                     f"{r.get('N_star_R5_mc', {}).get('median')} / {r.get('N_star_R5_cal', {}).get('median')} | {r['outcome']} |")
        L.append("")
    if V.get("H11", {}).get("model"):
        h = V["H11"]
        L.append(f"### H11 ({h['model']}; {h['substitution']})\n")
        for kk in ("H11a", "H11b"):
            for nm, r in h[kk].items():
                q = r.get("P4CV_qualifier") or (out["X"][nm]["delta_P4CV"] if kk == "H11a" else None)
                L.append(f"- {kk}: {fmt(r['mean'])} {fci(r['ci95'])} → {r['outcome']}"
                         + (f"; Δ к P4‑CV {fmt(q['mean'])} {fci(q['ci95'])}" if q else ""))
        if isinstance(h["H11c"], dict):
            for nm, r in h["H11c"].items():
                L.append(f"- H11c: C̃̄(real) − C̃̄(perm) = {fmt(r['mean'])} {fci(r['ci95'])} → {r['outcome']}")
        else:
            L.append(f"- H11c: {h['H11c']}")
        L.append(f"- Интерпретация (заранее): {h['interpretation_pre_registered']}\n")
    if "H13" in V:
        L.append(f"### H13\n\nΔ(V‑M1 − P4) = {fmt(V['H13']['delta']['mean'])} {fci(V['H13']['delta']['ci95'])}; K = {V['H13']['K_per_history']} → {V['H13']['verdict']}\n")
    h14 = V.get("H14", {})
    if h14.get("X"):
        L.append("### H14 (v3.10 Q1; v3.19 §2): N* для LLM-X\n\n"
                 "N*₀ — X без когортной калибровки; N*_trained — X, обученные на 2 000 людях когорты (ограничен сверху "
                 "собственной обучающей когортой; верхняя граница сетки — 2 000). «интерп.» — лог‑линейная интерполяция "
                 "между узлами; «чувств.» — огибающая min(P1, P2, P3, P4, P4‑CV) на тех же подвыборках (описательно).\n\n"
                 "| X | тип | n | N* медиана (p10/p90 огиб.) | N* интерп. | N* чувств. (интерп.) | бутстрэп N* 95 % | параметров |\n"
                 "|---|---|---|---|---|---|---|---|")
        for nm, r in h14["X"].items():
            sens_cell = (f"{r['N_star_sens']} ({r.get('N_star_sens_interp_label')})" if "N_star_sens" in r else "—")
            L.append(f"| {nm} | {r.get('N_star_kind', '—')} | {r['n_people']} | {r['N_star_median']} ({r['N_star_p10_env']}/{r['N_star_p90_env']}) | "
                     f"{r.get('N_star_interp_label', '—')} | {sens_cell} | "
                     f"{r.get('N_star_boot_q025_q975')} | {r['size_params'] or 'нет данных'} |")
        for ser, r in h14.get("spearman", {}).items():
            L.append(f"- ρ({ser}): {r.get('rho')} {r.get('rho_boot_ci95_people') or ''} — {r.get('note') or ', '.join(r.get('members', []))}")
            v19 = r.get("v3_19")
            if v19:
                rr = v19["rho"]
                L.append(f"  - v3.19: ρ по N* медиане {rr.get('median')}, интерп. {rr.get('interp')}, чувств. {rr.get('sens')}, "
                         f"чувств. интерп. {rr.get('sens_interp')}")
                if "without_27b" in v19:
                    w = v19["without_27b"]
                    L.append(f"  - без 27B: медиана {w.get('median')}, интерп. {w.get('interp')}, чувств. {w.get('sens')}, "
                             f"чувств. интерп. {w.get('sens_interp')}")
                L.append("  - leave-one-out (интерп.): " + "; ".join(f"{k}: {v}" for k, v in v19["leave_one_out"]["interp"].items()))
        L.append("")
    h15 = V.get("H15", {})
    if h15.get("X"):
        L.append("### H15 (v3.10 Q2)\n\n| X | L | MSE − MSE(P4) | MSE − MSE(P4‑CV) | доля уровня | C̃̄/C̃̄(P4) | нижняя C̃̄ > 0 |\n|---|---|---|---|---|---|---|")
        for nm, r in h15["X"].items():
            L.append(f"| {nm} | {fmt(r['L_level'])} | {fmt(r['mse_minus_P4'])} | {fmt(r.get('mse_minus_P4CV'))} | {fmt(r['level_share_of_loss'], 2)} | "
                     f"{fmt(r['C_tilde_bar_ratio_to_P4'], 2)} | {'да' if r['C_tilde_bar_lower_gt0'] else 'нет'} |")
        L.append("")
    h16 = V.get("H16", {})
    if h16.get("X"):
        L.append(f"### H16 (v3.10 Q3, v3.14): гибрид X-cal_N — вердикт **{h16['verdict']}**, лучший кандидат {h16['best_X']}\n\n"
                 "ΔN — медиана по подвыборкам [95 % ИИ, бутстрэп людей × подвыборок]; среднее — в JSON (`delta_mean`).\n")
        L.append("| X | N_x | " + " | ".join(f"Δ{n}" for n in H16_GRID) + " |\n|---|---|" + "---|" * len(H16_GRID))
        for nm, r in h16["X"].items():
            cells = []
            for n in H16_GRID:
                c = r["curve"].get(str(n), r["curve"].get(n))
                cells.append("—" if not c or c.get("delta") is None else f"{fmt(c['delta'], 3)} {fci(c['ci95'], 3)}")
            L.append(f"| {nm}{'' if r.get('candidate_v314') else ' (опис.)'} | {r['N_x']} | " + " | ".join(cells) + " |")
        L.append("")
    # all X descriptive
    L.append("## Все X (описательно)\n\n| X | семья | n | MSE | Δ к P4 [95 %] | Δ к P4-CV | C̃̄ [95 % влияние] | k | L / D | S1p по пути [полный ИИ] |\n|---|---|---|---|---|---|---|---|---|---|")
    for nm, r in out["X"].items():
        ld = r.get("L_D") or {}
        ldl = ld.get("literal") if ld else None
        s1 = (r.get("S1_family") or {}).get("S1pp_tb")
        L.append(f"| {nm} | {r['family']} | {r['n_people']} | {r['mse']:.4f} | {fmt(r['delta_P4']['mean'])} {fci(r['delta_P4']['ci95'])} | "
                 f"{fmt(r['delta_P4CV']['mean'])} | {fmt(r['C_tilde_bar']['mean'])} {fci(r['C_tilde_bar']['ci95'])} | "
                 f"{'—' if r['k'] is None else f'{r['k']:.3f}'} | "
                 f"{(fmt(ldl['L_level']['mean']) + ' / ' + fmt(ldl['D_deviations']['mean'])) if ldl else '—'} | "
                 f"{(fmt(s1['mean']) + ' ' + fci(s1['ci95'])) if s1 else 'не опр.'} |")
    L.append("")
    nc = out.get("negative_control") or {}
    if nc:
        L.append("## Отрицательная контрольная цель (v3.4 §4.3)\n\n| X | (а) покрытие | (а′) покрытие C̄ | (б) среднее C̃ [90 % ИИ ср.] | граница | v3 (4040) | дефект |\n|---|---|---|---|---|---|---|")
        for nm, r in nc.items():
            if "a_coverage_single_ci90" not in r:
                L.append(f"| {nm} | — | — | — | — | — | не применим ({r['note']}) |")
                continue
            L.append(f"| {nm} | {r['a_coverage_single_ci90']}/100 | {r['a_prime_coverage_Cbar_influence_ci90']}/100 | "
                     f"{fmt(r['b_mean_C_tilde'])} {fci(r['b_ci90_of_mean'])} | ±{r['bound_0.25_Cbar_P4']:.4f} | "
                     f"{'проходит' if r['v3_registered_seed4040']['pass'] else 'не проходит'} | {'ДА' if r['defect'] else 'нет'} |")
        L.append(f"\nИтог: {out.get('negative_control_verdict')}\n")
    lk = out.get("leak_control") or {}
    if lk:
        L.append("## Контроль утечки в обучение (v3.4 §5)\n\n| X | обяз. | среднее C̃ | 99 % ИИ среднего | проходит | MSE − MSE(P1) |\n|---|---|---|---|---|---|")
        for nm, r in lk.items():
            if "mean_C_tilde" not in r:
                L.append(f"| {nm} | — | {r.get('status')} | | | |")
                continue
            L.append(f"| {nm} | {'да' if r['obligatory'] else 'опис.'} | {fmt(r['mean_C_tilde'])} | {fci(r['ci99_of_mean'])} | "
                     f"{'да' if r['pass'] else 'НЕТ'} | {fmt(r['mean_mse_minus_P1'])} |")
        L.append(f"\nИтог: {out.get('leak_control_verdict')}\n")
    sd = out.get("S_dup")
    if sd:
        L.append("## S‑dup (v3.1)\n")
        L.append(f"Исключено: (а) {sd['sets']['S_dup_a_excluded']}, (б) {sd['sets']['S_dup_b_excluded']}. {sd.get('note', '')}\n")
        L.append("| Гипотеза | основной | S‑dup(а) | S‑dup(б) | устойчива |\n|---|---|---|---|---|")
        for h, r in sd["verdicts"].items():
            L.append(f"| {h} | {r['main']} | {r['a']} | {r['b']} | {'да' if r['stable'] else 'НЕТ — «неустойчивая к дубликатам»'} |")
        L.append("")
    tg = out["verdicts"].get("technical_gate") or {}
    if tg:
        L.append("## Технический допуск (обучающие)\n\n| X | валидных | сигнальное SD | прошёл |\n|---|---|---|---|")
        for nm, g in tg.items():
            vs = g.get("valid_share_train", g.get("train_valid_share", g.get("valid_share")))
            L.append(f"| {nm} | {vs if vs is None else f'{vs:.3f}'} | {g.get('signal_sd', 0):.3f} | {'да' if g.get('passed') else 'НЕТ'} |")
        L.append("")
    gt = out.get("technical_gate_R5_training") or {}
    if gt:
        L.append("## Технический допуск R5 / R5-icl по обучающим ответам (v3.7; до тестовых данных)\n\n"
                 "| X | людей с real | валидных | SD между людьми | Var повтора | сигнальное SD | прошёл |\n|---|---|---|---|---|---|---|")
        for nm, g in gt.items():
            if "valid_share_train" not in g:
                L.append(f"| {nm} | — | — | — | — | — | {g.get('status')} |")
                continue
            L.append(f"| {nm} | {g['train_people_with_real']} | {g['valid_share_train']:.4f} | {g['between_sd_raw']:.3f} | "
                     f"{g['var_repeat_mean']:.4f} ({g['repeat_people']} чел.) | {g['signal_sd']:.3f} | {'да' if g['passed'] else 'НЕТ'} |")
        L.append("")
    if out.get("checks"):
        L.append("## Самопроверки\n\n| Проверка | ожидалось | получено | ок |\n|---|---|---|---|")
        for c in out["checks"]:
            L.append(f"| {c['check']} | {c['expected']} | {c['got']} | {'✓' if c['ok'] else '✗'} |")
        L.append("")
    L.append("## Не готово / не проверено\n")
    for s in out.get("not_ready", []):
        L.append(f"- {s}")
    return "\n".join(L) + "\n"


# ---- run ------------------------------------------------------------------------------------------------------

def verify_registered_manifest():
    """ipip5: the committed closed list must give every X a status; every listed file must match its sha256."""
    if not registered_manifest_committed():
        raise PermissionError("A/ipip5-predictions-manifest.json is not committed; task 15 refuses to run on IPIP-5")
    man = json.loads(REGISTERED.read_text())
    bad = [e["id"] for e in man["closed_list"] if not (e["status"].startswith("есть") or e["status"].startswith("не проверено"))]
    if bad:
        raise RuntimeError(f"closed list has X without a final status: {bad}")
    mism, warn = [], []
    for e in man["closed_list"]:
        for f in e.get("files", []) or []:
            if f and f.get("path") and f.get("sha256") and sha256_file(REPO / f["path"]) != f["sha256"]:
                # append-only scheduler caches may grow after the cutoff; the frozen inputs are the r5arr arrays
                (warn if f["path"].endswith(".jsonl") else mism).append(f["path"])
    if mism:
        raise RuntimeError(f"files differ from the registered manifest: {mism}")
    man["_jsonl_changed_after_commit"] = warn
    return man


def cmd_run(args):
    t0 = time.time()
    corpus = args.corpus
    if corpus == "ipip4":
        refuse_targets()
        if args.explore_t5 and not args.explore_t5.startswith("t5-"):
            raise SystemExit("--explore-t5 expects a T5 probs name")
        man = None
    else:
        if args.explore_t5:
            raise SystemExit("--explore-t5 is a dry-run option (ipip4 only)")
        man = verify_registered_manifest()
    prefix = Path(args.out_prefix) if args.out_prefix else (HERE / ("adapter-identity-confirm5-ipip4-dryrun" if corpus == "ipip4"
                                                                     else "adapter-identity-confirm5-ipip5"))
    for suffix in (".json", ".md"):
        if Path(str(prefix) + suffix).exists():
            raise FileExistsError(str(prefix) + suffix)
    data = Data(corpus)
    log("data loaded", corpus)
    xs, p4tr = load_local(data)
    xs.update(load_t5(data, p4tr))
    r5_status = {}
    r5x, r5_status["R5"] = load_r5(data, p4tr, "base", HOSTED)
    if man is not None:      # IPIP-5: N from the registered manifest
        n_reg = man.get("r5_common_N", {}).get("N")
        if n_reg is not None and r5_status["R5"].get("N") != n_reg:
            r5x, r5_status["R5"] = load_r5(data, p4tr, "base", HOSTED, n_rule=n_reg)
    xs.update(r5x)
    icl, r5_status["R5-icl"] = load_r5(data, p4tr, "icl", HOSTED)
    xs.update(icl)
    sec = {}
    for m in HOSTED_SECONDARY:
        sx, st = load_r5(data, p4tr, "base", (m,))
        r5_status[f"R5-secondary:{m}"] = st
        for nm, x in sx.items():
            x.family = "R5-secondary"
            sec["R5-sec:" + m] = x
            x.name = "R5-sec:" + m
    xs.update(sec)
    log("X loaded:", len(xs), {k: v.get("N") for k, v in r5_status.items()})
    gates_train = {}            # v3.7: technical gate of R5 / R5-icl from the training answers, before any test data
    for variant, ntr in (("base", R5_TRAIN_PEOPLE), ("icl", ICL_TRAIN_PEOPLE)):
        for m in HOSTED + (HOSTED_SECONDARY if variant == "base" else ()):
            pth = cache_file(variant, "train", m)
            if not pth.exists():
                gates_train[f"{variant}:{m}"] = {"status": "нет обучающего кэша"}
                continue
            tc, _ = read_cache(pth)
            ta = cache_arrays(tc, R5_OFFSET["train"], ntr, variant)
            gates_train[f"{variant}:{m}"] = {**r5_gate(ta, ntr, with_repeat=(variant == "base")),
                                             "cache": rel(pth), "sha256": sha256_file(pth)}
    A = run_analysis(data, xs, args.b_train, explore_t5=args.explore_t5, r5_status=r5_status["R5"],
                     icl_status=r5_status["R5-icl"])
    nc = A.negative_control([nm for nm in xs if xs[nm].family in ("local", "T1", "T2", "T5", "R5", "R5-icl")])
    nc_defect = [nm for nm, r in nc.items() if r["defect"]]
    leak = A.leak_control()
    leak_fail = [nm for nm, r in leak.items() if r.get("obligatory") and not r.get("pass")]
    checks = []
    if corpus == "ipip4":
        checks = checks_ipip4(A, data) + checks_negctl_ipip4(nc, leak)
    checks += [{"check": k, "expected": "true", "got": str(v), "ok": bool(v)} for k, v in data.checks.items()]
    # v3.19 code checks: S-stack recovers beta on synthetic data; N* sensitivity reproduces the stored curve / pred files
    err = s_stack_selfcheck()
    checks.append({"check": "S-stack (v3.19 §1): на синтетике β̂ ≈ β_истинный (n = 5 000, зерно 1919), max |β̂ − β|",
                   "expected": "< 0,03", "got": f"{err:.4f}", "ok": err < 0.03})
    checks += A.sens_checks
    st = A.V["S_stack"]
    for hk in ("H10b", "H11b", "H12b"):
        for nm, r in st.get(hk, {}).get("X", {}).items():
            if data.corpus == "ipip4" and hk == "H11b":
                ref = A.derived[nm]["stack"]["mse"]
                checks.append({"check": f"S-stack {nm}: β по тем же людям IPIP-4 даёт MSE ≤ основного стэкинга (in-sample OLS)",
                               "expected": f"≤ {ref:.6f}", "got": f"{r['mse']:.6f}", "ok": r["mse"] <= ref + 1e-12})
    # S-dup
    sdup = None
    if not args.skip_sdup:
        a_set, b_set, info = sdup_sets(data)
        sdv = {}
        keys = ("H1", "H1+", "H2a", "H2b", "H3", "H4", "H9", "H10a", "H10b")
        res_sets = {}
        for lab, ex in (("a", a_set), ("b", b_set)):
            if not ex:
                res_sets[lab] = None
                continue
            keep = np.ones(N_TEST, bool)
            keep[ex] = False
            log("S-dup", lab, "excluded", len(ex))
            B_ = run_analysis(data, xs, args.b_train, keep=keep, sd_train=A.sd_train, light=True,
                              explore_t5=args.explore_t5, r5_status=r5_status["R5"], icl_status=r5_status["R5-icl"])
            res_sets[lab] = B_.V
        for h in keys:
            main_v = A.V[h]["verdict"]
            av = res_sets["a"][h]["verdict"] if res_sets["a"] else "нет исключённых"
            bv = res_sets["b"][h]["verdict"] if res_sets["b"] else "нет исключённых"
            sdv[h] = {"main": main_v, "a": av, "b": bv,
                      "stable": all(v in (main_v, "нет исключённых") for v in (av, bv))}
        for h in ("H11", "H12"):
            for kk, mv in A.V[h]["verdict"].items():
                av = res_sets["a"][h]["verdict"][kk] if res_sets["a"] else "нет исключённых"
                bv = res_sets["b"][h]["verdict"][kk] if res_sets["b"] else "нет исключённых"
                sdv[kk] = {"main": mv, "a": av, "b": bv, "stable": all(v in (mv, "нет исключённых") for v in (av, bv))}
        sdup = {"sets": info, "verdicts": sdv,
                "note": ("IPIP‑4: упражнение кода (тест IPIP‑4 против обучающих IPIP‑4 и IPIP‑1…3)" if corpus == "ipip4" else
                         "числа исключённых сверены со слепыми счётчиками аддендума") +
                        "; пары и 50 разбиений построены заново; SD обучения S1p взят из основного анализа (A8)"}
    not_ready = []
    for k, st in r5_status.items():
        if not st.get("N"):
            not_ready.append(f"{k}: {st.get('reason')}")
    for nm in ("t5-9b-real", "t5-9b-perm", "t5-4b-real", "t5-4b-perm", T2_NAME):
        if nm not in xs:
            not_ready.append(f"{nm}: нет файла work/t5/probs/probs-{nm}.npz (GPU-очередь)")
    out = {"status": ("EXPLORATION — сухой прогон на открытом IPIP‑4; вердикты «как если бы IPIP‑4 был подтверждающим»"
                      if corpus == "ipip4" else "CONFIRMATORY — IPIP‑5 (замороженный код, манифест прогнозов закоммичен)"),
           "corpus": corpus, "generated": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
           "code_sha256": code_hashes(), "environment": environment(), "b_train": args.b_train,
           "registered_manifest_sha256": sha256_file(REGISTERED) if man is not None else None,
           "seeds": {"bootstrap": 42, "shuffles": 1974, "pairings": [PAIR_SEEDS[0], PAIR_SEEDS[-1]],
                     "negative_control": [NC_SEEDS[0], NC_SEEDS[-1]], "registered_v3_negctl": NC_V3_SEED,
                     "training_bootstrap": cv.TB_SEED, "loo_calibration": cv.CAL_SEED, "kfold": 0},
           "r5_status": r5_status, "t5_main": A.t5_main, "technical_gate_R5_training": gates_train,
           "verdicts": A.V,
           "X": {nm: {k: v for k, v in r.items()} for nm, r in A.res.items()},
           "derived": {nm: {k: v for k, v in d.items() if not str(k).startswith("_")} for nm, d in A.derived.items()},
           "negative_control": nc,
           "negative_control_verdict": ("дефект: " + ", ".join(nc_defect) + " — анализ H2–H3 останавливается до разбора"
                                        if nc_defect else "пройден всеми X ((а), (а′), (б))"),
           "leak_control": leak,
           "leak_control_verdict": ("НЕ ПРОЙДЕН: " + ", ".join(leak_fail) if leak_fail else "пройден всеми обязательными X"),
           "S_dup": sdup, "checks": checks, "checks_all_ok": all(c["ok"] for c in checks),
           "not_ready": not_ready}
    for nm, d in out["derived"].items():
        for k, v in d.items():
            if isinstance(v, dict):
                v.pop("_mse", None); v.pop("_boot", None)
    out["seconds"] = round(time.time() - t0, 1)
    out = jsonable(out)
    with open(str(prefix) + ".json", "x") as f:
        f.write(json.dumps(out, indent=1, ensure_ascii=False, allow_nan=False) + "\n")
    with open(str(prefix) + ".md", "x") as f:
        f.write(markdown(out))
    log("checks all ok:", out["checks_all_ok"], "->", prefix, f"{out['seconds']}s")
    for c in checks:
        if not c["ok"]:
            log("FAILED CHECK", c)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("manifest-draft")
    r = sub.add_parser("run")
    r.add_argument("--corpus", choices=("ipip4", "ipip5"), required=True)
    r.add_argument("--b-train", type=int, default=TB_DEFAULT)
    r.add_argument("--out-prefix", default=None)
    r.add_argument("--explore-t5", default=None, help="dry run only: T5 probs name used in place of 9B/4B to exercise H11 code")
    r.add_argument("--skip-sdup", action="store_true")
    a = ap.parse_args()
    {"manifest-draft": cmd_manifest_draft, "run": cmd_run}[a.cmd](a)


if __name__ == "__main__":
    main()
