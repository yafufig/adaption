"""H17: PRH against LeCun's position -- what improves with scale, structure or level?

Plan: input/ideas/text-vs-cohort-plan-v3.12.md (H17, pre-registered, descriptive) as reworded by v3.16 par. 1
(outcomes (i)-(iii); numbers and reading rule unchanged) and v3.16 par. 2 (mutual-kNN at k in {3, 5, 10, 20}, RSA and
CKA alongside; primary k = 5). Inputs from v3.8 (E11) and v3.10 (H14 sizes, H15 L and C~-bar). Nothing here makes an
API or GPU call; IPIP-5 targets are never read (ipip5_access is not imported; the `ipip5` forecast arrays of the probs
files are not loaded).

Inputs (read, never modified)
  A/e11-platonic-kernel.json           E11 (`hidden_states.models`, written by `e11_platonic_kernel.py analyze`):
                                       point values of mutual-kNN k = 3/5/10, RSA, CKA of every model kernel vs K_ref;
                                       `local.ceiling_K_people_vs_K_ref` and the embedding kernels (no size ladder).
  work/e11/hs-*.npz, r5-pairs-*.jsonl  the kernels themselves (if present): k = 20 and the people bootstrap of K_ref.
  A/adapter-identity-t5-ipip4.json     T5 ladder 2B/4B/9B/27B real: C~-bar, L (same-people, T6 primary; R7-literal).
  work/t5/analysis/model-*.npz, work/t5/probs/probs-*.npz   per-person psi (C-bar influence) and forecasts -> per-person L.
  A/adapter-identity-confirm5-*.json   R5 (and, if present, R5 on IPIP-5): X["R5:<model>"] C_tilde_bar, L_D.
  A/adapter_identity_confirm5.py       MODEL_PARAMS (safetensors.total from HF), parsed with `ast` (not imported).

Series (members ordered by total parameters, MoE = all experts)
  T5      (primary)  t5-2b/4b/9b/27b; structure = kernel of the BASE model (base-Qwen3.5-2B ... base-Qwen3.6-27B) and
                     C~-bar of the T5-real adapter; level = L of the T5-real adapter. 27B is evaluated on its 800 people.
  T5-adapter-kernel  (descriptive) kernel of the T5-real adapter instead of the base.
  R5                 qwen3.5-397b, deepseek-v4-flash, glm-5.2, gemma-4-31b-it: kernel = E10/E11 pair-judgement kernel,
                     C~-bar and L from confirm5 ("нет данных" until it exists).
  pooled             (descriptive) T5 + R5, mixed families and modes (adapter vs prompt).

Analysis: Spearman rho(log params, measure) for (a) kernel similarity, (b) C~-bar, (c) L; exact permutation p over the
points (all n! orders, two-sided) always reported; people bootstrap of rho where every point has individual data.

Reading (v3.12, wording v3.16; recorded before any H17 number):
  rho_structure > 0 and rho_level < 0 (both significant at 5 %)  -> (i)  unconditional convergence (PRH, Huh et al. 2024)
  rho_structure > 0 and rho_level not != 0 or > 0                 -> (ii) form without calibration ("bad views";
                                                                      Balestriero & LeCun 2026; Dawid & LeCun 2024)
  both not distinguishable from 0                                -> (iii) ceiling in this domain
  any other combination (e.g. structure significantly < 0)        -> "вне правила" (reported as is, not forced)

Operational choices NOT fixed by v3.12/v3.16 (made here before any H17 number was seen; logged as deviations)
  D1. Significance: with individual data for every point -> 95 % percentile CI of the bootstrap rho excludes 0;
      otherwise exact permutation p (two-sided) < 0.05. With n = 4 the smallest two-sided permutation p is
      2/24 = 0.083, so a 4-point series can be "significant" only through the people bootstrap, which measures the
      precision of the points, not the sampling of models (stated in every output).
  D2. Primary kernel measure: last layer, mean pooling, signed family, mutual-kNN k = 5 (the E11d convention of
      e11_platonic_kernel.py); mid layer, |.| family, k = 3/10/20, RSA, CKA are descriptive.
  D3. Two structure measures (kernel, C~-bar): the reading is made for each with L; when both exist and disagree the
      series is "структура расходится" and both readings are reported.
  D4. L: T5 -> same-people L (T6 primary of adapter_identity_t5_analyze); R5 -> R7-literal L (as confirm5 H15).
      The pooled series uses R7-literal L for both. C~-bar people draws use the person-influence bootstrap
      (k * mean psi over resampled people), the conservative CI of v3.4; the C-bar decomposition CI needs pairs.
  D5. People draws: T5 behaviour -> default_rng(42).integers(n, (B, n)) per n exactly as adapter_identity_t5_analyze
      (models on the same n share draws; 27B (n = 800) has its own stream); kernels -> E11's K_ref resamples
      (rng 4242: per draw test indices, then training indices, the latter discarded), model kernels fixed.

Assumptions (stated; checked in code where possible -> JSON `checks`)
  A1. Point values recomputed here equal the stored ones (E11 JSON metrics; T5 JSON C~-bar, L mean and CIs).
  A2. People are i.i.d. units (bootstrap); models are treated as fixed points (no model-sampling inference).
  A3. log(params) ranks equal the ranks of the parameter counts loaded on the GPU (hs meta n_params), where present.
  A4. Spearman rho per bootstrap draw is defined only if the draw's values are not all tied; undefined draws are
      dropped and counted.
  No distributional assumption: percentile intervals and exact permutation p.

Seeds: 4242 (K_ref people bootstrap, E11), 42 (T5 people bootstrap), 5151 (item bootstrap of kernels, E11c seed;
       sensitivity S1 below), 1717 (selftest synthetic data only).

Sensitivity (not part of the v3.12 rule; added before any H17 number, because the selftest showed that the people
bootstrap of K_ref keeps model kernels fixed and so turns any stable difference between models -- even pure model noise
at equal "true" structure -- into a "significant" rho):
  S1. Item bootstrap of the kernel rho (1 000 draws, seed 5151 as E11c; the same 50 resampled items for K_ref and every
      model kernel; duplicate-item pairs excluded as in e11.align). Reported next to the registered people bootstrap;
      the reading itself follows the registered rule.

Usage
  OMP_NUM_THREADS=3 .venv/bin/python A/h17_prh_vs_lecun.py run [--confirm5 PATH] [--b-kref 1000] [--b-people 10000]
  OMP_NUM_THREADS=3 .venv/bin/python A/h17_prh_vs_lecun.py selftest [--out-dir DIR]   # synthetic data, asserts
"""

import argparse
import ast
import hashlib
import itertools
import json
import os
import sys
import tempfile
import time
from pathlib import Path

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_var, "3")

import numpy as np  # noqa: E402
from scipy.stats import rankdata, spearmanr  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
WORK = REPO / "work"
sys.path.insert(0, str(HERE))
import e11_platonic_kernel as e11  # noqa: E402  (read-only use of its functions)

E11_JSON = HERE / "e11-platonic-kernel.json"
T5_JSON = HERE / "adapter-identity-t5-ipip4.json"
CONFIRM5_PY = HERE / "adapter_identity_confirm5.py"
OUT_JSON = HERE / "h17-prh-vs-lecun.json"
OUT_MD = HERE / "h17-prh-vs-lecun.md"
FIG = HERE / "figures" / "h17-structure-vs-level.png"
T5_ANALYSIS = WORK / "t5" / "analysis"
T5_PROBS = WORK / "t5" / "probs"
ARCHIVE = WORK / "adapter-evidence" / "ipip50.zip"
HS_DIR = WORK / "e11"

T5_TARGET = np.arange(20, 30)
T5_OFFSET = 10800
N_TRAIN_X = 400
DIGITS = np.arange(1, 6, dtype=float)
T5_LADDER = (("t5-2b", "base-Qwen3.5-2B", "t5-2b-real"), ("t5-4b", "base-Qwen3.5-4B", "t5-4b-real"),
             ("t5-9b", "base-Qwen3.5-9B", "t5-9b-real"), ("t5-27b", "base-Qwen3.6-27B", "t5-27b-real"))
OTHER_BASES = ("base-gemma-3-4b-pt", "base-Qwen3-4B-Base")
R5_MODELS = ("gemma-4-31b-it", "deepseek-v4-flash", "qwen3.5-397b", "glm-5.2")
FAMILY = {"t5": "Qwen", "qwen": "Qwen", "deepseek": "DeepSeek", "glm": "GLM", "gemma": "Gemma"}
KS = (3, 5, 10, 20)
STRUCT_METRICS = ("mknn3", "mknn5", "mknn10", "mknn20", "rsa", "cka")
LAYERS = ("last", "mid")
FAMS = ("signed", "abs")
PRIMARY_KERNEL = "kernel:last|signed|mknn5"
B_KREF, SEED_KREF = 1000, 4242
B_IBOOT, SEED_IBOOT = 1000, 5151
B_PEOPLE, SEED_PEOPLE = 10000, 42
SEED_SELFTEST = 1717
ALPHA = 0.05
OUTCOME_TEXT = {
    "i": "(i) масштаб улучшает и структуру, и уровень → безусловная сходимость (PRH, Huh et al. 2024)",
    "ii": "(ii) структура растёт, уровень — нет → форма без калибровки («плохие виды»; Balestriero & LeCun 2026; "
          "Dawid & LeCun 2024)",
    "iii": "(iii) ни структура, ни уровень не отличимы от 0 → потолок знания о людях в этой области",
    "out": "вне правила v3.12 (комбинация, которой нет среди трёх исходов)",
    "na": "нет данных"}


# ---- small utilities ------------------------------------------------------------------------------------------

def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def family_of(key):
    for prefix, fam in FAMILY.items():
        if key.lower().startswith(prefix):
            return fam
    return "другое"


def model_params():
    """MODEL_PARAMS / MODEL_PARAMS_SOURCE literals of adapter_identity_confirm5.py (parsed, not imported)."""
    tree = ast.parse(CONFIRM5_PY.read_text())
    out = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) \
                and node.targets[0].id in ("MODEL_PARAMS", "MODEL_PARAMS_SOURCE"):
            out[node.targets[0].id] = ast.literal_eval(node.value)
    return out["MODEL_PARAMS"], out["MODEL_PARAMS_SOURCE"]


def align_all(km, kref):
    out = {f"mknn{k}": e11.mutual_knn(km, kref, k) for k in KS}
    out["rsa"] = e11.rsa(km, kref)
    out["cka"] = e11.cka(km, kref)
    return out


def spearman(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3 or np.unique(x).size < 2 or np.unique(y).size < 2:
        return None
    return float(spearmanr(x, y).statistic)


def spearman_rows(x, ys):
    """rho(x, row) for every row of ys (B, n); rows with all-tied values -> nan."""
    rx = rankdata(x)
    rx = rx - rx.mean()
    ry = rankdata(ys, axis=1)
    ry = ry - ry.mean(axis=1, keepdims=True)
    den = np.sqrt((rx @ rx) * (ry * ry).sum(axis=1))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, (ry @ rx) / den, np.nan)


def perm_test(x, y):
    """Exact two-sided permutation p of Spearman rho over all n! orders of y."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    obs = spearman(x, y)
    n = len(x)
    if obs is None or n > 9:
        return None, None
    rhos = np.array([spearman(x, y[list(p)]) for p in itertools.permutations(range(n))], dtype=float)
    p = float(np.mean(np.abs(rhos) >= abs(obs) - 1e-12))
    # smallest attainable two-sided p for this n (ties ignored): 2 / n!
    return p, 2.0 / float(np.prod(np.arange(1, n + 1)))


# ---- structure: E11 kernels -----------------------------------------------------------------------------------

def kernel_keys():
    return [f"kernel:{lay}|{fam}|{m}" for lay in LAYERS for fam in FAMS for m in STRUCT_METRICS]


def structure_inputs(e11_json, hs_dir, people, wanted, b=B_KREF, seed=SEED_KREF):
    """wanted: kernel names ('base-Qwen3.5-2B', 't5-2b-real', 'R5:qwen3.5-397b', ...).

    Returns (per_kernel, checks). per_kernel[name] = {"source", "values": {key: v}, "draws": {key: (B,)} | None,
    "n_params_loaded"}. Values come from the E11 JSON (k = 3/5/10, RSA, CKA); if the kernel files are present they are
    recomputed (checked against the JSON), k = 20 is added and K_ref is resampled exactly as in E11.
    """
    checks = {}
    stored = (e11_json.get("hidden_states") or {}).get("models", {})
    e11.E11 = Path(hs_dir)            # e11.load_hs / load_r5_kernels read the module global at call time
    hs = e11.load_hs() if Path(hs_dir).exists() else {}
    r5 = e11.load_r5_kernels() if Path(hs_dir).exists() else {}
    kernels = {}                       # (name, layer) -> (K, is_estimate)
    per = {}
    for name in wanted:
        rec = {"source": None, "values": {}, "draws": None, "n_params_loaded": None}
        if name.startswith("R5:"):
            model = name[3:]
            if model in r5 and r5[model]["complete"]:
                for lay in LAYERS:     # one judged kernel; reported under both layer labels (no layers in R5)
                    kernels[(name, lay)] = (r5[model]["K"], True)
                rec["source"] = f"work/e11/r5-pairs-{model}.jsonl"
            elif model in r5:
                rec["source_note"] = f"кэш пар неполный: {r5[model]['n_valid']} из 1 225"
            st = {lay: stored.get(name) for lay in LAYERS}
        else:
            if name in hs:
                for lay in LAYERS:
                    kernels[(name, lay)] = (e11.hs_kernel(hs[name], "mean", lay), False)
                rec["source"] = f"work/e11/hs-{name}.npz"
                rec["n_params_loaded"] = hs[name]["meta"].get("n_params")
            st = {lay: stored.get(f"{name}|{lay}") for lay in LAYERS}
        for lay in LAYERS:
            if st[lay] is None:
                continue
            rec["source"] = rec["source"] or "e11-platonic-kernel.json (без файлов ядер: k = 20 и бутстрэп недоступны)"
            for fam in FAMS:
                for m in ("mknn3", "mknn5", "mknn10", "rsa", "cka"):
                    rec["values"][f"kernel:{lay}|{fam}|{m}"] = st[lay][fam][m]["value"]
                rec["values"][f"_ci95_people:{lay}|{fam}|mknn5"] = st[lay][fam]["mknn5"].get("ci95_people")
        per[name] = rec
    if kernels and people is not None:
        train, test = people
        k_ref = e11.corr_kernel(test)[0]
        for (name, lay), (km, est) in kernels.items():
            for fam in FAMS:
                ref = k_ref if fam == "signed" else np.abs(k_ref)
                vals = align_all(e11.fam(km, fam, est), ref)
                for m, v in vals.items():
                    key = f"kernel:{lay}|{fam}|{m}"
                    old = per[name]["values"].get(key)
                    if old is not None and m != "mknn20":
                        checks[f"A1_kernel_{name}|{key}_matches_e11_json"] = bool(abs(old - v) < 1e-9)
                    per[name]["values"][key] = v
        rng = np.random.default_rng(seed)
        draws = {(n, lay): {f"{fam}|{m}": np.empty(b) for fam in FAMS for m in STRUCT_METRICS} for n, lay in kernels}
        for i in range(b):
            kr = e11.corr_kernel(test[rng.integers(0, len(test), len(test))])[0]
            rng.integers(0, len(train), len(train))        # E11 draws training people next (ceiling); discarded
            refs = {"signed": kr, "abs": np.abs(kr)}
            for (n, lay), (km, est) in kernels.items():
                for fam, ref in refs.items():
                    for m, v in align_all(e11.fam(km, fam, est), ref).items():
                        draws[(n, lay)][f"{fam}|{m}"][i] = v
        # S1: item bootstrap (same items for K_ref and all kernels in a draw), k = 3/5/10, RSA, CKA via e11.align
        rng_i = np.random.default_rng(SEED_IBOOT)
        idraws = {(n, lay): {f"{fam}|{m}": np.empty(B_IBOOT) for fam in FAMS for m in e11.METRICS} for n, lay in kernels}
        for i in range(B_IBOOT):
            items = rng_i.integers(0, 50, 50)
            for (n, lay), (km, est) in kernels.items():
                for fam in FAMS:
                    ref = k_ref if fam == "signed" else np.abs(k_ref)
                    for m, v in e11.align(e11.fam(km, fam, est), ref, items).items():
                        idraws[(n, lay)][f"{fam}|{m}"][i] = v
        for (n, lay), d in idraws.items():
            per[n]["item_draws"] = per[n].get("item_draws") or {}
            for fm, arr in d.items():
                per[n]["item_draws"][f"kernel:{lay}|{fm}"] = arr
        for (n, lay), d in draws.items():
            per[n]["draws"] = per[n]["draws"] or {}
            for fm, arr in d.items():
                per[n]["draws"][f"kernel:{lay}|{fm}"] = arr
            for fam in FAMS:
                ci_old = per[n]["values"].get(f"_ci95_people:{lay}|{fam}|mknn5")
                if ci_old is not None:
                    ci_new = np.percentile(d[f"{fam}|mknn5"], [2.5, 97.5]).tolist()
                    checks[f"A1_kernel_{n}|{lay}|{fam}|mknn5_ci_matches_e11"] = bool(np.allclose(ci_old, ci_new))
    return per, checks


# ---- behaviour: T5 (C~-bar and L with people draws) ------------------------------------------------------------

def t5_person_arrays(t5_json, names, analysis_dir=T5_ANALYSIS, probs_dir=T5_PROBS):
    """Per-person psi (C-bar influence) and L (same-people, R7-literal) for each T5 model; None if files are absent."""
    from adapter_identity_ipip import load_ipip
    import adapter_identity_r7 as r7
    train, test, *_ = load_ipip(ARCHIVE, offset=T5_OFFSET)
    cohort_mean = train[:, T5_TARGET].astype(float).mean(0)
    ybar400 = train[:N_TRAIN_X, T5_TARGET].astype(float).mean(0)
    out, checks = {}, {}
    for name in names:
        info = t5_json["models"][name]["info"]
        a_npz, a_rec = Path(analysis_dir) / f"model-{name}.npz", Path(analysis_dir) / f"model-{name}.json"
        p_npz = Path(probs_dir) / f"probs-{name}.npz"
        if not (a_npz.exists() and a_rec.exists() and p_npz.exists()):
            out[name] = None
            continue
        checks[f"A1_{name}_probs_sha256_matches_t5_json"] = sha256_file(p_npz) == info["probs_sha256"]
        checks[f"A1_{name}_analysis_cache_key_matches_probs"] = json.loads(a_rec.read_text())["key"].startswith(
            info["probs_sha256"])
        with np.load(a_npz) as z:
            psi = z["psi"].astype(float)
        with np.load(p_npz) as z:          # only test4 / train are read; the ipip5 forecast arrays are not loaded
            p_te, p_tr = z["test4"].astype(float), z["train"].astype(float)
        e_te, e_tr = (p_te * DIGITS).sum(-1), (p_tr * DIGITS).sum(-1)
        n = e_te.shape[0]
        fill = lambda a: np.where(np.isfinite(a), a, cohort_mean)  # noqa: E731
        real = [fill(e_te[:, h, 0]) for h in range(e_te.shape[1])]
        tr = [fill(e_tr[:, h, 0]) for h in range(e_tr.shape[1])]
        truth = test[:n, T5_TARGET].astype(float)
        l_same = r7.mse_decomposition(real, [x - ybar400 + cohort_mean for x in tr], cohort_mean, truth)["L"]
        l_lit = r7.mse_decomposition(real, tr, cohort_mean, truth)["L"]
        out[name] = {"n": n, "psi": psi, "L_same": l_same, "L_literal": l_lit}
    return out, checks


def people_draws(n, b=B_PEOPLE, seed=SEED_PEOPLE):
    return np.random.default_rng(seed).integers(n, size=(b, n))


def boot_means(x, pd, chunk=1000):
    return np.concatenate([x[pd[i:i + chunk]].mean(axis=1) for i in range(0, len(pd), chunk)])


def t5_behaviour(t5_json, arrays, b=B_PEOPLE):
    """name -> {values: {C_tilde_bar, C_tilde_single, L, L_literal}, draws: {...} | None, ...}; checks."""
    per, checks, pds = {}, {}, {}
    for _, _, name in T5_LADDER:
        if name not in t5_json.get("models", {}):
            continue
        m = t5_json["models"][name]["metrics"]
        k = m["k_scale"]
        ld = m["L_D"]
        rec = {"n_people": m["n_people"], "k_scale": k, "gate_passed": t5_json["models"][name]["info"]["gate"]["passed"],
               "values": {"C_tilde_bar": m["C_tilde_bar"]["mean"], "C_tilde_single": m["C_tilde"]["mean"],
                          "L": ld["same_people_0_399"]["L_level"]["mean"],
                          "L_literal": ld["r7_literal_P1_2000"]["L_level"]["mean"]},
               "ci95_stored": {"C_tilde_bar_decomposition": m["C_tilde_bar"]["ci95"],
                               "C_tilde_bar_influence": m["C_tilde_bar"].get("ci95_influence"),
                               "L": ld["same_people_0_399"]["L_level"]["ci95"],
                               "L_literal": ld["r7_literal_P1_2000"]["L_level"]["ci95"]},
               "P4_C_tilde_bar_same_people": t5_json["references"][f"n{m['n_people']}"]["P4_item_ridge"]["C_tilde_bar"]["mean"],
               "draws": None}
        a = arrays.get(name)
        if a is not None:
            n = a["n"]
            checks[f"A1_{name}_n_people"] = n == m["n_people"]
            if n not in pds:
                pds[n] = people_draws(n, b)
            pd = pds[n]
            dr = {"C_tilde_bar": k * boot_means(a["psi"], pd), "L": boot_means(a["L_same"], pd),
                  "L_literal": boot_means(a["L_literal"], pd)}
            rec["draws"] = dr
            checks[f"A1_{name}_C_tilde_bar_equals_k_mean_psi"] = bool(abs(k * a["psi"].mean() - m["C_tilde_bar"]["mean"]) < 1e-12)
            checks[f"A1_{name}_L_same_mean"] = bool(abs(a["L_same"].mean() - rec["values"]["L"]) < 1e-12)
            checks[f"A1_{name}_L_literal_mean"] = bool(abs(a["L_literal"].mean() - rec["values"]["L_literal"]) < 1e-12)
            if b == B_PEOPLE:          # same draws as adapter_identity_t5_analyze -> identical percentile CIs
                for key, stored in (("C_tilde_bar", rec["ci95_stored"]["C_tilde_bar_influence"]),
                                    ("L", rec["ci95_stored"]["L"]), ("L_literal", rec["ci95_stored"]["L_literal"])):
                    if stored is not None:
                        checks[f"A1_{name}_{key}_ci_reproduced"] = bool(
                            np.allclose(np.quantile(dr[key], [.025, .975]), stored, atol=1e-12))
        per[name] = rec
    return per, checks


# ---- behaviour: R5 (confirm5 output; no individual data in the JSON) --------------------------------------------

def find_confirm5(explicit=None):
    files = [Path(explicit)] if explicit else sorted(HERE.glob("adapter-identity-confirm5-*.json"))
    scanned, best = [], None
    for p in files:
        if not p.exists():
            scanned.append({"file": p.name, "R5": [], "note": "нет файла"})
            continue
        d = json.loads(p.read_text())
        xs = d.get("X", {})
        r5 = [k for k, v in xs.items() if k.startswith("R5:") and isinstance(v, dict) and v.get("family", "R5") == "R5"
              and v.get("C_tilde_bar") is not None]
        scanned.append({"file": p.name, "corpus": d.get("corpus"), "generated": d.get("generated"), "R5": r5})
        if r5:
            rank = (d.get("corpus") == "ipip5", str(d.get("generated")))
            if best is None or rank > best[0]:
                best = (rank, p, d)
    return (best[1], best[2]) if best else (None, None), scanned


def r5_behaviour(conf):
    per = {}
    if conf is None:
        return per
    xs = conf.get("X", {})
    h15 = (conf.get("verdicts", {}).get("H15") or {}).get("X", {})
    for model in R5_MODELS:
        nm = f"R5:{model}"
        x = xs.get(nm)
        if not x or x.get("C_tilde_bar") is None:
            continue
        ld = x.get("L_D") or {}
        lit = (ld.get("literal") or {}).get("L_level") or {}
        same = (ld.get("same_people") or {}).get("L_level") or {}
        per[nm] = {"n_people": x.get("n_people"), "gate_passed": (x.get("gate") or {}).get("passed"),
                   "values": {"C_tilde_bar": x["C_tilde_bar"]["mean"],
                              "C_tilde_single": (x.get("C_tilde") or {}).get("mean"),
                              "L": lit.get("mean"), "L_literal": lit.get("mean"), "L_same_people": same.get("mean")},
                   "ci95_stored": {"C_tilde_bar": x["C_tilde_bar"].get("ci95"), "L": lit.get("ci95")},
                   "C_tilde_bar_ratio_to_P4": (h15.get(nm) or {}).get("C_tilde_bar_ratio_to_P4"),
                   "draws": None}
    return per


# ---- rho, significance, reading ---------------------------------------------------------------------------------

def rho_test(points, key):
    """points: list of dicts with log_params, values, draws. Uses only points that have `key`."""
    pts = [p for p in points if p["values"].get(key) is not None]
    members = [p["id"] for p in pts]
    res = {"measure": key, "members": members, "n": len(pts),
           "log_params": [p["log_params"] for p in pts], "values": [p["values"][key] for p in pts],
           "missing": [p["id"] for p in points if p["values"].get(key) is None]}
    if len(pts) < 3:
        res.update({"rho": None, "significant": None, "direction": None, "method": None,
                    "note": "меньше 3 точек с данными — ρ не считается"})
        return res
    x = np.array(res["log_params"])
    y = np.array(res["values"], float)
    rho = spearman(x, y)
    p_perm, p_min = perm_test(x, y)
    res.update({"rho": rho, "perm_p_two_sided": p_perm, "perm_p_min_attainable": p_min})
    if rho is None:
        res.update({"significant": False, "direction": "0", "method": None,
                    "note": "значения совпадают — ρ не определён"})
        return res
    have = all(p["draws"] is not None and key in p["draws"] for p in pts)
    if have:
        ys = np.column_stack([p["draws"][key] for p in pts])
        rr = spearman_rows(x, ys)
        ok = rr[np.isfinite(rr)]
        ci = [float(np.percentile(ok, 2.5)), float(np.percentile(ok, 97.5))]
        sig = bool(ci[0] > 0 or ci[1] < 0)
        res.update({"method": "бутстрэп людей (значим, если 95 % ИИ ρ не содержит 0)", "boot_ci95": ci,
                    "boot_valid_draws": int(ok.size), "boot_undefined_draws": int(rr.size - ok.size),
                    "boot_share_rho_gt0": float((ok > 0).mean()), "boot_share_rho_lt0": float((ok < 0).mean()),
                    "significant": sig})
    else:
        sig = bool(p_perm is not None and p_perm < ALPHA)
        res.update({"method": "точная перестановка по точкам (значим при p < 0,05)", "significant": sig})
        if p_min is not None and p_min >= ALPHA:
            res["note"] = (f"при n = {len(pts)} наименьший достижимый p = {f(p_min, 3)} ≥ 0,05: "
                           "перестановочный тест не может дать значимость")
    res["direction"] = ("+" if rho > 0 else "-") if sig else "0"
    if all(p.get("item_draws") is not None and key in p["item_draws"] for p in pts):
        ri = spearman_rows(x, np.column_stack([p["item_draws"][key] for p in pts]))
        ok = ri[np.isfinite(ri)]
        ci_i = [float(np.percentile(ok, 2.5)), float(np.percentile(ok, 97.5))]
        res["S1_item_boot_ci95"] = ci_i
        res["S1_item_boot_excludes_0"] = bool(ci_i[0] > 0 or ci_i[1] < 0)
    return res


def read_outcome(struct, level):
    if struct is None or level is None or struct.get("direction") is None or level.get("direction") is None:
        return "na"
    s_pos = struct["direction"] == "+"
    s_zero = struct["direction"] == "0"
    l_neg = level["direction"] == "-"
    l_zero = level["direction"] == "0"
    if s_pos and l_neg:
        return "i"
    if s_pos and not l_neg:
        return "ii"
    if s_zero and l_zero:
        return "iii"
    return "out"


def build_points(series, sizes, struct, beh, kernel_of):
    pts = []
    for pid, beh_name in series:
        size = sizes.get(pid)
        v, d = {}, {}
        b = beh.get(beh_name) if beh_name else None
        if b:
            v.update({k: val for k, val in b["values"].items() if val is not None})
            if b.get("draws"):
                d.update(b["draws"])
        kn = kernel_of(pid)
        s = struct.get(kn) if kn else None
        idr = None
        if s:
            v.update({k: val for k, val in s["values"].items() if not k.startswith("_") and val is not None})
            if s.get("draws"):
                d.update(s["draws"])
            idr = s.get("item_draws")
        pts.append({"id": pid, "family": family_of(pid), "kernel": kn, "behaviour": beh_name,
                    "size_params": size, "log_params": float(np.log(size)) if size else None,
                    "values": v, "draws": d or None, "item_draws": idr})
    return [p for p in pts if p["log_params"] is not None]


def analyse_series(points, struct_keys, level_key):
    tests = {k: rho_test(points, k) for k in list(struct_keys) + [level_key]}
    readings = {}
    for sk in ("C_tilde_bar", PRIMARY_KERNEL):
        if sk in tests:
            o = read_outcome(tests[sk], tests[level_key])
            readings[f"{sk} × {level_key}"] = {"outcome": o, "text": OUTCOME_TEXT[o]}
    avail = [r["outcome"] for r in readings.values() if r["outcome"] != "na"]
    if not avail:
        overall = {"outcome": "na", "text": OUTCOME_TEXT["na"]}
    elif len(avail) == 1:
        which = [k for k, r in readings.items() if r["outcome"] != "na"][0]
        overall = {"outcome": avail[0], "text": OUTCOME_TEXT[avail[0]],
                   "note": f"предварительно: только {which}; вторая мера структуры ждёт данных"}
    elif len(set(avail)) == 1:
        overall = {"outcome": avail[0], "text": OUTCOME_TEXT[avail[0]], "note": "обе меры структуры согласны"}
    else:
        overall = {"outcome": "split", "text": "структура расходится: " + "; ".join(
            f"{k}: {OUTCOME_TEXT[r['outcome']]}" for k, r in readings.items())}
    return {"tests": tests, "readings": readings, "overall": overall}


# ---- main analysis ------------------------------------------------------------------------------------------------

def analyse(e11_json, t5_json, conf, conf_path, conf_scan, people, t5_arrays, t5_checks, hs_dir,
            b_kref=B_KREF, b_people=B_PEOPLE):
    t0 = time.time()
    sizes, sizes_src = model_params()
    wanted = [b for _, b, _ in T5_LADDER] + [r for _, _, r in T5_LADDER] + list(OTHER_BASES) + \
             [f"R5:{m}" for m in R5_MODELS]
    struct, s_checks = structure_inputs(e11_json, hs_dir, people, wanted, b_kref)
    t5b, b_checks = t5_behaviour(t5_json, t5_arrays, b_people)
    r5b = r5_behaviour(conf)
    checks = {**t5_checks, **s_checks, **b_checks}
    # A3: rank order of the HF sizes equals the rank order of the parameter counts loaded on the GPU
    loaded = [(sizes[s], struct[b]["n_params_loaded"]) for s, b, _ in T5_LADDER if struct[b]["n_params_loaded"]]
    if len(loaded) >= 2:
        checks["A3_size_ranks_hf_equal_loaded"] = bool(np.array_equal(rankdata([a for a, _ in loaded]),
                                                                       rankdata([c for _, c in loaded])))
    kkeys = kernel_keys()
    struct_keys = ["C_tilde_bar", "C_tilde_single"] + kkeys
    t5_series = [(s, r) for s, _, r in T5_LADDER]
    base_of = {s: b for s, b, _ in T5_LADDER}
    real_of = {s: r for s, _, r in T5_LADDER}
    series = {}
    series["T5"] = analyse_series(build_points(t5_series, sizes, struct, t5b, lambda s: base_of.get(s)),
                                  struct_keys, "L")
    series["T5"]["level_alt"] = rho_test(build_points(t5_series, sizes, struct, t5b, lambda s: base_of.get(s)),
                                         "L_literal")
    series["T5-adapter-kernel"] = analyse_series(
        build_points(t5_series, sizes, struct, t5b, lambda s: real_of.get(s)), [PRIMARY_KERNEL] + kkeys, "L")
    r5_series = [(m, f"R5:{m}") for m in R5_MODELS]
    beh_r5 = {k: v for k, v in r5b.items()}
    series["R5"] = analyse_series(build_points(r5_series, sizes, struct, beh_r5, lambda m: f"R5:{m}"),
                                  struct_keys, "L")
    # pooled: R7-literal L for both families (D4); T5 C~-bar / kernel as above
    pooled_beh = {}
    for k, v in list(t5b.items()) + list(r5b.items()):
        vv = dict(v)
        vv["values"] = dict(v["values"], L=v["values"].get("L_literal"))
        if v.get("draws"):
            vv["draws"] = dict(v["draws"], L=v["draws"]["L_literal"])
        pooled_beh[k] = vv
    pooled_pts = build_points(t5_series + r5_series, sizes, struct, pooled_beh,
                              lambda x: base_of.get(x) or (f"R5:{x}" if x in R5_MODELS else None))
    series["pooled"] = analyse_series(pooled_pts, ["C_tilde_bar", PRIMARY_KERNEL], "L")
    series["pooled"]["note"] = "описательно: смешаны семейства и режимы (адаптер на людях против промпта); L — R7‑буквальный"
    if not r5b:
        series["pooled"]["note"] += "; R5 нет — ряд совпадает с T5 (кроме L: R7‑буквальный вместо same‑people)"
    # descriptive tables without a size ladder
    local = e11_json.get("local", {})
    emb = {n: {f"kernel:last|{fam}|{m}": local["models"][n][fam][m]["value"] for fam in FAMS
               for m in ("mknn3", "mknn5", "mknn10", "rsa", "cka")}
           for n in ("nli-roberta-large", "qwen3-embedding-0.6b") if n in local.get("models", {})}
    ceiling = (local.get("ceiling_K_people_vs_K_ref") or {}).get("signed", {}).get("mknn5", {}).get("value")
    other = {n: {"values": struct[n]["values"], "n_params_loaded": struct[n]["n_params_loaded"]}
             for n in OTHER_BASES if struct[n]["values"]}
    status = {
        "kernels_hidden_states": "есть" if any(struct[b]["values"] for _, b, _ in T5_LADDER) else
        "ждёт данных: в e11-platonic-kernel.json нет `hidden_states` (нужны work/e11/hs-*.npz и `e11_platonic_kernel.py analyze`)",
        "kernels_bootstrap": "есть" if any(struct[b]["draws"] for _, b, _ in T5_LADDER) else "нет файлов work/e11/hs-*.npz",
        "kernels_R5": {m: (struct[f"R5:{m}"].get("source") or struct[f"R5:{m}"].get("source_note") or "нет данных")
                       for m in R5_MODELS},
        "T5_behaviour": {n: ("есть, с бутстрэпом людей" if v.get("draws") else "есть, без индивидуальных данных")
                         for n, v in t5b.items()},
        "R5_behaviour": (f"{conf_path.name}: " + ", ".join(r5b)) if r5b else "нет данных (нет adapter-identity-confirm5-*.json с R5)",
        "confirm5_files_scanned": conf_scan}
    point_table = []
    for s, b, r in T5_LADDER:
        tb = t5b.get(r, {})
        point_table.append({"id": s, "series": "T5", "family": "Qwen", "size_params": sizes.get(s),
                            "size_source": sizes_src.get(s), "kernel": b, "behaviour": r,
                            "kernel_values": {k: v for k, v in struct[b]["values"].items() if not k.startswith("_")},
                            "adapter_kernel_values": {k: v for k, v in struct[r]["values"].items() if not k.startswith("_")},
                            "kernel_source": struct[b]["source"], "n_params_loaded": struct[b]["n_params_loaded"],
                            "behaviour_values": tb.get("values"), "ci95_stored": tb.get("ci95_stored"),
                            "n_people": tb.get("n_people"), "gate_passed": tb.get("gate_passed"),
                            "P4_C_tilde_bar_same_people": tb.get("P4_C_tilde_bar_same_people"),
                            "C_tilde_bar_ratio_to_P4": (tb["values"]["C_tilde_bar"] / tb["P4_C_tilde_bar_same_people"])
                            if tb else None,
                            "kernel_mknn5_share_of_ceiling": (struct[b]["values"].get(PRIMARY_KERNEL) / ceiling)
                            if (ceiling and struct[b]["values"].get(PRIMARY_KERNEL) is not None) else None})
    for m in R5_MODELS:
        nm = f"R5:{m}"
        rb = r5b.get(nm, {})
        point_table.append({"id": m, "series": "R5", "family": family_of(m), "size_params": sizes.get(m),
                            "size_source": sizes_src.get(m), "kernel": nm, "behaviour": nm if rb else None,
                            "kernel_values": {k: v for k, v in struct[nm]["values"].items() if not k.startswith("_")},
                            "kernel_source": struct[nm].get("source") or struct[nm].get("source_note"),
                            "behaviour_values": rb.get("values"), "ci95_stored": rb.get("ci95_stored"),
                            "n_people": rb.get("n_people"), "gate_passed": rb.get("gate_passed"),
                            "C_tilde_bar_ratio_to_P4": rb.get("C_tilde_bar_ratio_to_P4"),
                            "kernel_mknn5_share_of_ceiling": (struct[nm]["values"].get(PRIMARY_KERNEL) / ceiling)
                            if (ceiling and struct[nm]["values"].get(PRIMARY_KERNEL) is not None) else None})
    return {
        "experiment": "H17 PRH против позиции LeCun: структура или уровень растёт с масштабом",
        "plan": ["input/ideas/text-vs-cohort-plan-v3.12.md (H17)", "input/ideas/text-vs-cohort-plan-v3.16.md (п. 1, 2)",
                 "input/ideas/text-vs-cohort-plan-v3.8.md (E11)", "input/ideas/text-vs-cohort-plan-v3.10.md (H14, H15)"],
        "status": "описательно (v3.12); T5 и E11 — открытый IPIP‑4 / IPIP‑1 (разведка); вердиктов нет",
        "generated": time.strftime("%Y-%m-%d %H:%M:%S"), "script_sha256": sha256_file(__file__),
        "inputs_sha256": {"e11_json": e11_json.get("_sha256"), "t5_json": t5_json.get("_sha256"),
                          "confirm5_json": None if conf is None else conf.get("_sha256"),
                          "confirm5_py": sha256_file(CONFIRM5_PY)},
        "confirm5_file": None if conf_path is None else conf_path.name,
        "seeds": {"K_ref_people_bootstrap": SEED_KREF, "T5_people_bootstrap": SEED_PEOPLE,
                  "S1_item_bootstrap": SEED_IBOOT},
        "sensitivity_S1": "бутстрэп пунктов для ρ по ядрам (1 000, зерно 5151 как E11c): не часть правила v3.12; "
                          "добавлен до чисел H17, т. к. бутстрэп людей K_ref держит ядра моделей фиксированными",
        "draws": {"K_ref_people_bootstrap": b_kref, "T5_people_bootstrap": b_people},
        "reading_rule": {k: v for k, v in OUTCOME_TEXT.items() if k != "na"},
        "operational_choices": {
            "D1": "значимость: бутстрэп людей (95 % ИИ ρ без 0), если у всех точек есть индивидуальные данные; иначе точная перестановка по точкам, p < 0,05; при n = 4 min p = 0,083",
            "D2": "основная мера ядра: последний слой, среднее по токенам, знаковое семейство, mutual‑kNN k = 5",
            "D3": "две меры структуры (ядро, C̃̄) читаются с L по отдельности; при расхождении — «структура расходится»",
            "D4": "L: T5 — same‑people (T6), R5 — R7‑буквальный (как H15 confirm5); объединённый ряд — R7‑буквальный; ИИ C̃̄ — бутстрэп влияния людей",
            "D5": "T5: default_rng(42) по n, как в adapter_identity_t5_analyze; ядра: ресэмплы K_ref E11 (4242)"},
        "sizes": sizes, "sizes_source": sizes_src, "kernel_ceiling_mknn5_signed": ceiling,
        "status_of_inputs": status, "points": point_table, "series": series,
        "embeddings_without_size_ladder": {
            "note": "эмбеддинговые модели не входят в ряд LLM‑X и в ρ: размер не из confirm5, цель обучения иная",
            "models": emb},
        "other_bases_outside_ladder": other,
        "checks": checks, "checks_all_ok": all(bool(v) for v in checks.values()),
        "author_prediction": "(ii): структура растёт, уровень — нет (v3.12)",
        "caveat_small_n": "4 точки в ряду T5 и 4 в R5: вывод описательный; бутстрэп людей отражает точность точек, "
                          "а не выборку моделей; перестановочный p при n = 4 не опускается ниже 0,083",
        "seconds": round(time.time() - t0, 1)}


# ---- outputs ------------------------------------------------------------------------------------------------------

def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items() if k not in ("draws", "item_draws")}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def f(x, d=4):
    if x is None:
        return "—"
    return f"{x:.{d}f}".replace(".", ",").replace("-", "−")


def ci(c, d=4):
    return "—" if not c else f"[{f(c[0], d)}; {f(c[1], d)}]"


def test_row(label, t):
    label = label.replace("|", " · ")          # a bare | would split the markdown cell
    if t is None:
        return f"| {label} | — | — | — | — | — | нет данных | — |"
    if t.get("rho") is None:
        return f"| {label} | {t['n']} | — | — | — | — | {t.get('note', 'нет данных')} | — |"
    sig = {"+": "да, > 0", "-": "да, < 0", "0": "нет"}[t["direction"]]
    if t.get("boot_ci95"):
        sig += f" (ρ>0 в {f(100 * t['boot_share_rho_gt0'], 1)} %, ρ<0 в {f(100 * t['boot_share_rho_lt0'], 1)} % выборок)"
    return (f"| {label} | {t['n']} | {f(t['rho'], 3)} | {ci(t.get('boot_ci95'), 3)} | {f(t.get('perm_p_two_sided'), 3)} | "
            f"{sig} | {t['method']}{'; ' + t['note'] if t.get('note') else ''} | {ci(t.get('S1_item_boot_ci95'), 3)} |")


def render_md(r):
    L = ["---", 'title: "H17 — PRH против позиции LeCun: что растёт с масштабом — структура или уровень"',
         "type: analysis", "status: draft", "author: llm", f"created: {r['generated'][:10]}",
         "plan: [text-vs-cohort-plan-v3.12, text-vs-cohort-plan-v3.16]", "---", "",
         "# H17: структура против уровня по размеру модели", "",
         f"Статус: {r['status']}. Скрипт `h17_prh_vs_lecun.py` (sha256 {r['script_sha256'][:12]}…), {r['generated']}.", "",
         "**Правило чтения (v3.12, формулировка v3.16; записано заранее).** Спирмен ρ между log(числа параметров) и "
         "мерой; «значим» — на 5 %.", ""]
    for k in ("i", "ii", "iii", "out"):
        L.append(f"- {r['reading_rule'][k]}")
    L += ["", f"**Оговорка.** {r['caveat_small_n']}.", "", "## Что посчитано и что ждёт данных", ""]
    st = r["status_of_inputs"]
    L.append(f"- Ядра скрытых состояний (E11a): {st['kernels_hidden_states']}.")
    L.append(f"- Бутстрэп людей K_ref для ядер: {st['kernels_bootstrap']}.")
    L.append("- Ядра R5 (оценки пар): " + "; ".join(f"{m} — {v}" for m, v in st["kernels_R5"].items()) + ".")
    L.append("- Поведение T5 (C̃̄, L): " + "; ".join(f"{m} — {v}" for m, v in st["T5_behaviour"].items()) + ".")
    L.append(f"- Поведение R5 (C̃̄, L): {st['R5_behaviour']}.")
    L += ["", "## Точки", "",
          "| точка | семейство | параметров, млрд | ядро (k=5, посл., знак.) | доля потолка ядра | C̃̄ | ИИ C̃̄ (разложение) | C̃̄/C̃̄(P4) | L | ИИ L | N людей |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for p in r["points"]:
        bv = p.get("behaviour_values") or {}
        cs = p.get("ci95_stored") or {}
        L.append(f"| {p['id']} | {p['family']} | {f(p['size_params'] / 1e9, 2) if p['size_params'] else '—'} | "
                 f"{f(p['kernel_values'].get(PRIMARY_KERNEL), 3)} | {f(p.get('kernel_mknn5_share_of_ceiling'), 3)} | "
                 f"{f(bv.get('C_tilde_bar'))} | {ci(cs.get('C_tilde_bar_decomposition') or cs.get('C_tilde_bar'))} | "
                 f"{f(p.get('C_tilde_bar_ratio_to_P4'), 3)} | {f(bv.get('L'), 5)} | {ci(cs.get('L'), 5)} | "
                 f"{p.get('n_people') or '—'} |")
    L += ["", f"Потолок ядра (K_people 2 000 чел. против K_ref, mutual‑kNN k = 5, знак.): {f(r['kernel_ceiling_mknn5_signed'], 3)}. "
          "Ядро T5 — базовой модели (v3.12: «базы для ядер»); C̃̄ и L — адаптера T5‑real. 27B — на своих 800 людях.", ""]
    for sname, title in (("T5", "Ряд T5 (основной)"), ("R5", "Ряд R5"), ("T5-adapter-kernel", "Ряд T5, ядро адаптера (описательно)"),
                         ("pooled", "Объединённый ряд T5 + R5 (описательно)")):
        s = r["series"][sname]
        L += [f"## {title}", "", "| мера | n | ρ | 95 % ИИ ρ (бутстрэп людей) | p перестановок | значим | метод | S1: 95 % ИИ ρ (бутстрэп пунктов) |",
              "|---|---|---|---|---|---|---|---|"]
        order = ["C_tilde_bar", "C_tilde_single", PRIMARY_KERNEL] + [k for k in kernel_keys() if k != PRIMARY_KERNEL]
        shown = [k for k in order if k in s["tests"]]
        for k in shown:
            t = s["tests"][k]
            if k.startswith("kernel:") and k != PRIMARY_KERNEL and t.get("rho") is None and t["n"] == 0:
                continue
            lab = {"C_tilde_bar": "C̃̄ (среднее по 50 разбиениям)", "C_tilde_single": "C̃ (одно разбиение 8149)"}.get(k)
            L.append(test_row(lab or (k.replace("kernel:", "ядро ") + (" (основная)" if k == PRIMARY_KERNEL else "")), t))
        L.append(test_row("L (уровень)", s["tests"]["L"]))
        if "level_alt" in s:
            L.append(test_row("L, R7‑буквальный (чувствительность)", s["level_alt"]))
        L += ["", "**Чтение:**", ""]
        for k, rd in s["readings"].items():
            L.append(f"- {k.replace('C_tilde_bar', 'C̃̄').replace('kernel:', 'ядро ').replace('|', ' · ')}: {rd['text']}")
        ov = s["overall"]
        L.append((f"- **Итог ряда:** {ov['text']}" + (f" ({ov['note']})" if ov.get("note") else ""))
                 .replace("C_tilde_bar", "C̃̄").replace("kernel:", "ядро ").replace("|", " · "))
        if s.get("note"):
            L.append(f"- {s['note']}")
        L.append("")
    emb = r["embeddings_without_size_ladder"]
    L += ["## Ядра без размерной лестницы", "", emb["note"] + ".", "", "| модель | mknn3 | mknn5 | mknn10 | RSA | CKA |",
          "|---|---|---|---|---|---|"]
    for n, v in emb["models"].items():
        L.append(f"| {n} | " + " | ".join(f(v.get(f"kernel:last|signed|{m}"), 3) for m in ("mknn3", "mknn5", "mknn10", "rsa", "cka")) + " |")
    for n, v in r["other_bases_outside_ladder"].items():
        L.append(f"| {n} (база вне ряда) | " + " | ".join(f(v["values"].get(f"kernel:last|signed|{m}"), 3)
                                                      for m in ("mknn3", "mknn5", "mknn10", "rsa", "cka")) + " |")
    L += ["", "## Операционные решения вне v3.12/v3.16 (в журнал)", ""]
    for k, v in r["operational_choices"].items():
        L.append(f"- {k}: {v}")
    bad = [k for k, v in r["checks"].items() if not v]
    L += ["", f"## Самопроверки: {len(r['checks'])} шт., все пройдены: {'да' if r['checks_all_ok'] else 'нет — ' + ', '.join(bad)}", "",
          f"Прогноз автора (v3.12): {r['author_prediction']}.", ""]
    return "\n".join(L)


def figure(r, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, ink2, grid = "#191919", "#666666", "#e6e6e6"
    colors = {"Qwen": "#257de0", "DeepSeek": "#f47230", "GLM": "#00b894", "Gemma": "#f2a600"}
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), constrained_layout=True)
    pts = [p for p in r["points"] if p["size_params"]]

    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
    xs_all = [p["size_params"] / 1e9 for p in pts]
    xlim = (min(xs_all) / 1.3, max(xs_all) * 1.3)
    ticks = [t for t in (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000) if xlim[0] <= t <= xlim[1]]

    def style(ax):
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.set_xlim(*xlim)
        ax.grid(axis="y", color=grid, lw=0.8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(colors=ink2)
        ax.set_xlabel("параметров, млрд (лог. шкала)", color=ink)

    ax = axes[0]
    for meas, key, marker, fill, lab in (("C~bar / C~bar(P4)", "C_tilde_bar_ratio_to_P4", "o", True,
                                          r"поведение: $\bar{\tilde{C}}$ / $\bar{\tilde{C}}$(P4 на тех же людях)"),
                                         ("ядро / потолок", "kernel_mknn5_share_of_ceiling", "s", False,
                                          "ядро: mutual‑kNN k=5 / потолок K_people")):
        for series in ("T5", "R5"):
            sp = [p for p in pts if p["series"] == series and p.get(key) is not None]
            if not sp:
                continue
            xs = [p["size_params"] / 1e9 for p in sp]
            ys = [p[key] for p in sp]
            if series == "T5" and len(sp) > 1:
                ax.plot(xs, ys, color=colors["Qwen"], lw=2, ls="-" if fill else "--", zorder=2)
            for p, x, y in zip(sp, xs, ys):
                c = colors.get(p["family"], ink2)
                ax.scatter([x], [y], s=70, marker=marker, facecolor=c if fill else "white", edgecolor=c,
                           linewidth=2, zorder=3)
        ax.scatter([], [], s=70, marker=marker, facecolor=ink2 if fill else "white", edgecolor=ink2, linewidth=2, label=lab)
    ax.set_ylim(bottom=0)
    ax.set_ylabel("доля человеческого эталона", color=ink)
    t5 = r["series"]["T5"]["tests"]
    ttl = "Структура: " + ", ".join(
        f"ρ({nm}) = {f(t5[k]['rho'], 2)}" for nm, k in ((r"$\bar{\tilde{C}}$", "C_tilde_bar"), ("ядро", PRIMARY_KERNEL))
        if t5.get(k, {}).get("rho") is not None) + " (T5)"
    ax.set_title(ttl, color=ink, fontsize=10.5)
    style(ax)
    ax.legend(frameon=False, fontsize=8, loc="lower right")

    ax = axes[1]
    ax.axhline(0, color=ink2, lw=1, ls=":")
    for series in ("T5", "R5"):
        sp = [p for p in pts if p["series"] == series and (p.get("behaviour_values") or {}).get("L") is not None]
        if not sp:
            continue
        xs = np.array([p["size_params"] / 1e9 for p in sp])
        ys = np.array([p["behaviour_values"]["L"] for p in sp])
        cis = [(p.get("ci95_stored") or {}).get("L") for p in sp]
        if series == "T5" and len(sp) > 1:
            ax.plot(xs, ys, color=colors["Qwen"], lw=2, zorder=2)
        for p, x, y, c_ in zip(sp, xs, ys, cis):
            c = colors.get(p["family"], ink2)
            if c_:
                ax.plot([x, x], c_, color=c, lw=2, zorder=2)
            ax.scatter([x], [y], s=70, marker="o" if series == "T5" else "D", color=c, edgecolor="white",
                       linewidth=1.5, zorder=3)
    lt = r["series"]["T5"]["tests"]["L"]
    ax.set_title(f"Уровень: L (ошибка уровня), ρ(L) = {f(lt.get('rho'), 2)} (T5)", color=ink, fontsize=10.5)
    ax.set_ylabel("L = MSE(X) − MSE(X со сдвигом к средним)", color=ink)
    style(ax)
    fams = sorted({p["family"] for p in pts if (p.get("behaviour_values") or p.get("kernel_values"))})
    for fam in fams:
        axes[1].scatter([], [], s=70, color=colors.get(fam, ink2), label=fam)
    axes[1].scatter([], [], s=70, marker="o", color=ink2, label="T5: адаптер на людях (ядро — база)")
    axes[1].scatter([], [], s=70, marker="D", color=ink2, label="R5: промпт")
    axes[1].legend(frameon=False, fontsize=8, loc="best")
    fig.suptitle("H17: структура и уровень против размера модели (точки по семействам; вертикальные отрезки — 95 % ИИ)",
                 color=ink, fontsize=11.5)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def write_outputs(result, out_json, out_md, fig_path):
    Path(out_json).write_text(json.dumps(jsonable(result), ensure_ascii=False, indent=1))
    Path(out_md).write_text(render_md(result))
    figure(result, Path(fig_path))


def load_json_with_sha(path):
    p = Path(path)
    d = json.loads(p.read_text())
    d["_sha256"] = sha256_file(p)
    return d


def cmd_run(args):
    e11_json = load_json_with_sha(args.e11_json)
    t5_json = load_json_with_sha(args.t5_json)
    (conf_path, conf), scan = find_confirm5(args.confirm5)
    if conf is not None:
        conf["_sha256"] = sha256_file(conf_path)
    train, test, *_ = e11.load_people()
    names = [r for _, _, r in T5_LADDER if r in t5_json.get("models", {})]
    arrays, a_checks = t5_person_arrays(t5_json, names)
    res = analyse(e11_json, t5_json, conf, conf_path, scan, (train, test), arrays, a_checks, args.hs_dir,
                  args.b_kref, args.b_people)
    write_outputs(res, args.out_json, args.out_md, args.fig)
    s = res["series"]
    print(json.dumps({k: s[k]["overall"] for k in s}, ensure_ascii=False, indent=1))
    print("checks_all_ok:", res["checks_all_ok"], f"({len(res['checks'])})", f"{res['seconds']}s")


# ---- selftest on synthetic data ------------------------------------------------------------------------------------

def synth_people(rng, n_train=2000, n_test=1600):
    lam = np.zeros((50, 5))
    for d in range(5):
        lam[10 * d:10 * d + 10, d] = rng.uniform(0.5, 0.9, 10) * rng.choice([-1, 1], 10)
    lam += rng.normal(0, 0.08, lam.shape)

    def draw(n):
        return rng.normal(size=(n, 5)) @ lam.T + rng.normal(0, 0.7, (n, 50))
    return draw(n_train), draw(n_test), lam


def synth_scenario(name, out_dir, rng):
    """Writes fake hs-*.npz / r5-pairs into out_dir/e11 and returns the in-memory inputs of `analyse`."""
    train, test, lam = synth_people(rng)
    hs_dir = Path(out_dir) / name / "e11"
    hs_dir.mkdir(parents=True, exist_ok=True)
    signal = {"prh": (0.15, 0.35, 0.6, 0.9), "lecun": (0.15, 0.35, 0.6, 0.9), "ceiling": (0.4, 0.4, 0.4, 0.4)}[name]
    level = {"prh": (0.30, 0.20, 0.10, 0.02), "lecun": (0.10, 0.10, 0.10, 0.10), "ceiling": (0.10, 0.10, 0.10, 0.10)}[name]
    c_bar = {"prh": (0.02, 0.04, 0.06, 0.08), "lecun": (0.02, 0.04, 0.06, 0.08), "ceiling": (0.05, 0.05, 0.05, 0.05)}[name]
    noise_feat = rng.normal(size=(50, 256))
    for (size, base, real), w in zip(T5_LADDER, signal):
        for nm, ww in ((base, w), (real, min(1.0, w + (0.05 if name != "ceiling" else 0.0)))):
            jitter = 0.0 if name == "ceiling" else 1.0       # ceiling: identical kernels at every size
            feat = np.hstack([ww * 3 * lam, (1 - ww) * noise_feat + jitter * rng.normal(0, 0.05, noise_feat.shape)])
            layers = np.array([0, 2, 4])
            mean = np.stack([rng.normal(size=feat.shape), feat + jitter * rng.normal(0, 0.1, feat.shape), feat])
            meta = {"name": nm, "base": f"/m/{base[5:]}", "adapter": None if nm == base else f"/a/{nm}",
                    "n_params": int(1e9 * float(size.split("-")[1][:-1])), "n_layers": 4, "mid_index": 2,
                    "hidden_size": feat.shape[1], "layers_kept": layers.tolist(), "pooling": "mean",
                    "statements_sha256": "synthetic", "adapter_check": None}
            np.savez(hs_dir / f"hs-{nm}.npz", mean=mean.astype(np.float16), last_tok=mean.astype(np.float16),
                     layers=layers, meta=np.array(json.dumps(meta)))
    k_true = lam @ lam.T
    d = np.sqrt(np.diag(k_true) + 0.49)
    k_true = k_true / np.outer(d, d)
    r5_sig = {"prh": (0.3, 0.5, 0.7, 0.9), "lecun": (0.3, 0.5, 0.7, 0.9), "ceiling": (0.5, 0.5, 0.5, 0.5)}[name]
    for model, w in zip(R5_MODELS, r5_sig):         # R5_MODELS is ordered by size (31B < 291B < 403B < 753B)
        with open(hs_dir / f"r5-pairs-{model}.jsonl", "w") as fh:
            for i, j in e11.pairs_list():
                r = float(np.clip(w * k_true[i, j] + (1 - w) * rng.normal(0, 0.3), -1, 1))
                fh.write(json.dumps({"key": f"{model}|{i}|{j}", "probs": [r]}) + "\n")
    # E11 JSON as `analyze` would write it (point values on the real K_ref of the synthetic people)
    k_ref = e11.corr_kernel(test)[0]
    k_people = e11.corr_kernel(train)[0]
    hs_models = {}
    e11.E11 = hs_dir
    hs = e11.load_hs()
    for nm, rec in hs.items():
        for lay in LAYERS:
            km = e11.hs_kernel(rec, "mean", lay)
            hs_models[f"{nm}|{lay}"] = {fam: {m: {"value": v} for m, v in e11.align(km, k_ref if fam == "signed" else np.abs(k_ref)).items()}
                                        for fam in FAMS}
    for model, rec in e11.load_r5_kernels().items():
        hs_models[f"R5:{model}"] = {fam: {m: {"value": v} for m, v in e11.align(e11.fam(rec["K"], fam, True),
                                                                                k_ref if fam == "signed" else np.abs(k_ref)).items()}
                                    for fam in FAMS}
    ceil = e11.align(k_people, k_ref)
    e11_json = {"_sha256": "synthetic", "hidden_states": {"models": hs_models},
                "local": {"ceiling_K_people_vs_K_ref": {"signed": {m: {"value": v} for m, v in ceil.items()}},
                          "models": {"nli-roberta-large": hs_models["base-Qwen3.5-2B|last"]}}}
    # T5 JSON + per-person arrays
    t5_json = {"_sha256": "synthetic", "models": {}, "references": {
        "n1600": {"P4_item_ridge": {"C_tilde_bar": {"mean": 0.094}}},
        "n800": {"P4_item_ridge": {"C_tilde_bar": {"mean": 0.092}}}}}
    arrays = {}
    for (size, base, real), cb, lv in zip(T5_LADDER, c_bar, level):
        n = 800 if size == "t5-27b" else 1600
        k = 1.3
        psi = rng.normal(cb / k, 0.15, n)
        l_same = rng.normal(lv, 0.05 if name != "prh" else 0.02, n)
        l_lit = l_same + rng.normal(0, 0.005, n)
        arrays[real] = {"n": n, "psi": psi, "L_same": l_same, "L_literal": l_lit}
        pd = people_draws(n)
        q = lambda x: np.quantile(boot_means(x, pd), [.025, .975]).tolist()  # noqa: E731
        t5_json["models"][real] = {
            "info": {"gate": {"passed": True}, "probs_sha256": "synthetic"},
            "metrics": {"n_people": n, "k_scale": k, "C_tilde": {"mean": k * psi.mean()},
                        "C_tilde_bar": {"mean": k * psi.mean(), "ci95": [k * x for x in q(psi)],
                                        "ci95_influence": [k * x for x in q(psi)]},
                        "L_D": {"same_people_0_399": {"L_level": {"mean": l_same.mean(), "ci95": q(l_same)}},
                                "r7_literal_P1_2000": {"L_level": {"mean": l_lit.mean(), "ci95": q(l_lit)}}}}}
    # confirm5-like JSON for R5 (no individual data -> permutation path)
    conf = {"_sha256": "synthetic", "corpus": "ipip4", "generated": "synthetic", "X": {}, "verdicts": {"H15": {"X": {}}}}
    r5_c = {"prh": (0.09, 0.10, 0.11, 0.12), "lecun": (0.09, 0.10, 0.11, 0.12), "ceiling": (0.05,) * 4}[name]
    r5_l = {"prh": (0.015, 0.01, 0.005, 0.0), "lecun": (0.10,) * 4, "ceiling": (0.10,) * 4}[name]
    for model, cb, lv in zip(R5_MODELS, r5_c, r5_l):
        conf["X"][f"R5:{model}"] = {"family": "R5", "n_people": 800, "gate": {"passed": True},
                                    "C_tilde_bar": {"mean": cb, "ci95": [cb - 0.01, cb + 0.01]},
                                    "C_tilde": {"mean": cb},
                                    "L_D": {"literal": {"L_level": {"mean": lv, "ci95": [lv - 0.02, lv + 0.02]}},
                                            "same_people": {"L_level": {"mean": lv}}}}
        conf["verdicts"]["H15"]["X"][f"R5:{model}"] = {"C_tilde_bar_ratio_to_P4": cb / 0.094}
    return dict(e11_json=e11_json, t5_json=t5_json, conf=conf, conf_path=Path(f"synthetic-{name}.json"),
                conf_scan=[], people=(train, test), t5_arrays=arrays, t5_checks={}, hs_dir=hs_dir)


def cmd_selftest(args):
    out_dir = Path(args.out_dir or tempfile.mkdtemp(prefix="h17-selftest-"))
    out_dir.mkdir(parents=True, exist_ok=True)
    expect = {"prh": "i", "lecun": "ii", "ceiling": "iii"}
    summary = {}
    for name, want in expect.items():
        rng = np.random.default_rng(SEED_SELFTEST)
        inp = synth_scenario(name, out_dir, rng)
        res = analyse(**inp, b_kref=args.b_kref, b_people=args.b_people)
        prefix = out_dir / name / "h17"
        write_outputs(res, f"{prefix}.json", f"{prefix}.md", out_dir / name / "h17-structure-vs-level.png")
        t5 = res["series"]["T5"]
        got = {k: v["outcome"] for k, v in t5["readings"].items()}
        r5 = res["series"]["R5"]
        pooled = res["series"]["pooled"]
        summary[name] = {"T5_readings": got, "T5_overall": t5["overall"]["outcome"],
                         "T5_methods": {k: t5["tests"][k]["method"] for k in ("C_tilde_bar", PRIMARY_KERNEL, "L")},
                         "R5_C_tilde_bar_method": r5["tests"]["C_tilde_bar"]["method"],
                         "R5_C_tilde_bar_significant": r5["tests"]["C_tilde_bar"]["significant"],
                         "R5_kernel_method": r5["tests"][PRIMARY_KERNEL]["method"],
                         "pooled_readings": {k: v["outcome"] for k, v in pooled["readings"].items()},
                         "checks_all_ok": res["checks_all_ok"], "n_checks": len(res["checks"])}
        assert res["checks_all_ok"], {k: v for k, v in res["checks"].items() if not v}
        assert all(o == want for o in got.values()), (name, got)
        assert t5["overall"]["outcome"] == want, (name, t5["overall"])
        assert t5["tests"]["C_tilde_bar"]["method"].startswith("бутстрэп"), t5["tests"]["C_tilde_bar"]
        if name != "ceiling":     # ceiling: identical kernels at every size -> rho undefined, direction 0
            assert t5["tests"][PRIMARY_KERNEL]["method"].startswith("бутстрэп"), t5["tests"][PRIMARY_KERNEL]
            assert t5["tests"][PRIMARY_KERNEL]["S1_item_boot_ci95"] is not None
        else:
            assert t5["tests"][PRIMARY_KERNEL]["direction"] == "0"
        assert name == "ceiling" or t5["tests"][PRIMARY_KERNEL.replace("mknn5", "mknn20")]["rho"] is not None
        # R5 has no individual data -> permutation; 4 points can never reach p < 0.05
        assert name == "ceiling" or r5["tests"]["C_tilde_bar"]["method"].startswith("точная перестановка")
        assert r5["tests"]["C_tilde_bar"]["direction"] == "0"
        assert r5["tests"][PRIMARY_KERNEL]["method"].startswith("бутстрэп")
        if name == "prh":   # 8 monotone points: the permutation path can reach significance
            assert pooled["tests"]["C_tilde_bar"]["significant"] is True, pooled["tests"]["C_tilde_bar"]
    # permutation helper: exact p for n = 4 and n = 6
    assert abs(perm_test([1, 2, 3, 4], [1, 2, 3, 4])[0] - 2 / 24) < 1e-12
    assert abs(perm_test(np.arange(6), np.arange(6))[0] - 2 / 720) < 1e-12
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    print(f"selftest OK; outputs in {out_dir}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--e11-json", default=str(E11_JSON))
    r.add_argument("--t5-json", default=str(T5_JSON))
    r.add_argument("--confirm5", default=None, help="explicit adapter-identity-confirm5-*.json (default: newest with R5)")
    r.add_argument("--hs-dir", default=str(HS_DIR))
    r.add_argument("--b-kref", type=int, default=B_KREF)
    r.add_argument("--b-people", type=int, default=B_PEOPLE)
    r.add_argument("--out-json", default=str(OUT_JSON))
    r.add_argument("--out-md", default=str(OUT_MD))
    r.add_argument("--fig", default=str(FIG))
    s = sub.add_parser("selftest")
    s.add_argument("--out-dir", default=None)
    s.add_argument("--b-kref", type=int, default=200)
    s.add_argument("--b-people", type=int, default=B_PEOPLE)
    args = ap.parse_args()
    {"run": cmd_run, "selftest": cmd_selftest}[args.cmd](args)


if __name__ == "__main__":
    main()
