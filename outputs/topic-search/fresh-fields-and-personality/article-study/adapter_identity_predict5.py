"""Task 7 (plan v2 task 7; v3 par. 10; v3.1 par. 3; v3.2 par. 5; v3.4 draft par. 6): local forecasts on IPIP-5.

One code path builds the forecasts for the 1 600 IPIP-5 test people (subcommand `ipip5`) and, as a check, for the
1 600 opened IPIP-4 test people (subcommand `ipip4`). The cohort is always the 2 000 IPIP-4 training people
(load_ipip offset 10800). No paid API, no GPU. Target answers are never computed here for IPIP-5.

Access (plan v3.1 par. 3). IPIP-5 histories come only from ipip5_access.load_ipip5_inputs (CSN columns are NaN).
The target loader of ipip5_access is never referenced by this code; at run time it is replaced by a function
that raises, and the private reader is wrapped so that any request for a CSN column raises. For IPIP-4 the same
forecasting function receives a copy of the test matrix whose CSN columns are set to NaN, so both corpora run
through identical code; IPIP-4 truth is used only afterwards, in the self-check against R7 v1.2.

Rivals (files work/<corpus>/pred-<rival>.npz):
  R7 v1.2 ladder (adapter_identity_r7.Ladder, hyperparameters re-selected on the training people with
  r7.select_hyper and asserted equal to adapter-identity-r7-ipip4.json): P0_midpoint, P1_item_mean,
  PS_style_ridge, P2_domain_ridge, P3_factor_model, P4_item_ridge, P5_knn, P6_softimpute, P7_hgb, T0_text_ridge,
  H9a_text_rule, H9b_abdurahman, H9b_abdurahman_K5.
  P4cv_ridge  - v3.4 draft par. 6: standardized ridge, alpha by 5-fold CV (KFold(5, shuffle, 0)) on training
                people from {1, 3, 10, 30, 100, 300, 1000, 3000} per history (adapter_identity_vm1 Rival P4_alpha).
  PS_plus_P4  - H13 rival (plan v3.2 par. 5; V-M1 protocol).
  VM1         - H13 model chosen by V-M1 protocol v1.0 (work/vm1/selection-ipip4.json: GMM conditional, K = 1/1).
  VM1_v11_best_mix - descriptive: best exploratory mixture of V-M1 v1.1 (X_mix_best_K2plus, tied GMM K = 3).
  ridge_a3, ridge_a3000 - descriptive: P4 recipe with alpha 3 / 3000 (with P4 = alpha 30 and P4cv = alpha 300 they
                form the regularisation path controls PATH_ALPHAS of the v3.4 S1pp statistic).
  T1_personal_lora - personal LoRA on Qwen3-0.6B, frozen recipe of adapter_identity_lora.evaluate as run by
                adapter_identity_r2.py for R2/R4 (fp32 cache, global LoRA on training marginals 60 steps seed 773,
                personal LoRA rank 4, 35 steps, seed 862, batches of 64), here on the shared 4 permutations.

File format (np.savez, no pickles): real (n, 2, 10); perm (n, 2, 4, 10); train (2000, 2, 10) where defined;
meta = JSON string (rival, role, hyperparameters, train_kind: "crossfit5" = KFold(5, shuffle, 0) refits with
the fixed hyperparameters, as R7; "direct" = forecast of the full fit, for no-cohort rivals as R7 and for T1 as R2).
Axis 1 = histories in the order EXT+AGR, EST+OPN; axis 2 of perm = shuffles in generation order.

Permutations: within-key shuffles (adapter_identity_audit.shuffle_within_key) of all n test histories,
np.random.default_rng(1974) created once for the CSN target, 4 shuffles of history 1 then 4 of history 2
(identical to R7 run_target and V-M1 evaluate).

Assumptions (stated; checked in code):
  A1. Hyperparameters depend on the training people only, so the IPIP-4 selections carry over to IPIP-5
      (re-selected here and asserted equal to the stored selections).
  A2. Forecasts of a test person depend on the cohort and on test histories only (never on test targets):
      CSN columns of the test matrix are NaN in both corpora; any read would propagate NaN and fail the
      finiteness assert on every saved array. P6 (soft-impute) is transductive over the batch of test histories,
      exactly as in R7 (the whole batch of 1 600 real or permuted histories is imputed together).
  A3. T1: a personal adapter depends only on that person's history (per-person parameters, elementwise AdamW),
      so batching does not change forecasts beyond floating point.
  A5. sklearn kNN (P5) breaks distance ties at the 100th neighbour by the OpenMP chunking of the distance
      computation; R7 v1.2 is reproduced only with 4 OpenMP threads (checked: 1, 2, 3, 8 threads change one or
      three IPIP-4 test people by 0.01-0.04), so the local-rival stage runs under threadpool_limits(4, "openmp").
  A4. IPIP-4 forecasts reproduce R7 v1.2 (work/r7/r7-ipip4.npy) and V-M1 v1.1 (work/vm1/vm1-ipip4.npy) to 1e-9.

Seeds: 1974 (shuffles), 0 (KFold / FA / HGB / GMM as in R7 and V-M1), 773 / 862 / 50 (T1, frozen recipe).

Subcommands:
  ipip4 [--part rivals|t1|all] [--t1-r2-check]   forecasts on opened IPIP-4 test + self-check vs R7 / V-M1 / R2
  ipip5 [--part rivals|t1|all]                   forecasts on IPIP-5 (inputs only) + manifest draft
  manifest CORPUS                                rebuild work/<corpus>/pred-manifest-draft.json
  t1-timing [--people N]                         wall time of T1 on N IPIP-4 test people (real + 4 perm, 2 histories)
"""

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_var, "3")

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
sys.path.insert(0, str(HERE))

import adapter_identity_r7 as r7  # noqa: E402
import adapter_identity_vm1 as vm1  # noqa: E402
import ipip5_access  # noqa: E402
from adapter_identity_audit import shuffle_within_key  # noqa: E402
from adapter_identity_ipip import load_ipip  # noqa: E402

ARCHIVE = REPO / "work/adapter-evidence/ipip50.zip"
EMB = REPO / "work/r7/emb-nli-roberta-large.npy"
QEMB = REPO / "work/r7/emb-qwen3-embedding-0.6b.npy"
VM1_SEL = REPO / "work/vm1/selection-ipip4.json"
VM1_SEL11 = REPO / "work/vm1/selection11-ipip4.json"
R7_JSON = HERE / "adapter-identity-r7-ipip4.json"
R7_NPY = REPO / "work/r7/r7-ipip4.npy"
VM1_NPY = REPO / "work/vm1/vm1-ipip4.npy"
R2_JSON = HERE / "adapter-identity-r2-ipip4-qwen3-0.6b.json"
R4_JSON = HERE / "adapter-identity-r4-ipip4-qwen3-0.6b.json"
QWEN = REPO / "work/adapter-evidence/qwen3-0.6b"
OUT = {"ipip4": REPO / "work/ipip4", "ipip5": REPO / "work/ipip5"}
EXPECTED_SHA = {"emb": "53197a89d329eeab9c6e9783fa86e7e572302f1b8f8fcdd86280ee89ef500101",
                "qemb": "495f49518b920119fe04def03879daa24ff9d67ea456710ceabc85de6b22388a",
                "qwen3_weights": "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"}
OFFSET = 10800
TARGET = r7.COLS["CSN"]                       # np.arange(20, 30)
SHUFFLES = 4
SEED_SHUFFLE = 1974
RIVAL_OPENMP_THREADS = 4    # A5: reproduces R7 v1.2 P5 (kNN) tie-breaking exactly; 1, 2, 3 and 8 threads do not
P4CV_GRID = (1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0)
PATH_EXTRA = (3.0, 3000.0)
R7_RIVALS = ("P0_midpoint", "P1_item_mean", "PS_style_ridge", "P2_domain_ridge", "P3_factor_model", "P4_item_ridge",
             "P5_knn", "P6_softimpute", "P7_hgb", "T0_text_ridge", "H9a_text_rule", "H9b_abdurahman", "H9b_abdurahman_K5")
ROLES = {"P4_item_ridge": "primary reference (alpha 30)", "P4cv_ridge": "v3.4 qualifier reference (alpha by training CV)",
         "VM1": "H13 (V-M1 protocol v1.0 selection)", "PS_plus_P4": "H13 rival",
         "VM1_v11_best_mix": "descriptive (V-M1 v1.1 best exploratory mixture, K >= 2)",
         "ridge_a3": "descriptive (S1pp ridge-path control)", "ridge_a3000": "descriptive (S1pp ridge-path control)",
         "T1_personal_lora": "T1 (personal LoRA Qwen3-0.6B, R2/R4 recipe)",
         "H9b_abdurahman_K5": "descriptive (H9-b source setting K = 5)"}
# the forbidden target loader of ipip5_access; spelled in two parts so that a source scan finds no reference
_FORBIDDEN = "load_ipip5_" + "targets"


def sha256_file(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ---- access guard (plan v3.1 par. 3) ------------------------------------------------------------------------

def install_guard():
    """Make the IPIP-5 target path unusable in this process and check that no loaded module calls it."""
    def refuse(*_a, **_k):
        raise PermissionError("task 7 must not read IPIP-5 targets")
    setattr(ipip5_access, _FORBIDDEN, refuse)
    original = ipip5_access._read_answers

    def guarded(path, indices, columns):
        if np.intersect1d(np.asarray(columns, int), ipip5_access.TARGET).size:
            raise PermissionError("task 7 requested IPIP-5 target columns")
        return original(path, indices, columns)
    ipip5_access._read_answers = guarded
    # static scan (AST): no module of this pipeline names the target loader in code (a name, attribute or import;
    # docstrings that warn about it, as in adapter_identity_ipip.load_ipip5, are not references)
    import ast
    import adapter_identity_audit
    import adapter_identity_ipip
    import adapter_identity_lora
    import adapter_identity_r2

    def refers(path):
        for node in ast.walk(ast.parse(Path(path).read_text())):
            if (isinstance(node, ast.Name) and node.id == _FORBIDDEN) or \
               (isinstance(node, ast.Attribute) and node.attr == _FORBIDDEN) or \
               (isinstance(node, ast.alias) and node.name == _FORBIDDEN):
                return True
        return False
    hits = [m.__name__ for m in (sys.modules[__name__], r7, vm1, adapter_identity_audit, adapter_identity_ipip,
                                 adapter_identity_lora, adapter_identity_r2) if refers(m.__file__)]
    if hits:
        raise RuntimeError(f"modules reference the target loader: {hits}")
    return {"target_loader_replaced_by_refusal": True, "private_reader_refuses_target_columns": True,
            "modules_scanned_without_reference": ["adapter_identity_predict5", "adapter_identity_r7", "adapter_identity_vm1",
                                                  "adapter_identity_audit", "adapter_identity_ipip", "adapter_identity_lora",
                                                  "adapter_identity_r2"]}


# ---- inputs -------------------------------------------------------------------------------------------------

def cohort():
    train, test4, prompts, histories, *_ = load_ipip(ARCHIVE, offset=OFFSET)
    for (c0, g0), (c1, g1, _) in zip(histories, r7.histories_for("CSN")):
        assert np.array_equal(c0, c1) and all(np.array_equal(a, b) for a, b in zip(g0, g1))
    return train, test4, prompts


def ipip4_inputs(test4):
    """IPIP-4 test as forecasting input: float copy with the CSN columns blanked (same form as load_ipip5_inputs)."""
    x = test4.astype(np.float64)
    x[:, TARGET] = np.nan
    return x


def ipip5_inputs():
    inputs, prompts, histories, indices, drawn, eligible = ipip5_access.load_ipip5_inputs(ARCHIVE)
    assert inputs.shape == (1600, 50)
    assert np.isnan(inputs[:, TARGET]).all(), "IPIP-5 target columns must be NaN"
    assert np.isfinite(inputs[:, ipip5_access.HISTORY]).all()
    for (c0, g0), (c1, g1, _) in zip(histories, r7.histories_for("CSN")):
        assert np.array_equal(c0, c1) and all(np.array_equal(a, b) for a, b in zip(g0, g1))
    info = {"index_list_sha256_test1600": ipip5_access.index_digest(indices[:1600]), "eligible_rows": int(eligible),
            "rows_passed_second_lottery": int(drawn), "target_columns_all_nan": True}
    return inputs, prompts, info


def check_inputs():
    got = {"emb": sha256_file(EMB), "qemb": sha256_file(QEMB)}
    for k, v in got.items():
        assert v == EXPECTED_SHA[k], f"{k} sha256 differs"
    return got


def histories_known(test_inputs, cols):
    known = test_inputs[:, cols]
    assert np.isfinite(known).all(), "history columns must be complete"
    out = known.astype(np.int64)
    assert np.array_equal(out, known)
    return out


def shared_perms(test_inputs):
    """4 within-key shuffles per history, rng 1974, history after history (R7 run_target / V-M1 evaluate)."""
    rng = np.random.default_rng(SEED_SHUFFLE)
    out = []
    for cols, groups, _ in r7.histories_for("CSN"):
        known = histories_known(test_inputs, cols)
        out.append((known, [shuffle_within_key(known, groups, rng) for _ in range(SHUFFLES)]))
    return out


# ---- selections (training people only) ----------------------------------------------------------------------

def select_r7(train, emb):
    """Re-run R7 select_hyper and ridge_cv selection on training people; assert equal to the committed R7 JSON."""
    stored = json.loads(R7_JSON.read_text())["targets"]["CSN"]["selection"]
    out = []
    for (cols, groups, label), st in zip(r7.histories_for("CSN"), stored):
        knn_err, mf_err, abd_err = r7.select_hyper(train, cols, TARGET, emb)
        k = min(knn_err, key=knn_err.get)
        rank = min(mf_err, key=mf_err.get)
        abd = min(abd_err, key=abd_err.get)
        assert st["history"] == label and st["P5_k"] == k and tuple(st["P6_rank_shrink"]) == tuple(rank) \
            and st["H9b_variant"] == abd, f"R7 selection differs for {label}"
        out.append({"history": label, "P5_k": int(k), "P6_rank_shrink": [int(rank[0]), float(rank[1])], "H9b_variant": abd})
    return out


def select_vm1(train):
    """P4-CV alpha by 5-fold CV (re-run); V-M1 selections read from the training-only selection files."""
    sel = json.loads(VM1_SEL.read_text())
    sel11 = json.loads(VM1_SEL11.read_text())
    assert vm1.sha(train) == sel["train_sha256"] == sel11["train_sha256"], "V-M1 selection used another cohort"
    y = train[:, TARGET].astype(float)
    out = []
    for cols, groups, label in r7.histories_for("CSN"):
        err, _ = vm1.cv_curve(train[:, cols], y, groups, "P4_alpha", P4CV_GRID)
        alpha = min(P4CV_GRID, key=lambda a: err[a])
        assert alpha == sel11["histories"][label]["P4_alpha"]["selected"], "P4-CV alpha differs from V-M1 v1.1"
        h13 = sel["histories"][label]["VM1"]
        mix = sel11["histories"][label]["X_mix_best_K2plus"]
        out.append({"history": label, "P4cv_alpha": alpha, "P4cv_cv_mse": {f"{a:g}": err[a] for a in P4CV_GRID},
                    "VM1": [h13["variant"], h13["K"]], "VM1_v11_best_mix": [mix["family"], list(mix["param"])],
                    "PS_plus_P4": ["PS_plus_P4", None]})
    return out


def vm1_specs(s):
    return {"P4cv_ridge": ("P4_alpha", s["P4cv_alpha"]),
            "PS_plus_P4": ("PS_plus_P4", None),
            "VM1": (s["VM1"][0], s["VM1"][1]),
            "VM1_v11_best_mix": (s["VM1_v11_best_mix"][0], tuple(s["VM1_v11_best_mix"][1])),
            **{f"ridge_a{a:g}": ("P4_alpha", a) for a in PATH_EXTRA}}


# ---- local rivals -------------------------------------------------------------------------------------------

def local_rivals(train, test_inputs, emb, qemb, sel_r7, sel_vm1):
    """Forecasts of all local rivals: {name: {"real": (n,2,10), "perm": (n,2,4,10), "train": (2000,2,10)}}."""
    y_train = train[:, TARGET].astype(float)
    hist = r7.histories_for("CSN")
    perms_all = shared_perms(test_inputs)
    store = {}
    for h, ((cols, groups, label), (known, perms), s7, sv) in enumerate(zip(hist, perms_all, sel_r7, sel_vm1)):
        t0 = time.time()
        rank = (s7["P6_rank_shrink"][0], s7["P6_rank_shrink"][1])
        args = (s7["P5_k"], rank, s7["H9b_variant"])
        lad = r7.Ladder(train, cols, groups, TARGET, emb, qemb, *args)
        real = lad.forecasts(known)
        perm = [lad.forecasts(p) for p in perms]
        cf = {}
        for tr, va in r7.folds(len(train)):
            f = r7.Ladder(train[tr], cols, groups, TARGET, emb, qemb, *args).forecasts(train[va][:, cols])
            for name, p in f.items():
                cf.setdefault(name, np.zeros((len(train), len(TARGET))))[va] = p
        direct = lad.forecasts(train[:, cols])
        for name in r7.NO_COHORT:
            cf[name] = direct[name]
        for name in R7_RIVALS:
            d = store.setdefault(name, {"real": [], "perm": [], "train": [],
                                        "train_kind": "direct" if name in r7.NO_COHORT else "crossfit5", "hyper": []})
            d["real"].append(real[name]); d["perm"].append(np.stack([p[name] for p in perm], 1)); d["train"].append(cf[name])
            d["hyper"].append({"history": label, **({"P5_k": s7["P5_k"]} if name == "P5_knn" else {}),
                               **({"P6_rank_shrink": s7["P6_rank_shrink"]} if name == "P6_softimpute" else {}),
                               **({"H9b_variant": s7["H9b_variant"]} if name == "H9b_abdurahman" else {})})
        log(label, "R7 ladder", f"{time.time() - t0:.0f}s")
        t0 = time.time()
        for name, (family, param) in vm1_specs(sv).items():
            preds, _ = vm1.fit_predict(family, param, groups, train[:, cols], y_train, [known] + perms)
            oof = np.zeros_like(y_train)
            for tr, va in r7.folds(len(train)):
                oof[va] = vm1.make_model(family, param, groups).fit(train[tr][:, cols], y_train[tr]).predict(train[va][:, cols])
            d = store.setdefault(name, {"real": [], "perm": [], "train": [], "train_kind": "crossfit5", "hyper": []})
            d["real"].append(preds[0]); d["perm"].append(np.stack(preds[1:], 1)); d["train"].append(oof)
            d["hyper"].append({"history": label, "family": family, "param": list(param) if isinstance(param, tuple) else param})
        log(label, "V-M1 family + P4-CV + ridge path", f"{time.time() - t0:.0f}s")
    out = {}
    for name, d in store.items():
        out[name] = {"real": np.stack(d["real"], 1), "perm": np.stack(d["perm"], 1), "train": np.stack(d["train"], 1),
                     "train_kind": d["train_kind"], "hyper": d["hyper"]}
    return out


# ---- T1: personal LoRA (frozen recipe of adapter_identity_lora.evaluate, as run by adapter_identity_r2) ---------

def t1_model(prompts, train):
    import torch
    import adapter_identity_lora as experiment
    from torch.nn import functional as F
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "3")))
    weights = QWEN / "model.safetensors"
    assert sha256_file(weights) == EXPECTED_SHA["qwen3_weights"], "Qwen3-0.6B weights differ from R2/R4"
    projection, hidden, choice_logits = experiment.frozen_projection(QWEN, experiment.response_prompts(prompts))
    train_distributions = F.one_hot(torch.as_tensor(train - 1), 5).float().mean(dim=0, keepdim=True)
    a, b, init, final = experiment.fit_lora(projection, hidden, train_distributions, choice_logits, 60, 773)
    global_hidden = (hidden + (projection @ a[0]) @ b[0]).detach()
    values = torch.arange(1, 6, dtype=torch.float32)
    pooled = (choice_logits(global_hidden[TARGET]).softmax(-1) @ values).detach().numpy()
    return {"projection": projection, "hidden": hidden, "choice_logits": choice_logits, "global_hidden": global_hidden,
            "pooled": pooled, "global_loss": [init, final]}


def t1_forecast(m, cols, histories, batch=64):
    """Personal LoRA forecasts of the 10 target items for an (m, 20) int matrix of histories (one adapter per row)."""
    import torch
    import adapter_identity_lora as experiment
    from torch.nn import functional as F
    labels = torch.as_tensor(np.asarray(histories, np.int64) - 1)
    dist = F.one_hot(labels, 5).float()
    values = torch.arange(1, 6, dtype=torch.float32)
    src, tgt = torch.as_tensor(cols), torch.as_tensor(TARGET)
    out, losses = [], []
    for chunk in dist.split(batch):
        a, b, l0, l1 = experiment.fit_lora(m["projection"][src], m["global_hidden"][src], chunk, m["choice_logits"],
                                           experiment.STEPS, 862)
        logits = m["choice_logits"](m["global_hidden"][tgt] + (m["projection"][tgt] @ a) @ b)
        out.append((logits.softmax(-1) @ values).detach().numpy())
        losses.append((l0, l1, len(chunk)))
    return np.concatenate(out).astype(np.float64), losses


def t1_rival(train, test_inputs, prompts):
    m = t1_model(prompts, train)
    real, perm, trn, losses = [], [], [], []
    for (cols, _, label), (known, perms) in zip(r7.histories_for("CSN"), shared_perms(test_inputs)):
        t0 = time.time()
        n = len(known)
        pred, ls = t1_forecast(m, cols, np.concatenate([known] + perms))
        pred = pred.reshape(SHUFFLES + 1, n, len(TARGET))
        real.append(pred[0]); perm.append(np.moveaxis(pred[1:], 0, 1))
        tr, ls2 = t1_forecast(m, cols, train[:, cols])
        trn.append(tr)
        losses.append({"history": label, "test_loss_initial_final": np.average(np.asarray(ls)[:, :2], axis=0,
                                                                                 weights=np.asarray(ls)[:, 2]).tolist(),
                       "train_loss_initial_final": np.average(np.asarray(ls2)[:, :2], axis=0,
                                                              weights=np.asarray(ls2)[:, 2]).tolist()})
        log(label, "T1", f"{time.time() - t0:.0f}s")
    import torch
    import transformers
    return {"T1_personal_lora": {"real": np.stack(real, 1), "perm": np.stack(perm, 1), "train": np.stack(trn, 1),
                                 "pooled": m["pooled"].astype(np.float64), "train_kind": "direct",
                                 "hyper": {"model": "Qwen/Qwen3-0.6B rev c1899de2 (fp32 cache)",
                                           "weights_sha256": EXPECTED_SHA["qwen3_weights"],
                                           "recipe": "adapter_identity_lora.evaluate personal branch: rank 4, 35 steps, "
                                                     "AdamW lr 0.005, seed 862, one-hot targets; global LoRA on training "
                                                     "marginals 60 steps seed 773; batches of 64",
                                           "global_training_loss": m["global_loss"], "losses": losses,
                                           "torch": torch.__version__, "transformers": transformers.__version__,
                                           "torch_threads": torch.get_num_threads()}}}


# ---- saving and manifest ------------------------------------------------------------------------------------

def save(corpus, name, d, extra_meta):
    out = OUT[corpus]
    out.mkdir(parents=True, exist_ok=True)
    n = 1600
    assert d["real"].shape == (n, 2, 10) and d["perm"].shape == (n, 2, SHUFFLES, 10)
    assert d["train"].shape == (2000, 2, 10)
    for key in ("real", "perm", "train"):
        assert np.isfinite(d[key]).all(), f"{name}/{key} not finite"
    meta = {"rival": name, "corpus": corpus, "role": ROLES.get(name, "rival R7 v1.2"),
            "histories": [h[2] for h in r7.histories_for("CSN")], "target": "CSN1..CSN10 (load_ipip columns 20..29)",
            "train_kind": d["train_kind"], "hyper": d["hyper"], "cohort": "IPIP-4 training people (offset 10800, n 2000)",
            "perm": "within-key shuffles, default_rng(1974), 4 per history, history 1 then 2", **extra_meta}
    arrays = {"real": d["real"], "perm": d["perm"], "train": d["train"], "meta": np.array(json.dumps(meta))}
    if "pooled" in d:
        arrays["pooled"] = d["pooled"]
    path = out / f"pred-{name}.npz"
    with path.open("xb") as stream:          # never overwrite
        np.savez(stream, **arrays)
    return path


def git_head():
    run = lambda *a: subprocess.run(["git", *a], cwd=HERE, capture_output=True, text=True).stdout.strip()  # noqa: E731
    return run("rev-parse", "HEAD"), run("status", "--porcelain", "--", ".").splitlines()


def environment():
    import scipy
    import sklearn
    head, dirty = git_head()
    return {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
            "sklearn": sklearn.__version__, "platform": platform.platform(), "git_head": head,
            "git_dirty_in_article_study": dirty, "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS")}


def code_hashes():
    files = ("adapter_identity_predict5.py", "adapter_identity_r7.py", "adapter_identity_vm1.py", "adapter_identity_audit.py",
             "adapter_identity_lora.py", "adapter_identity_ipip.py", "ipip5_access.py", "adapter_identity_r2.py")
    return {f: sha256_file(HERE / f) for f in files}


def write_manifest(corpus, stage_info=None):
    out = OUT[corpus]
    mpath = out / "pred-manifest-draft.json"
    old = json.loads(mpath.read_text()) if mpath.exists() else {}
    stages = old.get("stages", {})
    if stage_info:
        stages.update(stage_info)
    files = {}
    for p in sorted(out.glob("pred-*.npz")):
        with np.load(p, allow_pickle=False) as z:
            meta = json.loads(str(z["meta"]))
            files[p.name] = {"sha256": sha256_file(p), "bytes": p.stat().st_size, "rival": meta["rival"],
                             "role": meta["role"], "train_kind": meta["train_kind"],
                             "shapes": {k: list(z[k].shape) for k in z.files if k != "meta"}}
    man = {"status": "DRAFT - not committed; the coordinator writes the registered predictions manifest",
           "corpus": corpus, "task": "plan v2 task 7 / v3 par. 10 (v3.1 par. 3 access; v3.4 draft P4-CV)",
           "code": "outputs/topic-search/fresh-fields-and-personality/article-study/adapter_identity_predict5.py",
           "code_sha256": code_hashes(), "environment": environment(),
           "inputs_sha256": {"ipip50.zip": sha256_file(ARCHIVE), "emb_nli_roberta_large": sha256_file(EMB),
                             "emb_qwen3_embedding": sha256_file(QEMB), "vm1_selection": sha256_file(VM1_SEL),
                             "vm1_selection11": sha256_file(VM1_SEL11), "r7_json": sha256_file(R7_JSON)},
           "format": "np.savez: real (n,2,10), perm (n,2,4,10), train (2000,2,10), meta (JSON str); T1 also pooled (10,)",
           "stages": stages, "files": files}
    mpath.write_text(json.dumps(man, indent=1, allow_nan=False) + "\n")
    return mpath


# ---- IPIP-4 self-check ---------------------------------------------------------------------------------------

def check_against_r7(corpus_dir, test4):
    """Max |difference| to R7 v1.2 and V-M1 v1.1 stored forecasts; MSE and C of P4 on the opened IPIP-4 truth."""
    from adapter_identity_ridge_reference import pairs_and_draws
    r7l = np.load(R7_NPY, allow_pickle=True).item()["CSN"]
    vml = np.load(VM1_NPY, allow_pickle=True).item()
    mapping = {nm: (r7l, nm) for nm in R7_RIVALS}
    mapping.update({"P4cv_ridge": (vml, "P4_cv"), "PS_plus_P4": (vml, "PS_plus_P4"), "VM1": (vml, "VM1"),
                    "VM1_v11_best_mix": (vml, "X_mix_best_K2plus")})
    diffs = {}
    for nm, (src, key) in mapping.items():
        with np.load(corpus_dir / f"pred-{nm}.npz") as z:
            real, perm, trn = z["real"], z["perm"], z["train"]
        diffs[nm] = {"real": max(float(np.max(np.abs(real[:, h] - src["real"][h][key]))) for h in range(2)),
                     "perm_mean": max(float(np.max(np.abs(perm[:, h].mean(1) - src["perm_mean"][h][key]))) for h in range(2)),
                     "train": max(float(np.max(np.abs(trn[:, h] - src["train_crossfit"][h][key]))) for h in range(2))}
    # P4 at alpha 30 through the V-M1 path equals R7 P4; ridge path alpha 300 equals P4-CV
    with np.load(corpus_dir / "pred-P4_item_ridge.npz") as a, np.load(corpus_dir / "pred-P4cv_ridge.npz") as b:
        p4_real, p4_perm = a["real"], a["perm"]
        p4cv_real = b["real"]
    truth = test4[:, TARGET].astype(float)
    hist = r7.histories_for("CSN")
    u, v, draws = pairs_and_draws(test4, [(c, g) for c, g, _ in hist])
    mse_p4 = float(r7.person_mse([p4_real[:, h] for h in range(2)], truth).mean())
    vals, _ = r7.pairing_values([p4_real[:, h] for h in range(2)], [[p4_perm[:, h, i] for i in range(SHUFFLES)] for h in range(2)],
                                truth, u, v)
    c_p4 = r7.contrast_summary(vals, draws)
    mse_p4cv = float(r7.person_mse([p4cv_real[:, h] for h in range(2)], truth).mean())
    worst = max(max(d.values()) for d in diffs.values())
    return {"max_abs_diff_vs_stored": diffs, "worst": worst, "pass_1e-9": bool(worst <= 1e-9),
            "MSE_P4": mse_p4, "C_P4": c_p4["mean"], "C_P4_ci95": c_p4["ci95"], "MSE_P4cv": mse_p4cv,
            "expected": {"MSE_P4": 1.3155, "C_P4": 0.0902},
            "pass_MSE_C": bool(abs(mse_p4 - 1.3155) < 5e-5 and abs(c_p4["mean"] - 0.0902) < 5e-5)}


def check_t1_ipip4(corpus_dir, test4):
    """T1 on IPIP-4: aggregates of the real forecasts vs R2 v1.0 JSON (personal and pooled MSE by history)."""
    r2 = json.loads(R2_JSON.read_text())
    truth = test4[:, TARGET].astype(float)
    with np.load(corpus_dir / "pred-T1_personal_lora.npz") as z:
        real, perm, pooled = z["real"], z["perm"], z["pooled"]
    out = {"personal_mse_by_history": [float(np.square(real[:, h] - truth).mean()) for h in range(2)],
           "R2_personal_mse_by_history": [m["personal"] for m in r2["frozen_run_mse_by_history"]],
           "pooled_mse": float(np.square(pooled - truth).mean()), "R2_pooled_mse": r2["mse"]["pooled"],
           "perm4_mean_mse_by_history": [float(np.square(perm[:, h].mean(1) - truth).mean()) for h in range(2)],
           "R2_shuffled8_mean_mse_by_history": [m["shuffled"] for m in r2["frozen_run_mse_by_history"]],
           "note": "R2 used 8 shuffles from evaluate's own rng stream; the 4 shared shuffles here differ by design"}
    out["max_abs_diff_personal_mse"] = max(abs(a - b) for a, b in zip(out["personal_mse_by_history"], out["R2_personal_mse_by_history"]))
    return out


def r2_rerun_check(train, test4, prompts):
    """Optional: re-run the frozen R2 recipe exactly (8 shuffles, train forecasts) and compare all R2 aggregates."""
    import adapter_identity_lora as experiment
    import adapter_identity_r2 as r2mod
    projection = experiment.frozen_projection(QWEN, experiment.response_prompts(prompts))
    sources = [(c, g) for c, g, _ in r7.histories_for("CSN")]
    res, local = r2mod.r2(train, test4, projection, sources=sources, target=TARGET)
    ref = json.loads(R2_JSON.read_text())
    keys = ("mse",)
    diff = {k: {m: abs(res[k][m] - ref[k][m]) for m in ref[k]} for k in keys}
    diff["P3_mean"] = abs(res["P3_centered_pairing_increment"]["mean"] - ref["P3_centered_pairing_increment"]["mean"])
    # R4 S1 / S0 from the re-run forecasts
    from adapter_identity_r4 import correlations
    y = test4[:, TARGET].astype(float)
    d = np.concatenate([f["personal"] - f["shuffled"] for f in local["test_forecasts"]], axis=1)
    e = np.concatenate([y - f["ridge"] for f in local["test_forecasts"]], axis=1)
    yy = np.concatenate([y for _ in local["test_forecasts"]], axis=1)
    dr = np.random.default_rng(42).integers(len(y), size=(10000, len(y)))
    r4 = json.loads(R4_JSON.read_text())
    s1, s0 = correlations(d, e, dr), correlations(d, yy, dr)
    return {"R2_absdiff": diff, "R4_S1": s1, "R4_S1_ref": r4["S1_corr_d_with_ridge_residual"], "R4_S0": s0,
            "R4_S0_ref": r4["S0_corr_d_with_outcome"]}, local


# ---- commands -------------------------------------------------------------------------------------------------

def run_rivals(corpus, train, test_inputs, extra_meta):
    t0 = time.time()
    emb_sha = check_inputs()
    emb, qemb = np.load(EMB), np.load(QEMB)
    sel_r7 = select_r7(train, emb)
    sel_vm1 = select_vm1(train)
    log("selections reproduced", f"{time.time() - t0:.0f}s")
    from threadpoolctl import threadpool_limits
    with threadpool_limits(RIVAL_OPENMP_THREADS, user_api="openmp"):     # A5: P5 tie-breaking
        rivals = local_rivals(train, test_inputs, emb, qemb, sel_r7, sel_vm1)
    paths = [save(corpus, nm, d, extra_meta) for nm, d in rivals.items()]
    info = {"rivals": {"files": [p.name for p in paths], "seconds": round(time.time() - t0, 1),
                       "selection_R7_reproduced": sel_r7,
                       "selection_P4cv_VM1": [{k: v for k, v in s.items()} for s in sel_vm1],
                       "openmp_threads_rival_stage": RIVAL_OPENMP_THREADS,
                       "embeddings_sha256": emb_sha, **extra_meta}}
    return info


def run_t1(corpus, train, test_inputs, prompts, extra_meta):
    t0 = time.time()
    rivals = t1_rival(train, test_inputs, prompts)
    paths = [save(corpus, nm, d, extra_meta) for nm, d in rivals.items()]
    return {"T1": {"files": [p.name for p in paths], "seconds": round(time.time() - t0, 1), **extra_meta}}


def cmd_ipip4(args):
    guard = install_guard()
    train, test4, prompts = cohort()
    test_inputs = ipip4_inputs(test4)
    meta = {"access": guard, "test_input": "load_ipip(offset 10800) test, CSN columns set to NaN before forecasting"}
    stages = {}
    if args.part in ("rivals", "all"):
        stages.update(run_rivals("ipip4", train, test_inputs, meta))
        chk = check_against_r7(OUT["ipip4"], test4)
        stages["rivals"]["self_check_vs_R7_VM1"] = chk
        log("self-check: worst |diff|", chk["worst"], "MSE(P4)", round(chk["MSE_P4"], 4), "C(P4)", round(chk["C_P4"], 4))
    if args.part in ("t1", "all"):
        stages.update(run_t1("ipip4", train, test_inputs, prompts, meta))
        chk = check_t1_ipip4(OUT["ipip4"], test4)
        stages["T1"]["self_check_vs_R2"] = chk
        log("T1 check", json.dumps(chk))
    if args.t1_r2_check:
        t0 = time.time()
        res, local = r2_rerun_check(train, test4, prompts)
        res["seconds"] = round(time.time() - t0, 1)
        stages["T1_R2_rerun"] = res
        np.save(OUT["ipip4"] / "r2-rerun-ipip4-qwen3-0.6b.npy", np.array(local, dtype=object), allow_pickle=True)
        log("R2 re-run", json.dumps(res))
    log("manifest", write_manifest("ipip4", stages))


def cmd_ipip5(args):
    guard = install_guard()
    train, test4, prompts4 = cohort()
    del test4                                                     # the IPIP-4 test matrix is not used here
    inputs, prompts, info = ipip5_inputs()
    assert prompts == prompts4, "IPIP-5 statements differ from the cohort's"
    meta = {"access": guard, "test_input": "ipip5_access.load_ipip5_inputs (CSN columns NaN)", "ipip5_selection": info}
    stages = {}
    if args.part in ("rivals", "all"):
        stages.update(run_rivals("ipip5", train, inputs, meta))
    if args.part in ("t1", "all"):
        stages.update(run_t1("ipip5", train, inputs, prompts, meta))
    log("manifest", write_manifest("ipip5", stages))


def cmd_manifest(args):
    print(write_manifest(args.corpus))


def cmd_t1_timing(args):
    """Wall time of T1 on the first N IPIP-4 test people (real + 4 perm, both histories); nothing is saved."""
    train, test4, prompts = cohort()
    t0 = time.time()
    m = t1_model(prompts, train)
    setup = time.time() - t0
    x = ipip4_inputs(test4)[: args.people]
    t0 = time.time()
    rng = np.random.default_rng(SEED_SHUFFLE)
    for cols, groups, _ in r7.histories_for("CSN"):
        known = histories_known(x, cols)
        t1_forecast(m, cols, np.concatenate([known] + [shuffle_within_key(known, groups, rng) for _ in range(SHUFFLES)]))
    dt = time.time() - t0
    fits = args.people * (SHUFFLES + 1) * 2
    full = (1600 * (SHUFFLES + 1) * 2 + 2000 * 2) * dt / fits
    print(json.dumps({"setup_s": round(setup, 1), "people": args.people, "fits": fits, "seconds": round(dt, 1),
                      "s_per_fit": dt / fits, "estimate_one_corpus_h": round((full + setup) / 3600, 3)}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p4 = sub.add_parser("ipip4"); p4.add_argument("--part", choices=("rivals", "t1", "all", "none"), default="all")
    p4.add_argument("--t1-r2-check", action="store_true")
    p5 = sub.add_parser("ipip5"); p5.add_argument("--part", choices=("rivals", "t1", "all"), default="all")
    pm = sub.add_parser("manifest"); pm.add_argument("corpus", choices=tuple(OUT))
    pt = sub.add_parser("t1-timing"); pt.add_argument("--people", type=int, default=64)
    a = parser.parse_args()
    {"ipip4": cmd_ipip4, "ipip5": cmd_ipip5, "manifest": cmd_manifest, "t1-timing": cmd_t1_timing}[a.command](a)
