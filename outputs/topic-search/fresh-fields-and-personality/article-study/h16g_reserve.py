"""H16-G (plan amendment v3.21): independent test of the Gemma hybrid finding on the untouched IPIP-5 reserve.

Subcommands
  manifest
      Reads the append-only cache work/ipip5/reserve-gemma-4-31b-it.jsonl (R5 base, pid 700000 + i, i = 0..799,
      keys <pid>|none and <pid>|h<h>|real|perm0..3), converts it with adapter_identity_confirm5.cache_arrays (the format
      of the r5arr files of the IPIP-5 predictions manifest) and writes work/ipip5/r5arr-base-gemma-reserve.npz and
      A/ipip5-reserve-predictions-manifest.json (mode "x": never overwrites). Refuses (writes nothing, exit 2, status
      "не проверено") unless all 800 people are complete and the technical gate passes (valid share of calls >= 95 %,
      plan v3.21 "Порядок и печать" step 3). Never commits; never reads reserve or IPIP-5 targets (loaders replaced).
  run --corpus reserve
      After the coordinator has committed the manifest: targets ONLY through ipip5_access.load_reserve_targets (refuses
      until the manifest is committed and unchanged at HEAD). One analysis, output A/h16g-reserve.{json,md} (mode "x").
  selftest --corpus ipip5-first800 | ipip5-all
      The same code path as `run` on the opened IPIP-5 test people (first 800 / all 1 600) with the R5 Gemma base array
      of the committed IPIP-5 manifest. Checks mechanics against A/adapter-identity-confirm5-ipip5.json (R5:gemma-4-31b-it,
      H16 table and H1 row): ipip5-all must agree to 1e-9; ipip5-first800 must agree in sign and order of magnitude at
      N = 50, 100, 200. Output A/h16g-selftest-<corpus>.{json,md} (overwritten). Not a result of H16-G.

Recipe (plan v3.21 = v3.14 H16 unchanged, frozen functions imported from adapter_identity_confirm5)
  X       = R5 gemma-4-31b-it base: forecast sum_d d p(d); invalid answers -> P1 (training item mean), counted.
  X-cal_N = a_j + b_j X with b = 1 + (b_OLS - 1) N / (N + 20), N <= 2 shift only (c5.xcal_fit), fitted on N of the
            training people 0..399 of the frozen training array work/ipip5/r5arr-train-base-gemma-4-31b-it.npz (the same
            calibration people as in the confirmatory analysis), 200 subsamples default_rng(6061) (c5.h16_subsamples).
  Envelope_N = min(P1_N, P4_N) of the v3.6 cohort curve (adapter_identity_predict5.curve_forecasts, default_rng(6060),
            200 subsamples of the 2 000 IPIP-4 training people; P4 only for N >= 21). The curve forecasts depend on the
            corpus people only through their histories, so the curve is rebuilt on the people of the corpus with the
            same code and seed (on IPIP-5 it is checked to equal the stored curve-N*.npz files).
  Delta_N = median_s MSE(X-cal_N) - median_s MSE(envelope_N) (c5.h16_for_x, c5.h16_delta); 95 % CI: 1 000 person
            bootstrap draws (default_rng(42), first 1 000 of 10 000) x subsamples of both sets (default_rng(6062)).
  Primary rule (one test, no Holm), N = 100: upper 95 % bound < 0 -> подтверждена; lower > 0 -> опровергнута; otherwise
            недостаточная точность. Secondary (descriptive): Delta_N for the whole grid, MSE(X), MSE(X) - MSE(P4) and
            - MSE(P4-CV) with 95 % person-bootstrap CI, C~-bar of Gemma (influence CI), C~-bar of P4 for reference.
  P4 = standardized ridge alpha 30 on the 2 000 training people (= curve N = 2 000, adapter_identity_audit.predict);
  P4-CV = vm1 P4_alpha with the training-CV alpha of the stored selection (300 for both histories).
  Permutations of X: r5_scheduler builds the reserve jobs by jobs_for over all 800 reserve people at once
            (default_rng(1974)), i.e. one block (0, 800); on IPIP-5 the scheduler blocks (0, 800), (800, 1600).

ASSUMPTIONS (stated before running; checked in code where possible)
 G1. People are independent units (person bootstrap for every CI), as A1 of adapter_identity_confirm5.
 G2. Forecasts of a person depend only on that person's history and on the training cohort (no test target is
     read before the targets are opened); checked on IPIP-5: rebuilt curve / P4 / P4-CV equal the stored files.
 G3. The Gemma reserve calls use the R5 IPIP-5 base prompt and call parameters (scheduler split "reserve");
     the scheduler log is the record; this script does not re-check prompts.
 G4. The 6062 bootstrap generator is created fresh for the single X of this test. In the confirmatory run it was shared
     by 22 X and Gemma came 18th; the `ipip5-all` selftest replays the 119 earlier draws (option --replay-confirm5,
     default on for ipip5-all only) to reproduce the CI exactly; point estimates do not depend on it.
 G5. Technical gate: share of valid answers among all present calls (real, perm0..3, none) >= 0.95 and 800 complete
     people; otherwise H16-G is "не проверено" (plan v3.21).
No normality assumption. Seeds: 6060 (curve), 6061 (X-cal subsamples), 6062 (H16 CI), 42 (person bootstrap),
1974 (history permutations), 8149..8198 (pairings).

Usage (from the repository root)
  OMP_NUM_THREADS=3 .venv/bin/python A/h16g_reserve.py manifest
  OMP_NUM_THREADS=3 .venv/bin/python A/h16g_reserve.py selftest --corpus ipip5-first800
  OMP_NUM_THREADS=3 .venv/bin/python A/h16g_reserve.py selftest --corpus ipip5-all
  OMP_NUM_THREADS=3 .venv/bin/python A/h16g_reserve.py run --corpus reserve       # only after the manifest commit
"""

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_var, "3")

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import adapter_identity_confirm5 as c5  # noqa: E402
import adapter_identity_predict5 as p5  # noqa: E402
import adapter_identity_r7 as r7  # noqa: E402
import adapter_identity_vm1 as vm1  # noqa: E402
import ipip5_access  # noqa: E402
from adapter_identity_audit import predict as ridge30  # noqa: E402
from adapter_identity_ipip import load_ipip  # noqa: E402

WORK = c5.WORK
ARCHIVE = c5.ARCHIVE
PLAN = "input/ideas/text-vs-cohort-plan-v3.21.md"
PLAN_VERSION = "v3.21"
MODEL = "gemma-4-31b-it"
X_NAME = "R5:" + MODEL
RESERVE_OFFSET = 700000                     # r5_scheduler.RESERVE_OFFSET (pid 700000 + i)
RESERVE_N = ipip5_access.RESERVE_ROWS       # 800
CACHE = WORK / "ipip5" / f"reserve-{MODEL}.jsonl"
ARRAY = WORK / "ipip5" / "r5arr-base-gemma-reserve.npz"
TRAIN_ARRAY = WORK / "ipip5" / f"r5arr-train-base-{MODEL}.npz"
IPIP5_ARRAY = WORK / "ipip5" / f"r5arr-base-{MODEL}.npz"
MANIFEST = ipip5_access.RESERVE_PREDICTIONS_MANIFEST
BLIND = ipip5_access.RESERVE_BLIND_MANIFEST
CONFIRM5_JSON = HERE / "adapter-identity-confirm5-ipip5.json"
GATE_VALID = 0.95
PRIMARY_N = 100
GRID = c5.H16_GRID                          # (2, 5, 10, 20, 50, 100, 200)
TARGET = c5.TARGET
CONDS = ["none"] + [f"h{h}|{c}" for h in range(2) for c in ["real"] + [f"perm{d}" for d in range(c5.SHUFFLES)]]
CODE_FILES = ("h16g_reserve.py", "adapter_identity_confirm5.py", "adapter_identity_predict5.py", "ipip5_access.py",
              "r5_scheduler.py", "adapter_identity_r5.py", "adapter_identity_r7.py", "adapter_identity_audit.py",
              "adapter_identity_vm1.py", "calibration_v34.py")


def code_hashes():
    return {f: c5.sha256_file(HERE / f) for f in CODE_FILES if (HERE / f).exists()}


def refuse(name):
    def _refuse(*_a, **_k):
        raise PermissionError(f"{name} is closed in this mode")
    setattr(ipip5_access, name, _refuse)


def dump(path, obj, mode):
    text = json.dumps(c5.jsonable(obj), indent=1, ensure_ascii=False, allow_nan=False) + "\n"
    with Path(path).open(mode) as f:
        f.write(text)


# ---- manifest -----------------------------------------------------------------------------------------------

def cache_audit(cache):
    """Every key must be <pid>|<cond> with pid in 700000..700799 and cond in CONDS."""
    unexpected = []
    for k in cache:
        pid, _, cond = k.partition("|")
        if not (pid.isdigit() and RESERVE_OFFSET <= int(pid) < RESERVE_OFFSET + RESERVE_N and cond in CONDS):
            unexpected.append(k)
    return unexpected


def cmd_manifest(args):
    refuse("load_reserve_targets")
    refuse("load_ipip5_" + "targets")
    if MANIFEST.exists():
        sys.exit(f"{MANIFEST.name} already exists; delete it only if it was never committed")
    if not CACHE.exists():
        sys.exit(f"no cache {c5.rel(CACHE)}")
    cache, bad = c5.read_cache(CACHE)
    arr = c5.cache_arrays(cache, RESERVE_OFFSET, RESERVE_N, "base")
    ok = c5.complete_people(arr, "base")
    st, sn = arr["status"], arr["none_status"]
    present = int((st > 0).sum() + (sn > 0).sum())
    valid = int((st == 1).sum() + (sn == 1).sum())
    share = valid / max(present, 1)
    unexpected = cache_audit(cache)
    status = {"records": len(cache), "unparsed_lines": bad, "unexpected_keys": len(unexpected),
              "complete_people": int(ok.sum()), "complete_prefix": c5.prefix_len(ok), "calls_present": present,
              "calls_valid": valid, "calls_expected": RESERVE_N * len(CONDS), "valid_share_present": share,
              "invalid_real_perm": int((st == 2).sum()), "invalid_none": int((sn == 2).sum())}
    reasons = []
    if int(ok.sum()) < RESERVE_N:
        reasons.append(f"полных людей {int(ok.sum())} < {RESERVE_N}")
    if share < GATE_VALID:
        reasons.append(f"доля валидных {share:.4f} < {GATE_VALID}")
    if bad:
        reasons.append(f"{bad} нераспознанных строк кэша (сбор идёт?)")
    if unexpected:
        reasons.append(f"{len(unexpected)} неожиданных ключей, напр. {unexpected[:3]}")
    if reasons:
        print(json.dumps({"status": "не проверено (технический допуск не пройден или сбор не завершён)",
                          "reasons": reasons, **status}, ensure_ascii=False, indent=1))
        sys.exit(2)
    # blind reserve manifest: index hashes of the reserve rows used by the scheduler (no answer read)
    blind = json.loads(BLIND.read_text())
    indices, drawn, eligible = ipip5_access.select_ipip5_rows(ARCHIVE)
    ipip5_access.verify_selection(ARCHIVE, indices, drawn, eligible)
    rows = ipip5_access.reserve_indices(indices, 0, RESERVE_N)
    assert ipip5_access.index_digest(rows) == blind["index_list_sha256_reserve800"], "reserve index hash differs"
    meta = {"kind": "r5arr-reserve", "variant": "base", "model": MODEL, "split": "reserve", "offset_id": RESERVE_OFFSET,
            "cache_sha256": c5.sha256_file(CACHE), "records": len(cache),
            "format": "probs (n,2,5,10,5) float32 NaN = missing/invalid; expect = sum d p(d); status 0 missing "
                      "1 valid 2 invalid; axis 2 = real, perm0..3; base: none_*, rep_* (no repeat on the reserve)",
            "written": time.strftime("%Y-%m-%d %H:%M:%S")}
    with ARRAY.open("xb") as f:
        np.savez_compressed(f, **arr, meta=np.array(json.dumps(meta)))
    tz = np.load(TRAIN_ARRAY)
    gate_train = c5.r5_gate({k: tz[k] for k in tz.files if k != "meta"}, c5.R5_TRAIN_PEOPLE, with_repeat=True)
    man = {
        "block": "IPIP-5 reserve predictions (plan v3.21, H16-G)", "plan": PLAN, "plan_version": PLAN_VERSION,
        "hypothesis": "H16-G: Δ100 = median MSE(Gemma-cal_100) − median MSE(min(P1_100, P4_100)) < 0 (верхняя 95 % < 0)",
        "targets_seen": False, "model": MODEL, "variant": "base", "split": "reserve", "pid": "700000 + i, i = 0..799",
        "reserve_rows": "indices[1600:2400] of the frozen ipip5_access permutation",
        "index_list_sha256_reserve800": blind["index_list_sha256_reserve800"],
        "blind_manifest_sha256": c5.sha256_file(BLIND),
        "cache": {"path": c5.rel(CACHE), "sha256": meta["cache_sha256"], "bytes": CACHE.stat().st_size, **status},
        "array": {"path": c5.rel(ARRAY), "sha256": c5.sha256_file(ARRAY), "bytes": ARRAY.stat().st_size,
                  "sha256_array_expect": c5.sha_array(arr["expect"]), "sha256_array_none_expect": c5.sha_array(arr["none_expect"]),
                  "sha256_array_status": c5.sha_array(arr["status"]), "format": meta["format"]},
        "complete_people": int(ok.sum()), "n_people_required": RESERVE_N,
        "technical_gate": {"rule": f"доля валидных ответов среди всех вызовов (real, perm0..3, none) ≥ {GATE_VALID}; "
                                   f"{RESERVE_N} полных людей", "valid_share": share, "passed": True},
        "training_array_for_calibration": {"path": c5.rel(TRAIN_ARRAY), "sha256": c5.sha256_file(TRAIN_ARRAY),
                                           "gate_train": gate_train},
        "permutation_blocks": [[0, RESERVE_N]],
        "permutation_note": "r5_scheduler: jobs_for over all 800 reserve people at once (default_rng(1974))",
        "code_sha256": code_hashes(), "git_head": c5.git("rev-parse", "HEAD"),
        "written": meta["written"],
        "seal": "после коммита этого файла ipip5_access.load_reserve_targets открывает цели; один прогон "
                "`h16g_reserve.py run --corpus reserve`",
    }
    dump(MANIFEST, man, "x")
    print(json.dumps({"status": "manifest written (not committed)", "manifest": c5.rel(MANIFEST),
                      "array": man["array"]["path"], "array_sha256": man["array"]["sha256"],
                      "cache_sha256": man["cache"]["sha256"], "complete_people": man["complete_people"],
                      "valid_share": share}, ensure_ascii=False, indent=1))


# ---- data ---------------------------------------------------------------------------------------------------

class CorpusData:
    """Fields used by c5.Sample / c5.h16_for_x: histories, train, y_tr, cohort_mean, test (truth in CSN), truth."""

    def __init__(self, corpus):
        self.corpus = corpus
        self.checks = {}
        train, _test4, statements, histories, *_ = load_ipip(ARCHIVE, offset=c5.OFFSET)
        self.histories = [(np.asarray(c), [np.asarray(g) for g in gs]) for c, gs in histories]
        for (c0, g0), (c1, g1, _) in zip(self.histories, r7.histories_for("CSN")):
            assert np.array_equal(c0, c1) and all(np.array_equal(a, b) for a, b in zip(g0, g1))
        self.train = train
        self.y_tr = train[:, TARGET].astype(float)
        self.cohort_mean = self.y_tr.mean(0)
        if corpus == "reserve":
            refuse("load_ipip5_" + "targets")
            inputs, _, _, indices, *_ = ipip5_access.load_reserve_inputs(ARCHIVE, 0, RESERVE_N)
            blind = json.loads(BLIND.read_text())
            got = ipip5_access.index_digest(ipip5_access.reserve_indices(indices, 0, RESERVE_N))
            assert got == blind["index_list_sha256_reserve800"], "reserve index hash differs from the blind manifest"
            self.checks["reserve_index_hash_matches_blind_manifest"] = True
            targets = ipip5_access.load_reserve_targets(ARCHIVE, 0, RESERVE_N)   # refuses until the manifest commit
        else:
            refuse("load_reserve_targets")
            inputs, *_ = ipip5_access.load_ipip5_inputs(ARCHIVE)
            targets = ipip5_access.load_ipip5_targets(ARCHIVE)
            commit = json.loads(c5.ADDENDUM.read_text())["target_commitment_sha256_1600x10_uint8"]
            got = hashlib.sha256(np.ascontiguousarray(targets, dtype=np.uint8).tobytes()).hexdigest()
            assert got == commit, "IPIP-5 targets differ from the addendum commitment"
            self.checks["ipip5_target_commitment_matches_addendum"] = True
            if corpus == "ipip5-first800":
                inputs, targets = inputs[:RESERVE_N], targets[:RESERVE_N]
        assert np.isnan(inputs[:, TARGET]).all()
        self.inputs_nan = inputs                    # forecasting input: CSN columns NaN (as predict5)
        self.truth = targets.astype(float)
        self.test = inputs.copy()
        self.test[:, TARGET] = self.truth
        self.n = len(self.truth)


# ---- forecasts --------------------------------------------------------------------------------------------------

def load_array(path):
    z = np.load(path)
    return {k: z[k] for k in z.files if k != "meta"}


def gemma_x(data, arr, blocks, p4tr, tarr):
    """X object of R5 Gemma base on the corpus people: the body of c5.load_r5 for one model (cross-checked on IPIP-5)."""
    n = data.n
    perm_hist, covered = c5.block_perms(data.test, data.histories, blocks, n)
    if not covered.all():
        raise RuntimeError(f"permutation blocks {blocks} do not cover people 0..{n - 1}")
    ntr = c5.R5_TRAIN_PEOPLE
    gate = c5.r5_gate(tarr, ntr, with_repeat=True)
    e = arr["expect"][:n]
    inv = ~np.isfinite(e)
    e = np.where(inv, data.cohort_mean, e)
    have = (tarr["status"][:, :, 0] > 0).all(1)
    tidx = np.flatnonzero(have)
    etr = tarr["expect"][tidx, :, 0]
    inv_tr = ~np.isfinite(etr)
    etr = np.where(inv_tr, data.cohort_mean, etr)
    real = [e[:, h, 0] for h in range(2)]
    perm = [[e[:, h, q] for q in range(1, 5)] for h in range(2)]
    train = [etr[:, h] for h in range(2)]
    k = r7.scale_factor([t[tidx] for t in p4tr], train)
    info = {"invalid_test_replaced_by_P1": int(inv.sum()), "invalid_train_replaced_by_P1": int(inv_tr.sum()),
            "invalid_none": int((~np.isfinite(arr["none_expect"][:n])).sum()), "perm_blocks": blocks,
            "n_train_with_real": int(len(tidx))}
    return c5.X(X_NAME, "R5", "", np.arange(n), real, perm, f"base:{data.corpus}:{tuple(blocks)}", perm_hist,
                train=train, train_idx=tidx, k=k, gate=gate, info=info)


def cohort_forecasts(data):
    """Curve (predict5.curve_forecasts, rng 6060) and P4 / P4-CV real + P4 on the shared permutations of the corpus."""
    t0 = time.time()
    raw = p5.curve_forecasts(data.train, data.inputs_nan)
    curve = {"N": {}}
    for n_sub in sorted(set(GRID) | {2000}):
        z = raw[n_sub]
        m1 = np.square(z["P1"][:, None, :] - data.truth[None]).mean(-1)
        m4 = np.square(z["P4"] - data.truth[None, :, None, :]).mean(axis=(2, 3)) if z["P4"] is not None else None
        curve["N"][n_sub] = {"M1": m1, "M4": m4, "S": int(z["P1"].shape[0])}
    hist = r7.histories_for("CSN")
    y = data.train[:, TARGET].astype(float)
    sel_vm1 = p5.stored_selections("ipip5")[1]
    p4_real = raw[2000]["P4"][0]                                    # (n, 2, 10) = adapter_identity_audit.predict alpha 30
    p4cv_real, p4_perm = [], []
    for (cols, groups, label), sv, (known, perms) in zip(hist, sel_vm1, p5.shared_perms(data.inputs_nan)):
        assert sv["history"] == label
        preds, _ = vm1.fit_predict("P4_alpha", sv["P4cv_alpha"], groups, data.train[:, cols], y, [known])
        p4cv_real.append(preds[0])
        p4_perm.append([ridge30(data.train[:, cols], q, y) for q in perms])
    c5.log("cohort curve + P4 / P4-CV", f"{time.time() - t0:.0f}s")
    return raw, curve, p4_real, np.stack(p4cv_real, 1), p4_perm, [s["P4cv_alpha"] for s in sel_vm1]


# ---- analysis (shared by run and selftest) --------------------------------------------------------------------

def replay_rng(rng, calls, s_sub=c5.H16_SUBSAMPLES, s_curve=200):
    """Advance default_rng(6062) by `calls` h16_delta calls (two integer draws each) of the confirmatory run."""
    for _ in range(calls):
        rng.integers(s_sub, size=(c5.H16_B, s_sub))
        rng.integers(s_curve, size=(c5.H16_B, s_curve))


def analyze(data, x, curve, p4_real, p4_perm, p4cv_real, replay=0):
    n = data.n
    idx = np.arange(n)
    key = (x.perm_key, n, n - 1, hashlib.sha1(idx.tobytes()).hexdigest()[:8])
    s = c5.Sample(data, idx, x.perm_hist, key)
    p4r = [p4_real[:, h] for h in range(2)]
    p4p = [[q for q in p4_perm[h]] for h in range(2)]
    mse = r7.person_mse(x.real, s.truth)
    mse_p4 = r7.person_mse(p4r, s.truth)
    mse_p4cv = r7.person_mse([p4cv_real[:, h] for h in range(2)], s.truth)
    cres, _ = c5.c_family(s, np.array([c5.dmat(x.real, x.perm), c5.dmat(p4r, p4p)]), [x.k, 1.0], need_secondary=True)
    secondary = {"n_people": n, "k": x.k, "mse": float(mse.mean()), "mse_P4": float(mse_p4.mean()),
                 "mse_P4CV": float(mse_p4cv.mean()), "mse_P1": float(s.mse_p1.mean()),
                 "delta_P4": c5.summ(mse - mse_p4, s.boot(mse - mse_p4)),
                 "delta_P4CV": c5.summ(mse - mse_p4cv, s.boot(mse - mse_p4cv)),
                 "delta_P1": c5.summ(mse - s.mse_p1, s.boot(mse - s.mse_p1)),
                 "C_tilde_bar": cres[0]["C_tilde_bar"], "C_bar": cres[0]["C_bar"],
                 "C_tilde_bar_P4_reference": cres[1]["C_tilde_bar"], "gate_train": x.gate, "info": x.info}
    pool = min(400, len(x.train_idx))
    subs = c5.h16_subsamples(pool)
    fits = c5.h16_for_x(data, x, idx, s, curve, subs, pool)
    rng = np.random.default_rng(c5.H16_BOOT_SEED)
    replay_rng(rng, replay)
    rows = {}
    for n_sub in GRID:
        rows[n_sub] = {**c5.h16_delta(s, fits[n_sub]["M"], curve["N"][n_sub], idx, rng),
                       "train_mse_out_of_subsample": fits[n_sub]["train_mse_out_of_subsample"]}
    hit = [m for m in GRID if rows[m]["median_mse_envelope"] <= rows[m]["median_mse_xcal"]]
    lo, hi = rows[PRIMARY_N]["ci95"]
    verdict = "подтверждена" if hi < 0 else "опровергнута" if lo > 0 else "недостаточная точность"
    return {"H16G": {"rule": "Δ100 (медиана по 200 подвыборкам): верхняя 95 % < 0 → подтверждена; нижняя > 0 → "
                             "опровергнута; иначе недостаточная точность (один тест, без Holm)",
                     "primary_N": PRIMARY_N, "delta_100": rows[PRIMARY_N]["delta"], "ci95_100": [lo, hi],
                     "verdict": verdict, "curve": rows, "N_x": hit[0] if hit else f"> {max(GRID)}",
                     "pool": pool, "rng_6062_replayed_calls": replay},
            "secondary": secondary}


def prepare(corpus):
    data = CorpusData(corpus)
    p4z = np.load(WORK / "ipip5" / "pred-P4_item_ridge.npz")
    p4tr = [p4z["train"][:, h] for h in range(2)]
    tarr = load_array(TRAIN_ARRAY)
    raw, curve, p4_real, p4cv_real, p4_perm, alphas = cohort_forecasts(data)
    return data, p4tr, tarr, raw, curve, p4_real, p4cv_real, p4_perm, alphas


def markdown(out, title):
    h, sec = out["H16G"], out["secondary"]
    f = lambda v: "—" if v is None else f"{v:+.4f}"  # noqa: E731
    L = [f"# {title}\n", f"Корпус: **{out['corpus']}**, людей {sec['n_people']}; X = {X_NAME} (base); план {PLAN_VERSION}.\n",
         (f"## H16-G по правилу (проверка механики, НЕ вердикт): {h['verdict']}\n" if "selftest" in out
          else f"## H16-G: вердикт **{h['verdict']}**\n"),
         f"Основное правило: N = {PRIMARY_N}; Δ100 = {f(h['delta_100'])} [{f(h['ci95_100'][0])}; {f(h['ci95_100'][1])}]. "
         f"N_x = {h['N_x']}.\n",
         "| N | Δ_N (медиана) | 95 % ИИ | Δ_N (среднее) | MSE X-cal_N | MSE огибающей |", "|---|---|---|---|---|---|"]
    for n_sub, r in h["curve"].items():
        L.append(f"| {n_sub} | {f(r['delta'])} | [{f(r['ci95'][0])}; {f(r['ci95'][1])}] | {f(r['delta_mean'])} | "
                 f"{r['median_mse_xcal']:.4f} | {r['median_mse_envelope']:.4f} |")
    L += ["", "## Вторично (описательно)\n",
          f"- MSE(Gemma) = {sec['mse']:.4f}; MSE(P4) = {sec['mse_P4']:.4f}; MSE(P4-CV) = {sec['mse_P4CV']:.4f}; MSE(P1) = {sec['mse_P1']:.4f}",
          f"- MSE − MSE(P4) = {f(sec['delta_P4']['mean'])} [{f(sec['delta_P4']['ci95'][0])}; {f(sec['delta_P4']['ci95'][1])}]",
          f"- MSE − MSE(P4-CV) = {f(sec['delta_P4CV']['mean'])} [{f(sec['delta_P4CV']['ci95'][0])}; {f(sec['delta_P4CV']['ci95'][1])}]",
          f"- C̃̄(Gemma) = {f(sec['C_tilde_bar']['mean'])} [{f(sec['C_tilde_bar']['ci95'][0])}; {f(sec['C_tilde_bar']['ci95'][1])}] (k = {sec['k']:.4f}); "
          f"C̃̄(P4) = {f(sec['C_tilde_bar_P4_reference']['mean'])}"]
    if "selftest" in out:
        L += ["", "## Проверка механики (не результат)\n", "```", json.dumps(c5.jsonable(out["selftest"]), indent=1, ensure_ascii=False), "```"]
    return "\n".join(L) + "\n"


def cmd_run(args):
    if args.corpus != "reserve":
        sys.exit("run supports --corpus reserve only (use selftest for IPIP-5)")
    t0 = time.time()
    if not ipip5_access.predictions_committed(MANIFEST):
        sys.exit(f"{MANIFEST.name} is not committed; run `manifest`, let the coordinator commit it, then run")
    man = json.loads(MANIFEST.read_text())
    assert c5.sha256_file(ARRAY) == man["array"]["sha256"], "reserve array differs from the committed manifest"
    assert c5.sha256_file(TRAIN_ARRAY) == man["training_array_for_calibration"]["sha256"]
    out_json, out_md = HERE / "h16g-reserve.json", HERE / "h16g-reserve.md"
    for p in (out_json, out_md):
        if p.exists():
            sys.exit(f"{p.name} exists: H16-G is a single run")
    data, p4tr, tarr, raw, curve, p4_real, p4cv_real, p4_perm, alphas = prepare("reserve")
    arr = load_array(ARRAY)
    x = gemma_x(data, arr, [(0, RESERVE_N)], p4tr, tarr)
    res = analyze(data, x, curve, p4_real, p4_perm, p4cv_real)
    cache_now = c5.sha256_file(CACHE) if CACHE.exists() else None
    out = {"status": "H16-G (plan v3.21): единственный прогон на резерве IPIP-5", "corpus": "reserve", "plan": PLAN,
           "plan_version": PLAN_VERSION, "generated": time.strftime("%Y-%m-%d %H:%M:%S"),
           "manifest": {"path": c5.rel(MANIFEST), "sha256": c5.sha256_file(MANIFEST)},
           "array": {"path": c5.rel(ARRAY), "sha256": man["array"]["sha256"]},
           "cache_sha256_now_equals_manifest": cache_now == man["cache"]["sha256"],
           "code_sha256": code_hashes(), "code_equals_manifest": code_hashes() == man.get("code_sha256"),
           "environment": c5.environment(), "P4cv_alpha": alphas, "checks": data.checks,
           "author_prediction": "Δ100 < 0, но меньше по модулю, чем на IPIP-5 (−0,023)",
           "ipip5_reference_delta_100": -0.022511056469848745, **res,
           "seconds": round(time.time() - t0, 1)}
    dump(out_json, out, "x")
    with out_md.open("x") as f:
        f.write(markdown(out, "H16-G: гибрид Gemma-4-31B-cal_N против огибающей когорты на резерве IPIP-5"))
    print(markdown(out, "H16-G (reserve)"))


def cmd_selftest(args):
    t0 = time.time()
    data, p4tr, tarr, raw, curve, p4_real, p4cv_real, p4_perm, alphas = prepare(args.corpus)
    ref = json.loads(CONFIRM5_JSON.read_text())
    ref_x, ref_h = ref["X"][X_NAME], ref["verdicts"]["H16"]["X"][X_NAME]
    checks = {}
    # array and blocks of the confirmatory run
    assert c5.sha256_file(IPIP5_ARRAY) == ref_x["info"]["sha256"], "IPIP-5 Gemma array differs from the confirmatory run"
    assert c5.sha256_file(TRAIN_ARRAY) == ref_x["info"]["train_cache_sha256"], "training array differs"
    blocks = c5.scheduler_blocks(MODEL, "base", "ipip5")[0]
    assert [list(b) for b in blocks] == ref_x["info"]["perm_blocks"], blocks
    arr = load_array(IPIP5_ARRAY)
    x = gemma_x(data, arr, blocks, p4tr, tarr)
    # 1. the loader equals c5.load_r5 (the confirmatory loader) on these people
    shim = type("D", (), {})()
    shim.corpus, shim.test, shim.histories, shim.cohort_mean = "ipip5", data.test, data.histories, data.cohort_mean
    xr = c5.load_r5(shim, p4tr, "base", (MODEL,), n_rule=data.n)[0][X_NAME]
    checks["loader_equals_c5_load_r5_maxabs"] = max(
        max(float(np.abs(a - b).max()) for a, b in zip(x.real, xr.real)),
        max(float(np.abs(a - b).max()) for p, q in zip(x.perm, xr.perm) for a, b in zip(p, q)),
        max(float(np.abs(a - b).max()) for a, b in zip(x.train, xr.train)),
        max(float(np.abs(a - b).max()) for p, q in zip(x.perm_hist, xr.perm_hist) for a, b in zip(p, q)),
        abs(x.k - xr.k))
    # 2. the rebuilt curve / P4 / P4-CV equal the stored IPIP-5 files on these people
    n = data.n
    worst = 0.0
    for n_sub in sorted(set(GRID) | {2000}):
        with np.load(WORK / "ipip5" / f"curve-N{n_sub:04d}.npz") as z:
            worst = max(worst, float(np.abs(z["idx"] - raw[n_sub]["idx"]).max()), float(np.abs(z["P1"] - raw[n_sub]["P1"]).max()))
            if raw[n_sub]["P4"] is not None:
                worst = max(worst, float(np.abs(z["P4"][:, :n] - raw[n_sub]["P4"]).max()))
    checks["curve_rebuilt_equals_stored_maxabs"] = worst
    with np.load(WORK / "ipip5" / "pred-P4_item_ridge.npz") as z:
        checks["P4_real_equals_pred_file_maxabs"] = float(np.abs(z["real"][:n] - p4_real).max())
        if n == c5.N_TEST:
            checks["P4_perm_equals_pred_file_maxabs"] = max(float(np.abs(z["perm"][:, h, q] - p4_perm[h][q]).max())
                                                            for h in range(2) for q in range(c5.SHUFFLES))
    with np.load(WORK / "ipip5" / "pred-P4cv_ridge.npz") as z:
        checks["P4CV_real_equals_pred_file_maxabs"] = float(np.abs(z["real"][:n] - p4cv_real).max())
    # 3. the analysis; ipip5-all replays the 6062 draws of the 17 X before Gemma in the confirmatory H16 loop
    replay = 0
    if args.corpus == "ipip5-all" and not args.no_replay:
        for nm, row in ref["verdicts"]["H16"]["X"].items():
            if nm == X_NAME:
                break
            replay += sum(1 for c in row["curve"].values() if c.get("delta") is not None)
    res = analyze(data, x, curve, p4_real, p4_perm, p4cv_real, replay=replay)
    comp = {}
    for n_sub in GRID:
        a, b = res["H16G"]["curve"][n_sub], ref_h["curve"][str(n_sub)]
        comp[n_sub] = {"delta": a["delta"], "delta_confirm5_1600": b["delta"], "ci95": a["ci95"], "ci95_confirm5": b["ci95"],
                       "maxabs_all_fields": max(abs(a[k] - b[k]) if not isinstance(a[k], list) else
                                                max(abs(u - v) for u, v in zip(a[k], b[k]))
                                                for k in ("delta", "ci95", "delta_mean", "ci95_mean", "median_mse_xcal",
                                                          "median_mse_envelope", "mean_mse_xcal", "mean_mse_envelope",
                                                          "train_mse_out_of_subsample"))}
    sec = res["secondary"]
    sec_ref = {"mse": (sec["mse"], ref_x["mse"]), "delta_P4": (sec["delta_P4"]["mean"], ref_x["delta_P4"]["mean"]),
               "delta_P4_ci95_lo": (sec["delta_P4"]["ci95"][0], ref_x["delta_P4"]["ci95"][0]),
               "delta_P4CV": (sec["delta_P4CV"]["mean"], ref_x["delta_P4CV"]["mean"]),
               "C_tilde_bar": (sec["C_tilde_bar"]["mean"], ref_x["C_tilde_bar"]["mean"]),
               "C_tilde_bar_ci95_lo": (sec["C_tilde_bar"]["ci95"][0], ref_x["C_tilde_bar"]["ci95"][0]),
               "C_tilde_bar_ci95_hi": (sec["C_tilde_bar"]["ci95"][1], ref_x["C_tilde_bar"]["ci95"][1]), "k": (sec["k"], ref_x["k"])}
    tol = 1e-9
    mech = [checks["loader_equals_c5_load_r5_maxabs"], checks["curve_rebuilt_equals_stored_maxabs"],
            checks["P4_real_equals_pred_file_maxabs"], checks["P4CV_real_equals_pred_file_maxabs"],
            checks.get("P4_perm_equals_pred_file_maxabs", 0.0)]
    checks["mechanics_equal_to_1e-9"] = bool(max(mech) <= tol)
    if args.corpus == "ipip5-all":
        checks["h16_maxabs_vs_confirm5"] = max(c["maxabs_all_fields"] for c in comp.values())
        checks["secondary_maxabs_vs_confirm5"] = max(abs(a - b) for a, b in sec_ref.values())
        checks["passed"] = bool(checks["mechanics_equal_to_1e-9"] and checks["h16_maxabs_vs_confirm5"] <= tol
                                and checks["secondary_maxabs_vs_confirm5"] <= tol)
    else:
        sign = {m: bool(np.sign(comp[m]["delta"]) == np.sign(comp[m]["delta_confirm5_1600"])) for m in (50, 100, 200)}
        ratio = {m: comp[m]["delta"] / comp[m]["delta_confirm5_1600"] for m in (50, 100, 200)}
        checks["sign_equal_50_100_200"] = sign
        checks["ratio_to_1600_50_100_200"] = ratio
        checks["passed"] = bool(checks["mechanics_equal_to_1e-9"] and all(sign.values())
                                and all(1 / 3 <= r <= 3 for r in ratio.values()))
    out = {"status": "SELFTEST механики H16-G на открытом IPIP-5 (не результат)", "corpus": args.corpus, "plan_version": PLAN_VERSION,
           "generated": time.strftime("%Y-%m-%d %H:%M:%S"), "code_sha256": code_hashes(), "checks_data": data.checks,
           **res, "selftest": {"checks": checks, "h16_vs_confirm5": comp,
                               "secondary_vs_confirm5_1600": {k: {"here": a, "confirm5": b} for k, (a, b) in sec_ref.items()}},
           "seconds": round(time.time() - t0, 1)}
    dump(HERE / f"h16g-selftest-{args.corpus}.json", out, "w")
    md = markdown(out, f"H16-G selftest ({args.corpus}) — проверка механики, не результат")
    (HERE / f"h16g-selftest-{args.corpus}.md").write_text(md)
    print(md)
    if not checks["passed"]:
        sys.exit(1)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("manifest")
    r = sub.add_parser("run")
    r.add_argument("--corpus", choices=("reserve",), required=True)
    t = sub.add_parser("selftest")
    t.add_argument("--corpus", choices=("ipip5-first800", "ipip5-all"), required=True)
    t.add_argument("--no-replay", action="store_true", help="ipip5-all: fresh rng 6062 instead of replaying confirm5")
    args = ap.parse_args()
    {"manifest": cmd_manifest, "run": cmd_run, "selftest": cmd_selftest}[args.cmd](args)


if __name__ == "__main__":
    main()
