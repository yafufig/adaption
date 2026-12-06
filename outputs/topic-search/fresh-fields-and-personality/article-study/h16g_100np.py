"""External H16-G test on 100NP, pre-registered as plan v3.22.

Commands: selftest (synthetic/mechanics only), manifest (cache audit, no analysis), run (one analysis after the
manifest is committed and unchanged). Individual predictions stay in work/100np; only hashes and aggregates enter git.
"""
from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_var, "3")

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import adapter_identity_confirm5 as c5
import adapter_identity_r7 as r7
import adapter_identity_vm1 as vm1
import ipip5_access
from adapter_identity_100np import load_cohort
from adapter_identity_audit import predict as ridge30
from r5_scheduler import NP100_TEST_OFFSET, NP100_TRAIN_OFFSET

ROOT = Path(__file__).resolve().parents[4]
WORK = ROOT / "work" / "100np"
ARCHIVE = ROOT / "work" / "adapter-evidence" / "100np.RData"
MODEL = "gemma-4-31b-it"
TRAIN_CACHE = WORK / f"100np-train-{MODEL}.jsonl"
TEST_CACHE = WORK / f"100np-test-{MODEL}.jsonl"
TRAIN_ARRAY = WORK / f"r5arr-100np-train-{MODEL}.npz"
TEST_ARRAY = WORK / f"r5arr-100np-test-{MODEL}.npz"
MANIFEST = HERE / "h16g-100np-predictions-manifest.json"
PLAN = HERE / "input" / "ideas" / "text-vs-cohort-plan-v3.22.md"
N_TRAIN, N_TEST = 188, 245
GRID = (2, 5, 10, 20, 50, 100)
PRIMARY_N = 100
SUBSAMPLES = 200
CODE_FILES = (
    "h16g_100np.py", "adapter_identity_100np.py", "adapter_identity_confirm5.py",
    "adapter_identity_r5.py", "r5_scheduler.py", "adapter_identity_r7.py",
    "adapter_identity_vm1.py", "adapter_identity_audit.py", "ipip5_access.py",
)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def code_hashes():
    return {name: sha256(HERE / name) for name in CODE_FILES}


def dump(path, obj, mode="x"):
    text = json.dumps(c5.jsonable(obj), indent=1, ensure_ascii=False, allow_nan=False) + "\n"
    with Path(path).open(mode) as stream:
        stream.write(text)


def load_array(path):
    with np.load(path) as z:
        return {key: z[key] for key in z.files if key != "meta"}


def expected_keys(training):
    offset, n = (NP100_TRAIN_OFFSET, N_TRAIN) if training else (NP100_TEST_OFFSET, N_TEST)
    conditions = ("real",) if training else ("real", *(f"perm{d}" for d in range(4)))
    keys = {f"{offset + i}|h{h}|{cond}" for i in range(n) for h in range(2) for cond in conditions}
    if not training:
        keys |= {f"{offset + i}|none" for i in range(n)}
    return keys


def cache_audit(training):
    cache_path = TRAIN_CACHE if training else TEST_CACHE
    cache, bad = c5.read_cache(cache_path)
    offset = NP100_TRAIN_OFFSET if training else NP100_TEST_OFFSET
    n = N_TRAIN if training else N_TEST
    arr = c5.cache_arrays(cache, offset, n, "base")
    expected = expected_keys(training)
    unexpected = sorted(set(cache) - expected)
    missing = sorted(expected - set(cache))
    if training:
        complete = (arr["status"][:, :, 0] > 0).all(axis=1)
        present = int((arr["status"] > 0).sum())
        valid = int((arr["status"] == 1).sum())
        expected_count = N_TRAIN * 2
    else:
        complete = c5.complete_people(arr, "base")
        present = int((arr["status"] > 0).sum() + (arr["none_status"] > 0).sum())
        valid = int((arr["status"] == 1).sum() + (arr["none_status"] == 1).sum())
        expected_count = N_TEST * 11
    info = {
        "path": str(cache_path.relative_to(ROOT)), "sha256": sha256(cache_path) if cache_path.exists() else None,
        "records": len(cache), "expected_records": expected_count, "unparsed_lines": bad,
        "missing_keys": len(missing), "unexpected_keys": len(unexpected), "complete_people": int(complete.sum()),
        "required_people": n, "calls_present": present, "calls_valid": valid,
        "valid_share_present": valid / max(present, 1),
    }
    ok = not (bad or missing or unexpected) and complete.all() and info["valid_share_present"] >= 0.95
    return cache, arr, info, bool(ok)


def cmd_manifest(_args):
    if MANIFEST.exists():
        sys.exit(f"{MANIFEST.name} already exists")
    train_cache, train_arr, train_info, train_ok = cache_audit(True)
    test_cache, test_arr, test_info, test_ok = cache_audit(False)
    if not (train_ok and test_ok):
        print(json.dumps({"status": "not tested: technical gate failed", "train": train_info, "test": test_info},
                         ensure_ascii=False, indent=1))
        sys.exit(2)
    assert len(train_cache) == N_TRAIN * 2 and len(test_cache) == N_TEST * 11
    meta = {
        "kind": "r5arr-100np", "plan_version": "v3.22", "model": MODEL,
        "format": "c5.cache_arrays base; train contains real only; expect = sum digit * probability",
    }
    for path, arr in ((TRAIN_ARRAY, train_arr), (TEST_ARRAY, test_arr)):
        with path.open("xb") as stream:
            np.savez_compressed(stream, **arr, meta=np.array(json.dumps(meta)))
    out = {
        "block": "100NP external H16-G predictions", "plan": str(PLAN.relative_to(ROOT)), "plan_version": "v3.22",
        "plan_sha256": sha256(PLAN), "archive_sha256": sha256(ARCHIVE), "model": MODEL,
        "targets_previously_open": True, "new_gemma_results_analysed": False,
        "train": train_info, "test": test_info,
        "arrays": {
            "train": {"path": str(TRAIN_ARRAY.relative_to(ROOT)), "sha256": sha256(TRAIN_ARRAY),
                      "sha256_expect": c5.sha_array(train_arr["expect"])},
            "test": {"path": str(TEST_ARRAY.relative_to(ROOT)), "sha256": sha256(TEST_ARRAY),
                     "sha256_expect": c5.sha_array(test_arr["expect"]),
                     "sha256_none_expect": c5.sha_array(test_arr["none_expect"])},
        },
        "technical_gate": {"valid_share_at_least": 0.95, "complete_train": N_TRAIN, "complete_test": N_TEST,
                           "passed": True},
        "code_sha256": code_hashes(), "written": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    dump(MANIFEST, out)
    print(json.dumps({"status": "manifest written; commit before analysis", "train": train_info, "test": test_info},
                     ensure_ascii=False, indent=1))


def data_and_forecasts():
    train, test, t2_train, t2_test, histories, target, items, info = load_cohort(ARCHIVE)
    assert train.shape == (N_TRAIN, 50) and test.shape == (N_TEST, 50) and len(target) == 10
    y_tr = np.asarray(t2_train[:, target], dtype=float)
    truth = np.asarray(t2_test[:, target], dtype=float)
    cohort_mean = y_tr.mean(axis=0)
    train_arr, test_arr = load_array(TRAIN_ARRAY), load_array(TEST_ARRAY)
    e = test_arr["expect"]
    etr = train_arr["expect"][:, :, 0]
    invalid_test = int((test_arr["status"][:, :, 0] == 2).sum())
    invalid_train = int((train_arr["status"][:, :, 0] == 2).sum())
    e = np.where(np.isfinite(e), e, cohort_mean)
    etr = np.where(np.isfinite(etr), etr, cohort_mean)
    real = [e[:, h, 0] for h in range(2)]
    train_pred = [etr[:, h] for h in range(2)]
    return SimpleNamespace(train=train, test=test, y_tr=y_tr, truth=truth, histories=histories, target=target,
                           items=items, info=info, cohort_mean=cohort_mean, real=real, train_pred=train_pred,
                           invalid_test=invalid_test, invalid_train=invalid_train)


def cohort_curve(data, grid=GRID, subsamples=SUBSAMPLES):
    rng = np.random.default_rng(6060)
    out = {"N": {}, "indices": {}}
    for n in grid:
        idx = np.stack([rng.choice(N_TRAIN, n, replace=False) for _ in range(subsamples)])
        p1 = data.y_tr[idx].mean(axis=1)
        m1 = np.square(p1[:, None, :] - data.truth[None]).mean(axis=-1)
        m4 = None
        if n >= 21:
            m4 = np.zeros((subsamples, N_TEST))
            for si, ix in enumerate(idx):
                acc = np.zeros(N_TEST)
                for cols, _groups in data.histories:
                    pred = ridge30(data.train[ix][:, cols], data.test[:, cols], data.y_tr[ix])
                    acc += np.square(pred - data.truth).mean(axis=1) / 2
                m4[si] = acc
        out["N"][n] = {"M1": m1, "M4": m4, "S": subsamples}
        out["indices"][n] = idx
    return out


def calibrated_losses(data):
    idx = np.arange(N_TEST)
    x = SimpleNamespace(train_idx=np.arange(N_TRAIN), train_for_ld=data.train_pred, real=data.real)
    sample = SimpleNamespace(n=N_TEST, truth=data.truth)
    subs = c5.h16_subsamples(N_TRAIN)
    assert tuple(subs) == GRID
    return c5.h16_for_x(data, x, idx, sample, None, subs, N_TRAIN)


def keyed_domains(values, cols, groups, sizes):
    values = np.asarray(values, dtype=float)
    features = []
    position = 0
    group_position = 0
    for size in sizes:
        directions = np.zeros(size, dtype=int)
        for sign in (-1, 1):
            group = np.asarray(groups[group_position], dtype=int)
            group_position += 1
            assert np.all((position <= group) & (group < position + size))
            directions[group - position] = sign
        assert np.all(directions)
        block = values[:, position:position + size]
        keyed = np.where(directions > 0, block, 6 - block)
        features.append(keyed.mean(axis=1))
        position += size
    assert position == len(cols) and group_position == len(groups)
    return np.column_stack(features)


def wide_losses_at_100(data, curve):
    from sklearn.decomposition import FactorAnalysis
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler

    idxs = curve["indices"][PRIMARY_N]
    shape = (len(idxs), N_TEST)
    losses = {name: np.zeros(shape) for name in ("M2", "M3", "M4cv")}
    alphas = []
    domain_sizes = ([data.info["items_by_domain"][d] for d in "EA"],
                    [data.info["items_by_domain"][d] for d in "NO"])
    for si, ix in enumerate(idxs):
        fit = data.train[ix].copy()
        fit[:, data.target] = data.y_tr[ix]
        yf = data.y_tr[ix]
        fa = FactorAnalysis(n_components=5, random_state=0).fit(fit.astype(float))
        cov = fa.components_.T @ fa.components_ + np.diag(fa.noise_variance_)
        acc = {name: np.zeros(N_TEST) for name in losses}
        for h, (cols, groups) in enumerate(data.histories):
            xt = data.test[:, cols]
            p2 = ridge30(keyed_domains(fit[:, cols], cols, groups, domain_sizes[h]),
                         keyed_domains(xt, cols, groups, domain_sizes[h]), yf)
            beta = cov[np.ix_(data.target, cols)] @ np.linalg.pinv(cov[np.ix_(cols, cols)])
            p3 = fa.mean_[data.target] + (xt - fa.mean_[cols]) @ beta.T
            err, _ = vm1.cv_curve(fit[:, cols], yf, groups, "P4_alpha", c5.P4CV_GRID)
            alpha = min(c5.P4CV_GRID, key=lambda value: err[value])
            alphas.append(alpha)
            scaler = StandardScaler().fit(fit[:, cols])
            p4cv = Ridge(alpha=alpha).fit(scaler.transform(fit[:, cols]), yf).predict(scaler.transform(xt))
            for name, pred in (("M2", p2), ("M3", p3), ("M4cv", p4cv)):
                acc[name] += np.square(pred - data.truth).mean(axis=1) / 2
        for name in losses:
            losses[name][si] = acc[name]
    return losses, {f"{alpha:g}": int(np.sum(np.asarray(alphas) == alpha)) for alpha in c5.P4CV_GRID}


def delta_wide(sample, M, model_losses, rng):
    weights = sample.w[:c5.H16_B]
    per_model = [loss.mean(axis=1) for loss in model_losses]
    envelope = np.min(np.stack(per_model), axis=0)
    mx = M.mean(axis=1)
    px = weights @ M.T / sample.n
    boot_models = [weights @ loss.T / sample.n for loss in model_losses]
    pe = np.min(np.stack(boot_models), axis=0)
    ix = rng.integers(M.shape[0], size=(c5.H16_B, M.shape[0]))
    ie = rng.integers(pe.shape[1], size=(c5.H16_B, pe.shape[1]))
    rx = np.take_along_axis(px, ix, axis=1)
    re = np.take_along_axis(pe, ie, axis=1)
    b_med = np.median(rx, axis=1) - np.median(re, axis=1)
    b_mean = rx.mean(axis=1) - re.mean(axis=1)
    quantile = lambda b: [float(v) for v in np.quantile(b, [0.025, 0.975])]
    return {
        "delta": float(np.median(mx) - np.median(envelope)), "ci95": quantile(b_med),
        "delta_mean": float(mx.mean() - envelope.mean()), "ci95_mean": quantile(b_mean),
        "median_mse_xcal": float(np.median(mx)), "median_mse_envelope": float(np.median(envelope)),
        "models": ["P1", "P2", "P3", "P4", "P4-CV"],
    }


def person_summary(values):
    draws = np.random.default_rng(42).integers(len(values), size=(10000, len(values)))
    boot = values[draws].mean(axis=1)
    return {"mean": float(values.mean()), "ci95": [float(v) for v in np.quantile(boot, [0.025, 0.975])]}


def analyze(data):
    sample = SimpleNamespace(n=N_TEST, w=c5.cv.counts(np.random.default_rng(42).integers(
        N_TEST, size=(c5.B_PERSON, N_TEST)), N_TEST))
    curve = cohort_curve(data)
    fits = calibrated_losses(data)
    rng = np.random.default_rng(c5.H16_BOOT_SEED)
    rows = {}
    for n in GRID:
        rows[n] = c5.h16_delta(sample, fits[n]["M"], curve["N"][n], np.arange(N_TEST), rng)
    lo, hi = rows[PRIMARY_N]["ci95"]
    verdict = "confirmed" if hi < 0 else "refuted" if lo > 0 else "insufficient precision"
    wide, alpha_counts = wide_losses_at_100(data, curve)
    models = [curve["N"][PRIMARY_N]["M1"], wide["M2"], wide["M3"], curve["N"][PRIMARY_N]["M4"], wide["M4cv"]]
    wide_rng = np.random.default_rng(c5.H16_BOOT_SEED)
    for _ in range(GRID.index(PRIMARY_N)):
        wide_rng.integers(SUBSAMPLES, size=(c5.H16_B, SUBSAMPLES))
        wide_rng.integers(SUBSAMPLES, size=(c5.H16_B, SUBSAMPLES))
    wide_result = delta_wide(sample, fits[PRIMARY_N]["M"], models, wide_rng)
    wide_result["alpha_counts"] = alpha_counts
    wide_result["reading"] = ("gain survives the tuned/wide envelope" if wide_result["ci95"][1] < 0 else
                              "gain not established against the tuned/wide envelope")
    mse_x = r7.person_mse(data.real, data.truth)
    mse_p1 = np.square(data.cohort_mean - data.truth).mean(axis=1)
    p4 = [ridge30(data.train[:, cols], data.test[:, cols], data.y_tr) for cols, _ in data.histories]
    mse_p4 = r7.person_mse(p4, data.truth)
    secondary = {
        "mse_gemma": float(mse_x.mean()), "mse_P1_full188": float(mse_p1.mean()),
        "mse_P4_full188": float(mse_p4.mean()), "delta_P1": person_summary(mse_x - mse_p1),
        "delta_P4": person_summary(mse_x - mse_p4),
        "invalid_train_real_replaced": data.invalid_train, "invalid_test_real_replaced": data.invalid_test,
    }
    return {"H16G_100NP": {"primary_N": PRIMARY_N, "delta_100": rows[PRIMARY_N]["delta"],
                            "ci95_100": rows[PRIMARY_N]["ci95"], "verdict": verdict, "curve": rows},
            "S_wide_100": wide_result, "secondary": secondary}


def markdown(out):
    h, wide, sec = out["H16G_100NP"], out["S_wide_100"], out["secondary"]
    fmt = lambda value: f"{value:+.4f}"
    lines = [
        "# H16-G-100NP: external test on 100 Nuances of Personality", "",
        f"Plan v3.22; {N_TEST} test people; calibration/cohort pool {N_TRAIN}; unit of bootstrap: person.", "",
        f"## Primary verdict: **{h['verdict']}**", "",
        f"Delta_100 = {fmt(h['delta_100'])} [{fmt(h['ci95_100'][0])}; {fmt(h['ci95_100'][1])}].", "",
        "| N | Delta median | 95% CI | Delta mean | MSE X-cal | MSE envelope |", "|---|---|---|---|---|---|",
    ]
    for n, row in h["curve"].items():
        lines.append(f"| {n} | {fmt(row['delta'])} | [{fmt(row['ci95'][0])}; {fmt(row['ci95'][1])}] | "
                     f"{fmt(row['delta_mean'])} | {row['median_mse_xcal']:.4f} | {row['median_mse_envelope']:.4f} |")
    lines += ["", "## Pre-registered wide-envelope sensitivity", "",
              f"S-wide_100 = {fmt(wide['delta'])} [{fmt(wide['ci95'][0])}; {fmt(wide['ci95'][1])}]: "
              f"{wide['reading']}.", "", "## Descriptive accuracy", "",
              f"MSE Gemma {sec['mse_gemma']:.4f}; P1(full 188) {sec['mse_P1_full188']:.4f}; "
              f"P4(full 188) {sec['mse_P4_full188']:.4f}.",
              f"Delta to P4 {fmt(sec['delta_P4']['mean'])} [{fmt(sec['delta_P4']['ci95'][0])}; "
              f"{fmt(sec['delta_P4']['ci95'][1])}]."]
    return "\n".join(lines) + "\n"


def cmd_run(_args):
    if not ipip5_access.predictions_committed(MANIFEST):
        sys.exit("The 100NP predictions manifest must be committed and unchanged at HEAD")
    man = json.loads(MANIFEST.read_text())
    assert sha256(ARCHIVE) == man["archive_sha256"]
    assert sha256(TRAIN_ARRAY) == man["arrays"]["train"]["sha256"]
    assert sha256(TEST_ARRAY) == man["arrays"]["test"]["sha256"]
    assert sha256(TRAIN_CACHE) == man["train"]["sha256"] and sha256(TEST_CACHE) == man["test"]["sha256"]
    assert code_hashes() == man["code_sha256"], "analysis or prompt code differs from the committed manifest"
    for name in ("h16g-100np.json", "h16g-100np.md"):
        if (HERE / name).exists():
            sys.exit(f"{name} exists: the external analysis is single-run")
    start = time.time()
    data = data_and_forecasts()
    result = analyze(data)
    out = {
        "status": "external test on an already-open corpus; pre-registered before Gemma calls",
        "corpus": "100NP T1 histories -> T2 Conscientiousness", "plan_version": "v3.22",
        "plan_sha256": man["plan_sha256"], "archive_sha256": man["archive_sha256"],
        "manifest_sha256": sha256(MANIFEST), "n_train": N_TRAIN, "n_test": N_TEST,
        "unit": "person; two histories and ten items averaged within person", "cohort": data.info,
        "author_prediction": "Delta_100 < 0, possibly attenuated relative to IPIP-5",
        "code_sha256": code_hashes(), "environment": c5.environment(), **result,
        "seconds": round(time.time() - start, 1),
    }
    dump(HERE / "h16g-100np.json", out)
    (HERE / "h16g-100np.md").open("x").write(markdown(out))
    print(markdown(out))


def cmd_selftest(_args):
    rng = np.random.default_rng(90210)
    n, subs = 37, 200
    sample = SimpleNamespace(n=n, w=c5.cv.counts(rng.integers(n, size=(c5.B_PERSON, n)), n))
    M = rng.normal(size=(subs, n)) ** 2
    m1 = rng.normal(size=(subs, n)) ** 2
    m4 = rng.normal(size=(subs, n)) ** 2
    a = c5.h16_delta(sample, M, {"M1": m1, "M4": m4}, np.arange(n), np.random.default_rng(6062))
    b = delta_wide(sample, M, [m1, m4], np.random.default_rng(6062))
    keys = ("delta", "ci95", "delta_mean", "ci95_mean", "median_mse_xcal", "median_mse_envelope")
    max_difference = max(abs(a[k] - b[k]) if not isinstance(a[k], list) else
                         max(abs(x - y) for x, y in zip(a[k], b[k])) for k in keys)
    assert max_difference == 0
    train, test, _t2r, _t2e, histories, target, _items, info = load_cohort(ARCHIVE)
    domain_sizes = ([info["items_by_domain"][d] for d in "EA"], [info["items_by_domain"][d] for d in "NO"])
    for h, (cols, groups) in enumerate(histories):
        features = keyed_domains(train[:, cols], cols, groups, domain_sizes[h])
        assert features.shape == (N_TRAIN, 2) and np.isfinite(features).all()
        assert np.all((1 <= features) & (features <= 5))
    xs = rng.normal(size=(25, 10))
    ys = rng.normal(size=(25, 10))
    shift = rng.normal(size=10)
    predictions = []
    for offset, values in ((0.0, xs), (shift, xs + shift)):
        aa, bb = c5.xcal_fit(values, ys, 25)
        predictions.append(aa + bb * (xs[:7] + offset))
    calibration_shift_error = float(np.abs(predictions[0] - predictions[1]).max())
    assert calibration_shift_error < 1e-12
    synthetic = SimpleNamespace(
        train=train, test=test, y_tr=rng.normal(size=(N_TRAIN, 10)), truth=rng.normal(size=(N_TEST, 10)),
        histories=histories, target=target, info=info,
        real=[rng.normal(size=(N_TEST, 10)) for _ in range(2)],
        train_pred=[rng.normal(size=(N_TRAIN, 10)) for _ in range(2)])
    small_curve = cohort_curve(synthetic, grid=(2, 21, 100), subsamples=3)
    assert small_curve["N"][2]["M1"].shape == (3, N_TEST)
    assert small_curve["N"][21]["M4"].shape == (3, N_TEST)
    ix = small_curve["indices"][21][0]
    direct = np.zeros(N_TEST)
    for cols, _groups in histories:
        pred = ridge30(train[ix][:, cols], test[:, cols], synthetic.y_tr[ix])
        direct += np.square(pred - synthetic.truth).mean(axis=1) / 2
    curve_error = float(np.abs(direct - small_curve["N"][21]["M4"][0]).max())
    assert curve_error < 1e-12
    wide, counts = wide_losses_at_100(synthetic, small_curve)
    assert all(value.shape == (3, N_TEST) and np.isfinite(value).all() for value in wide.values())
    assert sum(counts.values()) == 6
    fits = calibrated_losses(synthetic)
    assert all(value["M"].shape == (SUBSAMPLES, N_TEST) and np.isfinite(value["M"]).all() for value in fits.values())
    import tempfile
    original_paths = (TRAIN_CACHE, TEST_CACHE, TRAIN_ARRAY, TEST_ARRAY)
    with tempfile.TemporaryDirectory(dir=ROOT / "work") as temporary:
        temporary = Path(temporary)
        probabilities = [[0.2] * 5 for _ in range(10)]
        invalid_train_key = f"{NP100_TRAIN_OFFSET}|h0|real"
        invalid_test_key = f"{NP100_TEST_OFFSET}|h0|real"
        for training, filename in ((True, "train.jsonl"), (False, "test.jsonl")):
            with (temporary / filename).open("w") as stream:
                for key in sorted(expected_keys(training)):
                    probs = None if key in (invalid_train_key, invalid_test_key) else probabilities
                    stream.write(json.dumps({"key": key, "probs": probs}) + "\n")
        globals()["TRAIN_CACHE"], globals()["TEST_CACHE"] = temporary / "train.jsonl", temporary / "test.jsonl"
        _tc, train_arr, train_info, train_ok = cache_audit(True)
        _sc, test_arr, test_info, test_ok = cache_audit(False)
        assert train_ok and test_ok and train_info["records"] == 376 and test_info["records"] == 2695
        for filename, arr in (("train.npz", train_arr), ("test.npz", test_arr)):
            with (temporary / filename).open("wb") as stream:
                np.savez_compressed(stream, **arr)
        globals()["TRAIN_ARRAY"], globals()["TEST_ARRAY"] = temporary / "train.npz", temporary / "test.npz"
        fake = data_and_forecasts()
        assert fake.invalid_train == 1 and fake.invalid_test == 1
        assert np.allclose(fake.train_pred[0][0], fake.cohort_mean)
        assert np.allclose(fake.real[0][0], fake.cohort_mean)
        assert np.allclose(fake.train_pred[1][0], 3.0) and np.allclose(fake.real[1][0], 3.0)
    globals()["TRAIN_CACHE"], globals()["TEST_CACHE"], globals()["TRAIN_ARRAY"], globals()["TEST_ARRAY"] = original_paths
    out = {"status": "synthetic/mechanics only; no 100NP Gemma result",
           "wide_reduces_to_h16_delta_maxabs": max_difference,
           "calibration_item_shift_invariance_maxabs": calibration_shift_error,
           "cohort_curve_direct_maxabs": curve_error,
           "synthetic_full_pipeline_passed": True,
           "synthetic_cache_gate_and_fallback_passed": True,
           "domain_groups_checked": [len(groups) for _cols, groups in histories], "passed": True}
    dump(HERE / "h16g-100np-selftest.json", out, "w")
    print(json.dumps(out, indent=1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("selftest", "manifest", "run"):
        sub.add_parser(name)
    args = parser.parse_args()
    {"selftest": cmd_selftest, "manifest": cmd_manifest, "run": cmd_run}[args.command](args)


if __name__ == "__main__":
    main()
