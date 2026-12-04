"""Pre-tests of hypotheses H1-H9 before freezing (text-vs-cohort-plan.md).

Only already-opened data: IPIP-4 (train 2000, test 1600; opened by R2/R4/R6) and IPIP-3 where noted.
IPIP-5 is not touched. Prints and writes aggregates only.

usage: hypothesis_pretests.py ROOT OUT.json
"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from adapter_identity_audit import predict, shuffle_within_key  # noqa: E402
from adapter_identity_ipip import POSITIVE, load_ipip  # noqa: E402
from adapter_identity_ridge_reference import pairs_and_draws  # noqa: E402
import adapter_identity_lora as experiment  # noqa: E402

TARGET = np.arange(20, 30)
KEYS = np.concatenate([np.where(np.isin(np.arange(1, 11), POSITIVE[d]), 1.0, -1.0) for d in POSITIVE])
DOMAIN = np.repeat(np.arange(5), 10)
GRID = (10, 20, 50, 100, 200, 500, 1000, 2000)
WORK = Path(__file__).resolve().parents[4] / "work"


def boot_ci(x, n_boot=10000, seed=42, size=None):
    rng = np.random.default_rng(seed)
    n = len(x) if size is None else size
    idx = rng.integers(len(x), size=(n_boot, n))
    m = x[idx].mean(axis=1)
    return [float(np.quantile(m, .025)), float(np.quantile(m, .975))]


def six_numbers(x, cols):
    """Encoded profile of the image branch: two keyed domain scores, extremity, acquiescence."""
    keyed = np.where(KEYS[cols] > 0, x, 6 - x)
    doms = [keyed[:, DOMAIN[cols] == d].mean(1) for d in np.unique(DOMAIN[cols])]
    ext = np.isin(x, (1, 5)).mean(1)
    acq = x.mean(1)
    return np.column_stack(doms + [ext, acq])


def main():
    root, out = Path(sys.argv[1]), Path(sys.argv[2])
    train, test, _, histories, *_ = load_ipip(root / "ipip50.zip", offset=10800)
    y_tr, y_te = train[:, TARGET].astype(float), test[:, TARGET].astype(float)
    res = {"note": "pre-tests on opened IPIP-4 (train 2000 / test 1600); IPIP-5 untouched"}

    # ---------- H1-H3: T1 (personal LoRA) on IPIP-4, forecasts saved by R2 ----------
    lf = np.load(WORK / "r2-local/r2-ipip4-qwen3-0.6b.npy", allow_pickle=True).item()["test_forecasts"]
    per = {k: np.mean([np.square(f[k] - y_te).mean(1) for f in lf], axis=0) for k in ("pooled", "personal", "shuffled", "ridge")}
    per["item_mean"] = np.square(y_tr.mean(0) - y_te).mean(1)
    h1 = {k: float(v.mean()) for k, v in per.items()}
    d = per["personal"] - per["ridge"]
    h1["personal_minus_ridge"] = {"mean": float(d.mean()), "ci95_n1600": boot_ci(d), "ci95_n800": boot_ci(d[:800])}
    h1["half_width_n1600"] = (boot_ci(d)[1] - boot_ci(d)[0]) / 2
    # history use: does the forecast vary with the person in the direction ridge does?
    use = []
    for f in lf:
        a = f["personal"] - f["pooled"]; b = f["ridge"] - f["ridge"].mean(0)
        use.append(np.mean([np.corrcoef(a[:, k], b[:, k])[0, 1] for k in range(10)]))
    h1["corr_personal_shift_with_ridge_deviation"] = float(np.mean(use))
    h1["personal_minus_pooled"] = {"mean": float((per["personal"] - per["pooled"]).mean()), "ci95": boot_ci(per["personal"] - per["pooled"])}
    h1["personal_minus_item_mean"] = {"mean": float((per["personal"] - per["item_mean"]).mean()), "ci95": boot_ci(per["personal"] - per["item_mean"])}
    res["H1"] = h1

    # H2: pairing contrast for ridge and LoRA, precision at 800 vs 400 pairs
    u, v, draws = pairs_and_draws(test, histories)
    rng = np.random.default_rng(1974)
    c_ridge, c_lora = [], []
    for (cols, groups), f in zip(histories, lf):
        known = test[:, cols]
        perms = [shuffle_within_key(known, groups, rng) for _ in range(4)]
        real = predict(train[:, cols], known, y_tr)
        perm = np.mean([predict(train[:, cols], p, y_tr) for p in perms], axis=0)
        c_ridge.append(experiment.scores(real, y_te, u, v)[1] - experiment.scores(perm, y_te, u, v)[1])
        c_lora.append(experiment.scores(f["personal"], y_te, u, v)[1] - experiment.scores(f["shuffled"], y_te, u, v)[1])
    cr, cl = np.mean(c_ridge, 0), np.mean(c_lora, 0)
    diff = cr - cl
    res["H2"] = {"C_ridge": float(cr.mean()), "C_lora": float(cl.mean()), "diff": float(diff.mean()),
                 "ci95_800pairs": boot_ci(diff), "ci95_400pairs": boot_ci(diff[:400]),
                 "C_lora_ci95_800": boot_ci(cl), "C_lora_ci95_400": boot_ci(cl[:400])}

    # H3: S1 precision is in adapter-identity-r4-ipip4-qwen3-0.6b.json; here only the n=800 half
    dd = np.concatenate([f["personal"] - f["shuffled"] for f in lf], axis=1)
    ee = np.concatenate([y_te - f["ridge"] for f in lf], axis=1)

    def s1(idx):
        a = dd[idx] - dd[idx].mean(0); b = ee[idx] - ee[idx].mean(0)
        return float(((a * b).sum(0) / np.sqrt((a * a).sum(0) * (b * b).sum(0))).mean())
    br = np.random.default_rng(42)
    for n in (1600, 800):
        bs = [s1(br.integers(n, size=n)) for _ in range(2000)]
        res.setdefault("H3", {})[f"S1_n{n}"] = {"mean": s1(np.arange(n)), "ci95": np.quantile(bs, [.025, .975]).tolist()}

    # ---------- H4: cohort curve, envelope and band ----------
    r6 = np.load(WORK / "r6/r6-ipip4.npy", allow_pickle=True).item()["curve"]
    med = {n: {k: float(np.median(x.mean(1))) for k, x in r6[n].items()} for n in GRID}
    q = {n: {k: (float(np.quantile(x.mean(1), .1)), float(np.quantile(x.mean(1), .9))) for k, x in r6[n].items()} for n in GRID}
    targets = {"T1_personal_LoRA": h1["personal"], "T1_pooled_LoRA": h1["pooled"], "T4_semantic_full": med[2000]["T4_semantic"],
               "PS_style_full": med[2000]["PS_style_ridge"]}

    def nstar(mse, curve):
        for n in GRID:
            if curve(n) <= mse:
                return n
        return ">2000"
    h4 = {"curve_median": {n: {k: round(v, 4) for k, v in med[n].items()} for n in GRID}}
    for name, mse in targets.items():
        h4[name] = {"mse": mse,
                    "Nstar_P4": nstar(mse, lambda n: med[n]["P4_item_ridge"]),
                    "Nstar_envelope_P1_P4": nstar(mse, lambda n: min(med[n]["P4_item_ridge"], med[n]["P1_item_mean"])),
                    "Nstar_P4_p10": nstar(mse, lambda n: q[n]["P4_item_ridge"][0]),
                    "Nstar_P4_p90": nstar(mse, lambda n: q[n]["P4_item_ridge"][1])}
    # what MSE would an approach need for N* > 200 / > 2000 to happen?
    h4["mse_needed_for_Nstar_gt_200"] = med[200]["P4_item_ridge"]
    h4["mse_P4_full"] = med[2000]["P4_item_ridge"]
    res["H4"] = h4

    # ---------- H5 bound: how much can six numbers say about C at all? ----------
    h5 = {}
    for name, (cols, groups) in zip(("EA", "ESO"), histories):
        s_tr, s_te = six_numbers(train[:, cols], cols), six_numbers(test[:, cols], cols)
        sc = StandardScaler().fit(s_tr)
        p6 = Ridge(alpha=30).fit(sc.transform(s_tr), y_tr).predict(sc.transform(s_te))
        # reversed semantics: a reader who maps the profile with the wrong sign on the trait scores
        s_rev = s_te.copy(); s_rev[:, :2] = 2 * s_tr[:, :2].mean(0) - s_rev[:, :2]
        p6r = Ridge(alpha=30).fit(sc.transform(s_tr), y_tr).predict(sc.transform(s_rev))
        m_item = np.square(y_tr.mean(0) - y_te).mean(1)
        m6 = np.square(p6 - y_te).mean(1); m6r = np.square(p6r - y_te).mean(1)
        p4 = np.square(predict(train[:, cols], test[:, cols], y_tr) - y_te).mean(1)
        h5[name] = {"item_mean": float(m_item.mean()), "ridge6": float(m6.mean()), "P4": float(p4.mean()),
                    "gain_ridge6_over_item_mean": {"mean": float((m_item - m6).mean()), "ci95": boot_ci(m_item - m6)},
                    "ideal_congruent_minus_reversed": {"mean": float((m6 - m6r).mean()), "ci95": boot_ci(m6 - m6r)},
                    "corr_trait_scores_with_C_score": np.corrcoef(np.column_stack([s_te[:, :2], np.where(KEYS[TARGET] > 0, test[:, TARGET], 6 - test[:, TARGET]).mean(1)]).T)[-1, :2].round(3).tolist()}
    res["H5_information_bound"] = h5

    # ---------- H8: kNN on answers (P5 candidates) vs ridge ----------
    h8 = {}
    for name, (cols, groups) in zip(("EA", "ESO"), histories):
        xs = StandardScaler().fit(train[:, cols])
        a_tr, a_te = xs.transform(train[:, cols]), xs.transform(test[:, cols])
        p4 = np.square(predict(train[:, cols], test[:, cols], y_tr) - y_te).mean(1)
        for k in (10, 20, 50, 100):
            for metric in ("cosine", "euclidean"):
                nn = NearestNeighbors(n_neighbors=k, metric=metric).fit(a_tr)
                idx = nn.kneighbors(a_te, return_distance=False)
                mk = np.square(y_tr[idx].mean(1) - y_te).mean(1)
                h8[f"{name}_k{k}_{metric}"] = {"mse": float(mk.mean()), "minus_P4": float((mk - p4).mean())}
    res["H8_knn_answers"] = h8

    # ---------- H9: new items without cohort for the target (leave-target-items-out) ----------
    # The cohort has no answers to the target items; only their texts. Baselines: scale midpoint, keyed
    # text-only rule using T4 weights with a fixed slope; reference: item mean and P4 (which need the cohort).
    emb = np.load(WORK / "r6/ipip-embeddings.npy")
    h9 = {}
    for name, (cols, groups) in zip(("EA", "ESO"), histories):
        mid = np.square(3.0 - y_te).mean(1)
        # history-person mean (keyed toward the target key) as text-free person level
        cos = emb[cols] @ emb[TARGET].T
        w = np.maximum(cos, 0) ** 2 * np.outer(KEYS[cols], KEYS[TARGET])
        z = test[:, cols] - 3.0
        raw = (z @ w) / np.maximum(np.abs(w).sum(0), 1e-12)
        best = {}
        for c in (0.0, 0.25, 0.5, 0.75, 1.0):   # slope grid; reported for each value, no selection on test
            best[c] = float(np.square(3.0 + c * raw - y_te).mean())
        # an "acquiescence" person level that needs no cohort: own mean of unkeyed answers
        own = np.square(test[:, cols].mean(1, keepdims=True) - y_te).mean(1)
        h9[name] = {"scale_midpoint": float(mid.mean()), "own_mean_answer": float(own.mean()),
                    "text_weights_slope": best, "item_mean_needs_cohort": float(np.square(y_tr.mean(0) - y_te).mean()),
                    "P4_needs_cohort": float(np.square(predict(train[:, cols], test[:, cols], y_tr) - y_te).mean())}
    res["H9_no_target_cohort"] = h9

    out.write_text(json.dumps(res, indent=1, default=str) + "\n")
    print(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
