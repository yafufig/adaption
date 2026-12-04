"""R4: does the personal LoRA's pairing signal contain anything ridge lacks?

Reads the local forecasts saved by adapter_identity_r2.py and computes, per history and target item,
corr(d, y - ridge) and corr(d, y), d = personal - mean of permuted forecasts. Protocol:
adapter-identity-r4-protocol.md v1.0.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from adapter_identity_ipip import load_ipip

THRESHOLD = 0.02
OFFSETS = {"ipip3": 7200, "ipip4": 10800}


def correlations(d, e, draws):
    """Mean over columns of Pearson corr(d[:, k], e[:, k]); point estimate and bootstrap over rows."""
    def corr(idx):
        a, b = d[idx], e[idx]  # (..., n, k)
        a = a - a.mean(axis=-2, keepdims=True)
        b = b - b.mean(axis=-2, keepdims=True)
        return ((a * b).sum(-2) / np.sqrt((a * a).sum(-2) * (b * b).sum(-2))).mean(-1)
    point = float(corr(np.arange(len(d))))
    boot = np.array([corr(draw) for draw in draws])
    return {"mean": point, "ci95": np.quantile(boot, [.025, .975]).tolist()}


def verdict(ci):
    lo, hi = ci
    if hi < THRESHOLD and lo <= 0:
        return "subset within precision: no own pairing signal beyond ridge detected"
    if lo > 0 and hi < THRESHOLD:
        return "own signal, practically negligible: replace 'subset' with 'largely overlaps'"
    if lo > 0:
        return "own pairing signal of non-negligible size: 'subset' withdrawn"
    return "insufficient precision: write 'largely overlaps' with estimate"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("corpus", choices=tuple(OFFSETS))
    parser.add_argument("forecasts", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--status", required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    _, test, *_ = load_ipip(args.root / "ipip50.zip", offset=OFFSETS[args.corpus])
    y = test[:, 20:30].astype(float)
    local = np.load(args.forecasts, allow_pickle=True).item()
    d = np.concatenate([f["personal"] - f["shuffled"] for f in local["test_forecasts"]], axis=1)
    e = np.concatenate([y - f["ridge"] for f in local["test_forecasts"]], axis=1)
    yy = np.concatenate([y for _ in local["test_forecasts"]], axis=1)
    draws = np.random.default_rng(42).integers(len(y), size=(10000, len(y)))
    s1 = correlations(d, e, draws)
    s0 = correlations(d, yy, draws)
    result = {"protocol": "adapter-identity-r4-protocol.md v1.0", "status": args.status, "corpus": args.corpus,
              "forecasts": args.forecasts.name, "people": len(y),
              "S1_corr_d_with_ridge_residual": s1, "S0_corr_d_with_outcome": s0,
              "S1_over_S0": s1["mean"] / s0["mean"], "verdict": verdict(s1["ci95"])}
    args.output.write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
