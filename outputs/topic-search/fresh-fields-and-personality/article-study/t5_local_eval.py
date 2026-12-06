"""Local (Apple MPS / CPU) scoring of a small T5 adapter (plan v3.19 §7).

1. merge the LoRA into the base on CPU with adapter_identity_t5_gpu.merge (class chosen by adapter keys; asserts
   lora_B != 0 -- the local Scorer alone does not check this);
2. score the merged model with adapter_identity_t5.score (same template, NLL format choice on 200 training people,
   probabilities of digits 1..5), limited to the first N people per test split.

  python t5_local_eval.py BASE ADAPTER INPUTS OUT.npz --name NAME [--people 400] [--splits train test4 ipip5]
  python t5_local_eval.py ... --check REF.npz --people 5       # compare with GPU probabilities (consistency check)
"""

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("base"); ap.add_argument("adapter"); ap.add_argument("inputs", type=Path); ap.add_argument("out", type=Path)
    ap.add_argument("--name", required=True); ap.add_argument("--people", type=int, default=400)
    ap.add_argument("--splits", nargs="+", default=["train", "test4", "ipip5"])
    ap.add_argument("--device", default=None); ap.add_argument("--check", type=Path, default=None)
    ap.add_argument("--format-people", type=int, default=200, help="first N of the 200 format people (v3.19 deviation: 50)")
    ap.add_argument("--real-only", action="store_true", help="keep only condition 0 (real histories) in test splits")
    ap.add_argument("--workdir", type=Path, default=Path("/Users/fufig/Documents/Codex/2026-12-01/b/adaption-handoff/work/t5"))
    a = ap.parse_args()
    import adapter_identity_t5 as t5
    from adapter_identity_t5_gpu import merge

    merged = a.workdir / f"merged-{a.name}"
    t0 = time.time()
    if not (merged / "config.json").exists():
        info = merge(a.base, a.adapter, str(merged))
    else:
        info = json.loads((merged / "merge.json").read_text())
    (merged / "merge.json").write_text(json.dumps(info))
    print(json.dumps({"merge": info, "seconds": round(time.time() - t0, 1)}), flush=True)

    # limit people: write a trimmed inputs file (format split untouched)
    data = dict(np.load(a.inputs, allow_pickle=True))
    for s in ("train", "test4", "ipip5"):
        k = f"shown_{s}"
        if k in data:
            data[k] = data[k][:a.people]
            if a.real_only:
                data[k] = data[k][:, :, :1]
    data["shown_format"] = data["shown_format"][:a.format_people]
    data["fmt_targets"] = data["fmt_targets"][:a.format_people]
    trimmed = a.workdir / f"inputs-{a.name}-{a.people}.npz"
    np.savez_compressed(trimmed, **data, allow_pickle=True)

    t5.score(argparse.Namespace(inputs=trimmed, base=str(merged), out=a.out, adapter=None, name=a.name,
                                device=a.device, splits=a.splits, quick=False))
    rec = json.loads(Path(str(a.out) + ".json").read_text())
    rec["merge"] = info; rec["inputs_full"] = str(a.inputs); rec["people_limit"] = a.people
    rec["format_people"] = a.format_people; rec["real_only"] = bool(a.real_only)
    Path(str(a.out) + ".json").write_text(json.dumps(rec, indent=2) + "\n")
    if a.check:
        mine, ref = np.load(a.out), np.load(a.check)
        for s in a.splits:
            if s in mine and s in ref:
                x, y = mine[s], ref[s][: len(mine[s])]
                ex = (x * np.arange(1, 6)).sum(-1); ey = (y * np.arange(1, 6)).sum(-1)
                print(json.dumps({"check": s, "max_abs_prob": float(np.abs(x - y).max()),
                                  "max_abs_expectation": float(np.abs(ex - ey).max()),
                                  "corr_expectation": float(np.corrcoef(ex.ravel(), ey.ravel())[0, 1])}), flush=True)
    if not a.check:
        shutil.rmtree(merged, ignore_errors=True)


if __name__ == "__main__":
    main()
