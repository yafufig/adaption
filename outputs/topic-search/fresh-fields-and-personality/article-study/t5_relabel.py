"""T5-2b-relabel (plan v3.19 §7): item-text relabelling control.

Item j is shown with the text of item pi(j) in BOTH training and evaluation; answers, order, template and recipe are
unchanged. pi = np.random.default_rng(9393).permutation(50), redrawn from the same generator until it has no fixed
point.

  python t5_relabel.py perm                          # print pi
  python t5_relabel.py csv OUT.csv                    # training CSV (2 000 IPIP-4 training people, real histories)
  python t5_relabel.py inputs IN.npz OUT.npz          # inputs.npz copy with relabelled statements (for scoring)
  python t5_relabel.py launch CSV RECORD.json         # Adaption AutoScientist, Qwen/Qwen3.5-2B, recipe R3 (via r3.launch)
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
SEED = 9393
MODEL = "Qwen/Qwen3.5-2B"
KEY = "t5-2b-relabel-v3.19"


def perm():
    rng = np.random.default_rng(SEED)
    while True:
        p = rng.permutation(50)
        if not (p == np.arange(50)).any():
            return p


def relabel(statements):
    p = perm()
    return [statements[p[j]] for j in range(50)]


def build_csv(args):
    from adapter_identity_r3 import load, prompt
    train, _, statements, histories, info = load(ROOT / "work/adapter-evidence")
    shown_text = relabel(list(statements))
    rows = []
    for person in train:
        for cols, _ in histories:
            for t in range(20, 30):
                rows.append({"prompt": prompt(shown_text, cols, person, shown_text[t]), "completion": str(int(person[t]))})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as stream:
        w = csv.DictWriter(stream, fieldnames=["prompt", "completion"]); w.writeheader(); w.writerows(rows)
    print(json.dumps({"rows": len(rows), "people": len(train), "perm": perm().tolist(),
                      "sha256": hashlib.sha256(args.out.read_bytes()).hexdigest(), **info}))
    print(rows[0]["prompt"] + rows[0]["completion"])


def build_inputs(args):
    data = dict(np.load(args.inp, allow_pickle=True))
    data["statements"] = np.array(relabel(list(data["statements"])), dtype=object)
    np.savez_compressed(args.out, **data, allow_pickle=True)
    print(json.dumps({"out": str(args.out), "sha256": hashlib.sha256(args.out.read_bytes()).hexdigest()}))


def launch(args):
    import adapter_identity_r3 as r3
    r3.launch(argparse.Namespace(csv=args.csv, record=args.record, model=MODEL, key=KEY))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("perm")
    c = sub.add_parser("csv"); c.add_argument("out", type=Path)
    i = sub.add_parser("inputs"); i.add_argument("inp", type=Path); i.add_argument("out", type=Path)
    la = sub.add_parser("launch"); la.add_argument("csv", type=Path); la.add_argument("record", type=Path)
    a = ap.parse_args()
    if a.cmd == "perm":
        print(perm().tolist())
    else:
        {"csv": build_csv, "inputs": build_inputs, "launch": launch}[a.cmd](a)
