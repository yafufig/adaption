"""Download the larger Hugging Face models at pinned revisions into work/adapter-evidence and verify SHA-256.

usage: python tools/fetch_hf_models.py [NAME ...]     (default: all names in tools/hf_models.json)
Names: qwen3-4b (R2 4B, 7-27B branch), qwen3-4b-base (R3 base), qwen3-embedding-0.6b (T4, R6 embeddings).
"""
import hashlib
import json
import sys
from pathlib import Path
from subprocess import run

ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    pins = json.loads((ROOT / "tools/hf_models.json").read_text())
    names = sys.argv[1:] or list(pins)
    failed = []
    for name in names:
        pin = pins[name]
        target = ROOT / "work/adapter-evidence" / name
        for rel, expected in pin["files"].items():
            path = target / rel
            if path.exists() and sha256(path) == expected:
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            url = f"https://huggingface.co/{pin['repo']}/resolve/{pin['revision']}/{rel}"
            print(f"Downloading {name}/{rel}", flush=True)
            ok = run(["curl", "--fail", "--location", "--silent", "--show-error", "--retry", "2",
                      "--output", str(path), url]).returncode == 0
            if not ok or sha256(path) != expected:
                failed.append(f"{name}/{rel}")
        (target / "REVISION").write_text(pin["revision"] + "\n")
    if failed:
        sys.exit("Failed or checksum mismatch: " + ", ".join(failed))
    print("Models verified:", ", ".join(names))


if __name__ == "__main__":
    main()
