"""Restore versioned research inputs under the ignored work directory."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from subprocess import run
from tempfile import NamedTemporaryFile


ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    with path.open("rb") as stream:
        if hasattr(hashlib, "file_digest"):
            return hashlib.file_digest(stream, "sha256").hexdigest()
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
        return digest.hexdigest()


def download(entry, staged):
    for url in [entry["url"], *entry.get("mirrors", [])]:
        result = run(["curl", "--fail", "--location", "--silent", "--show-error", "--retry", "1",
                      "--connect-timeout", "30", "--max-time", "7200" if entry["group"] == "models" else "90",
                      "--output", str(staged), url])
        if result.returncode == 0 and sha256(staged) == entry["sha256"]:
            return
    raise ValueError(f"Neither the source nor its mirrors returned the pinned file: {entry['path']}")


def restore(entry, workspace):
    relative = Path(entry["path"])
    target = ROOT / relative
    expected = entry["sha256"]
    if target.exists():
        if sha256(target) != expected:
            raise ValueError(f"Existing input has the wrong checksum: {relative}")
        print(f"Verified {relative}", flush=True)
        return

    target.parent.mkdir(parents=True, exist_ok=True)
    print(f"Restoring {relative}", flush=True)
    with NamedTemporaryFile(dir=target.parent, delete=False) as temporary:
        staged = Path(temporary.name)
    try:
        if workspace:
            shutil.copyfile(workspace / relative, staged)
            if sha256(staged) != expected:
                raise ValueError(f"Source has the wrong checksum: {relative}")
        else:
            download(entry, staged)
        staged.replace(target)
    finally:
        staged.unlink(missing_ok=True)


def main():
    inputs = json.loads((ROOT / "tools/inputs.json").read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=("data", "models"))
    parser.add_argument("--from-workspace", type=Path, help="Use the work directory of an existing local workspace.")
    parser.add_argument("--only", choices=sorted(inputs), help="Restore only one named input.")
    args = parser.parse_args()
    if args.only and inputs[args.only]["group"] != args.group:
        parser.error(f"{args.only} is not in the {args.group} group")
    failed = []
    for name, entry in inputs.items():
        if entry["group"] == args.group and (args.only is None or name == args.only):
            try:
                restore(entry, args.from_workspace)
            except (OSError, ValueError) as error:
                failed.append(f"{name}: {error}")
    if failed:
        parser.exit(status=1, message="\n".join(failed) + "\n")


if __name__ == "__main__":
    main()
