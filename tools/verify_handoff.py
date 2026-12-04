"""Verify the handoff in a fresh clone without running model training."""

import argparse
import json
import math
from pathlib import Path

from fetch_inputs import sha256


ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "outputs/topic-search/fresh-fields-and-personality/article-study"
SKILLS = ("search-by-constraints", "field-paper-gap-review", "research-premortem", "empirical-rigor-review")


def read(name):
    return json.loads((STUDY / f"adapter-identity-{name}.json").read_text())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify(with_inputs):
    manifest_path = STUDY / "adapter-identity-confirmation-manifest.json"
    manifest = json.loads(manifest_path.read_text())
    inputs = json.loads((ROOT / "tools/inputs.json").read_text())
    for name, entry in manifest.items():
        if Path(entry["path"]).parts[0] == "work":
            require(inputs[name]["path"] == entry["path"] and inputs[name]["sha256"] == entry["sha256"],
                    f"Catalog disagrees with the frozen manifest: {name}")
        else:
            require(sha256(ROOT / entry["path"]) == entry["sha256"], f"Frozen file changed: {name}")
    if with_inputs:
        for name, entry in inputs.items():
            require(sha256(ROOT / entry["path"]) == entry["sha256"], f"Local input changed: {name}")
    for skill in SKILLS:
        require((ROOT / ".agents/skills" / skill / "SKILL.md").is_file(), f"Missing skill: {skill}")

    blind = read("blind")
    require(blind["manifest_sha256"] == sha256(manifest_path), "Blind results refer to a different manifest")
    first, next_ipip = read("ipip-test"), read("ipip-fresh-qwen3")["ipip"]
    retest = read("100np-test")
    require(first["archive_sha256"] == next_ipip["data_sha256"] == inputs["ipip"]["sha256"], "IPIP archive mismatch")
    require(retest["archive_sha256"] == inputs["100np"]["sha256"], "100NP archive mismatch")
    require(first["test"] == next_ipip["people"] == 1600 and next_ipip["ipip_offset"] == 3600,
            "IPIP sample sizes or offset changed")
    require(retest["cohort"]["excluded_hexaco"] == 416 and retest["cohort"]["complete_test"] == 245,
            "100NP overlap or test count changed")

    def primary(result):
        return result["increment"]["centered"]["mean"]

    require(math.isclose(primary(first["models"]["qwen3-0.6b"]), 0.04066, abs_tol=0.00001), "IPIP estimate changed")
    require(math.isclose(primary(retest["models"]["qwen3-0.6b"]), 0.05483, abs_tol=0.00001), "100NP estimate changed")
    for dataset in ("hexaco", "100np"):
        control = read(f"wave2-{dataset}")[dataset]
        interval = control["qwen_personal_minus_control_mse"]["ridge"]["conditional_pair_bootstrap_95_ci"]
        require(control["recalibrated_pooled_wave2"] and interval[0] > 0, f"T2 control changed: {dataset}")
    require(read("100np-in-context")["archive_sha256"] == retest["archive_sha256"], "Prompt control used different data")
    require((STUDY / "adapter-identity-results.png").read_bytes()[:8] == b"\x89PNG\r\n\x1a\n", "Missing results figure")
    print(f"Checked {len(manifest)} frozen manifest entries, 4 skills and primary aggregate results.")
    if with_inputs:
        print(f"Verified {len(inputs)} local data and model files.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--with-inputs", action="store_true", help="Also hash locally restored data and model files.")
    args = parser.parse_args()
    try:
        verify(args.with_inputs)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(status=1, message=f"Verification failed: {error}\n")
