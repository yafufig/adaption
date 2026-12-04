"""Draw the main estimates without reading any participant-level data."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent


def load(name):
    return json.loads((ROOT / f"adapter-identity-{name}.json").read_text())


blind = load("blind")
ipip = load("ipip-test")["models"]
np100 = load("100np-test")["models"]
cohorts = [
    ("Twin BFI", "twin", blind["twin"]["qwen3"], blind["twin"]["smollm2"]),
    ("IPIP-50", "ipip", ipip["qwen3-0.6b"], ipip["smollm2-135m"]),
    ("HEXACO retest", "hexaco", blind["hexaco"]["qwen3"], blind["hexaco"]["smollm2"]),
    ("100NP retest", "100np", np100["qwen3-0.6b"], np100["smollm2-135m"]),
]


def estimate(ax, stats, y, color, marker="o", label=None):
    mid = stats["mean"]
    lower, upper = stats["conditional_pair_bootstrap_95_ci"]
    ax.errorbar(mid, y, xerr=[[mid - lower], [upper - mid]], color=color,
                marker=marker, markersize=5, linewidth=1.5, capsize=3, label=label)


plt.rcParams.update({"font.size": 10.5, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.spines.left": False, "axes.labelcolor": "#2e3440"})
fig, axs = plt.subplots(1, 3, figsize=(12.9, 3.8), sharey=True)
colors = ("#29598C", "#B86D24")
for y, (name, key, qwen, smol) in enumerate(cohorts[::-1]):
    extras = load(f"sensitivity-{key}")[key]
    estimate(axs[0], qwen["increment"]["centered"], y + 0.13, colors[0], label="Qwen3-0.6B" if y == 0 else None)
    estimate(axs[0], smol["increment"]["centered"], y - 0.13, colors[1], "s", "SmolLM2-135M" if y == 0 else None)
    estimate(axs[1], extras["increment_on_rank_profile"], y, colors[0])
    estimate(axs[2], extras["qwen_personal_minus_control_mse"]["ridge"], y, colors[0])
    if key in ("hexaco", "100np"):
        for ax in axs:
            ax.axhspan(y - 0.5, y + 0.5, color="#eef2f6", zorder=-3, linewidth=0)
for ax in axs:
    ax.axvline(0, color="#737b86", linewidth=0.85, linestyle="--", zorder=-1)
    ax.grid(axis="x", color="#e0e4ea", linewidth=0.65)
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(-0.49, 3.49)
axs[0].set_yticks(range(4), [f"{name}  ({qwen['pairs']} pairs)" for name, _, qwen, _ in cohorts[::-1]])
axs[0].set_xlabel("Pairing gain (MSE units)")
axs[1].set_xlabel("Rank-profile pairing gain")
axs[2].set_xlabel("Qwen3-0.6B LoRA − ridge (MSE)")
for ax, title in zip(axs, ("A   Original vs. shuffled history", "B   Comparison using ranks", "C   Absolute prediction error"), strict=True):
    ax.set_title(title, fontsize=11, loc="left", weight="semibold")
handles, labels = axs[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.015), ncol=2, frameon=False)
fig.subplots_adjust(left=0.176, right=0.986, top=0.89, bottom=0.26, wspace=0.30)
fig.savefig(ROOT / "adapter-identity-results.png", dpi=220, facecolor="white")
