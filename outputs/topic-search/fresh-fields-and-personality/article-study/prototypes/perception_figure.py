"""Figure V-1: perceptibility matrices from the perception pilot (synthetic images)."""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

r = json.load(open(sys.argv[1]))
models = ["qwen3.5-397b", "gemma-4-31b-it"]; modes = ["3d", "2.5d"]
ch = list(r[models[0]]["3d"]["matrix_spearman"])
cmap = LinearSegmentedColormap.from_list("div", ["#c0392b", "#efefef", "#2a6fbb"])  # red - gray - blue
fig, axes = plt.subplots(2, 2, figsize=(12, 10.5))
for i, m in enumerate(models):
    for j, mode in enumerate(modes):
        M = np.array([[r[m][mode]["matrix_spearman"][c][a] for a in ch] for c in ch])
        ax = axes[i, j]
        im = ax.imshow(M, cmap=cmap, vmin=-1, vmax=1)
        for k in range(len(ch)):
            ax.add_patch(plt.Rectangle((k - .5, k - .5), 1, 1, fill=False, ec="#222222", lw=1.2))
            ax.text(k, k, f"{M[k, k]:.1f}".replace("-0.0", "0.0"), ha="center", va="center", fontsize=6.5, color="#111111")
        ax.set_xticks(range(len(ch))); ax.set_xticklabels(ch, rotation=60, ha="right", fontsize=7)
        ax.set_yticks(range(len(ch))); ax.set_yticklabels(ch, fontsize=7)
        ax.set_title(f"{m}, {mode}", fontsize=9)
        ax.set_xlabel("rated property", fontsize=7)
        if j == 0: ax.set_ylabel("manipulated channel", fontsize=7)
        for s in ax.spines.values():
            s.set_visible(False)
cb = fig.colorbar(im, ax=axes, shrink=0.5, label="Spearman ρ (level vs rating)")
fig.suptitle("Perceptibility of 13 visual channels by two VLMs (synthetic images; diagonal outlined)", fontsize=10)
fig.savefig(sys.argv[2], dpi=150, bbox_inches="tight")
