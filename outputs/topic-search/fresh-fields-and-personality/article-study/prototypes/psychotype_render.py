"""Prototype renderer: questionnaire profile -> abstract image (synthetic profiles only).

Three encodings
  holistic   : few summary numbers (domain scores of the history + response style)
               drive a procedural scene of superformula shapes (any count, round/sharp,
               elongated, convex/concave, pseudo-3D shading, colour).
  glyph      : one cell per history item; position = item, glyph = answer 1..5.
               Item-level information, so the within-key permutation control applies.
Mappings for holistic: congruent (published crossmodal norms), arbitrary (dimensions
re-assigned), anti (congruent with signs flipped).
No real respondent data is used here.
"""
import colorsys
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon

DIMS = ("E", "A", "ES", "O", "extremity", "acquiescence")  # all scaled to [-1, 1]


def superformula(m, n1, n2, n3, a=1.0, b=1.0, k=400):
    phi = np.linspace(0, 2 * np.pi, k)
    t = m * phi / 4
    r = (np.abs(np.cos(t) / a) ** n2 + np.abs(np.sin(t) / b) ** n3) ** (-1 / n1)
    return phi, r / np.max(r)


def visual_params(z, mapping):
    """z: dict dim->[-1,1]. Returns named visual parameters in [-1,1]."""
    roles = {  # visual parameter <- profile dimension
        "congruent": {"roundness": "A", "count": "E", "brightness": "E", "smoothness": "ES",
                      "darkness_inv": "ES", "depth": "O", "hue_spread": "O",
                      "contrast": "extremity", "size": "acquiescence"},
        "arbitrary": {"roundness": "O", "count": "ES", "brightness": "A", "smoothness": "E",
                      "darkness_inv": "A", "depth": "ES", "hue_spread": "E",
                      "contrast": "acquiescence", "size": "extremity"},
    }
    if mapping == "anti":
        return {k: -z[v] for k, v in roles["congruent"].items()}
    return {k: z[v] for k, v in roles[mapping].items()}


def holistic(ax, z, mapping, seed):
    p = visual_params(z, mapping)
    rng = np.random.default_rng(seed)  # nuisance only: positions and phases
    count = int(round(np.interp(p["count"], [-1, 1], [2, 14])))
    n1 = np.interp(p["roundness"], [-1, 1], [0.25, 6.0])  # small = spiky, large = round
    m = int(round(np.interp(p["roundness"], [-1, 1], [9, 4])))
    jitter = np.interp(p["smoothness"], [-1, 1], [0.12, 0.0])
    light = np.interp(p["brightness"] + 0.5 * p["darkness_inv"], [-1.5, 1.5], [0.25, 0.75])
    sat = np.interp(p["brightness"], [-1, 1], [0.25, 0.95])
    spread = np.interp(p["hue_spread"], [-1, 1], [0.03, 0.45])
    depth = np.interp(p["depth"], [-1, 1], [0, 6])
    size = np.interp(p["size"], [-1, 1], [0.08, 0.18])
    bg = np.interp(p["contrast"], [-1, 1], [0.55, 0.97])
    ax.set_facecolor((bg, bg, bg))
    base = 0.08 if p["brightness"] > 0 else 0.6  # warm vs cool anchor hue
    for i in range(count):
        cx, cy = rng.uniform(0.15, 0.85, 2)
        elong = np.interp(rng.uniform(-1, 1), [-1, 1], [0.6, 1.6])
        phi, r = superformula(m, n1, 1.7, 1.7)
        r = r * (1 + jitter * rng.standard_normal(r.size).cumsum() / 8)
        rot = rng.uniform(0, 2 * np.pi)
        hue = (base + spread * rng.uniform(-1, 1)) % 1
        layers = max(1, int(depth))
        for j in range(layers, -1, -1):  # pseudo-3D: stacked, offset, darker layers
            shade = light * (0.55 + 0.45 * (1 - j / max(layers, 1)))
            col = colorsys.hls_to_rgb(hue, shade, sat)
            off = 0.004 * j
            x = cx + off + size * r * elong * np.cos(phi + rot)
            y = cy - off + size * r / elong * np.sin(phi + rot)
            ax.add_patch(Polygon(np.column_stack([x, y]), closed=True, fc=col, ec="none", alpha=0.95))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_xticks([]); ax.set_yticks([])


def glyph(ax, answers):
    """answers: 20 ints 1..5. Cell position = item; glyph sharpness and fill = answer."""
    ax.set_facecolor("white")
    for idx, a in enumerate(answers):
        row, col = divmod(idx, 5)
        cx, cy = 0.1 + 0.2 * col, 0.875 - 0.25 * row
        phi, r = superformula(3 + idx % 4, np.interp(a, [1, 5], [0.3, 5.0]), 1.7, 1.7)
        s = np.interp(a, [1, 5], [0.03, 0.085])
        col_ = colorsys.hls_to_rgb(0.62 - 0.12 * (a - 1), 0.5, 0.8)
        ax.add_patch(Polygon(np.column_stack([cx + s * r * np.cos(phi), cy + s * r * np.sin(phi)]), fc=col_, ec="k", lw=0.4))
        ax.text(cx - 0.09, cy + 0.09, str(idx + 1), fontsize=5, color="0.4")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_xticks([]); ax.set_yticks([])


if __name__ == "__main__":
    out = sys.argv[1]
    profiles = {"low A, low E, low ES": dict(E=-0.9, A=-0.9, ES=-0.8, O=-0.3, extremity=0.6, acquiescence=-0.4),
                "average": dict(E=0, A=0, ES=0, O=0, extremity=0, acquiescence=0),
                "high A, high E, high O": dict(E=0.9, A=0.9, ES=0.7, O=0.9, extremity=-0.2, acquiescence=0.5)}
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(3, 5, figsize=(15, 9))
    for r_, (name, z) in enumerate(profiles.items()):
        for c_, mapping in enumerate(("congruent", "arbitrary", "anti")):
            holistic(axes[r_, c_], z, mapping, seed=r_)
        holistic(axes[r_, 3], z, "congruent", seed=100 + r_)  # same profile, other nuisance seed
        lvl = 3 + 2 * np.mean([z["E"], z["A"]])
        glyph(axes[r_, 4], np.clip(np.round(lvl + rng.normal(0, 0.8, 20)), 1, 5).astype(int))
        axes[r_, 0].set_ylabel(name, fontsize=10)
    for c_, t in enumerate(("congruent", "arbitrary", "anti-congruent", "congruent, new nuisance seed", "item glyphs (20 cells)")):
        axes[0, c_].set_title(t, fontsize=10)
    fig.suptitle("Synthetic profiles only: holistic encodings (cols 1-4) and item-level glyphs (col 5)")
    fig.tight_layout(); fig.savefig(out, dpi=110)
    print(out)
