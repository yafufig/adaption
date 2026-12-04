"""Encoding ladder L0-L6: one profile, eight published or established encodings.

Synthetic profiles only. Profile = dict over DIMS in [-1, 1].
L0  text in image (OCR control)
L1a bar chart (Cleveland & McGill 1984: position on a common scale is read best)
L1b radar/star plot (classic multivariate glyph)
L2a Chernoff face (Chernoff 1973); expression features carry valence semantics
L2b Andrews curve (Andrews 1972): f(t) = x1/sqrt2 + x2 sin t + x3 cos t + x4 sin 2t + ...
L3  colour field (Valdez & Mehrabian 1994: brightness/saturation -> pleasure/arousal)
L4  single shape on the bouba-kiki axis (Koehler; Cwiek et al. 2022)
L5  composition: balance, density and complexity (Arnheim 1954; Berlyne 1971)
L6  rich procedural scene (rich_render.py)
"""
import colorsys
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Arc, Ellipse, Polygon

from rich_render import render as rich

DIMS = ("E", "A", "ES", "O", "extremity", "acquiescence")
NAMES = {"E": "Extraversion", "A": "Agreeableness", "ES": "Emotional stability", "O": "Openness",
         "extremity": "Extreme answers", "acquiescence": "Agreement bias"}


def to_1_5(v):
    return 3 + 2 * v


def l0_text(ax, z):
    ax.axis("off")
    ax.text(0.05, 0.5, "\n".join(f"{NAMES[d]}: {to_1_5(z[d]):.1f} / 5" for d in DIMS), fontsize=8, va="center", family="monospace")


def l1_bars(ax, z):
    ax.barh(range(6), [to_1_5(z[d]) for d in DIMS], color="0.35")
    ax.set_xlim(1, 5); ax.set_yticks(range(6)); ax.set_yticklabels(["E", "A", "ES", "O", "ext", "acq"], fontsize=7)
    ax.tick_params(labelsize=6); ax.invert_yaxis()


def l1_radar(ax, z):
    ang = np.linspace(0, 2 * np.pi, 6, endpoint=False)
    r = np.array([(z[d] + 1) / 2 for d in DIMS])
    for lv in (0.25, 0.5, 0.75, 1):
        ax.plot(lv * np.cos(np.r_[ang, ang[0]]), lv * np.sin(np.r_[ang, ang[0]]), color="0.85", lw=0.6)
    ax.add_patch(Polygon(np.column_stack([r * np.cos(ang), r * np.sin(ang)]), fc=(0.3, 0.45, 0.8, 0.5), ec="navy"))
    for a, d in zip(ang, ["E", "A", "ES", "O", "ext", "acq"]):
        ax.text(1.18 * np.cos(a), 1.18 * np.sin(a), d, ha="center", va="center", fontsize=6)
    ax.set_xlim(-1.35, 1.35); ax.set_ylim(-1.35, 1.35); ax.set_aspect("equal"); ax.axis("off")


def l2_face(ax, z):
    """Congruent: A -> smile, ES -> relaxed brows / no frown, E -> eye openness and head size, O -> hair complexity."""
    ax.set_xlim(-1.2, 1.2); ax.set_ylim(-1.2, 1.2); ax.set_aspect("equal"); ax.axis("off")
    head = 0.85 + 0.12 * z["E"]
    ax.add_patch(Ellipse((0, 0), 2 * head * 0.85, 2 * head, fc=(0.98, 0.85, 0.72), ec="0.3"))
    eye_h = 0.08 + 0.1 * (z["E"] + 1) / 2
    for s in (-1, 1):
        ax.add_patch(Ellipse((s * 0.3, 0.2), 0.22, eye_h, fc="white", ec="0.2"))
        ax.add_patch(Ellipse((s * 0.3, 0.2), 0.08, min(0.08, eye_h), fc="0.1"))
        tilt = -0.12 * z["ES"]  # inner end raised when anxious
        ax.plot([s * 0.45, s * 0.15], [0.42, 0.42 + tilt * s * -1 * -1], color="0.2", lw=2)
    curv = z["A"]  # mouth: smile vs frown
    t = np.linspace(-0.35, 0.35, 50)
    ax.plot(t, -0.4 - curv * 0.6 * (0.35 ** 2 - t ** 2) * 4, color=(0.6, 0.1, 0.1), lw=2.5)
    n = int(3 + 9 * (z["O"] + 1) / 2)
    for i in range(n):  # hair strands: more and curlier with O
        x0 = -0.6 + 1.2 * i / max(n - 1, 1)
        tt = np.linspace(0, 1, 30)
        ax.plot(x0 + 0.08 * np.sin(tt * (2 + 6 * (z["O"] + 1) / 2) * np.pi) * tt, head * 0.92 + 0.25 * tt, color="0.25", lw=1)


def l2_andrews(ax, z):
    x = np.array([z[d] for d in DIMS])
    t = np.linspace(-np.pi, np.pi, 300)
    f = x[0] / np.sqrt(2) + x[1] * np.sin(t) + x[2] * np.cos(t) + x[3] * np.sin(2 * t) + x[4] * np.cos(2 * t) + x[5] * np.sin(3 * t)
    ax.plot(t, f, color="darkgreen", lw=2); ax.axhline(0, color="0.8", lw=0.6)
    ax.set_ylim(-4, 4); ax.set_xticks([]); ax.set_yticks([])


def l3_colour(ax, z):
    # Valdez & Mehrabian: pleasure ~ .69 B + .22 S; arousal ~ -.31 B + .60 S (B, S in [0,1] here)
    light = 0.5 + 0.3 * (0.6 * z["E"] + 0.4 * z["ES"])
    sat = 0.45 + 0.45 * z["E"]
    hue = 0.08 if z["A"] > 0 else 0.6
    grad = np.linspace(-1, 1, 100)
    img = np.array([[colorsys.hls_to_rgb((hue + 0.05 * z["O"] * g) % 1, np.clip(light + 0.1 * g * z["extremity"], 0, 1), np.clip(sat, 0, 1)) for g in grad] for _ in range(100)])
    ax.imshow(img, aspect="auto"); ax.axis("off")


def l4_shape(ax, z):
    """Bouba-kiki axis only: A -> round, ES -> smooth vs jagged; other channels fixed."""
    th = np.linspace(0, 2 * np.pi, 600)
    k = 7
    spike = np.interp(-z["A"], [-1, 1], [0.0, 0.55])
    jag = np.interp(-z["ES"], [-1, 1], [0.0, 0.06])
    r = 1 + 0.18 * np.cos(3 * th) * (1 - spike) + spike * (np.abs(((k * th / (2 * np.pi)) % 1) - 0.5) * 2 - 0.5) * 2
    r = r + jag * np.sin(40 * th)
    ax.add_patch(Polygon(np.column_stack([r * np.cos(th), r * np.sin(th)]) * 0.7, fc="0.25"))
    ax.set_xlim(-1.3, 1.3); ax.set_ylim(-1.3, 1.3); ax.set_aspect("equal"); ax.axis("off")


def l5_composition(ax, z, seed=0):
    """Balance (ES): centre of mass near centre vs tilted to a corner; density (E); complexity (O)."""
    rng = np.random.default_rng(seed)
    n = int(np.interp(z["E"], [-1, 1], [3, 25]))
    sides = np.interp(z["O"], [-1, 1], [3, 9])
    shift = np.interp(-z["ES"], [-1, 1], [0.0, 0.3])
    for _ in range(n):
        c = rng.normal(0, 0.18, 2) + shift
        s = rng.uniform(0.04, 0.12)
        m = int(rng.integers(3, int(sides) + 1))
        a = rng.uniform(0, 2 * np.pi) + np.linspace(0, 2 * np.pi, m, endpoint=False)
        ang_tilt = shift * rng.normal(0, 2)
        ax.add_patch(Polygon(np.column_stack([0.5 + c[0] + s * np.cos(a + ang_tilt), 0.5 + c[1] + s * np.sin(a + ang_tilt)]), fc="0.2", alpha=0.85))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])


COLUMNS = [("L0 text", l0_text), ("L1a bars", l1_bars), ("L1b radar", l1_radar), ("L2a Chernoff face", l2_face),
           ("L2b Andrews curve", l2_andrews), ("L3 colour field", l3_colour), ("L4 bouba-kiki", l4_shape),
           ("L5 composition", l5_composition), ("L6 rich scene", None)]

if __name__ == "__main__":
    profiles = {"low A, low ES": dict(E=-0.4, A=-0.9, ES=-0.8, O=-0.3, extremity=0.6, acquiescence=-0.2),
                "average": dict(E=0, A=0, ES=0, O=0, extremity=0, acquiescence=0),
                "high E, A, O": dict(E=0.9, A=0.8, ES=0.6, O=0.9, extremity=-0.2, acquiescence=0.3)}
    fig, axes = plt.subplots(3, len(COLUMNS), figsize=(2.1 * len(COLUMNS), 6.6))
    for r, (name, z) in enumerate(profiles.items()):
        for c, (title, fn) in enumerate(COLUMNS):
            ax = axes[r, c]
            if fn is None:
                ax.imshow(rich(z, seed=r, mode="2.5d", nuisance=0.3)); ax.axis("off")
            else:
                fn(ax, z)
            if r == 0:
                ax.set_title(title, fontsize=8)
        axes[r, 0].text(-0.05, 0.5, name, transform=axes[r, 0].transAxes, rotation=90, va="center", ha="right", fontsize=9)
    fig.tight_layout(); fig.savefig(sys.argv[1], dpi=120)
    print(sys.argv[1])
