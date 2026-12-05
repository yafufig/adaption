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


# ---- L4 v2 (plan v3 par. 7.4; hypothesis-pretests.md H5 point 4): a NEW version of the method, l4_shape is kept ----
# Defect of l4_shape (v1), seen by eye in the VLM pilot and confirmed by geometry (l4v2_audit.py `geometry`):
#   (1) the "round" end (A = +1) is not round: its base is 1 + 0.18 cos 3t, a rounded TRIANGLE (three lobes, three
#       concave flanks); the spike term only shrinks the trefoil, so the pleasant end is the trefoil, not a circle;
#   (2) the "angular" end (A = -1) is a triangle wave in POLAR coordinates: r grows linearly with the angle, so its
#       flanks are spiral arcs (petals) and the figure reads as a flower/sun, not as a kiki star with straight edges;
#   (3) the ES raggedness is a regular sine (40 bumps) ADDED to the radius: on the small trefoil it is a ring of
#       equal teeth (gear/flower) rather than a torn contour, and its absolute size does not scale with the figure;
#   (4) area is not controlled: it grows with spikiness (E r^2 = 1 + spike^2/3), so A also moves size.
#   Net effect in the pilot: the pleasant image looked like a triangle with a ragged edge, the unpleasant one like a
#   smooth star-flower, and both VLMs read A with the reversed sign (gemma r = -0.75, qwen r = -0.82, congruent).
# Fix (only the renderer changes; channels and directions are the same: A -> round vs angular, ES -> smooth vs
# ragged, all other dimensions unencoded):
#   (1) A = +1 is an exact circle (no lobed base); (2) A = -1 is a regular 7-point star polygon with STRAIGHT edges
#   and sharp tips (inner/outer radius 0.38, a tip pointing up); in between the radius is the linear mix
#   (1 - s) * circle + s * star, s = (1 - A) / 2, so angularity is monotone in A and the tips are corners for any
#   s > 0; (3) ES raggedness is an aperiodic, high-frequency, MULTIPLICATIVE perturbation (six fixed incommensurate
#   frequencies 29..71 with fixed phases; constants of the method, not nuisance), amplitude g = 0.09 (1 - ES) / 2 of
#   the local radius: a torn contour that is smooth at ES = +1 and keeps the coarse silhouette; (4) the figure is
#   rescaled to constant area (pi, the unit circle's), so A changes the contour only, not the size.
#   Deterministic (no seed), same canvas and grey as v1. Encodes A and ES only, like v1.
# Stage-2 audit (prototypes/l4v2_audit.py -> mapping-audit-l4v2.json, constants fixed before the run): passes C1-C5,
#   C7, K1-K5 but FAILS C6 (trustworthiness 0.797 < 0.8; systematic: mean 0.779 over 6 synthetic draws, v1 0.816)
#   -> by Appendix V not taken to Stage 3; not used in E11e or VLM runs. Any further fix is a new version (v3).
L4V2_POINTS, L4V2_INNER, L4V2_RAG_MAX, L4V2_SCALE, L4V2_N = 7, 0.38, 0.09, 0.66, 2520
L4V2_FREQS = np.array([29, 37, 43, 53, 61, 71])
L4V2_PHASES = np.array([0.37, 2.11, 4.02, 1.29, 5.53, 3.18])     # fixed constants (radians), not a nuisance seed


def _l4v2_star_radius(th, k=L4V2_POINTS, inner=L4V2_INNER):
    """Distance from the centre to the boundary of a regular k-point star polygon (outer radius 1, inner `inner`,
    one tip at pi/2) along the ray at angle th: exact straight edges."""
    seg = np.pi / k
    phi0 = np.pi / 2
    j = np.floor(((th - phi0) % (2 * np.pi)) / seg).astype(int)
    a0, a1 = phi0 + j * seg, phi0 + (j + 1) * seg
    r0 = np.where(j % 2 == 0, 1.0, inner)
    r1 = np.where(j % 2 == 0, inner, 1.0)
    p0 = np.stack([r0 * np.cos(a0), r0 * np.sin(a0)], -1)
    d = np.stack([r1 * np.cos(a1), r1 * np.sin(a1)], -1) - p0
    u = np.stack([np.cos(th), np.sin(th)], -1)
    cross = lambda a, b: a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]
    return cross(p0, d) / cross(u, d)


def l4v2_contour(z, n=L4V2_N):
    """(x, y) contour of L4 v2 in figure units (before the axes scale), and the parameters used."""
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    s = float(np.clip((1 - z["A"]) / 2, 0, 1))                    # 0 = round (A = +1), 1 = star (A = -1)
    g = float(L4V2_RAG_MAX * np.clip((1 - z["ES"]) / 2, 0, 1))     # 0 = smooth (ES = +1)
    r = (1 - s) + s * _l4v2_star_radius(th)
    r = r * np.sqrt(np.pi / (0.5 * np.mean(r ** 2) * 2 * np.pi))  # constant area pi
    rag = np.sin(np.outer(th, L4V2_FREQS) + L4V2_PHASES).sum(1)
    rag = rag / np.abs(np.sin(np.outer(np.linspace(0, 2 * np.pi, 20000), L4V2_FREQS) + L4V2_PHASES).sum(1)).max()
    r = r * (1 + g * rag)
    return np.column_stack([r * np.cos(th), r * np.sin(th)]), {"s_angular": s, "ragged_amplitude": g}


def l4_shape_v2(ax, z):
    """L4 v2, bouba-kiki axis: A -> circle (A = +1) .. straight-edged star (A = -1); ES -> smooth (+1) .. torn (-1).
    See the block comment above for the v1 defect and what is fixed."""
    xy, _ = l4v2_contour(z)
    ax.add_patch(Polygon(xy * L4V2_SCALE, fc="0.25", ec="none"))
    ax.set_xlim(-1.3, 1.3); ax.set_ylim(-1.3, 1.3); ax.set_aspect("equal"); ax.axis("off")


# ---- L4 v3 (rule pre-registered in knowledge/_meta/log.md before the run): v3 = v2 WITHOUT the constant-area
# rescaling, the only change. Definition = the diagnosed ablation `_v2_no_area_norm` of l4v2_audit.py (same contour,
# same constants; with no rescaling the radius is <= 1 + L4V2_RAG_MAX, drawn at axes scale 1.0, as in the ablation).
# Consequence (accepted by the rule): area again falls with angularity (star area / circle area ~ 0.37), so A also
# moves size, as in v1. Admission: Stage-2 audit (canonical inputs) passes all Appendix V rules; C6 T >= 0.8 in >= 5
# of 6 fresh synthetic draws (seeds 9-14); 3-fold harmonic share at A = +1 < 0.05. See l4v3_audit.py.
# RESULT (mapping-audit-l4v3.json): (a) Stage 2 passes all Appendix V rules (T 0.832), (c) passes (0.003), but
# (b) FAILS: T >= 0.8 in 4 of 6 fresh draws (seeds 11, 12: 0.769, 0.786) -> NOT ADMITTED; L4 is not used.
L4V3_SCALE = 1.0


def l4v3_contour(z, n=L4V2_N):
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    s = float(np.clip((1 - z["A"]) / 2, 0, 1))
    g = float(L4V2_RAG_MAX * np.clip((1 - z["ES"]) / 2, 0, 1))
    r = (1 - s) + s * _l4v2_star_radius(th)
    rag = np.sin(np.outer(th, L4V2_FREQS) + L4V2_PHASES).sum(1)
    rag = rag / np.abs(np.sin(np.outer(np.linspace(0, 2 * np.pi, 20000), L4V2_FREQS) + L4V2_PHASES).sum(1)).max()
    r = r * (1 + g * rag)
    return np.column_stack([r * np.cos(th), r * np.sin(th)]), {"s_angular": s, "ragged_amplitude": g}


def l4_shape_v3(ax, z):
    """L4 v3 = l4_shape_v2 without the constant-area rescaling (A -> circle .. straight-edged star, ES -> smooth ..
    torn; A = +1 is a circle of radius 1)."""
    xy, _ = l4v3_contour(z)
    ax.add_patch(Polygon(xy * L4V3_SCALE, fc="0.25", ec="none"))
    ax.set_xlim(-1.3, 1.3); ax.set_ylim(-1.3, 1.3); ax.set_aspect("equal"); ax.axis("off")


# ---- L4 v4: a NEW method, "shape on 6 dimensions" (rule pre-registered in knowledge/_meta/log.md, 2026-12-05).
# Constants fixed and sha256 of the source written to prototypes/l4v4-constants.json BEFORE the first audit.
#   A   circle (A = +1) .. straight-edged 7-point star (A = -1), radius mix as v2/v3 (s = (1 - A) / 2);
#   O   lobes: low-harmonic radius modulation a cos(n (t - pi/2)), amplitude a = 0.25 |O|; O = 0 -> no lobes;
#       O > 0 -> n = 5 petals (complex contour), O < 0 -> n = 2 (a plain oval, simple contour); the sign is carried
#       by the lobe number, the size of |O| by the amplitude (injective; reading of "число лепестков от O" with 0
#       lobes at O = 0);
#   --  the (A, O) contour is rescaled to constant area pi, so that size belongs to E alone (as v2);
#   ES  aperiodic multiplicative raggedness, exactly v2 (g = 0.09 (1 - ES) / 2);
#   E   size: linear scale 0.38 .. 0.58 of the area-pi figure (area ratio ~2.3 between E = -1 and +1); range set so that the extreme figure (+ outline) stays inside the 1.3 canvas;
#   extremity  outline: width 0.3 .. 3.5 pt and grey 0.50 (= fill, no contrast) .. 0.0 (black), linear in
#       (x + 1) / 2; round joins;
#   acquiescence  lean: horizontal shear x' = x + 0.30 acq y (a forward/backward slant, as italics; area-preserving,
#       visible also on the circle, where a rotation would not be).
#   Fill grey 0.5 constant; white background; same canvas as v1-v3; deterministic.
# RESULT (l4v4_audit.py -> mapping-audit-l4v4.json): (a) FAILS - C4 R^2 of ES 0.378 < 0.5 and K2 Jaccard 0.691
# < 0.75 (all other Stage-2 rules pass; T 0.954); (b) passes (T >= 0.8 in 6/6 fresh draws 15-20), (c) passes
# (0.002), (d) K5 passes -> NOT ADMITTED; L4 is not used.
L4V4_LOBE_AMP, L4V4_LOBES_POS, L4V4_LOBES_NEG = 0.25, 5, 2
L4V4_SIZE = (0.38, 0.58)
L4V4_LW = (0.3, 3.5)
L4V4_FILL, L4V4_EDGE = 0.5, (0.5, 0.0)
L4V4_SHEAR = 0.30


def l4v4_contour(z, n=L4V2_N):
    """Contour of L4 v4 in data units (size, lobes, raggedness and lean applied) and the outline style."""
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    s = float(np.clip((1 - z["A"]) / 2, 0, 1))
    o = float(np.clip(z["O"], -1, 1))
    r = (1 - s) + s * _l4v2_star_radius(th)
    lobes = L4V4_LOBES_POS if o > 0 else L4V4_LOBES_NEG
    r = r * (1 + L4V4_LOBE_AMP * abs(o) * np.cos(lobes * (th - np.pi / 2)))
    r = r * np.sqrt(np.pi / (0.5 * np.mean(r ** 2) * 2 * np.pi))            # constant area pi
    g = float(L4V2_RAG_MAX * np.clip((1 - z["ES"]) / 2, 0, 1))
    rag = np.sin(np.outer(th, L4V2_FREQS) + L4V2_PHASES).sum(1)
    rag = rag / np.abs(np.sin(np.outer(np.linspace(0, 2 * np.pi, 20000), L4V2_FREQS) + L4V2_PHASES).sum(1)).max()
    r = r * (1 + g * rag)
    e = float(np.clip((z["E"] + 1) / 2, 0, 1))
    size = L4V4_SIZE[0] + (L4V4_SIZE[1] - L4V4_SIZE[0]) * e
    x, y = size * r * np.cos(th), size * r * np.sin(th)
    x = x + L4V4_SHEAR * float(np.clip(z["acquiescence"], -1, 1)) * y
    t = float(np.clip((z["extremity"] + 1) / 2, 0, 1))
    style = {"lw": L4V4_LW[0] + (L4V4_LW[1] - L4V4_LW[0]) * t,
             "edge_grey": L4V4_EDGE[0] + (L4V4_EDGE[1] - L4V4_EDGE[0]) * t}
    return np.column_stack([x, y]), style


def l4_shape_v4(ax, z):
    """L4 v4, shape on 6 dimensions (A star, O lobes, ES raggedness, E size, extremity outline, acquiescence lean)."""
    xy, st = l4v4_contour(z)
    ax.add_patch(Polygon(xy, fc=str(L4V4_FILL), ec=str(round(st["edge_grey"], 6)), lw=st["lw"], joinstyle="round"))
    ax.set_xlim(-1.3, 1.3); ax.set_ylim(-1.3, 1.3); ax.set_aspect("equal"); ax.axis("off")


# ---- L4 v5 (LAST iteration; rule pre-registered in knowledge/_meta/log.md): v4 with ONE change of the ES channel:
# raggedness amplitude 0.09 -> 0.22, six fixed frequencies from 11-31 (11, 13, 17, 19, 23, 29: primes, pairwise
# incommensurate periods; phases unchanged = L4V2_PHASES), outline width limited to 0.3-2.0 pt (was 0.3-3.5).
# Everything else exactly as v4 (A star, O lobes, area pi, E size 0.38-0.58, extremity outline grey, acq lean).
# Constants and source sha256 frozen in prototypes/l4v5-constants.json before the audit.
# RESULT (l4v5_audit.py -> mapping-audit-l4v5.json): (a) FAILS - C4 R^2 of ES 0.359 < 0.5 (C1, C2, C6 T 0.957,
# K1 pass; K2 0.664 reported); (b) 6/6, (c) 0.002, (d) K5 pass -> NOT ADMITTED; L4 finally not used.
L4V5_RAG_MAX = 0.22
L4V5_FREQS = np.array([11, 13, 17, 19, 23, 29])
L4V5_LW = (0.3, 2.0)


def l4v5_contour(z, n=L4V2_N):
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    s = float(np.clip((1 - z["A"]) / 2, 0, 1))
    o = float(np.clip(z["O"], -1, 1))
    r = (1 - s) + s * _l4v2_star_radius(th)
    lobes = L4V4_LOBES_POS if o > 0 else L4V4_LOBES_NEG
    r = r * (1 + L4V4_LOBE_AMP * abs(o) * np.cos(lobes * (th - np.pi / 2)))
    r = r * np.sqrt(np.pi / (0.5 * np.mean(r ** 2) * 2 * np.pi))            # constant area pi
    g = float(L4V5_RAG_MAX * np.clip((1 - z["ES"]) / 2, 0, 1))
    rag = np.sin(np.outer(th, L4V5_FREQS) + L4V2_PHASES).sum(1)
    rag = rag / np.abs(np.sin(np.outer(np.linspace(0, 2 * np.pi, 20000), L4V5_FREQS) + L4V2_PHASES).sum(1)).max()
    r = r * (1 + g * rag)
    e = float(np.clip((z["E"] + 1) / 2, 0, 1))
    size = L4V4_SIZE[0] + (L4V4_SIZE[1] - L4V4_SIZE[0]) * e
    x, y = size * r * np.cos(th), size * r * np.sin(th)
    x = x + L4V4_SHEAR * float(np.clip(z["acquiescence"], -1, 1)) * y
    t = float(np.clip((z["extremity"] + 1) / 2, 0, 1))
    style = {"lw": L4V5_LW[0] + (L4V5_LW[1] - L4V5_LW[0]) * t,
             "edge_grey": L4V4_EDGE[0] + (L4V4_EDGE[1] - L4V4_EDGE[0]) * t}
    return np.column_stack([x, y]), style


def l4_shape_v5(ax, z):
    """L4 v5 = v4 with a coarser, stronger ES raggedness (0.22; frequencies 11-29) and a thinner outline (<= 2 pt)."""
    xy, st = l4v5_contour(z)
    ax.add_patch(Polygon(xy, fc=str(L4V4_FILL), ec=str(round(st["edge_grey"], 6)), lw=st["lw"], joinstyle="round"))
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
