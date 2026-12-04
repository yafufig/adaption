"""Rich procedural renderer (v0.3 prototype). Synthetic profiles only.

Every image is a deterministic function of (profile, nuisance seed):
  signal parameters   <- profile (6 numbers in [-1, 1]) via a fixed mapping
  nuisance parameters <- seed (positions, rotations, phases, per-object jitter)
so the share of image variation that carries the person is controlled by NUISANCE.

3D: CPU sphere-tracing (numpy) of 3D Gielis supershapes with smooth domain warp,
    blended by smooth-min (overlaps merge like metaballs); Blinn-Phong gloss with
    Fresnel rim; multicolour cosine palettes; materials mixed per surface point by a
    smooth noise mask: glossy, matte, furry (strands drawn along projected normals).
2D: closed Fourier contours with a dominant k-fold term (k = symmetry axes),
    shaded as 2.5D relief (height from distance transform) or flat gradients,
    with the same gloss / fur materials.
"""
import colorsys
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy import ndimage

DIMS = ("E", "A", "ES", "O", "extremity", "acquiescence")
TAU = 2 * np.pi


# ---------------------------------------------------------------- utilities
def lerp(t, lo, hi):
    return lo + (hi - lo) * (np.clip(t, -1, 1) + 1) / 2


def palette(t, a, b, c, d):
    """Inigo Quilez cosine palette: smooth multicolour ramps."""
    return np.clip(a + b * np.cos(TAU * (c * t[..., None] + d)), 0, 1)


def rotation(rng):
    q = rng.normal(size=4); q /= np.linalg.norm(q)
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def superformula(t, m, n1, n2, n3):
    u = m * t / 4
    return (np.abs(np.cos(u)) ** n2 + np.abs(np.sin(u)) ** n3 + 1e-9) ** (-1 / n1)


def smooth_noise(p, freqs, phases):
    """Sum of a few sines: smooth, cheap, seedable 3D noise."""
    return sum(np.sin(p @ f + ph) for f, ph in zip(freqs, phases)) / len(freqs)


# ---------------------------------------------------------------- parameters
def scene_params(z, nuisance, seed, mapping="congruent"):
    """Signal from profile z (dict), nuisance from seed. nuisance in [0, 1]."""
    if mapping == "anti":
        z = {k: -v for k, v in z.items()}
    rng = np.random.default_rng(seed)
    jit = lambda s=1.0: nuisance * s * rng.uniform(-1, 1)
    count = int(np.clip(round(lerp(z["E"], 2, 7) + 2 * jit()), 1, 9))
    objs = []
    for i in range(count):
        objs.append(dict(
            center=np.array([rng.uniform(-0.9, 0.9), rng.uniform(-0.9, 0.9), rng.uniform(-0.4, 0.4)]) * lerp(z["acquiescence"], 0.9, 0.6),
            scale=lerp(z["acquiescence"], 0.42, 0.55) * lerp(-z["E"], 0.8, 1.15) * (1 + 0.35 * jit()),
            rot=rotation(rng),
            m1=int(np.clip(round(lerp(z["O"], 3, 9) + 3 * jit()), 2, 12)),   # symmetry axes, azimuth
            m2=int(np.clip(round(lerp(z["O"], 2, 6) + 2 * jit()), 1, 8)),    # symmetry axes, elevation
            n1=float(np.exp(lerp(z["A"], np.log(0.35), np.log(4.0)) + 0.6 * jit())),  # spiky -> round
            warp_amp=lerp(-z["ES"], 0.03, 0.28) * (1 + 0.5 * jit()),          # irregularity
            warp_freq=lerp(-z["ES"], 1.5, 5.0),
            warp_phase=rng.uniform(0, TAU, 3),
            gloss=float(np.clip(lerp(z["E"], 0.1, 1.0) + 0.3 * jit(), 0, 1)),
            fur=float(np.clip(lerp(z["A"], 0.0, 0.9) + 0.3 * jit(), 0, 1)),
            mask_freqs=[rng.normal(0, 2.5, 3) for _ in range(3)], mask_phases=rng.uniform(0, TAU, 3),
            hue=rng.uniform(0, 1),
        ))
    grid = np.linspace(-np.pi, np.pi, 4001)
    for o in objs:
        o["r1max"] = superformula(grid, o["m1"], o["n1"], 1.7, 1.7).max()
        o["r2max"] = superformula(grid / 2, o["m2"], o["n1"], 1.7, 1.7).max()
    pal = dict(
        a=np.full(3, lerp(z["E"] + 0.5 * z["ES"], 0.35, 0.62)),
        b=np.full(3, lerp(z["E"], 0.18, 0.45) * lerp(z["extremity"], 0.8, 1.2)),
        c=np.full(3, lerp(z["O"], 0.4, 1.6)),                          # colour variety
        d=np.array([0.0, 0.33, 0.67]) * lerp(z["O"], 0.3, 1.0) + (0.0 if z["E"] > 0 else 0.5) + jit(0.1),
    )
    bg = lerp(z["ES"], 0.12, 0.85)
    return dict(objs=objs, pal=pal, bg=bg, smooth_k=lerp(z["A"], 0.015, 0.09))


# ---------------------------------------------------------------- 3D
def object_sdf(p, o):
    q = (p - o["center"]) @ o["rot"] / o["scale"]
    q = q + o["warp_amp"] * np.sin(o["warp_freq"] * q[:, [1, 2, 0]] + o["warp_phase"])
    r = np.linalg.norm(q, axis=1) + 1e-9
    th = np.arctan2(q[:, 1], q[:, 0])
    ph = np.arcsin(np.clip(q[:, 2] / r, -1, 1))
    r1 = superformula(th, o["m1"], o["n1"], 1.7, 1.7)
    r2 = superformula(ph, o["m2"], o["n1"], 1.7, 1.7)
    r1, r2 = r1 / o["r1max"], r2 / o["r2max"]  # batch-independent normalisation
    R = 0.55 * r2 * np.sqrt((r1 * np.cos(ph)) ** 2 + np.sin(ph) ** 2)
    return (r - R) * o["scale"] * 0.45


def scene_sdf(p, params, with_id=False):
    ds = np.stack([object_sdf(p, o) for o in params["objs"]])
    k = params["smooth_k"]
    d = -k * np.log(np.exp(-ds / k).sum(0) + 1e-12)  # smooth union (log-sum-exp smin)
    return (d, ds.argmin(0)) if with_id else d


def render_3d(params, size=192):
    ys, xs = np.mgrid[1:-1:size * 1j, -1:1:size * 1j]
    ro = np.column_stack([xs.ravel() * 1.05, ys.ravel() * 1.05, np.full(xs.size, 2.5)])
    rd = np.column_stack([xs.ravel() * 0.15, ys.ravel() * 0.15, -np.ones(xs.size)])
    rd /= np.linalg.norm(rd, axis=1, keepdims=True)
    t = np.zeros(xs.size); hit = np.zeros(xs.size, bool); alive = np.ones(xs.size, bool)
    for _ in range(110):
        idx = np.where(alive)[0]
        if idx.size == 0:
            break
        d = scene_sdf(ro[idx] + t[idx, None] * rd[idx], params)
        t[idx] += np.maximum(d, 1e-3)
        done = d < 2e-3
        hit[idx[done]] = True
        alive[idx[done | (t[idx] > 6)]] = False
    # background: soft vertical gradient in the palette
    pal = params["pal"]
    bgc = palette(0.5 + 0.25 * ys.ravel(), pal["a"] * 0 + params["bg"], pal["b"] * 0.25, pal["c"], pal["d"])
    img = bgc.copy()
    hidx = np.where(hit)[0]
    furmask = np.zeros(xs.size); normal2d = np.zeros((xs.size, 2)); basecol = np.zeros((xs.size, 3))
    if hidx.size:
        p = ro[hidx] + t[hidx, None] * rd[hidx]
        e = 1.5e-3
        n = np.column_stack([scene_sdf(p + e * v, params) - scene_sdf(p - e * v, params) for v in np.eye(3)])
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9
        _, oid = scene_sdf(p, params, with_id=True)
        L = np.array([-0.5, 0.7, 0.6]); L /= np.linalg.norm(L)
        V = -rd[hidx]
        H = L + V; H /= np.linalg.norm(H, axis=1, keepdims=True)
        gloss = np.array([o["gloss"] for o in params["objs"]])[oid]
        fur = np.array([o["fur"] for o in params["objs"]])[oid]
        hue = np.array([o["hue"] for o in params["objs"]])[oid]
        # material mask: smooth noise decides glossy vs furry per surface point
        mval = np.zeros(len(hidx))
        for j, o in enumerate(params["objs"]):
            sel = oid == j
            if sel.any():
                mval[sel] = smooth_noise(p[sel], o["mask_freqs"], o["mask_phases"])
        fm = np.clip((mval - (1 - 2 * fur)) * 3, 0, 1) * (fur > 0.05)
        tcol = hue + 0.35 * (n @ np.array([0.3, 0.8, 0.5])) + 0.25 * smooth_noise(p, [np.array([1.3, -0.7, 0.9])], [0.0])
        base = palette(tcol, pal["a"], pal["b"], pal["c"], pal["d"])
        diff = np.clip(n @ L, 0, 1)
        wrap = np.clip((n @ L + 0.6) / 1.6, 0, 1)  # soft wrap lighting for fur
        shin = 8 + 240 * gloss
        spec = np.clip((n * H).sum(1), 0, 1) ** shin * (0.3 + 1.2 * gloss)
        fres = (1 - np.clip((n * V).sum(1), 0, 1)) ** 4 * (0.15 + 0.6 * gloss)
        ao = np.clip(0.55 + 0.45 * n[:, 1], 0, 1)
        shiny = base * (0.18 + 0.82 * diff)[:, None] * ao[:, None] + (spec + fres)[:, None]
        furry = base * (0.25 + 0.65 * wrap)[:, None]
        img[hidx] = np.clip((1 - fm)[:, None] * shiny + fm[:, None] * furry, 0, 1)
        furmask[hidx] = fm; normal2d[hidx] = n[:, :2]; basecol[hidx] = base * (0.35 + 0.65 * wrap)[:, None]
    img = img.reshape(size, size, 3)
    return add_fur(img, furmask.reshape(size, size), normal2d.reshape(size, size, 2), basecol.reshape(size, size, 3), params)


# ---------------------------------------------------------------- fur strands
def add_fur(img, furmask, n2d, basecol, params, density=0.5, seed=0):
    size = img.shape[0]; up = 3
    canvas = Image.fromarray((img * 255).astype(np.uint8)).resize((size * up, size * up), Image.LANCZOS)
    draw = ImageDraw.Draw(canvas, "RGBA")
    rng = np.random.default_rng(seed)
    ys, xs = np.where(furmask > 0.3)
    if ys.size:
        pick = rng.choice(ys.size, size=int(ys.size * density), replace=ys.size < int(ys.size * density))
        for k in pick:
            y, x = ys[k], xs[k]
            nx, ny = n2d[y, x]
            length = (2 + 5 * furmask[y, x]) * up * (0.6 + 0.8 * rng.random())
            ang = np.arctan2(-ny, nx) + rng.normal(0, 0.35)
            curl = rng.normal(0, 0.25)
            pts = [(x * up, y * up)]
            for s in range(1, 4):
                a = ang + curl * s
                px, py = pts[-1]
                pts.append((px + np.cos(a) * length / 3, py + np.sin(a) * length / 3))
            c = basecol[y, x]
            tip = np.clip(c * 1.35 + 0.08, 0, 1)
            draw.line(pts, fill=tuple(int(v * 255) for v in tip) + (170,), width=max(1, up // 2))
    return np.asarray(canvas.filter(ImageFilter.GaussianBlur(0.6)).resize((size, size), Image.LANCZOS)) / 255.0


# ---------------------------------------------------------------- 2D / 2.5D
def render_2d(params, size=192, relief=True, seed=0):
    rng = np.random.default_rng(seed + 7)
    pal = params["pal"]
    ys, xs = np.mgrid[1:-1:size * 1j, -1:1:size * 1j]
    img = palette(0.5 + 0.25 * ys, pal["a"] * 0 + params["bg"], pal["b"] * 0.25, pal["c"], pal["d"])
    furmask = np.zeros((size, size)); n2d = np.zeros((size, size, 2)); basecol = np.zeros((size, size, 3))
    for o in params["objs"]:
        th = np.linspace(0, TAU, 720, endpoint=False)
        k = o["m1"]
        smooth = 1.2 + 1.5 * min(o["n1"], 4) / 4                     # rounder -> faster harmonic decay
        r = 1 + 0.35 * np.cos(k * th + o["warp_phase"][0]) * (1 if o["n1"] < 1.5 else 0.5)
        for h in range(2, 9):
            r += o["warp_amp"] * 1.5 * rng.normal() / h ** smooth * np.cos(h * th + rng.uniform(0, TAU))
        r = np.maximum(r, 0.15)
        sx, sy = rng.uniform(0.7, 1.4), 1.0                           # elongation
        rot = rng.uniform(0, TAU)
        cx, cy = o["center"][:2] * 0.85
        X = cx + o["scale"] * r * sx * np.cos(th + rot)
        Y = cy + o["scale"] * r * sy * np.sin(th + rot)
        mask_img = Image.new("L", (size, size), 0)
        ImageDraw.Draw(mask_img).polygon([((x + 1) / 2 * size, (1 - y) / 2 * size) for x, y in zip(X, Y)], fill=255)
        m = np.asarray(mask_img) > 0
        if not m.any():
            continue
        dist = ndimage.distance_transform_edt(m)
        h = np.sqrt(dist / (dist.max() + 1e-9)) if relief else m * 0.5
        gy, gx = np.gradient(ndimage.gaussian_filter(h.astype(float), 1.2))
        n = np.dstack([-gx * 8, gy * 8, np.ones_like(h)]); n /= np.linalg.norm(n, axis=2, keepdims=True)
        L = np.array([-0.5, 0.7, 0.6]); L /= np.linalg.norm(L)
        H = L + np.array([0, 0, 1.0]); H /= np.linalg.norm(H)
        diff = np.clip(n @ L, 0, 1); spec = np.clip(n @ H, 0, 1) ** (8 + 240 * o["gloss"]) * (0.3 + 1.2 * o["gloss"])
        tcol = o["hue"] + 0.4 * h + 0.2 * np.sin(3 * xs + 2 * ys + o["warp_phase"][1])
        base = palette(tcol, pal["a"], pal["b"], pal["c"], pal["d"])
        mval = np.sin(o["mask_freqs"][0][0] * xs * 2 + o["mask_phases"][0]) * np.cos(o["mask_freqs"][1][1] * ys * 2 + o["mask_phases"][1])
        fm = np.clip((mval - (1 - 2 * o["fur"])) * 3, 0, 1) * (o["fur"] > 0.05) * m
        shiny = base * (0.2 + 0.8 * diff)[..., None] + spec[..., None]
        col = np.clip((1 - fm[..., None]) * shiny + fm[..., None] * base * 0.85, 0, 1)
        img = np.where(m[..., None], col, img)
        furmask = np.where(m, fm, furmask)
        edge_n = np.dstack([gx, -gy]); edge_n /= np.linalg.norm(edge_n, axis=2, keepdims=True) + 1e-9
        n2d = np.where(m[..., None], -edge_n, n2d)
        basecol = np.where(m[..., None], base * 0.9, basecol)
    return add_fur(img, furmask, n2d, basecol, params, density=0.35, seed=seed)


def render(z, seed, mode="3d", nuisance=0.6, mapping="congruent", size=192):
    params = scene_params(z, nuisance, seed, mapping)
    return render_3d(params, size) if mode == "3d" else render_2d(params, size, relief=(mode == "2.5d"), seed=seed)


if __name__ == "__main__":
    import time
    out = sys.argv[1]
    profiles = {
        "low A, low ES (spiky, irregular, dark)": dict(E=-0.2, A=-0.9, ES=-0.9, O=-0.2, extremity=0.5, acquiescence=0),
        "high A, high ES (round, smooth, furry)": dict(E=0.1, A=0.9, ES=0.8, O=0, extremity=0, acquiescence=0),
        "high E, high O (many, glossy, varied)": dict(E=0.9, A=0.2, ES=0.3, O=0.9, extremity=0.3, acquiescence=0.3),
        "low E, low O (few, matte, simple)": dict(E=-0.9, A=0, ES=0, O=-0.9, extremity=-0.3, acquiescence=-0.3),
    }
    cols = [("3d", 1), ("3d", 2), ("2.5d", 1), ("2d", 3)]
    tiles = []
    t0 = time.time()
    for z in profiles.values():
        row = [render(z, seed, mode) for mode, seed in cols]
        tiles.append(np.hstack([np.pad(r, ((3, 3), (3, 3), (0, 0)), constant_values=1) for r in row]))
    grid = np.vstack(tiles)
    Image.fromarray((grid * 255).astype(np.uint8)).resize((grid.shape[1] * 2, grid.shape[0] * 2), Image.LANCZOS).save(out)
    print(out, f"{(time.time() - t0) / 16:.1f}s per image")
