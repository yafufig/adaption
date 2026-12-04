"""Perception pilot: which visual channels can a hosted VLM actually see?

Synthetic images only (no respondent data). One channel is varied over 5 levels while
all other visual parameters stay at neutral defaults; nuisance (positions, rotations,
phases) comes from a seed. The VLM rates every attribute of each image (JSON), which
gives a manipulated-channel x rated-attribute matrix: diagonal = perceptibility,
off-diagonal = crosstalk.

usage: perception_pilot.py render OUTDIR
       perception_pilot.py ask OUTDIR MODEL [--workers 8] [--reasoning none]
       perception_pilot.py analyze OUTDIR RESULT.json
"""
import argparse
import base64
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.stats import spearmanr

from rich_render import TAU, render_2d, render_3d, rotation, superformula

LEVELS = 5
SEEDS = (11, 12)
MODES = ("3d", "2.5d")
DEFAULT = dict(count=4, roundness=1.2, points=5, irregularity=0.08, gloss=0.5, fur=0.0, brightness=0.5,
               saturation=0.3, variety=0.8, warmth=0.0, size=0.45, merging=0.03, background=0.5)
CHANNELS = {
    "count": [1, 2, 4, 7, 10],
    "roundness": [0.3, 0.6, 1.2, 2.5, 5.0],
    "points": [2, 3, 5, 8, 12],
    "irregularity": [0.0, 0.07, 0.14, 0.21, 0.28],
    "gloss": [0.0, 0.25, 0.5, 0.75, 1.0],
    "fur": [0.0, 0.25, 0.5, 0.75, 1.0],
    "brightness": [0.3, 0.4, 0.5, 0.6, 0.7],
    "saturation": [0.08, 0.18, 0.3, 0.42, 0.52],
    "variety": [0.15, 0.5, 0.9, 1.3, 1.8],
    "warmth": [0.5, 0.375, 0.25, 0.125, 0.0],   # palette phase: 0.5 cool ... 0.0 warm
    "size": [0.3, 0.38, 0.45, 0.53, 0.62],
    "merging": [0.005, 0.03, 0.08, 0.15, 0.3],
    "background": [0.1, 0.3, 0.5, 0.7, 0.9],
}
QUESTION = """Look at this abstract computer-generated image and rate its visual properties.
Return only JSON with these keys:
"count": number of separate objects (integer),
"roundness": 1 = spiky/angular ... 7 = round/smooth outline,
"points": typical number of lobes, arms or points per object (integer, 0 if none),
"irregularity": 1 = regular, symmetric shapes ... 7 = irregular, distorted shapes,
"gloss": 1 = matte ... 7 = very glossy/shiny,
"fur": 1 = no fur ... 7 = fully covered in fur/hair,
"brightness": 1 = dark objects ... 7 = bright objects,
"saturation": 1 = greyish/muted colours ... 7 = vivid saturated colours,
"variety": 1 = one colour ... 7 = many different colours,
"warmth": 1 = cool colours (blue/green) ... 7 = warm colours (red/orange/yellow),
"size": 1 = objects are small in the frame ... 7 = objects fill the frame,
"merging": 1 = objects clearly separate ... 7 = objects fused into one mass,
"background": 1 = dark background ... 7 = light background."""
ATTRS = list(DEFAULT)


def build(vis, seed):
    rng = np.random.default_rng(seed)
    grid = np.linspace(-np.pi, np.pi, 4001)
    objs = []
    for _ in range(int(vis["count"])):
        o = dict(center=np.array([rng.uniform(-0.75, 0.75), rng.uniform(-0.75, 0.75), rng.uniform(-0.3, 0.3)]),
                 scale=vis["size"] * (1 + 0.1 * rng.uniform(-1, 1)) * (4 / max(vis["count"], 1)) ** 0.25,
                 rot=rotation(rng), m1=int(vis["points"]), m2=max(1, int(vis["points"]) // 2), n1=vis["roundness"],
                 warp_amp=vis["irregularity"], warp_freq=3.0, warp_phase=rng.uniform(0, TAU, 3),
                 gloss=vis["gloss"], fur=vis["fur"], mask_freqs=[rng.normal(0, 2.5, 3) for _ in range(3)],
                 mask_phases=rng.uniform(0, TAU, 3), hue=rng.uniform(0, 1))
        o["r1max"] = superformula(grid, o["m1"], o["n1"], 1.7, 1.7).max()
        o["r2max"] = superformula(grid / 2, o["m2"], o["n1"], 1.7, 1.7).max()
        objs.append(o)
    pal = dict(a=np.full(3, vis["brightness"]), b=np.full(3, vis["saturation"]), c=np.full(3, vis["variety"]),
               d=np.array([0.0, 0.1, 0.2]) + vis["warmth"])
    return dict(objs=objs, pal=pal, bg=vis["background"], smooth_k=vis["merging"])


def items():
    for ch, levels in CHANNELS.items():
        for li, val in enumerate(levels):
            for mode in MODES:
                for seed in SEEDS:
                    yield f"{ch}-{li}-{mode}-{seed}", ch, li, mode, seed, {**DEFAULT, ch: val}


def render(args):
    out = Path(args.outdir); out.mkdir(parents=True, exist_ok=True)
    for key, ch, li, mode, seed, vis in items():
        p = build(vis, seed)
        img = render_3d(p, 256) if mode == "3d" else render_2d(p, 256, relief=True, seed=seed)
        Image.fromarray((img * 255).astype(np.uint8)).save(out / f"{key}.png")
    print("rendered", len(list(out.glob("*.png"))))


def ask(args):
    from adaption import Adaption
    out = Path(args.outdir)
    cache = out / f"answers-{args.model}.jsonl"
    done = {json.loads(l)["key"] for l in cache.open()} if cache.exists() else set()
    client, lock = Adaption(), threading.Lock()

    def one(it):
        key = it[0]
        if key in done:
            return
        url = "data:image/png;base64," + base64.b64encode((out / f"{key}.png").read_bytes()).decode()
        kw = dict(model=args.model, temperature=0, seed=0, max_tokens=1500, store=False, response_format={"type": "json_object"},
                  messages=[{"role": "user", "content": [{"type": "text", "text": QUESTION}, {"type": "image_url", "image_url": {"url": url}}]}])
        if args.reasoning:
            kw["reasoning_effort"] = args.reasoning
        for attempt in range(3):
            try:
                r = client.chat.completions.create(**kw)
                ans = json.loads(r.choices[0].message.content.strip().strip("`").removeprefix("json"))
                rec = {"key": key, "answer": ans, "prompt_tokens": r.usage.prompt_tokens, "completion_tokens": r.usage.completion_tokens}
                break
            except Exception as error:
                rec = {"key": key, "error": str(error)[:200]}
        with lock, cache.open("a") as s:
            s.write(json.dumps(rec) + "\n")

    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(one, items()))
    print("done", sum(1 for _ in cache.open()))


def analyze(args):
    out = Path(args.outdir)
    meta = {it[0]: it[1:4] for it in items()}
    result = {}
    for cache in sorted(out.glob("answers-*.jsonl")):
        model = cache.stem.removeprefix("answers-")
        recs = [json.loads(l) for l in cache.open()]
        ok = [r for r in recs if "answer" in r]
        res = {"calls": len(recs), "parsed": len(ok), "prompt_tokens": sum(r["prompt_tokens"] for r in ok),
               "completion_tokens": sum(r["completion_tokens"] for r in ok)}
        for mode in MODES:
            mat = {}
            for ch in CHANNELS:
                rows = [(meta[r["key"]][1], r["answer"]) for r in ok if meta[r["key"]][0] == ch and meta[r["key"]][2] == mode]
                lv = np.array([x for x, _ in rows])
                mat[ch] = {}
                for a in ATTRS:
                    y = np.array([float(ans.get(a, np.nan)) if isinstance(ans.get(a), (int, float)) else np.nan for _, ans in rows])
                    m = np.isfinite(y)
                    mat[ch][a] = float(spearmanr(lv[m], y[m])[0]) if m.sum() > 3 and np.ptp(y[m]) > 0 else 0.0
            res[mode] = {"matrix_spearman": mat,
                         "diagonal": {ch: mat[ch][ch] for ch in CHANNELS},
                         "max_offdiagonal_abs": {ch: max(abs(v) for a, v in mat[ch].items() if a != ch) for ch in CHANNELS}}
        result[model] = res
    Path(args.result).write_text(json.dumps({"note": "synthetic images; Spearman(level, rating) over 5 levels x 2 seeds", **result}, indent=1) + "\n")
    for model, res in result.items():
        print(model, {m: {k: round(v, 2) for k, v in res[m]["diagonal"].items()} for m in MODES})


if __name__ == "__main__":
    pa = argparse.ArgumentParser()
    sub = pa.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("render"); r.add_argument("outdir")
    a = sub.add_parser("ask"); a.add_argument("outdir"); a.add_argument("model"); a.add_argument("--workers", type=int, default=8); a.add_argument("--reasoning")
    z = sub.add_parser("analyze"); z.add_argument("outdir"); z.add_argument("result")
    args = pa.parse_args()
    {"render": render, "ask": ask, "analyze": analyze}[args.cmd](args)
