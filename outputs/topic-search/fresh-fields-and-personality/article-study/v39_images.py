"""Plan amendment v3.9 (images): V-M2-lite (forecast from a picture of the history) and E11e (cross-modal person kernel).

Plan: input/ideas/text-vs-cohort-plan-v3.9.md (pre-registered, exploratory, IPIP-4 only; IPIP-5 is never loaded here).
Basis: Huh, Cheung, Wang, Isola (2024), The Platonic Representation Hypothesis (ICML, PMLR 235).

PICTURES (deterministic, no nuisance; PNG in work/v39/img, never in git)
  L1a "bars"  20 horizontal bars, one per history item in codebook order (= load_ipip history columns: EXT1..10,
              AGR1..10 for h0; EST1..10, OPN1..10 for h1), each labelled "j. <statement text>" (the same
              whitespace-normalised texts as the R5 prompts); common axis 1 (disagree) .. 5 (agree); bars start at 0.5 so
              that a rating of 1 is visible. 768 x 768 px, RGB.
  L6 rich 3D  prototypes/rich_render.render(z, seed=0, mode="3d", nuisance=0.0, size=256) on the six-number profile of
              the history (prototypes/pretest_vlm.profile: keyed scores of the two history domains, the other two at 0,
              extremity, acquiescence). nu = 0 removes the profile-independent jitter; the placement seed is the same
              (0) for every person, so the picture is a function of the profile only.
  Files: l1a-<pid>-h<h>-<cond>.png, l6-<pid>-h<h>.png; pid = test index (test) or 100000 + index (train).
  Scope: test 0-399 L1a real + L6 (E11e); test 0-199 L1a perm0..perm3 (V-M2-lite); train 0-49 L1a real (k, m_j).

ASSUMPTIONS (stated before any forecast was seen; checked in code where possible -> JSON `checks`)
  V1. The within-key permutations shown in pictures are exactly those of the R5 text prompts for the same people:
      rng = default_rng(1974) once for the split block test[0:200], history by history, 4 draws each
      (adapter_identity_r5.jobs_for, used by r5_scheduler for block test 0-200). Checked bit-for-bit against the
      answers parsed from the R5 text prompts (`check`).
  V2. The picture carries the 20 answers losslessly for a reader: checked by rendering-back (pixel bar lengths decode
      to the answers for every PNG, `check`) and by the VLM transcription probe (task 3; 2 calls, descriptive).
  V3. Forecast = expectation of the parsed probabilities (R5 parser). An invalid record (no parseable JSON after 3
      seeds) is replaced by the training item mean P1_j and counted (as R5).
  V4. People are independent units: MSE, Delta, L/D bootstrap people (10 000 draws, seed 42). Matched pairs
      (pairs_and_draws, split seed 8149) are the unit of C; pair bootstrap 10 000 draws, seed 42.
  V5. k for C~ = SD_between(P4 on training 0..49) / SD_between(X on training 0..49) (r7.scale_factor); P4 on training
      people is R7's 5-fold cross-fit on the 2 000 (KFold seed 0), X's forecasts are the hosted model's on the same
      50 people (no cross-fit needed: X was not fitted on them). Same k rule for both channels (picture, text).
  V6. L/D (plan v3 par. 3): primary = same-people level correction X - (m_j(X, train 0..49) - ybar_j(0..49)),
      P1 = training item mean over 2 000 (as T5-analyze T6); sensitivity = R7-literal m_j(X, 0..49) against P1.
  V7. Text channel = R5 base cache work/r5/test-<model>.jsonl (keys i|h|real, i|h|permd) and
      train-<model>.jsonl (100000+i|h|real); compared on the same people and the same pairs (paired bootstrap).
  E1. (E11e) Person kernels 400 x 400: cosine of representations (primary), centred cosine (descriptive); "reality" =
      Pearson r between people's answer vectors of the history (20 items) and of the target C (10 items); a person
      with constant answers has r = 0 with everybody (counted). Kernels are computed per history; metrics are
      reported per history and as the mean over the two histories.
  E2. Mutual-kNN (k = 10; self excluded, ties -> lower index, as platonic-rep), RSA (Spearman of the 79 800
      upper-triangle entries), linear CKA of the centred kernels. Null: random relabelling of people of one kernel
      (1 000, seed 1111). People bootstrap 1 000, seed 4343: duplicated people are excluded from kNN and RSA (pairs of
      copies), CKA uses the resampled matrices (as E11 A6).
  E3. (H18, plan v3.13) Three person kernels per history: R1 text -> LLM (text_mean), R2 picture -> the same multimodal
      LLM (image-token mean), R3 picture -> I-JEPA facebook/ijepa_vith14_1k (patch-token mean, last layer, official
      224 px preprocessing); each against the history-answer and C-answer kernels, plus R1~R2, R1~R3, R2~R3;
      contrasts R3-R2, R2-R1, R3-R1 by the same people bootstrap. Inference on the last layer, mid layer point only.
  No distributional assumption: all intervals are percentile bootstraps.

Seeds: 1974 (permutations), 42 (person/pair bootstrap), 8149 (pairing), 0 (KFold), 1111 (E11e null), 4343 (E11e boot).

Subcommands
  render                 PNGs (multiprocessing, 3 workers)
  check                  V1 and V2 (pixel decoding of every L1a PNG); writes checks into v39-images.json
  probe                  <= 4 paid calls: 2 format probes (r5_scheduler.PacedCaller, train person 100000) and 2
                         transcription probes; caches in work/v39 (never work/r5). Run through tools/adaption_env.py.
  analyze                V-M2-lite metrics from work/r5/img-*-<model>.jsonl (+ text caches) -> v39-images.json
  e11e-pack              work/v39/e11e-upload/ (+ .tar): PNG, texts of the histories (no targets), manifest, GPU script
  e11e-analyze           work/v39/e11e/e11e-<model>.npz (+ e11e-ijepa_vith14_1k.npz) -> e11e-crossmodal.json (E11e, H18)
Scheduler hook: scheduler_jobs(block, data) is called by r5_scheduler for variant "img".
"""

import argparse
import base64
import functools
import hashlib
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "3")
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "prototypes"))
WORK = HERE.parents[3] / "work"
ZIP = WORK / "adapter-evidence" / "ipip50.zip"
V39 = WORK / "v39"
IMG = V39 / "img"
UPLOAD = V39 / "e11e-upload"
E11E_IN = V39 / "e11e"
OUT_JSON = HERE / "v39-images.json"
E11E_JSON = HERE / "e11e-crossmodal.json"
GPU_SCRIPT = HERE / "e11e_crossmodal_gpu.py"

from adapter_identity_r5 import OFFSET, PERMS, TARGET, INSTRUCTION, clean, parse  # noqa: E402

MODELS = ("gemma-4-31b-it", "qwen3.5-397b")
CONDS = ("real",) + tuple(f"perm{d}" for d in range(PERMS))
TEST_ALL = 400          # E11e people (test 0..399)
TEST_VM2 = 200          # V-M2-lite people (test 0..199), perm scope = block test[0:200]
TRAIN_K = 50            # training people 0..49 for k and m_j
L1A_PX, L6_PX, L6_SEED = 768, 256, 0
PRIMARY_K = 10
B_NULL, SEED_NULL, B_BOOT, SEED_BOOT = 1000, 1111, 1000, 4343

# R5 base instruction with the history moved into the picture (only the first sentence changes).
IMG_INSTRUCTION = INSTRUCTION.replace(
    "Below are one person's ratings of personality statements on a scale from 1 (disagree) to 5 (agree).",
    "The chart shows one person's ratings of 20 numbered personality statements on a scale from 1 (disagree) to "
    "5 (agree); the length of each bar is the rating.")
assert IMG_INSTRUCTION != INSTRUCTION
READ_PROMPT = ("The chart shows one person's ratings of 20 numbered statements on a scale from 1 (disagree) to 5 "
               "(agree); the length of each bar is the rating. Read the rating of every statement from the chart. "
               'Return only JSON of the form {"ratings": [r1, r2, ..., r20]} with the 20 integer ratings in the '
               "order of the statement numbers 1 to 20.")
# R3 template, history part only (E11e text representation; no target statement, no answers outside the history)
R3_HEAD = ("Below are one person's ratings of personality statements on a scale from 1 (disagree) to 5 (agree).")


# ---- data ---------------------------------------------------------------------------------------------------

def load():
    from adapter_identity_ipip import load_ipip
    train, test, statements, histories, *_ = load_ipip(ZIP, offset=OFFSET)
    return train, test, statements, histories


def perm_rows(people, histories):
    """V1: the R5 permutations for the block `people` (rng 1974 once per block, history by history)."""
    from adapter_identity_audit import shuffle_within_key
    rng = np.random.default_rng(1974)
    out = []
    for cols, groups in histories:
        known = people[:, cols]
        out.append([shuffle_within_key(known, groups, rng) for _ in range(PERMS)])
    return out          # out[h][d]: (n, 20) answers in the order of cols


def six_profile(row, cols):
    from pretest_vlm import profile
    return profile(np.asarray(row[cols]), cols)


def history_text(statements, cols, answers):
    lines = "\n".join(f"- {clean(statements[c])} → {int(answers[c])}" for c in cols)
    return f"{R3_HEAD}\n\n{lines}"


def img_name(kind, pid, h, cond="real"):
    return f"l1a-{pid}-h{h}-{cond}.png" if kind == "l1a" else f"l6-{pid}-h{h}.png"


# ---- rendering ----------------------------------------------------------------------------------------------

def draw_l1a(labels, values, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image
    fig = plt.figure(figsize=(L1A_PX / 100, L1A_PX / 100), dpi=100)
    ax = fig.add_axes([0.47, 0.09, 0.5, 0.86])
    y = np.arange(len(values))
    ax.barh(y, np.asarray(values, float) - 0.5, left=0.5, height=0.62, color="0.25")
    ax.set_xlim(0.5, 5.5)
    ax.set_xticks(range(1, 6))
    ax.set_xticklabels(["1\ndisagree", "2", "3", "4", "5\nagree"], fontsize=10)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9)
    ax.invert_yaxis()
    ax.grid(axis="x", color="0.7", lw=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel("rating", fontsize=10)
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    Image.open(path).convert("RGB").save(path, optimize=True)


def draw_l6(z, path):
    from PIL import Image
    from rich_render import render as rich
    img = rich(z, L6_SEED, mode="3d", nuisance=0.0, size=L6_PX)
    Image.fromarray((np.clip(img, 0, 1) * 255).round().astype(np.uint8)).save(path, optimize=True)


def _render_task(task):
    kind, path, payload = task
    if Path(path).exists():
        return 0
    tmp = str(path) + ".tmp.png"
    (draw_l1a if kind == "l1a" else draw_l6)(*payload, tmp)
    os.replace(tmp, path)
    return 1


def render_tasks():
    train, test, statements, histories = load()
    tasks = []
    for h, (cols, _) in enumerate(histories):
        labels = [f"{j + 1}. {clean(statements[c])}" for j, c in enumerate(cols)]
        for i in range(TEST_ALL):
            tasks.append(("l1a", IMG / img_name("l1a", i, h), (labels, test[i, cols].tolist())))
            tasks.append(("l6", IMG / img_name("l6", i, h), (six_profile(test[i], cols),)))
        for i in range(TRAIN_K):
            tasks.append(("l1a", IMG / img_name("l1a", 100000 + i, h), (labels, train[i, cols].tolist())))
    perms = perm_rows(test[:TEST_VM2], histories)
    for h, (cols, _) in enumerate(histories):
        labels = [f"{j + 1}. {clean(statements[c])}" for j, c in enumerate(cols)]
        for d in range(PERMS):
            for i in range(TEST_VM2):
                tasks.append(("l1a", IMG / img_name("l1a", i, h, f"perm{d}"), (labels, perms[h][d][i].tolist())))
    return tasks


def cmd_render(args):
    from multiprocessing import Pool
    IMG.mkdir(parents=True, exist_ok=True)
    tasks = render_tasks()
    t0 = time.time()
    with Pool(args.workers) as pool:
        made = sum(pool.imap_unordered(_render_task, tasks, chunksize=8))
    size = sum(p.stat().st_size for p in IMG.glob("*.png"))
    print(json.dumps({"tasks": len(tasks), "rendered_now": made, "png_total": len(list(IMG.glob('*.png'))),
                      "mb": round(size / 1e6, 1), "seconds": round(time.time() - t0, 1)}))


# ---- checks (V1, V2) ----------------------------------------------------------------------------------------

def decode_l1a(path):
    """Read the bar lengths back from the pixels (bars are the only 0.25-grey pixels; runs found down a column
    just right of the axis origin, top to bottom = item 1..20)."""
    from PIL import Image
    a = np.asarray(Image.open(path).convert("L")).astype(int)
    wid = a.shape[1]
    x0, x1 = 0.47 * wid, 0.97 * wid                     # axes span = data 0.5 .. 5.5
    grey = np.abs(a - 64) <= 6                          # 0.25 grey = 63.75
    col = grey[:, int(x0) + 4]
    edges = np.flatnonzero(np.diff(np.r_[0, col.astype(int), 0]))
    runs = list(zip(edges[::2], edges[1::2]))
    out = []
    for r0, r1 in runs:
        row = grey[(r0 + r1) // 2]
        xs = np.flatnonzero(row[int(x0):int(x1) + 3]) + int(x0)
        out.append(0.5 + (xs.max() + 1 - x0) / (x1 - x0) * 5.0)
    return np.rint(np.array(out)).astype(int)


def cmd_check(args):
    from adapter_identity_r5 import jobs_for
    train, test, statements, histories = load()
    checks = {}
    # V1: permutations equal the R5 text prompts of block test 0-200
    perms = perm_rows(test[:TEST_VM2], histories)
    text = dict(jobs_for(test[:TEST_VM2], statements, histories, ("real", "perm"), 0))
    mism = 0
    for h, (cols, _) in enumerate(histories):
        for d in range(PERMS):
            for i in range(TEST_VM2):
                lines = text[f"{i}|h{h}|perm{d}"].split("This person's ratings:\n")[1].split("\n\n")[0].splitlines()
                vals = [int(line.rsplit("→", 1)[1]) for line in lines]
                mism += int(vals != perms[h][d][i].tolist())
    checks["V1_perms_equal_R5_text_prompts"] = {"expected": 0, "mismatching_rows": mism, "pass": mism == 0}
    # V2: pixel decoding of every L1a PNG equals the answers it was drawn from
    bad, n = [], 0
    for kind, path, payload in render_tasks():
        if kind != "l1a":
            continue
        n += 1
        if not Path(path).exists():
            bad.append(Path(path).name + ":missing")
            continue
        got = decode_l1a(path)
        if got.tolist() != [int(v) for v in payload[1]]:
            bad.append(Path(path).name)
    checks["V2_pixel_decode_l1a"] = {"expected": "20/20 for every PNG", "png": n, "failing": len(bad),
                                     "examples": bad[:5], "pass": not bad}
    checks["L6_png_present"] = {"expected": 2 * TEST_ALL, "got": len(list(IMG.glob("l6-*.png")))}
    # determinism of L6 (C1 of the audit) on 3 pictures
    from rich_render import render as rich
    det = []
    for i in range(3):
        cols = histories[0][0]
        a1 = rich(six_profile(test[i], cols), L6_SEED, mode="3d", nuisance=0.0, size=L6_PX)
        a2 = rich(six_profile(test[i], cols), L6_SEED, mode="3d", nuisance=0.0, size=L6_PX)
        det.append(bool(np.array_equal(a1, a2)))
    checks["L6_bit_deterministic"] = {"expected": "3/3", "got": f"{sum(det)}/3", "pass": all(det)}
    res = read_json(OUT_JSON)
    res["checks"] = {**res.get("checks", {}), **checks}
    write_json(OUT_JSON, res)
    print(json.dumps(checks, indent=1))


# ---- hosted VLM jobs (scheduler hook) -----------------------------------------------------------------------

def data_url(path):
    return "data:image/png;base64," + base64.b64encode(Path(path).read_bytes()).decode()


def content_for(path, text):
    """Message content (built lazily by the scheduler so that base64 strings are not held for the whole block)."""
    return [{"type": "image_url", "image_url": {"url": data_url(path)}}, {"type": "text", "text": text}]


def img_prompt_text(statements):
    targets = "\n".join(f"{k + 1}. {clean(statements[t])}" for k, t in enumerate(TARGET))
    return f"{IMG_INSTRUCTION}\n\nTarget statements:\n{targets}"


def scheduler_jobs(block, data):
    """Jobs (key, lazy content, seed) for r5_scheduler, variant "img". Keys: pid|h<h>|<cond>|img."""
    _, _, statements, histories, _ = data
    split, a, b = block["split"], block["start"], block["end"]
    if split == "train":
        offset, conds = 100000, ("real",)
    elif split == "test":
        if not (0 <= a < b <= TEST_VM2):
            raise ValueError(f"img test block must lie in 0..{TEST_VM2} (permutation scope of the rendered PNG)")
        offset, conds = 0, CONDS
    else:
        raise ValueError("variant img is defined for IPIP-4 train/test only (plan v3.9)")
    text = img_prompt_text(statements)
    jobs = []
    for h in range(len(histories)):
        for i in range(a, b):
            for cond in conds:
                path = IMG / img_name("l1a", offset + i, h, cond)
                if not path.exists():
                    raise FileNotFoundError(f"{path} (run `v39_images.py render` first)")
                jobs.append((f"{offset + i}|h{h}|{cond}|img", functools.partial(content_for, path, text), 0))
    return jobs


def cmd_probe(args):
    """<= 4 calls: one format probe per model through the scheduler's PacedCaller, one transcription probe per model."""
    import r5_scheduler as rs
    train, _, statements, histories = load()
    V39.mkdir(parents=True, exist_ok=True)
    bucket = rs.Bucket(6.0)
    out = {}
    for m, model in enumerate(MODELS):
        rec = {"model": model}
        if "format" in args.what:
            block = {"model": model, "variant": "img", "split": "train", "start": 0, "end": 1}
            job = [j for j in scheduler_jobs(block, (None, None, statements, histories, None)) if j[0] == "100000|h0|real|img"][0]
            caller = rs.PacedCaller(bucket, (0,), model=model, cache=V39 / f"probe-format-{model}.jsonl",
                                    reasoning="none", max_tokens=1500, temperature=0.0, parser=parse)
            r = caller.call(*job)
            rec["format"] = {"key": r["key"], "valid_probs": r["probs"] is not None, "usage": r["usage"],
                             "error": r.get("error"), "invalid_text_tail": r.get("invalid_text_tail")}
            if r["probs"] is not None:
                p = np.asarray(r["probs"])
                rec["format"]["row_sums"] = p.sum(1).round(6).tolist()
                rec["format"]["expectation"] = (p @ np.arange(1, 6)).round(3).tolist()
        if "read" in args.what:
            from adaption import Adaption
            h = m          # gemma reads history 0, qwen history 1 of training person 100000
            cols = histories[h][0]
            path = IMG / img_name("l1a", 100000, h)
            cache = V39 / f"probe-read-{model}.jsonl"
            done = {json.loads(l)["key"]: json.loads(l) for l in cache.open()} if cache.exists() else {}
            key = f"100000|h{h}|read"
            if key in done:
                got = done[key]
            else:
                client = Adaption(max_retries=2, timeout=180)
                kw = dict(model=model, temperature=0, seed=0, max_tokens=400, store=False,
                          response_format={"type": "json_object"}, reasoning_effort="none",
                          messages=[{"role": "user", "content": content_for(path, READ_PROMPT)}])
                r = client.chat.completions.create(**kw)
                t = r.choices[0].message.content or ""
                got = {"key": key, "text": t, "in": r.usage.prompt_tokens, "out": r.usage.completion_tokens}
                with cache.open("a") as s:
                    s.write(json.dumps(got) + "\n")
            try:
                t = got["text"]
                ratings = [int(round(float(v))) for v in json.loads(t[t.index("{"): t.rindex("}") + 1])["ratings"]]
            except Exception:
                ratings = None
            truth = train[0, cols].astype(int).tolist()
            rec["read"] = {"key": key, "n_returned": None if ratings is None else len(ratings),
                           "exact_share": None if ratings is None or len(ratings) != 20 else
                           float(np.mean(np.array(ratings) == np.array(truth))),
                           "mean_abs_error": None if ratings is None or len(ratings) != 20 else
                           float(np.mean(np.abs(np.array(ratings) - np.array(truth)))),
                           "tokens_in": got.get("in"), "tokens_out": got.get("out")}
        out[model] = rec
    res = read_json(OUT_JSON)
    res.setdefault("probes", {}).update(out)
    res["probes"]["note"] = ("training person 100000 only (format: history 0 via r5_scheduler.PacedCaller; transcription: "
                             "gemma history 0, qwen history 1); answers are not stored here, only agreement shares")
    write_json(OUT_JSON, res)
    print(json.dumps(out, indent=1))


# ---- V-M2-lite analysis -------------------------------------------------------------------------------------

def read_cache(path):
    out = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                rec = json.loads(line)
                out[rec["key"]] = rec
    return out


def forecasts(cache, keyfmt, ids, h, cond, fallback, counter):
    vals = np.arange(1, 6)
    rows, modes = [], []
    for i in ids:
        rec = cache[keyfmt.format(pid=i, h=h, cond=cond)]
        if rec["probs"] is None:
            counter[0] += 1
            rows.append(fallback); modes.append(np.rint(fallback))
        else:
            p = np.asarray(rec["probs"])
            rows.append(p @ vals); modes.append(p.argmax(1) + 1.0)
    return np.array(rows), np.array(modes)


def channel_complete(cache, keyfmt, ids, conds, n_hist=2):
    for i in ids:
        for h in range(n_hist):
            for c in conds:
                if keyfmt.format(pid=i, h=h, cond=c) not in cache:
                    return False
    return True


def prefix_n(cache, keyfmt, n_max, conds):
    n = 0
    while n < n_max and channel_complete(cache, keyfmt, [n], conds):
        n += 1
    return n


def cmd_analyze(args):
    import adapter_identity_r7 as r7
    from adapter_identity_audit import predict
    from adapter_identity_ridge_reference import pairs_and_draws
    train, test, statements, histories = load()
    y = train[:, TARGET].astype(float)
    p1 = y.mean(0)
    folds = r7.folds(len(train))
    # P4 on training people: R7 5-fold cross-fit on 2 000, rows 0..49 (V5)
    p4_cf = []
    for cols, _ in histories:
        c = np.zeros_like(y)
        for tr, va in folds:
            c[va] = predict(train[tr][:, cols], train[va][:, cols], y[tr])
        p4_cf.append(c[:TRAIN_K])
    out_path = Path(args.out) if args.out else OUT_JSON
    res = read_json(out_path)
    res["analysis"] = {"plan": "input/ideas/text-vs-cohort-plan-v3.9.md", "created": time.strftime("%Y-%m-%d %H:%M"),
                       "models": {}}
    channels = {"img": ("img-test-{m}.jsonl", "img-train-{m}.jsonl", "{pid}|h{h}|{cond}|img"),
                "text": ("test-{m}.jsonl", "train-{m}.jsonl", "{pid}|h{h}|{cond}")}
    for model in (args.models or MODELS):
        cdir = Path(args.cache_dir) if args.cache_dir else WORK / "r5"
        caches = {ch: (read_cache(cdir / f[0].format(m=model)), read_cache(cdir / f[1].format(m=model)))
                  for ch, f in channels.items()}
        avail = {ch: {"test_prefix_complete": prefix_n(caches[ch][0], channels[ch][2], TEST_VM2, CONDS),
                      "train_complete_0_49": channel_complete(caches[ch][1], channels[ch][2],
                                                             range(100000, 100000 + TRAIN_K), ("real",))}
                 for ch in channels}
        mres = {"availability": avail, "channels": {}}
        res["analysis"]["models"][model] = mres
        n = min(avail["img"]["test_prefix_complete"], TEST_VM2)
        if n < 20 or not avail["img"]["train_complete_0_49"]:
            mres["status"] = "pending (picture forecasts not yet complete)"
            continue
        n_common = min(n, avail["text"]["test_prefix_complete"]) if avail["text"]["train_complete_0_49"] else 0
        people = test[:n]
        truth = people[:, TARGET].astype(float)
        perms = perm_rows(test[:TEST_VM2], histories)     # V1 scope is the 0..199 block
        u, v, draws = pairs_and_draws(people, histories)
        pdraws = np.random.default_rng(42).integers(n, size=(10000, n))
        p4_real = [predict(train[:, c], people[:, c], y) for c, _ in histories]
        p4_perm = [[predict(train[:, c], perms[h][d][:n], y) for d in range(PERMS)] for h, (c, _) in enumerate(histories)]
        mse_p4 = r7.person_mse(p4_real, truth)
        mse_p1 = np.square(p1 - truth).mean(axis=1)
        p4_vals, _ = r7.pairing_values(p4_real, p4_perm, truth, u, v)
        c_p4 = r7.contrast_summary(p4_vals, draws)
        mres["n_people"] = n
        mres["references"] = {"mse_P4": float(mse_p4.mean()), "mse_P1": float(mse_p1.mean()), "C_P4": c_p4,
                              "P4_minus_P1": r7.person_boot(mse_p4 - mse_p1, pdraws)}
        pair_store = {}
        for ch, (f_te, f_tr, keyfmt) in channels.items():
            if ch == "text" and n_common < n:
                mres["channels"]["text"] = {"status": f"pending or partial: complete prefix {n_common} < {n}"}
                continue
            te, tr = caches[ch]
            bad = [0]
            real, mode, perm, trn = [], [], [], []
            for h in range(len(histories)):
                r_, m_ = forecasts(te, keyfmt, range(n), h, "real", p1, bad)
                real.append(r_); mode.append(m_)
                perm.append([forecasts(te, keyfmt, range(n), h, f"perm{d}", p1, bad)[0] for d in range(PERMS)])
                trn.append(forecasts(tr, keyfmt, range(100000, 100000 + TRAIN_K), h, "real", p1, bad)[0])
            mse = r7.person_mse(real, truth)
            mse_perm = r7.person_mse([np.mean(q, axis=0) for q in perm], truth)
            k = r7.scale_factor(p4_cf, trn)
            vals, s_vals = r7.pairing_values(real, perm, truth, u, v)
            ybar = y[:TRAIN_K].mean(0)
            same = [p - t.mean(0) + ybar for p, t in zip(real, trn)]          # V6 primary: X - (m_j(X) - ybar_j)
            mse_mc = r7.person_mse(same, truth)
            lit = r7.mse_decomposition(real, trn, p1, truth)
            out = {"invalid_replaced": bad[0], "mse": float(mse.mean()), "mse_ci95": r7.person_boot(mse, pdraws)["ci95"],
                   "delta_P4": r7.person_boot(mse - mse_p4, pdraws), "delta_P1": r7.person_boot(mse - mse_p1, pdraws),
                   "real_minus_perm_mse": r7.person_boot(mse - mse_perm, pdraws),
                   "L_D_same_people_0_49": {"L_level": r7.person_boot(mse - mse_mc, pdraws),
                                            "D_deviations": r7.person_boot(mse_mc - mse_p1, pdraws)},
                   "L_D_r7_literal": {"L_level": r7.person_boot(lit["L"], pdraws),
                                      "D_deviations": r7.person_boot(lit["D"], pdraws)},
                   "k_scale": k, "train_between_person_sd_0_49": r7.between_person_sd(trn),
                   "test_between_person_sd": r7.between_person_sd(real),
                   "C": r7.contrast_summary(vals, draws), "C_tilde": r7.normalized_contrast(vals, draws, k),
                   "variant_accuracy_rint_expectation": r7.variant_accuracy(real, truth),
                   "variant_accuracy_mode": r7.variant_accuracy(mode, truth),
                   "S_centered_real": float(s_vals.mean())}
            if k is not None:
                out["C_tilde_equivalence_0.25_C_P4"] = r7.equivalence_check(out["C_tilde"]["ci90"], c_p4["mean"])
            mres["channels"][ch] = out
            pair_store[ch] = (mse, vals.mean(axis=1) * (k or 0.0))
        if "text" in pair_store:
            d_mse = pair_store["img"][0] - pair_store["text"][0]
            d_ct = pair_store["img"][1] - pair_store["text"][1]
            boot = d_ct[draws].mean(axis=1)
            mres["img_minus_text"] = {"mse": r7.person_boot(d_mse, pdraws),
                                      "C_tilde": {"mean": float(d_ct.mean()),
                                                  "ci95": np.quantile(boot, [.025, .975]).tolist()},
                                      "note": "same people, same pairs; C~ difference by pair bootstrap with k fixed"}
        mres["author_forecast_v39"] = ("picture not more accurate than text and not more accurate than P4; "
                                       "C~(picture) <= C~(text)")
    write_json(out_path, res)
    print(json.dumps(res["analysis"], indent=1)[:4000])


# ---- E11e: upload pack and kernel analysis ------------------------------------------------------------------

def cmd_e11e_pack(args):
    import shutil
    import tarfile
    _, test, statements, histories = load()
    (UPLOAD / "img").mkdir(parents=True, exist_ok=True)
    items, files = [], {}
    for i in range(TEST_ALL):
        for h, (cols, _) in enumerate(histories):
            rec = {"pid": i, "h": h, "text": history_text(statements, cols, test[i]),
                   "l1a": f"img/{img_name('l1a', i, h)}", "l6": f"img/{img_name('l6', i, h)}"}
            for kind in ("l1a", "l6"):
                src = IMG / Path(rec[kind]).name
                dst = UPLOAD / rec[kind]
                if not dst.exists():
                    shutil.copyfile(src, dst)
                files[rec[kind]] = hashlib.sha256(dst.read_bytes()).hexdigest()
            items.append(rec)
    (UPLOAD / "items.json").write_text(json.dumps(items))
    shutil.copyfile(GPU_SCRIPT, UPLOAD / GPU_SCRIPT.name)
    manifest = {"plan": "text-vs-cohort-plan-v3.9 E11e", "n_items": len(items), "order": "pid 0..399, h 0..1",
                "contents": "histories only (20 answers per item as text and as pictures); no target answers",
                "items_sha256": hashlib.sha256((UPLOAD / "items.json").read_bytes()).hexdigest(), "files": files}
    (UPLOAD / "manifest.json").write_text(json.dumps(manifest, indent=1))
    tar = V39 / "e11e-upload.tar"
    with tarfile.open(tar, "w") as t:
        t.add(UPLOAD, arcname="e11e")
    size = sum(p.stat().st_size for p in UPLOAD.rglob("*") if p.is_file())
    print(json.dumps({"items": len(items), "png": len(files), "dir_mb": round(size / 1e6, 1),
                      "tar": str(tar), "tar_mb": round(tar.stat().st_size / 1e6, 1)}))


def answer_kernel(x):
    """Pearson r between people's answer vectors (rows); a constant row has r = 0 with everybody, diagonal 1."""
    x = np.asarray(x, float)
    x = x - x.mean(axis=1, keepdims=True)
    sd = np.sqrt((x * x).sum(axis=1))
    ok = sd > 0
    z = np.zeros_like(x)
    z[ok] = x[ok] / sd[ok, None]
    k = z @ z.T
    np.fill_diagonal(k, 1.0)
    return k, int((~ok).sum())


def cos_kernel(f, center=False):
    f = np.asarray(f, dtype=np.float64)
    if center:
        f = f - f.mean(axis=0)
    f = f / np.linalg.norm(f, axis=1, keepdims=True)
    return f @ f.T


def knn_mask(k_mat, k, excl=None):
    s = np.array(k_mat, dtype=float)
    np.fill_diagonal(s, -np.inf)
    if excl is not None:
        s[excl] = -np.inf
    idx = np.argsort(-s, axis=1, kind="stable")[:, :k]
    m = np.zeros(s.shape, dtype=bool)
    m[np.arange(len(s))[:, None], idx] = True
    return m


def centre(k):
    return k - k.mean(axis=0) - k.mean(axis=1)[:, None] + k.mean()


class Prepared:
    """Per-kernel quantities reused by the point estimate, the null and the bootstrap."""

    def __init__(self, k_mat):
        from scipy.stats import rankdata
        n = len(k_mat)
        self.k = k_mat
        self.mask = knn_mask(k_mat, PRIMARY_K)
        tri = np.triu_indices(n, 1)
        r = np.zeros((n, n))
        r[tri] = rankdata(k_mat[tri])
        self.rank = r + r.T
        self.c = centre(k_mat)


def metrics_from(a, b, perm=None):
    n = len(a.k)
    tri = np.triu_indices(n, 1)
    if perm is None:
        mb, rb, cb = b.mask, b.rank, b.c
    else:
        mb, rb, cb = b.mask[np.ix_(perm, perm)], b.rank[np.ix_(perm, perm)], b.c[np.ix_(perm, perm)]
    mk = float((a.mask & mb).sum(axis=1).mean() / PRIMARY_K)
    ra, rb_ = a.rank[tri] - a.rank[tri].mean(), rb[tri] - rb[tri].mean()
    rsa = float((ra @ rb_) / np.sqrt((ra @ ra) * (rb_ @ rb_)))
    cka = float((a.c * cb).sum() / np.sqrt((a.c * a.c).sum() * (cb * cb).sum()))
    return {"mknn10": mk, "rsa": rsa, "cka": cka}


def boot_prep(k_mat, idx, excl, sel):
    from scipy.stats import rankdata
    a = k_mat[np.ix_(idx, idx)]
    tri = np.triu_indices(len(idx), 1)
    r = rankdata(a[tri][sel])
    return knn_mask(a, PRIMARY_K, excl), r - r.mean(), centre(a)


def metrics_boot(pa, pb):
    (ma, ra, ca), (mb, rb, cb) = pa, pb
    return {"mknn10": float((ma & mb).sum(axis=1).mean() / PRIMARY_K),
            "rsa": float((ra @ rb) / np.sqrt((ra @ ra) * (rb @ rb))),
            "cka": float((ca * cb).sum() / np.sqrt((ca * ca).sum() * (cb * cb).sum()))}


PAIRS = (("l1a", "text"), ("l6", "text"), ("l6", "l1a"),
         ("text", "ans_hist"), ("l1a", "ans_hist"), ("l6", "ans_hist"),
         ("text", "ans_C"), ("l1a", "ans_C"), ("l6", "ans_C"), ("ans_hist", "ans_C"))
CONTRASTS = ((("l6", "ans_hist"), ("l1a", "ans_hist")), (("l6", "ans_C"), ("l1a", "ans_C")),
             (("l1a", "ans_hist"), ("text", "ans_hist")), (("l1a", "ans_C"), ("text", "ans_C")))
# H18 (plan v3.13): R1 = text -> LLM, R2 = picture -> multimodal LLM, R3 = picture -> I-JEPA
H18_PAIRS = (("R1_text_llm", "ans_hist"), ("R2_pic_mllm", "ans_hist"), ("R3_pic_ijepa", "ans_hist"),
             ("R1_text_llm", "ans_C"), ("R2_pic_mllm", "ans_C"), ("R3_pic_ijepa", "ans_C"),
             ("R1_text_llm", "R2_pic_mllm"), ("R1_text_llm", "R3_pic_ijepa"), ("R2_pic_mllm", "R3_pic_ijepa"))
H18_CONTRASTS = tuple(((a, t), (b, t)) for t in ("ans_hist", "ans_C")
                      for a, b in (("R3_pic_ijepa", "R2_pic_mllm"), ("R2_pic_mllm", "R1_text_llm"),
                                   ("R3_pic_ijepa", "R1_text_llm")))
JEPA_NAME = "ijepa_vith14_1k"


def load_e11e(path):
    z = np.load(path, allow_pickle=False)
    meta = json.loads(str(z["meta"]))
    order = [tuple(map(int, s.split("|"))) for s in json.loads(str(z["order"]))]
    return z, meta, order


def rows_of(order, h):
    rows = [j for j, (pid, hh) in enumerate(order) if hh == h]
    assert [order[j][0] for j in rows] == list(range(TEST_ALL)), "npz order is not pid 0..399 per history"
    return rows


def cmd_e11e_analyze(args):
    _, test, _, histories = load()
    folder = Path(args.input_dir) if args.input_dir else E11E_IN
    files = sorted(folder.glob("e11e-*.npz"))
    b_null, b_boot = args.b_null, args.b_boot
    res = {"plan": "input/ideas/text-vs-cohort-plan-v3.9.md (E11e) + v3.13 (H18, I-JEPA)",
           "created": time.strftime("%Y-%m-%d %H:%M"),
           "status": "pending (no e11e-*.npz yet)" if not files else "computed",
           "metrics": "mutual-kNN k=10 (chance = 10/399 = 0.025), RSA (Spearman, 79 800 pairs), linear CKA",
           "null": f"people relabelling, {b_null} draws, seed {SEED_NULL}",
           "bootstrap": f"people, {b_boot} draws, seed {SEED_BOOT}", "models": {}, "H18": {}}
    people = test[:TEST_ALL]
    ans, undefined = {}, {}
    for h, (cols, _) in enumerate(histories):
        ans[h], undefined[f"h{h}_hist"] = answer_kernel(people[:, cols])
    kc, undefined["C"] = answer_kernel(people[:, TARGET])
    res["constant_answer_people"] = undefined
    llm, jepa = {}, None
    for f in files:
        z, meta, order = load_e11e(f)
        if meta["name"] == JEPA_NAME:
            jepa = (z, meta, order)
        else:
            llm[meta["name"]] = (z, meta, order)
    if jepa is not None:
        res["ijepa_meta"] = jepa[1]
    for name, (z, meta, order) in llm.items():
        layers = [int(x) for x in z["layers"]]
        nl = meta["n_layers"]
        mres = {"meta": {k: meta[k] for k in meta if k != "n_tokens"}, "layers": {}}
        h18 = {}
        for lname, lidx in (("last", nl), ("mid", nl // 2)):
            li = layers.index(lidx)
            infer = not args.quick
            lres = {}
            for center in (False, True):
                tag = "centred_cosine" if center else "cosine"
                per_h = []
                for h in range(len(histories)):
                    rows = rows_of(order, h)
                    K = {rep: cos_kernel(z[f"{rep}_mean"][li][rows].astype(np.float32), center)
                         for rep in ("text", "l1a", "l6")}
                    K["ans_hist"], K["ans_C"] = ans[h], kc
                    per_h.append(kernel_block(K, PAIRS, CONTRASTS, infer and not center, b_null, b_boot))
                lres[tag] = {"h0": per_h[0], "h1": per_h[1], "mean_over_histories": mean_blocks(per_h)}
            mres["layers"][f"{lname} (hidden_states[{lidx}])"] = lres
            if jepa is not None:
                jz, _, jorder = jepa
                for kind in ("l1a", "l6"):
                    per_h = []
                    for h in range(len(histories)):
                        rows, jrows = rows_of(order, h), rows_of(jorder, h)
                        K = {"R1_text_llm": cos_kernel(z["text_mean"][li][rows].astype(np.float32)),
                             "R2_pic_mllm": cos_kernel(z[f"{kind}_mean"][li][rows].astype(np.float32)),
                             "R3_pic_ijepa": cos_kernel(jz[f"{kind}_mean"][0][jrows].astype(np.float32)),
                             "ans_hist": ans[h], "ans_C": kc}
                        per_h.append(kernel_block(K, H18_PAIRS, H18_CONTRASTS, infer and lname == "last",
                                                  b_null, b_boot))
                    h18[f"{lname} (hidden_states[{lidx}]) / picture {kind}"] = {
                        "h0": per_h[0], "h1": per_h[1], "mean_over_histories": mean_blocks(per_h)}
        res["models"][name] = mres
        if h18:
            res["H18"][name] = h18
    if llm and jepa is None:
        res["H18_status"] = f"pending ({JEPA_NAME} npz missing)"
    res["H18_reading"] = ("v3.13: (3) >= (2) > (1) -> the picture carries what text loses (LeCun); (1) ~ (2) ~ (3) with "
                          "high mutual similarity -> convergence (PRH); all low -> no people structure. Author forecast: "
                          "(1) ~ (2) > (3) for similarity to C answers.")
    write_json(Path(args.out) if args.out else E11E_JSON, res)
    brief = {m: {l: {p: r["cosine"]["mean_over_histories"][p]["point"] for p in r["cosine"]["mean_over_histories"]}
                 for l, r in v["layers"].items()} for m, v in res["models"].items()}
    print(json.dumps(brief, indent=1)[:6000])


def kernel_block(K, pairs, contrasts, with_inference, b_null=B_NULL, b_boot=B_BOOT):
    used = sorted({x for p in pairs for x in p})
    prep = {name: Prepared(K[name]) for name in used}
    out = {}
    n = len(K[used[0]])
    if with_inference:
        rng = np.random.default_rng(SEED_NULL)
        nperm = [rng.permutation(n) for _ in range(b_null)]
        brng = np.random.default_rng(SEED_BOOT)
        boot = {p: [] for p in pairs}
        tri = np.triu_indices(n, 1)
        for _ in range(b_boot):
            idx = brng.integers(0, n, n)
            excl = idx[:, None] == idx[None, :]
            np.fill_diagonal(excl, False)
            sel = ~excl[tri]
            bp = {name: boot_prep(K[name], idx, excl, sel) for name in used}
            for a, b in pairs:
                boot[(a, b)].append(metrics_boot(bp[a], bp[b]))
    for a, b in pairs:
        pt = metrics_from(prep[a], prep[b])
        row = {"point": pt}
        if with_inference:
            null = [metrics_from(prep[a], prep[b], p) for p in nperm]
            row["null_mean"] = {m: float(np.mean([x[m] for x in null])) for m in pt}
            row["null_q95"] = {m: float(np.quantile([x[m] for x in null], .95)) for m in pt}
            row["p_perm"] = {m: float((1 + sum(x[m] >= pt[m] for x in null)) / (1 + b_null)) for m in pt}
            row["boot_ci95"] = {m: np.quantile([x[m] for x in boot[(a, b)]], [.025, .975]).tolist() for m in pt}
        out[f"{a}~{b}"] = row
    for (a1, b1), (a2, b2) in contrasts:
        pt = {m: out[f"{a1}~{b1}"]["point"][m] - out[f"{a2}~{b2}"]["point"][m] for m in ("mknn10", "rsa", "cka")}
        row = {"point": pt}
        if with_inference:
            d = {m: np.array([x[m] for x in boot[(a1, b1)]]) - np.array([x[m] for x in boot[(a2, b2)]]) for m in pt}
            row["boot_ci95"] = {m: np.quantile(v, [.025, .975]).tolist() for m, v in d.items()}
        out[f"({a1}~{b1}) - ({a2}~{b2})"] = row
    return out


def mean_blocks(blocks):
    """Point estimates averaged over the two histories (intervals are per history)."""
    return {key: {"point": {m: float(np.mean([b[key]["point"][m] for b in blocks])) for m in blocks[0][key]["point"]}}
            for key in blocks[0]}


# ---- io -----------------------------------------------------------------------------------------------------

def read_json(path):
    return json.loads(path.read_text()) if path.exists() else {}


def write_json(path, obj):
    def conv(x):
        if isinstance(x, (np.floating, np.integer)):
            return x.item()
        if isinstance(x, np.ndarray):
            return x.tolist()
        raise TypeError(type(x))
    path.write_text(json.dumps(obj, indent=1, default=conv, ensure_ascii=False) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("render"); p.add_argument("--workers", type=int, default=3)
    sub.add_parser("check")
    p = sub.add_parser("probe"); p.add_argument("--what", nargs="+", default=["format", "read"], choices=("format", "read"))
    p = sub.add_parser("analyze"); p.add_argument("--cache-dir", default=None, help="default work/r5")
    p.add_argument("--out", default=None, help="default A/v39-images.json"); p.add_argument("--models", nargs="*", default=None)
    sub.add_parser("e11e-pack")
    p = sub.add_parser("e11e-analyze"); p.add_argument("--quick", action="store_true", help="point estimates only")
    p.add_argument("--input-dir", default=None, help="default work/v39/e11e")
    p.add_argument("--out", default=None, help="default A/e11e-crossmodal.json")
    p.add_argument("--b-null", type=int, default=B_NULL); p.add_argument("--b-boot", type=int, default=B_BOOT)
    a = ap.parse_args()
    {"render": cmd_render, "check": cmd_check, "probe": cmd_probe, "analyze": cmd_analyze,
     "e11e-pack": cmd_e11e_pack, "e11e-analyze": cmd_e11e_analyze}[a.cmd](a)


if __name__ == "__main__":
    main()
