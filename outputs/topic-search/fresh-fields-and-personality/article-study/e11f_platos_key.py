"""E11f (plan v3.15): "Plato's key" for people -- transfer of person knowledge between models by ONE rotation.

Exploratory, open IPIP-4 (test people 0..399, load_ipip offset 10800). IPIP-5 is not touched. Registered BEFORE any
E11f number was computed (input/ideas/text-vs-cohort-plan-v3.15.md); this script implements that amendment.

Subcommands
  analyze   work/v39/e11e/e11e-*.npz (+ work/e11/e11f-*.npz when present) -> A/e11f-platos-key.json/.md,
            A/figures/e11f-transfer.png.  With no npz at all: writes a "pending" JSON/MD and no figure.
  mock      writes SYNTHETIC npz with the same structure as e11e/e11f into --dir (code check only; not data).

Spaces (one "space" = model x channel x layer; per history h in {0, 1} a (400, d) matrix, rows = person 0..399):
  e11e LLMs (Qwen3.5-9B, gemma-3-4b-pt): text_mean and l1a_mean (picture L1a) at hidden_states[L//2] (mid) and [L]
  (last); I-JEPA: l1a_mean, last layer only; e11f: text_mean mid/last of Qwen3.5-2B/4B, Qwen3.6-27B, T5-9B-real,
  T5-9B-perm and the re-extraction of Qwen3.5-9B ("Qwen3.5-9B@e11f": a check against e11e, not a separate model).
  L6 pictures are not used (v3.15 names L1a only).

Procedure (v3.15), per split (fit F / eval E), per history h, per space:
  PCA      centred on F, k = min(256, rank) components (rank <= |F| - 1 = 199, so k = 199 for real data)
  reader   ridge Z_F -> Y_F, one alpha for all outputs chosen by 5-fold CV on F (mean squared error), grid
           alpha = c * 10^g, g in linspace(-3, 6, 37), c = mean eigenvalue of Z_F'Z_F (scale-free grid);
           targets: the 10 C answers (cols 20..29) and, separately, the 20 answers of history h
  key      orthogonal Procrustes with one common scale from recipient R to donor D on F (representations only, no
           targets): (s, Q) = argmin ||s Z_R,F Q - Z_D,F||, Q = U V' from svd(Z_R,F' Z_D,F), s = tr(S) / ||Z_R,F||^2
  transfer donor reader applied to s Z_R,E Q;  own = reader trained on R itself;  P1 = item means on F
  metrics  per person: MSE over items and profile correlation (Pearson over items); both averaged over the two
           histories per person (unit = person); share = (MSE_P1 - MSE_transfer) / (MSE_P1 - MSE_own)
  "D -> R" = donor D (its reader), recipient R (its states rotated into D's space). Matrix rows = donor, cols =
  recipient. The diagonal is the own reader (key = identity, share = 1 by construction).
Splits: fixed (fit 0..199, eval 200..399; primary) + 20 random 200/200 splits, rng default_rng(9191).
CV folds: permutation of F by default_rng(9191 + 1000 + split_id) cut into 5 blocks (split_id 0 = fixed).
Bootstrap: eval people, 1 000 draws, default_rng(4343), on the fixed split; all pairs share the same draws.
Reference reader (plan v3.19 par. 6): the same reader protocol (PCA k = min(256, rank), ridge with alpha by the same
5-fold CV, fit 0..199, eval 200..399, the same random splits and bootstrap draws) on the 20 RAW history answers of
history h (load_ipip IPIP-4 test, cols of h). It is the ceiling of what a linear reader can extract at n = 200; gains
of the hidden-state readers (own and transfer) are also reported as shares of the reference gain over P1. For the
target "hist" the reference reads the answers it is given (trivial ceiling; reported only for completeness).
Not registered (labelled "control"/"sensitivity" in the output): key fitted on SHUFFLED fit correspondence
(default_rng(9191 + 2000)); k = 64 and k = 16; P1 from the 2 000 IPIP-4 training people.

Usage
  python e11f_platos_key.py analyze [--quick] [--e11e-dir D] [--e11f-dir D] [--out PREFIX] [--figure PNG]
  python e11f_platos_key.py mock --dir DIR      # then: analyze --e11e-dir DIR --e11f-dir DIR --out ... --figure ...
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "3")
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from v39_images import JEPA_NAME, TARGET, load, rows_of, write_json  # noqa: E402

WORK = HERE.parents[3] / "work"
E11E_DIR = WORK / "v39" / "e11e"
E11F_DIR = WORK / "e11"
OUT_PREFIX = HERE / "e11f-platos-key"
FIGURE = HERE / "figures" / "e11f-transfer.png"

N_PEOPLE, N_FIT = 400, 200
K_MAX = 256
SEED_SPLIT, N_SPLITS = 9191, 20
SEED_BOOT, B_BOOT = 4343, 1000
ALPHA_EXP = np.linspace(-3, 6, 37)
N_FOLDS = 5
SENS_K = (64, 16)
E11E_LLMS = ("Qwen3.5-9B", "gemma-3-4b-pt")
BASE9 = "Qwen3.5-9B|text"


# ---- spaces --------------------------------------------------------------------------------------------------

def load_npz(path):
    z = np.load(path, allow_pickle=False)
    meta = json.loads(str(z["meta"]))
    order = [tuple(map(int, s.split("|"))) for s in json.loads(str(z["order"]))]
    return z, meta, order


def per_history(arr, order):
    return [np.asarray(arr[rows_of(order, h)], np.float64) for h in (0, 1)]


def load_spaces(e11e_dir, e11f_dir):
    """-> list of dicts {name, model, channel, layer, source, d, X: [X_h0, X_h1]} and file notes."""
    spaces, files = [], []
    for f in sorted(Path(e11e_dir).glob("e11e-*.npz")) if Path(e11e_dir).exists() else []:
        if f.stem.endswith("-v318"):
            continue   # v3.18 picture parts (L2a/L2b/L3/L1a-agg) have no text_mean; E11f (v3.15) uses the v3.9 parts only
        z, meta, order = load_npz(f)
        files.append({"file": str(f), "name": meta["name"], "n_items": meta.get("n_items")})
        layers = [int(x) for x in z["layers"]]
        if meta["name"] == JEPA_NAME:
            spaces.append(dict(model="I-JEPA", channel="l1a", layer="last", source=f.name,
                               X=per_history(z["l1a_mean"][0], order)))
            continue
        nl = int(meta["n_layers"])
        for lname, li in (("mid", nl // 2), ("last", nl)):
            for ch, key in (("text", "text_mean"), ("l1a", "l1a_mean")):
                spaces.append(dict(model=meta["name"], channel=ch, layer=lname, source=f.name,
                                   X=per_history(z[key][layers.index(li)], order)))
    for f in sorted(Path(e11f_dir).glob("e11f-*.npz")) if Path(e11f_dir).exists() else []:
        z, meta, order = load_npz(f)
        name = meta["name"] + ("@e11f" if meta["name"] in E11E_LLMS else "")
        files.append({"file": str(f), "name": name, "n_items": meta.get("n_items"),
                      "loader": meta.get("loader"), "lora_B_abs_sum": meta.get("lora_B_abs_sum")})
        for a, lname in enumerate(("mid", "last")):
            spaces.append(dict(model=name, channel="text", layer=lname, source=f.name,
                               X=per_history(z["text_mean"][a], order)))
    for s in spaces:
        s["name"] = f"{s['model']}|{s['channel']}|{s['layer']}"
        s["d"] = int(s["X"][0].shape[1])
        for X in s["X"]:
            if X.shape[0] != N_PEOPLE or not np.isfinite(X).all():
                raise SystemExit(f"{s['name']}: bad matrix {X.shape}")
    return spaces, files


# ---- linear algebra ------------------------------------------------------------------------------------------

def pca(X_fit, k_max):
    mu = X_fit.mean(0)
    _, S, Vt = np.linalg.svd(X_fit - mu, full_matrices=False)
    rank = int((S > S[0] * 1e-9).sum())
    k = min(k_max, rank, X_fit.shape[0] - 1)
    return mu, Vt[:k]


def ridge_solve(Z, Y, alpha):
    mz, my = Z.mean(0), Y.mean(0)
    U, S, Vt = np.linalg.svd(Z - mz, full_matrices=False)
    W = Vt.T @ ((S / (S ** 2 + alpha))[:, None] * (U.T @ (Y - my)))
    return mz, W, my


def ridge_cv(Z, Y, folds):
    """One alpha for all outputs, 5-fold CV MSE on the fit people. Returns (mz, W, my, alpha, alpha_index)."""
    c = (Z - Z.mean(0)).__pow__(2).sum() / Z.shape[1]          # mean eigenvalue of Zc'Zc
    alphas = c * 10.0 ** ALPHA_EXP
    err = np.zeros(len(alphas))
    for val in folds:
        tr = np.setdiff1d(np.arange(len(Z)), val)
        mz, my = Z[tr].mean(0), Y[tr].mean(0)
        U, S, Vt = np.linalg.svd(Z[tr] - mz, full_matrices=False)
        A, B = (Z[val] - mz) @ Vt.T, U.T @ (Y[tr] - my)
        for i, a in enumerate(alphas):
            P = (A * (S / (S ** 2 + a))) @ B + my
            err[i] += ((P - Y[val]) ** 2).sum()
    i = int(np.argmin(err))
    mz, W, my = ridge_solve(Z, Y, alphas[i])
    return mz, W, my, float(alphas[i]), i


def procrustes(ZR, ZD):
    U, S, Vt = np.linalg.svd(ZR.T @ ZD, full_matrices=False)
    return float(S.sum() / (ZR ** 2).sum()), U @ Vt


def person_metrics(P, Y):
    se = ((P - Y) ** 2).mean(1)
    pc, yc = P - P.mean(1, keepdims=True), Y - Y.mean(1, keepdims=True)
    den = np.sqrt((pc ** 2).sum(1) * (yc ** 2).sum(1))
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.where(den > 1e-12, (pc * yc).sum(1) / den, np.nan)
    return se, r


# ---- one split ------------------------------------------------------------------------------------------------

def run_split(spaces, Y, fit, ev, split_id, k_max=K_MAX, shuffle_key=False, cohort_mean=None):
    """Per-person metrics on the eval people, averaged over the two histories.
    Y[target][h] is the (400, t) answer matrix. Returns dict per target with arrays:
      se_p1, r_p1 (nE); se_own, r_own (S, nE); se_tr, r_tr (S_donor, S_recipient, nE); plus key residuals and alphas."""
    nS, nE = len(spaces), len(ev)
    fold_perm = np.random.default_rng(SEED_SPLIT + 1000 + split_id).permutation(len(fit))
    folds = np.array_split(fold_perm, N_FOLDS)
    key_perm = np.random.default_rng(SEED_SPLIT + 2000).permutation(len(fit)) if shuffle_key else None
    out = {t: {"se_p1": np.zeros(nE), "r_p1": np.zeros(nE), "se_own": np.zeros((nS, nE)), "r_own": np.zeros((nS, nE)),
               "se_tr": np.zeros((nS, nS, nE)), "r_tr": np.zeros((nS, nS, nE)), "alpha_idx": np.zeros((2, nS), int),
               "se_p1c": np.zeros(nE)} for t in Y}
    res_fit, res_ev, scale, kk = np.zeros((nS, nS)), np.zeros((nS, nS)), np.zeros((nS, nS)), np.zeros(nS, int)
    for h in (0, 1):
        Zf, Ze = [], []
        for s in spaces:
            X = s["X"][h]
            mu, V = pca(X[fit], k_max)
            Zf.append((X[fit] - mu) @ V.T)
            Ze.append((X[ev] - mu) @ V.T)
        kk = np.array([z.shape[1] for z in Zf])
        readers = {}
        for t, Yt in Y.items():
            yf, ye = Yt[h][fit].astype(float), Yt[h][ev].astype(float)
            p1 = np.broadcast_to(yf.mean(0), ye.shape)
            se, r = person_metrics(p1, ye)
            out[t]["se_p1"] += se / 2
            out[t]["r_p1"] += r / 2
            if cohort_mean is not None:
                out[t]["se_p1c"] += person_metrics(np.broadcast_to(cohort_mean[t][h], ye.shape), ye)[0] / 2
            readers[t] = []
            for i in range(nS):
                mz, W, my, _, ai = ridge_cv(Zf[i], yf, folds)
                readers[t].append((mz, W, my))
                out[t]["alpha_idx"][h, i] = ai
                se, r = person_metrics((Ze[i] - mz) @ W + my, ye)
                out[t]["se_own"][i] += se / 2
                out[t]["r_own"][i] += r / 2
        for d in range(nS):
            for rcp in range(nS):
                ZRf = Zf[rcp][key_perm] if key_perm is not None else Zf[rcp]
                s_, Q = procrustes(ZRf, Zf[d])
                mapped_f, mapped_e = s_ * Zf[rcp] @ Q, s_ * Ze[rcp] @ Q
                res_fit[d, rcp] += (((mapped_f - Zf[d]) ** 2).sum() / (Zf[d] ** 2).sum()) / 2
                res_ev[d, rcp] += (((mapped_e - Ze[d]) ** 2).sum() / (Ze[d] ** 2).sum()) / 2
                scale[d, rcp] += s_ / 2
                for t, Yt in Y.items():
                    mz, W, my = readers[t][d]
                    se, r = person_metrics((mapped_e - mz) @ W + my, Yt[h][ev].astype(float))
                    out[t]["se_tr"][d, rcp] += se / 2
                    out[t]["r_tr"][d, rcp] += r / 2
    for t in Y:
        out[t].update(key_resid_fit=res_fit, key_resid_eval=res_ev, key_scale=scale, k=kk)
    return out


def share_point(o):
    p1 = o["se_p1"].mean()
    own = o["se_own"].mean(1)                       # (S,)  recipient's own reader
    tr = o["se_tr"].mean(2)                         # (D, R)
    den = p1 - own[None, :]
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(np.abs(den) > 1e-12, (p1 - tr) / den, np.nan), den


# ---- bootstrap -------------------------------------------------------------------------------------------------

def boot_weights(n, b, seed):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, (b, n))
    W = np.zeros((b, n))
    for i in range(b):
        W[i] = np.bincount(idx[i], minlength=n)
    return W / n


def wmean(W, x):
    """Weighted mean along the last axis of x, NaN-aware. W (B, n); x (..., n) -> (..., B)."""
    m = np.isfinite(x)
    num = np.tensordot(np.where(m, x, 0.0), W, axes=([-1], [1]))
    den = np.tensordot(m.astype(float), W, axes=([-1], [1]))
    with np.errstate(invalid="ignore", divide="ignore"):
        return num / den


def boot_shares(o, W):
    p1 = W @ o["se_p1"]                                 # (B,)
    own = o["se_own"] @ W.T                             # (S, B)
    tr = np.tensordot(o["se_tr"], W, axes=([2], [1]))   # (D, R, B)
    den = p1[None, None, :] - own[None, :, :]
    with np.errstate(invalid="ignore", divide="ignore"):
        sh = (p1[None, None, :] - tr) / den
    return sh, den


def ci(x, axis=-1):
    with np.errstate(invalid="ignore"):
        return np.nanpercentile(x, [2.5, 97.5], axis=axis)


# ---- pre-registered pair groups ---------------------------------------------------------------------------------

def pair_groups(names):
    """Ordered (donor, recipient) index pairs per v3.15 item 4, per layer. Same layer for both ends except I-JEPA
    (last only). Returns {layer: {group: [(d, r), ...]}}."""
    idx = {n: i for i, n in enumerate(names)}
    out = {}
    for layer in ("last", "mid"):
        def g(model, ch, lay=layer):
            return idx.get(f"{model}|{ch}|{lay}")
        groups = {}
        sizes = [g(m, "text") for m in ("Qwen3.5-2B", "Qwen3.5-4B", "Qwen3.5-9B", "Qwen3.6-27B")]
        sizes = [s for s in sizes if s is not None]
        groups["size<->size (Qwen3.5-2B/4B/9B, Qwen3.6-27B; text)"] = [(a, b) for a in sizes for b in sizes if a != b]
        b9, t5r, t5p = g("Qwen3.5-9B", "text"), g("t5-9b-real", "text"), g("t5-9b-perm", "text")
        groups["base<->T5-real (Qwen3.5-9B)"] = [p for p in ((b9, t5r), (t5r, b9)) if None not in p]
        groups["T5-real<->T5-perm"] = [p for p in ((t5r, t5p), (t5p, t5r)) if None not in p]
        tp = []
        for m in E11E_LLMS:
            a, b = g(m, "text"), g(m, "l1a")
            tp += [p for p in ((a, b), (b, a)) if None not in p]
        groups["text<->picture (same model; Qwen3.5-9B, gemma-3-4b)"] = tp
        j = idx.get("I-JEPA|l1a|last")
        lj = []
        if j is not None:
            for m in E11E_LLMS:
                for ch in ("text", "l1a"):
                    a = g(m, ch)
                    if a is not None:
                        lj += [(a, j), (j, a)]
        groups["LLM<->I-JEPA (picture L1a)"] = lj
        # forecast 3 operationalisation: donor T5-real vs donors = other bases, recipient = Qwen3.5-9B base
        groups["F3: T5-real -> Qwen3.5-9B"] = [p for p in ((t5r, b9),) if None not in p]
        others = [g(m, "text") for m in ("Qwen3.5-2B", "Qwen3.5-4B", "Qwen3.6-27B")]
        groups["F3: other bases (2B/4B/27B) -> Qwen3.5-9B"] = [(o, b9) for o in others if o is not None and b9 is not None]
        c9 = g("Qwen3.5-9B@e11f", "text")
        groups["check: Qwen3.5-9B e11e<->e11f (same model re-extracted)"] = [p for p in ((b9, c9), (c9, b9))
                                                                            if None not in p]
        out[layer] = {k: v for k, v in groups.items() if v}
    return out


# ---- analyze -------------------------------------------------------------------------------------------------

def fmt(x, nd=2):
    return "—" if x is None or not np.isfinite(x) else f"{x:.{nd}f}".replace("-", "−")


def pooled(p1, own, tr, d, r):
    """Group share = sum over pairs of (P1 - transfer) / sum of (P1 - own(recipient)). p1 (...), own (S, ...),
    tr (S, S, ...); the trailing axes (bootstrap draws) broadcast."""
    num = sum(p1 - tr[a, b] for a, b in zip(d, r))
    den = sum(p1 - own[b] for b in r)
    with np.errstate(invalid="ignore", divide="ignore"):
        return num / den


def summarize_group(pairs, o, fixed_sh, W, splits):
    """o = fixed-split per-person arrays of one target; splits = list of (p1, own, tr) means per random split."""
    d = [p[0] for p in pairs]
    r = [p[1] for p in pairs]
    pt = float(pooled(o["se_p1"].mean(), o["se_own"].mean(1), o["se_tr"].mean(2), d, r))
    out = {"pairs": len(pairs), "share_fixed": pt,
           "pair_shares_mean": float(np.nanmean(fixed_sh[d, r])), "pair_shares_median": float(np.nanmedian(fixed_sh[d, r])),
           "pairs_list": [f"{a}->{b}" for a, b in pairs]}
    if W is not None:
        b = pooled(W @ o["se_p1"], o["se_own"] @ W.T, np.tensordot(o["se_tr"], W, axes=([2], [1])), d, r)
        lo, hi = ci(b)
        out.update(ci95=[float(lo), float(hi)])
    if splits:
        s = np.array([pooled(p1, own, tr, d, r) for p1, own, tr in splits], float)
        out.update(splits_median=float(np.nanmedian(s)), splits_mean=float(np.nanmean(s)),
                   splits_p10=float(np.nanpercentile(s, 10)), splits_p90=float(np.nanpercentile(s, 90)))
    return out


def checks_e11f(spaces):
    """Re-extraction Qwen3.5-9B e11f vs e11e; T5 vs base distance (descriptive)."""
    by = {s["name"]: s for s in spaces}
    out = {}
    for lay in ("mid", "last"):
        pairs = (("Qwen3.5-9B|text", "Qwen3.5-9B@e11f|text"), ("Qwen3.5-9B@e11f|text", "t5-9b-real|text"),
                 ("Qwen3.5-9B@e11f|text", "t5-9b-perm|text"), ("t5-9b-real|text", "t5-9b-perm|text"))
        for a, b in pairs:
            A, B = by.get(f"{a}|{lay}"), by.get(f"{b}|{lay}")
            if A is None or B is None or A["d"] != B["d"]:
                continue
            Xa, Xb = np.concatenate(A["X"]), np.concatenate(B["X"])
            cos = (Xa * Xb).sum(1) / np.linalg.norm(Xa, axis=1) / np.linalg.norm(Xb, axis=1)
            out[f"{a} vs {b} ({lay})"] = {"mean_row_cosine": float(cos.mean()), "min_row_cosine": float(cos.min()),
                                          "rel_diff_fro": float(np.linalg.norm(Xa - Xb) / np.linalg.norm(Xa))}
    return out


def cmd_analyze(args):
    t0 = time.time()
    out_prefix = Path(args.out) if args.out else OUT_PREFIX
    fig_path = Path(args.figure) if args.figure else FIGURE
    spaces, files = load_spaces(args.e11e_dir or E11E_DIR, args.e11f_dir or E11F_DIR)
    res = {"plan": "input/ideas/text-vs-cohort-plan-v3.15.md (E11f); data as v3.9/v3.13 (E11e)",
           "status": "exploratory, open IPIP-4 (test 0..399); IPIP-5 not used",
           "created": time.strftime("%Y-%m-%d %H:%M"), "mock": bool(args.mock_label), "inputs": files}
    if args.mock_label:
        res["status"] = "MOCK DATA (synthetic npz from `mock`): code check only, NOT results"
    if len(spaces) < 2:
        res["result"] = "pending (fewer than 2 spaces: e11e/e11f npz not downloaded yet)"
        write_json(out_prefix.with_suffix(".json"), res)
        out_prefix.with_suffix(".md").write_text(
            "# E11f — ключ Платона для людей (v3.15)\n\nСтатус: ожидание — нет файлов e11e-*.npz / e11f-*.npz "
            f"({args.e11e_dir or E11E_DIR}, {args.e11f_dir or E11F_DIR}).\n")
        print(json.dumps(res, indent=1))
        return
    tr_people, test, _, histories = load()          # load_ipip(ipip50.zip, offset=10800): train 2 000, test 1 600
    people = test[:N_PEOPLE]
    Y = {"C": [people[:, TARGET], people[:, TARGET]],
         "hist": [people[:, cols] for cols, _ in histories]}
    cohort = {"C": [tr_people[:, TARGET].mean(0)] * 2, "hist": [tr_people[:, cols].mean(0) for cols, _ in histories]}
    names = [s["name"] for s in spaces]
    nS = len(spaces)
    res["spaces"] = [{k: s[k] for k in ("name", "model", "channel", "layer", "source", "d")} for s in spaces]
    res["procedure"] = {"fit": "people 0..199", "eval": "people 200..399", "k_max": K_MAX,
                        "alpha_grid": "c * 10^g, g = linspace(-3, 6, 37), c = mean eigenvalue of Zc'Zc (fit)",
                        "folds": f"{N_FOLDS}-fold, default_rng(9191 + 1000 + split_id)",
                        "random_splits": f"{N_SPLITS}, default_rng({SEED_SPLIT})",
                        "bootstrap": f"eval people, {B_BOOT if not args.quick else 0} draws, default_rng({SEED_BOOT})",
                        "direction": "'D -> R': reader of donor D applied to recipient R rotated into D (key R->D)",
                        "share": "(MSE_P1 - MSE_transfer) / (MSE_P1 - MSE_own(R)); P1 = item means of the fit people"}
    fit, ev = np.arange(N_FIT), np.arange(N_FIT, N_PEOPLE)
    fixed = run_split(spaces, Y, fit, ev, 0, cohort_mean=cohort)
    # v3.19 par. 6: reference reader on the 20 raw history answers (same protocol, same folds / splits / draws)
    raw = [dict(model="raw20", channel="answers", layer="-", name="raw20|answers|-", d=20, source="load_ipip test 0..399",
                X=[people[:, cols].astype(np.float64) for cols, _ in histories])]
    ref_fixed = run_split(raw, Y, fit, ev, 0)
    ref_split_gain = {t: [] for t in Y}
    print(f"fixed split done ({time.time() - t0:.0f}s, {nS} spaces)", flush=True)
    W = None if args.quick else boot_weights(len(ev), B_BOOT, SEED_BOOT)
    rng = np.random.default_rng(SEED_SPLIT)
    split_sh = {t: [] for t in Y}
    split_parts = {t: [] for t in Y}          # (P1, own, transfer) means per split, for pooled group shares
    n_splits = 0 if args.quick else N_SPLITS
    for s in range(n_splits):
        perm = rng.permutation(N_PEOPLE)
        o = run_split(spaces, Y, np.sort(perm[:N_FIT]), np.sort(perm[N_FIT:]), s + 1)
        o_ref = run_split(raw, Y, np.sort(perm[:N_FIT]), np.sort(perm[N_FIT:]), s + 1)
        for t in Y:
            ref_split_gain[t].append(float(o_ref[t]["se_p1"].mean() - o_ref[t]["se_own"][0].mean()))
            split_sh[t].append(share_point(o[t])[0])
            split_parts[t].append((o[t]["se_p1"].mean(), o[t]["se_own"].mean(1), o[t]["se_tr"].mean(2)))
    print(f"random splits done ({time.time() - t0:.0f}s)", flush=True)
    sens = {}
    if not args.quick:
        for k in SENS_K:
            sens[f"k={k}"] = run_split(spaces, Y, fit, ev, 0, k_max=k)
        sens["shuffled_key"] = run_split(spaces, Y, fit, ev, 0, shuffle_key=True)
    groups = pair_groups(names)
    res["targets"] = {}
    for t in Y:
        o = fixed[t]
        sh, den = share_point(o)
        bsh, bden = boot_shares(o, W) if W is not None else (None, None)
        ssh = np.array(split_sh[t]) if split_sh[t] else None
        mse_tr = o["se_tr"].mean(2)
        r_tr = np.nanmean(o["r_tr"], axis=2)
        block = {"P1_fit_mse": float(o["se_p1"].mean()), "P1_fit_profile_r": float(np.nanmean(o["r_p1"])),
                 "P1_cohort2000_mse": float(o["se_p1c"].mean()),
                 "own": {n: {"mse": float(o["se_own"][i].mean()), "profile_r": float(np.nanmean(o["r_own"][i])),
                             "gain_vs_P1": float(o["se_p1"].mean() - o["se_own"][i].mean()),
                             "alpha_grid_index_h0_h1": o["alpha_idx"][:, i].tolist(), "k": int(o["k"][i]),
                             "alpha_at_grid_edge": bool(np.isin(o["alpha_idx"][:, i], (0, len(ALPHA_EXP) - 1)).any())}
                         for i, n in enumerate(names)},
                 "matrix": {}}
        if W is not None:
            own_b = o["se_own"] @ W.T
            p1_b = W @ o["se_p1"]
            for i, n in enumerate(names):
                lo, hi = ci(p1_b - own_b[i])
                block["own"][n]["gain_vs_P1_ci95"] = [float(lo), float(hi)]
                block["own"][n]["share_defined"] = bool(lo > 0)     # own reader beats P1 (CI excludes 0)
        for d in range(nS):
            for r in range(nS):
                cell = {"share": float(sh[d, r]), "mse_transfer": float(mse_tr[d, r]),
                        "profile_r_transfer": float(r_tr[d, r]),
                        "key_resid_fit": float(o["key_resid_fit"][d, r]),
                        "key_resid_eval": float(o["key_resid_eval"][d, r]), "key_scale": float(o["key_scale"][d, r])}
                if bsh is not None:
                    lo, hi = ci(bsh[d, r])
                    cell.update(share_ci95=[float(lo), float(hi)],
                                boot_frac_denominator_le0=float((bden[0, r] <= 0).mean()),
                                mse_transfer_ci95=[float(x) for x in ci(np.tensordot(o["se_tr"][d, r], W, ([0], [1])))],
                                profile_r_ci95=[float(x) for x in ci(wmean(W, o["r_tr"][d, r]))])
                if ssh is not None:
                    v = ssh[:, d, r]
                    cell.update(splits_median=float(np.nanmedian(v)), splits_mean=float(np.nanmean(v)),
                                splits_p10=float(np.nanpercentile(v, 10)),
                                splits_p90=float(np.nanpercentile(v, 90)))
                for lab, so in sens.items():
                    cell[f"sens_{lab}_share"] = float(share_point(so[t])[0][d, r])
                block["matrix"][f"{names[d]} -> {names[r]}"] = cell
        block["groups"] = {lay: {g: summarize_group(p, o, sh, W, split_parts[t]) for g, p in gg.items()}
                           for lay, gg in groups.items()}
        # v3.19 par. 6: reference reader (20 raw answers) and gains as shares of the reference gain
        orf = ref_fixed[t]
        assert np.allclose(orf["se_p1"], o["se_p1"])
        ref_gain = float(orf["se_p1"].mean() - orf["se_own"][0].mean())
        ref = {"input": "20 сырых ответов истории h (тот же протокол читателя)", "mse": float(orf["se_own"][0].mean()),
               "profile_r": float(np.nanmean(orf["r_own"][0])), "gain_vs_P1": ref_gain, "k": int(orf["k"][0]),
               "alpha_grid_index_h0_h1": orf["alpha_idx"][:, 0].tolist(),
               "alpha_at_grid_edge": bool(np.isin(orf["alpha_idx"][:, 0], (0, len(ALPHA_EXP) - 1)).any())}
        if W is not None:
            ref_b = W @ o["se_p1"] - orf["se_own"][0] @ W.T
            ref["gain_vs_P1_ci95"] = [float(x) for x in ci(ref_b)]
        if ref_split_gain[t]:
            ref["splits_median_gain"] = float(np.median(ref_split_gain[t]))
        for i, n in enumerate(names):
            g = block["own"][n]["gain_vs_P1"]
            block["own"][n]["share_of_reference_gain"] = g / ref_gain if abs(ref_gain) > 1e-12 else None
            if W is not None:
                lo, hi = ci((W @ o["se_p1"] - o["se_own"][i] @ W.T) / ref_b)
                block["own"][n]["share_of_reference_gain_ci95"] = [float(lo), float(hi)]
        for d in range(nS):
            for r in range(nS):
                cell = block["matrix"][f"{names[d]} -> {names[r]}"]
                cell["transfer_gain_share_of_reference"] = ((float(o["se_p1"].mean()) - cell["mse_transfer"]) / ref_gain
                                                            if abs(ref_gain) > 1e-12 else None)
        for lay, gg in groups.items():
            for g, pairs in gg.items():
                num = sum(float(o["se_p1"].mean()) - float(mse_tr[a, b_]) for a, b_ in pairs)
                block["groups"][lay][g]["transfer_gain_share_of_reference"] = (num / (len(pairs) * ref_gain)
                                                                               if abs(ref_gain) > 1e-12 else None)
        own_g = {n: block["own"][n]["gain_vs_P1"] for n in names}
        block["reference_raw20"] = ref
        block["reference_check"] = {"reference_gain_ge_every_own_gain": bool(all(v <= ref_gain + 1e-12 for v in own_g.values())),
                                    "max_own_gain": max(own_g.values()) if own_g else None,
                                    "max_own_space": max(own_g, key=own_g.get) if own_g else None,
                                    "spaces_above_reference": [n for n, v in own_g.items() if v > ref_gain + 1e-12]}
        block["diagonal_share_check"] = float(np.nanmax(np.abs(np.diag(sh) - 1))) if nS else None
        res["targets"][t] = block
    res["forecasts"] = forecasts(res, groups)
    res["checks"] = checks_e11f(spaces)
    res["seconds"] = round(time.time() - t0, 1)
    write_json(out_prefix.with_suffix(".json"), res)
    write_md(out_prefix.with_suffix(".md"), res, names)
    plot(res, names, fig_path, args.mock_label)
    print(json.dumps({t: {lay: {g: round(v["share_fixed"], 3) for g, v in gg.items()}
                          for lay, gg in res["targets"][t]["groups"].items()} for t in res["targets"]}, indent=1))
    print(f"wrote {out_prefix}.json/.md, {fig_path} ({res['seconds']}s)")


def forecasts(res, groups):
    """Descriptive check of the author's forecasts (v3.15), target C, per layer. No verdicts (exploration)."""
    out = {}
    g = res["targets"]["C"]["groups"]
    for lay in g:
        G = g[lay]
        f = {}
        fam = [k for k in G if k.startswith(("size", "base<->T5", "T5-real<->"))]
        f["F1 same family share >= 0.5"] = {k: G[k]["share_fixed"] for k in fam}
        tp = [k for k in G if k.startswith("text<->picture")]
        f["F2 text<->picture share < 0.5"] = {k: G[k]["share_fixed"] for k in tp}
        a, b = "F3: T5-real -> Qwen3.5-9B", "F3: other bases (2B/4B/27B) -> Qwen3.5-9B"
        if a in G and b in G:
            f["F3 T5-real -> base < base -> base"] = {
                "T5-real -> 9B": G[a]["share_fixed"], "other bases -> 9B": G[b]["share_fixed"],
                "note": "literal 'base -> base' (diagonal) = 1 by construction; operationalised as other bases -> 9B"}
        lj = [k for k in G if k.startswith("LLM<->I-JEPA")]
        if lj:
            others = {k: G[k]["share_fixed"] for k in G if not k.startswith(("LLM<->I-JEPA", "F3", "check"))}
            f["F4 LLM<->I-JEPA lowest"] = {"LLM<->I-JEPA": G[lj[0]]["share_fixed"], "other groups": others}
        out[lay] = f
    return out


def write_md(path, res, names):
    L = [f"# E11f — «ключ Платона» для людей (v3.15)\n", f"Статус: {res['status']}. Создано {res['created']}.\n"]
    if res.get("mock"):
        L.append("> **ПОДСТАВНЫЕ ДАННЫЕ** — проверка кода; числа ничего не говорят о моделях.\n")
    L.append("Доля переноса = (MSE_P1 − MSE_перенос)/(MSE_P1 − MSE_свой); «D → R»: читатель донора D на представлениях "
             "получателя R, повёрнутых ключом R→D (Procrustes + масштаб, подгонка 0–199). Оценка: люди 200–399; "
             "ИИ 95 % — бутстрэп людей оценки (1 000, зерно 4343); «20 разбиений» — медиана [p10; p90]. "
             "Доля группы — объединённое отношение Σ(MSE_P1 − MSE_перенос)/Σ(MSE_P1 − MSE_свой) по парам группы "
             "(устойчиво к малым знаменателям; среднее и медиана долей пар — в JSON). Доля пары не определена, "
             "если ИИ выигрыша своего читателя получателя к P1 содержит 0 (столбец «опр.» ниже).\n")
    for t, lab in (("C", "10 ответов C"), ("hist", "20 ответов истории")):
        B = res["targets"][t]
        L.append(f"\n## Цель: {lab}\n\nP1 (средние подгонки): MSE {fmt(B['P1_fit_mse'], 3)}, r профиля "
                 f"{fmt(B['P1_fit_profile_r'])}; P1 (когорта 2 000): MSE {fmt(B['P1_cohort2000_mse'], 3)}.\n")
        for lay, G in B["groups"].items():
            L.append(f"\n### Группы пар, слой {lay}\n\n| Группа | пар | доля (фикс.) | ИИ 95 % | 20 разбиений |\n|---|---|---|---|---|")
            for g, v in G.items():
                c = v.get("ci95")
                s = v.get("splits_median")
                L.append(f"| {g} | {v['pairs']} | {fmt(v['share_fixed'])} | "
                         f"{'—' if c is None else fmt(c[0]) + '; ' + fmt(c[1])} | "
                         f"{'—' if s is None else fmt(s) + ' [' + fmt(v['splits_p10']) + '; ' + fmt(v['splits_p90']) + ']'} |")
        L.append("\n### Свой читатель против P1 (знаменатель доли) и эталон на сырых ответах (v3.19 §6)\n\n"
                 "| Пространство | k | MSE свой | выигрыш к P1 | ИИ 95 % | опр. | доля эталона [ИИ] | r профиля |\n|---|---|---|---|---|---|---|---|")
        rf = B.get("reference_raw20")
        if rf:
            c = rf.get("gain_vs_P1_ci95")
            L.append(f"| **эталон: 20 сырых ответов** | {rf['k']} | {fmt(rf['mse'], 3)} | {fmt(rf['gain_vs_P1'], 3)} | "
                     f"{'—' if c is None else fmt(c[0], 3) + '; ' + fmt(c[1], 3)} | — | 1 | {fmt(rf['profile_r'])} |")
        for n, v in B["own"].items():
            c = v.get("gain_vs_P1_ci95")
            sc = v.get("share_of_reference_gain_ci95")
            sh = v.get("share_of_reference_gain")
            L.append(f"| {n} | {v['k']} | {fmt(v['mse'], 3)} | {fmt(v['gain_vs_P1'], 3)} | "
                     f"{'—' if c is None else fmt(c[0], 3) + '; ' + fmt(c[1], 3)} | "
                     f"{'—' if 'share_defined' not in v else ('да' if v['share_defined'] else 'нет')}"
                     f"{' (α на краю сетки)' if v['alpha_at_grid_edge'] else ''} | "
                     f"{fmt(sh) if sh is not None else '—'}{'' if sc is None else ' [' + fmt(sc[0]) + '; ' + fmt(sc[1]) + ']'} | "
                     f"{fmt(v['profile_r'])} |")
        if rf:
            rc = B["reference_check"]
            L.append(f"\nЭталон ≥ каждого читателя скрытых состояний (выигрыш к P1): "
                     f"{'да' if rc['reference_gain_ge_every_own_gain'] else 'НЕТ: ' + ', '.join(rc['spaces_above_reference'])}"
                     f" (макс. свой {fmt(rc['max_own_gain'], 3)} у {rc['max_own_space']}; эталон {fmt(rf['gain_vs_P1'], 3)}"
                     + (f"; медиана 20 разбиений {fmt(rf['splits_median_gain'], 3)}" if "splits_median_gain" in rf else "") + ")."
                     + (" Для цели «история» эталон читает поданные ему ответы — тривиальный потолок." if t == "hist" else ""))
            L.append("\nПеренос в долях эталона (объединённо по группе): " + "; ".join(
                f"{lay}/{g}: {fmt(v.get('transfer_gain_share_of_reference'))}" for lay, G in B["groups"].items()
                for g, v in G.items() if not g.startswith("check")) + ".")
    L.append("\n## Прогнозы автора (цель C; описательно, без вердикта)\n")
    for lay, f in res["forecasts"].items():
        L.append(f"- слой {lay}: " + "; ".join(f"{k}: " + ", ".join(
            f"{kk} {fmt(vv) if isinstance(vv, float) else vv}" for kk, vv in v.items() if not isinstance(vv, dict))
            for k, v in f.items()))
    if res.get("checks"):
        L.append("\n## Проверки извлечения\n\n| Пара | ср. косинус строк | мин. | отн. разница |\n|---|---|---|---|")
        for k, v in res["checks"].items():
            L.append(f"| {k} | {fmt(v['mean_row_cosine'], 4)} | {fmt(v['min_row_cosine'], 4)} | {fmt(v['rel_diff_fro'], 4)} |")
    L.append(f"\nДиагональ (свой = перенос с ключом‑тождеством): макс. |доля − 1| = "
             f"{fmt(res['targets']['C']['diagonal_share_check'], 6)}.\n")
    L.append("Не зарегистрировано (контроль/чувствительность, в JSON по каждой паре): ключ на перемешанном соответствии "
             "людей подгонки (`sens_shuffled_key_share`), k = 64 и k = 16, P1 по когорте 2 000.\n")
    path.write_text("\n".join(L) + "\n")


def plot(res, names, path, mock):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    path.parent.mkdir(parents=True, exist_ok=True)
    M = res["targets"]["C"]["matrix"]
    own = res["targets"]["C"]["own"]
    panels = []
    for lay in ("last", "mid"):
        sel = [n for n in names if n.endswith(f"|{lay}") or n.startswith("I-JEPA")]
        if len(sel) >= 2:
            panels.append((lay, sel))
    fig, axes = plt.subplots(1, len(panels), figsize=(7.8 * len(panels), 7.0), squeeze=False,
                             gridspec_kw={"wspace": 0.75})
    for ax, (lay, sel) in zip(axes[0], panels):
        A = np.array([[M[f"{d} -> {r}"]["share"] for r in sel] for d in sel])
        undef = np.array([[not own[r].get("share_defined", True) for r in sel] for _ in sel])
        im = ax.imshow(np.ma.masked_where(undef, np.clip(A, -1, 1)), cmap="RdBu", vmin=-1, vmax=1)
        ax.set_facecolor("#d9d9d9")
        lab = [n.rsplit("|", 1)[0].replace("|text", "·текст").replace("|l1a", "·картинка") for n in sel]
        ax.set_xticks(range(len(sel)), lab, rotation=60, ha="right", fontsize=7)
        ax.set_yticks(range(len(sel)), lab, fontsize=7)
        for i in range(len(sel)):
            for j in range(len(sel)):
                if undef[i, j]:
                    ax.text(j, i, "н/о", ha="center", va="center", fontsize=5, color="#555555")
                elif np.isfinite(A[i, j]):
                    ax.text(j, i, f"{A[i, j]:.2f}".replace("-", "−"), ha="center", va="center", fontsize=5.5,
                            color="white" if abs(A[i, j]) > 0.6 else "#222222")
        ax.set_xlabel("получатель (повёрнут ключом в пространство донора)", fontsize=8)
        ax.set_ylabel("донор (читатель)", fontsize=8)
        ax.set_title(f"Слой: {lay} (I-JEPA — последний)", fontsize=9)
        for s in ax.spines.values():
            s.set_visible(False)
    fig.colorbar(im, ax=axes[0].tolist(), shrink=0.7, label="доля переноса (обрезано до [−1; 1])")
    title = ("E11f: доля переноса, цель — 10 ответов C, оценка 200–399\n"
             "серое «н/о» — свой читатель получателя не лучше P1 (ИИ 95 % содержит 0)")
    if mock:
        title = "ПОДСТАВНЫЕ ДАННЫЕ (проверка кода) — " + title
    fig.suptitle(title, fontsize=10)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


# ---- mock --------------------------------------------------------------------------------------------------------

def cmd_mock(args):
    """Synthetic npz with the e11e/e11f structure. Representation = random linear map of a person latent built from
    the person's real HISTORY answers (no C answers) + shared noise, plus space-specific noise; the picture and
    I-JEPA spaces get a tanh nonlinearity and more noise. Only for checking the code path."""
    out = Path(args.dir)
    out.mkdir(parents=True, exist_ok=True)
    _, test, _, histories = load()
    rng = np.random.default_rng(12345)
    people = test[:N_PEOPLE].astype(float)
    shared = rng.normal(size=(N_PEOPLE, 2, 4))
    lat = np.stack([np.concatenate([(people[:, cols] - 3) @ rng.normal(size=(20, 8)) / 4, shared[:, h]], 1)
                    for h, (cols, _) in enumerate(histories)], 1)              # (400, 2, 12)
    order = json.dumps([f"{p}|{h}" for p in range(N_PEOPLE) for h in (0, 1)])
    flat = lat.reshape(N_PEOPLE * 2, -1)

    def rep(d, noise, nonlin=False):
        X = flat @ rng.normal(size=(flat.shape[1], d)) / np.sqrt(flat.shape[1])
        if nonlin:
            X = np.tanh(X)
        return (X + noise * rng.normal(size=X.shape)).astype(np.float16)

    def save(path, meta, **arr):
        np.savez(path, order=np.array(order), meta=np.array(json.dumps(meta)), **arr)

    for name, d, nl in (("Qwen3.5-9B", 512, 32), ("gemma-3-4b-pt", 384, 34)):
        layers = [nl // 4, nl // 2, 3 * nl // 4, nl]
        text = np.stack([rep(d, 0.5) for _ in layers])
        l1a = np.stack([rep(d, 0.8, True) for _ in layers])
        save(out / f"e11e-{name}.npz", {"name": name, "n_layers": nl, "n_items": 800, "mock": True},
             layers=np.array(layers), text_mean=text, l1a_mean=l1a)
    save(out / f"e11e-{JEPA_NAME}.npz", {"name": JEPA_NAME, "n_items": 800, "mock": True},
         layers=np.array([32]), l1a_mean=rep(640, 1.0, True)[None])
    for name, d in (("Qwen3.5-2B", 256), ("Qwen3.5-4B", 320), ("Qwen3.5-9B", 512), ("t5-9b-real", 512),
                    ("t5-9b-perm", 512), ("Qwen3.6-27B", 640)):
        save(out / f"e11f-{name}.npz", {"name": name, "n_items": 800, "mock": True, "loader": "mock"},
             layers=np.array([16, 32]), text_mean=np.stack([rep(d, 0.5), rep(d, 0.5)]))
    noise = rng.normal(size=(2, N_PEOPLE * 2, 256)).astype(np.float16)     # negative control: no person signal
    save(out / "e11f-mock-noise.npz", {"name": "mock-noise", "n_items": 800, "mock": True, "loader": "mock"},
         layers=np.array([16, 32]), text_mean=noise)
    print(f"mock npz -> {out}: {sorted(p.name for p in out.glob('*.npz'))}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("analyze")
    p.add_argument("--e11e-dir", default=None, help=f"default {E11E_DIR}")
    p.add_argument("--e11f-dir", default=None, help=f"default {E11F_DIR}")
    p.add_argument("--out", default=None, help="output prefix (default A/e11f-platos-key)")
    p.add_argument("--figure", default=None, help="default A/figures/e11f-transfer.png")
    p.add_argument("--quick", action="store_true", help="fixed split only, no bootstrap/splits/sensitivity")
    p.add_argument("--mock-label", action="store_true", help="stamp outputs as MOCK (synthetic input)")
    m = sub.add_parser("mock")
    m.add_argument("--dir", required=True)
    a = ap.parse_args()
    {"analyze": cmd_analyze, "mock": cmd_mock}[a.cmd](a)


if __name__ == "__main__":
    main()
