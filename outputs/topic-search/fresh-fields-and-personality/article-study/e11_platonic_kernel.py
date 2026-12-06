"""E11: platonic item kernel -- do LLM representations of the 50 IPIP-50 items converge to the people kernel?

Plan: input/ideas/text-vs-cohort-plan-v3.8.md (pre-registered amendment, exploratory, no verdicts; IPIP-5 unused).
Basis: Huh, Cheung, Wang, Isola (2024), The Platonic Representation Hypothesis, arXiv:2405.07987.
Mutual-kNN repeats github.com/minyoungg/platonic-rep (metrics.py, mutual_knn): for every object take the k nearest
neighbours under each kernel (self excluded, ties -> lower index), alignment = mean over objects of |A_i & B_i| / k.

Kernels (50 x 50, item order of load_ipip: EXT1..10 AGR1..10 CSN1..10 EST1..10 OPN1..10)
  K_people  Pearson r of the 2 000 training people of IPIP-4 (load_ipip offset 10800, data[:2000]); signed
            (reverse-keyed items as they are) and |r|.
  K_ref     the same on the 1 600 test people of IPIP-1 (offset 0, data[2000:]); the independent "reality".
  K_m       cosine similarity of item representations: nli-roberta-large (mean pooling, H9-b) and
            Qwen3-Embedding-0.6B (last token, T0/H9-a) from work/r7; LLM hidden states from the GPU script.
  K_R5      hosted LLM judgement of the correlation of each of 1 225 item pairs (subcommand r5-pairs).
Families: "signed" compares every kernel with K_ref; "abs" compares with |K_ref|, taking |.| of kernels that are
correlation estimates (people, R5) and the cosine kernels as they are.

Metrics: mutual-kNN (k = 5 primary; 3, 10 descriptive), RSA = Spearman of the 1 225 upper-triangle entries,
linear CKA = <HKH, HLH>_F / (||HKH|| ||HLH||) on the kernels (a cosine kernel is the linear Gram of unit vectors,
a correlation matrix the linear Gram of standardised item columns).

Assumptions (stated; checked in code where possible -> JSON `checks`):
  A1. The three item-text sources (load_ipip offset 0 and 10800, work/t5/inputs.npz `statements`) list the same 50
      texts in the same order; the r7 embedding files are those recorded in adapter-identity-r7-ipip4.json (sha256)
      and their rows follow that order (checked: domain block structure exceeds an item-permutation null).
  A2. IPIP-4 training and IPIP-1 test people are disjoint (offset ranges [10800, 14400) vs [0, 3600) of one
      permutation of distinct archive rows) and come from the same population.
  A3. People are i.i.d. units for the people bootstrap (1 000, seed 4242): the K_ref resample is redrawn,
      the model kernel is fixed; the ceiling K_people vs K_ref redraws both cohorts.
  A4. Under the null the item labels of K_m are exchangeable (1 000 permutations, seed 1111, not fixed in v3.8);
      for mutual-kNN the null mean must be close to k / 49 (checked).
  A5. Small-N kernels (E11b, N = 5, 10): a correlation that is undefined because an item has no variance in the
      subsample is set to 0 (counted). Subsamples are drawn without replacement (N = 2 000 is the full cohort).
  A6. Item bootstrap for E11c (1 000, seed 5151, not fixed in v3.8): a resampled item set contains duplicates;
      pairs of copies of the same item are excluded from the kNN search and from RSA, CKA uses the full matrix.
  A7. v3.19 par. 5 (base "scale key"): K_key = 50 x 50 kernel of the published IPIP-50 key (adapter_identity_ipip.POSITIVE:
      domain and key sign): +1 same domain and same key sign, -1 same domain and opposite sign, 0 different domains,
      diagonal 1. K_key has massive ties; mutual-kNN breaks ties by the lower item index (as everywhere in E11), so
      its kNN values depend on the item order within a key group (stated). In the |r| family |K_key| (same-domain
      indicator) is used. Gain of a model kernel over the key: (a) metric(model) - metric(K_key) with the E11 people
      bootstrap of K_ref (1 000, seed 4242, the same K_ref resamples as the E11 people bootstrap: per draw test
      indices, then training indices, the latter discarded); (b) partial RSA = partial Pearson correlation of the
      ranks (Spearman) of the model and K_ref upper triangles given the K_key upper triangle (average ranks for ties).
      Reading (v3.19): "knowledge beyond the key" if the lower 95 % bound of (a) > 0 for CKA and for RSA.
  No distributional assumption is needed: all intervals are percentile intervals.

Seeds: 1111 (item-permutation null), 4242 (people bootstrap), 7171 (E11b subsamples), 5151 (E11c item bootstrap).

Subcommands
  local                       kernels of people and embeddings, null, people bootstrap, E11b, E11d (T0, H9-a/b)
  gpu-script                  write e11_hidden_states_gpu.py (hidden states on the GPU box)
  analyze                     work/e11/hs-*.npz (+ r5-pairs caches) -> E11a, E11b, E11c, E11d; rewrites JSON/MD/PNG
  r5-pairs --model M [...]    1 225 pair judgements through the shared Adaption rate limiter (no call is made by
                              `local` or `analyze`); run as: python3 tools/adaption_env.py --slot N -- <python> ...
"""

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "3")
import numpy as np  # noqa: E402
from scipy.stats import rankdata, spearmanr  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
WORK = HERE.parents[3] / "work"
E11 = WORK / "e11"
ZIP = WORK / "adapter-evidence" / "ipip50.zip"
OUT_JSON = HERE / "e11-platonic-kernel.json"
OUT_MD = HERE / "e11-platonic-kernel.md"
FIG = HERE / "figures" / "e11-alignment.png"
GPU_OUT = HERE / "e11_hidden_states_gpu.py"
R7_JSON = HERE / "adapter-identity-r7-ipip4.json"
T5_JSON = HERE / "adapter-identity-t5-ipip4.json"

OFF_TRAIN, OFF_REF = 10800, 0
KS = (3, 5, 10)
PRIMARY = "mknn5"
METRICS = ("mknn3", "mknn5", "mknn10", "rsa", "cka")
N_GRID = (5, 10, 20, 50, 100, 200, 500, 2000)
B_NULL, SEED_NULL = 1000, 1111
B_PBOOT, SEED_PBOOT = 1000, 4242
B_NEQ, SEED_NEQ = 200, 7171
B_IBOOT, SEED_IBOOT = 1000, 5151
DOMAINS = ("EXT", "AGR", "CSN", "EST", "OPN")
DOMAIN = np.repeat(np.arange(5), 10)
TRI = np.triu_indices(50, 1)
EMB = {"nli-roberta-large": "emb-nli-roberta-large.npy", "qwen3-embedding-0.6b": "emb-qwen3-embedding-0.6b.npy"}
EMB_R7_KEY = {"nli-roberta-large": "embeddings_H9b", "qwen3-embedding-0.6b": "embeddings_T0_H9a"}
# E11d: forecasting rival -> kernel that carries its text knowledge (r7: T0 and H9-a use Qwen3-Embedding, H9-b SBERT)
R7_X = {"T0_text_ridge": "qwen3-embedding-0.6b", "H9a_text_rule": "qwen3-embedding-0.6b",
        "H9b_abdurahman": "nli-roberta-large"}
E11D_TARGET = "CSN"   # T5 predicts CSN only (TARGET = items 20..29); r7 rivals are read for the same target
SIZE_B = {"Qwen3.5-2B": 2, "Qwen3.5-4B": 4, "Qwen3.5-9B": 9, "Qwen3.6-27B": 27, "gemma-3-4b-pt": 4,
          "Qwen3-4B-Base": 4}
T5_SIZES = {"2b": "Qwen3.5-2B", "4b": "Qwen3.5-4B", "9b": "Qwen3.5-9B", "27b": "Qwen3.6-27B"}
OTHER_ADAPTERS = {"t5-g4b": "gemma-3-4b-pt", "t5-hp-9b": "Qwen3.5-9B", "r3-4b-base": "Qwen3-4B-Base"}
R5_PROMPT = ("Think of a large, general adult population answering a personality questionnaire. Each person rates "
             "every statement from 1 (disagree) to 5 (agree).\n\nStatement A: \"{a}\"\nStatement B: \"{b}\"\n\n"
             "Estimate the Pearson correlation between people's ratings of statement A and their ratings of "
             "statement B, as a number from -1 to 1. Reply only with JSON: {{\"r\": <number>}}")
PALETTE = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")


# ---- kernels and metrics ------------------------------------------------------------------------

def corr_kernel(x):
    """Pearson r between item columns; undefined r (zero variance) -> 0, diagonal 1. Returns (K, n_undefined)."""
    x = np.asarray(x, dtype=float)
    x = x - x.mean(axis=0)
    sd = np.sqrt((x * x).sum(axis=0))
    with np.errstate(divide="ignore", invalid="ignore"):
        k = (x.T @ x) / np.outer(sd, sd)
    bad = ~np.isfinite(k)
    np.fill_diagonal(bad, False)
    k[~np.isfinite(k)] = 0.0
    np.fill_diagonal(k, 1.0)
    return k, int(bad.sum() // 2)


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


def mutual_knn(ka, kb, k, excl=None):
    return float((knn_mask(ka, k, excl) & knn_mask(kb, k, excl)).sum(axis=1).mean() / k)


def rsa(ka, kb, sel=None):
    a, b = ka[TRI], kb[TRI]
    if sel is not None:
        a, b = a[sel], b[sel]
    ra, rb = rankdata(a), rankdata(b)
    ra -= ra.mean()
    rb -= rb.mean()
    return float((ra @ rb) / np.sqrt((ra @ ra) * (rb @ rb)))


def _center(k):
    return k - k.mean(axis=0) - k.mean(axis=1)[:, None] + k.mean()


def cka(ka, kb):
    a, b = _center(ka), _center(kb)
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))


def align(ka, kb, items=None):
    """All metrics for two 50 x 50 kernels; `items` = bootstrap item indices (duplicates allowed)."""
    excl, sel = None, None
    if items is not None:
        ka, kb = ka[np.ix_(items, items)], kb[np.ix_(items, items)]
        excl = items[:, None] == items[None, :]
        np.fill_diagonal(excl, False)
        sel = ~excl[TRI]
    out = {f"mknn{k}": mutual_knn(ka, kb, k, excl) for k in KS}
    out["rsa"] = rsa(ka, kb, sel)
    out["cka"] = cka(ka, kb)
    return out


def fam(kernel, family, is_estimate):
    """Kernel as used in a family: |.| only for correlation estimates in the abs family."""
    return np.abs(kernel) if (family == "abs" and is_estimate) else kernel


# ---- v3.19 par. 5: the scale-key base ----------------------------------------------------------------------

KS_KEY = (3, 5, 10, 20)
KEY_METRICS = ("mknn3", "mknn5", "mknn10", "mknn20", "rsa", "cka")


def key_kernel():
    """K_key from the IPIP-50 key (domain, sign) in load_ipip item order. Returns (K, sign)."""
    from adapter_identity_ipip import POSITIVE
    assert tuple(POSITIVE) == DOMAINS
    sign = np.concatenate([np.where(np.isin(np.arange(1, 11), POSITIVE[d]), 1.0, -1.0) for d in DOMAINS])
    k = np.where(DOMAIN[:, None] == DOMAIN[None, :], np.outer(sign, sign), 0.0)
    np.fill_diagonal(k, 1.0)
    return k, sign


def _rank_c(v):
    r = rankdata(v)
    return r - r.mean()


def _corr(a, b):
    return float((a @ b) / np.sqrt((a @ a) * (b @ b)))


def partial_from(r_mr, r_mk, r_rk):
    return float((r_mr - r_mk * r_rk) / np.sqrt((1 - r_mk ** 2) * (1 - r_rk ** 2)))


class _Prep:
    """Pre-computed pieces of a fixed kernel for fast alignment with many K_ref draws."""

    def __init__(self, k):
        self.k = np.asarray(k, float)
        self.masks = {kk: knn_mask(self.k, kk) for kk in KS_KEY}
        self.rank = _rank_c(self.k[TRI])
        c = _center(self.k)
        self.c, self.cn = c, np.sqrt((c * c).sum())

    def align(self, ref):
        out = {f"mknn{kk}": float((self.masks[kk] & ref.masks[kk]).sum(axis=1).mean() / kk) for kk in KS_KEY}
        out["rsa"] = _corr(self.rank, ref.rank)
        out["cka"] = float((self.c * ref.c).sum() / (self.cn * ref.cn))
        return out


def key_analysis(train, test, kr, kernels, curve, boot=None, b=B_PBOOT, seed=SEED_PBOOT):
    """v3.19 par. 5: K_key vs K_ref (metrics, N_eq) and gain of every model kernel over K_key (difference with the
    people bootstrap of K_ref; partial RSA given K_key). kernels: name -> (K, is_estimate)."""
    t0 = time.time()
    kk, sign = key_kernel()
    kp = corr_kernel(train)[0]
    same = (DOMAIN[:, None] == DOMAIN[None, :]) & ~np.eye(50, dtype=bool)
    checks = {"symmetric": bool(np.array_equal(kk, kk.T)), "diagonal_ones": bool(np.all(np.diag(kk) == 1.0)),
              "values_in_-1_0_1": bool(np.isin(kk, (-1.0, 0.0, 1.0)).all()),
              "positive_keyed_items": int((sign > 0).sum()),
              "sign_agreement_with_K_people_within_domain": float((np.sign(kp[same]) == kk[same]).mean()),
              "sign_agreement_with_K_ref_within_domain": float((np.sign(kr[same]) == kk[same]).mean())}
    fams = ("signed", "abs")
    preps = {f: {n: _Prep(fam(k, f, est)) for n, (k, est) in kernels.items()} for f in fams}
    for f in fams:
        preps[f]["K_key"] = _Prep(fam(kk, f, True))
    names = list(kernels)
    obs = {}
    for f, ref in (("signed", kr), ("abs", np.abs(kr))):
        rp = _Prep(ref)
        obs[f] = {n: preps[f][n].align(rp) for n in names + ["K_key"]}
        r_rk = _corr(rp.rank, preps[f]["K_key"].rank)
        for n in names:
            pm = preps[f][n]
            obs[f][n]["partial_rsa_given_key"] = partial_from(_corr(pm.rank, rp.rank), _corr(pm.rank, preps[f]["K_key"].rank), r_rk)
            obs[f][n]["rsa_with_K_key"] = _corr(pm.rank, preps[f]["K_key"].rank)
    rng = np.random.default_rng(seed)
    draws = {f: {n: {m: np.zeros(b) for m in KEY_METRICS + ("partial_rsa_given_key",)} for n in names + ["K_key"]}
             for f in fams}
    for i in range(b):
        krb = corr_kernel(test[rng.integers(0, len(test), len(test))])[0]
        rng.integers(0, len(train), len(train))             # same stream as people_bootstrap (training draw unused)
        for f, ref in (("signed", krb), ("abs", np.abs(krb))):
            rp = _Prep(ref)
            r_rk = _corr(rp.rank, preps[f]["K_key"].rank)
            for n in names + ["K_key"]:
                a = preps[f][n].align(rp)
                for m in KEY_METRICS:
                    draws[f][n][m][i] = a[m]
                if n != "K_key":
                    pm = preps[f][n]
                    draws[f][n]["partial_rsa_given_key"][i] = partial_from(
                        a["rsa"], _corr(pm.rank, preps[f]["K_key"].rank), r_rk)
    if boot is not None:                                     # same K_ref resamples as the E11 people bootstrap
        n0 = next((n for n in names if n in boot), None)
        if n0 is not None:
            checks["bootstrap_stream_equals_E11_people_bootstrap"] = {
                "kernel": n0, "max_abs_diff_mknn5_rsa_cka": float(max(np.abs(draws["signed"][n0][m] - boot[n0]["signed"][m]).max()
                                                                     for m in ("mknn5", "rsa", "cka")))}
    key = {}
    for f in fams:
        key[f] = {m: {"value": obs[f]["K_key"][m], "ci95_people": q(draws[f]["K_key"][m])} for m in KEY_METRICS}
        for m in METRICS:
            key[f][m]["N_eq"] = n_eq(obs[f]["K_key"][m], curve[f][m])
            key[f][m]["N_eq_interp_loglinear"] = n_eq_interp(obs[f]["K_key"][m], curve[f][m])
    gain = {}
    for n in names:
        gain[n] = {}
        for f in fams:
            row = {}
            for m in KEY_METRICS:
                d = draws[f][n][m] - draws[f]["K_key"][m]
                row[m] = {"model": obs[f][n][m], "key": obs[f]["K_key"][m], "diff": obs[f][n][m] - obs[f]["K_key"][m],
                          "diff_ci95_people": q(d)}
            row["partial_rsa_given_key"] = {"value": obs[f][n]["partial_rsa_given_key"],
                                            "ci95_people": q(draws[f][n]["partial_rsa_given_key"])}
            row["rsa_with_K_key"] = obs[f][n]["rsa_with_K_key"]
            row["beyond_key"] = bool(row["cka"]["diff_ci95_people"][0] > 0 and row["rsa"]["diff_ci95_people"][0] > 0)
            gain[n][f] = row
    return {"plan": "input/ideas/text-vs-cohort-plan-v3.19.md §5",
            "definition": "K_key: +1 один домен и один знак ключа; −1 один домен, разный знак; 0 разные домены; диагональ 1 "
                          "(ключ IPIP-50 = adapter_identity_ipip.POSITIVE); семейство |r| — |K_key|",
            "reading": "«знание сверх ключа», если нижняя граница 95 % ИИ разности (модель − K_key) > 0 по CKA и по RSA",
            "bootstrap": f"люди K_ref, {b}, зерно {seed} (те же пересэмплы, что у бутстрэпа E11)",
            "ties_note": "у K_key массовые совпадения значений; mutual-kNN разрывает их по меньшему индексу пункта",
            "checks": checks, "K_key_vs_K_ref": key, "gain_over_key": gain, "seconds": round(time.time() - t0, 1)}


def q(v, lo=2.5, hi=97.5):
    return [float(np.percentile(v, lo)), float(np.percentile(v, hi))]


# ---- data ---------------------------------------------------------------------------------------

def norm_text(s):
    return " ".join(str(s).split())


def statements_sha(statements):
    return hashlib.sha256("\n".join(norm_text(s) for s in statements).encode()).hexdigest()


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_people():
    from adapter_identity_ipip import load_ipip
    train4, _, st4, *_ = load_ipip(ZIP, offset=OFF_TRAIN)
    _, test1, st1, *_ = load_ipip(ZIP, offset=OFF_REF)
    return train4, test1, st4, st1


def references(train, test):
    kp, nan_p = corr_kernel(train)
    kr, nan_r = corr_kernel(test)
    return {"K_people": kp, "K_ref": kr, "undefined": {"K_people": nan_p, "K_ref": nan_r}}


def load_embeddings():
    out = {}
    for name, fname in EMB.items():
        out[name] = np.load(WORK / "r7" / fname)
    return out


def domain_contrast(k_mat):
    same = (DOMAIN[:, None] == DOMAIN[None, :])
    off = ~np.eye(50, dtype=bool)
    return float(k_mat[same & off].mean() - k_mat[~same].mean())


def order_check(k_mat, use_abs, b=1000, seed=31):
    """Domain block contrast of a kernel versus random item labels (A1: rows follow the load_ipip order)."""
    k_mat = np.abs(k_mat) if use_abs else k_mat
    obs = domain_contrast(k_mat)
    rng = np.random.default_rng(seed)
    null = np.array([domain_contrast(k_mat[np.ix_(p, p)]) for p in (rng.permutation(50) for _ in range(b))])
    return {"contrast": obs, "null_mean": float(null.mean()), "null_sd": float(null.std()),
            "z": float((obs - null.mean()) / null.std()), "p": float((1 + (null >= obs).sum()) / (1 + b))}


# ---- inference ----------------------------------------------------------------------------------

def perm_null(k_m, k_ref, b=B_NULL, seed=SEED_NULL):
    rng = np.random.default_rng(seed)
    rows = [align(k_m[np.ix_(p, p)], k_ref) for p in (rng.permutation(50) for _ in range(b))]
    return {m: np.array([r[m] for r in rows]) for m in METRICS}


def people_bootstrap(train, test, kernels, b=B_PBOOT, seed=SEED_PBOOT):
    """kernels: name -> (K, is_estimate). Returns name -> family -> metric -> draws; 'ceiling' resamples both."""
    rng = np.random.default_rng(seed)
    draws = {n: {f: {m: [] for m in METRICS} for f in ("signed", "abs")} for n in list(kernels) + ["ceiling"]}
    for _ in range(b):
        kr = corr_kernel(test[rng.integers(0, len(test), len(test))])[0]
        kp = corr_kernel(train[rng.integers(0, len(train), len(train))])[0]
        refs = {"signed": kr, "abs": np.abs(kr)}
        for fam_name, ref in refs.items():
            for name, (k_m, est) in kernels.items():
                for m, v in align(fam(k_m, fam_name, est), ref).items():
                    draws[name][fam_name][m].append(v)
            for m, v in align(fam(kp, fam_name, True), ref).items():
                draws["ceiling"][fam_name][m].append(v)
    return {n: {f: {m: np.array(v) for m, v in d.items()} for f, d in fd.items()} for n, fd in draws.items()}


def summarise_model(k_m, est, k_ref, boot=None, with_null=True):
    out = {}
    for fam_name, ref in (("signed", k_ref), ("abs", np.abs(k_ref))):
        km = fam(k_m, fam_name, est)
        obs = align(km, ref)
        null = perm_null(km, ref) if with_null else None
        out[fam_name] = {}
        for m in METRICS:
            row = {"value": obs[m]}
            if boot is not None:
                row["ci95_people"] = q(boot[fam_name][m])
            if null is not None:
                row.update({"null_mean": float(null[m].mean()), "null_q95": float(np.percentile(null[m], 95)),
                            "p_perm": float((1 + (null[m] >= obs[m]).sum()) / (1 + len(null[m])))})
            out[fam_name][m] = row
    return out


def n_equiv_curve(train, k_ref, grid=N_GRID, b=B_NEQ, seed=SEED_NEQ):
    rng = np.random.default_rng(seed)
    curve = {f: {m: {} for m in METRICS} for f in ("signed", "abs")}
    undefined = {}
    refs = {"signed": k_ref, "abs": np.abs(k_ref)}
    for n in grid:
        rows = {f: {m: [] for m in METRICS} for f in refs}
        n_bad = 0
        for _ in range(b):
            k_n, bad = corr_kernel(train[rng.choice(len(train), n, replace=False)])
            n_bad += bad
            for f, ref in refs.items():
                for m, v in align(fam(k_n, f, True), ref).items():
                    rows[f][m].append(v)
        undefined[str(n)] = n_bad / b
        for f in refs:
            for m in METRICS:
                v = np.array(rows[f][m])
                curve[f][m][str(n)] = {"median": float(np.median(v)), "q025": float(np.percentile(v, 2.5)),
                                       "q975": float(np.percentile(v, 97.5))}
    return curve, undefined


def n_eq(value, curve_fm):
    """Smallest N whose median alignment K_N vs K_ref >= value; '<=5' / '>2000' at the ends."""
    ns = sorted(int(n) for n in curve_fm)
    for n in ns:
        if curve_fm[str(n)]["median"] >= value:
            return f"<={n}" if n == ns[0] else n
    return f">{ns[-1]}"


def n_eq_interp(value, curve_fm):
    """Descriptive: N at which the median curve reaches `value`, log-linear between grid points (None outside)."""
    ns = sorted(int(n) for n in curve_fm)
    med = [curve_fm[str(n)]["median"] for n in ns]
    for (n0, m0), (n1, m1) in zip(zip(ns, med), zip(ns[1:], med[1:])):
        if m0 <= value <= m1 and m1 > m0:
            t = (value - m0) / (m1 - m0)
            return float(np.exp(np.log(n0) + t * (np.log(n1) - np.log(n0))))
    return None


def n_eq_table(models_summary, curve):
    return {name: {f: {m: n_eq(s[f][m]["value"], curve[f][m]) for m in METRICS} for f in ("signed", "abs")}
            for name, s in models_summary.items()}


def n_eq_interp_table(models_summary, curve):
    return {name: {f: {m: n_eq_interp(s[f][m]["value"], curve[f][m]) for m in METRICS} for f in ("signed", "abs")}
            for name, s in models_summary.items()}


def item_bootstrap(kernels, k_ref, b=B_IBOOT, seed=SEED_IBOOT, family="signed"):
    """kernels: name -> (K, est). Returns name -> metric -> draws (same item draws for every kernel)."""
    rng = np.random.default_rng(seed)
    ref = k_ref if family == "signed" else np.abs(k_ref)
    out = {n: {m: [] for m in METRICS} for n in kernels}
    for _ in range(b):
        items = rng.integers(0, 50, 50)
        for n, (k, est) in kernels.items():
            for m, v in align(fam(k, family, est), ref, items).items():
                out[n][m].append(v)
    return {n: {m: np.array(v) for m, v in d.items()} for n, d in out.items()}


def spearman_desc(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3 or np.unique(x).size < 2 or np.unique(y).size < 2:
        return {"rho": None, "p": None, "n": int(len(x))}
    r = spearmanr(x, y)
    return {"rho": float(r.statistic), "p": float(r.pvalue), "n": int(len(x))}


# ---- E11d ---------------------------------------------------------------------------------------

def r7_forecasts():
    d = json.loads(R7_JSON.read_text())
    out = {}
    for x in R7_X:
        r = d["targets"][E11D_TARGET]["rivals"][x]
        mean_t = {k: float(np.mean([d["targets"][t]["rivals"][x][k]["mean"] for t in DOMAINS]))
                  for k in ("C_tilde", "delta_P4")}
        out[x] = {"C_tilde": r["C_tilde"]["mean"], "delta_P4": r["delta_P4"]["mean"],
                  "C_tilde_mean5": mean_t["C_tilde"], "delta_P4_mean5": mean_t["delta_P4"]}
    return out


def t5_forecasts():
    if not T5_JSON.exists():
        return {}
    d = json.loads(T5_JSON.read_text())
    return {n: {"C_tilde": m["metrics"]["C_tilde"]["mean"], "delta_P4": m["metrics"]["delta_P4"]["mean"]}
            for n, m in d.get("models", {}).items()}


def e11d(points):
    """points: list of dicts with X, kernel, align (primary signed), align_rsa, align_cka, C_tilde, delta_P4."""
    out = {"points": points, "n_points": len(points), "n_distinct_kernels": len({p["kernel"] for p in points})}
    for m in ("align_mknn5", "align_rsa", "align_cka"):
        out[f"spearman_{m}_vs_C_tilde"] = spearman_desc([p[m] for p in points], [p["C_tilde"] for p in points])
        out[f"spearman_{m}_vs_delta_P4"] = spearman_desc([p[m] for p in points], [p["delta_P4"] for p in points])
    out["note"] = ("описательно; при < 6 точках или < 4 различных ядрах ранговая связь не информативна "
                   "(T0 и H9-a используют одно ядро).")
    return out


def e11d_points(summaries, fc_map, kernel_of):
    pts = []
    for x, fc in fc_map.items():
        kname = kernel_of(x)
        if kname is None or kname not in summaries:
            continue
        s = summaries[kname]["signed"]
        pts.append({"X": x, "kernel": kname, "align_mknn5": s["mknn5"]["value"], "align_rsa": s["rsa"]["value"],
                    "align_cka": s["cka"]["value"], "C_tilde": fc["C_tilde"], "delta_P4": fc["delta_P4"]})
    return pts


# ---- local --------------------------------------------------------------------------------------

def checks_inputs(st4, st1, emb):
    r7 = json.loads(R7_JSON.read_text())
    ch = {"A1_statements_identical_ipip1_ipip4": [norm_text(s) for s in st1] == [norm_text(s) for s in st4],
          "A1_statements_sha256": statements_sha(st1)}
    inputs = WORK / "t5" / "inputs.npz"
    if inputs.exists():
        with np.load(inputs, allow_pickle=True) as z:        # only `statements` is read
            st_t5 = [norm_text(s) for s in z["statements"]]
        ch["A1_statements_identical_t5_inputs"] = st_t5 == [norm_text(s) for s in st1]
    for name, fname in EMB.items():
        rec = r7[EMB_R7_KEY[name]]
        ch[f"A1_sha256_{name}"] = sha256_file(WORK / "r7" / fname) == rec["sha256_npy"]
        ch[f"A1_shape_{name}"] = list(emb[name].shape)
        ch[f"A1_finite_{name}"] = bool(np.isfinite(emb[name]).all())
    ch["A2_offset_ranges_disjoint"] = (OFF_REF + 3600 <= OFF_TRAIN)
    return ch


def local(args):
    t0 = time.time()
    E11.mkdir(parents=True, exist_ok=True)
    train, test, st4, st1 = load_people()
    assert train.shape == (2000, 50) and test.shape == (1600, 50)
    emb = load_embeddings()
    checks = checks_inputs(st4, st1, emb)
    refs = references(train, test)
    kp, kr = refs["K_people"], refs["K_ref"]
    kernels = {name: (cos_kernel(e), False) for name, e in emb.items()}
    kernels_c = {f"{name}|centered": (cos_kernel(e, center=True), False) for name, e in emb.items()}
    np.savez(E11 / "kernels-local.npz", K_people=kp, K_ref=kr,
             **{n.replace("|", "_"): k for n, (k, _) in {**kernels, **kernels_c}.items()})
    for name, (k, _) in kernels.items():
        checks[f"A1_domain_order_{name}"] = order_check(k, use_abs=False)
    checks["A1_domain_order_K_ref_abs"] = order_check(kr, use_abs=True)
    checks["K_undefined_correlations"] = refs["undefined"]
    checks["K_ref_min_eigenvalue"] = float(np.linalg.eigvalsh(kr).min())
    checks["K_ref_abs_min_eigenvalue"] = float(np.linalg.eigvalsh(np.abs(kr)).min())
    print("checks", json.dumps({k: v for k, v in checks.items() if not isinstance(v, dict)}), flush=True)

    print("people bootstrap ...", flush=True)
    boot = people_bootstrap(train, test, {**kernels, **kernels_c})
    models = {}
    for name, (k, est) in {**kernels, **kernels_c}.items():
        models[name] = summarise_model(k, est, kr, boot[name], with_null=True)
    ceiling = {}
    for f, ref in (("signed", kr), ("abs", np.abs(kr))):
        obs = align(fam(kp, f, True), ref)
        ceiling[f] = {m: {"value": obs[m], "ci95_people_both": q(boot["ceiling"][f][m])} for m in METRICS}
    # A4: null calibration (expected mutual-kNN under random labels = k / 49)
    null_cal = {f"mknn{k}": {"expected": k / 49, "observed_null_mean":
                             models["nli-roberta-large"]["signed"][f"mknn{k}"]["null_mean"]} for k in KS}
    checks["A4_null_calibration_nli"] = null_cal
    inter = {"nli-roberta-large__vs__qwen3-embedding-0.6b": align(kernels["nli-roberta-large"][0],
                                                                   kernels["qwen3-embedding-0.6b"][0])}
    inter_null = perm_null(kernels["nli-roberta-large"][0], kernels["qwen3-embedding-0.6b"][0])
    inter["null_q95"] = {m: float(np.percentile(inter_null[m], 95)) for m in METRICS}
    for name, (k, _) in kernels.items():
        inter[f"{name}__vs__K_people_signed"] = align(k, kp)
        inter[f"{name}__vs__K_people_abs"] = align(k, np.abs(kp))

    print("E11b ...", flush=True)
    curve, undefined = n_equiv_curve(train, kr)
    checks["A5_undefined_correlations_per_subsample"] = undefined
    neq = n_eq_table(models, curve)
    neq["K_people_2000"] = {f: {m: n_eq(ceiling[f][m]["value"], curve[f][m]) for m in METRICS}
                            for f in ("signed", "abs")}

    print("E11d ...", flush=True)
    pts = e11d_points(models, r7_forecasts(), lambda x: R7_X.get(x))
    result = load_json()
    result.update({
        "experiment": "E11 platonic item kernel", "plan": "input/ideas/text-vs-cohort-plan-v3.8.md",
        "status": "exploratory, descriptive (no verdicts); IPIP-5 not used",
        "basis": "Huh, Cheung, Wang, Isola (2024) arXiv:2405.07987; mutual-kNN as in github.com/minyoungg/platonic-rep",
        "seeds": {"null": SEED_NULL, "people_bootstrap": SEED_PBOOT, "E11b": SEED_NEQ, "E11c_items": SEED_IBOOT},
        "draws": {"null": B_NULL, "people_bootstrap": B_PBOOT, "E11b": B_NEQ, "E11c_items": B_IBOOT},
        "data": {"K_people": "IPIP-4 training, load_ipip(offset=10800)[0], 2000 people",
                 "K_ref": "IPIP-1 test, load_ipip(offset=0)[1], 1600 people",
                 "embeddings": {n: str((WORK / "r7" / f).relative_to(WORK.parent)) for n, f in EMB.items()}},
        "families": "signed: vs K_ref; abs: vs |K_ref| with |.| of correlation-estimate kernels (people, R5)",
        "checks": checks,
        "local": {"script_sha256": sha256_file(__file__), "generated": time.strftime("%Y-%m-%d %H:%M:%S"),
                  "ceiling_K_people_vs_K_ref": ceiling, "models": models, "inter_model": inter,
                  "E11b": {"curve": curve, "N_eq": neq, "N_eq_interp_loglinear": n_eq_interp_table(models, curve)},
                  "E11d": e11d(pts), "seconds": round(time.time() - t0, 1)},
    })
    result["prognoses"] = prognoses(result)
    save_all(result)
    print(f"done in {time.time() - t0:.0f}s -> {OUT_JSON.name}, {OUT_MD.name}, {FIG.name}")


# ---- analyze (GPU hidden states and R5 kernels) -------------------------------------------------

def load_hs():
    out = {}
    for path in sorted(E11.glob("hs-*.npz")):
        if path.name.endswith(".tmp.npz"):
            continue
        with np.load(path, allow_pickle=False) as z:
            meta = json.loads(str(z["meta"]))
            out[meta["name"]] = {"mean": z["mean"].astype(np.float64), "last_tok": z["last_tok"].astype(np.float64),
                                 "layers": z["layers"], "meta": meta, "sha256": sha256_file(path)}
    return out


def hs_kernel(rec, which="mean", layer="last", center=False):
    layers = list(rec["layers"])
    idx = {"last": rec["meta"]["n_layers"], "mid": rec["meta"]["mid_index"]}.get(layer, layer)
    return cos_kernel(rec[which][layers.index(idx)], center=center)


def parse_r(text):
    try:
        start, end = text.index("{"), text.rindex("}") + 1
        r = float(json.loads(text[start:end])["r"])
        return np.array([r]) if -1.0 <= r <= 1.0 and np.isfinite(r) else None
    except Exception:
        return None


def pairs_list():
    return [(i, j) for i in range(50) for j in range(i + 1, 50)]


def load_r5_kernels():
    out = {}
    for path in sorted(E11.glob("r5-pairs-*.jsonl")):
        model = path.stem[len("r5-pairs-"):]
        k = np.full((50, 50), np.nan)
        np.fill_diagonal(k, 1.0)
        n = 0
        for line in path.read_text().splitlines():
            rec = json.loads(line)
            if rec.get("probs") is None:
                continue
            _, i, j = rec["key"].split("|")
            k[int(i), int(j)] = k[int(j), int(i)] = rec["probs"][0]
            n += 1
        out[model] = {"K": k, "n_valid": n, "complete": n == 1225 and np.isfinite(k).all()}
    return out


def analyze(args):
    t0 = time.time()
    result = load_json()
    if "local" not in result:
        raise SystemExit("run `local` first")
    hs = load_hs()
    r5 = load_r5_kernels()
    if not hs and not r5:
        raise SystemExit(f"no hs-*.npz or r5-pairs-*.jsonl in {E11}")
    train, test, *_ = load_people()
    kr = references(train, test)["K_ref"]
    kp = references(train, test)["K_people"]
    curve = result["local"]["E11b"]["curve"]
    kernels = {}
    for name, rec in hs.items():
        for layer in ("last", "mid"):
            kernels[f"{name}|{layer}"] = (hs_kernel(rec, "mean", layer), False)
            kernels[f"{name}|{layer}|centered"] = (hs_kernel(rec, "mean", layer, center=True), False)
            kernels[f"{name}|{layer}|last_tok"] = (hs_kernel(rec, "last_tok", layer), False)
    for model, rec in r5.items():
        if rec["complete"]:
            kernels[f"R5:{model}"] = (rec["K"], True)
    print(f"{len(hs)} hidden-state files, {len(r5)} R5 caches -> {len(kernels)} kernels; bootstrap ...", flush=True)
    registered = {n: v for n, v in kernels.items() if n.count("|") == 1 or n.startswith("R5:")}
    boot = people_bootstrap(train, test, registered)
    models = {}
    for n, (k, est) in kernels.items():
        models[n] = summarise_model(k, est, kr, boot.get(n), with_null=n in registered)
    neq = n_eq_table(models, curve)
    neq_i = n_eq_interp_table(models, curve)
    # all-layer profile (descriptive, signed family, mean pooling)
    profiles = {}
    for name, rec in hs.items():
        profiles[name] = {str(int(l)): align(cos_kernel(rec["mean"][i]), kr) for i, l in enumerate(rec["layers"])}
    # E11a: size and family
    bases = {n: rec for n, rec in hs.items() if rec["meta"]["adapter"] is None}
    e11a = {"bases": {}, "inter_model_mknn5_last": {}}
    for n, rec in bases.items():
        base_dir = Path(rec["meta"]["base"]).name
        e11a["bases"][n] = {"base": base_dir, "nominal_size_B": SIZE_B.get(base_dir),
                            "n_params_B": rec["meta"]["n_params"] / 1e9,
                            **{f"{lay}_{f}_{m}": models[f"{n}|{lay}"][f][m]["value"]
                               for lay in ("last", "mid") for f in ("signed", "abs") for m in ("mknn5", "rsa", "cka")}}
    qwen35 = [n for n, r in bases.items() if Path(r["meta"]["base"]).name.startswith("Qwen3.5") or
              Path(r["meta"]["base"]).name.startswith("Qwen3.6")]
    for lay in ("last", "mid"):
        for m in ("mknn5", "rsa", "cka"):
            e11a[f"spearman_size_vs_{lay}_{m}_qwen35_ladder"] = spearman_desc(
                [bases[n]["meta"]["n_params"] for n in qwen35], [models[f"{n}|{lay}"]["signed"][m]["value"] for n in qwen35])
    pool = {"K_people": (kp, True), "K_ref": (kr, True)}
    for name, e in load_embeddings().items():
        pool[name] = (cos_kernel(e), False)
    for n in hs:
        pool[n] = kernels[f"{n}|last"]
    for n in r5:
        if r5[n]["complete"]:
            pool[f"R5:{n}"] = kernels[f"R5:{n}"]
    names = list(pool)
    e11a["inter_model_mknn5_last"] = {"names": names, "matrix": [[mutual_knn(pool[a][0], pool[b][0], 5) for b in names]
                                                                 for a in names]}
    # E11c: shift toward the people kernel from training (real vs perm), item bootstrap
    e11c = {}
    contrasts = []
    for size, base_dir in T5_SIZES.items():
        contrasts.append((f"t5-{size}", f"base-{base_dir}", f"t5-{size}-real", f"t5-{size}-perm", f"t5-{size}-rep"))
    for ad, base_dir in OTHER_ADAPTERS.items():
        contrasts.append((ad, f"base-{base_dir}", ad, None, None))
    for label, base, real, perm, rep in contrasts:
        if base not in hs or real not in hs:
            continue
        for lay in ("last", "mid"):
            for family in ("signed", "abs"):
                names_c = {"base": base, "real": real, "perm": perm, "rep": rep}
                ks = {role: kernels[f"{n}|{lay}"] for role, n in names_c.items() if n in hs}
                ib = item_bootstrap(ks, kr, family=family)
                ref = kr if family == "signed" else np.abs(kr)
                obs = {role: align(k, ref) for role, (k, _) in ks.items()}
                row = {}
                for m in METRICS:
                    d_real = obs["real"][m] - obs["base"][m]
                    entry = {"base": obs["base"][m], "real": obs["real"][m], "delta_real": d_real,
                             "delta_real_ci95_items": q(ib["real"][m] - ib["base"][m])}
                    for other in ("perm", "rep"):
                        if other in obs:
                            entry[f"delta_{other}"] = obs[other][m] - obs["base"][m]
                            entry[f"delta_{other}_ci95_items"] = q(ib[other][m] - ib["base"][m])
                            entry[f"real_minus_{other}"] = obs["real"][m] - obs[other][m]
                            entry[f"real_minus_{other}_ci95_items"] = q(ib["real"][m] - ib[other][m])
                    row[m] = entry
                e11c[f"{label}|{lay}|{family}"] = row
        hs_diff = float(np.abs(hs[real]["mean"][-1] - hs[base]["mean"][-1]).max())
        e11c[f"{label}|check_hidden_states_differ"] = hs_diff
    # v3.19 par. 5: base "scale key" (registered kernels + the two embeddings)
    key_kernels = dict(registered)
    for name, e in load_embeddings().items():
        key_kernels[name] = (cos_kernel(e), False)
    print("K_key (v3.19 §5) ...", flush=True)
    key_res = key_analysis(train, test, kr, key_kernels, curve, boot=boot)
    # E11d: T5 (+ R5 when metrics are supplied) together with the r7 points
    pts = list(result["local"]["E11d"]["points"])
    t5fc = t5_forecasts()
    pts += e11d_points(models, t5fc, lambda x: f"{x}|last" if f"{x}|last" in models else None)
    if args.r5_metrics:
        fc = json.loads(Path(args.r5_metrics).read_text())
        pts += e11d_points(models, fc, lambda x: f"R5:{x}" if f"R5:{x}" in models else None)
    result["hidden_states"] = {
        "script_sha256": sha256_file(__file__), "generated": time.strftime("%Y-%m-%d %H:%M:%S"),
        "files": {n: {"sha256": r["sha256"], **{k: r["meta"][k] for k in ("base", "adapter", "n_params", "n_layers",
                                                                         "mid_index", "hidden_size", "layers_kept",
                                                                         "pooling", "statements_sha256",
                                                                         "adapter_check")}} for n, r in hs.items()},
        "statements_sha256_ok": all(r["meta"]["statements_sha256"] == result["checks"]["A1_statements_sha256"]
                                    for r in hs.values()),
        "r5_caches": {n: {"n_valid": r["n_valid"], "complete": bool(r["complete"])} for n, r in r5.items()},
        "models": models, "N_eq": neq, "N_eq_interp_loglinear": neq_i, "layer_profiles_signed": profiles, "E11a": e11a, "E11c": e11c,
        "K_key": key_res,
        "E11d": e11d(pts), "seconds": round(time.time() - t0, 1)}
    result["prognoses"] = prognoses(result)
    save_all(result)
    print(f"done in {time.time() - t0:.0f}s")


# ---- prognoses, report, figure ------------------------------------------------------------------

def all_models(result):
    out = dict(result["local"]["models"])
    out.update(result.get("hidden_states", {}).get("models", {}))
    return out


def all_neq(result, interp=False):
    key = "N_eq_interp_loglinear" if interp else "N_eq"
    out = dict(result["local"]["E11b"].get(key, {}))
    out.update(result.get("hidden_states", {}).get(key, {}))
    return out


def registered_names(result):
    """Registered kernels: raw cosine (no |centered, no |last_tok) and R5."""
    return [n for n in all_models(result) if "centered" not in n and "last_tok" not in n]


def neq_num(v):
    if isinstance(v, (int, float)):
        return float(v)
    return float(v.strip("<=>")) * (0.999 if v.startswith("<") else 1.001)


def prognoses(result):
    models = all_models(result)
    neq = all_neq(result)
    reg = registered_names(result)
    best = max(reg, key=lambda n: models[n]["signed"][PRIMARY]["value"])
    hs = result.get("hidden_states", {})
    out = []
    # P1 size
    sp = hs.get("E11a", {}).get(f"spearman_size_vs_last_{PRIMARY}_qwen35_ladder")
    if sp and sp["rho"] is not None:
        out.append({"id": "P1", "text": "Сходство растёт с размером",
                    "status": "подтверждается (описательно)" if sp["rho"] > 0 else "не подтверждается (описательно)",
                    "evidence": f"Спирмен(размер, {PRIMARY} последнего слоя) по лестнице Qwen3.5/3.6 = {sp['rho']:.2f}, n = {sp['n']}"})
    else:
        out.append({"id": "P1", "text": "Сходство растёт с размером", "status": "ожидает скрытых состояний (GPU)",
                    "evidence": "только два эмбеддера, размерной лестницы нет"})
    # P2 N_eq of best model <= 50
    v = neq[best]["signed"][PRIMARY]
    vi = all_neq(result, interp=True).get(best, {}).get("signed", {})
    approx = {m: ("" if vi.get(m) is None else f" (≈{vi[m]:.0f})") for m in ("mknn5", "rsa", "cka")}
    out.append({"id": "P2", "text": "N_eq лучшей модели ≤ 50 людей",
                "status": ("подтверждается" if neq_num(v) <= 50 else "не подтверждается") +
                          (" (пока только эмбеддеры)" if not hs else ""),
                "evidence": f"лучшая по {PRIMARY} (знаковое ядро): {best}, N_eq = {v}{approx['mknn5']}; "
                            f"RSA: {neq[best]['signed']['rsa']}{approx['rsa']}, CKA: {neq[best]['signed']['cka']}{approx['cka']}"})
    # P3 real vs perm
    e11c = hs.get("E11c", {})
    rows = [(k, r) for k, r in e11c.items() if k.endswith("|last|signed") and "real_minus_perm" in r.get(PRIMARY, {})]
    if rows:
        diffs = [r[PRIMARY]["real_minus_perm"] for _, r in rows]
        cis = [r[PRIMARY]["real_minus_perm_ci95_items"] for _, r in rows]
        txt = "; ".join(f"{k.split('|')[0]}: {d:+.3f} [{c[0]:+.3f}, {c[1]:+.3f}]" for (k, _), d, c in zip(rows, diffs, cis))
        n_pos = sum(d > 0 for d in diffs)
        n_sig = sum(c[0] > 0 for c in cis)
        n_neg_sig = sum(c[1] < 0 for c in cis)
        if n_sig == len(diffs):
            st = "подтверждается"
        elif n_pos == len(diffs):
            st = "направление совпадает, ИИ включают 0"
        elif n_neg_sig == len(diffs):
            st = "не подтверждается (обратный сдвиг)"
        elif n_pos == 0:
            st = "не подтверждается (направление обратное, ИИ включают 0)"
        else:
            st = "смешанно"
        out.append({"id": "P3", "text": "T5-real сдвигает ядро к людям сильнее T5-perm",
                    "status": f"{st} (описательно; real − perm > 0 в {n_pos}/{len(diffs)}, ИИ > 0 в {n_sig}/{len(diffs)})",
                    "evidence": f"Δreal − Δperm по {PRIMARY}, последний слой: {txt}"})
    else:
        out.append({"id": "P3", "text": "T5-real сдвигает ядро к людям сильнее T5-perm",
                    "status": "ожидает скрытых состояний (GPU)", "evidence": ""})
    # P4 weak link with accuracy
    d = hs.get("E11d") or result["local"]["E11d"]
    s = d.get(f"spearman_align_{PRIMARY}_vs_delta_P4")
    if d["n_points"] >= 6 and d["n_distinct_kernels"] >= 4 and s["rho"] is not None:
        out.append({"id": "P4", "text": "Сходство ядра слабо связано с точностью",
                    "status": "подтверждается (описательно)" if abs(s["rho"]) < 0.5 else "не подтверждается (описательно)",
                    "evidence": f"Спирмен({PRIMARY}, Δ к P4) = {s['rho']:.2f}, n = {s['n']}"})
    else:
        out.append({"id": "P4", "text": "Сходство ядра слабо связано с точностью",
                    "status": "не оценимо пока (мало точек)",
                    "evidence": f"{d['n_points']} точек, {d['n_distinct_kernels']} различных ядра"})
    return out


def load_json():
    return json.loads(OUT_JSON.read_text()) if OUT_JSON.exists() else {}


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return jsonable(o.tolist())
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def save_all(result):
    result = jsonable(result)
    OUT_JSON.write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n")
    figure(result)
    OUT_MD.write_text(render_md(result))


def fmt(x, nd=3):
    return "—" if x is None else f"{x:.{nd}f}"


def render_md(r):
    L = r["local"]
    ch = r["checks"]
    lines = [
        "---", "title: \"E11 — платоническое ядро пунктов (разведка по поправке v3.8)\"", "type: analysis",
        f"generated: {L['generated']}", "status: exploratory", "author: llm", "ipip5_seen: false", "---", "",
        "# E11 — платоническое ядро пунктов", "",
        "Поправка: `input/ideas/text-vs-cohort-plan-v3.8.md` (зарегистрирована до расчётов). Скрипт: "
        "`e11_platonic_kernel.py`; агрегаты: `e11-platonic-kernel.json`; рисунок: `figures/e11-alignment.png`. "
        "Всё описательно, вердиктов нет; IPIP‑5 не используется.", "",
        "## Связь с гипотезой платонического представления (PRH)", "",
        "Huh, Cheung, Wang, Isola (2024) утверждают, что представления разных моделей сходятся к общей статистической "
        "модели реальности, и измеряют сходство ядер через mutual‑kNN. Здесь «реальность» — ядро совместных ответов "
        "людей на 50 пунктов IPIP‑50 (K_ref, 1 600 тестовых IPIP‑1), модель — косинусное ядро текстов пунктов. "
        "Метрика mutual‑kNN повторяет `platonic-rep/metrics.py` (k ближайших соседей по каждому ядру без самого объекта, "
        "среднее |пересечение|/k). Нуль — 1 000 перестановок меток пунктов (зерно 1111), ИИ — бутстрэп людей K_ref "
        "(1 000, зерно 4242). Ожидаемое значение mutual‑kNN при случайных метках = k/49 "
        f"(k = 5: {5/49:.3f}; наблюдаемое среднее нуля {ch['A4_null_calibration_nli']['mknn5']['observed_null_mean']:.3f}).", "",
        "Семейства: **знаковое** — сравнение с K_ref как есть; **|r|** — с |K_ref| (для ядер‑оценок корреляций — людей и "
        "R5 — берётся модуль; косинусные ядра без изменений). Косинусное ядро текстов не знает ключа пункта "
        "(«Я душа компании» и «Я мало говорю» близки по смыслу и противоположны по ответам), поэтому знаковое семейство "
        "для текстов заведомо труднее; |r| — их честное сравнение.", "",
        "## Проверки допущений", "",
        "| Проверка | Результат |", "|---|---|",
        f"| Тексты пунктов IPIP‑1 = IPIP‑4 = `work/t5/inputs.npz` | {ch['A1_statements_identical_ipip1_ipip4']} / "
        f"{ch.get('A1_statements_identical_t5_inputs', 'нет файла')} |",
        f"| sha256 эмбеддингов = записи r7 | nli: {ch['A1_sha256_nli-roberta-large']}, qwen: {ch['A1_sha256_qwen3-embedding-0.6b']} |",
        "| Порядок строк эмбеддингов (доменная блочная структура против перестановок) | " + ", ".join(
            f"{n}: z = {ch[f'A1_domain_order_{n}']['z']:.1f}, p = {ch[f'A1_domain_order_{n}']['p']:.3g}" for n in EMB) + " |",
        f"| Неопределённые корреляции в K_people / K_ref | {ch['K_undefined_correlations']['K_people']} / {ch['K_undefined_correlations']['K_ref']} |",
        f"| Мин. собственное число K_ref / |K_ref| (CKA на не‑PSD ядре — описательно) | {ch['K_ref_min_eigenvalue']:.3f} / {ch['K_ref_abs_min_eigenvalue']:.3f} |",
        "| E11b: неопределённых r на подвыборку (N = 5, 10) | " +
        f"{ch['A5_undefined_correlations_per_subsample']['5']:.2f}, {ch['A5_undefined_correlations_per_subsample']['10']:.2f} (заменены на 0) |",
        "",
        "## E11a/E11b — сходство с K_ref и N‑эквивалент (эмбеддинги; зарегистрированный вариант — сырой косинус)", "",
        "| Ядро | Семейство | mutual‑kNN k=5 [95% ИИ людей] | нуль q95 | RSA [ИИ] | нуль q95 | CKA [ИИ] | нуль q95 | N_eq (kNN5 / RSA / CKA) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    models = all_models(r)
    neq = all_neq(r)
    neq_i = all_neq(r, interp=True)

    def ne_cell(name, fam_name, m):
        v = neq.get(name, {}).get(fam_name, {}).get(m, "—")
        vi = neq_i.get(name, {}).get(fam_name, {}).get(m)
        return f"{v}" + ("" if vi is None else f" (≈{vi:.0f})")

    def row(name, fam_name, s, ne):
        cells = []
        for m in ("mknn5", "rsa", "cka"):
            v = s[m]
            ci = v.get("ci95_people") or v.get("ci95_people_both")
            cells.append(f"{v['value']:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]" if ci else f"{v['value']:.3f}")
            cells.append(fmt(v.get("null_q95")))
        key = "K_people_2000" if name.startswith("**K_people") else name
        return (f"| {name} | {fam_name} | " + " | ".join(cells) + " | " +
                " / ".join(ne_cell(key, fam_name, m) for m in ("mknn5", "rsa", "cka")) + " |")

    ceiling = L["ceiling_K_people_vs_K_ref"]
    for f in ("signed", "abs"):
        lines.append(row("**K_people (2 000) — потолок**", f, ceiling[f], neq["K_people_2000"][f]))
    for name in L["models"]:                      # embeddings only; GPU kernels have their own table below
        for f in ("signed", "abs"):
            lines.append(row(name, f, models[name][f], neq[name][f]))
    lines += ["", "ИИ потолка — бутстрэп обеих когорт. Бутстрэп‑интервалы сходства смещены вниз (повторы людей добавляют "
              "шум и ослабляют сходство), поэтому точечная оценка потолка может лежать у верхней границы или выше ИИ — это "
              "артефакт перцентильного интервала, а не ошибка. N_eq — наименьшее N сетки, где медиана K_N ≥ сходства "
              "модели; в скобках — описательная лог‑линейная интерполяция между точками сетки. `|centered` — описательный вариант (центрирование признаков "
              "по 50 пунктам до косинуса; снимает анизотропию).", "",
              "### Кривая N‑эквивалента (медиана сходства K_N с K_ref по 200 подвыборкам, знаковое семейство)", "",
              "| N | " + " | ".join(METRICS) + " |", "|---|" + "---|" * len(METRICS)]
    cur = L["E11b"]["curve"]["signed"]
    for n in N_GRID:
        lines.append(f"| {n} | " + " | ".join(f"{cur[m][str(n)]['median']:.3f} [{cur[m][str(n)]['q025']:.3f}, "
                                               f"{cur[m][str(n)]['q975']:.3f}]" for m in METRICS) + " |")
    cur_a = L["E11b"]["curve"]["abs"]
    lines += ["", "То же, семейство |r|:", "", "| N | " + " | ".join(METRICS) + " |", "|---|" + "---|" * len(METRICS)]
    for n in N_GRID:
        lines.append(f"| {n} | " + " | ".join(f"{cur_a[m][str(n)]['median']:.3f}" for m in METRICS) + " |")
    inter = L["inter_model"]
    k = "nli-roberta-large__vs__qwen3-embedding-0.6b"
    lines += ["", "### Межмодельное сходство (ядро PRH)", "",
              f"nli‑roberta‑large ↔ Qwen3‑Embedding‑0.6B: mutual‑kNN k=5 = {inter[k]['mknn5']:.3f} (нуль q95 "
              f"{inter['null_q95']['mknn5']:.3f}), RSA = {inter[k]['rsa']:.3f} (нуль q95 {inter['null_q95']['rsa']:.3f}), "
              f"CKA = {inter[k]['cka']:.3f} (нуль q95 {inter['null_q95']['cka']:.3f}).", ""]
    d = r.get("hidden_states", {}).get("E11d") or L["E11d"]
    lines += ["## E11d — сходство ядра и поведение (цель CSN)", "",
              "| X | ядро | kNN5 | RSA | CKA | C̃ | Δ к P4 |", "|---|---|---|---|---|---|---|"]
    for p in d["points"]:
        lines.append(f"| {p['X']} | {p['kernel']} | {p['align_mknn5']:.3f} | {p['align_rsa']:.3f} | {p['align_cka']:.3f} | "
                     f"{p['C_tilde']:+.4f} | {p['delta_P4']:+.3f} |")
    s1, s2 = d[f"spearman_align_{PRIMARY}_vs_C_tilde"], d[f"spearman_align_{PRIMARY}_vs_delta_P4"]
    lines += ["", f"Спирмен(kNN5, C̃) = {fmt(s1['rho'], 2)}, Спирмен(kNN5, Δ к P4) = {fmt(s2['rho'], 2)}; "
              f"n = {d['n_points']}, различных ядер {d['n_distinct_kernels']}. {d['note']}", ""]
    hs = r.get("hidden_states")
    if hs:
        lines += ["## Скрытые состояния LLM (GPU)", "",
                  "| Модель | слой | kNN5 знак. [ИИ] | нуль q95 | RSA знак. | CKA знак. | kNN5 |r| | N_eq kNN5 / RSA / CKA |",
                  "|---|---|---|---|---|---|---|---|"]
        for name, s in hs["models"].items():
            if name.count("|") != 1 and not name.startswith("R5:"):
                continue
            sg, ab = s["signed"], s["abs"]
            ci = sg["mknn5"].get("ci95_people") or [np.nan, np.nan]
            ne = {m: ne_cell(name, "signed", m) for m in ("mknn5", "rsa", "cka")}
            lines.append(f"| {name.split('|')[0]} | {name.split('|')[1] if '|' in name else '—'} | {sg['mknn5']['value']:.3f} "
                         f"[{ci[0]:.3f}, {ci[1]:.3f}] | {fmt(sg['mknn5'].get('null_q95'))} | {sg['rsa']['value']:.3f} | "
                         f"{sg['cka']['value']:.3f} | {ab['mknn5']['value']:.3f} | {ne['mknn5']} / {ne['rsa']} / {ne['cka']} |")
        if hs["E11c"]:
            lines += ["", "### E11c — сдвиг к ядру людей от обучения (последний слой, знаковое, бутстрэп пунктов 1 000)", "",
                      "| Пара | метрика | base | Δreal [ИИ] | Δperm [ИИ] | real − perm [ИИ] |", "|---|---|---|---|---|---|"]
            for key, rowc in hs["E11c"].items():
                if not key.endswith("|last|signed"):
                    continue
                for m in ("mknn5", "rsa", "cka"):
                    e = rowc[m]
                    dp = (f"{e['delta_perm']:+.3f} [{e['delta_perm_ci95_items'][0]:+.3f}, {e['delta_perm_ci95_items'][1]:+.3f}]"
                          if "delta_perm" in e else "—")
                    rp = (f"{e['real_minus_perm']:+.3f} [{e['real_minus_perm_ci95_items'][0]:+.3f}, "
                          f"{e['real_minus_perm_ci95_items'][1]:+.3f}]" if "real_minus_perm" in e else "—")
                    lines.append(f"| {key.split('|')[0]} | {m} | {e['base']:.3f} | {e['delta_real']:+.3f} "
                                 f"[{e['delta_real_ci95_items'][0]:+.3f}, {e['delta_real_ci95_items'][1]:+.3f}] | {dp} | {rp} |")
    kres = (r.get("hidden_states") or {}).get("K_key")
    if kres:
        ch_k = kres["checks"]
        lines += ["", "## База «ключ шкалы» K_key (v3.19 §5; описательно)", "",
                  kres["definition"] + ". " + kres["reading"] + f". ИИ — {kres['bootstrap']}. {kres['ties_note']}.", "",
                  f"Проверки: симметрично {ch_k['symmetric']}, диагональ 1 {ch_k['diagonal_ones']}, значения ∈ {{−1, 0, 1}} "
                  f"{ch_k['values_in_-1_0_1']}; совпадение знака K_key со знаком r людей внутри доменов: K_people "
                  f"{ch_k['sign_agreement_with_K_people_within_domain']:.3f}, K_ref {ch_k['sign_agreement_with_K_ref_within_domain']:.3f}"
                  + (f"; поток бутстрэпа = бутстрэп E11 (макс. |Δ| {ch_k['bootstrap_stream_equals_E11_people_bootstrap']['max_abs_diff_mknn5_rsa_cka']:.1e})"
                     if "bootstrap_stream_equals_E11_people_bootstrap" in ch_k else "") + ".", "",
                  "| Семейство | kNN3 | kNN5 | kNN10 | kNN20 | RSA | CKA | N_eq kNN5 / RSA / CKA |", "|---|---|---|---|---|---|---|---|"]
        for f in ("signed", "abs"):
            kv = kres["K_key_vs_K_ref"][f]

            def kc(m):
                return f"{kv[m]['value']:.3f} [{kv[m]['ci95_people'][0]:.3f}, {kv[m]['ci95_people'][1]:.3f}]"

            def ne_k(m):
                vi = kv[m].get("N_eq_interp_loglinear")
                return f"{kv[m]['N_eq']}" + ("" if vi is None else f" (≈{vi:.0f})")
            lines.append(f"| {f} | " + " | ".join(kc(m) for m in ("mknn3", "mknn5", "mknn10", "mknn20", "rsa", "cka")) +
                         f" | {ne_k('mknn5')} / {ne_k('rsa')} / {ne_k('cka')} |")
        lines += ["", "Прирост ядер сверх ключа (знаковое семейство; разность модель − K_key [95 % ИИ бутстрэпа людей K_ref]; "
                  "частичная RSA при фиксированном K_key):", "",
                  "| Ядро | kNN5: модель − ключ | RSA: модель − ключ | CKA: модель − ключ | частичная RSA | RSA(модель, ключ) | сверх ключа |",
                  "|---|---|---|---|---|---|---|"]
        for n, g in kres["gain_over_key"].items():
            if "|mid" in n:
                continue
            sg = g["signed"]

            def dc(m):
                return f"{sg[m]['diff']:+.3f} [{sg[m]['diff_ci95_people'][0]:+.3f}, {sg[m]['diff_ci95_people'][1]:+.3f}]"
            pr = sg["partial_rsa_given_key"]
            lines.append(f"| {n} | {dc('mknn5')} | {dc('rsa')} | {dc('cka')} | {pr['value']:+.3f} [{pr['ci95_people'][0]:+.3f}, "
                         f"{pr['ci95_people'][1]:+.3f}] | {sg['rsa_with_K_key']:.3f} | {'да' if sg['beyond_key'] else 'нет'} |")
        lines += ["", "Средний слой, семейство |r| и kNN3/10/20 — в JSON (`hidden_states.K_key.gain_over_key`).", ""]
    lines += ["", "## Прогнозы автора из v3.8", "", "| # | Прогноз | Статус | Основание |", "|---|---|---|---|"]
    for p in r["prognoses"]:
        lines.append(f"| {p['id']} | {p['text']} | {p['status']} | {p['evidence']} |")
    lines += ["", "## Отклонения и решения, не зафиксированные в v3.8", "",
              "- Зерно нуля перестановок (1111) и бутстрэпа пунктов E11c (5151) в v3.8 не указаны — выбраны здесь.",
              "- E11b: неопределённые корреляции малых подвыборок (пункт без разброса) заменены на 0; подвыборки без возвращения.",
              "- Семейство |r| сравнивает косинусные ядра с |K_ref| без модуля (косинус уже «без знака»); модуль берётся "
              "только у ядер‑оценок корреляции (люди, R5).",
              "- Вариант `|centered` (центрирование признаков) и `last_tok` — описательные, не зарегистрированы.",
              "- E11d: T0 и H9‑a используют одно ядро (Qwen3‑Embedding), поэтому до GPU‑ядер ранговая связь не информативна.",
              "- Скрытые состояния: среднее по токенам без спецтокенов (BOS), без шаблона чата; слой «середина» = L//2 "
              "индекса hidden_states (0 — эмбеддинги).", ""]
    return "\n".join(lines)


def figure(r):
    """Row 1: N-equivalent curves with embedding / R5 / best-base lines. Row 2 (after analyze): kernel vs model size."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    L = r["local"]
    models = all_models(r)
    hs = r.get("hidden_states")
    ink, ink2 = "#191919", "#666666"
    ns = np.array(N_GRID, dtype=float)
    line_models = [n for n in EMB if n in models] + [n for n in models if n.startswith("R5:")]
    bases = [n for n in models if n.startswith("base-") and n.endswith("|last")]
    if bases:
        line_models.append(max(bases, key=lambda n: models[n]["signed"][PRIMARY]["value"]))
    line_models = line_models[:5]
    nrows = 2 if hs and hs.get("E11a", {}).get("bases") else 1
    fig, axes = plt.subplots(nrows, 3, figsize=(13, 4.2 * nrows), constrained_layout=True, squeeze=False)
    mets = (("mknn5", "mutual‑kNN, k = 5"), ("rsa", "RSA (Спирмен)"), ("cka", "линейный CKA"))

    def style(ax):
        ax.grid(axis="y", color="#e6e6e6", lw=0.8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(colors=ink2)

    for ax, (m, title) in zip(axes[0], mets):
        cur = L["E11b"]["curve"]["signed"][m]
        ax.fill_between(ns, [cur[str(n)]["q025"] for n in N_GRID], [cur[str(n)]["q975"] for n in N_GRID],
                        color="#cce3fd", lw=0)
        ax.plot(ns, [cur[str(n)]["median"] for n in N_GRID], color=PALETTE[0], lw=2, marker="o", ms=4,
                label="K_N: N людей IPIP‑4 (медиана, 95%)")
        nulls = [models[n]["signed"][m].get("null_q95") for n in line_models]
        nulls = [v for v in nulls if v is not None]
        if nulls:
            ax.axhline(max(nulls), color=ink2, lw=1, ls=":", label="нуль перестановок, q95 (макс.)")
        for i, n in enumerate(line_models):
            ax.axhline(models[n]["signed"][m]["value"], color=PALETTE[1 + i], lw=2,
                       label=n.replace("|last", " (посл. слой, лучшая база)"))
        ax.set_xscale("log")
        ax.set_xticks(ns)
        ax.set_xticklabels([str(n) for n in N_GRID], fontsize=8)
        ax.minorticks_off()
        ax.set_xlabel("N людей в ядре K_N", color=ink)
        ax.set_title(title, color=ink, fontsize=11)
        style(ax)
    axes[0][0].set_ylabel("сходство с K_ref (IPIP‑1, 1 600 чел.)", color=ink)
    handles, labels = axes[0][0].get_legend_handles_labels()
    if nrows == 2:
        e11a = hs["E11a"]["bases"]
        # row-1 lines use slots 1..5 (<= 2 embeddings + 2 R5 + best base); row 2 uses ink, slot 6, slot 7
        roles = (("база", "base-", "#191919", "o"), ("+T5‑real", "-real", PALETTE[6], "^"),
                 ("+T5‑perm", "-perm", PALETTE[7], "v"))
        size_of = {n: rec["n_params_B"] for n, rec in e11a.items()}
        base_of_t5 = {f"t5-{k}-{v}": f"base-{b}" for k, b in T5_SIZES.items() for v in ("real", "perm")}
        for ax, (m, title) in zip(axes[1], mets):
            for label, key, slot, marker in roles:
                xs, ys = [], []
                for n in models:
                    if not n.endswith("|last"):
                        continue
                    nm = n[:-5]
                    if key == "base-" and nm.startswith("base-") and nm in size_of:
                        xs.append(size_of[nm]); ys.append(models[n]["signed"][m]["value"])
                    elif key != "base-" and nm.endswith(key) and base_of_t5.get(nm) in size_of:
                        xs.append(size_of[base_of_t5[nm]]); ys.append(models[n]["signed"][m]["value"])
                if xs:
                    ax.scatter(xs, ys, s=64, marker=marker, color=slot, edgecolor="white", linewidth=1.5,
                               zorder=3, label=f"скрытые состояния, {label} (посл. слой)")
            for n_ref, ls in ((20, "--"), (50, "-.")):
                ax.axhline(L["E11b"]["curve"]["signed"][m][str(n_ref)]["median"], color=ink2, lw=1, ls=ls,
                           label=f"K_N, N = {n_ref} (медиана)")
            ax.set_xscale("log")
            ax.set_xlabel("параметров, млрд", color=ink)
            ax.set_title(f"E11a: {title} по размеру", color=ink, fontsize=11)
            style(ax)
        axes[1][0].set_ylabel("сходство с K_ref", color=ink)
        h2, l2 = axes[1][0].get_legend_handles_labels()
        axes[1][2].legend(h2, l2, frameon=False, fontsize=8, loc="best")
    fig.legend(handles, labels, loc="lower center", ncol=min(4, len(labels)), frameon=False, fontsize=8,
               bbox_to_anchor=(0.5, -0.13 / nrows))
    fig.suptitle("E11: ядро текстов пунктов против ядра людей (знаковое семейство)", color=ink, fontsize=12)
    FIG.parent.mkdir(exist_ok=True)
    fig.savefig(FIG, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ---- R5 pair judgements (run by the main agent through the shared limiter) ----------------------

def r5_pairs(args):
    from adapter_identity_ipip import load_ipip
    _, _, statements, *_ = load_ipip(ZIP, offset=OFF_REF)
    texts = [norm_text(s) for s in statements]
    jobs = [(f"e11pair|{i}|{j}", R5_PROMPT.format(a=texts[i], b=texts[j]), 0) for i, j in pairs_list()]
    cache = E11 / f"r5-pairs-{args.model}.jsonl"
    E11.mkdir(parents=True, exist_ok=True)
    done = set()
    if cache.exists():
        done = {json.loads(line)["key"] for line in cache.read_text().splitlines() if line.strip()}
    if args.shards > 1:
        from r5_scheduler import shard_of
        jobs = [j for j in jobs if shard_of(j[0], args.shards) == args.shard]
    todo = [j for j in jobs if j[0] not in done]
    print(json.dumps({"model": args.model, "pairs": len(jobs), "cached": len(jobs) - len(todo), "todo": len(todo),
                      "cache": str(cache), "reasoning": "none", "temperature": 0.0}), flush=True)
    if args.dry_run:
        print(jobs[0][1])
        return
    from concurrent.futures import ThreadPoolExecutor
    from r5_scheduler import Bucket, PacedCaller
    caller = PacedCaller(Bucket(args.rpm), (0, 1, 2), model=args.model, cache=cache, reasoning="none",
                         max_tokens=args.max_tokens, temperature=0.0, parser=parse_r)
    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(lambda j: caller.call(*j), todo))
    n_ok = sum(1 for line in cache.read_text().splitlines() if json.loads(line).get("probs") is not None)
    print(json.dumps({"done": args.model, "valid": n_ok, "t": time.strftime("%H:%M:%S")}), flush=True)


# ---- GPU script -------------------------------------------------------------------------------

GPU_TEMPLATE = r'''"""E11 (plan v3.8, item (b)/(c)): hidden states of the 50 IPIP-50 item texts for bases and base+adapter (merged).

GENERATED by `e11_platonic_kernel.py gpu-script` -- edit the generator, not this file.
Self-contained: needs torch, transformers, peft, numpy. Runs on the vast box AFTER the vLLM queues
(it loads models with transformers, one at a time, and frees GPU memory after each).

Texts: field `statements` of /workspace/t5/inputs.npz (only that field is read; no answers are touched),
whitespace-normalised exactly like the prompts (" ".join(s.split())); their order is the load_ipip order
(EXT1..10, AGR1..10, CSN1..10, EST1..10, OPN1..10) -- asserted through STATEMENTS_SHA256 computed locally.

Per text: one forward pass (no padding, no chat template, add_special_tokens=True), output_hidden_states=True.
  mean     -- mean over the text's tokens, special tokens (BOS etc.) excluded, for every hidden_states entry
              (index 0 = embeddings, index L = last layer as returned by the model)
  last_tok -- hidden state of the final token, every entry (descriptive)
Saved as float16 arrays (n_kept_layers, 50, d) in <out>/hs-<name>.npz with a JSON `meta`. If both arrays
together would exceed --max-mb, a subset of layers is kept (always incl. 0, mid = L//2 and L); `layers`
lists the hidden_states indices that were kept.

Adapters: PeftModel.from_pretrained(base) -> merge_and_unload(); the base is reloaded fresh for every adapter.
Guard: at least one lora_B tensor must be non-zero after loading (otherwise the adapter keys did not match
and the "merged" model would silently equal the base) -> the spec fails, nothing is written.

Usage on the box:
  cd /workspace/t5 && python3 e11_hidden_states_gpu.py                     # all specs, skips finished
  python3 e11_hidden_states_gpu.py --only t5-2b-real base-Qwen3.5-2B       # subset
  python3 e11_hidden_states_gpu.py --wait-for out/QUEUE_c_DONE             # wait for the vLLM queue first
Local smoke test (CPU):
  python e11_hidden_states_gpu.py --root R --device cpu --dtype float32 --spec smoke:/abs/model:/abs/adapter
"""

import argparse
import gc
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np

STATEMENTS_SHA256 = "@@STATEMENTS_SHA256@@"
POOLING = "mean over non-special tokens; last_tok = final token; no padding; add_special_tokens=True"

# (name, base directory under models/, adapter directory under adapters/ or None); small models first.
SPECS = [
    ("base-Qwen3.5-2B", "Qwen3.5-2B", None),
    ("t5-2b-real", "Qwen3.5-2B", "t5-2b-real"),
    ("t5-2b-perm", "Qwen3.5-2B", "t5-2b-perm"),
    ("base-Qwen3.5-4B", "Qwen3.5-4B", None),
    ("t5-4b-real", "Qwen3.5-4B", "t5-4b-real"),
    ("t5-4b-perm", "Qwen3.5-4B", "t5-4b-perm"),
    ("t5-4b-rep", "Qwen3.5-4B", "t5-4b-rep"),
    ("base-Qwen3-4B-Base", "Qwen3-4B-Base", None),
    ("r3-4b-base", "Qwen3-4B-Base", "r3-4b-base"),
    ("base-gemma-3-4b-pt", "gemma-3-4b-pt", None),
    ("t5-g4b", "gemma-3-4b-pt", "t5-g4b"),
    ("base-Qwen3.5-9B", "Qwen3.5-9B", None),
    ("t5-9b-real", "Qwen3.5-9B", "t5-9b-real"),
    ("t5-9b-perm", "Qwen3.5-9B", "t5-9b-perm"),
    ("t5-9b-rep", "Qwen3.5-9B", "t5-9b-rep"),
    ("t5-hp-9b", "Qwen3.5-9B", "t5-hp-9b"),
    ("base-Qwen3.6-27B", "Qwen3.6-27B", None),
    ("t5-27b-real", "Qwen3.6-27B", "t5-27b-real"),
    ("t5-27b-perm", "Qwen3.6-27B", "t5-27b-perm"),
]


def log(msg, path=None):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    if path is not None:
        with open(path, "a") as stream:
            stream.write(line + "\n")


def load_texts(inputs):
    with np.load(inputs, allow_pickle=True) as z:      # only the `statements` field is read
        statements = [str(s) for s in z["statements"]]
    texts = [" ".join(s.split()) for s in statements]
    digest = hashlib.sha256("\n".join(texts).encode()).hexdigest()
    if len(texts) != 50 or digest != STATEMENTS_SHA256:
        raise SystemExit(f"statements mismatch: n={len(texts)} sha256={digest} expected={STATEMENTS_SHA256}")
    return texts, digest


LOADERS = ("AutoModelForCausalLM", "AutoModelForImageTextToText")   # same order as adapter_identity_t5_gpu.merge


def load_model(base, dtype, device, loader):
    import torch
    import transformers
    torch_dtype = {"bf16": torch.bfloat16, "float32": torch.float32, "fp16": torch.float16}[dtype]
    return getattr(transformers, loader).from_pretrained(base, dtype=torch_dtype, device_map=device).eval()


def attach_adapter(model, adapter):
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, adapter)
    lora_b = [p for n, p in model.named_parameters() if "lora_B" in n]
    nonzero = sum(int(p.detach().abs().sum().item() > 0) for p in lora_b)
    absum = float(sum(p.detach().float().abs().sum().item() for p in lora_b))
    if not lora_b or nonzero == 0:
        raise RuntimeError(f"adapter {adapter}: {len(lora_b)} lora_B tensors, none non-zero (keys did not match?)")
    model = model.merge_and_unload()
    return model.eval(), {"lora_B_tensors": len(lora_b), "lora_B_nonzero": nonzero, "lora_B_abs_sum": absum}


def extract(model, tok, texts, device):
    import torch
    means, lasts, n_tokens, n_content = [], [], [], []
    with torch.no_grad():
        for text in texts:
            enc = tok(text, return_tensors="pt", add_special_tokens=True)
            ids = enc["input_ids"].to(device)
            special = tok.get_special_tokens_mask(ids[0].tolist(), already_has_special_tokens=True)
            keep = torch.tensor([s == 0 for s in special], device=device)
            if not bool(keep.any()):
                keep = torch.ones_like(keep)
            out = model(input_ids=ids, attention_mask=torch.ones_like(ids), output_hidden_states=True,
                        use_cache=False)
            hs = out.hidden_states
            means.append(torch.stack([h[0][keep].float().mean(0) for h in hs]).cpu().numpy())
            lasts.append(torch.stack([h[0, -1].float() for h in hs]).cpu().numpy())
            n_tokens.append(int(ids.shape[1]))
            n_content.append(int(keep.sum().item()))
    mean = np.stack(means, axis=1)      # (L+1, 50, d)
    last = np.stack(lasts, axis=1)
    return mean, last, n_tokens, n_content


def keep_layers(n_entries, d, max_mb):
    per_layer = 2 * 50 * d * 2           # two float16 arrays
    L = n_entries - 1
    if n_entries * per_layer <= max_mb * 1e6:
        return np.arange(n_entries)
    m = max(3, int(max_mb * 1e6 // per_layer))          # number of entries that fit
    idx = set(np.linspace(0, L, max(m - 3, 2)).round().astype(int).tolist()) | {0, L // 2, L}
    return np.array(sorted(idx))


def run_spec(name, base, adapter, args, texts, digest, logpath):
    import torch
    import transformers
    from transformers import AutoTokenizer
    out = args.out / f"hs-{name}.npz"
    if out.exists() and not args.force:
        log(f"skip {name} (exists)", logpath)
        return "skip"
    if not Path(base).exists() or (adapter is not None and not Path(adapter).exists()):
        log(f"MISSING {name}: base={base} exists={Path(base).exists()} adapter={adapter}", logpath)
        return "missing"
    t0 = time.time()
    model, meta_adapter, errors = None, None, []
    for loader in LOADERS:          # if the adapter keys match only the multimodal wrapper, the guard moves on
        try:
            model = load_model(base, args.dtype, args.device, loader)
            if adapter is not None:
                model, meta_adapter = attach_adapter(model, adapter)
            break
        except (ValueError, KeyError, RuntimeError) as exc:
            errors.append(f"{loader}: {type(exc).__name__}: {exc}"[:300])
            log(f"{name}: {loader} failed ({type(exc).__name__}); trying next loader", logpath)
            model = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    if model is None:
        raise RuntimeError(" | ".join(errors))
    tok = AutoTokenizer.from_pretrained(base)          # base tokenizer for base and merged alike
    n_params = int(sum(p.numel() for p in model.parameters()))
    mean, last, n_tokens, n_content = extract(model, tok, texts, args.device)
    if not (np.isfinite(mean).all() and np.isfinite(last).all()):
        raise RuntimeError(f"{name}: non-finite hidden states")
    layers = keep_layers(mean.shape[0], mean.shape[2], args.max_mb)
    meta = {"name": name, "base": str(base), "adapter": None if adapter is None else str(adapter),
            "model_class": type(model).__name__, "loader": loader, "loader_errors": errors, "n_params": n_params, "n_hidden_entries": int(mean.shape[0]),
            "n_layers": int(mean.shape[0] - 1), "mid_index": int((mean.shape[0] - 1) // 2),
            "hidden_size": int(mean.shape[2]), "layers_kept": layers.tolist(), "dtype": args.dtype,
            "device": args.device, "pooling": POOLING, "statements_sha256": digest, "n_tokens": n_tokens,
            "n_content_tokens": n_content, "adapter_check": meta_adapter,
            "versions": {"torch": torch.__version__, "transformers": transformers.__version__,
                         "peft": __import__("peft").__version__ if adapter is not None else None},
            "seconds": round(time.time() - t0, 1), "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    tmp = out.with_name(out.name + ".tmp.npz")
    np.savez(tmp, mean=mean[layers].astype(np.float16), last_tok=last[layers].astype(np.float16),
             layers=layers, meta=np.array(json.dumps(meta)))
    os.replace(tmp, out)
    log(f"done {name}: L={meta['n_layers']} d={meta['hidden_size']} params={n_params/1e9:.2f}B "
        f"{out.stat().st_size/1e6:.1f}MB {meta['seconds']}s", logpath)
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return "done"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=Path("/workspace/t5"))
    ap.add_argument("--inputs", type=Path, default=None, help="default ROOT/inputs.npz")
    ap.add_argument("--out", type=Path, default=None, help="default ROOT/e11")
    ap.add_argument("--only", nargs="*", default=None, help="spec names to run")
    ap.add_argument("--spec", nargs="*", default=None, help="extra specs name:/abs/base[:/abs/adapter] (replace SPECS)")
    ap.add_argument("--device", default="cuda"); ap.add_argument("--dtype", default="bf16", choices=("bf16", "float32", "fp16"))
    ap.add_argument("--max-mb", type=float, default=200.0); ap.add_argument("--force", action="store_true")
    ap.add_argument("--wait-for", nargs="*", default=[], help="files (relative to ROOT) that must exist first")
    args = ap.parse_args()
    args.inputs = args.inputs or args.root / "inputs.npz"
    args.out = args.out or args.root / "e11"
    args.out.mkdir(parents=True, exist_ok=True)
    logpath = args.out / "e11-hs.log"
    for f in args.wait_for:
        p = Path(f) if Path(f).is_absolute() else args.root / f
        while not p.exists():
            time.sleep(30)
    texts, digest = load_texts(args.inputs)
    if args.spec:
        specs = []
        for s in args.spec:
            parts = s.split(":")
            specs.append((parts[0], parts[1], parts[2] if len(parts) > 2 else None))
    else:
        specs = [(n, str(args.root / "models" / b), None if a is None else str(args.root / "adapters" / a))
                 for n, b, a in SPECS]
    if args.only:
        specs = [s for s in specs if s[0] in set(args.only)]
    status = {}
    for name, base, adapter in specs:
        try:
            status[name] = run_spec(name, base, adapter, args, texts, digest, logpath)
        except Exception as exc:  # keep going with the next model
            status[name] = f"FAILED {type(exc).__name__}: {exc}"
            log(f"FAILED {name}: {exc!r}", logpath)
        gc.collect()                       # after the except block: the traceback no longer pins the model
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:
            pass
    (args.out / "E11_STATUS.json").write_text(json.dumps(status, indent=1))
    (args.out / "E11_DONE").write_text(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    log(f"all done: {status}", logpath)


if __name__ == "__main__":
    main()
'''


def gpu_script(args):
    from adapter_identity_ipip import load_ipip
    _, _, statements, *_ = load_ipip(ZIP, offset=OFF_REF)
    digest = statements_sha(statements)
    with np.load(WORK / "t5" / "inputs.npz", allow_pickle=True) as z:
        assert statements_sha(z["statements"]) == digest, "inputs.npz statements differ from load_ipip order"
    GPU_OUT.write_text(GPU_TEMPLATE.replace("@@STATEMENTS_SHA256@@", digest))
    print(f"wrote {GPU_OUT} sha256={sha256_file(GPU_OUT)} statements_sha256={digest}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("local")
    sub.add_parser("gpu-script")
    a = sub.add_parser("analyze")
    a.add_argument("--r5-metrics", default=None, help="JSON {model: {C_tilde, delta_P4}} for E11d (CSN)")
    r = sub.add_parser("r5-pairs")
    r.add_argument("--model", required=True)
    r.add_argument("--rpm", type=float, default=22.0); r.add_argument("--workers", type=int, default=8)
    r.add_argument("--shard", type=int, default=0); r.add_argument("--shards", type=int, default=1)
    r.add_argument("--max-tokens", type=int, default=200); r.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    {"local": local, "gpu-script": gpu_script, "analyze": analyze, "r5-pairs": r5_pairs}[args.cmd](args)


if __name__ == "__main__":
    main()
