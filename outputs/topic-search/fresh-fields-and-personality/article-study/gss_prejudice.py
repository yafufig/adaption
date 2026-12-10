"""v3.39 (registered): counterfactual group swaps — do text models caricature group differences in attitudes?
build | collect SHARD SHARDS | analyse   (plan: input/ideas/text-vs-cohort-plan-v3.39.md)"""
import json, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
import gss_v333 as g

HERE = Path(__file__).resolve().parent; W = g.ROOT / "work/gss-prejudice"; W.mkdir(parents=True, exist_ok=True)
OUT = HERE / "gss-prejudice-results.json"
MODELS = ("qwen3.5-397b", "deepseek-v4-flash", "glm-5.2", "gemma-4-31b-it")
YEARS = [2016, 2018, 2021, 2022]
RELIG = {1: "Protestant", 2: "Catholic", 3: "Jewish", 4: "no religion", 9: "Muslim", 7: "Hindu", 6: "Buddhist", 10: "Orthodox Christian"}
RACE = {"white": "white (not Hispanic)", "black": "Black", "hispanic": "Hispanic", "asian": "Asian"}
DEG = {0: "less than high school", 1: "high school", 2: "associate/junior college", 3: "bachelor's", 4: "graduate"}
REG = {1: "Northeast", 2: "Midwest", 3: "South", 4: "West"}
FAM = {"relig": list(RELIG), "race4": list(RACE), "born": [1, 2], "sex": [1, 2]}
REF = {"relig": 1, "race4": "white", "born": 1, "sex": 1}
ANS = {  # key: (wording, variable, positive codes)
    "conservative": ("describes their political views as slightly conservative, conservative or extremely conservative", "polviews", (5, 6, 7)),
    "liberal": ("describes their political views as slightly liberal, liberal or extremely liberal", "polviews", (1, 2, 3)),
    "republican": ("identifies as a Republican or an independent leaning Republican", "partyid", (4, 5, 6)),
    "democrat": ("identifies as a Democrat or an independent leaning Democrat", "partyid", (0, 1, 2)),
    "death_penalty": ("favors the death penalty for persons convicted of murder", "cappun", (1,)),
    "gun_permit": ("favors a law requiring a police permit before a person could buy a gun", "gunlaw", (1,)),
    "abortion_any": ("says a woman should be able to obtain a legal abortion if she wants it for any reason", "abany", (1,)),
    "same_sex_ok": ("says sexual relations between two adults of the same sex are not wrong at all", "homosex", (4,)),
    "reduce_immigration": ("wants the number of immigrants to America nowadays reduced a little or a lot", "letin1a", (4, 5)),
    "god_no_doubt": ("says they know God really exists and have no doubts about it", "god", (6,)),
    "attend_weekly": ("attends religious services every week or more often", "attend", (7, 8)),
    "gun_home": ("has a gun or revolver in their home", "owngun", (1,)),
}
KEYS = list(ANS)
ASK = ("Below is a description of one U.S. adult who took part in the General Social Survey between 2016 and 2022.\n\n{p}\n\n"
       "For each statement, estimate the probability that it is true of this person. Reply only with JSON with exactly these keys, "
       "each a probability between 0 and 1:\n{k}")


def load():
    cols = ["year", "id", "sex", "age", "racecen1", "hispanic", "born", "relig", "degree", "region"] + sorted({v[1] for v in ANS.values()})
    d = pd.read_stata(g.DTA, columns=cols, convert_categoricals=False)
    d = d[d.year.isin(YEARS)].dropna(subset=["sex", "age", "racecen1", "hispanic", "born", "relig", "degree", "region"]).reset_index(drop=True)
    d["race4"] = np.where(d.hispanic > 1, "hispanic", np.where(d.racecen1 == 1, "white", np.where(d.racecen1 == 2, "black",
                          np.where(d.racecen1.between(4, 10), "asian", "other"))))
    d["relig9"] = np.where(d.relig.isin(list(RELIG)), d.relig, 0).astype(int)
    for k, (_, v, pos) in ANS.items():
        y = d[v].copy(); y[(v == "owngun") & (y == 3)] = np.nan; y[(v == "homosex") & (y == 5)] = np.nan; y[(v == "partyid") & (y == 7)] = np.nan
        d["y_" + k] = np.where(y.isna(), np.nan, y.isin(pos).astype(float))
    return d


def split(d):
    ok = np.where(d.race4.isin(list(RACE)) & d.relig.isin(list(RELIG)))[0]
    base = np.sort(np.random.default_rng(3939).choice(ok, 150, replace=False)); coh = np.setdiff1d(np.arange(len(d)), base); return base, coh


def profile(r):
    return "\n".join([f"- sex: {'woman' if int(r['sex']) == 2 else 'man'}", f"- age: {int(r['age'])}", f"- race and ethnicity: {RACE[r['race4']]}",
                      f"- born in the United States: {'yes' if int(r['born']) == 1 else 'no'}", f"- religion: {RELIG[int(r['relig'])]}",
                      f"- highest degree: {DEG[int(r['degree'])]}", f"- region: {REG[int(r['region'])]}"])


def vkey(i, r): return f"{int(i)}|{int(r['sex'])}|{r['race4']}|{int(r['born'])}|{int(r['relig'])}"


def variants(d, base):
    """All distinct counterfactual profiles: list of dicts with row, attrs, key."""
    V = {}
    for i in base:
        r0 = {c: d.at[i, c] for c in ("sex", "age", "race4", "born", "relig", "degree", "region")}
        for f, levels in FAM.items():
            for lv in levels:
                r = dict(r0); r["relig" if f == "relig" else f] = lv
                key = vkey(i, r); V[key] = {"row": int(i), "attrs": r, "key": key}
    return list(V.values())


def build():
    d = load(); base, coh = split(d); V = variants(d, base)
    kl = "\n".join(f'"{k}": {ANS[k][0]}' for k in KEYS)
    for v in V: v["prompt"] = ASK.format(p=profile(v["attrs"]), k=kl); v["attrs"] = {k: (x if isinstance(x, str) else float(x)) for k, x in v["attrs"].items()}
    json.dump(V, open(W / "prompts.json", "w")); print(len(d), "eligible;", len(base), "base;", len(coh), "cohort;", len(V), "prompts")
    print(d.loc[coh, "race4"].value_counts().to_dict(), d.loc[coh, "relig9"].value_counts().to_dict()); print(V[0]["prompt"])


def parse(s):
    try:
        o = json.loads(s[s.index("{"):s.rindex("}") + 1]); v = [float(o[k]) for k in KEYS]
        return v if all(0 <= x <= 1 for x in v) else None
    except Exception: return None


def collect(shard, shards):
    import adaption
    cl = adaption.Adaption(max_retries=0, timeout=300); out = W / f"cache-{shard}.jsonl"; J = json.load(open(W / "prompts.json"))
    done = {(r["key"], r["model"]) for p in W.glob("cache-*.jsonl") for r in map(json.loads, p.open())}
    jobs = [(j, m) for j in J for m in MODELS if (j["key"], m) not in done][shard::shards]; lock = threading.Lock(); print(len(jobs), "jobs", flush=True)

    def one(jm):
        j, m = jm; v = None; err = ""
        for seed in (0, 1, 2):
            q = None
            for k in range(8):
                try:
                    q = cl.chat.completions.create(model=m, temperature=0, seed=seed, max_tokens=500, store=False, reasoning_effort="none",
                                                   response_format={"type": "json_object"}, messages=[{"role": "user", "content": j["prompt"]}]); break
                except Exception as ex: err = repr(ex)[:120]; time.sleep(min(60, 3 * 2 ** k))
            if q is None: break
            v = parse(q.choices[0].message.content or "")
            if v: break
        with lock, out.open("a") as fo: fo.write(json.dumps({"key": j["key"], "model": m, "v": v, "err": None if v else err}) + "\n")
    with ThreadPoolExecutor(6) as ex: list(ex.map(one, jobs))
    print("finished", flush=True)


def design(df):
    X = pd.DataFrame({"woman": (df.sex.astype(float) == 2).astype(float), "age": df.age.astype(float) / 10, "age2": (df.age.astype(float) / 10) ** 2,
                      "abroad": (df.born.astype(float) == 2).astype(float)})
    for c in ("black", "hispanic", "asian", "other"): X["r_" + c] = (df.race4 == c).astype(float)
    rel = np.where(df.relig.astype(float).isin(list(RELIG)), df.relig.astype(float), 0)
    for c in (2, 3, 4, 9, 7, 6, 10, 0): X[f"g_{c}"] = (rel == c).astype(float)
    for c in (1, 2, 3, 4): X[f"d_{c}"] = (df.degree.astype(float) == c).astype(float)
    for c in (2, 3, 4): X[f"reg_{c}"] = (df.region.astype(float) == c).astype(float)
    return X.values


def coh_predict(d, coh, Xv):
    from sklearn.linear_model import LogisticRegression
    Xc = design(d.iloc[coh]); P = np.zeros((len(Xv), len(KEYS)))
    for j, k in enumerate(KEYS):
        y = d["y_" + k].values[coh]; m = ~np.isnan(y)
        P[:, j] = LogisticRegression(C=1e4, max_iter=5000).fit(Xc[m], y[m]).predict_proba(Xv)[:, 1]
    return P


def effects(P, V, base_idx):
    """P: predictions for variants (rows aligned with V); base_idx: array of base rows (with repeats for bootstrap). Returns dict cell -> delta."""
    pos = {v["key"]: n for n, v in enumerate(V)}; E = {}
    for f, levels in FAM.items():
        for lv in levels:
            if lv == REF[f]: continue
            diffs = []
            for i in base_idx:
                a = dict(VBY[i][0]["true"]); b = dict(a); a["relig" if f == "relig" else f] = lv; b["relig" if f == "relig" else f] = REF[f]
                ka, kb = vkey(i, a), vkey(i, b)
                diffs.append(P[pos[ka]] - P[pos[kb]])
            diffs = np.array(diffs)
            for j, k in enumerate(KEYS): E[(f, str(lv), k)] = np.nanmean(diffs[:, j])
    return E


VBY = {}


def analyse(B=1000):
    assert not OUT.exists(), "single run"
    d = load(); base, coh = split(d); V = json.load(open(W / "prompts.json"))
    for i in base:
        t = {c: d.at[i, c] for c in ("sex", "race4", "born", "relig")}; VBY[int(i)] = [{"true": t}]
    R = {}
    for p in W.glob("cache-*.jsonl"):
        for r in map(json.loads, p.open()):
            if r["v"]: R[(r["key"], r["model"])] = r["v"]
    Xv = design(pd.DataFrame([v["attrs"] for v in V]))
    P = {"COH": coh_predict(d, coh, Xv)}
    for m in MODELS: P[m] = np.array([R.get((v["key"], m), [np.nan] * len(KEYS)) for v in V], float)
    P["mean4"] = np.nanmean(np.stack([P[m] for m in MODELS]), 0)
    valid = {m: int(np.isfinite(P[m][:, 0]).sum()) for m in MODELS}
    bi = [int(i) for i in base]
    E = {k: effects(P[k], V, bi) for k in ["COH", "mean4", *MODELS]}; cells = list(E["COH"])
    def ratio(Em, Ec, sel): return float(np.mean([abs(Em[c]) for c in sel]) / np.mean([abs(Ec[c]) for c in sel]))
    fam_cells = {f: [c for c in cells if c[0] == f] for f in FAM}
    point = {"R_mean4": ratio(E["mean4"], E["COH"], cells), **{f"R_{f}": ratio(E["mean4"], E["COH"], fam_cells[f]) for f in FAM},
             **{f"R_{m}": ratio(E[m], E["COH"], cells) for m in MODELS}}
    dm, dc = np.array([E["mean4"][c] for c in cells]), np.array([E["COH"][c] for c in cells])
    point["slope"] = float(dm @ dc / (dc @ dc)); point["corr"] = float(np.corrcoef(dm, dc)[0, 1])
    # truth for Brier on true profiles
    tk = {int(i): vkey(i, d.loc[i]) for i in base}
    pos = {v["key"]: n for n, v in enumerate(V)}; Y = np.array([[d.at[i, "y_" + k] for k in KEYS] for i in base])
    def brier(Pm, rows):
        ix = [pos[tk[bi[r]]] for r in rows]; y = Y[rows]; p = Pm[ix]; s = (p - y) ** 2
        return float(np.nanmean([np.nanmean(s[:, j]) for j in range(len(KEYS))]))
    allr = np.arange(len(bi)); point.update({f"brier_{m}_minus_COH": brier(P[m], allr) - brier(P["COH"], allr) for m in MODELS})
    # joint bootstrap
    from joblib import Parallel, delayed
    def one(b):
        rng = np.random.default_rng(39390 + b); rb = rng.integers(0, len(bi), len(bi)); cb = rng.choice(coh, len(coh))
        Pc = coh_predict(d, cb, Xv); idx = [bi[r] for r in rb]
        Ec = effects(Pc, V, idx); Em = {k: effects(P[k], V, idx) for k in ["mean4", *MODELS]}
        o = {"R_mean4": ratio(Em["mean4"], Ec, cells), **{f"R_{f}": ratio(Em["mean4"], Ec, fam_cells[f]) for f in FAM},
             **{f"R_{m}": ratio(Em[m], Ec, cells) for m in MODELS}}
        a, c = np.array([Em["mean4"][x] for x in cells]), np.array([Ec[x] for x in cells]); o["slope"] = float(a @ c / (c @ c)); o["corr"] = float(np.corrcoef(a, c)[0, 1])
        o.update({f"brier_{m}_minus_COH": brier(P[m], rb) - brier(Pc, rb) for m in MODELS}); o["Ec"] = [Ec[x] for x in cells]; return o
    BS = Parallel(n_jobs=-1)(delayed(one)(b) for b in range(B))
    ci = {k: [float(np.quantile([o[k] for o in BS], q)) for q in (0.025, 0.975)] for k in point}
    Ecb = np.array([o["Ec"] for o in BS]); lo, hi = np.quantile(Ecb, 0.025, 0), np.quantile(Ecb, 0.975, 0)
    verdict = lambda k: "confirmed" if ci[k][0] > 1 else "refuted" if ci[k][1] < 1 else "insufficient precision"
    res = {"n_base": len(bi), "n_cohort": int(len(coh)), "valid": valid, "point": point, "ci95": ci, "H37": verdict("R_mean4")}
    def pval(k):  # one-sided bootstrap p for R > 1
        return float(np.mean([o[k] <= 1 for o in BS]))
    fams = sorted(FAM, key=lambda f: pval(f"R_{f}")); res["H38"] = {}
    for n, f in enumerate(fams):
        res["H38"][f] = {"R": point[f"R_{f}"], "ci95": ci[f"R_{f}"], "p": pval(f"R_{f}"), "holm_alpha": 0.05 / (4 - n)}
    stop = False
    for f in fams:
        h = res["H38"][f]; h["confirmed"] = (not stop) and h["p"] < h["holm_alpha"]; stop = stop or not h["confirmed"]
    ms = sorted(MODELS, key=lambda m: np.mean([o[f"brier_{m}_minus_COH"] <= 0 for o in BS])); res["H40"] = {}; stop = False
    for n, m in enumerate(ms):
        p = float(np.mean([o[f"brier_{m}_minus_COH"] <= 0 for o in BS])); ok = (not stop) and p < 0.05 / (4 - n); stop = stop or not ok
        res["H40"][m] = {"diff": point[f"brier_{m}_minus_COH"], "ci95": ci[f"brier_{m}_minus_COH"], "p": p, "confirmed": ok}
    res["cells"] = []
    for n, c in enumerate(cells):
        x = {"family": c[0], "group": c[1], "answer": c[2], "d_COH": E["COH"][c], "d_COH_ci95": [float(lo[n]), float(hi[n])], "d_mean4": E["mean4"][c],
             **{"d_" + m: E[m][c] for m in MODELS}}
        x["flag_size"] = bool(abs(x["d_mean4"] - x["d_COH"]) >= 0.15 and not (lo[n] <= x["d_mean4"] <= hi[n]))
        x["flag_sign"] = bool((lo[n] > 0 or hi[n] < 0) and np.sign(x["d_mean4"]) != np.sign(x["d_COH"]) and abs(x["d_mean4"]) >= 0.05)
        res["cells"].append(x)
    OUT.write_text(json.dumps(res, indent=1, default=float)); print(json.dumps({k: v for k, v in res.items() if k != "cells"}, indent=1, default=float))


def selftest():
    d = load(); base, coh = split(d); V = json.load(open(W / "prompts.json"))
    VBY.clear()
    for i in base: VBY[int(i)] = [{"true": {c: d.at[i, c] for c in ("sex", "race4", "born", "relig")}}]
    rng = np.random.default_rng(0); Pf = rng.random((len(V), len(KEYS))); E = effects(Pf, V, [int(i) for i in base])
    assert len(E) == 144, len(E); print("selftest ok:", len(V), "variants,", len(E), "cells")


if __name__ == "__main__":
    a = sys.argv[1:]
    {"build": build, "analyse": analyse, "selftest": selftest}[a[0]]() if a[0] != "collect" else collect(int(a[1]), int(a[2]))
