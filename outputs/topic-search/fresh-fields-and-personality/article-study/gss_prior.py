"""v3.34: the language-model prior on GSS opinions (cohort 2021-22, sealed test 2024). check | collect SHARD SHARDS | forecast | manifest | run"""
import hashlib, json, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
import llm_prior_explore as lp
import reserve2 as r

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[3]; DTA = ROOT / "work/gss/xcum/GSS_stata/gss7224_r3a.dta"; W = ROOT / "work/gss/v334"
MAN = HERE / "gss2024-prior-manifest.json"; OUT = HERE / "gss-prior-results.json"; MODELS = ("qwen3.5-397b", "deepseek-v4-flash", "glm-5.2", "gemma-4-31b-it")
HIST = ["polviews", "partyid", "attend", "god", "helppoor", "helpnot", "helpsick", "eqwlth"]
TGT = ["confed", "conpress", "consci", "conmedic", "conjudge", "conlegis", "conbus", "conarmy"]
ITEMS = HIST + TGT
TEXT = {"polviews": "Political views (1 = extremely liberal ... 7 = extremely conservative)",
        "partyid": "Party identification (0 = strong Democrat ... 3 = independent ... 6 = strong Republican)",
        "attend": "How often the person attends religious services (0 = never ... 8 = several times a week)",
        "god": "Belief about God (1 = does not believe ... 6 = knows God really exists and has no doubts)",
        "homosex": "Are sexual relations between two adults of the same sex wrong? (1 = always wrong ... 4 = not wrong at all)",
        "premarsx": "If a man and woman have sex relations before marriage, is it wrong? (1 = always wrong ... 4 = not wrong at all)",
        "fepresch": "A preschool child is likely to suffer if his or her mother works (1 = strongly agree ... 4 = strongly disagree)",
        "fefam": "It is better for everyone if the man is the achiever outside the home and the woman takes care of the home and family (1 = strongly agree ... 4 = strongly disagree)",
        "helppoor": "Should the government do everything possible to improve the standard of living of all poor Americans? (1 = government should help ... 5 = people should take care of themselves)",
        "helpnot": "Should the government do more to solve the country's problems? (1 = government should do more ... 5 = government does too much)",
        "helpsick": "Should the government help people pay for doctors and hospital bills? (1 = government should help ... 5 = people should take care of themselves)",
        "eqwlth": "Should the government reduce income differences between the rich and the poor? (1 = government should reduce them ... 7 = government should not concern itself with this)",
        "confed": "Confidence in the people running the executive branch of the federal government (1 = a great deal, 2 = only some, 3 = hardly any)",
        "conpress": "Confidence in the people running the press (1 = a great deal, 2 = only some, 3 = hardly any)",
        "consci": "Confidence in the people running the scientific community (1 = a great deal, 2 = only some, 3 = hardly any)",
        "conmedic": "Confidence in the people running medicine (1 = a great deal, 2 = only some, 3 = hardly any)",
        "conjudge": "Confidence in the people running the U.S. Supreme Court (1 = a great deal, 2 = only some, 3 = hardly any)",
        "conlegis": "Confidence in the people running Congress (1 = a great deal, 2 = only some, 3 = hardly any)",
        "conbus": "Confidence in the people running major companies (1 = a great deal, 2 = only some, 3 = hardly any)",
        "conarmy": "Confidence in the people running the military (1 = a great deal, 2 = only some, 3 = hardly any)"}
PROMPT = ("Think of U.S. adults answering the General Social Survey. Each answer is recorded with the numeric code shown.\n\n"
          "Item A: {a}\nItem B: {b}\n\nEstimate the Pearson correlation between people's coded answers to item A and item B, "
          'as a number from -1 to 1. Reply only with JSON: {{"r": <number>}}')
NS = (20, 50, 100); S = 200; FAIR = (0.0, 0.05, 0.1, 0.25, 0.5, 0.75, 1.0)


def committed():
    import ipip5_access as ac
    return ac.predictions_committed(MAN)


def _read():
    d = pd.read_stata(DTA, columns=["year", "id"] + ITEMS, convert_categoricals=False)
    d.loc[d.partyid == 7, "partyid"] = np.nan
    return d


def cohort():
    d = _read(); return d[d.year.isin([2021, 2022])].dropna(subset=ITEMS).reset_index(drop=True)


def test_hist():
    d = _read(); d = d[d.year == 2024].dropna(subset=ITEMS); return d[["id"] + HIST].reset_index(drop=True)


def test_targets():
    if not committed(): raise PermissionError("GSS 2024 target items stay closed until the v3.34 manifest is committed")
    d = _read(); d = d[d.year == 2024].dropna(subset=ITEMS); return d[["id"] + TGT].reset_index(drop=True)


def pairs(): return [(i, j) for i in range(len(ITEMS)) for j in range(i + 1, len(ITEMS))]


def check():
    c = cohort(); t = test_hist(); print("cohort", len(c), "test", len(t), "pairs", len(pairs()))
    print(PROMPT.format(a=TEXT[ITEMS[0]], b=TEXT[ITEMS[-1]]))
    try: test_targets(); print("SEAL BROKEN")
    except PermissionError as e: print("seal ok:", e)


def collect(shard, shards):
    import adaption
    W.mkdir(parents=True, exist_ok=True); cl = adaption.Adaption(max_retries=0, timeout=120); out = W / f"pairs-{shard}.jsonl"
    done = {json.loads(l)["key"] for p in W.glob("pairs-*.jsonl") for l in p.open()}
    J = [(f"{m}|{i}|{j}", m, PROMPT.format(a=TEXT[ITEMS[i]], b=TEXT[ITEMS[j]])) for i, j in pairs() for m in MODELS]
    J = [x for x in J if int(hashlib.sha256(x[0].encode()).hexdigest(), 16) % shards == shard and x[0] not in done]; lock, last = threading.Lock(), [0.0]; print(len(J), "jobs", flush=True)

    def one(x):
        key, m, p = x; rec = {"key": key, "r": None}
        for seed in (0, 1, 2):
            a = None
            for k in range(20):
                with lock: w = max(0, last[0] + 1.2 - time.time()); last[0] = time.time() + w
                time.sleep(w)
                try: a = cl.chat.completions.create(model=m, messages=[{"role": "user", "content": p}], temperature=0, seed=seed, max_tokens=60, reasoning_effort="none", store=False); break
                except Exception: time.sleep(min(60, 3 * 2 ** min(k, 5)))
            if a is None: return
            q = lp.e.parse_r(a.choices[0].message.content or "")
            if q is not None: rec["r"] = float(q[0]); break
        with lock, out.open("a") as f: f.write(json.dumps(rec) + "\n")
    with ThreadPoolExecutor(12) as ex: list(ex.map(one, J))
    print("finished", flush=True)


def priors():
    K = {m: np.eye(len(ITEMS)) for m in MODELS}; valid = {m: 0 for m in MODELS}
    for p in W.glob("pairs-*.jsonl"):
        for l in p.open():
            q = json.loads(l); m, i, j = q["key"].split("|")
            if q["r"] is not None: K[m][int(i), int(j)] = K[m][int(j), int(i)] = q["r"]; valid[m] += 1
    P = {m: lp.psd(K[m]) for m in MODELS}; P["llm-mean"] = lp.psd(np.mean([P[m] for m in MODELS], 0)); return P, valid


def fit_kappa(Xf, Yf, Xt, R, grid):
    n = len(Xf); fold = np.arange(n) % 5; e = np.zeros(len(grid))
    for k in range(5):
        a, b = fold != k, fold == k
        for i, kap in enumerate(grid): e[i] += np.square(lp.cond(Xf[a], Yf[a], Xf[b], lp.att(R, kap), 1.0) - Yf[b]).sum()
    kap = grid[int(np.argmin(e))]; return lp.cond(Xf, Yf, Xt, lp.att(R, kap), 1.0)


def fit_lw(Xf, Yf, Xt, grid):
    from sklearn.covariance import LedoitWolf
    def make(Z): C = LedoitWolf().fit(Z).covariance_; d = np.sqrt(np.diag(C)); return lp.psd(C / np.outer(d, d))
    n = len(Xf); fold = np.arange(n) % 5; e = np.zeros(len(grid))
    for k in range(5):
        a, b = fold != k, fold == k; R = make(np.c_[Xf[a], Yf[a]])
        for i, kap in enumerate(grid): e[i] += np.square(lp.cond(Xf[a], Yf[a], Xf[b], lp.att(R, kap), 1.0) - Yf[b]).sum()
    kap = grid[int(np.argmin(e))]; return lp.cond(Xf, Yf, Xt, lp.att(make(np.c_[Xf, Yf]), kap), 1.0)


def forecast():
    c = cohort(); t = test_hist(); P, valid = priors(); R = P["llm-mean"]; Xc = c[HIST].to_numpy(float); Yc = c[TGT].to_numpy(float); Xt = t[HIST].to_numpy(float)
    g = np.random.default_rng(3434); W.mkdir(parents=True, exist_ok=True)
    for N in NS:
        F = {k: np.zeros((S, len(t), len(TGT)), np.float32) for k in ("P4CV", "LLM", "LLMfair", "LWfair")}; F["P1"] = np.zeros((S, 1, len(TGT)), np.float32)
        for s in range(S):
            ix = g.choice(len(c), N, replace=False); Xf, Yf = Xc[ix], Yc[ix]
            F["P1"][s] = Yf.mean(0); F["P4CV"][s] = r.tuned(Xf, Yf, Xt, np.arange(N) % 5)
            F["LLM"][s] = fit_kappa(Xf, Yf, Xt, R, (0.25, 0.5, 0.75, 1.0)); F["LLMfair"][s] = fit_kappa(Xf, Yf, Xt, R, FAIR); F["LWfair"][s] = fit_lw(Xf, Yf, Xt, FAIR)
        np.savez_compressed(W / f"forecasts-{N}.npz", **F, ids=t.id.to_numpy()); print("N", N, flush=True)
    (W / "prior.json").write_text(json.dumps({"valid_pairs": valid, "sha256": hashlib.sha256(np.ascontiguousarray(R).tobytes()).hexdigest(), "n_cohort": len(c), "n_test": len(t)}))


def manifest():
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest(); info = json.loads((W / "prior.json").read_text())
    o = {"block": "GSS 2024 target items confed..conarmy (sealed)", "plan": "input/ideas/text-vs-cohort-plan-v3.34.md", "targets_seen": False, **info,
         "forecasts_sha256": {p.name: sha(p) for p in sorted(W.glob("forecasts-*.npz"))}, "code_sha256": {f: sha(HERE / f) for f in ("gss_prior.py", "llm_prior_explore.py", "reserve2.py", "ipip5_access.py")}, "written": time.strftime("%Y-%m-%d %H:%M:%S")}
    with MAN.open("x") as f: f.write(json.dumps(o, indent=1) + "\n")
    print(json.dumps(o, indent=1)[:800])


def run():
    m = json.loads(MAN.read_text()); assert all(hashlib.sha256((W / f).read_bytes()).hexdigest() == h for f, h in m["forecasts_sha256"].items()); assert not OUT.exists(), "single run"
    same = all(hashlib.sha256((HERE / f).read_bytes()).hexdigest() == h for f, h in m["code_sha256"].items())
    y = test_targets(); o = {"plan": "v3.34", "status": "pre-registered, single run", "code_equals_manifest": same, "n_test": int(len(y)), "N": {}}; g = np.random.default_rng(42); B = 2000
    for N in NS:
        z = np.load(W / f"forecasts-{N}.npz"); assert (z["ids"] == y.id.to_numpy()).all(); Y = y[TGT].to_numpy(float); n = len(Y)
        mse = lambda a: np.square(a - Y[None]).mean(-1); cv = mse(z["P4CV"]); q = {"mse_P4CV_median": float(np.median(cv.mean(1))), "methods": {}}
        bi = g.integers(n, size=(B, n)); bs = g.integers(S, size=(B, S))
        def comp(a, b_):
            d = a - b_; Ds = d.mean(1); boot = np.array([np.median(d[bs[k]][:, bi[k]].mean(1)) for k in range(B)]); lo, hi = np.quantile(boot, [.025, .975])
            return {"delta_median": float(np.median(Ds)), "ci95": [float(lo), float(hi)], "share_better": float((Ds < 0).mean())}
        for k in ("LLM", "LLMfair", "LWfair", "P1"): q["methods"][k] = {"mse_median": float(np.median(mse(z[k]).mean(1))), "minus_P4CV": comp(mse(z[k]), cv)}
        q["LLMfair_minus_LWfair"] = comp(mse(z["LLMfair"]), mse(z["LWfair"]))
        o["N"][N] = q; print(N, {k: (round(v["mse_median"], 4), round(v["minus_P4CV"]["delta_median"], 4), [round(t, 4) for t in v["minus_P4CV"]["ci95"]]) for k, v in q["methods"].items()}, "LLMfair-LW", round(q["LLMfair_minus_LWfair"]["delta_median"], 4), [round(t, 4) for t in q["LLMfair_minus_LWfair"]["ci95"]], flush=True)
    v = o["N"][50]["methods"]["LLM"]["minus_P4CV"]; o["H30"] = {"delta_50": v["delta_median"], "ci95": v["ci95"], "verdict": "confirmed" if v["ci95"][1] < 0 else "refuted" if v["ci95"][0] > 0 else "insufficient precision"}
    OUT.write_text(json.dumps(o, indent=1) + "\n"); print(json.dumps(o["H30"]))


if __name__ == "__main__":
    c = sys.argv[1]; collect(int(sys.argv[2]), int(sys.argv[3])) if c == "collect" else {"check": check, "forecast": forecast, "manifest": manifest, "run": run}[c]()
