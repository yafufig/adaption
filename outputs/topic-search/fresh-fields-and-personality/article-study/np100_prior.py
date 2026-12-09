"""v3.32: LLM item-correlation prior on a second, less public questionnaire (100NP), method frozen from v3.31.
collect SHARD SHARDS | run"""
import hashlib, json, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import e11_platonic_kernel as e
import llm_prior_explore as lp
import reserve2 as r
import adapter_identity_100np as m

HERE = Path(__file__).resolve().parent; W = r.ROOT / "work/np100prior"; W.mkdir(parents=True, exist_ok=True); OUT = HERE / "np100-prior-results.json"
MODELS = ("qwen3.5-397b", "deepseek-v4-flash", "glm-5.2", "gemma-4-31b-it"); NS = (20, 50, 100); S = 200
PROMPT = e.R5_PROMPT.replace("from 1 (disagree) to 5 (agree)", "from 1 (very inaccurate) to 5 (very accurate) as a description of themselves")


def data():
    tr, te, _, _, src, tg, items, info = m.load_cohort(r.ROOT / "work/adapter-evidence/100np.RData"); return tr.astype(float), te.astype(float), [s[0] for s in src], tg, [e.norm_text(s) for s in items], info


def collect(shard, shards):
    import adaption
    *_, items, _ = data(); cl = adaption.Adaption(max_retries=0, timeout=120); out = W / f"cache-{shard}.jsonl"
    done = {json.loads(l)["key"] for p in W.glob("cache-*.jsonl") for l in p.open()}
    J = [(f"{mm}|{i}|{j}", mm, PROMPT.format(a=items[i], b=items[j])) for i, j in e.pairs_list() for mm in MODELS]
    J = [x for x in J if int(hashlib.sha256(x[0].encode()).hexdigest(), 16) % shards == shard and x[0] not in done]; lock, last = threading.Lock(), [0.0]; print(len(J), "jobs", flush=True)

    def one(x):
        key, mm, p = x; rec = {"key": key, "r": None}
        for seed in (0, 1, 2):
            a = None
            for k in range(20):
                with lock: w = max(0, last[0] + 1.5 - time.time()); last[0] = time.time() + w
                time.sleep(w)
                try: a = cl.chat.completions.create(model=mm, messages=[{"role": "user", "content": p}], temperature=0, seed=seed, max_tokens=60, reasoning_effort="none", store=False); break
                except Exception as ex: err = repr(ex)[:120]; time.sleep(min(60, 3 * 2 ** min(k, 5)))
            if a is None: print(key, err, flush=True); return
            q = e.parse_r(a.choices[0].message.content or "")
            if q is not None: rec["r"] = float(q[0]); break
        with lock, out.open("a") as f: f.write(json.dumps(rec) + "\n")
    with ThreadPoolExecutor(12) as ex: list(ex.map(one, J))
    print("finished", flush=True)


def priors():
    R = {}
    for p in W.glob("cache-*.jsonl"):
        for l in p.open():
            q = json.loads(l); mm, i, j = q["key"].split("|"); R.setdefault(mm, np.full((50, 50), np.nan)); R[mm][int(i), int(j)] = R[mm][int(j), int(i)] = q["r"] if q["r"] is not None else np.nan
    P, valid = {}, {}
    for mm, K in R.items():
        np.fill_diagonal(K, 1); valid[mm] = int(np.isfinite(K[np.triu_indices(50, 1)]).sum()); K = np.where(np.isfinite(K), K, 0.0); P[mm] = lp.psd(K)
    P["llm-mean"] = lp.psd(np.mean([P[mm] for mm in MODELS], 0)); return P, valid


def run():
    assert not OUT.exists(), "single run"
    tr, te, H, T, items, info = data(); P, valid = priors(); g = np.random.default_rng(3232); y = te[:, T]; n = len(y)
    emp = np.corrcoef(tr.T); iu = np.triu_indices(50, 1)
    o = {"plan": "v3.32", "status": "registered re-use of the v3.31 method on 100NP (open data, method not tuned on it)", "cohort": info, "valid_pairs": valid,
         "prior_vs_cohort_corr": {k: float(np.corrcoef(v[iu], emp[iu])[0, 1]) for k, v in P.items()}, "mean_abs_r": {k: float(np.abs(v[iu]).mean()) for k, v in P.items()}, "mean_abs_r_cohort": float(np.abs(emp[iu]).mean()), "N": {}}
    dr = np.random.default_rng(42); B = 2000
    for N in NS:
        D = {k: np.zeros((S, n)) for k in list(P) + ["P1"]}; CV = np.zeros((S, n))
        for s in range(S):
            ix = g.choice(len(tr), N, replace=False); c_ = tr[ix]; acc = {k: [] for k in D}; cv = []
            for c in H:
                Xf, Yf, Xt = c_[:, c], c_[:, T], te[:, c]; cols = np.r_[c, T]
                cv.append(np.square(r.tuned(Xf, Yf, Xt, np.arange(N) % 5) - y).mean(1)); acc["P1"].append(np.square(Yf.mean(0) - y).mean(1))
                for k, R in P.items(): acc[k].append(np.square(lp.fit(Xf, Yf, Xt, R[np.ix_(cols, cols)])[0] - y).mean(1))
            CV[s] = np.mean(cv, 0)
            for k in D: D[k][s] = np.mean(acc[k], 0)
        q = {"mse_P4CV_median": float(np.median(CV.mean(1))), "methods": {}}; bi = dr.integers(n, size=(B, n)); bs = dr.integers(S, size=(B, S))
        for k, E in D.items():
            d = E - CV; boot = np.array([np.median(d[bs[b]][:, bi[b]].mean(1)) for b in range(B)]); lo, hi = np.quantile(boot, [.025, .975])
            q["methods"][k] = {"mse_median": float(np.median(E.mean(1))), "delta_median": float(np.median(d.mean(1))), "ci95": [float(lo), float(hi)], "share_better": float((d.mean(1) < 0).mean())}
        o["N"][N] = q; print(N, {k: (round(v["delta_median"], 4), [round(t, 4) for t in v["ci95"]]) for k, v in q["methods"].items()}, flush=True)
    v = o["N"][50]["methods"]["llm-mean"]; o["H27"] = {"delta_50": v["delta_median"], "ci95": v["ci95"], "verdict": "confirmed" if v["ci95"][1] < 0 else "refuted" if v["ci95"][0] > 0 else "insufficient precision"}
    OUT.write_text(json.dumps(o, indent=1) + "\n"); print(json.dumps(o["H27"]), o["prior_vs_cohort_corr"])


if __name__ == "__main__":
    c = sys.argv[1]; collect(int(sys.argv[2]), int(sys.argv[3])) if c == "collect" else run()
