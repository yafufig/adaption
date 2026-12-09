"""v3.31: language-model item correlations as a prior for a small cohort, sealed reserve rows 3200-3999.
forecast | manifest | run"""
import hashlib, json, sys, time
import numpy as np
import reserve2 as r
import llm_prior_explore as lp

r.A0, r.A1, r.W = 3200, 4000, r.ROOT / "work/reserve5"; r.MAN = r.HERE / "ipip5-reserve5-predictions-manifest.json"; r.W.mkdir(parents=True, exist_ok=True)
OUT = r.HERE / "reserve5-results.json"; NS = (10, 20, 50, 100, 200); S = 200; FOUR = ("qwen3.5-397b", "deepseek-v4-flash", "glm-5.2", "gemma-4-31b-it")
NINE = FOUR + ("qwen3.8-27b", "glm-5.3-flash", "gemma-4-26b-a4b-it", "nemotron-SEA-LION-v4.8-120b-a12b", "qwen-SEA-LION-v5-397b-a17b-plus")


def priors():
    K = lp.e.load_r5_kernels(); P = {m: lp.psd(K[m]["K"]) for m in FOUR}; P["llm-mean"] = lp.psd(np.mean([P[m] for m in FOUR], 0))
    if all(m in K and K[m]["complete"] for m in NINE): P["llm-mean-nine"] = lp.psd(np.mean([lp.psd(K[m]["K"]) for m in NINE], 0))
    return P


def forecast():
    train, st, H = r.cohort(); x = r.inputs(); T = r.T; P = priors(); g = np.random.default_rng(3131); KAP = {}
    for N in NS:
        F = {}
        idx = [g.choice(len(train), N, replace=False) for _ in range(S)]
        for s, ix in enumerate(idx):
            tr = train[ix].astype(float)
            for h, c in enumerate(H):
                Xf, Yf, Xt = tr[:, c], tr[:, T], x[:, c]; cols = np.r_[c, T]
                F.setdefault(f"P1|{N}", np.zeros((S, 2, 1, 10), np.float32))[s, h] = Yf.mean(0)
                F.setdefault(f"P4CV|{N}", np.zeros((S, 2, len(x), 10), np.float32))[s, h] = r.tuned(Xf, Yf, Xt, np.arange(N) % 5)
                for k, R in P.items():
                    Rc = R[np.ix_(cols, cols)]; p, kap = lp.fit(Xf, Yf, Xt, Rc)
                    F.setdefault(f"{k}|{N}", np.zeros((S, 2, len(x), 10), np.float32))[s, h] = p; KAP.setdefault(f"{k}|{N}", []).append(kap)
                    if k == "llm-mean": F.setdefault(f"llm-mean-k0.5|{N}", np.zeros((S, 2, len(x), 10), np.float32))[s, h] = lp.cond(Xf, Yf, Xt, lp.att(Rc, .5), 1.0)
        np.savez_compressed(r.W / f"forecasts-{N}.npz", **F); del F; print(N, flush=True)
    fold = np.random.default_rng(0).permutation(len(train)) % 5
    np.savez_compressed(r.W / "forecasts-2000.npz", **{"P4CV|2000": np.array([r.tuned(train[:, c].astype(float), train[:, T].astype(float), x[:, c], fold) for c in H])[None]})
    (r.W / "kappa.json").write_text(json.dumps({k: {str(q): int(np.sum(np.array(v) == q)) for q in lp.KAPS} for k, v in KAP.items()}))
    (r.W / "priors.json").write_text(json.dumps({k: hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest() for k, v in P.items()}))


def manifest():
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    o = {"block": "IPIP-5 reserve rows 3200-3999", "plan": "input/ideas/text-vs-cohort-plan-v3.31.md", "targets_seen": False, "index_sha256": r.ac.index_digest(r.rows()),
         "forecasts_sha256": {p.name: sha(p) for p in sorted(r.W.glob("forecasts-*.npz"))}, "prior_sha256": json.loads((r.W / "priors.json").read_text()), "kappa_counts": json.loads((r.W / "kappa.json").read_text()),
         "code_sha256": {f: sha(r.HERE / f) for f in ("reserve5.py", "llm_prior_explore.py", "reserve2.py", "ipip5_access.py", "e11_platonic_kernel.py")}, "written": time.strftime("%Y-%m-%d %H:%M:%S")}
    with r.MAN.open("x") as f: f.write(json.dumps(o, indent=1) + "\n")
    print(json.dumps(o, indent=1)[:1500])


def run():
    m = json.loads(r.MAN.read_text()); assert all(hashlib.sha256((r.W / f).read_bytes()).hexdigest() == h for f, h in m["forecasts_sha256"].items()); assert not OUT.exists(), "single run"
    same = all(hashlib.sha256((r.HERE / f).read_bytes()).hexdigest() == h for f, h in m["code_sha256"].items())
    y = r.targets(); n = len(y)
    mse = lambda a: np.square(a - y[None, None]).mean(-1).mean(1)  # (S, n): mean over histories and items
    o = {"plan": "v3.31", "status": "pre-registered, single run", "code_equals_manifest": same, "n_people": int(n), "mse_P4CV_2000": float(mse(np.load(r.W / "forecasts-2000.npz")["P4CV|2000"]).mean()), "N": {}}
    g = np.random.default_rng(42); B = 2000
    for N in NS:
        z = np.load(r.W / f"forecasts-{N}.npz"); cv = mse(z[f"P4CV|{N}"]); q = {"mse_P4CV_median": float(np.median(cv.mean(1))), "methods": {}}
        bi = g.integers(n, size=(B, n)); bs = g.integers(S, size=(B, S))
        for k in [f for f in z.files if f.endswith(f"|{N}") and not f.startswith("P4CV")]:
            d = mse(z[k]) - cv; Ds = d.mean(1); delta = float(np.median(Ds))
            boot = np.array([np.median(d[bs[b]][:, bi[b]].mean(1)) for b in range(B)]); lo, hi = np.quantile(boot, [.025, .975])
            q["methods"][k.split("|")[0]] = {"mse_median": float(np.median(mse(z[k]).mean(1))), "delta_median": delta, "ci95": [float(lo), float(hi)], "share_better": float((Ds < 0).mean())}
        o["N"][N] = q; print(N, {k: (round(v["delta_median"], 4), [round(t, 4) for t in v["ci95"]]) for k, v in q["methods"].items()}, flush=True)
    v = o["N"][50]["methods"]["llm-mean"]; o["H26"] = {"delta_50": v["delta_median"], "ci95": v["ci95"], "verdict": "confirmed" if v["ci95"][1] < 0 else "refuted" if v["ci95"][0] > 0 else "insufficient precision"}
    OUT.write_text(json.dumps(o, indent=1) + "\n"); print(json.dumps(o["H26"]))


if __name__ == "__main__":
    {"forecast": forecast, "manifest": manifest, "run": run}[sys.argv[1]]()
