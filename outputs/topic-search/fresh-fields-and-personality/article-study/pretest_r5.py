"""Pre-test for H1-H3 with R5 prompting: 60 TRAINING respondents (rows 20-79 of IPIP-4 train), all
conditions (real, 4 perm, none). Ridge refitted without these rows. Not part of any confirmatory test.

usage: pretest_r5.py ask ROOT MODEL CACHE [--reasoning none]
       pretest_r5.py analyze ROOT OUT.json CACHE...
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import adapter_identity_r5 as r5
from adapter_identity_ipip import load_ipip
from adapter_identity_audit import predict
import adapter_identity_lora as experiment

ROWS = slice(20, 80)
ID0 = 300000


def ask(a):
    train, *_ = load_ipip(a.root / "ipip50.zip", offset=r5.OFFSET)
    a.cache = Path(a.cache)
    print(r5.execute(a, train[ROWS], ID0, ("real", "perm", "none")))


def analyze(a):
    train, _, _, histories, *_ = load_ipip(a.root / "ipip50.zip", offset=r5.OFFSET)
    people = train[ROWS]; rest = np.delete(train, np.arange(20, 80), axis=0)
    y = people[:, r5.TARGET].astype(float); n = len(people)
    rng = np.random.default_rng(7)
    boot = lambda x: (lambda x: np.quantile(x[rng.integers(len(x), size=(5000, len(x)))].mean(1), [.025, .975]).round(4).tolist())(x[np.isfinite(x)])
    out = {}
    item_mean = rest[:, r5.TARGET].mean(0)
    for cache in a.caches:
        recs = {json.loads(l)["key"]: json.loads(l) for l in Path(cache).read_text().splitlines()}
        ev = lambda k: (np.asarray(recs[k]["probs"]) @ np.arange(1, 6)) if recs.get(k, {}).get("probs") else np.full(10, np.nan)
        res = {"invalid": sum(r["probs"] is None for r in recs.values()), "calls": len(recs), "expected_calls": 660,
               "tokens_in": sum(u["in"] for r in recs.values() for u in r["usage"]),
               "tokens_out": sum(u["out"] for r in recs.values() for u in r["usage"])}
        m_real, m_none, m_ridge, m_item, c_real, c_perm, shift_corr = [], [], [], [], [], [], []
        for h, (cols, groups) in enumerate(histories):
            real = np.array([ev(f"{ID0+i}|h{h}|real") for i in range(n)], dtype=float)
            perm = np.array([np.nanmean([ev(f"{ID0+i}|h{h}|perm{d}") for d in range(4)], 0) for i in range(n)], dtype=float)
            none = np.array([ev(f"{ID0+i}|none") for i in range(n)], dtype=float)
            ridge = predict(rest[:, cols], people[:, cols], rest[:, r5.TARGET].astype(float))
            m_real.append(np.nanmean(np.square(real - y), 1)); m_none.append(np.nanmean(np.square(none - y), 1))
            m_ridge.append(np.square(ridge - y).mean(1)); m_item.append(np.square(item_mean - y).mean(1))
            a_ = real - real.mean(0); b_ = ridge - ridge.mean(0)
            shift_corr.append(np.nanmean([np.corrcoef(a_[:, k], b_[:, k])[0, 1] for k in range(10)]))
            # pairing: real vs perm, simple version (squared error difference), per person
            c_real.append(np.nanmean(np.square(perm - y), 1) - np.nanmean(np.square(real - y), 1))
        f = lambda L: np.nanmean(L, 0)
        R, N, G, I = f(m_real), f(m_none), f(m_ridge), f(m_item)
        res.update({"mse_real": np.nanmean(R), "mse_none": np.nanmean(N), "mse_ridge": G.mean(), "mse_item_mean": I.mean(),
                    "real_minus_ridge": [float(np.nanmean(R-G)), boot(R-G)], "real_minus_none": [float(np.nanmean(R-N)), boot(R-N)],
                    "perm_minus_real_mse": [float(np.nanmean(f(c_real))), boot(f(c_real))],
                    "corr_person_variation_with_ridge": float(np.mean(shift_corr)),
                    "sd_of_forecasts_across_people": float(np.nanmean([np.nanstd(np.array([ev(f'{ID0+i}|h0|real') for i in range(n)], dtype=float), 0).mean()]))})
        out[Path(cache).stem] = {k: (float(v) if isinstance(v, (np.floating, float)) else v) for k, v in res.items()}
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n"); print(json.dumps(out, indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser(); s = p.add_subparsers(dest="cmd", required=True)
    q = s.add_parser("ask"); q.add_argument("root", type=Path); q.add_argument("model"); q.add_argument("cache")
    q.add_argument("--reasoning"); q.add_argument("--max-tokens", type=int, default=1500); q.add_argument("--workers", type=int, default=12)
    z = s.add_parser("analyze"); z.add_argument("root", type=Path); z.add_argument("out"); z.add_argument("caches", nargs="+")
    a = p.parse_args(); {"ask": ask, "analyze": analyze}[a.cmd](a)
