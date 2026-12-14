"""Post hoc (2026-12-14): is miscalibration a function of signal? For every block, model, item and level (group G, person I of the hierarchical
ledger in unify_levels.py), rho_j and b_j (calibration direction). Two rival laws for how a reader sets the spread of its deviations:
predictor (sd F = rho sd Y, so b = 1 whatever rho) and simulator (sd F = sd Y, so b = rho). Interpolation: sd F / sd Y = rho^gamma, hence
b = rho^(1 - gamma). Per model, gamma is fitted by least squares of log b on log rho across items and both levels (rho > 0.05, b > 0);
reported with the share of variance of log b explained and a leave-one-block-out check. Usage: powerlaw_levels.py (all opened text blocks)"""
import json, sys, subprocess
import numpy as np
BLOCKS = ["v333", "v344", "v346", "v351", "v352", "v341", "v353", "v355", "v356", "v357es"]
rows = []
for blk in BLOCKS:
    out = subprocess.run([sys.executable, "-W", "ignore", "-c", f"""
import sys, json, numpy as np
sys.argv = ['unify_levels.py', '{blk}']
src = open('unify_levels.py').read()
src = src.replace('def levels(Ys, Fs, cells, ks):', 'def levels(Ys, Fs, cells, ks):\\n    global PER\\n    PER = []\\n    _r = _levels(Ys, Fs, cells, ks)\\n    return _r\\ndef _levels(Ys, Fs, cells, ks):', 1)
src = src.replace('        for l, (f, y) in comp.items():', '        for l, (f, y) in comp.items():\\n            ff_, fy_, yy_ = (f * f).sum() / n, (f * y).sum() / n, (y * y).sum() / n\\n            PER.append((l, fy_, ff_, yy_))', 1)
src = src.replace('res[nm] = levels(Ys, Fs, Cs, Ks)', 'res[nm] = levels(Ys, Fs, Cs, Ks); ALL.setdefault(nm, []).extend(PER)')
src = src.replace('json.dump(res, open(f"unify-levels-{{blk}}.json", "w"), indent=1, default=float)', 'print("PERITEM", json.dumps({{k: v for k, v in ALL.items()}}))')
g = {{'__name__': 'x', 'ALL': {{}}}}; exec(src, g)
"""], capture_output=True, text=True, env={"OMP_NUM_THREADS": "1", "PATH": "/usr/bin:/bin"})
    line = [l for l in out.stdout.splitlines() if l.startswith("PERITEM")]
    if not line: print(blk, "failed", out.stderr[-300:]); continue
    for nm, per in json.loads(line[0][8:]).items():
        for l, fy, ff, yy in per:
            if l in ("G", "I") and ff > 0 and yy > 0: rows.append((blk, nm, l, fy / np.sqrt(ff * yy), fy / ff))
    print(blk, "items x levels collected", flush=True)
res = {}
models = sorted({r[1] for r in rows})
for nm in models:
    R = [(blk, l, rho, b) for blk, m, l, rho, b in rows if m == nm and rho > 0.05 and b > 0]
    if len(R) < 10: continue
    x = np.log([r[2] for r in R]); y = np.log([r[3] for r in R]); A = np.column_stack([np.ones_like(x), x]); c, s = np.linalg.lstsq(A, y, rcond=None)[0]
    r2 = 1 - ((y - A @ [c, s]) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    # one-parameter law through the origin: log b = (1 - gamma) log rho
    s0 = float(x @ y / (x @ x)); r2_0 = 1 - ((y - s0 * x) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    lobo = []
    for blk in sorted({r[0] for r in R}):
        tr = [i for i, r in enumerate(R) if r[0] != blk]; te = [i for i, r in enumerate(R) if r[0] == blk]
        st = float(x[tr] @ y[tr] / (x[tr] @ x[tr])); lobo.append(float(np.mean((y[te] - st * x[te]) ** 2)))
    res[nm] = {"n": len(R), "gamma_origin": 1 - s0, "r2_origin": float(r2_0), "slope_free": float(s), "intercept_free": float(c), "r2_free": float(r2), "lobo_mse": float(np.mean(lobo)), "var_logb": float(y.var())}
    print(f"{nm[:34]:34s} n {len(R):4d} | gamma {1 - s0:+.2f} (R2 {r2_0:.2f}) | free: log b = {c:+.2f} + {s:.2f} log rho (R2 {r2:.2f}) | LOBO mse {np.mean(lobo):.3f} vs var {y.var():.3f}")
json.dump({"rows": rows, "fits": res}, open("powerlaw-levels.json", "w"), default=float)
