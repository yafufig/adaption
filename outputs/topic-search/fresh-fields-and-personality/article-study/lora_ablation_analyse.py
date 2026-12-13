"""Post hoc (2026-12-13): causal layer ablation of the T5 2B real adapter on the first 80 IPIP-4 test people (opened data), real histories only.
Configurations: base (no LoRA), early (LoRA merged in layers 0-7 only), late (16-23 only), all (the original T5 run, probs-t5-2b-real.npz,
reproduced locally with r = 0.997). For each: expected-score forecasts; MSE; level error (squared item-mean error, averaged over items);
person signal = pooled correlation of the forecast's within-item deviations with the answers' (rho), calibration slope b, and the share of
the full adapter's person signal and level repair that each partial configuration carries. Person-cluster bootstrap CIs (2,000)."""
import json
from pathlib import Path
import numpy as np
from adapter_identity_ipip import load_ipip
import sys; W = Path("/Users/fufig/Documents/Codex/2026-12-01/b/adaption-handoff/work"); AD = sys.argv[1] if len(sys.argv) > 1 else "2b-real"; N = int(sys.argv[2]) if len(sys.argv) > 2 else 80
_, test, *_ = load_ipip(W / "adapter-evidence/ipip50.zip", offset=10800); Y = np.repeat(test[:N, 20:30].astype(float)[:, None, :], 2, 1)  # (N,2,10)
ev = lambda P: (P * np.arange(1, 6)).sum(-1)
F = {"all": ev(np.load(W / f"t5/probs/probs-t5-{AD}.npz")["test4"][:N, :, 0].astype(float))}
for c in ("base", "early", "late"):
    f = W / f"t5/ablation/probs-{AD}-{c}-real.npz"
    if f.exists(): F[c] = ev(np.load(f)["test4"][:N, :, 0].astype(float))
def stats(Fc, ix):
    y, f = Y[ix].reshape(-1, 10), Fc[ix].reshape(-1, 10); dy, df = y - y.mean(0), f - f.mean(0)
    return {"mse": float(((f - y) ** 2).mean()), "level": float(((f.mean(0) - y.mean(0)) ** 2).mean()), "rho": float((dy * df).sum() / np.sqrt((dy ** 2).sum() * (df ** 2).sum())), "b": float((dy * df).sum() / (df ** 2).sum())}
rng = np.random.default_rng(42); out = {"n_people": N, "configs": {}}
for c, Fc in F.items():
    full = stats(Fc, np.arange(N)); bs = [stats(Fc, rng.integers(N, size=N)) for _ in range(2000)]
    out["configs"][c] = full | {k + "_ci": np.quantile([b[k] for b in bs], [.025, .975]).tolist() for k in ("mse", "level", "rho")}
if {"base", "all"} <= F.keys():
    a, b0 = out["configs"]["all"], out["configs"]["base"]
    for c in ("early", "late"):
        if c in out["configs"]:
            x = out["configs"][c]; x["share_of_person_signal"] = (x["rho"] - b0["rho"]) / (a["rho"] - b0["rho"]); x["share_of_level_repair"] = (b0["level"] - x["level"]) / (b0["level"] - a["level"])
json.dump(out, open(f"lora-ablation-{AD.split('-')[0]}.json", "w"), indent=1)
for c, x in out["configs"].items(): print(c, {k: (round(v, 3) if isinstance(v, float) else [round(u, 3) for u in v]) for k, v in x.items()})
# paired person-cluster bootstrap of differences against the base model and shares of the full adapter's effect
if {"base", "all", "early", "late"} <= F.keys():
    rng = np.random.default_rng(7); D = {k: [] for k in ("early_rho_gain", "late_rho_gain", "all_rho_gain", "early_share_signal", "late_share_signal", "early_share_level", "late_share_level")}
    for _ in range(2000):
        ix = rng.integers(N, size=N); s = {c: stats(F[c], ix) for c in ("base", "all", "early", "late")}
        for c in ("early", "late", "all"): D[f"{c}_rho_gain"].append(s[c]["rho"] - s["base"]["rho"])
        for c in ("early", "late"):
            D[f"{c}_share_signal"].append((s[c]["rho"] - s["base"]["rho"]) / (s["all"]["rho"] - s["base"]["rho"])); D[f"{c}_share_level"].append((s["base"]["level"] - s[c]["level"]) / (s["base"]["level"] - s["all"]["level"]))
    out["paired_bootstrap"] = {k: {"median": float(np.median(v)), "ci95": np.quantile(v, [.025, .975]).tolist()} for k, v in D.items()}
    json.dump(out, open(f"lora-ablation-{AD.split('-')[0]}.json", "w"), indent=1)
    for k, v in out["paired_bootstrap"].items(): print(k, round(v["median"], 3), np.round(v["ci95"], 3))
