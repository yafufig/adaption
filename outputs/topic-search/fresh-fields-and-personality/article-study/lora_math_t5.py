"""Post hoc (2026-12-13), opened IPIP-4 only: mathematical anatomy of the Adaption-trained LoRA adapters (T5 series and variants).

Data: work/t5/probs/probs-<name>.npz, test4 (n, 2 histories, 5 conditions [real + 4 within-domain-and-key shuffles of the
person's history, rng 1974], 10 CSN targets, P(digit 1..5)); train (first 400 training people, real history, in-sample for
the adapters). Truth: load_ipip(ipip50.zip, offset 10800) columns 20..29. Reference: tuned ridge P4-CV
(work/ipip4/pred-P4cv_ridge.npz; real (1600,2,10), perm (1600,2,4,10) built on the same shuffles, train (2000,2,10)).
IPIP-5 arrays are never read.

1. Exact MSE ledger (main paper Section 3.11): MSE = O + C + I + B + S + L_R, Grether weights a (population) and
   beta (person, on the ridge's deviations), calibration slope b, added information beyond the ridge.
2. Exact information chain (nats per answer), telescoping:
     log 5 - NLL_X(real) = [log 5 - NLL_P1] + [NLL_P1 - NLL_X(shuf)] + [NLL_X(shuf) - NLL_X(real)]
                           cohort marginals   history aggregate (net)    item pairing
   P1 = training marginal distribution of each item (2 000 people). The within-key shuffle keeps the person's domain
   and keying means, so the last term is the information in which answer goes with which item. The ridge is turned
   into a distribution by a discretised normal with per-item sigma from its training residuals.
3. Generalisation: NLL on the 400 training people (in-sample for the adapter) against the same 400-person count of test people.
All comparisons that span adapters use the first 400 test people (every adapter has them); full-sample values are
reported where available (27B: 800). Person bootstrap (2 000 draws, seed 42) for the pairing information."""
import json, sys
from pathlib import Path
import numpy as np
from scipy.stats import norm
sys.path.insert(0, str(Path(__file__).parent))
from adapter_identity_ipip import load_ipip
ROOT = Path("/Users/fufig/Documents/Codex/2026-12-01/b/adaption-handoff"); W = ROOT / "work"
train, test, *_ = load_ipip(W / "adapter-evidence/ipip50.zip", offset=10800)
Yte, Ytr = test[:, 20:30].astype(int), train[:, 20:30].astype(int)
R = np.load(W / "ipip4/pred-P4cv_ridge.npz", allow_pickle=True)
Rreal, Rperm, Rtrain = R["real"].astype(float), R["perm"].astype(float), R["train"].astype(float)
P1 = np.stack([np.bincount(Ytr[:, j] - 1, minlength=5) / len(Ytr) for j in range(10)])           # (10, 5)
SIG = np.array([[np.sqrt(((Rtrain[:, h, j] - Ytr[:, j]) ** 2).mean()) for j in range(10)] for h in range(2)])
D = np.arange(1, 6)
def ridge_dist(mu, h):
    lo, hi = (D - 0.5)[None, None, :], (D + 0.5)[None, None, :]; s = SIG[h][None, :, None]; m = mu[..., None]
    cdf_hi = np.where(D[None, None, :] == 5, 1.0, norm.cdf((hi - m) / s)); cdf_lo = np.where(D[None, None, :] == 1, 0.0, norm.cdf((lo - m) / s))
    p = np.clip(cdf_hi - cdf_lo, 1e-9, None); return p / p.sum(-1, keepdims=True)
def nll(P, Y):  # P (n,10,5), Y (n,10) -> per person mean nats
    return -np.log(np.clip(np.take_along_axis(P, (Y - 1)[..., None], -1)[..., 0], 1e-9, None)).mean(1)
def ledger(Y, F, Rf):
    Y, F, Rf = Y.astype(float), F.astype(float), Rf.astype(float)
    muY, muF, muR = Y.mean(0), F.mean(0), Rf.mean(0); DY, DF, DR = Y - muY, F - muF, Rf - muR; J = Y.shape[1]
    r, d = muF - muY, muY; A = np.column_stack([np.ones(J), d]); coef = np.linalg.lstsq(A, r, rcond=None)[0]; e = r - A @ coef
    O, C, I = J * r.mean() ** 2, coef[1] ** 2 * ((d - d.mean()) ** 2).sum(), (e ** 2).sum()
    Wv, V, Cv = (DY ** 2).sum(1).mean(), (DF ** 2).sum(1).mean(), (DF * DY).sum(1).mean()
    VR, CFR, CYR = (DR ** 2).sum(1).mean(), (DF * DR).sum(1).mean(), (DY * DR).sum(1).mean()
    rho2, b = Cv ** 2 / (V * Wv), Cv / V; B = V * (1 - b) ** 2; rhoR2 = CYR ** 2 / (VR * Wv)
    M = np.array([[VR, CFR], [CFR, V]]); c = np.array([CYR, Cv]); rhoRF2 = float(c @ np.linalg.lstsq(M, c, rcond=None)[0] / Wv) if abs(np.linalg.det(M)) > 1e-12 * VR * V else rhoR2
    o = {"mse": ((F - Y) ** 2).mean(), "O": O / J, "C": C / J, "I": I / J, "B": B / J, "S": Wv * (rhoR2 - rho2) / J, "L_R": Wv * (1 - rhoR2) / J,
         "added": Wv * (rhoRF2 - rhoR2) / J, "a": 1 + coef[1], "b": b, "beta": CFR / VR, "rho": np.sqrt(rho2), "sd_ratio_DF_DR": np.sqrt(V / VR)}
    assert abs(o["mse"] - (o["O"] + o["C"] + o["I"] + o["B"] + o["S"] + o["L_R"])) < 1e-9
    return {k: float(v) for k, v in o.items()}
def boot(x, B=2000, seed=42):
    rng = np.random.default_rng(seed); m = np.array([x[rng.integers(0, len(x), len(x))].mean() for _ in range(B)]); return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]
def analyse(Ptest, Ptrain, n):
    """Ptest (n,2,5,10,5); returns averaged-over-histories ledger + info chain on the first n test people."""
    Y = Yte[:n]; out = {"n_people": n}; L, info, pair_pp, gen = [], [], [], []
    for h in range(2):
        Pr, Ps = Ptest[:n, h, 0], Ptest[:n, h, 1:]; F = (Pr * D).sum(-1)
        L.append(ledger(Y, F, Rreal[:n, h]))
        nr = nll(Pr, Y); ns = np.mean([nll(Ps[:, k], Y) for k in range(4)], 0); np1 = nll(np.broadcast_to(P1, Pr.shape), Y)
        info.append({"cohort_marginals": float(np.log(5) - np1.mean()), "history_aggregate_net": float((np1 - ns).mean()), "item_pairing": float((ns - nr).mean()), "total_over_uniform": float(np.log(5) - nr.mean())})
        pair_pp.append(ns - nr)
        ntr = nll(Ptrain[:, h, 0], Ytr[:400]); gen.append({"nll_train400": float(ntr.mean()), "nll_test": float(nr.mean())})
    avg = lambda lst: {k: float(np.mean([d[k] for d in lst])) for k in lst[0]}
    out["ledger"], out["info"], out["generalisation"] = avg(L), avg(info), avg(gen)
    pp = np.mean(pair_pp, 0); out["info"]["item_pairing_ci95"] = boot(pp)
    out["generalisation"]["gap"] = out["generalisation"]["nll_test"] - out["generalisation"]["nll_train400"]
    return out
def ridge_block(n):
    Y = Yte[:n]; L, info, pp = [], [], []
    for h in range(2):
        F = Rreal[:n, h]; L.append(ledger(Y, F, F))
        Pr = ridge_dist(F, h); nr = nll(Pr, Y); ns = np.mean([nll(ridge_dist(Rperm[:n, h, k], h), Y) for k in range(4)], 0); np1 = nll(np.broadcast_to(P1, Pr.shape), Y)
        info.append({"cohort_marginals": float(np.log(5) - np1.mean()), "history_aggregate_net": float((np1 - ns).mean()), "item_pairing": float((ns - nr).mean()), "total_over_uniform": float(np.log(5) - nr.mean())}); pp.append(ns - nr)
    avg = lambda lst: {k: float(np.mean([d[k] for d in lst])) for k in lst[0]}
    o = {"ledger": avg(L), "info": avg(info)}; o["info"]["item_pairing_ci95"] = boot(np.mean(pp, 0)); return o
META = {"t5-2b-real": ("Qwen3.5-2B", 2, "real"), "t5-2b-perm": ("Qwen3.5-2B", 2, "perm"), "t5-2b-relabel": ("Qwen3.5-2B", 2, "relabel"),
        "t5-4b-real": ("Qwen3.5-4B", 4, "real"), "t5-4b-perm": ("Qwen3.5-4B", 4, "perm"), "t5-bs-4b": ("Qwen3.5-4B", 4, "bs"),
        "t5-9b-real": ("Qwen3.5-9B", 9, "real"), "t5-9b-perm": ("Qwen3.5-9B", 9, "perm"), "t5-9b-rep": ("Qwen3.5-9B", 9, "rep"), "t5-bs-9b": ("Qwen3.5-9B", 9, "bs"),
        "t5-hp-9b": ("Qwen3.5-9B", 9, "hp"), "t5-auto-9b": ("Qwen3.5-9B", 9, "auto"), "t5-auto-9b-full": ("Qwen3.5-9B", 9, "auto-full"),
        "t5-27b-real": ("Qwen3.6-27B", 27, "real"), "t5-27b-perm": ("Qwen3.6-27B", 27, "perm"), "t5-g4b": ("gemma-3-4b-pt", 4, "other-family"),
        "t5-oss20b": ("gpt-oss-20b (MoE, 21B total)", 21, "other-family"), "r3-4b-base": ("Qwen3-4B-Base + R3 adapter", 4, "r3")}
res = {"reference_P4cv": {"n400": ridge_block(400), "n1600": ridge_block(1600)}, "adapters": {}}
for name, (base, size, cond) in META.items():
    f = (W / "t5/probs" / f"probs-{name}.npz");  f = f if f.exists() else W / "t5/probs-relabel" / f"probs-{name}.npz"
    z = np.load(f); T = z["test4"].astype(float); nfin = int(np.isfinite(T).all(axis=(1, 2, 3, 4)).sum())
    T = T / T.sum(-1, keepdims=True); Tr = z["train"].astype(float); Tr = Tr / Tr.sum(-1, keepdims=True)
    r = {"base": base, "size_b": size, "condition": cond, "n400": analyse(T, Tr, 400)}
    if nfin > 400: r[f"n{nfin}"] = analyse(T, Tr, nfin)
    res["adapters"][name] = r
    L, I_ = r["n400"]["ledger"], r["n400"]["info"]
    print(f"{name:16s} mse {L['mse']:.3f} O {L['O']:.3f} C {L['C']:.3f} I {L['I']:.3f} B {L['B']:.3f} S {L['S']:+.3f} add {L['added']:.4f} | a {L['a']:.2f} beta {L['beta']:.2f} b {L['b']:.2f} | "
          f"marg {I_['cohort_marginals']:.3f} agg {I_['history_aggregate_net']:+.3f} pair {I_['item_pairing']:+.4f} {np.round(I_['item_pairing_ci95'],4)} | gen gap {r['n400']['generalisation']['gap']:+.3f}", flush=True)
Lr, Ir = res["reference_P4cv"]["n400"]["ledger"], res["reference_P4cv"]["n400"]["info"]
print(f"{'P4cv ridge':16s} mse {Lr['mse']:.3f} | marg {Ir['cohort_marginals']:.3f} agg {Ir['history_aggregate_net']:+.3f} pair {Ir['item_pairing']:+.4f} {np.round(Ir['item_pairing_ci95'],4)}")
# scaling over the Qwen T5 ladder (real and perm), first 400 people
lad = {}
for cond in ("real", "perm"):
    rows = [(v["size_b"], v["n400"]) for k, v in res["adapters"].items() if v["condition"] == cond and v["base"].startswith("Qwen3.") and "R3" not in v["base"]]
    rows.sort(); x = np.log10([s for s, _ in rows]); lad[cond] = {"sizes_b": [s for s, _ in rows]}
    for key, get in (("mse", lambda o: o["ledger"]["mse"]), ("a", lambda o: o["ledger"]["a"]), ("beta", lambda o: o["ledger"]["beta"]), ("b", lambda o: o["ledger"]["b"]),
                     ("B", lambda o: o["ledger"]["B"]), ("level_OCI", lambda o: o["ledger"]["O"] + o["ledger"]["C"] + o["ledger"]["I"]), ("S", lambda o: o["ledger"]["S"]),
                     ("item_pairing_nats", lambda o: o["info"]["item_pairing"]), ("gen_gap", lambda o: o["generalisation"]["gap"])):
        y = np.array([get(o) for _, o in rows]); sl, ic = np.polyfit(x, y, 1); rr = float(np.corrcoef(x, y)[0, 1])
        lad[cond][key] = {"values": y.tolist(), "slope_per_decade": float(sl), "r": rr}
res["scaling_qwen_ladder_n400"] = lad
for cond in lad:
    print(cond, {k: (np.round(v["values"], 4).tolist(), round(v["slope_per_decade"], 4), round(v["r"], 2)) for k, v in lad[cond].items() if k != "sizes_b"})
json.dump(res, open("lora-math-t5.json", "w"), indent=1)
