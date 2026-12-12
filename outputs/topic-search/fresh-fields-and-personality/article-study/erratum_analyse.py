"""Erratum analysis (post hoc, 2026-12-12). Uses the per-person curves written by erratum_bagging.py.
'single' = mean over subsamples of the per-person loss of ONE regression fitted on N people (the intended quantity);
'bagged' = the published curve (loss of the averaged prediction), kept only to check the replay against the published numbers.
Writes erratum-bagging-results.json (aggregates only)."""
import json, sys
import numpy as np
from pathlib import Path
from scipy.stats import spearmanr
HERE = Path(__file__).resolve().parent; ROOT = HERE.parent.parent.parent.parent
sys.path.insert(0, str(ROOT / "work/text-vs-cohort-public/outputs/topic-search/fresh-fields-and-personality/article-study/nstar"))
from nstar import exchange_rate, bootstrap_exchange_rate
E = ROOT / "work/erratum"; EA = ROOT / "work/anes/erratum"; out = {"note": __doc__}
def s(d):
    b = d[np.random.default_rng(42).integers(len(d), size=(10000, len(d)))].mean(1)
    return {"mean": float(d.mean()), "ci95": [float(x) for x in np.quantile(b, [.025, .975])], "p_one_sided": float((1 + (b <= 0).sum()) / 10001)}
def nst(L, curve):
    n, f = exchange_rate(L, curve); lo, hi = bootstrap_exchange_rate(L, curve); return {"N_star": n, "flag": f, "ci95": [float(lo), float(hi)]}
def curves(npz, grid, full_loss, full_n, rows=slice(None)):
    z = np.load(npz); c1 = {N: z[f"single|{N}"][rows] for N in grid}; cb = {N: z[f"bag|{N}"][rows] for N in grid}
    c1[full_n] = full_loss[rows]; cb[full_n] = full_loss[rows]; return c1, cb

# ---------------- ANES 2024 ----------------
import anes_v341 as a
t = a.test_inputs(); yt = a.test_targets(); z = np.load(a.W / "forecasts.npz"); K = [len(o) for _, o in a.TARGETS.values()]; Y = [yt[v].to_numpy().astype(int) for v in a.TARGETS]
pl = lambda P, rows=slice(None): np.mean([np.square(P[j][rows] - np.eye(K[j])[Y[j][rows] - 1]).sum(1) for j in range(7)], 0)
coh = pl([z[f"COH|{j}"] for j in range(7)])
R = {}
for f in ("web.jsonl", "web2.jsonl", "web3.jsonl"):
    for l in (a.W / f).open(): q = json.loads(l); R[q["id"]] = a.parse(q.get("text") or "")
ids = [str(int(i)) for i in t.V240001]; gpt800 = pl([np.array([R[i][j] if R.get(i) else z[f"P1|{j}"][0] for i in ids]) for j in range(7)])
G = (20, 50, 100, 200, 400, 600); c1, cb = curves(EA / "anesworth.npz", G, coh, 969); c1w, cbw = curves(EA / "anesworth.npz", G, coh, 969, slice(0, 200))
o = {"curve_single": {k: float(v.mean()) for k, v in c1.items()}, "curve_bagged": {k: float(v.mean()) for k, v in cb.items()}, "models": {}}
for m in (*a.NINE, "ensemble9"):
    L = pl([z[f"{m}|{j}"] for j in range(7)]); o["models"][m] = {"brier": float(L.mean()), "single": nst(L, c1), "bagged_N_star": exchange_rate(L, cb)[0]}
o["models"]["gpt-6.2 (800, v3.42a)"] = {"brier": float(gpt800.mean()), "single": nst(gpt800, c1), "bagged_N_star": exchange_rate(gpt800, cb)[0]}
gw = pl([z[f"gpt-web|{j}"] for j in range(7)], slice(0, 200)) if "gpt-web|0" in z.files else None
if gw is not None: o["models"]["gpt-6.2 (first 200, v3.41)"] = {"brier": float(gw.mean()), "single": nst(gw, c1w), "bagged_N_star": exchange_rate(gw, cbw)[0]}
# registered COH50 comparisons of v3.41, replayed with the registered subsamples
zr = np.load(EA / "anes341reg.npz"); r50 = zr["single|50"]; rb50 = zr["bag|50"]; stored = pl([z[f"COH50|{j}"] for j in range(7)])
o["replay_check_COH50_bagged_vs_stored_maxabs"] = float(np.abs(rb50 - stored).max())
o["COH50_registered"] = {"bagged_published": float(stored.mean()), "single": float(r50.mean()), "single_200": float(zr["single|200"].mean()), "bagged_200": float(zr["bag|200"].mean())}
o["minus_COH50_single"] = {m: s(pl([z[f"{m}|{j}"] for j in range(7)]) - r50) for m in (*a.NINE, "ensemble9")}
if gw is not None: o["minus_COH50_single"]["gpt-web (200)"] = s(gw - r50[:200])
out["anes"] = o

# ---------------- GSS 2024 v3.44 (nine spending items) ----------------
import gss_v344 as v4
g = v4.g; z4 = np.load(g.W / "forecasts.npz"); d24, _ = g.load([2024]); ids4 = z4["ids"]; d24 = d24.set_index("id").loc[ids4]
Y4 = [d24[x].to_numpy().astype(int) for x in g.TARGETS]; order = np.argsort(ids4, kind="stable"); web = np.zeros(len(ids4), bool); web[order[:200]] = True
tt = g.test_inputs(); assert (tt.id.to_numpy() == ids4).all(), "test order differs from forecast order"
pl4 = lambda name, rows=slice(None): np.mean([np.square(z4[f"{name}|{j}"][rows] - np.eye(3)[Y4[j][rows] - 1]).sum(1) for j in range(9)], 0)
coh4 = pl4("COH"); G4 = v4.GRID; c1, cb = curves(E / "gss344reg.npz", G4, coh4, 2713); c1w, cbw = curves(E / "gss344reg.npz", G4, coh4, 2713, web)
zr4 = np.load(E / "gss344reg.npz"); o = {"replay_check_bagged_vs_stored_maxabs": {N: float(np.abs(zr4[f"bag|{N}"] - pl4(f"COH{N}")).max()) for N in G4},
     "curve_single": {k: float(v.mean()) for k, v in c1.items()}, "curve_bagged": {k: float(v.mean()) for k, v in cb.items()}, "models": {}}
for m in (*g.MODELS, "ensemble9"):
    L = pl4(m); o["models"][m] = {"brier": float(L.mean()), "single": nst(L, c1), "bagged_N_star": exchange_rate(L, cb)[0]}
L = pl4("gpt-web", web); o["models"]["gpt-6.2 (200)"] = {"brier": float(L.mean()), "single": nst(L, c1w), "bagged_N_star": exchange_rate(L, cbw)[0]}
ns = {m: o["models"][m]["single"]["N_star"] for m in g.MODELS}
o["H49_count_le50_single"] = int(sum(v <= 50 for v in ns.values())); o["H51_gpt_N_star_single"] = o["models"]["gpt-6.2 (200)"]["single"]
anes_ns = {m: out["anes"]["models"][m]["single"]["N_star"] for m in g.MODELS}
x = np.array([anes_ns[m] for m in g.MODELS]); y = np.array([ns[m] for m in g.MODELS])
o["H50_spearman_single_average_ranks"] = float(spearmanr(x, y).statistic)
pub = json.load(open(HERE / "anes-worth.json"))["models"]; num = lambda q: 20.0 if q == "<=20" else 969.0 if q == ">=969" else float(q)
xp = np.array([num(pub[m]["N_star"]) for m in g.MODELS]); yp = np.array([json.load(open(HERE / "gss-v344-results.json"))["models"][m]["N_star"] for m in g.MODELS])
o["H50_published_inputs"] = {"anes": xp.tolist(), "gss": yp.tolist(), "spearman_average_ranks": (None if np.ptp(yp) == 0 else float(spearmanr(xp, yp).statistic)), "note": "all nine GSS values equal (censored at 20): Spearman undefined"}
o["censored"] = {m: o["models"][m]["single"]["flag"] for m in g.MODELS}
out["gss_v344"] = o

# ---------------- GSS 2024 v3.33 (six opinion items) ----------------
import importlib, gss_v333 as g3; importlib.reload(g3)
z3 = np.load(g3.W / "forecasts.npz"); ids3 = z3["ids"]; d3, _ = g3.load([2024]); d3 = d3.set_index("id").loc[ids3]; t3 = g3.test_inputs()
assert (t3.id.to_numpy() == ids3).all(), "test order differs from forecast order"
K3 = [len(g3.Q[v][1]) for v in g3.TARGETS]; Y3 = [d3[v].to_numpy().astype(int) for v in g3.TARGETS]
pl3 = lambda name: np.mean([np.square(z3[f"{name}|{j}"] - np.eye(K3[j])[Y3[j] - 1]).sum(1) for j in range(len(K3))], 0)
coh3 = pl3("COH"); G3 = (20, 50, 100, 200, 400, 800, 1600); c1, cb = curves(E / "gssworth.npz", G3, coh3, 4755)
zr3 = np.load(E / "gss333reg.npz"); st3 = pl3("COH50")
o = {"curve_single": {k: float(v.mean()) for k, v in c1.items()}, "curve_bagged": {k: float(v.mean()) for k, v in cb.items()}, "models": {},
     "replay_check_COH50_bagged_vs_stored_maxabs": float(np.abs(zr3["bag|50"] - st3).max()),
     "COH50_registered": {"bagged_published": float(st3.mean()), "single": float(zr3["single|50"].mean()), "single_200": float(zr3["single|200"].mean()), "bagged_200": float(zr3["bag|200"].mean())}}
for m in g3.MODELS:
    L = pl3(m); o["models"][m] = {"brier": float(L.mean()), "single": nst(L, c1), "bagged_N_star": exchange_rate(L, cb)[0], "minus_COH50_single": s(L - zr3["single|50"])}
out["gss_v333"] = o
json.dump(out, open(HERE / "erratum-bagging-results.json", "w"), indent=1, default=float)
for k in ("anes", "gss_v344", "gss_v333"):
    print("=====", k, {n: round(v, 4) for n, v in out[k]["curve_single"].items()})
    for m, v in out[k]["models"].items(): print(f"  {m:40s} brier {v['brier']:.4f} N*single {v['single']['N_star']:.0f}{v['single']['flag']} {[round(q) for q in v['single']['ci95']]}  bagged {v['bagged_N_star']:.0f}")
print(json.dumps({k: out["gss_v344"][k] for k in ("H49_count_le50_single", "H50_spearman_single_average_ranks", "H50_published_inputs")}, default=float))
print("ANES COH50", out["anes"]["COH50_registered"], out["anes"]["replay_check_COH50_bagged_vs_stored_maxabs"])
print("GSS333 COH50", out["gss_v333"]["COH50_registered"], out["gss_v333"]["replay_check_COH50_bagged_vs_stored_maxabs"])
print({m: (round(v["mean"], 4), [round(q, 4) for q in v["ci95"]]) for m, v in out["anes"]["minus_COH50_single"].items()})
print({m: (round(v["minus_COH50_single"]["mean"], 4), [round(q, 4) for q in v["minus_COH50_single"]["ci95"]]) for m, v in out["gss_v333"]["models"].items()})
