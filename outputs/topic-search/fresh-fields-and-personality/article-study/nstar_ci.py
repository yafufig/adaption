"""Post hoc: person-bootstrap 95 % intervals for every N*, and a within-survey test of the domain explanation.
ANES 2024 (800 test people; COH refitted on N-subsamples with per-person losses kept) and GSS 2024 v3.44 spending items (per-person curve from the v3.44 forecasts).
Domain test: per item, how much party identification alone predicts the answer (Brier gain of a party-only logistic over cohort marginals, fitted on the cohort, scored on test)
against the model's per-item loss relative to COH."""
import json, sys
import numpy as np
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent.parent.parent.parent / "work/text-vs-cohort-public/outputs/topic-search/fresh-fields-and-personality/article-study/nstar"))
from nstar import exchange_rate, bootstrap_exchange_rate
from sklearn.linear_model import LogisticRegression
out = {"note": "post hoc; intervals are 2,000 person bootstraps (model and curve resampled together)"}

# ---------- ANES ----------
import anes_v341 as a
c, t = a.cohort(), a.test_inputs(); yt = a.test_targets(); Xc, Xt = a.onehot(c), a.onehot(t); z = np.load(a.W / "forecasts.npz")
K = [len(o) for _, o in a.TARGETS.values()]; Y = [yt[v].to_numpy().astype(int) for v in a.TARGETS]
def pl(P, items=range(7)): return np.mean([np.square(P[j] - np.eye(K[j])[Y[j] - 1]).sum(1) for j in items], 0)
g = np.random.default_rng(4343); curve = {}
for N in (20, 50, 100, 200, 400, 600):
    acc = [[] for _ in K]
    for s in range(30):
        ix = g.choice(len(c), N, replace=False)
        for j, v in enumerate(a.TARGETS):
            y = c[v].to_numpy().astype(int)[ix]; marg = np.tile(np.bincount(y, minlength=K[j] + 1)[1:] / N, (len(t), 1))
            try: acc[j].append(marg if len(np.unique(y)) < 2 else a.coh_fit(Xc[ix], y, Xt, K[j], Cs=(0.03, 0.1, 0.3, 1.0))[0])
            except ValueError: acc[j].append(marg)
    curve[N] = pl([np.mean(x, 0) for x in acc]); print("anes", N, curve[N].mean(), flush=True)
curve[969] = pl([z[f"COH|{j}"] for j in range(7)])
R = {}
for f in ("web.jsonl", "web2.jsonl", "web3.jsonl"):
    for l in (a.W / f).open(): q = json.loads(l); R[q["id"]] = a.parse(q.get("text") or "")
ids = [str(int(i)) for i in t.V240001]
gpt = [np.array([R[i][j] if R.get(i) else z[f"P1|{j}"][0] for i in ids]) for j in range(7)]
res = {}
for m in (*a.NINE, "ensemble9"):
    L = pl([z[f"{m}|{j}"] for j in range(7)]); n_, f_ = exchange_rate(L, curve); res[m] = {"N_star": n_, "flag": f_, "ci95": bootstrap_exchange_rate(L, curve)}
L = pl(gpt); n_, f_ = exchange_rate(L, curve); res["gpt-6.2 (800, v3.42a)"] = {"N_star": n_, "flag": f_, "ci95": bootstrap_exchange_rate(L, curve)}
out["anes"] = {"curve": {k: float(v.mean()) for k, v in curve.items()}, "models": res}
# domain test, ANES items
party = lambda df: np.stack([df.V241227x.to_numpy() == k for k in range(1, 8)], 1).astype(float)
dom = {}
for j, v in enumerate(a.TARGETS):
    y = c[v].to_numpy().astype(int); m = LogisticRegression(C=1.0, max_iter=2000).fit(party(c), y); p = np.zeros((len(t), K[j])); p[:, m.classes_ - 1] = m.predict_proba(party(t))
    yy = np.eye(K[j])[Y[j] - 1]; p1 = np.bincount(y, minlength=K[j] + 1)[1:] / len(y)
    gain = float(np.square(p1 - yy).sum(1).mean() - np.square(p - yy).sum(1).mean())
    cohb = float(np.square(z[f"COH|{j}"] - yy).sum(1).mean())
    dom[v] = {"party_gain": gain, "gpt_minus_COH": float(np.square(gpt[j] - yy).sum(1).mean() - cohb),
              "glm_minus_COH": float(np.square(z[f"glm-5.2|{j}"] - yy).sum(1).mean() - cohb), "ens_minus_COH": float(np.square(z[f"ensemble9|{j}"] - yy).sum(1).mean() - cohb)}
out["anes_items"] = dom

# ---------- GSS v3.44 ----------
import gss_v344 as v4
g4 = v4.g; z4 = np.load(g4.W / "forecasts.npz"); d24, _ = g4.load([2024]); ids4 = z4["ids"]; d24 = d24.set_index("id").loc[ids4]
Y4 = [d24[x].to_numpy().astype(int) for x in g4.TARGETS]; order = np.argsort(ids4, kind="stable"); web = np.zeros(len(ids4), bool); web[order[:200]] = True
def pl4(name, rows=slice(None)): return np.mean([np.square(z4[f"{name}|{j}"][rows] - np.eye(3)[Y4[j][rows] - 1]).sum(1) for j in range(9)], 0)
cv = {N: pl4(f"COH{N}") for N in v4.GRID}; cv[2713] = pl4("COH"); cvw = {N: pl4(f"COH{N}", web) for N in v4.GRID}; cvw[2713] = pl4("COH", web)
r4 = {}
for m in (*g4.MODELS, "ensemble9"):
    L = pl4(m); n_, f_ = exchange_rate(L, cv); r4[m] = {"N_star": n_, "flag": f_, "ci95": bootstrap_exchange_rate(L, cv)}
L = pl4("gpt-web", web); n_, f_ = exchange_rate(L, cvw); r4["gpt-6.2 (200)"] = {"N_star": n_, "flag": f_, "ci95": bootstrap_exchange_rate(L, cvw)}
out["gss_v344"] = {"models": r4}
dc, lab = g4.load([2021, 2022]); tt = g4.test_inputs().set_index("id").loc[ids4].reset_index()
pid = lambda df: np.stack([df.partyid.to_numpy() == k for k in range(0, 8)], 1).astype(float)
d4 = {}
for j, x in enumerate(g4.TARGETS):
    y = dc[x].to_numpy().astype(int); m = LogisticRegression(C=1.0, max_iter=2000).fit(pid(dc), y); p = np.zeros((len(tt), 3)); p[:, m.classes_ - 1] = m.predict_proba(pid(tt))
    yy = np.eye(3)[Y4[j] - 1]; p1 = np.bincount(y, minlength=4)[1:] / len(y); cohb = np.square(z4[f"COH|{j}"] - yy).sum(1)
    d4[x] = {"party_gain": float(np.square(p1 - yy).sum(1).mean() - np.square(p - yy).sum(1).mean()),
             "gpt_minus_COH": float((np.square(z4[f"gpt-web|{j}"][web] - yy[web]).sum(1) - cohb[web]).mean()),
             "ens_minus_COH": float((np.square(z4[f"ensemble9|{j}"] - yy).sum(1) - cohb).mean())}
out["gss_items"] = d4
items = list(dom.values()) + list(d4.values()); pg = np.array([i["party_gain"] for i in items])
for k in ("gpt_minus_COH", "ens_minus_COH"):
    v_ = np.array([i[k] for i in items]); rk = lambda q: np.argsort(np.argsort(q)); out[f"spearman_partygain_vs_{k}"] = float(np.corrcoef(rk(pg), rk(v_))[0, 1])
json.dump(out, open("nstar-ci.json", "w"), indent=1, default=lambda o: list(o) if isinstance(o, tuple) else float(o))
print(json.dumps({k: out[k] for k in out if k.startswith("spearman")}, indent=1))
print({m: (round(r["N_star"]), r["flag"], [round(float(x)) for x in r["ci95"]]) for m, r in out["anes"]["models"].items()})
print({m: (round(r["N_star"]), r["flag"], [round(float(x)) for x in r["ci95"]]) for m, r in out["gss_v344"]["models"].items()})
