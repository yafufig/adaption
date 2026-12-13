"""v3.56: severe sealed test of the account of main-paper Sections 3.10-3.12 (after the adversarial review) and of a two-parameter
pilot repair, on 12 GSS 2024 items never read in this project; 800 sealed test people and a disjoint pilot pool of 400 GSS 2024 people.
check | collect SHARD SHARDS | manifest | run   (plan: input/ideas/text-vs-cohort-plan-v3.56.md)"""
import hashlib, json, sys, time
import numpy as np
import gss_v346 as b
g = b.g
b.W = g.ROOT / "work/gss/v356"; b.MAN = g.HERE / "gss2024-v356-manifest.json"; OUT = g.HERE / "gss-v356-results.json"
SPY = ["too little", "about right", "too much"]; NS = "We are faced with many problems in this country, none of which can be solved easily or inexpensively. Are we spending too much, too little, or about the right amount on "
A4 = ["strongly agree", "agree", "disagree", "strongly disagree"]; A5 = ["strongly agree", "agree", "neither agree nor disagree", "disagree", "strongly disagree"]
b.Q = {
 "natenviy": (NS + "the environment?", SPY, {1: 1, 2: 2, 3: 3}),
 "natcrimy": (NS + "law enforcement?", SPY, {1: 1, 2: 2, 3: 3}),
 "natdrugy": (NS + "drug rehabilitation?", SPY, {1: 1, 2: 2, 3: 3}),
 "nataidy": (NS + "assistance to other countries?", SPY, {1: 1, 2: 2, 3: 3}),
 "colmslm": ("Consider a Muslim clergyman who preaches hatred of the United States. Should such a person be allowed to teach in a college or university, or not?", ["yes, allowed to teach", "not allowed"], {4: 1, 5: 2}),
 "pillok": ("Do you strongly agree, agree, disagree, or strongly disagree that methods of birth control should be available to teenagers between the ages of 14 and 16 if their parents do not approve?", A4, {1: 1, 2: 2, 3: 3, 4: 4}),
 "suicide1": ("Do you think a person has the right to end his or her own life if this person has an incurable disease?", ["yes", "no"], {1: 1, 2: 2}),
 "polescap": ("Would you approve of a policeman striking a citizen who was attempting to escape from custody?", ["yes", "no"], {1: 1, 2: 2}),
 "discaff": ("What do you think the chances are these days that a white person won't get a job or promotion while an equally or less qualified Black person gets one instead?", ["very likely", "somewhat likely", "not very likely", "very unlikely"], {1: 1, 2: 2, 3: 3, 4: 4}),
 "immcrime": ("How much do you agree or disagree with the following statement? Immigrants increase crime rates.", ["agree strongly", "agree", "neither agree nor disagree", "disagree", "disagree strongly"], {1: 1, 2: 2, 3: 3, 4: 4, 5: 5}),
 "religinf": ("How much do you agree or disagree with the following statement? The U.S. would be a better country if religion had less influence.", A5, {1: 1, 2: 2, 3: 3, 4: 4, 5: 5}),
 "marblk": ("What about having a close relative marry a Black person? Would you strongly favor, favor, neither favor nor oppose, oppose, or strongly oppose it?", ["strongly favor", "favor", "neither favor nor oppose", "oppose", "strongly oppose"], {1: 1, 2: 2, 3: 3, 4: 4, 5: 5})}
import anes_v341 as _a; b.MODELS = tuple(_a.NINE); b.ITEMS = ITEMS = list(b.Q); NTEST, NPILOT = 800, 400; RHO_BAR = json.load(open(g.HERE / "v356-frozen-params.json"))["rho_bar_dev_v355"]
def _draw():
    d = b._raw(); t = d[d.year == 2024].sort_values("id"); ix = np.random.default_rng(5656).permutation(len(t)); return t, np.sort(ix[:NTEST]), np.sort(ix[NTEST:NTEST + NPILOT])
def test_inputs(): t, a, _ = _draw(); return t.iloc[a][["id"] + g.PERSONA].reset_index(drop=True)
def pilot_inputs(): t, _, p = _draw(); return t.iloc[p][["id"] + g.PERSONA].reset_index(drop=True)
def all_inputs(): import pandas as pd; return pd.concat([test_inputs(), pilot_inputs()], ignore_index=True)
def _targets(ids):
    if not b.committed(): raise PermissionError("GSS 2024 answers to the v3.56 items stay closed until the manifest is committed")
    d = b._raw(); t = d[d.year == 2024].set_index("id"); return t.loc[ids, ITEMS].reset_index()
def check():
    t, p = test_inputs(), pilot_inputs(); assert not set(t.id) & set(p.id); print("test", len(t), "pilot", len(p), "items", len(ITEMS))
    _, lab = g.load([2021, 2022]); print(b.prompt(t.iloc[0], lab)[-2500:])
    try: _targets(t.id); print("SEAL BROKEN")
    except PermissionError: print("seal ok")
def collect(shard, shards): b.test_inputs = all_inputs; b.collect(shard, shards)
def manifest():
    c = b.cohort(); A = all_inputs(); Xa = g.onehot(A); F = {}; Cs = {}
    for j, x in enumerate(ITEMS):
        s = c[c[x].notna()]; y = s[x].to_numpy().astype(int); k = len(b.Q[x][1]); p, C = g.coh_fit(g.onehot(s), y, Xa, k); F[f"COH|{j}"] = p; Cs[x] = C
    Cc = {json.loads(l)["key"]: json.loads(l) for p in b.W.glob("cache-*.jsonl") for l in p.open()}; gate = {}
    for m in b.MODELS:
        miss = bad = 0; P = [[] for _ in ITEMS]
        for _, r in A.iterrows():
            q = Cc.get(f"{m}|{int(r.id)}"); miss += q is None; bad += bool(q) and q["probs"] is None
            for j in range(len(ITEMS)): P[j].append(np.asarray(q["probs"][j]) if q and q["probs"] else np.full(len(b.Q[ITEMS[j]][1]), 1 / len(b.Q[ITEMS[j]][1])))
        for j in range(len(ITEMS)): F[f"{m}|{j}"] = np.array(P[j])
        gate[m] = {"missing": int(miss), "invalid": int(bad), "passed": miss == 0 and bad <= .05 * len(A)}
    print(json.dumps(gate))
    if any(x["missing"] for x in gate.values()): sys.exit("incomplete")
    np.savez_compressed(b.W / "forecasts.npz", **{k: np.asarray(v, np.float32) for k, v in F.items()}, ids=A.id.to_numpy(), n_test=NTEST)
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    o = {"block": "GSS 2024, 12 unread items (sealed), severe test and pilot repair", "plan": "input/ideas/text-vs-cohort-plan-v3.56.md", "targets_seen": False, "gate": gate, "coh_C": Cs,
         "forecasts_sha256": sha(b.W / "forecasts.npz"), "code_sha256": {f: sha(g.HERE / f) for f in ("gss_v356.py", "gss_v346.py", "gss_v333.py", "ipip5_access.py", "v356-frozen-params.json")}, "written": time.strftime("%Y-%m-%d %H:%M:%S")}
    with b.MAN.open("x") as f: f.write(json.dumps(o, indent=1) + "\n")

# ---------------- frozen analysis ----------------
def run():
    m = json.loads(b.MAN.read_text()); z = np.load(b.W / "forecasts.npz"); assert hashlib.sha256((b.W / "forecasts.npz").read_bytes()).hexdigest() == m["forecasts_sha256"]; assert not OUT.exists(), "single run"
    A = all_inputs(); assert (A.id.to_numpy() == z["ids"]).all(); Y = _targets(A.id.to_numpy()); J = len(ITEMS); K = [len(b.Q[x][1]) for x in ITEMS]
    te, pi = np.arange(NTEST), np.arange(NTEST, NTEST + NPILOT); tested = [mm for mm in b.MODELS if m["gate"][mm]["passed"]]
    y = [Y[x].to_numpy() for x in ITEMS]; ok = [np.isfinite(v) for v in y]; OH = [np.eye(K[j])[np.nan_to_num(y[j], nan=1).astype(int) - 1] for j in range(J)]
    P = {mm: [z[f"{mm}|{j}"].astype(float) for j in range(J)] for mm in tested}; P["ensemble"] = [np.mean([P[mm][j] for mm in tested], 0) for j in range(J)]; P["COH"] = [z[f"COH|{j}"].astype(float) for j in range(J)]
    def parts(F, items, people):
        """pooled within-item quantities on the given items (with repetition) and people (with repetition)."""
        dy, df, sY, sF = [], [], [], []; Kc = V = 0.0
        for j in items:
            w = people[ok[j][people]]; Yj, Fj = OH[j][w], F[j][w]; muY, muF = Yj.mean(0), Fj.mean(0)
            dy.append(muY - 1 / K[j]); df.append(muF - 1 / K[j]); DY, DF = Yj - muY, Fj - muF; Kc += (DF * DY).sum(1).mean(); V += (DF ** 2).sum(1).mean()
        dy, df = np.concatenate(dy), np.concatenate(df); return {"a_fwd": float(dy @ df / (dy @ dy)), "a_cal": float(dy @ df / (df @ df)), "b": float(Kc / V), "K": Kc, "V": V, "r": df - dy}
    rng = np.random.default_rng(5656); BOOT = [(rng.integers(J, size=J), te[rng.integers(NTEST, size=NTEST)]) for _ in range(1000)]
    o = {"plan": "v3.56", "status": "pre-registered, single run", "tested_models": tested, "models": {}}
    for mm in (*tested, "ensemble", "COH"):
        full = parts(P[mm], range(J), te); bs = [parts(P[mm], it, pe) for it, pe in BOOT]
        o["models"][mm] = {k: full[k] for k in ("a_fwd", "a_cal", "b")} | {f"{k}_ci": np.quantile([x[k] for x in bs], [.025, .975]).tolist() for k in ("a_fwd", "a_cal", "b")}
    T = len(tested); H = {}; med = lambda k: float(np.median([o["models"][mm][k] for mm in tested]))
    n81 = sum(o["models"][mm]["b_ci"][1] < 1 for mm in tested); H["H81"] = {"count_b_upper_below_1": n81, "of": T, "confirmed": n81 >= T - 2}
    H["H82"] = {"median_a_cal": med("a_cal"), "confirmed": 0.75 <= med("a_cal") <= 1.33}
    fulls = {mm: parts(P[mm], range(J), te) for mm in tested}; Kbar = np.mean([fulls[mm]["K"] for mm in tested]); sdbar = np.mean([np.sqrt(fulls[mm]["V"]) for mm in tested])
    b_pred = float(Kbar / (sdbar ** 2 * (RHO_BAR + (1 - RHO_BAR) / T))); b_obs = o["models"]["ensemble"]["b"]; H["H83"] = {"b_ens_pred": b_pred, "b_ens_obs": b_obs, "rho_bar_frozen": RHO_BAR, "confirmed": abs(b_obs - b_pred) <= 0.10}
    # H84/H85: pilot repair with n = 50 pilot people, 40 draws
    from_logit = lambda: None
    c = b.cohort(); Xa = g.onehot(A); rngp = np.random.default_rng(5657); draws = [np.sort(rngp.choice(pi, 50, replace=False)) for _ in range(40)]
    def brier_pp(F):
        L = np.zeros(NTEST); n = np.zeros(NTEST)
        for j in range(J):
            w = te[ok[j][te]]; L[w] += np.square(F[j][w] - OH[j][w]).sum(1); n[w] += 1
        return L / np.maximum(n, 1), n > 0
    def repair(F, pil, shrink):
        out = []; Kc = V = 0.0
        if shrink:
            for j in range(J):
                w = pil[ok[j][pil]]; DY = OH[j][w] - OH[j][w].mean(0); DF = F[j][w] - F[j][w].mean(0); Kc += (DF * DY).sum(1).mean(); V += (DF ** 2).sum(1).mean()
        lam = float(np.clip(Kc / V, 0, 1.5)) if shrink else 1.0
        for j in range(J):
            w = pil[ok[j][pil]]; lev = OH[j][w].mean(0); muT = F[j][te].mean(0)
            q = F[j].copy(); q[te] = muT + lam * (F[j][te] - muT) + (lev - F[j][w].mean(0)); q = np.clip(q, 1e-6, None); out.append(q / q.sum(1, keepdims=True))
        return out, lam
    def logit_pilot(pil):
        out = []
        for j in range(J):
            w = pil[ok[j][pil]]; yy = y[j][w].astype(int)
            if len(np.unique(yy)) < 2: out.append(np.tile(np.bincount(yy, minlength=K[j] + 1)[1:] / len(yy), (len(A), 1))); continue
            try: out.append(g.coh_fit(Xa[w], yy, Xa, K[j], Cs=(0.03, 0.1, 0.3, 1.0))[0])
            except ValueError: out.append(np.tile(np.bincount(yy, minlength=K[j] + 1)[1:] / len(yy), (len(A), 1)))
        return out
    acc = {mm: {"level": 0, "two": 0, "lam": []} for mm in (*tested, "ensemble")}; lg = 0
    for pil in draws:
        lg = lg + brier_pp(logit_pilot(pil))[0] / len(draws)
        for mm in acc:
            Fl, _ = repair(P[mm], pil, False); Ft, lam = repair(P[mm], pil, True)
            acc[mm]["level"] = acc[mm]["level"] + brier_pp(Fl)[0] / len(draws); acc[mm]["two"] = acc[mm]["two"] + brier_pp(Ft)[0] / len(draws); acc[mm]["lam"].append(lam)
    has = brier_pp(P["COH"])[1]; rb = np.random.default_rng(42).integers(has.sum(), size=(5000, has.sum()))
    ci = lambda d: [float(d.mean()), *np.quantile(d[rb].mean(1), [.025, .975]).tolist()]
    rep = {}
    for mm, v in acc.items(): rep[mm] = {"two_minus_level": ci((v["two"] - v["level"])[has]), "two_minus_logit50": ci((v["two"] - lg)[has]), "lambda_median": float(np.median(v["lam"])), "brier_two": float(v["two"][has].mean())}
    o["repair"] = rep; o["logit50_brier"] = float(lg[has].mean()); o["COH_brier"] = float(brier_pp(P["COH"])[0][has].mean())
    n84 = sum(rep[mm]["two_minus_level"][2] < 0 for mm in tested); H["H84"] = {"count_two_param_beats_level_only": n84, "of": T, "confirmed": n84 >= T - 2}
    H["H85"] = {"ensemble_two_minus_logit50": rep["ensemble"]["two_minus_logit50"], "confirmed": rep["ensemble"]["two_minus_logit50"][2] < 0}
    # H86: shared item errors beyond the common slope
    E = []
    for mm in tested:
        r = parts(P[mm], range(J), te)["r"]; dy = np.concatenate([OH[j][te[ok[j][te]]].mean(0) - 1 / K[j] for j in range(J)]); s = np.polyfit(dy, r, 1); E.append(r - np.polyval(s, dy))
    E = np.array(E); iu = np.triu_indices(T, 1); rc = float(np.median(np.corrcoef(E)[iu])); H["H86"] = {"median_pairwise_residual_r": rc, "confirmed": rc > 0.5}
    o["hypotheses"] = H; json.dump(o, open(OUT, "x"), indent=1, default=float)
    for k, v in H.items(): print(k, v)
if __name__ == "__main__":
    c_ = sys.argv[1]
    if c_ == "collect": collect(int(sys.argv[2]), int(sys.argv[3]))
    else: {"check": check, "manifest": manifest, "run": run}[c_]()
