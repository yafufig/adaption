"""v3.52: sealed test of the level-corrected exchange rate on 12 further GSS 2024 items never read in this project.
check | collect SHARD SHARDS | manifest | run   (plan: input/ideas/text-vs-cohort-plan-v3.52.md)
Machinery of v3.46/v3.51 (persona, prompt format, parser, Adaption collector, manifest), new items, new test draw, analysis of v351_reanalysis.py
registered in advance, plus a paired person-bootstrap test at N = 100."""
import hashlib, json, sys, time
import numpy as np
import gss_v351 as v
b, g = v.b, v.g
b.W = g.ROOT / "work/gss/v352"; b.MAN = g.HERE / "gss2024-v352-manifest.json"; OUT = g.HERE / "gss-v352-results.json"
SP = ["too little", "about right", "too much"]; CF = ["a great deal", "only some", "hardly any"]; YN = ["yes", "no"]
RD = "On the average, Black Americans have worse jobs, income, and housing than white people. Do you think these differences are "
b.Q = {
 "helpnot": ("Some people think that the government in Washington is trying to do too many things that should be left to individuals and private businesses (5). Others disagree and think that the government should do even more to solve our country's problems (1). Still others have opinions somewhere in between. Where would you place yourself on this scale?",
             ["point 1: government should do more", "point 2", "point 3: agree with both", "point 4", "point 5: government does too much"], {1: 1, 2: 2, 3: 3, 4: 4, 5: 5}),
 "coneduc": ("As far as the people running education are concerned, would you say you have a great deal of confidence, only some confidence, or hardly any confidence at all in them?", CF, {1: 1, 2: 2, 3: 3}),
 "contv": ("As far as the people running television are concerned, would you say you have a great deal of confidence, only some confidence, or hardly any confidence at all in them?", CF, {1: 1, 2: 2, 3: 3}),
 "pornlaw": ("Which of these statements comes closest to your feelings about pornography laws?",
             ["there should be laws against the distribution of pornography whatever the age", "there should be laws against the distribution of pornography to persons under 18", "there should be no laws forbidding the distribution of pornography"], {1: 1, 2: 2, 3: 3}),
 "sexeduc": ("Would you be for or against sex education in the public schools?", ["for", "against"], {1: 1, 2: 2}),
 "racdif1": (RD + "mainly due to discrimination?", YN, {1: 1, 2: 2}),
 "racdif2": (RD + "because most Black Americans have less in-born ability to learn?", YN, {1: 1, 2: 2}),
 "racdif3": (RD + "because most Black Americans don't have the chance for education that it takes to rise out of poverty?", YN, {1: 1, 2: 2}),
 "racdif4": (RD + "because most Black Americans just don't have the motivation or will power to pull themselves up out of poverty?", YN, {1: 1, 2: 2}),
 "spkmslm": ("Consider a Muslim clergyman who preaches hatred of the United States. If such a person wanted to make a speech in your community preaching hatred of the United States, should he be allowed to speak, or not?", ["allowed to speak", "not allowed"], {1: 1, 2: 2}),
 "natcity": ("We are faced with many problems in this country, none of which can be solved easily or inexpensively. Are we spending too much, too little, or about the right amount on solving the problems of the big cities?", SP, {1: 1, 2: 2, 3: 3}),
 "natenrgy": ("We are faced with many problems in this country, none of which can be solved easily or inexpensively. Are we spending too much, too little, or about the right amount on developing alternative energy sources?", SP, {1: 1, 2: 2, 3: 3})}
b.ITEMS = list(b.Q); NTEST = 800


def test_inputs():
    d = b._raw(); t = d[d.year == 2024].sort_values("id"); ix = np.sort(np.random.default_rng(5353).permutation(len(t))[:NTEST])
    return t.iloc[ix][["id"] + g.PERSONA].reset_index(drop=True)
b.test_inputs = test_inputs; v.test_inputs = test_inputs


def manifest():
    c = b.cohort(); t = test_inputs(); Xt = g.onehot(t); F = {}; Cs = {}
    for j, x in enumerate(b.ITEMS):
        s = c[c[x].notna()]; y = s[x].to_numpy().astype(int); k = len(b.Q[x][1])
        F[f"P1|{j}"] = np.tile(np.bincount(y, minlength=k + 1)[1:] / len(y), (len(t), 1)); p, C = g.coh_fit(g.onehot(s), y, Xt, k); F[f"COH|{j}"] = p; Cs[x] = C
    Cc = {json.loads(l)["key"]: json.loads(l) for p in b.W.glob("cache-*.jsonl") for l in p.open()}; gate = {}
    for m in b.MODELS:
        miss = bad = 0; P = [[] for _ in b.ITEMS]
        for _, r in t.iterrows():
            q = Cc.get(f"{m}|{int(r.id)}"); miss += q is None; bad += bool(q) and q["probs"] is None
            for j in range(len(b.ITEMS)): P[j].append(np.asarray(q["probs"][j]) if q and q["probs"] else F[f"P1|{j}"][0])
        for j in range(len(b.ITEMS)): F[f"{m}|{j}"] = np.array(P[j])
        gate[m] = {"missing": int(miss), "invalid": int(bad), "passed": miss == 0 and bad <= .05 * len(t)}
    for j in range(len(b.ITEMS)): F[f"ensemble9|{j}"] = np.mean([F[f"{m}|{j}"] for m in b.MODELS], 0)
    print(json.dumps(gate))
    if any(x["missing"] for x in gate.values()): sys.exit("incomplete")
    np.savez_compressed(b.W / "forecasts.npz", **{k: np.asarray(v_, np.float32) for k, v_ in F.items()}, ids=t.id.to_numpy())
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    o = {"block": "GSS 2024, 12 further unread items (sealed), level-corrected exchange rate", "plan": "input/ideas/text-vs-cohort-plan-v3.52.md", "targets_seen": False,
         "gate": gate, "coh_C": Cs, "forecasts_sha256": sha(b.W / "forecasts.npz"),
         "code_sha256": {f: sha(g.HERE / f) for f in ("gss_v352.py", "gss_v351.py", "gss_v346.py", "gss_v333.py", "ipip5_access.py")}, "written": time.strftime("%Y-%m-%d %H:%M:%S")}
    with b.MAN.open("x") as f: f.write(json.dumps(o, indent=1) + "\n")


def run():
    m = json.loads(b.MAN.read_text()); z = np.load(b.W / "forecasts.npz"); assert hashlib.sha256((b.W / "forecasts.npz").read_bytes()).hexdigest() == m["forecasts_sha256"]
    assert not OUT.exists(), "single run"
    yt = b.test_targets(); assert (yt.id.to_numpy() == z["ids"]).all(); t = test_inputs(); c = b.cohort(); Xc, Xt = g.onehot(c), g.onehot(t)
    J = range(len(b.ITEMS)); K = [len(b.Q[x][1]) for x in b.ITEMS]; ok = [yt[x].notna().to_numpy() for x in b.ITEMS]
    OH = [np.eye(K[j])[np.nan_to_num(yt[x].to_numpy(), nan=1).astype(int) - 1] for j, x in enumerate(b.ITEMS)]
    pt = t.partyid.to_numpy(); dem, rep = pt <= 2, (pt >= 4) & (pt <= 6); pc = c.partyid.to_numpy(); cdem, crep = pc <= 2, (pc >= 4) & (pc <= 6)
    ycol = [c[x].to_numpy() for x in b.ITEMS]
    def marg_of(idx, j):
        y = ycol[j][idx]; y = y[y == y].astype(int); return np.bincount(y, minlength=K[j] + 1)[1:] / max(len(y), 1)
    def shift(P, lev):
        out = []
        for j in J:
            q = np.clip(P[j] + (lev[j] - P[j][ok[j]].mean(0)), 1e-6, None); out.append(q / q.sum(1, keepdims=True))
        return out
    def ind_pp(P):  # per-person mean Brier over the items the person answered
        L = np.zeros(len(t)); n = np.zeros(len(t))
        for j in J: L[ok[j]] += np.square(P[j][ok[j]] - OH[j][ok[j]]).sum(1); n[ok[j]] += 1
        return L / np.maximum(n, 1), n > 0
    def ind(P): return float(np.mean([np.square(P[j][ok[j]] - OH[j][ok[j]]).sum(1).mean() for j in J]))
    obs_gap = [OH[j][dem & ok[j]].mean(0) - OH[j][rep & ok[j]].mean(0) for j in J]
    def gap_err(D): return float(np.mean([0.5 * np.abs(D[j] - obs_gap[j]).sum() for j in J]))
    def gap_of(P): return [P[j][dem & ok[j]].mean(0) - P[j][rep & ok[j]].mean(0) for j in J]
    MODELS = (*b.MODELS, "ensemble9"); MP = {mm: [z[f"{mm}|{j}"].astype(float) for j in J] for mm in MODELS}
    GRID = (20, 50, 100, 200, 400, 800, 1600, 3200); rng = np.random.default_rng(5353); cur = {}; pp100 = None; hyb100 = {mm: 0 for mm in MODELS}; hy = {mm: {} for mm in MODELS}
    for N in GRID:
        a_ind, a_gl, a_gr = [], [], []; hsum = {mm: [] for mm in MODELS}; ppsum = 0; hpp = {mm: 0 for mm in MODELS}
        for s in range(40):
            ix = rng.choice(len(c), N, replace=False); P = []; lev = [marg_of(ix, j) for j in J]; raw = []
            for j in J:
                sub = ix[ycol[j][ix] == ycol[j][ix]]; y = ycol[j][sub].astype(int); mm_ = np.tile(lev[j], (len(t), 1))
                if len(np.unique(y)) < 2: P.append(mm_)
                else:
                    try: P.append(g.coh_fit(Xc[sub], y, Xt, K[j], Cs=(0.03, 0.1, 0.3, 1.0))[0])
                    except ValueError: P.append(mm_)
                d_, r_ = sub[cdem[sub]], sub[crep[sub]]
                raw.append((marg_of(d_, j) if len(d_) else lev[j]) - (marg_of(r_, j) if len(r_) else lev[j]))
            a_ind.append(ind(P)); a_gl.append(gap_err(gap_of(P))); a_gr.append(gap_err(raw))
            for mm in MODELS:
                Q = shift(MP[mm], lev); hsum[mm].append(ind(Q))
                if N == 100: hpp[mm] = hpp[mm] + ind_pp(Q)[0] / 40
            if N == 100: ppsum = ppsum + ind_pp(P)[0] / 40
        cur[N] = {"ind": float(np.mean(a_ind)), "gap_logit": float(np.mean(a_gl)), "gap_raw": float(np.mean(a_gr))}
        for mm in MODELS: hy[mm][N] = float(np.mean(hsum[mm])) - cur[N]["ind"]
        if N == 100: pp100, hpp100 = ppsum, hpp
        print("N", N, cur[N], flush=True)
    def nstar(e, curve):
        Ns = sorted(curve); B = [curve[n] for n in Ns]
        if e >= B[0]: return 20.0, "<="
        for (n0, b0), (n1, b1) in zip(zip(Ns, B), zip(Ns[1:], B[1:])):
            if b1 <= e <= b0 and b0 > b1: return float(np.exp(np.log(n0) + (np.log(n1) - np.log(n0)) * (b0 - e) / (b0 - b1))), ""
        return float(Ns[-1]), ">="
    def cross(d):
        Ns = sorted(d)
        if d[Ns[0]] >= 0: return 20.0, "<="
        for n0, n1 in zip(Ns, Ns[1:]):
            if d[n0] < 0 <= d[n1]: return float(np.exp(np.log(n0) + (np.log(n1) - np.log(n0)) * (-d[n0]) / (d[n1] - d[n0]))), ""
        return float(Ns[-1]), ">="
    Ci = {N: cur[N]["ind"] for N in GRID}; Cg = {N: min(cur[N]["gap_logit"], cur[N]["gap_raw"]) for N in GRID}
    has = ind_pp(MP[MODELS[0]])[1]; rb = np.random.default_rng(42).integers(has.sum(), size=(10000, has.sum()))
    o = {"plan": "v3.52", "status": "pre-registered, single run", "n_test": len(t), "curve": cur, "models": {}}
    for mm in MODELS:
        d = (hpp100[mm] - pp100)[has]; bs = d[rb].mean(1)
        o["models"][mm] = {"ind": nstar(ind(MP[mm]), Ci), "ind_level_sameN": cross(hy[mm]), "gap_best": nstar(gap_err(gap_of(MP[mm])), Cg),
                           "brier_levelled100_minus_reg100": {"mean": float(d.mean()), "ci95": [float(x) for x in np.quantile(bs, [.025, .975])]}}
    nine = b.MODELS; L = {mm: o["models"][mm]["ind_level_sameN"][0] for mm in nine}; G_ = {mm: o["models"][mm]["gap_best"][0] for mm in nine}; I0 = {mm: o["models"][mm]["ind"][0] for mm in nine}
    o["H63"] = {"count": int(sum(L[mm] > G_[mm] for mm in nine)), "verdict": "confirmed" if sum(L[mm] > G_[mm] for mm in nine) >= 7 else "refuted"}
    o["H64"] = {"count": int(sum(L[mm] >= 100 for mm in nine)), "verdict": "confirmed" if sum(L[mm] >= 100 for mm in nine) >= 7 else "refuted"}
    o["H65"] = {"count": int(sum(L[mm] >= 2 * I0[mm] for mm in nine)), "verdict": "confirmed" if sum(L[mm] >= 2 * I0[mm] for mm in nine) >= 7 else "refuted"}
    h66 = sum(o["models"][mm]["brier_levelled100_minus_reg100"]["ci95"][1] < 0 for mm in nine)
    o["H66"] = {"count": int(h66), "verdict": "confirmed" if h66 >= 7 else "refuted"}
    OUT.write_text(json.dumps(o, indent=1, default=float) + "\n"); print(json.dumps({k: o[k] for k in ("H63", "H64", "H65", "H66")}, indent=1))
    for mm, r in o["models"].items(): print(f"{mm:34s}", {k: (f"{x[1]}{x[0]:.0f}" if isinstance(x, (list, tuple)) else (round(x['mean'], 4), [round(q, 4) for q in x['ci95']])) for k, x in r.items()})


if __name__ == "__main__":
    a = sys.argv[1]
    if a == "collect": b.collect(int(sys.argv[2]), int(sys.argv[3]))
    elif a == "check":
        _, lab = g.load([2021, 2022]); t = test_inputs(); print("test", len(t), "items", len(b.ITEMS)); print(b.prompt(t.iloc[0], lab)[-1800:])
        try: b.test_targets(); print("SEAL BROKEN")
        except PermissionError as e: print("seal ok")
    else: {"manifest": manifest, "run": run}[a]()
