"""Post hoc on the sealed v3.52 data (2026-12-12), prompted by a second adversarial review. The registered 'level-corrected N*' is a crossover
point (the N at which a regression on N people overtakes the model corrected with the same N people). Here we report the ADDED worth:
for a researcher holding N respondents, N'(N) = the cohort size at which the rival curve reaches the Brier score of the model corrected with those
N people; added worth = N'(N) - N. The rival curve is an envelope (per N, the best of): the persona logit of the registered analysis, a logit on
party x ideology only, and the N-person marginals. Also reported: the share of subsamples in which the corrected model beats the best rival on the
same N people. Point estimates; 40 subsamples per size."""
import json
import numpy as np
from sklearn.linear_model import LogisticRegression
import gss_v352 as v
b, g = v.b, v.g
c = b.cohort(); t = v.test_inputs(); yt = b.test_targets(); z = np.load(b.W / "forecasts.npz"); Xc, Xt = g.onehot(c), g.onehot(t)
J = range(len(b.ITEMS)); K = [len(b.Q[x][1]) for x in b.ITEMS]; ok = [yt[x].notna().to_numpy() for x in b.ITEMS]
OH = [np.eye(K[j])[np.nan_to_num(yt[x].to_numpy(), nan=1).astype(int) - 1] for j, x in enumerate(b.ITEMS)]; ycol = [c[x].to_numpy() for x in b.ITEMS]
def pi(df):
    p = df.partyid.to_numpy(); i = df.polviews.to_numpy(); pg = np.where(p <= 2, 0, np.where((p >= 4) & (p <= 6), 2, 1)); ig = np.where(i <= 3, 0, np.where(i == 4, 1, 2))
    return np.eye(9)[pg * 3 + ig]
Pc, Pt = pi(c), pi(t)
def ind(P): return float(np.mean([np.square(P[j][ok[j]] - OH[j][ok[j]]).sum(1).mean() for j in J]))
def shift(P, lev):
    out = []
    for j in J:
        q = np.clip(P[j] + (lev[j] - P[j][ok[j]].mean(0)), 1e-6, None); out.append(q / q.sum(1, keepdims=True))
    return out
MODELS = (*b.MODELS, "ensemble9"); MP = {m: [z[f"{m}|{j}"].astype(float) for j in J] for m in MODELS}
GRID = (20, 50, 100, 200, 400, 800, 1600, 3200); rng = np.random.default_rng(8383); env = {}; fam = {}; hyb = {m: {} for m in MODELS}; win = {m: {} for m in MODELS}
for N in GRID:
    L = {"logit": [], "partyideo": [], "marg": []}; H = {m: [] for m in MODELS}
    for s in range(40):
        ix = rng.choice(len(c), N, replace=False); P1, P2, P3, lev = [], [], [], []
        for j in J:
            sub = ix[ycol[j][ix] == ycol[j][ix]]; y = ycol[j][sub].astype(int); lv = np.bincount(y, minlength=K[j] + 1)[1:] / max(len(y), 1); lev.append(lv); m_ = np.tile(lv, (len(t), 1)); P3.append(m_)
            if len(np.unique(y)) < 2: P1.append(m_); P2.append(m_); continue
            try: P1.append(g.coh_fit(Xc[sub], y, Xt, K[j], Cs=(0.03, 0.1, 0.3, 1.0))[0])
            except ValueError: P1.append(m_)
            best, bl = m_, None
            for C in (0.1, 0.3, 1.0):
                lr = LogisticRegression(C=C, max_iter=2000).fit(Pc[sub], y); q = np.full((len(t), K[j]), 1e-9); q[:, lr.classes_ - 1] = lr.predict_proba(Pt); q /= q.sum(1, keepdims=True)
                # choose C by in-sample-free rule: 5-fold CV log loss on the N people
                f = np.arange(len(sub)) % 5; ll = 0
                for k in range(5):
                    tr, te = f != k, f == k
                    if len(np.unique(y[tr])) < 2 or te.sum() == 0: ll = np.inf; break
                    l2 = LogisticRegression(C=C, max_iter=2000).fit(Pc[sub][tr], y[tr]); pp = np.full((te.sum(), K[j]), 1e-9); pp[:, l2.classes_ - 1] = l2.predict_proba(Pc[sub][te]); pp /= pp.sum(1, keepdims=True)
                    ll -= np.log(pp[np.arange(te.sum()), y[te] - 1]).sum()
                if bl is None or ll < bl: best, bl = q, ll
            P2.append(best)
        r = {"logit": ind(P1), "partyideo": ind(P2), "marg": ind(P3)}
        for k in L: L[k].append(r[k])
        bestr = min(r.values())
        for m in MODELS:
            h = ind(shift(MP[m], lev)); H[m].append(h); win[m].setdefault(N, []).append(h < bestr)
    fam[N] = {k: float(np.mean(x)) for k, x in L.items()}; env[N] = min(fam[N].values())
    for m in MODELS: hyb[m][N] = float(np.mean(H[m]))
    print(N, fam[N], flush=True)
def inv(e):
    Ns = sorted(env); B = [env[n] for n in Ns]
    if e >= B[0]: return 20.0
    for (n0, b0), (n1, b1) in zip(zip(Ns, B), zip(Ns[1:], B[1:])):
        if b1 <= e <= b0 and b0 > b1: return float(np.exp(np.log(n0) + (np.log(n1) - np.log(n0)) * (b0 - e) / (b0 - b1)))
    return float(Ns[-1])
res = {"note": __doc__, "rival_family": fam, "envelope": env, "models": {}}
for m in MODELS:
    res["models"][m] = {str(N): {"N_prime": inv(hyb[m][N]), "added": inv(hyb[m][N]) - N, "share_subsamples_model_wins": float(np.mean(win[m][N]))} for N in (50, 100, 200)}
json.dump(res, open("v352-added-worth.json", "w"), indent=1, default=float)
for m, r in res["models"].items(): print(f"{m:34s}", {N: (round(x["N_prime"]), round(x["share_subsamples_model_wins"], 2)) for N, x in r.items()})
