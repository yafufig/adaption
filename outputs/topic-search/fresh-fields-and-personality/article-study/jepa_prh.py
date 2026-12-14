"""v3.61c (registered): Platonic test of text JEPAs on persons. Usage: jepa_prh.py embed CKPT_DIR... (local, after training) | run
Readers' embeddings of the 800 v3.61 test persona texts; references from the sealed v3.61 answers and forecasts (after the manifest)."""
import json, sys, hashlib
import numpy as np
import anes_v361 as M
a = M.a; W = M.W; OUT = a.HERE / "anes-v361c-results.json"
TEXT = lambda r: "Description of one adult in the 2024 American National Election Studies:\n" + a.persona_text(r)
ARMS = ("J-good", "J-bad", "NTP")
def embed(ckpts):
    sys.path.insert(0, str(a.ROOT / "work/prh-proof")); from prh.features import embed_texts
    lines = [TEXT(r).split("\n") for _, r in M.test_inputs().iterrows()]; flat = [l for ls in lines for l in ls]; idx = np.cumsum([0] + [len(ls) for ls in lines])
    for arm, ck in zip(ARMS, ckpts):
        F = embed_texts(ck, flat).numpy(); E = np.stack([F[idx[i]:idx[i + 1]].mean(0) for i in range(len(lines))])   # v3.61d: mean of line embeddings
        np.save(W / f"prh-{arm}.npy", E); print(arm, E.shape, hashlib.sha256(E.tobytes()).hexdigest()[:12])
def mknn(A, B, k=10):
    def nn(X):
        X = X / np.linalg.norm(X, axis=1, keepdims=True); S = X @ X.T; np.fill_diagonal(S, -np.inf); return np.argsort(-S, 1)[:, :k]
    na, nb = nn(A), nn(B); return float(np.mean([len(set(x) & set(y)) / k for x, y in zip(na, nb)]))
def run():
    assert not OUT.exists(), "single run"; man = json.loads(M.MAN.read_text()); z = np.load(W / "forecasts.npz")
    t = M.test_inputs(); yt = M.test_targets(); J = len(M.ITEMS); K = [len(M.Q[v][1]) for v in M.ITEMS]; tested = [m for m in M.MODELS if man["gate"][m]["passed"]]
    y = [yt[v].to_numpy() for v in M.ITEMS]; allok = np.all([~np.isnan(v) for v in y], 0)
    OH = [np.eye(K[j])[np.nan_to_num(y[j], nan=1).astype(int) - 1] for j in range(J)]
    dev = lambda Fs: np.hstack([Fs[j][allok] - Fs[j][allok].mean(0) for j in range(J)])
    c = a.cohort(); ct = M.cohort_targets(); Xc, Xt = a.onehot(c), a.onehot(t); COH = []
    for j, v in enumerate(M.ITEMS):
        yy = ct[v].to_numpy(); w = ~np.isnan(yy); COH.append(np.asarray(a.coh_fit(Xc[w], yy[w].astype(int), Xt, K[j])[0], float))
    R = {"answers": dev(OH), "COH": dev(COH)}; L = {m: dev([z[f"{m}|{j}"].astype(float) for j in range(J)]) for m in tested}; R["LLM consensus"] = np.mean(list(L.values()), 0)
    E = {arm: np.load(W / f"prh-{arm}.npy")[allok] for arm in ARMS}
    for e in ("bge", "qwen2b"): E[e] = np.load(W / f"jepa-{e}.npz")["test"][allok]
    n = int(allok.sum()); rng = np.random.default_rng(6162); subs = [np.sort(rng.choice(n, int(.8 * n), replace=False)) for _ in range(1000)]
    def boot(f): v = [f(s) for s in subs]; return float(f(np.arange(n))), np.quantile(v, [.025, .975]).tolist()
    tab = {r: {ref: boot(lambda s, r=r, ref=ref: mknn(E[r][s], R[ref][s]))[0] for ref in R} for r in E}
    tab.update({m: {ref: mknn(L[m], R[ref]) for ref in ("answers", "COH")} for m in tested})
    d117 = boot(lambda s: mknn(E["J-good"][s], R["answers"][s]) - mknn(E["NTP"][s], R["answers"][s]))
    d118 = boot(lambda s: mknn(E["J-good"][s], R["answers"][s]) - mknn(E["J-bad"][s], R["answers"][s]))
    con = lambda r, s: mknn(E[r][s], R["answers"][s]) - mknn(E[r][s], R["LLM consensus"][s])
    d119 = boot(lambda s: con("J-good", s) - con("NTP", s))
    H = {"H117": {"diff": d117, "confirmed": d117[1][0] > 0}, "H118": {"diff": d118, "confirmed": d118[1][0] > 0}, "H119": {"diff": d119, "confirmed": d119[1][0] > 0},
         "H120": {"per_reader": {r: [tab[r]["LLM consensus"], tab[r]["answers"]] for r in E}, "confirmed": all(tab[r]["LLM consensus"] > tab[r]["answers"] for r in E)}}
    pair = {f"{x}~{y_}": mknn(E[x], E[y_]) for i, x in enumerate(E) for y_ in list(E)[i + 1:]}
    o = {"plan": "v3.61c", "status": "pre-registered, single run", "n": n, "chance": 10 / (n - 1), "mknn": tab, "reader_pairs": pair, "hypotheses": H}
    json.dump(o, open(OUT, "x"), indent=1, default=float); print(json.dumps(tab, indent=1)); print(json.dumps(pair)); [print(k, v) for k, v in H.items()]
if __name__ == "__main__":
    embed(sys.argv[2:]) if sys.argv[1] == "embed" else run()
