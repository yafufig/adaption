"""Post hoc (2026-12-14): do level errors converge with scale, as the Platonic Representation Hypothesis would suggest for representations?
For each block, residual item-option level errors (after removing each model's linear fit on the observed shares) and their pairwise
correlation within the four larger models of each family (Qwen3.5-397B, GLM-5.2, Qwen-SEA-LION-397B, Gemma-4-31B) and within the four smaller
ones (Qwen3.8-27B, GLM-5.3-Flash, Nemotron-SEA-LION-120B, Gemma-4-26B); and the correlation of each model's errors with the mean error of
all other models against its size class. Blocks with sealed forecasts available locally: v3.55 (ANES), v3.56, v3.58 en and es (GSS)."""
import json
import numpy as np
BIG = ["qwen3.5-397b", "glm-5.2", "qwen-SEA-LION-v5-397b-a17b-plus", "gemma-4-31b-it"]; SMALL = ["qwen3.8-27b", "glm-5.3-flash", "nemotron-SEA-LION-v4.8-120b-a12b", "gemma-4-26b-a4b-it"]
def errs(get, items):
    E = {}; dy = []
    for j, (Y, ok, K) in enumerate(items): dy.extend(Y[ok].mean(0) - 1 / K)
    dy = np.array(dy)
    for m in BIG + SMALL:
        r = []
        for j, (Y, ok, K) in enumerate(items): r.extend(get(m, j)[ok].mean(0) - Y[ok].mean(0))
        r = np.array(r); s = np.polyfit(dy, r, 1); E[m] = r - np.polyval(s, dy)
    return E
def pw(E, S): return float(np.mean([np.corrcoef(E[a], E[b])[0, 1] for i, a in enumerate(S) for b in S[i + 1:]]))
out = {}
import gss_v358 as M
z = np.load("/Users/fufig/Documents/Codex/2026-12-01/b/adaption-handoff/work/gss/v358-forecasts.npz"); Y = M.targets(); items = []
for x in M.ITEMS:
    y = Y[x].to_numpy(); ok = np.isfinite(y); K = len(M.Q[x][1]); OH = np.zeros((len(y), K)); OH[ok] = np.eye(K)[y[ok].astype(int) - 1]; items.append((OH, ok, K))
for lang in ("en", "es"):
    E = errs(lambda m, j: z[f"{lang}|{m}|{j}"].astype(float), items); out[f"v358{lang}"] = {"big": pw(E, BIG), "small": pw(E, SMALL), "cross": float(np.mean([np.corrcoef(E[a], E[b])[0, 1] for a in BIG for b in SMALL]))}
for k, v in out.items(): print(k, {q: round(w, 3) for q, w in v.items()})
json.dump(out, open("platonic-errors.json", "w"), indent=1)
# v3.56 (GSS) and v3.55 (ANES) in separate processes to avoid module clashes
import subprocess, sys
code = {"v356": "import gss_v356 as V; t=V.test_inputs(); Y=V._targets(t.id.to_numpy()); z=np.load(V.b.W/'forecasts.npz'); n=len(t); IT=[(x, len(V.b.Q[x][1])) for x in V.ITEMS]; get=lambda m,j: z[f'{m}|{j}'].astype(float)[:n]",
        "v355": "import anes_v355 as V; Y=V.test_targets(); z=np.load(V.W/'forecasts.npz'); IT=[(x, len(V.Q[x][1])) for x in V.ITEMS]; get=lambda m,j: z[f'{m}|{j}'].astype(float)"}
for blk, c in code.items():
    if blk in out: continue
    src = open(__file__).read().split("out = {}")[0] + "out = {}\n" + c + "\nitems=[]\nfor x,K in IT:\n    y=Y[x].to_numpy(); ok=np.isfinite(y); OH=np.zeros((len(y),K)); OH[ok]=np.eye(K)[y[ok].astype(int)-1]; items.append((OH,ok,K))\nE=errs(get,items); print('RES', json.dumps({'big':pw(E,BIG),'small':pw(E,SMALL),'cross':float(np.mean([np.corrcoef(E[a],E[b])[0,1] for a in BIG for b in SMALL]))}))\n"
    r = subprocess.run([sys.executable, "-W", "ignore", "-c", src], capture_output=True, text=True, env={"OMP_NUM_THREADS": "1", "PATH": "/usr/bin:/bin"})
    line = [l for l in r.stdout.splitlines() if l.startswith("RES")]
    if line: out[blk] = json.loads(line[0][4:]); print(blk, {q: round(w, 3) for q, w in out[blk].items()})
    else: print(blk, "failed", r.stderr[-300:])
json.dump(out, open("platonic-errors.json", "w"), indent=1)
