"""Post hoc (2026-12-14): is the model x item-option matrix of level errors (mu_F - mu_Y) low rank? Per block: share of the (uncentred)
Frobenius norm captured by the best rank-1 approximation (item 'difficulty' u times model 'susceptibility' v), the same for the
column-centred matrix (removing the common item error), and a split-half check (fit u on half the models, predict the other half's errors
up to a scalar). Blocks: v355 (ANES), v356, v357es, v358 en, v358 es (GSS)."""
import json
import numpy as np
def errs(get_F, items_Y, models):
    E = []
    for m in models:
        row = []
        for j, Y in enumerate(items_Y): F = get_F(m, j); ok = Y[1]; row.extend(F[ok].mean(0) - Y[0][ok].mean(0))
        E.append(row)
    return np.array(E)
def analyse(E):
    U, s, Vt = np.linalg.svd(E, full_matrices=False); r1 = float(s[0] ** 2 / (s ** 2).sum())
    Ec = E - E.mean(0); sc = np.linalg.svd(Ec, compute_uv=False); r1c = float(sc[0] ** 2 / (sc ** 2).sum())
    rng = np.random.default_rng(0); sh = []
    for _ in range(200):
        p = rng.permutation(len(E)); a, b = p[: len(E) // 2], p[len(E) // 2:]; u = E[a].mean(0)
        for i in b: k = E[i] @ u / (u @ u); sh.append(1 - ((E[i] - k * u) ** 2).sum() / (E[i] ** 2).sum())
    return {"rank1_share": r1, "rank1_share_centred": r1c, "split_half_r2": float(np.mean(sh)), "singular_share": (s ** 2 / (s ** 2).sum())[:3].tolist()}
out = {}
import anes_v341 as A9; MODELS = list(A9.NINE)
# v358 en / es
import gss_v358 as M
z = np.load("/Users/fufig/Documents/Codex/2026-12-01/b/adaption-handoff/work/gss/v358-forecasts.npz"); Y = M.targets(); K = [len(M.Q[x][1]) for x in M.ITEMS]
IY = []
for j, x in enumerate(M.ITEMS):
    y = Y[x].to_numpy(); ok = np.isfinite(y); OH = np.zeros((len(y), K[j])); OH[ok] = np.eye(K[j])[y[ok].astype(int) - 1]; IY.append((OH, ok))
for lang in ("en", "es"):
    out[f"v358{lang}"] = analyse(errs(lambda m, j: z[f"{lang}|{m}|{j}"].astype(float), IY, MODELS))
for k, v in out.items(): print(k, {q: (round(w, 3) if isinstance(w, float) else [round(x, 3) for x in w]) for q, w in v.items()})
json.dump(out, open("lowrank-errors.json", "w"), indent=1)
# loadings (model susceptibility) vs gamma and entropy; and family size vs gamma
fr = json.load(open("v358b-frozen-gamma.json"))["models"]; hl = json.load(open("hidden-laws.json"))["sharpness"]["entropy"]
for lang in ("en", "es"):
    E = errs(lambda m, j: z[f"{lang}|{m}|{j}"].astype(float), IY, MODELS); U, s, Vt = np.linalg.svd(E, full_matrices=False); load = U[:, 0] * s[0] * np.sign(Vt[0].sum())
    g = np.array([fr[m]["gamma"] for m in MODELS]); e = np.array([hl[m] for m in MODELS])
    out[f"v358{lang}"]["loading_vs_gamma_r"] = float(np.corrcoef(np.abs(load), g)[0, 1]); out[f"v358{lang}"]["loading_vs_entropy_r"] = float(np.corrcoef(np.abs(load), e)[0, 1])
    out[f"v358{lang}"]["loadings"] = dict(zip(MODELS, np.abs(load).round(3).tolist()))
    print(lang, "|loading| vs gamma r", round(out[f"v358{lang}"]["loading_vs_gamma_r"], 2), "vs entropy r", round(out[f"v358{lang}"]["loading_vs_entropy_r"], 2))
fam = [("qwen3.5-397b", "qwen3.8-27b"), ("glm-5.2", "glm-5.3-flash"), ("qwen-SEA-LION-v5-397b-a17b-plus", "nemotron-SEA-LION-v4.8-120b-a12b"), ("gemma-4-31b-it", "gemma-4-26b-a4b-it")]
out["size_gamma"] = [(a, b, fr[a]["gamma"], fr[b]["gamma"]) for a, b in fam]; print("size: larger lower gamma in", sum(fr[a]["gamma"] < fr[b]["gamma"] for a, b in fam), "of 4")
json.dump(out, open("lowrank-errors.json", "w"), indent=1)
