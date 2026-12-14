"""Post hoc (2026-12-14): sharpness as the mechanism of over-dispersion, tested within models. The prompt language changes one model on the
same people and items. For each model and block pair (v356 English vs v357 Spanish; v358 English vs v358 Spanish): change in mean normalised
forecast entropy and change in the person-level calibration slope b (within party x ideology cells). Prediction of the exponent law with a
sharpness mechanism: sharper forecasts (lower entropy) give lower b, so delta_b and delta_entropy correlate positively. Also across models
within each block: corr(entropy, person-level b)."""
import json
import numpy as np
def ent(F): P = np.clip(F, 1e-9, 1); return float((-(P * np.log(P)).sum(1) / np.log(P.shape[1])).mean())
def person_b(Fs, Ys, cell):
    fy = ff = 0.0
    for F, (Y, ok) in zip(Fs, Ys):
        F, Yo, c = F[ok], Y[ok], cell[ok]; cF, cY = np.zeros_like(F), np.zeros_like(Yo)
        for q in np.unique(c): w = c == q; cF[w] = F[w].mean(0); cY[w] = Yo[w].mean(0)
        f, y = F - cF, Yo - cY; fy += (f * y).sum() / len(F); ff += (f * f).sum() / len(F)
    return fy / ff
import anes_v341 as A9; MODELS = list(A9.NINE); res = {}
def load(mod, tag):
    if tag == "v358":
        import gss_v358 as M
        z = np.load("/Users/fufig/Documents/Codex/2026-12-01/b/adaption-handoff/work/gss/v358-forecasts.npz"); t = M.test_inputs(); Y = M.targets(); items, Q = M.ITEMS, M.Q
        get = {lang: (lambda m, j, lang=lang: z[f"{lang}|{m}|{j}"].astype(float)) for lang in ("en", "es")}
    else:
        import gss_v356 as V
        t = V.test_inputs(); Y = V._targets(t.id.to_numpy()); items, Q = V.ITEMS, V.b.Q; n = len(t)
        ze, zs = np.load(V.b.W / "forecasts.npz"), np.load(V.g.ROOT / "work/gss/v357/forecasts.npz")
        get = {"en": lambda m, j: ze[f"{m}|{j}"].astype(float)[:n], "es": lambda m, j: zs[f"{m}|{j}"].astype(float)}
    pid, ide = t.partyid.to_numpy(), t.polviews.to_numpy(); cell = np.where(pid <= 2, 0, np.where(pid >= 4, 2, 1)) * 3 + np.where(ide <= 3, 0, np.where(ide >= 5, 2, 1))
    Ys = []
    for x in items:
        y = Y[x].to_numpy(); ok = np.isfinite(y); K = len(Q[x][1]); OH = np.zeros((len(y), K)); OH[ok] = np.eye(K)[y[ok].astype(int) - 1]; Ys.append((OH, ok))
    return get, Ys, cell, len(items)
for tag in ("v356-v357", "v358"):
    get, Ys, cell, J = load(None, "v358" if tag == "v358" else "v356")
    rows = {}
    for m in MODELS:
        r = {}
        for lang in ("en", "es"):
            Fs = [get[lang](m, j) for j in range(J)]; r[lang] = {"entropy": float(np.mean([ent(F) for F in Fs])), "b": float(person_b(Fs, Ys, cell))}
        rows[m] = r
    de = np.array([rows[m]["es"]["entropy"] - rows[m]["en"]["entropy"] for m in MODELS]); db = np.array([rows[m]["es"]["b"] - rows[m]["en"]["b"] for m in MODELS])
    across = {lang: float(np.corrcoef([rows[m][lang]["entropy"] for m in MODELS], [rows[m][lang]["b"] for m in MODELS])[0, 1]) for lang in ("en", "es")}
    sign = int(np.sum(np.sign(de) == np.sign(db)))
    res[tag] = {"models": rows, "corr_delta": float(np.corrcoef(de, db)[0, 1]), "same_sign": sign, "across_models_corr": across}
    print(tag, "| within-model corr(d entropy, d b)", round(res[tag]["corr_delta"], 2), "| same sign", sign, "/ 9 | across models corr(entropy, b):", {k: round(v, 2) for k, v in across.items()})
    for m in MODELS: print(f"   {m[:28]:28s} d_entropy {rows[m]['es']['entropy'] - rows[m]['en']['entropy']:+.3f}  d_b {rows[m]['es']['b'] - rows[m]['en']['b']:+.3f}")
json.dump(res, open("sharpness-within.json", "w"), indent=1)
