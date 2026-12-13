"""Helper for shared_bias.py: per block, mean forecast share per item and option (ragged items padded) and observed shares."""
import numpy as np
def load(blk):
    if blk in ("v333", "v344"):
        if blk == "v344": import gss_v344 as v4; g = v4.g
        else: import gss_v333 as g
        z = np.load(g.W / "forecasts.npz"); t = g.test_inputs(); d24, _ = g.load([2024]); d24 = d24.set_index("id").loc[t.id.to_numpy()]
        items = g.TARGETS; K = [len(g.Q[v][1]) for v in items]; Yraw = [d24[v].to_numpy() for v in items]; models = list(g.MODELS)
    elif blk == "v346":
        import gss_v346 as b
        z = np.load(b.W / "forecasts.npz"); yt = b.test_targets(); items = b.ITEMS; K = [len(b.Q[v][1]) for v in items]; Yraw = [yt[v].to_numpy() for v in items]; models = list(b.MODELS)
    elif blk in ("v351", "v352"):
        M = __import__("gss_v351" if blk == "v351" else "gss_v352"); b = M.b
        z = np.load(b.W / "forecasts.npz"); yt = b.test_targets(); items = b.ITEMS; K = [len(b.Q[v][1]) for v in items]; Yraw = [yt[v].to_numpy() for v in items]; models = list(b.MODELS)
    elif blk == "v341":
        import anes_v341 as a
        z = np.load(a.W / "forecasts.npz"); yt = a.test_targets(); items = list(a.TARGETS); K = [len(o) for _, o in a.TARGETS.values()]; Yraw = [yt[v].to_numpy() for v in items]; models = list(a.NINE)
    else:
        import anes_v353 as M
        z = np.load(M.W / "forecasts.npz"); yt = M.test_targets(); items = M.ITEMS; K = [len(M.Q[v][1]) for v in items]; Yraw = [yt[v].to_numpy() for v in items]; models = list(M.MODELS)
    Ms = {m: [] for m in models}; H = []
    for j in range(len(items)):
        y = np.asarray(Yraw[j], float); ok = np.isfinite(y) & (np.nan_to_num(y) >= 1); oh = np.eye(K[j])[y[ok].astype(int) - 1]; H.extend(oh.mean(0))
        for m in models: Ms[m].extend(z[f"{m}|{j}"].astype(float)[ok].mean(0))
    return {m: np.array(v) for m, v in Ms.items()}, np.array(H), models
