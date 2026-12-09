"""v3.27 (exploratory, open IPIP-4): published table-to-picture encodings, independent vision models, JEPA.
render-check | features MODEL | jepa | analyse"""
import json, sys, time
from pathlib import Path
import numpy as np
import reserve2 as r

W = r.ROOT / "work/v327"; W.mkdir(parents=True, exist_ok=True); S = 224
ENC = ("bars", "digits", "igtd", "deepinsight", "gaf", "star")
MODELS = {"dinov2-s": "facebook/dinov2-small", "dinov2-b": "facebook/dinov2-base", "dinov2-l": "facebook/dinov2-large", "clip-l": "openai/clip-vit-large-patch14",
          "vit-b-in21k": "google/vit-base-patch16-224-in21k", "mae-h": "facebook/vit-mae-huge", "ijepa-h": "facebook/ijepa_vith14_1k", "random-b": None}


def data():
    from adapter_identity_ipip import load_ipip
    train, test, st, hist, *_ = load_ipip(r.ARCH, offset=10800); return train.astype(float), test.astype(float), st, [np.asarray(h[0]) for h in hist]


# ---------------------------------------------------------------- pictures
def igtd_layout(X, seed=0):
    """Item -> cell of a 4 x 5 grid; swaps that lower the squared gap between ranks of item and cell distances."""
    from scipy.stats import rankdata
    n = X.shape[1]; iu = np.triu_indices(n, 1); cell = np.array([(a, b) for a in range(4) for b in range(5)], float)
    def rk(D): M = np.zeros((n, n)); M[iu] = rankdata(D[iu]); return M + M.T
    Z = (X - X.mean(0)) / X.std(0); R = rk(np.sqrt(np.square(Z[:, :, None] - Z[:, None]).sum(0))); Q = rk(np.linalg.norm(cell[:, None] - cell[None], axis=-1))
    g = np.random.default_rng(seed); best = None
    for _ in range(20):
        p = g.permutation(n); c = np.square(R - Q[np.ix_(p, p)]).sum(); imp = True
        while imp:
            imp = False
            for i in range(n):
                for j in range(i + 1, n):
                    q = p.copy(); q[[i, j]] = q[[j, i]]; d = np.square(R - Q[np.ix_(q, q)]).sum()
                    if d < c - 1e-9: p, c, imp = q, d, True
        if best is None or c < best[0]: best = (c, p)
    return best[1]


def deepinsight_layout(X):
    from sklearn.manifold import TSNE
    Z = ((X - X.mean(0)) / X.std(0)).T; P = TSNE(2, perplexity=5, init="pca", random_state=0).fit_transform(Z); P = (P - P.min(0)) / (P.max(0) - P.min(0))
    return (P * (S - 30)).round().astype(int)


def renderer(enc, Xc):
    """Function (20 ratings) -> uint8 image; Xc are the cohort histories."""
    from PIL import Image, ImageDraw, ImageFont
    if enc == "bars":
        def f(v):
            a = np.full((S, S, 3), 255, np.uint8)
            for j, x in enumerate(v): a[S - 12 - int(x * 40):S - 12, 12 + j * 10:19 + j * 10] = (30, 60, 160)
            return a
    elif enc == "digits":
        font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 44); T = {}
        for d in range(1, 6):
            im = Image.new("RGB", (44, 56), "white"); ImageDraw.Draw(im).text((22, 28), str(d), font=font, fill="black", anchor="mm"); T[d] = np.asarray(im)
        def f(v):
            a = np.full((S, S, 3), 255, np.uint8)
            for j, x in enumerate(v): y, z = divmod(j, 5); a[y * 56:y * 56 + 56, 2 + z * 44:46 + z * 44] = T[int(x)]
            return a
    elif enc == "igtd":
        p = igtd_layout(Xc)
        def f(v):
            a = np.full((S, S, 3), 255, np.uint8)
            for j, x in enumerate(v): y, z = divmod(int(p[j]), 5); a[y * 56:y * 56 + 56, 2 + z * 44:46 + z * 44] = int((5 - x) * 60)
            return a
    elif enc == "deepinsight":
        L = deepinsight_layout(Xc)
        def f(v):
            s, c = np.zeros((S, S)), np.zeros((S, S))
            for (y, z), x in zip(L, v): s[y:y + 30, z:z + 30] += (5 - x) * 50; c[y:y + 30, z:z + 30] += 1
            return np.repeat(np.where(c > 0, s / np.maximum(c, 1), 255).astype(np.uint8)[:, :, None], 3, 2)
    elif enc == "gaf":
        def f(v):
            t = (np.asarray(v) - 3) / 2; q = np.sqrt(1 - t**2); a = np.stack([np.outer(t, t) - np.outer(q, q), np.outer(q, t) - np.outer(t, q), np.zeros((20, 20))], -1)
            return np.pad(((a + 1) * 127.5).astype(np.uint8).repeat(11, 0).repeat(11, 1), ((2, 2), (2, 2), (0, 0)))
    else:
        th = np.linspace(0, 2 * np.pi, 20, endpoint=False)
        def f(v):
            im = Image.new("RGB", (S, S), "white"); d = ImageDraw.Draw(im); R = np.asarray(v) * 21; P = [(112 + a * np.sin(t), 112 - a * np.cos(t)) for a, t in zip(R, th)]
            d.polygon(P, fill=(150, 180, 235), outline=(20, 40, 120)); [d.line([(112, 112), q], fill=(20, 40, 120), width=2) for q in P]; return np.asarray(im)
    return f


def render_check():
    from PIL import Image
    train, test, st, H = data(); rows, o = [], {}
    for h, c in enumerate(H):
        X = train[:, c]
        for e in ENC:
            f = renderer(e, X); A = np.stack([f(v) for v in train[:1000, c]]); U = len(np.unique(train[:1000, c], axis=0)); V = len(np.unique(A.reshape(1000, -1), axis=0))
            o[f"{e}|h{h}"] = {"distinct_histories": U, "distinct_pictures": V}; rows.append(np.concatenate(list(A[:4]), 1)) if h == 0 else None
            assert U == V, (e, h, U, V)
    g = np.random.default_rng(1); v = g.integers(1, 6, (4, 20)).astype(float)  # synthetic answers only, so the sheet may be published
    sheet = np.concatenate([np.pad(np.concatenate([renderer(e, train[:, H[0]])(x) for x in v], 1), ((4, 4), (0, 0), (0, 0)), constant_values=128) for e in ENC], 0)
    Image.fromarray(sheet).save(W / "sheet-synthetic.png"); print(json.dumps(o, indent=1))


# ---------------------------------------------------------------- frozen readers
def load(name):
    import torch, transformers as tf
    repo = MODELS[name]; mean, std = (.485, .456, .406), (.229, .224, .225); cls = True; k = {"dtype": torch.float16}
    if name == "random-b": torch.manual_seed(0); m = tf.ViTModel(tf.ViTConfig(), add_pooling_layer=False).half()
    elif name == "clip-l": m = tf.CLIPVisionModel.from_pretrained(repo, use_safetensors=True, **k); mean, std = (.48145466, .4578275, .40821073), (.26862954, .26130258, .27577711)
    elif name == "mae-h": m = tf.ViTModel.from_pretrained(repo, add_pooling_layer=False, **k)
    elif name == "ijepa-h": m = tf.IJepaModel.from_pretrained(repo, use_safetensors=True, add_pooling_layer=False, **k); cls = False
    elif name == "vit-b-in21k": m = tf.ViTModel.from_pretrained(repo, use_safetensors=True, add_pooling_layer=False, **k); mean = std = (.5, .5, .5)
    else: m = tf.Dinov2Model.from_pretrained(repo, use_safetensors=True, **k)
    return m.to("mps").eval(), np.array(mean, np.float32), np.array(std, np.float32), cls


def features(name):
    import torch
    train, test, st, H = data(); A = np.concatenate([train, test]); n = len(train); m, mu, sd, cls = load(name); bs = 64
    mu_t, sd_t = (torch.tensor(v, device="mps").view(1, 3, 1, 1) for v in (mu, sd))
    for e in ENC:
        for h, c in enumerate(H):
            out = W / f"{name}-{e}-h{h}.npz"
            if out.exists(): continue
            t0 = time.time(); f = renderer(e, train[:, c]); C, M, G = [], [], []
            with torch.no_grad():
                for i in range(0, len(A), bs):
                    x = torch.from_numpy(np.stack([f(v) for v in A[i:i + bs, c]])).to("mps").permute(0, 3, 1, 2).float() / 255
                    s = m(pixel_values=((x - mu_t) / sd_t).half()).last_hidden_state.float()
                    if cls: C.append(s[:, 0].cpu().numpy()); s = s[:, 1:]
                    k = int(round(s.shape[1]**.5)); assert k * k == s.shape[1]; q = s.transpose(1, 2).reshape(len(s), -1, k, k)
                    M.append(s.mean(1).cpu().numpy()); G.append(torch.nn.functional.adaptive_avg_pool2d(q.cpu(), 4).flatten(1).numpy())
            G = np.concatenate(G); gm = G[:n].mean(0); Z = G - gm; w, V = np.linalg.eigh(Z[:n] @ Z[:n].T); V, w = V[:, ::-1][:, :512], w[::-1][:512]
            o = {"mean": np.concatenate(M), "grid": Z @ (Z[:n].T @ V / np.sqrt(np.maximum(w, 1e-9)))}
            if cls: o["cls"] = np.concatenate(C)
            assert all(np.isfinite(v).all() for v in o.values()); np.savez(out, **{k: v.astype(np.float32) for k, v in o.items()}); print(name, e, h, round(time.time() - t0), "s", flush=True)


def text():
    import torch, transformers as tf
    train, test, st, H = data(); A = np.concatenate([train, test]); repo = "sentence-transformers/all-mpnet-base-v2"; tok = tf.AutoTokenizer.from_pretrained(repo)
    m = tf.AutoModel.from_pretrained(repo, use_safetensors=True).to("mps").eval(); from adapter_identity_r5 import clean
    for h, c in enumerate(H):
        out = []
        for i in range(0, len(A), 64):
            b = tok(["; ".join(f"{clean(st[j]).rstrip('.')}: {int(a[j])}" for j in c) for a in A[i:i + 64]], padding=True, truncation=True, max_length=384, return_tensors="pt").to("mps"); assert b["input_ids"].shape[1] < 384
            with torch.no_grad(): s = m(**b).last_hidden_state
            w = b["attention_mask"][..., None]; out.append(((s * w).sum(1) / w.sum(1)).cpu().numpy())
        np.savez(W / f"text-h{h}.npz", mean=np.concatenate(out)); print("text", h, flush=True)


# ---------------------------------------------------------------- JEPA on the answers
def train_jepa(A, seed, epochs=300, lam=.05, dim=64):
    import torch
    torch.manual_seed(seed); g = torch.Generator().manual_seed(seed); mu, sd = A.mean(0), A.std(0); X = torch.tensor((A - mu) / sd, dtype=torch.float32)
    net = torch.nn.Sequential(torch.nn.Linear(100, 256), torch.nn.GELU(), torch.nn.Linear(256, 256), torch.nn.GELU(), torch.nn.Linear(256, dim)); opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-2)
    t = torch.linspace(-4, 4, 17); phi = torch.exp(-t**2 / 2)
    def view(x, k): m = (torch.rand(x.shape, generator=g).argsort(1) < k).float(); return net(torch.cat([x * m, m], 1))
    def sig(z):  # SIGReg: random directions, empirical against Gaussian characteristic function
        d = torch.nn.functional.normalize(torch.randn(dim, 128, generator=g), dim=0); u = (z @ d)[..., None] * t
        return ((torch.cos(u).mean(0) - phi)**2 + torch.sin(u).mean(0)**2).mul(phi).mul(t[1] - t[0]).sum(-1).mean() * len(z)
    for _ in range(epochs):
        for b in torch.randperm(len(X), generator=g).split(250):
            x = X[b]; V = [view(x, 30), view(x, 30)] + [view(x, 20) for _ in range(4)]; c = (V[0] + V[1]) / 2
            loss = (1 - lam) * sum((v - c).square().mean() for v in V) / 6 + lam * sum(sig(v) for v in V) / 6; opt.zero_grad(); loss.backward(); opt.step()
    def emb(B, cols):
        m = torch.zeros(len(B), 50); m[:, cols] = 1
        with torch.no_grad(): return net(torch.cat([torch.tensor((B - mu) / sd, dtype=torch.float32) * m, m], 1)).numpy()
    return emb


def jepa():
    train, test, st, H = data(); Y = train[:, r.T]; fold = np.random.default_rng(0).permutation(2000) % 5; P = np.zeros((3, 2, len(test), 10)); al = []
    for s in range(3):
        E = [train_jepa(train[fold != k], s) for k in range(5)]; full = train_jepa(train, s)
        for h, c in enumerate(H):
            e = np.zeros(len(r.ALPH))
            for k in range(5):
                Xa, Xb = E[k](train[fold != k], c), E[k](train[fold == k], c)
                for i, p in enumerate(r.ridge(Xa, Y[fold != k], Xb, r.ALPH)): e[i] += np.square(p - Y[fold == k]).sum()
            al.append(float(r.ALPH[e.argmin()])); P[s, h] = r.ridge(full(train, c), Y, full(test, c), [al[-1]])[0]
        print("jepa seed", s, al, flush=True)
    np.savez(W / "jepa.npz", pred=P.mean(0), seeds=P, alphas=al)


# ---------------------------------------------------------------- analysis
LAM = 10.0 ** np.arange(-5, 1.01, .5)


def kern(F, n):
    Z = F - F[:n].mean(0); Z = Z / np.sqrt(np.square(Z[:n]).sum(1).mean()); return Z.astype(np.float64) @ Z[:n].T.astype(np.float64)


def kfit(K, Y, a, b, lams):
    """Kernel ridge with centred targets; a: training rows, b: rows to forecast; penalty = lam * len(a). Kernel re-centred on a."""
    Ka = K[np.ix_(a, a)]; m = Ka.mean(0); Kc = Ka - m - m[:, None] + Ka.mean(); Kb = K[np.ix_(b, a)]; Kb = Kb - Kb.mean(1, keepdims=True) - m + Ka.mean(); ym = Y[a].mean(0)
    w, V = np.linalg.eigh(Kc); P, Q = V.T @ (Y[a] - ym), Kb @ V; return [ym + Q @ (P / (np.maximum(w, 0) + l * len(a))[:, None]) for l in lams]


def cvfit(K, Y, n, fold):
    ix = np.arange(n); e = np.zeros((len(LAM), Y.shape[1]))
    for k in range(5):
        for i, p in enumerate(kfit(K, Y, ix[fold != k], ix[fold == k], LAM)): e[i] += np.square(p - Y[fold == k]).sum(0) / n
    i = e.mean(1).argmin(); return float(e[i].mean()), kfit(K, Y, ix, np.arange(n, len(K)), [LAM[i]])[0], float(LAM[i])


def knn(K, k=10):
    K = K.copy(); np.fill_diagonal(K, -np.inf); M = np.zeros(K.shape, bool); np.put_along_axis(M, np.argsort(-K, 1, kind="stable")[:, :k], True, 1); return M


def align(A, B, reps=100):
    """Mutual-kNN and linear CKA of two cosine kernels, each minus its mean over relabellings of people."""
    g = np.random.default_rng(1111); n = len(A); c = lambda K: K - K.mean(0) - K.mean(1)[:, None] + K.mean(); Na, Nb, Ca, Cb = knn(A), knn(B), c(A), c(B); s = np.linalg.norm(Ca) * np.linalg.norm(Cb)
    f = lambda p: ((Na & Nb[np.ix_(p, p)]).sum() / (10 * n), (Ca * Cb[np.ix_(p, p)]).sum() / s); v = np.array(f(np.arange(n))); z = np.array([f(g.permutation(n)) for _ in range(reps)])
    return {"knn": float(v[0]), "cka": float(v[1]), "knn_minus_null": float(v[0] - z[:, 0].mean()), "cka_minus_null": float(v[1] - z[:, 1].mean())}


def analyse():
    train, test, st, H = data(); n, y = len(train), test[:, r.T]; Y = train[:, r.T]; fold = np.random.default_rng(0).permutation(n) % 5; A = np.concatenate([train, test]); B = len(test)
    pm = lambda P: np.mean([np.square(p - y).mean(1) for p in P], 0); dr = np.random.default_rng(42).integers(B, size=(10000, B))
    def s(d): return {"mean": float(d.mean()), "ci95": np.quantile(d[dr].mean(1), [.025, .975]).tolist()}
    p1 = pm([Y.mean(0)] * 2); cvp = [r.tuned(train[:, c], Y, test[:, c], fold) for c in H]; cv = pm(cvp); raw = []
    for c in H: X = (A[:, c] - train[:, c].mean(0)) / train[:, c].std(0); raw.append(kern(X, n))
    o = {"plan": "v3.27", "status": "exploratory, open IPIP-4", "mse": {"P1": float(p1.mean()), "P4-CV": float(cv.mean())}, "cells": {}}; E = {}; F = {}
    get = lambda m, e, h: np.load(W / (f"text-h{h}.npz" if m == "text" else f"{m}-{e}-h{h}.npz"))
    specs = [(m, e, p) for m in MODELS for e in ENC for p in ("cls", "mean", "grid") if not (m == "ijepa-h" and p == "cls")] + [("text", "text", "mean")]
    for m, e, p in specs:
        P, c5, R2 = [], [], []
        for h, c in enumerate(H):
            K = kern(get(m, e, h)[p], n); T = np.c_[Y, train[:, c]]; a, q, _ = cvfit(K, Y, n, fold); P.append(q); c5.append(a); _, v, _ = cvfit(K, train[:, c], n, fold)
            R2.append(float(1 - np.square(v - test[:, c]).sum() / np.square(test[:, c] - train[:, c].mean(0)).sum()))
        k = f"{m}|{e}|{p}"; F[k] = P; E[k] = pm(P); o["cells"][k] = {"cohort_cv_mse": float(np.mean(c5)), "test_mse": float(E[k].mean()), "minus_P4CV": s(E[k] - cv), "minus_P1": s(E[k] - p1), "history_R2": float(np.mean(R2))}
        print(k, round(o["cells"][k]["cohort_cv_mse"], 4), round(E[k].mean(), 4), round(np.mean(R2), 3), flush=True)
    pics = [k for k in E if not k.startswith(("text", "random"))]; best = min(pics, key=lambda k: o["cells"][k]["cohort_cv_mse"]); rd = lambda q: "ridge ahead" if q["ci95"][0] > 0 else "picture ahead" if q["ci95"][1] < 0 else "not distinguished"
    m, e, p = best.split("|"); ws = (0, .5, .8, .95, 1); P, Wt, P_raw = [], [], []
    for h in range(2):
        K = kern(get(m, e, h)[p], n); f = [cvfit(w * raw[h] + (1 - w) * K, Y, n, fold) for w in ws]; i = int(np.argmin([x[0] for x in f])); Wt.append(ws[i]); P.append(f[i][1]); P_raw.append(f[-1][1])
    both, rk = pm(P), pm(P_raw); d1, d2 = s(E[best] - cv), s(both - cv)
    o["Q2"] = {"chosen_by_cohort_cv": best, "picture_minus_P4CV": d1, "reading": rd(d1), "answers_plus_picture_minus_P4CV": d2, "reading_both": rd(d2), "weights_on_answers": Wt, "raw_kernel_ridge_minus_P4CV": s(rk - cv)}
    av = lambda m: np.mean([E[f"{m}|{e}|mean"] for e in ENC], 0); z = np.load(W / "jepa.npz"); j = pm(z["pred"]); d = s(av("ijepa-h") - av("mae-h"))
    o["Q3"] = {"ijepa_minus_mae": d, "reading": "JEPA ahead" if d["ci95"][1] < 0 else "MAE ahead" if d["ci95"][0] > 0 else "not distinguished", "mse_ijepa": float(av("ijepa-h").mean()), "mse_mae": float(av("mae-h").mean()),
               "answer_jepa": {"mse": float(j.mean()), "minus_P4CV": s(j - cv), "minus_P1": s(j - p1), "mse_per_seed": [float(pm(q).mean()) for q in z["seeds"]]}}
    N = 1000; cos = lambda X: (lambda Z: Z @ Z.T)((X - X.mean(0)) / np.linalg.norm(X - X.mean(0), axis=1, keepdims=True).clip(1e-9)); al = {}
    ans = [(cos(test[:N, c]), cos(test[:N][:, r.T])) for c in H]; tx = [cos(get("text", None, h)["mean"][n:n + N]) for h in range(2)]; mean2 = lambda L: {k: float(np.mean([x[k] for x in L])) for k in L[0]}
    al["history~C"] = mean2([align(*a) for a in ans]); al["text~history"] = mean2([align(tx[h], ans[h][0]) for h in range(2)]); al["text~C"] = mean2([align(tx[h], ans[h][1]) for h in range(2)])
    for e in ENC:
        K = {m: [cos(get(m, e, h)["mean"][n:n + N]) for h in range(2)] for m in MODELS}; L = list(MODELS)
        for i, a in enumerate(L):
            al[f"{e}|{a}~history"] = mean2([align(K[a][h], ans[h][0]) for h in range(2)]); al[f"{e}|{a}~C"] = mean2([align(K[a][h], ans[h][1]) for h in range(2)]); al[f"{e}|{a}~text"] = mean2([align(K[a][h], tx[h]) for h in range(2)])
            for b in L[i + 1:]: al[f"{e}|{a}~{b}"] = mean2([align(K[a][h], K[b][h]) for h in range(2)])
        print("aligned", e, flush=True)
    o["Q4"] = al; (r.HERE / "v327-pictures.json").write_text(json.dumps(o, indent=1) + "\n"); print(json.dumps({k: o[k] for k in ("mse", "Q2", "Q3")}, indent=1))


if __name__ == "__main__":
    c = sys.argv[1]; features(sys.argv[2]) if c == "features" else {"render-check": render_check, "text": text, "jepa": jepa, "analyse": analyse}[c]()
