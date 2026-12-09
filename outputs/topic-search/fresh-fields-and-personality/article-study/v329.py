"""v3.29 (exploratory, open IPIP-4): trained CNNs on the pictures, hosted VLMs on the new encodings, PRH by layer and scale.
cnn | hosted-collect SHARD SHARDS | layers MODEL | textlayers MODEL | analyse"""
import json, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import v327_pictures as v
import adapter_identity_r5 as r5
r = v.r

W = v.W.parent / "v329"; W.mkdir(parents=True, exist_ok=True); NA = 1000
HOSTED = ("gemma-4-31b-it", "qwen3.5-397b"); HENC = ("bars", "digits", "igtd", "star"); NH = 200
TEXTLM = {"qwen3.5-0.8b": "Qwen/Qwen3.5-0.8B", "qwen3.5-2b": "Qwen/Qwen3.5-2B", "qwen3.5-4b": "Qwen/Qwen3.5-4B"}


def boot(d, n):
    dr = np.random.default_rng(42).integers(n, size=(10000, n)); return {"mean": float(d.mean()), "ci95": np.quantile(d[dr].mean(1), [.025, .975]).tolist()}


# ------------------------------------------------------------------ Part 1: trained CNNs
def images(e, h, train, A, c, size=112):
    from PIL import Image
    p = W / f"img-{e}-h{h}.npy"
    if p.exists(): return np.load(p)
    f = v.renderer(e, train[:, c]); X = np.stack([np.asarray(Image.fromarray(f(a)).resize((size, size), Image.BILINEAR)) for a in A[:, c]]); np.save(p, X); return X


def fit(make, Xtr, Ytr, Xte, seed, epochs=60, patience=8):
    import torch
    torch.manual_seed(seed); g = np.random.default_rng(seed); n = len(Xtr); val = np.random.default_rng(7).permutation(n)[: n // 10]; tr = np.setdiff1d(np.arange(n), val)
    net = make().to("mps"); opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4); T = lambda a: torch.tensor(a, dtype=torch.float32, device="mps")
    Xv, Yv = T(Xtr[val]), T(Ytr[val]); best, state, bad = 1e9, None, 0
    for ep in range(epochs):
        net.train(); idx = g.permutation(tr)
        for i in range(0, len(idx), 64):
            b = idx[i:i + 64]; opt.zero_grad(); loss = ((net(T(Xtr[b])) - T(Ytr[b])) ** 2).mean(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad(): l = float(((net(Xv) - Yv) ** 2).mean())
        if l < best - 1e-5: best, bad, state = l, 0, {k: x.detach().clone() for k, x in net.state_dict().items()}
        else:
            bad += 1
            if bad >= patience: break
    net.load_state_dict(state); net.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(Xte), 256): out.append(net(T(Xte[i:i + 256])).cpu().numpy())
    return np.concatenate(out), ep + 1


def cnn():
    import torch.nn as nn
    train, test, st, H = v.data(); A = np.concatenate([train, test]); n = len(train); Y = train[:, r.T]; ym, ys = Y.mean(0), Y.std(0); y = test[:, r.T]
    def conv():
        L, c0 = [], 3
        for c1 in (32, 64, 128, 128): L += [nn.Conv2d(c0, c1, 3, padding=1), nn.BatchNorm2d(c1), nn.ReLU(), nn.MaxPool2d(2)]; c0 = c1
        class GAP(nn.Module):
            def forward(self, x): return x.mean((2, 3))
        return nn.Sequential(*L, GAP(), nn.Linear(128, 10))
    mlp = lambda: nn.Sequential(nn.Linear(20, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 10))
    P, ep = {}, {}
    for h, c in enumerate(H):
        Xa = (A[:, c] - train[:, c].mean(0)) / train[:, c].std(0); runs = [fit(mlp, Xa[:n], (Y - ym) / ys, Xa[n:], s) for s in range(3)]
        P.setdefault("mlp-answers", []).append(np.mean([q for q, _ in runs], 0) * ys + ym); ep.setdefault("mlp-answers", []).append([e for _, e in runs]); print("mlp", h, flush=True)
        for e in v.ENC:
            X = images(e, h, train, A, c).astype(np.float32) / 255; X = (X - .5) / .5; X = np.ascontiguousarray(X.transpose(0, 3, 1, 2))
            runs = [fit(conv, X[:n], (Y - ym) / ys, X[n:], s) for s in range(3)]
            P.setdefault(f"cnn-{e}", []).append(np.mean([q for q, _ in runs], 0) * ys + ym); ep.setdefault(f"cnn-{e}", []).append([e2 for _, e2 in runs]); print("cnn", e, h, [e2 for _, e2 in runs], flush=True)
    fold = np.random.default_rng(0).permutation(n) % 5; pm = lambda Q: np.mean([np.square(q - y).mean(1) for q in Q], 0)
    cv = pm([r.tuned(train[:, c], Y, test[:, c], fold) for c in H]); p1 = pm([np.broadcast_to(ym, y.shape)] * 2); ml = pm(P["mlp-answers"])
    o = {"plan": "v3.29 part 1", "status": "exploratory, open IPIP-4", "mse": {"P1": float(p1.mean()), "P4-CV": float(cv.mean())}, "nets": {}}
    for k, Q in P.items():
        e = pm(Q); o["nets"][k] = {"mse": float(e.mean()), "minus_P4CV": boot(e - cv, len(y)), "minus_P1": boot(e - p1, len(y)), "minus_mlp_answers": boot(e - ml, len(y)), "epochs": ep[k]}
        print(k, round(e.mean(), 4), o["nets"][k]["minus_P4CV"], flush=True)
    (r.HERE / "v329-cnn.json").write_text(json.dumps(o, indent=1) + "\n")


# ------------------------------------------------------------------ Part 2: hosted VLMs
FMT = ('Return only JSON of the form {"predictions": [{"item": 1, "probabilities": [p1, p2, p3, p4, p5]}, ...]} '
       "with one entry for each of the 10 target statements.")


def describe(e, st, c, lay):
    head = "The picture shows one person's ratings of 20 numbered personality statements on a scale from 1 (disagree) to 5 (agree). "
    if e == "bars": how = "There is one vertical bar per statement, statements 1 to 20 from left to right, with no labels; the height of each bar is the rating (1 to 5)."
    elif e == "digits": how = "The ratings are printed as digits in a grid of 4 rows and 5 columns, statements 1 to 20 read row by row from the top left."
    elif e == "star": how = "The picture is a star with 20 spokes, statement 1 pointing straight up and the others following clockwise; the length of each spoke is the rating (1 to 5)."
    else: how = ("The picture is a grid of 4 rows and 5 columns of grey cells; a darker cell means a higher rating (black = 5, very light grey = 1). "
                 "The cell of each statement is given after the statement as (row, column), counted from the top left.")
    items = "\n".join(f"{j + 1}. {r5.clean(st[k])}" + (f" (row {int(lay[j]) // 5 + 1}, column {int(lay[j]) % 5 + 1})" if e == "igtd" else "") for j, k in enumerate(c))
    return head + how, items


def prompts(e, st, c, lay):
    head, items = describe(e, st, c, lay); tg = "\n".join(f"{k + 1}. {r5.clean(st[t])}" for k, t in enumerate(r.T))
    read = f"{head}\n\nStatements:\n{items}\n\nRead the rating of every statement from the picture. " + 'Return only JSON of the form {"ratings": [r1, r2, ..., r20]} with the 20 integer ratings in the order of the statement numbers.'
    pred = (f"{head}\n\nStatements:\n{items}\n\nFor each numbered target statement below, estimate the probability that this person chose each rating 1, 2, 3, 4 and 5. "
            f"{FMT}\n\nTarget statements:\n{tg}")
    return read, pred


def ratings(t):
    try:
        t = t[t.index("{"):t.rindex("}") + 1]; q = [int(x) for x in json.loads(t)["ratings"]]; return q if len(q) == 20 and all(1 <= x <= 5 for x in q) else None
    except Exception: return None


def hosted_collect(shard, shards):
    import adaption, base64, io
    from PIL import Image
    train, test, st, H = v.data(); cl = adaption.Adaption(max_retries=0, timeout=300); out = W / f"hosted-cache-{shard}.jsonl"
    done = {json.loads(l)["key"] for p in W.glob("hosted-cache-*.jsonl") for l in p.open()}; J = []
    for h, c in enumerate(H):
        for e in HENC:
            lay = v.igtd_layout(train[:, c]) if e == "igtd" else None; f = v.renderer(e, train[:, c]); P = prompts(e, st, c, lay)
            for i in range(NH):
                for t, txt in zip(("read", "pred"), P):
                    J += [(f"{m}|{e}|{i}|{h}|{t}", m, f, test[i, c], txt, t) for m in HOSTED]
    J = [j for k, j in enumerate(J) if k % shards == shard and j[0] not in done]; lock, last = threading.Lock(), [0.0]; print(len(J), "jobs", flush=True)

    def one(j):
        key, m, f, a, txt, t = j; b = io.BytesIO(); Image.fromarray(f(a)).save(b, "PNG"); url = "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()
        rec = {"key": key, "ratings": None, "probs": None, "tries": 0}
        for seed in (0, 1, 2):
            q = None
            for k in range(20):
                with lock: w = max(0, last[0] + 2.7 - time.time()); last[0] = time.time() + w
                time.sleep(w)
                try:
                    q = cl.chat.completions.create(model=m, temperature=0, seed=seed, max_tokens=1500, store=False, reasoning_effort="none", response_format={"type": "json_object"},
                                                   messages=[{"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}}, {"type": "text", "text": txt}]}]); break
                except Exception as ex: err = repr(ex)[:160]; time.sleep(min(60, 3 * 2 ** min(k, 5)))
            if q is None: print(key, err, flush=True); return
            s = q.choices[0].message.content or ""; rec["tries"] += 1
            if t == "read": rec["ratings"] = ratings(s); ok = rec["ratings"] is not None
            else: p = r5.parse(s); rec["probs"] = None if p is None else np.asarray(p).round(6).tolist(); ok = p is not None
            if ok: break
        with lock, out.open("a") as fo: fo.write(json.dumps(rec) + "\n")
    with ThreadPoolExecutor(16) as ex: list(ex.map(one, J))
    print("finished", flush=True)


# ------------------------------------------------------------------ Part 3: layers
def layers(name):
    import torch
    train, test, st, H = v.data(); m, mu, sd, cls = v.load(name); T = test[:NA]
    mu_t, sd_t = (torch.tensor(x, device="mps").view(1, 3, 1, 1) for x in (mu, sd))
    for e in v.ENC:
        for h, c in enumerate(H):
            out = W / f"L-{name}-{e}-h{h}.npy"
            if out.exists(): continue
            f = v.renderer(e, train[:, c]); L = []
            with torch.no_grad():
                for i in range(0, NA, 50):
                    x = torch.from_numpy(np.stack([f(a) for a in T[i:i + 50, c]])).to("mps").permute(0, 3, 1, 2).float() / 255
                    hs = m(pixel_values=((x - mu_t) / sd_t).half(), output_hidden_states=True).hidden_states
                    L.append(np.stack([(s[:, 1:] if cls else s).float().mean(1).cpu().numpy() for s in hs], 1))
            np.save(out, np.concatenate(L).astype(np.float32)); print(name, e, h, flush=True)


def textlayers(name):
    import torch, transformers as tf
    train, test, st, H = v.data(); repo = TEXTLM[name]; tok = tf.AutoTokenizer.from_pretrained(repo)
    m = tf.AutoModelForCausalLM.from_pretrained(repo, dtype=torch.float16).to("mps").eval()
    for h, c in enumerate(H):
        out = W / f"T-{name}-h{h}.npy"
        if out.exists(): continue
        L = []
        for i in range(0, NA, 25):
            txt = ["This person's ratings of personality statements (1 = disagree, 5 = agree):\n" + "\n".join(f"- {r5.clean(st[j])} → {int(a[j])}" for j in c) for a in test[i:i + 25]]
            b = tok(txt, padding=True, return_tensors="pt").to("mps")
            with torch.no_grad(): hs = m(**b, output_hidden_states=True).hidden_states
            w = b["attention_mask"][..., None].float(); L.append(np.stack([((s.float() * w).sum(1) / w.sum(1)).cpu().numpy() for s in hs], 1))
        np.save(out, np.concatenate(L).astype(np.float32)); print(name, h, flush=True)


def analyse():
    train, test, st, H = v.data(); T = test[:NA]; cos = lambda X: (lambda Z: Z @ Z.T)((X - X.mean(0)) / np.linalg.norm(X - X.mean(0), axis=1, keepdims=True).clip(1e-9))
    o = {"plan": "v3.29 part 3", "status": "exploratory, open IPIP-4, first 1,000 test people", "readers": {}, "pairs": {}}
    ans = [(cos(T[:, c]), cos(T[:, r.T])) for c in H]
    def feats(k, h):
        if k.startswith("txt:"): return np.load(W / f"T-{k[4:]}-h{h}.npy")
        m, e = k.split("|"); return np.load(W / f"L-{m}-{e}-h{h}.npy")
    keys = [f"{m}|{e}" for m in v.MODELS for e in v.ENC] + [f"txt:{t}" for t in TEXTLM]
    K = {}
    for k in keys:
        F = [feats(k, h) for h in range(2)]; nl = F[0].shape[1]; K[k] = [[cos(F[h][:, l]) for l in range(nl)] for h in range(2)]
        cur = {"layers": nl, "history": [], "C": []}
        for l in range(nl):
            a = [v.align(K[k][h][l], ans[h][0], reps=30) for h in range(2)]; b = [v.align(K[k][h][l], ans[h][1], reps=30) for h in range(2)]
            cur["history"].append(float(np.mean([x["cka_minus_null"] for x in a]))); cur["C"].append(float(np.mean([x["cka_minus_null"] for x in b])))
        o["readers"][k] = cur; print(k, nl, round(max(cur["history"]), 3), round(cur["history"][-1], 3), round(max(cur["C"]), 3), flush=True)
    # pairs: matched relative depth (mean over 5 depths) and max over layer pairs with a max-matched null
    def cka(A, B): c = lambda X: X - X.mean(0) - X.mean(1)[:, None] + X.mean(); A, B = c(A), c(B); return float((A * B).sum() / (np.linalg.norm(A) * np.linalg.norm(B)))
    g = np.random.default_rng(1111); perms = [g.permutation(NA) for _ in range(20)]
    def pair(a, b):
        res = []
        for h in range(2):
            La, Lb = K[a][h], K[b][h]; ia = np.unique(np.linspace(1, len(La) - 1, 6).round().astype(int)); ib = np.unique(np.linspace(1, len(Lb) - 1, 6).round().astype(int))
            M = np.array([[cka(La[i], Lb[j]) for j in ib] for i in ia]); Z = np.array([[[cka(La[i], Lb[j][np.ix_(p, p)]) for j in ib] for i in ia] for p in perms[:5]])
            res.append((float(np.mean(np.diag(M[:, :min(M.shape)]))), float(M.max() - Z.max((1, 2)).mean()), float(M[-1, -1] - Z[:, -1, -1].mean())))
        return {"matched_depth": float(np.mean([x[0] for x in res])), "max_minus_max_null": float(np.mean([x[1] for x in res])), "last_minus_null": float(np.mean([x[2] for x in res]))}
    for e in ("bars", "igtd"):
        for t in TEXTLM:
            for m in ("dinov2-s", "dinov2-l", "clip-l", "mae-h", "random-b"): o["pairs"][f"{m}|{e}~txt:{t}"] = pair(f"{m}|{e}", f"txt:{t}"); print(m, e, t, o["pairs"][f"{m}|{e}~txt:{t}"], flush=True)
        for a, b in (("dinov2-s", "dinov2-l"), ("dinov2-l", "clip-l"), ("dinov2-l", "mae-h"), ("dinov2-l", "random-b")): o["pairs"][f"{a}~{b}|{e}"] = pair(f"{a}|{e}", f"{b}|{e}")
    for a, b in (("qwen3.5-0.8b", "qwen3.5-2b"), ("qwen3.5-2b", "qwen3.5-4b"), ("qwen3.5-0.8b", "qwen3.5-4b")): o["pairs"][f"txt:{a}~txt:{b}"] = pair(f"txt:{a}", f"txt:{b}")
    (r.HERE / "v329-layers.json").write_text(json.dumps(o, indent=1) + "\n")


def hosted_analyse():
    train, test, st, H = v.data(); R = {}
    for p in W.glob("hosted-cache-*.jsonl"):
        for l in p.open(): q = json.loads(l); R[q["key"]] = q
    y = test[:NH, r.T]; Y = train[:, r.T]; p1 = Y.mean(0); fold = np.random.default_rng(0).permutation(len(train)) % 5
    pm = lambda Q: np.mean([np.square(q - y).mean(1) for q in Q], 0); cv = pm([r.tuned(train[:, c], Y, test[:NH, c], fold) for c in H]); m1 = pm([p1, p1])
    o = {"plan": "v3.29 part 2", "status": "exploratory, open IPIP-4 test 0-199", "mse": {"P1": float(m1.mean()), "P4-CV": float(cv.mean())}, "cells": {}}
    old = lambda m: {(q := json.loads(l))["key"]: q for l in (v.W.parent / "r5" / f"test-{m}.jsonl").open()}
    for m in HOSTED:
        tx = old(m); ft = [np.array([np.asarray(tx[f"{i}|h{h}|real"]["probs"]) @ r.D if tx[f"{i}|h{h}|real"]["probs"] is not None else p1 for i in range(NH)]) for h in range(2)]; et = pm(ft)
        o["cells"][f"{m}|text"] = {"mse": float(et.mean()), "minus_P4CV": boot(et - cv, NH), "minus_P1": boot(et - m1, NH)}
        for e in HENC:
            E, miss = [], 0; f = [np.tile(p1, (NH, 1)) for _ in range(2)]; bad = 0
            for h, c in enumerate(H):
                for i in range(NH):
                    a = R.get(f"{m}|{e}|{i}|{h}|read"); q = R.get(f"{m}|{e}|{i}|{h}|pred")
                    if a is None or a["ratings"] is None: miss += 1
                    else: E.append(np.abs(np.array(a["ratings"]) - test[i, c]))
                    if q is None or q["probs"] is None: bad += 1
                    else: f[h][i] = np.asarray(q["probs"]) @ r.D
            E = np.array(E); e2 = pm(f)
            o["cells"][f"{m}|{e}"] = {"read_valid": len(E), "read_invalid": miss, "read_exact_share": float((E == 0).mean()) if len(E) else None, "read_mae": float(E.mean()) if len(E) else None,
                                      "pred_invalid": bad, "mse": float(e2.mean()), "minus_P4CV": boot(e2 - cv, NH), "minus_P1": boot(e2 - m1, NH), "minus_text": boot(e2 - et, NH)}
            print(m, e, json.dumps(o["cells"][f"{m}|{e}"])[:300], flush=True)
    (r.HERE / "v329-hosted.json").write_text(json.dumps(o, indent=1) + "\n")


if __name__ == "__main__":
    c = sys.argv[1]
    if c == "hosted-collect": hosted_collect(int(sys.argv[2]), int(sys.argv[3]))
    elif c in ("layers", "textlayers"): globals()[c](sys.argv[2])
    else: {"cnn": cnn, "analyse": analyse, "hosted-analyse": hosted_analyse}[c]()
