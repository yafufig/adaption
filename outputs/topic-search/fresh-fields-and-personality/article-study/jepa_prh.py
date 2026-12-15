"""v3.61c (registered): Platonic test of text JEPAs on persons. Usage: jepa_prh.py embed CKPT_DIR... (local, after training) | run
Readers' embeddings of the 800 v3.61 test persona texts; references from the sealed v3.61 answers and forecasts (after the manifest)."""
import json, sys, hashlib
import numpy as np
import anes_v361 as M
a = M.a; W = M.W; import os
TAG = os.environ.get("PRH_TAG", "")   # "" for v3.61c, "e" for v3.61e
OUT = a.HERE / f"anes-v361{TAG or 'c'}-results.json"
TEXT = lambda r: "Description of one adult in the 2024 American National Election Studies:\n" + a.persona_text(r)
ARMS = ("J-good", "J-bad", "NTP")
ARCH = {"tiny": (192, 3, 12), "small": (384, 6, 12), "base": (768, 12, 12), "large": (1024, 16, 24)}   # as prh/models.py
def load_encoder(path):
    """Backbone exported on the server as a plain state dict (prh TextEncoder keys "bert.*") plus a "causal" flag; rebuilt as in
    prh.models.TextEncoder: BERT config of bert-base-uncased with the arm's width, pooler removed."""
    import torch
    from transformers import BertConfig, BertModel
    d = torch.load(path, map_location="cpu", weights_only=True); sd, causal = d["state_dict"], bool(d["causal"])
    w = sd["bert.embeddings.word_embeddings.weight"].shape[1]; _, h, L = {v[0]: v for v in ARCH.values()}[w]
    cfg = BertConfig.from_pretrained("bert-base-uncased", hidden_size=w, num_hidden_layers=L, num_attention_heads=h, intermediate_size=4 * w, is_decoder=causal)
    bert = BertModel(cfg); bert.pooler = None
    missing, unexpected = bert.load_state_dict({k[5:]: v for k, v in sd.items() if k.startswith("bert.")}, strict=False)
    assert not unexpected and all("pooler" in m for m in missing), (missing, unexpected)
    return bert.eval(), causal
def encode(bert, causal, texts, max_len=64):
    """The authors' deterministic evaluation view (prh.views.TextView with scale (1, 1), no mask): [CLS] ids[:max_len-2] [SEP], padded;
    pooling: [CLS] for bidirectional (JEPA) encoders, mean over non-padding tokens for causal (next-token) ones."""
    import torch
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("bert-base-uncased"); out = []
    for t in texts:
        ids = tok(t, add_special_tokens=False)["input_ids"][: max_len - 2]; seq = [tok.cls_token_id] + ids + [tok.sep_token_id]
        out.append(seq + [tok.pad_token_id] * (max_len - len(seq)))
    X = torch.tensor(out); res = []
    with torch.no_grad():
        for i in range(0, len(X), 256):   # batches of 256 lines (memory)
            x = X[i:i + 256]; mask = x.ne(tok.pad_token_id); H = bert(input_ids=x, attention_mask=mask).last_hidden_state
            res.append(H[:, 0] if not causal else (H * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True))
    return torch.cat(res).numpy()
def embed(paths):
    lines = [TEXT(r).split("\n") for _, r in M.test_inputs().iterrows()]; flat = [l for ls in lines for l in ls]; idx = np.cumsum([0] + [len(ls) for ls in lines])
    for arm, pth in zip(ARMS, paths):
        bert, causal = load_encoder(pth); F = encode(bert, causal, flat); E = np.stack([F[idx[i]:idx[i + 1]].mean(0) for i in range(len(lines))])   # v3.61d
        np.save(W / f"prh{TAG}-{arm}.npy", E); print(arm, "causal" if causal else "bidirectional", E.shape, hashlib.sha256(E.tobytes()).hexdigest()[:12])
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
    E = {arm: np.load(W / f"prh{TAG}-{arm}.npy")[allok] for arm in ARMS}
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
    o = {"plan": "v3.61" + (TAG or "c"), "status": "pre-registered, single run", "n": n, "chance": 10 / (n - 1), "mknn": tab, "reader_pairs": pair, "hypotheses": H}
    json.dump(o, open(OUT, "x"), indent=1, default=float); print(json.dumps(tab, indent=1)); print(json.dumps(pair)); [print(k, v) for k, v in H.items()]
if __name__ == "__main__":
    embed(sys.argv[2:]) if sys.argv[1] == "embed" else run()
