"""A text Joint-Embedding Predictive Architecture (JEPA) rival for survey answers (after Assran et al. 2023; Huang, LeCun & Balestriero 2025).
Context encoder = a frozen text encoder applied to the persona text the language models saw; target encoder = the same frozen encoder applied
to "question + chosen option"; predictor = ridge map from the context embedding to the target embedding, fitted per item on the cohort
(the loss is in embedding space, not over answer tokens). Forecast = softmax over options of cosine(predicted embedding, option embedding)/tau,
with the ridge penalty and tau chosen by 5-fold cross-validated log-loss on the cohort. Encoders: BAAI/bge-small-en-v1.5 (CLS, normalised)
and Qwen/Qwen3.5-2B (mean of the last hidden layer). Embeddings are computed once and frozen before any answer is read."""
import numpy as np
ENCODERS = {"bge": "BAAI/bge-small-en-v1.5", "qwen2b": "Qwen/Qwen3.5-2B"}
def embed(texts, enc, batch=16):
    import torch
    from transformers import AutoTokenizer, AutoModel
    name = ENCODERS[enc]; tok = AutoTokenizer.from_pretrained(name)
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    m = AutoModel.from_pretrained(name, torch_dtype=torch.float32 if enc == "bge" else torch.bfloat16).to(dev).eval(); out = []
    with torch.no_grad():
        for i in range(0, len(texts), batch):
            b = tok(texts[i:i + batch], padding=True, truncation=True, max_length=512, return_tensors="pt").to(dev)
            h = m(**b).last_hidden_state
            if enc == "bge": e = h[:, 0]
            else: mask = b["attention_mask"].unsqueeze(-1).to(h.dtype); e = (h * mask).sum(1) / mask.sum(1)
            out.append(torch.nn.functional.normalize(e.float(), dim=-1).cpu().numpy())
    del m
    return np.vstack(out)
def _ridge(X, Y, lam):
    mu, my = X.mean(0), Y.mean(0); Xc = X - mu; A = Xc.T @ Xc + lam * np.eye(X.shape[1]); Wt = np.linalg.solve(A, Xc.T @ (Y - my)); return lambda Z: (Z - mu) @ Wt + my
def _probs(P, O, tau):
    P = P / np.linalg.norm(P, axis=1, keepdims=True); s = P @ O.T / tau; s -= s.max(1, keepdims=True); e = np.exp(s); return e / e.sum(1, keepdims=True)
def fit_predict(Xc, y, O, Xt, lams=(1, 10, 100, 1000), taus=(0.005, 0.01, 0.02, 0.05, 0.1, 0.2), seed=0):
    """Xc: cohort context embeddings; y: cohort answers 1..K; O: K x d option embeddings (normalised); Xt: test context embeddings."""
    K = len(O); T = O[y - 1]; f = np.random.default_rng(seed).permutation(len(y)) % 5; best = (np.inf, None, None)
    for lam in lams:
        P = np.zeros((len(y), Xc.shape[1]))
        for k in range(5): P[f == k] = _ridge(Xc[f != k], T[f != k], lam)(Xc[f == k])
        for tau in taus:
            ll = -np.log(np.clip(_probs(P, O, tau)[np.arange(len(y)), y - 1], 1e-12, None)).mean()
            if ll < best[0]: best = (ll, lam, tau)
    _, lam, tau = best; return _probs(_ridge(Xc, T, lam)(Xt), O, tau), {"lambda": lam, "tau": tau, "cv_logloss": float(best[0])}
