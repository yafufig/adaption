"""Control for the shared-reading result of the JEPA comparison: readers with no training at all.
(a) an untrained BERT-S with the same architecture and pooling as the trained encoders (seeds 0, 1, 2);
(b) a random Gaussian token dictionary, mean-pooled (seeds 0, 1, 2).
Persona texts embedded line by line as in jepa_prh.py; mutual 10-NN with the answers, COH, the LLM consensus and the trained readers."""
import json, numpy as np, torch
import jepa_prh as P, anes_v361 as M
from transformers import AutoTokenizer, BertConfig, BertModel
a = M.a; W = M.W; tok = AutoTokenizer.from_pretrained("bert-base-uncased")
lines = [P.TEXT(r).split("\n") for _, r in M.test_inputs().iterrows()]; flat = [l for ls in lines for l in ls]; idx = np.cumsum([0] + [len(ls) for ls in lines])
per = lambda F: np.stack([F[idx[i]:idx[i + 1]].mean(0) for i in range(len(lines))])
R = {}
for s in (0, 1, 2):
    torch.manual_seed(s); cfg = BertConfig.from_pretrained("bert-base-uncased", hidden_size=384, num_hidden_layers=12, num_attention_heads=6, intermediate_size=1536)
    bert = BertModel(cfg).eval(); bert.pooler = None; R[f"untrained-BERT-S-{s}"] = per(P.encode(bert, False, flat))
    rng = np.random.default_rng(s); D = rng.standard_normal((tok.vocab_size, 384))
    R[f"random-dictionary-{s}"] = per(np.stack([D[tok(l, add_special_tokens=False)["input_ids"]].mean(0) for l in flat]))
man = json.loads(M.MAN.read_text()); z = np.load(W / "forecasts.npz"); yt = M.test_targets(); t = M.test_inputs(); J = len(M.ITEMS); K = [len(M.Q[v][1]) for v in M.ITEMS]
y = [yt[v].to_numpy() for v in M.ITEMS]; allok = np.all([~np.isnan(v) for v in y], 0); OH = [np.eye(K[j])[np.nan_to_num(y[j], nan=1).astype(int) - 1] for j in range(J)]
dev = lambda Fs: np.hstack([Fs[j][allok] - Fs[j][allok].mean(0) for j in range(J)]); tested = [m for m in M.MODELS if man["gate"][m]["passed"]]
c = a.cohort(); ct = M.cohort_targets(); Xc, Xt = a.onehot(c), a.onehot(t); COH = []
for j, v in enumerate(M.ITEMS):
    yy = ct[v].to_numpy(); w = ~np.isnan(yy); COH.append(np.asarray(a.coh_fit(Xc[w], yy[w].astype(int), Xt, K[j])[0], float))
ref = {"answers": dev(OH), "COH": dev(COH), "LLM consensus": np.mean([dev([z[f"{m}|{j}"].astype(float) for j in range(J)]) for m in tested], 0)}
trained = {k: np.load(W / f"prhe-{k}.npy")[allok] for k in P.ARMS}
out = {}
for k, E in R.items():
    E = E[allok]; out[k] = {**{r: P.mknn(E, v) for r, v in ref.items()}, **{f"~{tk}": P.mknn(E, tv) for tk, tv in trained.items()}}
out["random-dictionary seeds 0~1"] = P.mknn(R["random-dictionary-0"][allok], R["random-dictionary-1"][allok]); out["untrained seeds 0~1"] = P.mknn(R["untrained-BERT-S-0"][allok], R["untrained-BERT-S-1"][allok])
json.dump(out, open("random-readers-v361.json", "w"), indent=1)
for k, v in out.items(): print(k, {q: round(w, 3) for q, w in v.items()} if isinstance(v, dict) else round(v, 3))
