"""Post hoc (2026-12-13): the training data of the T5 adapters as units, and what the adapters learned from them.
work/t5/train-real.csv (40,000 prompt-completion rows = 2,000 IPIP-4 training people x 2 histories x 10 CSN targets; SHA-256 prefix 5109315f,
as registered in t5-runs.json). Parsed: target statement, history answers (20 per row), completion.
(1) Composition: answer distribution overall, per target item and per history; entropy.
(2) Learnable pairing per item: in-sample linear R^2 of the completion on the 20 history answers (per item and history), i.e. how much
    a reader could learn from the rows about which answer goes with which person.
(3) Learned level: each adapter's mean expected answer per item on its first 400 training people and on 400 test people, against the
    training marginal mean of the 2,000 people; residual = what the adapter adds to (or misses from) the training level.
(4) Across the 10 items: correlation of per-item learnable R^2 with each adapter's per-item pairing nats (lora-unit-t5.json).
Aggregates only."""
import json, re
import numpy as np, pandas as pd
from pathlib import Path
W = Path("/Users/fufig/Documents/Codex/2026-12-01/b/adaption-handoff/work")
d = pd.read_csv(W / "t5/train-real.csv"); tgt = d.prompt.str.extract(r"Final statement: (.*?)\nRating:")[0]
H = np.array([[int(x) for x in re.findall(r"→ (\d)", p)] for p in d.prompt]); y = d.completion.to_numpy(int)
first = d.prompt.str.extract(r"\n- (.*?) →")[0]; hist_id = pd.factorize(first.str[:25])[0]
items = list(dict.fromkeys(tgt)); out = {"note": __doc__, "rows": int(len(d)), "history_len": int(H.shape[1]), "n_items": len(items), "n_history_variants": int(hist_id.max() + 1)}
p_all = np.bincount(y, minlength=6)[1:] / len(y); out["answer_share_overall"] = p_all.tolist(); ent = lambda p: float(-(p[p > 0] * np.log(p[p > 0])).sum())
out["entropy_overall_nats"] = ent(p_all)
per = []
for j, it in enumerate(items):
    m = (tgt == it).to_numpy(); p = np.bincount(y[m], minlength=6)[1:] / m.sum(); r2h = []
    for h in np.unique(hist_id[m]):
        mm = m & (hist_id == h)
        if mm.sum() < 200: continue
        X = np.column_stack([np.ones(mm.sum()), H[mm]]); b = np.linalg.lstsq(X, y[mm], rcond=None)[0]; r = y[mm] - X @ b; r2h.append(1 - r.var() / y[mm].var())
    per.append({"item": j, "n_rows": int(m.sum()), "mean": float(y[m].mean()), "sd": float(y[m].std()), "share": p.tolist(), "entropy": ent(p), "learnable_R2_linear": float(np.mean(r2h))})
out["items"] = per
# learned level per adapter
unit = json.load(open("lora-unit-t5.json"))
import sys; sys.path.insert(0, "."); from adapter_identity_ipip import load_ipip
train, test, *_ = load_ipip(W / "adapter-evidence/ipip50.zip", offset=10800); Ytr, Yte = train[:, 20:30].astype(float), test[:, 20:30].astype(float)
# align item order: CSN1..CSN10 = load_ipip columns 20..29; training rows give the same 10 statements; match by training mean
tr_mean_csv = np.array([q["mean"] for q in per]); tr_mean_ld = Ytr.mean(0); order = [int(np.argmin(np.abs(tr_mean_ld - m))) for m in tr_mean_csv]
out["item_alignment_max_abs_diff"] = float(np.max(np.abs(tr_mean_ld[order] - tr_mean_csv))); out["item_order_csv_to_loader"] = order
lev = {}; D5 = np.arange(1, 6)
for name in unit["adapters"]:
    f = W / "t5/probs" / f"probs-{name}.npz"; f = f if f.exists() else W / "t5/probs-relabel" / f"probs-{name}.npz"
    z = np.load(f); Tt = z["test4"].astype(float)[:400, :, 0]; Ttr = z["train"].astype(float)[:, :, 0]
    Tt, Ttr = Tt / Tt.sum(-1, keepdims=True), Ttr / Ttr.sum(-1, keepdims=True)
    Et, Etr = (Tt * D5).sum(-1).mean(1).mean(0), (Ttr * D5).sum(-1).mean(1).mean(0)       # per item (10,)
    res_tr = Etr - Ytr[:400].mean(0); res_te = Et - Yte[:400].mean(0); res_marg = Et - tr_mean_ld
    pair_items = np.array([q["pair_nats"] for q in unit["adapters"][name]["items"]]); r2 = np.array([per[order.index(j)]["learnable_R2_linear"] for j in range(10)])
    lev[name] = {"rms_residual_vs_own_400_training_people": float(np.sqrt((res_tr ** 2).mean())), "rms_residual_test_vs_test_truth": float(np.sqrt((res_te ** 2).mean())),
                 "rms_residual_test_vs_training_marginal": float(np.sqrt((res_marg ** 2).mean())), "slope_test_mean_on_training_mean": float(np.polyfit(tr_mean_ld, Et, 1)[0]),
                 "corr_items_learnable_R2_vs_pair_nats": float(np.corrcoef(r2, pair_items)[0, 1])}
out["learned_level"] = lev; out["between_item_sd_training_means"] = float(tr_mean_ld.std())
json.dump(out, open("lora-unit-train.json", "w"), indent=1)
print("rows", len(d), "items", len(items), "history variants", out["n_history_variants"], "align err", round(out["item_alignment_max_abs_diff"], 4), "share", np.round(p_all, 3), "entropy", round(out["entropy_overall_nats"], 3))
print("items mean", [round(q["mean"], 2) for q in per], "R2", [round(q["learnable_R2_linear"], 3) for q in per], "sd of item means", round(out["between_item_sd_training_means"], 3))
for k, v in lev.items(): print(f"{k:16s}", {q: round(x, 3) for q, x in v.items()})
