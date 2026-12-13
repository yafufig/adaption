"""Post hoc (2026-12-13): training curves of the T5 adapters (trainer_state.json from Adaption) against held-out information.
Per adapter: logged training loss (mean over the last 10 % of logged steps), final eval loss, steps, epochs, tokens seen.
Real minus perm gap per size: on the training curve (platform loss, per completion token, includes any end token) and on
the 400 in-sample training people and the first 400 IPIP-4 test people (nats per answer digit, from lora-math-t5.json).
Ratio test gap / train-people gap = share of the pairing advantage that generalises."""
import json
from pathlib import Path
import numpy as np
A = Path("/Users/fufig/Documents/Codex/2026-12-01/b/adaption-handoff/work/t5/adapters"); M = json.load(open("lora-math-t5.json"))["adapters"]
out = {"adapters": {}, "real_minus_perm": {}}
for d in sorted(A.iterdir()):
    f = d / "trainer_state.json"
    if not f.exists(): continue
    s = json.load(open(f)); tr = [(h["step"], h["loss"]) for h in s["log_history"] if "loss" in h and "eval_loss" not in h]; ev = [(h["step"], h["eval_loss"]) for h in s["log_history"] if "eval_loss" in h]
    steps, loss = np.array(tr).T; k = max(1, len(loss) // 10)
    cfg = json.load(open(d / "adapter_config.json")) if (d / "adapter_config.json").exists() else {}
    out["adapters"][d.name] = {"steps": int(s.get("global_step", steps[-1])), "epochs": s.get("num_train_epochs"), "tokens_seen": s.get("num_input_tokens_seen"), "batch": s.get("train_batch_size"),
                               "loss_first10pct": float(loss[:k].mean()), "loss_last10pct": float(loss[-k:].mean()), "eval_final": float(ev[-1][1]) if ev else None, "eval_first": float(ev[0][1]) if ev else None,
                               "r": cfg.get("r"), "alpha": cfg.get("lora_alpha")}
    print(d.name, {q: (round(v, 4) if isinstance(v, float) else v) for q, v in out["adapters"][d.name].items()})
for size in ("2b", "4b", "9b", "27b"):
    a, b = out["adapters"].get(f"{size}-real"), out["adapters"].get(f"{size}-perm")
    if not (a and b): continue
    mr, mp = M[f"t5-{size}-real"]["n400"]["generalisation"], M[f"t5-{size}-perm"]["n400"]["generalisation"]
    g = {"curve_train_loss_gap": b["loss_last10pct"] - a["loss_last10pct"], "curve_eval_gap": (b["eval_final"] - a["eval_final"]) if a["eval_final"] and b["eval_final"] else None,
         "train400_nll_gap": mr["nll_train400"] * -1 + mp["nll_train400"], "test400_nll_gap": mp["nll_test"] - mr["nll_test"]}
    g["generalising_share"] = g["test400_nll_gap"] / g["train400_nll_gap"]; out["real_minus_perm"][size] = g
    print(size, {q: (round(v, 4) if isinstance(v, float) else v) for q, v in g.items()})
json.dump(out, open("lora-math-curves.json", "w"), indent=1)
