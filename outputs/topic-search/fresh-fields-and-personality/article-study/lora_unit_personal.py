"""Post hoc (2026-12-13), opened IPIP-4: unit-level analysis of the personal LoRA (Qwen3-0.6B, T1) and, for comparison, the tuned ridge.
Per history: leave-one-person-out jackknife of beta (slope of the adapter's item-centred deviation on the ridge's), of the calibration
slope b and of the mean squared error; jackknife SE and the largest single-person shift in SE units; per-item ledger (level error,
item calibration slope, item correlation, item beta, share of the item's excess error over the ridge that is boldness); and the
person-by-history agreement of per-person excess error (does the same person defeat the adapter under both histories?). Aggregates only."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "."); from adapter_identity_ipip import load_ipip
W = Path("/Users/fufig/Documents/Codex/2026-12-01/b/adaption-handoff/work")
_, test, *_ = load_ipip(W / "adapter-evidence/ipip50.zip", offset=10800); Y = test[:, 20:30].astype(float); N = len(Y)
L = np.load(W / "ipip4/pred-T1_personal_lora.npz", allow_pickle=True)["real"].astype(float); R = np.load(W / "ipip4/pred-P4cv_ridge.npz", allow_pickle=True)["real"].astype(float)
def jack(F, Rf):
    DY, DF, DR = Y - Y.mean(0), F - F.mean(0), Rf - Rf.mean(0)
    s = lambda a, b: (a * b).sum(1)  # per-person sums over items
    sFR, sRR, sFY, sFF = s(DF, DR), s(DR, DR), s(DF, DY), s(DF, DF); e = ((F - Y) ** 2).mean(1)
    full = np.array([sFR.sum() / sRR.sum(), sFY.sum() / sFF.sum(), e.mean()])
    jk = np.column_stack([(sFR.sum() - sFR) / (sRR.sum() - sRR), (sFY.sum() - sFY) / (sFF.sum() - sFF), (e.sum() - e) / (N - 1)])  # centring change ignored (O(1/N))
    se = np.sqrt((N - 1) / N * ((jk - jk.mean(0)) ** 2).sum(0)); shift = np.abs(jk - full).max(0) / se
    return full, se, shift, e
out = {"note": __doc__, "n_people": N, "histories": {}}
for h, hn in enumerate(("EXT+AGR", "EST+OPN")):
    F, Rf = L[:, h], R[:, h]; full, se, shift, e = jack(F, Rf); fr, ser, shr, er = jack(Rf, Rf)
    items = []
    for j in range(10):
        y, f, r = Y[:, j], F[:, j], Rf[:, j]; dy, df, dr = y - y.mean(), f - f.mean(), r - r.mean()
        bj = (df * dy).sum() / (df ** 2).sum(); boldj = (df ** 2).mean() * (1 - bj) ** 2; exc = ((f - y) ** 2).mean() - ((r - y) ** 2).mean()
        items.append({"level_sq": float((f.mean() - y.mean()) ** 2), "b": float(bj), "rho": float(np.corrcoef(f, y)[0, 1]), "beta": float((df * dr).sum() / (dr ** 2).sum()),
                      "excess_over_ridge": float(exc), "boldness_share_of_excess": float(boldj / exc) if exc > 0 else None})
    out["histories"][hn] = {"lora": {"beta": float(full[0]), "b": float(full[1]), "mse": float(full[2]), "jackknife_se": se.tolist(), "max_single_person_shift_in_se": shift.tolist()},
                            "ridge": {"b": float(fr[1]), "mse": float(fr[2]), "jackknife_se": ser.tolist(), "max_single_person_shift_in_se": shr.tolist()},
                            "items": items, "_excess": (e - er)}
x0, x1 = out["histories"]["EXT+AGR"].pop("_excess"), out["histories"]["EST+OPN"].pop("_excess")
out["person_excess_agreement_across_histories_r"] = float(np.corrcoef(x0, x1)[0, 1]); out["share_people_worse_than_ridge_both_histories"] = float(((x0 > 0) & (x1 > 0)).mean())
json.dump(out, open("lora-unit-personal.json", "w"), indent=1)
for hn, v in out["histories"].items():
    l = v["lora"]; print(hn, "beta", round(l["beta"], 3), "±", round(l["jackknife_se"][0], 3), "b", round(l["b"], 3), "±", round(l["jackknife_se"][1], 3), "mse", round(l["mse"], 3), "max shift/se", np.round(l["max_single_person_shift_in_se"], 2), "| ridge b", round(v["ridge"]["b"], 2))
    print("  items b", [round(i["b"], 2) for i in v["items"]], "beta", [round(i["beta"], 2) for i in v["items"]], "bold share", [round(i["boldness_share_of_excess"], 2) if i["boldness_share_of_excess"] else None for i in v["items"]])
print("person excess agreement r", round(out["person_excess_agreement_across_histories_r"], 3), "worse both", round(out["share_people_worse_than_ridge_both_histories"], 3))
