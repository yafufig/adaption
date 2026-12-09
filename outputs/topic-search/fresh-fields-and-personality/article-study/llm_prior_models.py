"""Post hoc, descriptive: the LLM prior from each of nine hosted models and from their mean, on IPIP-5 reserve rows
3200-3999 (opened by v3.31), N = 50, same subsamples and fit as v3.31. Also each judged matrix's correlation with the
2,000-person cohort correlations and its mean |r| (inflation)."""
import json
import numpy as np
import llm_prior_explore as lp
import llm_prior_controls2 as c2
import reserve2 as r
import reserve5 as r5m


def main():
    K = lp.e.load_r5_kernels(); P = {m: lp.psd(v["K"]) for m, v in K.items() if v["complete"]}
    P["mean-4"] = lp.psd(np.mean([P[m] for m in r5m.FOUR], 0)); P["mean-9"] = lp.psd(np.mean([P[m] for m in r5m.NINE], 0))
    train, st, H = r.cohort(); x = r.inputs(); y = r.targets(); emp = np.corrcoef(train.astype(float), rowvar=False); iu = np.triu_indices(50, 1)
    out = c2.evaluate(train, x, y, H, r.T, {"LLM": P["mean-4"], **{k: v for k, v in P.items() if k != "mean-4"}}, np.repeat(np.arange(5), 10), 3131, NS=(50,))
    q = out[50]; o = {"status": "post hoc, descriptive", "N": 50, "P4CV": q["P4CV"], "models": {}}
    for k, R in P.items():
        kk = "LLM" if k == "mean-4" else k
        o["models"][k] = {"mse": q[kk], "minus_P4CV": q.get(f"{kk}_minus_P4CV"), "corr_with_cohort": float(np.corrcoef(R[iu], emp[iu])[0, 1]), "mean_abs_r": float(np.abs(R[iu]).mean())}
    o["cohort_mean_abs_r"] = float(np.abs(emp[iu]).mean())
    for k, v in sorted(o["models"].items(), key=lambda z: z[1]["mse"]): print(f"{k:36s} mse {v['mse']:.4f} corr {v['corr_with_cohort']:.3f} |r| {v['mean_abs_r']:.3f}", v["minus_P4CV"])
    (r.HERE / "llm-prior-models.json").write_text(json.dumps(o, indent=1) + "\n")


if __name__ == "__main__":
    main()
