"""Post hoc, descriptive (prompted by the adversarial review): aggregate and subgroup fidelity of the v3.33 GSS 2024 forecasts
(809 people, answers opened by the v3.33 run). The silicon-sample claim is about distributions and subgroup patterns, not
individual Brier, so we score that: (a) total variation distance (TVD) between predicted and observed answer distributions,
overall and in 9 party x ideology cells (size-weighted); (b) error of the Republican-minus-Democrat gap in each option share.
Intervals: 2,000 person bootstraps, paired model minus COH."""
import json
import numpy as np
import gss_v333 as g

OUT = g.HERE / "gss-v333-fidelity.json"


def main():
    d24, _ = g.load([2024]); z = np.load(g.W / "forecasts.npz"); ids = z["ids"]; d = d24.set_index("id").loc[ids]; n = len(ids)
    Y = [np.eye(len(g.Q[v][1]))[d[v].to_numpy().astype(int) - 1] for v in g.TARGETS]
    party = np.where(d.partyid <= 2, 0, np.where(d.partyid == 3, 1, 2)); ideo = np.where(d.polviews <= 3, 0, np.where(d.polviews == 4, 1, 2)); cell = party * 3 + ideo
    names = ["P1", "COH", "COH50", *g.MODELS]

    def stats(name, ix):
        tv_all, tv_cell, gap = [], [], []
        for j in range(len(g.TARGETS)):
            P, O = z[f"{name}|{j}"][ix], Y[j][ix]; c = cell[ix]; pa = party[ix]
            tv_all.append(0.5 * np.abs(P.mean(0) - O.mean(0)).sum())
            w = [(c == k).mean() for k in range(9)]
            tv_cell.append(sum(wk * 0.5 * np.abs(P[c == k].mean(0) - O[c == k].mean(0)).sum() for k, wk in enumerate(w) if wk > 0))
            gp = P[pa == 2].mean(0) - P[pa == 0].mean(0); go = O[pa == 2].mean(0) - O[pa == 0].mean(0); gap.append(np.abs(gp - go).mean())
        return np.array([np.mean(tv_all), np.mean(tv_cell), np.mean(gap)])
    full = {k: stats(k, np.arange(n)) for k in names}; rng = np.random.default_rng(3333); B = [rng.integers(n, size=n) for _ in range(2000)]
    boot = {k: np.array([stats(k, b) for b in B]) for k in names}
    o = {"status": "post hoc, descriptive", "n": int(n), "metrics": ["TVD overall", "TVD in 9 party x ideology cells (weighted)", "abs error of Rep-Dem gap per option"], "values": {}}
    for k in names:
        e = {"est": full[k].round(4).tolist(), "ci95": np.percentile(boot[k], [2.5, 97.5], 0).round(4).tolist()}
        if k != "COH":
            dd = boot[k] - boot["COH"]; e["minus_COH"] = {"est": (full[k] - full["COH"]).round(4).tolist(), "ci95": np.percentile(dd, [2.5, 97.5], 0).round(4).tolist()}
        o["values"][k] = e
    OUT.write_text(json.dumps(o, indent=1) + "\n")
    for k in names: print(f"{k:20s}", full[k].round(3), o["values"][k].get("minus_COH", {}).get("ci95"))


if __name__ == "__main__":
    main()
