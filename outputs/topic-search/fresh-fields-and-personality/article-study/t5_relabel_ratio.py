"""v3.19 §7: item-text relabelling control -- R = C~bar(relabel) / C~bar(t5-2b-real) on the same people.

Open IPIP-4 test people 0..n-1 (n = people scored for relabel, 400). Both models are analysed by the frozen T5 analysis
code (adapter_identity_t5_analyze: same references, k from training 0-399, C-bar over 50 splits, person-influence
bootstrap); R uses the SAME bootstrap weights for numerator and denominator. Also reported: Delta to P4 and P4-CV for
both, the paired MSE difference, and t5-2b-perm on the same people as the floor. IPIP-5 forecasts are never analysed.

  python t5_relabel_ratio.py RELABEL.npz  ->  A/t5-relabel-control.json / .md
"""

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import adapter_identity_t5_analyze as ta  # noqa: E402


def trimmed(e_te, e_tr, p_real, n):
    return e_te[:n], e_tr, p_real[:n]


def main():
    relabel_path = Path(sys.argv[1])
    train, test, hist, perms, in_checks = ta.load_all()
    refs = ta.references(train, test, hist, perms)
    info_r, e_r, tr_r, p_r = ta.load_model(relabel_path, in_checks["inputs_sha256"])
    n = e_r.shape[0]
    assert e_r.shape[2] == 5, "relabel forecasts must contain real + 4 permutation conditions"
    ctx = ta.Context(train, test, hist, perms, refs, n)
    out = {"plan": "v3.19 §7", "n_people": n, "relabel": {"info": info_r}}
    res, arr = {}, {}
    for name, path in (("t5-2b-relabel", relabel_path), ("t5-2b-real", ta.PROBS / "probs-t5-2b-real.npz"),
                       ("t5-2b-perm", ta.PROBS / "probs-t5-2b-perm.npz")):
        info, e, tr, p = ta.load_model(path, in_checks["inputs_sha256"])
        e, tr, p = trimmed(e, tr, p, n)
        r, a = ta.analyse_model(ctx, info, e, tr, 200, refs, p)
        res[name], arr[name] = ta.jsonable(r), a
        out[name] = {"gate": info["gate"], "format": info.get("format"),
                     **{k: res[name][k] for k in ("mse", "delta_P4", "delta_P4CV", "C_tilde_bar", "k_scale")}}
    # ratio with shared person-influence bootstrap weights
    def boot(name):
        k = res[name]["k_scale"]
        return k * (ctx.w @ arr[name]["psi"] / ctx.n), k * arr[name]["cs"].mean()
    br, pr = boot("t5-2b-relabel")
    bb, pb = boot("t5-2b-real")
    ratio_draws = br / bb
    R = pr / pb
    ci = np.quantile(ratio_draws, [0.025, 0.975]).tolist()
    if R >= 0.7 and ci[0] >= 0.5:
        reading = "привязка в основном из данных когорты (R ≥ 0,7 и нижняя граница ≥ 0,5)"
    elif ci[1] <= 0.5:
        reading = "существенная часть привязки опирается на смысл текстов пунктов (верхняя граница ≤ 0,5)"
    else:
        reading = "не различено"
    out["R"] = {"point": float(R), "ci95_person_influence": ci, "reading_v3.19": reading,
                "share_bootstrap_denominator_le_0": float((bb <= 0).mean())}
    out["paired"] = {"C_tilde_bar_relabel_minus_real": ta.paired_contrast(ctx, arr["t5-2b-relabel"], arr["t5-2b-real"],
                                                                         res["t5-2b-relabel"]["k_scale"], res["t5-2b-real"]["k_scale"]),
                     "mse_relabel_minus_real": ta.paired_mse(ctx, arr["t5-2b-relabel"], arr["t5-2b-real"])}
    A = HERE
    (A / "t5-relabel-control.json").write_text(json.dumps(ta.jsonable(out), indent=2, ensure_ascii=False) + "\n")
    f = lambda x: f"{x:+.4f}"  # noqa: E731
    L = ["# T5-2b-relabel: контроль перемаркировки текстов пунктов (v3.19 §7; открытый IPIP-4, разведка)", "",
         f"Люди: первые {n} тестовых IPIP-4. Прогнозы на IPIP-5 не анализируются.", "",
         "| модель | MSE | Δ к P4 [95 %] | Δ к P4-CV | C̃̄ [95 %] | k |", "|---|---|---|---|---|---|"]
    for nm in ("t5-2b-real", "t5-2b-relabel", "t5-2b-perm"):
        r = out[nm]
        L.append(f"| {nm} | {r['mse']:.4f} | {f(r['delta_P4']['mean'])} [{r['delta_P4']['ci95'][0]:+.3f}; {r['delta_P4']['ci95'][1]:+.3f}] | "
                 f"{f(r['delta_P4CV']['mean'])} | {r['C_tilde_bar']['mean']:.4f} [{r['C_tilde_bar']['ci95'][0]:.4f}; {r['C_tilde_bar']['ci95'][1]:.4f}] | {r['k_scale']:.3f} |")
    L += ["", f"**R = C̃̄(relabel)/C̃̄(real) = {R:.3f} [{ci[0]:.3f}; {ci[1]:.3f}]** (общие веса бутстрэпа влияния людей).", "",
          f"Чтение по правилу v3.19 §7 (записано заранее): **{reading}**.", "",
          f"Парная разность C̃̄ (relabel − real): {out['paired']['C_tilde_bar_relabel_minus_real']['C_tilde_bar_50']['mean']:+.4f} "
          f"{out['paired']['C_tilde_bar_relabel_minus_real']['C_tilde_bar_50']['ci95']}; MSE: {out['paired']['mse_relabel_minus_real']}"]
    (A / "t5-relabel-control.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
