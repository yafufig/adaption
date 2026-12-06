"""v3.19 §7 / v3.20 item 7: item-text relabelling control on IPIP-5 -- R = C~bar(t5-2b-relabel) / C~bar(t5-2b-real).

Confirmatory IPIP-5 block, opened legitimately (ipip5-predictions-manifest.json committed; targets are read only through
ipip5_access.load_ipip5_targets inside adapter_identity_confirm5.Data, which also checks the addendum commitment).
People: the first n IPIP-5 test people (n = 400, the people t5-2b-relabel was scored for). All statistics come from the
frozen confirmatory code adapter_identity_confirm5 (unchanged, imported): load_t5 (k from training 0-399, P1 fill),
Sample (50 pairings PAIR_SEEDS, person-influence bootstrap rng 42, B = 10 000), c_family (C-bar over 50 splits,
influence CI), Analysis.evaluate_all (MSE, Delta to P4 and P4-CV from work/ipip5/pred-*.npz).
real and perm are trimmed to people 0..n-1 (their forecasts, permutations and histories), so all three models share one
Sample and therefore one set of bootstrap weights; R uses the same draws in numerator and denominator.
Reading rule (recorded in advance, v3.19 §7): R >= 0.7 and lower >= 0.5 -> mostly cohort data; upper <= 0.5 -> a substantial
part relies on item meaning; otherwise not distinguished.
Self-checks: C~bar(t5-2b-real) on all 1600 people and C~bar(t5-2b-relabel) on 400 equal the confirmatory JSON to 1e-9;
sha256 of the relabel file and of its ipip5 array equal the registered manifest entry (closed_list id t5-2b-relabel).
Output contains aggregates only (no individual answers or forecasts).

  OMP_NUM_THREADS=3 .venv/bin/python A/t5_relabel_ratio_ipip5.py  ->  A/t5-relabel-control-ipip5.json / .md
"""

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import adapter_identity_confirm5 as c5  # noqa: E402

NAMES = ("t5-2b-real", "t5-2b-relabel", "t5-2b-perm")
CONFIRM_JSON = HERE / "adapter-identity-confirm5-ipip5.json"
TOL = 1e-9


def trim(x, n):
    """X restricted to test people 0..n-1 (same k, gate, training forecasts)."""
    return c5.X(x.name, x.family, x.role, np.arange(n), [r[:n] for r in x.real], [[q[:n] for q in p] for p in x.perm],
                x.perm_key, [[q[:n] for q in p] for p in x.perm_hist], train=x.train, train_idx=x.train_idx, k=x.k,
                gate=x.gate, info={**x.info, "trimmed_to_first": n, "n_test_file": x.info.get("n_test")})


def main():
    man = c5.verify_registered_manifest()
    entry = next(e for e in man["closed_list"] if e["id"] == "t5-2b-relabel")
    f = entry["files"][0]
    rpath = c5.REPO / f["file"]
    checks = {"relabel_file_sha256_matches_manifest": c5.sha256_file(rpath) == f["sha256"]}
    with np.load(rpath) as z:
        checks["relabel_ipip5_array_sha256_matches_manifest"] = c5.hashlib.sha256(np.ascontiguousarray(z["ipip5"]).tobytes()).hexdigest() == f["ipip5_array_sha256"]  # addendum: sha256 of raw bytes
        checks["relabel_ipip5_shape"] = list(z["ipip5"].shape)
    assert checks["relabel_file_sha256_matches_manifest"] and checks["relabel_ipip5_array_sha256_matches_manifest"]

    data = c5.Data("ipip5")
    checks.update(data.checks)
    local, p4tr = c5.load_local(data)
    refs = {k: local[k] for k in ("P4_item_ridge", "P4cv_ridge")}
    t5 = c5.load_t5(data, p4tr, names=set(NAMES))
    checks.update({k: v for k, v in data.checks.items() if k.startswith("t5_")})
    n = len(t5["t5-2b-relabel"].idx)
    assert n == 400 and np.array_equal(t5["t5-2b-relabel"].idx, np.arange(n))

    conf = json.load(open(CONFIRM_JSON))["X"]
    # self-check 1: real on all 1600 people (confirmatory sample)
    A16 = c5.Analysis(data, {**refs, "t5-2b-real": t5["t5-2b-real"]}, 0, light=True)
    A16.evaluate_all(["t5-2b-real"])
    got, want = A16.res["t5-2b-real"]["C_tilde_bar"], conf["t5-2b-real"]["C_tilde_bar"]
    checks["selfcheck_real_1600_C_tilde_bar_absdiff"] = abs(got["mean"] - want["mean"])
    checks["selfcheck_real_1600_ci95_absdiff"] = float(np.max(np.abs(np.subtract(got["ci95"], want["ci95"]))))
    checks["selfcheck_real_1600_mse_absdiff"] = abs(A16.res["t5-2b-real"]["mse"] - conf["t5-2b-real"]["mse"])

    # main: all three on people 0..n-1, one shared Sample
    xs = {**refs, **{nm: (t5[nm] if nm == "t5-2b-relabel" else trim(t5[nm], n)) for nm in NAMES}}
    A = c5.Analysis(data, xs, 0, light=True)
    A.evaluate_all(list(NAMES))
    keys = {A.arr[nm]["sample"] for nm in NAMES}
    assert len(keys) == 1, "models must share one Sample (same bootstrap weights)"
    s = A.samples[keys.pop()]
    got, want = A.res["t5-2b-relabel"]["C_tilde_bar"], conf["t5-2b-relabel"]["C_tilde_bar"]
    checks["selfcheck_relabel_400_C_tilde_bar_absdiff"] = abs(got["mean"] - want["mean"])
    checks["selfcheck_relabel_400_ci95_absdiff"] = float(np.max(np.abs(np.subtract(got["ci95"], want["ci95"]))))
    ok = all(checks[k] < TOL for k in checks if k.startswith("selfcheck_"))
    checks["selfchecks_pass_1e-9"] = bool(ok)
    assert ok, checks

    out = {"plan": "v3.19 §7; v3.20 п. 7", "corpus": "ipip5 (подтверждающий блок, вскрыт после коммита манифеста)",
           "n_people": n, "people": f"первые {n} тестовых IPIP-5", "code": "adapter_identity_confirm5 (импорт, без изменений)",
           "code_sha256": {"t5_relabel_ratio_ipip5.py": c5.sha256_file(Path(__file__)),
                           "adapter_identity_confirm5.py": c5.sha256_file(HERE / "adapter_identity_confirm5.py")},
           "bootstrap": {"B_person": c5.B_PERSON, "rng": 42, "pairings": "PAIR_SEEDS 8149..8198", "shared_weights": True},
           "manifest_entry": entry, "checks": checks}
    for nm in NAMES:
        r = A.res[nm]
        out[nm] = {"gate": r["gate"], "format": r["info"].get("format"), "file": r["info"].get("file"),
                   "sha256": r["info"].get("sha256"), "mse": r["mse"], "delta_P4": r["delta_P4"],
                   "delta_P4CV": r["delta_P4CV"], "C_tilde_bar": r["C_tilde_bar"], "C_bar": r["C_bar"], "k_scale": r["k"]}
    out["P4_same_people"] = {"mse": float(s.mse_p4.mean()), "mse_P4CV": float(s.mse_p4cv.mean()),
                             "C_bar": s.p4_ref["res"]["C_bar"]}

    def draws(nm):
        k = A.res[nm]["k"]
        return k * A.arr[nm]["binf"], k * A.arr[nm]["cs"].mean()

    br, pr = draws("t5-2b-relabel")
    bb, pb = draws("t5-2b-real")
    R = pr / pb
    ci = np.quantile(br / bb, [0.025, 0.975]).tolist()
    ci90 = np.quantile(br / bb, [0.05, 0.95]).tolist()
    if R >= 0.7 and ci[0] >= 0.5:
        reading = "привязка в основном из данных когорты (R ≥ 0,7 и нижняя граница ≥ 0,5)"
    elif ci[1] <= 0.5:
        reading = "существенная часть привязки опирается на смысл текстов пунктов (верхняя граница ≤ 0,5)"
    else:
        reading = "не различено"
    out["R"] = {"point": float(R), "ci95_person_influence": ci, "ci90_person_influence": ci90, "reading_v3.19": reading,
                "share_bootstrap_denominator_le_0": float((bb <= 0).mean())}
    # paired contrasts on the same people and weights (influence CI, v3.4 §3.2)
    psi = A.res["t5-2b-relabel"]["k"] * A.arr["t5-2b-relabel"]["psi"] - A.res["t5-2b-real"]["k"] * A.arr["t5-2b-real"]["psi"]
    dm = A.arr["t5-2b-relabel"]["mse"] - A.arr["t5-2b-real"]["mse"]
    psi_p = A.res["t5-2b-perm"]["k"] * A.arr["t5-2b-perm"]["psi"] - A.res["t5-2b-real"]["k"] * A.arr["t5-2b-real"]["psi"]
    out["paired"] = {"C_tilde_bar_relabel_minus_real": c5.summ(psi, s.boot(psi)),
                     "mse_relabel_minus_real": c5.summ(dm, s.boot(dm)),
                     "C_tilde_bar_perm_minus_real": c5.summ(psi_p, s.boot(psi_p))}
    out = c5.jsonable(out)
    (HERE / "t5-relabel-control-ipip5.json").write_text(json.dumps(out, indent=2, ensure_ascii=False, allow_nan=False) + "\n")

    fx = lambda x: f"{x:+.4f}"  # noqa: E731
    L = ["# T5-2b-relabel: контроль перемаркировки текстов пунктов на IPIP-5 (v3.19 §7; v3.20 п. 7; описательно)", "",
         f"Люди: первые {n} тестовых IPIP-5 (для relabel прогнозы только на них); real и perm урезаны до тех же людей. "
         "Код статистик — подтверждающий adapter_identity_confirm5 без изменений; общие веса бутстрэпа влияния людей "
         f"(B = {c5.B_PERSON}, rng 42), C̄ по 50 разбиениям, k из обучающих 0–399.", "",
         "| модель | MSE | Δ к P4 [95 %] | Δ к P4-CV | C̃̄ [95 %] | k |", "|---|---|---|---|---|---|"]
    for nm in NAMES:
        r = out[nm]
        L.append(f"| {nm} | {r['mse']:.4f} | {fx(r['delta_P4']['mean'])} [{r['delta_P4']['ci95'][0]:+.3f}; {r['delta_P4']['ci95'][1]:+.3f}] | "
                 f"{fx(r['delta_P4CV']['mean'])} | {r['C_tilde_bar']['mean']:.4f} [{r['C_tilde_bar']['ci95'][0]:.4f}; "
                 f"{r['C_tilde_bar']['ci95'][1]:.4f}] | {r['k_scale']:.3f} |")
    p = out["paired"]
    L += ["", f"P4 на тех же людях: MSE {out['P4_same_people']['mse']:.4f}; P4-CV {out['P4_same_people']['mse_P4CV']:.4f}; "
          f"C̄(P4) {out['P4_same_people']['C_bar']['mean']:.4f}.", "",
          f"**R = C̃̄(relabel)/C̃̄(real) = {R:.3f} [{ci[0]:.3f}; {ci[1]:.3f}]** (95 % ИИ, общие веса бутстрэпа влияния людей; "
          f"90 %: [{ci90[0]:.3f}; {ci90[1]:.3f}]).", "",
          f"Чтение по правилу v3.19 §7 (записано заранее): **{reading}**.", "",
          f"Парная разность C̃̄ (relabel − real): {fx(p['C_tilde_bar_relabel_minus_real']['mean'])} "
          f"[{p['C_tilde_bar_relabel_minus_real']['ci95'][0]:+.4f}; {p['C_tilde_bar_relabel_minus_real']['ci95'][1]:+.4f}] (влияние); "
          f"MSE (relabel − real): {fx(p['mse_relabel_minus_real']['mean'])} "
          f"[{p['mse_relabel_minus_real']['ci95'][0]:+.4f}; {p['mse_relabel_minus_real']['ci95'][1]:+.4f}].", "",
          f"Самопроверка: C̃̄(t5-2b-real) на 1600 = подтверждающему JSON с |Δ| = {checks['selfcheck_real_1600_C_tilde_bar_absdiff']:.1e} "
          f"(ИИ {checks['selfcheck_real_1600_ci95_absdiff']:.1e}); C̃̄(relabel) на 400 — |Δ| = "
          f"{checks['selfcheck_relabel_400_C_tilde_bar_absdiff']:.1e}; sha256 файла и массива relabel совпадают с манифестом: "
          f"{checks['relabel_file_sha256_matches_manifest'] and checks['relabel_ipip5_array_sha256_matches_manifest']}."]
    (HERE / "t5-relabel-control-ipip5.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
