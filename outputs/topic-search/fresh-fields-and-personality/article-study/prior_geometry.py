"""Post hoc (2026-12-13): geometry of an elicited correlation prior. Treat the off-diagonal correlations as vectors: rho (cohort truth) and R (prior).
The best attenuated prior kappa* R (kappa* = <R, rho> / <R, R>, as the registered methods choose kappa by CV) leaves squared error
|rho|^2 (1 - cos^2 theta), theta the uncentred angle between R and rho; the zero prior (what a ridge shrinks toward) leaves |rho|^2.
So cos^2 theta is the share of the cohort's correlation structure the prior knows in advance, and the attenuated prior beats a sample of N
people on these entries while N < N_b = sum (1 - rho^2)^2 / (|rho|^2 (1 - cos^2 theta)). Computed for the IPIP-4 prior (H26, H27 helped)
and the GSS v3.34 prior (H30 failed), by block."""
import json, sys
import numpy as np
def geo(R, rho):
    c2 = float(np.dot(R, rho) ** 2 / (np.dot(R, R) * np.dot(rho, rho))); n2 = float(np.dot(rho, rho))
    return {"n": int(rho.size), "cos2": c2, "kappa_star": float(np.dot(R, rho) / np.dot(R, R)), "sign_agree": float(np.mean(np.sign(R) == np.sign(rho))),
            "mean_abs_rho": float(np.abs(rho).mean()), "N_b_attenuated": float(((1 - rho ** 2) ** 2).sum() / (n2 * (1 - c2))), "N_b_zero_prior": float(((1 - rho ** 2) ** 2).sum() / n2)}
out = {"note": __doc__}
which = sys.argv[1]
if which == "ipip":
    import llm_prior_explore as lp, reserve2 as r
    from adapter_identity_ipip import load_ipip
    train, *_ = load_ipip(r.ARCH, offset=10800); emp = np.corrcoef(train.T.astype(float)); P = lp.priors(); iu = np.triu_indices(50, 1)
    for k in ("llm-mean", "key"): out[k] = geo(P[k][iu], emp[iu]); print("ipip", k, {q: round(v, 3) for q, v in out[k].items()})
    json.dump(out, open("prior-geometry-ipip.json", "w"), indent=1)
else:
    import gss_prior as g
    P, valid = g.priors(); R = P["llm-mean"]; c = g.cohort(); E = np.corrcoef(c[g.ITEMS].to_numpy(float).T); h = len(g.HIST)
    for k, (a, b) in {"hist_x_target": (slice(0, h), slice(h, None)), "within_hist": (slice(0, h), slice(0, h)), "within_target": (slice(h, None), slice(h, None))}.items():
        Rb, Eb = R[a, b], E[a, b]
        if k != "hist_x_target": iu = np.triu_indices_from(Rb, 1); Rb, Eb = Rb[iu], Eb[iu]
        out[k] = geo(np.ravel(Rb), np.ravel(Eb)); print("gss", k, {q: round(v, 3) for q, v in out[k].items()})
    json.dump(out, open("prior-geometry-gss.json", "w"), indent=1)
