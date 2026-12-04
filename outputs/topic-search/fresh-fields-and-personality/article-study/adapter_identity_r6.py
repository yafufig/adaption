"""R6: text vs psychological approaches. Protocol: adapter-identity-r6-protocol.md v1.0.

Subcommands:
  embed     embed the 50 IPIP statements with Qwen3-Embedding-0.6B (local)
  ladder    parts A (cohort curve) and B (ladder of rivals) on one IPIP sample
  structure part C: item-pair similarity from text vs empirical correlations
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.decomposition import FactorAnalysis
from sklearn.linear_model import LinearRegression

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from adapter_identity_audit import grouped_histograms, predict, shuffle_within_key, summary  # noqa: E402
from adapter_identity_ipip import POSITIVE, load_ipip  # noqa: E402
from adapter_identity_ridge_reference import pairs_and_draws  # noqa: E402
import adapter_identity_lora as experiment  # noqa: E402

OFFSETS = {"ipip1": 0, "ipip2": 3600, "ipip3": 7200, "ipip4": 10800}
GRID = (10, 20, 50, 100, 200, 500, 1000, 2000)
SUBSAMPLES = 20
TARGET = np.arange(20, 30)
KEYS = np.concatenate([np.where(np.isin(np.arange(1, 11), POSITIVE[d]), 1.0, -1.0) for d in POSITIVE])
DOMAIN = np.repeat(np.arange(5), 10)


def embed(args):
    import torch
    from transformers import AutoModel, AutoTokenizer
    _, _, statements, *_ = load_ipip(args.root / "ipip50.zip", offset=0)
    tok = AutoTokenizer.from_pretrained(args.model, padding_side="left")
    model = AutoModel.from_pretrained(args.model, torch_dtype=torch.float32).eval()
    with torch.no_grad():
        batch = tok([" ".join(s.split()) for s in statements], padding=True, return_tensors="pt")
        hidden = model(**batch).last_hidden_state[:, -1]
    emb = torch.nn.functional.normalize(hidden, dim=-1).numpy()
    np.save(args.out, emb)
    print(emb.shape)


# ---- rivals -----------------------------------------------------------------

def domain_scores(x, cols):
    keyed = np.where(KEYS[cols] > 0, x, 6 - x)
    return np.column_stack([keyed[:, DOMAIN[cols] == d].mean(axis=1) for d in np.unique(DOMAIN[cols])])


class Rivals:
    """All rivals fitted on one training cohort for one history."""

    def __init__(self, fit, cols, groups, emb):
        self.cols, self.groups = cols, groups
        y = fit[:, TARGET].astype(float)
        self.fit, self.y = fit, y
        self.mean = y.mean(axis=0)
        self.p2 = LinearRegression().fit(domain_scores(fit[:, cols], cols), y)
        fa = FactorAnalysis(n_components=5, random_state=0).fit(fit.astype(float))
        cov = fa.components_.T @ fa.components_ + np.diag(fa.noise_variance_)
        self.fa_mu = fa.mean_
        self.fa_b = cov[np.ix_(TARGET, cols)] @ np.linalg.pinv(cov[np.ix_(cols, cols)])
        # T4: text weights, cohort moments only
        cos = emb[cols] @ emb[TARGET].T
        self.w = np.maximum(cos, 0) ** 2 * np.outer(KEYS[cols], KEYS[TARGET])
        self.mu_h, self.sd_h = fit[:, cols].mean(0), fit[:, cols].std(0) + 1e-8
        self.sd_t = y.std(0)
        raw = self._t4_raw(fit[:, cols])
        self.c = float((raw * (y - self.mean)).sum() / max((raw * raw).sum(), 1e-12))

    def _t4_raw(self, x):
        z = (x - self.mu_h) / self.sd_h
        denom = np.abs(self.w).sum(0)
        return np.where(denom > 0, (z @ self.w) / np.maximum(denom, 1e-12), 0.0) * self.sd_t

    def forecasts(self, x):
        return {
            "P1_item_mean": np.broadcast_to(self.mean, (len(x), len(TARGET))),
            "PS_style_ridge": predict(grouped_histograms(self.fit[:, self.cols], self.groups),
                                      grouped_histograms(x, self.groups), self.y),
            "P2_domain_scores": self.p2.predict(domain_scores(x, self.cols)),
            "P3_factor_model": self.fa_mu[TARGET] + (x - self.fa_mu[self.cols]) @ self.fa_b.T,
            "P4_item_ridge": predict(self.fit[:, self.cols], x, self.y),
            "T4_semantic": self.mean + self.c * self._t4_raw(x),
        }


def ladder(args):
    train, test, statements, histories, *_ = load_ipip(args.root / "ipip50.zip", offset=OFFSETS[args.corpus])
    emb = np.load(args.embeddings)
    truth = test[:, TARGET].astype(float)
    u, v, draws = pairs_and_draws(test, histories)
    # B: full cohort, MSE and pairing contrast
    rng = np.random.default_rng(1974)
    per_person, assign_real, assign_perm = {}, {}, {}
    for cols, groups in histories:
        rivals = Rivals(train, cols, groups, emb)
        known = test[:, cols]
        perms = [shuffle_within_key(known, groups, rng) for _ in range(4)]
        real = rivals.forecasts(known)
        permuted = [rivals.forecasts(p) for p in perms]
        for name, pred in real.items():
            per_person.setdefault(name, []).append(np.square(pred - truth).mean(axis=1))
            assign_real.setdefault(name, []).append(experiment.scores(pred, truth, u, v)[1])
            avg = np.mean([p[name] for p in permuted], axis=0)
            assign_perm.setdefault(name, []).append(experiment.scores(avg, truth, u, v)[1])
    person = {k: np.mean(x, axis=0) for k, x in per_person.items()}
    n = len(test)
    pdraws = np.random.default_rng(42).integers(n, size=(10000, n))
    boot = lambda x: {"mean": float(x.mean()), "ci95": np.quantile(x[pdraws].mean(axis=1), [.025, .975]).tolist()}
    part_b = {name: {"mse": float(person[name].mean()),
                     "mse_minus_P4": boot(person[name] - person["P4_item_ridge"]),
                     "pairing_contrast": summary(np.column_stack(assign_real[name]) - np.column_stack(assign_perm[name]), draws),
                     "centered_assignment": summary(np.column_stack(assign_real[name]), draws)}
              for name in person}
    part_b["primary_P2_minus_P4"] = boot(person["P2_domain_scores"] - person["P4_item_ridge"])
    # A: cohort curve
    curve = {}
    local = {}
    srng = np.random.default_rng(6060)
    for size in GRID:
        reps = 1 if size == len(train) else SUBSAMPLES
        rows = {}
        for r in range(reps):
            idx = np.arange(len(train)) if reps == 1 else srng.choice(len(train), size, replace=False)
            errs = {}
            for cols, groups in histories:
                try:
                    preds = Rivals(train[idx], cols, groups, emb).forecasts(test[:, cols])
                except Exception as error:  # report instability as is
                    preds = {}
                    print("fit failed", size, r, error, flush=True)
                for name, pred in preds.items():
                    errs.setdefault(name, []).append(np.square(pred - truth).mean(axis=1))
            for name, e in errs.items():
                if len(e) == len(histories):
                    rows.setdefault(name, []).append(np.mean(e, axis=0))
        local[size] = {k: np.array(x) for k, x in rows.items()}
        curve[size] = {k: {"median": float(np.median(x.mean(axis=1))),
                           "p10": float(np.quantile(x.mean(axis=1), .1)),
                           "p90": float(np.quantile(x.mean(axis=1), .9)),
                           "fits": int(len(x))} for k, x in local[size].items()}
        print(size, {k: round(c["median"], 4) for k, c in curve[size].items()}, flush=True)
    result = {"protocol": "adapter-identity-r6-protocol.md v1.0", "corpus": args.corpus,
              "status": "confirmatory (fresh)" if args.corpus == "ipip4" else "replication on opened sample",
              "people": int(n), "pairs": int(len(u)), "part_B_full_cohort": part_b,
              "part_A_cohort_curve": {str(k): v for k, v in curve.items()}}
    with args.output.open("x") as stream:
        stream.write(json.dumps(result, indent=1) + "\n")
    np.save(args.local, np.array({"curve": local, "full": person}, dtype=object), allow_pickle=True)


def structure(args):
    train, _, statements, *_ = load_ipip(args.root / "ipip50.zip", offset=OFFSETS[args.corpus])
    emb = np.load(args.embeddings)
    corr = np.corrcoef(train.T.astype(float))
    iu = np.triu_indices(50, 1)
    sources = {"embedding_signed": (emb @ emb.T) * np.outer(KEYS, KEYS), "embedding_unsigned": emb @ emb.T}
    if args.llm:
        sources.update({f"llm_{m}": np.array(json.loads(Path(args.llm).read_text())[m]) for m in
                        json.loads(Path(args.llm).read_text())})
    from scipy.stats import pearsonr, spearmanr
    rng = np.random.default_rng(42)
    out = {}
    same = DOMAIN[iu[0]] == DOMAIN[iu[1]]
    for name, sim in sources.items():
        a, b = sim[iu], corr[iu]
        ok = np.isfinite(a)
        boot = []
        for _ in range(1000):
            items = rng.choice(50, 50, replace=True)
            sub = np.zeros((50, 50), bool); sub[np.ix_(items, items)] = True
            m = sub[iu] & ok
            if m.sum() > 10:
                boot.append(pearsonr(a[m], b[m])[0])
        out[name] = {"pearson": float(pearsonr(a[ok], b[ok])[0]), "spearman": float(spearmanr(a[ok], b[ok])[0]),
                     "pearson_item_bootstrap_ci95": np.quantile(boot, [.025, .975]).tolist(),
                     "pearson_within_domain": float(pearsonr(a[ok & same], b[ok & same])[0]),
                     "pearson_between_domain": float(pearsonr(a[ok & ~same], b[ok & ~same])[0])}
    result = {"protocol": "adapter-identity-r6-protocol.md v1.0", "part": "C", "corpus": args.corpus,
              "pairs": int(len(iu[0])), "results": out}
    with args.output.open("x") as stream:
        stream.write(json.dumps(result, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    e = sub.add_parser("embed"); e.add_argument("root", type=Path); e.add_argument("model", type=Path); e.add_argument("out", type=Path)
    la = sub.add_parser("ladder"); la.add_argument("root", type=Path); la.add_argument("corpus", choices=tuple(OFFSETS))
    la.add_argument("embeddings", type=Path); la.add_argument("output", type=Path); la.add_argument("local", type=Path)
    st = sub.add_parser("structure"); st.add_argument("root", type=Path); st.add_argument("corpus", choices=tuple(OFFSETS))
    st.add_argument("embeddings", type=Path); st.add_argument("output", type=Path); st.add_argument("--llm")
    args = parser.parse_args()
    {"embed": embed, "ladder": ladder, "structure": structure}[args.command](args)
