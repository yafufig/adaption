"""Exploratory (post hoc, 2026-12-12): how much of a digital twin's accuracy on Twin-2K-500 purchase decisions comes from knowing the PERSON
rather than the OFFER? Squared-error decomposition within strata S (empirical, equal weights, divisor n):
  MSE = M + Vy + Vp - G,  G = 2 E[Cov(Y, P | S)];  a uniform within-S permutation of predictions keeps M, Vy, Vp and removes G in expectation,
so for binary hard answers G is the accuracy (in share points) lost by shuffling predictions among people who saw the same S.
Strata: position (question slot), offer (product x price text), position x offer. Reads the public wave_split parquet (offers, human answers)
and the authors' released twin answers. Writes twin-g-results.json (aggregates only)."""
import glob, json, re
import numpy as np, pandas as pd
from pathlib import Path
HERE = Path(__file__).resolve().parent; T = HERE.parent.parent.parent.parent / "work/twin2k"
rows = []
for f in sorted(glob.glob(str(T / "wave_split/*.parquet"))):
    d = pd.read_parquet(f, columns=["pid", "wave4_Q_wave4_A"])
    for pid, js in zip(d.pid, d.wave4_Q_wave4_A):
        for blk in json.loads(js):
            if not blk.get("BlockName", "").startswith("Product"): continue
            for q in blk["Questions"]:
                m = re.fullmatch(r"QID9_(\d+)", q.get("QuestionID", ""))
                if not m or "Answers" not in q: continue
                txt = q["QuestionText"]; prod = re.search(r"see the following product in that category: (.*?)\. The product is priced at", txt); price = re.search(r"priced at: \$([\d.,]+)", txt)
                rows.append({"pid": int(pid), "pos": int(m.group(1)), "product": prod.group(1) if prod else txt[:80], "price": price.group(1) if price else "",
                             "y_json": 1 if q["Answers"]["SelectedByPosition"] == 1 else 0})
R = pd.DataFrame(rows); R["offer"] = R["product"] + " @ " + R["price"]
print("records", len(R), "people", R.pid.nunique(), "offers", R.offer.nunique(), "products", R["product"].nunique())
def read(p):
    v = pd.read_csv(p, low_memory=False); v["TWIN_ID"] = pd.to_numeric(v.TWIN_ID, errors="coerce"); v = v.dropna(subset=["TWIN_ID"]); v["TWIN_ID"] = v.TWIN_ID.astype(int)
    return v.set_index("TWIN_ID")[[f"{k}_Q295" for k in range(1, 41)]].apply(pd.to_numeric, errors="coerce")
base = T / "LLM_simulation_results/llm_simulations_all_specifications"
H = read(base / "JSON Persona - GPT4.1/csv_comparison/csv_formatted/responses_wave4_formatted.csv")
E = read(base / "JSON Persona - GPT4.1/csv_comparison/csv_formatted/responses_wave1_3_formatted.csv")
look = lambda M, r: M.at[r.pid, f"{r.pos}_Q295"] if r.pid in M.index else np.nan
R["y_csv"] = [look(H, r) for r in R.itertuples()]; R["earlier"] = [look(E, r) for r in R.itertuples()]
agree = float(((R.y_csv == 1) == (R.y_json == 1)).mean()); print("JSON vs CSV human answer agreement", round(agree, 5), "missing csv", int(R.y_csv.isna().sum()))
def decomp(df, pcol, S):
    y = df.y_json.to_numpy(float); p = df[pcol].to_numpy(float); g = df.groupby(S)
    yb = g.y_json.transform("mean").to_numpy(); pb = g[pcol].transform("mean").to_numpy()
    M = np.mean((pb - yb) ** 2); Vy = np.mean((y - yb) ** 2); Vp = np.mean((p - pb) ** 2); G = 2 * np.mean((y - yb) * (p - pb))
    mse = np.mean((y - p) ** 2); assert abs(mse - (M + Vy + Vp - G)) < 1e-9
    return {"accuracy": float(1 - mse), "M": float(M), "Vy": float(Vy), "Vp": float(Vp), "G": float(G), "G_gt_Vp": bool(G > Vp), "n": int(len(df))}
def boot_diff(df, a, b, S, B=1000):
    """Person-cluster bootstrap of the difference in accuracy and in G between two prediction columns on the same records."""
    pids = df.pid.unique(); rng = np.random.default_rng(42); idx = {p: i for i, p in enumerate(pids)}; grp = df.groupby("pid").indices; out = []
    for _ in range(B):
        take = np.concatenate([grp[p] for p in rng.choice(pids, len(pids))]); s = df.iloc[take]
        da, db = decomp(s, a, S), decomp(s, b, S); out.append((da["accuracy"] - db["accuracy"], da["G"] - db["G"]))
    o = np.array(out); return {"acc_diff_ci95": np.quantile(o[:, 0], [.025, .975]).tolist(), "G_diff_ci95": np.quantile(o[:, 1], [.025, .975]).tolist()}
res = {"note": __doc__, "records": int(len(R)), "people": int(R.pid.nunique()), "offers": int(R.offer.nunique()), "json_csv_agreement": agree, "models": {}}
specs = sorted(p.split("/")[-4] for p in glob.glob(str(base / "*/csv_comparison/csv_formatted/responses_llm_imputed_formatted.csv")))
for sp in specs:
    P = read(base / sp / "csv_comparison/csv_formatted/responses_llm_imputed_formatted.csv"); col = "p_" + sp
    R[col] = [(1.0 if v == 1 else 0.0) if v == v else np.nan for v in (look(P, r) for r in R.itertuples())]
    df = R.dropna(subset=[col]); res["models"][sp] = {S if isinstance(S, str) else "+".join(S): decomp(df, col, S) for S in ("pos", "offer", ["pos", "offer"])}
df = R.dropna(subset=["earlier"]).copy(); df["p_earlier"] = (df.earlier == 1).astype(float)
res["models"]["earlier answer (retest benchmark)"] = {S if isinstance(S, str) else "+".join(S): decomp(df, "p_earlier", S) for S in ("pos", "offer", ["pos", "offer"])}
a, b = "p_JSON Persona - GPT4.1", "p_JSON Persona (Predicted Output) - GPT4.1"
both = R.dropna(subset=[a, b]); res["pair_gpt41"] = {"records": int(len(both)), "people": int(both.pid.nunique()), "A": decomp(both, a, "offer"), "B": decomp(both, b, "offer"), **boot_diff(both, a, b, "offer")}
json.dump(res, open(HERE / "twin-g-results.json", "w"), indent=1)
for m, v in res["models"].items(): print(f"{m[:52]:52s} acc {v['offer']['accuracy']:.4f}  G|pos {100*v['pos']['G']:6.2f}  G|offer {100*v['offer']['G']:5.2f}  G|pos+offer {100*v['pos+offer']['G']:5.2f}  Vp|offer {100*v['offer']['Vp']:5.2f}")
print("pair", json.dumps({k: res["pair_gpt41"][k] for k in ("records", "people", "acc_diff_ci95", "G_diff_ci95")}), res["pair_gpt41"]["A"]["accuracy"], res["pair_gpt41"]["B"]["accuracy"], res["pair_gpt41"]["A"]["G"], res["pair_gpt41"]["B"]["G"])
