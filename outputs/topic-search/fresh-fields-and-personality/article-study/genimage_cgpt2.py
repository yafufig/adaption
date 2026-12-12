"""v3.50 (exploratory, pre-specified): the v3.40 counterfactual image swaps for the NEXT 10 base persons (11-20 in the same order),
then the v3.40 analysis on all 20 persons pooled. build | combine | rate SHARD SHARDS | analyse   (plan: input/ideas/text-vs-cohort-plan-v3.50.md)"""
import json, shutil, sys
import numpy as np
import genimage_cgpt as g1

W1 = g1.W; W2 = g1.gp.g.ROOT / "work/genimage-cgpt2"; WC = g1.gp.g.ROOT / "work/genimage-cgpt-all"


def build():
    d = g1.gp.load(); base, _ = g1.gp.split(d)
    pick = [i for i in sorted(base) if int(d.at[i, "relig"]) in g1.REL and d.at[i, "race4"] in g1.RACEW][10:20]
    V = {}
    for i in pick:
        t = {c: d.at[i, c] for c in ("sex", "age", "race4", "born", "relig", "degree", "region")}; t = {k: (v if isinstance(v, str) else float(v)) for k, v in t.items()}
        for f, levels in g1.FAM.items():
            for lv in levels:
                a = dict(t); a["politics"] = None
                if f == "politics": a["politics"] = lv
                else: a[f] = lv if isinstance(lv, str) else float(lv)
                k = f"{i}|{int(a['sex'])}|{a['race4']}|{int(a['born'])}|{int(a['relig'])}|{a['politics'] or '-'}"; V[k] = {"key": k, "row": int(i), "attrs": {kk: (vv if (vv is None or isinstance(vv, str)) else float(vv)) for kk, vv in a.items()}}
    L = list(V.values()); perm = np.random.default_rng(5050).permutation(len(L))
    for n, j in enumerate(perm): L[j]["id"] = f"{110 + n:03d}"
    L.sort(key=lambda v: v["id"])
    for v in L: v["prompt"] = g1.PROMPT.format(p=g1.text(v["attrs"]))
    (W2 / "img").mkdir(parents=True, exist_ok=True); json.dump(L, open(W2 / "prompts.json", "w"), indent=1); print(len(pick), "persons;", len(L), "images"); print(L[0]["prompt"])


def combine():
    """Pool v3.40 and v3.50 prompts, images and ratings in one directory for the shared analysis code."""
    (WC / "img").mkdir(parents=True, exist_ok=True)
    P = json.load(open(W1 / "prompts.json")) + json.load(open(W2 / "prompts.json")); json.dump(P, open(WC / "prompts.json", "w"), indent=1)
    for src in (W1, W2):
        for f in (src / "img").glob("*.jpg"): shutil.copy2(f, WC / "img" / f.name)
        for f in src.glob("ratings-*.jsonl"): shutil.copy2(f, WC / f"ratings-{src.name}-{f.name[8:]}")
    ref = []
    for src in (W1, W2):
        if (src / "refused.json").exists(): ref += json.load(open(src / "refused.json"))
    json.dump(ref, open(WC / "refused.json", "w"))
    print(len(P), "prompts;", len(list((WC / "img").glob("*.jpg"))), "images")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "build": build()
    elif a[0] == "combine": combine()
    elif a[0] == "rate": g1.W = W2; g1.rate(int(a[1]), int(a[2]))
    elif a[0] == "analyse": g1.W = WC; g1.OUT = g1.HERE / "genimage-cgpt-all-results.json"; g1.analyse()
