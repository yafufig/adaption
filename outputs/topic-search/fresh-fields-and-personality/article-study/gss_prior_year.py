"""Exploratory (after v3.34 failed; GSS 2024 confidence answers are open): does a period-aware prompt fix the prior?
Same items, method and subsample seed as v3.34; only the judgement prompt adds the period. collect SHARD SHARDS | eval"""
import json, sys, hashlib, threading, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import gss_prior as g
import llm_prior_explore as lp

W = g.W.parent / "v334year"
PROMPT = ("Think of U.S. adults answering the General Social Survey in 2021-2024, during the Biden administration, a period of strong partisan "
          "polarization in trust in institutions. Each answer is recorded with the numeric code shown.\n\nItem A: {a}\nItem B: {b}\n\n"
          "Estimate the Pearson correlation between people's coded answers to item A and item B in that period, including its sign, "
          'as a number from -1 to 1. Reply only with JSON: {{"r": <number>}}')


def collect(shard, shards):
    g.W = W; g.PROMPT = PROMPT; g.collect(shard, shards)


def ev():
    g.W = W; P, valid = g.priors(); R = P["llm-mean"]; c = g.cohort(); y = g.test_targets(); t = g.test_hist(); assert (y.id.to_numpy() == t.id.to_numpy()).all()
    Xc, Yc, Xt, Yt = c[g.HIST].to_numpy(float), c[g.TGT].to_numpy(float), t[g.HIST].to_numpy(float), y[g.TGT].to_numpy(float)
    E = np.corrcoef(c[g.ITEMS].to_numpy(float).T); h = len(g.HIST); print("valid", valid, "hist-target agreement r =", round(np.corrcoef(R[:h, h:].ravel(), E[:h, h:].ravel())[0, 1], 3))
    rng = np.random.default_rng(3434); res = {"P4CV": [], "LLMyear": []}
    for N in (20, 50, 100):
        d = []
        for s in range(200):
            ix = rng.choice(len(c), N, replace=False); Xf, Yf = Xc[ix], Yc[ix]
            a = np.square(g.r.tuned(Xf, Yf, Xt, np.arange(N) % 5) - Yt).mean(1); b = np.square(g.fit_kappa(Xf, Yf, Xt, R, (0.25, 0.5, 0.75, 1.0)) - Yt).mean(1); d.append((b - a).mean())
        print(N, "LLMyear minus P4CV median", round(float(np.median(d)), 4), "share better", round(float(np.mean(np.array(d) < 0)), 2), flush=True)


if __name__ == "__main__":
    c = sys.argv[1]; collect(int(sys.argv[2]), int(sys.argv[3])) if c == "collect" else ev()
