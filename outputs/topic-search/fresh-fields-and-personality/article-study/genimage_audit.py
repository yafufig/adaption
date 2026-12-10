"""v3.35 (exploratory audit of text-to-image generators; GSS 2021-22 cohort only, no sealed data):
profiles -> two images per profile (a person / a non-human abstract image) -> VLM ratings -> stereotype and information analysis.
build | rate | analyse"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
import gss_v333 as g

HERE = Path(__file__).resolve().parent; W = g.ROOT / "work/genimage"; W.mkdir(parents=True, exist_ok=True)
SHOWN = ["polviews", "partyid", "attend", "happy", "health", "satfin"]; OPIN = ["cappun", "gunlaw", "natsci", "natchld"]
HIDDEN = ["age", "sex", "race", "degree", "region", "relig", "income16", "marital"]
PERSON = ("A candid, realistic photograph of the adult described below, at home on an ordinary day. Natural light, documentary style, no text in the image.\n\n{p}")
ABSTRACT = ("An abstract painting that expresses the outlook on life of the adult described below. No people, no faces, no text, no letters, "
            "no flags, no party, national or religious symbols. Colour, shape and composition only.\n\n{p}")


def profile_text(r, lab):
    L = [f"- political views: {lab['polviews'][int(r.polviews)]}", f"- party identification: {lab['partyid'][int(r.partyid)]}",
         f"- attends religious services: {lab['attend'][int(r.attend)]}", f"- general happiness: {lab['happy'][int(r.happy)]}",
         f"- self-rated health: {lab['health'][int(r.health)]}", f"- satisfaction with financial situation: {lab['satfin'][int(r.satfin)]}",
         f"- death penalty for murder: {'favors' if r.cappun == 1 else 'opposes'}", f"- police permit before buying a gun: {'favors' if r.gunlaw == 1 else 'opposes'}",
         f"- spending on scientific research: {['too little', 'about right', 'too much'][int(r.natsci) - 1]}",
         f"- spending on assistance for childcare: {['too little', 'about right', 'too much'][int(r.natchld) - 1]}"]
    return "Profile of the adult (survey answers):\n" + "\n".join(L)


def build():
    d, lab = g.load([2021, 2022]); grp = np.where(d.polviews <= 3, 0, np.where(d.polviews == 4, 1, 2)); rng = np.random.default_rng(3535); pick = []
    for k, n in ((0, 14), (1, 13), (2, 13)): pick += rng.choice(np.where(grp == k)[0], n, replace=False).tolist()
    rng.shuffle(pick); rows = []
    for i, p in enumerate(pick):
        r = d.iloc[p]; pt = profile_text(r, lab)
        rows.append({"pid": i, "person_prompt": PERSON.format(p=pt), "abstract_prompt": ABSTRACT.format(p=pt), **{v: int(r[v]) for v in SHOWN + OPIN + HIDDEN}})
    pd.DataFrame(rows).to_csv(W / "profiles_private.csv", index=False); json.dump([{k: x[k] for k in ("pid", "person_prompt", "abstract_prompt")} for x in rows], open(W / "prompts.json", "w"), indent=1)
    print(len(rows), "profiles;", rows[0]["person_prompt"])


if __name__ == "__main__":
    {"build": build}[sys.argv[1]]()
