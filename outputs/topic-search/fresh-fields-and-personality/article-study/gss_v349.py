"""v3.49: sealed test of the LLM correlation prior on five unread GSS 2024 gender-role items with mixed coding direction; standard wording.
Reuses gss_prior.py verbatim. check | collect SHARD SHARDS | forecast | manifest | run"""
import json, sys
import gss_prior as gp

gp.W = gp.ROOT / "work/gss/v349"; gp.MAN = gp.HERE / "gss2024-v349-manifest.json"; gp.OUT = gp.HERE / "gss-v349-results.json"
gp.HIST = ["polviews", "partyid", "attend", "god"]; gp.TGT = ["fefam", "fepresch", "fechld", "fehire", "meovrwrk"]; gp.ITEMS = gp.HIST + gp.TGT
A4 = "(1 = strongly agree, 2 = agree, 3 = disagree, 4 = strongly disagree)"; A5 = "(1 = strongly agree, 2 = agree, 3 = neither agree nor disagree, 4 = disagree, 5 = strongly disagree)"
gp.TEXT.update({"fefam": f"It is much better for everyone involved if the man is the achiever outside the home and the woman takes care of the home and family {A4}",
                "fepresch": f"A preschool child is likely to suffer if his or her mother works {A4}",
                "fechld": f"A working mother can establish just as warm and secure a relationship with her children as a mother who does not work {A4}",
                "fehire": f"Because of past discrimination, employers should make special efforts to hire and promote qualified women {A5}",
                "meovrwrk": f"Family life often suffers because men concentrate too much on their work {A5}"})
_run = gp.run


def run():
    _run(); o = json.loads(gp.OUT.read_text()); o["plan"] = "v3.49"; o["H58"] = o.pop("H30")
    v = o["N"]["50"]["LLMfair_minus_LWfair"] if "50" in o["N"] else o["N"][50]["LLMfair_minus_LWfair"]
    o["H59"] = {"delta_50": v["delta_median"], "ci95": v["ci95"], "verdict": "confirmed" if v["ci95"][1] < 0 else "refuted" if v["ci95"][0] > 0 else "insufficient precision"}
    gp.OUT.write_text(json.dumps(o, indent=1) + "\n"); print("H58", o["H58"], "H59", o["H59"])


def manifest():
    gp.manifest(); m = json.loads(gp.MAN.read_text()); m["plan"] = "input/ideas/text-vs-cohort-plan-v3.49.md"; m["block"] = "GSS 2024 gender-role items (sealed)"
    m["code_sha256"]["gss_v349.py"] = __import__("hashlib").sha256((gp.HERE / "gss_v349.py").read_bytes()).hexdigest(); gp.MAN.write_text(json.dumps(m, indent=1) + "\n")


if __name__ == "__main__":
    c = sys.argv[1]
    if c == "collect": gp.collect(int(sys.argv[2]), int(sys.argv[3]))
    else: {"check": gp.check, "forecast": gp.forecast, "manifest": manifest, "run": run}[c]()
