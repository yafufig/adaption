"""v3.47: second sealed test of the language-model correlation prior, on six unread GSS 2024 abortion items.
Reuses gss_prior.py (v3.34) verbatim with new items, cache and manifest. check | collect SHARD SHARDS | forecast | manifest | run"""
import json, sys
import gss_prior as gp

gp.W = gp.ROOT / "work/gss/v347"; gp.MAN = gp.HERE / "gss2024-v347-manifest.json"; gp.OUT = gp.HERE / "gss-v347-results.json"
gp.HIST = ["polviews", "partyid", "attend", "god"]
gp.TGT = ["abdefect", "abnomore", "abhlth", "abpoor", "abrape", "absingle"]
gp.ITEMS = gp.HIST + gp.TGT
AB = "Should it be possible for a pregnant woman to obtain a legal abortion if {} (1 = yes, 2 = no)"
gp.TEXT.update({"abdefect": AB.format("there is a strong chance of serious defect in the baby?"),
                "abnomore": AB.format("she is married and does not want any more children?"),
                "abhlth": AB.format("the woman's own health is seriously endangered by the pregnancy?"),
                "abpoor": AB.format("the family has a very low income and cannot afford any more children?"),
                "abrape": AB.format("she became pregnant as a result of rape?"),
                "absingle": AB.format("she is not married and does not want to marry the man?")})
_run = gp.run


def run():
    _run(); o = json.loads(gp.OUT.read_text()); o["plan"] = "v3.47"; o["H56"] = o.pop("H30"); gp.OUT.write_text(json.dumps(o, indent=1) + "\n"); print("H56", o["H56"])


def manifest():
    gp.manifest(); m = json.loads(gp.MAN.read_text()); m["plan"] = "input/ideas/text-vs-cohort-plan-v3.47.md"; m["block"] = "GSS 2024 abortion items (sealed)"
    m["code_sha256"]["gss_v347.py"] = __import__("hashlib").sha256((gp.HERE / "gss_v347.py").read_bytes()).hexdigest(); gp.MAN.write_text(json.dumps(m, indent=1) + "\n")


if __name__ == "__main__":
    c = sys.argv[1]
    if c == "collect": gp.collect(int(sys.argv[2]), int(sys.argv[3]))
    else: {"check": gp.check, "forecast": gp.forecast, "manifest": manifest, "run": run}[c]()
