"""v3.48: v3.47 rerun with the abortion items described as 'support' scales (higher code = more opposition stated in words), open data.
Same design, cache work/gss/v348. check | collect SHARD SHARDS | forecast | manifest | run"""
import json, sys
import gss_prior as gp

gp.W = gp.ROOT / "work/gss/v348"; gp.MAN = gp.HERE / "gss2024-v348-manifest.json"; gp.OUT = gp.HERE / "gss-v348-results.json"
gp.HIST = ["polviews", "partyid", "attend", "god"]; gp.TGT = ["abdefect", "abnomore", "abhlth", "abpoor", "abrape", "absingle"]; gp.ITEMS = gp.HIST + gp.TGT
AB = ("Opposition to legal abortion when {} Coded 1 = says abortion should be possible (lower opposition), 2 = says it should not be possible (higher opposition); "
      "a higher code means more opposition to abortion.")
gp.TEXT.update({"abdefect": AB.format("there is a strong chance of serious defect in the baby."), "abnomore": AB.format("a married woman does not want any more children."),
                "abhlth": AB.format("the woman's own health is seriously endangered by the pregnancy."), "abpoor": AB.format("the family has a very low income and cannot afford any more children."),
                "abrape": AB.format("the woman became pregnant as a result of rape."), "absingle": AB.format("the woman is not married and does not want to marry the man.")})
_run = gp.run


def run():
    _run(); o = json.loads(gp.OUT.read_text()); o["plan"] = "v3.48"; o["H57"] = o.pop("H30"); gp.OUT.write_text(json.dumps(o, indent=1) + "\n"); print("H57", o["H57"])


def manifest():
    gp.manifest(); m = json.loads(gp.MAN.read_text()); m["plan"] = "input/ideas/text-vs-cohort-plan-v3.48.md"; m["block"] = "GSS 2024 abortion items (open since v3.47)"; m["targets_seen"] = True
    m["code_sha256"]["gss_v348.py"] = __import__("hashlib").sha256((gp.HERE / "gss_v348.py").read_bytes()).hexdigest(); gp.MAN.write_text(json.dumps(m, indent=1) + "\n")


if __name__ == "__main__":
    c = sys.argv[1]
    if c == "collect": gp.collect(int(sys.argv[2]), int(sys.argv[3]))
    else: {"check": gp.check, "forecast": gp.forecast, "manifest": manifest, "run": run}[c]()
