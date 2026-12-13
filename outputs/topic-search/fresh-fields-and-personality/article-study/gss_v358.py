"""v3.58: independent sealed test of language transfer and replication of the core of Section 3.13 on 12 further GSS 2024 items never read
in this project; 800 new sealed test people; every model asked in English and in Spanish before any answer is read.
check | collect LANG SHARD SHARDS | manifest | run   (plan: input/ideas/text-vs-cohort-plan-v3.58.md)"""
import hashlib, json, sys, time
import numpy as np
import gss_v357 as S
V, b, g = S.V, S.b, S.g
OUT = g.HERE / "gss-v358-results.json"; MAN = g.HERE / "gss2024-v358-manifest.json"; WD = {"en": g.ROOT / "work/gss/v358en", "es": g.ROOT / "work/gss/v358es"}
SPY = ["too little", "about right", "too much"]; NS = "We are faced with many problems in this country, none of which can be solved easily or inexpensively. Are we spending too much, too little, or about the right amount on "
F5 = ["strongly favor", "favor", "neither favor nor oppose", "oppose", "strongly oppose"]
Q = {"immjobs": ("How much do you agree or disagree with the following statement? Immigrants take jobs away from people who were born in America.", ["agree strongly", "agree", "neither agree nor disagree", "disagree", "disagree strongly"], {1: 1, 2: 2, 3: 3, 4: 4, 5: 5}),
 "adoptus": ("Some people say that it is better for a country if different racial and ethnic groups maintain their distinct customs and traditions. Others say it is better if these groups adapt and blend into the larger society. Should immigrants living in the United States adopt U.S. culture, keep their own culture, or do both?", ["adopt U.S. culture", "keep their own culture", "do both"], {1: 1, 2: 2, 3: 3}),
 "colrac": ("Consider a person who believes that Blacks are genetically inferior. Should such a person be allowed to teach in a college or university, or not?", ["yes, allowed to teach", "not allowed"], {4: 1, 5: 2}),
 "suicide2": ("Do you think a person has the right to end his or her own life if this person has gone bankrupt?", ["yes", "no"], {1: 1, 2: 2}),
 "suicide4": ("Do you think a person has the right to end his or her own life if this person is tired of living and ready to die?", ["yes", "no"], {1: 1, 2: 2}),
 "polmurdr": ("Would you approve of a policeman striking a citizen who was being questioned as a suspect in a murder case?", ["yes", "no"], {1: 1, 2: 2}),
 "teensex": ("What if they are in their early teens, say 14 to 16 years old? In that case, do you think sex relations before marriage are always wrong, almost always wrong, wrong only sometimes, or not wrong at all?", ["always wrong", "almost always wrong", "wrong only sometimes", "not wrong at all"], {1: 1, 2: 2, 3: 3, 4: 4}),
 "natspacy": (NS + "space exploration?", SPY, {1: 1, 2: 2, 3: 3}), "natfarey": (NS + "assistance to the poor?", SPY, {1: 1, 2: 2, 3: 3}),
 "nateducy": (NS + "education?", SPY, {1: 1, 2: 2, 3: 3}), "natarmsy": (NS + "national defense?", SPY, {1: 1, 2: 2, 3: 3}),
 "marasian": ("What about having a close relative marry an Asian American person? Would you strongly favor, favor, neither favor nor oppose, oppose, or strongly oppose it?", F5, {1: 1, 2: 2, 3: 3, 4: 4, 5: 5})}
SPY_ES = ["muy poco", "lo adecuado", "demasiado"]; NS_ES = S.NS
Q_ES = {"immjobs": ("¿Qué tan de acuerdo o en desacuerdo está con la siguiente afirmación? Los inmigrantes les quitan el trabajo a las personas nacidas en Estados Unidos.", S.A5),
 "adoptus": ("Algunas personas dicen que es mejor para un país que los distintos grupos raciales y étnicos mantengan sus propias costumbres y tradiciones. Otras dicen que es mejor que esos grupos se adapten y se integren en la sociedad en general. ¿Los inmigrantes que viven en Estados Unidos deberían adoptar la cultura estadounidense, mantener su propia cultura o hacer ambas cosas?", ["adoptar la cultura estadounidense", "mantener su propia cultura", "hacer ambas cosas"]),
 "colrac": ("Piense en una persona que cree que las personas negras son genéticamente inferiores. ¿Debería permitírsele enseñar en una universidad, o no?", ["sí, se le debería permitir enseñar", "no se le debería permitir"]),
 "suicide2": ("¿Cree usted que una persona tiene derecho a poner fin a su propia vida si se ha declarado en bancarrota?", ["sí", "no"]),
 "suicide4": ("¿Cree usted que una persona tiene derecho a poner fin a su propia vida si está cansada de vivir y lista para morir?", ["sí", "no"]),
 "polmurdr": ("¿Aprobaría usted que un policía golpeara a un ciudadano que está siendo interrogado como sospechoso en un caso de asesinato?", ["sí", "no"]),
 "teensex": ("¿Y si son adolescentes, digamos de 14 a 16 años? En ese caso, ¿cree usted que las relaciones sexuales antes del matrimonio están siempre mal, casi siempre mal, mal solo a veces o nada mal?", ["siempre mal", "casi siempre mal", "mal solo a veces", "nada mal"]),
 "natspacy": (NS_ES + "la exploración espacial?", SPY_ES), "natfarey": (NS_ES + "la ayuda a los pobres?", SPY_ES), "nateducy": (NS_ES + "la educación?", SPY_ES), "natarmsy": (NS_ES + "la defensa nacional?", SPY_ES),
 "marasian": ("¿Qué pensaría de que un familiar cercano se casara con una persona asiático-estadounidense? ¿Estaría muy a favor, a favor, ni a favor ni en contra, en contra o muy en contra?", ["muy a favor", "a favor", "ni a favor ni en contra", "en contra", "muy en contra"])}
ITEMS = list(Q); assert list(Q_ES) == ITEMS and all(len(Q_ES[k][1]) == len(Q[k][1]) for k in ITEMS)
b.Q = Q; b.ITEMS = ITEMS; b.MAN = MAN; NTEST = 800
def test_inputs():
    d = b._raw(); t = d[d.year == 2024].sort_values("id"); ix = np.sort(np.random.default_rng(5858).permutation(len(t))[:NTEST]); return t.iloc[ix][["id"] + g.PERSONA].reset_index(drop=True)
def prompt_es(row, lab):
    qs = [f"{k + 1}. {Q_ES[v][0]} Opciones: " + "; ".join(f"{i + 1} = {o}" for i, o in enumerate(Q_ES[v][1])) for k, v in enumerate(ITEMS)]
    return ("A continuación se describe a una persona adulta que participó en la Encuesta Social General (General Social Survey), una encuesta nacional de Estados Unidos.\n\n"
            f"{S.persona_es(row, lab)}\n\nPara cada pregunta numerada, estime la probabilidad de que esta persona haya elegido cada opción. "
            'Responda solo con JSON de la forma {"answers": [{"item": 1, "probabilities": [p1, p2, ...]}, ...]} con una entrada por pregunta, '
            "las probabilidades en el orden de las opciones, cada lista sumando 1.\n\n" + "\n".join(qs))
EN_PROMPT = b.prompt
def targets():
    if not b.committed(): raise PermissionError("GSS 2024 answers to the v3.58 items stay closed until the manifest is committed")
    d = b._raw(); t = d[d.year == 2024].set_index("id"); return t.loc[test_inputs().id, ITEMS].reset_index()
def check():
    _, lab = g.load([2021, 2022]); t = test_inputs(); print(len(t)); print(EN_PROMPT(t.iloc[0], lab)[-900:]); print(prompt_es(t.iloc[0], lab)[-900:])
    try: targets(); print("SEAL BROKEN")
    except PermissionError: print("seal ok")
def collect(lang, shard, shards):
    b.W = WD[lang]; b.prompt = EN_PROMPT if lang == "en" else prompt_es; b.test_inputs = test_inputs; b.collect(shard, shards)
def manifest():
    t = test_inputs(); out = {}; gate = {}
    for lang, W in WD.items():
        C = {json.loads(l)["key"]: json.loads(l) for p in W.glob("cache-*.jsonl") for l in p.open()}
        for m in b.MODELS:
            miss = bad = 0; P = [[] for _ in ITEMS]
            for _, r in t.iterrows():
                q = C.get(f"{m}|{int(r.id)}"); miss += q is None; bad += bool(q) and q["probs"] is None
                for j in range(len(ITEMS)): P[j].append(np.asarray(q["probs"][j]) if q and q["probs"] else np.full(len(Q[ITEMS[j]][1]), 1 / len(Q[ITEMS[j]][1])))
            for j in range(len(ITEMS)): out[f"{lang}|{m}|{j}"] = np.array(P[j])
            gate[f"{lang}|{m}"] = {"missing": int(miss), "invalid": int(bad), "passed": miss == 0 and bad <= .05 * len(t)}
    print(json.dumps(gate))
    if any(x["missing"] for x in gate.values()): sys.exit("incomplete")
    f = g.ROOT / "work/gss/v358-forecasts.npz"; np.savez_compressed(f, **{k: np.asarray(v, np.float32) for k, v in out.items()}, ids=t.id.to_numpy())
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    o = {"block": "GSS 2024, 12 unread items, English and Spanish (sealed)", "plan": "input/ideas/text-vs-cohort-plan-v3.58.md", "targets_seen": False, "gate": gate, "forecasts_sha256": sha(f),
         "code_sha256": {x: sha(g.HERE / x) for x in ("gss_v358.py", "gss_v357.py", "gss_v356.py", "gss_v346.py")}, "written": time.strftime("%Y-%m-%d %H:%M:%S")}
    with MAN.open("x") as fh: fh.write(json.dumps(o, indent=1) + "\n")
def run():
    m = json.loads(MAN.read_text()); f = g.ROOT / "work/gss/v358-forecasts.npz"; assert hashlib.sha256(f.read_bytes()).hexdigest() == m["forecasts_sha256"]; assert not OUT.exists(), "single run"
    z = np.load(f); t = test_inputs(); n = len(t); assert (z["ids"] == t.id.to_numpy()).all(); Y = targets(); J = len(ITEMS); K = [len(Q[x][1]) for x in ITEMS]
    y = [Y[x].to_numpy() for x in ITEMS]; ok = [np.isfinite(v) for v in y]; OH = [np.eye(K[j])[np.nan_to_num(y[j], nan=1).astype(int) - 1] for j in range(J)]
    tested = [mm for mm in b.MODELS if m["gate"][f"en|{mm}"]["passed"] and m["gate"][f"es|{mm}"]["passed"]]
    def parts(F, items, people):
        dy, df = [], []; Kc = V_ = 0.0
        for j in items:
            w = people[ok[j][people]]; Yj, Fj = OH[j][w], F[j][w]; muY, muF = Yj.mean(0), Fj.mean(0); dy.append(muY - 1 / K[j]); df.append(muF - 1 / K[j]); DY, DF = Yj - muY, Fj - muF
            Kc += (DF * DY).sum(1).mean(); V_ += (DF ** 2).sum(1).mean()
        dy, df = np.concatenate(dy), np.concatenate(df); return {"a_fwd": float(dy @ df / (dy @ dy)), "a_cal": float(dy @ df / (df @ df)), "b": float(Kc / V_), "r": df - dy, "dy": dy}
    rng = np.random.default_rng(5858); BOOT = [(rng.integers(J, size=J), rng.integers(n, size=n)) for _ in range(1000)]; allp = np.arange(n); o = {"plan": "v3.58", "tested": tested, "models": {}}; res = {}
    for mm in tested:
        o["models"][mm] = {}
        for lang in ("en", "es"):
            F = [z[f"{lang}|{mm}|{j}"].astype(float) for j in range(J)]; full = parts(F, range(J), allp); res[(mm, lang)] = full; bs = [parts(F, it, pe) for it, pe in BOOT]
            o["models"][mm][lang] = {"a_fwd": full["a_fwd"], "a_cal": full["a_cal"], "b": full["b"], "b_ci": np.quantile([x["b"] for x in bs], [.025, .975]).tolist()}
        o["models"][mm]["level_error_corr_en_es"] = float(np.corrcoef(res[(mm, "en")]["r"], res[(mm, "es")]["r"])[0, 1])
    T = len(tested); H = {}
    for hk, lang in (("H89", "en"), ("H90", "es")):
        c = sum(o["models"][mm][lang]["b_ci"][1] < 1 for mm in tested); H[hk] = {"lang": lang, "count_b_upper_below_1": c, "of": T, "confirmed": c >= T - 2}
    c = sum(o["models"][mm]["level_error_corr_en_es"] > 0.5 for mm in tested); H["H91"] = {"count_corr_gt_0.5": c, "of": T, "confirmed": c >= T - 2}
    E = []
    for mm in tested:
        r, dy = res[(mm, "en")]["r"], res[(mm, "en")]["dy"]; s = np.polyfit(dy, r, 1); E.append(r - np.polyval(s, dy))
    E = np.array(E); iu = np.triu_indices(T, 1); rc = float(np.median(np.corrcoef(E)[iu])); H["H92"] = {"median_pairwise_residual_r_en": rc, "confirmed": rc > 0.5}
    o["hypotheses"] = H; json.dump(o, open(OUT, "x"), indent=1, default=float)
    for mm, v in o["models"].items(): print(f"{mm[:30]:30s} b en {v['en']['b']:.2f} {np.round(v['en']['b_ci'], 2)} es {v['es']['b']:.2f} {np.round(v['es']['b_ci'], 2)} | a_cal en {v['en']['a_cal']:.2f} es {v['es']['a_cal']:.2f} | corr {v['level_error_corr_en_es']:.2f}")
    for k, v in H.items(): print(k, v)
if __name__ == "__main__":
    c_ = sys.argv[1]
    if c_ == "collect": collect(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
    else: {"check": check, "manifest": manifest, "run": run}[c_]()
