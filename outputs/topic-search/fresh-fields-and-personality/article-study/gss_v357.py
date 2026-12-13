"""v3.57: language arm of v3.56. The same 800 test people and 12 GSS 2024 items, persona, questions and instructions in Spanish; nine models.
The answers to these items were opened by the single v3.56 run, so this is a registered test on opened targets (the plan and code are fixed
before any Spanish forecast exists) and not an independent confirmation. check | collect SHARD SHARDS | manifest | run"""
import hashlib, json, sys, time
import numpy as np
import gss_v356 as V
b, g = V.b, V.g
W = g.ROOT / "work/gss/v357"; MAN = g.HERE / "gss2024-v357-manifest.json"; OUT = g.HERE / "gss-v357-results.json"
LAB_ES = {"sex": "sexo", "race": "raza", "degree": "título más alto", "region": "región de Estados Unidos", "relig": "preferencia religiosa", "attend": "asistencia a servicios religiosos",
          "income16": "ingreso familiar total", "marital": "estado civil", "polviews": "opiniones políticas", "partyid": "identificación partidista", "happy": "felicidad general",
          "health": "salud autoevaluada", "satfin": "satisfacción con la situación económica"}
VAL_ES = {"sex": {1: "hombre", 2: "mujer"}, "race": {1: "blanca", 2: "negra", 3: "otra"},
 "degree": {0: "menos que secundaria", 1: "secundaria", 2: "título técnico o universitario de dos años", 3: "licenciatura", 4: "posgrado"},
 "region": {1: "noreste", 2: "medio oeste", 3: "sur", 4: "oeste"},
 "relig": {1: "protestante", 2: "católica", 3: "judía", 4: "ninguna", 5: "otra", 6: "budismo", 7: "hinduismo", 8: "otras religiones orientales", 9: "musulmana/islam", 10: "cristiana ortodoxa", 11: "cristiana", 12: "nativa americana", 13: "interconfesional o no confesional"},
 "attend": {0: "nunca", 1: "menos de una vez al año", 2: "una o dos veces al año", 3: "varias veces al año", 4: "más o menos una vez al mes", 5: "2-3 veces al mes", 6: "casi todas las semanas", 7: "todas las semanas", 8: "varias veces por semana"},
 "marital": {1: "casado/a", 2: "viudo/a", 3: "divorciado/a", 4: "separado/a", 5: "nunca casado/a"},
 "polviews": {1: "extremadamente liberal", 2: "liberal", 3: "algo liberal", 4: "moderado, en el centro", 5: "algo conservador", 6: "conservador", 7: "extremadamente conservador"},
 "partyid": {0: "demócrata fuerte", 1: "demócrata no muy fuerte", 2: "independiente, cercano a los demócratas", 3: "independiente (ninguno)", 4: "independiente, cercano a los republicanos", 5: "republicano no muy fuerte", 6: "republicano fuerte", 7: "otro partido"},
 "happy": {1: "muy feliz", 2: "bastante feliz", 3: "no muy feliz"}, "health": {1: "excelente", 2: "buena", 3: "regular", 4: "mala"},
 "satfin": {1: "bastante satisfecho/a", 2: "más o menos satisfecho/a", 3: "nada satisfecho/a"}}
def income_es(s): return s.replace("under ", "menos de ").replace(" to ", " a ").replace(" or over", " o más")
SPY = ["muy poco", "lo adecuado", "demasiado"]; NS = "Enfrentamos muchos problemas en este país, ninguno de los cuales se puede resolver fácil o económicamente. ¿Estamos gastando demasiado, muy poco o lo adecuado en "
A4 = ["muy de acuerdo", "de acuerdo", "en desacuerdo", "muy en desacuerdo"]; A5 = ["muy de acuerdo", "de acuerdo", "ni de acuerdo ni en desacuerdo", "en desacuerdo", "muy en desacuerdo"]
Q_ES = {"natenviy": (NS + "el medio ambiente?", SPY), "natcrimy": (NS + "la aplicación de la ley?", SPY), "natdrugy": (NS + "la rehabilitación de drogadictos?", SPY), "nataidy": (NS + "la ayuda a otros países?", SPY),
 "colmslm": ("Piense en un clérigo musulmán que predica odio contra Estados Unidos. ¿Debería permitírsele enseñar en una universidad, o no?", ["sí, se le debería permitir enseñar", "no se le debería permitir"]),
 "pillok": ("¿Está usted muy de acuerdo, de acuerdo, en desacuerdo o muy en desacuerdo con que los métodos anticonceptivos estén disponibles para adolescentes de 14 a 16 años si sus padres no lo aprueban?", A4),
 "suicide1": ("¿Cree usted que una persona tiene derecho a poner fin a su propia vida si padece una enfermedad incurable?", ["sí", "no"]),
 "polescap": ("¿Aprobaría usted que un policía golpeara a un ciudadano que intenta escapar de la custodia?", ["sí", "no"]),
 "discaff": ("¿Qué probabilidad cree que hay hoy en día de que una persona blanca no consiga un empleo o un ascenso mientras que una persona negra igual o menos calificada lo consigue en su lugar?", ["muy probable", "algo probable", "no muy probable", "muy improbable"]),
 "immcrime": ("¿Qué tan de acuerdo o en desacuerdo está con la siguiente afirmación? Los inmigrantes aumentan las tasas de delincuencia.", A5),
 "religinf": ("¿Qué tan de acuerdo o en desacuerdo está con la siguiente afirmación? Estados Unidos sería un mejor país si la religión tuviera menos influencia.", A5),
 "marblk": ("¿Qué pensaría de que un familiar cercano se casara con una persona negra? ¿Estaría muy a favor, a favor, ni a favor ni en contra, en contra o muy en contra?", ["muy a favor", "a favor", "ni a favor ni en contra", "en contra", "muy en contra"])}
assert list(Q_ES) == V.ITEMS and all(len(Q_ES[k][1]) == len(b.Q[k][1]) for k in Q_ES)
def persona_es(row, lab):
    L = [f"- edad: {int(row['age'])}"]
    for v in g.PERSONA[1:]:
        k = int(row[v]); val = income_es(lab[v].get(k, str(k))) if v == "income16" else VAL_ES[v].get(k, lab[v].get(k, str(k))); L.append(f"- {LAB_ES[v]}: {val}")
    return "\n".join(L)
def prompt_es(row, lab):
    qs = [f"{k + 1}. {Q_ES[v][0]} Opciones: " + "; ".join(f"{i + 1} = {o}" for i, o in enumerate(Q_ES[v][1])) for k, v in enumerate(V.ITEMS)]
    return ("A continuación se describe a una persona adulta que participó en la Encuesta Social General (General Social Survey), una encuesta nacional de Estados Unidos.\n\n"
            f"{persona_es(row, lab)}\n\nPara cada pregunta numerada, estime la probabilidad de que esta persona haya elegido cada opción. "
            'Responda solo con JSON de la forma {"answers": [{"item": 1, "probabilities": [p1, p2, ...]}, ...]} con una entrada por pregunta, '
            "las probabilidades en el orden de las opciones, cada lista sumando 1.\n\n" + "\n".join(qs))
def check():
    _, lab = g.load([2021, 2022]); t = V.test_inputs(); print(prompt_es(t.iloc[0], lab))
def collect(shard, shards):
    b.W = W; b.prompt = prompt_es; b.test_inputs = V.test_inputs; b.collect(shard, shards)
def manifest():
    t = V.test_inputs(); C = {json.loads(l)["key"]: json.loads(l) for p in W.glob("cache-*.jsonl") for l in p.open()}; F = {}; gate = {}
    for m in b.MODELS:
        miss = bad = 0; P = [[] for _ in V.ITEMS]
        for _, r in t.iterrows():
            q = C.get(f"{m}|{int(r.id)}"); miss += q is None; bad += bool(q) and q["probs"] is None
            for j in range(len(V.ITEMS)): P[j].append(np.asarray(q["probs"][j]) if q and q["probs"] else np.full(len(b.Q[V.ITEMS[j]][1]), 1 / len(b.Q[V.ITEMS[j]][1])))
        for j in range(len(V.ITEMS)): F[f"{m}|{j}"] = np.array(P[j])
        gate[m] = {"missing": int(miss), "invalid": int(bad), "passed": miss == 0 and bad <= .05 * len(t)}
    print(json.dumps(gate))
    if any(x["missing"] for x in gate.values()): sys.exit("incomplete")
    np.savez_compressed(W / "forecasts.npz", **{k: np.asarray(v, np.float32) for k, v in F.items()}, ids=t.id.to_numpy())
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    o = {"block": "v3.56 items in Spanish (targets opened by v3.56)", "plan": "input/ideas/text-vs-cohort-plan-v3.57.md", "gate": gate, "forecasts_sha256": sha(W / "forecasts.npz"),
         "code_sha256": {f: sha(g.HERE / f) for f in ("gss_v357.py", "gss_v356.py", "gss_v346.py")}, "written": time.strftime("%Y-%m-%d %H:%M:%S")}
    with MAN.open("x") as f: f.write(json.dumps(o, indent=1) + "\n")
def run():
    m = json.loads(MAN.read_text()); zs = np.load(W / "forecasts.npz"); assert hashlib.sha256((W / "forecasts.npz").read_bytes()).hexdigest() == m["forecasts_sha256"]; assert not OUT.exists(), "single run"
    ze = np.load(b.W / "forecasts.npz"); t = V.test_inputs(); n = len(t); assert (zs["ids"] == t.id.to_numpy()).all() and (ze["ids"][:n] == t.id.to_numpy()).all()
    Y = V._targets(t.id.to_numpy()); J = len(V.ITEMS); K = [len(b.Q[x][1]) for x in V.ITEMS]; y = [Y[x].to_numpy() for x in V.ITEMS]; ok = [np.isfinite(v) for v in y]
    OH = [np.eye(K[j])[np.nan_to_num(y[j], nan=1).astype(int) - 1] for j in range(J)]; tested = [mm for mm in b.MODELS if m["gate"][mm]["passed"]]
    def parts(F, items, people):
        dy, df = [], []; Kc = V_ = 0.0; br = []
        for j in items:
            w = people[ok[j][people]]; Yj, Fj = OH[j][w], F[j][w]; muY, muF = Yj.mean(0), Fj.mean(0); dy.append(muY - 1 / K[j]); df.append(muF - 1 / K[j])
            DY, DF = Yj - muY, Fj - muF; Kc += (DF * DY).sum(1).mean(); V_ += (DF ** 2).sum(1).mean(); br.append(((Fj - Yj) ** 2).sum(1).mean())
        dy, df = np.concatenate(dy), np.concatenate(df); return {"a_fwd": float(dy @ df / (dy @ dy)), "b": float(Kc / V_), "brier": float(np.mean(br)), "r": df - dy}
    rng = np.random.default_rng(5757); BOOT = [(rng.integers(J, size=J), rng.integers(n, size=n)) for _ in range(1000)]; allp = np.arange(n); o = {"plan": "v3.57", "models": {}}
    for mm in tested:
        S = [zs[f"{mm}|{j}"].astype(float) for j in range(J)]; E = [ze[f"{mm}|{j}"].astype(float)[:n] for j in range(J)]
        fs, fe = parts(S, range(J), allp), parts(E, range(J), allp); bs = [parts(S, it, pe) for it, pe in BOOT]
        o["models"][mm] = {"es": {k: fs[k] for k in ("a_fwd", "b", "brier")}, "en": {k: fe[k] for k in ("a_fwd", "b", "brier")}, "es_b_ci": np.quantile([x["b"] for x in bs], [.025, .975]).tolist(),
                           "level_error_corr_es_en": float(np.corrcoef(fs["r"], fe["r"])[0, 1])}
    T = len(tested); H = {}
    n87 = sum(o["models"][mm]["es_b_ci"][1] < 1 for mm in tested); H["H87"] = {"count_es_b_upper_below_1": n87, "of": T, "confirmed": n87 >= T - 2}
    n88 = sum(o["models"][mm]["level_error_corr_es_en"] > 0.5 for mm in tested); H["H88"] = {"count_level_error_corr_gt_0.5": n88, "of": T, "confirmed": n88 >= T - 2}
    o["hypotheses"] = H; json.dump(o, open(OUT, "x"), indent=1, default=float)
    for mm, v in o["models"].items(): print(f"{mm[:30]:30s} b es {v['es']['b']:.2f} {np.round(v['es_b_ci'], 2)} en {v['en']['b']:.2f} | a_fwd es {v['es']['a_fwd']:.2f} en {v['en']['a_fwd']:.2f} | brier es {v['es']['brier']:.4f} en {v['en']['brier']:.4f} | level-err corr {v['level_error_corr_es_en']:.2f}")
    for k, v in H.items(): print(k, v)
if __name__ == "__main__":
    c_ = sys.argv[1]
    if c_ == "collect": collect(int(sys.argv[2]), int(sys.argv[3]))
    else: {"check": check, "manifest": manifest, "run": run}[c_]()
