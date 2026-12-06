#!/usr/bin/env python3
"""Generate Section 5 ("Confirmatory results on IPIP-5") of preprint v3 from the JSON of the frozen confirmatory run.

Usage (after unsealing; run from article-study/):
  .venv/bin/python manuscript/make_s5.py \
      --json adapter-identity-confirm5-ipip5.json \
      --ipip4-json adapter-identity-confirm5-ipip4-dryrun-v319.json
  -> manuscript/preprint-v3-S5-confirmatory.md and manuscript/abstract-numbers.json

Dry run (code check on the open IPIP-4 dry run; writes nowhere in manuscript/ unless asked):
  .venv/bin/python manuscript/make_s5.py --json adapter-identity-confirm5-ipip4-dryrun-v319.json \
      --out <scratch>/S5-dryrun.md            (abstract numbers go next to --out)

Input: the JSON written by `adapter_identity_confirm5.py run --corpus ipip5|ipip4` (keys status, corpus, generated,
code_sha256, registered_manifest_sha256, r5_status, t5_main, technical_gate_R5_training, verdicts, X, derived,
negative_control(_verdict), leak_control(_verdict), S_dup, checks, checks_all_ok, not_ready). The generator only reads.

RULES ENCODED HERE (stated before any IPIP-5 target is read; every number printed comes from the JSON)
 R1. Verdicts are copied from the JSON (the analysis code applied the frozen rules of v3 par. 5, v3.4, v3.14, v3.19).
     Russian verdict strings are translated by a fixed table; any string not in the table is printed as
     "[untranslated: ...]" and listed on stderr -- nothing is paraphrased.
 R2. Missing hypotheses / X are printed as "not tested (<reason from the JSON>)".
 R3. "not robust to duplicates": S_dup.verdicts[H].stable == false (v3.1).
 R4. S-stack (v3.19 par. 1) is a separate column / row for H10b, H11b, H12b; main verdicts unchanged. If the main and
     the S-stack verdicts differ, the text says "depends on the stacking fit" with both numbers.
 R5. P4-CV qualifier (v3.4 par. 6): Delta to P4-CV is printed next to every Delta to P4; if the qualifier reading
     differs from the main verdict: "within the under-shrinkage of the reference", both reported.
 R6. Scenarios (v3 par. 8, complementing outline A-F), deterministic:
       G  : decided before IPIP-5 by the synthetic null check (Section 3.6); not in this JSON -> printed as such.
       H  : H10a == confirmed.
       D' : main H10b == refuted or main H11b == refuted (against P4; v3.4 par. 6: holds whatever P4-CV says).
            AMBIGUOUS -> "[SCENARIO: decide]": (i) H12b refuted (v3 par. 8 names only H10b / H11b; v3.4 par. 6 groups
            H12b with them); (ii) an S-stack row refuted while the main row is not (v3.19: main verdicts unchanged).
       T5 not scored: H11 verdicts "not tested (platform)"; 4B substitution noted (v3.2 par. 2).
       Outline A-F: B = H2b refuted for some R5; C = H1 confirmed and H1+ refuted; D = H1 refuted;
            A = H1, H1+ confirmed, H2b confirmed (T1 lower > 0, R5 equivalence), H3 confirmed for T1, H4 confirmed,
                H9 confirmed only for R5:glm-5.2 (outline wording);
            E = AMBIGUOUS whenever a primary verdict is "insufficient precision" (its v2 trigger, the stopping rule to
                400 pairs, no longer exists in v3) -> "[SCENARIO: decide]";
            F = not applicable (pictures, H5-H8 withdrawn in v3 par. 5).
       Two or more thesis-changing scenarios (B, C, D, D', H) at once -> "[SCENARIO: decide]" (the plan gives no
       precedence).
 R7. IPIP-4 -> IPIP-5 replication (5.6), per X, Delta to P4: class = worse (L > 0), better (U < 0), or
     indistinguishable (CI covers 0). "yes" if the classes agree; "direction only" if the point estimates share the
     sign but the classes differ; "no" if the signs differ.
 R8. Number formats follow S4: signed Delta with 4 decimals and a Unicode minus, C~ with 4 decimals, Holm p with 3,
     people with thousands separators, ">2,000" for the censored N* (bootstrap code 4000).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
A = HERE.parent
DEFAULT_OUT = HERE / "preprint-v3-S5-confirmatory.md"
DEFAULT_ABS = HERE / "abstract-numbers.json"
DEFAULT_IPIP4 = A / "adapter-identity-confirm5-ipip4-dryrun-v319.json"
DEFAULT_MANIFEST = A / "ipip5-predictions-manifest.json"
FIRST_TABLE = 8                      # S4 ends with Table 7; Appendix B uses B1
HOSTED = ("qwen3.5-397b", "deepseek-v4-flash", "glm-5.2", "gemma-4-31b-it")
MINUS = "−"
UNTRANSLATED: list[str] = []

# ------------------------------------------------------------------------------------------------ translation (R1)
EXACT = {
    "подтверждена": "confirmed", "опровергнута": "refuted", "недостаточная точность": "insufficient precision",
    "не различено": "not distinguished", "не проверена": "not tested", "польза": "gain", "отказ": "failure",
    "отказ (CV выбрала K = 1 в обеих историях)": "failure (CV selected K = 1 in both histories)",
    "опровергнута (вредная привязка)": "refuted (harmful pairing)",
    "опровергнута (использует историю как свою)": "refuted (uses the history as its own)",
    "не определена (d_X в оболочке контролей)": "undetermined (d_X within the control envelope)",
    "не пересчитывалась в S-dup": "not recomputed in S-dup", "нет исключённых": "no exclusions",
    "подтверждающая (ворота пройдены)": "confirmatory (placebo gates passed)",
    "разведочная (сработали плацебо-ворота)": "exploratory (a placebo gate fired)",
    "ворота не проверены (нет плацебо-прогнозов)": "gates not checked (no placebo predictions)",
    "пройден всеми X ((а), (а′), (б))": "passed by every X ((a), (a′), (b))",
    "пройден всеми обязательными X": "passed by every mandatory X",
    "9B (основная)": "9B (primary)",
    "4B (замена по v3.2 §2: прогнозов 9B нет)": "4B (substitution under v3.2 §2: no 9B predictions)",
    "(а) «привязка сильного адаптера — подмножество ридж» распространяется на класс":
        "(a) 'the strong adapter's pairing is a subset of ridge' extends to this class",
    "(а) «привязка сильного адаптера — подмножество ridge» распространяется на класс":
        "(a) 'the strong adapter's pairing is a subset of ridge' extends to this class",
    "(б) главный результат меняется на «где LLM добавляет к когорте», сценарий D′":
        "(b) the main result changes to 'where the language model adds to the cohort', scenario D′",
    "ни (а), ни (б) не выполнены полностью": "neither (a) nor (b) holds in full",
    "не применима (нижняя граница C̃̄ ≤ 0)": "not applicable (lower bound of C̃̄ ≤ 0)",
    "нет прогнозов T5-9B и T5-4B, прошедших допуск": "no T5-9B or T5-4B predictions that passed the gate",
    "на IPIP-4 S-stack in-sample (β подогнан на тех же людях), информативен только на IPIP-5":
        "on IPIP-4 the S-stack is in-sample (β fitted on the same people) and informative only on IPIP-5",
    "β по открытым тестовым IPIP-4 применён к IPIP-5 без изменений":
        "β from the open IPIP-4 test people applied to IPIP-5 unchanged",
    "есть": "available", "не проверено": "not tested", "нет обучающего кэша": "no training cache",
    "не определён (все N* равны)": "undefined (all N* equal)",
    "меньше 3 точек с известным размером": "fewer than 3 points with known size",
    "N* одинаковы у всех моделей — ρ не определён": "N* equal for all models; ρ undefined",
    "нет кривой": "no curve",
}
PHRASES = [   # substring replacements for reasons (longest first)
    ("не проверено (срок): нет полного общего блока у всех моделей", "not tested (deadline): no complete common block for all models"),
    ("полные префиксы", "complete prefixes"),
    ("нет данных (кэш/массив отсутствует)", "no data (cache/array missing)"),
    ("— S-stack не проверено", "; S-stack not tested"), ("S-stack не проверено", "S-stack not tested"),
    ("на тесте IPIP-4", "on the IPIP-4 test"), ("нет ответов", "no answers of"),
    ("не полон (полный префикс", "incomplete (complete prefix"), ("блок", "block"),
    ("нет X с β по тестовым IPIP-4", "no X with β from IPIP-4 test people"),
    ("нет R5-icl в прогоне", "no R5-icl in the run"), ("нет T5 для H11", "no T5 for H11"),
    ("нет кандидатов R5 / R5-icl / T1 с прогнозами на обучающих", "no R5 / R5-icl / T1 candidate with training predictions"),
    ("нет T5-perm того же размера на тех же людях", "no T5-perm of the same size on the same people"),
    ("нет X с нижней границей C̃̄ > 0", "no X with lower bound of C̃̄ > 0"),
    ("нет X с прогнозами", "no X with predictions"),
    ("в файле нет массива test4", "no test4 array in the file"), ("нет файла", "no file"),
    ("GPU-очередь", "GPU queue"), ("платформа", "platform"), ("нет R5", "no R5"),
    ("не проверено (срок)", "not tested (deadline)"), ("не проверена", "not tested"), ("не проверено", "not tested"),
    ("дефект: ", "defect: "), (" — анализ H2–H3 останавливается до разбора", "; H2–H3 analysis stops until the cause is found"),
    ("НЕ ПРОЙДЕН: ", "FAILED: "), ("семья", "family"), ("S-stack не предусмотрен", "no S-stack defined"),
    ("ожидается", "pending"), ("срок", "deadline"),
    ("IPIP‑4: упражнение кода (тест IPIP‑4 против обучающих IPIP‑4 и IPIP‑1…3)",
     "IPIP-4: code exercise (IPIP-4 test against IPIP-4 training and IPIP-1…3)"),
    ("числа исключённых сверены со слепыми счётчиками аддендума", "excluded counts match the blind counters of the addendum"),
    ("; пары и 50 разбиений построены заново; SD обучения S1p взят из основного анализа (A8)",
     "; pairs and the 50 pairings rebuilt; S1p training SD reused from the main analysis (A8)"),
    ("все его тестовые IPIP-4", "all its IPIP-4 test people"),
]
CYR = re.compile(r"[А-Яа-яЁё]")


def tr(s):
    """Translate a verdict / reason string from the JSON (R1)."""
    if s is None:
        return "—"
    if not isinstance(s, str):
        return str(s)
    s0 = s.strip()
    if s0 in EXACT:
        return EXACT[s0]
    m = re.fullmatch(r"(.*?) \(([^()]*(?:\([^()]*\)[^()]*)*)\)", s0)
    if m and m.group(1) in EXACT and not CYR.search(_phr(m.group(2))):
        return f"{EXACT[m.group(1)]} ({_phr(m.group(2))})"
    m = re.fullmatch(r"(\d+) \(между (\d+) и (\d+)\)", s0)
    if m:
        return f"{int(m.group(1)):,} (between {int(m.group(2)):,} and {int(m.group(3)):,})"
    m = re.fullmatch(r"≤ (\d+) \(огибающая уже при N = (\d+) не хуже X\)", s0)
    if m:
        return f"≤ {m.group(1)} (envelope no worse than X already at N = {m.group(2)})"
    m = re.fullmatch(r"≤ 10, цензурировано снизу \(точно (\d+)\)", s0)
    if m:
        return f"≤ 10, censored below (exactly {m.group(1)})"
    if s0.startswith("> 2 000 (цензурировано сверху"):
        return ">2,000 (censored above: X beats the full-cohort envelope)"
    if re.fullmatch(r">\s?2\s?000", s0):
        return ">2,000"
    if re.fullmatch(r"без (.+)", s0):
        return "without " + s0[4:]
    out = _phr(s0)
    if CYR.search(out):
        UNTRANSLATED.append(s0)
        return f"[untranslated: {s0}]"
    return out


def _phr(s):
    for ru, en in PHRASES:
        s = s.replace(ru, en)
    # python dict repr of complete prefixes -> "Qwen3.5-397B 200, ..."
    s = re.sub(r"\{('[^{}]*)\}", lambda m: ", ".join(
        f"{MODEL_NAME.get(k, k)} {int(v):,}" for k, v in re.findall(r"'([^']+)': (\d+)", m.group(1))), s)
    return s


def nt(reason):
    """'not tested (<reason>)' without doubling when the reason already says so (R2)."""
    r = tr(reason) if reason is not None else "absent from the JSON"
    return r if r.startswith("not tested") else f"not tested ({r})"


def tr_verdict_key(v):
    """Coarse class of a verdict string: confirmed / refuted / insufficient / not_tested / other."""
    if not isinstance(v, str):
        return "other"
    if v.startswith("подтверждена") or v == "польза":
        return "confirmed"
    if v.startswith("опровергнута") or v.startswith("отказ"):
        return "refuted"
    if v.startswith("недостаточная точность"):
        return "insufficient"
    if v.startswith("не проверен") or v.startswith("не пересчит"):
        return "not_tested"
    if v.startswith("не различено"):
        return "not_distinguished"
    return "other"


# ------------------------------------------------------------------------------------------------ formatting (R8)
def _neg(s):
    return s.replace("-", MINUS)


def sg(x, d=4):
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "—"
    return _neg(f"{x:+.{d}f}")


def un(x, d=4):
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "—"
    return _neg(f"{x:.{d}f}")


def ci(c, d=4, signed=True):
    if not c or c[0] is None:
        return ""
    f = sg if signed else un
    return f"[{f(c[0], d)}, {f(c[1], d)}]"


def est(e, d=4, signed=True):
    """'+0.0215 [+0.0119, +0.0311]' from {'mean', 'ci95'}."""
    if not isinstance(e, dict) or e.get("mean") is None:
        return "—"
    f = sg if signed else un
    return f"{f(e['mean'], d)} {ci(e.get('ci95'), d, signed)}".strip()


def pv(p):
    if p is None:
        return "—"
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


def nn(n):
    if n is None:
        return "—"
    if isinstance(n, str):
        return tr(n)
    if isinstance(n, float) and n >= 4000:
        return ">2,000"
    return f"{int(round(n)):,}"


def nstar(v):
    if v is None:
        return "—"
    if isinstance(v, str):
        return ">2,000" if v.replace(" ", "") == ">2000" else tr(v)
    return nn(v)


def g(d, *keys, default=None):
    for k in keys:
        if isinstance(d, dict) and k in d:
            d = d[k]
        else:
            return default
    return d


# ------------------------------------------------------------------------------------------------ names
MODEL_NAME = {"qwen3.5-397b": "Qwen3.5-397B", "deepseek-v4-flash": "DeepSeek-V4-Flash", "glm-5.2": "GLM-5.2",
              "gemma-4-31b-it": "Gemma-4-31B-it", "glm-5.3-flash": "GLM-5.3-Flash", "qwen3.8-27b": "Qwen3.8-27B",
              "gemma-4-26b-a4b-it": "Gemma-4-26B-A4B-it"}
LOCAL_NAME = {"P0_midpoint": "P0 midpoint", "P1_item_mean": "P1 item mean", "PS_style_ridge": "PS response style",
              "P2_domain_ridge": "P2 domain ridge", "P3_factor_model": "P3 factor model", "P4_item_ridge": "P4 ridge, α = 30",
              "P5_knn": "P5 kNN", "P6_softimpute": "P6 soft-impute", "P7_hgb": "P7 boosted trees",
              "T0_text_ridge": "T0 text → ridge", "H9a_text_rule": "H9-a text rule", "H9b_abdurahman": "H9-b Abdurahman",
              "H9b_abdurahman_K5": "H9-b, K = 5", "P4cv_ridge": "P4-CV", "PS_plus_P4": "PS + P4", "VM1": "V-M1",
              "VM1_v11_best_mix": "V-M1 v1.1 best mixture", "ridge_a3": "ridge α = 3", "ridge_a100": "ridge α = 100",
              "ridge_a1000": "ridge α = 1,000", "ridge_a3000": "ridge α = 3,000", "T1_personal_lora": "T1 personal LoRA",
              "P8_mice": "P8 MICE", "r3-4b-base": "R3, Qwen3-4B-Base"}
T5_VARIANT = {"auto-9b-full": "Platform recipe 9B (auto-9b-full)", "auto-9b": "Platform recipe 9B (auto-9b)",
              "hp-9b": "Stronger recipe 9B", "bs-9b": "Small batch 9B", "bs-4b": "Small batch 4B",
              "g4b": "Gemma-3-4B", "oss20b": "gpt-oss-20B", "2b-relabel": "T5-2B relabel"}


def xname(nm):
    if nm in LOCAL_NAME:
        return LOCAL_NAME[nm]
    for pre, lab in (("R5-icl:", "R5-icl"), ("R5-sec:", "R5 secondary"), ("R5:", "R5")):
        if nm.startswith(pre):
            m = nm[len(pre):]
            return f"{lab} {MODEL_NAME.get(m, m)}"
    if nm.startswith("t5-"):
        rest = nm[3:]
        if rest in T5_VARIANT:
            return T5_VARIANT[rest]
        m = re.fullmatch(r"(\d+b)-(real|perm|rep)", rest)
        if m:
            return f"T5-{m.group(1).upper()} {m.group(2)}"
    return f"`{nm}`"


# ------------------------------------------------------------------------------------------------ data access
class Run:
    def __init__(self, path):
        self.path = Path(path)
        raw = self.path.read_bytes()
        self.sha = hashlib.sha256(raw).hexdigest()
        self.d = json.loads(raw)
        self.V = self.d.get("verdicts", {})
        self.X = self.d.get("X", {})
        self.corpus = self.d.get("corpus")
        self.confirmatory = self.corpus == "ipip5"

    def verdict(self, h):
        V = self.V
        if h in ("H11a", "H11b", "H11c"):
            return g(V, "H11", "verdict", h)
        if h in ("H12a", "H12b", "H12c"):
            return g(V, "H12", "verdict", h)
        if h in V and isinstance(V[h], dict):
            return V[h].get("verdict")
        return None

    def rows(self, h):
        V = self.V
        if h in ("H11a", "H11b", "H11c"):
            r = g(V, "H11", h)
            return r if isinstance(r, dict) else {}
        if h in ("H12a", "H12b", "H12c"):
            r = g(V, "H12", h)
            return r if isinstance(r, dict) else {}
        return g(V, h, "X", default={}) or {}

    def sstack(self, h):
        return g(self.V, "S_stack", h, default={}) or {}

    def sdup(self, h):
        return g(self.d, "S_dup", "verdicts", h)

    def r5_reason(self, fam="R5"):
        st = g(self.d, "r5_status", fam, default={}) or {}
        return nt(st.get("reason")) if not st.get("N") else None

    def n_main(self):
        return g(self.X, "P4_item_ridge", "n_people")


# ------------------------------------------------------------------------------------------------ section builder
class Doc:
    def __init__(self):
        self.L = []
        self.t = FIRST_TABLE

    def p(self, s=""):
        self.L.append(s)

    def table(self, caption, header, rows):
        self.p(f"**Table {self.t}.** {caption}")
        self.p()
        self.p("| " + " | ".join(header) + " |")
        self.p("|" + "---|" * len(header))
        for r in rows:
            self.p("| " + " | ".join(str(c).replace("|", "\\|") for c in r) + " |")
        self.p()
        self.t += 1
        return self.t - 1


HYPS = ["H1", "H1+", "H2a", "H2b", "H3", "H4", "H9", "H10a", "H10b", "H10c", "H11a", "H11b", "H11c",
        "H12a", "H12b", "H12c", "H13", "H14", "H15", "H16"]
DESCRIPTIVE = {"H10c", "H14", "H15"}
QUANTITY = {
    "H1": "Δ = MSE(X) − MSE(P4); L > −0.02 every X", "H1+": "Δ = MSE(X) − MSE(P4); L > +0.10 every X",
    "H2a": "C̃̄(P4) − C̃̄(X); L > 0", "H2b": "C̃̄(X); T: L > 0; R5: 90% CI within ±0.25·C̄(P4)",
    "H3": "S1p (path), full CI; Holm", "H4": "N\\*₀ (R5), median envelope; ≤ 50 / > 200",
    "H9": "MSE(R5) − best no-cohort rival; U < 0", "H10a": "MSE(R5-mc) − MSE(P1); L > −0.02",
    "H10b": "MSE(R5-stack) − MSE(P4); L > −0.005", "H10c": "R5-cal − P4 against 0.10 (descriptive)",
    "H11a": "MSE(T5) − MSE(P4); L > −0.02", "H11b": "MSE(T5-stack) − MSE(P4); L > −0.005",
    "H11c": "C̃̄(T5) − C̃̄(T5-perm); L > 0", "H12a": "MSE(R5-icl) − MSE(P4); L > −0.02",
    "H12b": "MSE(R5-icl-stack) − MSE(P4); L > −0.005", "H12c": "C̃̄(R5-icl); L > 0",
    "H13": "MSE(V-M1) − MSE(P4); gain U < −0.01", "H14": "N\\* and ρ(log size, N\\*) (descriptive)",
    "H15": "level share, C̃̄ ratio (descriptive)", "H16": "X-cal_N − envelope, N ≤ 20",
}
STACK_H = ("H10b", "H11b", "H12b")


def x_p4cv(run, nm):
    return g(run.X, nm, "delta_P4CV")


def section_51(doc, run, man):
    d = run.d
    doc.p("### 5.1 What was opened, and when")
    doc.p()
    checks = d.get("checks") or []
    n_ok = sum(1 for c in checks if c.get("ok"))
    code = g(d, "code_sha256", "adapter_identity_confirm5.py") or ""
    if run.confirmatory:
        doc.p(f"This section reports the single frozen run of the confirmatory code on IPIP-5 "
              f"(`adapter_identity_confirm5.py run --corpus ipip5`), generated {d.get('generated')}. "
              f"The code had SHA-256 `{code[:12]}…`. The run passed {n_ok} of its {len(checks)} self-checks. "
              f"Verdicts follow the rules of Section 3.7 without change; Holm corrections are within each hypothesis "
              f"[@holm1979simple].")
    else:
        doc.p(f"This text was generated from the dry run on open IPIP-4 (`adapter_identity_confirm5.py run --corpus "
              f"ipip4`), generated {d.get('generated')}, code SHA-256 `{code[:12]}…`, {n_ok} of {len(checks)} "
              f"self-checks passed. It tests the generator only; no number below is confirmatory.")
    doc.p()
    rows = [["Test people (main sample)", nn(run.n_main())]]
    msha = d.get("registered_manifest_sha256")
    if msha:
        txt = f"committed; SHA-256 `{msha[:12]}…`"
        if man and man.get("commit"):
            txt += f"; git commit `{man['commit'][:10]}` at {man['time']}"
        elif man and man.get("note"):
            txt += f"; {man['note']}"
        rows.append(["Predictions manifest", txt])
    else:
        rows.append(["Predictions manifest", "none in this JSON (no registered manifest: dry run)"])
    st = g(d, "r5_status", "R5", default={}) or {}
    n5 = st.get("N")
    if n5:
        rule = ("complete block 0–1,599 for all four models" if n5 == 1600 else
                "rule 800 (v2, v3.3, v3.7): first 800 people" if n5 == 800 else f"N = {n5:,} (rule not recognised)")
        if run.confirmatory and man and man.get("r5_rule"):
            rule += f"; manifest: {tr(man['r5_rule'])}"
        rows.append(["R5, four hosted models", f"N = {n5:,}; {rule}"])
    else:
        rows.append(["R5, four hosted models", nt(st.get("reason"))])
    pre = st.get("complete_prefix")
    if pre:
        rows.append(["R5 complete prefixes", "; ".join(f"{MODEL_NAME.get(m, m)} {v:,}" for m, v in pre.items())])
    sti = g(d, "r5_status", "R5-icl", default={}) or {}
    rows.append(["R5-icl, four hosted models",
                 f"N = {sti['N']:,}; common complete prefix ≥ 400 (v3.7)" if sti.get("N") else
                 nt(sti.get("reason"))])
    sec = [(k.split(":", 1)[1], v) for k, v in (d.get("r5_status") or {}).items() if k.startswith("R5-secondary:")]
    if sec:
        rows.append(["R5 secondary models", "; ".join(
            f"{MODEL_NAME.get(m, m)}: " + (f"N = {v['N']:,}" if v.get("N") else nt(v.get("reason")))
            for m, v in sec)])
    t5 = [(nm, x) for nm, x in run.X.items() if x.get("family") in ("T5", "T2")]
    rows.append(["H11 reader", f"{xname(d.get('t5_main'))}; {tr(g(run.V, 'H11', 'substitution'))}"
                 if d.get("t5_main") else nt(g(run.V, "H11", "reason"))])
    rows.append(["T2 / T5 readers scored", "; ".join(f"{xname(nm)} ({nn(x.get('n_people'))})" for nm, x in t5) or "none"])
    miss = [tr(s) for s in d.get("not_ready", []) if s.startswith(("t5-", "r3-"))]
    if man and man.get("closed_not_tested"):
        miss += [f"{xname(i)}: {tr(r)}" for i, r in man["closed_not_tested"] if i.startswith(("t5-", "r3-"))]
    if miss:
        rows.append(["T2 / T5 not scored", "; ".join(miss)])
    nloc = sum(1 for x in run.X.values() if x.get("family") == "local")
    rows.append(["Cohort and text rivals (local)", f"{nloc}"])
    sets = g(d, "S_dup", "sets", default={}) or {}
    if sets:
        s = f"(a) {sets.get('S_dup_a_excluded')}, (b) {sets.get('S_dup_b_excluded')} people excluded"
        if "matches_addendum" in sets:
            s += "; counts match the blind addendum" if sets["matches_addendum"] else "; counts DIFFER from the addendum"
        rows.append(["S-dup sensitivity (v3.1)", s])
    else:
        rows.append(["S-dup sensitivity (v3.1)", "not run (--skip-sdup)"])
    other = [tr(s) for s in d.get("not_ready", []) if not s.startswith(("t5-", "r3-"))]
    if other:
        rows.append(["Not ready at the run", "; ".join(other)])
    doc.table("What the confirmatory run contains (all entries from the run's JSON).", ["Item", "Value"], rows)


def verdict_cell(run, h):
    if h in DESCRIPTIVE:
        return "descriptive"
    v = run.verdict(h)
    return tr(v) if v is not None else "not tested (absent from the JSON)"


def sdup_cell(run, h):
    s = run.sdup(h)
    if s is None:
        return "—"
    if s.get("stable"):
        return "robust"
    return f"**not robust to duplicates** (S-dup(a): {tr(s.get('a'))}; S-dup(b): {tr(s.get('b'))})"


def sstack_cell(run, h):
    if h not in STACK_H:
        return ""
    s = run.sstack(h)
    if not s:
        return "—"
    v = tr(s.get("verdict"))
    main = run.verdict(h)
    if tr_verdict_key(s.get("verdict")) not in ("not_tested",) and tr_verdict_key(main) not in ("not_tested",) \
            and tr_verdict_key(s.get("verdict")) != tr_verdict_key(main):
        v += " — **depends on the stacking fit**"
    return v


def key_stat(run, h):
    """One compact cell: the X with the decisive statistic (for multi-X: every X, short)."""
    rows = run.rows(h)
    if h == "H13":
        e = g(run.V, "H13", "delta")
        return f"{est(e)}; K = {g(run.V, 'H13', 'K_per_history')}" if e else "—"
    if h == "H16":
        b = g(run.V, "H16", "best_X")
        r = g(run.V, "H16", "X", b, "curve", "20") or g(run.V, "H16", "X", b, "curve", 20)
        return f"best {xname(b)}: Δ20 = {sg(r['delta'], 3)} {ci(r['ci95'], 3)}" if b and r else "—"
    if h in ("H14", "H15", "H10c"):
        return "Section 5.4" if h != "H10c" else ("per-X table below" if rows else "—")
    if not rows:
        return "—"
    out = []
    for nm, r in rows.items():
        if not isinstance(r, dict):
            continue
        if h == "H4":
            out.append(f"{xname(nm)}: N\\*₀ {nstar(r.get('N_star_median'))}")
        elif "mean" in r:
            out.append(f"{xname(nm)}: {est(r, 4, signed=h not in ('H2b', 'H12c'))}")
    return "; ".join(out)


def section_52(doc, run):
    doc.p("### 5.2 Verdicts")
    doc.p()
    cls = {}
    for h in HYPS:
        if h in DESCRIPTIVE:
            continue
        cls.setdefault(tr_verdict_key(run.verdict(h)), []).append(h)
    parts = [f"{lab}: {', '.join(cls[k])}" for k, lab in (("confirmed", "confirmed"), ("refuted", "refuted"),
                                                         ("insufficient", "insufficient precision"),
                                                         ("not_distinguished", "not distinguished"),
                                                         ("not_tested", "not tested"), ("other", "other")) if cls.get(k)]
    p4cv = g(run.X, "P4cv_ridge", "delta_P4")
    doc.p(f"Table {doc.t} lists every registered hypothesis ({'; '.join(parts)}). Table {doc.t + 1} gives the statistic "
          f"behind each verdict, per X. Every Δ is MSE(X) − MSE(reference) on the same people; Δ > 0 means worse than "
          f"the reference. P4-CV, the qualifier of v3.4 §6, gains {est(p4cv)} over P4 on this sample.")
    doc.p()
    rows = []
    for h in HYPS:
        rows.append([h, QUANTITY[h], verdict_cell(run, h), key_stat(run, h), sstack_cell(run, h), sdup_cell(run, h)])
    doc.table("Registered hypotheses: verdicts. S-stack: sensitivity of the stacking fit (v3.19 §1), a separate reading "
              "that leaves the main verdict unchanged. S-dup: duplicate exclusions (v3.1).",
              ["H", "Quantity and rule", "Verdict", "Key statistic [95% CI]", "S-stack", "S-dup"], rows)
    # per-X detail
    rows = []
    for h in ("H1", "H1+", "H2a", "H2b", "H3", "H4", "H9", "H10a", "H10b", "H10c", "H11a", "H11b", "H11c",
              "H12a", "H12b", "H12c"):
        rr = run.rows(h)
        if not rr:
            reason = run.verdict(h) if h != "H10c" else None
            rr_reason = tr(reason) if reason else ("descriptive; no R5 rows" if h == "H10c" else
                                                   "not tested (no rows in the JSON)")
            if h == "H11c" and isinstance(g(run.V, "H11", "H11c"), str):
                rr_reason = tr(g(run.V, "H11", "H11c"))
            fam = "R5-icl" if h.startswith("H12") else "R5" if h in ("H4", "H9", "H10a", "H10b", "H10c") else ""
            if fam and run.r5_reason(fam):
                rr_reason += f"; {fam}: {run.r5_reason(fam)}"
            rows.append([h, "—", "—", "—", "—", rr_reason])
            continue
        for nm, r in rr.items():
            if h == "H4":
                lab = tr(r.get("label")) if r.get("label") else nstar(r.get("N_star_median"))
                mc = g(r, "N_star_R5_mc", "median"); cal = g(r, "N_star_R5_cal", "median")
                rows.append([h, xname(nm), f"N\\*₀ {lab} (p10/p90 envelope {nstar(r.get('N_star_p10_env'))} / "
                             f"{nstar(r.get('N_star_p90_env'))}); R5-mc {nstar(mc)}, R5-cal {nstar(cal)}", "—", "—",
                             tr(r.get("outcome"))])
                continue
            if h == "H10c":
                rows.append([h, xname(nm), f"R5-cal − P4 {est(r.get('delta_cal_minus_P4'))}; level share "
                             f"{un(r.get('L_share'), 2)}", "—", "—",
                             "descriptive; upper < 0.10: " + ("yes" if r.get("upper_below_0.10") else "no")])
                continue
            if h == "H3" and "mean" not in r:
                rows.append([h, xname(nm), "—", "—", "—", tr(r.get("outcome"))])
                continue
            signed = h not in ("H2b", "H12c")
            cell = est(r, 4, signed)
            if h in ("H2b",) and r.get("ci90"):
                cell += f"; 90% {ci(r['ci90'], 4, False)}"
                if r.get("bound"):
                    cell += f"; bound ±{un(r['bound'][1])}"
            q = r.get("P4CV_qualifier")
            if q is not None:
                cv = est(q)
                qo = r.get("P4CV_qualifier_outcome_unadjusted")
                if r.get("discordant_with_P4CV"):
                    cv += f" ({tr(qo)}; **within the under-shrinkage of the reference**)"
            elif h in ("H1", "H1+", "H11a", "H12a"):
                cv = est(x_p4cv(run, nm))
            else:
                cv = "—"
            oc = tr(r.get("outcome_detail") or r.get("outcome"))
            rows.append([h, xname(nm), cell, cv, pv(r.get("p_holm")), oc])
        if h == "H2a":
            for nm, e in (g(run.V, "H2a", "R5_descriptive", default={}) or {}).items():
                rows.append([h, xname(nm), est(e), "—", "—", "descriptive (R5)"])
        if h == "H3":
            for nm, pg in (g(run.V, "H3", "placebo_gates", default={}) or {}).items():
                rows.append([h, f"placebo {xname(nm)}", est(pg) if pg else "—", "—",
                             f"p = {pv(pg.get('p_one_sided'))}" if pg else "—",
                             ("gate fires" if pg.get("fires") else "gate does not fire") if pg else "no predictions"])
            rows.append([h, "status", "—", "—", "—", tr(g(run.V, "H3", "status"))])
        if h in STACK_H:
            s = run.sstack(h)
            if s.get("X"):
                for nm, r in s["X"].items():
                    rows.append([f"{h} S-stack", xname(nm),
                                 f"{est(r)}; β̄ {un(r.get('beta_mean'), 3)} (registered {un(r.get('beta_main_mean'), 3)}), "
                                 f"fit n = {nn(r.get('n_fit'))}",
                                 est(r.get("P4CV_qualifier")), pv(r.get("p_holm")), tr(r.get("outcome"))])
            elif s:
                rows.append([f"{h} S-stack", "—", "—", "—", "—", tr(s.get("verdict"))])
    doc.table("Statistic behind each verdict, per X. Estimates with 95% paired bootstrap intervals over people (C̃̄: "
              "influence intervals). Δ to P4-CV is the qualifier of v3.4 §6 (for stacks: P4-CV + β_j(X − P4-CV)). "
              "Holm p is one-sided, within the hypothesis.",
              ["H", "X", "Estimate [95% CI]", "Δ to P4-CV [95% CI]", "Holm p", "Outcome"], rows)
    interp = g(run.V, "H11", "interpretation_pre_registered")
    if interp:
        doc.p(f"For H11 the interpretation registered in v3 reads: {tr(interp)}.")
        doc.p()
    if g(run.V, "H1", "excluded_by_gate"):
        doc.p("Excluded by the technical gate: " + ", ".join(xname(n) for n in run.V["H1"]["excluded_by_gate"]) + ".")
        doc.p()


# ------------------------------------------------------------------------------------------------ scenarios (R6)
def scenarios(run):
    V, out = run.V, []
    k = lambda h: tr_verdict_key(run.verdict(h))  # noqa: E731

    def add(sid, rule, evidence, status, consequence):
        out.append({"id": sid, "rule": rule, "evidence": evidence, "status": status, "consequence": consequence})

    add("G", "N0 > 7.5% (instrument not calibrated; v3 §4, §8)",
        "decided before IPIP-5 by the synthetic null check (Section 3.6); not part of this JSON",
        "not re-evaluated here",
        "if triggered: H2 and H3 exploratory; MSE decomposition (H10) and H11a/b become main")
    # H
    h10a = run.verdict("H10a")
    st = "triggered" if k("H10a") == "confirmed" else ("not evaluable" if k("H10a") == "not_tested" else "not triggered")
    add("H", "H10a confirmed (v3 §8)", f"H10a: {tr(h10a)}", st,
        "thesis: a language-model prompt adds no individual information beyond the cohort mean; the rest of the loss "
        "is level calibration")
    # D'
    main_ref = [h for h in ("H10b", "H11b") if k(h) == "refuted"]
    h12b_ref = k("H12b") == "refuted"
    ss_ref = [h for h in STACK_H if tr_verdict_key(run.sstack(h).get("verdict")) == "refuted" and k(h) != "refuted"]
    ev = f"H10b: {tr(run.verdict('H10b'))}; H11b: {tr(run.verdict('H11b'))}; H12b: {tr(run.verdict('H12b'))}; " + \
         "S-stack " + ", ".join(f"{h}: {tr(run.sstack(h).get('verdict'))}" for h in STACK_H)
    disc = [nm for h in ("H10b", "H11b", "H12b") for nm, r in run.rows(h).items()
            if isinstance(r, dict) and r.get("discordant_with_P4CV")]
    if main_ref:
        st = "triggered" + (" (P4-CV qualifier discordant for " + ", ".join(xname(n) for n in disc) +
                            ": consequences hold against P4, v3.4 §6; both verdicts reported)" if disc else "")
        if h12b_ref or ss_ref:
            st += "; also " + "; ".join(([("H12b refuted")] if h12b_ref else []) +
                                        ([("S-stack refuted for " + ", ".join(ss_ref))] if ss_ref else []))
    elif h12b_ref or ss_ref:
        alt = []
        if h12b_ref:
            alt.append("H12b refuted: (a) D′ applies, since v3.4 §6 treats H12b like H10b/H11b; (b) D′ does not "
                       "apply, since v3 §8 names only H10b and H11b")
        if ss_ref:
            alt.append(f"S-stack refuted for {', '.join(ss_ref)} while the main row is not: (a) D′ applies as a "
                       "sensitivity-driven replication; (b) D′ does not apply, since v3.19 leaves main verdicts "
                       "unchanged and the text says 'depends on the stacking fit'")
        st = "[SCENARIO: decide] — " + " | ".join(alt)
    elif all(k(h) == "not_tested" for h in ("H10b", "H11b")):
        st = "not evaluable"
    else:
        st = "not triggered"
    add("D′", "H10b or H11b refuted (v3 §8; against P4, v3.4 §6)", ev, st,
        "before submission: replication on external retest corpora (100NP, HEXACO); a block of the same archive is not enough")
    # T5 not scored
    v11 = g(V, "H11", "verdict", default={}) or {}
    sub = g(V, "H11", "substitution")
    if any(str(v).startswith("не проверена (платформа)") for v in v11.values()):
        st, evd = "triggered", tr(g(V, "H11", "reason"))
    else:
        st = "not triggered"
        evd = f"H11 reader: {xname(run.d.get('t5_main'))}; {tr(sub)}" if run.d.get("t5_main") else "—"
        if sub and "4B" in sub:
            st += " (H11 on T5-4B: reported as a claim about the 4B class, v3.2 §2)"
    add("T5 not scored", "platform or GPU unavailable (v3 §8)", evd, st,
        "H11 'not tested (platform)'; thesis narrows to prompts and small LoRAs")
    # outline A-F
    r5_rows = lambda h: {nm: r for nm, r in run.rows(h).items() if nm.startswith("R5:")}  # noqa: E731
    b_hit = [nm for nm, r in r5_rows("H2b").items() if r.get("outcome") == "опровергнута"]
    add("B (outline)", "H2b refuted for some R5", "H2b R5 rows: " + (", ".join(
        f"{xname(n)} {tr(r.get('outcome_detail') or r.get('outcome'))}" for n, r in r5_rows("H2b").items()) or "none"),
        "triggered" if b_hit else ("not evaluable" if not r5_rows("H2b") else "not triggered"),
        "prompted models use the history but are still worse than ridge")
    add("C (outline)", "H1 confirmed and H1+ refuted", f"H1: {tr(run.verdict('H1'))}; H1+: {tr(run.verdict('H1+'))}",
        "triggered" if k("H1") == "confirmed" and k("H1+") == "refuted" else "not triggered",
        "thesis softens to 'not better, but close'; N\\* grows")
    add("D (outline)", "H1 refuted", f"H1: {tr(run.verdict('H1'))}",
        "triggered" if k("H1") == "refuted" else "not triggered",
        "main result reverses: the language model adds to the cohort; leakage check and replication before submission")
    # A
    t1h3 = g(run.rows("H3"), "T1_personal_lora", "outcome")
    h9 = run.rows("H9")
    h9_ok = {nm for nm, r in h9.items() if r.get("outcome") == "подтверждена"}
    comps = {"H1": k("H1") == "confirmed", "H1+": k("H1+") == "confirmed", "H2b": k("H2b") == "confirmed",
             "H3 (T1)": t1h3 == "подтверждена", "H4": k("H4") == "confirmed",
             "H9 only GLM-5.2": bool(h9) and h9_ok == {"R5:glm-5.2"}}
    avail = not any(k(h) == "not_tested" for h in ("H1", "H1+", "H2b", "H4", "H9")) and t1h3 is not None
    add("A (outline)", "H1, H1+ confirmed; H2b confirmed (T1 > 0, R5 ≈ 0); H3 confirmed for T1; H4 confirmed; "
        "H9 confirmed only for GLM-5.2", "; ".join(f"{c}: {'yes' if v else 'no'}" for c, v in comps.items()),
        ("triggered" if all(comps.values()) else "not triggered") if avail else "not evaluable (a component is not tested)",
        "thesis as registered")
    ins = [h for h in ("H1", "H1+", "H2a", "H2b", "H3", "H4", "H9", "H10a", "H10b", "H11a", "H11b", "H11c",
                       "H12a", "H12b", "H12c", "H16") if k(h) in ("insufficient", "not_distinguished")]
    add("E (outline)", "insufficient precision (v2 stopping rule → 400 pairs; equivalence in H2b not reached)",
        "insufficient precision / not distinguished: " + (", ".join(ins) or "none"),
        ("[SCENARIO: decide] — (a) E applies: report these verdicts as 'insufficient precision' without changing the "
         "thesis; (b) E does not apply: its v2 trigger (stopping rule to 400 pairs) is not part of v3") if ins else "not triggered",
        "verdicts 'insufficient precision', no change of thesis; enlarging the sample is forbidden")
    add("F (outline)", "pictures (H5–H8)", "H5–H8 withdrawn in v3 §5; method V not tested on IPIP-5", "not applicable", "—")
    changing = [s["id"] for s in out if s["id"] in ("H", "D′", "B (outline)", "C (outline)", "D (outline)")
                and str(s["status"]).startswith("triggered")]
    return out, changing


def section_53(doc, run):
    doc.p("### 5.3 Scenario")
    doc.p()
    sc, changing = scenarios(run)
    trig = [s["id"] for s in sc if str(s["status"]).startswith("triggered")]
    dec = [s["id"] for s in sc if str(s["status"]).startswith("[SCENARIO: decide]")]
    doc.p(f"The scenario rules of v3 §8 (G, H, D′, T5 not scored) complement the table A–F of the outline; both were "
          f"fixed with the hypotheses. Table {doc.t} applies them to the verdicts of Table {doc.t - 2}. "
          f"Triggered: {', '.join(trig) or 'none'}." + (f" Undecided by the rules: {', '.join(dec)}." if dec else ""))
    if len(changing) > 1:
        doc.p()
        doc.p(f"[SCENARIO: decide] — several thesis-changing scenarios are triggered at once ({', '.join(changing)}); "
              f"the plan gives no precedence between them.")
    doc.p()
    doc.table("Scenario rules applied to the verdicts (rules: v3 §8 and the outline table A–F; generator rule R6).",
              ["Scenario", "Rule", "Evidence", "Status", "Consequence for the paper"],
              [[s["id"], s["rule"], s["evidence"], s["status"], s["consequence"]] for s in sc])
    return sc, changing


def section_54(doc, run):
    doc.p("### 5.4 Exchange rate, level share and the hybrid")
    doc.p()
    h14 = g(run.V, "H14", default={}) or {}
    X = h14.get("X", {}) or {}
    order = sorted(X, key=lambda n: (0 if X[n].get("N_star_kind") == "N*₀" else 1, n))
    rows = []
    for nm in order:
        r = X[nm]
        b = r.get("N_star_boot_q025_q975")
        rows.append([xname(nm), "N\\*₀" if r.get("N_star_kind") == "N*₀" else "N\\*_trained", nn(r.get("n_people")),
                     f"{nstar(r.get('N_star_median'))} ({nstar(r.get('N_star_p10_env'))} / {nstar(r.get('N_star_p90_env'))})",
                     f"[{nn(b[0])}, {nn(b[1])}]" if b else "—",
                     tr(r.get("N_star_interp_label")) if r.get("N_star_interp_label") else "—",
                     f"{nstar(r.get('N_star_sens'))} / " + (tr(r.get("N_star_sens_interp_label"))
                                                             if r.get("N_star_sens_interp_label") else "—")])
    if rows:
        doc.p(f"Table {doc.t} gives the exchange rate (H14). N\\*₀ applies to approaches without cohort calibration; "
              f"N\\*_trained to readers fine-tuned on the 2,000-person cohort, which bounds it above (grid top 2,000; "
              f"v3.19 §2). The interpolated and wide-envelope values are descriptive.")
        doc.p()
        doc.table("Exchange rate N\\* (H14). Grid: median envelope min(P1, P4) over 200 cohort subsamples, with the p10 / "
                  "p90 envelope; person-bootstrap 95% interval; log-linear interpolation; wide envelope min(P1, P2, P3, "
                  "P4, P4-CV) (grid / interpolated).",
                  ["X", "Kind", "n", "N\\* grid (p10 / p90)", "Bootstrap 95%", "Interpolated", "Wide envelope"], rows)
    sp = h14.get("spearman", {}) or {}
    for ser, r in sp.items():
        if r.get("rho") is None:
            doc.p(f"- ρ({ser}): not computed ({tr(r.get('note'))}).")
            continue
        v = r.get("v3_19", {}) or {}
        rr = v.get("rho", {}) or {}
        s = (f"- ρ({ser}; {', '.join(xname(m) for m in r.get('members', []))}) = {un(r['rho'], 2)} "
             f"{ci(r.get('rho_boot_ci95_people'), 2, False)}; interpolated {_rho(rr.get('interp'))}, wide envelope "
             f"{_rho(rr.get('sens'))} / {_rho(rr.get('sens_interp'))} (grid / interpolated)")
        w = v.get("without_27b")
        if w:
            s += f"; without 27B: grid {_rho(w.get('median'))}, interpolated {_rho(w.get('interp'))}"
        loo = (v.get("leave_one_out", {}) or {}).get("interp")
        if loo:
            s += "; leave-one-out (interpolated): " + ", ".join(f"{tr(kk)} {_rho(vv)}" for kk, vv in loo.items())
        doc.p(s + ".")
    if sp:
        ap = h14.get("author_prediction_N_star_le_50_all")
        doc.p(f"- Author's forecast in v3.10 (N\\* ≤ 50 for every language-model X): "
              f"{'holds' if ap else 'does not hold' if ap is False else 'not evaluable'}.")
        doc.p()
    h15 = g(run.V, "H15", "X", default={}) or {}
    if h15:
        rows = [[xname(nm), sg(r.get("L_level")), sg(r.get("mse_minus_P4")), sg(r.get("mse_minus_P4CV")),
                 sg(r.get("level_share_of_loss"), 2) if r.get("level_share_of_loss") is not None else "—",
                 un(r.get("C_tilde_bar_ratio_to_P4"), 2), "yes" if r.get("C_tilde_bar_lower_gt0") else "no"]
                for nm, r in h15.items()]
        doc.table("Level against structure (H15, descriptive). Level share = L / (MSE(X) − MSE(P4)) when the "
                  "denominator is positive.",
                  ["X", "L", "Δ to P4", "Δ to P4-CV", "Level share", "C̃̄ / C̃̄(P4)", "Lower C̃̄ > 0"], rows)
    h16 = g(run.V, "H16", default={}) or {}
    if h16.get("X"):
        grid = sorted({int(n) for r in h16["X"].values() for n in (r.get("curve") or {})})
        rows = []
        for nm, r in sorted(h16["X"].items(), key=lambda kv: (not kv[1].get("candidate_v314"), kv[0])):
            cells = []
            for n in grid:
                c = (r.get("curve") or {}).get(str(n)) or (r.get("curve") or {}).get(n) or {}
                cells.append(f"{sg(c.get('delta'), 3)} {ci(c.get('ci95'), 3)}" if c.get("delta") is not None else "—")
            lab = xname(nm) + ("" if r.get("candidate_v314") else " (descr.)")
            rows.append([lab, nstar(r.get("N_x")) if not isinstance(r.get("N_x"), str) else tr(r.get("N_x"))] + cells)
        doc.p(f"H16 (hybrid X-cal_N against the cohort envelope at the same N; v3.14): verdict **{tr(h16.get('verdict'))}**; "
              f"best candidate by training MSE at N = 20: {xname(h16.get('best_X')) if h16.get('best_X') else 'none'}. "
              f"Candidates are R5, R5-icl and T1; T5 and T2 rows are descriptive.")
        doc.p()
        doc.table("Hybrid X-cal_N (H16). ΔN = median over subsamples of MSE(X-cal_N) − MSE(envelope_N) "
                  "[95% CI, people × subsamples]; Δ > 0 means worse than the cohort. N_x: first N at which the envelope "
                  "is no worse than X-cal.",
                  ["X", "N_x"] + [f"Δ{n}" for n in grid], rows)
    elif h16:
        doc.p(f"H16: {tr(h16.get('verdict'))}.")
        doc.p()


def _rho(v):
    if v is None:
        return "—"
    if isinstance(v, str):
        return tr(v)
    return un(v, 2)


def section_55(doc, run):
    d = run.d
    doc.p("### 5.5 Controls and technical gates")
    doc.p()
    rows = []
    nc = d.get("negative_control", {}) or {}
    appl = {k: v for k, v in nc.items() if "a_pass" in v}
    nap = [k for k, v in nc.items() if "a_pass" not in v]
    cnt = lambda key: sum(1 for v in appl.values() if v.get(key))  # noqa: E731
    v3f = [k for k, v in appl.items() if g(v, "v3_registered_seed4040", "pass") is False]
    bmax = max((abs(v.get("b_mean_C_tilde", 0)) for v in appl.values()), default=None)
    bound = sorted({round(v.get("bound_0.25_Cbar_P4", 0), 4) for v in appl.values()})
    rows.append(["Negative-control target (v3.4 §4.3)", "(a) ≥ 78/100 90% CIs cover 0; (a′) same for C̄; (b) mean C̃ "
                 "within ±0.25·C̄(P4)", tr(d.get("negative_control_verdict")),
                 f"{len(appl)} X: (a) {cnt('a_pass')}, (a′) {cnt('a_prime_pass')}, (b) {cnt('b_pass')} pass; "
                 f"max |mean C̃| {un(bmax)}; bound ±{'/'.join(un(b) for b in bound)}; not applicable (C ≡ 0): "
                 f"{len(nap)}; registered single-seed v3 criterion fails for {len(v3f)} X (descriptive)"])
    lk = d.get("leak_control", {}) or {}
    ob = {k: v for k, v in lk.items() if v.get("obligatory")}
    mx = max((max(abs(v["ci99_of_mean"][0]), abs(v["ci99_of_mean"][1])) for v in lk.values() if v.get("ci99_of_mean")),
             default=None)
    rows.append(["Leakage into training (v3.4 §5)", "99% CI of mean C̃ over 100 training-target permutations contains 0",
                 tr(d.get("leak_control_verdict")),
                 f"mandatory {sum(1 for v in ob.values() if v.get('pass'))}/{len(ob)} pass; descriptive "
                 f"{sum(1 for k, v in lk.items() if not v.get('obligatory') and v.get('pass'))}/"
                 f"{sum(1 for v in lk.values() if not v.get('obligatory'))}; max |99% bound| {un(mx)}"])
    tg = g(run.V, "technical_gate", default={}) or {}
    fail = [k for k, v in tg.items() if not v.get("passed")]
    vs = [v.get("test_valid_share", v.get("valid_share")) for v in tg.values()]
    vs = [x for x in vs if x is not None]
    sds = [v.get("signal_sd") for v in tg.values() if v.get("signal_sd") is not None]
    rows.append(["Technical gate, scored X (v3 §5)", "≥ 95% valid; signal SD > 0.05",
                 f"{len(tg) - len(fail)}/{len(tg)} pass" + (f"; fail: {', '.join(xname(f) for f in fail)}" if fail else ""),
                 f"min valid share {un(min(vs), 3) if vs else '—'}; min signal SD {un(min(sds), 3) if sds else '—'}"])
    tr5 = d.get("technical_gate_R5_training", {}) or {}
    ok = [k for k, v in tr5.items() if v.get("passed")]
    no = [k for k, v in tr5.items() if "passed" not in v]
    bad = [k for k, v in tr5.items() if v.get("passed") is False]
    rows.append(["Technical gate, R5 / R5-icl on training answers (v3.7)", "as above, before test data",
                 f"{len(ok)}/{len(tr5) - len(no)} with a cache pass" + (f"; fail: {', '.join(bad)}" if bad else ""),
                 ("no training cache: " + ", ".join(no)) if no else "—"])
    rows.append(["Placebo gates of H3 (v3.4 §2.3)", "ridge α = 100 and α = 1,000 not refuted by S1p",
                 tr(g(run.V, "H3", "status")),
                 "; ".join(f"{xname(k)} {est(v)}, p = {pv(v.get('p_one_sided'))}" for k, v in
                           (g(run.V, "H3", "placebo_gates", default={}) or {}).items() if v)])
    sv = g(d, "S_dup", "verdicts", default={}) or {}
    nr = [h for h, v in sv.items() if not v.get("stable")]
    rows.append(["Duplicates, S-dup(a/b) (v3.1)", "verdict unchanged under both exclusions",
                 f"{len(sv) - len(nr)}/{len(sv)} robust" if sv else "not run",
                 ("not robust: " + ", ".join(nr)) if nr else "—"])
    checks = d.get("checks") or []
    badc = [c.get("check") for c in checks if not c.get("ok")]
    rows.append(["Self-checks of the code", "all pass", f"{len(checks) - len(badc)}/{len(checks)}",
                 ("failed: " + "; ".join(tr(c) for c in badc)) if badc else "—"])
    doc.table("Negative control, leakage control and technical gates.", ["Control", "Criterion", "Result", "Detail"], rows)


KEY_X = ["P4cv_ridge", "t5-9b-real", "t5-27b-real", ("t5-auto-9b-full", "t5-auto-9b")] + \
        [f"R5:{m}" for m in HOSTED] + [f"R5-icl:{m}" for m in HOSTED] + ["P8_mice"]


def _pick(run, k):
    if isinstance(k, tuple):
        for c in k:
            if c in run.X:
                return c
        return k[0]
    return k


def _cls(e):
    lo, hi = e["ci95"]
    return "worse" if lo > 0 else "better" if hi < 0 else "≈"


def _missing(run, nm):
    if nm.startswith("R5-icl:"):
        return run.r5_reason("R5-icl") or "not tested (absent from the JSON)"
    if nm.startswith("R5:"):
        return run.r5_reason("R5") or "not tested (absent from the JSON)"
    nr = [s.split(":", 1)[1].strip() for s in run.d.get("not_ready", []) if s.startswith(nm + ":")]
    return nt(nr[0] if nr else None)


def section_56(doc, run, run4):
    doc.p("### 5.6 Exploration against confirmation")
    doc.p()
    if run4 is None:
        doc.p("not tested (no IPIP-4 dry-run JSON given)")
        doc.p()
        return []
    same = run4.sha == run.sha
    doc.p(f"Table {doc.t} sets the key X of the exploration (Section 4; dry run `{run4.path.name}`) against "
          f"{'the same JSON (generator check only)' if same else 'IPIP-5'}. A direction counts as reproduced when the "
          f"interval class (worse than P4, better than P4, or interval covering zero) is the same on both samples "
          f"(generator rule R7).")
    doc.p()
    rows, summary = [], []
    for k in KEY_X:
        n4, n5 = _pick(run4, k), _pick(run, k)
        e4, e5 = g(run4.X, n4, "delta_P4"), g(run.X, n5, "delta_P4")
        c4 = est(e4) if e4 else _missing(run4, n4)
        c5 = est(e5) if e5 else _missing(run, n5)
        q4 = est(g(run4.X, n4, "delta_P4CV")) if e4 and n4 != "P4cv_ridge" else ("0 (reference)" if e4 else "—")
        q5 = est(g(run.X, n5, "delta_P4CV")) if e5 and n5 != "P4cv_ridge" else ("0 (reference)" if e5 else "—")
        if e4 and e5:
            a, b = _cls(e4), _cls(e5)
            if a == b:
                rep = "yes" + (" (both cover 0)" if a == "≈" else f" ({a} on both)")
            elif (e4["mean"] > 0) == (e5["mean"] > 0):
                rep = f"direction only ({a} → {b})"
            else:
                rep = f"no ({a} → {b})"
        else:
            rep = "—"
        lab = xname(n5) + (f" / {xname(n4)}" if n4 != n5 else "")
        rows.append([lab, nn(g(run4.X, n4, "n_people")), c4, q4, nn(g(run.X, n5, "n_people")), c5, q5, rep])
        summary.append({"X_ipip4": n4, "X_ipip5": n5, "ipip4": e4, "ipip5": e5, "reproduced": rep})
    doc.table("Key X on the open IPIP-4 test block (exploration) and on IPIP-5 (confirmation): Δ to P4 and to P4-CV "
              "on the same people [95% CI]; Δ > 0 means worse than the reference.",
              ["X", "n (IPIP-4)", "Δ to P4, IPIP-4", "Δ to P4-CV, IPIP-4", "n (IPIP-5)", "Δ to P4, IPIP-5",
               "Δ to P4-CV, IPIP-5", "Reproduced"], rows)
    return summary


# ------------------------------------------------------------------------------------------------ manifest (optional)
def manifest_info(run, path):
    msha = run.d.get("registered_manifest_sha256")
    if not msha or not path or not Path(path).exists():
        return None
    p = Path(path)
    if hashlib.sha256(p.read_bytes()).hexdigest() != msha:
        return {"note": "the local manifest file differs from the SHA-256 recorded in the run; not used"}
    info = {}
    try:
        out = subprocess.run(["git", "log", "-1", "--format=%H|%cI", "--", p.name], cwd=p.parent,
                             capture_output=True, text=True, timeout=20).stdout.strip()
        if out:
            info["commit"], info["time"] = out.split("|", 1)
    except Exception:  # noqa: BLE001
        pass
    m = json.loads(p.read_text())
    info["r5_rule"] = g(m, "r5_common_N", "rule")
    info["closed_not_tested"] = [(e["id"], e.get("reason") or e["status"]) for e in m.get("closed_list", [])
                                 if not str(e.get("status", "")).startswith("есть")]
    return info


# ------------------------------------------------------------------------------------------------ abstract numbers
def abstract_numbers(run, sc, changing, repl):
    V, X = run.V, run.X
    keyx = {}
    for k in KEY_X + ["T1_personal_lora", "r3-4b-base"]:
        nm = _pick(run, k)
        if nm in X:
            keyx[nm] = {"n": X[nm].get("n_people"), "delta_P4": _e(X[nm].get("delta_P4")),
                        "delta_P4CV": _e(X[nm].get("delta_P4CV")), "C_tilde_bar": _e(X[nm].get("C_tilde_bar"))}
        else:
            keyx[nm] = {"status": _missing(run, nm)}
    h14 = {nm: {k: r.get(k) for k in ("N_star_kind", "N_star_median", "N_star_interp", "N_star_sens_interp",
                                      "N_star_boot_q025_q975", "n_people")}
           for nm, r in (g(V, "H14", "X", default={}) or {}).items()}
    best = g(V, "H16", "best_X")
    stack = {h: {"main": tr(run.verdict(h)), "s_stack": tr(run.sstack(h).get("verdict")),
                 "main_rows": {nm: {"delta": _e(r), "P4CV": _e(r.get("P4CV_qualifier")), "p_holm": r.get("p_holm")}
                               for nm, r in run.rows(h).items() if isinstance(r, dict) and "mean" in r},
                 "s_stack_rows": {nm: {"delta": _e(r), "P4CV": _e(r.get("P4CV_qualifier")), "beta_mean": r.get("beta_mean"),
                                       "beta_main_mean": r.get("beta_main_mean"), "p_holm": r.get("p_holm")}
                                  for nm, r in (run.sstack(h).get("X") or {}).items()}} for h in STACK_H}
    return {
        "_source": {"json": str(run.path), "json_sha256": run.sha, "generator": "manuscript/make_s5.py",
                    "note": "every value copied from the run JSON; Δ > 0 = worse than the reference"},
        "confirmatory": run.confirmatory, "corpus": run.corpus, "status": run.d.get("status"),
        "generated": run.d.get("generated"), "registered_manifest_sha256": run.d.get("registered_manifest_sha256"),
        "n_people": run.n_main(), "R5_N": g(run.d, "r5_status", "R5", "N"), "R5_icl_N": g(run.d, "r5_status", "R5-icl", "N"),
        "t5_main": run.d.get("t5_main"),
        "verdicts": {h: ("descriptive" if h in DESCRIPTIVE else tr(run.verdict(h))) for h in HYPS},
        "not_robust_to_duplicates": [h for h, v in (g(run.d, "S_dup", "verdicts", default={}) or {}).items()
                                     if not v.get("stable")],
        "stacking": stack,
        "P4CV_minus_P4": _e(g(X, "P4cv_ridge", "delta_P4")),
        "key_X": keyx,
        "H11": {"a": _e(g(V, "H11", "H11a", run.d.get("t5_main") or "", default=None)),
                "b": _e(g(V, "H11", "H11b", run.d.get("t5_main") or "", default=None)),
                "c": _e(g(V, "H11", "H11c", run.d.get("t5_main") or "", default=None)),
                "interpretation": tr(g(V, "H11", "interpretation_pre_registered"))},
        "H13": {"verdict": tr(run.verdict("H13")), "delta": _e(g(V, "H13", "delta"))},
        "H14": h14,
        "H14_spearman": {s: {"rho": r.get("rho"), "ci95": r.get("rho_boot_ci95_people"),
                             "interp": g(r, "v3_19", "rho", "interp")} for s, r in (g(V, "H14", "spearman", default={}) or {}).items()},
        "H16": {"verdict": tr(g(V, "H16", "verdict")), "best_X": best,
                "curve_best": {n: {"delta": c.get("delta"), "ci95": c.get("ci95")}
                               for n, c in (g(V, "H16", "X", best, "curve", default={}) or {}).items()} if best else None},
        "scenarios": {s["id"]: s["status"] for s in sc}, "thesis_changing_triggered": changing,
        "negative_control": tr(run.d.get("negative_control_verdict")), "leak_control": tr(run.d.get("leak_control_verdict")),
        "checks_all_ok": run.d.get("checks_all_ok"), "checks_n": len(run.d.get("checks") or []),
        "ipip4_vs_ipip5": repl,
    }


def _e(e):
    if not isinstance(e, dict) or e.get("mean") is None:
        return None
    return {"mean": e["mean"], "ci95": e.get("ci95")}


# ------------------------------------------------------------------------------------------------ main
def build(run, run4, man):
    doc = Doc()
    banner = (None if run.confirmatory else
              f"> **DRY RUN on {str(run.corpus).upper().replace('IPIP', 'IPIP-')} — not confirmatory.** Generated from "
              f"`{run.path.name}` to test the generator; the numbers are exploratory and must not be cited as IPIP-5 results.")
    doc.p("<!--")
    doc.p(f"S5 generated by manuscript/make_s5.py from {run.path.name} (sha256 {run.sha[:16]}…). Do not edit by hand: "
          f"rerun the generator. Every number comes from that JSON; IPIP-4 numbers in 5.6 from "
          f"{run4.path.name if run4 else '—'}.")
    doc.p("Markers: [SCENARIO: decide] = the registered rules do not settle the scenario; both alternatives are given.")
    doc.p("-->")
    doc.p()
    doc.p("## 5 Confirmatory results on IPIP-5")
    doc.p()
    if banner:
        doc.p(banner)
        doc.p()
    section_51(doc, run, man)
    section_52(doc, run)
    sc, changing = section_53(doc, run)
    section_54(doc, run)
    section_55(doc, run)
    repl = section_56(doc, run, run4)
    return "\n".join(doc.L).rstrip() + "\n", sc, changing, repl


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--json", default=str(A / "adapter-identity-confirm5-ipip5.json"))
    ap.add_argument("--ipip4-json", default=str(DEFAULT_IPIP4))
    ap.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    ap.add_argument("--out", default=None)
    ap.add_argument("--abstract-out", default=None)
    a = ap.parse_args()
    run = Run(a.json)
    run4 = Run(a.ipip4_json) if a.ipip4_json and Path(a.ipip4_json).exists() else None
    out = Path(a.out) if a.out else DEFAULT_OUT
    absp = Path(a.abstract_out) if a.abstract_out else (out.parent / "abstract-numbers.json" if a.out else DEFAULT_ABS)
    if not run.confirmatory and (out.resolve() == DEFAULT_OUT.resolve() or absp.resolve() == DEFAULT_ABS.resolve()):
        raise SystemExit("refusing to write a non-IPIP-5 run into the manuscript paths; pass --out / --abstract-out")
    man = manifest_info(run, a.manifest) if run.confirmatory else None
    text, sc, changing, repl = build(run, run4, man)
    out.write_text(text)
    absp.write_text(json.dumps(abstract_numbers(run, sc, changing, repl), indent=1, ensure_ascii=False) + "\n")
    print(f"wrote {out}\nwrote {absp}")
    if UNTRANSLATED:
        print("UNTRANSLATED strings (printed as [untranslated: ...]):", file=sys.stderr)
        for s in sorted(set(UNTRANSLATED)):
            print("  " + s, file=sys.stderr)


if __name__ == "__main__":
    main()
