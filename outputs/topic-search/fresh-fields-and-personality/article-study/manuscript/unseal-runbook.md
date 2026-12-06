---
title: "Регламент вскрытия IPIP‑5 (после отсечки 2026‑12‑06 15:00, только по решению пользователя)"
type: runbook
created: 2026-12-06
plan: v3.11 (отсечка), v3.19
---

# Регламент вскрытия IPIP‑5

Все команды — из корня репозитория `adaption-handoff`, `A = outputs/topic-search/fresh-fields-and-personality/article-study`. Порядок обязателен: прогнозы фиксируются до чтения целей.

## 0. Отсечка 15:00 (без решения пользователя — только это)
1. Остановить планировщики R5: `pkill -f r5_scheduler` (по PID, не трогая свою ssh/shell‑сессию).
2. Если идёт оценка T5‑2b‑relabel — дождаться; если не успела к 15:00 на IPIP‑5 — статус «не проверено (срок)» записывается в журнал до манифеста.
3. Прогнозы relabel уже в work/t5/probs/ (полный протокол, GPU; описательный X, v3.19 §7).
4. `.venv/bin/python $A/adapter_identity_confirm5.py manifest-draft` → проверить `work/ipip5/predictions-manifest-draft.json`: у каждого X статус «есть» или «не проверено: причина»; нет статуса «ожидается».
5. Запись в журнал: время отсечки, покрытие R5 (N = 1 600 / правило 800), R5‑icl N, T5‑2b‑relabel статус.

## 1. Решение пользователя «вскрывай»
6. Записать решение в журнал дословно с временем.
7. `cp work/ipip5/predictions-manifest-draft.json $A/ipip5-predictions-manifest.json`, поменять поле status на «REGISTERED», добавить v3.20 в plan_versions, `git add` + commit + push. **Только после коммита** загрузчик целей откроется.
8. `cd $A && ../../../../.venv/bin/python adapter_identity_confirm5.py run --corpus ipip5 --out-prefix adapter-identity-confirm5-ipip5` (одна замороженная команда; вердикты H1–H16 + S‑stack + S‑dup).
9. H17 с поведенческой частью R5: `.venv/bin/python $A/h17_prh_vs_lecun.py run --confirm5 $A/adapter-identity-confirm5-ipip5.json`.
10. T5‑2b‑relabel: отношение R = C̃̄(relabel)/C̃̄(t5‑2b‑real) на общих людях с бутстрэпом людей — на IPIP‑4 (400) и IPIP‑5 (400) — правило чтения v3.19 §7.
11. Коммит агрегатов (json/md), без индивидуальных данных.

## 2. Рукопись
12. S5: `cd $A && OMP_NUM_THREADS=2 ../../../../.venv/bin/python manuscript/make_s5.py --json adapter-identity-confirm5-ipip5.json --ipip4-json adapter-identity-confirm5-ipip4-dryrun-v319.json` → manuscript/preprint-v3-S5-confirmatory.md + abstract-numbers.json; проверить stderr на UNTRANSLATED; решить места [SCENARIO: decide] (неоднозначности плана: D′ при H12b; только S‑stack; E; несколько сценариев сразу) и записать решение в журнал; добавить S5 в build_preprint.py.
13. Снять метки [IF CONFIRMED]/[IF NOT]/[S5] в S6; аннотация; сводная таблица «вопрос → эксперимент → ответ» обновлена.
14. Вторая рецензия (быстрый проход) и сборка PDF.

## Если пользователь не решает вскрывать
Рукопись остаётся с разведкой (S4) и условным S6; IPIP‑5 запечатан; манифест‑черновик хранится локально.
