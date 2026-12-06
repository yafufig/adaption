# Статья «Текст против когорты»: карта каталога

## Документы статьи

| Что | Где |
|---|---|
| Актуальный препринт (PDF/HTML) | `manuscript/build/preprint-v3-draft.pdf`, `.html` |
| Секции препринта | `manuscript/preprint-v3-{abstract,S1-S2,S3-design,S4-exploratory,S5-confirmatory,S6-discussion,appendix-B-images}.md` |
| Сборщик препринта | `manuscript/build_preprint.py` |
| Итоговая архитектура | `manuscript/outline/preprint-v3.md` |
| Действующий основной план до IPIP‑5 | `input/ideas/text-vs-cohort-plan-v3.md` + отдельные поправки через v3.20 |
| Независимый резерв IPIP‑5 / H16‑G | `input/ideas/text-vs-cohort-plan-v3.21.md`, `h16g_reserve.py`, `h16g-reserve.{json,md}` |
| Внешний тест 100NP | `input/ideas/text-vs-cohort-plan-v3.22.md`, `h16g_100np.py`, `h16g-100np-selftest.json` |
| Спецификация экспериментов, данных, метрик, бенчмарков | `input/ideas/text-vs-cohort-experiments.md` |
| Предрегистрированный план v2 и ранняя рукопись (история) | `input/ideas/text-vs-cohort-plan.md`, `manuscript/manuscript.md` |
| Дизайн / дизайн картинок | `input/ideas/text-vs-cohort-design.md`, `input/ideas/psychotype-images-design.md` |
| Пред-тесты гипотез | `hypothesis-pretests.md`, `hypothesis-pretests.json`, `pretests/` |
| Независимые и финальные рецензии | `manuscript/reviews/` |
| Ссылки и аудит литературы | `manuscript/references-preprint-v3.bib`, `manuscript/references-preprint-v3-audit.md`, `prior-art-audit.md` |
| Журнал проекта | `knowledge/_meta/log.md` |

## Эксперименты

| Эксперимент | Протокол | Код | Агрегаты |
|---|---|---|---|
| Персональная LoRA: привязка, перенос, точность | `adapter-identity-protocol.md`, `adapter-identity-confirmation.md` | `adapter_identity_lora.py`, `adapter_identity_confirm.py`, `adapter_identity_audit.py` | `adapter-identity-*.json` |
| Корпуса | — | `adapter_identity_ipip.py`, `_hexaco.py`, `_100np.py`; Twin через `brockbank2025_audit.py` и `view_pilot.py` (их хэши закреплены в манифесте подтверждения) | `data-audit/twin-wave4-audit.json` |
| R1 — ridge-эталон | `adapter-identity-ridge-reference.md` | `adapter_identity_ridge_reference.py` | `adapter-identity-ridge-reference.json` |
| R2 — стэкинг | `adapter-identity-r2-protocol.md` | `adapter_identity_r2.py` | `adapter-identity-r2-*.json` |
| R3 — дообученный читатель | `adapter-identity-r3-protocol.md` | `adapter_identity_r3.py` | — |
| R4 — S1 | `adapter-identity-r4-protocol.md` | `adapter_identity_r4.py` | `adapter-identity-r4-*.json` |
| R5 — промпт | `adapter-identity-r5-protocol.md` | `adapter_identity_r5.py`, `pretest_r5.py` | `pretests/r5-summary.json` |
| R6 — лестница и кривая когорты | `adapter-identity-r6-protocol.md` | `adapter_identity_r6.py` | `adapter-identity-r6-*.json` |
| Подтверждение IPIP‑5, H1–H17 | поправки v3–v3.20 | `adapter_identity_confirm5.py`, `manuscript/make_s5.py` | `adapter-identity-confirm5-ipip5.{json,md}` |
| H16‑G на резерве IPIP‑5 | `input/ideas/text-vs-cohort-plan-v3.21.md` | `h16g_reserve.py` | `h16g-reserve.{json,md}` |
| Внешний H16‑G на 100NP | `input/ideas/text-vs-cohort-plan-v3.22.md` | `h16g_100np.py`, `r5_scheduler.py` | `h16g-100np.{json,md}`, `h16g-100np-data-audit.json`, `h16g-100np-selftest.json` |
| Картинки | `input/ideas/psychotype-images-design.md` | `prototypes/` | `prototypes/*.json`, `pretests/vlm-summary.json` |

`data-expansion/prepare.py` уровнем выше тоже закреплён в манифесте и не удаляется.

## Проверка

```bash
python3 tools/verify_handoff.py
.venv/bin/python outputs/topic-search/fresh-fields-and-personality/article-study/manuscript/build_preprint.py
```

Индивидуальные ответы, веса и ключи хранятся только в `work/` и `.env` (вне git). Adaption: `adaption-lora-fit.md`, запуск через `tools/adaption_env.py`.

Материалы отдельного эксперимента о выборе текстового свидетельства по группам BFI удалены при чистке. Они остаются в истории git до коммита `4f436ef` включительно.
