# Статья «Текст против когорты»: карта каталога

## Документы статьи

| Что | Где |
|---|---|
| Итоговая архитектура статьи | `manuscript/outline/manuscript.md` |
| Черновик рукописи | `manuscript/manuscript.md` |
| Действующий план, гипотезы v3 (до IPIP‑5) | `input/ideas/text-vs-cohort-plan-v3.md` |
| Спецификация экспериментов, данных, метрик, бенчмарков | `input/ideas/text-vs-cohort-experiments.md` |
| Предрегистрированный план v2 (история, не меняется) | `input/ideas/text-vs-cohort-plan.md` |
| Дизайн | `input/ideas/text-vs-cohort-design.md` |
| Дизайн картинок | `input/ideas/psychotype-images-design.md` |
| Пред-тесты гипотез | `hypothesis-pretests.md`, `hypothesis-pretests.json`, `pretests/` |
| Независимые рецензии 2026‑12‑04 | `manuscript/reviews/` |
| Прежние рецензии и проверки | `manuscript/review-round1.md`, `manuscript/novelty-review.md` |
| Ссылки | `manuscript/references-verified.md` |
| Аудит литературы | `prior-art-audit.md` |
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
| Картинки | `input/ideas/psychotype-images-design.md` | `prototypes/` | `prototypes/*.json`, `pretests/vlm-summary.json` |

`data-expansion/prepare.py` уровнем выше тоже закреплён в манифесте и не удаляется.

## Проверка

```bash
python3 tools/verify_handoff.py
```

Индивидуальные ответы, веса и ключи хранятся только в `work/` и `.env` (вне git). Adaption: `adaption-lora-fit.md`, запуск через `tools/adaption_env.py`.

Материалы отдельного эксперимента о выборе текстового свидетельства по группам BFI удалены при чистке. Они остаются в истории git до коммита `4f436ef` включительно.
