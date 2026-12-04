---
title: log
type: meta
---

# Журнал

- 2026-12-04 Создан план text-vs-cohort-plan.md (draft), ждёт регистрации гипотез H1–H6.

## 2026-12-04 — literature-review (verification) + Stage 2 audit
- literature-scout verified 16 visual-channel references via Crossref/OpenAlex/Open Library. Corrections: Gerlach 2018 uses three IPIP sets + BBC-44 (BFI-44); trustworthiness first defined in Venna & Kaski 2001 (ICANN); Mehrabian 1996 (AJP) abstract has no Big Five→PAD equations (unverified, not cited as equations); Valdez & Mehrabian 1994 equations confirmed (P=.69B+.22S, A=−.31B+.60S, D=−.76B+.32S). Manuscript references updated; no "[To verify.]" left.
- mapping_audit.py finished (9 methods). L5 and L6 rich fail C4/C3 under Appendix V; K5 not yet implemented. Manuscript §4.8.2 filled.

## 2026-12-04 — пред-тесты гипотез и v2 (text-vs-cohort-plan)

- Пред-тесты H1–H9 на открытой IPIP‑4 (R5: 4 модели × 60 обучающих людей; VLM: 2 модели × 120; офлайн-проверки H2–H4, H8, H9). IPIP‑5 не тронута.
- Отчёт: `hypothesis-pretests.md`; агрегаты: `hypothesis-pretests.json`, `pretests/*.json`.
- Гипотезы плана переведены в v2 до заморозки; статус плана — draft.
- Найдено:
  - рассуждение у glm/deepseek съедает лимит токенов → `reasoning none`;
  - рендерер формы рисует «приятный» образ треугольником → требуется новая версия.

## 2026-12-04 — гипотезы v2 заморожены; итоговая архитектура статьи

- План `text-vs-cohort-plan.md`: status pre-registered (согласие пользователя «да»). IPIP‑5 не открыта.
- Outline `manuscript/outline/manuscript.md` переписан: тезис о двух режимах LLM, сценарии исходов A–F, порядок работы. Ожидает STOP 1.
