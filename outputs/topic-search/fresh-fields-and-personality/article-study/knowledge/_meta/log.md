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

## 2026-12-04 — план v3 (text-vs-cohort-plan), до вскрытия IPIP‑5

- Решения пользователя: (а) пересмотр v3 принят целиком; (б) платные прогоны разрешены в пределах 4 × 1 500 USD — R5 на обучающих IPIP‑4 и всё возможное по сильному адаптеру на Adaption; невозможное без GPU ждёт GPU пользователя; (в) ветка картинок развивается как собственный метод V с кластеризацией вместо kNN, регистрируется отдельно (v3.1).
- Создан `input/ideas/text-vs-cohort-plan-v3.md` (status: pre-registered). Файл v2 не менялся.
- Изменения: нуль калибровки с равными нагрузками (N0), «пунктовая привязка» вместо «нюансов», нормированный C̃, разложение MSE (уровень/отклонения/привязка), R5‑mc/R5‑cal/R5‑stack, H10 (уровень против информации), H11 (сильный адаптер T5 на Qwen3.5‑9B, T5‑perm), правила с тремя исходами и Holm, расширенная сетка N\*, допуск по сигнальному SD, отрицательная контрольная цель, спецификация второй лотереи IPIP‑5, соперник Abdurahman 2023 в H9, позиционирование к Ahn 2026 и Holtdirk 2026, H5–H8 выведены из v3.
- IPIP‑5 не читалась. Ни один прогноз на IPIP‑5 не сделан.
- Каталог Adaption проверен по слотам 1–3 (только чтение, расход 0): см. §12 плана v3.

## 2026-12-04 — задача 0′ и поправка v3.1 (до прогнозов на IPIP‑5)

- `load_ipip5()` (коммит 019a8c3) и слепой манифест `ipip5-manifest.json` (b634c4b): 9 920 строк прошли вторую лотерею, 5 917 пригодны, 1 600 тестовых, пересечение индексов с пулом IPIP‑1…4 = 0. Ответы не читались.
- Неожиданность: 3 тестовых человека с точным 50-совпадением с IPIP‑1…4 (7 совпадений по блокам: 1/3/2/1).
- Рецензия по спецификации: соответствует; в манифесте лишние служебные числа (признаны допустимыми). Рецензия качества: блок корректен; рекомендации — раздельный доступ к целям, расширенные слепые счётчики, версии окружения, правило для дубликатов, резерв.
- Поправка `input/ideas/text-vs-cohort-plan-v3.1.md`: основной анализ на всех 1 600, чувствительность S‑dup(а/б), резерв 4 317 строк, раздельный доступ к целям. Метод V переносится в v3.2.
- 2026-12-04 · deviation · plan=text-vs-cohort-plan-v3 · правило для дубликатов IPIP‑5 добавлено после построения манифеста, до прогнозов; ответы не видели.
