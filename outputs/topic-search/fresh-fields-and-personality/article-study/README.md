# Воспроизведение пилотов и фиксация эксперимента

[План статьи](plan.md) · [Журнал проверок](review-ledger.md) · [Adaption](adaption-docs-check.md)

## Исходники

- Twin‑2K‑500, выгрузка `wave1_3_response.csv` из версии `a2b5e4e`, локально `work/twin-bfi-wave1_3.csv`. SHA‑256 `fc227b1682e2654fd4b2a8152294b68118c0e3be4d83f4a9af5f3e96df56d3f0`. Используем три ответа человека и 44 пункта BFI. Карточка указывает CC BY 4.0. [Датасет и атрибуция](https://huggingface.co/datasets/LLM-Digital-Twin/Twin-2K-500#license) · [Версия CSV](https://huggingface.co/datasets/LLM-Digital-Twin/Twin-2K-500/tree/a2b5e4e/question_catalog_and_human_response_csv)
- Brockbank CogSci 2025, архив commit `83436710c509e9d226cbafc9b9a7a50461b18e6c`, SHA‑256 `4a1eb7f8a08c76ed00d3c70d0dc7286cffb7ba426f6ef4144afe7581c28ec700`. Нужны данные второго эксперимента. Аудит проверяет ключи, формулировки и пригодность по бюджету. Результаты экспериментов хранятся агрегатами. [Архив](https://codeload.github.com/erik-brockbank/deep_conversations_cogsci2025/zip/83436710c509e9d226cbafc9b9a7a50461b18e6c) · [Аудит](brockbank2025_audit.json)

## Команды

Из корня рабочего каталога. Локальный прогон выполнен с Python 3.13.13, NumPy 2.5.1, SciPy 1.18.1 и scikit-learn 1.9.1. Пути временных файлов можно заменить.

```bash
study=outputs/topic-search/fresh-fields-and-personality/article-study
twin=work/twin-bfi-wave1_3.csv
brockbank=work/adapter-evidence/brockbank-pinned.zip
python3 "$study/scorer_sensitivity.py" "$twin" "$brockbank" /tmp/evidence-scorer-sensitivity.json
python3 "$study/sibling_pilot.py" "$twin" /tmp/evidence-sibling.json
python3 "$study/brockbank2025_audit.py" "$brockbank" > /tmp/evidence-brockbank-audit.json
python3 "$study/brockbank2025_pilot.py" "$brockbank" > /tmp/evidence-brockbank-pilot.json
python3 "$study/llm_evidence_pilot.py" "$brockbank" /tmp/evidence-brockbank-gpt.json
```

`scorer-sensitivity.json` содержит сравнение общей и раздельных текстовых моделей с теми же входами, контроль с одинаковым текстом и два фиксированных разбиения пунктов. `sibling_pilot.json` сохраняет результат с отдельными моделями под каждый жанр и исходную проверку разрешённых пунктов. Разведочные доверительные интервалы относятся к новым авторам при фиксированных прогнозистах. Скрипты анализа не оценивают закрытые части.

Для [вложенной проверки](nested-foil.json) нужен локальный MiniLM из ревизии `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`. Программа сохраняет хеши входов, принимает путь к модели и не загружает её по сети. Для таблицы GPT‑4o используются прогнозы из исходного архива. [Версия MiniLM](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41) · [Инструкции для анализа LLM](llm-review.md)

```bash
minilm=/private/tmp/bfi-all-minilm-l6-v2
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  python3 "$study/nested_foil.py" "$twin" "$minilm" /tmp/evidence-nested-foil.json
```

## Что фиксируется перед подтверждающей оценкой

| Блок | Что записать в манифест |
|---|---|
| Данные | Версии, хеши, валидатор схемы, разбиения по людям, дедупликация, число кандидатов и пригодных авторов без сохранения самих текстов |
| Метки | Полный подписанный ключ обеих групп и девяти якорей, порядок стандартизации, бюджеты слов и токенов, правила пустых ответов, хеши реализаций |
| Прогнозист | База и commit или hash gguf, промпт и формат входа, версия токенизатора, калибровка только на train, один прогноз для обеих групп пунктов, тест с одинаковыми текстами |
| Выбор действия | Список стратегий, общий доступ к входам, соперник по dev, способ разрешения ничьей, схема вложенных фолдов и версия кода поправки |
| Оценка | Два заранее определённых контраста, порядок проверок, фиксированные пороги, уровень интервалов, правила вывода при недостаточной точности, указание где заканчивается первичный анализ |
| Запуск Adaption | В каждой паре одна база и одинаковые фактические параметры. Смету, баланс и право на обработку подтверждаем до запуска. Сохраняем идентификаторы заданий и хеш выгруженных весов. |
| Внешняя проверка | Маппинг жанров Brockbank и правило 30 слов, обучение только на локальном train, независимо зафиксированные метрики, подотчётные знаменатели |

Этот манифест фиксируется после разведочного выбора реализации и до доступа к закрытым меткам. Оставшиеся решения о модели, рубрике и допустимости облачного запуска отмечены в [плане](plan.md). Воспроизводимая исследовательская публикация использует код и агрегаты без перепубликации личных ответов.
