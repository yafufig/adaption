# Adaption research handoff

Пакет исследования «Текст против когорты»: сколько реальных ответивших людей стоит знание языковой модели при прогнозировании анкетных ответов. Эксперименты сравнивают prompted и дообученные LLM с регрессией на том же входе, раскладывают ошибку на уровень и привязку, проверяют гибрид LLM‑приора с калибровкой на малой когорте.

- [Начать отсюда · HANDOFF.md](HANDOFF.md)
- [Агенту · AGENTS.md](AGENTS.md)
- [Актуальный препринт · PDF](outputs/topic-search/fresh-fields-and-personality/article-study/manuscript/build/preprint-v3-draft.pdf)
- [Карта статьи и экспериментов](outputs/topic-search/fresh-fields-and-personality/article-study/README.md)
- [Ранняя линия персональных LoRA: результаты и команды](outputs/topic-search/fresh-fields-and-personality/article-study/adapter-identity-evidence.md)
- [Четыре исследовательских скилла](.agents/skills)

Быстрая проверка чистого клона использует стандартную библиотеку Python и сохранённые агрегаты.

```bash
python3 tools/verify_handoff.py
```

Для полного воспроизведения скачайте данные и веса из первоисточников по инструкции в [HANDOFF.md](HANDOFF.md). Папка `work/` создаётся локально.
