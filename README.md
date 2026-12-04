# Adaption research handoff

Пакет передачи исследования персональных LoRA для прогнозирования анкетных ответов. Эксперименты сравнивают исходные ответы с перестановками внутри шкал, оценивают перенос на повторный опрос и сопоставляют качество прогнозов с ridge и ответами, переданными в промпте.

- [Начать отсюда · HANDOFF.md](HANDOFF.md)
- [Агенту · AGENTS.md](AGENTS.md)
- [Результаты, данные и команды воспроизведения](outputs/topic-search/fresh-fields-and-personality/article-study/adapter-identity-evidence.md)
- [Черновик аннотации](outputs/topic-search/fresh-fields-and-personality/article-study/adapter-identity-abstract.md) · [График](outputs/topic-search/fresh-fields-and-personality/article-study/adapter-identity-results.png)
- [Четыре исследовательских скилла](.agents/skills)

Быстрая проверка чистого клона использует стандартную библиотеку Python и сохранённые агрегаты.

```bash
python3 tools/verify_handoff.py
```

Для полного воспроизведения скачайте данные и веса из первоисточников по инструкции в [HANDOFF.md](HANDOFF.md). Папка `work/` создаётся локально.
