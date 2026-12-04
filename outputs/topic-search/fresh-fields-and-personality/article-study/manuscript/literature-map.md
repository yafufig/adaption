---
title: "Карта литературы препринта: что цитируем и как задействуем"
type: reference-map
updated: 2026-12-05
bib: "manuscript/references-preprint-v3.bib (24 сверенные записи) + 2 новые ниже; аудит — references-preprint-v3-audit.md"
---

# Карта литературы

Статус: ✔ — сверено (Crossref/OpenAlex/arXiv/издатель); ◐ — частично.

| Работа | Ключ | Роль в статье | Где задействована |
|---|---|---|---|
| Huh, Cheung, Wang, Isola 2024, *Position: The Platonic Representation Hypothesis*, ICML (PMLR 235) ✔ | huh2024platonic | Теоретическая рамка: сходимость представлений к модели реальности | E11a–e (v3.8, v3.9, v3.13), H17 (v3.12), §1, §4.5, §6 |
| Dawid & LeCun 2024, *Introduction to latent variable energy-based models: a path toward autonomous machine intelligence*, J. Stat. Mech. (doi 10.1088/1742-5468/ad292b) ✔ (OpenAlex) | dawid2024lecun | Контрпозиция к PRH: текст не даёт полной модели мира; JEPA | H17 (v3.12), H18 (v3.13), §6 |
| Assran et al. 2023, I‑JEPA, CVPR (doi 10.1109/CVPR52729.2023.01499) ✔ (OpenAlex) | assran2023ijepa | Зрительная модель без языка — третий читатель картинки | E11e / H18 (v3.13) |
| Abdurahman, Vu, Zou, Ungar, Bhatia 2024 (online 2023), JPSP ✔ | abdurahman2024deep | Соперник без когорты (эмбеддинги пунктов); позитивный контроль в их режиме | H9‑b, R7, §4.1 |
| Holtdirk et al. 2026, arXiv 2606.09351 ✔ | holtdirk2026imputation | LLM‑импутация с примерами в контексте — наш R5‑icl | H12, §1, §2 |
| Holtdirk et al. 2025, KONVENS (arXiv 2509.25063) ◐ | holtdirk2025convenience | Смежная работа о LLM‑респондентах | §2 |
| Suh et al. 2026, *Graph-Based Alternatives to LLMs for Human Simulation*, ACL (GEMS) ✔ | suh2026graph | Бенчмарк: дообученные 7–8B против матричной факторизации | H11 (T5), B4, §2 |
| Li et al. 2026, Aplaud, arXiv 2609.04738 ✔ | li2026aplaud | Персональная PEFT лучше общей — проверяем | T1, B5 |
| Tan et al. 2024, OPPU, EMNLP ✔ | tan2024democratizing | Персональная PEFT (исходный метод) | T1, §2 |
| Ahn, Mao, Lee 2026, *Item-Mean Surrogates…*, arXiv 2608.29455 ✔ | ahn2026itemmean | Средние по пункту ≥ LLM‑двойники; мотивация разложения L/D | H15, B1, §1 |
| Toubia et al. 2025, Twin‑2K‑500, Marketing Science ✔ | toubia2025twin | Корпус цифровых двойников (перенос, не успеваем) | §2, §6 ограничения |
| Park et al. 2024, *Generative Agent Simulations of 1,000 People* (v1) ✔ | park2024generative | LLM‑симуляция людей | §1, §2 |
| Mõttus et al. 2017, нюансы личности, JPSP ✔ | mottus2017nuances | Информация на уровне пункта (привязка) | §1, C̄ |
| Goldberg 1992, маркеры Big Five ✔ | goldberg1992markers | Инструмент IPIP‑50 | §3.1 |
| Elleman et al. 2020 ✔ | elleman2020biscuit | Предсказательная ценность пунктов/нюансов | §2 |
| Grimmond, Brown, Hawkins 2025, PNAS ✔ | grimmond2025response | Манера ответа предсказывает скрытый домен | PS, B2 |
| Austin et al. 2006 ✔ | austin2006response | Стиль ответа (экстремальность) | PS, V‑M1 |
| Gerlach et al. 2018, Nat Hum Behav ✔ | gerlach2018robust | Типы личности (кластеры) — мотивация V‑M1 | H13, B10 |
| Freudenstein et al. 2019; Gerlach et al. 2019 (ответ) ✔ | freudenstein2019four; gerlach2019reply | Спор о типах | H13, §4.3 |
| Katahira 2020, Frontiers in Big Data ✔ | katahira2020commentary | Критика типов | H13 |
| Henry et al. 2022, HEXACO‑100 ретест ✔ | henry2022hexaco | Корпус внешнего повтора (не успеваем) | §6 ограничения |
| Henry & Mõttus 2025, 100NP, PsyArXiv ✔; данные OSF 2021 ✔ | henry2025nuances; henry2021nuancesdata | Корпус внешнего повтора (не успеваем) | §6 |
| Mazumder, Hastie, Tibshirani 2010, JMLR ✔ | mazumder2010spectral | Soft‑impute (P6) | R7, §3.3 |
| Holm 1979, Scand J Stat ◐ | holm1979simple | Поправка на множественность | §3.7 |

**Новые записи для .bib** (добавить при сборке): dawid2024lecun, assran2023ijepa.
