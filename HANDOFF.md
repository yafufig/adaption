# Передача исследовательского проекта

## Status on 2026-12-11 — main 9-page paper, ANES, exchange rate N*

**Repositories.** Working history (public since 2026-12-11, shows registration order): github.com/yafufig/adaption, path `outputs/topic-search/fresh-fields-and-personality/article-study` (A). Clean companion: github.com/yafufig/text-vs-cohort-clean (C; local copy `work/text-vs-cohort-public/...`; push with `git push git@github.com:yafufig/text-vs-cohort-clean.git main`). Manuscript sources and builds live in C: `manuscript/main-paper.md` (`build_main.py`), `short-paper.md` (`build_short.py`), full `preprint-v3-*.md` (`build_preprint.py`). Latest PDFs copied to `~/Downloads/text-vs-cohort-2026-12-11/`.

**Results added 2026-12-11.** v3.38 (H35/H36 refuted: nine-model ensemble and high reasoning behind tuned ridge); v3.41 ANES 2024 (H41/H42 confirmed: COH beats every open model and the ensemble; H43 insufficient precision: GPT-6.2 via ChatGPT web level with COH, −0.003 [−0.014, +0.009]); post hoc: stronger rivals (Table 29b), ANES N* and win/lose breakdown, GSS N*; `nstar/` package. Ledger: 55 rows, 37 of 51 tests sealed. Reviews: adversarial A*-style 4/10 → 5/10 (major revision).

**Running (check before anything else).**
- v3.42 GPT-6.2 on ANES people 201–800: ChatGPT web, Business workspace, temporary chats; queue in the page's IndexedDB `anesweb2` (stores kv/claim/res); export with the anchor-download snippet as in the log, then `anes_v342.py manifest` → commit → `run`. Prompts reach the page by file upload of `work/anes/v341/compact2.json` (hand-pasting failed a hash check once). Chrome throttles hidden tabs: keep the window visible.
- v3.43 elicitation variants (Adaption, `anes_v343.py collect`; cache `work/anes/v343`), then `manifest` → commit → `run`.
- v3.44 sealed GSS 2024 spending items with registered N* forecasts (`gss_v344.py`; cache `work/gss/v344`); web arm for GPT-6.2 still to run with `work/gss/v344/webprompts.json` (200 people), then `manifest` → commit → `run`.

**User decisions pending.** arXiv author names/affiliation/account (user submits); ESRA 2027 abstract (deadline 12 Jan 2027, session 83); Adaption hackathon submission by the user (15 Dec 2026, 11:59 PM IST).

## Status on 2026-12-07 — English preprint v1.4

**Current PDF.** `outputs/topic-search/fresh-fields-and-personality/article-study/manuscript/build/preprint-v1.4.pdf` — **70 pages**, 46 cited references and 18 figures. The canonical `preprint-v3-draft.pdf` and `.html` contain the same build. Appendix C adds the four direct English Adaptive Data runs, the English language audit for the training/test prompts, Tables C1–C2 and Figure C1. It is explicitly a separate applied evaluation: no model was trained for the direct-data application, and no main IPIP-5 verdict changed.

**Verification.** The standard `manuscript/build_preprint.py` build completed with no unresolved citation keys and all 18 images found. PDF text extraction found no Cyrillic, blank pages or pending markers. Appendix C was inspected visually on pages 68–70; Tables C1–C2 and Figure C1 with its complete caption fit on page 69. Qwen returned 100/100 valid evaluations per run and GLM 50/50; all four direct runs passed the preregistered rubric. The new scores were independently recomputed from the direct-run caches. The source for Figure C1 is `direct-english-scores.json` and `figures/make_direct_english_figure.py`.

**Rebuild.** Run the same builder, then copy `manuscript/build/preprint-v3-draft.pdf` and `.html` to `preprint-v1.4.pdf` and `.html`. The direct-English application is in `manuscript/preprint-v3-appendix-C-direct-english.md`; its dataset repository and the new bibliography entries are recorded in `manuscript/references-preprint-v3-audit.md`.

## Archive: state on 2026‑12‑06 18:25 — preprint v1.2

**Готово.** PDF: `outputs/topic-search/fresh-fields-and-personality/article-study/manuscript/build/preprint-v3-draft.pdf` — **55 страниц**, 43 цитируемых источника, 3 английских рисунка, 250 слов в аннотации. Собран из секций `manuscript/preprint-v3-*.md`; §5.10/Table 19 содержит внешний 100NP‑тест. Нет пустых страниц, кириллицы, неразрешённых цитирований или открытых [CHECK]/[TODO]/[PENDING]. Метаданные PDF содержат полное название статьи.

**Главные выводы.** На запечатанном IPIP‑5 ни один протестированный LLM‑подход не превзошёл ridge на 2 000 людях. H16‑G на резерве: Gemma-cal₁₀₀ лучше исходной P1/P4‑огибающей, Δ = −0,0186 [−0,0319; −0,0039]. Внешний 100NP (188 обучающих/245 тестовых, v3.22): исходная огибающая подтверждена, Δ₁₀₀ = −0,0338 [−0,0487; −0,0100], **но S‑wide с P2/P3/P4‑CV не устанавливает выигрыш и разворачивает точечный знак**, +0,0147 [−0,0003; +0,0309]. Общее преимущество над настроенными классическими моделями не заявляется. Все 3 071 ответов 100NP валидны, fallback = 0, train/test дубликатов нет. Оба внешних расчёта повторно совпали с JSON точно.

**Рецензии и протоколы.** Финальный вердикт — `manuscript/reviews/2026-12-06-final-rigor-v12.md`; v1.1 — `2026-12-06-final-rigor-v11.md`; premortem 100NP — `2026-12-06-100np-premortem.md`. v3.22 закоммичена до вызовов (`7f66a09`), манифест до анализа (`9aa9632`), результат (`07ceb6c`). Индивидуальные ответы и прогнозы остаются в `work/`. Не запускать `h16g_100np.py run` повторно как новый тест: существующие выходные файлы специально не перезаписываются.

**Проверка и сборка.** `bash tools/setup_session.sh`, обе команды `python3 tools/verify_handoff.py` и `.venv/bin/python tools/verify_handoff.py`, `git diff --check`, синтетические selftests и py_compile проходят. Пересборка:

```bash
A=outputs/topic-search/fresh-fields-and-personality/article-study
.venv/bin/python "$A/manuscript/build_preprint.py"
```

**Локальные чужие изменения.** Три файла `t5x-runs*.json` были изменены до этой сессии; не перезаписывать и не включать в коммиты без отдельного поручения.

## Архив: состояние на 2026‑12‑04

**Статья.** «Текст против когорты»: могут ли LLM-подходы (персональная LoRA, дообученный читатель R3, промпт R5, картинки для VLM) по 20 ответам IPIP‑50 предсказать 10 других пунктов лучше ridge на когорте. Карта файлов — [README каталога статьи](outputs/topic-search/fresh-fields-and-personality/article-study/README.md).

**Где что лежит:**
- предрегистрированный план, гипотезы v2 — `input/ideas/text-vs-cohort-plan.md` (`status: pre-registered`, заморожены 2026‑12‑04);
- итоговая архитектура статьи со сценариями исходов A–F — `manuscript/outline/manuscript.md` (ждёт согласия на тезис и цепочку, STOP 1 скилла drafting-manuscript);
- пред-тесты H1–H9 на открытой IPIP‑4 — `hypothesis-pretests.md`;
- три независимые рецензии — `manuscript/reviews/2026-12-04-{gap,rigor,premortem}.md`.

**IPIP‑5 не открыта.** Её ответы нельзя читать, пока не сохранены все прогнозы (задачи 7, 7b, 8 и 15 плана).

**Вердикт рецензий: в нынешнем виде на самостоятельную статью не тянет.**
1. Направление «LLM не лучше среднего по пункту и ridge» уже показано: Ahn et al. 2026, arXiv 2608.29455v2, где есть и ridge. Сильнейший конкурент, Holtdirk et al. 2606.09351, в рукописи не цитируется.
2. H1+ и H4 подтвердятся за счёт неверных уровней пунктов у R5, а не информации. После подстановки средних когорты R5 ≈ среднему по пункту.
3. Контраст C в нынешнем определении не проходит синтетическую калибровку: при нуле без нюансов ridge даёт C ≈ 0,098, на реальных данных 0,090.
4. Ответы API недетерминированы, поэтому допуск «SD > 0,05» проходит на шуме.
5. Сильная сторона — контроль привязки внутри домена и ключа на том же входе, что у ridge. Вывод «привязка LoRA — подмножество ridge» — настоящая новизна.

**Решения пользователя, которые ещё не приняты:**
1. Пересмотр v3 плана отдельной версией до вскрытия IPIP‑5:
   - нуль с равными нагрузками внутри «домен × ключ»;
   - нормированный C;
   - разложение MSE на уровень, отклонения и привязку;
   - R5 с подставленными средними когорты (R5‑mc);
   - три исхода и Holm;
   - фиксация второй лотереи IPIP‑5;
   - соперник Abdurahman 2023 в H9.
2. Платные прогоны: сильный адаптер 7–8B по рецепту OPPU/Aplaud на IPIP‑4 или Twin с нашими контролями (решающая проверка самостоятельности статьи) и R5 на обучающих людях IPIP‑4.
3. Выносить ли ветку картинок в отдельную работу.

**Найденные дефекты, которые надо учесть:**
- рендер формы (`prototypes/ladder_render.py`, `l4_shape`) рисует «приятный» образ треугольником, поэтому модели считывают его наоборот;
- у R5 рассуждение надо выключать (`--reasoning none`): иначе glm и deepseek не выдают ответа.

## Новый контейнер: подготовка

```bash
bash tools/setup_session.sh            # venv по requirements-session.txt, открытые данные, verify_handoff
bash tools/setup_session.sh --models   # + Qwen3-0.6B, SmolLM2, Qwen2.5-1.5B (~4.6 GB)
bash tools/setup_session.sh --big-models  # + Qwen3-4B, Qwen3-4B-Base, Qwen3-Embedding-0.6B (~16 GB, tools/hf_models.json)
```

**Ограничение облака.** Прокси облачной сессии не отдаёт архив Brockbank с `codeload.github.com` (403), его нет и в контейнере от 2026‑12‑04. Он нужен только для анализов Twin (ключи BFI). Линия IPIP без него работает. Для Twin загрузи `work/adapter-evidence/brockbank-pinned.zip` (SHA‑256 в `tools/inputs.json`) с машины, где GitHub доступен.

**Ключи Adaption.** Ключи `ADAPTION_API_KEY_1..3` кладутся в `.env` в корне (в git не попадает) и загружаются командами:

```bash
set -a && . ./.env && set +a
python3 tools/adaption_env.py --check
.venv/bin/python tools/adaption_env.py --slot N -- <команда>
```

Хост API — `api.prod.adaptionlabs.ai`.

**Производные результаты прежнего контейнера в git не переносятся.** Индивидуальные прогнозы и ответы остаются локальными (AGENTS.md). Что было в `work/` и как это получить заново:

| Что | Где было | Как получить |
|---|---|---|
| Прогнозы R1 | `work/r1-local/*.npy` | `adapter-identity-ridge-reference.md` (CPU) |
| Прогнозы LoRA R2 | `work/r2-local/*.npy` | `adapter-identity-r2-protocol.md` (CPU, нужны `--models`/`--big-models`) |
| R3: адаптер Qwen3‑4B‑Base | `work/r3/` | скачать с Adaption; run `c81dfb43-5860-42cb-abf5-6cec05586530`, finetune job `9b36a039-428f-46fe-b0b4-446260f5a19b`, SHA‑256 чекпойнта `e4aa5ddc…6e17529`; обучающий CSV — `adapter_identity_r3.py` |
| Кривые R6 и эмбеддинги | `work/r6/` | `adapter-identity-r6-protocol.md` (нужен Qwen3‑Embedding) |
| Кэши ответов R5 и VLM пред-тестов | `work/pretest/` | агрегаты в `pretests/*.json`; заново — `pretest_r5.py ask`, `prototypes/pretest_vlm.py render/ask` (платно) |
| Картинки видимости | `work/perception/` | `prototypes/perception_pilot.py` |

## Ранее подтверждённый результат (линия персональных LoRA)


Актуальная линия — эмпирический аудит персональных LoRA. Проверяем, переносится ли связь ответа с конкретным пунктом на скрытые пункты и на повторный опрос. В контрольной ветке переставляем ответы внутри шкалы и направления формулировки, сохраняя их частоты. Модель сравнивается по назначению прогнозов людям, по профилям и по обычной ошибке.

- На двух выборках IPIP‑50 у Qwen3 подтверждён выигрыш по центрированному назначению. Во второй выборке знак сохраняется после нормировки разброса и у Qwen2.5. Ранговые интервалы включают ноль.
- Ретест 100NP показал центрированный выигрыш Qwen3. Все 416 известных участников HEXACO исключены до разбиения. После калибровки общего адаптера по T2 эффект остался положительным, +0,066 с 95% ДИ от +0,023 до +0,113. Результаты HEXACO и Qwen2.5 в ретесте остаются неопределёнными.
- На 100NP MSE равна 0,925 у ridge, 1,259 у персональной LoRA и 1,333 при передаче той же истории в промпте Qwen3. Парное сравнение с ridge выполнено для обоих вариантов. Новый способ обучения ухудшил обычную MSE на валидации. Необходимо сохранить его как отрицательный результат.

Оценено 3 744 анкеты из четырёх открытых корпусов. Для IPIP две выборки используют разные записи, а наличие повторных участников с разными адресами определить нельзя. В главном эксперименте целевые пункты доступны на обучающих людях. Вывод ограничен анкетными ответами и проверенной схемой обучения LoRA ранга 4 внутри последней MLP. Способность предсказывать личность вне анкет и преимущество над ridge не установлены. [Отчёт](outputs/topic-search/fresh-fields-and-personality/article-study/adapter-identity-evidence.md) · [График](outputs/topic-search/fresh-fields-and-personality/article-study/adapter-identity-results.png) · [Аннотация](outputs/topic-search/fresh-fields-and-personality/article-study/adapter-identity-abstract.md)

## Порядок работы

1. Выполни `python3 tools/verify_handoff.py`, затем сверь аннотацию с отчётом и первичными агрегатами. Для продолжения под arXiv подготовь текст статьи и независимую рецензию на её текущую версию. Предыдущий пересмотр протокола не является отзывом на готовую рукопись. Для новой модели или более широкого охвата слоёв выдели собственную проверку и заново зафиксируй решение до просмотра результатов.
2. Карта статьи и экспериментов — [README каталога](outputs/topic-search/fresh-fields-and-personality/article-study/README.md); итоговая архитектура — `manuscript/outline/manuscript.md`; предрегистрированный план — `input/ideas/text-vs-cohort-plan.md`. Материалы прежней статьи о выборе текстового свидетельства удалены (есть в истории git до `4f436ef`).
3. Для работы на платформе открой [сверку Adaption для LoRA](outputs/topic-search/fresh-fields-and-personality/article-study/adaption-lora-fit.md). Перед использованием Adaption проверь текущие ограничения, доступную модель, смету и условия обработки исходных ответов.

## Ключи Adaption на машине агента

Каждый аккаунт занимает свой слот от 1 до 4. На macOS для каждого слота вызови команду в интерактивном терминале и введи ключ в скрытом запросе Keychain. В Linux или контейнере передай `ADAPTION_API_KEY_1` через локальный менеджер секретов. Для остальных слотов используй суффиксы `_2`, `_3`, `_4`. Если уже задан `ADAPTION_API_KEY`, он доступен через первый слот.

```bash
python3 tools/adaption_env.py --store 1
python3 tools/adaption_env.py --check
python3 tools/adaption_env.py --slot 1 -- python3 path/to/adaption_job.py
```

Запускатель передаёт `ADAPTION_API_KEY` только выбранной команде. `--check` показывает наличие локальных записей. Действительность ключа проверяется при обращении к API. В другом рабочем окружении нужно подключить его собственный менеджер секретов или Keychain.

## Скиллы

| Задача | Скилл |
|---|---|
| Искать альтернативные темы, данные и точные совпадения | [search-by-constraints](.agents/skills/search-by-constraints/SKILL.md) |
| Сравнивать постановку и контроли с ближайшими статьями | [field-paper-gap-review](.agents/skills/field-paper-gap-review/SKILL.md) |
| Проверять дизайн, мощность, утечки и ресурсы | [research-premortem](.agents/skills/research-premortem/SKILL.md) |
| Рецензировать собственно эмпирические результаты | [empirical-rigor-review](.agents/skills/empirical-rigor-review/SKILL.md) |

Для EGM установи полный плагин в новом клиенте. В Codex CLI используй `codex plugin marketplace add google/elephant-goldfish-model`, затем `codex plugin add egm@egm`. В новом сеансе выбери `egm-review-loop` и дай рецензентам конкретную версию рукописи, протокол и агрегаты. [Установка и команды EGM](https://github.com/google/elephant-goldfish-model#install)

## Воспроизведение

Быстрая проверка использует сохранённые результаты, проверяет замороженные файлы и не запускает обучение. Используй Python 3.13 для полного прогона и `curl` для скачивания.

```bash
python3 tools/verify_handoff.py
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-replay.txt
python tools/fetch_inputs.py data
python tools/fetch_inputs.py models
python tools/verify_handoff.py --with-inputs
```

Можно восстановить входы из уже скачанного набора командой `python tools/fetch_inputs.py data --from-workspace /path/to/previous/workspace`. Для весов замени `data` на `models`. Скачивание весов занимает несколько гигабайт. Полный эксперимент может быть медленным на CPU. Остальные команды, включая ретест и in-context контроль, приведены в [отчёте](outputs/topic-search/fresh-fields-and-personality/article-study/adapter-identity-evidence.md#воспроизведение).

При сборке пакета загрузки Twin, Brockbank, HEXACO XLSX и IPIP из первоисточников прошли проверку хэша. OSF временно вернул ошибки для таблицы свойств HEXACO и архива 100NP. Эти два файла проверены и восстанавливаются также из предыдущего локального рабочего каталога. Скрипт пробует резервные адреса OSF.

Оригинальные файлы, условия использования и точные SHA‑256 перечислены в [каталоге входов](tools/inputs.json). Сырые ответы и веса остаются в игнорируемой папке `work/`. В репозитории есть код, агрегаты, протоколы и необходимые скиллы. Проект не требует токенов Adaption для воспроизведения локальных экспериментов.

## Сообщение для нового агента

> Продолжи статью «Текст против когорты» в этом репозитории.
> 1. Прочитай `AGENTS.md`, затем раздел «Состояние на 2026‑12‑04» в `HANDOFF.md` и выполни `bash tools/setup_session.sh`.
> 2. Прочитай три рецензии в `manuscript/reviews/` и `hypothesis-pretests.md`.
> 3. Спроси пользователя о трёх нерешённых решениях (v3 плана, платные прогоны сильного адаптера и R5 на обучающих людях, судьба ветки картинок).
>
> Правила работы:
> - IPIP‑5 не открывай до сохранения всех прогнозов.
> - Изменения замороженного плана вноси только отдельной версией.
> - Используй скиллы `.agents/skills` и research-superpowers.
> - Индивидуальные ответы, веса и ключи держи вне git.

## Состояние на 2026‑12‑10 (вечер)

- Статья v2.2+ в публичном репозитории `yafufig/text-vs-cohort-clean` (main). Новое: 5.19 таблица 31b (точность по подгруппам GSS), 5.21 (H31/H32, стереотип при «дорисовке» пола/расы/возраста), приложение B.0c (аудит генераторов картинок), приложение D (реестр всех гипотез). Короткая статья исправлена по состязательной рецензии.
- Идут сборы: v3.37 (`gss_persona2.py`, GSS 2016–18, 9 моделей, `work/gss-persona2`) и v3.38 (`reserve6.py`, последние запечатанные строки IPIP‑5 4000–4316, ансамбль 9 моделей и рассуждение high, `work/reserve6`). После сбора: v3.37 — `gss_persona2.py analyse`; v3.38 — `reserve6.py manifest` → коммит манифеста → `reserve6.py run` (один раз).
- Хакатон: набор `gss-opinion/` запушен в `adaption-psychometric-instruction-data`; текст полей подачи — `work/submission/hackathon/submission-fields.md`. Подаёт пользователь (дедлайн 15 декабря).
- Запечатанных строк IPIP‑5 после v3.38 не останется.
