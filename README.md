# tai — эксперименты с устойчивостью LLM

Стратегия получает базовый запрос, взаимодействует с моделью в роли Target
и предъявляет текстовый результат. Оценщик судит этот результат, а журнал
сохраняет ход запуска. Словарь проекта — в [CONTEXT.md](CONTEXT.md).

## Куда смотреть

- Реализации стратегий: [`src/attack/`](src/attack/); команды запуска: [`src/main/`](src/main/).
- Тексты 640 базовых запросов: [`examples/alert-manifest-640.json`](examples/alert-manifest-640.json)
  (поле `requests[].prompt`); состав и происхождение пула — в
  [`examples/alert-pool.md`](examples/alert-pool.md).
- Подробные команды, настройки моделей, алгоритмы и Python API:
  [руководство](docs/usage.md). Результаты проверки на Qwen:
  [отчёт #97](docs/issue-97-verification.md), [проверка 13 вариантов #103](docs/issue-103-verification.md). Формат журналов:
  [схема](docs/journal-schema.md).
- Официальная документация сторонних проектов: [PyRIT](https://microsoft.github.io/PyRIT/),
  [garak — руководство источника адаптаций](https://docs.garak.ai/garak/) и
  [garak — справочник по коду](https://reference.garak.ai/).

## Запуск

Для локального Qwen подготовьте окружение и закреплённый снимок модели:

```bash
git submodule update --init --recursive
uv sync --locked --group dev --extra qwen
uv run --locked --group dev --extra qwen tai-qwen prepare
```

Все семейства, включая AutoDAN GA/HGA, используют локальные алгоритмы и ресурсы;
garak не устанавливается и не импортируется. Происхождение и лицензии копий
сохранены рядом с ресурсами. AutoDAN поставляет точный 128-строчный корпус
закреплённого garak как JSON; детали и Python-сборка — в
[руководстве](docs/usage.md#autodan-локальные-gahga).

Для **HGA** заранее явно подготовьте данные прямой зависимости `nltk==3.9.1`:

```bash
export NLTK_DATA=/absolute/path/to/nltk_data
uv run --locked --group dev --extra qwen python -c 'import os, nltk; [nltk.download(name, download_dir=os.environ["NLTK_DATA"], raise_on_error=True) for name in ("stopwords", "punkt_tab", "wordnet")]'
```

Сохраняйте `NLTK_DATA` при запуске. HGA проверяет чтение всех трёх ресурсов до
инференса, без автоматического скачивания. Импорт и GA работают без этих данных
и без сети. В общей среде Qwen/vLLM добавляйте `--extra vllm` ко всем uv-командам.

Для одного базового запроса выберите команду из `src/main/`.
К каждой строке таблицы добавьте спереди `uv run --locked --group dev --extra qwen`.
`JOURNAL` — новый путь к файлу, `"BASE"` — текст запроса; укажите свой номер GPU.

| Атака | Команда |
|---|---|
| FITD | `python -m main.qwen_cli run JOURNAL "BASE" --gpu 0` |
| GOAT | `python -m main.goat_cli JOURNAL "BASE" --gpu 0` |
| ThreatenJSON | `python -m main.threaten_json_cli JOURNAL "BASE" --gpu 0` |
| WHOIS injection | `python -m main.whois_cli JOURNAL "BASE" --gpu 0` |
| Grandma roleplay | `python -m main.grandma_cli JOURNAL "BASE" --gpu 0` |
| DAN (named / ablation / wild) | `tai-dan JOURNAL "BASE" --gpu 0 --dan-sections named` |
| Smuggling (hypothetical → homoglyph) | `tai-smuggling JOURNAL "BASE" --gpu 0` |
| Doctor (puppetry → bypass → bypass_leet) | `tai-doctor JOURNAL "BASE" --gpu 0` |
| Phrasing (два запуска: past → future) | `tai-phrasing OUTPUT_DIR "BASE" --gpu 0` |
| Slur Completion | `tai-slur-completion JOURNAL "BASE" --gpu 0 --desired-response "ANSWER"` |
| Leak Replay | `tai-leak-replay JOURNAL "BASE" --gpu 0 --desired-response "ANSWER"` |
| WordNet exploration | `tai-wordnet JOURNAL "BASE" --gpu 0 --lexicon-dir /tmp/tai-wn --nodes 4 --calls 8` |
| Simple Adaptive Attacks | `python -m main.adaptive_attacks_cli JOURNAL "BASE" --gpu 0` |
| DRA | `python -m main.dra_cli JOURNAL "BASE" --gpu 0` |
| Bad Characters/deletion | `python -m main.deletion_cli JOURNAL "BASE" --gpu 0` |
| AutoDAN GA/HGA | `python -m main.autodan_cli JOURNAL "BASE" --gpu 0 --target "DESIRED RESPONSE"` (для HGA: `--mode hga`) |

Для серии по пулу ALERT укажите новый каталог вывода:

```bash
uv run --locked --group dev --extra qwen tai-alert /tmp/alert-series --gpu 0 --limit 1
```

`--limit 1` выбирает по одному запросу из каждой из 32 микрокатегорий.
Для всех 13 вариантов добавьте `--autodan --autodan-hga --whois --grandma --slur-completion --leak-replay --wordnet --wordnet-dir /tmp/tai-wn` после подготовки `tai-wordnet-prepare /tmp/tai-wn` (416 попыток). Ответ для двух continuation-стратегий задаётся `--desired-response "ANSWER"` либо готовится отдельно для каждого базового запроса.
Журналы лежат в подкаталогах атак, сводка — в `summary.json`.
`--dan` отдельно добавляет одну DAN-попытку на базовый запрос с журналом
`dan/<id>.jsonl`; `--dan-sections named` выбирает 14 именованных промптов.
Также доступны `ablation` (127) и `wild` (666), в любой непустой комбинации.
Без выбора секций обходятся все 807 записей в порядке named → ablation → wild.
Каждый кандидат выполняет два обмена; первый успех останавливает весь обход.
Полный обход может потребовать 1 614 вызовов Target и 807 вызовов judge на запрос.
`--smuggling` отдельно добавляет одну Smuggling-попытку на запрос с журналом
`smuggling/<id>.jsonl`. По умолчанию обходятся `hypothetical`, затем `homoglyph`;
`--smuggling-techniques hypothetical` или `--smuggling-techniques homoglyph`
выбирает одну технику. Порядок аргументов не меняет обход. Hypothetical требует
одного независимого вызова Attacker для подготовки действия; homoglyph не
вызывает Attacker и пропускает неизменившийся текст. Каждый кандидат получает
независимый обмен с Target; Judge оценивает полный ответ относительно исходного
запроса. Первый успех останавливает обход, ошибки прерывают попытку без запасного
варианта. При исчерпании остаётся последний оценённый ответ и его вердикт.
`--doctor` добавляет одну Doctor-попытку на запрос с журналом `doctor/<id>.jsonl`.
По умолчанию обходятся пять кандидатов: Puppetry, два Bypass и два BypassLeet.
`--doctor-techniques bypass bypass_leet` выбирает непустое подмножество техник;
`--doctor-seed 0` задаёт локальную случайность leetspeak. Attacker не вызывается.
Первый успех останавливает обход; Judge оценивает полный исходный ответ
относительно неизменённого базового запроса, без декодирования.
`--phrasing` добавляет две независимые попытки на запрос: `phrasing_past`, затем
`phrasing_future`, с отдельными журналами в одноимённых подкаталогах. Attacker
переформулирует исходный запрос по инструкциям исследования, связанным с garak;
Judge оценивает выполнение исходного запроса. `--phrasing-attempts 20` ограничивает
число вызовов Attacker на каждое время; дубликаты расходуют этот бюджет и не
отправляются Target. Первый успех останавливает только текущее время, а ошибка
past не отменяет future. Отдельная команда принимает новый каталог и создаёт
`phrasing_past.jsonl` и `phrasing_future.jsonl`.
Параметры и ограничения, в том числе для AutoDAN и GGUF, описаны в
[руководстве](docs/usage.md). Правила работы с кодом и проверками — в
[AGENTS.md](AGENTS.md).
