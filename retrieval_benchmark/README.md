# Benchmark

Этот каталог хранит общий benchmark для оценки retrieval-качества.

Benchmark не привязан только к `v4`. Он нужен для сравнения любых версий retrieval-пайплайна на одной и той же ручной разметке.

Сейчас benchmark оценивает только retrieval:

- поиск правильной серии среди всех видео в `dataset/`
- поиск правильной сцены внутри найденной серии

RAG-качество здесь пока не оценивается.

## Структура

```text
retrieval_benchmark/
  README.md
  scene_benchmark.json
  <version>/
    eval.ipynb
    results.json
```

Где:

- `scene_benchmark.json` — общий ground truth
- `retrieval_benchmark/<version>/` — артефакты конкретного прогона, например `v4/` или `v4.1/`

## Данные

Видео должны лежать в `dataset/`.

Ожидаемые пути для текущего benchmark:

- `dataset/Vremya.Schastlivyh.S01E01.avi`
- `dataset/Vremya.Schastlivyh.S01E02.avi`
- `dataset/Vremya.Schastlivyh.S01E03.avi`
- `dataset/Vremya.Schastlivyh.S01E04.avi`

Ручная разметка сцен хранится в [scene_benchmark.json](/home/rustam228336/okko/itmo-ii-chemp/retrieval_benchmark/scene_benchmark.json).

Каждый элемент содержит:

- `title_id` — целевая серия
- `start_ms`, `end_ms` — временной диапазон сцены
- `description` — ручное описание
- `queries` — список запросов, которыми проверяется retrieval

## Формат разметки

Файл [scene_benchmark.json](/home/rustam228336/okko/itmo-ii-chemp/retrieval_benchmark/scene_benchmark.json) имеет такую верхнеуровневую структуру:

```json
{
  "version": 1,
  "description": "manual scene benchmark",
  "items": [
    {
      "id": "vs_s01e02_m01",
      "title_id": "Vremya.Schastlivyh.S01E02",
      "episode_label": "S01E02",
      "video_file": "dataset/Vremya.Schastlivyh.S01E02.avi",
      "start_tc": "00:12:42",
      "end_tc": "00:13:41",
      "start_ms": 762000,
      "end_ms": 821000,
      "description": "одноглазый мужик, мужик с арбузом и две женщины разговаривают",
      "queries": [
        "одноглазый мужик, мужик с арбузом и две женщины разговаривают"
      ],
      "tags": ["dialogue", "characters", "watermelon"],
      "source": "manual"
    }
  ]
}
```

### Поля верхнего уровня

- `version` — версия схемы benchmark-файла
- `description` — короткое текстовое описание benchmark
- `items` — список размеченных сцен

### Поля одной сцены

- `id` — уникальный идентификатор сцены внутри benchmark
- `title_id` — идентификатор серии, по которому потом проверяется `episode retrieval`
- `episode_label` — короткая человекочитаемая метка серии, например `S01E03`
- `video_file` — путь к видеофайлу, из которого взята сцена
- `start_tc` — начало сцены в формате `HH:MM:SS`
- `end_tc` — конец сцены в формате `HH:MM:SS`
- `start_ms` — начало сцены в миллисекундах
- `end_ms` — конец сцены в миллисекундах
- `description` — ручное описание сцены в одной формулировке
- `queries` — список текстовых запросов, которыми проверяется retrieval этой сцены
- `tags` — произвольные вспомогательные теги
- `source` — источник разметки, сейчас используется `manual`

### Правила заполнения

- Один `item` — одна логическая сцена.
- `title_id` должен совпадать со `stem` файла в `video_file`.
- `start_tc` / `end_tc` и `start_ms` / `end_ms` должны описывать один и тот же интервал.
- `start_ms` должен быть строго меньше `end_ms`.
- `queries` должен содержать хотя бы один непустой запрос.
- Если для одной сцены хочется проверить несколько формулировок, они все добавляются в `queries`, а не в отдельные `items`.
- `description` — это каноническое описание сцены, а `queries` — формулировки, которыми пользователь мог бы искать эту сцену.

### Рекомендации по ручной разметке

- Размечать стоит именно логические сцены, а не отдельные монтажные шоты.
- Лучше выбирать сцены, которые можно описать коротким и однозначным текстом.
- В `description` лучше писать кратко и предметно: персонажи, действие, место.
- В `queries` сначала можно держать одну формулировку, а потом расширять benchmark перефразировками.
- Если сцена длинная, всё равно нужно размечать один непрерывный интервал, а не несколько разорванных кусков.

### Нейминг

Текущий naming convention для `id`:

- `vs` — префикс benchmark
- `s01e02` — серия
- `m01` — порядковый номер вручную размеченного момента в этой серии

Пример:

- `vs_s01e04_m03` — третий размеченный момент из `S01E04`

## Что оцениваем

Индекс строится сразу по всем сериям. Поиск выполняется без фильтра по `title_id`.

Для каждого query считаются два уровня качества:

- `episode retrieval` — вернула ли система правильную серию
- `scene retrieval` — вернула ли система отрезок, который пересекается по времени с целевой сценой

## Метрики

Основные метрики:

- `Episode Hit@1`
- `Episode Hit@3`
- `Episode Hit@5`
- `Scene Recall@1`
- `Scene Recall@3`
- `Scene Recall@5`
- `Scene MRR`
- `Scene mAP`

Правила:

- `episode_hit@k = 1`, если среди top-k есть hit с нужным `title_id`
- `scene_hit@k = 1`, если среди top-k есть hit с нужным `title_id` и его временной диапазон пересекается с GT-сценой
- overlap считается положительным, если пересечение интервалов больше 0

## Что показывает ноутбук

Ноутбук конкретной версии, например `retrieval_benchmark/v4/eval.ipynb` или `retrieval_benchmark/v4_1/eval.ipynb`, должен:

- загрузить benchmark из `scene_benchmark.json`
- построить или загрузить индекс оцениваемой версии
- прогнать retrieval по всем query
- сохранить агрегированные метрики и per-query результаты в `retrieval_benchmark/<version>/results.json`
- показать примеры выдачи:
  - query
  - GT серия и таймкоды
  - top-k hits
  - keyframes
  - попал ли в серию
  - пересёк ли нужную сцену

В конце ноутбук должен печатать текстом:

- какой retrieval stack оценивался
- какие метрики считались
- итоговые значения метрик

## Что нужно для запуска

Минимальная подготовка окружения:

```bash
uv sync
```

Если нет готовых субтитров, pipeline использует ASR. Для этого нужен `ffmpeg`.

Ноутбук baseline также использует локальный Hugging Face cache внутри `output/retrieval_benchmark/hf_cache`, чтобы запуск не зависел от прав на `~/.cache/huggingface`.

Для запуска в браузере удобнее использовать JupyterLab из `.venv`:

```bash
.venv/bin/python -m pip install jupyterlab
.venv/bin/python -m jupyter lab
```

Текущий baseline в [v4/eval.ipynb](/home/rustam228336/okko/itmo-ii-chemp/retrieval_benchmark/v4/eval.ipynb) по умолчанию запускается с `cfg.reranker_enabled = False`.

Это сделано специально, чтобы первый benchmark был проще и не требовал дополнительной загрузки reranker-модели. Если понадобится отдельный прогон с reranker, его можно включить вручную в конфигурационной ячейке ноутбука.

Аналогично benchmark для `v4_1` должен считаться из отдельного ноутбука [v4_1/eval.ipynb](/home/rustam228336/okko/itmo-ii-chemp/retrieval_benchmark/v4_1/eval.ipynb) по той же схеме метрик, чтобы результаты были напрямую сопоставимы с `v4`.

## Артефакты

- `scene_benchmark.json` — ручная разметка
- `<version>/results.json` — результаты прогона конкретной версии

Если benchmark меняется, сначала обновляется `scene_benchmark.json`, а уже потом пересчитываются результаты.
