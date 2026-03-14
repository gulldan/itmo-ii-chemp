# Video Retrieval для Okko

Проект решает хакатонную задачу поиска по коротким видео: по текстовому запросу вернуть `top-5` самых релевантных видеофрагментов с таймкодами.

[Master Hackathon ML 2026 — кейс OKKO](https://event.cu.ru/master-hackathon-ml2026)

## Что сейчас важно

Для хакатона основной production-like путь теперь находится в `v5`.

Его целевые ограничения:

- локальный инференс
- latency на запрос меньше 1 секунды в тёплом процессе
- тяжёлая предобработка допустима заранее
- качество ASR можно улучшать офлайн: локально предусмотрены `GigaAM v3` (`ru`) и `Parakeet TDT 0.6B v2` (`en`), а лучший текущий результат получен на внешнем bundle `dataset/audio_text_segments.parquet` после `Parakeet TDT 0.6B v3`
- текущий основной retrieval-контур в `v5` использует `dense_flat + fixed_windows(60s, stride 20s) + fragment_only`
- lexical BM25, lightweight secondary rerank, Qwen cross-encoder rerank, `vLLM`-backend для embedding-моделей и `--local-refinement` оставлены как опциональные абляции, но не входят в текущий main-line default
- diversity на query-time path удерживается через cluster-level plateau scoring, staged same-video selection и `max_hits_per_video=2`
- `qdrant_hybrid` оставлен как опциональный backend для экспериментов, но не является текущим рекомендованным путём
- `v5` автономен внутри своей папки и не зависит от кода `v1-v4`
- best-known submission profile на `2026-03-14`: `prepared ASR parquet + Qwen3-Embedding-4B via vLLM + fixed_windows(60/20) + dense_flat`
- ниже в README сохранён журнал недавних прогонов с локальными метриками и leaderboard-результатами, включая неудачные ветки

`v1-v4` остаются как история развития и demo-ветка. Для командной разработки под submission ориентироваться нужно на `v5`.

## Быстрый старт

```bash
uv sync

# Построить индекс
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 uv run python -m v5.cli index \
  --corpus-root dataset/video-rag \
  --transcript-strategy manifest \
  --fragment-generation-strategy fixed_windows \
  --retrieval-backend dense_flat \
  --text-device cuda \
  --index output/index_v5_dense60.pkl

# Проверить поиск
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 uv run python -m v5.cli search \
  --index output/index_v5_dense60.pkl \
  --transcript-strategy manifest \
  --fragment-generation-strategy fixed_windows \
  --retrieval-backend dense_flat \
  --text-device cuda \
  --query "парень раскинул руки на корабле"

# Построить submission.csv
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 uv run python -m v5.cli submit \
  --index output/index_v5_dense60.pkl \
  --transcript-strategy manifest \
  --fragment-generation-strategy fixed_windows \
  --retrieval-backend dense_flat \
  --text-device cuda \
  --queries dataset/video-rag/test/test.csv \
  --output output/submission_v5_dense60.csv

# Локальная валидация по train/train_qa.csv
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 uv run python -m v5.cli eval \
  --index output/index_v5_dense60.pkl \
  --transcript-strategy manifest \
  --fragment-generation-strategy fixed_windows \
  --retrieval-backend dense_flat \
  --text-device cuda \
  --ground-truth dataset/video-rag/train/train_qa.csv
```

Для `dataset/video-rag` `v5` автоматически использует `transcripts.pkl`, а в `submission.csv` пишет `query_id`, `video_file` без пути/расширения и таймкоды в секундах.

`--text-device cuda` теперь работает как fail-fast режим: если `torch` не видит GPU, команда должна упасть с явной ошибкой, а не тихо уйти на CPU.

### Parakeet v3 transcripts и Qwen embeddings

Если у вас уже есть внешний bundle с ASR-сегментами, например `dataset/audio_text_segments.parquet`, его можно подключить напрямую без переписывания пайплайна:

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 uv run python -m v5.cli index \
  --corpus-root dataset/video-rag \
  --prepared-transcripts dataset/audio_text_segments.parquet \
  --transcript-strategy manifest \
  --fragment-generation-strategy fixed_windows \
  --retrieval-backend dense_flat \
  --text-device cuda \
  --index output/index_v5_parakeet_segments.pkl
```

Поддерживаемый `parquet`-формат для такого bundle:

- `video_file`
- `start`
- `end`
- `text`

Для `dataset/audio_text_segments.parquet` этот формат уже совместим с `v5`: loader сопоставляет `video_file` со строками из `dataset/video-rag/video_files.csv` по стабильному media hash и собирает `SubtitleEntry` напрямую из сегментов.

Если хотите повторить сильный прогон с `Qwen/Qwen3-Embedding-0.6B`, путь уже проведён через CLI. Для этой модели нужен `trust_remote_code`, а query prompt автоматически переключается на `prompt_name="query"`. Практически удобнее сначала скачать чекпоинт локально, а потом использовать его как `--text-model-name`:

```bash
uv run python - <<'PY'
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="Qwen/Qwen3-Embedding-0.6B",
    local_dir="output/models/Qwen3-Embedding-0.6B",
    local_dir_use_symlinks=False,
)
PY

uv run python -m v5.cli index \
  --corpus-root dataset/video-rag \
  --prepared-transcripts dataset/audio_text_segments.parquet \
  --transcript-strategy manifest \
  --fragment-generation-strategy fixed_windows \
  --retrieval-backend dense_flat \
  --text-model-name output/models/Qwen3-Embedding-0.6B \
  --trust-remote-code \
  --text-batch-size 8 \
  --text-max-seq-length 512 \
  --text-device cuda \
  --index output/index_v5_qwen_parakeet.pkl
```

Именно этот профиль уже реально прогнан локально. На `dataset/audio_text_segments.parquet` + `output/models/Qwen3-Embedding-0.6B` он дал:

- локально на train: `FinalScore = 0.3121035940803383`
- на leaderboard: `0.36124`

Для построения боевого сабмита:

```bash
uv run python -m v5.cli submit \
  --index output/index_v5_qwen_parakeet.pkl \
  --queries dataset/video-rag/test/test.csv \
  --output output/submission_v5_qwen_parakeet.csv
```

Если хотите прогнать более тяжёлую `Qwen/Qwen3-Embedding-4B`, в `v5` теперь есть отдельный `vLLM` backend для pooling-эмбеддингов. Рабочий локальный прогон собран так:

```bash
uv run python -m v5.cli index \
  --corpus-root dataset/video-rag \
  --prepared-transcripts dataset/audio_text_segments.parquet \
  --transcript-strategy manifest \
  --fragment-generation-strategy fixed_windows \
  --retrieval-backend dense_flat \
  --dense-search-strategy fragment_only \
  --text-model-name output/models/Qwen3-Embedding-4B \
  --text-encoder-backend vllm \
  --trust-remote-code \
  --text-batch-size 1 \
  --text-max-seq-length 512 \
  --text-device cuda \
  --vllm-gpu-memory-utilization 0.70 \
  --index output/index_v5_qwen4b_parakeet_vllm.pkl
```

Для этого `4B + vLLM` профиля уже есть полный локальный `eval`:

- локально на train: `FinalScore = 0.3820472163495419`
- на leaderboard: `0.39552`
- warm query-time на полном `eval`: `66.11s` на `1892` запросах
- готовый submission-файл: `output/submission_v5_qwen4b_parakeet_vllm.csv`

Это теперь и сильнейший локальный embedding-only прогон, и текущий production-best по leaderboard.

Если хотите попробовать тяжёлый pairwise rerank поверх этого индекса, в `v5` добавлен opt-in stage под `Qwen3-Reranker-0.6B`:

```bash
uv run python -m v5.cli search \
  --index output/index_v5_qwen_parakeet.pkl \
  --query "парень раскинул руки на корабле" \
  --cross-encoder-rerank \
  --cross-encoder-rerank-model-name output/models/Qwen3-Reranker-0.6B \
  --cross-encoder-rerank-limit 8 \
  --cross-encoder-rerank-weight 0.35
```

На быстром GPU A/B probe по `200` train-запросам этот reranker пока не улучшил current best profile:

- baseline `Qwen embedding + Parakeet parquet`: `FinalScore = 0.3975`
- `Qwen3-Reranker-0.6B`, `limit=8`, `weight=0.35`: `FinalScore = 0.3933`

Поэтому reranker сейчас остаётся исследовательской веткой, а не новым default.

## Что Уже Сделано

В текущем `v5` зафиксированы следующие изменения относительно раннего baseline-контура:

- добавлена нативная поддержка `dataset/video-rag`: `transcripts.pkl`, `train/train_qa.csv`, `test/test.csv`, `query_id/question_id`
- `submission.csv` и локальная оценка приведены к kaggle-совместимому контракту
- retrieval-path переведён с тяжёлого `qdrant_hybrid` на `dense_flat` exact search по dense-эмбеддингам
- `fragment_builder` переведён с раздувающих `legacy_spans` на `fixed_windows`
- текущая рабочая конфигурация использует окна `60s` со stride `20s`
- default-profile в CLI и `Config` теперь выровнен под dense60 main line: `fragment_only`, fragment lexical hybrid выключен, scene lexical hybrid выключен, secondary rerank выключен
- жёсткий same-video dedupe заменён на cluster-level plateau scoring и staged per-video cap в default query-time path
- в CLI добавлен явный `--text-device auto|cuda|cpu`

Почему это было сделано:

- старый контур раздувал индекс до `164334` фрагментов и давал медленный retrieval
- новый fixed-window контур сократил индекс до `15213` фрагментов
- exact dense search по этой матрице оказался достаточно быстрым и проще в сопровождении

## Текущий Результат

По состоянию на `2026-03-14` зафиксированы такие сабмиты и результаты:

| Сабмит | Конфиг | Локальная метрика | Leaderboard |
| --- | --- | --- | --- |
| `output/submission_v5_kaggle.csv` | ранний baseline | `n/a` | `0.15250` |
| `output/submission_v5_dense60.csv` | `dense_flat + fixed_windows(60s, stride 20s)` | `FinalScore = 0.19935` по историческому локальному протоколу; `0.15354` при поздней apples-to-apples переоценке | `0.26580` |
| `output/submission_v5_p012_gpu.csv` | `multi_scale_windows + scene_then_fragment` (`P0/P1/P2`) | `FinalScore = 0.15134` | `0.20525` |
| `output/submission_v5_b1_dense_only_nms_caps.csv` | `multi_scale_windows + scene_then_fragment + strong NMS/per-video cap`, lexical hybrid выключен | `FinalScore = 0.19142` | `0.25595` |
| `output/submission_v5_qwen_parakeet.csv` | `dense_flat + fixed_windows(60s, stride 20s) + prepared ASR parquet (Parakeet v3) + Qwen3-Embedding-0.6B` | `FinalScore = 0.31210` | `0.36124` |
| `output/submission_v5_qwen4b_parakeet_vllm.csv` | `dense_flat + fixed_windows(60s, stride 20s) + prepared ASR parquet (Parakeet v3) + Qwen3-Embedding-4B via vLLM` | `FinalScore = 0.38205` | `0.39552` |

### Журнал Недавних Прогонов

Ниже сохранены недавние A/B и submission-пробы, чтобы не терять историю решений и не повторять уже проверенные тупики.

| Артефакт | Что именно прогоняли | Локальная метрика | Leaderboard | Вывод |
| --- | --- | --- | --- | --- |
| `output/submission_v5_best_local_current.csv` | `output/index_v5_p012_gpu.pkl` в B1-подобном режиме: `multi_scale_windows + scene_then_fragment + dense_flat + no fragment lexical + no scene lexical + no secondary rerank` | `FinalScore = 0.18437` | `0.24302` | локально лучший `p012`-прогон, но снова хуже старого `dense60` на LB |
| `output/submission_v5_dense60_clustered_current.csv` | `dense60++`: `fixed_windows(60/20) + dense_flat + fragment_only + clustered diversity`, без lexical, без rerank, без local refinement | `FinalScore = 0.16711` | `0.22577` | cluster-level postprocess поднял локалку, но просел на hidden test |
| `output/submission_v5_qwen_parakeet.csv` | `dataset/audio_text_segments.parquet` (`Parakeet TDT 0.6B v3` segments) + `Qwen3-Embedding-0.6B` + `fixed_windows(60/20)` | `FinalScore = 0.31210` | `0.36124` | предыдущий production-best; остаётся сильным fallback |
| `output/submission_v5_qwen4b_parakeet_vllm.csv` | тот же `dataset/audio_text_segments.parquet`, но `Qwen3-Embedding-4B` через `vLLM 0.17.1`, `text_max_seq_length=512`, `text_batch_size=1`, `gpu_memory_utilization=0.70` | `FinalScore = 0.38205` | `0.39552` | текущий production-best |
| `output/submission_v5_qwen_full_async_split4.csv` | `dataset/audio_text_full_async_split4.parquet` как full-video ASR bundle, развёрнутый в pseudo-segments; `Qwen3-Embedding-0.6B`, `text_max_seq_length=256`, `text_batch_size=8` | `FinalScore = 0.32162` | `0.35016` | локально выше `qwen_parakeet`, но LB хуже |
| `output/submission_v5_qwen_full_async_split4_seq1024_b1.csv` | тот же `audio_text_full_async_split4.parquet`, но `text_max_seq_length=1024`, `text_batch_size=1` | `FinalScore = 0.31563` | `0.34934` | увеличение контекста не спасло full-video transcript branch |

Что важно из этого журнала:

- лучший зафиксированный leaderboard score теперь у `output/submission_v5_qwen4b_parakeet_vllm.csv`: `0.39552`
- переход `Qwen3-Embedding-0.6B -> Qwen3-Embedding-4B via vLLM` на том же `Parakeet`-bundle дал `+0.03428` leaderboard-пункта
- `output/submission_v5_qwen4b_parakeet_vllm.csv` одновременно лучший локальный прогон (`0.38205`) и новый production-best
- `dataset/audio_text_full_async_split4.parquet` не стал новой main line заменой, хотя локальная метрика выросла: `0.31210 -> 0.32162`
- ухудшение `0.35016 -> 0.34934` при переходе `seq=256 -> seq=1024` показывает, что проблема не в ужатом контексте Qwen, а скорее в full-video формате ASR и вынужденной pseudo-segmentation
- `dense60_clustered_current` и `best_local_current` отдельно подтверждают, что межсемейная локальная валидация может переоценивать ветки, которые leaderboard потом наказывает

### Full Async Split4: Что Именно Проверили

Для `dataset/audio_text_full_async_split4.parquet` важно понимать форму данных:

- это не обычные ASR-сегменты, а по одной длинной transcript-записи на видео
- bundle покрывает `436/437` видео из `dataset/video-rag/video_files.csv`
- отсутствует только `videos/video_7d49c038.mp4`
- для использования в `v5` transcript приходится резать в pseudo-segments по тексту и пропорциональным таймкодам

Именно поэтому этот bundle надо трактовать как отдельную retrieval-family, а не как прямую замену `dataset/audio_text_segments.parquet`.

Локальная абляция на `output/index_v5_p012_gpu.pkl` показала:

- `B0_dense_only_baseline`: `FinalScore = 0.18191`
- `B1_dense_only_nms_caps`: `FinalScore = 0.19142`
- прирост от ужесточения diversity: `+0.00951` локально

Что из этого следует:

- лучший реальный leaderboard score теперь у `output/submission_v5_qwen4b_parakeet_vllm.csv`: `0.39552`
- новый `Qwen3-Embedding-4B + vLLM + Parakeet` профиль обгоняет старый `dense60` на `+0.12972` leaderboard-пункта
- по сравнению с `Qwen3-Embedding-0.6B + Parakeet` прирост составил `+0.03428` leaderboard-пункта
- на этом переходе локальная метрика тоже двинулась в правильную сторону: `0.15354` apples-to-apples dense60 -> `0.31210`
- ветка `P0/P1/P2` сама по себе оказалась слабой на LB: `0.20525`
- жёсткий `NMS/per-video cap` сильно спас multiscale-ветку: `0.20525 -> 0.25595`, то есть `+0.05070` на LB
- даже после этого multiscale-ветка всё ещё отстаёт от `dense60` на `0.00985`
- локальная валидация остаётся полезной как directional metric, но сравнивать нужно одинаковые протоколы: исторический `dense60` local `0.19935` и поздние apples-to-apples оценки не совпадают один-в-один
- текущий кодовый default теперь соответствует dense60 retrieval без global lexical hybrid, но с clustered diversity postprocess; исторические LB-строки выше не нужно автоматически трактовать как результат именно этого нового default-профиля
- свежая apples-to-apples локальная проверка на `output/index_v5_dense60.pkl` дала `FinalScore = 0.16711`, что выше предыдущего dense-only режима `0.16032`
- transcript-boundary local refinement реализован как opt-in query-time шаг, но на быстрой локальной A/B подвыборке пока не показал выигрыша по `FinalScore`, поэтому default не менялся
- для следующего шага добавлен модуль late fusion [v5/fusion.py](/mnt/data/itmo-ii-chemp/v5/fusion.py) с консервативной схемой `primary + residual secondary`, без смешивания raw scores разных веток

## Архитектура V5

`v5` разбит на отдельные модули так, чтобы их можно было независимо улучшать, тестировать и распределять между людьми.

### Верхнеуровневая схема

```mermaid
flowchart LR
    A["Manifest / Corpus Root"] --> B["v5.contracts\nload_corpus / load_queries / load_ground_truth"]
    B --> C["v5.asr + v5.transcript_source\nASR plan + TranscriptProvider"]
    C --> D["v5.fragment_builder\nFragmentBuilder"]
    D --> E["Dense Features\nQwen / E5 embeddings"]
    E --> F["v5.index_store\nDense flat matrix\noptional Qdrant backend"]
    F --> G["v5.search_runtime\ndense retrieval + lightweight rerank"]
    G --> H["top-5 fragments"]
    H --> I["v5.submission\nsubmission.csv"]
    H --> J["v5.metrics\nSR@K / VR@K / FinalScore"]
```

### Два контура системы

**1. Offline preprocessing**

Что происходит один раз или редко:

- читаем manifest или сканируем директорию
- получаем транскрипты
- при необходимости строим их через `GigaAM v3` (`ru`) или `Parakeet TDT 0.6B v2` (`en`) и кладём в кэш
- либо подключаем внешний улучшенный bundle, например `dataset/audio_text_segments.parquet` после `Parakeet TDT 0.6B v3`
- режем транскрипты на `fixed_windows` fragments
- кодируем фрагменты dense-векторами
- обучаем sparse индексы
- сохраняем dense-матрицу и sparse-артефакты
- сохраняем pickle с артефактами

**2. Online inference**

Что происходит на каждый запрос:

- нормализуем текст запроса
- строим 1-2 query variants
- кодируем запрос в dense embedding
- в текущем main-line default достаём кандидатов через fragment-only dense retrieval
- lexical BM25 и secondary rerank остаются opt-in абляциями, но не входят в лучший зафиксированный submission-профиль
- удаляем same-video near-duplicates и удерживаем per-video cap
- возвращаем `top-5` фрагментов

Это разделение принципиально: всё тяжёлое выносится в preprocessing, чтобы query-time оставался быстрым.

## Pipeline по шагам

### 1. Входные данные

Модуль: `v5.contracts`

На входе:

- `manifest` в `CSV / JSON / JSONL`
- или директория с видео
- queries
- ground truth

На выходе:

- `VideoAsset`
- `QueryEntry`
- `QueryJudgement`
- `SubtitleEntry`

Дополнительно в `VideoAsset` теперь есть интерфейсные поля для preprocessing:

- `language_hint` — ожидаемый язык аудио (`ru / en / unknown`)
- `asr_backend_hint` — явный override бэкенда (`gigaam_v3 / parakeet_tdt_0_6b_v2`)

### 2. Источник транскриптов

Модуль: `v5.transcript_source`

Задача:

- выбрать, откуда брать текст для индексации
- использовать стратегию `prefer_asr / manifest / asr_only`
- через `v5.asr` собрать `AsrPlan` для конкретного видео
- кешировать транскрипты по namespace бэкенда в `output/v5_transcripts/<backend>_<language>/`

Почему это отдельный слой:

- это независимая зона качества
- сюда можно отдельно подключать улучшения ASR
- это не должно ломать retrieval и ranking код

Модуль: `v5.asr`

Задача:

- держать только лёгкие контракты ASR
- выбирать backend по `language_hint` или явному `asr_backend_hint`
- описывать `GigaAM v3` и `Parakeet TDT 0.6B v2` единообразно

Важно:

- автоматический language detection пока не включён
- текущий интерфейс рассчитан на явные подсказки из manifest/config
- тяжёлый sherpa-onnx runtime лежит отдельно в `v5.asr_runtime`

### 3. Построение фрагментов

Модуль: `v5.fragment_builder`

Задача:

- нормализовать transcript entries
- построить coarse scene-level record на всё видео
- построить fragment candidates для retrieval

Как режется текст:

- transcript-aligned `fixed_windows`
- текущий рабочий конфиг: `60s` окно, `20s` stride
- `legacy_spans` сохранён как опция для экспериментов, но не является текущим default

Почему это отдельный слой:

- именно здесь контролируется компромисс между точностью таймкодов и полнотой retrieval
- этот модуль удобно тюнить независимо от моделей и индекса

### 4. Индексация

Модули: `v5.index_store`, `v5.sparse`

Задача:

- хранить fragment-level dense vectors
- хранить sparse BM25 представления
- отдавать кандидатов через hybrid retrieval

Что используется:

- `multilingual-e5` для dense поиска
- word BM25 для нормальных совпадений слов
- char trigram BM25 для опечаток, сокращений и грязных формулировок
- `dense_flat` как основной query-time backend
- `Qdrant` как опциональный экспериментальный backend

### 5. Query-time search

Модуль: `v5.search_runtime`

Задача:

- собрать query variants
- вызвать dense + lexical fragment retrieval
- сделать лёгкий rerank без тяжёлых моделей
- удалить same-video near-duplicates и ограничить количество попаданий из одного видео
- вернуть итоговые `top-k`

Это отдельный модуль, потому что это самый чувствительный путь для latency.

### 6. Оркестрация

Модуль: `v5.runtime`

Задача:

- не хранить бизнес-логику retrieval внутри себя
- только связывать модули между собой
- запускать preprocessing
- поднимать индекс
- отдавать готовый search API

`v5.runtime` должен оставаться тонким. Если в нём снова начнёт разрастаться логика, это сигнал вынести её в отдельный модуль.

### 7. Внешние контуры

Модули:

- `v5.asr` — ASR-контракты, backend selection, `AsrPlan`
- `v5.asr_runtime` — локальный runtime для `GigaAM v3` и `Parakeet TDT 0.6B v2`
- `v5.cli` — запуск пайплайна из консоли
- `v5.submission` — построение `submission.csv`
- `v5.metrics` — расчёт `SR@K`, `VR@K`, `AvgSR`, `AvgVR`, `FinalScore`
- `v5.persistence` — сохранение и восстановление индекса

## Карта модулей

| Модуль | Ответственность | Вход | Выход |
|---|---|---|---|
| `v5.config` | Все параметры пайплайна | CLI / defaults | `Config` |
| `v5.contracts` | Форматы и загрузка данных | manifest / transcripts / labels | dataclasses + rows |
| `v5.asr` | Лёгкие ASR-контракты и роутинг | `Config` + `VideoAsset` | `AsrPlan` |
| `v5.asr_runtime` | Запуск sherpa-onnx ASR | `video_path` + `AsrPlan` | transcript rows |
| `v5.transcript_source` | Получение и кэш транскриптов | `VideoAsset` | `list[SubtitleEntry]` |
| `v5.fragment_builder` | Нормализация и резка на фрагменты | transcript entries | `SceneRecord` + `FragmentRecord` |
| `v5.sparse` | BM25 и sparse-представления | тексты фрагментов | sparse vocab / weights |
| `v5.index_store` | Dense flat retrieval и optional `Qdrant` backend | vectors + sparse features | candidate hits |
| `v5.search_runtime` | Query-time ranking | query + candidates | top-k hits |
| `v5.persistence` | Сохранение артефактов | built index | pickle |
| `v5.metrics` | Offline quality evaluation | ground truth + predictions | metric dict |
| `v5.submission` | Формат сабмита | predictions | `submission.csv` rows |
| `v5.runtime` | Оркестрация | `Config` + modules | end-to-end run/search |
| `v5.cli` | Операционный вход | shell args | commands |

## Как делить работу на 6 человек

Нормальная разбивка по модулям может быть такой:

1. **Данные и форматы**
   `v5.contracts`, `v5.config`
   Отвечает за manifest, парсинг транскриптов, валидацию входов, форматы train/test.

2. **ASR и preprocessing текста**
   `v5.asr`, `v5.asr_runtime`, `v5.transcript_source`
   Отвечает за `GigaAM v3`, `Parakeet TDT 0.6B v2`, кэширование, выбор backend и offline transcript quality.

3. **Fragment generation**
   `v5.fragment_builder`
   Отвечает за способ нарезки текста на окна и за точность таймкодов.

4. **Retrieval storage**
   `v5.sparse`, `v5.index_store`
   Отвечает за индекс, sparse/dense ветки, скорость и размер артефактов.

5. **Query-time ranking**
   `v5.search_runtime`
   Отвечает за query variants, rerank, dedupe и latency.

6. **Integration / evaluation / delivery**
   `v5.runtime`, `v5.metrics`, `v5.submission`, `v5.cli`
   Отвечает за end-to-end сборку, метрики, генерацию submission и операционный UX.

Это не жёсткое правило, но такая схема даёт минимальные конфликты по коду.

## Правила для дальнейшего рефакторинга

Чтобы код оставался удобным для команды:

- новая логика не должна по умолчанию добавляться в `v5.runtime`
- если меняется только стратегия транскриптов, трогаем `v5.transcript_source`
- если меняется только логика окон, трогаем `v5.fragment_builder`
- если меняется retrieval storage или sparse branch, трогаем `v5.index_store` и `v5.sparse`
- если меняется ranking на запросе, трогаем `v5.search_runtime`
- любые контракты между модулями надо закреплять тестами

## Что тестировать отдельно

Минимальный набор тестов по слоям:

- `v5.contracts`: manifest и transcript parsing
- `v5.asr`: выбор backend по `language_hint` / `asr_backend_hint`
- `v5.transcript_source`: стратегия выбора источника транскриптов и кэш
- `v5.fragment_builder`: нарезка окон и границы таймкодов
- `v5.index_store`: корректность создания индекса и возвращаемых payload
- `v5.search_runtime`: dedupe, rerank, query variants
- `v5.metrics` / `v5.submission`: формат метрик и submission

## Демо и старые версии

Интерактивная демонстрация интерфейса находится в [demo/](demo/).

```bash
cd demo && bun install && bun run dev
```

Система развивалась итеративно:

| Версия | Что делает | Документация |
|---|---|---|
| **v1** | Базовый поиск: текст + картинки + ключевые слова → находит сцену | [docs/v1.md](docs/v1.md) |
| **v2** | + перепроверка результатов мультимодальной моделью + генерация ответа | [docs/v2.md](docs/v2.md) |
| **v3** | + сравнение по всем кадрам сцены, а не только по одному | [docs/v3.md](docs/v3.md) |
| **v4** | + быстрый LLM-сервер для генерации, ленивая загрузка моделей | [docs/v4.md](docs/v4.md) |
| **v5** | Fast local hackathon retrieval: transcript fragments, official metrics, submission pipeline | [docs/v5.md](docs/v5.md) |

## Стек

**ML:** `GigaAM v3`, `Parakeet TDT 0.6B`, `Qwen3-Embedding-0.6B`, `Qwen3-Embedding-4B`, `Qwen3-Reranker-0.6B`, `multilingual-e5`, BM25, char trigrams, `Qdrant`, `vLLM`

**Демо:** React 19, TypeScript, Vite 8, Tailwind CSS, Bun

**Инструменты:** uv, ruff, ty, Oxlint, Oxfmt
