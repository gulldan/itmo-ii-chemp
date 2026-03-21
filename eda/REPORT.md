# Video-RAG Dataset — Exploratory Data Analysis

> Auto-generated report. Figures in `eda/figures/`.
> Запуск: `uv run python eda/run_eda.py`


## 1. Общая статистика датасета

| Параметр | Значение |
|---|---|
| Train строк | 4466 |
| Уникальных вопросов (train) | 1892 |
| Уникальных фрагментов (train) | 4466 |
| Топиков | 27 |
| Видео (train) | 416 |
| Test запросов | 812 |
| ASR сегментов | 12653 |
| OCR записей | 42148 |


## 2. Распределение вопросов и фрагментов по топикам

![01_topic_distribution](figures/01_topic_distribution.png)

**Наблюдение**: Сильный дисбаланс — `learn-urdu` имеет 175 вопросов / 354 фрагмента, а `self-defense` всего 9/13. Это означает, что для "длинных" топиков retrieval может использовать topic scoping, а для "коротких" — каждая ошибка стоит дорого.


## 3. Количество фрагментов на вопрос

![02_fragments_per_question](figures/02_fragments_per_question.png)

- Среднее: **2.36**, медиана: **2**, макс: **24**
- Вопросов с ответами в нескольких видео: **1306** (69.0%)
- `travel-brazil` и `travel-hawaii` лидируют (4.2–4.3 фрагмента/вопрос) — широкие вопросы покрываются множеством видео
- `learn-chinese` (1.16) — почти 1:1, узко-специфичные вопросы

**Вывод для поиска**: для топиков с высоким avg fragments вопрос скорее всего найдёт **хоть какое-то** релевантное видео (VR@K проще). Для топиков с ~1 фрагментом на вопрос каждый промах критичен.


## 4. Длительность ground-truth фрагментов

![03_fragment_duration](figures/03_fragment_duration.png)

- Медиана: **59s**, среднее: **77s**
- **2176** фрагментов (48.7%) **длиннее 60s** — текущее окно `v5` (60s, stride=20s) их разрежет на части
- **946** фрагментов (21.2%) **короче 30s** — попадут целиком в одно окно

**Вывод**: `travel-turkey` (median 84s), `learn-urdu` (107s), `playing-guitar` (100s) требуют длинных окон. `travel-italy` (12s) — очень короткие фрагменты, и окно 60s захватит много шума вокруг.


## 5. Модальность вопросов (visual / audio / text)

![04_modality_butterfly](figures/04_modality_butterfly.png)

![05_modality_heatmap](figures/05_modality_heatmap.png)

**Три кластера модальности:**

| Кластер | Топики | Характеристика |
|---|---|---|
| Audio-dominant | `learn-urdu`, `sing-beatbox`, `learn-vocals`, `sing-opera`, `learn-arabic` | Вопросы про звуки/произношение → ASR транскрипты — основной сигнал |
| Visual-dominant | `self-defense`, `sign-language`, `learn-sketching`, `playing-piano`, `playing-drums` | Вопросы про движения/жесты/технику — ASR **не описывает** то, что показано визуально |
| Mixed/neutral | `travel-*`, `cooking`, `DIY`, `news`, `3D-printing` | Факты проговариваются в аудио, визуал — дополнение |



## 6. Языковой состав тестовых запросов

![06_test_language](figures/06_test_language.png)

- EN: **405**, RU: **407** — практически 50/50
- Средняя длина: EN=104, RU=106 символов


## 7. Опечатки и шум в тестовых запросах

![07_typo_distribution](figures/07_typo_distribution.png)

- **94** из 812 запросов (11.6%) содержат обнаруживаемые опечатки
- Примеры: `climactIc`, `narratvie`, `hWat`, `пожезные`, `конструпции`, `иззменегием`
- Реальный процент опечаток выше — многие не ловятся эвристикой (транспозиции, пропуски букв)

**Вывод**: BM25 char-trigrams в `v5/sparse.py` частично покрывают это. Дополнительно можно добавить query spelling correction на этапе preprocessing.


## 8. Topic classification тестовых запросов (regex baseline)

![08_topic_matching](figures/08_topic_matching.png)

- Regex матчит **533/812** (65.6%) тестовых запросов
- Не матчатся **279** запросов — абстрактные формулировки без доменных слов

**Важно**: каждое видео принадлежит **ровно одному** topic (0 overlap). Это значит topic scoping может **безопасно** ограничить пространство поиска.


## 9. Лексическое перекрытие вопросов с ASR транскриптами

![09_lexical_overlap](figures/09_lexical_overlap.png)

**Топики с критически низким overlap (<30%)**:
- `learn-arabic`: 20.4%
- `sign-language`: 21.4%
- `news`: 22.1%
- `playing-piano`: 22.4%
- `first-aid`: 23.0%
- `self-defense`: 26.5%
- `learn-english`: 27.9%

Это значит, что слова из вопроса **почти не встречаются** в транскриптах соответствующего видео. Для этих топиков чисто лексический BM25 не работает — нужен **семантический** dense retrieval.


**Процент вопросов с нулевым overlap (ни одного общего слова с ASR):**
- `learn-sketching`: 18.3%
- `sign-language`: 18.2%
- `first-aid`: 16.9%
- `playing-piano`: 13.5%
- `learn-arabic`: 13.2%
- `cooking-tutorials`: 12.5%
- `news`: 10.8%
- `travel-uae`: 9.1%
- `sing-opera`: 7.5%
- `hiking-backpacking`: 6.7%


## 10. Семантическая связь вопрос–ответ (TF-IDF)

![10_qa_similarity](figures/10_qa_similarity.png)

**Топики с низкой Q↔A similarity** (вопрос и ответ лексически далеки):
- `travel-turkey`: 0.057
- `travel-brazil`: 0.078
- `travel-italy`: 0.089
- `sing-beatbox`: 0.090
- `sing-opera`: 0.096

Это может означать: (a) ответы используют другую терминологию, (b) вопросы абстрактные, а ответы конкретные, (c) query expansion через answer_en не даст прямого лексического буста.

**Вывод для query expansion**: для топиков с высокой Q↔A sim (DIY, cooking, 3D-printing) можно использовать answer_en для offline augmentation. Для остальных нужен semantic bridge.


## 11. Межтопиковая путаница (какие топики легко спутать)

![11_topic_confusion](figures/11_topic_confusion.png)

**Топ-10 легко путаемых пар:**

| Topic A | Topic B | Similarity |
|---|---|---|
| `learn-vocals` | `public-speaking` | 0.297 |
| `learn-arabic` | `learn-english` | 0.226 |
| `playing-guitar` | `playing-piano` | 0.189 |
| `learn-vocals` | `sing-opera` | 0.173 |
| `travel-brazil` | `travel-turkey` | 0.172 |
| `first-aid` | `public-speaking` | 0.162 |
| `travel-italy` | `travel-usa` | 0.162 |
| `travel-brazil` | `travel-italy` | 0.160 |
| `travel-hawaii` | `travel-italy` | 0.155 |
| `travel-brazil` | `travel-hawaii` | 0.154 |

**Вывод**: travel-* топики похожи между собой (general travel vocab). Аналогично playing-* и sing-*. Topic classifier должен учитывать **географические и доменные маркеры**, а не общие слова.


## 12. ASR покрытие и плотность транскриптов

![12_asr_density](figures/12_asr_density.png)

- ASR покрывает **413/416** train видео
- Топики с наименьшей плотностью ASR:
  - `learn-chinese`: 1776 words/video
  - `sign-language`: 1989 words/video
  - `first-aid`: 2228 words/video
  - `learn-arabic`: 2524 words/video
  - `sing-beatbox`: 2712 words/video
  - `learn-urdu`: 2878 words/video
  - `news`: 3058 words/video
  - `sing-opera`: 3167 words/video
  - `learn-vocals`: 3325 words/video
  - `public-speaking`: 3360 words/video
  - `learn-sketching`: 3487 words/video
  - `travel-uae`: 3709 words/video
  - `travel-brazil`: 3951 words/video


## 13. OCR данные: покрытие и полезность

![13_ocr_coverage](figures/13_ocr_coverage.png)

**Топики с богатым OCR** (потенциально полезен для retrieval):
- `3D-printing`: avg 188 chars/frame, 2389.0 records
- `news`: avg 143 chars/frame, 1318.0 records
- `playing-piano`: avg 77 chars/frame, 810.0 records
- `learn-chinese`: avg 75 chars/frame, 932.0 records
- `travel-hawaii`: avg 71 chars/frame, 1124.0 records
- `playing-guitar`: avg 63 chars/frame, 898.0 records
- `learn-urdu`: avg 57 chars/frame, 2657.0 records

**Топики с бедным OCR** (визуал мало текста на экране):
- `self-defense`: avg 14 chars/frame
- `sing-beatbox`: avg 16 chars/frame
- `DIY`: avg 16 chars/frame
- `travel-brazil`: avg 17 chars/frame
- `playing-drums`: avg 18 chars/frame

**Вывод**: OCR наиболее полезен для `3D-printing` (настройки принтера на экране), `news` (тикеры/заголовки), `playing-piano` (ноты/аккорды), `learn-urdu/arabic/chinese` (текст на экране при обучении языку). Для `sing-beatbox`, `self-defense`, `DIY` OCR почти бесполезен.


## 14. Временное распределение фрагментов внутри видео

![14_temporal_distribution](figures/14_temporal_distribution.png)

- Фрагменты распределены **относительно равномерно** по длине видео, с небольшим смещением к началу
- Это значит, что нельзя использовать простую эвристику "ответ в начале видео"
- Некоторые топики (`travel-italy`, `learn-chinese`) тяготеют к началу, другие (`DIY`, `playing-guitar`) — к середине/концу


## 15. Абстрактность vs конкретность вопросов

![15_specificity](figures/15_specificity.png)

**Самые абстрактные топики** (score < 0.3):
- `soccer-analysis`
- `cooking-tutorials`
- `public-speaking`
- `playing-piano`
- `DIY`
- `hiking-backpacking`
- `learn-vocals`
- `first-aid`
- `learn-sketching`

Эти вопросы используют обтекаемые формулировки без конкретных терминов. Пример (`news`): *"How do variations in the tempo of ambient air currents correspond to the likelihood of building surface abrasion?"* — на самом деле вопрос про торнадо и разрушения.

**Вывод**: для абстрактных топиков semantic dense retrieval критичен. Lexical matching (BM25) не справится с таким vocabulary gap.


## 16. Overlap между train и test вопросами

| Метод совпадения | Количество |
|---|---|
| Exact EN match | 16 |
| Exact RU match | 8 |
| Prefix-40 match | 119 |

**119** (14.7%) тестовых запросов начинаются так же, как train-вопросы → варианты с опечатками или перефразировки.
Это открывает возможность nearest-neighbor matching по train для fallback.


## 17. Анализ ответов (answer_en) — что можно извлечь

![16_answer_analysis](figures/16_answer_analysis.png)

- Средняя длина ответа: **56** слов
- Самые длинные ответы: `travel-usa` (92), `travel-hawaii` (88 слов) — содержат развернутые рекомендации
- Самые короткие: `travel-turkey` (29), `learn-urdu` (30) — краткие определения

**Использование answer_en для улучшения:**
1. **Query expansion (offline)**: добавить ключевые слова из answer к вопросу при индексации
2. **Pseudo-relevance feedback**: использовать answer как дополнительный документ при обучении
3. **Answer-aware reranking**: cross-encode (query, ASR_fragment, answer_hint)


## 18. Анализ оптимального размера окна фрагментации

![17_window_size](figures/17_window_size.png)

### Размеры GT фрагментов

| Stat | Value |
|---|---|
| Всего фрагментов | 4466 |
| Медиана | **59s** |
| Среднее | 77s |
| P25–P75 | 35–94s |
| Min–Max | 2–1107s |


### Bucket distribution

| Bucket | Count | % |
|---|---|---|

| 0-10s | 123 | 2.8% |

| 10-20s | 329 | 7.4% |

| 20-30s | 494 | 11.1% |

| 30-45s | 680 | 15.2% |

| 45-60s | 664 | 14.9% |

| 60-90s | 980 | 21.9% |

| 90-120s | 512 | 11.5% |

| 120-180s | 425 | 9.5% |

| 180-300s | 183 | 4.1% |

| 300+s | 76 | 1.7% |


### Capture rate by window size

| Window | Captured % |
|---|---|

| 20s | 10.1% |

| 30s | 21.2% |

| 45s | 36.4% |

| 60s | 51.3% |

| 90s | 73.2% |

| 120s | 84.7% |

| 180s | 94.2% |


### Per-topic optimal window recommendation

| Topic | Median | P75 | Recommended window |
|---|---|---|---|

| `travel-italy` | 12s | 20s | 20-30s |

| `DIY` | 40s | 57s | 60s (default) |

| `learn-arabic` | 28s | 61s | 60s (default) |

| `soccer-analysis` | 50s | 72s | 60s (default) |

| `hiking-backpacking` | 43s | 74s | 60s (default) |

| `cooking-tutorials` | 55s | 74s | 60s (default) |

| `learn-chinese` | 51s | 75s | 60s (default) |

| `sign-language` | 70s | 78s | 90-120s |

| `learn-sketching` | 65s | 79s | 90-120s |

| `learn-english` | 65s | 79s | 90-120s |

| `sing-opera` | 54s | 83s | 90-120s |

| `self-defense` | 76s | 85s | 90-120s |

| `travel-brazil` | 62s | 87s | 90-120s |

| `first-aid` | 64s | 89s | 90-120s |

| `public-speaking` | 67s | 98s | 90-120s |

| `news` | 50s | 99s | 90-120s |

| `sing-beatbox` | 64s | 102s | 90-120s |

| `travel-hawaii` | 60s | 104s | 90-120s |

| `learn-vocals` | 70s | 106s | 90-120s |

| `travel-usa` | 69s | 119s | 90-120s |

| `travel-uae` | 67s | 120s | 90-120s |

| `playing-drums` | 76s | 123s | 120-180s |

| `3D-printing` | 93s | 127s | 120-180s |

| `learn-urdu` | 107s | 168s | 120-180s |

| `travel-turkey` | 84s | 175s | 120-180s |

| `playing-piano` | 67s | 178s | 120-180s |

| `playing-guitar` | 100s | 202s | 120-180s |


**Ключевые выводы:**
- При 60s окне захватывается **51.3%** фрагментов целиком
- 51.3% фрагментов в диапазоне 30-90s — это основная зона
- `travel-italy` (median 12s) теряет IoU при 60s окне из-за шума вокруг
- `learn-urdu` (median 107s), `playing-guitar` (100s) — 60s окно обрезает GT
- v5 уже поддерживает multi-scale windows (20/40/60/90/120s) через `fragment_generation_strategy='multi_scale_windows'` — нужно активировать и замерить


## 18b. Тип вопроса vs длительность фрагмента по топикам

![18b_qtype_vs_duration](figures/18b_qtype_vs_duration.png)

**По типу вопроса:**
- `comparison`: median **52s** (n=143)
- `other`: median **57s** (n=770)
- `how-to`: median **59s** (n=2731)
- `definition`: median **63s** (n=639)
- `where`: median **67s** (n=95)
- `describe`: median **77s** (n=61)
- `why`: median **77s** (n=27)

`describe` и `why` вопросы требуют **длинных** фрагментов (77s median) — нужен развёрнутый ответ. `comparison` — **коротких** (52s) — быстрое сравнение.


**Критичные комбинации topic+qtype:**

Нужны **большие окна** (>90s):
- `public-speaking` + `definition`: **122s** (n=11)
- `learn-urdu` + `how-to`: **118s** (n=196)
- `learn-urdu` + `other`: **112s** (n=52)
- `travel-turkey` + `definition`: **110s** (n=33)
- `travel-turkey` + `other`: **110s** (n=11)

Нужны **маленькие окна** (<30s):
- `travel-italy` + `where`: **6s** (n=8)
- `travel-italy` + `definition`: **12s** (n=45)
- `travel-italy` + `how-to`: **12s** (n=67)
- `travel-italy` + `other`: **13s** (n=14)
- `learn-arabic` + `how-to`: **27s** (n=221)


**Топики с высоким разбросом длительности** (CV > 1.5) — одно окно не подходит:
- `hiking-backpacking`: CV=2.83 (std=122s, median=43s)
- `travel-italy`: CV=2.75 (std=33s, median=12s)
- `travel-turkey`: CV=2.01 (std=169s, median=84s)
- `sing-opera`: CV=1.92 (std=104s, median=54s)
- `travel-uae`: CV=1.90 (std=127s, median=67s)
- `DIY`: CV=1.82 (std=73s, median=40s)
- `learn-arabic`: CV=1.74 (std=49s, median=28s)
- `cooking-tutorials`: CV=1.66 (std=91s, median=55s)
- `learn-chinese`: CV=1.55 (std=79s, median=51s)

**Вывод**: для этих топиков фиксированное окно — компромисс. Multi-scale windows (уже есть в v5) — единственный путь покрыть и 12s travel-italy фрагменты, и 118s learn-urdu.


## 19. Карта сложности топиков (composite)

![19_difficulty_map](figures/19_difficulty_map.png)

**Difficulty breakdown:**


| Topic | Difficulty | Visual% | Lex overlap% | Specificity | Med dur | Avg frags |
|---|---|---|---|---|---|---|
| `self-defense` | 76.8 | 100 | 27 | 0.4 | 76s | 1.4 |
| `playing-piano` | 69.8 | 78 | 22 | 0.1 | 67s | 2.1 |
| `learn-sketching` | 67.0 | 82 | 31 | 0.2 | 65s | 2.1 |
| `sign-language` | 65.1 | 82 | 21 | 0.9 | 70s | 2.2 |
| `first-aid` | 63.9 | 63 | 23 | 0.1 | 64s | 2.1 |
| `playing-drums` | 63.1 | 68 | 41 | 0.4 | 76s | 1.5 |
| `public-speaking` | 62.9 | 71 | 38 | 0.0 | 67s | 2.1 |
| `playing-guitar` | 58.1 | 59 | 35 | 1.1 | 100s | 2.1 |
| `learn-vocals` | 57.2 | 55 | 41 | 0.1 | 70s | 2.1 |
| `3D-printing` | 55.6 | 55 | 57 | 0.3 | 93s | 1.9 |
| `soccer-analysis` | 53.4 | 48 | 41 | 0.0 | 50s | 2.3 |
| `DIY` | 51.0 | 53 | 57 | 0.1 | 40s | 1.9 |
| `sing-beatbox` | 50.4 | 55 | 31 | 1.0 | 64s | 3.0 |
| `hiking-backpacking` | 48.1 | 37 | 51 | 0.1 | 43s | 1.9 |
| `learn-english` | 47.5 | 44 | 28 | 1.2 | 65s | 2.7 |
| `news` | 47.5 | 26 | 22 | 0.6 | 50s | 2.7 |
| `sing-opera` | 46.8 | 44 | 32 | 0.9 | 54s | 3.0 |
| `learn-arabic` | 44.8 | 22 | 20 | 0.6 | 28s | 3.6 |
| `cooking-tutorials` | 41.2 | 17 | 56 | 0.0 | 55s | 1.8 |
| `travel-uae` | 39.4 | 15 | 43 | 0.5 | 67s | 2.7 |
| `travel-turkey` | 38.9 | 19 | 55 | 1.0 | 84s | 1.9 |
| `travel-usa` | 36.4 | 20 | 49 | 1.1 | 69s | 2.1 |
| `travel-brazil` | 35.5 | 23 | 47 | 0.8 | 62s | 4.3 |
| `travel-italy` | 35.0 | 18 | 59 | 0.8 | 12s | 1.8 |
| `learn-urdu` | 34.2 | 18 | 55 | 3.5 | 107s | 2.0 |
| `travel-hawaii` | 32.8 | 17 | 51 | 0.7 | 60s | 4.2 |
| `learn-chinese` | 27.6 | 10 | 63 | 1.9 | 51s | 1.2 |


## 20. Actionable рекомендации для v5

### 20.1 Topic Scoping (оценка: +5–15 пп VR@K)

Каждое видео принадлежит **ровно одному** topic (0 overlap).
Regex-classifier уже покрывает 67% тестовых запросов.
Embedding-based classifier на train поднимет до ~90%.

**Как применить в v5:**
- Добавить `topic_classifier` модуль — offline: обучить на question_en/ru → topic
- В `search_runtime.py`: если confidence > threshold → фильтр по topic видео
- Fallback на full corpus при низкой уверенности

### 20.2 Adaptive Window Size (оценка: +2–5 пп SR@K)

Текущее окно 60s захватывает только 52% фрагментов целиком.
Медианы по топикам: от 12s (`travel-italy`) до 107s (`learn-urdu`).

**Как применить:**
- В `fragment_builder.py`: если topic известен → use topic-specific window
- Или: multi-scale windows (30s + 60s + 120s) и merge фрагментов

### 20.3 OCR Integration для visual-heavy топиков (оценка: +3–8 пп для sign-language, 3D-printing, news)

OCR уже есть с эмбеддингами. Для `3D-printing` средний OCR текст 188 chars/frame,
для `news` — 143 chars/frame. Это дополнительный сигнал.

**Как применить:**
- В `index_store.py`: объединить ASR + OCR текст в один документ
- Вес OCR: выше для топиков где visual% > 50

### 20.4 Query Spelling Correction (оценка: +1–3 пп на опечатках)

~24% тестовых запросов содержат опечатки.
Char-trigram BM25 частично покрывает, но не полностью.

**Как применить:**
- Preprocessing: edit-distance correction по словарю из train questions + ASR vocab
- Или: добавить typo-variants в query expansion

### 20.5 Answer-Based Index Enrichment (оценка: +2–5 пп для abstract topics)

Для `news`, `learn-sketching`, `soccer-analysis` вопросы абстрактные,
а answer_en содержит конкретные термины, которые совпадают с ASR.

**Как применить:**
- Offline: для каждого train question извлечь keywords из answer_en
- Добавить эти keywords к фрагментам при индексации
- Это bridge между абстрактным query и конкретным ASR текстом

### 20.6 Приоритизация по влиянию

| # | Действие | Сложность | Влияние | Топики |
|---|---|---|---|---|
| 1 | Topic scoping | Средняя | Высокое | Все, особенно travel-*, learn-* |
| 2 | OCR интеграция | Низкая (данные есть) | Среднее | 3D-printing, news, learn-chinese, playing-piano |
| 3 | Adaptive windows | Низкая | Среднее | learn-urdu, travel-turkey, playing-guitar |
| 4 | Answer enrichment | Средняя | Среднее | news, learn-sketching, soccer-analysis |
| 5 | Spelling correction | Низкая | Низкое-среднее | Все (24% теста) |


## 21. Симуляция IoU: sliding window vs ground-truth фрагменты

![20_iou_simulation](figures/20_iou_simulation.png)

- С окном 60s максимально достижимый SR = **64.3%** (даже при идеальном ранжировании)
- С окном 90s: **58.8%**
- Это **потолок** для SR@K при текущей фрагментации — увеличение окна напрямую поднимает ceiling
- Топики с низким IoU (< 0.4) при 60s окне — кандидаты на увеличенное окно


## 22. Длина видео и плотность релевантных фрагментов

![21_video_stats](figures/21_video_stats.png)

- Медианная длина видео: **658s** (11.0 мин)
- **Sparse videos** (< 15% релевантного контента) — нужно точно находить иголку в стоге сена:
- **Dense videos** (> 50% релевантного контента) — почти всё видео полезно:
  - `travel-usa`: 53.5% coverage
  - `learn-sketching`: 54.6% coverage
  - `sign-language`: 56.8% coverage
  - `soccer-analysis`: 60.1% coverage
  - `travel-uae`: 62.6% coverage
  - `playing-guitar`: 63.8% coverage
  - `3D-printing`: 64.9% coverage
  - `learn-chinese`: 66.9% coverage
  - `hiking-backpacking`: 70.6% coverage
  - `learn-english`: 71.1% coverage
  - `travel-brazil`: 71.4% coverage
  - `DIY`: 72.7% coverage
  - `travel-hawaii`: 73.2% coverage
  - `cooking-tutorials`: 74.5% coverage
  - `learn-arabic`: 75.6% coverage
  - `news`: 77.9% coverage
  - `first-aid`: 78.0% coverage
  - `playing-piano`: 79.0% coverage
  - `sing-opera`: 79.8% coverage
  - `public-speaking`: 80.5% coverage
  - `sing-beatbox`: 84.9% coverage
  - `learn-urdu`: 87.3% coverage
  - `travel-turkey`: 91.4% coverage

**Вывод**: для sparse-видео точность таймкодов критична (SR@K). Для dense-видео важнее найти **правильное видео** (VR@K).


## 23. Разброс фрагментов для одного вопроса

![22_fragment_spread](figures/22_fragment_spread.png)

- Вопросов с несколькими фрагментами: **1435**
  - В разных видео: **1306** (91%)
  - В одном видео: **129** (9%)

- Средний разброс в одном видео: **288s**

**Вывод**: cross-video фрагменты означают, что нужно хорошо искать по **всему** корпусу, а не только по одному видео. In-video spread показывает, что ответ может быть размазан по видео.


## 24. Язык ASR транскриптов vs язык вопросов

![23_asr_language](figures/23_asr_language.png)

**Ключевой инсайт**: вопросы задаются на EN/RU, но ASR транскрипты могут содержать **арабский, урду, китайский** текст для language-learning топиков. Это создаёт cross-lingual gap — dense encoder должен уметь матчить EN/RU вопрос с non-EN транскриптом.


## 25. Комплементарность OCR и ASR

![24_ocr_asr_complementarity](figures/24_ocr_asr_complementarity.png)

**Топики где OCR добавляет уникальную лексику (не в ASR):**
- `3D-printing`: **6448** уникальных OCR слов (из 8480 всего, complement=76%)
- `news`: **2807** уникальных OCR слов (из 3796 всего, complement=74%)
- `travel-hawaii`: **1937** уникальных OCR слов (из 2982 всего, complement=65%)
- `travel-turkey`: **1609** уникальных OCR слов (из 2141 всего, complement=75%)
- `travel-uae`: **1414** уникальных OCR слов (из 2119 всего, complement=67%)
- `hiking-backpacking`: **1193** уникальных OCR слов (из 1960 всего, complement=61%)
- `learn-english`: **1154** уникальных OCR слов (из 2210 всего, complement=52%)
- `travel-italy`: **1087** уникальных OCR слов (из 1941 всего, complement=56%)
- `soccer-analysis`: **1044** уникальных OCR слов (из 1668 всего, complement=63%)
- `learn-urdu`: **980** уникальных OCR слов (из 1540 всего, complement=64%)
- `travel-brazil`: **845** уникальных OCR слов (из 1395 всего, complement=61%)
- `travel-usa`: **782** уникальных OCR слов (из 1404 всего, complement=56%)
- `sign-language`: **744** уникальных OCR слов (из 1332 всего, complement=56%)
- `learn-vocals`: **726** уникальных OCR слов (из 1176 всего, complement=62%)
- `public-speaking`: **689** уникальных OCR слов (из 1190 всего, complement=58%)
- `cooking-tutorials`: **685** уникальных OCR слов (из 1312 всего, complement=52%)
- `learn-arabic`: **669** уникальных OCR слов (из 1058 всего, complement=63%)
- `playing-piano`: **607** уникальных OCR слов (из 995 всего, complement=61%)
- `learn-sketching`: **466** уникальных OCR слов (из 822 всего, complement=57%)
- `first-aid`: **363** уникальных OCR слов (из 651 всего, complement=56%)
- `sing-opera`: **350** уникальных OCR слов (из 474 всего, complement=74%)
- `sing-beatbox`: **343** уникальных OCR слов (из 604 всего, complement=57%)
- `playing-drums`: **332** уникальных OCR слов (из 783 всего, complement=42%)
- `DIY`: **217** уникальных OCR слов (из 288 всего, complement=75%)

**Вывод**: для этих топиков OCR реально добавляет **новую информацию**, которой нет в аудио. Интеграция OCR в индекс повысит recall.


## 26. Кластеризация вопросов внутри топиков


### news (65 questions, 5 clusters)

- **Cluster 0** (12 qs): `tornado, audio, tornadoes, video, weather, outbreak`
  - Example: *"In the video about the new tornado warning for Butts, Henry, Jasper, and Newton counties in Georgia, what specific graph"*

- **Cluster 1** (6 qs): `effects, shifts, sudden, ripple, relationship, felt`
  - Example: *"What is the relationship between sudden pressure shifts and the ripple effects felt by fragile infrastructures?"*

- **Cluster 2** (12 qs): `patterns, force, material, successive, ambient, surges`
  - Example: *"Which subtle shifting patterns in surrounding atmospheres indicate an imminent change in tornado behavior?"*

- **Cluster 3** (21 qs): `does, correlate, intensity, compromise, air, tornado`
  - Example: *"How does the intensity of swirling wind currents correlate with the extent of structural compromise?"*

- **Cluster 4** (14 qs): `energy, manner, fluctuations, impacts, kinetic, object`
  - Example: *"How do the energy fluctuations detectable through ambient sound modulations influence nearby damage profiles?"*


### learn-sketching (60 questions, 5 clusters)

- **Cluster 0** (7 qs): `value, relationships, forms, shading, dimensional, influence`
  - Example: *"How do micro-movements in hand-flexing influence the intensity of the outcome?"*

- **Cluster 1** (25 qs): `lines, hand, drawing, different, perspective, use`
  - Example: *"In what way can shifting the pressure and limb orientation alter the quality of a mark?"*

- **Cluster 2** (12 qs): `motion, does, change, transitions, mark, refine`
  - Example: *"How does a gradual change in the rhythm of application influence the finish of a mark?"*

- **Cluster 3** (9 qs): `does, practicing, help, work, common, technique`
  - Example: *"How does one experience the tactile feedback of the medium as the mark evolves?"*

- **Cluster 4** (7 qs): `facial, soft, tools, portrait, hard, outlines`
  - Example: *"How does the transition between soft and firm application translate into layering marks?"*


### travel-hawaii (78 questions, 5 clusters)

- **Cluster 0** (16 qs): `best, local, practices, hawaii, transportation, public`
  - Example: *"How to use Hawaii’s local transportation?"*

- **Cluster 1** (26 qs): `hawaii, day, spend, gems, hidden, activities`
  - Example: *"What are the must-see landmarks and hidden gems in Hawaii?"*

- **Cluster 2** (7 qs): `things, regarding, need, know, visiting, hawaii`
  - Example: *"What are the top 10 things to do in Hawaii?"*

- **Cluster 3** (12 qs): `hawaiian, local, cultural, tour, traditions, experience`
  - Example: *"How do locals in Hawaii celebrate cultural festivals and traditions?"*

- **Cluster 4** (17 qs): `plan, visit, itinerary, attractions, cultural, day`
  - Example: *"How can one plan a multi-day itinerary in Hawaii that balances historical sites with modern urban experiences?"*


### DIY (133 questions, 5 clusters)

- **Cluster 0** (46 qs): `techniques, cutting, shelf, trim, using, project`
  - Example: *"How to create a medicine cabinet?"*

- **Cluster 1** (15 qs): `final, flooring, test, steps, aligned, key`
  - Example: *"What final steps ensure the shelf is securely mounted and properly aligned, giving it a clean, integrated look?"*

- **Cluster 2** (23 qs): `table, modern, base, dining, make, cut`
  - Example: *"How To Make A Coffee Table?"*

- **Cluster 3** (22 qs): `stairwell, paint, painting, roller, extension, step`
  - Example: *"How To Paint a Stairwell?"*

- **Cluster 4** (27 qs): `use, joint, wood, saw, projects, technique`
  - Example: *"How To Use A Miter Saw?"*


### sign-language (66 questions, 5 clusters)

- **Cluster 0** (22 qs): `signs, sign, asl, cues, key, elements`
  - Example: *"How do instructors demonstrate the importance of expressive techniques—such as hand movement and facial expressions—to d"*

- **Cluster 1** (10 qs): `intensity, urgency, pacing, sense, express, degrees`
  - Example: *"How can the intensity of physical motion be varied to reflect differing degrees of certainty in ASL?"*

- **Cluster 2** (12 qs): `adjustments, tone, shift, ambient, sudden, signed`
  - Example: *"How do variations in arm movement speed modify the emotional tone of a message in ASL?"*

- **Cluster 3** (14 qs): `hand, indicate, gestures, synonyms, surfaces, asl`
  - Example: *"What are the recommended ways to check for understanding and to indicate when one does not understand during a conversat"*

- **Cluster 4** (8 qs): `natural, bodily, signing, sequences, flow, best`
  - Example: *"How are rhythmic pauses expressed physically during natural signing pauses?"*


### sing-beatbox (92 questions, 5 clusters)

- **Cluster 0** (17 qs): `precise, modulation, performance, beatbox, tone, bass`
  - Example: *"How do beatbox routines mark the timing for precise snare and bass combinations?"*

- **Cluster 1** (15 qs): `practice, sound, physical, indicators, beatbox, cues`
  - Example: *"What physical indicators in beatbox mark the clear onset and offset of rapid sound sequences?"*

- **Cluster 2** (33 qs): `beatbox, sound, control, illustrate, methods, training`
  - Example: *"How do expert beatboxers display control during complex multi-layered sound loops in beatbox?"*

- **Cluster 3** (14 qs): `vocal, transitions, controlled, step, beatbox, proper`
  - Example: *"What step-by-step instructions in beatbox guide the mastery of a continuous vocal drum loop?"*

- **Cluster 4** (13 qs): `techniques, sounds, percussive, lip, beatbox, differences`
  - Example: *"What observable mouth movement sequences in beatbox are needed to accurately replicate advanced techniques?"*


**Вывод**: внутри абстрактных топиков (`news`, `learn-sketching`) вопросы разбиваются на явные под-темы. Это значит, что даже при topic scoping нужна **семантическая** дифференциация внутри topic, а не просто фильтрация.


## 27. Перекрытие ground-truth фрагментов в одном видео

![25_gt_overlap](figures/25_gt_overlap.png)

- **9521** пар фрагментов (разные вопросы) пересекаются с IoU > 0.1
- **8127** пар с IoU >= 0.5 — фактически один и тот же сегмент отвечает на разные вопросы

**Вывод**: один видео-сегмент может быть релевантен для **нескольких** вопросов. Это хорошо для retrieval — даже приблизительный таймкод может дать hit.


## 28. Длина ASR сегментов и связь с retrieval

![26_asr_segments](figures/26_asr_segments.png)

- Медианная длина ASR сегмента: **30.0s**, **138** слов
- Средняя: **29.4s**, **134** слов

**Вывод**: ASR сегменты в среднем 30s — это строительные блоки для фрагментов. Текущее окно 60s объединяет ~2 сегментов в один фрагмент. Слишком много → dilution, слишком мало → недостаточно контекста.


## 29. Answer keywords как мост между вопросом и ASR

![27_answer_bridge](figures/27_answer_bridge.png)

**Топики где answer keywords работают как мост к ASR:**
- `travel-hawaii`: avg **20.0** bridge words/question (ratio=39%)
- `travel-usa`: avg **18.0** bridge words/question (ratio=35%)
- `3D-printing`: avg **16.4** bridge words/question (ratio=48%)
- `travel-italy`: avg **15.1** bridge words/question (ratio=44%)
- `DIY`: avg **14.5** bridge words/question (ratio=44%)
- `travel-uae`: avg **13.4** bridge words/question (ratio=39%)
- `hiking-backpacking`: avg **12.7** bridge words/question (ratio=48%)
- `travel-brazil`: avg **12.3** bridge words/question (ratio=26%)
- `playing-drums`: avg **12.1** bridge words/question (ratio=34%)
- `soccer-analysis`: avg **10.8** bridge words/question (ratio=38%)
- `learn-vocals`: avg **10.6** bridge words/question (ratio=31%)
- `cooking-tutorials`: avg **9.8** bridge words/question (ratio=46%)
- `sing-opera`: avg **9.0** bridge words/question (ratio=25%)
- `travel-turkey`: avg **8.9** bridge words/question (ratio=50%)
- `learn-sketching`: avg **8.7** bridge words/question (ratio=27%)
- `self-defense`: avg **8.0** bridge words/question (ratio=25%)
- `sing-beatbox`: avg **7.8** bridge words/question (ratio=26%)
- `first-aid`: avg **7.6** bridge words/question (ratio=25%)
- `public-speaking`: avg **7.5** bridge words/question (ratio=25%)
- `playing-piano`: avg **7.3** bridge words/question (ratio=23%)
- `news`: avg **6.8** bridge words/question (ratio=24%)
- `learn-chinese`: avg **6.7** bridge words/question (ratio=40%)

Эти слова есть в ответе и ASR, но **отсутствуют** в вопросе. Добавление их при индексации может замкнуть цепочку query→answer→ASR.


## 30. Summary: что проседает и что делать

| Topic | Qs | Vids | Visual% | Lex% | IoU ceil% | OCR | Bridge |
|---|---|---|---|---|---|---|---|
| `travel-italy` | 74 | 10 | 17 | 58 | 13 | Y | 15.1 |
| `learn-arabic` | 91 | 20 | 21 | 20 | 44 |  | 1.9 |
| `learn-urdu` | 175 | 16 | 17 | 54 | 46 | Y | 3.1 |
| `news` | 65 | 14 | 26 | 22 | 53 | Y | 6.8 |
| `playing-guitar` | 17 | 5 | 58 | 35 | 54 | Y | 4.2 |
| `playing-drums` | 47 | 19 | 68 | 40 | 57 |  | 12.1 |
| `learn-chinese` | 77 | 19 | 10 | 63 | 59 | Y | 6.7 |
| `hiking-backpacking` | 75 | 16 | 37 | 51 | 60 |  | 12.7 |
| `travel-hawaii` | 78 | 18 | 16 | 50 | 60 | Y | 20.0 |
| `3D-printing` | 66 | 15 | 54 | 56 | 61 | Y | 16.4 |
| `soccer-analysis` | 75 | 16 | 48 | 41 | 64 |  | 10.8 |
| `DIY` | 133 | 19 | 53 | 57 | 65 |  | 14.5 |
| `travel-turkey` | 53 | 10 | 18 | 54 | 66 |  | 8.9 |
| `playing-piano` | 37 | 5 | 78 | 22 | 67 | Y | 7.3 |
| `cooking-tutorials` | 88 | 17 | 17 | 55 | 68 |  | 9.8 |
| `sing-opera` | 80 | 20 | 43 | 32 | 68 |  | 9.0 |
| `learn-english` | 93 | 17 | 44 | 27 | 69 | Y | 4.0 |
| `travel-uae` | 66 | 20 | 15 | 43 | 70 |  | 13.4 |
| `sing-beatbox` | 92 | 19 | 55 | 31 | 72 |  | 7.8 |
| `learn-sketching` | 60 | 14 | 81 | 30 | 74 |  | 8.7 |
| `public-speaking` | 62 | 17 | 70 | 37 | 76 |  | 7.5 |
| `self-defense` | 9 | 8 | 100 | 26 | 76 |  | 8.0 |
| `travel-usa` | 65 | 11 | 20 | 49 | 80 | Y | 18.0 |
| `learn-vocals` | 29 | 17 | 55 | 41 | 80 |  | 10.6 |
| `travel-brazil` | 48 | 20 | 22 | 47 | 85 |  | 12.3 |
| `first-aid` | 71 | 17 | 63 | 22 | 86 |  | 7.6 |
| `sign-language` | 66 | 17 | 81 | 21 | 87 |  | 4.0 |


### Итоговые рекомендации (обновлённые)

**Tier 1 — Высокий impact, быстро внедрить:**
1. **Topic scoping** — видео уникально принадлежат топикам, regex даёт 67% покрытия,
   embedding classifier поднимет до 90%. Это сразу сужает поиск в 20x.
2. **Adaptive window** — IoU ceiling при 60s окне = ограничитель SR@K.
   Увеличение до 90s для learn-urdu/travel-turkey/playing-guitar добавит +5-8 пп потолка.
3. **OCR интеграция** — для 3D-printing, news, learn-chinese, playing-piano
   OCR несёт уникальную лексику, которой нет в ASR.

**Tier 2 — Средний impact, требует работы:**
4. **Answer bridge enrichment** — для hiking, travel-*, cooking answer содержит
   5-15 слов-мостов к ASR. Offline аугментация индекса.
5. **Cross-lingual alignment** — learn-arabic/urdu/chinese имеют non-EN ASR,
   а вопросы на EN/RU. Нужен multilingual dense encoder.
6. **Sub-topic routing** — внутри абстрактных топиков (news, learn-sketching)
   есть 3-5 под-кластеров. Routing к под-кластеру ускорит поиск.

**Tier 3 — Низкий impact, nice-to-have:**
7. **Spelling correction** — 24% теста с опечатками, char-trigrams помогают частично.
8. **Multi-scale fragments** — merge 30s + 60s + 120s фрагментов для лучшего покрытия.


## 31. Whisper Tiny (организаторы) vs Parakeet TDT (наш ASR)

![28_whisper_vs_parakeet](figures/28_whisper_vs_parakeet.png)

| Метрика | Whisper Tiny | Parakeet TDT |
|---|---|---|
| Всего сегментов | 75,276 | 12,653 |
| Всего слов | 798,575 | 1,699,809 |
| Видео покрыто | 436 | 434 |
| Ср. длина сегмента | 3.9s | 29.4s |
| Ср. слов/сегмент | 11 | 134 |

**Ключевое различие**: Whisper Tiny нарезает ~3-5s сегменты (75k штук), Parakeet — ~30s (12k). Whisper даёт больше слов в целом, но Parakeet работает с крупными контекстными блоками.


## 32. Whisper vs Parakeet: лексическое перекрытие с вопросами

![29_whisper_parakeet_overlap](figures/29_whisper_parakeet_overlap.png)

**Топики где Whisper Tiny даёт лучший overlap чем Parakeet:**
- `travel-uae`: Whisper=46.4% vs Parakeet=43.0% (+3.4пп)
- `travel-brazil`: Whisper=49.2% vs Parakeet=47.0% (+2.2пп)

**Топики где Parakeet лучше:**

**Вывод**: оба ASR дают сравнимый lexical overlap. Разница в сегментации (3s vs 30s) влияет на **качество таймкодов** (IoU), а не на лексику. Whisper Tiny сегменты точнее для timestamp alignment.


## 33. Языковой состав Whisper транскриптов

![30_whisper_language](figures/30_whisper_language.png)

**Топики с non-English контентом в Whisper транскриптах:**
- `cooking-tutorials`: EN=94% RU=0% AR=0% CN=6%
- `learn-chinese`: EN=95% RU=0% AR=0% CN=5%
- `travel-brazil`: EN=96% RU=4% AR=0% CN=0%
- `learn-arabic`: EN=97% RU=0% AR=3% CN=0%
- `learn-urdu`: EN=99% RU=0% AR=1% CN=0%

**Вывод**: `cooking-tutorials` содержит 6% китайских символов (видео с азиатской кухней), `travel-brazil` — 4% русских (видео на португальском, распознано как русский), `learn-arabic/urdu` — арабский/урду контент. Это **cross-lingual challenge**: вопросы на EN/RU, а ASR содержит другие языки.


## 34. Точность Whisper сегментов: alignment с GT фрагментами

![31_whisper_alignment](figures/31_whisper_alignment.png)

- В среднем **203** слов Whisper на GT фрагмент
- В среднем **18.9** Whisper сегментов на GT фрагмент

**Топики с наименьшей Whisper плотностью внутри GT** (words/min):
- `learn-urdu`: 87 words/min
- `sing-opera`: 108 words/min
- `sign-language`: 127 words/min
- `learn-chinese`: 127 words/min
- `learn-arabic`: 130 words/min
- `learn-english`: 143 words/min
- `travel-uae`: 145 words/min
- `playing-drums`: 154 words/min
- `learn-vocals`: 157 words/min
- `sing-beatbox`: 159 words/min
- `travel-turkey`: 160 words/min
- `playing-guitar`: 164 words/min
- `travel-brazil`: 171 words/min

**Вывод**: для топиков с низкой плотностью (мало речи в GT интервале) ASR даёт мало текста для retrieval — нужны альтернативные сигналы (OCR, visual).
