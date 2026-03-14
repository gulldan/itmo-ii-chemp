# V4.1: Problem Analysis and Dev Handoff

## 1) Purpose Of This Document

Этот файл нужен как handoff в разработку: что именно сломалось в `v4_1`, почему это случилось, и какие изменения делать в каком порядке.

Ключевой продуктовый фокус:

1. Правильно определять **серию**.
2. `top-1` для серии - **желательная** метрика.
3. `top-3` для серии - **обязательный минимум**.

## 2) Current Metrics (Fact Base)

Сравнение на одном и том же benchmark (`retrieval_benchmark/scene_benchmark.json`):

| Variant | episode_hit@1 | episode_hit@3 | scene_recall@3 | scene_recall@5 | scene_mrr | scene_map |
|---|---:|---:|---:|---:|---:|---:|
| `v4` baseline | 0.750 | 0.833 | 0.417 | 0.667 | 0.408 | 0.338 |
| `v4_1` with appearance | 0.500 | 0.833 | 0.250 | 0.333 | 0.200 | 0.200 |
| `v4_1` without appearance | 0.500 | 0.750 | 0.083 | 0.250 | 0.132 | 0.094 |

Вывод из метрик:

1. По обязательному минимуму (`episode_hit@3`) вариант `with appearance` держится на уровне baseline.
2. По желаемому `episode_hit@1` оба варианта хуже baseline (`0.50` vs `0.75`).
3. Scene-level качество в `v4_1` заметно ниже `v4`, особенно для `scene_recall@3`, `scene_mrr`, `scene_map`.

## 3) Structural Diagnostics (Why Ranking Degraded)

Размер retrieval-юнитов отличается радикально:

| Index | Units | Avg duration, sec | Median, sec | P90, sec | Max, sec |
|---|---:|---:|---:|---:|---:|
| `v4` scenes | 1253 | 9.021 | 7.320 | 14.240 | 45.000 |
| `v4_1` scenes (with appearance) | 126 | 89.705 | 53.880 | 201.119 | 1016.920 |
| `v4_1` scenes (without appearance) | 355 | 31.839 | 24.120 | 57.320 | 228.240 |

Главная проблема: в `v4_1` сцены часто становятся слишком длинными, особенно с appearance-каналом. Для moment-level поиска это приводит к потере точности.

## 4) Root Cause Analysis

### 4.1 Over-merge during grouping

Соседние шоты слишком часто склеиваются в одну группу. В итоге coarse retrieval ищет по слишком широким временным блокам.

### 4.2 No hard duration cap

При `scene_group_max_duration_sec = None` merge-цепочки тянутся на минуты.

### 4.3 Stage-1 bottleneck in staged retrieval

Текущий pipeline: `scene search -> supporting shots inside scene`.  
Если Stage-1 не попал в правильную группу, Stage-2 уже не может спасти scene метрики.

### 4.4 Long-group multivector side effect

У длинных групп больше multivector-элементов, растет шанс случайного `MAX_SIM` с нерелевантным фрагментом.

## 5) Is The Idea Itself Valid?

Да, staged retrieval остается рабочей идеей:

1. Хорошо масштабируется для больших индексов.
2. Дает полезный объяснимый контекст (`supporting_shots`) для RAG/UI.

Но только при контроле размеров scene groups.  
Без контроля длины групп coarse-stage начинает шуметь и тянет вниз итоговый ranking.

## 6) Implementation Plan (Priority Order)

### Phase A - Conservative Grouping (first and mandatory)

Цель: перестать производить гигантские группы.

1. Включить hard cap: `scene_group_max_duration_sec = 30` (дальше проверять `20/30/45`).
2. Ужесточить merge: `scene_merge_min_votes = 3` при наличии 3 каналов.
3. Добавить fail-safe на continuity: запрещать merge, если одновременно низкие `sim_asr` и `sim_mm`.
4. Временно отключить `scene_postmerge_singleton_fix`, чтобы не размывать границы.
5. Добавить логирование распределения длительностей групп в конце индексации.

### Phase B - Make Retrieval Less Fragile

Цель: убрать полную зависимость от coarse-stage.

1. Считать кандидатов параллельно по `scene_groups` и глобальным `shots`.
2. Смешивать через RRF/weighted fusion.
3. Использовать `scene_groups` как структурный приор, а не как жесткий фильтр-контейнер.

### Phase C - Threshold Calibration

Цель: стабилизировать границы между сериями/эпизодами.

1. Калибровать пороги merge на валидации по `episode_hit@1/@3` и `scene_recall@3`.
2. Контролировать `% groups > 60s`.
3. Контролировать `% groups > 120s`.
4. Контролировать p90/p95 длительности групп.
5. Контролировать число групп на эпизод.

## 7) Definition Of Done

### Required (must pass)

1. `episode_hit@3 >= 0.833` (не хуже `v4` baseline).
2. `scene_recall@3 >= 0.417` (не хуже `v4` baseline).
3. Нет экстремальных групп длительностью 5-15 минут.

### Desired (target quality)

1. `episode_hit@1 >= 0.75` (вернуться к baseline `v4`).
2. `scene_mrr >= 0.408`.
3. `scene_map >= 0.338`.
4. Сохранен staged output: `scene + supporting_shots`.

## 8) Concrete Tasks For Development

1. `v4_1/config.py`: задать консервативные дефолты (`max_duration`, `min_votes`, singleton policy).
2. `v4_1/grouping.py`: добавить hard-stop merge по времени и continuity guard.
3. `v4_1/index.py`: добавить гибридный retrieval (`scene + global shots`) и controlled fusion.
4. `retrieval_benchmark/v4_1/eval.ipynb`: добавить явный блок сравнения `top-1/top-3` как primary report.
5. `retrieval_benchmark/v4_1/results_summary.json`: сохранять отдельные KPI-блоки `required` и `desired`.

## 9) Recommended Experiment Sequence

1. Run-1: только hard cap (`30s`) + без singleton smoothing.
2. Run-2: Run-1 + stricter voting (`min_votes=3`) + continuity guard.
3. Run-3: Run-2 + hybrid retrieval (`scene + global shots` fusion).
4. Сравнить каждый run c `v4` на том же benchmark и принять решение по DoD выше.

## 10) Final Decision Rule

Если после Run-2 и Run-3:

1. `episode_hit@3` не держится на baseline,
2. `episode_hit@1` не растет,
3. scene-level метрики остаются существенно ниже `v4`,

то текущую merge-логику нужно считать неподходящей для production, и переходить к более мягкой иерархической схеме, где shot-уровень всегда участвует в финальном ранжировании.

## 11) Artifacts To Reproduce And Validate

1. `retrieval_benchmark/v4/results.json` - baseline метрики `v4`.
2. `retrieval_benchmark/v4_1/results_summary.json` - итог сравнения `with/without appearance`.
3. `retrieval_benchmark/v4_1/results_with_appearance_encoder.json` - детальные query-level результаты.
4. `retrieval_benchmark/v4_1/results_without_appearance_encoder.json` - детальные query-level результаты.
5. `output/retrieval_benchmark/v4/index_all_episodes.pkl` - baseline индекс.
6. `output/retrieval_benchmark/v4_1/with_appearance_encoder/index_all_episodes.pkl` - индекс варианта с appearance.
7. `output/retrieval_benchmark/v4_1/without_appearance_encoder/index_all_episodes.pkl` - индекс варианта без appearance.
