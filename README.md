# Video Retrieval для OKKO

Система семантического поиска по видеоконтенту для онлайн-кинотеатра OKKO.
По текстовому запросу на русском или английском языке система находит 5 наиболее релевантных видеофрагментов с точными таймкодами.

Решение создано в рамках [Master Hackathon ML 2026 — кейс OKKO](https://event.cu.ru/master-hackathon-ml2026).

## Команда — Ленивые Голубцы

| Участник |
|---|
| Дмитрий Чекушкин |
| Роман Громов |
| Захар Ярославцев |
| Карина Маронова |

## Результат

**Лучший score на leaderboard: 0.42569**

- 1892 запроса обработаны за 210 секунд в режиме полного качества
- Инференс полностью локальный, без обращения к внешним API
- Доступен быстрый fallback-режим: менее 1 секунды на запрос (leaderboard 0.39552)

## Как работает система

```mermaid
flowchart LR
    A[Видео] --> B[Распознавание речи]
    A --> B2[Распознавание текста на экране]
    B --> C[Нарезка на фрагменты]
    C --> D[Векторная индексация]
    D --> E[Многоканальный поиск]
    B2 --> E
    E --> F[Top-5 фрагментов]
```

Работа системы разделена на два этапа.

**Предобработка (выполняется один раз заранее):**

1. Аудиодорожки видео преобразуются в текст моделями распознавания речи — Parakeet TDT для английского языка, GigaAM v3 для русского
2. С видеокадров считывается текст, отображаемый на экране (субтитры, надписи, титры)
3. Полученные транскрипты разбиваются на фрагменты длиной 60 секунд с шагом 20 секунд
4. Каждый фрагмент кодируется в числовой вектор моделью Qwen3-Embedding-4B

**Поиск:**

1. Текстовый запрос кодируется в вектор моделью Qwen3-Embedding-4B
2. Запускается параллельный поиск по нескольким каналам: семантический (по смыслу), лексический (по совпадению слов), по тематике видео и по экранному тексту
3. Результаты каналов объединяются, дубликаты из одного видео удаляются
4. Возвращаются 5 лучших фрагментов с таймкодами

Подробное описание архитектуры и каждого компонента: [docs/architecture.md](docs/architecture.md).

## Материалы

| Материал | Описание |
|---|---|
| [Презентация (Figma)](https://www.figma.com/slides/8wj4mcow2tMVhW2Xe0rPCC/ii_itmo_hack?node-id=47-388) | Финальная презентация проекта |
| [Видео-демо](presentation/itmo-okko-demo.webm) | Демонстрация работы интерфейса поиска |
| [Интерактивное демо](demo/) | Веб-интерфейс в стиле okko.tv ([инструкция запуска](demo/README.md)) |
| [Исследование данных (EDA)](eda/REPORT.md) | Анализ датасета: 27 тематик, 4466 фрагментов, статистика и рекомендации |
| [Техническая документация](docs/v5.md) | Форматы данных, команды запуска, конфигурации |
| [Архитектура и эксперименты](docs/architecture.md) | Подробное описание архитектуры, карта компонентов, журнал экспериментов |
| [История версий v1–v4](docs/) | Документация предыдущих итераций разработки |

## История результатов

Система прошла 5 итераций разработки. Прогресс по leaderboard:

| Конфигурация | Leaderboard |
|---|---|
| Qwen3-Embedding-4B + Parakeet v3 + vLLM + memory + OCR + lexical | **0.42569** |
| Qwen3-Embedding-4B + Parakeet v3 + vLLM | 0.39552 |
| Qwen3-Embedding-0.6B + Parakeet v3 | 0.36124 |
| multilingual-e5 + fixed windows 60s | 0.26580 |
| Ранний baseline | 0.15250 |

Полная таблица с локальными метриками и анализом экспериментов: [docs/architecture.md](docs/architecture.md#результаты-и-эксперименты).

Локальный следующий refactor-probe поверх текущего best:

- `field-aware memory + standalone topic router + topic-gated OCR + memory evidence for CE`
- `FinalScore = 0.42847075405214935`
- `eval retrieval done = 300.96s` на `1892` train queries
- одноразовая пересборка richer memory artifacts поверх старого индекса: `176.80s`
- это небольшой внутрисемейный прирост над текущим best-контуром (`0.42715 -> 0.42847`), но LB для этого refactor-прогона ещё не зафиксирован

Следующий retrieval-batch уже внедрён в код, но ещё не промерен:

- `near-duplicate fast-path + stronger travel entity guard`
- `RU->EN dual-query + answer-bridge enrichment через memory`
- `evidence-aware secondary rerank + optional learned fusion`
- `segment-aware rerank inside top routed videos`
- `bucket-aware memory/OCR/topic weighting`

## Быстрый старт

```bash
# Установка зависимостей
uv sync

# Построение индекса (требуется GPU)
uv run python -m v5.cli index \
  --corpus-root dataset/video-rag \
  --prepared-transcripts dataset/audio_text_segments.parquet \
  --transcript-strategy manifest \
  --fragment-generation-strategy fixed_windows \
  --retrieval-backend dense_flat \
  --text-model-name output/models/Qwen3-Embedding-4B \
  --text-encoder-backend vllm \
  --trust-remote-code \
  --text-batch-size 1 \
  --text-max-seq-length 512 \
  --text-device cuda \
  --vllm-gpu-memory-utilization 0.70 \
  --index output/index.pkl

# Поиск
uv run python -m v5.cli search \
  --index output/index.pkl \
  --query "парень раскинул руки на корабле"

# Генерация submission
uv run python -m v5.cli submit \
  --index output/index.pkl \
  --queries dataset/video-rag/test/test.csv \
  --output output/submission.csv
```

Подробные инструкции и альтернативные конфигурации: [docs/v5.md](docs/v5.md).

## Стек технологий

| Область | Технологии |
|---|---|
| ML-модели | Qwen3-Embedding-4B, GigaAM v3, Parakeet TDT 0.6B, multilingual-e5 |
| Инфраструктура | Python 3.12, vLLM, PyTorch, sentence-transformers, sherpa-onnx |
| Демо | React 18, TypeScript, Vite 8, Tailwind CSS |
| Инструменты | uv, ruff, ty, pytest |

## Структура репозитория

```
v5/                 — основной код системы (production)
demo/               — интерактивное веб-демо
presentation/       — презентация и видео-демо
docs/               — техническая документация
eda/                — исследование данных
dataset/            — данные (видео, аудио, транскрипты)
tests/              — тесты
v1/, v2/, v3/, v4/  — предыдущие итерации (архив)
```
