# Video RAG

Прототип Video RAG для онлайн-кинотеатра — семантический поиск сцен в видео по текстовому запросу на любом языке.

[Master Hackathon ML 2026 — кейс OKKO](https://event.cu.ru/master-hackathon-ml2026)

## Проблема

Пользователи стримингов ищут не по названиям, а по содержанию: забытые сцены, сюжетные линии, мотивы персонажей. Традиционный поиск по метаданным с этим не справляется.

## Решение

Video RAG: видео разбивается на сцены, каждая сцена индексируется по трём каналам (текст диалогов, визуал кадров, ключевые слова), поиск через hybrid retrieval с RRF fusion.

## Быстрый старт

```bash
uv sync
uv run python -m v1.web --video path/to/video.mp4
# http://localhost:7860
```

## Версии

- **v1** — scene-level hybrid retrieval (e5 + SigLIP2 + BM25 → Qdrant → RRF). [Документация](docs/v1.md)
- **v2** — multimodal reranking + RAG answers (Qwen3-VL-Embedding + Reranker + LLM). [Документация](docs/v2.md)
- **v3** — multivector MaxSim (все кадры сцены, ColBERT-style late interaction). [Документация](docs/v3.md)
- **v4** — v3 retrieval + lazy models + local vLLM-backed RAG. [Документация](docs/v4.md)
- **v4_1** — scene-first staged retrieval (`scene -> supporting shots`) + shot grouping в scene groups. [Документация](docs/v4_1.md)

## Стек

uv, ruff, ty | PySceneDetect, GigaAM v3, Silero VAD, e5-large-instruct, SigLIP2, Qwen3-VL-Embedding, Qwen3-VL-Reranker, Qdrant (multivector MaxSim), Gradio

## Документация

- [V1 — архитектура, пайплайн, запуск](docs/v1.md)
- [V2 — multimodal reranking, RAG, evaluation](docs/v2.md)
- [V3 — multivector MaxSim, all keyframes](docs/v3.md)
- [V4 — local vLLM RAG, lazy loading, Kaggle-friendly retrieval](docs/v4.md)
- [V4.1 — scene grouping + staged retrieval](docs/v4_1.md)

## Roadmap

- **Done:** scene cutting, GigaAM v3 + Silero VAD v6, OCR, 3-channel hybrid (BM25 + e5 + SigLIP), RRF
- **Done:** Qwen3-VL-Reranker-2B top-20, Qwen3-VL-Embedding-2B, RAG answers (Qwen3.5-4B), MomentSeeker eval
- **Done:** multivector MaxSim (ColBERT-style, все кадры сцены)
- **Done:** v4 lazy serving + vLLM RAG backend
- **Done:** v4_1 scene grouping + staged retrieval (`scene -> supporting shots`)
- **Prod:** hot/cold tier, scalar quantization 4x, user-defined dims, A/B
