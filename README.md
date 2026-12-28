**English** · [Русский](README.ru.md)

# Okko · Scene search

You remember a man spreading his arms on a ship and shouting “I’m the king of the world!” but can’t recall the film. Describe the scene in English or Russian to find the title and the moment to jump to.

![The Russian demo search shows four scenes. Titanic at 00:42:18 comes first, followed by The Shawshank Redemption at 01:55:40.](docs/preview/scene-search.png)

**The ship makes the difference.** In the demo, *Titanic* comes first at `00:42:18`. In the second match, *The Shawshank Redemption*, a man strikes the same pose in the rain.

The demo uses four preset matches with scripted scores and timestamps. The search engine we built for the [Okko challenge at Master Hackathon ML 2026](https://event.cu.ru/master-hackathon-ml2026) returns **five ranked clips** with start and end times. We evaluated it on a separate collection.

[Watch the interface demo · WebM](presentation/itmo-okko-demo.webm) · [Final slides · PDF, Russian](presentation/pres_last.pdf) · [Figma slides](https://www.figma.com/slides/8wj4mcow2tMVhW2Xe0rPCC/ii_itmo_hack?node-id=47-388)

## Try the interface without a GPU

The [React demo](demo/README.md) plays [scripted searches](demo/src/components/OkkoAISearch.tsx) using bundled video previews. It runs independently of the Python index. From the repository root, use Bun to start the demo.

```bash
cd demo
bun install
bun run dev
```

Open [localhost:8080](http://localhost:8080), click search and hover over a result to preview the scene. The interface uses Russian examples.

## How the search engine works

The main implementation is [v5](v5/). Speech recognition runs ahead of time with Parakeet TDT for English and GigaAM for Russian. A separate pass reads on-screen text. The index stores Qwen3-Embedding-4B vectors for overlapping 60-second windows with a 20-second stride.

At query time, the full configuration combines semantic and word matches with on-screen text, topic relevance and similar questions from the training set. It merges candidates and removes duplicates before selecting the top five.

| Evaluation | Team's reported result |
| --- | ---: |
| Early baseline on the competition leaderboard | 0.15250 |
| Qwen3-Embedding-4B, vector search only, leaderboard | 0.39552 |
| Combined search, leaderboard | **0.42569** |
| Separate local evaluation, FinalScore | 0.429 |

A full local evaluation took about 210 seconds for 1,892 training queries. The local score comes from a separate run. See the [experiment log](docs/architecture.md#результаты-и-эксперименты) for the individual submissions and their settings.

Maksim Kleshchenok added [a Qwen3 reranker and tests](https://github.com/gulldan/itmo-ii-chemp/commit/119fb301d10693baf690d0062dc4d2231c037db0) to the video search code. The reranker scores how closely each candidate clip matches the query.

## Run a real query

Use Python 3.12+, uv and a CUDA GPU for the documented Qwen configuration. The competition videos, prepared transcripts, model weights and built index are **not included**. With access to the data, follow the [indexing instructions](docs/v5.md) and build `output/index.pkl` locally. Only load indexes you trust.

From the repository root, install dependencies and inspect the indexing options.

```bash
uv sync
uv run python -m v5.cli index --help
```

Once the index is ready, run a single search.

```bash
uv run python -m v5.cli search --index output/index.pkl --top-k 5 --query "парень раскинул руки на корабле"
```

The [command-line tool](v5/cli.py) prints the file, interval and score for each match. The [technical guide](docs/v5.md) lists additional inputs for full evaluation and submission, including training questions and recognized on-screen text. The [dataset analysis](eda/REPORT.md) and [earlier experiments](docs/) are in Russian.

**Team «Ленивые Голубцы»** — Dmitry Chekushkin, Roman Gromov, Zakhar Yaroslavtsev, Karina Maronova, Maksim Kleshchenok and Rustam Sakhabutdinov.
