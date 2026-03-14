"""Build submission.csv from pre-computed OCR embeddings with fuzzy dedup."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pandas as pd
from loguru import logger

from v5.text_encoder import TextEncoder

# ---------------------------------------------------------------------------
# Levenshtein ratio (no external dep)
# ---------------------------------------------------------------------------


def _levenshtein_ratio(s1: str, s2: str) -> float:
    if s1 == s2:
        return 1.0
    len1, len2 = len(s1), len(s2)
    if len1 == 0 or len2 == 0:
        return 0.0
    max_len = max(len1, len2)
    if abs(len1 - len2) / max_len > 0.4:
        return 0.0
    prev = list(range(len2 + 1))
    for i in range(1, len1 + 1):
        curr = [i] + [0] * len2
        for j in range(1, len2 + 1):
            cost = 0 if s1[i - 1] == s2[j - 1] else 1
            curr[j] = min(curr[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost)
        prev = curr
    return 1.0 - prev[len2] / max_len


# ---------------------------------------------------------------------------
# Fuzzy dedup: merge consecutive similar segments
# ---------------------------------------------------------------------------


def fuzzy_dedup(df: pd.DataFrame, threshold: float = 0.75) -> pd.DataFrame:
    """Merge consecutive segments in the same video when text is similar.

    For each merged group:
      - start_ms = min, end_ms = max
      - text = longest variant (least OCR noise)
      - embedding = mean of member embeddings (renormalized)
    """
    merged_rows: list[dict] = []

    for vid, group in df.sort_values(["video_id", "start_ms"]).groupby("video_id"):
        texts = group["text"].to_numpy()
        starts = group["start_ms"].to_numpy()
        ends = group["end_ms"].to_numpy()
        embeds = group["embedding"].to_numpy()

        # Build runs of similar consecutive segments
        run_start = 0
        for i in range(1, len(texts)):
            sim = _levenshtein_ratio(str(texts[i]), str(texts[i - 1]))
            if sim >= threshold:
                continue
            # Close current run [run_start..i-1]
            merged_rows.append(_merge_run(vid, texts, starts, ends, embeds, run_start, i))
            run_start = i
        # Last run
        merged_rows.append(_merge_run(vid, texts, starts, ends, embeds, run_start, len(texts)))

    result = pd.DataFrame(merged_rows)
    logger.info(
        "Fuzzy dedup: {} -> {} segments ({:.1f}% reduction, threshold={})",
        len(df),
        len(result),
        (1 - len(result) / len(df)) * 100,
        threshold,
    )
    return result


def _merge_run(
    vid: str,
    texts: np.ndarray,
    starts: np.ndarray,
    ends: np.ndarray,
    embeds: np.ndarray,
    i: int,
    j: int,
) -> dict:
    """Merge segments [i..j) into one row."""
    run_texts = texts[i:j]
    run_embeds = np.stack(embeds[i:j]).astype(np.float32)

    # Pick the longest text as representative (usually least noisy)
    best_idx = max(range(len(run_texts)), key=lambda k: len(str(run_texts[k])))
    representative_text = str(run_texts[best_idx])

    # Average embeddings and renormalize
    avg_emb = run_embeds.mean(axis=0)
    norm = np.linalg.norm(avg_emb)
    if norm > 1e-8:
        avg_emb = avg_emb / norm

    return {
        "video_id": vid,
        "start_ms": int(starts[i]),
        "end_ms": int(ends[j - 1]),
        "text": representative_text,
        "embedding": avg_emb,
        "segment_count": j - i,
    }


# ---------------------------------------------------------------------------
# Load / search / submission
# ---------------------------------------------------------------------------


def load_ocr_embeddings(parquet_path: str) -> pd.DataFrame:
    df = pd.read_parquet(parquet_path)
    logger.info("Loaded {} OCR segments from {} videos", len(df), df["video_id"].nunique())
    return df


def load_test_queries(query_path: str) -> list[dict[str, str]]:
    queries = []
    with open(query_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            queries.append({"query_id": row["query_id"], "question": row["question"]})
    logger.info("Loaded {} test queries", len(queries))
    return queries


def build_embedding_matrix(df: pd.DataFrame) -> np.ndarray:
    embeddings = np.stack(df["embedding"].values).astype(np.float32)
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-8)
    return embeddings / norms


def search_top_k(
    query_vector: np.ndarray,
    embeddings: np.ndarray,
    df: pd.DataFrame,
    top_k: int = 5,
    max_per_video: int = 2,
) -> list[dict[str, object]]:
    """Find top-k diverse results for one query. Always returns exactly top_k."""
    scores = embeddings @ query_vector
    candidate_count = min(len(scores), top_k * 50)
    top_indices = np.argpartition(scores, -candidate_count)[-candidate_count:]
    top_indices = top_indices[np.argsort(scores[top_indices])[::-1]]

    results: list[dict[str, object]] = []
    used_indices: set[int] = set()
    video_counts: dict[str, int] = {}

    for idx in top_indices:
        if len(results) >= top_k:
            break
        row = df.iloc[int(idx)]
        video_id = str(row["video_id"])

        if video_counts.get(video_id, 0) >= max_per_video:
            continue

        start_ms = int(row["start_ms"])
        end_ms = int(row["end_ms"])
        overlaps = False
        for existing in results:
            if existing["video_id"] != video_id:
                continue
            ex_start = int(existing["start_ms"])  # type: ignore[arg-type]
            ex_end = int(existing["end_ms"])  # type: ignore[arg-type]
            intersection = max(0, min(end_ms, ex_end) - max(start_ms, ex_start))
            union = max(end_ms, ex_end) - min(start_ms, ex_start)
            if union > 0 and intersection / union > 0.3:
                overlaps = True
                break
        if overlaps:
            continue

        video_counts[video_id] = video_counts.get(video_id, 0) + 1
        used_indices.add(int(idx))
        results.append(
            {
                "video_id": video_id,
                "start_ms": start_ms,
                "end_ms": end_ms,
                "score": float(scores[int(idx)]),
            }
        )

    # Backfill if diversity filtering left gaps
    if len(results) < top_k:
        for idx in top_indices:
            if len(results) >= top_k:
                break
            if int(idx) in used_indices:
                continue
            row = df.iloc[int(idx)]
            used_indices.add(int(idx))
            results.append(
                {
                    "video_id": str(row["video_id"]),
                    "start_ms": int(row["start_ms"]),
                    "end_ms": int(row["end_ms"]),
                    "score": float(scores[int(idx)]),
                }
            )

    return results


def build_submission(
    queries: list[dict[str, str]],
    df: pd.DataFrame,
    embeddings: np.ndarray,
    encoder: TextEncoder,
    top_k: int = 5,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for i, q in enumerate(queries):
        query_vector = encoder.encode_query(q["question"])
        hits = search_top_k(query_vector, embeddings, df, top_k=top_k)

        row: dict[str, object] = {"query_id": q["query_id"]}
        for rank in range(5):
            if rank < len(hits):
                hit = hits[rank]
                row[f"video_file_{rank + 1}"] = Path(str(hit["video_id"])).stem
                row[f"start_{rank + 1}"] = round(int(hit["start_ms"]) / 1000.0, 3)
                row[f"end_{rank + 1}"] = round(int(hit["end_ms"]) / 1000.0, 3)
            else:
                row[f"video_file_{rank + 1}"] = ""
                row[f"start_{rank + 1}"] = 0.0
                row[f"end_{rank + 1}"] = 0.0
        rows.append(row)
        if (i + 1) % 100 == 0:
            logger.info("Processed {}/{} queries", i + 1, len(queries))
    return rows


def write_submission(rows: list[dict[str, object]], output_path: str) -> None:
    fieldnames = ["query_id"]
    for i in range(1, 6):
        fieldnames.extend([f"video_file_{i}", f"start_{i}", f"end_{i}"])
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    parquet_path = "ocr_results.parquet"
    query_path = "dataset/video-rag/test/test.csv"
    output_path = "output/ocr_submission.csv"

    Path("output").mkdir(exist_ok=True)

    logger.info("Loading OCR results...")
    df_raw = load_ocr_embeddings(parquet_path)

    logger.info("Running fuzzy dedup...")
    df = fuzzy_dedup(df_raw, threshold=0.75)

    logger.info("Building embedding matrix...")
    embeddings = build_embedding_matrix(df)

    logger.info("Loading test queries...")
    queries = load_test_queries(query_path)

    logger.info("Initializing text encoder...")
    encoder = TextEncoder(
        model_name="intfloat/multilingual-e5-base",
        local_files_only=True,
        text_device="auto",
    )

    logger.info("Building submission...")
    rows = build_submission(queries, df, embeddings, encoder, top_k=5)

    write_submission(rows, output_path)
    logger.info("Done: {} rows -> {}", len(rows), output_path)
    print(f"Submission: {output_path} ({len(rows)} queries)")


if __name__ == "__main__":
    main()
