"""Standalone topic-router artifacts for the V5 query-time prior."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from v5.contracts import TrainQaExample, canonical_video_file, load_train_qa_examples

SAFE_TOPICS = frozenset(
    {
        "DIY",
        "learn-arabic",
        "learn-urdu",
        "news",
        "sing-beatbox",
        "sing-opera",
    }
)
OCR_HELPFUL_TOPICS = frozenset({"3D-printing", "learn-chinese", "news"})
OCR_HELPFUL_GROUPS = frozenset({"travel"})


@dataclass
class TopicRouterArtifacts:
    """Persisted topic-router state built from train QA.

    Attributes:
        vectorizer: TF-IDF query encoder used by the topic router.
        classifier: Logistic-regression topic classifier.
        labels: Ordered topic labels aligned with classifier probabilities.
        video_primary_topic: Dominant train topic for each canonical video id.
    """

    vectorizer: TfidfVectorizer
    classifier: LogisticRegression
    labels: tuple[str, ...]
    video_primary_topic: dict[str, str]


def build_topic_router_artifacts(ground_truth_path: str) -> TopicRouterArtifacts | None:
    """Train the standalone topic router on train QA.

    Args:
        ground_truth_path: Path to ``train_qa.csv``.

    Returns:
        Trained artifacts, or ``None`` when the dataset is empty.
    """
    examples = load_train_qa_examples(ground_truth_path)
    if not examples:
        return None

    deduped_examples = _dedupe_question_examples(examples)
    texts = [_topic_router_text(example) for example in deduped_examples]
    labels = [example.topic or "unknown" for example in deduped_examples]
    if not any(texts):
        return None

    vectorizer = TfidfVectorizer(max_features=10_000, ngram_range=(1, 2), sublinear_tf=True)
    matrix = vectorizer.fit_transform(texts)
    classifier = LogisticRegression(max_iter=1_000, C=1.0, solver="lbfgs")
    classifier.fit(matrix, labels)

    video_topics: dict[str, Counter[str]] = defaultdict(Counter)
    for example in examples:
        video_topics[canonical_video_file(example.video_file)][example.topic or "unknown"] += 1
    video_primary_topic = {
        video_id: topic_counts.most_common(1)[0][0] for video_id, topic_counts in video_topics.items() if topic_counts
    }
    return TopicRouterArtifacts(
        vectorizer=vectorizer,
        classifier=classifier,
        labels=tuple(classifier.classes_.tolist()),
        video_primary_topic=video_primary_topic,
    )


def predict_topic_distribution(
    artifacts: TopicRouterArtifacts | None,
    query: str,
    *,
    top_k: int = 2,
) -> list[tuple[str, float]]:
    """Return top-k topic predictions for one query.

    Args:
        artifacts: Trained router state.
        query: Original user query.
        top_k: Number of predictions to keep.

    Returns:
        Ranked ``(topic, probability)`` pairs.
    """
    if artifacts is None or not query.strip():
        return []

    encoded = artifacts.vectorizer.transform([query])
    probabilities = artifacts.classifier.predict_proba(encoded)[0]
    top_indices = np.argsort(probabilities)[::-1][: max(top_k, 1)]
    return [
        (artifacts.labels[int(index)], float(probabilities[int(index)]))
        for index in top_indices
        if float(probabilities[int(index)]) > 0.0
    ]


def topic_group(topic: str) -> str | None:
    """Map a fine-grained topic to a safe coarse group."""
    if topic.startswith("travel-"):
        return "travel"
    if topic.startswith("learn-"):
        return "learn"
    if topic.startswith("sing-"):
        return "sing"
    if topic.startswith("playing-"):
        return "playing"
    return None


def is_ocr_helpful_topic(topic: str) -> bool:
    """Return whether OCR is likely to help the predicted topic."""
    return topic in OCR_HELPFUL_TOPICS or topic_group(topic) in OCR_HELPFUL_GROUPS


def _dedupe_question_examples(examples: list[TrainQaExample]) -> list[TrainQaExample]:
    """Keep one representative row per question id for topic routing."""
    seen: set[str] = set()
    deduped: list[TrainQaExample] = []
    for example in examples:
        if example.question_id in seen:
            continue
        seen.add(example.question_id)
        deduped.append(example)
    return deduped


def _topic_router_text(example: TrainQaExample) -> str:
    """Build the multilingual query text used by the topic router."""
    parts: list[str] = []
    for value in (example.question_en, example.question_ru):
        cleaned = value.strip()
        if cleaned:
            parts.append(cleaned)
    return " ".join(parts)
