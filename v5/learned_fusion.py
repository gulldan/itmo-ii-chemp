"""Lightweight learned fusion model for evidence-aware reranking."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import LogisticRegression


@dataclass
class LearnedFusionArtifacts:
    """Persisted lightweight model for evidence-aware candidate reranking.

    Attributes:
        model: Fitted pointwise classifier over candidate-level evidence features.
        feature_names: Ordered feature names expected by the classifier input matrix.
    """

    model: LogisticRegression
    feature_names: tuple[str, ...]


def fit_learned_fusion(
    feature_rows: list[dict[str, float]],
    labels: list[int],
    *,
    sample_weights: list[float] | None = None,
) -> LearnedFusionArtifacts | None:
    """Fit a lightweight learned fusion model on precomputed candidate features."""
    if not feature_rows or not labels or len(feature_rows) != len(labels):
        return None
    if len(set(labels)) < 2:
        return None

    feature_names = tuple(sorted(feature_rows[0].keys()))
    matrix = _feature_matrix(feature_rows, feature_names)
    model = LogisticRegression(max_iter=1_000, class_weight="balanced")
    model.fit(matrix, labels, sample_weight=sample_weights)
    return LearnedFusionArtifacts(model=model, feature_names=feature_names)


def predict_learned_fusion_scores(
    artifacts: LearnedFusionArtifacts | None,
    feature_rows: list[dict[str, float]],
) -> list[float]:
    """Return positive-class probabilities for feature rows."""
    if artifacts is None or not feature_rows:
        return []
    matrix = _feature_matrix(feature_rows, artifacts.feature_names)
    probabilities = artifacts.model.predict_proba(matrix)[:, 1]
    return [float(value) for value in probabilities]


def _feature_matrix(feature_rows: list[dict[str, float]], feature_names: tuple[str, ...]) -> np.ndarray:
    """Convert sparse feature dictionaries into a dense float32 matrix."""
    return np.asarray(
        [[float(row.get(name, 0.0)) for name in feature_names] for row in feature_rows],
        dtype=np.float32,
    )
