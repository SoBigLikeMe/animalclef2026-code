from __future__ import annotations

import numpy as np
import pandas as pd

from .io import update_submission_for_dataset
from .utils import agglomerative_from_similarity, cluster_stats, cosine_similarity


def texas_similarity(
    mega_features: np.ndarray,
    general_features: np.ndarray,
    mega_weight: float = 0.85,
) -> np.ndarray:
    """Fuse MegaDescriptor and general-ReID cosine similarities for Texas."""
    if len(mega_features) != len(general_features):
        raise ValueError("MegaDescriptor and general-ReID features must have the same number of rows")
    general_weight = 1.0 - mega_weight
    return mega_weight * cosine_similarity(mega_features) + general_weight * cosine_similarity(general_features)


def cluster_texas(
    mega_features: np.ndarray,
    general_features: np.ndarray,
    *,
    mega_weight: float = 0.85,
    distance_threshold: float = 0.27,
) -> np.ndarray:
    sim = texas_similarity(mega_features, general_features, mega_weight=mega_weight)
    return agglomerative_from_similarity(sim, distance_threshold=distance_threshold)


def make_texas_submission(
    base_submission: pd.DataFrame,
    test_metadata: pd.DataFrame,
    texas_metadata: pd.DataFrame,
    mega_features: np.ndarray,
    general_features: np.ndarray,
    *,
    mega_weight: float = 0.85,
    distance_threshold: float = 0.27,
    dataset_name: str = "TexasHornedLizards",
) -> tuple[pd.DataFrame, dict[str, int | float]]:
    labels = cluster_texas(
        mega_features,
        general_features,
        mega_weight=mega_weight,
        distance_threshold=distance_threshold,
    )
    out = update_submission_for_dataset(
        base_submission,
        test_metadata,
        dataset_name,
        texas_metadata["image_id"].values,
        labels,
    )
    stats = cluster_stats(labels)
    stats.update(
        {
            "mega_weight": float(mega_weight),
            "general_weight": float(1.0 - mega_weight),
            "distance_threshold": float(distance_threshold),
        }
    )
    return out, stats

