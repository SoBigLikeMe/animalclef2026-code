from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

from .utils import l2_normalize


def canonical_image_id(value: object) -> str:
    """Normalize image ids across CSV readers that may cast ints to floats."""
    if pd.isna(value):
        return ""
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)) and float(value).is_integer():
        return str(int(value))
    text = str(value).strip()
    try:
        as_float = float(text)
    except ValueError:
        return text
    if as_float.is_integer() and text.replace(".", "", 1).replace("-", "", 1).isdigit():
        return str(int(as_float))
    return text


def read_csv(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(path)


def load_features(path: str | Path, normalize: bool = True) -> np.ndarray:
    x = np.load(path).astype(np.float32)
    return l2_normalize(x) if normalize else x


def require_columns(df: pd.DataFrame, columns: Iterable[str], name: str) -> None:
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(f"{name} is missing required columns: {missing}")


def assert_submission_metadata_alignment(submission: pd.DataFrame, metadata: pd.DataFrame) -> None:
    require_columns(submission, ["image_id"], "submission")
    require_columns(metadata, ["image_id"], "metadata")
    if len(submission) != len(metadata):
        raise ValueError(f"Length mismatch: submission={len(submission)} metadata={len(metadata)}")
    sub_ids = submission["image_id"].map(canonical_image_id)
    meta_ids = metadata["image_id"].map(canonical_image_id)
    if not sub_ids.equals(meta_ids):
        raise ValueError("submission and metadata image_id order is not aligned")


def dataset_subset(metadata: pd.DataFrame, dataset_name: str) -> pd.DataFrame:
    require_columns(metadata, ["image_id", "dataset"], "metadata")
    return metadata.loc[metadata["dataset"] == dataset_name].reset_index(drop=True)


def align_features_by_image_id(
    features: np.ndarray,
    feature_metadata: pd.DataFrame | None,
    target_metadata: pd.DataFrame,
    *,
    feature_name: str = "features",
) -> np.ndarray:
    """Align feature rows to target_metadata.

    If feature_metadata is omitted, features must already be in target order.
    """
    if feature_metadata is None:
        if len(features) != len(target_metadata):
            raise ValueError(
                f"{feature_name} has {len(features)} rows but target metadata has "
                f"{len(target_metadata)} rows. Provide feature metadata for alignment."
            )
        return features

    require_columns(feature_metadata, ["image_id"], "feature_metadata")
    require_columns(target_metadata, ["image_id"], "target_metadata")

    fm = feature_metadata[["image_id"]].copy().reset_index(drop=True)
    fm["image_id"] = fm["image_id"].map(canonical_image_id)
    fm["_feature_idx"] = np.arange(len(fm))
    tm = target_metadata[["image_id"]].copy().reset_index(drop=True)
    tm["image_id"] = tm["image_id"].map(canonical_image_id)
    tm["_target_idx"] = np.arange(len(tm))
    merged = tm.merge(fm, on="image_id", how="left", validate="one_to_one")

    if merged["_feature_idx"].isna().any():
        missing = merged.loc[merged["_feature_idx"].isna(), "image_id"].head(10).tolist()
        raise ValueError(f"{feature_name} is missing target image_ids, for example: {missing}")

    idx = merged["_feature_idx"].astype(int).values
    return features[idx]


def load_aligned_features(
    feature_path: str | Path,
    target_metadata: pd.DataFrame,
    feature_metadata_path: str | Path | None = None,
    *,
    feature_name: str = "features",
    normalize: bool = True,
) -> np.ndarray:
    features = load_features(feature_path, normalize=normalize)
    feature_metadata = pd.read_csv(feature_metadata_path) if feature_metadata_path else None
    return align_features_by_image_id(
        features,
        feature_metadata,
        target_metadata,
        feature_name=feature_name,
    )


def update_submission_for_dataset(
    base_submission: pd.DataFrame,
    test_metadata: pd.DataFrame,
    dataset_name: str,
    image_ids: Sequence[int | str],
    labels: Sequence[int],
    *,
    prefix: str | None = None,
) -> pd.DataFrame:
    """Replace one dataset's clusters in a submission."""
    assert_submission_metadata_alignment(base_submission, test_metadata)
    out = base_submission.copy()
    prefix = prefix or f"cluster_{dataset_name}"

    labels = list(labels)
    image_ids = [canonical_image_id(x) for x in image_ids]
    if len(image_ids) != len(labels):
        raise ValueError("image_ids and labels must have the same length")

    mapping = {img_id: f"{prefix}_{int(label)}" for img_id, label in zip(image_ids, labels)}
    mask = test_metadata["dataset"].eq(dataset_name)
    target_ids = test_metadata.loc[mask, "image_id"].map(canonical_image_id)

    missing = sorted(set(target_ids) - set(mapping))
    if missing:
        raise ValueError(f"No labels provided for {len(missing)} {dataset_name} rows; first={missing[:5]}")

    out.loc[mask, "cluster"] = target_ids.map(mapping).values
    return out


def factorize_clusters(clusters: Sequence[str]) -> np.ndarray:
    labels, _uniques = pd.factorize(pd.Series(clusters).astype(str), sort=True)
    return labels.astype(int)
