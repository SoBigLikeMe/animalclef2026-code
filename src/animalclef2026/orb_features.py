from __future__ import annotations

import pickle
from pathlib import Path
from typing import Sequence

import numpy as np


def orb_match_score(desc_a: np.ndarray | None, desc_b: np.ndarray | None) -> float:
    """Compute the ORB local score used by the Salamander edge features."""
    if desc_a is None or desc_b is None:
        return 0.0
    if len(desc_a) == 0 or len(desc_b) == 0:
        return 0.0

    import cv2

    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    try:
        raw = matcher.knnMatch(desc_a, desc_b, k=2)
    except cv2.error:
        return 0.0

    good = 0
    for pair in raw:
        if len(pair) < 2:
            continue
        m, n = pair
        if m.distance < 0.75 * n.distance:
            good += 1

    denom = max(1, min(len(desc_a), len(desc_b)))
    relative = good / denom
    absolute = min(good / 50.0, 1.0)
    return float(0.5 * relative + 0.5 * absolute)


def extract_orb_descriptor(image_path: str | Path, *, nfeatures: int = 600) -> np.ndarray | None:
    import cv2

    img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    orb = cv2.ORB_create(nfeatures=nfeatures)
    _keypoints, desc = orb.detectAndCompute(img, None)
    return desc


def build_orb_cache(
    image_paths: Sequence[str | Path],
    output_path: str | Path,
    *,
    nfeatures: int = 600,
) -> list[np.ndarray | None]:
    descs = [extract_orb_descriptor(path, nfeatures=nfeatures) for path in image_paths]
    save_orb_cache(descs, output_path)
    return descs


def save_orb_cache(descs: Sequence[np.ndarray | None], path: str | Path) -> None:
    with open(path, "wb") as f:
        pickle.dump(list(descs), f, protocol=pickle.HIGHEST_PROTOCOL)


def load_orb_cache(path: str | Path) -> list[np.ndarray | None]:
    with open(path, "rb") as f:
        return pickle.load(f)

