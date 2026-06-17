from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from .io import canonical_image_id, factorize_clusters, update_submission_for_dataset
from .orb_features import orb_match_score
from .utils import (
    build_rank_matrix,
    cluster_stats,
    constrained_union_find,
    cosine_similarity,
)


def build_candidate_pairs(sim_a: np.ndarray, sim_b: np.ndarray | None = None, *, topk: int = 40) -> list[tuple[int, int]]:
    """Build an undirected candidate-pair set from one or two top-k graphs."""
    sims = [np.asarray(sim_a)]
    if sim_b is not None:
        sims.append(np.asarray(sim_b))

    pairs: set[tuple[int, int]] = set()
    for sim in sims:
        n = sim.shape[0]
        k = min(topk + 1, n)
        order = np.argpartition(-sim, kth=k - 1, axis=1)[:, :k]
        for i in range(n):
            for j in order[i]:
                j = int(j)
                if i == j:
                    continue
                a, b = (i, j) if i < j else (j, i)
                pairs.add((a, b))
    return sorted(pairs)


def edge_features(
    i: int,
    j: int,
    sim_mega: np.ndarray,
    sim_proj: np.ndarray,
    rank_mega: np.ndarray,
    rank_proj: np.ndarray,
    orb_descs: Sequence[np.ndarray | None] | None = None,
) -> np.ndarray:
    mega = float(sim_mega[i, j])
    proj = float(sim_proj[i, j])
    local = float(orb_match_score(orb_descs[i], orb_descs[j])) if orb_descs is not None else 0.0

    rm_ij = int(rank_mega[i, j])
    rm_ji = int(rank_mega[j, i])
    rp_ij = int(rank_proj[i, j])
    rp_ji = int(rank_proj[j, i])

    rank_values = [rm_ij, rm_ji, rp_ij, rp_ji]
    min_rank = float(min(rank_values))
    max_rank = float(max(rank_values))
    mean_rank = float(np.mean(rank_values))

    return np.asarray(
        [
            mega,
            proj,
            local,
            mega * proj,
            mega * local,
            proj * local,
            min_rank,
            max_rank,
            mean_rank,
            float(rm_ij <= 5 and rm_ji <= 5),
            float(rp_ij <= 5 and rp_ji <= 5),
            float(rm_ij <= 10 and rm_ji <= 10),
            float(rp_ij <= 10 and rp_ji <= 10),
        ],
        dtype=np.float32,
    )


def build_edge_matrix(
    pairs: Sequence[tuple[int, int]],
    sim_mega: np.ndarray,
    sim_proj: np.ndarray,
    rank_mega: np.ndarray | None = None,
    rank_proj: np.ndarray | None = None,
    orb_descs: Sequence[np.ndarray | None] | None = None,
) -> np.ndarray:
    rank_mega = build_rank_matrix(sim_mega) if rank_mega is None else rank_mega
    rank_proj = build_rank_matrix(sim_proj) if rank_proj is None else rank_proj
    return np.asarray(
        [edge_features(i, j, sim_mega, sim_proj, rank_mega, rank_proj, orb_descs) for i, j in pairs],
        dtype=np.float32,
    )


def train_edge_classifier(
    train_pairs: Sequence[tuple[int, int]],
    train_identities: Sequence[str],
    sim_mega_train: np.ndarray,
    sim_proj_train: np.ndarray,
    *,
    orb_descs_train: Sequence[np.ndarray | None] | None = None,
    n_estimators: int = 700,
    max_depth: int = 7,
    min_samples_leaf: int = 6,
    seed: int = 42,
):
    from sklearn.ensemble import RandomForestClassifier

    rank_mega = build_rank_matrix(sim_mega_train)
    rank_proj = build_rank_matrix(sim_proj_train)
    x_train = build_edge_matrix(
        train_pairs,
        sim_mega_train,
        sim_proj_train,
        rank_mega,
        rank_proj,
        orb_descs_train,
    )
    identities = np.asarray(train_identities).astype(str)
    y_train = np.asarray([int(identities[i] == identities[j]) for i, j in train_pairs], dtype=np.int64)

    clf = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        class_weight="balanced_subsample",
        random_state=seed,
        n_jobs=-1,
    )
    clf.fit(x_train, y_train)
    return clf, x_train, y_train


def predict_edge_probabilities(
    clf,
    test_pairs: Sequence[tuple[int, int]],
    test_metadata: pd.DataFrame,
    sim_mega_test: np.ndarray,
    sim_proj_test: np.ndarray,
    *,
    orb_descs_test: Sequence[np.ndarray | None] | None = None,
    seed: int | None = None,
) -> pd.DataFrame:
    rank_mega = build_rank_matrix(sim_mega_test)
    rank_proj = build_rank_matrix(sim_proj_test)
    x_test = build_edge_matrix(
        test_pairs,
        sim_mega_test,
        sim_proj_test,
        rank_mega,
        rank_proj,
        orb_descs_test,
    )
    prob = clf.predict_proba(x_test)[:, 1]
    rows = []
    for (i, j), p in zip(test_pairs, prob):
        row = {
            "i": int(i),
            "j": int(j),
            "image_id_i": test_metadata.iloc[i]["image_id"],
            "image_id_j": test_metadata.iloc[j]["image_id"],
            "prob": float(p),
            "mega": float(sim_mega_test[i, j]),
            "proj": float(sim_proj_test[i, j]),
        }
        if seed is not None:
            row["seed"] = int(seed)
        rows.append(row)
    return pd.DataFrame(rows).sort_values("prob", ascending=False).reset_index(drop=True)


def combine_seed_edge_csvs(edge_csvs: Sequence[str | Path]) -> pd.DataFrame:
    """Combine per-seed edge probability files into the final ensemble table."""
    bank: dict[tuple[str, str], list[dict[str, float | str | int]]] = defaultdict(list)
    for path in edge_csvs:
        df = pd.read_csv(path)
        prob_col = "prob" if "prob" in df.columns else "mean_prob"
        for _, row in df.iterrows():
            a = canonical_image_id(row["image_id_i"])
            b = canonical_image_id(row["image_id_j"])
            key = (a, b) if a < b else (b, a)
            bank[key].append({"prob": float(row[prob_col]), "path": str(path)})

    rows = []
    n_seeds = max(1, len(edge_csvs))
    for (a, b), vals in bank.items():
        probs = [float(v["prob"]) for v in vals]
        vote_count = len(probs)
        mean_prob = float(np.mean(probs))
        vote_ratio = vote_count / n_seeds
        ensemble_score = mean_prob * (0.85 + 0.15 * vote_ratio)
        rows.append(
            {
                "image_id_i": a,
                "image_id_j": b,
                "vote_count": int(vote_count),
                "mean_prob": mean_prob,
                "max_prob": float(np.max(probs)),
                "min_prob": float(np.min(probs)),
                "ensemble_score": float(ensemble_score),
            }
        )
    return pd.DataFrame(rows).sort_values(
        ["ensemble_score", "vote_count", "mean_prob"],
        ascending=False,
    ).reset_index(drop=True)


def apply_edge_merges_to_submission(
    base_submission: pd.DataFrame,
    test_metadata: pd.DataFrame,
    edge_df: pd.DataFrame,
    *,
    dataset_name: str = "SalamanderID2025",
    min_votes: int = 2,
    target_merge: int = 36,
    max_cluster_size: int = 4,
    score_col: str = "ensemble_score",
) -> tuple[pd.DataFrame, dict[str, int | float]]:
    """Apply high-confidence Salamander edges to an existing submission."""
    mask = test_metadata["dataset"].eq(dataset_name)
    species_meta = test_metadata.loc[mask].reset_index(drop=True)
    species_base = base_submission.loc[mask].reset_index(drop=True)

    id_to_local = {canonical_image_id(img_id): i for i, img_id in enumerate(species_meta["image_id"])}
    initial_labels = factorize_clusters(species_base["cluster"].astype(str).values)

    df = edge_df.copy()
    if "vote_count" in df.columns:
        df = df.loc[df["vote_count"] >= min_votes].copy()
    if score_col not in df.columns:
        score_col = "prob" if "prob" in df.columns else "mean_prob"

    candidate_edges: list[tuple[int, int, float]] = []
    for _, row in df.sort_values(score_col, ascending=False).iterrows():
        a = canonical_image_id(row["image_id_i"])
        b = canonical_image_id(row["image_id_j"])
        if a not in id_to_local or b not in id_to_local:
            continue
        candidate_edges.append((id_to_local[a], id_to_local[b], float(row[score_col])))

    labels, n_merged = constrained_union_find(
        len(species_meta),
        candidate_edges,
        target_merge=target_merge,
        max_cluster_size=max_cluster_size,
        initial_labels=initial_labels,
    )
    out = update_submission_for_dataset(
        base_submission,
        test_metadata,
        dataset_name,
        species_meta["image_id"].values,
        labels,
    )
    stats = cluster_stats(labels)
    stats.update(
        {
            "n_merged": int(n_merged),
            "n_available_edges": int(len(candidate_edges)),
            "min_votes": int(min_votes),
            "target_merge": int(target_merge),
            "max_cluster_size": int(max_cluster_size),
        }
    )
    return out, stats


def train_single_seed_edges(
    train_meta: pd.DataFrame,
    test_meta: pd.DataFrame,
    mega_train: np.ndarray,
    mega_test: np.ndarray,
    proj_train: np.ndarray,
    proj_test: np.ndarray,
    *,
    orb_train: Sequence[np.ndarray | None] | None = None,
    orb_test: Sequence[np.ndarray | None] | None = None,
    topk: int = 40,
    seed: int = 42,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Train one RandomForest edge classifier and predict test edge probabilities."""
    sim_mega_train = cosine_similarity(mega_train)
    sim_proj_train = cosine_similarity(proj_train)
    sim_mega_test = cosine_similarity(mega_test)
    sim_proj_test = cosine_similarity(proj_test)

    train_pairs = build_candidate_pairs(sim_mega_train, sim_proj_train, topk=topk)
    test_pairs = build_candidate_pairs(sim_mega_test, sim_proj_test, topk=topk)
    clf, _x_train, y_train = train_edge_classifier(
        train_pairs,
        train_meta["identity"].fillna("").astype(str).values,
        sim_mega_train,
        sim_proj_train,
        orb_descs_train=orb_train,
        seed=seed,
    )
    edge_df = predict_edge_probabilities(
        clf,
        test_pairs,
        test_meta,
        sim_mega_test,
        sim_proj_test,
        orb_descs_test=orb_test,
        seed=seed,
    )
    info = {
        "train_candidate_pairs": int(len(train_pairs)),
        "test_candidate_pairs": int(len(test_pairs)),
        "positive_edges": int(np.sum(y_train == 1)),
        "negative_edges": int(np.sum(y_train == 0)),
    }
    return edge_df, info
