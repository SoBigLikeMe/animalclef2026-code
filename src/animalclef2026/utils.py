from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np


def l2_normalize(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Return row-wise L2-normalized features."""
    x = np.asarray(x, dtype=np.float32)
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.clip(norm, eps, None)


def cosine_similarity(x: np.ndarray) -> np.ndarray:
    """Compute a dense cosine-similarity matrix."""
    x = l2_normalize(x)
    return x @ x.T


def relabel_consecutive(labels: Sequence[int]) -> np.ndarray:
    """Relabel arbitrary cluster ids to consecutive integers."""
    labels = np.asarray(labels)
    uniq = np.unique(labels)
    mapping = {old: new for new, old in enumerate(uniq)}
    return np.asarray([mapping[x] for x in labels], dtype=int)


def cluster_stats(labels: Sequence[int]) -> dict[str, int]:
    labels = relabel_consecutive(labels)
    counts = np.bincount(labels)
    return {
        "n_items": int(len(labels)),
        "n_clusters": int(len(counts)),
        "n_singletons": int(np.sum(counts == 1)),
    }


def build_rank_matrix(sim: np.ndarray) -> np.ndarray:
    """Build rank[i, j] = j's zero-based rank among i's neighbors."""
    sim = np.asarray(sim)
    n = sim.shape[0]
    order = np.argsort(-sim, axis=1)
    ranks = np.empty((n, n), dtype=np.int32)
    row_ids = np.arange(n)[:, None]
    ranks[row_ids, order] = np.arange(n, dtype=np.int32)
    return ranks


def agglomerative_from_similarity(sim: np.ndarray, distance_threshold: float) -> np.ndarray:
    """Average-linkage agglomerative clustering from a similarity matrix."""
    from sklearn.cluster import AgglomerativeClustering

    dist = 1.0 - np.asarray(sim, dtype=np.float32)
    np.fill_diagonal(dist, 0.0)

    try:
        model = AgglomerativeClustering(
            n_clusters=None,
            metric="precomputed",
            linkage="average",
            distance_threshold=distance_threshold,
        )
    except TypeError:
        model = AgglomerativeClustering(
            n_clusters=None,
            affinity="precomputed",
            linkage="average",
            distance_threshold=distance_threshold,
        )
    return relabel_consecutive(model.fit_predict(dist))


@dataclass
class UnionFind:
    parent: np.ndarray
    size: np.ndarray

    @classmethod
    def create(cls, n: int) -> "UnionFind":
        return cls(parent=np.arange(n, dtype=np.int32), size=np.ones(n, dtype=np.int32))

    @classmethod
    def from_labels(cls, labels: Sequence[int]) -> "UnionFind":
        labels = relabel_consecutive(labels)
        uf = cls.create(len(labels))
        first: dict[int, int] = {}
        for idx, label in enumerate(labels):
            label = int(label)
            if label in first:
                uf.union(first[label], idx, max_size=None)
            else:
                first[label] = idx
        return uf

    def find(self, x: int) -> int:
        root = x
        while self.parent[root] != root:
            root = int(self.parent[root])
        while self.parent[x] != x:
            nxt = int(self.parent[x])
            self.parent[x] = root
            x = nxt
        return root

    def union(self, a: int, b: int, max_size: int | None = None) -> bool:
        ra = self.find(int(a))
        rb = self.find(int(b))
        if ra == rb:
            return False
        if max_size is not None and int(self.size[ra] + self.size[rb]) > max_size:
            return False
        if self.size[ra] < self.size[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        self.size[ra] += self.size[rb]
        return True

    def labels(self) -> np.ndarray:
        roots = np.asarray([self.find(i) for i in range(len(self.parent))], dtype=np.int32)
        return relabel_consecutive(roots)


def constrained_union_find(
    n_items: int,
    edges: Iterable[tuple[int, int, float]],
    target_merge: int | None = None,
    max_cluster_size: int | None = None,
    initial_labels: Sequence[int] | None = None,
) -> tuple[np.ndarray, int]:
    """Merge high-confidence edges with optional size and merge-count limits."""
    uf = UnionFind.from_labels(initial_labels) if initial_labels is not None else UnionFind.create(n_items)
    n_merged = 0
    for i, j, _score in edges:
        if target_merge is not None and n_merged >= target_merge:
            break
        if uf.union(int(i), int(j), max_size=max_cluster_size):
            n_merged += 1
    return uf.labels(), n_merged

