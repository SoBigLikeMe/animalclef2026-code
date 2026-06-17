from __future__ import annotations

import random
from pathlib import Path
from typing import Iterator

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:  # pragma: no cover - lets non-torch utilities import cleanly.
    torch = None
    nn = None
    F = None


def require_torch() -> None:
    if torch is None or nn is None or F is None:
        raise ImportError("PyTorch is required for projector training/inference")


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    if torch is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)


if nn is not None:

    class ProjectorNet(nn.Module):
        """MLP projector used for species-specific ReID embeddings."""

        def __init__(self, in_dim: int, num_classes: int, emb_dim: int = 512, dropout: float = 0.20):
            super().__init__()
            self.projector = nn.Sequential(
                nn.Linear(in_dim, 1024),
                nn.BatchNorm1d(1024),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
                nn.Linear(1024, emb_dim),
                nn.BatchNorm1d(emb_dim),
            )
            self.classifier = nn.Linear(emb_dim, num_classes)

        def forward(self, x):
            z = self.projector(x)
            z = F.normalize(z, dim=1)
            logits = self.classifier(z)
            return z, logits

else:

    class ProjectorNet:  # type: ignore[no-redef]
        def __init__(self, *args, **kwargs):
            require_torch()


def batch_hard_triplet_loss(emb, labels, margin: float = 0.25):
    require_torch()
    sim = emb @ emb.t()
    dist = 1.0 - sim

    labels = labels.view(-1, 1)
    pos_mask = labels.eq(labels.t())
    neg_mask = ~pos_mask
    pos_mask.fill_diagonal_(False)

    valid = pos_mask.any(dim=1) & neg_mask.any(dim=1)
    if valid.sum() == 0:
        return emb.sum() * 0.0

    hard_pos = dist.masked_fill(~pos_mask, -1.0).max(dim=1).values
    hard_neg = dist.masked_fill(~neg_mask, 1e6).min(dim=1).values
    loss = F.relu(hard_pos - hard_neg + margin)
    return loss[valid].mean()


def make_pk_batches(
    id_to_indices: dict[int, np.ndarray],
    *,
    batch_p: int,
    batch_k: int,
    steps: int,
    rng: np.random.Generator,
) -> Iterator[np.ndarray]:
    ids = list(id_to_indices.keys())
    for _ in range(steps):
        chosen_ids = rng.choice(ids, size=batch_p, replace=(len(ids) < batch_p))
        batch: list[int] = []
        for ident in chosen_ids:
            idxs = id_to_indices[int(ident)]
            picked = rng.choice(idxs, size=batch_k, replace=(len(idxs) < batch_k))
            batch.extend(picked.tolist())
        yield np.asarray(batch, dtype=np.int64)


def train_projector(
    train_x: np.ndarray,
    identities: np.ndarray,
    *,
    epochs: int = 30,
    emb_dim: int = 512,
    batch_p: int = 32,
    batch_k: int = 2,
    lr: float = 1e-3,
    triplet_weight: float = 0.5,
    triplet_margin: float = 0.25,
    seed: int = 42,
    device: str | None = None,
    output_path: str | Path | None = None,
) -> ProjectorNet:
    """Train the species-specific MLP projector from exported features."""
    require_torch()
    set_seed(seed)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    train_x = np.asarray(train_x, dtype=np.float32)
    identities = np.asarray(identities).astype(str)
    valid = identities != ""
    train_x = train_x[valid]
    identities = identities[valid]

    counts = {ident: int(np.sum(identities == ident)) for ident in np.unique(identities)}
    keep = np.asarray([counts[ident] >= 2 for ident in identities], dtype=bool)
    train_x = train_x[keep]
    identities = identities[keep]

    unique_ids = sorted(np.unique(identities).tolist())
    id_to_label = {ident: i for i, ident in enumerate(unique_ids)}
    y = np.asarray([id_to_label[ident] for ident in identities], dtype=np.int64)

    id_to_indices: dict[int, list[int]] = {}
    for idx, label in enumerate(y):
        id_to_indices.setdefault(int(label), []).append(idx)
    id_to_indices_np = {k: np.asarray(v, dtype=np.int64) for k, v in id_to_indices.items()}

    x_tensor = torch.from_numpy(train_x).float().to(device)
    y_tensor = torch.from_numpy(y).long().to(device)

    model = ProjectorNet(train_x.shape[1], len(unique_ids), emb_dim=emb_dim).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    ce_loss = nn.CrossEntropyLoss()
    rng = np.random.default_rng(seed)
    steps_per_epoch = max(120, len(unique_ids) // max(1, batch_p) * 8)

    for _epoch in range(1, epochs + 1):
        model.train()
        for batch_idx in make_pk_batches(
            id_to_indices_np,
            batch_p=batch_p,
            batch_k=batch_k,
            steps=steps_per_epoch,
            rng=rng,
        ):
            xb = x_tensor[batch_idx]
            yb = y_tensor[batch_idx]
            emb, logits = model(xb)
            loss_ce = ce_loss(logits, yb)
            loss_tri = batch_hard_triplet_loss(emb, yb, margin=triplet_margin)
            loss = loss_ce + triplet_weight * loss_tri

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

    if output_path is not None:
        torch.save(
            {
                "state_dict": model.state_dict(),
                "in_dim": int(train_x.shape[1]),
                "emb_dim": int(emb_dim),
                "num_classes": int(len(unique_ids)),
                "id_to_label": id_to_label,
            },
            output_path,
        )
    return model


@torch.inference_mode() if torch is not None else (lambda fn: fn)
def project_features(model: ProjectorNet, x: np.ndarray, *, batch_size: int = 4096) -> np.ndarray:
    require_torch()
    device = next(model.parameters()).device
    model.eval()
    x = np.asarray(x, dtype=np.float32)
    outputs = []
    for start in range(0, len(x), batch_size):
        xb = torch.from_numpy(x[start : start + batch_size]).float().to(device)
        z, _logits = model(xb)
        outputs.append(z.cpu().numpy())
    return np.concatenate(outputs, axis=0).astype(np.float32)

