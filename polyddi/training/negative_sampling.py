from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import torch


NegativeStrategy = Literal["random", "hard"]


@dataclass(slots=True)
class NegativeSamplingConfig:
    strategy: NegativeStrategy = "random"
    ratio: float = 1.0


@dataclass(slots=True)
class NegativeSamplingResult:
    split_triplets: dict[str, torch.Tensor]
    split_labels: dict[str, torch.Tensor]
    split_negative_triplets: dict[str, torch.Tensor]
    stats: dict[str, Any]


def augment_triplet_splits_with_negatives(
    triplet_indices: Any,
    labels: Any,
    split_indices: dict[str, Any],
    *,
    strategy: NegativeStrategy = "random",
    ratio: float = 1.0,
    seed: int = 42,
    drug_pool: Any | None = None,
) -> NegativeSamplingResult:
    triplets = _as_triplet_tensor(triplet_indices)
    labels_tensor = _as_label_tensor(labels, device=triplets.device)
    if triplets.size(0) != labels_tensor.size(0):
        raise ValueError("triplet_indices and labels must have the same number of rows.")
    if float(ratio) < 0:
        raise ValueError("negative sampling ratio must be non-negative.")

    canonical_triplets = canonicalize_triplets(triplets)
    positive_reference = {
        tuple(row.tolist())
        for row in canonical_triplets[labels_tensor > 0].detach().cpu()
    }
    pool = _resolve_drug_pool(drug_pool, canonical_triplets)
    split_triplets_payload: dict[str, torch.Tensor] = {}
    split_labels_payload: dict[str, torch.Tensor] = {}
    split_negative_payload: dict[str, torch.Tensor] = {}
    stats: dict[str, Any] = {
        "strategy": str(strategy),
        "ratio": float(ratio),
        "drug_pool_size": int(pool.numel()),
        "splits": {},
    }

    for split_offset, split_name in enumerate(("train", "val", "test")):
        if split_name not in split_indices:
            raise ValueError(f"Missing split indices for '{split_name}'.")
        indices = torch.as_tensor(split_indices[split_name], dtype=torch.long, device=triplets.device)
        split_triplets = canonical_triplets.index_select(0, indices)
        split_labels = labels_tensor.index_select(0, indices)
        positive_mask = split_labels > 0
        n_positive = int(positive_mask.sum().item())
        n_negative = _target_negative_count(n_positive=n_positive, ratio=float(ratio))

        if n_negative == 0:
            negative_triplets = split_triplets.new_empty((0, 3))
        else:
            generator_seed = int(seed) + _split_seed_offset(split_name) + split_offset
            negative_triplets = sample_negative_triplets(
                positive_triplets=split_triplets[positive_mask],
                positive_reference=positive_reference,
                drug_pool=pool,
                strategy=strategy,
                target_count=n_negative,
                seed=generator_seed,
            ).to(device=triplets.device)

        negative_labels = torch.zeros(
            negative_triplets.size(0),
            dtype=split_labels.dtype,
            device=split_labels.device,
        )
        split_triplets_payload[split_name] = torch.cat([split_triplets, negative_triplets], dim=0)
        split_labels_payload[split_name] = torch.cat([split_labels, negative_labels], dim=0)
        split_negative_payload[split_name] = negative_triplets
        stats["splits"][split_name] = {
            "n_positive": n_positive,
            "n_negative": int(negative_triplets.size(0)),
            "n_total": int(split_triplets_payload[split_name].size(0)),
        }

    return NegativeSamplingResult(
        split_triplets=split_triplets_payload,
        split_labels=split_labels_payload,
        split_negative_triplets=split_negative_payload,
        stats=stats,
    )


def sample_negative_triplets(
    *,
    positive_triplets: Any,
    positive_reference: set[tuple[int, int, int]],
    drug_pool: Any,
    strategy: NegativeStrategy,
    target_count: int,
    seed: int,
) -> torch.Tensor:
    positives = canonicalize_triplets(_as_triplet_tensor(positive_triplets, device="cpu")).cpu()
    pool = _resolve_drug_pool(drug_pool, positives).cpu()
    if pool.numel() < 3:
        raise ValueError("drug_pool must contain at least three distinct drugs.")
    if target_count <= 0:
        return torch.empty((0, 3), dtype=torch.long)
    if positives.size(0) == 0 and str(strategy).lower() == "hard":
        raise ValueError("Hard negative sampling requires at least one positive triplet.")

    normalized_strategy = str(strategy).lower()
    positive_rows = [tuple(row.tolist()) for row in positives]
    rng = torch.Generator(device="cpu")
    rng.manual_seed(int(seed))
    negatives: list[tuple[int, int, int]] = []
    seen_negatives: set[tuple[int, int, int]] = set()
    max_attempts = max(2048, target_count * 256)
    attempts = 0

    while len(negatives) < target_count and attempts < max_attempts:
        attempts += 1
        if normalized_strategy == "random":
            candidate = _sample_random_triplet(pool, rng)
        elif normalized_strategy == "hard":
            source_triplet = positive_rows[_randint(rng, len(positive_rows))]
            candidate = _sample_hard_triplet(source_triplet, pool, rng)
        else:
            raise ValueError(f"Unsupported negative sampling strategy: {strategy}")

        if candidate in positive_reference or candidate in seen_negatives:
            continue
        negatives.append(candidate)
        seen_negatives.add(candidate)

    if len(negatives) != target_count:
        raise ValueError(
            f"Unable to sample {target_count} negative triplets with strategy='{strategy}'."
        )

    return torch.tensor(negatives, dtype=torch.long)


def canonicalize_triplets(triplet_indices: Any) -> torch.Tensor:
    triplets = _as_triplet_tensor(triplet_indices)
    sorted_triplets, _ = torch.sort(triplets, dim=1)
    return sorted_triplets


def _as_triplet_tensor(value: Any, *, device: Any | None = None) -> torch.Tensor:
    tensor = value.detach().clone() if isinstance(value, torch.Tensor) else torch.as_tensor(value)
    tensor = tensor.to(device=device) if device is not None else tensor
    if tensor.ndim != 2 or tensor.size(1) != 3:
        raise ValueError("triplet tensor must have shape [n_triplets, 3].")
    return tensor.to(dtype=torch.long)


def _as_label_tensor(value: Any, *, device: Any) -> torch.Tensor:
    tensor = value.detach().clone() if isinstance(value, torch.Tensor) else torch.as_tensor(value)
    if tensor.ndim != 1:
        raise ValueError("labels tensor must have shape [n_triplets].")
    return tensor.to(device=device)


def _resolve_drug_pool(drug_pool: Any | None, triplets: torch.Tensor) -> torch.Tensor:
    if drug_pool is None:
        return torch.unique(triplets.reshape(-1)).to(dtype=torch.long)
    pool = drug_pool.detach().clone() if isinstance(drug_pool, torch.Tensor) else torch.as_tensor(drug_pool)
    if pool.ndim != 1:
        raise ValueError("drug_pool must be a 1D tensor or sequence.")
    return torch.unique(pool.to(dtype=torch.long))


def _target_negative_count(*, n_positive: int, ratio: float) -> int:
    if n_positive == 0 or ratio <= 0:
        return 0
    target = int(round(n_positive * ratio))
    return max(1, target)


def _sample_random_triplet(pool: torch.Tensor, rng: torch.Generator) -> tuple[int, int, int]:
    selected = pool[torch.randperm(pool.numel(), generator=rng)[:3]]
    return tuple(torch.sort(selected).values.tolist())


def _sample_hard_triplet(
    source_triplet: tuple[int, int, int],
    pool: torch.Tensor,
    rng: torch.Generator,
) -> tuple[int, int, int]:
    replace_index = _randint(rng, 3)
    candidate = list(source_triplet)
    replacement = int(pool[_randint(rng, pool.numel())].item())
    if replacement in source_triplet:
        return tuple(sorted(source_triplet))
    candidate[replace_index] = replacement
    if len(set(candidate)) < 3:
        return tuple(sorted(source_triplet))
    return tuple(sorted(int(item) for item in candidate))


def _randint(rng: torch.Generator, upper: int) -> int:
    return int(torch.randint(0, upper, (1,), generator=rng).item())


def _split_seed_offset(split_name: str) -> int:
    offsets = {"train": 101, "val": 211, "test": 307}
    return offsets.get(split_name, 401)
