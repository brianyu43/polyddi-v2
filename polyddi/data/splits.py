from __future__ import annotations

from typing import Any

import numpy as np


def triplet_random_split(
    triplets,
    labels,
    test_ratio: float = 0.2,
    val_ratio: float = 0.1,
    seed: int = 42,
):
    """Stratified random split for triplet classification."""
    triplets_array = np.asarray(triplets)
    labels_array = np.asarray(labels)
    _validate_triplet_inputs(triplets_array, labels_array)

    train_indices, val_indices, test_indices = _stratified_indices(
        labels_array,
        test_ratio=test_ratio,
        val_ratio=val_ratio,
        seed=seed,
    )
    return _assemble_split(triplets_array, labels_array, train_indices, val_indices, test_indices)


def triplet_drug_split(
    triplets,
    labels,
    test_ratio: float = 0.2,
    val_ratio: float = 0.1,
    seed: int = 42,
):
    """Drug-level split with test-exclusive drugs and stratified train/val."""
    triplets_array = np.asarray(triplets)
    labels_array = np.asarray(labels)
    _validate_triplet_inputs(triplets_array, labels_array)
    multi_class_labels = len(np.unique(labels_array)) >= 2

    rng = np.random.default_rng(seed)
    unique_drugs = np.unique(triplets_array)
    target_size = max(1, int(round(len(triplets_array) * test_ratio)))
    num_exclusive_drugs = max(1, int(round(len(unique_drugs) * test_ratio)))
    label_ratio = float(labels_array.mean())

    best_mask = None
    best_exclusive = None
    best_score = None

    for _ in range(256):
        exclusive_drugs = rng.choice(unique_drugs, size=num_exclusive_drugs, replace=False)
        test_mask = np.isin(triplets_array, exclusive_drugs).any(axis=1)
        test_size = int(test_mask.sum())
        if test_size == 0 or test_size >= len(triplets_array):
            continue

        test_labels = labels_array[test_mask]
        if multi_class_labels and len(np.unique(test_labels)) < 2:
            continue

        size_gap = abs(test_size - target_size) / len(triplets_array)
        ratio_gap = abs(float(test_labels.mean()) - label_ratio)
        score = size_gap + ratio_gap

        if best_score is None or score < best_score:
            best_score = score
            best_mask = test_mask
            best_exclusive = np.array(exclusive_drugs)

    if best_mask is None or best_exclusive is None:
        raise ValueError("Unable to construct a valid drug-level test split.")

    remaining_indices = np.flatnonzero(~best_mask)
    remaining_labels = labels_array[remaining_indices]
    relative_train, relative_val, _ = _stratified_indices(
        remaining_labels,
        test_ratio=0.0,
        val_ratio=val_ratio / (1.0 - test_ratio),
        seed=seed,
    )

    train_indices = remaining_indices[relative_train]
    val_indices = remaining_indices[relative_val]
    test_indices = np.flatnonzero(best_mask)

    split = _assemble_split(triplets_array, labels_array, train_indices, val_indices, test_indices)
    split["test_exclusive_drugs"] = np.sort(best_exclusive)
    return split


def triplet_reaction_split(
    triplets,
    labels,
    reactions,
    test_ratio: float = 0.2,
    seed: int = 42,
):
    """Minimal reaction-held-out split for later milestones."""
    triplets_array = np.asarray(triplets)
    labels_array = np.asarray(labels)
    reactions_array = np.asarray(reactions)
    _validate_triplet_inputs(triplets_array, labels_array)
    if len(reactions_array) != len(triplets_array):
        raise ValueError("reactions must be aligned with triplets.")

    rng = np.random.default_rng(seed)
    unique_reactions = np.unique(reactions_array)
    num_test_reactions = max(1, int(round(len(unique_reactions) * test_ratio)))
    test_reactions = rng.choice(unique_reactions, size=num_test_reactions, replace=False)
    test_mask = np.isin(reactions_array, test_reactions)
    remaining_indices = np.flatnonzero(~test_mask)
    remaining_labels = labels_array[remaining_indices]
    relative_train, relative_val, _ = _stratified_indices(
        remaining_labels,
        test_ratio=0.0,
        val_ratio=0.1 / max(1e-8, 1.0 - test_ratio),
        seed=seed,
    )

    train_indices = remaining_indices[relative_train]
    val_indices = remaining_indices[relative_val]
    test_indices = np.flatnonzero(test_mask)

    split = _assemble_split(triplets_array, labels_array, train_indices, val_indices, test_indices)
    split["reactions"] = {
        "train": reactions_array[train_indices],
        "val": reactions_array[val_indices],
        "test": reactions_array[test_indices],
    }
    split["test_exclusive_reactions"] = np.sort(np.asarray(test_reactions))
    return split


def _assemble_split(
    triplets: np.ndarray,
    labels: np.ndarray,
    train_indices: np.ndarray,
    val_indices: np.ndarray,
    test_indices: np.ndarray,
) -> dict[str, Any]:
    return {
        "train": {
            "triplets": triplets[train_indices],
            "labels": labels[train_indices],
            "indices": train_indices,
        },
        "val": {
            "triplets": triplets[val_indices],
            "labels": labels[val_indices],
            "indices": val_indices,
        },
        "test": {
            "triplets": triplets[test_indices],
            "labels": labels[test_indices],
            "indices": test_indices,
        },
    }


def _validate_triplet_inputs(triplets: np.ndarray, labels: np.ndarray) -> None:
    if triplets.ndim != 2 or triplets.shape[1] != 3:
        raise ValueError("triplets must have shape [n_samples, 3].")
    if labels.ndim != 1 or len(labels) != len(triplets):
        raise ValueError("labels must be a 1D array aligned with triplets.")
    if len(triplets) == 0:
        raise ValueError("triplets must contain at least one sample.")


def _stratified_indices(
    labels: np.ndarray,
    test_ratio: float,
    val_ratio: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if test_ratio < 0 or val_ratio < 0 or (test_ratio + val_ratio) >= 1:
        raise ValueError("test_ratio + val_ratio must be in [0, 1).")

    rng = np.random.default_rng(seed)
    class_to_indices = {
        label: rng.permutation(np.flatnonzero(labels == label))
        for label in np.unique(labels)
    }

    train_parts: list[np.ndarray] = []
    val_parts: list[np.ndarray] = []
    test_parts: list[np.ndarray] = []

    for indices in class_to_indices.values():
        n_items = len(indices)
        n_test = int(round(n_items * test_ratio))
        n_val = int(round(n_items * val_ratio))
        if test_ratio > 0 and n_test == 0:
            n_test = 1
        if val_ratio > 0 and n_val == 0:
            n_val = 1
        if n_test + n_val >= n_items:
            if n_test > 0:
                n_test -= 1
            elif n_val > 0:
                n_val -= 1

        test_slice = indices[:n_test]
        val_slice = indices[n_test : n_test + n_val]
        train_slice = indices[n_test + n_val :]

        train_parts.append(train_slice)
        val_parts.append(val_slice)
        test_parts.append(test_slice)

    train_indices = rng.permutation(np.concatenate(train_parts)) if train_parts else np.array([], dtype=int)
    val_indices = rng.permutation(np.concatenate(val_parts)) if val_parts else np.array([], dtype=int)
    test_indices = rng.permutation(np.concatenate(test_parts)) if test_parts else np.array([], dtype=int)
    return train_indices, val_indices, test_indices
