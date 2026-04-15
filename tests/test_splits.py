from __future__ import annotations

import numpy as np

from polyddi.data.splits import triplet_drug_split, triplet_random_split


def _synthetic_triplets() -> tuple[np.ndarray, np.ndarray]:
    triplets = np.array(
        [
            [0, 1, 2],
            [0, 1, 3],
            [0, 2, 3],
            [1, 2, 3],
            [4, 0, 1],
            [4, 1, 2],
            [4, 2, 3],
            [4, 0, 3],
            [5, 0, 1],
            [5, 1, 2],
            [5, 2, 3],
            [5, 0, 3],
            [6, 0, 1],
            [6, 1, 2],
            [6, 2, 3],
            [6, 0, 3],
        ],
        dtype=np.int64,
    )
    labels = np.array([0, 1] * 8, dtype=np.int64)
    return triplets, labels


def test_drug_level_split_has_no_test_drug_leakage() -> None:
    triplets, labels = _synthetic_triplets()
    split = triplet_drug_split(triplets, labels, test_ratio=0.25, val_ratio=0.125, seed=13)

    train_drugs = set(split["train"]["triplets"].reshape(-1).tolist())
    test_exclusive = set(split["test_exclusive_drugs"].tolist())

    assert train_drugs.isdisjoint(test_exclusive)
    assert len(split["test"]["triplets"]) > 0


def test_random_split_preserves_label_balance() -> None:
    triplets, labels = _synthetic_triplets()
    split = triplet_random_split(triplets, labels, test_ratio=0.25, val_ratio=0.125, seed=7)

    global_ratio = labels.mean()
    for split_name in ("train", "val", "test"):
        split_ratio = split[split_name]["labels"].mean()
        assert abs(float(split_ratio) - float(global_ratio)) <= 0.2


def test_single_class_triplet_splits_are_supported() -> None:
    triplets, _ = _synthetic_triplets()
    labels = np.ones(len(triplets), dtype=np.int64)

    random_split = triplet_random_split(triplets, labels, test_ratio=0.25, val_ratio=0.125, seed=7)
    drug_split = triplet_drug_split(triplets, labels, test_ratio=0.25, val_ratio=0.125, seed=13)

    assert len(random_split["train"]["triplets"]) > 0
    assert len(random_split["val"]["triplets"]) > 0
    assert len(random_split["test"]["triplets"]) > 0
    assert len(drug_split["test"]["triplets"]) > 0
