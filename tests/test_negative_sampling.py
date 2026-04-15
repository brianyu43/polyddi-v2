from __future__ import annotations

import torch

from polyddi.training.negative_sampling import augment_triplet_splits_with_negatives


def test_random_negative_sampling_is_split_aware_and_has_no_positive_leakage() -> None:
    triplets = torch.tensor(
        [
            [0, 1, 2],
            [0, 1, 3],
            [0, 2, 3],
            [1, 2, 3],
            [0, 1, 4],
            [0, 2, 4],
            [1, 3, 4],
            [2, 3, 4],
        ],
        dtype=torch.long,
    )
    labels = torch.ones(triplets.size(0), dtype=torch.long)
    split_indices = {
        "train": torch.tensor([0, 1, 4, 5], dtype=torch.long),
        "val": torch.tensor([2, 6], dtype=torch.long),
        "test": torch.tensor([3, 7], dtype=torch.long),
    }

    result = augment_triplet_splits_with_negatives(
        triplet_indices=triplets,
        labels=labels,
        split_indices=split_indices,
        strategy="random",
        ratio=1.0,
        seed=17,
        drug_pool=torch.arange(6, dtype=torch.long),
    )

    all_positive = {tuple(sorted(row.tolist())) for row in triplets}
    val_test_positive = {
        tuple(sorted(row.tolist()))
        for row in torch.cat([triplets[split_indices["val"]], triplets[split_indices["test"]]], dim=0)
    }

    assert result.stats["splits"]["train"]["n_negative"] == 4
    assert result.stats["splits"]["val"]["n_negative"] == 2
    assert result.stats["splits"]["test"]["n_negative"] == 2

    for split_name, negatives in result.split_negative_triplets.items():
        for negative in negatives.tolist():
            assert tuple(negative) not in all_positive
        if split_name == "train":
            assert {tuple(row.tolist()) for row in negatives}.isdisjoint(val_test_positive)


def test_hard_negative_sampling_corrupts_one_drug_from_in_split_positives() -> None:
    triplets = torch.tensor(
        [
            [0, 1, 2],
            [0, 1, 3],
            [0, 2, 3],
            [1, 2, 4],
            [0, 3, 4],
            [1, 3, 4],
        ],
        dtype=torch.long,
    )
    labels = torch.ones(triplets.size(0), dtype=torch.long)
    split_indices = {
        "train": torch.tensor([0, 1, 2, 3], dtype=torch.long),
        "val": torch.tensor([4], dtype=torch.long),
        "test": torch.tensor([5], dtype=torch.long),
    }

    result = augment_triplet_splits_with_negatives(
        triplet_indices=triplets,
        labels=labels,
        split_indices=split_indices,
        strategy="hard",
        ratio=1.0,
        seed=29,
    )

    train_positive_sets = [set(row.tolist()) for row in triplets[split_indices["train"]]]
    for negative in result.split_negative_triplets["train"].tolist():
        overlap_sizes = [len(set(negative).intersection(positive)) for positive in train_positive_sets]
        assert max(overlap_sizes) >= 2
