from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from polyddi.data.features import build_feature_matrix_with_mask, smiles_to_morgan


@dataclass(slots=True)
class PreparedPairwiseData:
    graph: Any
    drug_id_map: dict[str, int]
    drug_smiles: dict[str, str]
    edge_types: Any
    split_edges: dict[str, dict[str, Any]]
    stats: dict[str, Any]


@dataclass(frozen=True)
class PairwiseColumns:
    left_id: str
    left_smiles: str
    right_id: str
    right_smiles: str
    label: str


class TDCLoader:
    """Load TDC DrugBank pairwise DDI data into a graph-ready representation."""

    def __init__(self, config: dict[str, Any]):
        self.config = config
        self.dataset = str(config["dataset"]).lower()
        self.fp_config = config["fp"]
        self.pairwise_split = str(config["pairwise_split"]).lower()

    def load(self) -> PreparedPairwiseData:
        benchmark = self._create_benchmark()
        raw_frame = self._get_raw_frame(benchmark)
        columns = self._infer_columns(raw_frame)
        split_frames = self._load_split_frames(benchmark)
        normalized_splits = {
            split_name: self._normalize_frame(frame, columns)
            for split_name, frame in split_frames.items()
        }

        drug_id_map, drug_smiles = self._build_drug_registry(raw_frame, columns)
        features, invalid_drug_ids = build_feature_matrix_with_mask(
            drug_smiles=drug_smiles,
            drug_id_map=drug_id_map,
            method=str(self.fp_config["method"]),
            nbits=int(self.fp_config["nbits"]),
            radius=int(self.fp_config["radius"]),
        )
        split_edges, edge_type_vocab = self._encode_split_edges(
            normalized_splits,
            drug_id_map,
        )
        graph = self._build_train_graph(split_edges["train"], features)

        stats = {
            "dataset": self.dataset,
            "pairwise_split": self.pairwise_split,
            "feature_method": str(self.fp_config["method"]).lower(),
            "num_drugs": len(drug_id_map),
            "num_edges": int(split_edges["train"]["edge_index"].size(1)),
            "feature_dim": int(features.size(1)),
            "split_sizes": {
                split_name: int(payload["edge_index"].size(1))
                for split_name, payload in split_edges.items()
            },
            "invalid_smiles_count": len(invalid_drug_ids),
            "invalid_smiles_ids": invalid_drug_ids,
            "edge_type_vocab": edge_type_vocab,
        }

        return PreparedPairwiseData(
            graph=graph,
            drug_id_map=drug_id_map,
            drug_smiles=drug_smiles,
            edge_types=getattr(graph, "edge_type", None),
            split_edges=split_edges,
            stats=stats,
        )

    def _create_benchmark(self):
        if self.dataset != "drugbank":
            raise ValueError(
                f"M1 only supports dataset='drugbank'. Got: {self.dataset}"
            )

        try:
            from tdc.multi_pred import DDI
        except ModuleNotFoundError:
            from tdc.multi_pred.ddi import DDI

        return DDI(name="DrugBank")

    def _get_raw_frame(self, benchmark) -> pd.DataFrame:
        try:
            frame = benchmark.get_data(format="df")
        except TypeError:
            frame = benchmark.get_data()
        if not isinstance(frame, pd.DataFrame):
            raise TypeError("TDC benchmark.get_data() must return a pandas DataFrame.")
        return frame.copy()

    def _load_split_frames(self, benchmark) -> dict[str, pd.DataFrame]:
        if self.pairwise_split != "tdc_standard":
            raise ValueError(
                f"Unsupported pairwise split for M1: {self.pairwise_split}"
            )

        split_mapping = benchmark.get_split()
        if not isinstance(split_mapping, dict):
            raise TypeError("TDC benchmark.get_split() must return a mapping.")

        train = split_mapping.get("train")
        val = split_mapping.get("val", split_mapping.get("valid"))
        test = split_mapping.get("test")

        if train is None or val is None or test is None:
            raise ValueError("TDC split must contain train, valid/val, and test.")

        return {
            "train": train.copy(),
            "val": val.copy(),
            "test": test.copy(),
        }

    def _infer_columns(self, frame: pd.DataFrame) -> PairwiseColumns:
        label = self._resolve_column(frame, ["Y", "y", "label", "Label"], "label")
        left_id = self._resolve_column(
            frame,
            ["Drug1_ID", "ID1", "drug1_id", "id1"],
            "left_id",
            required=False,
        )
        right_id = self._resolve_column(
            frame,
            ["Drug2_ID", "ID2", "drug2_id", "id2"],
            "right_id",
            required=False,
        )

        smile_candidates = [
            ("Drug1", "Drug2"),
            ("Drug1_SMILES", "Drug2_SMILES"),
            ("X1", "X2"),
            ("SMILES1", "SMILES2"),
            ("smiles1", "smiles2"),
        ]
        left_smiles, right_smiles = self._resolve_smiles_columns(frame, smile_candidates)

        if left_id is None:
            left_id = left_smiles
        if right_id is None:
            right_id = right_smiles

        return PairwiseColumns(
            left_id=left_id,
            left_smiles=left_smiles,
            right_id=right_id,
            right_smiles=right_smiles,
            label=label,
        )

    def _resolve_column(
        self,
        frame: pd.DataFrame,
        candidates: list[str],
        column_role: str,
        required: bool = True,
    ) -> str | None:
        for candidate in candidates:
            if candidate in frame.columns:
                return candidate
        if required:
            raise ValueError(
                f"Could not infer {column_role} column from candidates: {candidates}"
            )
        return None

    def _resolve_smiles_columns(
        self,
        frame: pd.DataFrame,
        candidate_pairs: list[tuple[str, str]],
    ) -> tuple[str, str]:
        available_pairs = [
            (left, right)
            for left, right in candidate_pairs
            if left in frame.columns and right in frame.columns
        ]
        if not available_pairs:
            raise ValueError("Could not find any candidate SMILES columns in TDC frame.")

        for left, right in available_pairs:
            if self._looks_like_smiles(frame[left]) and self._looks_like_smiles(frame[right]):
                return left, right

        return available_pairs[0]

    def _looks_like_smiles(self, series: pd.Series, threshold: float = 0.6) -> bool:
        sample_values = [value for value in series.dropna().astype(str).head(16).tolist() if value]
        if not sample_values:
            return False
        valid_count = sum(smiles_to_morgan(value, nbits=8, radius=1) is not None for value in sample_values)
        return (valid_count / len(sample_values)) >= threshold

    def _normalize_frame(
        self,
        frame: pd.DataFrame,
        columns: PairwiseColumns,
    ) -> pd.DataFrame:
        normalized = pd.DataFrame(
            {
                "drug1_id": frame[columns.left_id].astype(str),
                "drug1_smiles": frame[columns.left_smiles].astype(str),
                "drug2_id": frame[columns.right_id].astype(str),
                "drug2_smiles": frame[columns.right_smiles].astype(str),
                "label": frame[columns.label],
            }
        )
        return normalized.dropna(subset=["drug1_id", "drug1_smiles", "drug2_id", "drug2_smiles", "label"])

    def _build_drug_registry(
        self,
        raw_frame: pd.DataFrame,
        columns: PairwiseColumns,
    ) -> tuple[dict[str, int], dict[str, str]]:
        registry = self._normalize_frame(raw_frame, columns)
        drug_id_map: dict[str, int] = {}
        drug_smiles: dict[str, str] = {}

        for drug_id, smiles in zip(registry["drug1_id"], registry["drug1_smiles"], strict=False):
            if drug_id not in drug_id_map:
                drug_id_map[drug_id] = len(drug_id_map)
            drug_smiles[drug_id] = smiles

        for drug_id, smiles in zip(registry["drug2_id"], registry["drug2_smiles"], strict=False):
            if drug_id not in drug_id_map:
                drug_id_map[drug_id] = len(drug_id_map)
            drug_smiles[drug_id] = smiles

        return drug_id_map, drug_smiles

    def _encode_split_edges(
        self,
        split_frames: dict[str, pd.DataFrame],
        drug_id_map: dict[str, int],
    ) -> tuple[dict[str, dict[str, Any]], dict[str, int]]:
        try:
            import torch
        except ModuleNotFoundError as exc:
            raise ModuleNotFoundError("torch is required to build split tensors.") from exc

        all_labels = pd.concat(
            [frame["label"] for frame in split_frames.values()],
            axis=0,
            ignore_index=True,
        )
        label_to_id = self._build_label_vocab(all_labels)
        encoded_splits: dict[str, dict[str, Any]] = {}

        for split_name, frame in split_frames.items():
            sources = [drug_id_map[str(value)] for value in frame["drug1_id"]]
            targets = [drug_id_map[str(value)] for value in frame["drug2_id"]]
            edge_index = torch.tensor([sources, targets], dtype=torch.long)
            edge_types = torch.tensor(
                [label_to_id[str(label)] for label in frame["label"]],
                dtype=torch.long,
            )
            encoded_splits[split_name] = {
                "edge_index": edge_index,
                "edge_types": edge_types,
            }

        return encoded_splits, label_to_id

    def _build_label_vocab(self, labels: pd.Series) -> dict[str, int]:
        ordered_labels = [str(label) for label in labels.tolist()]
        unique_labels = sorted(set(ordered_labels))
        return {label: index for index, label in enumerate(unique_labels)}

    def _build_train_graph(self, train_split: dict[str, Any], features):
        try:
            import torch
            from torch_geometric.data import Data
        except ModuleNotFoundError as exc:
            raise ModuleNotFoundError(
                "torch and torch-geometric are required to build the M1 graph."
            ) from exc

        edge_index = train_split["edge_index"]
        edge_types = train_split["edge_types"]

        reversed_edges = edge_index[[1, 0], :]
        undirected_edge_index = torch.cat([edge_index, reversed_edges], dim=1)
        undirected_edge_types = torch.cat([edge_types, edge_types], dim=0)

        return Data(
            x=features,
            edge_index=undirected_edge_index,
            edge_type=undirected_edge_types,
            num_nodes=features.size(0),
        )

