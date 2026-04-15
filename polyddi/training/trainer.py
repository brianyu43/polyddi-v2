from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from polyddi.training.evaluator import BinaryMetrics, compute_binary_metrics
from polyddi.utils.io import ensure_dir, save_json


@dataclass(slots=True)
class PairwiseTrainerConfig:
    epochs: int = 1
    lr: float = 1e-3
    weight_decay: float = 0.0
    negative_ratio: int = 1
    batch_size: int = 512
    monitor: str = "val_auroc"
    threshold: float = 0.5
    device: str | None = None
    seed: int = 42


@dataclass(slots=True)
class SplitResult:
    loss: float
    metrics: BinaryMetrics


@dataclass(slots=True)
class PairwiseFitResult:
    best_epoch: int
    best_score: float
    history: list[dict[str, Any]] = field(default_factory=list)
    best_model_path: str = ""
    history_path: str = ""
    summary_path: str = ""


class PairwiseTrainer:
    """Minimal binary pairwise link prediction trainer for M2."""

    def __init__(
        self,
        model: Any | None = None,
        config: PairwiseTrainerConfig | None = None,
    ) -> None:
        self.model = model
        self.config = config or PairwiseTrainerConfig()

    def fit(
        self,
        graph: Any,
        split_edges: dict[str, dict[str, Any]],
        run_dir: str | Path,
        run_metadata: dict[str, Any] | None = None,
        *,
        model: Any | None = None,
        config: PairwiseTrainerConfig | None = None,
    ) -> PairwiseFitResult:
        """Train for a small number of epochs and persist the best checkpoint."""
        run_config = config or self.config
        output_path = ensure_dir(run_dir)
        device = self._resolve_device(run_config.device)
        graph = self._move_to_device(graph, device)
        model = self._move_to_device(model or self.model, device)
        if model is None:
            raise ValueError("A model must be provided either in the trainer or fit().")
        optimizer = self._build_optimizer(model, run_config)

        positive_pairs = self._collect_positive_pairs(split_edges)
        history: list[dict[str, Any]] = []
        best_score = float("-inf")
        best_epoch = -1
        best_model_path = output_path / "best_model.pt"
        encoded_scoring = self._supports_encoded_scoring(model)

        for epoch in range(1, int(run_config.epochs) + 1):
            train_result = self.train_epoch(
                model=model,
                graph=graph,
                positive_edge_index=split_edges["train"]["edge_index"],
                positive_pairs=positive_pairs,
                optimizer=optimizer,
                device=device,
                run_config=run_config,
                epoch=epoch,
                node_representation=None,
                use_encoded_scoring=encoded_scoring,
            )
            val_result = self.evaluate_split(
                model=model,
                graph=graph,
                positive_edge_index=split_edges["val"]["edge_index"],
                positive_pairs=positive_pairs,
                device=device,
                run_config=run_config,
                split_name="val",
                epoch=epoch,
                node_representation=None,
                use_encoded_scoring=encoded_scoring,
            )

            epoch_record = {
                "epoch": epoch,
                "train": {
                    "loss": train_result.loss,
                    **train_result.metrics.to_dict(),
                },
                "val": {
                    "loss": val_result.loss,
                    **val_result.metrics.to_dict(),
                },
                "monitor": run_config.monitor,
            }
            history.append(epoch_record)

            score = self._extract_monitor_value(val_result.metrics, run_config.monitor)
            if score > best_score or best_epoch < 0:
                best_score = score
                best_epoch = epoch
                self._save_checkpoint(
                    best_model_path,
                    model=model,
                    optimizer=optimizer,
                    epoch=epoch,
                    score=score,
                    config=run_config,
                    history=history,
                )

        history_path = output_path / "history.json"
        summary_path = output_path / "summary.json"
        summary = {
            "config": asdict(run_config),
            "run_metadata": run_metadata or {},
            "best_epoch": best_epoch,
            "best_score": best_score,
            "best_model_path": str(best_model_path),
            "history_path": str(history_path),
            "monitor": run_config.monitor,
            "final_epoch": history[-1] if history else None,
        }
        save_json(summary, summary_path)
        save_json(
            {
                "epochs": history,
                "best_epoch": best_epoch,
                "best_score": best_score,
                "summary_path": str(summary_path),
            },
            history_path,
        )

        return PairwiseFitResult(
            best_epoch=best_epoch,
            best_score=best_score,
            history=history,
            best_model_path=str(best_model_path),
            history_path=str(history_path),
            summary_path=str(summary_path),
        )

    def train_epoch(
        self,
        *,
        model: Any,
        graph: Any,
        positive_edge_index: Any,
        positive_pairs: set[tuple[int, int]],
        optimizer: Any,
        device: str,
        run_config: PairwiseTrainerConfig,
        epoch: int,
        node_representation: Any | None = None,
        use_encoded_scoring: bool = False,
    ) -> SplitResult:
        import torch

        model.train()
        optimizer.zero_grad(set_to_none=True)
        if use_encoded_scoring and node_representation is None:
            node_representation = self._encode_graph(model, graph, use_encoded_scoring=True)

        positive_edge_index = self._canonical_edge_index(positive_edge_index, device=device)
        negative_edge_index = self._sample_negative_edges(
            num_samples=positive_edge_index.size(1) * max(1, int(run_config.negative_ratio)),
            num_nodes=self._num_nodes(graph),
            positive_pairs=positive_pairs,
            seed=run_config.seed + epoch,
            device=device,
        )

        logits, labels = self._forward_with_labels(
            model=model,
            graph=graph,
            positive_edge_index=positive_edge_index,
            negative_edge_index=negative_edge_index,
            node_representation=node_representation,
            use_encoded_scoring=use_encoded_scoring,
            batch_size=run_config.batch_size,
        )
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            logits,
            labels,
        )
        loss.backward()
        optimizer.step()

        metrics = compute_binary_metrics(logits.detach(), labels.detach(), threshold=run_config.threshold)
        return SplitResult(loss=float(loss.detach().cpu().item()), metrics=metrics)

    def evaluate_split(
        self,
        *,
        model: Any,
        graph: Any,
        positive_edge_index: Any,
        positive_pairs: set[tuple[int, int]],
        device: str,
        run_config: PairwiseTrainerConfig,
        split_name: str,
        epoch: int,
        node_representation: Any | None = None,
        use_encoded_scoring: bool = False,
    ) -> SplitResult:
        import torch

        model.eval()
        if use_encoded_scoring and node_representation is None:
            with torch.no_grad():
                node_representation = self._encode_graph(model, graph, use_encoded_scoring=True)
        positive_edge_index = self._canonical_edge_index(positive_edge_index, device=device)
        negative_edge_index = self._sample_negative_edges(
            num_samples=positive_edge_index.size(1) * max(1, int(run_config.negative_ratio)),
            num_nodes=self._num_nodes(graph),
            positive_pairs=positive_pairs,
            seed=run_config.seed + self._split_seed_offset(split_name) + epoch,
            device=device,
        )

        with torch.no_grad():
            logits, labels = self._forward_with_labels(
                model=model,
                graph=graph,
                positive_edge_index=positive_edge_index,
                negative_edge_index=negative_edge_index,
                node_representation=node_representation,
                use_encoded_scoring=use_encoded_scoring,
                batch_size=run_config.batch_size,
            )
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                logits,
                labels,
            )
            metrics = compute_binary_metrics(logits, labels, threshold=run_config.threshold)

        return SplitResult(loss=float(loss.detach().cpu().item()), metrics=metrics)

    def _forward_with_labels(
        self,
        *,
        model: Any,
        graph: Any,
        positive_edge_index: Any,
        negative_edge_index: Any,
        node_representation: Any | None = None,
        use_encoded_scoring: bool = False,
        batch_size: int = 512,
    ) -> tuple[Any, Any]:
        import torch

        if use_encoded_scoring and node_representation is not None:
            positive_logits = self._score_edge_batches(
                model=model,
                node_representation=node_representation,
                edge_index=positive_edge_index,
                batch_size=int(batch_size),
            )
            negative_logits = self._score_edge_batches(
                model=model,
                node_representation=node_representation,
                edge_index=negative_edge_index,
                batch_size=int(batch_size),
            )
        else:
            positive_logits = self._predict_logits(
                model,
                graph,
                positive_edge_index,
                node_representation=node_representation,
                use_encoded_scoring=use_encoded_scoring,
            )
            negative_logits = self._predict_logits(
                model,
                graph,
                negative_edge_index,
                node_representation=node_representation,
                use_encoded_scoring=use_encoded_scoring,
            )

        logits = torch.cat([positive_logits.reshape(-1), negative_logits.reshape(-1)], dim=0)
        labels = torch.cat(
            [
                torch.ones_like(positive_logits.reshape(-1), dtype=torch.float32),
                torch.zeros_like(negative_logits.reshape(-1), dtype=torch.float32),
            ],
            dim=0,
        )
        return logits, labels

    def _predict_logits(
        self,
        model: Any,
        graph: Any,
        edge_index: Any,
        *,
        node_representation: Any | None = None,
        use_encoded_scoring: bool = False,
    ):
        """Call the model using the narrowest link-prediction contract possible."""
        if use_encoded_scoring and node_representation is not None:
            score_edges = getattr(model, "score_edges", None)
            if score_edges is not None:
                for args in (
                    (node_representation, edge_index),
                    (graph, node_representation, edge_index),
                    (graph, edge_index, node_representation),
                ):
                    try:
                        output = score_edges(*args)
                    except TypeError:
                        continue
                    return self._normalize_model_output(output)

        candidates = [
            (model, (graph.x, graph.edge_index, edge_index)),
            (getattr(model, "forward", None), (graph.x, graph.edge_index, edge_index)),
            (model, (graph, edge_index)),
            (getattr(model, "forward", None), (graph, edge_index)),
            (getattr(model, "predict", None), (graph, edge_index)),
            (getattr(model, "score_edges", None), (graph, edge_index)),
        ]

        for callable_obj, args in candidates:
            if callable_obj is None:
                continue
            try:
                output = callable_obj(*args)
            except TypeError:
                continue
            return self._normalize_model_output(output)

        raise TypeError(
            "Model must support encoded scoring or "
            "model(x, edge_index, edge_label_index)."
        )

    def _supports_encoded_scoring(self, model: Any) -> bool:
        return callable(getattr(model, "encode", None)) and callable(getattr(model, "score_edges", None))

    def _encode_graph(self, model: Any, graph: Any, *, use_encoded_scoring: bool) -> Any | None:
        if not use_encoded_scoring:
            return None
        encode = getattr(model, "encode", None)
        if not callable(encode):
            return None
        return encode(graph.x, graph.edge_index)

    def _score_edge_batches(
        self,
        *,
        model: Any,
        node_representation: Any,
        edge_index: Any,
        batch_size: int,
    ):
        import torch

        if edge_index.size(1) == 0:
            return torch.empty((0,), dtype=torch.float32, device=node_representation.device)
        if batch_size <= 0:
            raise ValueError("batch_size must be positive.")

        score_edges = getattr(model, "score_edges", None)
        if not callable(score_edges):
            raise TypeError("Encoded scoring requires model.score_edges().")

        batches = []
        for start in range(0, edge_index.size(1), batch_size):
            edge_batch = edge_index[:, start : start + batch_size]
            batches.append(
                self._normalize_model_output(score_edges(node_representation, edge_batch))
            )
        return torch.cat(batches, dim=0)

    def _normalize_model_output(self, output: Any):
        import torch

        if isinstance(output, dict):
            for key in ("logits", "scores", "score", "pred"):
                if key in output:
                    output = output[key]
                    break
            else:
                raise TypeError("Dictionary model outputs must contain a logits-like key.")
        if isinstance(output, tuple):
            output = output[0]
        if not isinstance(output, torch.Tensor):
            output = torch.as_tensor(output, dtype=torch.float32)
        return output.reshape(-1).float()

    def _sample_negative_edges(
        self,
        *,
        num_samples: int,
        num_nodes: int,
        positive_pairs: set[tuple[int, int]],
        seed: int,
        device: str,
    ):
        import torch

        if num_nodes <= 1:
            raise ValueError("Graph must contain at least two nodes.")

        rng = np.random.default_rng(seed)
        negatives: list[tuple[int, int]] = []
        seen = set(positive_pairs)
        attempts = 0
        max_attempts = max(1000, num_samples * 50)

        while len(negatives) < num_samples and attempts < max_attempts:
            left = int(rng.integers(0, num_nodes))
            right = int(rng.integers(0, num_nodes))
            attempts += 1
            if left == right:
                continue
            pair = self._canonical_pair(left, right)
            if pair in seen:
                continue
            seen.add(pair)
            negatives.append(pair)

        if len(negatives) < num_samples:
            raise ValueError("Unable to sample enough negative edges without collisions.")

        edge_index = torch.tensor(negatives, dtype=torch.long, device=device).t().contiguous()
        return edge_index

    def _collect_positive_pairs(self, split_edges: dict[str, dict[str, Any]]) -> set[tuple[int, int]]:
        positive_pairs: set[tuple[int, int]] = set()
        for split in split_edges.values():
            edge_index = split["edge_index"]
            positive_pairs.update(self._edge_index_to_pairs(edge_index))
        return positive_pairs

    def _edge_index_to_pairs(self, edge_index: Any) -> set[tuple[int, int]]:
        import torch

        tensor = edge_index.detach().cpu() if isinstance(edge_index, torch.Tensor) else torch.as_tensor(edge_index)
        pairs = set()
        for left, right in tensor.t().tolist():
            pairs.add(self._canonical_pair(int(left), int(right)))
        return pairs

    def _canonical_edge_index(self, edge_index: Any, device: str):
        import torch

        tensor = edge_index.detach().cpu() if isinstance(edge_index, torch.Tensor) else torch.as_tensor(edge_index)
        pairs = [self._canonical_pair(int(left), int(right)) for left, right in tensor.t().tolist()]
        if not pairs:
            return torch.empty((2, 0), dtype=torch.long, device=device)
        return torch.tensor(pairs, dtype=torch.long, device=device).t().contiguous()

    def _canonical_pair(self, left: int, right: int) -> tuple[int, int]:
        return (left, right) if left <= right else (right, left)

    def _num_nodes(self, graph: Any) -> int:
        if hasattr(graph, "num_nodes") and graph.num_nodes is not None:
            return int(graph.num_nodes)
        if hasattr(graph, "x") and graph.x is not None:
            return int(graph.x.size(0))
        raise ValueError("Graph must define num_nodes or node features x.")

    def _build_optimizer(self, model: Any, run_config: PairwiseTrainerConfig):
        import torch

        parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
        if not parameters:
            raise ValueError("Model has no trainable parameters.")
        return torch.optim.Adam(
            parameters,
            lr=float(run_config.lr),
            weight_decay=float(run_config.weight_decay),
        )

    def _save_checkpoint(
        self,
        path: Path,
        *,
        model: Any,
        optimizer: Any,
        epoch: int,
        score: float,
        config: PairwiseTrainerConfig,
        history: list[dict[str, Any]],
    ) -> None:
        import torch

        checkpoint = {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "epoch": epoch,
            "best_score": score,
            "config": asdict(config),
            "history": history,
        }
        torch.save(checkpoint, path)

    def _move_to_device(self, value: Any, device: str):
        if device == "cpu":
            return value
        if hasattr(value, "to"):
            return value.to(device)
        return value

    def _resolve_device(self, requested_device: str | None) -> str:
        import torch

        if requested_device is None:
            return "cuda" if torch.cuda.is_available() else "cpu"
        if requested_device == "cuda" and not torch.cuda.is_available():
            return "cpu"
        return requested_device

    def _extract_monitor_value(self, metrics: BinaryMetrics, monitor: str) -> float:
        metric_name = monitor.removeprefix("val_")
        if not hasattr(metrics, metric_name):
            raise ValueError(f"Unknown monitor metric: {monitor}")
        return float(getattr(metrics, metric_name))

    def _split_seed_offset(self, split_name: str) -> int:
        offsets = {"train": 11, "val": 23, "test": 37}
        return offsets.get(split_name, 53)
