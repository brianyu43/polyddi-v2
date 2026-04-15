from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import torch

from polyddi.training.evaluator import BinaryMetrics, compute_binary_metrics
from polyddi.training.negative_sampling import (
    NegativeSamplingConfig,
    NegativeSamplingResult,
    augment_triplet_splits_with_negatives,
)
from polyddi.utils.io import ensure_dir, save_json


@dataclass(slots=True)
class TripletTrainerConfig:
    epochs: int = 100
    lr: float = 1e-3
    encoder_lr_scale: float = 0.1
    weight_decay: float = 0.0
    batch_size: int = 256
    patience: int = 10
    threshold: float = 0.5
    device: str | None = None
    seed: int = 42


@dataclass(slots=True)
class TripletSplitResult:
    loss: float
    metrics: BinaryMetrics
    logits: torch.Tensor
    labels: torch.Tensor


@dataclass(slots=True)
class TripletFitResult:
    best_epoch: int
    best_score: float
    stopped_early: bool
    history: list[dict[str, Any]] = field(default_factory=list)
    best_model_path: str = ""
    history_path: str = ""
    run_summary_path: str = ""


class TripletTrainer:
    """Minimal triplet trainer for M4-C."""

    def __init__(
        self,
        model: Any | None = None,
        config: TripletTrainerConfig | None = None,
        negative_sampling: NegativeSamplingConfig | None = None,
    ) -> None:
        self.model = model
        self.config = config or TripletTrainerConfig()
        self.negative_sampling = negative_sampling or NegativeSamplingConfig()

    def fit(
        self,
        *,
        graph: Any,
        triplet_data: Any,
        run_dir: str | Path,
        run_metadata: dict[str, Any] | None = None,
        model: Any | None = None,
        config: TripletTrainerConfig | None = None,
        negative_sampling: NegativeSamplingConfig | None = None,
    ) -> TripletFitResult:
        run_config = config or self.config
        sampling_config = negative_sampling or self.negative_sampling
        output_path = ensure_dir(run_dir)
        device = self._resolve_device(run_config.device)
        graph = self._move_to_device(graph, device)
        model = self._move_to_device(model or self.model, device)
        if model is None:
            raise ValueError("A model must be provided either in the trainer or fit().")

        optimizer = self._build_optimizer(model, run_config)
        eval_negative_cache = self._build_eval_negative_cache(
            triplet_data=triplet_data,
            graph=graph,
            sampling_config=sampling_config,
            seed=int(run_config.seed),
        )
        history: list[dict[str, Any]] = []
        best_score = float("-inf")
        best_epoch = -1
        epochs_without_improvement = 0
        stopped_early = False
        best_model_path = output_path / "best_model.pt"

        for epoch in range(1, int(run_config.epochs) + 1):
            train_augmented = self._build_train_augmented_split(
                triplet_data=triplet_data,
                graph=graph,
                sampling_config=sampling_config,
                seed=int(run_config.seed),
                epoch=epoch,
            )
            train_result = self._run_split(
                model=model,
                graph=graph,
                triplets=train_augmented.split_triplets["train"],
                labels=train_augmented.split_labels["train"],
                optimizer=optimizer,
                training=True,
                batch_size=int(run_config.batch_size),
                threshold=float(run_config.threshold),
            )
            val_result = self._run_split(
                model=model,
                graph=graph,
                triplets=eval_negative_cache.split_triplets["val"],
                labels=eval_negative_cache.split_labels["val"],
                optimizer=None,
                training=False,
                batch_size=int(run_config.batch_size),
                threshold=float(run_config.threshold),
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
                "negative_sampling": {
                    "strategy": sampling_config.strategy,
                    "ratio": sampling_config.ratio,
                    "train_negative_count": int(train_augmented.split_negative_triplets["train"].size(0)),
                    "val_negative_count": int(eval_negative_cache.split_negative_triplets["val"].size(0)),
                },
            }
            history.append(epoch_record)

            score = float(val_result.metrics.auroc)
            if score > best_score or best_epoch < 0:
                best_score = score
                best_epoch = epoch
                epochs_without_improvement = 0
                self._save_checkpoint(
                    best_model_path,
                    model=model,
                    optimizer=optimizer,
                    epoch=epoch,
                    score=score,
                    config=run_config,
                    negative_sampling=sampling_config,
                    history=history,
                )
            else:
                epochs_without_improvement += 1
                if epochs_without_improvement >= int(run_config.patience):
                    stopped_early = True
                    break

        history_path = output_path / "history.json"
        run_summary_path = output_path / "run_summary.json"
        save_json(
            {
                "epochs": history,
                "best_epoch": best_epoch,
                "best_score": best_score,
                "run_summary_path": str(run_summary_path),
            },
            history_path,
        )
        save_json(
            {
                "config": asdict(run_config),
                "negative_sampling": asdict(sampling_config),
                "run_metadata": run_metadata or {},
                "best_epoch": best_epoch,
                "best_score": best_score,
                "stopped_early": stopped_early,
                "best_model_path": str(best_model_path),
                "history_path": str(history_path),
            },
            run_summary_path,
        )

        return TripletFitResult(
            best_epoch=best_epoch,
            best_score=best_score,
            stopped_early=stopped_early,
            history=history,
            best_model_path=str(best_model_path),
            history_path=str(history_path),
            run_summary_path=str(run_summary_path),
        )

    def evaluate_best_checkpoint(
        self,
        *,
        run_dir: str | Path,
        model: Any,
        graph: Any,
        triplet_data: Any,
        config: TripletTrainerConfig | None = None,
        negative_sampling: NegativeSamplingConfig | None = None,
    ) -> dict[str, Any]:
        run_config = config or self.config
        sampling_config = negative_sampling or self.negative_sampling
        device = self._resolve_device(run_config.device)
        graph = self._move_to_device(graph, device)
        model = self._move_to_device(model, device)

        checkpoint = torch.load(
            Path(run_dir) / "best_model.pt",
            map_location=device,
            weights_only=False,
        )
        model.load_state_dict(checkpoint["model_state_dict"])
        eval_negative_cache = self._build_eval_negative_cache(
            triplet_data=triplet_data,
            graph=graph,
            sampling_config=sampling_config,
            seed=int(run_config.seed),
        )
        val_result = self._run_split(
            model=model,
            graph=graph,
            triplets=eval_negative_cache.split_triplets["val"],
            labels=eval_negative_cache.split_labels["val"],
            optimizer=None,
            training=False,
            batch_size=int(run_config.batch_size),
            threshold=float(run_config.threshold),
        )
        test_result = self._run_split(
            model=model,
            graph=graph,
            triplets=eval_negative_cache.split_triplets["test"],
            labels=eval_negative_cache.split_labels["test"],
            optimizer=None,
            training=False,
            batch_size=int(run_config.batch_size),
            threshold=float(run_config.threshold),
        )
        scenario_metrics = self._evaluate_test_scenarios(
            triplet_data=triplet_data,
            test_indices=torch.as_tensor(triplet_data.split_indices["test"], dtype=torch.long),
            test_result=test_result,
        )
        split_sizes = {
            split_name: {
                "positive": int(torch.as_tensor(triplet_data.split_indices[split_name]).numel()),
                "negative": int(eval_negative_cache.split_negative_triplets[split_name].size(0)),
            }
            for split_name in ("train", "val", "test")
        }
        return {
            "val": {
                "loss": val_result.loss,
                **val_result.metrics.to_dict(),
            },
            "test": {
                "loss": test_result.loss,
                **test_result.metrics.to_dict(),
            },
            "test_by_scenario": scenario_metrics,
            "split_sizes": split_sizes,
        }

    def _build_train_augmented_split(
        self,
        *,
        triplet_data: Any,
        graph: Any,
        sampling_config: NegativeSamplingConfig,
        seed: int,
        epoch: int,
    ) -> NegativeSamplingResult:
        if str(sampling_config.strategy).lower() == "random":
            epoch_seed = seed + epoch
        else:
            epoch_seed = seed
        return augment_triplet_splits_with_negatives(
            triplet_indices=triplet_data.triplet_indices,
            labels=triplet_data.labels,
            split_indices=triplet_data.split_indices,
            strategy=sampling_config.strategy,
            ratio=sampling_config.ratio,
            seed=epoch_seed,
            drug_pool=torch.arange(self._num_nodes(graph), dtype=torch.long),
        )

    def _build_eval_negative_cache(
        self,
        *,
        triplet_data: Any,
        graph: Any,
        sampling_config: NegativeSamplingConfig,
        seed: int,
    ) -> NegativeSamplingResult:
        return augment_triplet_splits_with_negatives(
            triplet_indices=triplet_data.triplet_indices,
            labels=triplet_data.labels,
            split_indices=triplet_data.split_indices,
            strategy=sampling_config.strategy,
            ratio=sampling_config.ratio,
            seed=seed,
            drug_pool=torch.arange(self._num_nodes(graph), dtype=torch.long),
        )

    def _run_split(
        self,
        *,
        model: Any,
        graph: Any,
        triplets: torch.Tensor,
        labels: torch.Tensor,
        optimizer: Any | None,
        training: bool,
        batch_size: int,
        threshold: float,
    ) -> TripletSplitResult:
        device = graph.x.device if hasattr(graph, "x") else None
        if device is not None:
            triplets = triplets.to(device)
            labels = labels.to(device)
        if training:
            model.train()
            if optimizer is None:
                raise ValueError("optimizer is required in training mode.")
            optimizer.zero_grad(set_to_none=True)
        else:
            model.eval()

        node_embeddings = self._encode_graph(model, graph)
        logits = self._score_triplet_batches(
            model=model,
            node_embeddings=node_embeddings,
            triplets=triplets,
            batch_size=batch_size,
        )
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            logits,
            labels.float(),
        )
        if training:
            loss.backward()
            optimizer.step()

        metrics = compute_binary_metrics(logits.detach(), labels.detach(), threshold=threshold)
        return TripletSplitResult(
            loss=float(loss.detach().cpu().item()),
            metrics=metrics,
            logits=logits.detach().cpu(),
            labels=labels.detach().cpu(),
        )

    def _encode_graph(self, model: Any, graph: Any) -> torch.Tensor:
        encode = getattr(model, "encode", None)
        if callable(encode):
            return encode(graph.x, graph.edge_index)
        encode_nodes = getattr(model, "encode_nodes", None)
        if callable(encode_nodes):
            return encode_nodes(graph.x, graph.edge_index)
        raise TypeError("Triplet model must implement encode() or encode_nodes().")

    def _score_triplet_batches(
        self,
        *,
        model: Any,
        node_embeddings: torch.Tensor,
        triplets: torch.Tensor,
        batch_size: int,
    ) -> torch.Tensor:
        if triplets.size(0) == 0:
            return torch.empty((0,), dtype=torch.float32, device=node_embeddings.device)
        if batch_size <= 0:
            raise ValueError("batch_size must be positive.")

        scorer = getattr(model, "score_triplets", None)
        if not callable(scorer):
            raise TypeError("Triplet model must implement score_triplets().")

        outputs = []
        for start in range(0, triplets.size(0), batch_size):
            triplet_batch = triplets[start : start + batch_size]
            outputs.append(torch.as_tensor(scorer(node_embeddings, triplet_batch)).reshape(-1).float())
        return torch.cat(outputs, dim=0)

    def _evaluate_test_scenarios(
        self,
        *,
        triplet_data: Any,
        test_indices: torch.Tensor,
        test_result: TripletSplitResult,
    ) -> dict[str, Any]:
        n_positive = int(test_indices.numel())
        positive_logits = test_result.logits[:n_positive]
        negative_logits = test_result.logits[n_positive:]
        scenario_names = ("S1", "S2")
        scenario_metrics: dict[str, Any] = {}

        for scenario_name in scenario_names:
            mask = torch.tensor(
                [
                    triplet_data.reaction_meta[int(index)]["scenario"] == scenario_name
                    for index in test_indices.tolist()
                ],
                dtype=torch.bool,
            )
            positive_count = int(mask.sum().item())
            if positive_count == 0:
                scenario_metrics[scenario_name] = {
                    "n_positive": 0,
                    "n_negative": int(negative_logits.numel()),
                    "metrics": None,
                }
                continue

            logits = torch.cat([positive_logits[mask], negative_logits], dim=0)
            labels = torch.cat(
                [
                    torch.ones(positive_count, dtype=torch.float32),
                    torch.zeros(int(negative_logits.numel()), dtype=torch.float32),
                ],
                dim=0,
            )
            metrics = compute_binary_metrics(logits, labels)
            scenario_metrics[scenario_name] = {
                "n_positive": positive_count,
                "n_negative": int(negative_logits.numel()),
                "metrics": metrics.to_dict(),
            }
        return scenario_metrics

    def _build_optimizer(self, model: Any, run_config: TripletTrainerConfig):
        encoder_params = [
            parameter for parameter in getattr(model, "encoder", model).parameters() if parameter.requires_grad
        ]
        head_params = [
            parameter for parameter in getattr(model, "head", model).parameters() if parameter.requires_grad
        ]
        head_param_ids = {id(parameter) for parameter in head_params}

        param_groups = []
        if head_params:
            param_groups.append(
                {
                    "params": head_params,
                    "lr": float(run_config.lr),
                    "weight_decay": float(run_config.weight_decay),
                }
            )
        encoder_only = [parameter for parameter in encoder_params if id(parameter) not in head_param_ids]
        if encoder_only:
            param_groups.append(
                {
                    "params": encoder_only,
                    "lr": float(run_config.lr) * float(run_config.encoder_lr_scale),
                    "weight_decay": float(run_config.weight_decay),
                }
            )
        if not param_groups:
            raise ValueError("Triplet model has no trainable parameters.")
        return torch.optim.Adam(param_groups)

    def _save_checkpoint(
        self,
        path: Path,
        *,
        model: Any,
        optimizer: Any,
        epoch: int,
        score: float,
        config: TripletTrainerConfig,
        negative_sampling: NegativeSamplingConfig,
        history: list[dict[str, Any]],
    ) -> None:
        checkpoint = {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "epoch": epoch,
            "best_score": score,
            "config": asdict(config),
            "negative_sampling": asdict(negative_sampling),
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
        if requested_device is None:
            return "cuda" if torch.cuda.is_available() else "cpu"
        if requested_device == "cuda" and not torch.cuda.is_available():
            return "cpu"
        return requested_device

    def _num_nodes(self, graph: Any) -> int:
        if hasattr(graph, "num_nodes") and graph.num_nodes is not None:
            return int(graph.num_nodes)
        if hasattr(graph, "x") and graph.x is not None:
            return int(graph.x.size(0))
        raise ValueError("Graph must define num_nodes or x.")
