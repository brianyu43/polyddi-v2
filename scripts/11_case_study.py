"""M5 Case Study: extract top TP/FP/FN triplets from a trained model.

Loads a trained triplet model checkpoint, runs inference on the test set,
and outputs the top-k highest-confidence true positives, false positives,
and false negatives with drug names and reaction metadata.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from polyddi.models import build_triplet_model
from polyddi.training import NegativeSamplingConfig, TripletTrainerConfig
from polyddi.training.negative_sampling import augment_triplet_splits_with_negatives
from polyddi.utils.config import load_config
from polyddi.utils.io import (
    ensure_dir,
    load_json,
    load_prepared_pairwise_data,
    load_prepared_triplet_data,
    save_json,
)
from polyddi.utils.logging import configure_logging, get_logger
from polyddi.utils.reproducibility import set_global_seed


LOGGER = get_logger(__name__)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract case study triplets.")
    parser.add_argument("--run-dir", required=True, help="Trained triplet run directory.")
    parser.add_argument("--config", required=True, help="Triplet model YAML config used for training.")
    parser.add_argument("--triplet-dir", required=True, help="Prepared triplet artifact directory.")
    parser.add_argument("--drugbank-dir", required=True, help="Prepared DrugBank artifact directory.")
    parser.add_argument("--output-dir", default="artifacts/analysis", help="Output directory.")
    parser.add_argument("--top-k", type=int, default=3, help="Number of cases per category.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> Path:
    configure_logging()
    args = parse_args(argv)
    config = load_config(args.config)
    set_global_seed(args.seed)

    run_dir = Path(args.run_dir)
    triplet_dir = Path(args.triplet_dir)
    drugbank_dir = Path(args.drugbank_dir)
    output_dir = ensure_dir(Path(args.output_dir))

    triplet_data = load_prepared_triplet_data(triplet_dir)
    pairwise_data = load_prepared_pairwise_data(drugbank_dir)
    in_channels = int(pairwise_data.graph.x.size(1))

    # Load vocabulary for drug name resolution
    vocab_path = drugbank_dir / "drugbank_vocabulary.json"
    vocab = load_json(vocab_path) if vocab_path.exists() else {}
    idx_to_name = _build_index_to_name(vocab, pairwise_data)

    # Build model and load checkpoint
    model = build_triplet_model(config, in_channels=in_channels)
    checkpoint = torch.load(run_dir / "best_model.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    # Build negative-augmented test set
    neg_config = NegativeSamplingConfig(
        strategy=str(config["negative_sampling"]["strategy"]).lower(),
        ratio=float(config["negative_sampling"]["ratio"]),
    )
    eval_cache = augment_triplet_splits_with_negatives(
        triplet_indices=triplet_data.triplet_indices,
        labels=triplet_data.labels,
        split_indices=triplet_data.split_indices,
        strategy=neg_config.strategy,
        ratio=neg_config.ratio,
        seed=args.seed,
        drug_pool=torch.arange(pairwise_data.graph.x.size(0), dtype=torch.long),
    )

    test_triplets = eval_cache.split_triplets["test"]
    test_labels = eval_cache.split_labels["test"]

    # Run inference
    with torch.no_grad():
        node_emb = model.encode(pairwise_data.graph.x, pairwise_data.graph.edge_index)
        logits = model.score_triplets(node_emb, test_triplets).reshape(-1)

    probs = torch.sigmoid(logits)
    preds = (probs >= 0.5).long()

    # Classify
    tp_mask = (preds == 1) & (test_labels == 1)
    fp_mask = (preds == 1) & (test_labels == 0)
    fn_mask = (preds == 0) & (test_labels == 1)

    n_positive = int(torch.as_tensor(triplet_data.split_indices["test"]).numel())

    cases = {
        "true_positives": _extract_cases(
            test_triplets, probs, tp_mask, idx_to_name,
            triplet_data.reaction_meta, triplet_data.split_indices["test"],
            n_positive, args.top_k, descending=True,
        ),
        "false_positives": _extract_cases(
            test_triplets, probs, fp_mask, idx_to_name,
            triplet_data.reaction_meta, triplet_data.split_indices["test"],
            n_positive, args.top_k, descending=True,
        ),
        "false_negatives": _extract_cases(
            test_triplets, probs, fn_mask, idx_to_name,
            triplet_data.reaction_meta, triplet_data.split_indices["test"],
            n_positive, args.top_k, descending=False,
        ),
    }

    summary = {
        "run_dir": str(run_dir),
        "config": str(args.config),
        "test_size": int(test_triplets.size(0)),
        "n_positive": n_positive,
        "n_negative": int(test_triplets.size(0)) - n_positive,
        "tp_count": int(tp_mask.sum()),
        "fp_count": int(fp_mask.sum()),
        "fn_count": int(fn_mask.sum()),
        "tn_count": int(((preds == 0) & (test_labels == 0)).sum()),
        "cases": cases,
    }

    json_path = output_dir / "case_studies.json"
    save_json(summary, json_path)
    LOGGER.info("Case studies written to %s", json_path)

    md_path = output_dir / "case_studies.md"
    _write_markdown(summary, md_path)
    LOGGER.info("Case studies markdown written to %s", md_path)

    return output_dir


def _build_index_to_name(vocab: dict, pairwise_data) -> dict[int, str]:
    """Build node index -> drug name mapping."""
    idx_to_name: dict[int, str] = {}
    if not vocab:
        return idx_to_name

    # vocab is {drugbank_id: {name, synonyms, ...}}
    # pairwise_data might have metadata with node-to-drugbank mapping
    metadata_path = Path("artifacts/data/drugbank/seed-42/metadata.json")
    if metadata_path.exists():
        metadata = load_json(metadata_path)
        node_names = metadata.get("node_names", [])
        dbid_to_name = {}
        for dbid, info in vocab.items():
            if isinstance(info, dict):
                dbid_to_name[dbid] = info.get("name", dbid)
            else:
                dbid_to_name[dbid] = str(info)
        for i, node_id in enumerate(node_names):
            idx_to_name[i] = dbid_to_name.get(node_id, node_id)
    return idx_to_name


def _extract_cases(
    triplets: torch.Tensor,
    probs: torch.Tensor,
    mask: torch.Tensor,
    idx_to_name: dict[int, str],
    reaction_meta: list[dict],
    test_indices: list[int],
    n_positive: int,
    top_k: int,
    descending: bool,
) -> list[dict]:
    if mask.sum() == 0:
        return []

    indices = mask.nonzero(as_tuple=True)[0]
    scores = probs[indices]
    sorted_order = torch.argsort(scores, descending=descending)
    top_indices = indices[sorted_order[:top_k]]

    cases = []
    for idx in top_indices:
        idx_val = int(idx)
        triplet = triplets[idx_val].tolist()
        drug_names = [idx_to_name.get(d, f"drug_{d}") for d in triplet]

        meta = {}
        if idx_val < n_positive:
            original_idx = test_indices[idx_val] if idx_val < len(test_indices) else None
            if original_idx is not None and original_idx < len(reaction_meta):
                meta = reaction_meta[original_idx]

        cases.append({
            "drug_indices": triplet,
            "drug_names": drug_names,
            "score": float(probs[idx_val]),
            "reaction_meta": meta,
        })
    return cases


def _write_markdown(summary: dict, path: Path) -> None:
    lines = ["# Case Studies", ""]
    lines.append(f"Run: `{summary['run_dir']}`")
    lines.append(f"Test set: {summary['n_positive']} positive, {summary['n_negative']} negative")
    lines.append(f"TP={summary['tp_count']}, FP={summary['fp_count']}, FN={summary['fn_count']}, TN={summary['tn_count']}")
    lines.append("")

    for category, label in [("true_positives", "True Positives (highest confidence correct)"),
                            ("false_positives", "False Positives (highest confidence wrong)"),
                            ("false_negatives", "False Negatives (missed, lowest score)")]:
        lines.append(f"## {label}")
        lines.append("")
        cases = summary["cases"].get(category, [])
        if not cases:
            lines.append("(none)")
            lines.append("")
            continue
        for i, case in enumerate(cases, 1):
            names = " + ".join(case["drug_names"])
            lines.append(f"**{i}. {names}**")
            lines.append(f"- Score: {case['score']:.4f}")
            lines.append(f"- Drug indices: {case['drug_indices']}")
            meta = case.get("reaction_meta", {})
            if meta:
                reactions = meta.get("reactions", meta.get("reaction", ""))
                scenario = meta.get("scenario", "")
                if reactions:
                    lines.append(f"- Reactions: {reactions}")
                if scenario:
                    lines.append(f"- Scenario: {scenario}")
            lines.append("")

    with open(path, "w") as f:
        f.write("\n".join(lines))


if __name__ == "__main__":
    main()
