# PolyDDI v2: Higher-Order Drug-Drug Interaction Prediction

**PolyDDI** is an open-source PyTorch framework for predicting emergent drug-drug-drug interactions — adverse effects that arise only when three or more drugs are taken together and cannot be predicted from any pairwise combination. It uses Graph Neural Networks (GraphSAGE) trained on DrugBank pairwise DDI data and mines higher-order interaction signals from FDA FAERS adverse-event reports, achieving **AUROC 0.763** on hard-negative 3-way DDI prediction with finetuned encoders.

## Key Results

| Setting | Test AUROC | Interpretation |
|---|---|---|
| Finetuned SAGE + Hard Neg | **0.763** | Realistic performance |
| Finetuned SAGE + Random Neg | 0.941 | Upper bound (trivial negatives) |
| Frozen SAGE + Hard Neg | 0.585 | Pairwise embedding alone |
| Random Split + Random Neg | 0.988 | Memorization ceiling |

Key findings:

- Permutation test confirms random negatives are trivial (shuffled AUROC 0.99, p=1.0)
- Hard negatives give honest performance: **0.763 AUROC**
- Finetuning encoder on triplet signal adds +0.178 over frozen (0.763 vs 0.585)
- Drug-level split reveals cold-start challenge (S1=null, all test triplets are S2)

## What This Project Shows

1. FAERS에서 통계적으로 유의한 emergent 3-drug interaction signal을 자동 추출할 수 있다
2. Pairwise DDI graph 위의 GNN embedding으로 3-way interaction을 부분적으로 예측할 수 있다
3. 이 접근의 ceiling은 hard negative 기준 AUROC 0.76이며, 한계는 transductive 구조에 있다

## Known Limitations

- **Transductive**: 그래프에 없는 신규 분자는 예측 불가
- **FAERS ground truth는 noisy**: 관찰 편향, 보고 편향, confounding
- **Drug-level split에서 S1 시나리오가 0**: split 구성의 한계
- **Trivial negative problem**: random negative sampling은 평가를 부풀림. hard negative가 더 정직한 지표

## Next Direction

Inductive molecular encoder (SMILES/atom-level GNN)로의 확장.
현재 v2 결과가 baseline 비교 대상이 됨.

## Quick Start

```bash
git clone https://github.com/brianyu43/PolyDDI.git
cd PolyDDI
git checkout v2
```

### Requirements

```bash
# conda environment
conda create -n polyddi python=3.11
conda activate polyddi
pip install torch==2.6.0+cpu -f https://download.pytorch.org/whl/cpu
pip install torch-geometric==2.7.0 PyTDC==1.1.15 "setuptools<81"
pip install pandas pyarrow pyyaml matplotlib
```

### Reproduce All Results

```bash
# Download FAERS raw data (8 quarters) into data/faers/raw/
# Then run the full pipeline:
python scripts/reproduce.py --seed 42 --faers-raw-dir data/faers/raw

# With skip for already-completed steps:
python scripts/reproduce.py --seed 42 --faers-raw-dir data/faers/raw --skip-existing
```

### Run Individual Steps

```bash
# Prepare DrugBank pairwise graph
python scripts/01_prepare_data.py --seed 42

# Build drug name vocabulary
python scripts/00_build_drugbank_vocabulary.py --drugbank-dir artifacts/data/drugbank/seed-42

# Mine FAERS signals (per quarter)
python scripts/03_mine_faers.py --config configs/data/faers.yaml --quarters 2023Q1 --seed 42

# Map to DrugBank space
python scripts/04_map_drugs.py --config configs/data/faers.yaml \
    --signal-dir artifacts/faers/signals/2023Q1/seed-42 \
    --drugbank-dir artifacts/data/drugbank/seed-42 --seed 42

# Merge all quarters
python scripts/05_merge_mapped_triplets.py --seed 42

# Prepare triplet dataset
python scripts/06_prepare_triplets.py \
    --merged-dir artifacts/faers/merged/seed-42 \
    --drugbank-dir artifacts/data/drugbank/seed-42 \
    --output-dir artifacts/faers/triplet_dataset/seed-42 --seed 42

# Train pairwise encoder
python scripts/02_train_pairwise.py --config configs/models/sage_pairwise.yaml --seed 42

# Train triplet model
python scripts/07_train_triplet.py \
    --config configs/models/finetuned_symmetric_triplet_hard.yaml \
    --triplet-dir artifacts/faers/triplet_dataset/seed-42 \
    --drugbank-dir artifacts/data/drugbank/seed-42 --seed 42
```

## Pipeline Overview

```
DrugBank (TDC)          FAERS (FDA)
     |                       |
01_prepare_data       03_mine_faers (x8 quarters)
     |                       |
00_build_vocabulary   04_map_drugs (x8 quarters)
     |                       |
     |               05_merge_mapped_triplets
     |                       |
     |               06_prepare_triplets
     |                       |
02_train_pairwise            |
     |                       |
     +-------+-------+-------+
             |
     07_train_triplet (x6 configs)
             |
     08_permutation_test
     09_analyze_results
     10_summary_table
     11_case_study
```

## Artifact Structure

```
artifacts/
  data/drugbank/seed-42/          # Pairwise graph, features, splits, vocabulary
  faers/
    signals/{quarter}/seed-42/    # Per-quarter FAERS signal mining results
    mapped/{quarter}/seed-42/     # Drug-mapped triplets per quarter
    merged/seed-42/               # Merged triplets across quarters
    triplet_dataset/seed-42/      # Final triplet dataset (drug_level split)
    triplet_dataset_random/seed-42/ # Random split variant
  runs/
    pairwise/sage/seed-42/        # Pairwise SAGE encoder checkpoint
    triplet/
      finetuned_symmetric/seed-42/      # Best config (random neg)
      finetuned_symmetric_hard/seed-42/ # Best config (hard neg)
      frozen_symmetric/seed-42/
      frozen_symmetric_hard/seed-42/
      finetuned_attention/seed-42/
      frozen_attention/seed-42/
      finetuned_symmetric_random_split/seed-42/
  analysis/
    permutation/                  # Permutation test results
    gap_analysis.json             # Val-test gap analysis
    learning_curves.png           # Training curves
    summary_table.csv             # All results in one table
    case_studies.json             # Top TP/FP/FN case studies
```

## Data Sources

- **DrugBank** (via TDC) -- pairwise DDI graph with 1,706 drugs and 191,808 edges
- **DrugBank Open Vocabulary** -- drug name/synonym mapping for FAERS linkage
- **FDA FAERS** -- 8 quarters (2023Q1-2024Q4) of adverse event reports

## Citation

```bibtex
@misc{polyddi2026,
  title   = {PolyDDI: Higher-Order Drug-Drug Interaction Prediction
             with Graph Neural Networks},
  year    = {2026},
  url     = {https://github.com/brianyu43/PolyDDI}
}
```

## License

MIT License
