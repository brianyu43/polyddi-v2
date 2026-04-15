# PolyDDI v2 — 재구축 계획서

## v1에서 배운 것

v1은 "작동하는 프로토타입"으로서 역할은 했지만, 논문 제출 수준에는 못 미쳤다.
핵심 문제를 세 층위로 분류한다.

### 설계 실수 (다시 만들어야 하는 이유)
- HGNN의 hyperedge가 2-node pairwise edge → 사실상 GCN과 동일 연산
- random edges > real edges ablation → message passing이 도움 안 됨이 드러남
- SAGE 0.938의 원인이 self-concatenation인지 fine-tuning인지 분리 안 됨
- 3-way split이 triplet-level random → drug-level generalization 검증 불가

### 엔지니어링 부채
- 05_train_hypergraph.py 725줄 만능 스크립트 (5개 approach 복붙)
- smiles_to_fingerprint() 등 함수 중복
- statsmodels 누락, wandb 미사용, 빈 utils/
- deprecated 02_build_graph.py 잔존
- GPU mini-batch 미지원

### 데이터 커버리지
- Drug name mapping 58.5% (577/987)
- Threshold sensitivity analysis 없음 (PRR 2×가 arbitrary)
- BH FDR 전부 통과 → 보정 효과 사실상 없음

---

## v2 설계 원칙

```
1. 모듈 우선: 한 파일이 한 책임만. 200줄 이하.
2. 실험 재현성: config YAML → 결과까지 single command.
3. 정직한 평가: drug-level split을 기본으로.
4. Hypergraph를 제대로: 3+ node hyperedge에 mechanistic 의미 부여.
5. 통계 방법론 견고화: threshold sweep + permutation test.
```

---

## 디렉토리 구조

```
polyddi-v2/
│
├── configs/                          # 실험 설정 (YAML)
│   ├── data/
│   │   ├── drugbank.yaml             # TDC DrugBank 설정
│   │   └── faers.yaml                # FAERS 분기, 필터 기준
│   ├── models/
│   │   ├── gcn_pairwise.yaml
│   │   ├── sage_pairwise.yaml
│   │   ├── rgcn_pairwise.yaml
│   │   ├── mlp_triplet.yaml
│   │   ├── hgnn_triplet.yaml
│   │   └── sage_triplet.yaml         # fine-tuned SAGE
│   └── sweep/
│       └── threshold_sensitivity.yaml
│
├── polyddi/
│   ├── __init__.py
│   │
│   ├── data/
│   │   ├── __init__.py
│   │   ├── tdc_loader.py             # TDC 데이터 로딩 + PyG 변환
│   │   ├── faers_miner.py            # FAERS 파싱 + 3-way mining
│   │   ├── faers_mapper.py           # FAERS→DrugBank 매핑 (RxNorm 포함)
│   │   ├── features.py               # Morgan FP, 분자 디스크립터
│   │   ├── hyperedge_builder.py      # mechanistic hyperedge 구축
│   │   ├── splits.py                 # drug-level / triplet-level split
│   │   └── dataset.py                # TripletDataset, PairDataset
│   │
│   ├── models/
│   │   ├── __init__.py
│   │   ├── encoders.py               # GCN, SAGE, GAT, R-GCN encoder
│   │   ├── decoders.py               # inner product, bilinear decoder
│   │   ├── triplet_heads.py          # symmetric polynomial, attention pooling
│   │   ├── hgnn.py                   # HGNN with proper higher-order edges
│   │   └── factory.py                # config → model 인스턴스 생성
│   │
│   ├── training/
│   │   ├── __init__.py
│   │   ├── trainer.py                # 범용 학습 루프 (pairwise / triplet)
│   │   ├── evaluator.py              # AUROC, AUPRC, F1, Precision@K
│   │   ├── callbacks.py              # early stopping, checkpointing, wandb
│   │   └── negative_sampling.py      # random, hard, type-constrained
│   │
│   ├── analysis/
│   │   ├── __init__.py
│   │   ├── signal_detection.py       # PRR, ROR, chi2, FDR, permutation test
│   │   ├── threshold_sweep.py        # sensitivity analysis 자동화
│   │   ├── oversmoothing.py          # MAD, cosine similarity 분석
│   │   └── case_study.py             # top-K triplet 출력 + 약사 검증 템플릿
│   │
│   └── utils/
│       ├── __init__.py
│       ├── config.py                 # YAML 로딩 + CLI override
│       ├── logging.py                # 로깅 설정
│       ├── reproducibility.py        # seed 고정, deterministic 설정
│       └── io.py                     # 저장/로딩 헬퍼
│
├── scripts/
│   ├── 01_prepare_data.py            # TDC 로딩 → graph + features
│   ├── 02_train_pairwise.py          # GCN/SAGE/R-GCN pairwise baseline
│   ├── 03_mine_faers.py              # FAERS mining + emergent filtering
│   ├── 04_map_drugs.py               # drug name mapping
│   ├── 05_build_hyperedges.py        # mechanistic hyperedge 구축
│   ├── 06_train_triplet.py           # MLP/HGNN/fine-tuned 3-way 모델
│   ├── 07_evaluate.py                # 전체 결과 취합 + 테이블 생성
│   └── reproduce.py                  # 전체 파이프라인 one-shot 실행
│
├── tests/
│   ├── test_features.py
│   ├── test_splits.py                # split leakage 검증
│   ├── test_symmetry.py              # permutation invariance 검증
│   └── test_pipeline.py              # 합성 데이터 end-to-end
│
├── requirements.txt
├── pyproject.toml
└── README.md
```

---

## Phase 1: 데이터 파이프라인 (Day 1–5)

### 1.1 `polyddi/data/tdc_loader.py`

v1의 01_prepare_twosides.py를 모듈화. 변경점:

```python
class TDCLoader:
    """TDC DDI 데이터를 PyG Data로 변환."""

    def __init__(self, config: dict):
        self.dataset = config["dataset"]  # "drugbank" or "twosides"
        self.fp_bits = config.get("fp_bits", 1024)
        self.fp_radius = config.get("fp_radius", 2)

    def load(self) -> dict:
        """Returns {data, drug_id_map, drug_smiles, edge_types, split_edges, stats}"""
        ...

    def _compute_features(self, drug_smiles, drug_id_map) -> torch.Tensor:
        """Morgan FP. 유일한 fingerprint 함수 — 중복 제거."""
        ...
```

v1과 동일하되, fingerprint 함수를 `features.py`로 분리.

### 1.2 `polyddi/data/features.py`

```python
def smiles_to_morgan(smiles: str, nbits: int = 1024, radius: int = 2) -> np.ndarray | None:
    """SMILES → Morgan FP. 프로젝트 전체에서 이것만 사용."""

def smiles_to_descriptors(smiles: str) -> np.ndarray | None:
    """RDKit 2D descriptors (200-dim). Morgan FP 대비 ablation용."""

def build_feature_matrix(drug_smiles: dict, drug_id_map: dict,
                         method: str = "morgan", **kwargs) -> torch.Tensor:
    """약물 피처 매트릭스 생성. method: morgan, descriptors, combined."""
```

### 1.3 `polyddi/data/splits.py` — 핵심 변경

v1의 최대 약점. Drug-level split을 기본으로 한다.

```python
def triplet_random_split(triplets, labels, test_ratio=0.2, val_ratio=0.1, seed=42):
    """v1 방식. Baseline으로만 사용."""

def triplet_drug_split(triplets, labels, test_ratio=0.2, val_ratio=0.1, seed=42):
    """Drug-level split: test set의 triplet에 포함된 약물 중
    최소 1개는 train에 등장하지 않음.

    구현:
    1. 모든 unique drug 수집
    2. 20% drug를 test-exclusive로 할당
    3. test-exclusive drug를 포함하는 triplet → test set
    4. 나머지에서 val 분리

    이렇게 하면 cold-start 약물에 대한 일반화 성능 측정 가능.
    성능이 떨어지는 건 당연하고, 그게 오히려 honest limitation."""

def triplet_reaction_split(triplets, labels, reactions, test_ratio=0.2, seed=42):
    """Reaction-level split: 특정 부작용이 test에만 등장.
    가장 어려운 시나리오 — 새로운 부작용 예측."""
```

**테스트 필수**: `tests/test_splits.py`에서 split leakage 자동 검증.

```python
def test_drug_split_no_leakage():
    """train drug set ∩ test-exclusive drug set == ∅ 확인."""
```

### 1.4 `polyddi/data/faers_mapper.py` — 매핑률 개선

v1의 58.5% → 목표 75%+.

```python
class FAERSDrugMapper:
    """4-pass matching + RxNorm API 활용."""

    def match(self, faers_names, drug_id_map):
        # Pass 1: 직접 매칭 (v1 동일)
        # Pass 2: salt-form 제거 (v1 동일)
        # Pass 3: RxNorm API — FAERS name → RxCUI → DrugBank ID
        #         https://rxnav.nlm.nih.gov/REST/rxcui.json?name=...
        # Pass 4: Fuzzy matching (Levenshtein ≤ 2) + 수동 검증 리스트 출력
        ...
```

RxNorm API는 무료이고 rate limit도 넉넉하다 (초당 20회).
Pass 4의 fuzzy match는 자동 적용하지 않고, 후보 리스트를 CSV로 출력해서
수동 검증 후 `data/manual_mappings.json`에 추가하는 워크플로우.

---

## Phase 2: 모델 아키텍처 (Day 6–10)

### 2.1 `polyddi/models/encoders.py`

v1의 DDI_GCN, DDI_SAGE를 통합. R-GCN 추가.

```python
class DrugEncoder(torch.nn.Module):
    """범용 GNN drug encoder. config로 conv type 결정."""

    def __init__(self, conv_type: str, in_channels: int,
                 hidden_channels: int, out_channels: int,
                 num_layers: int = 2, dropout: float = 0.3,
                 num_relations: int = None):  # R-GCN용
        ...
        # conv_type: "gcn", "sage", "gat", "rgcn"
        # JK connection은 num_layers > 2일 때만 자동 활성화
```

### 2.2 `polyddi/models/triplet_heads.py` — 핵심 확장

v1의 symmetric polynomial만 있던 것에 attention pooling 추가.

```python
class SymmetricPolynomialHead(torch.nn.Module):
    """v1의 e1, e2, e3. 기본 baseline."""

class AttentionPoolHead(torch.nn.Module):
    """Set Transformer 스타일 attention pooling.

    z_a, z_b, z_c를 set으로 취급 →
    self-attention → weighted sum → classifier.
    순서 불변성 유지하면서 약물 간 상호작용 패턴 학습 가능."""

    def __init__(self, emb_dim, num_heads=4, hidden_dim=128):
        self.attention = torch.nn.MultiheadAttention(emb_dim, num_heads, batch_first=True)
        self.classifier = torch.nn.Sequential(
            torch.nn.Linear(emb_dim, hidden_dim),
            torch.nn.ReLU(),
            torch.nn.Dropout(0.3),
            torch.nn.Linear(hidden_dim, 2),
        )

    def forward(self, z_a, z_b, z_c):
        # [batch, 3, emb_dim]으로 stack
        x = torch.stack([z_a, z_b, z_c], dim=1)
        attended, _ = self.attention(x, x, x)
        # Permutation-invariant pooling: mean over set dimension
        pooled = attended.mean(dim=1)
        return self.classifier(pooled)

class HybridHead(torch.nn.Module):
    """Symmetric polynomial + attention 결합.
    e1/e2/e3를 attention output에 concat."""
```

### 2.3 `polyddi/models/hgnn.py` — Hypergraph를 제대로

v1의 가장 큰 설계 실수를 수정한다.

```python
class MechanisticHGNN(torch.nn.Module):
    """진짜 higher-order hyperedge를 사용하는 HGNN.

    Hyperedge 유형:
    1. CYP enzyme substrate groups (3-10 drugs per hyperedge)
       - 같은 CYP3A4 기질 약물 → competitive inhibition 위험
    2. ATC 4th-level groups (약리학적 동일 클래스)
       - 동일 mechanism 약물 → additive toxicity
    3. Drug-target clusters (같은 target에 작용하는 약물 그룹)
       - 같은 receptor에 작용 → synergistic/antagonistic effects
    4. Pairwise DDI edges (v1 방식, baseline으로 유지)

    각 유형별 별도 HGNNConv → concat/attention → classifier.
    """
```

### 2.4 `polyddi/data/hyperedge_builder.py`

```python
class HyperedgeBuilder:
    """DrugBank + external DB에서 mechanistic hyperedge 구축."""

    def build_cyp_hyperedges(self, drug_enzymes: pd.DataFrame) -> list:
        """CYP450 isoform별 기질/억제제 그룹.
        DrugBankParser.parse_enzymes()의 출력 활용.

        예: CYP3A4 기질 = [midazolam, simvastatin, cyclosporine, ...]
        → 하나의 hyperedge (3+ nodes)."""

    def build_atc_hyperedges(self, drug_atc: dict, level: int = 4) -> list:
        """ATC 코드 기반 약물 그룹.
        level=4: 약리학적 하위 그룹 (가장 유의미한 단위).

        예: N05BA (벤조디아제핀계 항불안제) = [diazepam, lorazepam, alprazolam, ...]
        → 하나의 hyperedge."""

    def build_target_hyperedges(self, drug_targets: pd.DataFrame,
                                 min_drugs: int = 3) -> list:
        """동일 target에 작용하는 약물 그룹.
        min_drugs: target당 최소 약물 수 (너무 적으면 의미 없음)."""

    def build_all(self) -> dict:
        """모든 유형의 hyperedge를 구축.
        Returns: {type_name: [hyperedge_list], ...}"""
```

이 데이터는 DrugBank XML에서 가져올 수 있다.
`graph_builder.py`의 DrugBankParser가 이미 enzyme, target 파서를 갖고 있으니 연결만 하면 됨.

---

## Phase 3: 학습 인프라 (Day 11–14)

### 3.1 `polyddi/training/trainer.py`

v1의 05_train_hypergraph.py에서 5번 복붙된 학습 루프를 하나로 통합.

```python
class Trainer:
    """범용 학습 루프. Pairwise와 triplet 모두 지원."""

    def __init__(self, model, optimizer, scheduler, callbacks, device, config):
        ...

    def train(self, train_data, val_data, epochs):
        for epoch in range(1, epochs + 1):
            loss = self._train_step(train_data)
            if epoch % self.config["eval_every"] == 0:
                metrics = self._eval_step(val_data)
                for cb in self.callbacks:
                    cb.on_eval(epoch, loss, metrics)
                if self._should_stop():
                    break

    def _train_step(self, data):
        """Override point. PairwiseTrainer / TripletTrainer에서 구현."""
        raise NotImplementedError

    def _eval_step(self, data):
        raise NotImplementedError


class PairwiseTrainer(Trainer):
    """Link prediction 학습. BCE loss."""

class TripletTrainer(Trainer):
    """3-way 예측 학습. CE loss. Mini-batch 지원."""
    # v1에서 전체 triplet을 한 번에 GPU 올리던 것을 수정
    # DataLoader 기반으로 mini-batch 처리
```

### 3.2 `polyddi/training/callbacks.py`

```python
class EarlyStopping:
    """patience 기반 early stopping."""

class ModelCheckpoint:
    """val AUROC 기준 best model 저장."""

class WandbLogger:
    """wandb 연동. config에 wandb.enabled=true일 때만 활성화."""

class MetricHistory:
    """학습 히스토리를 JSON으로 저장."""
```

### 3.3 `polyddi/training/negative_sampling.py`

```python
def random_negatives(pos_triplets, num_drugs, neg_ratio=1.0, seed=42):
    """완전 랜덤 3-약물 조합."""

def hard_negatives(pos_triplets, num_drugs, neg_ratio=1.0, seed=42):
    """v1 방식. Positive에서 약물 1개 교체."""

def type_constrained_negatives(pos_triplets, drug_atc, neg_ratio=1.0, seed=42):
    """같은 ATC 계열 내에서 교체. False negative 위험 감소.
    완전히 다른 계열 약물은 trivial negative이므로 제외."""
```

---

## Phase 4: 통계 분석 강화 (Day 15–18)

### 4.1 `polyddi/analysis/signal_detection.py`

v1의 FAERSMiner.compute_prr + filter_emergent를 분리하고 확장.

```python
class SignalDetector:
    def compute_prr(self, triplet_df, cases) -> pd.DataFrame:
        """v1과 동일."""

    def filter_emergent(self, signals_df, cases, config) -> pd.DataFrame:
        """Configurable thresholds. v1처럼 하드코딩 안 함.
        config: {prr_ratio: 2.0, max_pair_prr: 2.0, min_reports: 3}"""

    def permutation_test(self, signals_df, cases, n_perm=1000, seed=42):
        """FDR 대안. Drug label을 permute → null distribution 구축.
        BH가 전부 통과하는 문제 보완."""
```

### 4.2 `polyddi/analysis/threshold_sweep.py`

```python
class ThresholdSweeper:
    """PRR ratio threshold를 {1.5, 2.0, 2.5, 3.0}으로 변화시키면서
    emergent signal 수, mapped triplet 수, 모델 성능 변화를 기록.

    출력: threshold_sensitivity.csv
    | threshold | n_signals | n_mapped | auroc_sage | auroc_hgnn |
    |-----------|-----------|----------|------------|------------|
    | 1.5       | 35,000    | 18,000   | 0.92       | 0.83       |
    | 2.0       | 21,999    | 12,415   | 0.94       | 0.85       |
    | 2.5       | 15,000    | 9,000    | 0.95       | 0.86       |
    | 3.0       | 10,000    | 6,000    | 0.95       | 0.87       |

    이 표가 reviewer의 'why 2×?' 질문에 대한 답이 된다."""
```

### 4.3 `polyddi/analysis/oversmoothing.py`

v1에서 발견한 over-smoothing 현상을 정량 분석.

```python
def compute_mad(embeddings: np.ndarray) -> float:
    """Mean Average Distance. 낮으면 over-smoothing."""

def compute_cosine_similarity_distribution(embeddings: np.ndarray) -> dict:
    """임베딩 간 cosine similarity 분포.
    모든 약물이 비슷해지면 peaked at 1.0."""

def layer_wise_analysis(model, data, device) -> list[dict]:
    """각 GNN 레이어 출력에서 MAD, cosine sim 측정.
    SAGE vs GCN vs GAT 비교."""
```

---

## Phase 5: 실험 설계 (Day 19–25)

### 5.1 실험 매트릭스

```
═══════════════════════════════════════════════════════════════
Experiment 1: Pairwise DDI Baseline
═══════════════════════════════════════════════════════════════
Models: GCN, SAGE, GAT, R-GCN
Features: Morgan FP 1024
Split: TDC standard
Seeds: 42, 123, 456
Metric: AUROC, AUPRC, F1

═══════════════════════════════════════════════════════════════
Experiment 2: 3-Way DDI — Main Results
═══════════════════════════════════════════════════════════════
Models:
  - Frozen embedding + MLP (symmetric polynomial)
  - Frozen embedding + MLP (attention pooling)
  - Fine-tuned SAGE + symmetric polynomial
  - Fine-tuned SAGE + attention pooling
  - HGNN (pairwise edges only, v1 baseline)
  - HGNN (mechanistic hyperedges)
  - HGNN (pairwise + mechanistic combined)
Split: drug-level (primary), triplet-random (secondary)
Negatives: hard (primary), random (ablation)
Seeds: 42, 123, 456
Metric: AUROC, AUPRC

═══════════════════════════════════════════════════════════════
Experiment 3: Ablation Studies
═══════════════════════════════════════════════════════════════
A) Feature ablation: Morgan FP vs descriptors vs combined
B) Negative sampling: random vs hard vs type-constrained
C) Split strategy: triplet-random vs drug-level
D) Hyperedge types: CYP only / ATC only / target only / all
E) Over-smoothing: layer-wise MAD for GCN vs SAGE vs GAT
F) SAGE frozen vs fine-tuned (v1에서 빠졌던 실험)
G) Threshold sensitivity: PRR ratio {1.5, 2.0, 2.5, 3.0}

═══════════════════════════════════════════════════════════════
Experiment 4: Case Study
═══════════════════════════════════════════════════════════════
Top 20 by report count (v1 Round 2 동일 방식)
Top 20 by model confidence (새로 추가)
Top 20 by PRR ratio (통계적으로 가장 강한 신호)
→ 총 60개 (중복 제거 후) 약사 검증
```

### 5.2 `scripts/reproduce.py`

```python
"""전체 파이프라인 one-shot 재현.

Usage:
    python scripts/reproduce.py                    # 전체
    python scripts/reproduce.py --phase data       # 데이터만
    python scripts/reproduce.py --phase pairwise   # pairwise만
    python scripts/reproduce.py --phase triplet    # 3-way만
    python scripts/reproduce.py --seeds 42 123 456 # 특정 seed
"""

PIPELINE = [
    ("data",     "scripts/01_prepare_data.py",      "configs/data/drugbank.yaml"),
    ("pairwise", "scripts/02_train_pairwise.py",     "configs/models/sage_pairwise.yaml"),
    ("faers",    "scripts/03_mine_faers.py",         "configs/data/faers.yaml"),
    ("mapping",  "scripts/04_map_drugs.py",          None),
    ("hyper",    "scripts/05_build_hyperedges.py",   None),
    ("triplet",  "scripts/06_train_triplet.py",      "configs/models/sage_triplet.yaml"),
    ("eval",     "scripts/07_evaluate.py",           None),
]

def run_pipeline(phase=None, seeds=[42, 123, 456]):
    for step_name, script, config in PIPELINE:
        if phase and step_name != phase:
            continue
        for seed in seeds:
            run(f"python {script} --config {config} --seed {seed}")

    # 결과 취합
    aggregate_results(seeds)
    print_table()
```

### 5.3 Config 예시: `configs/models/sage_triplet.yaml`

```yaml
# Model
encoder:
  type: sage
  hidden_channels: 128
  out_channels: 64
  num_layers: 2
  dropout: 0.3

head:
  type: symmetric_polynomial  # or attention_pool, hybrid

# Training
training:
  lr: 0.001
  weight_decay: 1e-4
  epochs: 100
  batch_size: 256
  eval_every: 5
  patience: 15

# Data
data:
  split: drug_level    # or triplet_random
  negative: hard       # or random, type_constrained
  neg_ratio: 1.0

# Logging
wandb:
  enabled: true
  project: polyddi-v2
  tags: [sage, triplet, hard_neg, drug_split]
```

---

## Phase 6: 테스트 (전 Phase에 걸쳐 병행)

### 6.1 `tests/test_symmetry.py`

```python
def test_symmetric_polynomial_permutation_invariance():
    """forward(A,B,C) == forward(B,C,A) == forward(C,A,B) for all 6 permutations."""
    model = TripletPredictor(emb_dim=64)
    z = torch.randn(3, 64)
    from itertools import permutations
    outputs = [model(z[p[0]:p[0]+1], z[p[1]:p[1]+1], z[p[2]:p[2]+1])
               for p in permutations([0, 1, 2])]
    for o in outputs[1:]:
        assert torch.allclose(outputs[0], o, atol=1e-6)

def test_attention_pool_permutation_invariance():
    """AttentionPoolHead도 순서 불변 확인."""
```

### 6.2 `tests/test_splits.py`

```python
def test_drug_level_split_no_leakage():
    """test-exclusive drugs가 train에 절대 등장하지 않음."""

def test_triplet_split_label_balance():
    """train/val/test 모두 pos:neg 비율 동일."""
```

### 6.3 `tests/test_pipeline.py`

```python
def test_end_to_end_synthetic():
    """합성 데이터로 전체 파이프라인 실행.
    결과가 random보다 나은지 확인 (AUROC > 0.55)."""
```

---

## 일정

```
Day  1– 3: Phase 1 — 데이터 파이프라인 (tdc_loader, features, splits)
Day  4– 5: Phase 1 — FAERS mapper (RxNorm 연동)
Day  6– 8: Phase 2 — 모델 (encoders, triplet_heads, hgnn)
Day  9–10: Phase 2 — Hyperedge builder (CYP, ATC, target)
Day 11–14: Phase 3 — 학습 인프라 (trainer, callbacks, reproduce.py)
Day 15–18: Phase 4 — 통계 분석 (threshold sweep, permutation test)
Day 19–22: Phase 5 — 실험 실행 (Experiment 1–3)
Day 23–25: Phase 5 — Case study (Experiment 4) + 결과 정리
Day 26–28: 논문 초안 업데이트
```

---

## v1 → v2 변경 요약

| 항목 | v1 | v2 |
|------|----|----|
| Hyperedge | 2-node pairwise (= 일반 edge) | 3+ node mechanistic (CYP, ATC, target) |
| Split | triplet-random only | drug-level (primary) + random (secondary) |
| Drug mapping | 3-pass, 58.5% | 4-pass + RxNorm, 목표 75%+ |
| Negative sampling | random, hard | + type-constrained |
| Threshold | PRR 2× 고정 | sensitivity sweep {1.5, 2.0, 2.5, 3.0} |
| FDR | BH only (전부 통과) | + permutation test |
| Triplet head | symmetric polynomial only | + attention pool, hybrid |
| Over-smoothing | 정성적 관찰 | MAD + cosine sim 정량 분석 |
| 학습 코드 | 725줄 만능 스크립트 | Trainer 클래스 + config YAML |
| 재현성 | 수동 seed 변경 | reproduce.py one-shot |
| 테스트 | 없음 | symmetry, split leakage, e2e |
| wandb | requirements에만 존재 | 실제 연동 |
| Frozen SAGE | 안 해봄 | ablation에 포함 |
| R-GCN | edge_types 만들어놓고 안 씀 | 실험에 포함 |
| Case study | top 20 by count | + top 20 by confidence, by PRR |

---

## 핵심 기술 판단 포인트

### SAGE가 v2에서도 이길 것인가?

아마 그렇다. DDI 그래프의 avg degree=224는 극단적으로 dense하고,
SAGE의 self-concatenation (h_self ‖ h_neighbor)이 identity 보존에 유리하다.
하지만 v2에서는 "왜"를 정량적으로 보여줘야 한다:
- Layer-wise MAD 그래프 (GCN → 수렴, SAGE → 유지)
- Frozen SAGE vs Fine-tuned SAGE (fine-tuning 효과 분리)
- R-GCN (관계 유형 정보가 over-smoothing 완화에 기여하는지)

### Mechanistic hyperedge가 실제로 도움이 될 것인가?

보장은 없다. CYP 기질 그룹이 DDI 예측에 유의미한 건 약학적으로 당연하지만,
GNN이 이미 pairwise edge에서 그 정보를 캡처하고 있을 수 있다.
ablation (hyperedge type별 on/off)으로 증분 효과를 측정해야 한다.
"도움 안 됨"이라는 결과도 honest finding으로 논문에 쓸 수 있다.

### Drug-level split에서 성능 폭락이 예상됨

이건 사실상 확실하다. v1의 SAGE 0.938은 같은 약물이
train/test에 다 등장하기 때문에 가능했다.
Drug-level split에서 0.75~0.80이면 좋은 거고,
0.70 이하면 cold-start 문제를 명시적으로 논하면 된다.
이 "정직한 숫자"가 오히려 논문의 credibility를 높인다.
