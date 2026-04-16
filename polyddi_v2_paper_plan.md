# PolyDDI v2 — bioRxiv 논문 준비 계획

## 논문 포지셔닝

**핵심 프레이밍**: "Triplet DDI prediction은 이만큼 어렵다 — 정직한 평가 프레임워크 + 최초의 3-drug emergent interaction dataset"

**제목 후보**:
- "Honest Evaluation of Emergent Three-Drug Interaction Prediction from FAERS"
- "Beyond Pairwise: Mining and Predicting Emergent Three-Drug Interactions"
- "How Hard Is Triplet DDI Prediction? A Benchmark with Hard Negatives and Cold-Start Evaluation"

**기여 축 3개**:
1. FAERS 기반 3-drug emergent signal mining pipeline + 공개 dataset
2. 정직한 평가 프레임워크 (hard negative, drug-level split, permutation test)
3. Pairwise-to-triplet transfer learning baseline + transductive 한계의 정량적 측정

---

## 현재 있는 것 (v2 완료분)

- [x] FAERS 8 quarter 파싱 + signal mining pipeline
- [x] DrugBank vocabulary 매핑 (82.4% rate)
- [x] 2,542 unique mapped triplets
- [x] GCN/SAGE pairwise pretraining (M2)
- [x] Triplet head 2종 (SymmetricPolynomial, AttentionPool)
- [x] Frozen/Finetuned × Symmetric/Attention 4-config 실험
- [x] Random/Hard negative 비교
- [x] Random/Drug-level split 비교
- [x] Permutation test (label shuffle)
- [x] 최종 결과: AUROC 0.763 (hard neg + drug-level split)

---

## 추가 필요 작업

### 1. 외부 Baseline 비교 [필수]

v2의 가장 큰 약점. 현재 self-comparison만 있고 외부 모델과의 비교가 없음.

#### 1-A. Simple baseline — Morgan FP + Random Forest
- **목적**: "GNN이 필요한가?" sanity check
- **방법**: 3 drug의 Morgan FP를 concatenate (또는 sum) → sklearn RandomForestClassifier
- **기대**: GCN보다 낮아야 정상. 만약 비슷하면 GCN의 가치에 의문 → 이것도 발견으로서 가치 있음
- **난이도**: 낮음 (1-2일)
- **우선순위**: ★★★

#### 1-B. Pairwise 모델의 naive triplet 확장
- **목적**: "기존 pairwise 모델을 triplet에 적용하면 어떤가?"
- **방법**: pairwise DDI 모델(DeepDDI 또는 MHCADDI)로 3개 pair score 계산 → 평균 or max로 triplet score 생성
  - score(A,B,C) = mean(score(A,B), score(A,C), score(B,C))
  - 또는 score(A,B,C) = max(score(A,B), score(A,C), score(B,C))
- **기대**: v2 triplet head보다 낮아야 "triplet-specific modeling이 의미 있다"는 증거
- **난이도**: 중간 (공개 코드 가져와서 적용, 3-5일)
- **우선순위**: ★★★

#### 1-C. GNN baseline 변형 — GAT encoder
- **목적**: encoder 선택의 영향 측정
- **방법**: GCN 자리에 GAT (Graph Attention Network) 넣고 동일 조건 실험
- **기대**: 소폭 차이 예상. 큰 차이 나면 architecture sensitivity 분석
- **난이도**: 낮음 (factory 패턴 있으니 encoder 추가만, 2-3일)
- **우선순위**: ★★

#### 1-D. Fingerprint similarity baseline
- **목적**: "학습 없이 구조 유사도만으로 얼마나 되나?"
- **방법**: 3 drug의 Morgan FP pairwise Tanimoto → 평균 → threshold
- **기대**: AUROC ~0.5-0.6 (random에 가까울 것). 학습 모델의 존재 가치 확인
- **난이도**: 매우 낮음 (1일)
- **우선순위**: ★★★

**최종 비교 테이블 목표**:

| Model | Split | Neg | Test AUROC | Test AUPRC |
|-------|-------|-----|------------|------------|
| Tanimoto similarity | drug_level | hard | ? | ? |
| Morgan FP + RF | drug_level | hard | ? | ? |
| Pairwise avg (DeepDDI) | drug_level | hard | ? | ? |
| **PolyDDI v2 (ours)** | **drug_level** | **hard** | **0.763** | **0.725** |
| PolyDDI v2 (ours) | drug_level | random | 0.941 | 0.948 |
| PolyDDI v2 (ours) | random | random | 0.988 | 0.991 |

---

### 2. Case Study [필수]

임상적 plausibility를 보여주는 핵심 섹션. 약사 background가 드러나야 하는 곳.

#### 2-A. True positive 분석 (2-3건)
- **방법**: 모델이 높은 confidence로 맞춘 test triplet 중에서 약리학적으로 설명 가능한 것 선택
- **분석 내용 (각 case마다)**:
  - 3 drug의 약리학적 프로파일 (target, CYP, mechanism)
  - 왜 pairwise에서는 안 나오고 triplet에서 emergent한지 설명
  - 예: "Drug A가 CYP3A4 억제 → Drug B 혈중 농도 상승 → Drug C의 QT 연장 효과와 additive"
  - FAERS에서의 실제 보고 건수
  - 관련 문헌 reference (있으면)
- **난이도**: 중간 (약리학 지식 필요, 문헌 조사 3-5일)
- **우선순위**: ★★★

#### 2-B. False positive 분석 (1-2건)
- **방법**: 모델이 높은 confidence로 예측했지만 실제 positive가 아닌 것
- **분석 내용**:
  - 왜 모델이 착각했을 가능성 (구조 유사성? 그래프 위치?)
  - FAERS에서 보고 안 됐을 가능성 (under-reporting) vs 실제로 안전한 조합
- **목적**: 모델의 한계를 솔직히 보여줌 → reviewer 신뢰 확보
- **우선순위**: ★★

#### 2-C. False negative 분석 (1건)
- **방법**: 알려진 위험 triplet인데 모델이 놓친 것
- **분석**: 왜 놓쳤는지 (coverage 부족? drug-level split으로 해당 drug이 train에 없었나?)
- **우선순위**: ★

---

### 3. Dataset 공개 [필수]

논문의 기여 중 하나가 "최초의 3-drug emergent interaction dataset". 이걸 실제로 공개해야 함.

#### 3-A. HuggingFace Datasets 업로드
- **포함할 것**:
  - merged_triplets.parquet (2,542 triplets)
  - DrugBank ID → SMILES 매핑
  - Train/Val/Test split indices (drug-level split, seed=42)
  - Negative sampling code 또는 pre-sampled negatives
- **format**: Parquet + JSON metadata
- **license**: CC BY 4.0 (연구 목적 open)
- **난이도**: 낮음 (2-3일)
- **우선순위**: ★★★

#### 3-B. Data card 작성
- Dataset 크기, 출처, 생성 과정
- Known limitations (FAERS reporting bias, mapping coverage)
- Intended use / misuse warnings
- **우선순위**: ★★★

#### 3-C. Reproducibility package
- GitHub repo cleanup
- README에 "논문 결과 재현" 섹션
- `scripts/reproduce_paper.sh` — 전체 파이프라인 한 번에 돌리는 스크립트
- Random seed 고정 확인
- **우선순위**: ★★★

---

### 4. 임상 Motivation 강화 [필수]

#### 4-A. Introduction에 구체적 사례 추가
- **현재**: "65세 이상 미국인의 67%가 5개 이상 약 복용"
- **추가 필요**:
  - 실제 3-drug interaction으로 인한 adverse event 사례 (문헌에서 1-2건)
  - Polypharmacy의 조합 폭발 숫자: 5개 약의 3-drug 조합 = C(5,3) = 10개
  - 현행 DDI checker(Lexicomp, Micromedex 등)가 pairwise만 지원한다는 gap
  - "clinician이 실제로 이 도구를 어떻게 쓸 수 있나" use scenario
- **난이도**: 낮음 (문헌 조사 2-3일)
- **우선순위**: ★★★

#### 4-B. Discussion에 임상적 함의 섹션
- 모델의 현실적 용도: screening tool (높은 recall) vs 확정 진단 (높은 precision)
- Threshold 선택의 임상적 의미
- "이 시스템을 실제 EMR에 통합하려면 뭐가 더 필요한가"
- **우선순위**: ★★

---

### 5. 논문 구조 (Sections)

```
Title
Abstract (250 words)

1. Introduction
   1.1 Polypharmacy와 3-drug interaction 문제
   1.2 기존 DDI prediction의 한계 (pairwise 편향)
   1.3 평가 방법론의 문제 (random negative, random split)
   1.4 Our contributions (3가지)

2. Related Work
   2.1 Pairwise DDI prediction (Decagon, DeepDDI, MHCADDI, SumGNN)
   2.2 FAERS mining 관련 연구
   2.3 Multi-drug interaction 시도 (거의 없음 → gap 강조)

3. Methods
   3.1 FAERS Emergent Signal Mining
       - 4-pass pipeline
       - PRR/chi2/emergent filter
   3.2 Drug Mapping
       - DrugBank vocabulary CSV
       - 3-stage matching
   3.3 Pairwise Pretraining
       - TDC DrugBank, GCN/SAGE encoder
   3.4 Triplet Model
       - Transfer learning setup
       - SymmetricPolynomial / AttentionPool head
       - Frozen vs Finetuned
   3.5 Evaluation Framework
       - Drug-level split (leakage 방지)
       - Hard negative sampling
       - Permutation test

4. Experiments
   4.1 Dataset statistics
   4.2 External baseline 비교
   4.3 Ablation: negative sampling 전략
   4.4 Ablation: split 전략
   4.5 Ablation: frozen vs finetuned
   4.6 Permutation test 결과

5. Case Studies
   5.1 True positive 분석 (2-3건)
   5.2 Error analysis (1-2건)

6. Discussion
   6.1 "0.941은 허상이다" — 평가 방법론 비판
   6.2 Transductive 한계와 향후 방향
   6.3 임상적 함의와 한계
   6.4 FAERS data quality limitations

7. Conclusion

Appendix
   A. Dataset details + data card
   B. Hyperparameter settings
   C. 추가 실험 결과
```

---

### 6. 있으면 좋지만 필수 아닌 것

#### 6-A. Multi-source validation
- JADER (일본 FAERS 대응)에서 같은 pipeline 돌려보기
- 같은 triplet이 발견되는지 cross-validation
- **가치**: 높음 (방법론 robustness 증명)
- **비용**: 높음 (JADER 파싱 새로 구현)
- **판단**: 시간 없으면 "future work"으로 기술

#### 6-B. Drug class별 성능 분석
- ATC code 기준으로 "어떤 drug class가 잘 잡히고 어떤 class가 안 잡히나"
- Coverage bias 시각화
- **가치**: 중간 (reviewer가 좋아할 분석이지만 필수 아님)

#### 6-C. Triplet size별 분석
- 3-drug에서 4-drug, 5-drug으로 확장 가능성
- 최소한 "4-drug으로 확장하면 데이터가 이렇게 줄어든다" 통계만이라도
- **가치**: 낮음 (future work에 두기)

---

## 타임라인

### Phase 1: 실험 보완 (2-3주)

| 주차 | 작업 | 산출물 |
|------|------|--------|
| Week 1 | Fingerprint similarity baseline 구현 | baseline_tanimoto.py |
| Week 1 | Morgan FP + RF baseline 구현 | baseline_rf.py |
| Week 2 | Pairwise naive triplet 확장 baseline | baseline_pairwise_avg.py |
| Week 2 | GAT encoder 추가 (optional) | encoders.py 업데이트 |
| Week 3 | 전체 비교 테이블 생성 | comparison_table.json |

### Phase 2: Case study + 임상 보강 (1-2주)

| 주차 | 작업 | 산출물 |
|------|------|--------|
| Week 4 | True positive triplet 선별 + 약리학 분석 | case_studies.md |
| Week 4 | False positive/negative 분석 | error_analysis.md |
| Week 5 | 임상 motivation 문헌 조사 | clinical_refs.bib |
| Week 5 | Clinical use scenario 작성 | discussion 섹션 |

### Phase 3: Dataset 공개 + 논문 작성 (2-3주)

| 주차 | 작업 | 산출물 |
|------|------|--------|
| Week 6 | HuggingFace dataset 업로드 + data card | HF repo |
| Week 6 | GitHub repo cleanup + reproduce script | clean repo |
| Week 7 | 논문 초안 작성 (Methods, Experiments) | draft_v1.tex |
| Week 8 | 논문 초안 완성 (Intro, Discussion, Abstract) | draft_v2.tex |

### Phase 4: 마무리 (1주)

| 주차 | 작업 | 산출물 |
|------|------|--------|
| Week 9 | Figure 제작 (architecture diagram, result plots) | figures/ |
| Week 9 | 최종 교정 + bioRxiv 업로드 | bioRxiv submission |

**총 예상 기간: 8-10주 (주 10-15시간 기준)**

---

## 체크리스트 (submit 전 최종 확인)

### 실험
- [ ] 외부 baseline 최소 3개 비교 테이블 완성
- [ ] 모든 실험 random seed 고정 (seed=42)
- [ ] 주요 결과 3회 반복 평균 + std 보고
- [ ] Permutation test p-value 명시

### Case study
- [ ] True positive 2건 이상, 각각 mechanism 설명
- [ ] Error analysis 1건 이상
- [ ] 관련 문헌 citation

### Dataset
- [ ] HuggingFace Datasets에 업로드 완료
- [ ] Data card 작성 완료
- [ ] License 명시 (CC BY 4.0)
- [ ] Split indices 포함

### Reproducibility
- [ ] GitHub repo public
- [ ] README에 재현 방법 기술
- [ ] requirements.txt 또는 environment.yml
- [ ] reproduce_paper.sh 작동 확인
- [ ] 전체 파이프라인 clean run 테스트

### 논문 품질
- [ ] Abstract 250 words 이내
- [ ] Figure 해상도 300dpi 이상
- [ ] 모든 table에 caption
- [ ] Related work에서 기존 연구 공정하게 인용
- [ ] Limitations 섹션에 FAERS bias, coverage 한계 명시
- [ ] "Code and data available at [URL]" 명시

### bioRxiv 업로드
- [ ] PDF 형식 (LaTeX 또는 Word → PDF)
- [ ] bioRxiv subject area 선택: Bioinformatics
- [ ] Author information 정확히 기입
- [ ] Conflict of interest 선언 (없으면 "None")
- [ ] 업로드 후 1-2일 내 공개 확인

---

## 주의사항

1. **Benchmark 비교가 핵심이야.** bioRxiv라도 외부 baseline 없으면 "이 숫자가 뭔 의미인지" 판단 불가. 최소 3개.

2. **Case study가 너를 차별화해.** ML 연구자는 case study를 잘 못 써. 약사 background가 여기서 빛남. Mechanism 기반 설명이 논문의 "이 저자는 domain expert다"를 증명하는 곳.

3. **Negative result를 강점으로 바꿔.** "0.941이 허상이었다"는 발견 자체가 분야에 대한 기여. 이걸 숨기지 말고 부각할 것.

4. **Dataset 공개가 장기적으로 가장 큰 기여.** 논문 자체보다 dataset을 쓰는 후속 연구들이 citation을 만듦. HuggingFace에 잘 정리해서 올리면 v2의 가장 lasting한 기여가 됨.

5. **v3 내용 넣지 말 것.** "향후 연구"로만 언급. v2 논문은 v2로 완결. v3는 별도 논문.
