# PolyDDI v2 — Paper-Ready Claims

Verified sentences and paragraphs that can be pasted directly into the
manuscript. Each claim lists the supporting evidence (code + result
artifact + method section) so reviewers or co-authors can re-verify.

Each entry records:

- **Claim** — the exact wording approved for the paper.
- **Evidence** — where the supporting numbers live in this repo.
- **Method grounding** — where the methodology is specified.
- **Scope / caveats** — qualifications that must stay attached.

New claims should only be added after the underlying experiment is
committed and the numbers have been reviewed. Do not paraphrase
without re-verifying.

## Status note (2026-04-17)

Claim 01 was rewritten after the
[eval-pool asymmetry investigation](../results/v2_triplet_only_reeval/comparison.csv).
The original version of Claim 01 ("+14.5pt triplet-head residual")
compared v2 under the all-graph pool (0.763) against pair-aggregation
baselines under the triplet-only pool (0.618). Under a uniform honest
protocol (triplet-only pool, drug-level split, hard negatives, 3 seeds),
v2 finetuned_symmetric_hard reaches 0.660 ± 0.007 — a +0.042pt residual,
not +14.5pt. Claims 02-04 are new findings that emerged from the same
investigation.

---

## Claim 01 — Honest evaluation narrows the gap between diverse approaches

**Claim:**

> Under an honest evaluation protocol (triplet-only negative pool,
> drug-level split, hard negatives, 3-seed mean), six classes of
> triplet-DDI predictor converge within a 0.14pt AUROC band:
>
> - Structural similarity (Tanimoto, Morgan r=2, best aggregation): 0.5255 ± 0.003
> - Pretrained pairwise GNN aggregation (M2 SAGE, min): 0.5704 ± 0.009
> - Finetuned-encoder pairwise GNN aggregation (v2 SAGE, min): 0.5858 ± 0.002
> - Learned MLP over sorted pair logits (81 parameters): 0.6175 ± 0.016
> - Supervised Morgan-fingerprint RandomForest: 0.6480 ± 0.015
> - Triplet-specific GNN head (PolyDDI v2 finetuned_symmetric_hard): 0.6601 ± 0.007
>
> The gap between PolyDDI v2 and Morgan+RF (+0.012pt) falls within
> Morgan+RF's 3-seed error bar (±0.015), so triplet-specific
> architectural inductive biases do not provide a statistically
> distinguishable improvement over supervised fingerprint
> concatenation on this task.

**Evidence:**

All numbers from `results/summary_table.csv` (see also the per-baseline
`results/*/metrics.json` files and
`results/v2_triplet_only_reeval/per_config_metrics.json` for v2).
Reproducer: `python scripts/aggregate_results.py`.

**Method grounding:** `docs/METHODOLOGY.md` §1.1 (drug-level split),
§2.4 (hard negatives), §2.8 (negative pool selection).

**Scope / caveats:**

- The 0.14pt band is specific to the drug-level + hard-neg + triplet-only
  pool regime. Other splits or easier negatives yield different (and
  often much higher) numbers.
- Baseline error bars are 3-seed std over negative-resampling only. v2
  training stochasticity is measured by re-evaluating one set of
  trained weights under three different test-time negative seeds; it
  does not capture retraining variance.
- Morgan+RF's apparent parity with v2 is specific to this benchmark. A
  fingerprint-concatenation RF may exploit the structural bias of
  one-drug-swap hard negatives (see `docs/KNOWN_LIMITATIONS.md`
  §"Hard-negative structural bias").

---

## Claim 02 — Evaluation protocol choices inflate reported AUROC by up to 0.35pt on this benchmark

**Claim:**

> In our benchmark setup (DrugBank pairwise graph, FAERS-mined 3-drug
> interaction positives, hard-negative sampling), switching the
> negative candidate pool from all 1706 DrugBank drugs to the 260
> drugs that actually appear in any FAERS-derived triplet lowers
> reported AUROC by 0.024 to 0.346pt, depending on training
> configuration. The magnitude of the drop is itself informative:
>
> - Hard-negative-trained configs lose 0.024-0.165pt.
> - Random-negative-trained configs lose 0.166-0.346pt.
> - The random-split + random-negative ceiling drops from 0.988 to 0.697
>   (−0.291pt) — the "upper bound" was a function of the evaluation
>   protocol, not of the underlying task difficulty.
>
> Easy-negative evaluation inflates reported performance on this
> benchmark by a margin large enough to change the qualitative
> conclusion of any comparison. We therefore report the triplet-only
> honest protocol throughout; numbers under the all-graph pool are
> preserved only in `results/v2_triplet_only_reeval/comparison.csv`
> for provenance.

**Evidence:** `results/v2_triplet_only_reeval/comparison.csv` contains
the per-config original-vs-honest table. Generator:
`python scripts/eval_v2_triplet_only.py`. Pool size difference
(1706 vs 260) computed in `scripts/diagnose_eval_mismatch.py`.

**Method grounding:** `docs/METHODOLOGY.md` §2.8 (pool selection and
rationale), `docs/KNOWN_LIMITATIONS.md` §"Evaluation pool asymmetry".

**Scope / caveats:**

- The 0.29-0.35pt inflation is specific to our FAERS snapshot and our
  pairwise graph. Other datasets with larger triplet-drug coverage
  (say, triplet-only pool ≥ 1000 drugs) would produce a smaller gap.
  The paper makes the numeric claim only for this benchmark.
- The claim does *not* generalize to "existing DDI studies reporting
  >0.9 AUROC are all inflated". Other studies may use different
  graphs, different negative samplers, and different splits; a
  blanket critique is outside what our data supports. Comparative
  claims about the literature, if made, belong in the Discussion and
  must remain qualitative.

---

## Claim 03 — Encoder fine-tuning yields +0.065-0.098pt under honest evaluation

**Claim:**

> Under triplet-only pool honest evaluation (3 seeds), fine-tuning
> the SAGE encoder during triplet training — versus freezing it at
> the pretrained M2 weights — improves test AUROC by 0.065 to 0.098pt
> across three head variants:
>
> | Head + neg strategy                | Frozen enc.      | Finetuned enc.   | Δ (finetuned − frozen) |
> |------------------------------------|------------------|------------------|------------------------|
> | Symmetric polynomial + hard neg    | 0.5616 ± 0.013   | 0.6601 ± 0.007   | +0.0985                |
> | Symmetric polynomial + random neg  | 0.5305 ± 0.015   | 0.5948 ± 0.001   | +0.0643                |
> | Attention pool + random neg        | 0.5229 ± 0.015   | 0.6061 ± 0.001   | +0.0832                |
>
> Encoder fine-tuning contributes measurably in every regime where it
> can be evaluated. An earlier measurement (+1.5pt) that relied on the
> all-graph pool underestimated this effect because the baseline
> (frozen encoder) was inflated by the same protocol artifact.

**Evidence:**

- Frozen and finetuned encoder numbers from
  `results/v2_triplet_only_reeval/comparison.csv`
  (rows `frozen_*` and `finetuned_*`).
- Alternate measurement (pairwise-avg + frozen vs v2-enc pairwise-avg)
  in `results/baseline_pairwise_avg/metrics.json` and
  `results/baseline_pairwise_avg_v2enc/metrics.json` produced a
  +1.5pt estimate; that measurement is not directly comparable because
  it isolates the encoder change within the pairwise-avg scoring
  regime, whereas the table above compares full triplet-head
  performance.

**Method grounding:** `docs/METHODOLOGY.md` §2.8 (pool selection),
`polyddi/models/encoders.py` (SAGE architecture),
`configs/models/*triplet*.yaml` (encoder_mode: finetuned/frozen).

**Scope / caveats:**

- The (attention + hard-neg) cell is not filled in this table: the
  corresponding configuration (`finetuned_attention_hard`) collapsed
  to 0.4927 ± 0.002 under honest evaluation (see Claim 04), so the
  encoder-finetune effect cannot be read off without confounding with
  the attention-head overfitting pattern.

---

## Claim 04 — Training-time val AUROC is not a reliable model-selection metric when the evaluation pool shifts

**Claim:**

> The v2 trainer evaluates validation performance under the all-graph
> negative pool during training. For the attention-head + hard-negative
> configuration this validation metric climbs monotonically from 0.508
> at epoch 1 to 0.955 at epoch 100 (train loss falls from 0.694 to
> 0.277) — the `patience=10` early-stopping criterion never triggers.
> The same final checkpoint scores **0.493 ± 0.002 AUROC** on the
> honest triplet-only test set, worse than chance.
>
> Models with more flexible pooling (attention) overfit the training
> distribution of all-graph hard negatives (chemically-unrelated
> replacement drugs drawn from 1706 candidates) without acquiring any
> representation that transfers to the narrower triplet-only
> distribution. Under the current training pipeline, the training-time
> val metric can diverge arbitrarily far from the honest test metric.
>
> Practitioners should either (i) use a honest-protocol val metric for
> early stopping or (ii) rely solely on the honest test evaluation for
> model selection. Training-time val numbers quoted in
> `run_summary.json` files are preserved in this repository only as
> provenance; they are not model-selection signals for the paper.

**Evidence:**

- Training history:
  `results/polyddi_v2/finetuned_attention_hard_history.json`.
- Final checkpoint honest-protocol evaluation:
  `results/v2_triplet_only_reeval/per_config_metrics.json` entry
  `finetuned_attention_hard`.

**Method grounding:** `docs/METHODOLOGY.md` §2.8,
`docs/KNOWN_LIMITATIONS.md`
§"Training-time validation metric is not a proxy for honest generalization".

**Scope / caveats:**

- Symmetric polynomial + hard-negative (the headline config) also
  loses ground from its all-graph training-time test eval (0.7626) to
  the honest triplet-only test eval (0.6601), but the collapse is
  much smaller (−0.103pt vs −0.165pt for attention). The attention
  collapse is a particularly sharp example; the phenomenon is not
  binary.
- We did not re-train any checkpoint under the honest-protocol val
  metric — an obvious next step that would either tighten the honest
  numbers or not; our current evaluation reuses training-time
  checkpoints as-is.
