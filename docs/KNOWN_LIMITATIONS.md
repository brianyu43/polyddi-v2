# Known Limitations

Issues discovered during PolyDDI v2 development that should be disclosed in
the paper's Limitations section and/or worked around in future work.

## SMILES parse failures in DrugBank

**Scope:** 1 of 1706 DrugBank drugs (seed-42 snapshot) has a SMILES string
that RDKit cannot parse.

| DrugBank ID | Issue |
|---|---|
| `DB11630` | Macrocyclic porphyrin-like notation. RDKit `Chem.MolFromSmiles` returns `None`. |

**Effect on baselines:** any fingerprint-based baseline (Tanimoto A1, Morgan+RF
A2) substitutes a zero-vector Morgan fingerprint for this drug. This affects
Tanimoto scores where DB11630 appears in a triplet (scoring that pair as 0).

**Effect on the trained GNN:** the GNN uses Morgan FPs as node features
(built via `build_feature_matrix`); the zero vector is still a valid node
embedding and the drug remains in the pairwise DDI graph through its edges.

**Rationale for not dropping the drug:** excluding DB11630 would mean
dropping any triplet it participates in, which would bias evaluation by
eliminating genuine FAERS signals. Zero-vector fallback is documented and
affects at most a small fraction of triplets.

**Future fix:** use a SMILES-tolerant featurizer (e.g., molecular formula
fallback or MolBlock parsing) or a curated SMILES source for edge cases.

## Pairwise baseline split asymmetry

**Scope:** applies to A3-main (M2 pairwise-avg baseline) and any
naive-extension baseline that re-uses the pairwise SAGE checkpoint.

**The issue:** the drug-level split is defined on **triplets**, not on
the pairwise DDI graph. The M2 pairwise SAGE encoder was trained on the
full DrugBank pairwise edge set, which includes edges touching drugs
that are held out of triplet training by the drug-level split
(`test_exclusive_drugs` set $E$, see METHODOLOGY.md §1.1). From the
pairwise model's perspective, **no drug is held out**: it has produced
an embedding for every drug in $D$ — including every drug in $E$ —
because pairwise training observed those drugs through their pairwise
edges.

**Why this matters for the baseline comparison:**

- For PolyDDI v2 triplet evaluation, the encoder is fine-tuned on
  triplet training data that excludes triplets containing drugs in $E$.
  The embeddings of drugs in $E$ come only from the upstream pairwise
  pretraining.
- For A3-main, there is no triplet-level fine-tuning at all — the
  embeddings for drugs in $E$ are exactly the M2 pretraining outputs,
  unmodified.

**Reviewer's angle:** the drug-level split does not control for
"pairwise exposure" of a drug. A3-main's poor performance might in
principle be attributed to the encoder not having a chance to *specialize*
on the drugs in $E$, rather than to the absence of a triplet head. The
two effects — encoder specialization vs triplet-specific modeling — are
confounded in the A3-main result.

**Mitigation in this paper:** A3-supp controls for this by re-using the
fine-tuned encoder from the v2 triplet run with a fresh pairwise
scorer. Compared to A3-main, A3-supp isolates the triplet-head
contribution; compared to v2 triplet, it isolates the encoder-finetune
contribution. See `results/baseline_pairwise_avg_v2enc/` once run.

**Not mitigated:** both A3-main and A3-supp evaluate transductively
with respect to pairwise embeddings — neither asks "what if the
pairwise graph itself were split drug-exclusively?" That would require
re-running M2 pretraining under a drug-level edge split, which is
outside the scope of this paper. Future work should address this by
evaluating with a pairwise graph that genuinely excludes $E$ from its
training edges.

## Hard-negative structural bias on pairwise aggregation

**Scope:** affects any baseline that scores a triplet by aggregating the
three pair scores with a fixed operator (A1 Tanimoto, A3-main, A3-supp).
May also influence A2 (Morgan+RF) in a subtler way.

**The bias.** The hard-negative sampler replaces exactly one drug in a
source positive (METHODOLOGY.md §2.4). Under canonical ordering this
leaves **two of the three pairs identical to the source positive's
pairs**; only the pair that crosses the swapped slot is new.
Consequently:

| Aggregation | What it can see on a hard neg | Expected behavior |
|---|---|---|
| `max` | Dominated by the two pairs shared with the positive, whose logits reflect a real positive pair. | Near-random between positive and its hard-neg. |
| `mean` | Average of 2 positive-derived pair logits + 1 swap-dependent logit. The swap signal is diluted 1/3. | Weak discrimination. |
| `min` | If the swapped pair has the lowest pairwise score, `min` isolates the swap signal. | Strongest of the three. |

The A3-main and A3-supp results match this prediction exactly: `min` > `mean` > `max` at roughly random in both configurations.

**Sub-finding from A3-supp.** The v2-finetuned encoder, relative to the
M2 encoder, **consistently improves `min` and degrades `max`** across all
3 seeds:

| seed | mean Δ | max Δ | min Δ |
|---|---|---|---|
| 42 | +0.006 | −0.012 | +0.023 |
| 43 | +0.009 | −0.010 | +0.016 |
| 44 | −0.008 | −0.029 | +0.007 |

Interpretation: triplet fine-tuning pushes the encoder to make
swap-corrupted pairs look more distinguishable (improving the `min`
view), at the cost of making the strongest pair signal slightly less
reliable (degrading the `max` view). The encoder reallocates
representational capacity toward detecting the swap-induced anomaly.
Appendix-level finding; does not change the headline 3-way
decomposition.

**Possible effect on A2 (Morgan+RF).** RF has no explicit pair structure
in its input — the 3 drug Morgan FPs are concatenated in canonical
order into a single 3072-dim vector. But because hard negatives and
positives differ in exactly one slot (under canonical ordering, the
differing slot is at a random position 0, 1, or 2), RF may be learning
a "which slot is anomalous?" rule rather than a genuine 3-way
interaction rule. The A2 AUROC 0.648 therefore mixes (i) a real
learned triplet function with (ii) exploitation of this structural
bias. We cannot isolate the two in the current design.

**Future work:** evaluate with a **multi-drug-swap hard negative**
(corrupt 2 of the 3 slots). This would:

- Remove the 2-shared-pair structure, so `mean` and `max` stop being
  dominated by positive-derived pairs.
- Force RF to learn a genuine triplet discriminator rather than a
  single-slot-anomaly detector.
- Give the triplet head a genuinely harder task — the current
  v2 AUROC 0.763 may drop, but the resulting number is more
  interpretable as 3-way modeling quality.

## Scope of the "irreducible to pair aggregation" claim

The A3 3-way decomposition shows that adding the triplet head improves
test AUROC by +17.7pt over a frozen-encoder pairwise-avg baseline. This
strongly supports the claim that **fixed aggregations of pairwise scores
(mean, max, min) cannot recover the triplet-head gain**.

A3-supp2 (`scripts/b3m_baseline_pairwise_mlp.py`) measures the
learned-aggregation case: a small MLP (Linear(3,16) → ReLU →
Linear(16,1), 81 parameters) on sorted pair logits from the frozen
v2-encoder pairwise model, trained on the same drug-level + hard-neg
protocol.

**Result (3 seeds, 42/43/44):** AUROC 0.6175 ± 0.0163 | AUPRC 0.6006 ±
0.0188. This recovers **+3.2pt** over the best fixed aggregation
(A3-supp min = 0.586).

**Important revision.** An earlier version of this claim reported the
residual to v2 as "+14.5pt" based on v2's training-time reported AUROC
(0.763). That number was measured under the all-graph negative pool,
while the A3-supp2 MLP uses the triplet-only pool (see §"Evaluation
pool asymmetry" below). Under the honest (triplet-only) protocol, v2
finetuned_symmetric_hard reaches **0.660 ± 0.007**, so the A3-supp2 →
v2 residual is **+0.042pt** — an order of magnitude smaller than the
original claim.

The claim therefore *weakens* to: **under honest evaluation, fixed
aggregations of pair logits recover most of the distance from
baseline-pairwise to v2 triplet, and a learnable MLP aggregation
recovers nearly all of it**. The residual +0.042pt is within the error
bars of the stronger non-pairwise learned baselines (Morgan+RF at
0.648 ± 0.015) and does not constitute a statistically distinguishable
advantage over them.

Outstanding caveat: this still fixes the aggregation input to be the 3
pair logits. It does not rule out aggregations over the raw pair
embeddings (e.g. concatenating the three pair hidden states). That
class of baseline is effectively what the SymmetricPolynomial and
Attention triplet heads already are, so the comparison circles back to
the triplet head itself.

## Evaluation pool asymmetry

**Scope:** affects every comparison between the original v2
training-time reported metrics (README, run_summary.json files under
`artifacts/runs/triplet/*/seed-42/`) and any other baseline in this
repository.

**The asymmetry.** The v2 triplet trainer
(`polyddi/training/triplet_trainer.py` lines 287-313) calls
`augment_triplet_splits_with_negatives(..., drug_pool=torch.arange(num_nodes))`,
supplying the full DrugBank graph pool of **1706 drugs** as the
candidate set for hard-negative construction. Every baseline
evaluation script in this repo (A1 Tanimoto, A2 Morgan+RF, A3-main,
A3-supp, A3-supp2) calls the same function **without** a `drug_pool`
argument, so the default activates — `torch.unique(triplets.reshape(-1))`
— yielding a pool of only **260 drugs** (those that appear in any
FAERS-derived triplet).

Both protocols use the same hard-negative swap rule; they differ only
in the candidate set from which the replacement drug is drawn. The
smaller triplet-only pool is substantially harder because its members
all carry a polypharmacy signal by construction, so replacing one with
another yields chemically and pharmacologically more plausible
negatives. The all-graph pool draws replacements from drugs that may
never have been co-prescribed, producing trivially distinguishable
negatives.

**Magnitude of the inflation (per config, seed=42 original vs 3-seed
honest mean, drug-level split):**

| v2 config                          | Train neg | Original (all-graph) | Reeval (triplet-only) | Δ AUROC |
|------------------------------------|-----------|-----------------------|------------------------|---------|
| finetuned_symmetric_hard           | hard      | 0.7626                | 0.6601 ± 0.007         | −0.103  |
| finetuned_attention_hard           | hard      | 0.6574                | 0.4927 ± 0.002         | −0.165  |
| frozen_symmetric_hard              | hard      | 0.5851                | 0.5616 ± 0.013         | −0.024  |
| finetuned_symmetric                | random    | 0.9405                | 0.5948 ± 0.001         | **−0.346** |
| frozen_symmetric                   | random    | 0.6964                | 0.5305 ± 0.015         | −0.166  |
| finetuned_attention                | random    | 0.9030                | 0.6061 ± 0.001         | −0.297  |
| frozen_attention                   | random    | 0.7098                | 0.5229 ± 0.015         | −0.187  |
| finetuned_symmetric_random_split   | random    | 0.9881                | 0.6972 ± 0.001         | −0.291  |

Numbers come from `results/v2_triplet_only_reeval/comparison.csv`.

**What the pattern shows.**

- **Random-negative-trained configs collapse further** (−0.166 to
  −0.346) than hard-negative-trained configs (−0.024 to −0.165). A
  model trained under easy negatives is heavily penalized when
  evaluated under harder negatives — whereas hard-neg-trained models
  are somewhat robust to the pool shift. This quantifies the "cost of
  training on easy negatives" independent of the usual training-time
  val/test metric.
- **All methods converge within a narrow band under honest
  protocol.** Morgan+RF 0.648 ± 0.015, v2 finetuned_symmetric_hard
  0.660 ± 0.007, A3-supp2 MLP 0.618 ± 0.016. The v2-vs-Morgan+RF gap
  (+0.012pt) falls within Morgan+RF's error bar.
- **The reported ceiling of the task is well below 0.7.** The original
  0.98 and 0.94 numbers were artifacts of easy negatives plus (for
  0.98) a random split that leaked drug identities across train/test.

**Mitigation in this paper.** All baselines and v2 re-evaluation use
the triplet-only default pool. Numbers in `results/summary_table.csv`
are on that protocol. The paper reports honest numbers; the
training-time all-graph figures survive only in
`results/v2_triplet_only_reeval/comparison.csv` for provenance.

**What is not yet addressed.** The "correct" pool size for triplet DDI
evaluation is itself a modeling choice. A larger pool that includes
drugs with some polypharmacy record but not necessarily triplet
participation might give a different answer. The 260-drug
triplet-only pool is specific to this FAERS mining snapshot; other
datasets would produce different pool sizes. The pool effect is
real, but its absolute magnitude is dataset-dependent.

## Training-time validation metric is not a proxy for honest generalization

**Scope:** affects early-stopping decisions and model-selection
heuristics when the training-time val metric uses the all-graph pool
but the final evaluation uses triplet-only.

**Empirical demonstration — finetuned_attention_hard.** This config
trained for all 100 epochs with `patience=10` early stopping never
triggering. Training-time val AUROC climbed monotonically from 0.508
(epoch 1) to 0.955 (epoch 100) under the all-graph pool, while the
train loss fell from 0.694 to 0.277. By the training-time metric the
model is improving straight through. Under the honest triplet-only
protocol, the same final checkpoint scores **0.493 ± 0.002** on the
test set — worse than chance.

**Why it happens.** The attention head has enough flexibility to
memorize the training distribution of all-graph hard negatives
(chemically-unrelated drug replacements drawn from 1706 candidates).
Nothing in the training signal pushes the model toward features that
generalize to the narrower triplet-only distribution. Symmetric
polynomial, a closed kernel with fewer learnable couplings, overfits
the all-graph distribution less and degrades only −0.103pt between
pools for the same setup (0.7626 → 0.6601).

**Consequence.** Practitioners reproducing this repo must not use
training-time val metrics as a final report. The honest evaluation
(`scripts/eval_v2_triplet_only.py`) is the source of truth for any
AUROC quoted in the paper.

**Possible future work.** Use the triplet-only pool for validation
during training as well, so early stopping is driven by the same
metric the paper reports. This was not done for the current v2
checkpoints — they were trained against the all-graph val metric
and are reused as-is at inference time. A clean re-training pass
under the honest protocol could tighten or shift the numbers, but
is outside the scope of this submission.
