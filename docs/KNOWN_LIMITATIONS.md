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
(A3-supp min = 0.586) and still leaves a **+14.5pt residual** to PolyDDI
v2 (0.763).

The claim therefore strengthens to: **the triplet-head gain is not
recoverable by any aggregation of the three pair logits produced by the
same encoder, whether fixed or learned.** The remaining 14.5pt lives in
representational capacity that pair logits do not carry — the triplet
head has access to the full drug embeddings directly, not just their
pairwise dot products.

Outstanding caveat: this still fixes the aggregation input to be the 3
pair logits. It does not rule out aggregations over the raw pair
embeddings (e.g. concatenating the three pair hidden states). That
class of baseline is effectively what the SymmetricPolynomial and
Attention triplet heads already are, so the comparison circles back to
the triplet head itself.
