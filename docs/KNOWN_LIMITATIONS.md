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
