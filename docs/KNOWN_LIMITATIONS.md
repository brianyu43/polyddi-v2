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
