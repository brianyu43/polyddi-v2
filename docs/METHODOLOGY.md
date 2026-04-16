# PolyDDI v2 Evaluation Methodology

Precise specification of how splits, negative sampling, and evaluation are
implemented in this repository. Intended as source material for the paper's
Methods section. Every claim here is grounded in a specific source file and
function; line numbers are given so the description can be verified against
the code without ambiguity.

## 1. Data splits

Three split constructors live in
[`polyddi/data/splits.py`](../polyddi/data/splits.py). The paper's main
evaluation uses **drug-level** split.

### 1.1 Drug-level split (`triplet_drug_split`, splits.py:29-90)

Goal: evaluate under cold-start conditions — test triplets contain at least
one drug the model has never seen in training.

Procedure:

1. Let $D$ be the set of unique drug indices across all observed triplets.
2. Sample `num_exclusive_drugs = round(|D| * test_ratio)` drugs uniformly
   without replacement as the **test-exclusive drug set** (default
   `test_ratio = 0.2`).
3. Any triplet whose rows contains at least one exclusive drug joins the
   **test split**. This uses `np.isin(..., exclusive_drugs).any(axis=1)`
   (splits.py:54), so a triplet with one exclusive drug and two training
   drugs is still in test.
4. Repeat steps 2–3 up to 256 times and pick the candidate set that
   minimizes `size_gap + ratio_gap` where:
   - `size_gap = |test_size - target_size| / n_total`
   - `ratio_gap = |test_labels.mean() - global_label_ratio|`

   This nudges the test split toward the intended size and label balance
   without being strictly stratified.
5. The remaining (non-test) triplets are stratified-split into train and
   val using `_stratified_indices` (splits.py:171-215) with
   `val_ratio / (1 - test_ratio)` as the relative validation fraction.
6. The drug-level split dict exposes `test_exclusive_drugs`
   (splits.py:89), i.e. the set $E$ of drugs that are forbidden in train
   and val.

Consequence: under drug-level split, **every test positive triplet
contains at least one drug in $E$**, by construction.

### 1.2 Random split (`triplet_random_split`, splits.py:8-26)

Stratified random index split. No drug-level constraint. Used for the
"random split + random negative = 0.988" upper-bound ablation reported in
the README.

### 1.3 Reaction-held-out split (`triplet_reaction_split`, splits.py:93-133)

Minimal reaction-held-out variant. Not used in the current paper
evaluation.

## 2. Negative sampling

Implemented in
[`polyddi/training/negative_sampling.py`](../polyddi/training/negative_sampling.py).
Two strategies are exposed: `"random"` and `"hard"`. The paper's main
evaluation uses `strategy="hard"`.

### 2.1 Canonical form

`canonicalize_triplets` (negative_sampling.py:154-157) sorts each triplet
ascending along `dim=1`. Both positives and sampled negatives are stored
in canonical order, so the representation is order-invariant.

### 2.2 Drug pool (`_resolve_drug_pool`, negative_sampling.py:175-181)

The candidate pool for negative generation, **by default**, is the set of
all drug indices that appear in **any** observed triplet (across all
splits): `torch.unique(triplets.reshape(-1))`.

Pool constraints explicitly **not** applied:

- No ATC class filter.
- No graph-degree filter.
- No co-occurrence filter.
- No minimum-frequency filter.

Callers may override the pool via the `drug_pool` argument to
`augment_triplet_splits_with_negatives`, but the current training and
baseline scripts do not override it.

### 2.3 Random strategy (`_sample_random_triplet`, negative_sampling.py:191-193)

```
pool_permutation = torch.randperm(|pool|, generator=rng)
triplet = pool[pool_permutation[:3]]
return sort(triplet)
```

Three distinct drug indices uniformly sampled without replacement from the
pool. Returned sorted.

### 2.4 Hard strategy (`_sample_hard_triplet`, negative_sampling.py:196-209)

**Swap-based corruption** of an existing positive:

1. Pick a random source positive $s = (s_0, s_1, s_2)$ from the current
   split's positive rows (negative_sampling.py:136).
2. Pick `replace_index ∈ {0, 1, 2}` uniformly.
3. Pick `replacement` uniformly from the drug pool.
4. If `replacement ∈ s`, return $\mathrm{sort}(s)$ unchanged (this
   candidate is effectively "source as negative", which is always
   rejected downstream as a positive-reference collision; net effect is
   a retry).
5. Otherwise form `candidate = s[:replace_index] + [replacement] + s[replace_index+1:]`.
6. If the resulting triplet lacks 3 distinct drugs (defensive: cannot
   happen given step 4), return $\mathrm{sort}(s)$.
7. Return `sort(candidate)`.

So a hard negative differs from the source positive in **exactly one
slot** under canonical order. The change is one-drug substitution, not
insertion/deletion or multi-drug swap.

### 2.5 Rejection rules (negative_sampling.py:131-149)

Before accepting a candidate:

- **Global positive rejection.** Reject if `candidate ∈ positive_reference`,
  where `positive_reference` is the set of all positive triplets **across
  all splits** (negative_sampling.py:44-47). This prevents any split's
  negatives from colliding with any known positive.
- **Within-split dedup.** Reject if `candidate` is already in the
  `seen_negatives` set for this sampling run.
- **Attempt cap.** `max_attempts = max(2048, target_count * 256)`. If the
  loop exits without reaching `target_count`, a `ValueError` is raised
  rather than silently returning fewer negatives.

### 2.6 Source positives for hard negatives

For each split, the source positives used to seed swap-corruption come
**from that same split's positives only** (negative_sampling.py:65-74):

```python
positive_mask = split_labels > 0
...
positive_triplets=split_triplets[positive_mask]
```

This means:

- **Train hard negatives** are swap-variants of **train positives**.
- **Val hard negatives** are swap-variants of **val positives**.
- **Test hard negatives** are swap-variants of **test positives**.

Combined with the global rejection set in §2.5, a split's negatives cannot
collide with any split's positives.

### 2.7 Count and ratio (`_target_negative_count`, negative_sampling.py:184-188)

Per split: `n_negative = max(1, round(n_positive * ratio))`, with the
paper default `ratio = 1.0`. A single positive always yields a single
negative (prevents empty negative sets in tiny splits).

## 3. Seed determinism

### 3.1 Per-split seed offsets (negative_sampling.py:72, 216-218)

```python
generator_seed = base_seed + _split_seed_offset(split_name) + split_offset
# _split_seed_offset: {"train": 101, "val": 211, "test": 307}
# split_offset: enumerate index ⇒ train=0, val=1, test=2
```

Effective per-split seeds at `base_seed = 42`:

| Split | Offset contribution | Effective seed |
|-------|--------------------|----------------|
| train | 101 + 0            | 143            |
| val   | 211 + 1            | 254            |
| test  | 307 + 2            | 351            |

Each split's RNG is independent, so re-running with the same base seed
reproduces the same negative sets split by split.

### 3.2 Positive canonicalization is deterministic

Sorting along `dim=1` is deterministic; the global `positive_reference`
set therefore depends only on the input triplet tensor and labels, not on
any RNG.

### 3.3 Drug-level split seed

The drug-level split uses `np.random.default_rng(seed)` for both the
candidate loop (splits.py:42) and the train/val stratification
(splits.py:77-82). The 256-candidate selection is deterministic under a
fixed seed.

## 4. Drug-level split × hard negative interaction

This is the regime the paper's headline AUROC 0.763 was measured in. The
interaction has three non-obvious consequences worth stating explicitly:

1. **Test hard negatives always include at least one test-exclusive
   drug.** They are swaps of test positives (§2.6); every test positive
   contains a test-exclusive drug by construction (§1.1). Swapping one
   slot leaves at least the two non-replaced slots intact — one of which
   may be a test-exclusive drug. The probability the exclusive drug was
   the one replaced is at most 1/3, but there can be more than one
   exclusive drug per positive, so the expected count of exclusive drugs
   in each test negative stays strictly positive.
2. **The replacement drug is drawn from the global pool, not from
   $E$.** The pool is all drugs across all splits (§2.2), so a test
   negative can contain train-only drugs. There is no enforcement that
   test negatives stay exclusively inside $E$ or outside $E$.
3. **No leakage of train positives into test negatives.** The global
   `positive_reference` rejection (§2.5) guarantees no candidate negative
   equals any train, val, or test positive.

Implication for the cold-start framing: the evaluator sees test triplets
(positive and negative) that contain drugs the encoder never observed
during training (the test-exclusive drugs), and it must score them using
embeddings that were learned on a disjoint drug set. The hard-negative
construction further forces the model to distinguish between a positive
triplet and its one-drug-swap neighbor, not just between a positive and
an arbitrary random triplet.

## 5. Reproducibility primitives

- Global PRNG seeding: `polyddi.utils.reproducibility.set_global_seed`.
- Per-split RNG: CPU-side `torch.Generator` with explicit `manual_seed`
  (negative_sampling.py:124-125), independent of the global state.
- Canonicalization is applied both at the start of
  `augment_triplet_splits_with_negatives` (negative_sampling.py:43) and
  inside `sample_negative_triplets` (negative_sampling.py:113), so
  downstream comparisons are never order-sensitive.

## 6. What this framework does **not** cover (future work)

- ATC-class-aware or degree-aware negative pools.
- Reaction-stratified negative selection.
- Time-split evaluation (train on early FAERS quarters, test on later
  quarters).
- Multi-label or per-reaction triplet prediction.
