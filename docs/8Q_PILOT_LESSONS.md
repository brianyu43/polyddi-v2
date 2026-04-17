# PolyDDI 8Q Pilot — Lessons & Reusable Assets

This document records the methodological insights, mistakes, and
reusable engineering output from the 8Q pilot study (FAERS quarters
2023Q1–2024Q4). The 24Q work re-uses the conclusions and codebase
recorded here as preamble; it does **not** re-derive them. Numbers
quoted below remain valid for the 8Q snapshot and serve as the
"pilot" reference in the published methodology section.

The pilot's primary contribution is a four-claim methodology
framework (see `docs/PAPER_CLAIMS.md`) and a fully audited honest-
evaluation protocol (`docs/METHODOLOGY.md`, `docs/KNOWN_LIMITATIONS.md`).
The 13-case study selection that the pilot ended on is **not** carried
forward — case selection on the 24Q dataset is rerun from scratch
once the larger predictions parquet is generated.

---

## 1. Methodological insights (paper-citable)

These lessons are first-class findings. Each was discovered the hard
way during the pilot and is now baked into the protocol / claims.

### L1. Negative pool determines reported AUROC by up to 0.35pt

**Discovery context.** A predictions parquet sanity check during
Phase B 3-1 showed the v2 model scoring 0.6530 AUROC on the seed-42
test set, while the published `run_summary.json` reported 0.7626 for
the same checkpoint and seed. The 0.11pt gap traced to a single line
in `polyddi/training/triplet_trainer.py`:

```python
drug_pool=torch.arange(self._num_nodes(graph), dtype=torch.long)
```

Training-time evaluation used the full DrugBank graph as the negative
candidate pool (1706 drugs). All baseline scripts
(`scripts/b*_baseline_*.py`) defaulted to the triplet-only pool
(260 drugs that appear in any FAERS-derived triplet). Apples-to-oranges.

**Quantification (per-config, drug-level + hard-neg, single seed=42
all-graph vs 3-seed mean triplet-only).**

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

Random-negative-trained configs collapse 2–3× more than
hard-negative-trained configs. This is itself the finding (Claim 02
in PAPER_CLAIMS.md).

**Lesson for 24Q.** Verify pool consistency between training and
evaluation **before** comparing models. Default the trainer's pool
to match the baseline default (triplet-only) so train-time
validation actually predicts test-time behavior. Diagnostic script:
`scripts/diagnose_eval_mismatch.py`.

### L2. Training-time validation can climb monotonically while honest test collapses

**Discovery context.** `finetuned_attention_hard` (a config added in
Phase A wrap-up) trained for all 100 epochs without early stopping
firing. Validation AUROC under the all-graph pool rose from 0.508
(epoch 1) to 0.955 (epoch 100); train loss fell from 0.694 to 0.277.
Same checkpoint scored 0.493 ± 0.002 under the triplet-only honest
test — worse than chance.

The attention pooling head has enough flexibility to memorize the
all-graph hard-negative distribution (chemically unrelated drug
replacements drawn from 1706 candidates). Symmetric polynomial
(closed kernel, fewer learnable couplings) overfit less: only
−0.103 between pools for the headline config.

**Lesson for 24Q.** The val metric must use the same evaluation
protocol the paper reports. Either (i) re-train under the
honest-protocol val (recommended) or (ii) treat training-time val
strictly as a stopping signal and accept that final model selection
must use the honest test re-evaluation. Don't quote
`run_summary.json` numbers as final.

### L3. 1-drug-swap hard negatives produce three pair-aggregation regimes with different signal

**Discovery context.** In Phase B 3-2 the v2-vs-pairavg disagreement
category was expected to yield strict matches; it returned zero.
Investigation showed `score_pairavg_v2enc_min` rarely dips below
zero on hard negatives because hard neg = source positive with one
drug replaced → 2 of 3 pairs are identical to the positive's pairs.
Their dot-product logits stay positive.

Empirically (test set, hard neg, drug-level split):

| Aggregation | A3-supp AUROC | Interpretation |
|---|---|---|
| max  | 0.490 | dominated by 2 positive-derived pair logits → near-random |
| mean | 0.554 | swap signal diluted 1/3 |
| min  | 0.586 | isolates the swapped pair |

**Lesson for 24Q.** Either (a) report only `min` for naive pair
aggregation, or (b) explore multi-drug-swap negatives (corrupt 2 of
3 slots) so the structural symmetry breaks. The 24Q work can choose;
the 8Q pilot only used 1-drug-swap.

### L4. Encoder fine-tuning gives +0.07–0.10pt under honest evaluation

Earlier measurement under the all-graph pool put encoder finetune
contribution at +0.015pt — a heavily-discounted estimate biased by
the inflated frozen-encoder baseline. Under triplet-only honest
evaluation the contribution lands in a much less ambiguous range:

| Head + neg strategy                | Frozen           | Finetuned        | Δ                 |
|------------------------------------|------------------|------------------|-------------------|
| Symmetric polynomial + hard neg    | 0.5616 ± 0.013   | 0.6601 ± 0.007   | +0.0985           |
| Symmetric polynomial + random neg  | 0.5305 ± 0.015   | 0.5948 ± 0.001   | +0.0643           |
| Attention pool + random neg        | 0.5229 ± 0.015   | 0.6061 ± 0.001   | +0.0832           |

(The attention + hard-neg cell is empty because that config
collapsed under L2.)

**Lesson for 24Q.** Finetune is worth the compute. If
hyperparameter exploration is constrained, prioritize finetuned
configs.

### L5. Six diverse approaches converge within 0.14pt under honest evaluation

| Method                                  | Test AUROC (8Q pilot) |
|-----------------------------------------|------------------------|
| Tanimoto (best aggregation)             | 0.5255 ± 0.003         |
| Pretrained pairwise GNN aggregation     | 0.5704 ± 0.009         |
| Finetuned-encoder pairwise aggregation  | 0.5858 ± 0.002         |
| Learned MLP over sorted pair logits     | 0.6175 ± 0.016         |
| Morgan FP + RandomForest                | 0.6480 ± 0.015         |
| PolyDDI v2 triplet head                 | 0.6601 ± 0.007         |

The v2-vs-Morgan+RF gap (+0.012pt) falls within Morgan+RF's 3-seed
error bar (±0.015). Triplet-specific architectural inductive biases
do not provide a statistically distinguishable improvement over
supervised fingerprint concatenation **on this benchmark**.

**Lesson for 24Q.** Expanding to 24 quarters mostly tests whether
the convergence pattern survives more data. Either it does (Claim 01
strengthens, the paper's central message stays); it tightens (some
methods pull ahead — new finding to report); or it loosens (gives
each method more room to differentiate — also a finding). The pilot
established the protocol that makes any of these comparisons valid.

---

## 2. Engineering / process lessons

These are practical reminders rather than paper-citable. They saved
time in the pilot and would save more time if applied earlier in 24Q.

### P1. Sample 10 random rows after every data-write step

The drug-name resolution bug (vocab-schema mismatch in
`scripts/aggregate_predictions.py`) went undetected for an entire
A5 run because all the unit tests covered the schema as expected.
The bug surfaced only when a sanity-check log line printed 0% name
coverage.

**Action for 24Q.** Every parquet/JSON write step ends with a
sample-and-print of N=10 random rows for human inspection.

### P2. Verify score column nature (logit vs probability) before applying thresholds

In Phase B 3-2 the initial strict rules used `v2 > 0.5` thresholds.
The Morgan+RF column is a probability in [0, 1] (so 0.5 is correct);
all GNN columns are raw logits from sigmoid-trained heads (so the
threshold should be 0.0). Mixing the two yielded counter-intuitive
strict-match counts and a misleading early report.

**Action for 24Q.** Document the score-column nature in the parquet
schema docstring **and** in `aggregate_predictions.py` module
docstring. New baselines must declare their output type.

### P3. Pairwise dot products on a learned graph have positive bias

Both label=0 and label=1 mean values for `score_pairavg_v2enc_min`
are positive (+2.36 and +3.35 respectively on the 8Q test set).
The model's embedding cone is anisotropic; the BinaryPairwiseScorer's
bias term shifts the distribution further. **Strict rules of the
form "pairavg < 0" will return empty pools.** Use rank-based metrics
or relative thresholds instead.

### P4. When a strict category is empty, ask whether the absence is the finding

Initial v2-vs-pairavg disagreement strict rule yielded 0 matches.
First instinct was to relax the rule and force 4 cases via rank
fallback. Better instinct (recovered after user intervention): treat
the emptiness as a **convergent failure** category, document the
boundary case (Dexamethasone + Omeprazole + Lenalidomide), and use
it as paper evidence that "models fail in the same way on the
hardest triplets" — supports L5.

### P5. Verify branch state before destructive operations

Multiple times in the pilot, switching branches on the VM with
untracked artifacts in the working tree led to "Please move or
remove them before you switch" errors and required resolution. Wrap
remote-machine git operations in:

```bash
git status --porcelain | head
git branch --show-current
```

before any `checkout`, `pull`, `merge`, or `clean`.

### P6. Atomic commits with detailed messages pay back

Every commit message in this pilot included not just the change but
the **why** (what was wrong, what was discovered, what the next
question is). The methodology critique that became Claim 02 was
reconstructable by walking the eval-pool-fix branch's commit log
without needing to re-run any experiment.

---

## 3. Reusable code assets

These files are validated and should be carried into 24Q. The 24Q
work either copies them as-is or imports them.

| Asset | Purpose | Reuse note |
|---|---|---|
| `polyddi/data/drugbank_vocabulary.py::load_drugbank_name_map` | DrugBank ID → display-name mapping with the correct vocab schema | Bug fix; carry over before any name-rendering script runs |
| `scripts/aggregate_results.py` | Walks per-baseline `metrics.json` files into a single `summary_table.csv` | Schema is paper-table-ready; add new baselines via `collect_*` functions |
| `scripts/aggregate_predictions.py` | Loads every baseline + emits per-triplet predictions parquet | Used as Phase B input; sigmoid/threshold convention documented in module docstring |
| `scripts/diagnose_eval_mismatch.py` | Decomposes any v2-vs-baseline AUROC mismatch into (pool effect, seed effect, …) | Run before publishing any v2 vs. baseline comparison |
| `scripts/eval_v2_triplet_only.py` | Re-evaluates every v2 checkpoint under the honest protocol (triplet-only pool, 3 seeds) | Needs only the trained checkpoint + drugbank/triplet artifacts |
| `scripts/phase_b_extract_candidates.py` | Case-selection logic with priority categories, K+5 extras, manual-swap mechanism, flagship + null tags | Algorithmic choices documented in module docstring; only data input changes between 8Q and 24Q |
| `scripts/b*_baseline_*.py` (A1, A2, A3-main, A3-supp, A3-supp2) | Six baselines under the honest protocol | Stable; no architectural changes anticipated for 24Q |
| `tests/test_drugbank_name_map.py` | Schema regression test for the vocab JSON | Carry over to prevent the L1 / drug-name-resolution bug from recurring |

---

## 4. What the 8Q pilot did **not** explore (gaps for 24Q)

- **Multi-drug-swap hard negatives** — only 1-drug-swap was used
  (see L3).
- **Honest-protocol val metric during training** — every v2
  checkpoint used in the published pilot was selected against the
  inflated all-graph val. A clean re-train under triplet-only val
  could tighten or shift the headline numbers.
- **Hyperparameter sensitivity** — every v2 config used the same
  hyperparameters carried over from M3 development. The 0.66
  ceiling is reproducible across configs but its sensitivity to
  learning rate, hidden dim, polynomial degree, etc. is unmeasured.
- **Ensemble baselines** — naive averaging / weighted averaging /
  stacking of the existing six baselines were not evaluated.
- **Inductive evaluation** — every model evaluated transductively
  on the DrugBank graph; no SMILES-only evaluation on
  graph-out-of-vocabulary drugs.
- **Reaction-stratified evaluation** — `triplet_reaction_split`
  exists in the codebase but was never used in the pilot.

The 24Q work can fill any of these gaps; none of them is required
for the pilot's claims to stand.

---

## 5. Pre-flight checklist for 24Q kickoff

Apply before the first 24Q experiment:

1. Carry over `load_drugbank_name_map` (L1 bug fix) into the 24Q
   codebase **first**. Run `tests/test_drugbank_name_map.py`.
2. Set the trainer's `drug_pool` to the triplet-only default (L1).
   Confirm by running `diagnose_eval_mismatch.py` after the first
   trained checkpoint exists.
3. Use honest-protocol negatives in the val loop (L2). Either
   re-implement or accept training-time val as advisory only.
4. Document score-column nature explicitly in
   `aggregate_predictions.py` schema (P2). Add a column-nature
   docstring to every new baseline script.
5. Decide negative-sampling strategy (1-swap vs multi-swap) before
   training begins (L3). Mixing at evaluation time is fine; mixing
   at training time is not.
6. Plan the supplementary experiments (hyperparameter sweep,
   ensemble, etc.) up front so the v2 training schedule budgets
   compute for them.

---

## 6. Status of pilot artifacts at handoff

- Branch `v2` (HEAD `80c79e8`) — Phase A complete + eval-pool-fix
  merged. All claims, methodology, known-limitations docs are on
  this branch and stay valid for the 24Q paper.
- Branch `paper/case-study` — Phase B 3-1 (drug-name-fix) and 3-2
  (case selection) work. **Deleted as part of this handoff** to
  avoid confusion with 24Q-side case selection.
- The 13 cases the pilot ended on (selected_for_analysis=True in
  the deleted `results/phase_b/candidates.parquet`) are listed in
  the deleted branch's HEAD commit message for archival reference;
  they should not be re-imported into 24Q without re-extraction.

The reusable code assets in §3 — except the Phase-B-specific
`phase_b_extract_candidates.py`, `aggregate_predictions.py`'s
drug-name fix, and `tests/test_drugbank_name_map.py` — are already
on `v2`. The Phase B-specific assets must be re-introduced from
this document or by reading the deleted branch's commit history.

---

End of pilot record.
