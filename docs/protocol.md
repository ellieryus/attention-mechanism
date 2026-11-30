# Evaluation protocol (M2.1)

**Status: DRAFT, proposed by Claude, awaiting owner approval.** Once the owner
approves it and changes this line to `FROZEN (commit <sha>, date)`, it does not
change. Any later deviation goes in the *Deviations* section with a reason,
never as a silent edit.

Scope: BERT on SST-2 (`bert_sst2`). GPT-2 is a stretch goal (M5) and is not
covered here.

## 1. What this protocol is for

The dev results from M1 were used to *choose* what to test. The held-out test
split is read once, by `python -m attnlab.final_eval`, to check whether those
choices hold up on data that played no part in making them. The question is
narrow: on this model and dataset, do tokens ranked high by attention matter
to the prediction more than random tokens, and how closely do the attention
rankings agree with a gradient-based reference (Integrated Gradients)? A
positive result is evidence that attention tracks model behaviour under these
tests. It is not evidence that attention is an explanation of the prediction.

## 2. Dev evidence that motivated the choices

Source: `reports/eval.json` (dev, n=436, seed 42) and `reports/sweep.json` (dev,
first 100 rows of the same sample), branch `research/m1-evidence`.

- Comprehensiveness is ordered IG > last-layer mean > last-layer max > random >
  rollout at every k. Rollout falls below random.
- Median Spearman with |IG| is positive for last-layer mean and max and
  slightly negative for rollout.
- Single-head ablation (layer 12, head 1) beats random overall, but on
  incorrect predictions (n=36) it is below random.
- IG at 50 steps: median relative convergence delta about 1% of the logit
  gap; 8% of sentences exceed the 0.05 relative threshold.
- The sweep's best head (layer 11, head 11) was picked from 144 heads on 100
  rows: its dev flip rate is inflated by selection.

## 3. Variants tested on the test split

| ID | Variant | Why it is included |
|---|---|---|
| V1 | Last-layer [CLS] attention, mean over heads | best attention variant on dev |
| V2 | Last-layer [CLS] attention, max over heads | close second on dev |
| V3 | Attention rollout | below random on dev: tests whether that replicates |
| V4 | Layer 12, head 1 (the M1 ablation head) | fixed before any sweep |
| V5 | Layer 11, head 11 (best sweep head on dev) | tests whether dev selection holds |

References (not hypotheses): random-token ranking (lower reference) and signed
IG for the predicted class (upper reference). For V4/V5 importance is that
head's [CLS] row.

## 4. Metrics

All on content tokens only ([CLS]/[SEP] are never ranked or masked); masking
uses `[MASK]`, the same rule as dev.

- **Primary, faithfulness:** AOPC-style comprehensiveness, the mean over
  k ∈ {1, 3, 5, 10%, 20%} of the drop in P(predicted class) when the top-k
  tokens are masked. One number per variant, so no choice of k after the fact.
- **Primary, agreement:** per-sentence Spearman between the variant's scores
  and |IG|; summary is the median.
- **Secondary:** comprehensiveness at each k, Kendall tau-b, flip rate for the
  top-1 token, and all of these split by correct/incorrect prediction,
  length tercile and confidence bucket.

## 5. Decision rule: "attention tracks the model" for a variant

Both conditions must hold:

1. **Beats random:** paired difference in AOPC (variant − random) is above 0,
   with the lower bound of a 99% paired bootstrap CI above 0.
2. **Agrees with the gradient reference:** median Spearman with |IG| is at
   least 0.3, with the lower bound of a 99% bootstrap CI above 0.

99% rather than 95% intervals: five variants are tested, and 99% is close to
a Bonferroni correction of 0.05 over five. The 0.3 threshold is a conventional
"moderate" correlation and is set before seeing the test data; on dev, V1 and
V2 fall below it, so the rule is not tuned to pass them.

A variant meeting only (1) is reported as "ranks tokens the model is sensitive
to, but disagrees with IG"; meeting neither, as "no evidence of tracking".

Bootstrap: 2000 resamples of sentences with replacement, seed 42, percentile
intervals, the same resampled sentences for the variant and random (paired).

## 6. Sample

The full test pool: 436 SST-2 validation rows held out by `config` (seed 42).
No subsampling, no filtering by prediction or length.

## 7. Validity checks reported with the results

- **IG convergence:** fraction of sentences whose relative convergence delta
  |delta| / |f(x) − f(baseline)| exceeds 0.05 at 50 steps. Primary metrics use
  all sentences; a sensitivity analysis repeats them on sentences below the
  threshold. If the two disagree on any decision in section 5, that is stated.
- **Distribution shift:** masking with `[MASK]` produces inputs unlike training
  data. Comprehensiveness is compared against random masking, which shares the
  shift, but the absolute drops are not interpreted on their own.
- **Determinism:** final_eval is run twice; the outputs must be identical.

## 8. Required before freezing

- Bootstrap CIs and the AOPC summary implemented in `attnlab` with tests (they
  do not exist yet; M1 only reports point estimates).
- Per-head [CLS] scores for V4/V5 added to the comprehensiveness and agreement
  computation.
- `final_eval` writing `reports/final_eval.json` with the variants, metrics and
  decisions above, and nothing else.

## 9. Known limits

One model, one dataset, one masking rule, one IG baseline (PAD). No human
judgments of importance. Agreement with IG measures agreement with another
method, not ground truth. The decision thresholds are conventions, chosen in
advance, not derived from data.

## Deviations

None yet.
