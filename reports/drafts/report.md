# Do attention weights track model behaviour? Evidence from BERT on SST-2

Independent study report. Every number below is filled by `make report` from the committed result files (`reports/final_eval.json`, `reports/eval.json`, `reports/protocol_dev.json`, `reports/sweep.json`).

## Summary

On a fine-tuned BERT sentiment classifier, tokens ranked highly by last-layer [CLS] attention matter to the prediction more than randomly chosen tokens, but the attention ranking agrees only weakly with a gradient-based reference (Integrated Gradients), and attention rollout ranks tokens worse than random. These results held on a held-out test split that was read once, under a protocol frozen beforehand on dev data. By the pre-registered rule, no attention variant met the bar for "tracks the model": four of five rank tokens the model is sensitive to without agreeing with IG, and rollout shows no evidence of tracking.

The study measures whether attention rankings line up with two behavioural tests. It does not establish that attention is or is not an explanation of the prediction, and it covers one model, one dataset and one masking rule.

## Question and scope

The question is narrow: on this model and dataset, do tokens that receive high attention from the [CLS] position matter to the prediction more than random tokens, and how closely do attention rankings agree with Integrated Gradients? Two kinds of evidence answer it.

- **Faithfulness by masking.** Replace the top-ranked tokens with `[MASK]` and measure the drop in the probability of the predicted class (comprehensiveness, DeYoung et al., 2020). A ranking that tracks the model should produce larger drops than a random ranking.
- **Agreement with a gradient reference.** Spearman correlation, per sentence, between the attention scores and the magnitude of Integrated Gradients attributions (Sundararajan et al., 2017).

## Related work

Jain and Wallace (2019, "Attention is not Explanation") showed that attention weights often correlate poorly with gradient-based importance and that very different attention distributions can give the same prediction. Wiegreffe and Pinter (2019, "Attention is not not Explanation") argued that whether attention can serve as an explanation depends on the definition used and proposed tests that hold the model fixed. Serrano and Smith (2019) found that removing the highest-attention components often changes predictions less than removing components chosen by gradients. Abnar and Zuidema (2020) proposed attention rollout, which composes attention across layers, as a better account of information flow than raw attention. This study tests rollout and raw attention with the same masking and agreement measures, on a held-out split, with the decision rule fixed in advance.

## Setup

- **Model:** `{{provenance.model}}` at revision `{{provenance.model_revision}}`, eager attention, evaluation mode, CPU.
- **Data:** the labelled GLUE SST-2 validation split (GLUE hides test labels), divided once with a fixed seed into a dev half ({{n_examples}} sentences) and a held-out test half ({{test.n_sentences}} sentences). All method choices used dev only. Code refuses to read the test half anywhere except the single final evaluation entry point.
- **Accuracy:** {{accuracy:.3f}} on dev and {{test.accuracy:.3f}} on test.

## Methods

### Attention variants

All variants score tokens by the attention they receive from the [CLS] query position.

| ID | Variant | Reason for inclusion |
|---|---|---|
| V1 | Last layer, mean over heads | strongest attention variant on dev |
| V2 | Last layer, max over heads | close second on dev |
| V3 | Attention rollout (Abnar and Zuidema, 2020) | below random on dev; tests whether that replicates |
| V4 | Layer 12, head 1 | fixed before any head search |
| V5 | Layer 11, head 11 | best of all heads in a dev sweep; tests whether that choice holds |

Two references bracket the variants: a seeded random ranking (lower) and signed Integrated Gradients for the predicted class (upper).

### Measures

- **Comprehensiveness** for k = 1, 3 and 5 tokens and for 10% and 20% of the content tokens: the drop in the predicted-class probability when the top-k content tokens are replaced by `[MASK]`. Special tokens are never ranked or masked.
- **AOPC:** the mean comprehensiveness over those k, one number per sentence and variant, so k is not chosen after seeing results.
- **Agreement:** per-sentence Spearman correlation between a variant's scores and |IG| over content tokens; the summary is the median.
- **Integrated Gradients:** Captum `LayerIntegratedGradients` on the word embeddings, {{protocol.ig_steps}} steps, a baseline that replaces every content token with `[PAD]` and keeps `[CLS]`/`[SEP]`. Convergence is checked against the completeness property relative to the logit gap being explained.

### Decision rule (frozen before the test split was read)

A variant is labelled "tracks the model" only if both hold:

1. **Above random:** the paired difference in AOPC (variant minus random) has the lower bound of a {{test.settings.level:.0%}} bootstrap interval above zero.
2. **Agrees with IG:** the median Spearman with |IG| is at least {{test.settings.spearman_threshold}}, with the lower bound of its {{test.settings.level:.0%}} interval above zero.

Intervals are percentile bootstrap intervals over sentences ({{test.settings.n_resamples}} resamples, fixed seed), paired across variants. The {{test.settings.level:.0%}} level roughly corresponds to a Bonferroni correction over five variants. The correlation threshold is a conventional "moderate" value; on dev, V1 and V2 already fell below it, so the rule was not tuned to pass them. A variant that meets only condition 1 is labelled "above random but disagrees with IG".

## Results on the held-out test split

Test split, n = {{test.n_sentences}}, intervals at {{test.settings.level:.0%}}.

| Variant | AOPC | AOPC minus random | Median Spearman with \|IG\| | Decision |
|---|---|---|---|---|
| V1 last layer, mean | {{test.primary.last_mean.aopc:.3f}} | {{test.primary.last_mean.aopc_minus_random.estimate:.3f}} [{{test.primary.last_mean.aopc_minus_random.low:.3f}}, {{test.primary.last_mean.aopc_minus_random.high:.3f}}] | {{test.primary.last_mean.spearman_with_abs_ig_median.estimate:.2f}} [{{test.primary.last_mean.spearman_with_abs_ig_median.low:.2f}}, {{test.primary.last_mean.spearman_with_abs_ig_median.high:.2f}}] | {{test.primary.last_mean.decision}} |
| V2 last layer, max | {{test.primary.last_max.aopc:.3f}} | {{test.primary.last_max.aopc_minus_random.estimate:.3f}} [{{test.primary.last_max.aopc_minus_random.low:.3f}}, {{test.primary.last_max.aopc_minus_random.high:.3f}}] | {{test.primary.last_max.spearman_with_abs_ig_median.estimate:.2f}} [{{test.primary.last_max.spearman_with_abs_ig_median.low:.2f}}, {{test.primary.last_max.spearman_with_abs_ig_median.high:.2f}}] | {{test.primary.last_max.decision}} |
| V3 rollout | {{test.primary.rollout.aopc:.3f}} | {{test.primary.rollout.aopc_minus_random.estimate:.3f}} [{{test.primary.rollout.aopc_minus_random.low:.3f}}, {{test.primary.rollout.aopc_minus_random.high:.3f}}] | {{test.primary.rollout.spearman_with_abs_ig_median.estimate:.2f}} [{{test.primary.rollout.spearman_with_abs_ig_median.low:.2f}}, {{test.primary.rollout.spearman_with_abs_ig_median.high:.2f}}] | {{test.primary.rollout.decision}} |
| V4 single head | {{test.primary.head_l12h1.aopc:.3f}} | {{test.primary.head_l12h1.aopc_minus_random.estimate:.3f}} [{{test.primary.head_l12h1.aopc_minus_random.low:.3f}}, {{test.primary.head_l12h1.aopc_minus_random.high:.3f}}] | {{test.primary.head_l12h1.spearman_with_abs_ig_median.estimate:.2f}} [{{test.primary.head_l12h1.spearman_with_abs_ig_median.low:.2f}}, {{test.primary.head_l12h1.spearman_with_abs_ig_median.high:.2f}}] | {{test.primary.head_l12h1.decision}} |
| V5 sweep-selected head | {{test.primary.head_l11h11.aopc:.3f}} | {{test.primary.head_l11h11.aopc_minus_random.estimate:.3f}} [{{test.primary.head_l11h11.aopc_minus_random.low:.3f}}, {{test.primary.head_l11h11.aopc_minus_random.high:.3f}}] | {{test.primary.head_l11h11.spearman_with_abs_ig_median.estimate:.2f}} [{{test.primary.head_l11h11.spearman_with_abs_ig_median.low:.2f}}, {{test.primary.head_l11h11.spearman_with_abs_ig_median.high:.2f}}] | {{test.primary.head_l11h11.decision}} |

For scale, the random ranking has AOPC {{test.secondary.aopc.random:.3f}} and Integrated Gradients {{test.secondary.aopc.ig:.3f}}.

### What the test results show

- **Three variants rank tokens the model is sensitive to.** For V1, V2 and V5 the whole interval for AOPC minus random lies above zero. V4 is above random by a small margin, with a lower bound close to zero.
- **Rollout is below random.** Its interval for AOPC minus random lies entirely below zero, and its median correlation with |IG| is negative. Masking the tokens rollout ranks highest lowers the predicted-class probability less than masking random tokens.
- **No variant agrees with IG at the pre-registered level.** The highest upper bound for the median Spearman is {{test.primary.head_l11h11.spearman_with_abs_ig_median.high:.2f}}, below the threshold of {{test.settings.spearman_threshold}}.
- **The best attention variant reaches part of the IG reference.** V5, the strongest variant, has AOPC {{test.primary.head_l11h11.aopc:.3f}} against {{test.secondary.aopc.ig:.3f}} for IG.

### Dev versus test

| Variant | Dev: AOPC minus random | Test: AOPC minus random | Dev: median Spearman | Test: median Spearman |
|---|---|---|---|---|
| V1 | {{dev_protocol.primary.last_mean.aopc_minus_random.estimate:.3f}} | {{test.primary.last_mean.aopc_minus_random.estimate:.3f}} | {{dev_protocol.primary.last_mean.spearman_with_abs_ig_median.estimate:.2f}} | {{test.primary.last_mean.spearman_with_abs_ig_median.estimate:.2f}} |
| V2 | {{dev_protocol.primary.last_max.aopc_minus_random.estimate:.3f}} | {{test.primary.last_max.aopc_minus_random.estimate:.3f}} | {{dev_protocol.primary.last_max.spearman_with_abs_ig_median.estimate:.2f}} | {{test.primary.last_max.spearman_with_abs_ig_median.estimate:.2f}} |
| V3 | {{dev_protocol.primary.rollout.aopc_minus_random.estimate:.3f}} | {{test.primary.rollout.aopc_minus_random.estimate:.3f}} | {{dev_protocol.primary.rollout.spearman_with_abs_ig_median.estimate:.2f}} | {{test.primary.rollout.spearman_with_abs_ig_median.estimate:.2f}} |
| V4 | {{dev_protocol.primary.head_l12h1.aopc_minus_random.estimate:.3f}} | {{test.primary.head_l12h1.aopc_minus_random.estimate:.3f}} | {{dev_protocol.primary.head_l12h1.spearman_with_abs_ig_median.estimate:.2f}} | {{test.primary.head_l12h1.spearman_with_abs_ig_median.estimate:.2f}} |
| V5 | {{dev_protocol.primary.head_l11h11.aopc_minus_random.estimate:.3f}} | {{test.primary.head_l11h11.aopc_minus_random.estimate:.3f}} | {{dev_protocol.primary.head_l11h11.spearman_with_abs_ig_median.estimate:.2f}} | {{test.primary.head_l11h11.spearman_with_abs_ig_median.estimate:.2f}} |

Every variant received the same decision on dev and on test. V5 was selected on dev, so its dev AOPC gain is optimistic; the gain is lower on test, as expected after selection, and V5 remains the strongest variant.

### Validity checks

- **IG convergence.** On test, {{test.validity.ig_relative_delta_over_threshold_fraction:.1%}} of sentences had a completeness gap above {{test.settings.ig_relative_delta_threshold:.0%}} of the logit gap. Repeating the analysis on the {{test.validity.sensitivity_ig_converged_only.n_sentences}} converged sentences changed no decision.
- **Determinism.** The final evaluation was run twice into separate directories; the two result files were byte-identical.

### Secondary result: correct versus incorrect predictions

AOPC minus random, test split, without intervals (these do not enter the decision):

| Variant | Correct (n = {{test.secondary.aopc_minus_random_by_correctness.correct.n}}) | Incorrect (n = {{test.secondary.aopc_minus_random_by_correctness.incorrect.n}}) |
|---|---|---|
| V1 | {{test.secondary.aopc_minus_random_by_correctness.correct.last_mean:.3f}} | {{test.secondary.aopc_minus_random_by_correctness.incorrect.last_mean:.3f}} |
| V2 | {{test.secondary.aopc_minus_random_by_correctness.correct.last_max:.3f}} | {{test.secondary.aopc_minus_random_by_correctness.incorrect.last_max:.3f}} |
| V3 | {{test.secondary.aopc_minus_random_by_correctness.correct.rollout:.3f}} | {{test.secondary.aopc_minus_random_by_correctness.incorrect.rollout:.3f}} |
| V4 | {{test.secondary.aopc_minus_random_by_correctness.correct.head_l12h1:.3f}} | {{test.secondary.aopc_minus_random_by_correctness.incorrect.head_l12h1:.3f}} |
| V5 | {{test.secondary.aopc_minus_random_by_correctness.correct.head_l11h11:.3f}} | {{test.secondary.aopc_minus_random_by_correctness.incorrect.head_l11h11:.3f}} |

The incorrect group is small, and V4 on that group moved from {{dev_protocol.secondary.aopc_minus_random_by_correctness.incorrect.head_l12h1:.3f}} on dev to {{test.secondary.aopc_minus_random_by_correctness.incorrect.head_l12h1:.3f}} on test, so these values are not interpreted further.

## Exploratory dev results

These came before the protocol and informed it. They are dev-only and were not tested on held-out data except through the variants above.

- **Single-token ablation with one head.** Masking the token V4 attends to most flipped {{ablation_flip_rate:.1%}} of dev predictions, against {{random_ablation_flip_rate:.1%}} for a random token (standard deviation across five random draws: {{random_ablation_flip_rate_std:.1%}}).
- **Head sweep.** Repeating that ablation for every head on {{sweep.n_examples}} dev sentences, {{sweep.heads_above_random}} heads flipped more predictions than the random token ({{sweep.random_flip_rate:.1%}}). The highest was layer {{sweep.top_heads.0.layer}}, head {{sweep.top_heads.0.head}} at {{sweep.top_heads.0.flip_rate:.1%}}, which became V5. Choosing one head out of all of them on a small sample inflates its dev value; the test split is the check.
- **Comprehensiveness by k on dev.** At k = 1, IG reached {{comprehensiveness_ig_k1:.3f}}, last-layer mean attention {{comprehensiveness_last_mean_k1:.3f}}, random {{comprehensiveness_random_k1:.3f}} and rollout {{comprehensiveness_rollout_k1:.3f}}. The order IG, last-layer mean, random, rollout held at every k.

## Limitations

- One model, one dataset and one task (binary sentiment). Results may differ for other architectures, longer inputs or tasks where the decision depends on many tokens.
- Masking with `[MASK]` produces inputs unlike the training data. Comparing against random masking, which has the same shift, controls for part of this, but the absolute probability drops are not interpreted on their own.
- Integrated Gradients is another attribution method, not ground truth. Low agreement with IG shows that the two methods rank tokens differently, not which one is right. IG also depends on its baseline; only the `[PAD]` baseline was used.
- The decision thresholds are conventions chosen in advance, not derived from data.
- No human judgments of token importance were collected.
- Only the [CLS] query row was used. Other ways of reading attention (other query positions, attention norms weighted by value vectors) were not tested.

## Conclusion

On this model, last-layer [CLS] attention carries information about which tokens the classifier is sensitive to: masking its top-ranked tokens lowers the predicted probability more than masking random tokens, on held-out data and with intervals that exclude zero. That information is partial. The attention ranking agrees only weakly with Integrated Gradients, it recovers a smaller share of the probability drop than IG does, and rollout, a widely used multi-layer aggregation, does worse than random. Attention weights from this model are therefore best read as a partial and noisy signal about model behaviour. Treating them as an explanation of a prediction would need evidence this study did not find.

## Reproducibility

The code is the `attnlab` package in the project repository. `make verify` runs lint, tests and app tests; `make eval` reproduces every dev number and compares it with a committed baseline; `make final-eval` runs the held-out evaluation and refuses to run twice or before the protocol is frozen. The frozen protocol is `docs/protocol.md`. Seeds and model and dataset revisions are pinned in `attnlab.config`.

## References

- Abnar, S. and Zuidema, W. (2020). Quantifying Attention Flow in Transformers. ACL.
- DeYoung, J. et al. (2020). ERASER: A Benchmark to Evaluate Rationalized NLP Models. ACL.
- Jain, S. and Wallace, B. C. (2019). Attention is not Explanation. NAACL.
- Serrano, S. and Smith, N. A. (2019). Is Attention Interpretable? ACL.
- Sundararajan, M., Taly, A. and Yan, Q. (2017). Axiomatic Attribution for Deep Networks. ICML.
- Wiegreffe, S. and Pinter, Y. (2019). Attention is not not Explanation. EMNLP.
