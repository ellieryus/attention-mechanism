---
title: "Do Attention Weights Track What a Model Relies On?"
subtitle: "An interactive attention explorer and a test on BERT sentiment classification"
author:
  - "Ellie Ha"
  - "McGill ID: 261266871"
  - "Master of Management in Analytics"
  - "Desautels Faculty of Management, McGill University"
  - "BUSA 611 Independent Study (1.5 credits), Fall 2026" # <!-- number-ok -->
  - "Supervisor: Professor Taha"
  - "Live app: attention-explorer.streamlit.app"
  - "Code: github.com/ellieryus/attention-mechanism"
date: "December 2026"
---

```{=openxml}
<w:p><w:r><w:br w:type="page"/></w:r></w:p>
```

# Summary

Language models such as BERT and GPT-2 are widely used, but most people who use them cannot see how they reach a prediction. A popular way to look inside is to plot the model's attention weights, which show how much each word draws on the other words in the sentence. These plots are easy to read, so they are often taken as a picture of what the model "looked at." In this project I built an interactive tool that shows these weights for BERT and GPT-2, and then tested whether attention actually points to the words a BERT sentiment classifier relies on.

The test has two parts. First, I hid the words that attention ranks highest and measured how much the model's confidence dropped, compared with hiding random words. Second, I compared the attention ranking with Integrated Gradients, a method that measures each word's contribution from the model's gradients. All choices were fixed on one half of the data before I looked at the other half.

On the held-out half ({{final.n_sentences}} sentences), hiding the words that attention in the last two layers ranked highest lowered the model's confidence more than hiding random words. This held for four of the five attention methods I tested, with confidence intervals clear of zero. The attention rankings, however, agreed only weakly with Integrated Gradients, and none reached the agreement level I had set in advance. Attention rollout, a method that combines attention across all layers, did worse than random. My conclusion is that, for this model, attention carries some real information about which words matter, but it is a partial and noisy signal, and it should not be shown to users as the reason for a prediction without a check like the ones in this report.

# Introduction

The motivation for this study came from a gap I noticed in practice: people use modern language models every day without any view of how they work inside. Attention visualization is one of the few views that are easy to produce and easy to read, which is why I chose it as the subject of my independent study.

The project had two goals, which match the two parts of my proposal:

1. **Build a tool.** An interactive web application where a user picks a model, types any sentence, and sees how attention is distributed across words, layers and heads.
2. **Evaluate what the tool shows.** Test, with a clear procedure, whether attention weights track the words the model depends on, so that the pictures in the tool can be read with the right amount of trust.

The research question for the second part is narrow: *for a BERT model fine-tuned for sentiment classification, do the words that receive the most attention matter to the prediction more than random words, and how closely does the attention ranking agree with a gradient-based attribution method?*

# Background: what attention is

This section explains the idea in plain terms. Readers who know Transformers can skip it.

**Words as vectors.** A model like BERT (Devlin et al., 2019) first turns each word, or piece of a word, into a list of numbers called a vector. Rare words are split into pieces; for example, the tokenizer splits *engrossing* into `eng`, `##ross` and `##ing`, where `##` marks a piece that continues the previous one. I call each piece a token.

**Attention as mixing.** The model then updates each token's vector by mixing in information from the other tokens in the sentence. The attention weights are the mixing proportions: for each token, there is one weight per token in the sentence, all weights are between 0 and 1, and they add up to 1. A large weight from token A to token B means that A's new vector takes a large share from B (Vaswani et al., 2017).

**Layers and heads.** BERT repeats this mixing in 12 layers. In each layer there are 12 "heads" that do the mixing in parallel, each with its own weights, so a single sentence produces 144 attention tables.

**The [CLS] token.** For classification, BERT adds a special token, [CLS], at the start of every sentence, and a token [SEP] at the end. The classifier makes its decision from the final vector of [CLS]. The row of attention weights that belongs to [CLS] therefore shows how much each word fed directly into the vector the classifier uses, in a given layer and head. This row is the one people usually plot, and it is the one I test.

**Why attention might mislead.** Three facts suggest caution. First, by the last layer every vector already contains information mixed in from the whole sentence, so a high weight on a word does not mean the information came only from that word. Second, a weight measures how much of a word is mixed in; it says nothing directly about how much the prediction would change without that word. Third, there are 144 tables and several ways to summarize them, and different summaries can point to different words.

**Related work.** Jain and Wallace (2019) found that attention weights often correlate weakly with gradient-based measures of word importance, and that quite different attention patterns can lead to the same prediction. Serrano and Smith (2019) found that removing the components with the highest attention often changed predictions less than removing components chosen by gradient-based rankings. Wiegreffe and Pinter (2019) argued that whether attention counts as an explanation depends on how "explanation" is defined, and proposed alternative tests. Abnar and Zuidema (2020) proposed attention rollout, which multiplies attention through the layers to account for the mixing described above, and reported that it matched gradient and ablation-based importance better than raw attention in their experiments. Kobayashi et al. (2020) showed that attention weights ignore the size of the vectors being mixed, and proposed weighting by vector norms. My study does not settle this debate. It tests a few common ways of reading attention on one model, with a procedure fixed in advance and data held out for the final check.

# The tool: Attention Explorer

The tool is a web application written in Python with Streamlit. It loads the models through the Hugging Face Transformers library (Wolf et al., 2020). A live version runs at <https://attention-explorer.streamlit.app/>. It is hosted for free on Streamlit Community Cloud, so after some hours without visitors it goes to sleep, and the first visit then takes about a minute to wake it up.

**What the user can do.**

- Choose a model: BERT fine-tuned for sentiment on SST-2 (`{{provenance.model}}`, Morris et al., 2020) or GPT-2 (Radford et al., 2019), a model that predicts the next word.
- Type any sentence and see the result update.
- Pick a layer with a slider, and show either the average over heads, the maximum over heads, or any single head.
- Switch between three tabs:
  - **Attention:** a heatmap where each row is a token and each column shows how much that token draws on every other token (Figure 1).
  - **Rollout:** the same heatmap for attention rollout, which combines all layers.
  - **Reliability check:** for BERT, the prediction with its confidence, and what happens to that confidence when the token that [CLS] attends to most in layer 12, head 1 is replaced by [MASK]. For GPT-2 this tab shows the predicted next word.

The Reliability check tab puts a simple test next to the heatmap, so a user can see whether the highlighted word actually changes the prediction. It uses layer 12, head 1 because I fixed that head at the start of the project, before running any evaluation. The evaluation later showed that this head is the weakest of the methods that beat random (V4 in the Results), so a future version should use the last-layer average (V1) or the head chosen by the search (V5).

[Insert a screenshot of the app here: open https://attention-explorer.streamlit.app/ and capture the window.]

![Figure 1](reports/figures/worked_example_last_layer.png){width=100%}\

::: {custom-style="Image Caption"}
Figure 1. Last-layer attention for one dev sentence, averaged over the 12 heads, as drawn by the tool's plotting code. The sentence is "it gets onto the screen just about as much of the novella as one could reasonably expect, and is engrossing and moving in its own right." Each row is a token and each column is the token it draws from. Much of the weight goes to the comma, the period and [SEP], a pattern also reported by Clark et al. (2019).
:::

**How the code is organized.** All logic lives in one Python package (`attnlab`): loading models, running the model and collecting attention, summarizing attention, the masking tests and the plots. The app and the analysis call the same functions, so what the app shows is what was tested. Model and dataset versions are pinned, random seeds are fixed, and more than 350 automated tests check properties such as "attention rows add up to 1," "special tokens are never masked" and "the same seed gives the same results." The tests also run automatically on GitHub for every proposed change.

# How I tested attention

## Model and data

- **Model:** `{{provenance.model}}`, a BERT-base model fine-tuned on SST-2, run on CPU in evaluation mode.
- **Data:** the Stanford Sentiment Treebank, binary version (SST-2; Socher et al., 2013), from the GLUE benchmark (Wang et al., 2019). GLUE does not publish labels for its test set, so I used the labeled validation set and split it once, with a fixed seed, into two halves: a **dev** half of {{n_examples}} sentences, used for all exploration and every decision, and a **test** half of {{final.n_sentences}} sentences, kept untouched until the end. The code refuses to read the test half anywhere except in the final evaluation script.
- **Accuracy:** the model classified {{accuracy:.1%}} of dev sentences and {{final.accuracy:.1%}} of test sentences correctly.

## Five ways of reading attention

Each method gives every word in a sentence a score, using the [CLS] row described above. Layers and heads are numbered from 1, so layer 12 is the last layer and layer 11 is the one before it.

| ID | Method | Why I included it |
|---|---|---|
| V1 | Layer 12, average of the 12 heads | the most common summary; the best of the standard summaries on dev, before the head search |
| V2 | Layer 12, maximum over the 12 heads | close second to V1 on dev |
| V3 | Attention rollout (Abnar and Zuidema, 2020) | below random on dev; I wanted to see if that held |
| V4 | Layer 12, head 1 | fixed at the start of the project, before any search; also the head used by the app's Reliability check tab |
| V5 | Layer 11, head 11 | the best of all 144 heads in a search on dev data |

For comparison I used two reference rankings. The **random** ranking is the floor that any useful method should beat; it was drawn once per sentence from a fixed seed, so every run uses the same random ranking. **Integrated Gradients** is a gradient-based method, used as a stronger reference.

## Test 1: hide the top words and watch the confidence

If a method really finds the words the model relies on, hiding those words should hurt the model more than hiding random words. For each sentence I replaced the top-ranked words with [MASK] and recorded the drop in the probability of the class the model had predicted. This measure is called comprehensiveness (DeYoung et al., 2020). I did this for the top 1, 3 and 5 tokens, and for the top 10% and 20% of the tokens, and averaged the five drops into one number per sentence, the AOPC (Samek et al., 2017). Using the average means I could not pick a favorable number of hidden words after seeing the results. For the percentages, the count was rounded up, so at least one token was always hidden, and a sentence with fewer tokens than the target had all of them hidden. [CLS] and [SEP] were never masked and did not count toward the percentages.

## Test 2: compare with Integrated Gradients

Integrated Gradients (Sundararajan et al., 2017) starts from a "blank" version of the sentence, where every word is replaced by a padding token, and moves step by step to the real sentence. At each step it measures how sensitive the model's score is to each word, and adds these up. The scores have a useful property: they add up to the difference between the model's score on the real sentence and on the blank one. I used the Captum library (Kokhlikyan et al., 2020) with {{protocol.ig_steps}} steps.

For each sentence, I measured how similar the attention ranking is to the ranking by the size of the IG scores, using the Spearman rank correlation (1 means the same order, 0 means unrelated, −1 means reversed). I report the median over sentences.

## The decision rule, fixed before the final test

To avoid adjusting the rule to fit the results, I wrote the procedure down and froze it before running anything on the test half. A method counts as **tracking the model** only if both conditions hold:

1. **It beats random in Test 1:** the average gain in AOPC over the random ranking is above zero, with a {{final.settings.level:.0%}} confidence interval that stays above zero.
2. **It agrees with IG in Test 2:** the median Spearman correlation is at least {{final.settings.spearman_threshold}}, with its {{final.settings.level:.0%}} interval above zero.

The confidence intervals come from the bootstrap (Efron and Tibshirani, 1993): I resampled the sentences {{final.settings.n_resamples}} times and looked at how much each result moved. I used {{final.settings.level:.0%}} intervals instead of the usual 95% because I was testing five methods at once. Splitting the usual 5% error rate across five methods gives 1% each, so {{final.settings.level:.0%}} intervals are roughly a Bonferroni correction. The threshold of {{final.settings.spearman_threshold}} is a conventional boundary for a moderate correlation. V1 and V2 were already below this threshold on dev; I kept it anyway rather than lowering it to fit.

A method that meets only the first condition is labeled "above random, weak agreement with IG" (the protocol file calls this "above random but disagrees with IG").

# Results

## Main results on the held-out test half

| Method | Gain over random in Test 1 (AOPC) | Agreement with IG (median Spearman) | Decision |
|---|---|---|---|
| V1 layer 12, average | {{final.primary.last_mean.aopc_minus_random.estimate:.3f}} [{{final.primary.last_mean.aopc_minus_random.low:.3f}}, {{final.primary.last_mean.aopc_minus_random.high:.3f}}] | {{final.primary.last_mean.spearman_with_abs_ig_median.estimate:.2f}} [{{final.primary.last_mean.spearman_with_abs_ig_median.low:.2f}}, {{final.primary.last_mean.spearman_with_abs_ig_median.high:.2f}}] | above random, weak agreement with IG |
| V2 layer 12, maximum | {{final.primary.last_max.aopc_minus_random.estimate:.3f}} [{{final.primary.last_max.aopc_minus_random.low:.3f}}, {{final.primary.last_max.aopc_minus_random.high:.3f}}] | {{final.primary.last_max.spearman_with_abs_ig_median.estimate:.2f}} [{{final.primary.last_max.spearman_with_abs_ig_median.low:.2f}}, {{final.primary.last_max.spearman_with_abs_ig_median.high:.2f}}] | above random, weak agreement with IG |
| V3 rollout | {{final.primary.rollout.aopc_minus_random.estimate:.3f}} [{{final.primary.rollout.aopc_minus_random.low:.3f}}, {{final.primary.rollout.aopc_minus_random.high:.3f}}] | {{final.primary.rollout.spearman_with_abs_ig_median.estimate:.2f}} [{{final.primary.rollout.spearman_with_abs_ig_median.low:.2f}}, {{final.primary.rollout.spearman_with_abs_ig_median.high:.2f}}] | no evidence of tracking |
| V4 layer 12, head 1 | {{final.primary.head_l12h1.aopc_minus_random.estimate:.3f}} [{{final.primary.head_l12h1.aopc_minus_random.low:.3f}}, {{final.primary.head_l12h1.aopc_minus_random.high:.3f}}] | {{final.primary.head_l12h1.spearman_with_abs_ig_median.estimate:.2f}} [{{final.primary.head_l12h1.spearman_with_abs_ig_median.low:.2f}}, {{final.primary.head_l12h1.spearman_with_abs_ig_median.high:.2f}}] | above random, weak agreement with IG |
| V5 layer 11, head 11 | {{final.primary.head_l11h11.aopc_minus_random.estimate:.3f}} [{{final.primary.head_l11h11.aopc_minus_random.low:.3f}}, {{final.primary.head_l11h11.aopc_minus_random.high:.3f}}] | {{final.primary.head_l11h11.spearman_with_abs_ig_median.estimate:.2f}} [{{final.primary.head_l11h11.spearman_with_abs_ig_median.low:.2f}}, {{final.primary.head_l11h11.spearman_with_abs_ig_median.high:.2f}}] | above random, weak agreement with IG |

Numbers in brackets are {{final.settings.level:.0%}} confidence intervals. For scale, the average AOPC was {{final.secondary.aopc.random:.3f}} for the random ranking and {{final.secondary.aopc.ig:.3f}} for Integrated Gradients.

![Figure 2](reports/rendered/figures/test_aopc_minus_random.png){width=90%}\

::: {custom-style="Image Caption"}
Figure 2. Test 1 on the held-out half: how much more each method lowered the model's confidence than random masking. Dots are averages, bars are confidence intervals. A bar entirely right of zero means the method beat random.
:::

![Figure 3](reports/rendered/figures/test_spearman_with_ig.png){width=90%}\

::: {custom-style="Image Caption"}
Figure 3. Test 2 on the held-out half: agreement between each method's ranking and Integrated Gradients. The dashed line is the threshold fixed before the test.
:::

What the results show:

- **Attention in the last two layers beats random.** For V1, V2 (layer 12) and V5 (layer 11) the whole interval is above zero (Figure 2). V4 (layer 12, head 1) is also above zero, but only just.
- **Rollout does worse than random.** Its whole interval is below zero, and its ranking is slightly reversed relative to IG. Hiding the words that rollout ranks highest lowered the model's confidence less than hiding random words.
- **No method agrees with IG at the level I set.** The highest upper bound of any interval was {{final.primary.head_l11h11.spearman_with_abs_ig_median.high:.2f}}, below the threshold of {{final.settings.spearman_threshold}} (Figure 3).
- **Attention's top words matter less than IG's.** The best attention method, V5, reached an AOPC of {{final.secondary.aopc.head_l11h11:.3f}}, against {{final.secondary.aopc.ig:.3f}} for IG. Hiding the words IG ranks highest hurt the model more than hiding the words any attention method picked.

## Did the dev results hold on the test half?

| Method | Gain over random, dev | Gain over random, test | Agreement with IG, dev | Agreement with IG, test |
|---|---|---|---|---|
| V1 | {{dev_protocol.primary.last_mean.aopc_minus_random.estimate:.3f}} | {{final.primary.last_mean.aopc_minus_random.estimate:.3f}} | {{dev_protocol.primary.last_mean.spearman_with_abs_ig_median.estimate:.2f}} | {{final.primary.last_mean.spearman_with_abs_ig_median.estimate:.2f}} |
| V2 | {{dev_protocol.primary.last_max.aopc_minus_random.estimate:.3f}} | {{final.primary.last_max.aopc_minus_random.estimate:.3f}} | {{dev_protocol.primary.last_max.spearman_with_abs_ig_median.estimate:.2f}} | {{final.primary.last_max.spearman_with_abs_ig_median.estimate:.2f}} |
| V3 | {{dev_protocol.primary.rollout.aopc_minus_random.estimate:.3f}} | {{final.primary.rollout.aopc_minus_random.estimate:.3f}} | {{dev_protocol.primary.rollout.spearman_with_abs_ig_median.estimate:.2f}} | {{final.primary.rollout.spearman_with_abs_ig_median.estimate:.2f}} |
| V4 | {{dev_protocol.primary.head_l12h1.aopc_minus_random.estimate:.3f}} | {{final.primary.head_l12h1.aopc_minus_random.estimate:.3f}} | {{dev_protocol.primary.head_l12h1.spearman_with_abs_ig_median.estimate:.2f}} | {{final.primary.head_l12h1.spearman_with_abs_ig_median.estimate:.2f}} |
| V5 | {{dev_protocol.primary.head_l11h11.aopc_minus_random.estimate:.3f}} | {{final.primary.head_l11h11.aopc_minus_random.estimate:.3f}} | {{dev_protocol.primary.head_l11h11.spearman_with_abs_ig_median.estimate:.2f}} | {{final.primary.head_l11h11.spearman_with_abs_ig_median.estimate:.2f}} |

Every method received the same decision on both halves. V5 was chosen because it did best on dev, so its dev result was expected to be optimistic. Its gain over random was lower on the test half, as expected, but it remained the strongest attention method.

## Checks on the results

- **Integrated Gradients accuracy.** IG is computed in steps, so its scores only approximately add up to the change in the model's score. On the test half, {{final.validity.ig_relative_delta_over_threshold_fraction:.1%}} of sentences had an error above {{final.settings.ig_relative_delta_threshold:.0%}} of that change. Repeating the analysis without those sentences ({{final.validity.sensitivity_ig_converged_only.n_sentences}} remained) did not change any decision.
- **Repeatability.** The final evaluation script refuses to overwrite an existing result. To check that it is repeatable, I ran it a second time with the output going to a separate folder; the two result files were identical byte for byte. All numbers in this report come from the first run.
- **Correct and incorrect predictions.** As a secondary look, I split the test half by whether the model was right. The model was wrong on only {{final.secondary.aopc_minus_random_by_correctness.incorrect.n}} sentences, and the results for that small group changed a lot between dev and test (for V4, from {{dev_protocol.secondary.aopc_minus_random_by_correctness.incorrect.head_l12h1:.3f}} to {{final.secondary.aopc_minus_random_by_correctness.incorrect.head_l12h1:.3f}}), so I do not draw conclusions from it. The full numbers are in Appendix B.

# Discussion and implications for explainability

**What the results mean.** Attention in the last two layers is not noise: the words it highlights matter to this model more than random words, on data that played no part in choosing the methods. But it is a weak guide. Its ranking of words agrees only loosely with Integrated Gradients, and hiding the words it picks lowers the model's confidence less than hiding the words IG picks. Low agreement with IG does not prove that attention is wrong, because IG is also a method with its own assumptions. It does mean that the two methods would often tell a user different stories about the same prediction.

**Why rollout did poorly here.** Rollout was designed to fix a real problem, the mixing across layers, and Abnar and Zuidema (2020) found it helpful in their experiments. On this model it ranked words worse than chance. Their experiments used different models and tasks, and I read only the [CLS] row of the result, so the two findings are not in direct conflict. The practical lesson is that an aggregation method that works in one setting needs to be checked again before it is trusted in another.

**Implications for explainability.** For people who build or use explanation tools, I take a few lessons from this study. An attention heatmap is a picture of how the model moves information between words. That is useful to see, but it is a different thing from the reason for a decision, and a tool that shows attention, including mine, should say so on the screen. A check is also cheap enough to include: the masking test against a random baseline needs only a handful of extra model runs per sentence, and the full dev evaluation in this project, including Integrated Gradients, ran in under ten minutes on a laptop CPU.

How the evaluation is run matters as much as which method is used. Individual heads varied widely (Appendix A, Figure A3), so picking the best of 144 heads and reporting its score on the same data would have overstated it. This is why I tested V5 on held-out data, where its gain did shrink. Writing the decision rule down before the final test also meant I could not adjust the threshold or the choice of methods after seeing the final numbers.

# Limitations

All experiments used a single model, a single dataset and one task (binary sentiment classification), so the results may not carry over to other models, to longer texts, or to tasks where the decision depends on many words. The tool also shows GPT-2, but I evaluated only BERT, because the masking test needs a [MASK] token and a single predicted label. Each half of the data had {{final.n_sentences}} sentences from one fixed split, and V5 was chosen from a search over {{sweep.n_examples}} dev sentences.

Replacing words with [MASK] creates sentences unlike those the model saw in training. Comparing against random masking, which introduces the same change, controls for part of this, but the absolute drops in confidence should not be read on their own. Integrated Gradients is another attribution method rather than ground truth, so low agreement with it shows only that the two methods rank words differently; it does not show which one is right. IG also depends on its starting point, and I tested only the padding baseline. The decision thresholds were set in advance by convention rather than derived from data, and no human judgments of word importance were collected. Finally, I read attention only from the [CLS] row, so other ways of reading it, such as other positions or attention weighted by vector norms (Kobayashi et al., 2020), were not tested.

# Conclusion

I built an interactive tool that shows attention inside BERT and GPT-2, and used it as the starting point for a test of what those pictures mean. On a BERT sentiment model, the words that attention in the last two layers highlights do matter to the prediction more than random words, but attention agrees only weakly with a gradient-based method, and attention rollout performs worse than random. For this model, attention weights give a rough and incomplete hint about which words matter. Presenting them as the reason for a prediction would need evidence that this study did not find.

# Reproducibility

The code is in the project repository (<https://github.com/ellieryus/attention-mechanism>) as the `attnlab` package. `make verify` runs the style checks and all automated tests; `make eval` recomputes every dev number in this report and compares it with saved reference values; `make final-eval` runs the held-out evaluation, and refuses to run before the procedure is frozen or to overwrite an existing result; `make report` fills every number in this report from the saved result files, so none was typed by hand. The frozen procedure is in `docs/protocol.md`.

# References

Abnar, S., & Zuidema, W. (2020). Quantifying attention flow in transformers. In *Proceedings of the 58th Annual Meeting of the Association for Computational Linguistics* (pp. 4190–4197).

Clark, K., Khandelwal, U., Levy, O., & Manning, C. D. (2019). What does BERT look at? An analysis of BERT's attention. In *Proceedings of the 2019 ACL Workshop BlackboxNLP* (pp. 276–286).

Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019). BERT: Pre-training of deep bidirectional transformers for language understanding. In *Proceedings of NAACL-HLT 2019* (pp. 4171–4186).

DeYoung, J., Jain, S., Rajani, N. F., Lehman, E., Xiong, C., Socher, R., & Wallace, B. C. (2020). ERASER: A benchmark to evaluate rationalized NLP models. In *Proceedings of the 58th Annual Meeting of the Association for Computational Linguistics* (pp. 4443–4458).

Efron, B., & Tibshirani, R. J. (1993). *An introduction to the bootstrap*. Chapman & Hall.

Jain, S., & Wallace, B. C. (2019). Attention is not explanation. In *Proceedings of NAACL-HLT 2019* (pp. 3543–3556).

Kobayashi, G., Kuribayashi, T., Yokoi, S., & Inui, K. (2020). Attention is not only a weight: Analyzing transformers with vector norms. In *Proceedings of EMNLP 2020* (pp. 7057–7075).

Kokhlikyan, N., Miglani, V., Martin, M., Wang, E., Alsallakh, B., Reynolds, J., Melnikov, A., Kliushkina, N., Araya, C., Yan, S., & Reblitz-Richardson, O. (2020). Captum: A unified and generic model interpretability library for PyTorch. *arXiv preprint arXiv:2009.07896*. <!-- number-ok -->

Morris, J., Lifland, E., Yoo, J. Y., Grigsby, J., Jin, D., & Qi, Y. (2020). TextAttack: A framework for adversarial attacks, data augmentation, and adversarial training in NLP. In *Proceedings of EMNLP 2020: System Demonstrations* (pp. 119–126).

Radford, A., Wu, J., Child, R., Luan, D., Amodei, D., & Sutskever, I. (2019). *Language models are unsupervised multitask learners*. OpenAI technical report.

Samek, W., Binder, A., Montavon, G., Lapuschkin, S., & Müller, K.-R. (2017). Evaluating the visualization of what a deep neural network has learned. *IEEE Transactions on Neural Networks and Learning Systems, 28*(11), 2660–2673.

Serrano, S., & Smith, N. A. (2019). Is attention interpretable? In *Proceedings of the 57th Annual Meeting of the Association for Computational Linguistics* (pp. 2931–2951).

Socher, R., Perelygin, A., Wu, J., Chuang, J., Manning, C. D., Ng, A., & Potts, C. (2013). Recursive deep models for semantic compositionality over a sentiment treebank. In *Proceedings of EMNLP 2013* (pp. 1631–1642).

Sundararajan, M., Taly, A., & Yan, Q. (2017). Axiomatic attribution for deep networks. In *Proceedings of the 34th International Conference on Machine Learning* (pp. 3319–3328).

Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). Attention is all you need. In *Advances in Neural Information Processing Systems 30* (pp. 5998–6008).

Wang, A., Singh, A., Michael, J., Hill, F., Levy, O., & Bowman, S. R. (2019). GLUE: A multi-task benchmark and analysis platform for natural language understanding. In *International Conference on Learning Representations (ICLR 2019)*.

Wiegreffe, S., & Pinter, Y. (2019). Attention is not not explanation. In *Proceedings of EMNLP-IJCNLP 2019* (pp. 11–20).

Wolf, T., Debut, L., Sanh, V., Chaumond, J., Delangue, C., Moi, A., et al. (2020). Transformers: State-of-the-art natural language processing. In *Proceedings of EMNLP 2020: System Demonstrations* (pp. 38–45).

```{=openxml}
<w:p><w:r><w:br w:type="page"/></w:r></w:p>
```

# Appendix A: Additional figures (dev half)

These figures come from the dev half ({{n_examples}} sentences), which I used to explore and to choose the methods. They show the same patterns as the test results.

![Figure A1](reports/figures/comprehensiveness_curve.png){width=95%}\

::: {custom-style="Image Caption"}
Figure A1. Test 1 on the dev half, for each number of hidden words. "k1" means the top word was hidden, "k10pct" means the top 10% of words. The order IG, last-layer average, last-layer maximum, random, rollout is the same at every k.
:::

![Figure A2](reports/figures/spearman_by_method.png){width=95%}\

::: {custom-style="Image Caption"}
Figure A2. Test 2 on the dev half: distribution of the per-sentence agreement with Integrated Gradients. Rollout (green) is centered slightly below zero; the two last-layer methods are centered around a weak positive value.
:::

![Figure A3](reports/figures/ablation_layer_head.png){width=80%}\

::: {custom-style="Image Caption"}
Figure A3. Head search on {{sweep.n_examples}} dev sentences: how often hiding the single word each head attends to most changed the prediction. Brighter cells are heads whose top word mattered more; the brightest, layer {{sweep.top_heads.0.layer}} head {{sweep.top_heads.0.head}}, became V5.
:::

![Figure A4](reports/figures/worked_example_rollout.png){width=100%}\

::: {custom-style="Image Caption"}
Figure A4. The same sentence as Figure 1, shown with attention rollout instead of last-layer attention.
:::

# Appendix B: Additional numbers

**Average AOPC on the test half** (higher means hiding the method's top words hurt the model more):

| V1 | V2 | V3 | V4 | V5 | Random | IG |
|---|---|---|---|---|---|---|
| {{final.secondary.aopc.last_mean:.3f}} | {{final.secondary.aopc.last_max:.3f}} | {{final.secondary.aopc.rollout:.3f}} | {{final.secondary.aopc.head_l12h1:.3f}} | {{final.secondary.aopc.head_l11h11:.3f}} | {{final.secondary.aopc.random:.3f}} | {{final.secondary.aopc.ig:.3f}} |

**Gain over random by whether the prediction was correct** (test half, no intervals):

| Method | Correct (n = {{final.secondary.aopc_minus_random_by_correctness.correct.n}}) | Incorrect (n = {{final.secondary.aopc_minus_random_by_correctness.incorrect.n}}) |
|---|---|---|
| V1 | {{final.secondary.aopc_minus_random_by_correctness.correct.last_mean:.3f}} | {{final.secondary.aopc_minus_random_by_correctness.incorrect.last_mean:.3f}} |
| V2 | {{final.secondary.aopc_minus_random_by_correctness.correct.last_max:.3f}} | {{final.secondary.aopc_minus_random_by_correctness.incorrect.last_max:.3f}} |
| V3 | {{final.secondary.aopc_minus_random_by_correctness.correct.rollout:.3f}} | {{final.secondary.aopc_minus_random_by_correctness.incorrect.rollout:.3f}} |
| V4 | {{final.secondary.aopc_minus_random_by_correctness.correct.head_l12h1:.3f}} | {{final.secondary.aopc_minus_random_by_correctness.incorrect.head_l12h1:.3f}} |
| V5 | {{final.secondary.aopc_minus_random_by_correctness.correct.head_l11h11:.3f}} | {{final.secondary.aopc_minus_random_by_correctness.incorrect.head_l11h11:.3f}} |

**Early dev experiment with a single word.** On the {{n_examples}} dev sentences, hiding the one word that layer 12, head 1 attends to most changed {{ablation_flip_rate:.1%}} of predictions. Hiding a random word changed {{random_ablation_flip_rate:.1%}}; this is an average over five random draws per sentence, with a standard deviation of {{random_ablation_flip_rate_std:.1%}} across the draws. In the head search on {{sweep.n_examples}} dev sentences, {{sweep.heads_above_random}} of the 144 heads changed more predictions than a random word did ({{sweep.random_flip_rate:.1%}}, also an average over five random draws per sentence, which is why it is not a whole number of sentences).

# Appendix C: Glossary

**Token:** a word or piece of a word, the unit the model reads.

**Attention weight:** the share of one token's information that goes into another token's updated vector; the weights for each token add up to 1.

**Head and layer:** BERT updates its vectors 12 times (layers); in each layer, 12 heads do this in parallel with their own weights. In this report both are numbered from 1.

**[CLS], [SEP], [MASK], [PAD]:** special tokens. [CLS] starts every sentence and its final vector is used for classification; [SEP] ends the sentence; [MASK] stands in for a hidden word; [PAD] is a filler token.

**Attention rollout:** a way of combining the attention of all layers into one table, by multiplying the layers' tables together, after adding a term for the shortcut (residual) connections that let each token keep part of its own vector.

**Integrated Gradients (IG):** a method that scores each word by how much the model's output changes as the sentence moves from a blank version to the real one.

**Comprehensiveness and AOPC:** the drop in the model's confidence when the top-ranked words are hidden; AOPC is that drop averaged over several numbers of hidden words.

**Spearman correlation:** how similar two rankings are, from −1 (reversed) through 0 (unrelated) to 1 (identical).

**Confidence interval:** a range that shows how much a result could move with a different sample of sentences.

**Dev and test halves:** the data used to explore and make choices (dev), and the data kept aside to check those choices once at the end (test).
