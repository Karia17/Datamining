# Research Paper Reading Priority — Experimental Report

## Problem and domain understanding

The stakeholder is a researcher choosing an order in which to read papers with limited time. The system uses titles, venues, publication years, and available author information to estimate reading preferences. A rating is a preference signal, not an objective judgment of scientific quality. Abstracts, full text, the researcher's topic profile, and hidden test labels are unavailable.

The output is one `id,priority` row for every test paper. Zero excludes a paper and every positive value includes it. Higher values put papers earlier within each hidden 298-paper split. The practical objective balances usefulness near the start of the list and recovery of worthwhile papers.

**Metric status:** The supplied overview describes a 60/40 title-similarity objective, but the detailed evaluation specifies an equally weighted harmonic mean of relevance and recall. This implementation follows the detailed definition provisionally. Official Evaluation/Rules links and teaching-team clarification were not supplied; no claim is made that this conflict has been resolved. No title-diversity benefit is assumed under the implemented metric.

For selected papers at positions starting from 1, gain is `g=(rating-1)/4`, weight is `w=1/log2(position+1)`, relevance is `Q=sum(w*g)/sum(w)`, recall is `R=selected worthwhile/all worthwhile`, and final score is `2*Q*R/(Q+R)`. Empty recommendations, no worthwhile papers, or either zero component produce score 0. Equal priorities are sorted by string ID, and no ideal-ranking normalization is applied.

## Data preparation and analysis

Inputs are the supplied `train.csv` (2,494 labeled papers), `Test.csv` (596 unlabeled papers), and `Submission.csv` (596 reference IDs). No external data, labels, pretrained embeddings, or network enrichment were used in the experiment. Raw files were preserved and their hashes recorded in the run manifest.

`Test.csv` was an RTF document containing CSV text. `striprtf` decoded formatting, Windows-1252 hex escapes, and Unicode controls before CSV parsing. The decoded intermediate is retained. Recovery preserved 596 unique IDs and exactly matched the sample ID set. HTML entities, Unicode forms, and whitespace were normalized consistently; quoted CSV fields were parsed by pandas. Missing authors were retained as empty strings rather than causing record deletion. The `doi` field mixes true DOI strings and source URLs, so raw identifiers were excluded from predictive features.

| Audit | Training | Test |
| --- | ---: | ---: |
| Missing titles | 0 | 0 |
| Missing authors | 192 | 41 |
| Missing venues | 0 | 0 |
| Rows in duplicate normalized-title sets | 16 | 0 |
| Rows in duplicate nonempty-identifier sets | 49 | 2 |
| Semantic Scholar source URLs | 1011 | 235 |
| Earliest publication year | 2016 | 2016 |
| Latest publication year | 2026 | 2025 |

There are 0 shared normalized title keys between training and test. Same-paper grouping uses exact normalized titles, canonicalized nonempty identifiers, and title character-TFIDF cosine similarity of at least 0.97 for titles with at least 20 normalized characters. Pair evidence is saved for inspection. This representation serves only to construct duplicate groups; predictive TF-IDF is always fitted within the training fold. These conservative groups cannot guarantee discovery of all semantic duplicates.

There are 3 shared nonempty canonical identifier values between training and test. Because these fields mix DOI values and source URLs and the title keys do not overlap, shared identifiers alone do not prove identical papers. No identifier-based label lookup or transfer is used for prediction.

Analysis of labels and their feature relationships uses the development partition. The holdout is reserved for the final evaluation. Unlabeled test metadata is inspected only for input quality and distribution shifts; it is not used to fit vocabularies, scale numeric features, or select supervised parameters.

![Development label distribution](figures/labels.png)

Development label counts are `{'1': 739, '2': 404, '3': 350, '4': 304, '5': 217}`. The worthwhile fraction (`Label > 1`) is 0.633. The median title length is 8.0 words, and the missing-author fraction is 0.078. A constant positive-priority baseline therefore tests whether broad selection alone already gives a useful score, while supervised models test whether metadata improves ordering and selection.

![Venue associations](figures/venues.png)

| venue | count | mean | worthwhile_fraction |
| --- | --- | --- | --- |
| cav | 527 | 2.1442 | 0.5408 |
| iclp | 377 | 2.9098 | 0.7321 |
| kr | 530 | 2.7283 | 0.7377 |
| lics | 486 | 1.9342 | 0.5103 |
| lpnmr | 94 | 3.0319 | 0.7979 |

Observed venue means range from 1.934 for `lics` to 3.032 for `lpnmr`. This association motivates a metadata ablation; it does not establish that venue determines usefulness. Venue can proxy collection composition or preference bias.

![Year distributions and associations](figures/years.png)

![Text lengths and missing metadata](figures/text_missingness.png)

### Observed train/test distribution shift

| venue | training_count | test_count | training_fraction | test_fraction |
| --- | --- | --- | --- | --- |
| kr | 661 | 151.0000 | 0.2650 | 0.2534 |
| cav | 657 | 221.0000 | 0.2634 | 0.3708 |
| lics | 604 | 187.0000 | 0.2422 | 0.3138 |
| iclp | 456 | 0.0000 | 0.1828 | 0.0000 |
| lpnmr | 116 | 37.0000 | 0.0465 | 0.0621 |

Training contains 456 ICLP records while the test file contains none, and venue proportions differ elsewhere. The latest training year is 2026 versus 2025 in test. These are observed covariate differences, not evidence about unknown test labels. The random grouped holdout represents the supplied training distribution and therefore does not fully test this shift. Source-aware or temporal validation is a justified next experiment, but the selected configuration was not changed after inspecting holdout performance.

## Insights connected to solution choices

| Evidence or task constraint | Interpretation | Implemented response |
| --- | --- | --- |
| Short titles contain technical terms; abstracts are unavailable | Sparse lexical matching is an inexpensive starting point, with limited semantic context | Word TF-IDF, unigrams/bigrams, regularized linear models |
| Venue/year and missingness may reflect source and preference patterns | Metadata may add information or overfit collection-specific structure | Title-only, metadata-only, combined, and author-feature comparisons |
| Some authors are missing and identities are high-cardinality | Author features require evidence and regularization | Empty-text handling, missingness indicator, optional regularized author TF-IDF |
| `doi` contains mixed identifiers; IDs encode record identity | Identifier memorization offers weak domain justification | Exclude ID and raw DOI/URL features from every model |
| Positive priorities select all such papers; zero changes recall | Selection and ordering need separate evaluation | Tune a selection policy and rank by expected usefulness |
| Supplied coverage is worthwhile-paper recall | Topic diversity does not directly raise the implemented score | No mandatory clustering or diversity reranking |

## Design and implementation

The substantive taught approaches are **regression** and **classification**. Ridge regression predicts gain `(Label - 1)/4`. Multiclass logistic regression estimates ratings 1–5; predicted gain is `sum_k P(Y=k)*(k-1)/4`, and worthwhile probability is `1-P(Y=1)`. Expected gain is a practical ranking surrogate, not a proof of optimality for the full harmonic objective.

TF-IDF uses `min_df=2`, sublinear term frequency, a 25,000-feature cap, and either unigrams or unigrams/bigrams. Ridge uses `lsqr` with tolerance `1e-6` and alpha 1 or 10. Logistic regression uses `lbfgs`, maximum 1,500 iterations, tolerance `1e-5`, and C 1 or 4 for title models. Metadata variants use alpha 10 or C 1. Venue is one-hot encoded with unknown-category handling; year, title length, author count, and missingness indicators are median-imputed and standardized. The author variant adds author-text TF-IDF capped at 12,000 features. No class balancing or probability calibration is applied; estimated probabilities should not be interpreted as validated confidence levels.

Ridge penalizes squared coefficients to regularize the least-squares fit, as described in the [scikit-learn 1.6 linear-model documentation](https://scikit-learn.org/1.6/modules/linear_model.html#ridge-regression-and-classification). Default word tokenization ignores punctuation and single-character tokens; mathematical symbols or one-letter concepts can therefore be lost. This is a representation limitation, not a finding that such symbols are unimportant.

There are 14 model configurations. A bounded threshold grid is evaluated on development out-of-fold predictions: all selected, or thresholds `0.05, 0.1, 0.2, ..., 0.9, 0.95` on predicted gain and, for classifiers, worthwhile probability. Priorities are `0` when excluded and `1 + 9*clip(gain,0,1)` otherwise. The strictly positive lower bound prevents accidentally excluding selected papers with zero predicted gain. Clipping and genuine score ties are evaluated with the same string-ID rule used for submission.

The selected model is **`title_ridge_n1_r10`**, with selection **`gain`** and threshold **0.30**. The frozen configuration is `configs/selected.json`. The predeclared complexity rule prefers title-only, then metadata-only, combined, and author models if they fall within 0.005 of the best mean development score; within that feature tier it uses score and fold variability. This rule favors modest complexity but cannot remove selection optimism.

### Post-fit interpretation of the delivered model

| feature | coefficient | target |
| --- | --- | --- |
| title__quantum | -0.1920 | predicted_gain |
| title__conference | -0.1827 | predicted_gain |
| title__international | -0.1640 | predicted_gain |
| title__proceedings | -0.1572 | predicted_gain |
| title__smt | -0.1433 | predicted_gain |
| title__games | -0.1367 | predicted_gain |
| title__ltl | -0.1143 | predicted_gain |
| title__automata | -0.1115 | predicted_gain |
| title__logic | 0.2731 | predicted_gain |
| title__programming | 0.2913 | predicted_gain |
| title__knowledge | 0.2920 | predicted_gain |
| title__neural | 0.3779 | predicted_gain |
| title__set | 0.3879 | predicted_gain |
| title__probabilistic | 0.4041 | predicted_gain |
| title__answer | 0.4319 | predicted_gain |
| title__asp | 0.4884 | predicted_gain |

These are the most negative and positive coefficients after the final fit on all labeled papers, extracted only for interpretation after model selection. For the delivered Ridge model, positive terms include `asp`, `answer`, `probabilistic`, and `neural`; negative terms include `quantum`, `conference`, and `proceedings`. This supports an interpretation of topic-specific preferences and low preference for some proceedings records in this corpus. Coefficients depend on correlated terms and TF-IDF scaling, do not establish causal usefulness, and are not feature-level confidence intervals. No post-fit term inspection was used to retune the holdout model.

## Validation design and results

Seed 42 and stratified group splitting produced 2014 development papers and 480 final holdout papers, with 2451 duplicate groups. Five development folds share no duplicate groups. All imputers, encoders, TF-IDF vocabularies, and model fits receive only each fold's training portion. Saved ID assignments make this design reproducible.

The split method follows the group isolation and approximate class-balancing behavior of [StratifiedGroupKFold](https://scikit-learn.org/1.6/modules/cross_validation.html#stratifiedgroupkfold); group constraints mean exact split sizes and rating proportions can differ.

Model and threshold selection use development predictions only. Mean fold score is the selection objective. All development results below are **tuned estimates** because the same folds are used to compare configurations and policies. Fold standard deviation describes variability, not an independent confidence interval. The holdout was evaluated after freezing the procedure and was not used to revise the selected configuration.

### Development comparison: best policy for each model

| name | selection | threshold | score_mean | score_std | relevance_mean | coverage_mean | selected_fraction_mean |
| --- | --- | --- | --- | --- | --- | --- | --- |
| title_ridge_n1_r10 | gain | 0.3000 | 0.6273 | 0.0218 | 0.4996 | 0.8447 | 0.7100 |
| title_logistic_n1_r4 | gain | 0.2000 | 0.6249 | 0.0170 | 0.4824 | 0.8894 | 0.7693 |
| title_ridge_n2_r10 | gain | 0.3000 | 0.6247 | 0.0164 | 0.4880 | 0.8706 | 0.7509 |
| title_logistic_n1_r1 | gain | 0.3000 | 0.6237 | 0.0148 | 0.5211 | 0.7783 | 0.6372 |
| title_logistic_n2_r1 | gain | 0.3000 | 0.6226 | 0.0165 | 0.5109 | 0.7996 | 0.6632 |
| title_logistic_n2_r4 | gain | 0.2000 | 0.6223 | 0.0172 | 0.4756 | 0.9022 | 0.7894 |
| title_ridge_n2_r1 | gain | 0.2000 | 0.6214 | 0.0165 | 0.4769 | 0.8933 | 0.7810 |
| title_ridge_n1_r1 | gain | 0.2000 | 0.6207 | 0.0189 | 0.4808 | 0.8768 | 0.7644 |
| combined_logistic | worthwhile | 0.5000 | 0.6182 | 0.0179 | 0.4776 | 0.8791 | 0.7677 |
| combined_ridge | gain | 0.3000 | 0.6088 | 0.0234 | 0.5180 | 0.7393 | 0.6140 |
| authors_logistic | worthwhile | 0.5000 | 0.6076 | 0.0215 | 0.4715 | 0.8566 | 0.7562 |
| authors_ridge | gain | 0.3000 | 0.6037 | 0.0167 | 0.5098 | 0.7415 | 0.6242 |
| metadata_ridge | gain | 0.2000 | 0.5619 | 0.0222 | 0.3946 | 0.9766 | 0.9566 |
| metadata_logistic | gain | 0.2000 | 0.5606 | 0.0220 | 0.3929 | 0.9797 | 0.9577 |
| constant | all | 0.0000 | 0.5338 | 0.0244 | 0.3644 | 1.0000 | 1.0000 |
| random | all | 0.0000 | 0.5277 | 0.0291 | 0.3588 | 1.0000 | 1.0000 |

![Development comparison](figures/model_comparison.png)

The table directly compares title-only, metadata-only, combined, and author variants under the same partitions, providing feature ablations. Since each model's policy is tuned, these are comparisons of complete systems rather than isolated feature effects under a single threshold. The CSV retains every threshold/configuration result, including all-selected policies, for stricter comparisons.

In these experiments, title-only Ridge achieved the highest mean development score. The best combined and author systems were lower despite venue/rating associations. That is evidence against adding those features to the delivered model under this search, not a claim that metadata is universally unhelpful. Stronger title-Ridge regularization (alpha 10) also outperformed alpha 1 for both tested n-gram ranges, supporting shrinkage for the small labeled corpus.

![Threshold sensitivity](figures/thresholds.png)

### Final holdout comparison

| name | relevance | coverage | score | selected | n | selected_fraction |
| --- | --- | --- | --- | --- | --- | --- |
| constant | 0.3586 | 1.0000 | 0.5279 | 480 | 480 | 1.0000 |
| random | 0.3552 | 1.0000 | 0.5242 | 480 | 480 | 1.0000 |
| title_ridge_reference | 0.4227 | 1.0000 | 0.5942 | 480 | 480 | 1.0000 |
| selected | 0.5055 | 0.8196 | 0.6254 | 333 | 480 | 0.6937 |

The selected method's holdout score is **0.625358**, relevance **0.505538**, and coverage **0.819620**. Its score difference from the constant all-selected baseline is **+0.097436**. This measured difference supports only the behavior on this saved local partition; it is not a Private leaderboard estimate with a guaranteed error bound. The fixed title-Ridge reference was predefined and evaluated for context, not chosen using this holdout.

### Sensitivity to 298-paper evaluation sets

Three seeds (42, 123, 2026) each draw 100 size-298 subsets without replacement from selected-model development OOF predictions. Policy stays fixed. Mean score is 0.630064, standard deviation 0.019655, and empirical 5th–95th percentiles 0.598653–0.663651. Subsets overlap and share fitted models; this is a composition diagnostic, not 300 independent experiments or a confidence interval for Private performance. These predictions were used during tuning and retain development optimism.

![298-paper sensitivity](figures/sensitivity.png)

## Error analysis, sampling bias, and fairness

![Holdout prediction and selection errors](figures/holdout_errors.png)

### Highest-priority rating-1 recommendations

| id | title | venue | Label | predicted_gain | priority |
| --- | --- | --- | --- | --- | --- |
| 206 | Explainable and Trustworthy Traffic Sign Detection for Safe Autonomous Driving: An Inductive Logic Programming Approach. | iclp | 1 | 0.5531 | 5.9780 |
| 407 | Probabilistic Action Language pBC+. | iclp | 1 | 0.5120 | 5.6083 |
| 108 | From Logic Programming to Programming in Logica: A First-Course in Declarative Data Science & Engineering. | iclp | 1 | 0.5035 | 5.5313 |
| 2678 | Space-efficient Query Evaluation over Probabilistic Event Streams. | lics | 1 | 0.4491 | 5.0422 |
| 639 | MTLearn: Extracting Temporal Rules Using Datalog Rule Learners. | kr | 1 | 0.4411 | 4.9698 |

These are false positives for the recommendation decision: their metadata led the model to infer usefulness despite a preference label of 1. Short titles and overlapping technical terms cannot establish a researcher's actual interest. They add position weight without gain, reducing relevance.

For example, the rating-1 paper about traffic sign detection includes `Logic Programming`, and `Probabilistic Action Language pBC+` contains a positively weighted topic term. These examples show why keyword preference can overgeneralize from a topic to an unwanted application or paper.

### Excluded worthwhile papers

| id | title | venue | Label | predicted_gain | priority |
| --- | --- | --- | --- | --- | --- |
| 644 | On the Suitability of Inconsistency Measures. | kr | 5 | 0.1899 | 0.0000 |
| 519 | Non-deterministic Action Reversibility: Complexity Results. | kr | 5 | 0.2206 | 0.0000 |
| 704 | Practical Abstraction for Model Checking of Multi-Agent Systems. | kr | 5 | 0.2871 | 0.0000 |
| 2079 | Peregrine: A Tool for the Analysis of Population Protocols. | cav | 4 | 0.2185 | 0.0000 |
| 2605 | Higher Lenses. | lics | 4 | 0.2306 | 0.0000 |

Excluded worthwhile papers reduce recall. If none are excluded, this reflects a broad-selection policy, not perfect discrimination against rating-1 papers.

The excluded rating-5 examples include `Non-deterministic Action Reversibility: Complexity Results.`, `Practical Abstraction for Model Checking of Multi-Agent Systems.`, and `On the Suitability of Inconsistency Measures.` Their varied wording illustrates the cost of relying on a sparse title vocabulary rather than a richer description of research interest.

### Lowest predicted gains among rating-4/5 papers

| id | title | venue | Label | predicted_gain | priority |
| --- | --- | --- | --- | --- | --- |
| 644 | On the Suitability of Inconsistency Measures. | kr | 5 | 0.1899 | 0.0000 |
| 2079 | Peregrine: A Tool for the Analysis of Population Protocols. | cav | 4 | 0.2185 | 0.0000 |
| 519 | Non-deterministic Action Reversibility: Complexity Results. | kr | 5 | 0.2206 | 0.0000 |
| 2605 | Higher Lenses. | lics | 4 | 0.2306 | 0.0000 |
| 2632 | Quantitative and Approximate Monitoring. | lics | 4 | 0.2323 | 0.0000 |

These examples illustrate ranking failures even when coverage is high. They motivate future semantic representations or a richer researcher profile, subject to competition rules and a new independent validation design.

### Venue subgroup diagnostics

| value | n | relevance | coverage | score | selected_fraction |
| --- | --- | --- | --- | --- | --- |
| cav | 130 | 0.4091 | 0.8194 | 0.5458 | 0.6308 |
| iclp | 79 | 0.6153 | 0.9524 | 0.7476 | 0.9494 |
| kr | 131 | 0.5767 | 0.8387 | 0.6834 | 0.7405 |
| lics | 118 | 0.3452 | 0.6324 | 0.4466 | 0.4915 |
| lpnmr | 22 | 0.7131 | 0.9500 | 0.8147 | 0.9545 |

Subgroup lists are re-ranked within each subgroup, so these metrics are diagnostic and do not sum to the overall metric. Other saved diagnostics cover year bands, title length, and missing authors. Small groups and differences in label composition limit comparisons. These are metadata/source groups, not protected demographic categories; the analysis does not establish demographic fairness. Author identities may encode unobserved biases, and venue/year correlations may reflect sampling rather than general reader needs.

Main threats include imperfect duplicate grouping, venue and author memorization, a single preference-label source, source/corpus artifacts, and shifts between labeled and hidden splits. No leaderboard tuning was performed and no leaderboard submissions were made by this workflow. The official hidden score is unavailable.

## Final submission and reproduction

The frozen procedure was refit on all 2,494 training papers and applied to all 596 test papers. The CSV contains 596 unique test IDs, 363 positive-priority recommendations, and 233 exclusions. Priorities range from 0.000000 to 8.621890. Validation checks columns, ID-set equality, duplicates, numeric values, finiteness, and nonnegative scores. An independently reloaded model produced a byte-identical prediction CSV in this environment.

Measured end-to-end runtime was approximately 26.9 seconds. Hardware/environment: Windows-11-10.0.22631-SP0; Intel64 Family 6 Model 142 Stepping 12, GenuineIntel; 8 logical CPUs; CPU execution with single-thread library limits. Physical RAM and peak memory were not measured. See the README for exact pinned dependency versions and clean-run commands. Runtime excludes dependency installation and can differ across machines.

Submission SHA-256: `5df3e29e8527d862e159ebe93483634b861beb3c2b1f2a1b50b05b1ac75a3de3`.

## Conclusions and next investigations

The implementation connects a metadata-based usefulness estimate to an explicit selection/ranking policy and evaluates that policy with the supplied detailed metric. The measured holdout result and baseline difference above are the evidence for its local utility. Reproduction, RTF recovery, ID validation, and fold isolation are as necessary as the predictive model for a valid submission.

Generalization remains uncertain because the researcher profile and hidden split composition are unknown, the corpus is small, and text is limited to titles. A stronger follow-up would investigate semantic title representations, probability calibration, group/temporal robustness, and threshold stability using new validation evidence rather than repeatedly adapting to this holdout. Confirming the official metric is required before interpreting these experiments as optimization of the final competition objective.

## Sources and artifacts

- Assignment specification: `../../REQUIREMENTS.md`; implementation plan: `../../PLAN.md`.
- Data source: the three supplied competition files; hashes and conversion steps in `artifacts/data_audit.json` and the run manifest.
- Implementations: `src/data.py`, `src/metrics.py`, `src/models.py`, `src/evaluation.py`; library implementations identified by pinned package versions in `requirements.txt`.
- Full evidence: experiment/fold CSVs, OOF/holdout predictions, duplicate pairs, subgroup metrics, sensitivity results, selected configuration, and figures.
