# CO3029 Data Mining · Paper Reading Priority

[Assignment report](report/final-1.4.pdf) · [Final configuration](config/final_model.json) · [Selected submission](submissions/submission_next_067_20261113.csv) · [Validation results](runs/report_assets_0_67610/local_comparison.csv)

## 1. Project overview

Which papers would one researcher want to read, and in what order? We use the researcher's past ratings to assign a reading priority to each of 596 unseen papers. A priority of zero excludes a paper. Higher positive values put it earlier in the reading list.

**To reproduce the selected CSV**, [obtain the four cache files](#required-cache-files), [set up Python and verify the inputs](#5-environment-setup), then [generate the submission](#6-reproducing-the-final-submission). Git excludes the cache. Once the packages and files are in place, prediction runs offline on a CPU.

## 2. Repository structure

| Location | Purpose |
|---|---|
| [run_model.py](run_model.py) | Entry point for verification, tests, prediction, validation replay and table export |
| [tests/](tests/) | Checks for model equivalence, separation of training and validation labels, cache alignment and submission comparisons |
| [model/](model/) | [Input loading](model/data.py), [regression and ranking](model/pipeline.py), [scoring](model/evaluation.py) and [workflows](model/workflows.py) |
| [config/final_model.json](config/final_model.json) | Selected rule, source runs and expected file fingerprints |
| [scripts/](scripts/) | [Encoder preparation](scripts/preparation/), [historical rule selection](scripts/history/) and [validation checks](scripts/validation/) |
| [results/](results/) and [runs/](runs/) | Original split definitions, saved predictions, evaluation tables and verification records |
| [submissions/](submissions/) and [report/](report/) | Selected local CSV and assignment report |

The five original Python modules at the repository root (`optimize_ensemble.py` and four `evaluate_*.py` files) serve as references for verification. Keep their names and contents unchanged. Use `run_model.py` for the commands below.

## 3. Dataset and external resources

The CO3029 assignment supplies bibliographic records. [train.csv](train.csv) contains 2,494 papers with personal preference ratings from 1 to 5. [test_clean.csv](test_clean.csv) contains 596 records without ratings. Use the supplied plain-text CSV files in their original order. Keep IDs as strings.

The final model uses **titles only**. It decodes HTML entities and normalizes whitespace. Frozen encoders convert each visible title independently into a numeric vector, also called an embedding. Test IDs align vectors and output rows. Only training rows determine the vocabulary, regression parameters, kernel widths and score normalization.

### Required cache files

**[Download CO3029_cache.zip from Google Drive](https://drive.google.com/file/d/13x05Vw1BM19e1dvTziKJi-MC63vvcRau/view?usp=sharing)** (49.9 MiB download, 62.3 MiB unpacked). If all four files are already in `cache/`, skip to [section 5](#5-environment-setup).

1. Save the archive to your Downloads folder. Google Drive may ask you to confirm the download because it cannot scan the archive.
2. In PowerShell, check the SHA-256 fingerprint of the downloaded file. Adjust the path if you saved it elsewhere.

   ```powershell
   Get-FileHash -Algorithm SHA256 -LiteralPath "$HOME\Downloads\CO3029_cache.zip"
   ```

   The expected hash is `B7CF4E6A4BE13396AE2DCB870C4D640339F1A2188865C256E21686D53D773269`. If it differs, stop and request a matching copy from the team.

3. Create a folder named `cache` next to `run_model.py`. Extract the four files from `CO3029_cache.zip` directly into that folder. Keep both SPECTER2 ZIP files compressed.
4. Follow [section 5](#5-environment-setup) to install the dependencies and run `verify`. It checks each file against the fingerprint recorded for the selected submission.

| File | Representation | Dimensions per title |
|---|---|---:|
| `minilm_74ac9e973bcd0e15.npy` | MiniLM | 384 |
| `mpnet_74ac9e973bcd0e15.npy` | MPNet | 768 |
| `specter2_cache.zip` | SPECTER2 proximity | 768 |
| `specter2_regression_cache.zip` | SPECTER2 regression | 768 |

The MiniLM and MPNet arrays follow train order, then test order. The SPECTER2 loader matches records by split and ID and reads only the `title_only` arrays. Historical title-plus-abstract arrays in the archives are unused. The [run manifest](runs/specter2_title_focus_round19/run_manifest.json) and [experiment design](runs/specter2_title_focus_round19/design.json) record the expected file hashes.

## 4. Methodology

The regression models learn a continuous preference score. We map each training rating to `gain = (Label - 1) / 4` and standardize each model's predictions using the mean and standard deviation of its training predictions.

| Title representation | Regression model | Contribution |
|---|---|---|
| Word and character term frequency–inverse document frequency (TF-IDF) | Ridge, `alpha=12` | 40% of baseline |
| MiniLM | Support vector regression (SVR), `C=1`, `epsilon=0.05` | 50% of baseline |
| MPNet | SVR, `C=1`, `epsilon=0.05` | 10% of baseline |
| Two SPECTER2 adapters | One SVR on the mean of two radial basis function kernels, `C=3`, `epsilon=0.01` | 50% of final score |

The SPECTER2 target gives additional weight to papers rated 2–5. It equals `(gain + 0.5 × I[Label > 1]) / 1.5`, where the indicator is 1 when the condition holds and 0 otherwise.

The [selected rule](runs/specter2_title_focus_round19/final_choices.json) averages the baseline and SPECTER2 scores. A combined score below −0.3 gives priority zero. Otherwise, priority is `10 / (1 + exp(-score))`, which preserves the ordering of selected papers.

## 5. Environment setup

Run Windows PowerShell from the directory containing this README and `run_model.py`. Use Python 3.12. The recorded reference environment used Python 3.12.10. The [requirements file](requirements.txt) pins the packages needed for reproduction with existing caches.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe run_model.py verify
.\.venv\Scripts\python.exe run_model.py test
```

`verify` prints its results to the terminal without fitting the model. Check the following before prediction.

| Command | Expected result |
|---|---|
| `verify` | `checks_passed = 18`, `environment.match = true`, 596 rows and all three `saved_replay_matches` values set to `true` |
| `test` | `OK` and `tests_passed = 17` |

For `Missing required artifact`, check the path printed in the error. A common cause is an extra folder such as `cache/cache/`. For `SHA-256 mismatch`, restore the original version of the named file and run `verify` again. Keep [.gitattributes](.gitattributes) with the repository to preserve line endings in files checked byte for byte.

## 6. Reproducing the final submission

Fit the saved rule on all 2,494 training records and predict the test priorities. Each `--out` path must be a **new directory under `runs/`**. Change the directory name for subsequent runs.

```powershell
.\.venv\Scripts\python.exe run_model.py predict --out runs/local_predict
```

Inspect `runs/local_predict/submission.csv` and `runs/local_predict/verification.json`. The expected CSV has columns `id,priority`, one row per test ID in the original order, 336 positive priorities and 260 zeros. All values must be finite and nonnegative.

For an exact reproduction, look for `verification_mode = exact_bytes` and `matches_selected_submission = true` in `verification.json`. This confirms that the generated CSV matches the local reference. The official Kaggle score requires the hidden test labels.

The default check requires an exact byte match with the [selected local CSV](submissions/submission_next_067_20261113.csv). Its SHA-256 fingerprint is

```text
80ad8ac82e59291762793ec4c9fba771ea4272a0237c4b83b8cf65496867f63d
```

If another platform produces small floating-point differences, use this separate diagnostic run.

```powershell
.\.venv\Scripts\python.exe run_model.py predict --allow-numerical-match --out runs/local_predict_numerical_match
```

This permits at most `1e-10` absolute error per priority. IDs, row order, selection and ranking must still match. Check `verification_mode` for `exact_bytes` or `numerical_equivalence`. Only the former establishes a byte match.

## 7. Local validation

Development used five outer folds for evaluation and three inner folds per outer training set for rule selection. Records with identical normalized titles stayed together. The primary seed was `20261111`. The second seed, `20261113`, tested sensitivity to a different partition of the same papers.

Replay fits the saved rules on the original splits without repeating the parameter search. It compares `fold_scores.csv`, `oof.csv` and `submission_candidate.csv` byte for byte with each source run. All three checks in each `replay_verification.json` should be `true`. The secondary seed can select a different full-training rule. Use the primary rule for submission.

```powershell
.\.venv\Scripts\python.exe run_model.py replay --seed 20261111 --out runs/local_replay_primary
.\.venv\Scripts\python.exe run_model.py replay --seed 20261113 --out runs/local_replay_secondary
.\.venv\Scripts\python.exe run_model.py report-assets --out runs/local_report_assets
```

The last command exports eight CSV tables from the saved predictions and input data. It can run independently of both replay commands. See the [original tables](runs/report_assets_0_67610/) and [table provenance](runs/report_assets_0_67610/provenance.json).

### Scoring

Within each fold, [the evaluator](model/evaluation.py) ranks positive priorities in descending order and breaks ties by ascending string ID.

- **Q (relevance)** is the weighted mean gain of selected papers. Rank `r` starts at 1 and has weight `1 / log2(r + 1)`.
- **R (coverage)** is the fraction of all papers rated 2–5 in the fold that were selected.
- **S** is the harmonic mean `2QR / (Q + R)`. An empty selection or zero coverage gives S = 0.

## 8. Results and error analysis

These [saved development results](runs/report_assets_0_67610/local_comparison.csv) average the five fold scores. SD is the sample standard deviation of S across folds. Each baseline comparison uses the same splits and Windows environment.

| Seed | Method | Mean Q | Mean R | Mean S | SD of S |
|---|---|---:|---:|---:|---:|
| 20261111 | Baseline | 0.557718 | 0.770565 | 0.646970 | 0.010546 |
| 20261111 | Selected procedure | 0.567833 | 0.771863 | **0.653772** | 0.003926 |
| 20261113 | Baseline | 0.557471 | 0.770548 | 0.646799 | 0.009782 |
| 20261113 | Selected procedure | 0.558043 | 0.785626 | **0.652226** | 0.002619 |

Mean S improved on both partitions. On [primary fold 2](runs/report_assets_0_67610/fold_scores.csv), Q increased but R fell from 0.774 to 0.724, reducing S by 0.00684.

Each [out-of-fold prediction](runs/specter2_title_focus_round19/oof.csv) comes from a model trained without that record. On the primary partition the procedure [selected 253 papers rated 1 and missed 363 rated 2–5](runs/report_assets_0_67610/selection_by_label.csv). For example, it selected paper 344 despite a rating of 1 and excluded paper 1073 despite a rating of 5. See [representative errors](runs/report_assets_0_67610/oof_error_examples.csv) and [venue diagnostics](runs/report_assets_0_67610/oof_venue_metrics.csv).

The team reported **Kaggle Public 0.67610** from a submission screenshot. The [feedback record](runs/kaggle_public_0_67610/feedback.json) associates that score with the local CSV. The remote file bytes were not independently verified. Local reproduction checks priorities. Computing the official score requires hidden labels.

## 9. Hardware and runtime

The original Windows 11 run used an Intel CPU with 18 logical processors and one numerical computation thread. With caches available, [full training and prediction](runs/project_handoff_20261113/refit/verification.json) took **11.52 s** and [primary replay](runs/project_handoff_20261113/replay_primary/replay_verification.json) took **47.65 s**. These historical timings exclude installation, encoder inference and initial verification. No GPU is required for the commands above.

## 10. Limitations

- The team inspected development folds repeatedly while selecting the design. Both seeds reuse the same papers, so neither provides an independent holdout estimate.
- Ratings represent one reader. The [venue mix](runs/report_assets_0_67610/venue_distribution.csv) differs across splits, with 456 ICLP papers in training and none in test. Grouping identical normalized titles can miss related papers with different titles.
- Different hardware or library versions may change floating-point results. Regenerating embeddings may also change file fingerprints. Exact reproduction uses the supplied cache files.

## 11. References and encoder versions

The links below identify the pretrained models used to prepare the cached vectors.

| Encoder | Pinned source | Preparation record |
|---|---|---|
| MiniLM | [sentence-transformers/all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41) | [MiniLM loader](optimize_ensemble.py) |
| MPNet | [sentence-transformers/all-mpnet-base-v2](https://huggingface.co/sentence-transformers/all-mpnet-base-v2/tree/e8c3b32edf5434bc2275fc9bab85f82640a19130) | [MPNet loader](scripts/preparation/mpnet_encoder.py) |
| SPECTER2 | [Base](https://huggingface.co/allenai/specter2_base/tree/3447645e1def9117997203454fa4495937bfbd83), [proximity](https://huggingface.co/allenai/specter2/tree/2081559630a80fc5851d8f798a05ba81e9468089) and [regression](https://huggingface.co/allenai/specter2_regression/tree/a9d105def7a081c8f7c5a88ab4145646901c6003) | [Proximity versions](runs/specter2_preparation/model_lock.json) and [regression versions](runs/specter2_regression_preparation/model_lock.json) |

The [baseline preparation script](scripts/preparation/prepare_embeddings.py) and [SPECTER2 encoder](scripts/preparation/encode_specter2.py) document how the vectors were produced. The encoder uses a separate preparation environment. The reproduction instructions above start from the saved vectors.
