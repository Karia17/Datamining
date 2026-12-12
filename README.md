# CO3029 · Data Mining Assignment

The model ranks research papers by reading priority using their titles. A priority of `0` means skip the paper. Higher positive values mean higher reading priority. The model was finalized on November 13, 2026, with a Kaggle Public leaderboard score of **0.67610**, as reported in a screenshot. 
## Run on Windows

Run these commands from the repository root with Python 3.12. This branch includes the datasets and all four embedding cache files.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run_model.py verify
.\.venv\Scripts\python.exe run_model.py test
.\.venv\Scripts\python.exe run_model.py predict --out runs/local_predict
```

On Linux or macOS, create the virtual environment with `python3.12 -m venv .venv` and use `./.venv/bin/python` as the Python executable. By default, the generated CSV must match the saved submission byte for byte. For small numerical differences across platforms, `predict --allow-numerical-match` accepts an absolute difference of up to `1e-10` when the IDs, selection decisions, and reading order all match.

`predict` fits the model on the full training set and writes `submission.csv` and the verification results. The saved submission contains **596 paper IDs**, with **336** positive priorities and **260** zero priorities.

Use the following commands to replay validation or export tables from out-of-fold (OOF) predictions.

```powershell
.\.venv\Scripts\python.exe run_model.py replay --seed 20261111 --out runs/local_replay_primary
.\.venv\Scripts\python.exe run_model.py replay --seed 20261113 --out runs/local_replay_secondary
.\.venv\Scripts\python.exe run_model.py report-assets --out runs/local_report_assets
```

Use a fresh `runs/local_*` output directory for each run. `replay` refits the model using the folds and rules saved in `fold_manifest.json`, `choices.json`, and `final_choices.json`. It verifies the fold scores, OOF predictions, and submission against the saved SHA-256 hashes. The commands write predictions and report tables to their respective output directories.

To rerun selection of the hyperparameters, ensemble weight, and selection threshold, use [`evaluate_title_focus.py`](evaluate_title_focus.py) without `--replay`. The experiment script expects `specter2_cache.zip` in the repository root. The bundled file is in `cache/`. Resolve the cache path before rerunning the search.

## Team Guide

| Area | Where to start |
|---|---|
| Model (2 team members) | [model/pipeline.py](model/pipeline.py) implements the model. See [model/data.py](model/data.py) for data loading and [model/workflows.py](model/workflows.py) for the prediction and replay workflows. The final configuration is in [final_model.json](config/final_model.json). |
| Exploratory data analysis | Use the [training data](train.csv), [test data](test_clean.csv), and [report tables](runs/report_assets_0_67610) to examine missing values, label, year, and venue distributions, duplicate titles, and differences between the training and test sets. |
| Error analysis (OOF) | `report-assets` joins `train.csv` with the [OOF predictions for the primary seed](runs/specter2_title_focus_round19/oof.csv) by `id`. It uses the `inner_selected` column to export [false-positive and false-negative examples](runs/report_assets_0_67610/oof_error_examples.csv) for each fold. |
| Metrics, validation, and repository | See [model/evaluation.py](model/evaluation.py), the [verification code](scripts/validation), the [fold scores](runs/report_assets_0_67610/fold_scores.csv), and the [baseline comparison](runs/report_assets_0_67610/local_comparison.csv). Use `verify` and `replay` to check the results. |

Read `id` as a string when joining data. Both CSV files contain `id`, `title`, `venue`, `year`, `authors`, and `doi`. The training CSV also contains `Label`, with values from 1 to 5. When assembling the report, add each team member's name, student ID, and contributions.

[Final submission](submissions/submission_next_067_20261113.csv) · [Kaggle Public score evidence](runs/kaggle_public_0_67610/feedback.json) · [Development history](https://github.com/Karia17/Datamining_codex/tree/refactor/repo-by-task-20261117)
