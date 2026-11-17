"""Các bước chạy: fit toàn train hoặc replay các folds đã lưu."""
import os
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from model.data import load_data, read_json, save_submission, settings_for_rules
from model.evaluation import calculate_metrics
from model.pipeline import make_priorities, predict_components
from scripts.validation import project_support as support


def prepare_run(output):
    """Kiểm tra dữ liệu/bằng chứng trước khi tạo kết quả mới."""
    evidence = support.verify()
    support.require(evidence["environment"]["match"], "Cần đúng phiên bản requirements.txt.")
    output_folder = support.fresh_output(output)
    config = read_json(support.CONFIG)
    return output_folder, config


def record_source(output_folder):
    """Lưu dấu vết code mới, không sửa hash lịch sử."""
    paths = [Path("run_model.py"), Path("scripts/validation/project_support.py")]
    paths.extend(sorted(Path("model").glob("*.py")))
    hashes = {}
    for path in paths:
        hashes[path.as_posix()] = support.sha(path)
    support.write_json(output_folder / "readable_source.json", hashes)


def predict(output):
    output_folder, config = prepare_run(output)
    source_folder = Path(config["source_run"])
    manifest = read_json(source_folder / "run_manifest.json")
    rules = read_json(source_folder / "final_choices.json")
    final_rule = rules[config["selected_family"]]

    started = time.perf_counter()
    data = load_data()
    number_of_train_rows = len(data["train"])
    train_indices = np.arange(number_of_train_rows)
    test_indices = np.arange(number_of_train_rows, len(data["titles"]))
    settings = settings_for_rules({"final": final_rule}, manifest["grid"])

    # Chỉ fit cấu hình đã chọn; không cần fit 17 ứng viên không được dùng.
    with threadpool_limits(limits=1):
        predictions = predict_components(data, train_indices, test_indices, settings)
        priorities = make_priorities(predictions, final_rule)
        save_submission(data["test"].id, priorities, output_folder / "submission.csv")

    actual_hash = support.sha(output_folder / "submission.csv")
    result = {
        "operation": "refit_frozen_rule_on_all_train",
        "implementation": "readable_model",
        "source_run": config["source_run"],
        "rule": final_rule,
        "seconds_cache_load_and_fit_predict": time.perf_counter() - started,
        "submission_sha256": actual_hash,
        "matches_selected_submission": actual_hash == config["submission_sha256"],
        "rows": len(priorities),
        "positive": int(np.count_nonzero(priorities)),
        "environment": support.versions(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "logical_cpus": os.cpu_count(),
        "training_threads": 1,
        "timing_scope": "Đọc cache + fit + predict; không gồm tạo embedding, verify hoặc search.",
    }
    support.write_json(output_folder / "verification.json", result)
    record_source(output_folder)
    support.require(result["matches_selected_submission"], "CSV mới khác bản đã chốt; xem verification.json.")
    return result


def replay(output, seed):
    output_folder, config = prepare_run(output)
    if seed == 20261111:
        source_folder = Path(config["source_run"])
    else:
        source_folder = Path(config["secondary_run"])

    manifest = read_json(source_folder / "run_manifest.json")
    folds = read_json(source_folder / "fold_manifest.json")
    saved_choices = read_json(source_folder / "choices.json")
    final_rules = read_json(source_folder / "final_choices.json")
    data = load_data()
    train = data["train"]
    gain = (data["labels"][:len(train)] - 1) / 4
    ids = train.id.to_numpy()

    # Mỗi hàng OOF sẽ nhận dự đoán từ model không học hàng đó.
    oof = pd.DataFrame({"id": train.id, "Label": train.Label, "fold": -1})
    score_rows = []
    started = time.perf_counter()

    with threadpool_limits(limits=1):
        for fold in folds:
            fold_number = fold["fold"]
            print(f"Outer {fold_number + 1}/5, seed {seed}", flush=True)
            train_indices = np.array(fold["fit"])
            valid_indices = np.array(fold["valid"])
            rules = saved_choices[fold_number]["rules"]
            settings = settings_for_rules(rules, manifest["grid"])
            predictions = predict_components(data, train_indices, valid_indices, settings)

            for family, rule in rules.items():
                priorities = make_priorities(predictions, rule)
                relevance, recall, score = calculate_metrics(
                    gain[valid_indices], priorities, ids[valid_indices]
                )
                score_rows.append({
                    "family": family, "fold": fold_number,
                    "Q": relevance, "R": recall, "S": score,
                })
                oof.loc[valid_indices, family] = priorities
            oof.loc[valid_indices, "fold"] = fold_number

        # Sau đánh giá, fit toàn train để đối chiếu cả CSV của seed này.
        train_indices = np.arange(len(train))
        test_indices = np.arange(len(train), len(data["titles"]))
        settings = settings_for_rules(final_rules, manifest["grid"])
        predictions = predict_components(data, train_indices, test_indices, settings)
        for family, rule in final_rules.items():
            priorities = make_priorities(predictions, rule)
            save_submission(data["test"].id, priorities, output_folder / f"submission_{family}.csv")

    winner = max(final_rules, key=lambda family: final_rules[family]["inner_S"])
    chosen_csv = output_folder / f"submission_{winner}.csv"
    (output_folder / "submission_candidate.csv").write_bytes(chosen_csv.read_bytes())
    scores = pd.DataFrame(score_rows)
    scores.to_csv(output_folder / "fold_scores.csv", index=False)
    oof.to_csv(output_folder / "oof.csv", index=False)
    comparison = scores.groupby("family").agg(
        S_mean=("S", "mean"), S_sd=("S", "std"),
        Q_mean=("Q", "mean"), R_mean=("R", "mean"),
    )
    comparison["delta_vs_baseline"] = comparison.S_mean - comparison.loc["baseline", "S_mean"]
    comparison.to_csv(output_folder / "comparison.csv")

    # Lưu quy tắc được dùng, đồng thời phân biệt nguồn lịch sử với code mới.
    for filename in ["choices.json", "final_choices.json", "fold_manifest.json", "design.json"]:
        (output_folder / filename).write_bytes((source_folder / filename).read_bytes())
    new_manifest = dict(manifest)
    new_manifest.update(implementation="readable_model", replay_source=source_folder.as_posix())
    support.write_json(output_folder / "run_manifest.json", new_manifest)
    deltas = scores.pivot(index="fold", columns="family", values="S")
    deltas.subtract(deltas.baseline, axis=0).to_csv(output_folder / "fold_deltas.csv")

    checks = {}
    for filename in ["fold_scores.csv", "oof.csv", "submission_candidate.csv"]:
        checks[filename] = support.sha(output_folder / filename) == support.sha(source_folder / filename)
    result = {
        "source_run": source_folder.as_posix(), "seed": seed, "checks": checks,
        "seconds": time.perf_counter() - started, "environment": support.versions(),
        "implementation": "readable_model",
    }
    support.write_json(output_folder / "replay_verification.json", result)
    record_source(output_folder)
    support.require(all(checks.values()), "Replay khác bản gốc; xem replay_verification.json.")
    return result
