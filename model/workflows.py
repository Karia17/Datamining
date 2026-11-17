"""Hai luồng chạy: predict toàn train và replay các fold đã lưu."""
import time
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from model.data import load_data, read_json, save_submission, settings_for_rules
from model.evaluation import calculate_metrics
from model.pipeline import make_priorities, predict_components
from scripts.validation import workflow_checks as validation


def predict(output, allow_numerical_match=False):
    """Fit toàn train theo rule cuối và tạo submission cho test."""
    output_folder, config = validation.prepare_run(output)
    # 1. Đọc cấu hình đã chốt, không tìm tham số mới.
    source_folder = Path(config["source_run"])
    manifest = read_json(source_folder / "run_manifest.json")
    rules = read_json(source_folder / "final_choices.json")
    final_rule = rules[config["selected_family"]]

    # 2. Nạp dữ liệu: train đứng trước, test đứng sau.
    started = time.perf_counter()
    data = load_data()
    number_of_train_rows = len(data["train"])
    train_indices = np.arange(number_of_train_rows)
    test_indices = np.arange(number_of_train_rows, len(data["titles"]))
    settings = settings_for_rules({"final": final_rule}, manifest["grid"])

    # 3. Fit các nhánh theo cấu hình đã chọn; chỉ học nhãn train.
    with threadpool_limits(limits=1):
        predictions = predict_components(data, train_indices, test_indices, settings)
        # 4. Trộn điểm, áp ngưỡng và chuyển thành priority.
        priorities = make_priorities(predictions, final_rule)
        # 5. Ghi kết quả theo đúng thứ tự ID test.
        save_submission(data["test"].id, priorities, output_folder / "submission.csv")

    # 6. Kiểm chứng được đặt riêng để luồng model dễ theo dõi.
    return validation.verify_prediction(
        output_folder, config, final_rule, priorities, started, allow_numerical_match
    )


def replay(output, seed):
    """Chạy lại các fold/rule đã lưu, sau đó fit toàn train; không search."""
    # 1. Chọn lần chạy nguồn theo seed.
    output_folder, config = validation.prepare_run(output)
    if seed == 20261111:
        source_folder = Path(config["source_run"])
    else:
        source_folder = Path(config["secondary_run"])

    # 2. Đọc fold, rule và dữ liệu để tái lập đúng lần chạy nguồn.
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

    # 3. Mỗi outer fold: học trên fit, dự đoán và chấm trên valid.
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

        # 4. Sau đánh giá, fit toàn train để đối chiếu cả CSV của seed này.
        train_indices = np.arange(len(train))
        test_indices = np.arange(len(train), len(data["titles"]))
        settings = settings_for_rules(final_rules, manifest["grid"])
        predictions = predict_components(data, train_indices, test_indices, settings)
        for family, rule in final_rules.items():
            priorities = make_priorities(predictions, rule)
            save_submission(data["test"].id, priorities, output_folder / f"submission_{family}.csv")

    # 5. Lưu submission được chọn, OOF và các bảng điểm.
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

    # 6. Lưu bằng chứng và kiểm tra kết quả có khớp lần chạy gốc không.
    return validation.verify_replay(
        output_folder, source_folder, manifest, scores, seed, started
    )
