"""Kiểm chứng và ghi bằng chứng cho predict/replay; không huấn luyện model."""
import os
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd

from model.data import read_json
from scripts.validation import common
from scripts.validation.verify import verify


def prepare_run(output):
    """Kiểm tra dữ liệu/bằng chứng trước khi tạo kết quả mới."""
    evidence = verify()
    common.require(evidence["environment"]["match"], "Cần đúng phiên bản requirements.txt.")
    output_folder = common.fresh_output(output)
    config = read_json(common.CONFIG)
    return output_folder, config


def record_source(output_folder):
    """Lưu dấu vết code mới, không sửa hash lịch sử."""
    paths = [Path("run_model.py")]
    paths.extend(sorted(Path("scripts/validation").glob("*.py")))
    paths.extend(sorted(Path("model").glob("*.py")))
    hashes = {path.as_posix(): common.sha(path) for path in paths}
    common.write_json(output_folder / "readable_source.json", hashes)


def compare_submissions(actual_path, expected_path):
    """Cho phép sai số xuất số tối đa 1e-10, vẫn giữ chọn/bỏ và thứ tự đọc."""
    actual = pd.read_csv(actual_path, dtype={"id": str}, float_precision="round_trip")
    expected = pd.read_csv(expected_path, dtype={"id": str}, float_precision="round_trip")
    expected_valid = (
        list(expected.columns) == ["id", "priority"] and expected.id.is_unique
    )
    structure_matches = expected_valid and common.submission_structure_valid(
        actual, expected.id.tolist()
    )
    result = {
        "absolute_tolerance": 1e-10,
        "relative_tolerance": 0.0,
        "structure_matches": bool(structure_matches),
        "accepted": False,
    }
    if not structure_matches:
        return result
    actual_priorities = actual.priority.to_numpy(float)
    expected_priorities = expected.priority.to_numpy(float)
    valid = (
        common.submission_priorities_valid(actual_priorities)
        and common.submission_priorities_valid(expected_priorities)
    )
    result["finite_nonnegative"] = bool(valid)
    if not valid:
        return result
    selected = np.array_equal(actual_priorities > 0, expected_priorities > 0)

    # Metric sắp priority giảm dần, hòa điểm thì ID chuỗi tăng dần.
    def ranking(frame):
        return frame.loc[frame.priority > 0].sort_values(
            ["priority", "id"], ascending=[False, True]
        ).id.tolist()

    ranked = ranking(actual) == ranking(expected)
    close = np.allclose(
        actual_priorities,
        expected_priorities,
        rtol=0,
        atol=result["absolute_tolerance"],
    )
    max_diff = float(np.max(np.abs(actual_priorities - expected_priorities), initial=0))
    result.update(
        different_values=int(np.count_nonzero(actual_priorities != expected_priorities)),
        max_absolute_difference=max_diff,
        selection_matches=bool(selected),
        ranking_matches=bool(ranked),
        accepted=bool(close and selected and ranked),
    )
    return result


def verify_prediction(
    output_folder, config, final_rule, priorities, started, allow_numerical_match
):
    """Ghi hash, so CSV và báo lỗi nếu kết quả không đạt kiểm chứng."""
    actual_hash = common.sha(output_folder / "submission.csv")
    numerical = compare_submissions(output_folder / "submission.csv", config["submission"])
    byte_match = actual_hash == config["submission_sha256"]
    accepted = byte_match or (allow_numerical_match and numerical["accepted"])
    result = {
        "operation": "refit_frozen_rule_on_all_train",
        "implementation": "readable_model",
        "source_run": config["source_run"],
        "rule": final_rule,
        "seconds_cache_load_and_fit_predict": time.perf_counter() - started,
        "submission_sha256": actual_hash,
        "matches_selected_submission": byte_match,
        "allow_numerical_match": allow_numerical_match,
        "numerical_comparison": numerical,
        "verification_passed": bool(accepted),
        "verification_mode": "exact_bytes" if byte_match else (
            "numerical_equivalence" if accepted else "failed"
        ),
        "rows": len(priorities),
        "positive": int(np.count_nonzero(priorities)),
        "environment": common.versions(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "logical_cpus": os.cpu_count(),
        "training_threads": 1,
        "timing_scope": "Đọc cache + fit + predict; không gồm tạo embedding, verify hoặc search.",
    }
    common.write_json(output_folder / "verification.json", result)
    record_source(output_folder)
    common.require(accepted, "CSV mới khác bản đã chốt; xem verification.json.")
    return result


def verify_replay(output_folder, source_folder, manifest, scores, seed, started):
    """Lưu rule nguồn và đối chiếu scores/OOF/submission với lần chạy gốc."""
    # Lưu quy tắc được dùng, đồng thời phân biệt nguồn lịch sử với code mới.
    for filename in ["choices.json", "final_choices.json", "fold_manifest.json", "design.json"]:
        (output_folder / filename).write_bytes((source_folder / filename).read_bytes())
    new_manifest = dict(manifest)
    new_manifest.update(implementation="readable_model", replay_source=source_folder.as_posix())
    common.write_json(output_folder / "run_manifest.json", new_manifest)
    deltas = scores.pivot(index="fold", columns="family", values="S")
    deltas.subtract(deltas.baseline, axis=0).to_csv(output_folder / "fold_deltas.csv")

    checks = {}
    for filename in ["fold_scores.csv", "oof.csv", "submission_candidate.csv"]:
        actual_sha = common.sha(output_folder / filename)
        expected_sha = common.sha(source_folder / filename)
        checks[filename] = actual_sha == expected_sha
    result = {
        "source_run": source_folder.as_posix(),
        "seed": seed,
        "checks": checks,
        "seconds": time.perf_counter() - started,
        "environment": common.versions(),
        "implementation": "readable_model",
    }
    common.write_json(output_folder / "replay_verification.json", result)
    record_source(output_folder)
    common.require(all(checks.values()), "Replay khác bản gốc; xem replay_verification.json.")
    return result
