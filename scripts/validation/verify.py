"""Kiểm tra toàn vẹn dữ liệu, cache, mã khóa, OOF và submission đã chốt."""
from pathlib import Path, PureWindowsPath

import numpy as np
import pandas as pd

from model.data import SPECTER_PROXIMITY_ZIP, SPECTER_REGRESSION_ZIP, read_inputs, read_json
from model.evaluation import labels_to_gain
from scripts.validation import common


def validate_csv(path, test):
    """Đọc và kiểm tra một file submission CSV khớp tập test."""
    data = pd.read_csv(path, dtype={"id": str})
    common.check_submission_frame(data, test.id)
    return data


def collect_expected_hashes(config, manifest, design):
    """Gom danh sách đường dẫn và mã SHA-256 kỳ vọng của các bằng chứng đã chốt."""
    expected_files = dict(manifest["input_sha256"])
    expected_files.update(
        {
            str(Path("cache") / name): digest
            for name, digest in manifest["baseline_embedding_sha256"].items()
        }
    )
    expected_files.update(
        {
            SPECTER_PROXIMITY_ZIP: design["proximity_cache_sha256"],
            SPECTER_REGRESSION_ZIP: design["regression_cache_sha256"],
            config["submission"]: config["submission_sha256"],
            "results/fold_manifest.json": manifest["fold_manifest_sha256"],
        }
    )
    # design.json lịch sử lưu một đường dẫn Windows tuyệt đối; chỉ lấy tên file để chạy mọi máy.
    expected_files.update(
        {PureWindowsPath(name).name: digest for name, digest in design["source_sha256"].items()}
    )
    expected_files.update(config["evidence_sha256"])
    return expected_files


def audit_run(run_path, train, test):
    """Đối chiếu manifest, OOF, điểm Q/R/S từng fold và các CSV của một run đã lưu."""
    import optimize_ensemble as original

    run_folder = Path(run_path)
    manifest = read_json(run_folder / "run_manifest.json")
    common.require(manifest["status"] == "complete", f"Incomplete run: {run_folder}")
    expected_inputs = read_json("results/run_manifest.json")["input_sha256"]
    common.require(manifest["input_sha256"] == expected_inputs, "Input SHA-256 manifest differs.")
    common.require(
        all(common.sha(name) == digest for name, digest in expected_inputs.items()),
        "Input file SHA-256 mismatch.",
    )

    scores = pd.read_csv(run_folder / "fold_scores.csv")
    oof = pd.read_csv(run_folder / "oof.csv", dtype={"id": str})
    common.require(
        oof.id.tolist() == train.id.tolist() and oof.id.is_unique,
        "OOF IDs do not match train IDs.",
    )
    common.require(
        np.array_equal(oof.Label.to_numpy(int), train.Label.to_numpy(int)),
        "OOF labels do not match train labels.",
    )
    folds = read_json(run_folder / "fold_manifest.json")
    common.require(
        sorted(oof.fold.unique().tolist()) == [0, 1, 2, 3, 4],
        "OOF folds do not cover folds 0..4.",
    )
    for fold in folds:
        actual_valid = np.flatnonzero(oof.fold.to_numpy() == fold["fold"]).tolist()
        common.require(
            actual_valid == sorted(fold["valid"]),
            f"OOF fold {fold['fold']} indices mismatch.",
        )

    # Dùng metric của code gốc để kiểm tra chéo độc lập với model/evaluation.py.
    errors = []
    for row in scores.itertuples():
        part = oof[oof.fold == row.fold]
        actual = original.metric(
            labels_to_gain(part.Label),
            part[row.family].to_numpy(),
            part.id.to_numpy(),
        )
        errors.append(float(np.max(np.abs(actual - [row.Q, row.R, row.S]))))
    common.require(max(errors) < 1e-12, "Saved fold_scores differ from OOF metrics.")

    summary = scores.groupby("family")[["Q", "R", "S"]].mean()
    score = float(summary.loc["inner_selected", "S"])
    common.require(
        abs(score - manifest["procedure_S"]) < 1e-12,
        "Summary S differs from manifest procedure_S.",
    )
    for submission_path in run_folder.glob("submission_*.csv"):
        validate_csv(submission_path, test)

    metrics_summary = {
        "S": score,
        "Q": float(summary.loc["inner_selected", "Q"]),
        "R": float(summary.loc["inner_selected", "R"]),
        "max_metric_error": max(errors),
    }
    return manifest, metrics_summary, folds


def check_no_title_leakage(folds, title_groups):
    """Đảm bảo các bài trùng tiêu đề chuẩn hóa không bị tách giữa fit và valid."""
    for fold in folds:
        for split in [fold] + fold["inner"]:
            overlap = set(title_groups[split["fit"]]) & set(title_groups[split["valid"]])
            common.require(not overlap, "Duplicate-title leakage.")


def verify():
    """Đối chiếu file/hash/OOF đã lưu; không huấn luyện hoặc đổi model."""
    import optimize_ensemble as original

    config = read_json(common.CONFIG)
    source_folder = Path(config["source_run"])
    manifest = read_json(source_folder / "run_manifest.json")
    design = read_json(source_folder / "design.json")

    expected_files = collect_expected_hashes(config, manifest, design)
    checks = {}
    for name, digest in expected_files.items():
        common.require(Path(name).is_file(), f"Missing required artifact: {name}")
        checks[name] = common.sha(name) == digest
        common.require(checks[name], f"SHA-256 mismatch: {name}")

    train, test = read_inputs()
    original.check_inputs(train, test)
    submission = validate_csv(config["submission"], test)

    scores = {}
    title_groups = train.title.map(original.group_key).to_numpy()
    for run_name in [config["source_run"], config["secondary_run"]]:
        _, score, folds = audit_run(run_name, train, test)
        check_no_title_leakage(folds, title_groups)
        scores[run_name] = score

    replay_folder = Path(config["saved_replay"])
    replay_matches = {
        name: common.sha(source_folder / name) == common.sha(replay_folder / name)
        for name in ["fold_scores.csv", "oof.csv", "submission_candidate.csv"]
    }
    common.require(all(replay_matches.values()), "Stored replay differs from selected run.")
    common.require(
        common.sha(source_folder / "submission_candidate.csv") == config["submission_sha256"],
        "Selected CSV differs.",
    )
    common.require(
        common.sha(config["snapshot_submission"]) == config["submission_sha256"],
        "Snapshot CSV differs.",
    )
    return {
        "checks_passed": len(checks),
        "source_run": config["source_run"],
        "scores": scores,
        "rows": len(submission),
        "positive": int(submission.priority.gt(0).sum()),
        "zero": int(submission.priority.eq(0).sum()),
        "submission_sha256": config["submission_sha256"],
        "saved_replay_matches": replay_matches,
        "environment": common.versions(),
        "report_public_score": config["reported_public_score"],
        "public_evidence": "User screenshot; remote file bytes not independently verified.",
    }
