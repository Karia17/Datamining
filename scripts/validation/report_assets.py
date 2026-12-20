"""Xuất 8 bảng CSV cho báo cáo từ OOF và dữ liệu đã lưu; không huấn luyện."""
from pathlib import Path

import pandas as pd

from model.data import read_inputs, read_json
from model.evaluation import labels_to_gain
from scripts.validation import common
from scripts.validation.verify import verify


EXAMPLE_COLUMNS = [
    "fold",
    "id",
    "title",
    "venue",
    "Label",
    "priority",
    "baseline_priority",
]


def collect_fold_tables(source_paths):
    """Gom bảng so sánh trung bình và điểm từng fold cho các seed đã lưu."""
    summary_rows = []
    fold_frames = []
    for source in source_paths:
        source_folder = Path(source)
        seed = read_json(source_folder / "run_manifest.json")["seed"]
        score_frame = pd.read_csv(source_folder / "fold_scores.csv")
        score_frame.insert(0, "seed", seed)
        fold_frames.append(score_frame)
        for family in ["baseline", "inner_selected"]:
            part = score_frame[score_frame.family == family]
            summary_rows.append(
                {
                    "seed": seed,
                    "family": family,
                    "Q_mean": part.Q.mean(),
                    "R_mean": part.R.mean(),
                    "S_mean": part.S.mean(),
                    "S_sd": part.S.std(ddof=1),
                    "source_run": source,
                }
            )
    return pd.DataFrame(summary_rows), pd.concat(fold_frames, ignore_index=True)


def collect_primary_oof_diagnostics(source_path, train):
    """Tạo bảng lỗi đại diện, điểm theo venue và ma trận chọn/bỏ theo nhãn từ OOF chính."""
    import optimize_ensemble as original

    oof = pd.read_csv(Path(source_path) / "oof.csv", dtype={"id": str})
    frame = train.merge(
        oof[["id", "fold", "inner_selected", "baseline"]],
        on="id",
        validate="one_to_one",
    )
    frame = frame.rename(
        columns={"inner_selected": "priority", "baseline": "baseline_priority"}
    )

    error_examples = []
    venue_rows = []
    for fold, fold_data in frame.groupby("fold"):
        selected_label1 = (
            fold_data[(fold_data.Label == 1) & (fold_data.priority > 0)]
            .sort_values(["priority", "id"], ascending=[False, True])
            .head(2)
        )
        excluded_worthwhile = (
            fold_data[(fold_data.Label > 1) & (fold_data.priority == 0)]
            .sort_values(["Label", "id"], ascending=[False, True])
            .head(2)
        )
        cases = [
            ("selected_Label1", selected_label1),
            ("excluded_worthwhile", excluded_worthwhile),
        ]
        for case_name, case_frame in cases:
            for row in case_frame.to_dict("records"):
                error_examples.append(
                    {"case": case_name, **{col: row[col] for col in EXAMPLE_COLUMNS}}
                )

        # Dùng metric của code gốc để kiểm tra chéo độc lập với model/evaluation.py.
        for venue, venue_data in fold_data.groupby("venue"):
            q, r, s = original.metric(
                labels_to_gain(venue_data.Label),
                venue_data.priority.to_numpy(),
                venue_data.id.to_numpy(),
            )
            venue_rows.append(
                {
                    "fold": fold,
                    "venue": venue,
                    "n": len(venue_data),
                    "selected": int(venue_data.priority.gt(0).sum()),
                    "Q": q,
                    "R": r,
                    "S": s,
                }
            )

    selection = frame.priority.gt(0).map({True: "selected", False: "excluded"})
    selection_by_label = pd.crosstab(frame.Label, selection)
    return pd.DataFrame(error_examples), pd.DataFrame(venue_rows), selection_by_label


def build_data_audit(train, test):
    """Thống kê số dòng, trường trống, tiêu đề trùng và khoảng năm của train/test."""
    import optimize_ensemble as original

    rows = []
    for split_name, frame in [("train", train), ("test", test)]:
        dup_titles = int(frame.title.map(original.group_key).duplicated(keep=False).sum())
        rows.append(
            {
                "split": split_name,
                "rows": len(frame),
                "missing_authors": int(frame.authors.str.strip().eq("").sum()),
                "missing_titles": int(frame.title.str.strip().eq("").sum()),
                "duplicate_normalized_title_rows": dup_titles,
                "year_min": int(frame.year.min()),
                "year_max": int(frame.year.max()),
            }
        )
    return pd.DataFrame(rows)


def report_assets(output):
    """Xuất bảng cho nhóm viết report từ OOF và dữ liệu đã có."""
    evidence = verify()
    output_folder = common.fresh_output(output)
    config = read_json(common.CONFIG)
    train, test = read_inputs()
    train["Label"] = train["Label"].astype(int)
    train["year"] = train["year"].astype(int)
    test["year"] = test["year"].astype(int)

    source_paths = [config["source_run"], config["secondary_run"]]
    local_comparison, fold_scores = collect_fold_tables(source_paths)
    error_examples, venue_metrics, selection_by_label = collect_primary_oof_diagnostics(
        config["source_run"], train
    )

    selection_by_label.to_csv(output_folder / "selection_by_label.csv")
    local_comparison.to_csv(output_folder / "local_comparison.csv", index=False)
    fold_scores.to_csv(output_folder / "fold_scores.csv", index=False)
    error_examples.to_csv(output_folder / "oof_error_examples.csv", index=False)
    venue_metrics.to_csv(output_folder / "oof_venue_metrics.csv", index=False)

    label_counts = (
        train.Label.value_counts()
        .sort_index()
        .rename_axis("Label")
        .reset_index(name="count")
    )
    label_counts.to_csv(output_folder / "label_distribution.csv", index=False)

    venue_counts = (
        pd.concat(
            [train.venue.value_counts().rename("train"), test.venue.value_counts().rename("test")],
            axis=1,
        )
        .fillna(0)
        .astype(int)
        .rename_axis("venue")
    )
    venue_counts.to_csv(output_folder / "venue_distribution.csv")

    build_data_audit(train, test).to_csv(output_folder / "data_audit.csv", index=False)
    common.write_json(output_folder / "verified_evidence.json", evidence)

    source_sha = {
        str(Path(path) / filename): common.sha(Path(path) / filename)
        for path in source_paths
        for filename in ["oof.csv", "fold_scores.csv"]
    }
    common.write_json(
        output_folder / "provenance.json",
        {
            "source_runs": source_paths,
            "source_sha256": source_sha,
            "script_sha256": common.sha(__file__),
            "output_sha256": {
                path.name: common.sha(path) for path in output_folder.glob("*.csv")
            },
            "notes": [
                "No training or parameter selection.",
                "Mean of per-fold metrics; not metric on pooled cross-fold rankings.",
                (
                    "Representative cases: top two selected Label-1 and highest-label "
                    "excluded papers per primary fold."
                ),
                (
                    "Venue scores rerank within each fold/venue; they are diagnostics, "
                    "not additive score components."
                ),
                (
                    "Both seeds are development CV; public feedback is not an "
                    "independent generalization test."
                ),
            ],
        },
    )
    return {
        "output": str(output_folder.relative_to(common.ROOT)),
        "csv_tables": len(list(output_folder.glob("*.csv"))),
    }
