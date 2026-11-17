"""Đọc dữ liệu và kiểm tra cache; chưa có bước huấn luyện trong file này."""
import hashlib
import html
import io
import json
import unicodedata
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def file_hash(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def clean_title(title):
    text = html.unescape(str(title))
    text = unicodedata.normalize("NFC", text)
    return " ".join(text.split())


def load_specter_cache(zip_path, train, test, lock_path):
    """Ghép vector theo (split, id), không tin thứ tự hàng trong ZIP."""
    expected_keys = []
    for split, frame in [("train", train), ("test", test)]:
        for paper_id in frame.id:
            expected_keys.append((split, paper_id))

    with zipfile.ZipFile(zip_path) as archive:
        manifest = json.loads(archive.read("cache_manifest.json"))
        config = manifest["config"]
        require(manifest["complete"], "Cache chưa hoàn tất.")
        require(config["rows"] == len(expected_keys), "Cache sai số hàng.")
        require(config["pooling"] == "CLS" and config["max_length"] == 512,
                "Cache sai cấu hình encoder.")

        papers_bytes = archive.read("papers.csv")
        require(hashlib.sha256(papers_bytes).hexdigest() == config["papers_sha256"],
                "Nội dung papers.csv khác manifest.")
        provenance = json.loads(archive.read("abstract_manifest.json"))
        require(provenance["papers_sha256"] == config["papers_sha256"], "Sai provenance.")
        for filename, digest in provenance["input_sha256"].items():
            require(filename in ["train.csv", "test_clean.csv"], "Sai tên dữ liệu nguồn.")
            require(file_hash(filename) == digest, "Hash dữ liệu nguồn không khớp.")

        lock = json.loads(archive.read("model_lock.json"))
        require(lock == config["lock"] == read_json(lock_path), "Sai revision encoder.")
        papers = pd.read_csv(io.BytesIO(papers_bytes), dtype=str, keep_default_na=False)
        actual_keys = list(zip(papers.split, papers.id))
        require(len(actual_keys) == len(expected_keys)
                and set(actual_keys) == set(expected_keys), "Sai danh sách ID.")

        vectors_by_id = {}
        for shard in manifest["shards"]:
            # Model đã chốt chỉ dùng title-only.
            if shard["variant"] != "title_only":
                continue
            raw = archive.read(shard["file"])
            require(hashlib.sha256(raw).hexdigest() == shard["sha256"], "Shard bị thay đổi.")
            with np.load(io.BytesIO(raw), allow_pickle=False) as saved:
                vectors = saved["embeddings"]
                require(vectors.shape == (shard["rows"], 768), "Sai kích thước embedding.")
                require(len(saved["ids"]) == len(saved["splits"]) == shard["rows"],
                        "Số ID và số vector khác nhau.")
                require(np.isfinite(vectors).all(), "Embedding có NaN hoặc Inf.")
                for split, paper_id, vector in zip(saved["splits"], saved["ids"], vectors):
                    key = (str(split), str(paper_id))
                    require(key not in vectors_by_id, "Trùng split/ID trong cache.")
                    vectors_by_id[key] = vector

        require(set(vectors_by_id) == set(expected_keys), "Cache thiếu hoặc thừa ID.")
        vectors = np.stack([vectors_by_id[key] for key in expected_keys]).astype(np.float64)
        lengths = np.linalg.norm(vectors, axis=1, keepdims=True)
        require((lengths > 0).all(), "Embedding có vector bằng 0.")
        return vectors / lengths, config["papers_sha256"]


def load_data():
    """Thứ tự chung: toàn bộ train trước, toàn bộ test sau."""
    train = pd.read_csv("train.csv", dtype=str, keep_default_na=False)
    test = pd.read_csv("test_clean.csv", dtype=str, keep_default_na=False)
    require(len(train) == 2494 and len(test) == 596, "Sai số hàng dữ liệu.")
    require(train.id.is_unique and test.id.is_unique, "Trùng ID.")
    require(not set(train.id) & set(test.id), "ID train và test bị trùng.")
    require("Label" not in test.columns, "Test không được có nhãn.")
    require(train.Label.isin(["1", "2", "3", "4", "5"]).all(), "Nhãn train không hợp lệ.")

    proximity, proximity_text_hash = load_specter_cache(
        "specter2_cache.zip", train, test, "runs/specter2_preparation/model_lock.json"
    )
    regression, regression_text_hash = load_specter_cache(
        "specter2_regression_cache.zip", train, test,
        "runs/specter2_regression_preparation/model_lock.json"
    )
    require(proximity_text_hash == regression_text_hash, "Hai adapter dùng văn bản khác nhau.")

    frame = pd.concat([train, test], ignore_index=True)
    labels = pd.to_numeric(frame.Label, errors="coerce").to_numpy()
    # Nhãn test là NaN; model chỉ lấy nhãn tại train_indices.
    data = {
        "train": train,
        "test": test,
        "titles": frame.title.map(clean_title),
        "labels": labels,
        "specter": np.hstack([proximity, regression]),
    }
    for name, dimensions in [("minilm", 384), ("mpnet", 768)]:
        vectors = np.load(f"cache/{name}_74ac9e973bcd0e15.npy", allow_pickle=False)
        require(vectors.shape == (len(frame), dimensions), "Sai kích thước cache baseline.")
        require(np.isfinite(vectors).all(), "Cache baseline có NaN/Inf.")
        data[name] = vectors
    return data


def settings_for_rules(rules, grid):
    """Đổi mã như title_only:6 thành bộ C/epsilon/bonus đã lưu."""
    settings = {}
    for rule in rules.values():
        name = rule["model"]
        if name != "baseline":
            require(name.startswith("title_only:"), "Chỉ hỗ trợ model title-only đã chốt.")
            index = int(name.split(":")[1])
            settings[name] = grid[index]
    return settings


def save_submission(ids, priorities, path):
    require(len(ids) == len(priorities), "Số ID khác số dự đoán.")
    require(np.isfinite(priorities).all() and (priorities >= 0).all(), "Priority không hợp lệ.")
    submission = pd.DataFrame({"id": ids, "priority": priorities})
    require(submission.id.is_unique, "Trùng ID trong submission.")
    # Giữ cách ghi số của bản đã nộp để có thể so byte-for-byte.
    submission.to_csv(path, index=False, float_format="%.12g", lineterminator="\n")
