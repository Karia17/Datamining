"""Đọc dữ liệu, ghép embedding theo ID và lưu submission."""
import html
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

# Đường dẫn dữ liệu và cache cố định.
TRAIN_CSV = "train.csv"
TEST_CSV = "test_clean.csv"
SPECTER_PROXIMITY_ZIP = "cache/specter2_cache.zip"
SPECTER_REGRESSION_ZIP = "cache/specter2_regression_cache.zip"
BASELINE_CACHE_DIR = "cache"
BASELINE_HASH = "74ac9e973bcd0e15"

def read_json(path):
    with open(path, "r", encoding="utf-8-sig") as f:
        return json.load(f)

def clean_title(title):
    """Giải mã ký tự HTML và gộp khoảng trắng trong tiêu đề."""
    text = str(title)

    text = html.unescape(text)

    words = text.split()
    text = " ".join(words)

    return text

def load_specter_cache(zip_path, train, test):
    """Ghép vector theo (split, id), không tin thứ tự hàng trong ZIP."""

    expected_keys = []

    for paper_id in train["id"]:
        key = ("train", str(paper_id))
        expected_keys.append(key)

    for paper_id in test["id"]:
        key = ("test", str(paper_id))
        expected_keys.append(key)


    with zipfile.ZipFile(zip_path) as archive:
        manifest = json.loads(archive.read("cache_manifest.json"))
        vectors_by_id = {}
        for shard in manifest["shards"]:
            # Model đã chốt chỉ dùng title-only.
            if shard["variant"] != "title_only":
                continue
            raw = archive.read(shard["file"])
            with np.load(io.BytesIO(raw), allow_pickle=False) as saved:
                vectors = saved["embeddings"]
                for split, paper_id, vector in zip(saved["splits"], saved["ids"], vectors):
                    key = (str(split), str(paper_id))
                    vectors_by_id[key] = vector

    # Xếp lại đúng thứ tự train/test rồi chuẩn hóa L2 từng vector.
    vectors = np.stack([vectors_by_id[key] for key in expected_keys]).astype(np.float64)
    lengths = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / lengths


def load_data():
    """Đọc dữ liệu và embedding, luôn xếp train trước rồi đến test."""
    # 1. Đọc hai bảng dữ liệu, giữ ID ở dạng chuỗi.
    train = pd.read_csv(TRAIN_CSV, dtype=str, keep_default_na=False)
    test = pd.read_csv(TEST_CSV, dtype=str, keep_default_na=False)

    # 2. Nối train và test theo chiều dọc, rồi làm sạch tiêu đề.
    frame = pd.concat([train, test], ignore_index=True)
    titles = frame["title"].map(clean_title)

    # Test không có Label nên nhãn test là NaN; chỉ dùng nhãn train để học.
    labels = pd.to_numeric(frame["Label"], errors="coerce")
    labels = labels.to_numpy()

    # 3. Đọc hai embedding SPECTER2 và ghép ngang cho từng bài.
    proximity = load_specter_cache(SPECTER_PROXIMITY_ZIP, train, test)
    regression = load_specter_cache(SPECTER_REGRESSION_ZIP, train, test)
    specter = np.hstack([proximity, regression])

    # 4. Đọc embedding MiniLM và MPNet đã lưu, cũng theo thứ tự train/test.
    minilm_path = Path(BASELINE_CACHE_DIR) / f"minilm_{BASELINE_HASH}.npy"
    mpnet_path = Path(BASELINE_CACHE_DIR) / f"mpnet_{BASELINE_HASH}.npy"
    minilm = np.load(minilm_path, allow_pickle=False)
    mpnet = np.load(mpnet_path, allow_pickle=False)

    # 5. Gom dữ liệu để pipeline sử dụng.
    data = {
        "train": train,
        "test": test,
        "titles": titles,
        "labels": labels,
        "specter": specter,
        "minilm": minilm,
        "mpnet": mpnet,
    }
    return data


def settings_for_rules(rules, grid):
    """Đổi mã như title_only:6 thành bộ C/epsilon/bonus đã lưu."""
    settings = {}
    for rule in rules.values():
        name = rule["model"]
        if name != "baseline":
            index = int(name.split(":")[1])
            settings[name] = grid[index]
    return settings


def save_submission(ids, priorities, path):
    """Ghi ID và priority với định dạng số/xuống dòng của bản đã chốt."""
    submission = pd.DataFrame({"id": ids, "priority": priorities})
    # Giữ cách ghi số của bản đã nộp để có thể so byte-for-byte.
    submission.to_csv(path, index=False, float_format="%.12g", lineterminator="\n")
