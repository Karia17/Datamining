"""Tiện ích dùng chung cho các script kiểm tra và xuất bảng báo cáo."""
import hashlib
import importlib.metadata
import json
import os
import platform
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "config/final_model.json"


def setup():
    """Thiết lập thư mục làm việc ở gốc repo và đảm bảo gốc repo có trong sys.path."""
    os.chdir(ROOT)
    root_path = str(ROOT)
    if root_path not in sys.path:
        sys.path.insert(0, root_path)


def write_json(path, value):
    """Ghi dữ liệu dạng JSON UTF-8 dễ đọc."""
    content = json.dumps(value, indent=2, ensure_ascii=False) + "\n"
    Path(path).write_text(content, encoding="utf-8")


def sha(path):
    """Tính mã băm SHA-256 của một file."""
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(condition, message):
    """Báo lỗi ValueError nếu điều kiện kiểm tra không thỏa."""
    if not condition:
        raise ValueError(message)


def submission_structure_valid(frame, expected_ids):
    """Kiểm tra bảng submission có đúng 2 cột và khớp thứ tự ID không trùng."""
    return (
        list(frame.columns) == ["id", "priority"]
        and frame.id.is_unique
        and frame.id.tolist() == list(expected_ids)
    )


def submission_priorities_valid(priorities):
    """Kiểm tra mọi priority đều hữu hạn và không âm."""
    values = np.asarray(priorities, dtype=float)
    return bool(np.isfinite(values).all() and (values >= 0).all())


def check_submission_frame(frame, expected_ids):
    """Xác nhận bảng submission hợp lệ; báo lỗi nếu sai cột, ID hoặc giá trị."""
    require(list(frame.columns) == ["id", "priority"], "Submission columns differ.")
    require(
        frame.id.tolist() == list(expected_ids) and frame.id.is_unique,
        "Submission IDs differ.",
    )
    require(submission_priorities_valid(frame.priority), "Invalid priorities.")


def fresh_output(value):
    """Tạo thư mục đầu ra mới bên trong runs/ để tránh ghi đè kết quả cũ."""
    path = Path(value).resolve()
    require(
        path.is_relative_to(ROOT / "runs") and path != ROOT / "runs",
        "Output must be inside runs/.",
    )
    require(not path.exists(), f"Use a new output directory: {path}")
    path.mkdir(parents=True)
    return path


def versions():
    """So phiên bản các thư viện đang cài với requirements.txt."""
    lines = (ROOT / "requirements.txt").read_text().splitlines()
    expected = dict(line.strip().split("==") for line in lines if "==" in line)
    actual = {name: importlib.metadata.version(name) for name in expected}
    return {
        "expected": expected,
        "actual": actual,
        "match": actual == expected,
        "python": platform.python_version(),
    }
