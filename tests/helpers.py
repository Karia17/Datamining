"""Hàm tạo dữ liệu giả và kiểm tra chống rò rỉ nhãn dùng chung cho bộ test."""
import hashlib
import io
import json
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

import evaluate_specter2 as original_specter


def build_cache_fixture(path, duplicate=False, corrupt=False, complete=True):
    """Tạo file ZIP cache SPECTER2 giả (2 bài, bị đảo thứ tự) để kiểm thử loader."""
    lock = json.loads(Path("runs/specter2_preparation/model_lock.json").read_text())
    papers = b"split,id,title,abstract\ntrain,0001,First,\ntest,002,Second,\n"
    values = np.stack(
        [np.arange(1, 769, dtype=np.float32), np.arange(768, 0, -1, dtype=np.float32)]
    )
    buff = io.BytesIO()
    np.savez_compressed(
        buff,
        ids=np.array(["002", "002" if duplicate else "0001"]),
        splits=np.array(["test", "test" if duplicate else "train"]),
        embeddings=values,
    )
    raw = buff.getvalue()
    manifest = dict(
        complete=complete,
        config=dict(
            rows=2,
            papers_sha256=hashlib.sha256(papers).hexdigest(),
            lock=lock,
            pooling="CLS",
            max_length=512,
        ),
        shards=[],
    )
    with zipfile.ZipFile(path, "w") as archive:
        for variant in original_specter.VARIANTS:
            filename = variant + ".npz"
            archive.writestr(filename, raw)
            manifest["shards"].append(
                dict(
                    file=filename,
                    variant=variant,
                    rows=2,
                    sha256="bad" if corrupt else hashlib.sha256(raw).hexdigest(),
                )
            )
        archive.writestr("cache_manifest.json", json.dumps(manifest))
        archive.writestr("papers.csv", papers)
        archive.writestr("model_lock.json", json.dumps(lock))
        archive.writestr(
            "abstract_manifest.json",
            json.dumps(
                dict(
                    papers_sha256=manifest["config"]["papers_sha256"],
                    input_sha256={
                        name: original_specter.sha(name)
                        for name in ["train.csv", "test_clean.csv"]
                    },
                )
            ),
        )
    return values


def assert_validation_independence(predict):
    """Đảm bảo thay đổi nhãn tập validation không làm thay đổi dự đoán của model."""
    frame = pd.read_csv("train.csv", dtype=str, keep_default_na=False).iloc[:100].copy()
    frame.title = frame.title.map(original_specter.b.clean_title)
    rng = np.random.default_rng(1)
    embeddings = {
        variant: rng.normal(size=(100, 12)) for variant in original_specter.VARIANTS
    }
    base_vectors = [
        np.load(f"cache/{name}_74ac9e973bcd0e15.npy")[:100]
        for name in ["minilm", "mpnet"]
    ]
    fit, valid = (np.arange(80), np.arange(80, 100))
    with tempfile.TemporaryDirectory() as tmp:
        banks = [original_specter.b.Predictions(frame, vec, tmp) for vec in base_vectors]
        first = predict(embeddings, frame, fit, valid, banks)
        frame.loc[valid, "Label"] = "5"
        banks = [original_specter.b.Predictions(frame, vec, tmp) for vec in base_vectors]
        second = predict(embeddings, frame, fit, valid, banks)
    for key in first:
        np.testing.assert_array_equal(first[key], second[key])
