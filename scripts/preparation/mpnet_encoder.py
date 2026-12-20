"""Tải và mã hóa tiêu đề bằng MPNet ONNX đã khóa phiên bản (chỉ dùng khi tạo cache)."""
import shutil
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer


REV = "e8c3b32edf5434bc2275fc9bab85f82640a19130"


def download(url, path):
    """Tải file về máy nếu chưa có sẵn trong cache."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = Path(str(path) + ".tmp")
        with urlopen(url, timeout=60) as response, temp_path.open("wb") as stream:
            shutil.copyfileobj(response, stream)
        temp_path.replace(path)
    return path


def encode_mpnet(texts, cache):
    """Mã hóa danh sách tiêu đề bằng mô hình MPNet ONNX và chuẩn hóa L2."""
    root = f"https://huggingface.co/sentence-transformers/all-mpnet-base-v2/resolve/{REV}"
    tokenizer_path = download(root + "/tokenizer.json", cache / "mpnet_tokenizer.json")
    model_path = download(root + "/onnx/model_quint8_avx2.onnx", cache / "mpnet.onnx")

    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    tokenizer.enable_padding()
    tokenizer.enable_truncation(max_length=384)

    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    session = ort.InferenceSession(
        str(model_path), sess_options=options, providers=["CPUExecutionProvider"]
    )
    input_names = {item.name for item in session.get_inputs()}

    vectors = []
    for start in range(0, len(texts), 32):
        batch = tokenizer.encode_batch(texts[start : start + 32])
        mask = np.array([item.attention_mask for item in batch], dtype=np.int64)
        inputs = {
            "input_ids": np.array([item.ids for item in batch], dtype=np.int64),
            "attention_mask": mask,
            "token_type_ids": np.array([item.type_ids for item in batch], dtype=np.int64),
        }
        hidden = session.run(None, {k: v for k, v in inputs.items() if k in input_names})[0]
        if hidden.ndim == 3:
            weights = mask[:, :, None].astype(np.float32)
            hidden = (hidden * weights).sum(1) / weights.sum(1)
        norms = np.maximum(np.linalg.norm(hidden, axis=1, keepdims=True), 1e-12)
        vectors.append(hidden / norms)
        if start % 320 == 0:
            print("MPNet encoded", min(start + 32, len(texts)), "/", len(texts), flush=True)
    return np.vstack(vectors).astype(np.float64)
