"""Tạo cache embedding MiniLM và MPNet cho tiêu đề; khóa theo dữ liệu và phiên bản."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

import optimize_ensemble as original
from scripts.preparation import mpnet_encoder


def run(train_path, test_path, cache):
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    train = pd.read_csv(train_path, dtype=str, keep_default_na=False)
    test = pd.read_csv(test_path, dtype=str, keep_default_na=False)
    original.check_inputs(train, test)
    for frame in [train, test]:
        frame.title = frame.title.map(original.clean_title)
    combined = pd.concat([train, test], ignore_index=True)
    signature = "\n".join(combined.title) + mpnet_encoder.REV + original.MODEL_REVISION
    key = hashlib.sha256(signature.encode()).hexdigest()[:16]
    if key != "74ac9e973bcd0e15":
        raise ValueError(
            "This package is pinned to the validated competition input; unexpected data."
        )

    for name in ["minilm", "mpnet"]:
        output_path = cache / f"{name}_{key}.npy"
        if output_path.exists():
            continue
        if name == "minilm":
            tokenizer, session = original.load_minilm(cache / "minilm")
            embeddings = np.vstack(
                [
                    original._encode_titles(frame.title.tolist(), tokenizer, session)
                    for frame in [train, test]
                ]
            )
        else:
            embeddings = np.vstack(
                [
                    mpnet_encoder.encode_mpnet(frame.title.tolist(), cache)
                    for frame in [train, test]
                ]
            )
        np.save(output_path, embeddings)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", default="train.csv")
    parser.add_argument("--test", default="test_clean.csv")
    parser.add_argument("--cache", default="cache")
    args = parser.parse_args()
    run(args.train, args.test, args.cache)
