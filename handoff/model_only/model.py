"""Giao diện cho phần tiền xử lý và evaluation của nhóm gọi model."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .pipeline import make_priorities, predict_components


def fit_predict(train_data, train_labels, data_to_predict):
    """Fit trên train, trả mảng priority theo thứ tự data_to_predict.

    Hai dictionary chứa titles, minilm, mpnet, specter đã tiền xử lý.
    train_labels là nhãn gốc 1–5, không phải gain đã biến đổi.
    """
    number_of_train_rows = len(train_data["titles"])
    number_of_prediction_rows = len(data_to_predict["titles"])

    # Gom hai phần để dùng nguyên thuật toán đã chốt; không đọc file của repo.
    titles = list(train_data["titles"]) + list(data_to_predict["titles"])
    train_labels = np.asarray(train_labels, dtype=float)
    prediction_labels = np.full(number_of_prediction_rows, np.nan)
    data = {
        "titles": pd.Series(titles, name="title"),
        "labels": np.concatenate([train_labels, prediction_labels]),
        "minilm": np.vstack([train_data["minilm"], data_to_predict["minilm"]]),
        "mpnet": np.vstack([train_data["mpnet"], data_to_predict["mpnet"]]),
        "specter": np.vstack([train_data["specter"], data_to_predict["specter"]]),
    }
    train_indices = np.arange(number_of_train_rows)
    prediction_indices = np.arange(number_of_train_rows, len(titles))

    # Cấu hình full-train đã chốt, không thực hiện tìm tham số mới.
    settings = {
        "title_only:6": {
            "kind": "svr_epsilon",
            "C": 3.0,
            "worthwhile_bonus": 0.5,
            "epsilon": 0.01,
        }
    }
    rule = {"model": "title_only:6", "weight": 0.5, "threshold": -0.3}

    # Một thread như môi trường tái lập gốc.
    with threadpool_limits(limits=1):
        predictions = predict_components(data, train_indices, prediction_indices, settings)
        priorities = make_priorities(predictions, rule)
    return priorities
