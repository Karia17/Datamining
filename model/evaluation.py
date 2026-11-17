"""Cách chấm Q/R/S và cách chọn quy tắc trong inner CV."""
import numpy as np
from model.pipeline import make_priorities


def calculate_metrics(gain, priorities, ids):
    gain = np.asarray(gain)
    priorities = np.asarray(priorities)
    ids = np.asarray(ids).astype(str)
    if not (len(gain) == len(priorities) == len(ids)):
        raise ValueError("Số nhãn, priority và ID phải bằng nhau.")
    if not (np.isfinite(priorities).all() and (priorities >= 0).all()):
        raise ValueError("Priority phải hữu hạn và không âm.")

    selected_indices = np.flatnonzero(priorities > 0)
    if len(selected_indices) == 0:
        return np.zeros(3)

    # lexsort dùng khóa cuối làm khóa chính: priority giảm, rồi ID chuỗi tăng.
    order = np.lexsort((ids[selected_indices], -priorities[selected_indices]))
    selected_indices = selected_indices[order]
    position_weights = 1 / np.log2(np.arange(len(selected_indices)) + 2)

    relevance = np.average(gain[selected_indices], weights=position_weights)
    worthwhile_count = np.count_nonzero(gain)
    selected_worthwhile_count = np.count_nonzero(gain[selected_indices])
    recall = selected_worthwhile_count / max(1, worthwhile_count)
    if relevance + recall == 0:
        score = 0.0
    else:
        score = 2 * relevance * recall / (relevance + recall)
    return np.array([relevance, recall, score])


def select_rule(inner_predictions, gain, ids, number_of_models, family):
    """Minh họa đúng phép chọn đã dùng, chỉ đọc các hàng inner validation.

    inner_predictions: danh sách (valid_indices, điểm của các model).
    Model đã chốt dùng lại rule lưu sẵn; predict/replay không gọi hàm này.
    """
    candidates = []
    if family == "baseline":
        candidates.append({"model": "baseline", "weight": 0.0, "threshold": -0.3})
    else:
        for index in range(number_of_models):
            for weight in [0.1, 0.25, 0.5, 1.0]:
                for threshold in [-0.6, -0.5, -0.4, -0.3, -0.2, -0.1, 0.0]:
                    candidates.append({
                        "model": f"{family}:{index}",
                        "weight": weight,
                        "threshold": threshold,
                    })

    best_rule = None
    for rule in candidates:
        fold_scores = []
        for valid_indices, predictions in inner_predictions:
            priorities = make_priorities(predictions, rule)
            metrics = calculate_metrics(gain[valid_indices], priorities, ids[valid_indices])
            fold_scores.append(metrics[2])
        mean_score = float(np.mean(fold_scores))

        # Giữ thứ tự và dung sai hòa điểm của code gốc.
        if best_rule is None or mean_score > best_rule["inner_S"] + 1e-12:
            best_rule = dict(rule, inner_S=mean_score)
    return best_rule
