"""Tính Q/R/S từ gain, priority và ID của các bài cần đánh giá."""
import numpy as np


def labels_to_gain(labels):
    """Đổi nhãn đánh giá 1–5 sang điểm gain 0, 0.25, 0.5, 0.75, 1."""
    return (np.asarray(labels, dtype=float) - 1) / 4


def calculate_metrics(gain, priorities, ids):
    gain = np.asarray(gain)
    priorities = np.asarray(priorities)
    ids = np.asarray(ids).astype(str)
    if not (len(gain) == len(priorities) == len(ids)):
        raise ValueError("Số nhãn, priority và ID phải bằng nhau.")
    if not (np.isfinite(priorities).all() and (priorities >= 0).all()):
        raise ValueError("Priority phải hữu hạn và không âm.")

    # 1. Chỉ đánh giá các bài được đề xuất đọc (priority > 0).
    selected_indices = np.flatnonzero(priorities > 0)
    if len(selected_indices) == 0:
        return np.zeros(3)

    # 2. Xếp thứ tự đọc: điểm cao trước; hòa điểm thì ID chuỗi tăng dần.
    # lexsort dùng khóa cuối làm khóa chính: priority giảm, rồi ID chuỗi tăng.
    order = np.lexsort((ids[selected_indices], -priorities[selected_indices]))
    selected_indices = selected_indices[order]
    position_weights = 1 / np.log2(np.arange(len(selected_indices)) + 2)

    # 3. Q: gain trung bình, bài đứng đầu có trọng số lớn hơn.
    relevance = np.average(gain[selected_indices], weights=position_weights)
    # 4. R: tỷ lệ bài có gain > 0 được chọn (nhãn 2–5).
    worthwhile_count = np.count_nonzero(gain)
    selected_worthwhile_count = np.count_nonzero(gain[selected_indices])
    recall = selected_worthwhile_count / max(1, worthwhile_count)
    # 5. S: trung bình điều hòa của Q và R.
    if relevance + recall == 0:
        score = 0.0
    else:
        score = 2 * relevance * recall / (relevance + recall)
    return np.array([relevance, recall, score])
