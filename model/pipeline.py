"""Phần model chính: đọc file này trước để hiểu cách tạo priority.

Mỗi hàm fit chỉ nhận nhãn train. Validation/test chỉ dùng để dự đoán.
Thông số và thứ tự phép tính giữ như model đã đạt Public 0.67610.
"""
import numpy as np
from scipy import sparse
from scipy.special import expit
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.svm import SVR


def standardize_predictions(train_predictions, new_predictions):
    """Đưa đầu ra các model về cùng thang đo trước khi trộn."""
    mean = train_predictions.mean()
    standard_deviation = max(train_predictions.std(), 1e-12)
    # Chỉ lấy mean/std từ dự đoán train để tránh rò rỉ dữ liệu.
    return (new_predictions - mean) / standard_deviation


def predict_with_tfidf(train_titles, new_titles, train_gain):
    """Nhánh 1: tiêu đề -> TF-IDF -> Ridge -> điểm chuẩn hóa."""
    word_vectorizer = TfidfVectorizer(
        ngram_range=(1, 1),
        min_df=1,
        sublinear_tf=True,
        token_pattern=r"(?u)\b\w+\b",
        max_features=30000,
    )
    character_vectorizer = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        min_df=2,
        sublinear_tf=True,
        max_features=40000,
    )

    # fit_transform học từ vựng/IDF; transform chỉ dùng từ vựng đã học.
    train_word = word_vectorizer.fit_transform(train_titles)
    new_word = word_vectorizer.transform(new_titles)
    train_character = character_vectorizer.fit_transform(train_titles)
    new_character = character_vectorizer.transform(new_titles)

    train_features = sparse.hstack([train_word, train_character], format="csr")
    new_features = sparse.hstack([new_word, new_character], format="csr")

    model = Ridge(alpha=12, solver="lsqr", tol=1e-7)
    model.fit(train_features, train_gain)
    train_predictions = model.predict(train_features)
    new_predictions = model.predict(new_features)
    return standardize_predictions(train_predictions, new_predictions)


def predict_with_embedding(train_vectors, new_vectors, train_gain):
    """Nhánh MiniLM hoặc MPNet: embedding có sẵn -> SVR."""
    number_of_dimensions = train_vectors.shape[1]
    gamma = 2 / (number_of_dimensions * train_vectors.var())

    model = SVR(C=1, epsilon=0.05, gamma=gamma)
    model.fit(train_vectors, train_gain)
    train_predictions = model.predict(train_vectors)
    new_predictions = model.predict(new_vectors)
    return standardize_predictions(train_predictions, new_predictions)


def make_specter_kernels(combined_vectors, train_indices, new_indices):
    """Tính độ tương đồng bằng hai adapter, rồi lấy trung bình kernel."""
    training_kernels = []
    prediction_kernels = []

    # 1536 chiều = 768 proximity + 768 regression, không phải một encoder mới.
    adapter_vectors = np.split(combined_vectors, 2, axis=1)
    for vectors in adapter_vectors:
        train_vectors = vectors[train_indices]
        new_vectors = vectors[new_indices]
        gamma = 1 / (train_vectors.shape[1] * train_vectors.var())

        # Code gốc truyền hai mảng riêng; giữ cách này để khớp cả sai số số học.
        # Nếu dùng cùng một object, sklearn có thể xử lý đường chéo khác đi.
        reference_vectors = train_vectors.copy()
        training_kernel = rbf_kernel(train_vectors, reference_vectors, gamma=gamma)
        prediction_kernel = rbf_kernel(new_vectors, train_vectors, gamma=gamma)
        training_kernels.append(training_kernel)
        prediction_kernels.append(prediction_kernel)

    train_kernel = (training_kernels[0] + training_kernels[1]) / 2
    new_kernel = (prediction_kernels[0] + prediction_kernels[1]) / 2
    return train_kernel, new_kernel


def predict_with_specter(train_kernel, new_kernel, train_gain, settings):
    """Nhánh SPECTER2: kernel đã tính -> một SVR -> điểm chuẩn hóa."""
    bonus = settings["worthwhile_bonus"]
    worthwhile = train_gain > 0
    target = (train_gain + bonus * worthwhile) / (1 + bonus)

    # precomputed nghĩa là truyền ma trận kernel, không truyền vector gốc.
    model = SVR(
        kernel="precomputed",
        C=settings["C"],
        epsilon=settings["epsilon"],
    )
    model.fit(train_kernel, target)
    train_predictions = model.predict(train_kernel)
    new_predictions = model.predict(new_kernel)
    return standardize_predictions(train_predictions, new_predictions)


def predict_components(data, train_indices, new_indices, settings_by_name):
    """Fit các nhánh trên train_indices, trả điểm cho new_indices.

    data chứa tiêu đề, nhãn train và embedding theo cùng thứ tự hàng.
    settings_by_name chứa cấu hình SPECTER2 cần tính, ví dụ title_only:6.
    Hàm dùng được cho cả một fold và lần fit toàn bộ train.
    """
    train_titles = data["titles"].iloc[train_indices]
    new_titles = data["titles"].iloc[new_indices]
    train_gain = (data["labels"][train_indices] - 1) / 4

    lexical_scores = predict_with_tfidf(train_titles, new_titles, train_gain)
    minilm_scores = predict_with_embedding(
        data["minilm"][train_indices], data["minilm"][new_indices], train_gain
    )
    mpnet_scores = predict_with_embedding(
        data["mpnet"][train_indices], data["mpnet"][new_indices], train_gain
    )

    baseline_scores = (
        0.4 * lexical_scores + 0.5 * minilm_scores + 0.1 * mpnet_scores
    )
    predictions = {"baseline": baseline_scores}

    if settings_by_name:
        train_kernel, new_kernel = make_specter_kernels(
            data["specter"], train_indices, new_indices
        )
        for name, settings in settings_by_name.items():
            predictions[name] = predict_with_specter(
                train_kernel, new_kernel, train_gain, settings
            )
    return predictions


def make_priorities(predictions, rule):
    """Trộn điểm, chọn bài bằng ngưỡng, đổi điểm được chọn về khoảng 0–10."""
    baseline_scores = predictions["baseline"]
    if rule["model"] == "baseline":
        combined_scores = baseline_scores
    else:
        weight = rule["weight"]
        specter_scores = predictions[rule["model"]]
        combined_scores = (1 - weight) * baseline_scores + weight * specter_scores

    # priority=0 loại bài; sigmoid giữ nguyên thứ tự các bài được chọn.
    selected = combined_scores >= rule["threshold"]
    return np.where(selected, 10 * expit(combined_scores), 0.0)
