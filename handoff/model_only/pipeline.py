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
    """Đưa điểm các nhánh về cùng thang đo bằng mean/std của dự đoán train."""
    mean = train_predictions.mean()
    # Tránh chia cho 0 khi mọi dự đoán train bằng nhau.
    standard_deviation = max(train_predictions.std(), 1e-12)
    # Chỉ lấy mean/std từ dự đoán train để tránh rò rỉ dữ liệu.
    return (new_predictions - mean) / standard_deviation


def predict_with_tfidf(train_titles, titles_to_predict, train_gain):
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

    # Học từ điển trên tập train, sau đó áp dụng lên tập cần dự đoán
    train_word = word_vectorizer.fit_transform(train_titles)
    word_features_to_predict = word_vectorizer.transform(titles_to_predict)

    train_character = character_vectorizer.fit_transform(train_titles)
    character_features_to_predict = character_vectorizer.transform(titles_to_predict)

    train_features = sparse.hstack([train_word, train_character], format="csr")
    new_features = sparse.hstack(
        [word_features_to_predict, character_features_to_predict], format="csr"
    )

    model = Ridge(alpha=12, solver="lsqr", tol=1e-7)
    model.fit(train_features, train_gain)
    train_predictions = model.predict(train_features)
    new_predictions = model.predict(new_features)
    return standardize_predictions(train_predictions, new_predictions)


def predict_with_embedding(train_vectors, new_vectors, train_gain):
    """Nhánh MiniLM hoặc MPNet: embedding có sẵn -> SVR."""
    # RBF đo độ tương đồng giữa vector; gamma chỉ tính từ vector train.
    number_of_dimensions = train_vectors.shape[1]
    gamma = 2 / (number_of_dimensions * train_vectors.var())

    model = SVR(C=1, epsilon=0.05, gamma=gamma)
    model.fit(train_vectors, train_gain)
    train_predictions = model.predict(train_vectors)
    new_predictions = model.predict(new_vectors)
    return standardize_predictions(train_predictions, new_predictions)


def make_specter_kernels(combined_vectors, train_indices, new_indices):
    """Tạo kernel train–train và dự đoán–train từ hai adapter SPECTER2."""
    # 1. Tách 1536 chiều thành 768 proximity và 768 regression.
    proximity_vectors, regression_vectors = np.split(combined_vectors, 2, axis=1)

    # 2. Lấy vector proximity của tập train và tập cần dự đoán.
    train_proximity = proximity_vectors[train_indices]
    proximity_to_predict = proximity_vectors[new_indices]

    # Gamma chỉ tính từ train để tránh rò rỉ dữ liệu.
    proximity_dimensions = train_proximity.shape[1]
    proximity_variance = train_proximity.var()
    proximity_gamma = 1 / (proximity_dimensions * proximity_variance)

    # Dùng bản sao riêng để giữ kết quả số học giống code gốc.
    proximity_reference = train_proximity.copy()
    proximity_train_kernel = rbf_kernel(
        train_proximity, proximity_reference, gamma=proximity_gamma
    )
    proximity_prediction_kernel = rbf_kernel(
        proximity_to_predict, train_proximity, gamma=proximity_gamma
    )

    # 3. Làm tương tự với vector regression.
    train_regression = regression_vectors[train_indices]
    regression_to_predict = regression_vectors[new_indices]

    regression_dimensions = train_regression.shape[1]
    regression_variance = train_regression.var()
    regression_gamma = 1 / (regression_dimensions * regression_variance)

    regression_reference = train_regression.copy()
    regression_train_kernel = rbf_kernel(
        train_regression, regression_reference, gamma=regression_gamma
    )
    regression_prediction_kernel = rbf_kernel(
        regression_to_predict, train_regression, gamma=regression_gamma
    )

    # 4. Lấy trung bình kernel của hai adapter, mỗi adapter đóng góp một nửa.
    train_kernel = (proximity_train_kernel + regression_train_kernel) / 2
    prediction_kernel = (proximity_prediction_kernel + regression_prediction_kernel) / 2
    return train_kernel, prediction_kernel


def predict_with_specter(train_kernel, new_kernel, train_gain, settings):
    """Nhánh SPECTER2: kernel đã tính -> một SVR -> điểm chuẩn hóa."""
    # Bài có nhãn 2–5 là worthwhile; bonus tăng tín hiệu chọn các bài này.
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
    # 1. Lấy đúng hàng cần học và cần dự đoán; chỉ đọc nhãn train.
    train_titles = data["titles"].iloc[train_indices]
    titles_to_predict = data["titles"].iloc[new_indices]
    train_gain = (data["labels"][train_indices] - 1) / 4

    # Gain đổi nhãn 1–5 thành 0, 0.25, 0.5, 0.75, 1.
    # 2. Tính điểm ba nhánh baseline (mỗi nhánh đã chuẩn hóa điểm).
    lexical_scores = predict_with_tfidf(train_titles, titles_to_predict, train_gain)
    minilm_scores = predict_with_embedding(
        data["minilm"][train_indices], data["minilm"][new_indices], train_gain
    )
    mpnet_scores = predict_with_embedding(
        data["mpnet"][train_indices], data["mpnet"][new_indices], train_gain
    )

    # 3. Trộn baseline theo trọng số đã chốt.
    baseline_scores = (
        0.4 * lexical_scores + 0.5 * minilm_scores + 0.1 * mpnet_scores
    )
    predictions = {"baseline": baseline_scores}

    # 4. Tính thêm SPECTER2 khi rule yêu cầu; dùng chung kernel giữa các cấu hình.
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
