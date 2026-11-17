# 02. Hướng dẫn đọc code

[Danh mục tài liệu](README.md) · [Tiếp theo: chạy model](03_HUONG_DAN_CHAY.md)

Tài liệu này giải thích code đang dùng trong `model/`. Tham số và số liệu viết report nằm trong [báo cáo model](04_BAO_CAO_MODEL.md).

## 1. Thứ tự đọc

| Bước | File/hàm | Câu hỏi cần trả lời |
|---|---|---|
| 1 | [data.py](../model/data.py): `load_data` | Dữ liệu và vector được nạp theo thứ tự nào? |
| 2 | [pipeline.py](../model/pipeline.py): `predict_components` | Có những nhánh dự đoán nào? |
| 3 | Cùng file: `predict_with_tfidf`, `predict_with_embedding` | Model học từ đặc trưng thế nào? |
| 4 | Cùng file: `make_specter_kernels`, `predict_with_specter` | Hai adapter được kết hợp thế nào? |
| 5 | Cùng file: `standardize_predictions`, `make_priorities` | Điểm được chuẩn hóa, trộn và áp ngưỡng ra sao? |
| 6 | [workflows.py](../model/workflows.py), [run_model.py](../run_model.py) | Một lệnh gọi các hàm theo thứ tự nào? |
| 7 | [evaluation.py](../model/evaluation.py) | Q/R/S được tính thế nào? |

## 2. Nạp dữ liệu: `load_data`

Hàm đọc hai CSV, nối train trước/test sau, làm sạch tiêu đề rồi gom vào dictionary `data`:

| Khóa | Kiểu/kích thước | Nội dung |
|---|---|---|
| `train`, `test` | DataFrame | Bảng gốc, ID dạng chuỗi |
| `titles` | Series, 3.090 dòng | Tiêu đề đã làm sạch |
| `labels` | Mảng `(3090,)` | Nhãn train; test là NaN |
| `minilm` | `(3090, 384)` | Embedding MiniLM |
| `mpnet` | `(3090, 768)` | Embedding MPNet |
| `specter` | `(3090, 1536)` | Ghép ngang proximity/regression |

`clean_title()` hiện dùng HTML unescape và gộp khoảng trắng. Code gốc có thêm Unicode NFC; kiểm tra trên 3.090 tiêu đề hiện tại cho thấy NFC không làm đổi tiêu đề nào.

`load_specter_cache()` chỉ lấy `title_only`, ghép theo `(split, id)`, chuyển float64 và chuẩn hóa L2 từng hàng. Hai `.npy` baseline được đọc nguyên thứ tự train/test đã lưu. Cache trong `cache/` giúp tránh chạy lại encoder mỗi lần refit.

Theo yêu cầu đơn giản hóa, `model/data.py` không còn assert, kiểm tra hash/provenance hay encoder lock. Công cụ `verify` riêng vẫn kiểm tra hash toàn bộ dữ liệu, ZIP/NPY, module gốc và bằng chứng. Predict/replay gọi verify trước khi chạy.

## 3. Chỉ số hàng và dữ liệu cần dự đoán

`train_indices` là vị trí các hàng dùng để học. `new_indices` là vị trí các hàng validation/test cần dự đoán. Đây là chỉ số hàng, không phải ID bài báo.

```python
train_titles = data["titles"].iloc[train_indices]
titles_to_predict = data["titles"].iloc[new_indices]
```

Model chỉ đọc nhãn tại `train_indices`. Nhãn NaN của test không được dùng để học.

## 4. Các nhánh dự đoán

### TF-IDF + Ridge

TF-IDF từ dùng unigram, giữ token một ký tự qua `token_pattern=r"(?u)\b\w+\b"`. TF-IDF ký tự dùng `char_wb` với cụm dài 3–5 ký tự.

```python
train_word = word_vectorizer.fit_transform(train_titles)
word_features_to_predict = word_vectorizer.transform(titles_to_predict)
```

`fit_transform` học vocabulary/IDF trên train; `transform` chỉ áp dụng những gì đã học. Hai nhóm đặc trưng được ghép ngang bằng `sparse.hstack(..., format="csr")`. CSR lưu ma trận thưa, tránh lưu rất nhiều số 0.

Ridge học `train_gain = (Label - 1) / 4`: nhãn 1–5 thành 0, 0.25, 0.5, 0.75, 1. Điểm dự đoán train làm mốc chuẩn hóa, còn điểm validation/test là đầu ra cần sử dụng.

### MiniLM/MPNet + SVR

Hai encoder pretrained tạo vector tiêu đề và được giữ cố định. Mỗi bộ vector đi qua một SVR riêng học từ gain. SVR dùng RBF kernel để mô hình hóa quan hệ phi tuyến. `C` điều chỉnh mức phạt sai lệch, `epsilon` là khoảng sai lệch nhỏ không bị phạt, `gamma` điều khiển độ giảm tương đồng theo khoảng cách.

### SPECTER2 + SVR

`make_specter_kernels()` tách 768 chiều proximity và 768 chiều regression. Với mỗi adapter, lấy vector train và vector cần dự đoán, tính gamma từ train rồi tạo:

| Ma trận | Kích thước | Ý nghĩa |
|---|---|---|
| Train–train | `n_train × n_train` | Mỗi bài train giống từng bài train đến mức nào |
| Dự đoán–train | `n_predict × n_train` | Mỗi bài cần dự đoán giống từng bài train đến mức nào |

Lấy trung bình kernel hai adapter trước khi fit **một SVR**. `kernel="precomputed"` nghĩa là SVR nhận ma trận kernel đã tính. `train_vec.copy()` giữ cách xử lý số học của code gốc để tái lập chính xác.

Target SPECTER2 bổ sung bonus cho bài worthwhile (`gain > 0`); công thức và cấu hình cuối ở [file 04](04_BAO_CAO_MODEL.md).

## 5. Chuẩn hóa và tạo priority

Dùng mean/std từ **dự đoán train của chính model vừa fit**:

```text
z = (prediction - mean(train_predictions)) / max(std(train_predictions), 1e-12)
baseline = 0.4*z_ridge + 0.5*z_minilm + 0.1*z_mpnet
score = 0.5*baseline + 0.5*z_specter
priority = 0 nếu score < -0.3; ngược lại bằng 10*sigmoid(score)
```

Chuẩn hóa điểm regression khác L2-normalize embedding. Priority là điểm xếp hạng, không phải nhãn 1–5 hay xác suất đã được hiệu chuẩn.

## 6. Đọc cấu hình và lưu CSV

[final_model.json](../config/final_model.json) chỉ tới run đã chốt. `title_only:6` là phần tử thứ 7 trong `grid`, vì Python đếm từ 0. `settings_for_rules()` tra C/epsilon/bonus tương ứng; baseline có cấu hình riêng trong pipeline.

`save_submission()` ghi `id,priority`, không ghi index pandas, dùng `float_format="%.12g"` và xuống dòng `\n`. Hàm chỉ ghi điểm nhận được, không tính lại dự đoán.

## 7. Đánh giá và luồng chạy

Train fold dùng để fit; inner validation chọn tham số/rule; outer validation chấm phương án đã chọn. OOF là dự đoán cho mỗi bài train từ model không học bài đó. Các folds đã được xem qua nhiều vòng phát triển nên không phải untouched holdout.

`calculate_metrics()` chọn priority dương, xếp priority giảm dần và ID chuỗi tăng dần khi hòa điểm. Q là gain trung bình với trọng số `1/log2(rank+1)` (rank từ 1); R là tỷ lệ bài worthwhile được chọn; S là trung bình điều hòa Q/R. Chấm từng fold rồi lấy mean S.

`select_rule()` ở [scripts/history/rule_selection.py](../scripts/history/rule_selection.py) giữ phép chọn rule trong inner CV lịch sử. Predict/replay hiện dùng rule đã lưu, không search mới.

`workflows.py` chỉ điều phối predict/replay. Chi tiết so CSV, hash, môi trường và ghi bằng chứng ở [scripts/validation/workflow_checks.py](../scripts/validation/workflow_checks.py); người học model có thể đọc phần này sau.

```text
run_model.py
  -> workflows.predict()
     -> verify dữ liệu/cache/phiên bản
     -> load_data() và đọc rule đã lưu
     -> predict_components(): TF-IDF, MiniLM, MPNet, SPECTER2
     -> make_priorities()
     -> save_submission() và đối chiếu hash CSV
```

Lệnh `predict` vẫn fit toàn train vì repo không lưu estimator đã fit bằng pickle. Khi debug, chọn Python trong `.venv`, đặt breakpoint tại `predict_components()` trong workflow và dùng output mới theo [hướng dẫn chạy](03_HUONG_DAN_CHAY.md).
