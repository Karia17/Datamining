# Phần model để nhóm tích hợp độc lập

Gói này cung cấp model cuối title-only đã chốt. Nó nhận dữ liệu đã tiền xử lý và trả điểm priority. Các thành viên tự thực hiện đọc file, cleaning, tạo/nạp embedding, chia fold, evaluation và lưu CSV ở code riêng.

Đây là gói kỹ thuật của phần model, không phải xác nhận đóng góp cá nhân của bất kỳ thành viên nào.

Bản cập nhật ngày 17/11/2026 đã đồng bộ `pipeline.py` với `model/pipeline.py` trong repo, gồm comment và các bước giải thích dễ đọc. API và cấu hình model giữ nguyên.

Đọc `model.py` trước để hiểu đầu vào, cấu hình và cách gọi; sau đó đọc `pipeline.py` để hiểu từng nhánh dự đoán. `__init__.py` chỉ cung cấp hàm import, `requirements.txt` liệt kê thư viện cần cài.

## 1. Cài và import

Dùng Python 3.12. Giải nén `model_only.zip` tại gốc project của nhóm để có thư mục `model_only/`, rồi cài dependency:

```powershell
python -m pip install -r model_only/requirements.txt
```

```python
from model_only import fit_predict
```

Gói không phụ thuộc `run_model.py`, `config/`, `runs/`, hash hoặc các file bên ngoài thư mục này. Nó không chứa dữ liệu, cache hay API key. Encoder không chạy trong gói; thành viên tiền xử lý phải cung cấp embedding.

## 2. Đầu vào và đầu ra

```python
priorities = fit_predict(train_data, train_labels, data_to_predict)
```

`train_data` và `data_to_predict` đều là dictionary với các khóa sau. `n` là số bài của phần tương ứng, có thể khác nhau giữa hai dictionary:

| Khóa | Kiểu/shape | Yêu cầu |
|---|---|---|
| `titles` | List/Series gồm n chuỗi | Tiêu đề đã làm sạch; cùng thứ tự các hàng embedding |
| `minilm` | NumPy `(n, 384)` | Embedding title-only MiniLM đúng encoder/revision và cách chuẩn bị |
| `mpnet` | NumPy `(n, 768)` | Embedding title-only MPNet đúng encoder/revision và cách chuẩn bị |
| `specter` | NumPy `(n, 1536)` | 768 chiều proximity trước, 768 chiều regression sau |

`train_labels` là mảng/Series n nhãn gốc 1–5 đúng thứ tự train, không truyền gain. Không cần và không truyền nhãn validation/test vào model.

Kết quả là NumPy array `(n_predict,)`, gồm priority không âm. Hàng thứ i tương ứng bài thứ i của `data_to_predict`; bên gọi giữ ID và ghép CSV nếu cần.

Để tái lập model đã chốt: cleaning dùng HTML unescape và chuẩn hóa khoảng trắng; NFC không làm đổi tiêu đề trong bộ hiện tại. MiniLM/MPNet dùng đúng cache đã chuẩn bị. SPECTER2 phải chuyển float64 và chuẩn hóa L2 **riêng từng vector 768 chiều của mỗi adapter**, rồi ghép ngang. Không chuẩn hóa L2 chung cả vector 1536 chiều. Ghép cache theo ID/split trước khi cắt train/validation/test; không dựa vào thứ tự shard ZIP.

## 3. Ví dụ tích hợp

Giả sử thành viên tiền xử lý đã cung cấp `titles`, `minilm_vectors`, `mpnet_vectors`, `specter_vectors` và người validation đã cung cấp `fit_indices`, `valid_indices`:

```python
import numpy as np
from model_only import fit_predict

titles = np.asarray(titles)
train_data = {
    "titles": titles[fit_indices],
    "minilm": minilm_vectors[fit_indices],
    "mpnet": mpnet_vectors[fit_indices],
    "specter": specter_vectors[fit_indices],
}
validation_data = {
    "titles": titles[valid_indices],
    "minilm": minilm_vectors[valid_indices],
    "mpnet": mpnet_vectors[valid_indices],
    "specter": specter_vectors[valid_indices],
}
priorities = fit_predict(train_data, labels[fit_indices], validation_data)

# Thành viên evaluation tự chấm bằng nhãn validation và ID tương ứng.
# metrics = evaluate(labels[valid_indices], priorities, ids[valid_indices])
```

Để tạo dự đoán test, dùng toàn bộ train làm `train_data` và test làm `data_to_predict`. Mỗi lần gọi hàm sẽ fit mới; không cần giữ model của fold trước.

TF-IDF vẫn được fit bên trong model trên train của lần gọi để tránh học vocabulary/IDF từ validation/test. Phần tiền xử lý chỉ cần cung cấp tiêu đề sạch cho nhánh này. Không chuẩn hóa embedding bằng thống kê học từ toàn bộ train+validation/test.

## 4. Model và phạm vi đánh giá

`pipeline.py` là bản sao code thuật toán trong repo tại thời điểm đóng gói. `model.py` chỉ ghép đầu vào và gọi cấu hình cố định: Ridge + hai SVR MiniLM/MPNet tạo baseline theo trọng số 0.4/0.5/0.1; SPECTER2 dùng trung bình hai RBF kernel, SVR C=3, epsilon=0.01, worthwhile bonus=0.5. Điểm cuối trộn 0.5 baseline + 0.5 SPECTER2, ngưỡng -0.3 rồi sigmoid.

Nhóm có thể tự chia grouped folds và chấm Q/R/S. Chạy cấu hình cố định này trên các fold mới là đánh giá model cố định; nó không tái hiện toàn bộ nested CV lịch sử vốn chọn tham số/rule riêng trong từng outer fold. Cấu hình cuối đã được chọn từ development CV, không gọi các fold đã dùng là untouched holdout.

Sửa cleaning, encoder, thứ tự vector, chuẩn hóa hay cách chia fold có thể làm đổi kết quả. Public 0.67610 do người dùng báo bằng ảnh cho bản CSV chốt; không phải điểm đảm bảo cho mọi pipeline tích hợp.
