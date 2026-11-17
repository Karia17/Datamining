# Hướng dẫn đọc code model CO3029

Tài liệu này dành cho người đã biết Python cơ bản và khái niệm train/test, nhưng chưa quen một repo Machine Learning có nhiều thử nghiệm. Bạn có thể bắt đầu với một hàm và lần theo dữ liệu, không cần đọc toàn bộ repo ngay.

## 1. Trước hết: model đang giải quyết việc gì?

Mỗi dòng là một bài báo. Input chính của model cuối là **tiêu đề**. Train có nhãn 1–5 cho biết người nghiên cứu muốn đọc bài đó ở mức nào. Test chưa có nhãn.

Model học từ train và tạo một số priority cho mỗi bài test:

- `priority = 0`: không đề xuất đọc.
- `priority > 0`: đề xuất đọc; số lớn hơn thì đọc trước.

Nhóm có nhiều file vì đã thử nhiều cách. Bản đã chốt Public 0.67610 chỉ dùng một pipeline. Sau lượt viết lại này, pipeline chạy chính nằm trong `model/`; năm file model cũ ở gốc là nguồn đối chiếu lịch sử.

## 2. Thứ tự đọc đề xuất

| Bước | Đọc gì? | Sau khi đọc, bạn nên trả lời được |
|---|---|---|
| 1 | `model/pipeline.py`: `make_priorities` | Từ điểm model thành priority như thế nào? |
| 2 | Cùng file: `predict_components` | Model cuối có những nhánh nào, trọng số bao nhiêu? |
| 3 | `predict_with_tfidf`, `predict_with_embedding` | Từ tiêu đề/vector thành dự đoán ra sao? |
| 4 | `make_specter_kernels`, `predict_with_specter` | Hai adapter được kết hợp ở bước nào? Target khác baseline thế nào? |
| 5 | `model/workflows.py`: `predict` | Đọc dữ liệu, lấy cấu hình, fit và xuất file theo thứ tự nào? |
| 6 | `model/evaluation.py` | Q/R/S và inner CV chọn quy tắc như thế nào? |
| 7 | `model/data.py` | Vector được ghép với bài báo nào, kiểm tra cache ra sao? |
| 8 | `run_model.py` | Lệnh terminal gọi vào hàm nào? |

Vòng đọc đầu chỉ cần bước 1–5. `scripts/validation/project_support.py` là kiểm tra hash, phiên bản và bảng report; có thể đọc sau. Các thí nghiệm trong `scripts/experiments/` dùng khi muốn tìm hiểu lịch sử chọn phương pháp.

## 3. Phân biệt các loại dữ liệu

| Biến | Kiểu/shape thường gặp | Ý nghĩa |
|---|---|---|
| `train`, `test` | pandas DataFrame | Bảng bài báo |
| `titles` | pandas Series, 3.090 dòng | Tiêu đề train trước, test sau |
| `labels` | NumPy array `(3090,)` | 2.494 nhãn train; phần test là NaN |
| `minilm` | `(3090, 384)` | Mỗi bài một vector MiniLM |
| `mpnet` | `(3090, 768)` | Mỗi bài một vector MPNet |
| `specter` | `(3090, 1536)` | Ghép 768 chiều proximity và 768 chiều regression |
| `train_indices` | Array số nguyên | Vị trí các dòng được dùng để học |
| `new_indices` | Array số nguyên | Vị trí các dòng cần dự đoán |
| `train_kernel` | `(n_train, n_train)` | Độ tương đồng giữa các bài train |
| `new_kernel` | `(n_new, n_train)` | Độ tương đồng bài cần dự đoán với train |
| `predictions` | dict tên nhánh → array | Điểm đã chuẩn hóa của từng nhánh |
| `rule` | dict | Nhánh SPECTER2 nào, weight và threshold nào |

Ví dụ `vectors[train_indices]` chỉ lấy vector của các dòng train. Chỉ số hàng không phải ID bài báo. Loader đã dùng `(split,id)` để đặt mọi vector vào đúng hàng trước khi model chạy.

`data["labels"]` chứa NaN ở test để giữ cùng thứ tự với embeddings. Hàm fit chỉ đọc `labels[train_indices]`. Đây không phải cách bổ sung nhãn giả cho test.

## 4. Từ nhãn thành giá trị cần dự đoán

Baseline đổi nhãn bằng `gain = (Label - 1) / 4`:

| Label | Gain | Target của SPECTER2 cuối, bonus=0.5 |
|---:|---:|---:|
| 1 | 0 | 0 |
| 2 | 0.25 | 0.5 |
| 3 | 0.5 | 0.666667 |
| 4 | 0.75 | 0.833333 |
| 5 | 1 | 1 |

SVR SPECTER2 dùng `target = (gain + bonus * (gain > 0)) / (1 + bonus)`. Biểu thức `(gain > 0)` trả True/False; khi tính số tương ứng 1/0. Mục đích là tăng trọng tâm vào phân biệt bài muốn đọc (Label 2–5), vì recall cũng quan tâm việc có bỏ sót những bài này hay không.

Model đang làm **regression**: dự đoán giá trị số từ nhãn train. Target này không phải xác suất đã được hiệu chuẩn và không phải công thức metric S.

## 5. Ba cách biến tiêu đề thành tín hiệu

### TF-IDF + Ridge

TF-IDF biến văn bản thành các cột số thể hiện từ/ngữ ký tự. Vectorizer từ dùng unigrams; vectorizer ký tự dùng các đoạn 3–5 ký tự. `sparse.hstack` ghép các cột của hai biểu diễn.

- `fit_transform(train_titles)`: học từ vựng/IDF từ train rồi biến đổi train.
- `transform(new_titles)`: biến đổi dữ liệu mới bằng từ vựng/IDF đã học.
- `model.fit(train_features, train_gain)`: học quan hệ giữa đặc trưng và gain.
- `model.predict(new_features)`: dự đoán gain cho bài mới.

Ridge là hồi quy tuyến tính có regularization để hạn chế hệ số quá lớn. `alpha=12` là độ regularization đã chọn cho baseline.

### MiniLM/MPNet + SVR

Embedding là vector số do encoder pretrained tạo từ tiêu đề. Đã có vector trong cache, nên lúc chạy local chỉ đọc `.npy`; không huấn luyện lại encoder.

SVR học từ vector và gain. RBF kernel cho phép model sử dụng quan hệ phi tuyến. `C` điều chỉnh mức phạt sai lệch; `epsilon` tạo khoảng sai lệch nhỏ không bị phạt trong epsilon-insensitive loss. `gamma` điều khiển độ giảm tương đồng khi hai vector xa nhau.

### Hai adapter SPECTER2 + SVR

Cùng tiêu đề được mã hóa qua hai adapter. Code tính riêng hai ma trận RBF kernel rồi lấy trung bình:

```text
K = (K_proximity + K_regression) / 2
```

Sau đó fit **một SVR** trên K. `kernel="precomputed"` nghĩa là sklearn nhận ma trận tương đồng đã tính, thay vì tự nhận vector để tính kernel.

Chỗ `reference_vectors = train_vectors.copy()` giữ đúng cách tính số học của bản gốc. Không đổi công thức kernel. Nếu đưa cùng một object vào cả hai đối số, sklearn có thể xử lý đường chéo khác ở sai số máy; bản viết lại giữ chi tiết này để khớp cả bytes của kết quả.

## 6. Vì sao phải chuẩn hóa rồi trộn?

Dự đoán của các model có thể có độ lớn/độ phân tán khác nhau. Ta dùng:

```text
z_new = (prediction_new - mean(prediction_train)) / std(prediction_train)
```

Mean/std lấy từ **dự đoán trên train của model vừa fit**, không lấy từ test hoặc validation. Đây là chuẩn hóa đầu ra regression, khác với L2-normalize từng vector embedding trong loader.

Quy tắc cuối:

```text
baseline = 0.4 * z_tfidf + 0.5 * z_minilm + 0.1 * z_mpnet
score    = 0.5 * baseline + 0.5 * z_specter
```

Ví dụ minh họa, không phải dự đoán thật: nếu z của bốn nhánh là 0.2, 0.6, -0.1 và 0.5 thì baseline=0.37, score=0.435. Vì score ≥ -0.3, bài được chọn và priority khoảng 6.07. Nếu score < -0.3, priority=0.

`10 * sigmoid(score)` đưa điểm được chọn về 0–10 và giữ thứ tự. Nó không biến output thành nhãn 1–5 hoặc xác suất người đọc thích bài đó.

## 7. Đọc cấu hình mà không bị nhầm

Mở `config/final_model.json` trước. File này chỉ tới nguồn:

```text
runs/specter2_title_focus_round19/final_choices.json
```

`model="title_only:6"` nghĩa là lấy cấu hình thứ 7 (index bắt đầu từ 0) trong `grid` của manifest vòng đó. `settings_for_rules()` đổi mã này thành:

```python
{"kind": "svr_epsilon", "C": 3.0, "worthwhile_bonus": 0.5, "epsilon": 0.01}
```

Weight cuối=0.5, threshold=-0.3. `results/final_choices.json` thuộc baseline lịch sử, không phải cấu hình nộp cuối.

Các fold có thể chọn cấu hình khác index 6. `predict` dùng rule full-train cuối; `replay` dùng rule riêng từng fold từ `choices.json`.

## 8. Train, validation, test và OOF

- **Train fold:** dùng để fit vectorizer/model/thống kê chuẩn hóa.
- **Inner validation:** dùng để so các bộ tham số, trọng số và ngưỡng.
- **Outer validation:** dùng chấm phương án đã chọn trong inner CV.
- **OOF:** mỗi bài train nhận dự đoán từ một model không được học bài đó.
- **Test Kaggle:** 596 bài chưa có nhãn; fit cuối trên toàn train rồi dự đoán.

Năm outer folds giúp đánh giá quy trình chọn model. Seed phụ dùng cách chia khác để khảo sát độ nhạy. Các folds đã được xem nhiều vòng phát triển; không coi là tập kiểm định độc lập hoàn toàn.

`select_rule()` ở `model/evaluation.py` viết rõ phép chọn inner CV: thử từng rule → tính S mỗi inner fold → lấy mean → giữ rule tốt nhất. Hàm đã được đối chiếu với code gốc, nhưng `predict/replay` hiện dùng các rule đã lưu, không chạy tìm tham số mới.

## 9. Đọc metric

Trong `calculate_metrics()`:

1. Bỏ các bài priority=0.
2. Sắp priority giảm dần; hòa điểm thì ID **dạng chuỗi** tăng dần.
3. Q: trung bình gain có trọng số vị trí; bài ở đầu được trọng số cao hơn.
4. R: số bài worthwhile đã chọn / toàn bộ bài worthwhile.
5. S: `2*Q*R/(Q+R)`.

Mean S của 5 folds được tính sau khi chấm riêng từng fold. Không xếp hạng gộp các dự đoán từ 5 model khác nhau để thay thế phép tính đó.

Metric không có title similarity. Public 0.67610 là điểm từ ảnh người dùng cung cấp; máy local không có nhãn ẩn để tự tính lại. CV phát triển vẫn là 0.6537722484 và 0.6522262989.

Người phụ trách metric đọc cả `model/evaluation.py` (metric/chọn rule dùng trong pipeline) và `scripts/validation/` (audit, hash và reproducibility). Các script tổng hợp thử nghiệm cũ ở `scripts/history/`; không gọi các hàm `run()` lịch sử chỉ để kiểm tra imports vì chúng có thể ghi lại artifact cũ. Khu vực EDA/clustering/error analysis của nhóm ở `analysis/`, hiện mới có README hướng dẫn.

## 10. Lần theo một lần chạy thực tế

```powershell
.\.venv\Scripts\python.exe run_model.py predict --out runs/lan_doc_code_1
```

Luồng gọi:

```text
run_model.main()
  -> workflows.predict()
     -> kiểm tra dữ liệu, cache, phiên bản
     -> data.load_data()
     -> lấy final_rule đã lưu
     -> pipeline.predict_components()
        -> predict_with_tfidf()
        -> predict_with_embedding() cho MiniLM
        -> predict_with_embedding() cho MPNet
        -> make_specter_kernels()
        -> predict_with_specter()
     -> pipeline.make_priorities()
     -> data.save_submission()
     -> đối chiếu SHA-256 với bản đã chốt
```

Trong VS Code, đặt breakpoint tại dòng `predictions = predict_components(...)` trong `model/workflows.py`. Khi debug, dùng các đối số `predict --out runs/debug_model_1` và chọn interpreter `.venv/Scripts/python.exe`. Xem `train_indices.shape`, `test_indices.shape`, `settings`, rồi Step Into để đọc từng nhánh. Mỗi lần chạy dùng tên output mới.

`fit` học tham số model; `predict` dùng tham số đã học. Trong lệnh tên `predict` của repo, vẫn có bước fit toàn train vì repo không lưu estimator đã fit riêng bằng pickle.

## 11. Phần nào có thể đọc sau?

| Khu vực | Khi nào cần? |
|---|---|
| `scripts/validation/project_support.py` | Muốn hiểu hash, kiểm tra artifact, xuất bảng report |
| `model/data.py` phần ZIP/provenance | Muốn hiểu tính toàn vẹn và ghép cache |
| 5 module model gốc | Đối chiếu thuật toán hoặc lịch sử thử nghiệm |
| `scripts/experiments/` | Tìm hiểu các phương án không chọn cuối |
| `notebooks/`, `scripts/preparation/` | Tạo lại embedding khi thiếu cache |
| `tests/` | Xem bằng chứng code mới giống code gốc và không dùng nhãn validation |
| `runs/`, `results/` | Tra cấu hình, bảng số, OOF và kết quả lịch sử |

File `run_model.py` giờ chỉ điều phối lệnh. Code thuật toán thực sự đã được viết lại trong `model/pipeline.py`; các hàm này được dùng khi chạy `predict` và `replay`.

## 12. Checklist để tự kiểm tra mức hiểu

- Giải thích được vì sao Label 1 có gain=0 nhưng vẫn có dòng trong CSV.
- Chỉ ra nơi TF-IDF fit trên train và transform validation/test.
- Phân biệt encoder pretrained đóng băng với SVR/Ridge học từ nhãn train.
- Giải thích vì sao SPECTER2 dùng trung bình kernel trước khi fit một SVR.
- Tính được một ví dụ trộn điểm và áp ngưỡng.
- Phân biệt outer/inner CV, OOF và fit toàn train.
- Tìm được đúng final config và phân biệt với baseline lịch sử.
- Nêu được Public, CV và Private là ba khái niệm khác nhau.

Khi giải thích cho nhóm, bắt đầu từ input/output, bốn nhánh dự đoán, phép trộn và ngưỡng. Sau đó mới đi vào các hàm kiểm tra cache và các thí nghiệm trước đây.
