# CO3029 · Đồ án Khai phá dữ liệu

Model dự đoán mức ưu tiên đọc bài báo từ tiêu đề. `priority = 0` nghĩa là bỏ qua, điểm dương cao hơn được đọc trước. Model đã chốt ngày 13/11/2026 với Kaggle Public **0.67610** do người dùng báo qua ảnh. Xem [REPORT.md](REPORT.md) để lấy phương pháp, kết quả và nguồn cho report nhóm.

## Chạy trên Windows

Từ thư mục gốc repo, dùng Python 3.12. Dữ liệu và bốn file cache embedding đã có trong nhánh này.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run_model.py verify
.\.venv\Scripts\python.exe run_model.py test
.\.venv\Scripts\python.exe run_model.py predict --out runs/local_predict
```

Trên Linux hoặc macOS, dùng `python3.12 -m venv .venv` và thay đường dẫn executable bằng `./.venv/bin/python`. Dự đoán mặc định yêu cầu CSV khớp byte. Nếu nền tảng khác tạo sai số số học nhỏ, `predict --allow-numerical-match` chấp nhận sai số tuyệt đối tối đa `1e-10` khi ID, quyết định chọn/bỏ và thứ tự đọc đều khớp.

`predict` fit trên toàn train và ghi `submission.csv` cùng kết quả kiểm chứng. Bản chốt có **596 ID**, trong đó **336** priority dương và **260** bằng 0. Nếu cần chạy lại validation hoặc xuất bảng từ OOF:

```powershell
.\.venv\Scripts\python.exe run_model.py replay --seed 20261111 --out runs/local_replay_primary
.\.venv\Scripts\python.exe run_model.py replay --seed 20261113 --out runs/local_replay_secondary
.\.venv\Scripts\python.exe run_model.py report-assets --out runs/local_report_assets
```

Chọn thư mục `runs/local_*` mới mỗi lần. Replay dùng folds và rule đã lưu, kiểm tra scores, OOF và submission theo SHA-256. Dự đoán mới và bảng tạo lại nằm trong các thư mục output riêng.

## Đọc và làm phần của nhóm

| Phần | Bắt đầu ở đâu |
|---|---|
| Model (2 người) | [model/pipeline.py](model/pipeline.py) chứa thuật toán. Đọc [model/data.py](model/data.py) để hiểu cách nạp dữ liệu và [model/workflows.py](model/workflows.py) để theo dõi predict/replay. Cấu hình chốt ở [final_model.json](config/final_model.json). |
| EDA | [Train](train.csv), [test](test_clean.csv) và [bảng phân tích](runs/report_assets_0_67610). Từ đó làm missingness, phân bố nhãn/năm/venue, trùng tiêu đề và khác biệt train–test. |
| Itemset/clustering và phân tích lỗi | Dùng hai CSV cho khám phá. Dùng [OOF seed chính](runs/specter2_title_focus_round19/oof.csv), cột `inner_selected`, và [bảng ví dụ lỗi](runs/report_assets_0_67610/oof_error_examples.csv) để phân tích chọn sai và bỏ sót. |
| Metric/validation/repo | [model/evaluation.py](model/evaluation.py), [mã kiểm chứng](scripts/validation), [điểm từng fold](runs/report_assets_0_67610/fold_scores.csv) và [so sánh baseline](runs/report_assets_0_67610/local_comparison.csv). Kiểm tra lại bằng `verify` và `replay`. |

Đọc `id` dưới dạng chuỗi khi ghép dữ liệu. Hai CSV có `id`, `title`, `venue`, `year`, `authors`, `doi`. Train có thêm `Label` từ 1 đến 5. Nhóm tự điền tên, MSSV và đóng góp thực tế khi ghép report.

[CSV chốt](submissions/submission_next_067_20261113.csv) · [Bằng chứng Public](runs/kaggle_public_0_67610/feedback.json) · [Lịch sử phát triển](https://github.com/Karia17/Datamining_codex/tree/refactor/repo-by-task-20261117)
