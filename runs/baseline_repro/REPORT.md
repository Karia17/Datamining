# Đối chiếu baseline — 2026-11-13

**Chưa tái lập chính xác kết quả lịch sử. Baseline trên máy hiện tại chạy lặp ổn định.**

| Kiểm tra | Kết quả |
|---|---|
| Python / ONNX Runtime | 3.12.10 / 1.23.2, Windows 11, Intel Family 6 Model 170 |
| Dependencies | Cài đúng requirements.txt; pip check thành công; environment.txt lưu dependency đầy đủ |
| SHA-256 train/test | Khớp results/run_manifest.json |
| Outer và inner fold manifests | Khớp hoàn toàn results/fold_manifest.json |
| S mean lịch sử | 0.6472549303064479 |
| S mean chạy lại | 0.6469704980297439 |
| Chênh lệch | −0.0002844322767040 |
| Hash cache MiniLM/MPNet | Cả hai khác evidence_manifest.json lịch sử |
| Lặp encode trên cùng máy | Sai lệch phần tử lớn nhất = 0 cho cả hai encoder |
| Lặp baseline trên cùng máy | S = 0.646970498029744; submission khớp byte |
| Số bài test được chọn | Lịch sử 305; lần chạy mới 306 |
| ID thay đổi trạng thái chọn | 1910, 849, 2420 |
| Sai lệch priority lớn nhất, cùng được chọn | 0.12941037035000047 |
| Sai lệch priority lớn nhất toàn bộ | 4.28578895914, bao gồm việc qua ngưỡng chọn/loại |

`verification.json` lưu hash và đối chiếu số học; `audit.json` lưu kiểm tra chạy lặp.
Không có cache embedding lịch sử để so trực tiếp từng phần tử. Khác biệt số học ONNX lượng tử hóa
giữa nền tảng/CPU là giả thuyết phù hợp với dấu hiệu hiện có, chưa được chứng minh là nguyên nhân duy nhất.
Không điều chỉnh ngưỡng để ép khớp submission lịch sử.

Giữ nguyên `results/submission_retained.csv` là bản Public 0.65785. Không suy ra điểm Kaggle
của submission mới; chưa nộp Kaggle. Khi thử nhánh mới, báo cả mốc lịch sử và so theo từng fold
với baseline được fit trong cùng môi trường/cùng split.

## Phân tích lỗi ngoài fold

Baseline chọn nhầm 279/903 bài Label 1. Bỏ sót 365 bài đáng đọc:
217 Label 2, 110 Label 3, 32 Label 4 và 6 Label 5.
LICS có 152 bài đáng đọc bị bỏ sót, CAV có 126; đây là số lượng, chưa chuẩn hóa theo tỷ lệ nhãn.
Chi tiết trong `error_by_label.csv`, `error_by_venue.csv` và `oof_error_examples.csv`.

Giả thuyết cho đợt tiếp: abstract bổ sung thông tin mà tiêu đề ngắn thiếu, giúp giảm bỏ sót
và phân biệt bài Label 1. Chưa có kết quả SPECTER2 đầy đủ để xác nhận.
Đánh giá bằng hai nhánh có cùng mô hình/grid và một đối chiếu giữ nguyên rule từ title-only.

## Lệnh đã chạy

```powershell
.\.venv\Scripts\python.exe prepare_embeddings.py --cache cache
.\.venv\Scripts\python.exe advanced_search.py --train train.csv --test test_clean.csv --cache cache --out runs/baseline_repro
.\.venv\Scripts\python.exe verify_baseline.py
.\.venv\Scripts\python.exe audit_baseline.py
```

## Tiếp theo

Người dùng chạy `SPECTER2_Colab.ipynb` với `specter2_colab_input.zip`.
Nhận cache, kiểm tra hash/ID/split và chạy `evaluate_specter2.py` trên folds cố định;
chọn cấu hình bằng inner CV. Chạy thêm seed 20261113 và replay cấu hình khi vượt 0.66600.
Chưa đạt mục tiêu; trạng thái hiện tại là chờ cache GPU từ Colab.
