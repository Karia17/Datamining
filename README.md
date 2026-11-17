# CO3029 — Đồ án Khai phá dữ liệu

Model đã chốt ngày 13/11/2026 để làm báo cáo nhóm. Public **0.67610** do người dùng báo bằng ảnh; chưa kiểm tra bytes trên Kaggle. CV phát triển đạt **0.6537722484 / 0.6522262989**; mục tiêu local cũ >0.66600 chưa đạt và đã dừng tối ưu.

Bài toán: học sở thích đọc bài từ nhãn train 1–5, tạo `priority` cho test. Điểm 0 nghĩa là không đề xuất; điểm dương lớn hơn được đọc trước. Model cuối title-only: baseline TF-IDF/Ridge + MiniLM/MPNet/SVR kết hợp SPECTER2/SVR.

## Bắt đầu đọc

Mở [doc/README.md](doc/README.md) để chọn tài liệu theo nhu cầu:

| Tài liệu | Nội dung |
|---|---|
| [01. Tổng quan](doc/01_TONG_QUAN_DU_AN.md) | Bài toán, các nhánh model, thư mục và bằng chứng |
| [02. Đọc code](doc/02_HUONG_DAN_DOC_CODE.md) | Luồng dữ liệu, TF-IDF/embedding, kernel và priority |
| [03. Hướng dẫn chạy](doc/03_HUONG_DAN_CHAY.md) | Môi trường, file cần có và lệnh tái lập |
| [04. Báo cáo model](doc/04_BAO_CAO_MODEL.md) | Phương pháp, tham số, Q/R/S, kết quả và nguồn |
| [05. Bàn giao nhóm](doc/05_BAN_GIAO_NHOM.md) | Phân công, phần còn thiếu và dàn ý report |

## Kiểm tra nhanh

Chạy từ gốc project bằng Python 3.12 trong `.venv`:

```powershell
.\.venv\Scripts\python.exe run_model.py verify
.\.venv\Scripts\python.exe run_model.py test
```

Predict/replay và xuất bảng dùng output mới trong `runs/`; xem file `03`. Cấu hình chuẩn ở [config/final_model.json](config/final_model.json), CSV chốt ở [submissions/submission_next_067_20261113.csv](submissions/submission_next_067_20261113.csv).

## Khu vực làm việc

Code model ở [model/](model/). Người metric đọc `model/evaluation.py` cùng [scripts/validation/](scripts/validation/). Các phần [EDA](analysis/eda/README.md), [itemset/clustering](analysis/patterns_clustering/README.md), [phân tích lỗi](analysis/error_analysis/README.md) mới có README bàn giao, cần thành viên triển khai và xác nhận đóng góp.

Hai ZIP SPECTER2 và hai `.npy` baseline ở `cache/`. Năm module model gốc, cache bytes, config, `results/`, các run hoàn tất và submissions giữ nguyên để đối chiếu. Cache lớn bị Git ignore cần chuyển riêng khi bàn giao; không đưa `.secrets/` hoặc API key vào Git/gói nhóm.
