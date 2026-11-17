# Error analysis

- **Phụ trách:** thành viên itemset/clustering và error analysis, phối hợp với người metric/validation.
- **Mục đích:** diễn giải lỗi chọn/bỏ bài và ranking của model đã chốt bằng bằng chứng OOF.
- **Input dự kiến:** `runs/specter2_title_focus_round19/oof.csv`, `train.csv`; các bảng `oof_error_examples.csv`, `selection_by_label.csv`, `oof_venue_metrics.csv` trong `runs/report_assets_0_67610/` (chỉ đọc).
- **Output dự kiến:** notebook/script, bảng và diễn giải lỗi mới trong thư mục này, ghi rõ fold và nguồn dữ liệu.
- **Trạng thái:** chưa có implementation chính thức trong khu vực này. Ví dụ lỗi và bảng chẩn đoán đã có là đầu vào bàn giao, cần thành viên kiểm tra và diễn giải.

Đọc [phần model](../../doc/04_BAO_CAO_MODEL.md) và [bàn giao nhóm](../../doc/05_BAN_GIAO_NHOM.md). Không suy hidden test labels hoặc membership từ Public score; không ghi đè OOF hay kết quả lịch sử.
