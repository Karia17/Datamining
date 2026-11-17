# Kiểm chứng bản code dễ đọc

Phương pháp, tham số, cache và bản submission đã chốt được giữ nguyên. Code chạy chính mới nằm trong `model/`; `run_model.py` điều phối lệnh. Các module gốc ở root dùng làm đối chứng.

## Kết quả được chấp nhận

- [refit_final/verification.json](refit_final/verification.json): fit lại toàn train, CSV khớp byte với bản đã chốt.
- [replay_primary_verified/replay_verification.json](replay_primary_verified/replay_verification.json): seed 20261111, scores/OOF/CSV khớp byte.
- [replay_secondary_verified/replay_verification.json](replay_secondary_verified/replay_verification.json): seed 20261113, scores/OOF/CSV khớp byte.
- [tests.json](tests.json): 30 test qua, gồm đối chiếu 18 cấu hình SVR, metric, inner selection, cache alignment và chống dùng nhãn validation.
- [validation.json](validation.json): tổng hợp kiểm tra và hash code hiện hành. Cả 8 bảng CSV phục vụ report giống bản trước khi viết lại.
- [source_snapshot](source_snapshot/): nguồn tại thời điểm bàn giao. [run_model_before.py](run_model_before.py) là runner trước khi tách code.

Không có tìm kiếm tham số, encoder mới hay lần nộp Kaggle mới. Refit mới khoảng 6,76 giây trên máy hiện tại, với cache có sẵn; không bao gồm verify, encoder hoặc search.

## Các kết quả trung gian

`refit/`, `replay_primary/` và `replay_secondary/` là lần đối chiếu chưa qua do sai khác số học ở RBF kernel, không dùng làm bản bàn giao. Đã sửa bằng cách giữ hai mảng riêng ở hai đối số kernel như code gốc, không nới dung sai hoặc sửa CSV thủ công.

`refit_verified/` đã có CSV đúng nhưng lệnh gặp lỗi hiển thị Unicode trên console Windows. CLI hiện dùng UTF-8 và lần chạy `refit_final/` đã hoàn tất thành công.

Tài liệu học: [HUONG_DAN_DOC_CODE.md](../../doc/HUONG_DAN_DOC_CODE.md).
