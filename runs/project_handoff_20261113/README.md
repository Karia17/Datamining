# Kiểm tra sau sắp xếp và chốt model

- 52 file được di chuyển, hash trước/sau di chuyển khớp.
- Sau di chuyển có 6 file cập nhật có chủ đích: 1 test đường dẫn notebook, 3 công cụ chuẩn bị notebook/gói Colab, 2 hướng dẫn Colab.
- Năm module model lõi, dữ liệu, hai cache SPECTER2 và CSV đã nộp giữ nguyên bytes.
- Refit toàn train từ cache: CSV khớp byte với bản chốt, khoảng 11,52 giây cho đọc cache + fit + predict.
- Replay 5 outer folds seed chính: scores, OOF và CSV khớp byte, khoảng 47,65 giây.
- 25 test khác nhau đều qua; 45 file Python và 20 code cell Python thông thường compile được.
- Không có Markdown link nội bộ bị hỏng trong tài liệu đang dùng; bản lưu report cũ trong archive giữ nguyên.
- Hai seed đã lưu được audit lại, Q/R/S khớp OOF. Không có thí nghiệm tối ưu mới hay submission mới trong lượt bàn giao.

Nguồn chi tiết: [validation.json](validation.json), [current_verification.json](current_verification.json), [file_moves.json](file_moves.json), [tests.json](tests.json), [static_checks.json](static_checks.json), [refit](refit/verification.json), [replay](replay_primary/replay_verification.json).

Runtime không gồm tạo embedding GPU, cài dependencies hoặc toàn bộ chi phí tìm mô hình. Máy khác chưa được kiểm chứng byte-for-byte. Bản model report ở [doc/MODEL_REPORT.md](../../doc/MODEL_REPORT.md), phân công bàn giao ở [doc/TEAM_HANDOFF.md](../../doc/TEAM_HANDOFF.md).
