# File nộp thử Kaggle — 13/11/2026

**File cần upload: submission_best_20261113.csv**

| Quy trình | S seed 20261111 | S seed 20261113 |
|---|---:|---:|
| Vòng 12 | 0.653069377 | 0.651774875 |
| Vòng 13: tinh chỉnh tỷ trọng/ngưỡng | 0.651594577 | 0.652666757 |

Giữ vòng 12 vì vòng 13 không cải thiện trên cả hai seed.
Tiêu chí này được lưu trong selection_plan.json trước khi chạy vòng 13. Tham số/ngưỡng mỗi fold và lần fit cuối chọn bằng inner CV.
CSV đã kiểm tra: 596 ID đúng thứ tự, 324 priority dương, 272 priority bằng 0; không có NaN/Inf hoặc giá trị âm.
Q/R/S được tính lại từ OOF và khớp kết quả lưu. Replay cấu hình được chọn khớp byte ở fold_scores.csv, oof.csv và submission_candidate.csv.
Chưa nộp Kaggle; chưa biết điểm thực tế. Mục tiêu local >0.66600 được xét riêng với điểm Public.

## Nguồn dữ liệu
Hai cache SPECTER2 đã có được giữ nguyên; không dùng snapshot abstract mới 1.786 bài trong lần này. Encoder đóng băng; chỉ học nhãn train.
Metadata test chỉ dùng mã hóa văn bản từng bài và ghép ID, không fit thống kê trên test. Nguồn ngoài và SHA-256 lưu trong decision.json.

## Cách dùng
Trên trang cuộc thi Kaggle, chọn Submit Predictions, upload submission_best_20261113.csv và gửi. Sau khi Kaggle chấm xong, lưu điểm Public cùng file này để so sánh; không suy nhãn hoặc Public/Private membership từ điểm.

SHA-256: ac403f88e3746b66f9aff02d26687320f01228eb57e1093e1b71a658b89eaab9
