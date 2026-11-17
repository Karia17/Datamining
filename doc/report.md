# Báo cáo nhóm — điểm bắt đầu ghép nội dung

**Model đã chốt: Kaggle Public 0.67610.** Đây là trang điều phối report, chưa phải báo cáo hoàn chỉnh để nộp. Bản report cũ mô tả model khác được giữ nguyên tại [archive/report_initial.md](archive/report_initial.md); không dùng số holdout, runtime, CSV/hash hoặc hình thiếu của bản đó như kết quả model cuối.

## Các phần và người phụ trách

| Phần | Trạng thái / đầu vào |
|---|---|
| Thông tin nhóm | Cần tên team, 5 họ tên/MSSV, đóng góp thật, GitHub URL, final commit, submission ID |
| Bài toán và domain | Dùng [Data](Data.md), [Overview — Evaluation](Overview.md), [Knowledge Base](Knowledge_Base.pdf); nói rõ sở thích cá nhân, selection và ranking |
| EDA và insights | Thành viên EDA hoàn thiện từ dữ liệu và [bảng audit](../runs/report_assets_0_67610/) |
| Thiết kế và triển khai model | Có bản nháp [MODEL_REPORT.md](MODEL_REPORT.md), hai người model kiểm tra và ghép |
| Metric và validation | Có code/splits/Q/R/S; người phụ trách viết và kiểm chứng từ [REPRODUCE.md](REPRODUCE.md) |
| Error analysis / clustering hoặc itemset nếu nhóm chọn làm | Dùng OOF của model cuối; cần diễn giải của người phụ trách. Clustering/itemset chưa thuộc model cuối |
| Kết luận và giới hạn | Public 0.67610; CV 0.6537722484/0.6522262989; chưa có Private; hai seed đã dùng phát triển |
| Tái lập và nguồn | [README](../README.md), [REPRODUCE](REPRODUCE.md), model locks và sources trong phần model |

Xem [TEAM_HANDOFF.md](TEAM_HANDOFF.md) để biết phần công việc đã có; rà đủ 7 tiêu chí trong [Rules](Rules.md) trước khi nộp. Report phải có bằng chứng và diễn giải, không chỉ danh sách mô hình hoặc ảnh leaderboard.
