# Tiếp tục sau khi lưu OpenAlex key — 13/11/2026

Lỗi relay trong ứng dụng không làm mất các kết quả đã ghi. Tiến trình lấy metadata được kiểm tra và tiếp tục, không khởi chạy trùng.

| Run | Seed | S quy trình | Q | R | S title-only | S title+abstract |
|---|---:|---:|---:|---:|---:|---:|
| specter2_dual_round6 | 20261111 | 0.651541607 | 0.554719000 | 0.790100001 | 0.651541607 | 0.649060795 |
| expanded_abstract_tfidf_round9 | 20261111 | 0.644598573 | 0.564342464 | 0.753661258 | 0.645242653 | 0.644283680 |
| specter2_capacity_round10 | 20261111 | 0.651156627 | 0.562307712 | 0.775013423 | 0.652860756 | 0.652665773 |
| minilm_abstract_round11 | 20261111 | 0.645394886 | 0.564958698 | 0.754887537 | 0.644055382 | 0.645941531 |
| specter2_recall_target_round12 | 20261111 | 0.653069377 | 0.566549309 | 0.772491748 | 0.653069377 | 0.646861508 |
| specter2_recall_target_seed20261113 | 20261113 | 0.651774875 | 0.558047858 | 0.784364505 | 0.651774875 | 0.645775896 |
| specter2_recall_target_round12_replay | 20261111 | 0.653069377 | 0.566549309 | 0.772491748 | 0.653069377 | 0.646861508 |

S quy trình là toàn bộ lựa chọn họ mô hình bằng inner CV. Không dùng maximum của các họ trên outer CV để thay số này.
Mục tiêu dùng S chưa làm tròn > 0.66600. Các folds đã được xem trong phát triển; đây không phải đánh giá độc lập.

## Giả thuyết và kết quả kiểm tra

- Vòng 9: thêm 38 abstract cho TF-IDF chưa giúp; S=0.644598572688817. Đối chứng title-only khớp vòng 7.
- Vòng 10: cả 5 inner folds vòng 6 chọn C ở biên trên 3. Mở rộng C=10/30 và gamma=0.5/1; quy trình đạt 0.6511566265908943, chưa vượt vòng 6.
- Vòng 11: MiniLM dùng đúng 1.604 abstract cũ, chạy encoder CPU có revision/hash cố định. Chỉ thay encoder để kiểm tra giá trị văn bản; không tải model mới.
- Vòng 12: vòng 6 bỏ sót 200/514 bài Label=2 nhưng chỉ 4/272 bài Label=5. Thử target (gain + bonus*worthwhile)/(1+bonus), bonus=0/0.25/0.5 chọn bằng inner CV; bonus=0 là đối chứng.
- Mọi nhãn validation được giữ ngoài fitting. Số liệu phân tích lỗi ở selection_by_label.csv chỉ dùng tạo giả thuyết phát triển.
- Vòng 12 đạt S=0.6530693773484545 trên seed chính. Dù giả thuyết nhắm vào recall, kết quả thực tế tăng Q từ 0.554719 lên 0.566549 và giảm R từ 0.790100 xuống 0.772492 so với vòng 6. Lấy lại 29 bài worthwhile nhưng mất 57 bài khác; không kết luận recall đã tăng.

## Abstract và OpenAlex

Key đã xác thực. Cập nhật fetcher: cache tiếp tục dùng lại, giới hạn số truy vấn mới, khoảng cách mặc định 3.2 giây và 1 worker; nếu gặp 429 thì lưu lý do/Retry-After đã che key và dừng truy vấn mới.
Tài liệu OpenAlex mô tả tài khoản mới giới hạn tốc độ chi tiêu 0.10 USD/5 phút trong USD đầu tiên. Đây là giả thuyết giải thích 429 trước đó; không có body cũ để khẳng định nguyên nhân.
Nguồn: https://help.openalex.org/api/authentication/ . Chỉ sử dụng hạn mức miễn phí, không nâng cấp hay mua credit.
- expanded_text_preparation: 1642/3090 abstract, thêm 38 so với bản gốc 1604; train=1340, test=302.
- expanded_text_round10: 1715/3090 abstract, thêm 111 so với bản gốc 1604; train=1401, test=314.
- expanded_text_round11: 1786/3090 abstract, thêm 182 so với bản gốc 1604; train=1459, test=327.
- openalex_paced_round10: hoàn tất, lỗi ghi nhận=0, hoãn 1141 truy vấn do giới hạn mỗi đợt.
- openalex_paced_round11: hoàn tất, lỗi ghi nhận=6, hoãn 991 truy vấn do giới hạn mỗi đợt.

Abstract mới cần title chuẩn hóa khớp và năm lệch tối đa 1, lưu nguồn/DOI; giữ nguyên toàn bộ abstract gốc. Metadata test chỉ dùng tìm văn bản công khai, không dùng nhãn test hay fit thống kê trên test.

## Kiểm chứng và bước tiếp

16 kiểm thử đã qua: cache đổi thứ tự ID, cache hỏng/trùng ID, thiếu abstract giữ nguyên title vector, key bị che trong log 429, và thay nhãn validation không đổi prediction. Xem tests.json.
Điểm Q/R/S được tính lại từ OOF; CSV ứng viên phải có đúng 596 ID theo thứ tự, priority hữu hạn và không âm. Bằng chứng audit nằm trong runs/regression_analysis/verification.json.
Ứng viên vòng 12: runs/specter2_recall_target_round12/submission_candidate.csv. Giữ nguyên cả ứng viên vòng 6 và results/submission_retained.csv; chưa nộp Kaggle. Chưa yêu cầu chạy lại Colab.
Tiếp tục thu thập phần abstract chưa truy vấn trong hạn mức miễn phí; khi có snapshot đủ lớn, đối chứng encoder trên CPU trước khi chuẩn bị thêm GPU.
Nếu có cấu hình vượt mục tiêu, replay cấu hình đã lưu và đánh giá seed 20261113.

Replay vòng 12: khớp byte cả fold_scores.csv, oof.csv và submission_candidate.csv.
