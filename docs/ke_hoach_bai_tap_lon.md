# Kế hoạch Bài tập lớn Data Mining (CO3029): Gợi ý thứ tự đọc bài báo

Cuộc thi Kaggle: "Assignment Data Mining - 261". Còn khoảng 2 tháng (kiểm tra deadline chính xác trên Kaggle/LMS).

## 1. Tóm tắt đề bài

- Gán `priority` cho 596 bài test, file CSV gồm `id,priority`. `0` = không gợi ý, số dương = gợi ý, càng cao càng đọc sớm.
- Train: 2,494 bài có `Label` 1-5 (sở thích đọc của MỘT nhà nghiên cứu). Test: 596 bài (298 Public + 298 Private).
- Dữ liệu: `id, title, venue, year, authors, doi`. Không có abstract hay citation.
- Điểm môn: `A = 0.6·L + 0.4·R` (L: hạng Private quy đổi, R: điểm báo cáo, thang 10).
- Nhóm tối đa 5 người, mỗi sinh viên một nhóm.
- Phải dùng ít nhất một hướng làm nền tảng thật sự: classification, regression, clustering, hoặc itemset/association rules.

## 2. Metric

- **Relevance Q** = Σ w_r·g_r / Σ w_r, với g = (y-1)/4, w_r = 1/log2(r+1). Bài rating 1 có gain 0 nhưng vẫn chiếm trọng số ở mẫu số.
- **Coverage R** = recall của các bài rating ≥ 2 (thứ tự không ảnh hưởng, chỉ việc có được chọn hay không).
- **Score** = 2QR/(Q+R).
- Tie-break: priority bằng nhau thì xếp theo ID tăng dần, so sánh ID như **chuỗi ký tự**.
- Hệ quả: (1) xếp theo kỳ vọng gain E[(y-1)/4]; (2) tune ngưỡng loại bài (priority 0) theo Score trên validation.
- Lưu ý: Overview/Rules nhắc "title similarity" cho coverage nhưng trang Evaluation định nghĩa coverage là recall. Tạm theo Evaluation, nên hỏi thầy để chắc.

## 3. Mốc quan trọng về điểm số

- Baseline của thầy: Public **0.60953** (`baseline_submission.csv` trên Leaderboard).
- Nếu Public score thấp hơn baseline thì L = **6.5** (thấp hơn cả nhóm cuối bảng, 7.0). Cần hỏi thầy chi tiết (so sánh theo submission nào).
- Các nhóm hạng 8-14 chỉ cao hơn baseline 0.004-0.029, điểm rất sát nhau và nhiễu (Public chỉ 298 bài).
- Bảng quy đổi: Top 10% = 10.0, 20% = 9.5, 30% = 9.0, 40% = 8.75, 50% = 8.5, 60% = 8.25, 70% = 8.0, 80% = 7.75, 90% = 7.5, còn lại = 7.0.

## 4. Quy định cần nhớ

- Nếu dùng metadata test theo kiểu không giám sát (fit TF-IDF/embedding/clustering trên cả train + test) thì phải khai báo trong báo cáo.
- So sánh các phương pháp trên cùng các phân chia validation. Nêu cách xử lý bài trùng/gần trùng khi chia fold.
- Báo cáo riêng Q và R, kèm ca lỗi tiêu biểu, không chỉ điểm tổng đẹp nhất.
- Không coi việc tune lặp lại theo Public LB là bằng chứng tổng quát hóa.
- Được dùng dữ liệu ngoài và mô hình pretrained nếu nêu rõ nguồn và giải thích.
- **Cấm**: lấy nhãn test, tự dựng đáp án test, tìm cách biết bài nào thuộc Public/Private, suy nhãn từng bài từ phản hồi leaderboard, gán nhãn tay cho test.
- Không chia sẻ code/submission riêng với nhóm khác; chỉ chia sẻ công khai trên forum cuộc thi.

## 5. Các giai đoạn

### Giai đoạn 0: Chuẩn bị (hôm nay - ngày mai)
- [ ] Đọc kỹ Rules, xác định deadline và giới hạn số submit mỗi ngày.
- [ ] Lập team (qua tab Team), chia vai trò.
- [ ] Tạo GitHub repo: `data/`, `src/`, `notebooks/`, `README.md`, `requirements.txt`. Nếu private thì cấp quyền cho tuvn@hcmut.edu.vn.
- [ ] Tải `train.csv`, `test.csv`, `sample_submission.csv`.
- [ ] Xem tab Code/Discussion xem baseline làm gì.
- [ ] Hỏi thầy: mâu thuẫn "title similarity" vs recall; quy tắc phạt 6.5; việc chia sẻ email với host.
- **Xong khi**: có repo, có dữ liệu, biết deadline và rubric.

### Giai đoạn 1: Hàm metric và khung validation
- [ ] Viết hàm Score đúng đề (bỏ priority 0, sort giảm dần, tie-break theo ID dạng text).
- [ ] Mô phỏng đánh giá: chia validation thành các nửa 298 bài, lặp nhiều lần lấy trung bình và độ lệch chuẩn.
- [ ] Chia fold theo nhóm để bài trùng/gần trùng tiêu đề nằm cùng fold.
- **Xong khi**: ví dụ Q=0.80, R=0.60 ra 0.685714; các ca tay (list rỗng, toàn rating 1) đúng.

### Giai đoạn 2: EDA
- [ ] Phân phối `Label` (tỉ lệ rating 1 quyết định ngưỡng loại bài).
- [ ] Giá trị thiếu ở `venue`, `authors`, `doi`; tiêu đề trùng.
- [ ] Phân phối `year`, `venue` giữa train và test (để chọn cách chia validation).
- [ ] Từ khóa, venue, tác giả đặc trưng của nhóm rating cao so với rating 1.
- **Xong khi**: có biểu đồ và nhận xét dùng được cho phần data analysis của báo cáo.

### Giai đoạn 3: Baseline của nhóm
- [ ] Feature: TF-IDF tiêu đề, venue, year, tiền tố DOI.
- [ ] Mô hình: Logistic Regression hoặc Ridge / Gradient Boosting. Xếp hạng theo E[(y-1)/4], chọn ngưỡng loại bài bằng CV theo metric thật.
- [ ] Submit một bản để kiểm tra định dạng (đủ 596 dòng, không trùng ID, priority ≥ 0).
- **Xong khi**: có điểm CV (trung bình ± độ lệch chuẩn) và một submission hợp lệ, so sánh được với 0.60953.

### Giai đoạn 4: Cải thiện (tốn thời gian nhất)
Thử từng ý tưởng, so với baseline bằng cùng CV:
- [ ] Embedding tiêu đề (sentence-transformers) thay hoặc thêm vào TF-IDF.
- [ ] k-NN trên embedding (bài giống bài đã rating cao thì cao).
- [ ] Target encoding cho tác giả và venue; frequent itemsets / association rules trên tác giả, venue (đáp ứng yêu cầu itemset).
- [ ] Clustering tiêu đề làm feature hoặc để phân tích chủ đề.
- [ ] Ensemble các mô hình tốt nhất, tune lại ngưỡng loại bài.
- **Xong khi**: có bảng so sánh phương pháp và chọn được pipeline cuối ổn định theo CV.
- Lưu ý: chọn mô hình theo CV, không chạy theo Public LB.

### Giai đoạn 5: Chốt submission và tái lập
- [ ] Huấn luyện lại trên toàn bộ train, sinh `submission.csv` cuối bằng một script duy nhất, cố định random seed.
- [ ] Một thành viên khác clone repo, làm theo README và ra đúng file.
- [ ] Chọn submission cuối trên Kaggle (nếu cho chọn).
- [ ] README có: dữ liệu và nguồn, cài môi trường, phiên bản thư viện, seed, lệnh chạy, quy trình validation và kết quả kỳ vọng, phần cứng, thời gian chạy, giới hạn tái lập.
- **Xong khi**: chạy từ đầu đến cuối trên máy sạch ra đúng file đã nộp.

### Giai đoạn 6: Báo cáo (viết song song từ giai đoạn 2)
Rubric R (10 điểm):

| Tiêu chí | Điểm |
|---|---|
| Trình bày và rõ ràng | 1.0 |
| Hình thành bài toán, hiểu miền | 1.5 |
| Phân tích dữ liệu | 1.5 |
| Insight từ miền và dữ liệu | 1.5 |
| Thiết kế giải pháp và cài đặt | 2.0 |
| Đánh giá, error analysis, công bằng | 2.0 |
| Kết luận và insight tổng quát | 0.5 |

Báo cáo phải có: tên team Kaggle, tên và MSSV từng thành viên, đóng góp từng người, link GitHub, commit hash cuối, ID submission. Giữ nguyên file CSV đã nộp.

Mạch trình bày: hiểu miền, phân tích dữ liệu, insight, lựa chọn giải pháp, cài đặt, đánh giá, kết luận. Ghi chú kết quả thí nghiệm ngay khi chạy, kể cả thí nghiệm thất bại. Cần có: leakage, sampling bias, leaderboard overfitting, độ biến động của kết quả, ca lỗi tiêu biểu.

## 6. Gợi ý chia việc

- 1 người: metric, validation, repo.
- 1 người: EDA và phần báo cáo phân tích dữ liệu.
- 1-2 người: mô hình (TF-IDF, embedding, kNN).
- 1 người: itemset, clustering, error analysis.
- Cả team: rà soát tái lập và báo cáo.

## 7. Việc tiếp theo ngay

1. Tải `train.csv`, `test.csv` và đưa vào làm việc.
2. Viết hàm metric và EDA.
3. Hỏi thầy các điểm còn mơ hồ (mục 5, giai đoạn 0).
