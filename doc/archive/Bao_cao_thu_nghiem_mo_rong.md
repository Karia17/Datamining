# Thử nghiệm mở rộng sau Public LB 0.65785

**Kết luận: chưa tìm được phương án cải thiện rõ và ổn định. Giữ nguyên submission đã đạt 0.65785.** Không có điểm Kaggle mới trong lần thử này. Không gọi ứng viên cao nhất trong inner CV là model tốt hơn khi outer CV không xác nhận.

## Phạm vi đã chạy

Dữ liệu 2.494 train / 596 test, encoder MiniLM và MPNet đóng băng từ lần trước. Dùng đúng metric Q/R/S, grouping normalized title, cùng outer folds seed 20261111. Mỗi outer train có 3 inner folds để chọn config/threshold. Sau đó kiểm tra nhánh venue thêm một lần 5×3 nested CV với outer seed 20261113. Các nhãn đã được khảo sát qua lịch sử dự án; lần kiểm tra lại là kiểm tra độ nhạy với cách chia, không phải test độc lập.

1. Classification: LogisticRegression đa lớp trên TF-IDF + MiniLM + MPNet, C = 0.3/1/3. Tính expected gain và xác suất Label > 1. Thử chọn bài theo tổ hợp hai tín hiệu, xếp theo expected gain. 234 cấu hình quyết định.
2. Hybrid Kernel Ridge: 40% kernel từ khóa, 40% MiniLM RBF, 20% MPNet RBF; gamma factor 0.5/2, alpha 0.03/0.1/0.3/1. Trộn hoặc thay thế ranker hiện tại. 176 cấu hình quyết định.
3. Venue interactions: cho Ridge học thêm đặc trưng từ khóa riêng cho mỗi venue, one-hot venue và year đã scale; interaction scale 0.3/1. Giữ các nhánh SVR, chọn ngưỡng bằng inner CV. 22 cấu hình quyết định.
4. Combined selector: giữ ranker hiện tại, kết hợp thêm xác suất worthwhile từ classifier để chọn bài. 99 cấu hình quyết định.
5. Baseline: ensemble cố định 40% Ridge + 50% MiniLM/SVR + 10% MPNet/SVR, ngưỡng z-score -0.30; công thức sinh đúng submission 0.65785.

Tổng 532 cấu hình quyết định mỗi vòng inner search, không phải 532 mô hình học độc lập. Ngưỡng/trọng số được quét trên dự đoán đã cache trong bộ nhớ; không dùng Kaggle feedback để suy nhãn. Không dùng ID/DOI làm features. Không bổ sung dữ liệu ngoài trong training lần này.

## Kết quả vòng chính

| Phương án | S mean outer | SD giữa folds |
|---|---:|---:|
| Baseline cố định | 0.647255 | 0.010270 |
| Classification | 0.642915 | 0.009887 |
| Hybrid Kernel Ridge | 0.642699 | 0.007672 |
| Venue interactions | 0.649852 | 0.011622 |
| Combined selector | 0.646574 | 0.007199 |
| Quy trình chọn họ mô hình trong inner CV | 0.644797 | 0.008971 |

Baseline 0.647255 là điểm chấm lại cấu hình cuối cố định, không thay thế 0.649240 của quy trình chọn trọng số theo từng outer fold ở thử nghiệm MPNet trước. So sánh trong cùng bảng là phù hợp hơn việc lấy hai số thuộc hai quy trình khác nhau.

Venue tăng +0.002598 trong vòng chính nhưng SD lớn hơn. Toàn bộ quy trình lựa chọn linh hoạt hơn lại kém đối chứng, cho thấy việc tìm nhiều ứng viên có thể chọn nhầm nhiễu trong inner CV.

## Kiểm tra venue bằng cách chia khác

| Phạm vi đánh giá | Baseline | Venue | Chênh lệch |
|---|---:|---:|---:|
| Toàn bộ venue, seed mới | 0.647322 | 0.645438 | -0.001885 |
| Chỉ bốn venue có trong test, seed mới | 0.621768 | 0.618719 | -0.003050 |

Venue thua baseline ở 4/5 fold của seed mới. Chênh lệch mean khi gộp hai lần 5-fold chỉ khoảng +0.00036; không chứng minh cải thiện ổn định, không có kiểm định ý nghĩa thống kê. Kiểm tra bốn venue là chẩn đoán bằng metadata test đã quan sát: test không có ICLP. Không suy Public/Private membership, không ước lượng hidden label, không thay đổi training hay chọn config bằng test labels.

## Cấu hình chọn cuối và quyết định giao file

Full-train inner CV chọn hybrid kernel với S=0.646158, nhỉnh hơn baseline S=0.645614, nhưng family hybrid có outer S=0.642699 và quy trình chọn family có outer S=0.644797. Do đó **không khuyến nghị nộp file này thay baseline**.

- `submission_candidate.csv`: ứng viên hybrid theo inner CV, chỉ để lưu dấu vết, không phải bản cải thiện được khuyến nghị.
- `submission_retained.csv`: file baseline được giữ lại, khớp byte hoàn toàn với submission_selected.csv đã đạt Public 0.65785.
- Các submission riêng từng họ mô hình nằm trong results để tái lập/đối chiếu, chưa nộp Kaggle.

## Kiểm tra và tái lập

- Refit baseline tạo đủ 596 dòng và khớp byte với file 0.65785.
- Mọi submission giữ đúng ID và thứ tự test, priority hữu hạn và không âm; kiểm tra đọc lại CSV trong code.
- Toàn bộ model fitting và feature fitting nằm trong train fold; pretrained encoders đóng băng. Title duplicate groups không đi qua ranh giới fold.
- Mã Python đã chạy xong cả search và replication. Notebook cells compile hợp lệ, chưa thao tác chạy trực tiếp trên giao diện Colab.
- `requirements.txt` ghim môi trường; cache embeddings có nguồn từ các revision đã ghim trong `compare_mpnet.py`; input hash trong manifest, hash embeddings trong evidence_manifest.json.
- Chạy `prepare_embeddings.py`, `advanced_search.py`, rồi `replicate_venue.py` theo README. Dữ liệu gốc, model weights và cache không nằm trong ZIP.

## Hướng có khả năng bổ sung thông tin mới

Giả thuyết tiếp theo đáng ưu tiên là **bổ sung abstract công khai, rồi thử title + abstract với encoder khoa học như SPECTER2 và regression**. SPECTER2 được thiết kế để biểu diễn paper từ title + abstract. Điều này chưa được chạy và chưa có bằng chứng tăng Kaggle trên dataset này; không thể hứa 0.67 hay 0.68.

Cần ghép abstract bằng DOI/title có kiểm tra, lưu nguồn và độ tin cậy, giữ nhánh title-only cho paper thiếu abstract, sau đó đối chứng cùng folds. Không tự tạo abstract. Nguồn OpenAlex có abstract_inverted_index nhưng không phải mọi paper đều có. Đây là hướng bổ sung thông tin mà title-only chưa có, không chỉ thay trọng số.

## Nguồn

- Knowledge Base đề bài: https://app.notion.com/p/404fdad73537815b88d2dca00f2eb1cf — classification/regression và nguồn ngoài công khai được phép nếu khai báo/trích dẫn.
- Kernel Ridge: https://scikit-learn.org/stable/modules/kernel_ridge.html
- LogisticRegression: https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html
- SPECTER2: https://huggingface.co/allenai/specter2
- OpenAlex works: https://help.openalex.org/data/works/attributes/
