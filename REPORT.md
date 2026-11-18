# Phương pháp và kết quả model CO3029

[Hướng dẫn chạy và bàn giao](README.md)

## Bài toán và dữ liệu

Mỗi dòng là một bài báo. Model học sở thích đọc từ **2.494** bài có nhãn 1–5 và tạo `priority` cho **596** bài test. Nhãn 2–5 được xem là đáng đọc theo metric của bài toán. Predictor cuối dùng tiêu đề đã giải mã HTML và chuẩn hóa khoảng trắng. Venue, năm, tác giả và DOI phục vụ phân tích dữ liệu. Hai encoder baseline và hai adapter SPECTER2 đều dùng embedding đóng băng của tiêu đề. Embedding test được tạo theo từng tiêu đề và ghép theo ID; model, vocabulary, gamma và thống kê chuẩn hóa học trong train tương ứng.

## Model cuối

| Nhánh | Phương pháp |
|---|---|
| TF-IDF | Word unigram và character n-gram 3–5. Ridge với `alpha=12`, `solver=lsqr`, `tol=1e-7`. |
| MiniLM, MPNet | Vector 384 và 768 chiều. Mỗi nhánh dùng một SVR RBF với `C=1`, `epsilon=0.05`, `gamma=2/(d × Var(X_train))`. |
| SPECTER2 | Vector CLS 768 chiều cho mỗi adapter `proximity` và `regression`, chuẩn hóa L2 từng vector. Tính hai RBF kernel với `gamma=1/(768 × Var(X_train))` theo từng adapter, lấy trung bình rồi fit một SVR với `C=3`, `epsilon=0.01`. |

Ba nhánh baseline học `g = (Label - 1) / 4`. SPECTER2 học `(g + 0.5 × I[g > 0]) / 1.5` để bổ sung tín hiệu đáng đọc. Chuẩn hóa điểm của mỗi nhánh bằng mean/std của dự đoán trên train. Quy tắc full-train của seed chính:

```text
baseline = 0.4*z_ridge + 0.5*z_minilm + 0.1*z_mpnet
score    = 0.5*baseline + 0.5*z_specter2
priority = 0                     nếu score < -0.3
priority = 10/(1 + exp(-score))  nếu score >= -0.3
```

Xem [pipeline](model/pipeline.py), [rule full-train](runs/specter2_title_focus_round19/final_choices.json) và [thiết kế gốc](runs/specter2_title_focus_round19/design.json). Năm module gốc ở thư mục gốc phục vụ đối chiếu thuật toán và hash.

## Validation và kết quả

Chọn các bài có priority dương và sắp giảm dần theo priority, hòa điểm thì sắp ID chuỗi tăng dần. **Q** là trung bình gain có trọng số `1/log2(rank+1)`, với rank bắt đầu từ 1. **R** là tỷ lệ các bài nhãn 2–5 được chọn. **S** là trung bình điều hòa của Q và R. Tính metric trên từng outer fold rồi lấy trung bình. [Mã metric](model/evaluation.py)

Mỗi seed có 5 outer folds, mỗi outer train có 3 inner folds. Tiêu đề trùng sau chuẩn hóa dùng cùng group. Grid lịch sử có 18 cấu hình SVR từ `C ∈ {3, 10}`, bonus `{0, 0.25, 0.5}` và `epsilon ∈ {0.01, 0.05, 0.1}`. Inner CV dùng mean S để chọn giữa baseline và cấu hình title-only, thử trọng số SPECTER2 `{0.1, 0.25, 0.5, 1}` và ngưỡng từ `-0.6` tới `0`, bước `0.1`. Rule full-train được chọn bằng inner CV 4 folds. Hai seed đều là **CV phát triển** vì kết quả các vòng đã được dùng để điều chỉnh thiết kế. [Seed 20261111](runs/specter2_title_focus_round19) · [Seed 20261113](runs/specter2_title_focus_seed20261113)

| Seed | Quy trình | Mean Q | Mean R | Mean S | SD của S |
|---|---|---:|---:|---:|---:|
| 20261111 | Baseline Windows | 0.557718270 | 0.770565462 | 0.646970498 | 0.010545728 |
| 20261111 | Cuối | 0.567833394 | 0.771862817 | **0.653772248** | 0.003926011 |
| 20261113 | Baseline Windows | 0.557471343 | 0.770547618 | 0.646799441 | 0.009782110 |
| 20261113 | Cuối | 0.558043145 | 0.785626335 | **0.652226299** | 0.002619251 |

Mean S tăng khoảng **0.00680** và **0.00543** so với baseline cùng điều kiện. Trên seed chính, S tăng ở 4/5 folds và giảm khoảng 0.00684 ở fold có chỉ số 2. Baseline Windows trong bảng khác baseline lịch sử (S = 0.6472549303). [So sánh tổng hợp](runs/report_assets_0_67610/local_comparison.csv) · [Điểm từng fold](runs/report_assets_0_67610/fold_scores.csv)

Kaggle Public **0.67610** do người dùng báo qua ảnh vào ngày 13/11/2026. Chưa đối chiếu bytes với Kaggle và chưa có kết quả Private. [Ghi nhận Public](runs/kaggle_public_0_67610/feedback.json) · [CSV chốt](submissions/submission_next_067_20261113.csv)

Lần bàn giao đo khoảng **11,52 giây** cho refit và **47,65 giây** cho replay seed chính trên Windows 11, Python 3.12.10 và một thread tính toán. Thời gian gồm đọc cache và fit/dự đoán. [Log refit](runs/project_handoff_20261113/refit/verification.json) · [Log replay](runs/project_handoff_20261113/replay_primary/replay_verification.json)

## Phân tích lỗi và nguồn viết report

OOF seed chính ghi nhận **253** bài Label 1 được chọn và **363** bài Label 2–5 bị bỏ sót. Ghép OOF với train theo `id` để đọc tiêu đề và metadata. `fold` đánh số từ 0, `inner_selected` là priority OOF của rule được chọn trong inner CV. Dùng cột này để phân tích quy trình cuối. Các bảng venue chấm trong từng fold/venue. [OOF đầy đủ](runs/specter2_title_focus_round19/oof.csv) · [Số đếm theo nhãn](runs/report_assets_0_67610/selection_by_label.csv) · [Ví dụ lỗi](runs/report_assets_0_67610/oof_error_examples.csv) · [Nguồn và hash bảng](runs/report_assets_0_67610/provenance.json)

SPECTER2 dùng [base](https://huggingface.co/allenai/specter2_base), [proximity adapter](https://huggingface.co/allenai/specter2) và [regression adapter](https://huggingface.co/allenai/specter2_regression). Revision nằm trong [lock proximity](runs/specter2_preparation/model_lock.json) và [lock regression](runs/specter2_regression_preparation/model_lock.json). Các encoder baseline là [MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) và [MPNet-base-v2](https://huggingface.co/sentence-transformers/all-mpnet-base-v2).

Report chung cần bổ sung biểu đồ EDA, diễn giải các lỗi tiêu biểu, kết quả itemset/clustering nếu nhóm thực hiện và đóng góp thực tế. Khi thảo luận khả năng tổng quát, nêu kích thước dữ liệu, nhãn sở thích cá nhân, khả năng còn near-duplicates, lệch venue/năm và việc các fold phát triển đã được xem nhiều lần.
