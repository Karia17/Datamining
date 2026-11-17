# 04. Báo cáo model

[Danh mục tài liệu](README.md) · [Tiếp theo: bàn giao nhóm](05_BAN_GIAO_NHOM.md)

Bản nháp kỹ thuật để ghép báo cáo. Code hiện hành ở [pipeline.py](../model/pipeline.py), [workflows.py](../model/workflows.py), [evaluation.py](../model/evaluation.py); cách đọc ở [file 02](02_HUONG_DAN_DOC_CODE.md). Năm module gốc giữ nguyên để đối chiếu.

Trạng thái: chốt theo người dùng ngày 13/11/2026; submission được báo Kaggle Public **0.67610**. Nội dung dưới đây dựa trên code và artifact trong repo. Hai thành viên làm model cần đọc, kiểm chứng và ghi đóng góp thật trước khi ghép vào report chung. Phần EDA đầy đủ, error analysis diễn giải, thông tin nhóm và GitHub do nhóm bổ sung.

## 1. Vai trò và lựa chọn phương pháp

Bài toán là lựa chọn và sắp thứ tự đọc bài báo theo sở thích của một nhà nghiên cứu. Nhãn 1–5 phản ánh mức muốn đọc, không phải đánh giá chất lượng khoa học phổ quát. Mô hình tạo một điểm liên tục; ngưỡng quyết định có khuyến nghị hay không, còn thứ tự điểm xác định bài đọc trước.

Phương pháp thuộc nội dung môn đóng vai trò chính là **regression**: Ridge và Support Vector Regression (SVR) học từ nhãn train, đầu ra được dùng trực tiếp để tạo priority. TF-IDF và các encoder pretrained cung cấp biểu diễn văn bản. Mô hình cuối không có kNN, clustering hoặc luật kết hợp.

Thiết kế kết hợp tín hiệu từ/ngữ ký tự với biểu diễn ngữ nghĩa. Đây là giả thuyết thiết kế được đánh giá bằng CV, không phải khẳng định mọi nhánh luôn giúp mọi fold. Các nhánh title+abstract đã được thử; quy trình cuối giới hạn title-only dựa trên kết quả phát triển trước đó.

## 2. Pipeline cuối

```mermaid
flowchart LR
    T[Tiêu đề đã làm sạch] --> F[Word và character TF-IDF]
    F --> R[Ridge]
    T --> M[MiniLM đóng băng]
    M --> S1[SVR]
    T --> P[MPNet đóng băng]
    P --> S2[SVR]
    R --> B[Baseline: 0.4 / 0.5 / 0.1]
    S1 --> B
    S2 --> B
    T --> A[Hai adapter SPECTER2 đóng băng]
    A --> K[Trung bình hai RBF kernels]
    K --> S3[SVR với target gain + worthwhile]
    B --> E[0.5 baseline + 0.5 nhánh SPECTER2]
    S3 --> E
    E --> O[Ngưỡng -0.3 và sigmoid]
    O --> CSV[id,priority]
```

Các đầu ra regression được chuẩn hóa bằng mean/std dự đoán trên phần train dùng để fit mô hình tương ứng trước khi trộn. Hệ số trong sơ đồ là quy tắc **full-train cuối cùng của seed chính**; trong nested CV, lựa chọn mỗi outer fold có thể khác.

## 3. Dữ liệu và đặc trưng

Sử dụng 2.494 bài train và 596 bài test. Hash dữ liệu khớp manifest baseline. Code lịch sử làm sạch bằng HTML unescape, Unicode NFC và chuẩn hóa khoảng trắng. `model/data.py` hiện đã bỏ NFC theo chỉnh sửa của người dùng; kiểm tra trên toàn bộ tiêu đề hiện tại cho thấy đầu ra không thay đổi. Nhóm trùng phục vụ chia fold vẫn theo hàm gốc dùng NFKC/casefold và chuẩn hóa dấu câu/khoảng trắng; chưa phát hiện hết near-duplicates.

| Nhánh | Cấu hình và vai trò |
|---|---|
| TF-IDF | Word unigrams, `min_df=1`, sublinear TF, tối đa 30.000 features; `char_wb` n-grams 3–5, `min_df=2`, tối đa 40.000 features. Vocabulary/IDF fit trong train fold. |
| Ridge | Target gain; alpha=12, solver=lsqr, tol=1e-7. Tạo tín hiệu lexical cho baseline. |
| MiniLM | `all-MiniLM-L6-v2`, embedding 384 chiều đóng băng; SVR C=1, epsilon=0.05, RBF gamma=2/(d × Var(X_train)). |
| MPNet | `all-mpnet-base-v2`, embedding 768 chiều đóng băng; cùng cấu hình SVR baseline. |
| SPECTER2 | `specter2_base` với proximity adapter và regression adapter, mỗi nhánh 768 chiều; CLS, tối đa 512 tokens, lưu float32; khi nạp chuyển float64 và L2-normalize từng record. |

Các encoder không fine-tune bằng nhãn cuộc thi. GPU Colab chỉ tạo embedding. Loader hiện ghép cache bằng `(split,id)`, không dựa vào vị trí hàng; hai ZIP nằm trong `cache/`. Các kiểm tra hash từng shard/model locks thuộc loader gốc. Bản `model/data.py` đã giản lược; CLI gọi `verify` để kiểm tra hash toàn bộ file theo design gốc trước predict/replay.

Venue, year, authors và DOI không trực tiếp tham gia predictor cuối. Các trường này được dùng ở EDA, các thí nghiệm hoặc xác minh metadata. Abstract mở rộng không tham gia submission cuối; không viết rằng kết quả 0.67610 nhờ tăng số abstract.

## 4. Target, kernel và tạo priority

Với nhãn y, baseline học gain:

```text
g = (y - 1) / 4
```

Nhánh SPECTER2 của cấu hình cuối học:

```text
t = (g + 0.5 * I[g > 0]) / 1.5
```

Thành phần worthwhile bổ sung tín hiệu có muốn đọc hay không, phù hợp với việc R tính recall của nhãn 2–5. Đây là target thay thế để học regression, không phải tối ưu trực tiếp một hàm mất mát khả vi bằng đúng S.

Cho mỗi adapter a, tính RBF kernel với gamma_a = 1/(768 × Var(X_train,a)). Kernel dùng cho SVR là `(K_proximity + K_regression)/2`. Sau đó fit **một SVR** với C=3 và epsilon=0.01. Đây là trung bình kernel trước khi fit, không phải trung bình dự đoán của hai SVR riêng.

Gọi z_j là output chuẩn hóa của nhánh j bằng mean/std dự đoán train. Baseline và điểm cuối:

```text
b = 0.4*z_ridge + 0.5*z_minilm_svr + 0.1*z_mpnet_svr
s = 0.5*b + 0.5*z_specter2_svr
priority = 0                  nếu s < -0.3
priority = 10/(1 + exp(-s))    nếu s >= -0.3
```

Sigmoid giữ thứ tự điểm dương, không chuyển priority thành dự đoán nhãn 1–5. Số 0 mang ý nghĩa loại bài khỏi danh sách. Khi bằng priority, metric dùng ID dạng chuỗi tăng dần.

Cấu hình đọc trực tiếp từ [final_choices.json](../runs/specter2_title_focus_round19/final_choices.json) và [design.json](../runs/specter2_title_focus_round19/design.json): model `title_only:6`, weight=0.5, threshold=-0.3. File [final_model.json](../config/final_model.json) chỉ tới đúng artifact và hash.

## 5. Chọn mô hình và protocol

Metric đối chiếu theo [model/evaluation.py](../model/evaluation.py) và `optimize_ensemble.py`: chỉ chọn bài có priority > 0, sắp priority giảm dần và ID chuỗi tăng dần khi hòa điểm. Với gain `g=(Label-1)/4`, Q là trung bình gain có trọng số `1/log2(rank+1)` (rank từ 1); R là số bài Label 2–5 được chọn chia tổng số bài Label 2–5; S=`2*Q*R/(Q+R)`. Không chọn bài nào thì Q/R/S bằng 0.

Seed chính 20261111 dùng 5 outer folds cố định từ `results/fold_manifest.json`; từng outer train có 3 inner folds. Duplicates theo normalized title ở cùng group; tất cả TF-IDF, model, gamma và thống kê chuẩn hóa học trong train fold tương ứng. Tuning dùng mean S các inner folds.

Quy trình vòng 19 chọn giữa baseline cố định và nhánh title-only. Grid SPECTER2:

- C ∈ {3, 10}.
- Worthwhile bonus ∈ {0, 0.25, 0.5}.
- Epsilon ∈ {0.01, 0.05, 0.1}.
- Trọng số nhánh SPECTER2 ∈ {0.1, 0.25, 0.5, 1}.
- Ngưỡng ∈ {-0.6, -0.5, -0.4, -0.3, -0.2, -0.1, 0}.

Có 18 cấu hình SVR; weights và threshold chọn trong inner CV. Trong giai đoạn phát triển, inner CV 4-fold trên toàn train chọn quy tắc cuối rồi refit 2.494 bài. Seed 20261113 chạy lại quy trình trên cách chia khác để khảo sát độ nhạy. Các lệnh predict/replay hiện hành dùng rule đã lưu, không chạy lại search.

Các lựa chọn thiết kế như giới hạn title-only xuất phát từ việc quan sát các vòng trước. Vì vậy cả hai seed đều là **development CV**, không phải untouched holdout. Không dùng điểm Public để suy nhãn từng bài hay membership; phản hồi Public được lưu ở mức tổng điểm.

## 6. Kết quả đối chứng cùng điều kiện

| Seed | Quy trình | Mean Q | Mean R | Mean S | SD của S |
|---|---|---:|---:|---:|---:|
| 20261111 | Baseline Windows | 0.557718270 | 0.770565462 | 0.646970498 | 0.010545728 |
| 20261111 | Quy trình cuối | 0.567833394 | 0.771862817 | **0.653772248** | 0.003926011 |
| 20261113 | Baseline Windows | 0.557471343 | 0.770547618 | 0.646799441 | 0.009782110 |
| 20261113 | Quy trình cuối | 0.558043145 | 0.785626335 | **0.652226299** | 0.002619251 |

Nguồn: [local_comparison.csv](../runs/report_assets_0_67610/local_comparison.csv), [fold_scores.csv](../runs/report_assets_0_67610/fold_scores.csv). Mỗi S tính riêng trong outer fold rồi lấy mean; không tính metric từ việc gộp thứ tự điểm của các mô hình khác fold.

Delta S so baseline cùng điều kiện là +0.006801750 trên seed chính và +0.005426858 trên seed phụ. Trên seed chính, Q tăng rõ hơn R; trên seed phụ phần tăng chủ yếu thể hiện ở R. Điều này cho thấy cân bằng Q/R phụ thuộc cách chia dữ liệu. Không diễn giải SD nhỏ hơn như bằng chứng thống kê độc lập hoặc bảo đảm Private tốt hơn.

Trên seed chính có một fold giảm so baseline (fold đánh số 2 trong CSV, tức fold thứ 3), khoảng -0.006843; bốn fold còn lại tăng. Cần giữ thông tin này khi thảo luận, không chỉ báo mean tốt nhất.

Các mốc phát triển có thể dẫn trong phần model:

| Mốc | S seed chính | Ý nghĩa |
|---|---:|---|
| Baseline Windows | 0.646970498 | Đối chứng dùng cùng dữ liệu/cache/môi trường |
| SPECTER2 proximity, vòng 1 | 0.648919401 | Bổ sung biểu diễn khoa học và lựa chọn nhánh qua inner CV |
| Dual adapter, vòng 6 | 0.651541607 | Kết hợp thông tin hai adapter |
| Recall target, vòng 12 | 0.653069377 | Điều chỉnh target theo gain và worthwhile |
| Title focus, vòng 19 | 0.653772248 | Giới hạn title-only, chọn C/bonus/epsilon và phối trộn |

Đây là quá trình phát triển thích nghi, không phải một factorial ablation được định trước cho mọi thay đổi. Có các vòng không cải thiện: abstract TF-IDF, target averaging, kernel ridge, stability penalty…; xem [báo cáo vòng 14–19](../runs/kaggle_067_20261113/REPORT.md) và các run lịch sử. Tài liệu lịch sử ở thời điểm trước nộp còn ghi chưa có điểm Kaggle; trạng thái mới ở feedback snapshot.

Baseline lịch sử có S=0.6472549303 và Public 0.65785; cache lịch sử chưa tái lập chính xác trên Windows. Bảng đối chứng trên sử dụng baseline Windows, không đánh tráo hai mốc.

## 7. Submission và bằng chứng thực tế

Bản chốt: [submission_next_067_20261113.csv](../submissions/submission_next_067_20261113.csv), 596 ID đúng thứ tự; 336 priority dương và 260 bằng 0. SHA-256:

```text
80ad8ac82e59291762793ec4c9fba771ea4272a0237c4b83b8cf65496867f63d
```

Người dùng báo Public **0.67610** qua ảnh `submission(8).csv`; trước đó 0.66969, tăng 0.00641. Liên hệ file local với tên trên ảnh do người dùng cung cấp; chưa đối chiếu bytes trên Kaggle độc lập. Không biết Q/R Public hoặc Private.

Refit sau sắp xếp repo cho CSV khớp byte. Replay seed chính sau sắp xếp cho scores, OOF và CSV khớp byte. Xem [refit verification](../runs/project_handoff_20261113/refit/verification.json), [replay verification](../runs/project_handoff_20261113/replay_primary/replay_verification.json) và [hướng dẫn chạy](03_HUONG_DAN_CHAY.md).

Mốc Public 0.67 của người dùng đã đạt. Mốc local cũ >0.66600 chưa đạt. Private/xếp hạng chưa biết; không suy điểm môn bằng Public × 10. Đối chiếu yêu cầu môn trong [Knowledge_Base.pdf](Knowledge_Base.pdf) khi ghép báo cáo.

## 8. Bằng chứng gửi cho người làm error analysis

Từ OOF seed chính, model chọn 253 bài Label 1 và bỏ 363 bài worthwhile: 212 bài Label 2, 121 bài Label 3, 27 bài Label 4, 3 bài Label 5. Đây là tổng số lỗi lựa chọn OOF trên train, không phải số lỗi trên hidden test.

[selection_by_label.csv](../runs/report_assets_0_67610/selection_by_label.csv) cung cấp số đếm; [oof_error_examples.csv](../runs/report_assets_0_67610/oof_error_examples.csv) chọn ví dụ theo từng fold để thành viên phụ trách đọc nội dung và giải thích. [oof_venue_metrics.csv](../runs/report_assets_0_67610/oof_venue_metrics.csv) là chẩn đoán theo venue/fold, không cộng thành tổng S và không chứng minh demographic fairness.

Không dùng ví dụ lỗi, hệ số hoặc bảng holdout của report Ridge cũ như bằng chứng cho ensemble cuối. Những diễn giải sâu về chủ đề, nguồn dữ liệu và nguyên nhân lỗi cần thành viên phụ trách kiểm tra, không suy ra chỉ từ tên model.

## 9. Nguồn ngoài và giới hạn

- [SPECTER2 base](https://huggingface.co/allenai/specter2_base), revision `3447645e1def9117997203454fa4495937bfbd83`.
- [Proximity adapter](https://huggingface.co/allenai/specter2), revision `2081559630a80fc5851d8f798a05ba81e9468089`.
- [Regression adapter](https://huggingface.co/allenai/specter2_regression), revision `a9d105def7a081c8f7c5a88ab4145646901c6003`.
- [MiniLM](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) và [MPNet](https://huggingface.co/sentence-transformers/all-mpnet-base-v2), revision ghim trong code và manifest encoder.
- OpenAlex và các nguồn metadata công khai có provenance trong các run chuẩn bị abstract. Việc lấy thêm abstract thuộc thí nghiệm lịch sử; model cuối chỉ dùng title. Tỷ lệ abstract của bộ cache gốc không đồng nghĩa tỷ lệ được model cuối sử dụng.

Visible test metadata dùng để encode độc lập từng tiêu đề và ghép ID/split, không học vocabulary, chuẩn hóa hay nhãn test. Nhãn cá nhân, corpus nhỏ, near-duplicates chưa phát hiện hết, lệch venue/year giữa train và test, pretrained corpus chưa được audit trùng lặp toàn bộ, và nhiều lần quan sát development folds đều giới hạn suy luận tổng quát hóa.

Kết luận phù hợp: ensemble regression đạt cải thiện mean S trên hai cách chia phát triển và có một kết quả Public do người dùng xác nhận. Cần báo rõ giới hạn khi diễn giải thành công này; không cam kết Private hoặc tính hữu ích cho mọi nhà nghiên cứu.
