# 05. Bàn giao và ghép báo cáo nhóm

[Danh mục tài liệu](README.md) · [Phương pháp và kết quả model](04_BAO_CAO_MODEL.md)

Nhóm có 5 người: 2 người model, 1 người EDA, 1 người itemset/clustering + phân tích lỗi, 1 người metric/validation/repo. Nhóm tự xác nhận họ tên, MSSV và đóng góp thật; artifact không đủ để suy tên hoặc phần trăm đóng góp.

## 1. Đã có gì, còn thiếu gì?

| Vai trò | Đã có trong repo | Thành viên cần hoàn thiện |
|---|---|---|
| Model — 2 người | Pipeline, thử nghiệm, cấu hình chốt, CSV, refit/replay và bản nháp phần model | Hiểu code, kiểm chứng nội dung, xác nhận ai thực hiện phần nào và ghép report |
| EDA — 1 người | Audit dữ liệu, phân bố nhãn/venue và nhận xét ban đầu | Biểu đồ văn bản/year/missingness, quan hệ thuộc tính, train–test shift và insights có bằng chứng |
| Itemset/clustering + phân tích lỗi — 1 người | OOF, ví dụ lỗi chọn/bỏ bài và chẩn đoán theo venue | Xác nhận phạm vi khám phá, thực hiện phân tích/diễn giải lỗi; phân biệt với predictor cuối |
| Metric/validation/repo — 1 người | Q/R/S, grouped folds/inner CV, seed phụ, hash, test, replay và CLI | Kiểm tra độc lập, viết đánh giá/giới hạn, GitHub/final commit và đóng gói chạy trên máy khác |

Model đã chốt về kỹ thuật; report chung và việc của thành viên chưa được mặc định coi là hoàn tất. Ba thư mục `analysis/` mới có README, chưa có implementation chính thức. Model cuối không có kNN, itemset hay clustering; regression là approach đã học có đóng góp thực tế.

Để giao riêng phần model cho nhóm tích hợp, dùng [handoff/model_only/README.md](../handoff/model_only/README.md) và gói `handoff/model_only.zip`. API `fit_predict(train_data, train_labels, data_to_predict)` nhận dữ liệu đã tiền xử lý, fit cấu hình cố định và trả priority; phần chia fold, evaluation và ghi CSV do thành viên khác thực hiện. Đây là mã nguồn để fit lại, không phải estimator đã huấn luyện được lưu sẵn.

## 2. Giao file nào cho ai?

Các bảng bên dưới ở [runs/report_assets_0_67610](../runs/report_assets_0_67610/), dùng làm đầu vào phân tích và giữ nguyên bản gốc.

| Người nhận | File/khu vực cần đọc |
|---|---|
| Hai người model | [Đọc code](02_HUONG_DAN_DOC_CODE.md), [báo cáo model](04_BAO_CAO_MODEL.md), `model/`, [final_model.json](../config/final_model.json) |
| Người EDA | [Khu vực EDA](../analysis/eda/README.md), hai CSV gốc, `data_audit.csv`, `label_distribution.csv`, `venue_distribution.csv` |
| Người itemset/clustering | [Khu vực khám phá](../analysis/patterns_clustering/README.md); thống nhất phương pháp/phạm vi với nhóm |
| Người phân tích lỗi | [Khu vực error analysis](../analysis/error_analysis/README.md), `oof_error_examples.csv`, `selection_by_label.csv`, `oof_venue_metrics.csv`, [OOF đầy đủ](../runs/specter2_title_focus_round19/oof.csv) |
| Người metric/repo | [Hướng dẫn chạy](03_HUONG_DAN_CHAY.md), `model/evaluation.py`, `scripts/validation/`, `fold_scores.csv`, `local_comparison.csv` và folds/OOF gốc |

`provenance.json` ghi nguồn/hash bảng; `verified_evidence.json` ghi kết quả audit. Bảng venue chấm riêng trong fold/venue, không cộng thành S toàn tập.

## 3. Dàn ý báo cáo chung

| Phần | Nội dung |
|---|---|
| Bài toán và dữ liệu | Sở thích đọc bài, nhãn, priority, nguồn và phạm vi dữ liệu |
| EDA và tiền xử lý | Phân bố, missingness, duplicates, cleaning và train–test shift |
| Phương pháp | Baseline, encoder đóng băng, Ridge/SVR, hai kernel SPECTER2, trộn điểm và ngưỡng |
| Validation và kết quả | Q/R/S, grouped nested CV, seed phụ, đối chứng, biến thiên và Public được báo |
| Phân tích lỗi và khám phá | Lỗi OOF; itemset/clustering nếu nhóm thực hiện và có bằng chứng |
| Giới hạn và tái lập | Development CV, nguồn ngoài, test metadata use, môi trường/lệnh chạy |
| Đóng góp và tham khảo | Thông tin nhóm, công việc thật, nguồn dữ liệu/model và repo |

Dùng [file 04](04_BAO_CAO_MODEL.md) làm bản nháp kỹ thuật cho phần model. Đối chiếu yêu cầu môn trong [Knowledge_Base.pdf](Knowledge_Base.pdf) trước khi nộp. `Data.md`, `Overview.md`, `Rules.md`, `report.md` hiện không có trong workspace; không dùng liên kết cũ tới chúng làm nguồn.

## 4. Checklist trước khi nộp

- [ ] Xác nhận 5 họ tên/MSSV, team Kaggle và đóng góp thực tế.
- [ ] Hai người model giải thích được pipeline, target, chuẩn hóa train và priority=0.
- [ ] EDA có biểu đồ/insights; phân tích lỗi có ví dụ OOF và nguồn.
- [ ] Phân biệt CV phát triển, Public được báo, Private chưa biết; không suy điểm môn bằng Public × 10.
- [ ] Nêu nguồn ngoài, revision, test metadata use và giới hạn.
- [ ] Có GitHub URL, final commit và hướng dẫn đã kiểm tra trên máy nhận.
- [ ] Xác nhận submission identifier và chọn final submission; chưa có bằng chứng độc lập về bytes remote.
- [ ] Rà hình/bảng/citation và yêu cầu môn; không dùng report Ridge cũ làm kết quả ensemble cuối.
