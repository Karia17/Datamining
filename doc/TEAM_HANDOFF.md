# Bàn giao theo phân công nhóm 5 người

**Cập nhật code dễ đọc:** gửi thêm thư mục `model/` và `scripts/validation/project_support.py` cùng `run_model.py`. Hai người làm model nên đọc [Hướng dẫn đọc code](HUONG_DAN_DOC_CODE.md) và `model/pipeline.py` trước. Năm module gốc tiếp tục được giữ để audit/đối chiếu.

Đối chiếu ảnh phân công người dùng cung cấp: **2 người model (TF-IDF/embedding/kNN), 1 người itemset/clustering + error analysis, 1 người EDA + báo cáo dữ liệu, 1 người metric/validation/repo**. Ảnh không cung cấp đầy đủ danh tính/MSSV, nên tài liệu này không gán công lao cá nhân.

Khu vực làm việc sau refactor ngày 17/11/2026: [EDA](../analysis/eda/README.md), [itemset/clustering](../analysis/patterns_clustering/README.md), [error analysis](../analysis/error_analysis/README.md). Ba nơi này mới có README bàn giao, chưa có implementation chính thức. Người metric kiểm tra `model/evaluation.py` (Q/R/S và chọn rule cho pipeline) cùng `scripts/validation/` (audit/reproducibility); các script tổng hợp cũ nằm ở `scripts/history/`. Hai người model tiếp tục dùng `model/`.

## Đã làm tới đâu?

| Nhóm nhiệm vụ | Công việc đã có trong project | Mức hoàn thành và việc cần bàn giao |
|---|---|---|
| **Model — 2 người, có bạn** | Baseline TF-IDF/Ridge + MiniLM/MPNet SVR; SPECTER2 proximity/regression; title-only và title+abstract; nhiều phương án mở rộng; tuning tham số/trọng số/ngưỡng bằng inner CV; cấu hình cuối; CSV; phản hồi Public 0.67610; refit và replay | **Phần kỹ thuật của model đã chốt.** Có bản nháp phần model để ghép report. Hai bạn cần đọc, giải thích được pipeline và thống nhất ai đã thực hiện/kiểm chứng phần nào. Không có kNN trong model cuối, không tuyên bố đã triển khai kNN. |
| **Metric, validation, repo — 1 người** | Metric Q/R/S, kiểm tra CSV, fixed grouped outer folds/inner CV, seed phụ, OOF, baseline đối chứng, hash, replay, kiểm thử; repo đã được sắp xếp và có CLI | **Đã hỗ trợ phần lớn nền tảng kỹ thuật.** Bạn phụ trách phần này cần kiểm tra độc lập cách chấm, viết phần đánh giá/giới hạn, làm GitHub, final commit, đóng gói và hướng dẫn tái lập trên máy khác. Chưa mặc định coi nhiệm vụ của bạn ấy đã hoàn tất. |
| **EDA và báo cáo dữ liệu — 1 người** | Kiểm tra dữ liệu/hash, thiếu authors, trùng tiêu đề, phân bố nhãn/venue; bảng cơ bản có nguồn; quan sát chênh lệch train–test | **Có đầu vào và một phần phân tích**, chưa thay thế EDA hoàn chỉnh: cần biểu đồ, đặc điểm văn bản/year/missingness, phân tích liên hệ, giải thích cleaning và rút insights có bằng chứng. |
| **Itemset/clustering, error analysis — 1 người** | Các vòng trước có OOF diagnostics; mới xuất ví dụ false positive/false negative và Q/R/S theo venue của model cuối | **Đã hỗ trợ một phần error analysis. Chưa có itemset/clustering trong pipeline cuối.** Bạn phụ trách cần diễn giải các lỗi, đối chiếu bias/shift, và xác nhận với nhóm phạm vi clustering/itemset. Nếu làm để khám phá dữ liệu, phải phân biệt với thành phần tạo priority. |

Không có trọng số/tiêu chí nghiệm thu từng đầu việc trong ảnh nên không quy thành phần trăm đóng góp. Có thể mô tả chính xác: **một mảng chính (model) đã hoàn tất về kỹ thuật; một mảng được hỗ trợ đáng kể (metric/validation); hai mảng có bằng chứng bàn giao một phần (EDA và error analysis)**. Phần report chung và nhiệm vụ hành chính chưa hoàn tất.

Theo Rules, chỉ cần ít nhất một approach đã học có đóng góp thực tế. Regression hiện đáp ứng; kNN, clustering hoặc itemset không phải điều kiện bắt buộc để model này hợp lệ. Phân công nội bộ của nhóm vẫn cần được nhóm thống nhất, không tự bỏ công việc của thành viên.

## Checklist phần model của bạn

- [x] Xác định baseline và ghi rõ sai khác tái lập lịch sử.
- [x] Chuẩn bị TF-IDF, embedding đóng băng và hai cache SPECTER2.
- [x] Thử mô hình, target, kernel, trọng số và ngưỡng; lưu cả phương án không cải thiện.
- [x] Chọn cấu hình theo CV phát triển, có seed phụ và replay.
- [x] Fit toàn bộ train, xuất CSV hợp lệ và giữ đúng bản người dùng báo Public 0.67610.
- [x] Cung cấp code, cấu hình, nguồn ngoài, hướng dẫn refit và bảng kết quả.
- [x] Soạn nội dung phần model trong [MODEL_REPORT.md](MODEL_REPORT.md).
- [ ] Hai người làm model kiểm tra/hiểu nội dung, ghi đóng góp thật và ghép phần viết vào report chung.

Đây là checklist sản phẩm bàn giao, không phải bảng chấm điểm hoặc xác nhận đóng góp cá nhân. Mốc local >0.66600 chưa đạt; quyết định hiện tại là chốt model theo yêu cầu người dùng.

## Giao file nào cho ai?

| Người nhận | File và mục cần dùng |
|---|---|
| Hai người model | [MODEL_REPORT.md](MODEL_REPORT.md), [final_model.json](../config/final_model.json), [final_choices.json](../runs/specter2_title_focus_round19/final_choices.json), năm module lõi ở gốc |
| Người metric/validation/repo | [REPRODUCE.md](REPRODUCE.md), [PROJECT_MAP.md](PROJECT_MAP.md), `run_model.py`, [fold scores](../runs/report_assets_0_67610/fold_scores.csv), hai bộ OOF/fold manifests và replay |
| Người EDA | `train.csv`, `test_clean.csv`, [data audit](../runs/report_assets_0_67610/data_audit.csv), [nhãn](../runs/report_assets_0_67610/label_distribution.csv), [venue](../runs/report_assets_0_67610/venue_distribution.csv), [Data](Data.md) |
| Người error analysis | [ví dụ lỗi OOF](../runs/report_assets_0_67610/oof_error_examples.csv), [lựa chọn theo nhãn](../runs/report_assets_0_67610/selection_by_label.csv), [venue diagnostics](../runs/report_assets_0_67610/oof_venue_metrics.csv), [OOF đầy đủ](../runs/specter2_title_focus_round19/oof.csv) |
| Người ghép report | [report.md](report.md), [Rules](Rules.md), [MODEL_REPORT.md](MODEL_REPORT.md), [local comparison](../runs/report_assets_0_67610/local_comparison.csv), [phản hồi Public](../runs/kaggle_public_0_67610/feedback.json) |

## Việc cả nhóm cần xác nhận trước khi nộp

1. Tên team Kaggle, 5 họ tên/MSSV, đóng góp thật của từng thành viên.
2. GitHub URL, final commit hash, submission identifier của bản được chọn và việc chọn final submission trên Kaggle.
3. Phần EDA/error analysis có giải thích từ bằng chứng; phần metric phân biệt Public, Private và CV phát triển.
4. Các thành viên hiểu toàn bộ pipeline, đặc biệt regression target, chuẩn hóa train-fold và quy tắc priority=0.
5. Ghép, rà citation/hình/bảng và kiểm tra report theo rubric. Report mẫu cũ ở `doc/archive/report_initial.md` không đại diện cho kết quả cuối.
