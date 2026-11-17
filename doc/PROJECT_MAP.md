# Bản đồ project sau khi chốt model

## Điểm bắt đầu cho người mới

Đọc [HUONG_DAN_DOC_CODE.md](HUONG_DAN_DOC_CODE.md). Code chạy model hiện nằm trong:

| File | Trách nhiệm |
|---|---|
| `model/pipeline.py` | Các nhánh Ridge/SVR, kernel SPECTER2 và phép trộn; nên đọc đầu tiên |
| `model/data.py` | Đọc dữ liệu/cache, ghép ID và ghi submission |
| `model/evaluation.py` | Q/R/S và phép chọn rule inner CV |
| `model/workflows.py` | Trình tự refit và replay từ cấu hình đã lưu |
| `run_model.py` | Nhận lệnh terminal và gọi các chức năng |

Các mục bên dưới ghi cả code gốc để tra cứu lịch sử. Năm module ở gốc vẫn cần cho audit/tests; thuật toán fit/predict/replay hiện dùng các hàm mới trong `model/`.

## Các khu vực và mục đích

| Vị trí | Vai trò | Cần để chạy model cuối? | Cần cho report? |
|---|---|---|---|
| `run_model.py` | CLI kiểm tra, refit, replay, test, xuất bảng | Có | Hướng dẫn tái lập |
| `config/final_model.json` | Khóa bản đã chốt, source run, quy tắc và hash | Có | Cấu hình cuối |
| Năm module lõi ở gốc | Pipeline model/metric đã khóa nguồn | Có | Mô tả thuật toán |
| `train.csv`, `test_clean.csv` | Dữ liệu đúng bản đã audit | Có | Data analysis |
| `cache/*_74ac9e973bcd0e15.npy` | Hai embedding baseline | Có | Nêu nguồn/cách mã hóa |
| `specter2_cache.zip`, `specter2_regression_cache.zip` | Hai cache adapter, có ID/split/provenance | Có | Nêu revision/cấu hình |
| `submissions/` | Các CSV bất biến; bản cuối có tên `submission_next_067_20261113.csv` | Đối chiếu refit | Định danh bản nộp |
| `runs/specter2_title_focus_round19/` | Bằng chứng chính: cấu hình, OOF, scores, submission | Có | Quan trọng nhất |
| `runs/specter2_title_focus_seed20261113/` | Đánh giá quy trình trên seed phụ | Verify/replay | Độ biến thiên |
| `runs/specter2_title_focus_round19_replay/` | Replay gốc | Verify | Bằng chứng tái lập |
| `runs/kaggle_public_0_67610/` | Snapshot CSV/cấu hình và phản hồi Public | Verify | Điểm Kaggle |
| `runs/report_assets_0_67610/` | 8 bảng suy ra từ dữ liệu và OOF đã có | Không | Dùng trực tiếp, kèm giải thích |
| `runs/project_handoff_20261113/` | Mapping di chuyển, refit/replay sau sắp xếp | Không | Bằng chứng bàn giao |
| `runs/specter2_preparation/`, `runs/specter2_regression_preparation/` | Papers, provenance, model locks | Hai model locks bắt buộc | Nguồn và cache |
| Các `runs/` còn lại | Các vòng thử nghiệm và dữ liệu thu thập | Không cho refit cuối | Lịch sử, ablation, giới hạn |
| `results/` | Baseline lịch sử, hashes và fixed folds | Một phần bắt buộc | Baseline đối chiếu |
| `notebooks/`, `colab_inputs/`, `doc/colab/` | Tạo lại cache GPU từ gói dữ liệu cũ | Chỉ khi thiếu cache | Mô tả feature extraction |
| `scripts/preparation/` | Chuẩn bị embedding/văn bản/notebook | `prepare-baseline` dùng hai script | Nguồn/cách chuẩn bị |
| `scripts/experiments/` | Các runner khảo sát trước khi chốt | Không | Giải thích thí nghiệm |
| `scripts/analysis/` | Audit, tổng hợp và export lịch sử | `run_model.py` dùng `export_kaggle_candidate.audit_run` | Bằng chứng lịch sử |
| `tests/` | Kiểm thử pipeline | Khi chạy `test` | Mô tả kiểm tra |
| `doc/archive/`, `archive/logs/` | Tài liệu và log cũ | Không | Chỉ tham khảo lịch sử |
| `.venv/`, `.venv_specter/`, `tmp/`, `__pycache__/` | Môi trường và file tạm trên máy | `.venv` chạy local | Không đưa vào report/Git |
| `.secrets/` | Thông tin xác thực cục bộ | Không cần model cuối | Không đưa vào Git/gói nhóm |

## Năm module tham chiếu gốc

| Module | Đọc phần nào? |
|---|---|
| `optimize_ensemble.py` | `metric`, `fold_indices`, `Predictions`, `validate_submission`: metric, TF-IDF/Ridge, embedding/SVR, chuẩn hóa và kiểm tra CSV |
| `evaluate_specter2.py` | `load_cache`: kiểm tra provenance/hash và ghép `(split,id)`; pipeline SPECTER2 gốc |
| `evaluate_dual_adapter.py` | `load_combined`: ghép embedding proximity/regression của cùng bài |
| `evaluate_kernel_loss.py` | `grid`, `predictions`: target gain/worthwhile, RBF kernels, SVR epsilon và chuẩn hóa |
| `evaluate_title_focus.py` | `select`, `priority`, `run`: giới hạn title-only, chọn quy tắc inner CV, outer scores và fit cuối |

Ở cuối `evaluate_title_focus.py`, hàm prediction/grid được lấy từ `evaluate_kernel_loss.py`; khi giải thích model cuối phải theo hàm được import cuối file. Không diễn giải grid Ridge/SVR ban đầu ở đầu file như cấu hình cuối đang chạy.

Giữ vị trí và bytes của năm module vì design lịch sử kiểm tra SHA-256, các import và loader dùng đường dẫn tương đối. Hai CSV và hai ZIP cache ở gốc cũng là đầu vào cố định của loader. Đây là phần bố cục có chủ đích để tái lập bản đã nộp.

## Tài liệu lịch sử và đường dẫn cũ

52 file được di chuyển và kiểm tra hash ngay sau khi chuyển. Mapping nằm trong [file_moves.json](../runs/project_handoff_20261113/file_moves.json). Các manifest/run đã hoàn tất giữ nguyên nên có thể chứa đường dẫn cũ; dùng mapping khi tra cứu. Một test được cập nhật đường dẫn notebook. Các công cụ dựng notebook trong `scripts/preparation/` được cập nhật đường dẫn thư mục mới; không sửa encoder nhúng trong notebook hay model lõi.

Các runner lịch sử trong `scripts/experiments/` và `scripts/analysis/` có thể tham chiếu tên file cũ hoặc output đã hoàn tất. Chúng được giữ để đọc và đối chiếu lịch sử; điểm chạy được hỗ trợ cho bản chốt là `run_model.py`. Không chạy toàn bộ thư mục này theo thứ tự.

## Bảng report

- `local_comparison.csv`: baseline và quy trình chốt, hai seed, mean Q/R/S và SD theo fold.
- `fold_scores.csv`: kết quả từng fold; dùng để phân tích biến thiên, không chỉ báo mean.
- `selection_by_label.csv`: số chọn/bỏ theo nhãn từ OOF seed chính.
- `oof_error_examples.csv`: hai false positive ưu tiên cao và hai worthwhile bị bỏ có nhãn cao nhất mỗi fold.
- `oof_venue_metrics.csv`: Q/R/S trong từng fold/venue, xếp lại trong nhóm; không cộng thành điểm toàn tập.
- `label_distribution.csv`, `venue_distribution.csv`, `data_audit.csv`: EDA mô tả cơ bản, chưa thay thế insights và biểu đồ của thành viên phụ trách EDA.
- `provenance.json`: nguồn, hash bảng và cách tính; `verified_evidence.json`: audit dữ liệu/model/OOF.

Chỉ số trong các bảng là local CV phát triển. Không tự gán Q/R local cho Public 0.67610.
