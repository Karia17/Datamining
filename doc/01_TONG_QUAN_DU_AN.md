# 01. Tổng quan dự án

[Danh mục tài liệu](README.md) · [Tiếp theo: đọc code](02_HUONG_DAN_DOC_CODE.md)

## Bài toán và trạng thái

Mỗi dòng là một bài báo. Model học từ tiêu đề và nhãn sở thích `Label` từ 1 đến 5 để tạo `priority` cho test:

- `priority = 0`: không đề xuất đọc.
- `priority > 0`: đề xuất đọc; điểm lớn hơn được đọc trước.

Có 2.494 bài train và 596 bài test. Model cuối chỉ dùng tiêu đề, đã chốt ngày 13/11/2026 để làm báo cáo. Public 0.67610 do người dùng báo bằng ảnh. Q/R/S, CV và giới hạn nằm trong [báo cáo model](04_BAO_CAO_MODEL.md).

## Model gồm những phần nào?

| Nhánh | Biểu diễn tiêu đề | Model học nhãn train |
|---|---|---|
| TF-IDF | Từ và cụm ký tự | Ridge |
| MiniLM | Vector 384 chiều | SVR |
| MPNet | Vector 768 chiều | SVR |
| SPECTER2 | Proximity/regression, mỗi adapter 768 chiều | Một SVR dùng trung bình hai RBF kernel |

Ba nhánh đầu trộn thành **baseline**. Baseline vừa là mốc đối chứng vừa tham gia model cuối. Điểm cuối trộn baseline và SPECTER2, rồi áp ngưỡng và sigmoid. Encoder pretrained được giữ cố định; Ridge/SVR học nhãn train.

Model cuối không có kNN, clustering hay itemset. Phần khám phá dữ liệu của nhóm làm riêng trong `analysis/`.

## Bản đồ thư mục

| Vị trí | Vai trò |
|---|---|
| [run_model.py](../run_model.py) | Điểm chạy chung: verify, predict, replay, test, report-assets |
| [model/](../model/) | Code đang dùng: dữ liệu, model, metric và workflow |
| [config/final_model.json](../config/final_model.json) | Cấu hình chốt, liên kết run, submission và hash |
| [train.csv](../train.csv), [test_clean.csv](../test_clean.csv) | Hai bảng dữ liệu gốc |
| [cache/](../cache/) | Hai `.npy` MiniLM/MPNet và hai ZIP SPECTER2 |
| [submissions/](../submissions/) | CSV đã lưu; bản chốt là `submission_next_067_20261113.csv` |
| [runs/](../runs/) | Cấu hình, OOF, bảng điểm và lịch sử các vòng |
| [results/](../results/) | Baseline và folds lịch sử |
| [analysis/](../analysis/) | EDA, itemset/clustering và phân tích lỗi |
| [scripts/validation/](../scripts/validation/) | Audit, hash, kiểm chứng và xuất bảng |
| [scripts/preparation/](../scripts/preparation/) | Chuẩn bị dữ liệu và embedding |
| [scripts/experiments/](../scripts/experiments/), [scripts/history/](../scripts/history/) | Thử nghiệm và tổng hợp lịch sử |
| [tests/](../tests/) | Kiểm thử, đối chiếu code gốc và chống dùng nhãn validation |
| [notebooks/](../notebooks/), [colab_inputs/](../colab_inputs/) | Notebook GPU và gói đầu vào tạo cache |

## Tìm bằng chứng ở đâu?

| Cần tìm | Vị trí |
|---|---|
| Rule cuối, OOF và scores seed chính | [specter2_title_focus_round19](../runs/specter2_title_focus_round19/) |
| Seed phụ | [specter2_title_focus_seed20261113](../runs/specter2_title_focus_seed20261113/) |
| Replay gốc | [specter2_title_focus_round19_replay](../runs/specter2_title_focus_round19_replay/) |
| Public và snapshot CSV | [kaggle_public_0_67610](../runs/kaggle_public_0_67610/) |
| Bảng báo cáo và phân tích lỗi | [report_assets_0_67610](../runs/report_assets_0_67610/) |
| Provenance và model locks | [specter2_preparation](../runs/specter2_preparation/), [specter2_regression_preparation](../runs/specter2_regression_preparation/) |

## Code hiện hành và code lịch sử

Đọc `model/` để hiểu và chạy model. Năm module gốc `optimize_ensemble.py`, `evaluate_specter2.py`, `evaluate_dual_adapter.py`, `evaluate_kernel_loss.py`, `evaluate_title_focus.py` giữ nguyên để đối chiếu hash/thuật toán. Cuối `evaluate_title_focus.py` có import thay hàm prediction/grid từ `evaluate_kernel_loss.py`; cần đọc đúng hàm được dùng cuối cùng.

Không chạy lần lượt runner lịch sử: một số còn dùng đường dẫn cũ hoặc ghi output đã hoàn tất. Dùng lệnh trong [hướng dẫn chạy](03_HUONG_DAN_CHAY.md).

Hai ZIP SPECTER2 đã chuyển từ gốc vào `cache/`, giữ nguyên bytes và SHA-256. Mapping nằm trong [bản đồ lưu trữ](archive/PROJECT_MAP_20261117.md) và [file_moves.json](../runs/project_handoff_20261113/file_moves.json). Manifest/snapshot trong `runs/` giữ nguyên đường dẫn lịch sử.
