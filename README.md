# CO3029 — mô hình đã chốt, Kaggle Public 0.67610

Ngày 13/11/2026, người phụ trách model chốt bản người dùng đã nộp với **Public 0.67610** (`submission(8).csv` trên ảnh Kaggle). Trạng thái hiện tại là bàn giao model và chuẩn bị report. Điểm Private chưa có; CV phát triển là **0.6537722484 / 0.6522262989** trên hai seed. Mục tiêu local cũ >0.66600 chưa đạt và đã dừng tối ưu theo quyết định của người dùng.

Bài toán là đề xuất và sắp thứ tự đọc bài báo theo sở thích của một nhà nghiên cứu. Model học nhãn 1–5 từ train để tạo `priority` cho test: 0 nghĩa là không đề xuất, số dương lớn hơn được đọc trước.

## Đọc gì trước?

**Mới học code model:** bắt đầu với [Hướng dẫn đọc code](doc/HUONG_DAN_DOC_CODE.md), rồi đọc [model/pipeline.py](model/pipeline.py). Phần thuật toán đã được viết lại bằng hàm rõ tên và comment tiếng Việt. `run_model.py` chỉ còn điều phối lệnh; `predict` và `replay` dùng code mới trong `model/`.

| Bạn cần làm gì? | Mở file nào? |
|---|---|
| Xem phần đã làm so với phân công 5 người | [Bàn giao cho nhóm](doc/TEAM_HANDOFF.md) |
| Viết phần model | [Nội dung model để ghép report](doc/MODEL_REPORT.md) |
| Tìm code, dữ liệu, bảng số liệu và notebook | [Bản đồ thư mục](doc/PROJECT_MAP.md) |
| Chạy lại model và đánh giá | [Hướng dẫn tái lập](doc/REPRODUCE.md) |
| Tổng hợp báo cáo cả nhóm | [Điểm bắt đầu report](doc/report.md) |
| Xem đúng bản đã chốt | [Submission 0.67610](submissions/submission_next_067_20261113.csv), [cấu hình khóa](config/final_model.json) |
| Lấy bảng Q/R/S, EDA cơ bản, ví dụ lỗi OOF | [Bảng phục vụ report](runs/report_assets_0_67610/) |

## Chạy nhanh trên máy hiện tại

Chạy từ thư mục gốc bằng Python 3.12 trong `.venv`:

```powershell
# Kiểm tra dữ liệu, mã nguồn, cache, CSV và điểm OOF; không train
.\.venv\Scripts\python.exe run_model.py verify

# Fit lại trên toàn bộ train bằng quy tắc đã chốt, sinh CSV mới và đối chiếu hash
.\.venv\Scripts\python.exe run_model.py predict --out runs/my_refit

# Chạy lại 5 outer folds bằng cấu hình đã lưu; không tìm thêm tham số
.\.venv\Scripts\python.exe run_model.py replay --seed 20261111 --out runs/my_replay

# Kiểm thử pipeline
.\.venv\Scripts\python.exe run_model.py test
```

Mỗi `--out` phải là thư mục **chưa tồn tại** bên trong `runs/`. Không ghi đè submission đã nộp hay kết quả cũ. `predict` thực sự fit model từ train và embedding; `verify` chỉ đọc bằng chứng đã lưu.

## Thư mục

```text
config/                   Cấu hình chốt và liên kết bằng chứng
model/                    Code model dễ đọc: pipeline, dữ liệu, metric, workflow
doc/                      Phân công, phần model, hướng dẫn, yêu cầu môn
  colab/                  Hướng dẫn tạo hai cache SPECTER2
  archive/                Report và tài liệu trước khi chốt
notebooks/                Notebook Colab đã dùng
colab_inputs/             Hai gói dữ liệu upload Colab, không chứa nhãn
submissions/              CSV đã nộp/giữ lại, bất biến
scripts/
  preparation/            Chuẩn bị văn bản, encoder, notebook và cache
  experiments/            Các phương án đã khảo sát
  validation/             Audit, reproducibility, verification và exporter
  history/                Script tổng hợp các giai đoạn thử nghiệm cũ
analysis/
  eda/                    Khu vực thành viên EDA, có README bàn giao
  patterns_clustering/    Khu vực thành viên itemset/clustering, có README
  error_analysis/         Khu vực phân tích lỗi, có README bàn giao
tests/                    Kiểm thử cache, fold isolation, phép trộn, Colab
runs/                     Kết quả từng vòng + bằng chứng mới
results/                  Baseline lịch sử, giữ nguyên
cache/                    Embedding MiniLM/MPNet và encoder cục bộ
archive/logs/             Log cũ
```

Năm module gốc (`evaluate_title_focus.py`, `evaluate_kernel_loss.py`, `evaluate_dual_adapter.py`, `evaluate_specter2.py`, `optimize_ensemble.py`) giữ nguyên để audit và đối chiếu bản đã nộp. Phần fit/predict/replay hiện dùng bản dễ đọc trong `model/`. Hai CSV và hai ZIP cache SPECTER2 vẫn giữ vị trí cũ. Dùng `run_model.py` làm điểm chạy chính; không cần đọc hoặc chạy toàn bộ lịch sử thử nghiệm.

`config/final_model.json`, cache ZIP/NPY, `cache/`, `results/`, `runs/` đã hoàn tất và `submissions/` là bằng chứng cần giữ nguyên. Refactoring cấu trúc không ghi output mới vào các khu vực này. DOCX bàn giao ban đầu nằm trong [doc/archive/](doc/archive/Ban_giao_Datamining_cho_Codex.docx).

| Nhóm phụ trách | Khu vực làm việc và đọc code |
|---|---|
| Model 1 | `model/pipeline.py`: TF-IDF/Ridge; đối chiếu năm module gốc |
| Model 2 | `model/pipeline.py`: embedding/SVR/ensemble; `model/data.py`, `model/workflows.py` |
| Metric/validation/repo | `model/evaluation.py`: Q/R/S và chọn rule trong pipeline; `scripts/validation/`: audit/reproducibility; `tests/` |
| EDA | [analysis/eda/](analysis/eda/README.md) |
| Itemset/clustering và error analysis | [analysis/patterns_clustering/](analysis/patterns_clustering/README.md), [analysis/error_analysis/](analysis/error_analysis/README.md) |

Người metric kiểm tra cả `model/evaluation.py` và `scripts/validation/`. Ba thư mục trong `analysis/` mới có README hướng dẫn, chưa có implementation chính thức; nhóm xác nhận danh tính và đóng góp thực tế.

## Dữ liệu và môi trường

- `train.csv`: 2.494 bài, có `Label`; `test_clean.csv`: 596 bài, không có nhãn. Hash đối chiếu với `results/run_manifest.json`.
- Mô hình cuối dùng **title-only**: TF-IDF + Ridge, MiniLM/MPNet + SVR, hai adapter SPECTER2 kết hợp kernel + SVR. Abstract đã thử nghiệm nhưng không dùng trong submission cuối.
- Python 3.12; phiên bản thư viện khóa trong [requirements.txt](requirements.txt). Thiết lập máy mới và danh sách file tối thiểu: [REPRODUCE.md](doc/REPRODUCE.md).
- Refit/đánh giá từ cache chạy CPU, giới hạn một thread thư viện. Tạo cache SPECTER2 dùng Colab GPU; notebook lưu cấu hình, revision, provenance và checkpoint.
- Nguồn pretrained: [SPECTER2 base](https://huggingface.co/allenai/specter2_base), [proximity adapter](https://huggingface.co/allenai/specter2), [regression adapter](https://huggingface.co/allenai/specter2_regression), [MiniLM](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), [MPNet](https://huggingface.co/sentence-transformers/all-mpnet-base-v2). Revision cụ thể nằm trong model locks và mã chuẩn bị embedding.
- Metadata test dùng để mã hóa từng tiêu đề bằng encoder đóng băng và ghép `(split,id)`. Không fit vocabulary, thống kê chuẩn hóa hay mô hình trên test; chỉ dùng nhãn train.

## Bằng chứng và giới hạn

- [Bản chụp cấu hình + phản hồi Public](runs/kaggle_public_0_67610/feedback.json). Điểm do người dùng cung cấp qua ảnh; chưa có bytes từ Kaggle để đối chiếu độc lập.
- [Vòng 19](runs/specter2_title_focus_round19/), [seed phụ](runs/specter2_title_focus_seed20261113/), [replay gốc](runs/specter2_title_focus_round19_replay/).
- [Kiểm tra sau sắp xếp](runs/project_handoff_20261113/): mapping di chuyển file, refit, replay và thông tin runtime.
- [Tái lập baseline](runs/baseline_repro/REPORT.md): baseline Windows 0.6469704980, chưa khớp chính xác baseline lịch sử 0.6472549303. Không dùng hai số như thể cùng một lần chạy.
- Hai seed đã tham gia phát triển; không gọi là kiểm định độc lập hoặc hứa hẹn điểm Private. Điểm assignment dựa 60% điểm xếp hạng Private và 40% report theo [Rules](doc/Rules.md).

Repo chưa có GitHub URL/final commit tại thời điểm bàn giao. Thành viên phụ trách repo hoàn thiện phần này cùng thông tin team, MSSV và submission ID. `.secrets/`, môi trường ảo, cache lớn và thư mục tạm đã được loại khỏi Git; các artifact lớn cần chuyển riêng kèm hash khi tái lập.
