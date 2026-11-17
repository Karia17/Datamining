# 03. Hướng dẫn chạy và tái lập

[Danh mục tài liệu](README.md) · [Tiếp theo: báo cáo model](04_BAO_CAO_MODEL.md)

Chạy tại thư mục gốc project, dùng Python 3.12 trong `.venv`. Các lệnh dưới đây tái lập model đã chốt.

## 1. Môi trường

Máy hiện tại dùng trực tiếp `.\.venv\Scripts\python.exe`, không cần activate. Trên máy mới:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

Nếu không có `py`, dùng đường dẫn tới Python 3.12 đã cài. Phiên bản khóa trong [requirements.txt](../requirements.txt); máy đã kiểm tra dùng Python 3.12.10. CLI kiểm tra phiên bản thư viện trước predict/replay.

## 2. File cần mang sang máy khác

Chuyển code gồm `model/`, `scripts/`, `tests/`, `run_model.py`, năm module gốc và `config/final_model.json`. File lớn bị Git ignore phải chuyển riêng:

| Nhóm | File/thư mục cần có |
|---|---|
| Dữ liệu | `train.csv`, `test_clean.csv` |
| Baseline | `cache/minilm_74ac9e973bcd0e15.npy`, `cache/mpnet_74ac9e973bcd0e15.npy` |
| SPECTER2 | `cache/specter2_cache.zip`, `cache/specter2_regression_cache.zip` |
| Baseline lịch sử | `results/run_manifest.json`, `results/fold_manifest.json` |
| Run chốt | `runs/specter2_title_focus_round19/`, `runs/specter2_title_focus_seed20261113/`, `runs/specter2_title_focus_round19_replay/`, `runs/kaggle_public_0_67610/` |
| Model locks | `runs/specter2_preparation/model_lock.json`, `runs/specter2_regression_preparation/model_lock.json` |
| CSV chốt | `submissions/submission_next_067_20261113.csv` |

Test integration còn dùng notebook, `runs/minilm_original_text_embeddings/` và `runs/specter2_preparation/papers.csv`. Không chuyển `.venv/`, `.venv_specter/`, `.secrets/`, API key, `tmp/` hay `__pycache__/`. Model cuối không gọi API lấy abstract.

## 3. Chọn đúng lệnh

| Lệnh | Mục đích | Có fit model? |
|---|---|---|
| `verify` | Kiểm tra hash, CSV, Q/R/S từ OOF, folds và replay đã lưu | Không |
| `test` | Kiểm thử code và đối chiếu với module gốc | Fixture nhỏ |
| `predict` | Fit toàn train theo rule cuối, xuất và so CSV | Có |
| `replay` | Chạy outer folds theo rule inner đã lưu rồi refit cuối | Có, không search |
| `report-assets` | Xuất 8 bảng từ dữ liệu/OOF đã có | Không |

```powershell
.\.venv\Scripts\python.exe run_model.py verify
.\.venv\Scripts\python.exe run_model.py test
.\.venv\Scripts\python.exe run_model.py predict --out runs/team_refit
.\.venv\Scripts\python.exe run_model.py replay --seed 20261111 --out runs/team_replay_primary
.\.venv\Scripts\python.exe run_model.py replay --seed 20261113 --out runs/team_replay_secondary
.\.venv\Scripts\python.exe run_model.py report-assets --out runs/team_report_assets
```

Mỗi `--out` phải là thư mục **chưa tồn tại** trong `runs/`; nếu tên trên đã có, chọn tên khác. Không chạy hàm `run()` lịch sử trong `scripts/` chỉ để kiểm tra import vì chúng có thể ghi lại artifact cũ.

## 4. Kiểm tra kết quả

`predict` tạo `submission.csv`, `verification.json`, `readable_source.json`. CSV mong đợi có 596 ID đúng thứ tự test, 336 priority dương, 260 bằng 0, không NaN/Inf hoặc giá trị âm. SHA-256:

```text
80ad8ac82e59291762793ec4c9fba771ea4272a0237c4b83b8cf65496867f63d
```

Trên Colab/Linux có thể lệch số học nhỏ so với Windows. CLI `predict` mặc định vẫn yêu cầu khớp bytes. Tùy chọn `--allow-numerical-match` (notebook đã bật) chỉ chấp nhận sai số tuyệt đối <=1e-10, rtol=0, đúng ID/thứ tự, finite/không âm và giữ nguyên cả chọn/bỏ lẫn thứ tự đọc. File kiểm chứng phân biệt `verification_mode=exact_bytes` với `numerical_equivalence`; trường `matches_selected_submission` vẫn là false nếu khác hash. Không sửa hash hoặc CSV gốc. Replay vẫn kiểm tra bytes nghiêm ngặt.

`replay` tạo scores, OOF, choices, submission và `replay_verification.json`. Ba file `fold_scores.csv`, `oof.csv`, `submission_candidate.csv` phải khớp run nguồn tương ứng. Điểm mong đợi ở [bảng kết quả model](04_BAO_CAO_MODEL.md#6-kết-quả-đối-chứng-cùng-điều-kiện).

Bản nộp chốt dùng seed chính 20261111. Seed phụ đánh giá độ nhạy và có thể chọn rule full-train khác; không dùng CSV seed phụ thay bản chốt. Khi khác hash, kiểm tra dữ liệu/cache/phiên bản và sai lệch; không sửa hash mong đợi để báo thành công.

## 5. Khi thiếu cache

Ưu tiên lấy đúng file đã dùng thay vì encode lại. Nếu cần dựng lại MiniLM/MPNet, lệnh sau bỏ qua cache đã tồn tại và dùng revision ghim; có thể cần mạng:

```powershell
.\.venv\Scripts\python.exe run_model.py prepare-baseline
```

Với SPECTER2, xem [hướng dẫn Colab chung](colab/HUONG_DAN_TAO_CACHE.md). Thay GPU/package có thể làm khác fingerprint và bytes dù cùng revision; tái lập bytes trên máy mới chưa được kiểm chứng.

## 6. Thời gian và tương thích đường dẫn

Lần bàn giao đã đo trên Windows 11, Python 3.12.10, CPU `Intel64 Family 6 Model 170 Stepping 4`, 18 logical CPUs, thư viện tính toán một thread: refit **11,52 giây**, replay seed chính **47,65 giây**. Thời gian gồm đọc cache + fit/predict; không gồm tạo embedding, verify đầu vào, cài dependency hoặc search. Peak RAM và tổng thời gian tạo cache GPU chưa đo.

Nguồn: [refit verification](../runs/project_handoff_20261113/refit/verification.json), [replay verification](../runs/project_handoff_20261113/replay_primary/replay_verification.json). Không dùng runtime 26,9 giây của report Ridge cũ cho model cuối.

Hai ZIP SPECTER2 ở `cache/`; verify vẫn kiểm tra hash gốc. Khi gọi `evaluate_specter2.load_cache` để đối chiếu, truyền đường dẫn mới tường minh. Năm module gốc, manifest và snapshot giữ nguyên; đường dẫn Windows trong design được verify đối chiếu theo basename. Mapping nằm trong [kho lưu trữ](archive/README.md).

## 7. Chạy trên Google Colab

Mở [FINAL_MODEL_Colab.ipynb](../notebooks/FINAL_MODEL_Colab.ipynb), chọn Run all và upload [final_model_inputs.zip](../handoff/colab/final_model_inputs.zip) khi được hỏi. Gói đầu vào khoảng 50,54 MiB, gồm dữ liệu/cache và bằng chứng đã có. Notebook dùng CPU, khôi phục code, cài môi trường riêng, verify và refit để tải CSV. Bật `RUN_REPLAY=True` nếu cần chạy lại evaluation theo folds/rule đã lưu.

Xem [hướng dẫn Colab cho model cuối](../handoff/colab/README.md). Đã kiểm chứng luồng notebook bằng gói giải nén trên local; chưa chạy trực tiếp trên Colab/Linux hoặc thử bước cài môi trường qua mạng. Notebook báo lỗi nếu khác bytes, không tự thay hash. Các notebook SPECTER2 GPU là công cụ tạo embedding riêng, không cần chạy lại để dùng notebook này.
