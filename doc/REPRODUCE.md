# Chạy lại model đã chốt và lấy số liệu report

**Cập nhật cách tổ chức code:** `predict/replay` dùng bản dễ đọc trong `model/`. Cần chuyển thêm toàn bộ thư mục này và `scripts/validation/project_support.py` khi bàn giao. Các lệnh và phương pháp giữ nguyên; audit vẫn sử dụng các module và bằng chứng gốc. Xem [Hướng dẫn đọc code](HUONG_DAN_DOC_CODE.md).

## 1. Các mức tái lập

| Lệnh | Thực hiện | Có train? |
|---|---|---|
| `verify` | SHA-256 dữ liệu/cache/source/submission, tính lại Q/R/S từ OOF, kiểm tra fold/group và replay đã lưu | Không |
| `predict` | Đọc embedding có sẵn, fit lại toàn bộ train bằng quy tắc cuối, sinh CSV, so hash với bản chốt | Có, quy tắc cố định |
| `replay` | Fit lại từng outer fold bằng lựa chọn inner đã lưu và fit cuối; so scores/OOF/CSV với run gốc | Có, không tìm thêm tham số |
| `report-assets` | Xuất 8 bảng từ dữ liệu và OOF đã lưu | Không |
| `test` | Các kiểm thử cache, model, fold isolation, phép trộn, Colab và credential handling | Các fixture nhỏ |
| `prepare-baseline` | Sinh MiniLM/MPNet embedding nếu thiếu | Encoder pretrained đóng băng, không học nhãn |

Model được chốt theo quyết định người dùng. Không cần chạy lại search hoặc thu thập abstract để viết report.

Từ ngày 17/11/2026, audit/export nằm trong `scripts/validation/`, script tổng hợp cũ ở `scripts/history/`; xem [mapping](PROJECT_MAP.md#mapping-bổ-sung-ngày-17112026). `model/evaluation.py` vẫn chứa metric/chọn rule cho pipeline. Người phụ trách metric cần kiểm tra cả file này và công cụ validation. Khi refactor, không chạy các hàm `run()` lịch sử vì chúng có thể ghi artifact/cache cũ; `verify` và `test` là hai lệnh kiểm chứng hiện hành.

## 2. Cài môi trường

Máy đã có `.venv`: dùng trực tiếp `.\.venv\Scripts\python.exe`, không cần activate hoặc sửa ExecutionPolicy.

Máy mới: cài Python 3.12 64-bit rồi mở PowerShell tại thư mục gốc project:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

Nếu Windows không nhận `py -3.12`, gọi executable Python 3.12 đã cài bằng đường dẫn đầy đủ. Không sử dụng Python mặc định có phiên bản khác để kết luận tái lập chính xác.

Phiên bản đã kiểm tra: Python 3.12.10, numpy 2.3.5, pandas 2.2.3, scipy 1.17.0, scikit-learn 1.8.0, onnxruntime 1.23.2, tokenizers 0.22.2, threadpoolctl 3.6.0.

## 3. File cần có

Để dùng toàn bộ các lệnh được hỗ trợ, chuyển code/docs và bằng chứng trong repo; file lớn bị Git ignore cần chuyển riêng:

- `train.csv`, `test_clean.csv`.
- `cache/minilm_74ac9e973bcd0e15.npy`, `cache/mpnet_74ac9e973bcd0e15.npy`.
- `specter2_cache.zip`, `specter2_regression_cache.zip` ở gốc.
- `config/final_model.json`, năm module lõi, `run_model.py`, `scripts/validation/export_kaggle_candidate.py`.
- `results/run_manifest.json`, `results/fold_manifest.json`.
- Các thư mục `runs/specter2_title_focus_round19/`, `runs/specter2_title_focus_seed20261113/`, `runs/specter2_title_focus_round19_replay/`, `runs/kaggle_public_0_67610/`.
- `runs/specter2_preparation/model_lock.json`, `runs/specter2_regression_preparation/model_lock.json`.
- `submissions/submission_next_067_20261113.csv`.

Chạy `test` còn cần các module trong `scripts/`, `tests/`, notebook và fixture cache lịch sử: `runs/minilm_original_text_embeddings/`, `runs/specter2_preparation/papers.csv`. Đây là kiểm thử integration sử dụng artifact có sẵn, không phải suite tối thiểu chỉ cài package là chạy được.

Không cần chuyển `.venv/`, `.venv_specter/`, `.secrets/`, `tmp/`, `__pycache__/` hay API key. Mô hình đã chốt không gọi API OpenAlex/Semantic Scholar.

## 4. Lệnh chuẩn

Chạy từ thư mục gốc. Các tên output dưới đây là ví dụ; nếu đã tồn tại hãy chọn tên mới.

```powershell
.\.venv\Scripts\python.exe run_model.py verify
.\.venv\Scripts\python.exe run_model.py predict --out runs/team_refit
.\.venv\Scripts\python.exe run_model.py replay --seed 20261111 --out runs/team_replay_primary
.\.venv\Scripts\python.exe run_model.py replay --seed 20261113 --out runs/team_replay_secondary
.\.venv\Scripts\python.exe run_model.py report-assets --out runs/team_report_assets
.\.venv\Scripts\python.exe run_model.py test
```

`predict` sinh `submission.csv` và `verification.json`. CSV được fit từ dữ liệu, không sao chép bản nộp. Dự đoán phải có 596 dòng, 336 priority dương, 260 bằng 0; hash mong đợi:

```text
80ad8ac82e59291762793ec4c9fba771ea4272a0237c4b83b8cf65496867f63d
```

`replay` tạo `fold_scores.csv`, `comparison.csv`, `oof.csv`, `choices.json`, `final_choices.json`, `submission_candidate.csv` và `replay_verification.json`.

Kết quả mong đợi cho family `inner_selected`:

| Seed | Mean Q | Mean R | Mean S | SD của S qua 5 folds |
|---|---:|---:|---:|---:|
| 20261111 | 0.5678333942502958 | 0.7718628170425991 | 0.6537722484225925 | 0.0039260106408791 |
| 20261113 | 0.5580431448872515 | 0.7856263345025303 | 0.6522262989375351 | 0.0026192507089152 |

Mean S là trung bình S tính riêng trên từng outer fold, không phải harmonic mean của mean Q/R hoặc xếp hạng gộp toàn bộ OOF. SD là biến thiên qua 5 folds phụ thuộc nhau, không phải khoảng tin cậy độc lập.

CSV dùng nộp là bản full-train rule từ **seed chính**. Seed phụ đánh giá lại quy trình chọn tham số và có thể chọn full-train rule khác; không lấy CSV seed phụ thay bản đã chốt.

## 5. Khi thiếu embedding

Ưu tiên dùng đúng cache đã được hash trong manifest để tái lập bytes. Nếu cần dựng lại baseline:

```powershell
.\.venv\Scripts\python.exe run_model.py prepare-baseline
```

Lệnh dùng revision đã ghim và mạng để tải encoder khi thiếu. Nó bỏ qua embedding đã có, không tự ghi đè cache.

Nếu thiếu cache SPECTER2:

1. Mở `notebooks/SPECTER2_Colab.ipynb` và `notebooks/SPECTER2_Regression_Colab.ipynb` trên Colab.
2. Lần lượt upload `colab_inputs/specter2_colab_input.zip` và `colab_inputs/specter2_regression_input.zip`; chạy GPU theo [hướng dẫn proximity](colab/SPECTER2_HUONG_DAN.md) và [regression](colab/SPECTER2_REGRESSION_HUONG_DAN.md).
3. Đưa hai ZIP kết quả về gốc project. Gói input không chứa nhãn; notebook tạo embedding, không fine-tune mô hình.

Thay phiên bản GPU/package hoặc môi trường encode có thể làm khác fingerprint/hash, dù revision giống nhau. `verify` cố ý báo lỗi nếu cache không khớp bản chốt. Khi đó cần so sai lệch theo ID, lựa chọn, thứ tự và priority trong một run mới; không sửa hash mong đợi để tuyên bố tái lập thành công. Tính đúng bytes trên máy mới chưa được kiểm chứng.

## 6. Hardware và thời gian đã đo

Kiểm tra sau sắp xếp chạy trên Windows 11 (build 26300), Python 3.12.10; CPU báo `Intel64 Family 6 Model 170 Stepping 4`, 18 logical CPUs; thư viện tính toán giới hạn một thread.

- Refit với cache có sẵn: **11,52 giây** cho đọc cache + fit + predict; không tính verify đầu vào, cài dependency, tạo embedding hoặc search.
- Replay seed chính: **47,65 giây** cho phần chạy lại 5 folds và fit cuối bằng quy tắc đã lưu; không phải toàn bộ chi phí tìm mô hình.
- Dự trù trên máy tương tự: refit khoảng vài chục giây, replay khoảng một vài phút. Đây là ước tính, phụ thuộc máy/cache.
- Peak RAM, thời gian end-to-end tạo cả cache GPU và tổng thời gian mọi vòng tìm kiếm chưa được đo trong lượt bàn giao.

Bằng chứng: [refit](../runs/project_handoff_20261113/refit/verification.json), [replay](../runs/project_handoff_20261113/replay_primary/replay_verification.json). Không sử dụng runtime 26,9 giây của report mẫu cũ để mô tả model này.

## 7. Kết quả chưa thể suy ra

- Public 0.67610 lấy từ ảnh người dùng; local không có hidden labels để tính lại điểm đó.
- Private score/xếp hạng/điểm môn chưa biết.
- Replay chứng minh tính nhất quán từ cùng dữ liệu/cache/config; không chứng minh tổng quát hóa.
- Cả hai seed là development CV sau nhiều lần thử. Local >0.66600 chưa đạt.
- Baseline lịch sử 0.6472549303 chưa tái lập chính xác trên cache Windows. Baseline đối chứng cùng điều kiện hiện tại là 0.6469704980.

Các tên đường dẫn Windows tuyệt đối trong design cũ được CLI kiểm tra theo basename và hash của code tương ứng. CLI giữ design gốc và ghi root thực tế vào bằng chứng replay; không sửa manifests lịch sử.
