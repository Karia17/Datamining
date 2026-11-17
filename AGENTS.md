# Datamining CO3029 — model đã chốt

## Quyết định hiện hành

Ngày 13/11/2026 người dùng chốt model với Kaggle Public **0.67610** để làm report. Không tự tiếp tục tối ưu, lấy thêm abstract, tạo cache mới hoặc nộp Kaggle. Mục tiêu local cũ >0.66600 chưa đạt; quyết định dừng tối ưu của người dùng thay thế yêu cầu tiếp tục thử nghiệm trong tài liệu lịch sử.

Bắt đầu ở `doc/README.md`. Đọc `doc/05_BAN_GIAO_NHOM.md`, `doc/01_TONG_QUAN_DU_AN.md`, `doc/04_BAO_CAO_MODEL.md` và `config/final_model.json` để tiếp tục. Tài liệu bàn giao ban đầu còn ở `doc/archive/Ban_giao_Datamining_cho_Codex.docx`; hướng dẫn trước khi chốt được giữ trong `doc/archive/AGENTS_before_freeze.md`.

## Phạm vi của người dùng

Nhóm 5 người: 2 người model; 1 người itemset/clustering + error analysis; 1 người EDA; 1 người metric/validation/repo. Không suy diễn tên hoặc chia phần trăm đóng góp cá nhân từ artifact. Phần model và tài liệu kỹ thuật đã được chuẩn bị, các thành viên cần hiểu và xác nhận phần mình viết.

## Chạy và bảo toàn bằng chứng

- Dùng Python 3.12 trong `.venv` và `requirements.txt`.
- Điểm vào chung: `run_model.py`; xem `doc/03_HUONG_DAN_CHAY.md`.
- Người dùng yêu cầu code dễ hiểu. Fit/predict/replay hiện dùng `model/` với comment tiếng Việt; hướng dẫn học ở `doc/02_HUONG_DAN_DOC_CODE.md`. Năm module gốc là đối chứng bất biến. Khi sửa code mới, kiểm tra tương đương với code gốc và submission; không tự đổi phương pháp/tham số.
- Giữ nguyên `results/`, các run đã hoàn tất, CSV trong `submissions/` và snapshot Public. Kết quả mới vào thư mục mới trong `runs/`.
- Năm module lõi ở gốc được khóa SHA-256 trong design của vòng 19. Không sửa chúng chỉ để đổi cấu trúc thư mục. Mã bổ sung đặt ngoài các module đã khóa.
- Source code thử nghiệm nằm trong `scripts/`; một số đường dẫn trong lịch sử mô tả bố cục cũ. Xem `runs/project_handoff_20261113/file_moves.json` để ánh xạ.
- Audit/reproducibility nằm trong `scripts/validation/`; tổng hợp lịch sử nằm trong `scripts/history/`. Mapping bổ sung ngày 17/11/2026 được giữ trong `doc/archive/PROJECT_MAP_20261117.md`; bản đồ hiện hành ở `doc/01_TONG_QUAN_DU_AN.md`; không sửa mapping hoặc snapshot trong `runs/`.
- `model/evaluation.py` giữ metric Q/R/S; chọn rule lịch sử ở `scripts/history/rule_selection.py`. Kiểm chứng workflow ở `scripts/validation/workflow_checks.py`; người metric kiểm tra cả metric và `scripts/validation/`. `analysis/eda/`, `analysis/patterns_clustering/`, `analysis/error_analysis/` là khu vực bàn giao, chưa có implementation chính thức.
- Khi refactor cấu trúc, giữ nguyên `config/final_model.json`, cache ZIP/NPY, `cache/`, `results/`, `runs/` và `submissions/`; không tạo output mới trong các vùng này.
- Theo yêu cầu người dùng ngày 17/11/2026, hai ZIP SPECTER2 đã chuyển vào `cache/specter2_cache.zip` và `cache/specter2_regression_cache.zip`, giữ nguyên bytes/SHA-256. Loader và verify dùng đường dẫn mới; không sửa module đã khóa hay manifest/mapping lịch sử trong `runs/`.

```powershell
.\.venv\Scripts\python.exe run_model.py verify
.\.venv\Scripts\python.exe run_model.py predict --out runs/new_refit
.\.venv\Scripts\python.exe run_model.py replay --seed 20261111 --out runs/new_replay
.\.venv\Scripts\python.exe run_model.py test
```

## Diễn giải kết quả

- Public 0.67610 do người dùng báo bằng ảnh. Không khẳng định đã kiểm tra bytes trên Kaggle.
- CV phát triển: S=0.6537722484225925 (20261111), S=0.6522262989375351 (20261113). Các fold đã được xem nhiều lần; không gọi là untouched holdout.
- Dùng metric Q/R/S trong `optimize_ensemble.py`, ưu tiên Evaluation chi tiết khi Overview mâu thuẫn. Report rõ Q/R, biến thiên, lỗi đại diện, sources và test metadata use.
- Baseline Windows 0.6469704980297439 khác baseline lịch sử 0.6472549303064479; không tuyên bố tái lập lịch sử chính xác.
- Model cuối title-only, không dùng abstract mở rộng. Regression đóng vai trò substantive, không bắt buộc đủ cả bốn approach.
- CSV đúng 596 ID theo thứ tự, cột `id,priority`, finite và không âm; chỉ học nhãn train. Không suy hidden labels hoặc membership từ Kaggle feedback.
- Giữ `.secrets/` ngoài Git/gói bàn giao; không đọc/in key khi không cần cho nhiệm vụ.
